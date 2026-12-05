"""Separate pre-event FanDuel snapshot and post-event research settlement.
Caller verifies external publication and sportsbook evidence independently.
No prices enter model selection; no wager approval or actual cash ledger.
"""
import hashlib,json
from datetime import timedelta
from collections import defaultdict
from urllib.parse import urlparse
from .combined_research_grade import grade,distributions,require,stamp
from .double_chance_tracking import choose,one_unit,by_type,PAIRS

def digest(b):
    return hashlib.sha256(b).hexdigest()

def https(url):
    p=urlparse(url)
    return p.scheme=="https" and bool(p.hostname) and not p.username and not p.password

def proof(b,e,start,earliest):
    t=stamp(e["published_at_utc"])
    require(e["sha256"]==digest(b) and e["externally_verified_by_caller"] is True and https(e["evidence_url"]),"Independent publication evidence required")
    require(earliest<=t<start,"Publication outside pre-event window")
    return t

def freeze(lock_bytes,lock_evidence,quote_bytes,now,*,synthetic=False):
    lock=json.loads(lock_bytes);quotes=json.loads(quote_bytes)
    kind="SYNTHETIC_CONTRACT_TEST" if synthetic else "PROSPECTIVE_RESEARCH"
    require(lock["schema"]=="WSHLX_REFRESHED_COMBINED_RESEARCH_V1" and lock["research_only"] is True and lock["odds_used"] is False and lock["bet_authorized"] is False and lock["run_kind"]==kind,"Wrong run kind or lock")
    start=stamp(lock["first_fight_utc"]);created=stamp(lock["generated_at_utc"])
    pub=proof(lock_bytes,lock_evidence,start,created)
    require(now.tzinfo is not None and pub<=now<start and start-created<=timedelta(hours=72),"Pricing must follow lock publication and precede event")
    require(quotes["schema"]=="WSHLX_FANDUEL_DOUBLE_CHANCE_QUOTES_V1" and quotes["run_kind"]==kind and quotes["sportsbook"]=="FanDuel" and quotes["verified_by_caller"] is True,"Verified FanDuel quotes required")
    require(quotes["event_date"]==lock["event_date"] and quotes["event"]==lock["event"] and quotes["lock_sha256"]==digest(lock_bytes),"Quote lock mismatch")
    rows=lock["fights"];bouts={r["fight_no"]:[z["regional_id"] for z in r["identities"]] for r in rows}
    require(1<=len(rows)<=20 and len(bouts)==len(rows) and all(len(v)==2 and len(set(v))==2 for v in bouts.values()),"Invalid bouts")
    lookup={}
    for q in quotes["quotes"]:
        n=q["fight_no"];fid=q["fighter_id"];pair=q["pair"];odds=q["american_odds"]
        require(n in bouts and fid in bouts[n] and pair in PAIRS,"Quote identity or market mismatch")
        require(pub<=stamp(q["captured_at_utc"])<=now and https(q["evidence_url"]),"Quote must be documented after model publication and before pricing lock")
        one_unit(0,odds)
        k=(n,fid,pair);require(k not in lookup,"Duplicate market quote");lookup[k]=q
    selections=[]
    for r in rows:
        n=r["fight_no"]
        for model,p,j in distributions(r):
            s=choose(p,j);fid=bouts[n]["AB".index(s["selected_side"])]
            q=lookup.get((n,fid,s["pair"]))
            selections.append({"model":model,"fight_no":n,"fighter_id":fid,**s,"price_status":"QUOTED" if q else "MISSING_PRICE","american_odds":q["american_odds"] if q else None})
    return {"schema":"WSHLX_DOUBLE_CHANCE_PRICE_LOCK_V1","run_kind":kind,"event":lock["event"],"event_date":lock["event_date"],"lock_sha256":digest(lock_bytes),"quotes_sha256":digest(quote_bytes),"generated_at_utc":now.isoformat(),"sportsbook":"FanDuel","research_only":True,"bet_authorized":False,"selections":selections}

def settle(lock_bytes,lock_evidence,quote_bytes,price_bytes,price_evidence,actual,*,synthetic=False):
    price=json.loads(price_bytes);lock=json.loads(lock_bytes)
    now=stamp(price["generated_at_utc"]);start=stamp(lock["first_fight_utc"])
    proof(price_bytes,price_evidence,start,now)
    require(price==freeze(lock_bytes,lock_evidence,quote_bytes,now,synthetic=synthetic),"Price lock cannot be reconstructed")
    scored=grade(lock_bytes,actual,lock_evidence,synthetic=synthetic)
    byno={r["fight_no"]:r for r in lock["fights"]}
    scored_rows={m:{tuple(r["regional_ids"]):r["double_chance"] for r in v} for m,v in scored["per_bout_scores"].items()}
    rows=defaultdict(list);excluded=defaultdict(int)
    for p in price["selections"]:
        n=p["fight_no"];model=p["model"];k=tuple(sorted(z["regional_id"] for z in byno[n]["identities"]))
        s=scored_rows.get(model,{}).get(k)
        if s is None:
            excluded[model]+=1;continue
        require(all(s[x]==p[x] for x in ("selected_side","pair","probability")),"Settlement selection mismatch")
        quoted=p["price_status"]=="QUOTED"
        r={**p,**s,"price_status":"SETTLED_HYPOTHETICAL" if quoted else "MISSING_PRICE"}
        r["hypothetical_pnl_units"]=one_unit(s["hit"],p["american_odds"]) if quoted else None
        rows[model].append(r)
    return {"schema":"WSHLX_DOUBLE_CHANCE_PRICE_GRADE_V1","run_kind":price["run_kind"],"event":price["event"],"event_date":price["event_date"],"lock_sha256":price["lock_sha256"],"price_lock_sha256":digest(price_bytes),"sportsbook":"FanDuel","research_only":True,"actual_wagers":False,"models":{m:by_type(r) for m,r in rows.items()},"nondecisive_settlements_not_assumed":dict(excluded),"rows":dict(rows)}

def cumulative(grades,*,synthetic=False):
    kind="SYNTHETIC_CONTRACT_TEST" if synthetic else "PROSPECTIVE_RESEARCH"
    keys=set();digests=set();rows=defaultdict(list)
    for g in grades:
        require(g["schema"]=="WSHLX_DOUBLE_CHANCE_PRICE_GRADE_V1" and g["run_kind"]==kind and g["research_only"] is True and g["actual_wagers"] is False and g["sportsbook"]=="FanDuel","Wrong price grade cohort")
        k=(g["event_date"],g["event"])
        require(k not in keys and g["lock_sha256"] not in digests,"Duplicate priced event")
        keys.add(k);digests.add(g["lock_sha256"])
        for m,r in g["rows"].items():
            require(len({x["fight_no"] for x in r})==len(r) and g["models"][m]==by_type(r),"Inconsistent price grade")
            rows[m].extend(r)
    return {"schema":"WSHLX_DOUBLE_CHANCE_PRICE_CUMULATIVE_V1","run_kind":kind,"events":len(keys),"research_only":True,"actual_wagers":False,"models":{m:by_type(r) for m,r in rows.items()}}
