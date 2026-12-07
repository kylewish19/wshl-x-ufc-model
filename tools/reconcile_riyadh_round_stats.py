"""Reconcile pinned UFCStats-derived canonical rounds against archived results.
No modification of original data, predictions, or trained weights."""
import argparse,json,hashlib,unicodedata,re
from pathlib import Path
from collections import Counter
FIELDS=("sig_str_land","sig_str_att","total_str_land","td_land","td_att","knockdowns","sub_att","ctrl_sec")
def require(ok,msg):
    if not ok:raise ValueError(msg)
def norm(s):return re.sub("[^a-z0-9]","",unicodedata.normalize("NFKD",s).encode("ascii","ignore").decode().lower())
def method(s):
    if s.startswith("Decision"):return "DEC"
    if s.startswith("KO/TKO"):return "KO"
    if s.startswith("Submission"):return "SUB"
    raise ValueError(s)
def reconcile(raw,old,lineup):
    require(raw["source_tag"]=="db-2026-12-06-1926" and raw["source_sha256"]=="3346430cbc45a553f391d7fce9028a29f975da419bf3ffb2b467ab34d22435ff","Source drift")
    t=raw["tables"];names={x["fighter_id"]:x["name"] for x in raw["fighters"]}
    match=[];used=set();diff=[];missing=Counter();round_count=0;identity_ledger=[]
    require(len(lineup['fights'])==14 and lineup['event_date']==old['event_date'], 'Wrong frozen lineup')
    for f in old["fights"]:
        target={norm(f["a"]),norm(f["b"])}
        lock=lineup['fights'][f['fight_no']-1]
        require(norm(lock['a']['name'])==norm(f['a']), 'Frozen A mismatch')
        require(f['fight_no']==14 or norm(lock['b']['name'])==norm(f['b']), 'Frozen B mismatch')
        expected=[lock['a']['regional_id'],101447 if f['fight_no']==14 else lock['b']['regional_id']]
        require(f['fight_no']!=14 or f['b']=='Roman Kopylov', 'Wrong replacement')
        candidates=[]
        for bout in raw["fights"]:
            p=[x for x in t["fight_participants"] if x["fight_id"]==bout["fight_id"]]
            if {x['fighter_id'] for x in p}==set(expected):candidates.append((bout,p))
        require(len(candidates)==1,'Nonunique frozen ID pair: '+str(expected)+'; available='+str([(b['fight_id'],[(p['fighter_id'],names[p['fighter_id']]) for p in t['fight_participants'] if p['fight_id']==b['fight_id']]) for b in raw['fights']]))
        bout,p=candidates[0];fid=bout["fight_id"]
        require(fid not in used,"Duplicate bout");used.add(fid)
        p.sort(key=lambda x: expected.index(x['fighter_id']))
        identity_ledger.append(dict(fight_no=f['fight_no'],frozen_ids=expected,canonical_names=[names[x['fighter_id']] for x in p],name_exact=[norm(names[x['fighter_id']])==norm(f[s]) for x,s in zip(p,'ab')]))
        require([x["result"] for x in p]==(["W","L"] if f["winner_side"]=="A" else ["L","W"]),"Winner mismatch")
        mm,ss=map(int,bout["end_time"].split(":"))
        require((method(bout["method"]),bout["end_round"],60*mm+ss,bout["scheduled_rounds"])==(f["method"],f["round"],f["seconds_in_round"],f["scheduled_rounds"]),"Outcome drift")
        aliases=[x for x in t["fight_aliases"] if x["fight_id"]==fid and x["source"]=="ufcstats"]
        require(len(aliases)==1,"Missing unique UFCStats bout alias")
        row=dict(fight_no=f["fight_no"],canonical_fight_id=fid,ufcstats_alias=aliases[0],a=f["a"],b=f["b"],winner_side=f["winner_side"],method=f["method"],round=f["round"],seconds_in_round=f["seconds_in_round"],scheduled_rounds=f["scheduled_rounds"],sides=[])
        for side,person in zip("ab",p):
            rr=sorted([x for x in t["round_stats"] if x["fight_id"]==fid and x["fighter_id"]==person["fighter_id"] and x["source"]=="ufcstats"],key=lambda x:x["round"])
            require([x["round"] for x in rr]==list(range(1,f["round"]+1)),"Round coverage")
            round_count+=len(rr)
            numeric=[k for k in rr[0] if k not in ("fight_id","fighter_id","round","source")]
            for x in rr:
                duration=f["seconds_in_round"] if x["round"]==f["round"] else 300
                for k in numeric:
                    v=x[k]
                    require(v is None or type(v) is int and v>=0,"Invalid "+k)
                    if v is None:missing[k]+=1
                for stem in ("sig_str","total_str","td","head","body","leg","dist","clinch","ground"):
                    l,a=x[stem+"_land"],x[stem+"_att"]
                    require(l is None or a is None or l<=a,"Landed exceeds attempts")
                require(x["ctrl_sec"] is None or x["ctrl_sec"]<=duration,"Control exceeds exposure")
            total={k:sum(x[k] for x in rr) if all(x[k] is not None for x in rr) else None for k in numeric}
            for k,v in zip(FIELDS,f["stats_"+side],strict=True):
                if total[k]!=v:diff.append(dict(fight_no=f["fight_no"],side=side,field=k,secondary=v,canonical=total[k]))
            row["sides"].append(dict(side=side,fighter_id=person["fighter_id"],name=names[person["fighter_id"]],totals=total,rounds=rr))
        match.append(row)
    require(len(used)==len(raw["fights"])==14 and round_count==80,"Incomplete event")
    return dict(schema="WSHLX_RIYADH_RECONCILED_ROUNDS_V1",source_tag=raw["source_tag"],source_sha256=raw["source_sha256"],direct_primary_verified=False,canonical_ufcstats_source=True,training_eligible=False,results_matched=14,round_rows=round_count,missing=dict(missing),identity_ledger=identity_ledger,secondary_comparisons=14*2*len(FIELDS),secondary_disagreements=diff,fights=match,limitations=["Canonical UFCStats-derived data, not a direct scrape.","Exact frozen regional ID pair plus date and outcome; name differences recorded explicitly. No fuzzy match.","No source odds, judge scores or post-event physical profiles imported into model features."])
def main():
    p=argparse.ArgumentParser()
    for k in ("raw","secondary","lineup","output"):p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args();raw=json.loads(a.raw.read_text());old=json.loads(a.secondary.read_text())
    r=reconcile(raw,old,json.loads(a.lineup.read_text()));r["raw_sha256"]=hashlib.sha256(a.raw.read_bytes()).hexdigest()
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open("x") as f:json.dump(r,f,indent=2,allow_nan=False)
    print("RECONCILED",json.dumps({k:v for k,v in r.items() if k!="fights"}))
    print("TOTALS",json.dumps([[f["fight_no"],[(s["name"],s["fighter_id"],s["totals"]) for s in f["sides"]]] for f in r["fights"]]))
if __name__=="__main__":main()
