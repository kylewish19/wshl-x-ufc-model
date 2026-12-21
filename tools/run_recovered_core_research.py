"""Registered recovered-history core research sidecar. No official Stage A replacement."""
import argparse,hashlib,json,re,sqlite3,subprocess
from datetime import datetime,timezone,timedelta
from pathlib import Path
from collections import defaultdict
from urllib.parse import urlparse
import pandas as pd
import rebuild_v027 as rb
from run_refreshed_three_view_card import require,dt,trusted,SCHEMA,ROOT,evaluate
from refit_dec05_recovered_research_heads import load
from refit_reference_identity_corrected import rebuild
from smoke_refreshed_three_view import checked_load
from audit_worldwide_mma_history_v4 import aliases,namekey
from audit_ufc_identity_overlay import NAMES,PROFILE_IDS
from wshlx_ufc.historical_data import txt,bout
from wshlx_ufc.refreshed_unified import pinned_weights
REG=ROOT/"research/config/recovered_dec05_core_research_registration.json"
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def gate(d,now,cutoff):
    allowed={"schema","event","event_date","first_fight_utc","lineup_source_url","lineup_verified_by_caller","identity_verification_complete","verified_at_utc","UFC_history_current_through_last_completed_event_verified","last_completed_event_date","fights"}
    require(set(d)==allowed and d["schema"]==SCHEMA,"Exact verified lineup schema required; draft rejected")
    require(now.tzinfo is not None,"Aware clock required")
    first,verified=dt(d["first_fight_utc"]),dt(d["verified_at_utc"])
    require(first>now and first.date().isoformat()==d["event_date"] and d["event_date"]>cutoff,"Must be a future event after source cutoff")
    require(first-now<=timedelta(hours=72),"Event outside 72-hour lock window")
    require(timedelta(0)<=now-verified<=timedelta(hours=72),"Caller verification must be recent, not future dated")
    require(all(d[k] is True for k in ("lineup_verified_by_caller","identity_verification_complete","UFC_history_current_through_last_completed_event_verified")),"Caller verification incomplete")
    require(d["last_completed_event_date"]==cutoff,"Refit required for new completed event")
    require(trusted(d["lineup_source_url"],{"www.ufc.com","ufc.com"}) and urlparse(d["lineup_source_url"]).path.startswith("/event/"),"Official UFC event URL required")
    require(isinstance(d["event"],str) and d["event"].strip(),"Event name required")
    fights=d["fights"]
    require(isinstance(fights,list) and 1<=len(fights)<=20,"Invalid fight count")
    seen=set()
    for f in fights:
        require(set(f)=={"a","b","scheduled_rounds","weight_class"},"Unexpected fight fields (including odds or results)")
        require(type(f["scheduled_rounds"]) is int and f["scheduled_rounds"] in (3,5),"Invalid scheduled rounds")
        require(isinstance(f["weight_class"],str) and re.fullmatch(r"(?:UFC )?(?:Women's )?(?:Strawweight|Flyweight|Bantamweight|Featherweight|Lightweight|Welterweight|Middleweight|Light Heavyweight|Heavyweight|Catch Weight|Catchweight)(?: Title)? Bout",f["weight_class"]),"Invalid division")
        require("Title" not in f["weight_class"] or f["scheduled_rounds"]==5,"Title must be five rounds")
        for side in ("a","b"):
            z=f[side]
            require(set(z)=={"name","regional_id","ufcstats_profile_id","identity_source_url"},"Exact fighter identity fields required")
            require(isinstance(z["name"],str) and z["name"].strip() and type(z["regional_id"]) is int and z["regional_id"]>0,"Invalid fighter identity")
            require(z["regional_id"] not in seen,"Repeated fighter")
            require(z["ufcstats_profile_id"] is None or isinstance(z["ufcstats_profile_id"],str) and re.fullmatch(r"[0-9a-f]{16}",z["ufcstats_profile_id"]),"Invalid profile id")
            require(trusted(z["identity_source_url"],{"www.ufc.com","ufc.com","ufcstats.com","www.ufcstats.com","www.sherdog.com","www.tapology.com"}),"Identity evidence URL required")
            seen.add(z["regional_id"])
    return first

def registration():
    r=read(REG)
    require(r["schema"]=="WSHLX_RECOVERED_CORE_RESEARCH_REGISTRATION_V1" and r["history_through"]=="2026-12-05" and r["coverage"]=={"paired":8824,"missing":21} and r["research_only"] and not r["production_migrated"],"Registration drift")
    require(r["weights"]==pinned_weights(),"Unified weight drift")
    for e in r["evidence"]:
        d=read(ROOT/e["path"])
        require(d["run_id"]==e["run_id"] and d["artifact"]["id"]==e["artifact_id"] and d["artifact"]["digest"]==e["artifact_sha256"],"Registration evidence drift")
    return r
def resolve(t,fights,con):
    """Only exact profile ownership + dated archive identity. Ambiguities fail closed."""
    profiles=defaultdict(set)
    names=set()
    for x in t["fighters"].to_dict("records"):
        n=txt(x["FIGHTER"]);u=txt(x["URL"]);names.add(n)
        if "/fighter-details/" in u:profiles[u.rstrip("/").rsplit("/",1)[-1]].add(n)
    for b in t["results"]["BOUT"]:names.update(bout(b) or ())
    ali=aliases(con);used=set();out=[]
    for f in fights:
        pair=[]
        for side in ("a","b"):
            z=f[side];fid=z["regional_id"];sid=z["ufcstats_profile_id"]
            keys=ali.get(fid,set())
            require(namekey(z["name"]) in keys,"Unverified regional name/ID: "+z["name"])
            owned={x[0] for x in con.execute("SELECT source_id FROM fighter_aliases WHERE source='ufcstats' AND fighter_id=?",(fid,))}
            if sid is None:
                require(not owned and not any(namekey(n) in keys for n in names),"Possible archive identity collision: "+z["name"])
                name=z["name"];status="REGIONAL_ONLY_NO_ARCHIVE_MATCH"
            else:
                owners={x[0] for x in con.execute("SELECT fighter_id FROM fighter_aliases WHERE source='ufcstats' AND source_id=?",(sid,))}
                require(sid in owned and owners=={fid} and len(profiles[sid])==1,"Unresolved profile ownership: "+z["name"])
                name=next(iter(profiles[sid]))
                if fid in NAMES:
                    require(name==NAMES[fid] and sid==PROFILE_IDS[fid],"Corrected same-name identity drift")
                else:require(namekey(name) in keys,"Profile name/alias mismatch")
                status="PROFILE_ID_MATCH"
            key=rb.norm_name(name)
            require(key not in used,"Duplicate archive identity");used.add(key)
            pair.append(dict(display_name=z["name"],source_name=name,regional_id=fid,ufcstats_profile_id=sid,identity_status=status))
        out.append(pair)
    return out
def models(a,r):
    ref={**{n:checked_load(a.reference,n,h) for n,h in r["reference_hashes"].items()},**{n:checked_load(a.offsets,n,h) for n,h in r["offset_hashes"].items()}}
    hist={n.removeprefix("historical_"):checked_load(a.historical,n,h) for n,h in r["historical_hashes"].items()}
    for name,root in (("reference",a.reference),("offsets",a.offsets),("historical",a.historical)):
        m=read(root/"manifest.json")
        require(m["input_hashes"]==r["training_dataset_hashes"] and m["history_through"]==r["history_through"] and not m["production_migrated"],"Model lineage: "+name)
    return ref,hist
def main():
    p=argparse.ArgumentParser()
    for k in ("dataset","reference","offsets","historical","db","lineup","output"):p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args();now=datetime.now(timezone.utc);r=registration()
    require(not a.output.exists() and not a.output.resolve().is_relative_to(ROOT),"Exclusive external output required")
    require(not subprocess.check_output(["git","status","--porcelain","--untracked-files=no"],cwd=ROOT,text=True).strip(),"Tracked source drift")
    raw=a.lineup.read_bytes();d=json.loads(raw);first=gate(d,now,r["history_through"])
    t,hashes=load(a.dataset,r["dataset_hashes"]["ufc_fight_stats.csv"]);require(hashes==r["dataset_hashes"],"Dataset drift")
    require(sha(a.db)==r["identity_db"]["sha256"],"Identity DB hash drift")
    con=sqlite3.connect(a.db.resolve().as_uri()+"?mode=ro",uri=True);con.row_factory=sqlite3.Row
    try:ids=resolve(t,d["fights"],con)
    finally:con.close()
    ref,hist=models(a,r)
    rb.TRAINING_CUTOFF=pd.Timestamp("2026-12-06",tz="UTC")
    f,s,static=rb.load_fights(a.dataset)
    _,history,cov=rebuild(f,rb.aggregate_fight_stats(f,s),static)
    require(cov==r["coverage"] and len(f)==8845,"History drift")
    rows=[dict(names=tuple(z["source_name"] for z in pair),rounds=f["scheduled_rounds"],weight_class=f["weight_class"]) for f,pair in zip(d["fights"],ids,strict=True)]
    result=evaluate(t,rows,pd.Timestamp(d["event_date"],tz="UTC"),static,history,ref,hist)
    for f,pair in zip(result,ids,strict=True):f["identities"]=pair
    created=datetime.now(timezone.utc);require(now<=created<first,"Event started during inference")
    out=dict(schema="WSHLX_RECOVERED_CORE_PROSPECTIVE_RESEARCH_V1",run_kind="PROSPECTIVE_RESEARCH",scope="THREE_VIEW_RESEARCH_SIDECAR_ONLY",event=d["event"],event_date=d["event_date"],first_fight_utc=first.isoformat(),generated_at_utc=created.isoformat(),history_through=r["history_through"],lineup_sha256=hashlib.sha256(raw).hexdigest(),registration_sha256=sha(REG),runner_commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),dataset_hashes=hashes,model_hashes={k:r[k] for k in ("reference_hashes","offset_hashes","historical_hashes")},identity_db_sha256=r["identity_db"]["sha256"],fights=result,research_only=True,odds_used=False,bet_authorized=False,production_migrated=False,external_publication_verified=False,official_stage_a_frozen=False)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    require(datetime.now(timezone.utc)<first,"Event started before output")
    with a.output.open("x") as h:json.dump(out,h,indent=2,allow_nan=False)
if __name__=="__main__":main()
