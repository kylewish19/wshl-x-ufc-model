"""Append verified UFC335 decisive fights only, preserve NC separately and prior inputs."""
import argparse,hashlib,json,shutil
from pathlib import Path
import pandas as pd
import rebuild_v027 as rb
from refit_reference_identity_corrected import rebuild
from audit_identity_safe_csv import frame,FILES
from wshlx_ufc.historical_data import col
DAY="2026-12-12"
EVENT="UFC 335: Oliveira vs Lopes"
ROOT=Path(__file__).resolve().parents[1]
def require(ok,msg):
    if not ok:raise ValueError(msg)
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def clock(s):return f"{s//60}:{s%60:02d}"
def cnt(r,k):return f"{r[k+'_land']} of {r[k+'_att']}"
def pct(r,k):return str(int(100*r[k+'_land']/r[k+'_att']))+"%" if r[k+'_att'] else "---"
def main():
    p=argparse.ArgumentParser()
    for k in ("base","audit","research","output"):p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args();require(not a.output.exists(),"No overwrite")
    reg=read(ROOT/"reports/model_health/2026-12-09_RECOVERED_DATASET_VERIFIED_DECISION.json")
    manifest=read(a.base/"manifest.json")
    require(manifest==reg["report"],"Base manifest mismatch")
    for n,h in manifest["files"].items():require(sha(a.base/n)==h,"Base hash "+n)
    old={k:pd.read_csv(a.base/n,low_memory=False) for k,n in FILES.items()}
    audit=read(a.audit);s=audit["summary"]
    require(s["tag"]=="db-2026-12-15-1804" and s["sha256"]=="6e03b9188ebab43094c91a9550ba3167e80208561625b91e8fe131c97deeba92","Canonical source drift")
    require(s["matched_fights"]==s["source_fights"]==13 and s["round_rows"]==58 and s["fields_compared"]==1276 and not s["missing"] and not s["differences"],"Stat coverage")
    require(s["issues"]==[{"n":6,"issue":"outcome or timing disagreement","canonical":["OTHER",2,88,3]}],"Unexpected audit issue")
    saved=read(ROOT/"reports/model_health/2026-12-15_UFC335_FULL_ROUND_SECONDARY_RECONCILIATION_V1.json")
    lineup=read(ROOT/"research/lineups/ufc335_2026-12-12_verified_research_lineup.json")
    lock=read(a.research)
    require(lock["event_date"]==DAY and lock["history_through"]=="2026-12-05" and lock["odds_used"] is False and len(lock["fights"])==13,"Frozen research identity source")
    require(DAY not in set(old["events"]["DATE"]) and EVENT not in set(old["events"]["EVENT"]),"Duplicate event")
    out={k:v.copy(deep=True) for k,v in old.items()}
    result=[];stats=[];ledger=[];nc=None;used=set()
    profile=old["fighters"]
    for f,l,c,z in zip(saved["fights"],lineup["fights"],audit["evidence"],lock["fights"],strict=True):
        n=f["fight_no"];require(n==c["n"]==z["fight_no"],"Order")
        ids=z["identities"];expected=[l[k]["regional_id"] for k in "ab"]
        require([x["regional_id"] for x in ids]==expected==c["ids"],"ID mismatch")
        names=[x["source_name"] for x in ids]
        for name,x,k in zip(names,ids,"ab",strict=True):
            sid=l[k]["ufcstats_profile_id"]
            require(x["ufcstats_profile_id"]==sid and sid is not None,"Profile mismatch")
            matches=profile[profile["URL"].fillna("").str.rstrip("/").str.endswith("/"+sid)]
            require(len(matches)==1 and matches.iloc[0]["FIGHTER"]==name,"Prior archive profile ownership "+name)
            key=rb.norm_name(name);require(key not in used,"Duplicate fighter");used.add(key)
        b=c["bout"];parts=c["participants"]
        require([x["fighter_id"] for x in parts]==expected and len(c["aliases"])==1,"Canonical ownership")
        alias=c["aliases"][0]["source_id"];require(isinstance(alias,str) and alias,"Missing alias")
        if f["winner_side"] is None:
            require(n==6 and all(x["result"] not in ("W","L") for x in parts),"NC classification")
            nc=dict(fight_no=n,names=names,canonical_method=b["method"],canonical_results=[x["result"] for x in parts],round=b["end_round"],end_time=b["end_time"],alias=alias,excluded_from_training=True,round_rows=len(c["rounds"]))
            print("UFC335_NC_RAW",json.dumps(nc),flush=True)
            continue
        require([x["result"] for x in parts]==(["W","L"] if f["winner_side"]=="a" else ["L","W"]),"Winner")
        bout=" vs. ".join(names);url="http://ufcstats.com/fight-details/"+alias
        result.append({"EVENT":EVENT,"BOUT":bout,"OUTCOME":"W/L" if f["winner_side"]=="a" else "L/W","METHOD":b["method"],"ROUND":b["end_round"],"TIME":b["end_time"],"WEIGHTCLASS":b["weight_class"],"TIME FORMAT":b["time_format"],"URL":url})
        for fid,name in zip(expected,names,strict=True):
            rr=sorted([r for r in c["rounds"] if r["fighter_id"]==fid],key=lambda r:r["round"])
            require([r["round"] for r in rr]==list(range(1,f["round"]+1)),"Round sequence")
            for r in rr:
                require(r["source"]=="ufcstats" and r["fight_id"]==b["fight_id"],"Source lineage")
                stats.append({"EVENT":EVENT,"BOUT":bout,"ROUND":f"Round {r['round']}","FIGHTER":name,"KD":r["knockdowns"],"SIG.STR.":cnt(r,"sig_str"),"TOTAL STR.":cnt(r,"total_str"),"TD":cnt(r,"td"),"SUB.ATT":r["sub_att"],"REV.":r["reversals"],"CTRL":clock(r["ctrl_sec"]),"HEAD":cnt(r,"head"),"BODY":cnt(r,"body"),"LEG":cnt(r,"leg"),"DISTANCE":cnt(r,"dist"),"CLINCH":cnt(r,"clinch"),"GROUND":cnt(r,"ground"),"SIG.STR. %":pct(r,"sig_str"),"TD %":pct(r,"td"),"URL":url})
        ledger.append(dict(n=n,ids=expected,names=names,alias=alias))
    require(nc is not None and len(result)==12 and len(stats)==54,"Decisive delta count")
    out["events"]=pd.concat([old["events"],pd.DataFrame([{"EVENT":EVENT,"DATE":DAY}]).reindex(columns=old["events"].columns)],ignore_index=True)
    for k,rr in (("results",result),("stats",stats)):
        df=pd.DataFrame(rr)
        if k=="results":
            tf=col(old[k],"TIME FORMAT","TIME_FORMAT")
            if tf!="TIME FORMAT":df=df.rename(columns={"TIME FORMAT":tf})
        require(set(("EVENT","BOUT","ROUND","FIGHTER","KD","SIG.STR.","TD","SUB.ATT","CTRL","GROUND") if k=="stats" else ("EVENT","BOUT","ROUND","OUTCOME","METHOD","TIME","WEIGHTCLASS","URL",tf))<=set(old[k]),"Source schema")
        out[k]=pd.concat([old[k],df.reindex(columns=old[k].columns)],ignore_index=True)
    for k,v in old.items():pd.testing.assert_frame_equal(v.reset_index(drop=True),out[k].iloc[:len(v)].reset_index(drop=True),check_dtype=False)
    a.output.mkdir(parents=True)
    for k,n in FILES.items():
        if k=="fighters":shutil.copyfile(a.base/n,a.output/n)
        else:out[k].to_csv(a.output/n,index=False)
    def ref(root,cut):
        rb.TRAINING_CUTOFF=pd.Timestamp(cut,tz="UTC")
        f,st,static=rb.load_fights(root)
        return rebuild(f,rb.aggregate_fight_stats(f,st),static)
    r0,h0,c0=ref(a.base,"2026-12-06");r1,h1,c1=ref(a.output,"2026-12-13")
    require(c0=={"paired":8824,"missing":21} and c1=={"paired":8836,"missing":21},"Coverage drift")
    for x,y in zip(r0,r1,strict=True):
        require(len(x)==8845 and len(y)==8857,"Reference delta")
        pd.testing.assert_frame_equal(x.reset_index(drop=True),y.iloc[:len(x)].reset_index(drop=True),check_dtype=False)
    for f in ledger:
        for name in f["names"]:
            k=rb.norm_name(name);require(len(h1[k])==len(h0.get(k,[]))+1 and h1[k][-1]["paired_stats_available"],"History append")
    p0,p1=frame(old),frame(out)
    require(len(p0)==17740 and len(p1)==17764,"Historical delta")
    prior=p1[pd.to_datetime(p1["date"],utc=True)<pd.Timestamp(DAY,tz="UTC")]
    pd.testing.assert_frame_equal(p0.reset_index(drop=True),prior.reset_index(drop=True),check_dtype=False)
    require(sha(a.base/FILES["fighters"])==sha(a.output/FILES["fighters"]),"Physical profile drift")
    m=dict(schema="WSHLX_UFC335_IDENTITY_SAFE_DATASET_V1",history_through=DAY,prior_history_through="2026-12-05",canonical_source=s["tag"],canonical_sha256=s["sha256"],audit_sha256=sha(a.audit),frozen_research_sha256=sha(a.research),appended_decisive_fights=12,appended_round_rows=54,reference_fights=8857,historical_perspectives=17764,coverage=c1,nc_quarantine=nc,identity_ledger=ledger,prior_reference_feature_rows_unchanged=True,prior_historical_feature_rows_unchanged=True,physical_profiles_unchanged=True,source_odds_used=False,research_only=True,production_migrated=False,model_refit_performed=False,files={n:sha(a.output/n) for n in FILES.values()})
    (a.output/"manifest.json").write_text(json.dumps(m,indent=2,allow_nan=False)+"\n")
    print("UFC335_DATASET_EXTENSION",json.dumps(m,allow_nan=False))
if __name__=="__main__":main()
