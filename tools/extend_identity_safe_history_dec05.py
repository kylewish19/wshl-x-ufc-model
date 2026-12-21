"""Versioned append of reconciled December 5 rounds to November 21 source.

Read frozen identity mapping, do not overwrite previous source, and verify
prior feature rows are unchanged in both Reference and Historical rebuilds.
No model fitting or forecast generation.
"""
import argparse,hashlib,json,tempfile
from pathlib import Path
import pandas as pd
import rebuild_v027 as rb
from refit_reference_identity_corrected import source,rebuild,FILES
from audit_identity_safe_csv import frame
from wshlx_ufc.historical_data import col
DAY="2026-12-05"
EVENT="UFC Fight Night: Adesanya vs. Kopylov"
def require(ok,msg):
    if not ok:raise ValueError(msg)
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p,sha=None):
    if sha:require(digest(p)==sha,"Artifact hash drift")
    return json.loads(p.read_text())
def clock(sec):return f"{sec//60}:{sec%60:02d}"
def count(r,k):return f"{r[k+'_land']} of {r[k+'_att']}"
def append(t,reconciled,official,replacement,raw):
    require(reconciled["results_matched"]==14 and reconciled["round_rows"]==80 and not reconciled["missing"] and not reconciled["secondary_disagreements"],"Reconciliation incomplete")
    require(len(official["fights"])==14 and official["odds_used"] is False and replacement["odds_used"] is False,"Frozen identity input drift")
    require(reconciled["raw_sha256"]==raw["sha"],"Raw source mismatch")
    bouts={x["fight_id"]:x for x in raw["data"]["fights"]}
    out={k:v.copy(deep=True) for k,v in t.items()}
    require(EVENT not in set(t["events"]["EVENT"]) and DAY not in set(t["events"]["DATE"]),"Event already present")
    result=[];stats=[];ledger=[]
    for f in reconciled["fights"]:
        i=f["fight_no"]
        frozen=official["fights"][i-1] if i<14 else replacement["legacy_raw"]
        ids=frozen["identities"]
        require([x["regional_id"] for x in ids]==[s["fighter_id"] for s in f["sides"]],"Frozen identity mismatch")
        a,b=(x["source_name"] for x in ids)
        require(a!=b and rb.norm_name(a)!=rb.norm_name(b),"Identity collapse")
        bout=f"{a} vs. {b}"
        src=bouts[f["canonical_fight_id"]]
        url="http://ufcstats.com/fight-details/"+f["ufcstats_alias"]["source_id"]
        result.append({"EVENT":EVENT,"BOUT":bout,"OUTCOME":"W/L" if f["winner_side"]=="A" else "L/W","METHOD":src["method"],"ROUND":f["round"],"TIME":clock(f["seconds_in_round"]),"WEIGHTCLASS":src["weight_class"],"TIME FORMAT":src["time_format"],"URL":url})
        for n,s in zip((a,b),f["sides"],strict=True):
            for r in s["rounds"]:
                stats.append({"EVENT":EVENT,"BOUT":bout,"ROUND":f"Round {r['round']}","FIGHTER":n,"KD":r["knockdowns"],"SIG.STR.":count(r,"sig_str"),"TOTAL STR.":count(r,"total_str"),"TD":count(r,"td"),"SUB.ATT":r["sub_att"],"REV.":r["reversals"],"CTRL":clock(r["ctrl_sec"]),"HEAD":count(r,"head"),"BODY":count(r,"body"),"LEG":count(r,"leg"),"DISTANCE":count(r,"dist"),"CLINCH":count(r,"clinch"),"GROUND":count(r,"ground"),"SIG.STR. %":str(int(100*r["sig_str_land"]/r["sig_str_att"]))+"%" if r["sig_str_att"] else "---","TD %":str(int(100*r["td_land"]/r["td_att"]))+"%" if r["td_att"] else "---","URL":url})
        ledger.append(dict(fight_no=i,source_names=[a,b],ids=[s["fighter_id"] for s in f["sides"]]))
    require(len(result)==14 and len(stats)==80,"Delta count")
    out["events"]=pd.concat([t["events"],pd.DataFrame([{"EVENT":EVENT,"DATE":DAY}])],ignore_index=True)
    for k,rows in (("results",result),("stats",stats)):
        df=pd.DataFrame(rows)
        if k=="results":
            tf=col(t[k],"TIME FORMAT","TIME_FORMAT")
            if tf!="TIME FORMAT":df=df.rename(columns={"TIME FORMAT":tf})
        # Exact original column names are retained; fail if required parser fields are absent.
        required=["EVENT","BOUT","ROUND"]+ (["OUTCOME","METHOD","TIME","WEIGHTCLASS","URL",tf] if k=="results" else ["FIGHTER","KD","SIG.STR.","TD","SUB.ATT","CTRL","GROUND"])
        require(all(c in df and c in t[k] for c in required),"Source schema drift "+k)
        out[k]=pd.concat([t[k],df.reindex(columns=t[k].columns)],ignore_index=True)
    for k,v in t.items():
        pd.testing.assert_frame_equal(out[k].iloc[:len(v)].reset_index(drop=True),v.reset_index(drop=True),check_dtype=False)
    return out,ledger
def reference(t):
    with tempfile.TemporaryDirectory() as d:
        p=Path(d)
        for k,v in FILES.items():t[k].to_csv(p/v,index=False)
        rb.TRAINING_CUTOFF=pd.Timestamp("2026-12-06",tz="UTC")
        fights,stats,static=rb.load_fights(p)
    rows,hist,coverage=rebuild(fights,rb.aggregate_fight_stats(fights,stats),static)
    return rows,hist,coverage
def main():
    p=argparse.ArgumentParser()
    for k in ("raw","rounds","official","replacement","output"):p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args();require(not a.output.exists(),"Never overwrite dataset")
    rec=read(a.rounds);raw={"sha":digest(a.raw),"data":read(a.raw)}
    official=read(a.official,"d45959a4efb8585fcc76a478885ec1a8ef7825524772c5b3ced3bc9b72b1131a")
    replacement=read(a.replacement,"96e457cf23f80bbc454499c0fa7027386a849461d98cf8817d7b39ee96c8dab7")
    old=source();new,ledger=append(old,rec,official,replacement,raw)
    base,oldhist,bc=reference(old);updated,newhist,nc=reference(new)
    require(bc=={"paired":8786,"missing":45} and nc=={"paired":8800,"missing":45},"Reference coverage drift")
    for x,y in zip(base,updated,strict=True):
        require(len(x)==8831 and len(y)==8845,"Reference fight count drift")
        pd.testing.assert_frame_equal(x.reset_index(drop=True),y.iloc[:len(x)].reset_index(drop=True),check_dtype=False)
    for pair in ledger:
        for name in pair["source_names"]:
            key=rb.norm_name(name)
            require(len(newhist[key])==len(oldhist.get(key,[]))+1 and newhist[key][-1]["paired_stats_available"],"History append mismatch "+name)
    # Historical builder also must preserve every pre-December 5 perspective.
    h0,h1=frame(old),frame(new)
    require(len(h1)==len(h0)+28,"Historical perspective count drift")
    prev=h1[pd.to_datetime(h1["date"],utc=True)<pd.Timestamp(DAY,tz="UTC")]
    pd.testing.assert_frame_equal(h0.reset_index(drop=True),prev.reset_index(drop=True),check_dtype=False)
    a.output.mkdir(parents=True)
    hashes={}
    for k,v in FILES.items():
        out=a.output/v;new[k].to_csv(out,index=False);hashes[v]=digest(out)
    m=dict(schema="WSHLX_IDENTITY_SAFE_DEC05_DATASET_V1",history_through=DAY,prior_history_through="2026-11-21",canonical_source=rec["source_tag"],reconciled_sha256=digest(a.rounds),raw_sha256=raw["sha"],appended_results=14,appended_round_rows=80,reference_fights_before=8831,reference_fights_after=8845,coverage_before=bc,coverage_after=nc,historical_perspectives_before=len(h0),historical_perspectives_after=len(h1),prior_reference_feature_rows_unchanged=True,prior_historical_feature_rows_unchanged=True,physical_profiles_unchanged=True,source_odds_used=False,identity_ledger=ledger,files=hashes,research_only=True,model_refit_performed=False,production_migrated=False,limitations=["Canonical UFCStats-derived source, not direct scrape.","Existing 45 missing paired-stat fights not repaired.","No new physical profile fields or post-event odds."])
    (a.output/"manifest.json").write_text(json.dumps(m,indent=2,allow_nan=False)+"\n")
    print("DATASET_EXTENSION",json.dumps(m,allow_nan=False))
if __name__=="__main__":main()
