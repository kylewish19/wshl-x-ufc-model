"""Offseason inventory: read-only artifact/schema audit and missing-stat recovery candidates.
No data mutation, fitting, promotion, or new prospective credit.
"""
import argparse,ast,hashlib,json,re,sqlite3
from pathlib import Path
from collections import Counter
import pandas as pd
import rebuild_v027 as rb
from refit_ufc335_research_heads import load
from smoke_refreshed_three_view import checked_load
from wshlx_ufc.historical_data import METRICS
from wshlx_ufc.method_residual_v027 import V027_FEATURES
ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def require(v,msg):
    if not v:raise ValueError(msg)
def inventory():
    files=[]
    for p in sorted((ROOT/"src/wshlx_ufc").glob("*.py"))+sorted((ROOT/"tools").glob("*.py")):
        tree=ast.parse(p.read_text())
        names=[n.name for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef))]
        features=[]
        for n in tree.body:
            if isinstance(n,ast.Assign):
                for t in n.targets:
                    if isinstance(t,ast.Name) and re.search(r"FEATURE|METRIC|FIELD|ENCOD",t.id):
                        features.append(dict(name=t.id,expression=ast.unparse(n.value)[:1500]))
        files.append(dict(path=str(p.relative_to(ROOT)),sha256=sha(p),doc=(ast.get_docstring(tree) or "")[:400],symbols=names,feature_declarations=features))
    reports=[]
    for p in sorted((ROOT/"reports/model_health").glob("*.json")):
        v=read(p)
        if not isinstance(v,dict):continue
        reports.append(dict(path=str(p.relative_to(ROOT)),schema=v.get("schema"),decision=str(v.get("decision",""))[:1400],promotion=v.get("promotion",v.get("production_migrated")),prospective_credit=v.get("prospective_credit")))
    return files,reports
def missing_audit(root,t,db):
    rb.TRAINING_CUTOFF=pd.Timestamp("2026-12-13",tz="UTC")
    f,s,_=rb.load_fights(root);agg=rb.aggregate_fight_stats(f,s)
    require(len(f)==8857,"Reference population")
    result=t["results"];out=[]
    con=sqlite3.connect(db.resolve().as_uri()+"?mode=ro",uri=True);con.row_factory=sqlite3.Row
    def rows(q,args=()):return [dict(x) for x in con.execute(q,args)]
    required=("knockdowns","sig_str_land","sig_str_att","total_str_land","total_str_att","td_land","td_att","sub_att","reversals","ctrl_sec","head_land","head_att","body_land","body_att","leg_land","leg_att","dist_land","dist_att","clinch_land","clinch_att","ground_land","ground_att")
    for x in f.itertuples(index=False):
        sides=[k for k in (x.fighter_a,x.fighter_b) if (rb.norm_text(x.event),rb.norm_text(x.bout),rb.norm_name(k)) in agg]
        if len(sides)==2:continue
        matched=result[(result.EVENT.map(rb.norm_text)==x.event)&(result.BOUT.map(rb.norm_text)==x.bout)]
        record=dict(fight_key=x.fight_key,date=str(x.event_date.date()),event=x.event,bout=x.bout,existing_sides=sides,winner=x.winner,method=x.method,duration_seconds=x.duration_seconds)
        if len(matched)!=1:
            record["status"]="ARCHIVE_RESULT_NOT_UNIQUE";out.append(record);continue
        url=str(matched.iloc[0].get("URL",""));record["source_url"]=url
        m=re.search(r"/fight-details/([a-f0-9]{16})/?$",url)
        if not m:
            record["status"]="NO_EXACT_UFCSTATS_ALIAS";out.append(record);continue
        b=rows("SELECT f.*,e.date AS event_date FROM fights f JOIN events e ON e.event_id=f.event_id JOIN fight_aliases a ON a.fight_id=f.fight_id WHERE a.source='ufcstats' AND a.source_id=?",(m.group(1),))
        if len(b)!=1:
            record["status"]="CANONICAL_ALIAS_NOT_UNIQUE";out.append(record);continue
        b=b[0];fid=b["fight_id"];p=rows("SELECT p.*,f.name FROM fight_participants p JOIN fighters f ON f.fighter_id=p.fighter_id WHERE p.fight_id=?",(fid,))
        rr=rows("SELECT * FROM round_stats WHERE fight_id=? AND source='ufcstats'",(fid,))
        record.update(canonical_bout=b,participants=p,round_rows=rr)
        # Do not fuzzy-match. Exact bout alias only; full profile ownership and result verification required in next gate.
        same_day=str(b["event_date"])[:10]==record["date"]
        expected_rounds=b.get("end_round")
        complete=type(expected_rounds) is int and expected_rounds>0 and len(p)==2 and len(rr)==2*expected_rounds and all(sorted(z["round"] for z in rr if z["fighter_id"]==y["fighter_id"])==list(range(1,expected_rounds+1)) for y in p)
        full=complete and all(type(z.get(k)) is int and z[k]>=0 for z in rr for k in required)
        record["status"]="CANDIDATE_REQUIRES_IDENTITY_AND_OUTCOME_VALIDATION" if same_day and full else "INCOMPLETE_OR_DATE_MISMATCH"
        out.append(record)
    con.close()
    require(len(out)==21,"Missing population drift")
    return out
def main():
    p=argparse.ArgumentParser()
    for k in ("dataset","reference","historical","offsets","db","output"):p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args();require(not a.output.exists(),"No overwrite")
    d=read(ROOT/"reports/model_health/2026-12-15_UFC335_DATASET_VERIFIED_DECISION.json")
    r=read(ROOT/"reports/model_health/2026-12-15_UFC335_REFERENCE_HEADS_VERIFIED.json")
    z=read(ROOT/"reports/model_health/2026-12-15_UFC335_HISTORICAL_AND_OFFSETS_VERIFIED.json")
    for folder,receipt in ((a.dataset,d),(a.reference,r),(a.historical,z["historical"]),(a.offsets,z["offsets"])):
        require(read(folder/"manifest.json")==receipt["report"],"Manifest mismatch")
    t,_=load(a.dataset,r["dataset_manifest_sha256"])
    require(sha(a.db)=="6e03b9188ebab43094c91a9550ba3167e80208561625b91e8fe131c97deeba92","Canonical checksum")
    models={}
    for folder,hashes in ((a.reference,r["report"]["model_sha256"]),(a.historical,z["historical"]["report"]["model_sha256"]),(a.offsets,z["offsets"]["report"]["artifacts"])):
        for n,h in hashes.items():
            obj=checked_load(folder,n,h)
            fields={}
            for attr in ("feature_columns","feature_names_in_","base_feature_names_","feature_names_"):
                v=getattr(obj,attr,None)
                if v is not None:fields[attr]=list(map(str,v))
            models[n]=dict(class_name=type(obj).__name__,sha256=h,feature_fields=fields)
    files,reports=inventory()
    miss=missing_audit(a.dataset,t,a.db)
    # Candidate inventory only; count duplicate fights/fighters on same date to flag same-day as-of risk.
    rb.TRAINING_CUTOFF=pd.Timestamp("2026-12-13",tz="UTC")
    f,_,_=rb.load_fights(a.dataset)
    counts=Counter((str(x.event_date.date()),rb.norm_name(n)) for x in f.itertuples(index=False) for n in (x.fighter_a,x.fighter_b))
    repeated=[dict(date=k[0],fighter_key=k[1],fights=v) for k,v in counts.items() if v>1]
    summary=dict(source_files=len(files),research_reports=len(reports),models={k:dict(class_name=v["class_name"],field_counts={n:len(x) for n,x in v["feature_fields"].items()}) for k,v in models.items()},reference_feature_counts=dict(winner=len(rb.WINNER_FEATURES),method=len(rb.METHOD_BASE_FEATURES),timing=len(rb.TIMING_FEATURES),residual=len(V027_FEATURES)),historical_base_metrics=len(METRICS),missing_paired_fights=len(miss),missing_status=dict(Counter(x["status"] for x in miss)),same_date_repeated_fighter_groups=len(repeated))
    report=dict(schema="WSHLX_OFFSEASON_INVENTORY_V1",history_through="2026-12-12",summary=summary,models=models,reference_fields=dict(winner=list(rb.WINNER_FEATURES),method=list(rb.METHOD_BASE_FEATURES),timing=list(rb.TIMING_FEATURES),residual=list(V027_FEATURES)),historical_base_metrics=list(METRICS),source_files=files,research_reports=reports,missing_fights=miss,same_date_repeated_fighters=repeated,research_only=True,production_migrated=False,training_changes=0,prospective_credit=0,limitations="Static inventory is not proof of causal use. Missing-stat candidates require separate identity, outcomes, field and historical invariance checks. Same-date repeat audit is a screening flag, not a leakage finding.")
    with a.output.open("x") as out:json.dump(report,out,indent=2,default=str,allow_nan=False)
    print("OFFSEASON_INVENTORY",json.dumps(summary,allow_nan=False))
    print("OFFSEASON_MISSING",json.dumps([{k:v for k,v in x.items() if k not in ("round_rows","canonical_bout","participants")} for x in miss],default=str))
if __name__=="__main__":main()
