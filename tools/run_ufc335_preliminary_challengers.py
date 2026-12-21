"""UFC 335 preliminary four preserved challenger architectures.
Same verified input identities, recovered historical data, no odds or freeze.
Regional inputs require exact dated opponent joins; ambiguous queries abstain.
"""
import argparse,json,sqlite3,subprocess
from pathlib import Path
from datetime import datetime,timezone,date,timedelta
import numpy as np
import audit_worldwide_mma_history_v4 as a
from audit_ufc_identity_overlay import canonical,NAMES
from run_ufc335_preliminary_stage_a import DRAFT,EVIDENCE,read,matchup_identity,pick
from run_recovered_core_research import registration,load,require,sha,ROOT
from wshlx_ufc.prefight_finish_resistance import _load_records
from wshlx_ufc.strict_history_inputs_v1 import matrices_from_records,strict_records
from wshlx_ufc.finish_conversion_v9 import build_conversion
from wshlx_ufc.round_method_v10 import read_rounds,build_round_history
from run_future_updated_history_research import query
from run_future_updated_method_panel import fit_round,method_vector,cond,project,QUERY
from benchmark_strict_history_v1 import train,predict
from benchmark_worldwide_mma_winner_v4 import features as encode
from benchmark_worldwide_method_v5 import train_methods,conditional
from wshlx_ufc.models import fighter_double_chance
from wshlx_ufc.simulation import simulate_joint_outcomes

def regional(con,records,features,queries,query_ids,day):
    saved=a.DATE_CUTOFF
    try:
        a.DATE_CUTOFF=day
        ali=a.aliases(con);idx,_=a.source_matched_fights(con,ali)
        source=[dict(date=r["date"].isoformat(),event=r["event"],a=canonical(r["a"]),b=canonical(r["b"]),key=(r["date"].isoformat(),*sorted(a.namekey(canonical(r[k])) for k in ("a","b")))) for r in records if r["date"].isoformat()>="2021-01-01"]
        ids,matched,missing,ambiguous,diagnostic=a.build_verified_map(source,idx,ali)
        dated={}
        for z in matched:
            pair={a.namekey(z[k]):z[k+"_id"] for k in ("a","b")}
            key=(z["date"],z["event"],*sorted(pair))
            require(key not in dated,"Duplicate dated identity")
            dated[key]=pair
        hist=a.history_for_ids(con,set(ids.values())|set(NAMES)|set(query_ids.values()))
        ext={};valid_train=0;valid_query=0;query_records={}
        for f in features+queries:
            when=f["event_date"]
            if when<"2021-01-01":continue
            na,nb=f["fighter_a"],f["fighter_b"]
            ka,kb=(a.namekey(canonical(n)) for n in (na,nb))
            q=f["bout_id"].startswith("future_")
            if q:
                x,y=query_ids.get(na),query_ids.get(nb)
                valid=x is not None and y is not None and x!=y
                if valid:
                    for n,fid in ((na,x),(nb,y)):
                        keys=ali.get(fid,set())
                        known={ids[k] for k in keys if k in ids}
                        if a.namekey(canonical(n)) not in keys or known-{fid}:
                            valid=False
            else:
                pair=dated.get((when,f["event"],*sorted((ka,kb))),{})
                x,y=(pair.get(k) if n in NAMES.values() else ids.get(k) for n,k in ((na,ka),(nb,kb)))
                valid=x is not None and y is not None and x!=y and pair.get(ka)==x and pair.get(kb)==y
                if valid:
                    for n,i in ((na,x),(nb,y)):
                        if n in NAMES.values():require(NAMES.get(i)==n,"Same-name history drift")
            v,w=(encode(a.prior(hist[i],when),verified=True) for i in (x,y)) if valid else (encode(None,verified=False),encode(None,verified=False))
            ext[f["bout_id"]]=(v,w,valid)
            if q:
                valid_query+=int(valid)
                query_records[f["bout_id"]]=[a.prior(hist[i],when) if i is not None and valid else None for i in (x,y)]
            else:valid_train+=int(valid)
        return ext,query_records,dict(source_pairs=len(source),matched_pairs=len(matched),missing_pairs=len(missing),ambiguous_pairs=len(ambiguous),eligible_historical_rows=valid_train,eligible_query_bouts=valid_query,identity_diagnostic=diagnostic)
    finally:a.DATE_CUTOFF=saved

def main():
    p=argparse.ArgumentParser()
    for k in ("dataset","db","audit","output"):p.add_argument("--"+k,type=Path,required=True)
    v=p.parse_args();now=datetime.now(timezone.utc);r=registration();d=read(DRAFT);audit=read(v.audit);ev=read(EVIDENCE)
    day=d["event_date"];first=datetime.fromisoformat(d["first_fight_utc"].replace("Z","+00:00"))
    require(timedelta(0)<first-now<=timedelta(hours=72),"Event gate")
    require(not v.output.exists() and not v.output.resolve().is_relative_to(ROOT),"Exclusive output")
    t,h=load(v.dataset,r["dataset_hashes"]["ufc_fight_stats.csv"])
    require(h==r["dataset_hashes"]==audit["dataset_hashes"] and sha(v.db)==r["identity_db"]["sha256"]==audit["identity_db_sha256"],"Source digest")
    records=_load_records(v.dataset,date(2026,12,6))
    require(len(records)==8910 and max(x["date"] for x in records)==date(2026,12,5),"Recovered records drift")
    con=sqlite3.connect(v.db.resolve().as_uri()+"?mode=ro",uri=True)
    try:
        _,identities,crosswalk=matchup_identity(t,d,audit,ev,con,records)
        pairs=[tuple(z["source_name"] for z in x) for x in identities]
        qids={z["source_name"]:z["regional_id"] for x in identities for z in x}
        strict,qa=strict_records(records,root=v.dataset)
        f,l,forms=matrices_from_records(records,day);ff,qforms=query(records,day,pairs)
        sf,sl,sforms=matrices_from_records(strict,day);sq,sqforms=query(strict,day,pairs)
        fits=[train(*m,day) for m in ((f,l,forms),(sf,sl,sforms))]
        for x in ff:x["event"]=QUERY
        labels={x["bout_id"]:x for x in l}
        rows=[(x,labels[x["bout_id"]]) for x in f if "2021-01-01"<=x["event_date"]<day and labels[x["bout_id"]]["result_status"]=="DECISIVE"]
        require(len(rows)>=3039 and all(x[2]==len(rows) for x in fits),"Training population drift")
        raw,ra=read_rounds(v.dataset)
        rounds,rc=build_round_history(records,raw,query_date=day,query_bouts=pairs)
        conv=build_conversion(records,query_date=day,query_bouts=pairs)
        rm,rt=fit_round(rows,conv,rounds)
        ext,regional_records,regaudit=regional(con,records,f,ff,qids,day)
        reg,n=train_methods(rows,ext,day);require(n==len(rows),"Regional training count")
        out=[];summary=[]
        for i,(x,y,(aa,bb),ids) in enumerate(zip(ff,sq,pairs,identities,strict=True),1):
            p,c=predict(x,qforms,fits[0]);ps,cs=predict(y,sqforms,fits[1])
            rc0=cond(rm,np.vstack([method_vector(x,s,conv,rounds) for s in ("a","b")]))
            mm={"legacy_updated_v3_identity_corrected":project(p,c,aa,bb),"strict_updated_v3_identity_corrected":project(ps,cs,aa,bb),"round86_identity_corrected":project(p,rc0,aa,bb)}
            if ext[x["bout_id"]][2]:
                cc=conditional(x,ext,reg)["worldwide_MMA_multinomial54"]
                mm["regional_v5_refreshed_identity_corrected"]=project(p,cc,aa,bb)
            for k,z in mm.items():
                require(np.isclose(sum(z["six_joint"].values()),1) and np.isclose(sum(z["six_joint"]["A_"+m] for m in ("KO","SUB","DEC")),z["p_a"]),"Joint mass")
                z["double_chance"]=fighter_double_chance(z["six_joint"]);z["joint_simulation_10000"]=simulate_joint_outcomes(z["six_joint"],trials=10000,seed=121226+i);z["timing_status"]="NOT_MODELED"
            out.append(dict(fight_no=i,identities=ids,models=mm,regional_eligible=bool(ext[x["bout_id"]][2]),regional_records=regional_records[x["bout_id"]]))
            summary.append(dict(fight_no=i,picks={k:pick(z["p_a"],z["six_joint"],ids) for k,z in mm.items()}))
    finally:con.close()
    created=datetime.now(timezone.utc);require(now<=created<first and len(out)==13,"Late or incomplete execution")
    report=dict(schema="WSHLX_UFC335_PRELIMINARY_CHALLENGERS_V1",run_kind="PRELIMINARY_NOT_FROZEN",event=d["event"],event_date=day,generated_at_utc=created.isoformat(),history_through=r["history_through"],draft_sha256=sha(DRAFT),input_audit_sha256=sha(v.audit),evidence_sha256=sha(EVIDENCE),runner_commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),dataset_hashes=h,identity_db_sha256=sha(v.db),training_fights=len(rows),regional_audit=regaudit,strict_audit=qa,round_audit={**ra,**rc,**rt},crosswalk=crosswalk,fights=out,summary=summary,odds_used=False,physical_overrides_applied=False,research_only=True,official_stage_a_frozen=False,bet_authorized=False,production_migrated=False,external_publication_verified=False,limits="Existing challenger architectures refreshed on recovered data; missing or conflicting regional query identities abstain, not votes. No timing head in these four. Not official Stage A or prospective publication.")
    v.output.parent.mkdir(parents=True,exist_ok=True)
    with v.output.open("x") as fp:json.dump(report,fp,indent=2,allow_nan=False)
    print("UFC335_CHALLENGERS",json.dumps(dict(summary=summary,training_fights=len(rows),regional_audit=regaudit,regional_records=[dict(fight_no=x["fight_no"],records=x["regional_records"]) for x in out],round_audit={**ra,**rc,**rt},report_sha256=sha(v.output),official_stage_a_frozen=False),allow_nan=False))
if __name__=="__main__":main()
