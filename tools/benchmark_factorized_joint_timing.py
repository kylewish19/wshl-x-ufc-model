"""Matched static-risk versus factorized joint outcome/time comparison. Research only."""
from datetime import date
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
from wshlx_ufc.historical_feature_matrix import load_matrix
from wshlx_ufc.prefight_finish_resistance import _load_records,ARCHIVE
from wshlx_ufc.finish_v1_research import method_features
from wshlx_ufc.round_method_v10 import read_rounds,build_round_history,features as round_features
from wshlx_ufc.timing_round_history_research import schedules,eligible,build
from wshlx_ufc.competing_risk_timing import fit_decision,fit_hazard,predict,score,mirror
from benchmark_round_timing_challenger import FOLDS,markets,score as market_score
from wshlx_ufc.factorized_joint_timing import fit as factor_fit,predict as factor_predict
CS=(.005,.025)
ARMS={"static_risk":False,"factorized_joint":None}

def main():
    feats,labs,manifest=load_matrix();labels={l["bout_id"]:l for l in labs}
    base=_load_records(ARCHIVE,date(2026,11,14));assert len(base)==8871
    sched=schedules();lookup,audit=build(base,sched)
    rd,ra=read_rounds();rl,rc=build_round_history(base,rd)
    rec={(r["date"].isoformat(),r["event"],*sorted((r["a"],r["b"]))):r for r in base}
    cases=[];excluded=[]
    for f in feats:
        l=labels[f["bout_id"]]
        if f["event_date"]<"2021-01-01" or l["result_status"]!="DECISIVE":continue
        k=(f["event_date"],f["event"],*sorted((f["fighter_a"],f["fighter_b"])))
        r=rec[k];s=sched.get(k[1:])
        if not eligible(r,s):excluded.append(f["bout_id"]);continue
        a,b,va,vb=lookup[k]
        if f["fighter_a"]==b:va,vb=vb,va
        elif f["fighter_a"]!=a:raise ValueError("identity mismatch")
        x=np.r_[method_features(f,"a"),method_features(f,"b"),round_features(f,"a",rl),va,vb]
        assert x.shape==(158,) and np.array_equal(mirror(mirror(x)),x)
        cases.append(dict(bout_id=f["bout_id"],date=f["event_date"],event=f["event"],x=x,scheduled=s,elapsed=r["elapsed_seconds"],method=r["method"],a_win=int(l["label_a_win"])))
    assert len(cases)==2985 and len(excluded)==30
    folds={};preds=[];market_rows=[]
    for yr,start,end,valstart in FOLDS:
        tr=[r for r in cases if r["date"]<start];inner=[r for r in tr if r["date"]<valstart];val=[r for r in tr if r["date"]>=valstart];te=[r for r in cases if start<=r["date"]<end]
        dec=fit_decision(tr)
        fold={"train":len(tr),"validation":len(val),"test":len(te),"models":{}}
        for name,dyn in ARMS.items():
            c=.005 # Previously selected static-risk coefficient; fixed new head, no search.
            if dyn is None:
                model,priors=factor_fit(tr,c)
            else:
                h=fit_hazard(tr,c,dyn)
            fold["models"][name]={"C":c,"fixed_coefficient":True}
            for r in te:
                sv,rr,terminal=factor_predict(model,priors,r["x"],r["scheduled"]) if dyn is None else predict(h,dec,r["x"],r["scheduled"],dyn)
                meta={k:r[k] for k in ("bout_id","date","event","scheduled","elapsed","method","a_win")}
                m={**meta,"year":yr,"model":name}
                preds.append({**m,**score(r,sv,rr,terminal),"survival":json.dumps(sv.tolist()),"round_causes_AKO_ASUB_BKO_BSUB":json.dumps(rr.tolist()),"decision_A_B":json.dumps(terminal.tolist())})
                for k,p,y in markets(r,sv):market_rows.append({**m,"market":k,"probability":p,"actual":y})
        folds[str(yr)]=fold
    df=pd.DataFrame(preds);mk=pd.DataFrame(market_rows)
    assert len(df)==2994 and not df.duplicated(["bout_id","model"]).any()
    summary={}
    for name,g in df.groupby("model"):
        b=mk[(mk.model==name)&~mk.market.str.startswith("FINISH_ROUND")]
        summary[name]={"n":len(g),"scores":{k:float(g[k].mean()) for k in ("joint_logloss","joint_hit","round_logloss","round_hit","six_logloss","winner_hit","winner_method_hit")},"round_confusion":pd.crosstab(g.actual_round,g.predicted_round).to_dict(),"binary_markets":market_score(b),"by_year":{str(yr):{k:float(v[k].mean()) for k in ("joint_logloss","round_logloss","round_hit","winner_method_hit")} for yr,v in g.groupby("year")}}
    out=Path("factorized_joint_research");out.mkdir(exist_ok=False)
    df.to_csv(out/"joint_forecasts.csv",index=False);mk.to_csv(out/"market_forecasts.csv",index=False)
    report=dict(schema="WSHLX_FACTORIZED_JOINT_TIMING_V1",source_stats_sha256=manifest["source_stats_sha256"],features={"static":158,"factorized_six_head":159,"conditional_timing":"schedule and finish method empirical 150-second bins with +1 smoothing"},source_history=audit,round_coverage={**ra,**rc},excluded=excluded,folds=folds,summary=summary,csv_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.glob("*.csv")},prospective_fights=0,promotion=False,limits="Previously inspected retrospective cohort. Static risk uses separate conditional decision head; factorized model uses direct six-class head with earlier-only method/schedule timing priors. Standard KO/SUB/DEC decisive results only; excludes draws/DQ/NC and technical decisions. No late-round utility manipulation. No live odds or official forecasts.")
    (out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print("FACTORIZED_JOINT",json.dumps({"folds":folds,"summary":summary},allow_nan=False))
if __name__=="__main__":main()
