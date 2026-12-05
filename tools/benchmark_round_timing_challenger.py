"""Chronological half-round hazard ablation, not production or prospective proof.
All feature histories precede the target event. 150s bins cover sportsbook half-round thresholds.
"""
from datetime import date
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from wshlx_ufc.historical_feature_matrix import load_matrix
from wshlx_ufc.prefight_finish_resistance import _load_records,ARCHIVE
from wshlx_ufc.finish_v1_research import method_features
from wshlx_ufc.round_method_v10 import read_rounds,build_round_history,features as round_features
from wshlx_ufc.timing_round_history_research import schedules,eligible,build,features

ARMS={"baseline76":76,"round_pace140":140,"round_finish190":190}
FOLDS=((2024,"2024-01-01","2025-01-01","2023-01-01"),(2025,"2025-01-01","2026-01-01","2024-01-01"),(2026,"2026-01-01","2026-11-14","2025-01-01"))
CS=(.005,.025,.1)
def symmetric(a,b):return np.r_[(a+b)/2,np.abs(a-b)]
def design(x,s):
    if s not in (900,1500):raise ValueError("Invalid schedule")
    bins=s//150
    i=np.arange(bins)
    # Flexible baseline hazard, with explicit five-round schedule interactions.
    t=np.eye(10)[i];five=float(s==1500)
    return np.c_[np.tile(x,(bins,1)),t,np.full(bins,five),t*five]
def fit(rows,d,c):
    xx=[];yy=[]
    for r in rows:
        a=design(r["x"][:d],r["scheduled"]);n=int(np.ceil(r["elapsed"]/150))
        y=np.zeros(n,int);y[-1]=int(r["method"]!="DEC")
        xx.append(a[:n]);yy.append(y)
    return make_pipeline(StandardScaler(),LogisticRegression(C=c,max_iter=2000)).fit(np.vstack(xx),np.concatenate(yy))
def forecast(model,r,d):
    h=model.predict_proba(design(r["x"][:d],r["scheduled"]))[:,1]
    q=np.cumprod(1-h)
    assert np.isfinite(q).all() and np.all(np.diff(q)<=0)
    return q
def loss(r,q):
    n=int(np.ceil(r["elapsed"]/150))
    p=q[-1] if r["method"]=="DEC" else (1 if n==1 else q[n-2])-q[n-1]
    return -np.log(max(1e-12,p))
def markets(r,q):
    s=r["scheduled"];e=r["elapsed"];method=r["method"]
    out=[("GTD_YES",float(q[-1]),int(method=="DEC"))]
    for j in range(1,s//150,2):
        # Exactly-at-line finish excluded rather than infer sportsbook settlement.
        if e!=j*150:out.append((f"OVER_{j/2:g}",float(q[j-1]),int(e>j*150)))
    for n in range(2,s//300+1):
        z=(n-1)*300
        out.append((f"ROUND_{n}_STARTS_YES",float(q[z//150-1]),int(e>z)))
    for n in range(1,s//300+1):
        p=(1 if n==1 else q[2*n-3])-q[2*n-1]
        out.append((f"FINISH_ROUND_{n}",float(p),int(method!="DEC" and int(np.ceil(e/300))==n)))
    assert abs(sum(p for k,p,y in out if k.startswith("FINISH_ROUND"))+q[-1]-1)<1e-8
    return out
def score(x):
    p=x.probability.to_numpy();y=x.actual.to_numpy();q=np.clip(p,1e-7,1-1e-7)
    return {"n":len(x),"hits":int(((p>=.5)==y).sum()),"log_loss":float(-(y*np.log(q)+(1-y)*np.log1p(-q)).mean()),"brier":float(((p-y)**2).mean())}
def main():
    feats,labs,manifest=load_matrix();labels={l["bout_id"]:l for l in labs}
    base=_load_records(ARCHIVE,date(2026,11,14))
    assert len(base)==8871
    sched=schedules();lookup,audit=build(base,sched)
    rounds,ra=read_rounds();rlookup,rc=build_round_history(base,rounds)
    rec={(r["date"].isoformat(),r["event"],*sorted((r["a"],r["b"]))):r for r in base}
    cases=[];excluded=[]
    for f in feats:
        if f["event_date"]<"2021-01-01" or labels[f["bout_id"]]["result_status"]!="DECISIVE":continue
        k=(f["event_date"],f["event"],*sorted((f["fighter_a"],f["fighter_b"])))
        r=rec[k];s=sched.get(k[1:])
        if not eligible(r,s):
            excluded.append(f["bout_id"]);continue
        v=np.r_[symmetric(method_features(f,"a"),method_features(f,"b")),symmetric(round_features(f,"a",rlookup),round_features(f,"b",rlookup)),features(f,lookup)]
        assert v.shape==(190,) and np.isfinite(v).all()
        cases.append(dict(bout_id=f["bout_id"],date=f["event_date"],event=f["event"],x=v,scheduled=s,elapsed=r["elapsed_seconds"],method=r["method"]))
    assert len(cases)+len(excluded)==3015
    rows=[];curves=[];results={}
    for yr,start,end,valstart in FOLDS:
        train=[r for r in cases if r["date"]<start];inner=[r for r in train if r["date"]<valstart];val=[r for r in train if r["date"]>=valstart];test=[r for r in cases if start<=r["date"]<end]
        result={"train":len(train),"validation":len(val),"test":len(test),"models":{}}
        for name,d in ARMS.items():
            errors={}
            for c in CS:
                m=fit(inner,d,c);errors[c]=float(np.mean([loss(r,forecast(m,r,d)) for r in val]))
            c=min(CS,key=lambda c:(errors[c],c));m=fit(train,d,c)
            losses=[]
            for r in test:
                q=forecast(m,r,d);ll=loss(r,q);losses.append(ll)
                meta={k:r[k] for k in ("bout_id","date","event","scheduled","elapsed","method")}
                curves.append({**meta,"year":yr,"model":name,"duration_log_loss":float(ll),"survival":json.dumps(q.tolist())})
                for k,p,y in markets(r,q):rows.append({**meta,"year":yr,"model":name,"market":k,"probability":p,"actual":y})
            result["models"][name]={"C":c,"validation_loss":errors,"duration_log_loss":float(np.mean(losses))}
        results[str(yr)]=result
    df=pd.DataFrame(rows);cv=pd.DataFrame(curves)
    assert not df.duplicated(["bout_id","model","market"]).any()
    assert cv.groupby("bout_id").size().eq(len(ARMS)).all()
    summary={}
    for name,g in df.groupby("model"):
        common=g[~g.market.str.startswith("FINISH_ROUND")]
        summary[name]={"duration_log_loss":float(cv.loc[cv.model==name,"duration_log_loss"].mean()),"binary":score(common),"market":{k:score(v) for k,v in g.groupby("market")},"by_schedule":{str(k):score(v) for k,v in common.groupby("scheduled")}}
    dest=Path("timing_challenger_research");dest.mkdir(exist_ok=False)
    df.to_csv(dest/"market_forecasts.csv",index=False);cv.to_csv(dest/"survival_curves.csv",index=False)
    report={"schema":"WSHLX_HALFROUND_HAZARD_RESEARCH_V1","source_stats_sha256":manifest["source_stats_sha256"],"features":ARMS,"prior_history":audit,"round_source":{**ra,**rc},"eligible":len(cases),"excluded":excluded,"folds":results,"summary":summary,"csv_sha256":{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in dest.glob("*.csv")},"prospective_fights":0,"promoted":False,"limits":"New 150-second hazard baseline, not legacy 30-second live model. Same previously inspected retrospective fights; comparisons against existing OOF models need matched rows. Full-round performance is survivor-conditioned. Exact rounds are fight-level finish probabilities, not fighter-specific. No odds or official forecasts."}
    (dest/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print("TIMING_CHALLENGER",json.dumps({"folds":results,"summary":summary,"eligible":len(cases),"excluded_count":len(excluded)},allow_nan=False))
if __name__=="__main__":main()
