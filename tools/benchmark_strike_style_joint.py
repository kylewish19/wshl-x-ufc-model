"""Fixed striking-style feature ablation; matched previously inspected historical cohort."""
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
from wshlx_ufc.factorized_joint_timing import fit as factor_fit,predict as factor_predict,design,SWAP
from wshlx_ufc.strike_position_style import parse_rows,build as style_build,N
from wshlx_ufc.competing_risk_timing import logistic
ARMS=("linear_joint","strike_style_joint")
def extra_design(x,z,s):
    return np.r_[design(x,s),z]
def extra_fit(rows):
    xx=[];yy=[]
    for r in rows:
        y=3*(1-r["a_win"])+{"KO_TKO":0,"SUB":1,"DEC":2}[r["method"]]
        x,z,s=r["x"],r["z"],r["scheduled"]
        xx.extend((extra_design(x,z,s),extra_design(mirror(x),np.r_[z[N:],z[:N]],s)))
        yy.extend((y,int(SWAP[y])))
    m=logistic(np.asarray(xx),np.asarray(yy),.005)
    assert np.array_equal(m[-1].classes_,np.arange(6))
    return m
def extra_predict(model,priors,x,z,s):
    p=model.predict_proba(np.stack((extra_design(x,z,s),extra_design(mirror(x),np.r_[z[N:],z[:N]],s))))
    q=(p[0]+p[1,SWAP])/2
    b=priors[s]
    finishes=np.column_stack((q[0]*b[0],q[1]*b[1],q[3]*b[0],q[4]*b[1]))
    terminal=q[[2,5]];survival=1-np.cumsum(finishes.sum(1))
    rounds=finishes.reshape(-1,2,4).sum(1)
    assert np.isclose(rounds.sum()+terminal.sum(),1) and np.isclose(survival[-1],terminal.sum()) and (np.diff(survival)<=1e-10).all()
    return survival,rounds,terminal
def six_mass(rr,terminal):
    return np.r_[rr[:,0].sum(),rr[:,1].sum(),terminal[0],rr[:,2].sum(),rr[:,3].sum(),terminal[1]]

def main():
    feats,labs,manifest=load_matrix();labels={l["bout_id"]:l for l in labs}
    base=_load_records(ARCHIVE,date(2026,11,14));assert len(base)==8871
    style,style_audit=style_build(base,parse_rows(ARCHIVE/"ufc_fight_stats.csv"))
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
        u,v,za,zb=style[k]
        if f["fighter_a"]==v:za,zb=zb,za
        elif f["fighter_a"]!=u:raise ValueError("Style identity mismatch")
        z=np.r_[za,zb];assert z.shape==(2*N,)
        cases.append(dict(z=z,bout_id=f["bout_id"],date=f["event_date"],event=f["event"],x=x,scheduled=s,elapsed=r["elapsed_seconds"],method=r["method"],a_win=int(l["label_a_win"])))
    assert len(cases)==2985 and len(excluded)==30
    folds={};preds=[];market_rows=[]
    for yr,start,end,valstart in FOLDS:
        tr=[r for r in cases if r["date"]<start];inner=[r for r in tr if r["date"]<valstart];val=[r for r in tr if r["date"]>=valstart];te=[r for r in cases if start<=r["date"]<end]
        linear,priors=factor_fit(tr,.005)
        extended=extra_fit(tr)
        fold={"train":len(tr),"validation":len(val),"test":len(te),"models":{}}
        for name,model in zip(ARMS,(linear,extended),strict=True):
            fold["models"][name]={"fixed_coefficient":.005,"input_features":159 if name=="linear_joint" else 159+2*N}
            for r in te:
                x,z,s=r["x"],r["z"],r["scheduled"]
                if name=="linear_joint":
                    sv,rr,terminal=factor_predict(model,priors,x,s)
                    sv2,rr2,t2=factor_predict(model,priors,mirror(x),s)
                else:
                    sv,rr,terminal=extra_predict(model,priors,x,z,s)
                    sv2,rr2,t2=extra_predict(model,priors,mirror(x),np.r_[z[N:],z[:N]],s)
                np.testing.assert_allclose(sv,sv2,atol=1e-12,rtol=0)
                np.testing.assert_allclose(rr,rr2[:,[2,3,0,1]],atol=1e-12,rtol=0)
                np.testing.assert_allclose(terminal,t2[::-1],atol=1e-12,rtol=0)
                six=six_mass(rr,terminal)
                winner=int(six[:3].sum()<.5)
                pred_method=int(np.argmax(six[3*winner:3*winner+3]))
                actual_method={"KO_TKO":0,"SUB":1,"DEC":2}[r["method"]]
                truth=3*(1-r["a_win"])+actual_method
                meta={k:r[k] for k in ("bout_id","date","event","scheduled","elapsed","method","a_win")}
                m={**meta,"year":yr,"model":name}
                preds.append({**m,**score(r,sv,rr,terminal),"pred_method":pred_method,"actual_method":actual_method,"six_brier":float(np.sum((six-np.eye(6)[truth])**2)),"six_probabilities":json.dumps(six.tolist()),"survival":json.dumps(sv.tolist()),"round_causes_AKO_ASUB_BKO_BSUB":json.dumps(rr.tolist()),"decision_A_B":json.dumps(terminal.tolist())})
                for k,p,y in markets(r,sv):market_rows.append({**m,"market":k,"probability":p,"actual":y})
        folds[str(yr)]=fold
    df=pd.DataFrame(preds);mk=pd.DataFrame(market_rows)
    assert len(df)==2994 and not df.duplicated(["bout_id","model"]).any()
    summary={}
    for name,g in df.groupby("model"):
        b=mk[(mk.model==name)&~mk.market.str.startswith("FINISH_ROUND")]
        summary[name]={"n":len(g),"scores":{k:float(g[k].mean()) for k in ("joint_logloss","joint_hit","round_logloss","round_hit","six_logloss","six_brier","winner_hit","winner_method_hit")},"round_confusion":pd.crosstab(g.actual_round,g.predicted_round).to_dict(),"binary_markets":market_score(b),"by_year":{str(yr):{k:float(v[k].mean()) for k in ("joint_logloss","six_logloss","round_logloss","round_hit","winner_method_hit")} for yr,v in g.groupby("year")}}
    for name,g in df.groupby("model"):
        summary[name]["methods"]={str(k):{"actual":int((g.actual_method==k).sum()),"predicted":int((g.pred_method==k).sum()),"method_correct":int(((g.actual_method==k)&(g.pred_method==k)).sum()),"exact_correct":int(((g.actual_method==k)&(g.winner_method_hit==1)).sum())} for k in range(3)}
    pivot=df.pivot(index="bout_id",columns="model",values=["winner_method_hit","six_logloss","actual_method"])
    a=summary["linear_joint"];b=summary["strike_style_joint"]
    checks={"six_logloss":b["scores"]["six_logloss"]<a["scores"]["six_logloss"],"exact_accuracy":b["scores"]["winner_method_hit"]>a["scores"]["winner_method_hit"],"exact_submission":b["methods"]["1"]["exact_correct"]>a["methods"]["1"]["exact_correct"],"yearly_logloss_consistency":all(b["by_year"][k]["six_logloss"]<a["by_year"][k]["six_logloss"] for k in a["by_year"])}
    paired={"corrected":int(((pivot["winner_method_hit"]["linear_joint"]==0)&(pivot["winner_method_hit"]["strike_style_joint"]==1)).sum()),"regressed":int(((pivot["winner_method_hit"]["linear_joint"]==1)&(pivot["winner_method_hit"]["strike_style_joint"]==0)).sum())}
    out=Path("strike_style_joint_research");out.mkdir(exist_ok=False)
    df.to_csv(out/"joint_forecasts.csv",index=False);mk.to_csv(out/"market_forecasts.csv",index=False)
    report=dict(schema="WSHLX_STRIKE_STYLE_JOINT_RESEARCH_V1",source_stats_sha256=manifest["source_stats_sha256"],features={"static":158,"factorized_six_head":159,"extended_six_head":159+2*N,"conditional_timing":"schedule and finish method empirical 150-second bins with +1 smoothing"},source_history=audit,round_coverage={**ra,**rc},excluded=excluded,folds=folds,summary=summary,paired=paired,screen_checks=checks,research_screen_passed=all(checks.values()),style_audit=style_audit,csv_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.glob("*.csv")},prospective_fights=0,promotion=False,limits="Previously inspected retrospective cohort, not independent evidence. Single fixed feature ablation: same regularized linear head, same timing priors, 60 extra prior-only style features. Original pinned archive used to match earlier benchmark; no recovered post-cutoff results used. Known ambiguous Bruno Silva legacy name is excluded from added histories but retained in unchanged baseline. No tuning or promotion regardless of results. No live odds or official forecasts.")
    (out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print("STRIKE_STYLE_JOINT",json.dumps({"style_audit":style_audit,"folds":folds,"summary":summary,"paired":paired,"screen_checks":checks,"research_screen_passed":all(checks.values())},allow_nan=False))
if __name__=="__main__":main()
