"""Chronological confidence ranking of fixed ensemble exact picks."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from benchmark_offseason_nested_architecture import ROOT,JOINT,sha,read,csv,logloss
from benchmark_offseason_grappling_count_ablation import paired_ci
def pick(q,p):
    side=(p<.5).astype(int)
    m=q.reshape(-1,2,3)[np.arange(len(p)),side]
    return side*3+m.argmax(1)
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--ensemble",type=Path,required=True);ap.add_argument("--output",type=Path,required=True);a=ap.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    cfg=ROOT/"research/config/2027_chronological_confidence_selection_v1.json";reg=read(cfg)
    rec=read(ROOT/reg["ensemble_receipt"]);man=read(a.ensemble/"manifest.json")
    for k,v in rec["report"].items():assert man[k]==v,k
    assert sha(a.ensemble/"forecasts.csv")==man["forecast_sha256"]
    f=csv(a.ensemble/"forecasts.csv")
    keys=["fight_id","date","event","fighter","opponent","scheduled_rounds","actual_joint_class"]
    z=f[f.arm=="learned_separate"].sort_values(["date","fight_id"]).reset_index(drop=True)
    assert len(z)==1562 and not z.fight_id.duplicated().any()
    y=z.actual_joint_class.to_numpy(int);p=z.p_a.to_numpy(float);q=z[JOINT].to_numpy(float)
    assert np.allclose(q[:,:3].sum(1),p) and np.allclose(q.sum(1),1)
    i=np.arange(len(z));chosen=pick(q,p);hit=(chosen==y).astype(int)
    raw=q[i,chosen];side=chosen//3;method=chosen%3
    m=q.reshape(-1,2,3)[i,side];m=m/m.sum(1,keepdims=True)
    names=man["component_order"];weights=np.array(man["family_equal_weights"])
    assert set(names)==set(reg["components"]) and len(names)==10 and np.isclose(weights.sum(),1)
    votes=[];probs=[]
    for name in names:
        v=f[f.arm==name].sort_values(["date","fight_id"]).reset_index(drop=True)
        pd.testing.assert_frame_equal(v[keys],z[keys])
        qq=v[JOINT].to_numpy(float);pp=v.p_a.to_numpy(float)
        assert np.allclose(qq.sum(1),1) and np.allclose(qq[:,:3].sum(1),pp)
        votes.append(pick(qq,pp));probs.append(qq[i,chosen])
    votes=np.stack(votes,1);probs=np.stack(probs,1)
    exact=(votes==chosen[:,None])@weights
    win=(votes//3==side[:,None])@weights
    met=(votes%3==method[:,None])@weights
    mean=probs@weights;sd=np.sqrt(np.square(probs-mean[:,None])@weights)
    sorted_m=np.sort(m,axis=1)
    x=pd.DataFrame(dict(raw=raw,winner_confidence=np.maximum(p,1-p),method_confidence=m.max(1),method_margin=sorted_m[:,-1]-sorted_m[:,-2],joint_entropy=-(q*np.log(np.clip(q,1e-12,1))).sum(1),exact_agreement=exact,winner_agreement=win,method_agreement=met,component_sd=sd,five_round=(z.scheduled_rounds==5).astype(int),method_ko=(method==0).astype(int),method_sub=(method==1).astype(int),method_dec=(method==2).astype(int)))
    assert np.isfinite(x.to_numpy()).all()
    years=z.date.dt.year.to_numpy();records=[];fits={}
    for yr in reg["outer_years"]:
        tr=years<yr;te=years==yr
        assert z.date[tr].max()<z.date[te].min()
        model=make_pipeline(StandardScaler(),LogisticRegression(C=.01,max_iter=3000,random_state=23)).fit(x.loc[tr],hit[tr])
        pred=model.predict_proba(x.loc[te])[:,1]
        fits[str(yr)]=dict(train_fights=int(tr.sum()),test_fights=int(te.sum()),coef=dict(zip(x.columns,model[-1].coef_[0].tolist())),intercept=float(model[-1].intercept_[0]))
        out=pd.concat([z.loc[te,keys].reset_index(drop=True),x.loc[te].reset_index(drop=True)],axis=1)
        out["chosen"]=chosen[te];out["hit"]=hit[te];out["agreement"]=raw[te]*(.5+.5*exact[te]);out["learned"]=pred;records.append(out)
    out=pd.concat(records,ignore_index=True)
    assert len(out)==1051
    cards=[g for _,g in out.groupby(["date","event"]) if 11<=len(g)<=14]
    assert len(cards)>0
    summary={};card_rows={};thresholds={}
    for arm in reg["arms"]:
        ranked=[g.sort_values([arm,"fight_id"],ascending=[False,True]) for g in cards]
        card_rows[arm]={};summary[arm]={}
        for k in (2,3,4,5):
            rows=pd.DataFrame([dict(date=g.date.iloc[0],event=g.event.iloc[0],hits=int(g.head(k).hit.sum())) for g in ranked])
            card_rows[arm][k]=rows
            summary[arm][str(k)]=dict(cards=len(rows),picks=k*len(rows),hits=int(rows.hits.sum()),accuracy=float(rows.hits.mean()/k),perfect_cards=int((rows.hits==k).sum()))
        thresholds[arm]={}
        if arm!="agreement":
            for t in (.4,.5,.6,.7):
                g=out[out[arm]>=t]
                thresholds[arm][str(t)]=dict(picks=len(g),hits=int(g.hit.sum()),accuracy=float(g.hit.mean()) if len(g) else None,cards=int(g[["date","event"]].drop_duplicates().shape[0]))
    comparisons={}
    for arm in ("agreement","learned"):
        comparisons[arm]={}
        for k in (2,3,4,5):
            g=card_rows[arm][k];b=card_rows["raw"][k]
            pd.testing.assert_frame_equal(g[["date","event"]],b[["date","event"]])
            delta=(g.hits-b.hits).to_numpy(float)/k
            comparisons[arm][str(k)]=dict(accuracy_delta=float(delta.mean()),paired_ci95=paired_ci(g,delta))
    calibration={}
    for arm in ("raw","learned"):
        p0=out[arm].to_numpy(float);h=out.hit.to_numpy(int)
        calibration[arm]=dict(brier=float(np.square(p0-h).mean()),logloss=logloss(h,np.c_[1-p0,p0]))
    out.to_csv(a.output/"ranked_forecasts.csv",index=False,float_format="%.17g")
    report=dict(schema="WSHLX_CHRONOLOGICAL_CONFIDENCE_SELECTION_RESULT_V1",config_sha256=sha(cfg),source_forecast_sha256=man["forecast_sha256"],n=len(out),full_card_count=len(cards),all_card_count=int(out[["date","event"]].drop_duplicates().shape[0]),fixed_exact_hits=int(out.hit.sum()),summary=summary,comparisons=comparisons,thresholds=thresholds,calibration=calibration,fits=fits,forecast_sha256=sha(a.output/"ranked_forecasts.csv"),production_migrated=False,prospective_credit=0,limits=reg["limits"])
    (a.output/"manifest.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print("CHRONOLOGICAL_CONFIDENCE_SELECTION",json.dumps(report,allow_nan=False))
if __name__=="__main__":main()
