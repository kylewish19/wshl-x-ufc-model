"""Preregistered knockdown head-exposure ablation; retrospective screening only."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from refit_ufc335_research_heads import load
from wshlx_ufc.historical_strict_day_shadow import build_strict_day_perspective_rows
from wshlx_ufc.historical_data import METRICS
from audit_offseason_kd_head_exposure import build
ROOT=Path(__file__).resolve().parents[1]
METHODS=("KO_TKO","SUB","DEC")
KEY=["fight_id","fighter","date"]
def fit(x,y):
    return make_pipeline(SimpleImputer(strategy="median",add_indicator=True,keep_empty_features=True),
        StandardScaler(),LogisticRegression(C=.2,max_iter=3000,random_state=23)).fit(x,y)
def predict(model,x,classes):
    return model.predict_proba(x)[:,[list(model[-1].classes_).index(c) for c in classes]]
def scores(y,p,q):
    i=np.arange(len(y));side=(p<.5).astype(int);m=q.reshape(-1,2,3)[i,side]
    pick=side*3+m.argmax(1);exact=pick==y
    dc=(side==y//3)&(m.argmin(1)!=y%3)
    b=y<3;ll=-np.log(np.clip(q[i,y],1e-12,1));br=((q-np.eye(6)[y])**2).sum(1)
    winll=-np.log(np.clip(np.where(b,p,1-p),1e-12,1))
    marg=q[:,:3]+q[:,3:];mp=marg.argmax(1)
    out=dict(n=len(y),exact_hits=int(exact.sum()),accuracy=float(exact.mean()),logloss=float(ll.mean()),brier=float(br.mean()),winner_hits=int((side==y//3).sum()),winner_logloss=float(winll.mean()),dc_hits=int(dc.sum()),method_hits=int((mp==y%3).sum()),methods={})
    for k,name in enumerate(METHODS):
        a=y%3==k;pr=mp==k
        out["methods"][name]=dict(actual=int(a.sum()),predicted=int(pr.sum()),recall=float((mp[a]==k).mean()) if a.any() else None,precision=float(a[pr].mean()) if pr.any() else None,exact_hits=int(exact[a].sum()),exact_recall=float(exact[a].mean()) if a.any() else None)
    return out,exact.astype(int),q[i,pick]
def paired_ci(df,delta):
    # sample entire events within each year, preserving within-event dependence
    z=df[["date","event"]].copy();z["year"]=pd.to_datetime(z.date).dt.year;z["delta"]=delta
    g=z.groupby(["year","date","event"]).delta.agg(["sum","count"]).reset_index()
    rng=np.random.default_rng(20271215);num=np.zeros(2000);den=np.zeros(2000)
    for _,a in g.groupby("year"):
        x=a[["sum","count"]].to_numpy();ids=rng.integers(0,len(x),(2000,len(x)))
        b=x[ids].sum(1);num+=b[:,0];den+=b[:,1]
    return list(map(float,np.quantile(num/den,[.025,.975])))
def main():
    ap=argparse.ArgumentParser()
    for k in ("dataset","output"):ap.add_argument("--"+k,type=Path,required=True)
    a=ap.parse_args();assert not a.output.exists()
    reg=json.loads((ROOT/"research/config/2027_knockdown_head_exposure_ablation_v1.json").read_text())
    receipt=json.loads((ROOT/"reports/model_health/2026-12-15_UFC335_REFERENCE_HEADS_VERIFIED.json").read_text())
    t,_=load(a.dataset,receipt["dataset_manifest_sha256"])
    f=build_strict_day_perspective_rows(t["events"],t["results"],t["stats"],t["fighters"])
    f=f[(f.date.dt.year>=2001)&f.fight_method.isin(METHODS)].copy()
    g,coverage=build(t)
    own=["measured_bouts","kd_for","head_for","sig_for","kd_against","head_against","sig_against","minutes","kd_per15","kd_absorbed_per15","kd_per100_sig","kd_absorbed_per100_sig","kd_per100_head","kd_absorbed_per100_head"]
    assert len(g)==17196 and not g.duplicated(KEY).any()
    g=g.drop(columns=["opp_measured_bouts"])
    g=g.rename(columns={k:"kdexp_"+k for k in own})
    opp=g.drop(columns=["fighter"]).copy()
    # Match each row to its actual opponent through the independently rebuilt base.
    pairs=f[KEY+["opponent"]].merge(g,on=KEY,validate="one_to_one")
    opp=pairs.drop(columns=["fighter"]).rename(columns={"opponent":"fighter",**{"kdexp_"+k:"kdexp_opp_"+k for k in own}})
    g=g.merge(opp,on=KEY,validate="one_to_one")
    f=f.merge(g,on=KEY,how="outer",validate="one_to_one",indicator=True)
    assert (f._merge=="both").all() and len(f)==17196
    base=[k for m in METRICS for k in (m,"opp_"+m,m+"_diff")]+["sig_str_diff","sig_str_diff_diff","scheduled_rounds","title_fight","rematch_number"]
    assert len(base)==len(set(base)) and set(base)<=set(f)
    fields=[k for k in g if k.startswith("kdexp_")]
    adj=[k for k in fields if k.endswith("per100_head")];raw=[k for k in fields if k not in adj]
    assert len(fields)==28 and len(adj)==4
    arms={"base_linear":base,"raw_exposure":base+raw,"head_adjusted":base+raw+adj}
    assert all(np.isfinite(f[k].dropna().to_numpy(float)).all() for k in set(arms["head_adjusted"]))
    f=f.sort_values(["date","fight_id","fighter"]).reset_index(drop=True)
    assert (f.groupby("fight_id").size()==2).all() and (f.groupby("fight_id").win.sum()==1).all()
    all_truth=[];all_p=[];frames=[];results={k:[] for k in arms};yearly={}
    for year in range(2022,2027):
        train=f[f.date.dt.year<year];test=f[f.date.dt.year==year].copy()
        assert train.date.max()<test.date.min() and len(test)%2==0
        assert np.all(test.fight_id.to_numpy()[::2]==test.fight_id.to_numpy()[1::2])
        assert np.all(test.fighter.to_numpy()[::2]==test.opponent.to_numpy()[1::2])
        w=fit(train[base],train.win)
        wp=predict(w,test[base],[0,1])[:,1].reshape(-1,2)
        p=(wp[:,0]+1-wp[:,1])/2
        y=(1-test.win.to_numpy()[::2])*3+np.array([METHODS.index(v) for v in test.fight_method.to_numpy()[::2]])
        y=y.astype(int);all_truth.extend(y);all_p.extend(p);frames.append(test.iloc[::2][["fight_id","date","event"]])
        winners=train[train.win==1]
        yearly[str(year)]={"train_fights":len(train)//2,"test_fights":len(y),"arms":{}}
        for name,cols in arms.items():
            model=fit(winners[cols],winners.fight_method)
            m=predict(model,test[cols],list(METHODS)).reshape(-1,2,3)
            q=np.c_[p[:,None]*m[:,0],(1-p[:,None])*m[:,1]]
            assert np.allclose(q.sum(1),1) and np.allclose(q[:,:3].sum(1),p)
            results[name].append(q)
            yearly[str(year)]["arms"][name]=scores(y,p,q)[0]
        print("KD_HEAD_YEAR",year,json.dumps(yearly[str(year)],allow_nan=False),flush=True)
    y=np.array(all_truth);p=np.array(all_p);f=pd.concat(frames,ignore_index=True)
    assert len(y)==2570 and not f.fight_id.duplicated().any()
    summary={};hits={}
    for name,items in results.items():
        summary[name],hits[name],confidence=scores(y,p,np.concatenate(items))
        s=f.assign(hit=hits[name],confidence=confidence).sort_values(["date","event","confidence","fight_id"],ascending=[True,True,False,True])
        cards=[x for _,x in s.groupby(["date","event"]) if 11<=len(x)<=14]
        summary[name]["top"]={str(k):dict(cards=len(cards),picks=k*len(cards),hits=int(sum(x.head(k).hit.sum() for x in cards)),perfect_cards=int(sum(x.head(k).hit.all() for x in cards))) for k in (2,3,5)}
    comparisons={}
    c=summary["head_adjusted"]
    for name in ("base_linear","raw_exposure"):
        b=summary[name];ci=paired_ci(f,hits["head_adjusted"]-hits[name]);gain=c["accuracy"]-b["accuracy"]
        checks=dict(exact_gain=gain>=.01,paired_lower=ci[0]>0,logloss=c["logloss"]<=b["logloss"],brier=c["brier"]<=b["brier"],winner_accuracy=c["winner_hits"]>=b["winner_hits"]-.01*len(y),winner_logloss=c["winner_logloss"]<=b["winner_logloss"]+.005,sub_recall=c["methods"]["SUB"]["exact_recall"]>=b["methods"]["SUB"]["exact_recall"]-.01,double_chance=c["dc_hits"]>=b["dc_hits"]-.01*len(y))
        comparisons[name]=dict(exact_gain=gain,paired_ci95=ci,logloss_delta=c["logloss"]-b["logloss"],brier_delta=c["brier"]-b["brier"],checks=checks,passed=all(checks.values()))
    report=dict(schema="WSHLX_KD_HEAD_EXPOSURE_ABLATION_RESULT_V1",registered_config_sha256=hashlib.sha256((ROOT/"research/config/2027_knockdown_head_exposure_ablation_v1.json").read_bytes()).hexdigest(),dataset_manifest_sha256=receipt["dataset_manifest_sha256"],source_coverage=coverage,feature_counts={k:len(v) for k,v in arms.items()},n=len(y),summary=summary,comparisons=comparisons,yearly=yearly,screen_passed=all(x["passed"] for x in comparisons.values()),production_migrated=False,prospective_credit=0,limitations="Retrospective matched linear feature screen, not native-model superiority; no odds, no tuning, same winner across all arms. Historical profile snapshots not independently time-authenticated.")
    with a.output.open("x") as h:json.dump(report,h,indent=2,allow_nan=False)
    print("KD_HEAD_ABLATION",json.dumps({k:v for k,v in report.items() if k!="yearly"},allow_nan=False))
if __name__=="__main__":main()
