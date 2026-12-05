"""Chronological OOF probability calibration experiment; research only.
Fit through 2021; evaluate fixed 2022-2026 split. Historical reconstruction,
not fresh prospective evidence or a calibrated lower confidence bound.
"""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit,logsumexp
from wshlx_ufc.unified_ensemble import binary_logit_pool,multiclass_log_pool
ROOT=Path(__file__).resolve().parents[1]
DIR=ROOT/"data/unified/historical_oof"
KEYS=("A_KO","A_SUB","A_DEC","B_KO","B_SUB","B_DEC")
GRID=np.linspace(.5,4.,141)
EPS=1e-7
def logit(p):
    p=np.clip(p,EPS,1-EPS)
    return np.log(p/(1-p))
def b_loss(y,p):
    p=np.clip(p,EPS,1-EPS)
    return -(y*np.log(p)+(1-y)*np.log1p(-p))
def b_fit(y,p,w=None,offset=False):
    z=logit(p);w=np.ones(len(y)) if w is None else w
    if offset:
        def objective(v):return np.average(b_loss(y,expit(z/np.exp(v[0])+v[1])),weights=w)+.001*v[1]**2
        opt=minimize(objective,[0.,0.],bounds=[(np.log(.5),np.log(4.)),(-2,2)],method="L-BFGS-B")
        if not opt.success:raise ValueError(opt.message)
        return [float(np.exp(opt.x[0])),float(opt.x[1])]
    losses=[np.average(b_loss(y,expit(z/t)),weights=w) for t in GRID]
    return [float(GRID[np.argmin(losses)]),0.]
def b_apply(p,fit):return expit(logit(p)/fit[0]+fit[1])
def bins(y,p,edges=(0,.2,.4,.6,.8,1.000001)):
    out=[]
    for lo,hi in zip(edges,edges[1:]):
        ix=(p>=lo)&(p<hi)
        if ix.any():out.append(dict(lo=lo,hi=min(hi,1),n=int(ix.sum()),mean_p=float(p[ix].mean()),observed=float(y[ix].mean())))
    return out
def binary(y,p):
    return dict(n=len(y),accuracy=float(np.mean((p>=.5)==y)),log_loss=float(b_loss(y,p).mean()),brier=float(np.mean((p-y)**2)),reliability=bins(y,p))
def six_metrics(y,q,side,frame):
    n=len(y);i=np.arange(n);actual=y%3
    own=q.reshape(-1,2,3)[i,side]
    exact=side*3+own.argmax(1);hit=exact==y
    method=q.reshape(-1,2,3).sum(1).argmax(1)
    own_dc=own.sum(1)-own.min(1);dc_hit=(side==y//3)&(own.argmin(1)!=actual)
    result=dict(n=n,log_loss=float(-np.log(np.clip(q[i,y],EPS,1)).mean()),brier=float(np.mean(np.sum((q-np.eye(6)[y])**2,1))),
        global_exact_accuracy=float(np.mean(q.argmax(1)==y)),own_winner_exact_accuracy=float(hit.mean()),method_accuracy=float(np.mean(method==actual)),
        method_recall={m:float(np.mean(method[actual==k]==k)) for k,m in enumerate(("KO","SUB","DEC"))},
        method_calls={m:int(np.sum(method==k)) for k,m in enumerate(("KO","SUB","DEC"))},
        double_chance_accuracy=float(dc_hit.mean()),double_chance_reliability=bins(dc_hit,own_dc),exact_reliability=bins(hit,q[i,exact]),
        method_reliability={m:bins(actual==k,q[:,k]+q[:,k+3]) for k,m in enumerate(("KO","SUB","DEC"))})
    f=frame[["event","date","fight_key"]].copy().reset_index(drop=True)
    f["hit"]=hit;f["p"]=q[i,exact]
    cards=[g for _,g in f.groupby(["date","event"]) if 11<=len(g)<=14]
    result["cards"]=len(cards)
    for k in (2,3,5):
        selected=[g.sort_values(["p","fight_key"],ascending=[False,True]).head(k) for g in cards]
        result[f"top{k}"]={"hits":int(sum(g.hit.sum() for g in selected)),"picks":len(cards)*k,"perfect_cards":int(sum(g.hit.all() for g in selected))}
    return result
def six_temp(q,t):
    z=np.log(np.clip(q,EPS,1))/t
    return np.exp(z-logsumexp(z,axis=1,keepdims=True))
def factor(q):
    v=q.reshape(-1,2,3);mass=v.sum(2)
    c=v/np.maximum(mass[:,:,None],EPS)
    finish=c[:,:,:2].sum(2)
    sub=c[:,:,1]/np.maximum(finish,EPS)
    return mass[:,0],finish,sub
def fit_hierarchy(q,y):
    p,f,s=factor(q);i=np.arange(len(y));side=y//3;method=y%3
    fin=method!=2
    return [b_fit(side==0,p),b_fit(fin,f[i,side],offset=True),b_fit(method[fin]==1,s[i[fin],side[fin]],offset=True)]
def apply_hierarchy(q,fit):
    p,f,s=factor(q);p=b_apply(p,fit[0]);f=b_apply(f,fit[1]);s=b_apply(s,fit[2])
    m=np.stack([f*(1-s),f*s,1-f],axis=2)
    return (m*np.stack([p,1-p],axis=1)[:,:,None]).reshape(-1,6)
def check(df,key,expected):
    assert len(df)==expected and not df.duplicated(key).any()
    assert (pd.to_datetime(df.date).dt.year==df.year).all()
def main():
    paths={k:DIR/(k+"_oof.csv") for k in ("winner","method","timing")}
    w,m,t=(pd.read_csv(paths[k]) for k in paths)
    check(w,["fight_key"],7935);check(m,["fight_key"],7935);check(t,["fight_key","market"],41103)
    assert set(w.fight_key)==set(m.fight_key)==set(t.fight_key)
    m=m.set_index("fight_key").loc[w.fight_key].reset_index()
    assert (w.actual_a_win.to_numpy()==(m.actual_joint_class.to_numpy()<3)).all()
    assert (w.a.to_numpy()==m.a.to_numpy()).all() and (w.b.to_numpy()==m.b.to_numpy()).all()
    report=dict(schema="WSHLX_OOF_CHRONOLOGICAL_CALIBRATION_V1",research_only=True,prospective_fights=0,fit_through=2021,test_years=list(range(2022,2027)),source_sha256={k:hashlib.sha256(p.read_bytes()).hexdigest() for k,p in paths.items()},models={})
    tr=w.year.to_numpy()<=2021;te=~tr
    assert (tr.sum(),te.sum())==(5456,2479)
    tt=t.year.to_numpy()<=2021
    wy=w.actual_a_win.to_numpy();my=m.actual_joint_class.to_numpy(int);ty=t.actual.to_numpy()
    wp=[w[k+"_p_a"].to_numpy() for k in ("current","historical")]
    mq=[m[[k+"_"+s for s in KEYS]].to_numpy() for k in ("current","historical")]
    tp=[t[k+"_probability"].to_numpy() for k in ("current","historical")]
    wp.append(binary_logit_pool(*wp,.3));mq.append(multiclass_log_pool(*mq,.375));tp.append(binary_logit_pool(*tp,.75))
    for name,p,q,h in zip(("current_style","historical","unified"),wp,mq,tp,strict=True):
        assert np.isfinite(q).all() and np.allclose(q.sum(1),1)
        assert np.isfinite(p).all() and np.isfinite(h).all()
        wt=b_fit(wy[tr],p[tr]);wcal=b_apply(p,wt)
        assert np.array_equal(wcal>=.5,p>=.5)
        st=float(min(GRID,key=lambda z:-np.log(np.clip(six_temp(q[tr],z)[np.arange(tr.sum()),my[tr]],EPS,1)).mean()))
        ht=fit_hierarchy(q[tr],my[tr])
        qs=[q,six_temp(q,st),apply_hierarchy(q,ht)]
        # Own winner remains the frozen winner head for all method comparisons.
        side=(p<.5).astype(int)
        weights=1/t.loc[tt].groupby("fight_key")["fight_key"].transform("size").to_numpy()
        tf=b_fit(ty[tt],h[tt],weights);hc=b_apply(h,tf)
        result=dict(winner_fit=wt,winner_raw=binary(wy[te],p[te]),winner_calibrated=binary(wy[te],wcal[te]),six_temperature=st,hierarchical_fit=ht,timing_fit=tf,
            six={label:six_metrics(my[te],v[te],side[te],m.loc[te]) for label,v in zip(("raw","temperature","hierarchical"),qs)},
            timing={})
        for k in sorted(t.market.unique()):
            ix=(~tt)&(t.market.to_numpy()==k)
            result["timing"][k]={"raw":binary(ty[ix],h[ix]),"calibrated":binary(ty[ix],hc[ix])}
        result["yearly"]={}
        for year in range(2022,2027):
            ix=w.year.to_numpy()==year
            result["yearly"][str(year)]={label:{"n":int(ix.sum()),"log_loss":float(-np.log(np.clip(v[ix][np.arange(ix.sum()),my[ix]],EPS,1)).mean()),"exact_accuracy":float(np.mean((side[ix]*3+v[ix].reshape(-1,2,3)[np.arange(ix.sum()),side[ix]].argmax(1))==my[ix]))} for label,v in zip(("raw","temperature","hierarchical"),qs)}
        report["models"][name]=result
    out=Path("calibration_oof_report.json")
    with out.open("x") as f:json.dump(report,f,indent=2,allow_nan=False)
    for n,r in report["models"].items():
        print("CALIBRATION_RESULT",json.dumps({"model":n,"winner_raw":r["winner_raw"]["log_loss"],"winner_cal":r["winner_calibrated"]["log_loss"],"six":{k:{x:v[x] for x in ("log_loss","own_winner_exact_accuracy","method_recall","double_chance_accuracy","top2","top5")} for k,v in r["six"].items()},"timing_GTD_raw":r["timing"]["GTD_YES"]["raw"]["log_loss"],"timing_GTD_cal":r["timing"]["GTD_YES"]["calibrated"]["log_loss"]}))
if __name__=="__main__":main()
