"""Direct duration-state distribution, exact half-round pushes and coherent timing markets."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning
import warnings
from audit_offseason_baseline_reproducibility import matrix,digest,order
from benchmark_offseason_grappling_count_ablation import fit,predict,scores,paired_ci,METHODS,KEY
ROOT=Path(__file__).resolve().parents[1]
JOINT=["A_KO","A_SUB","A_DEC","B_KO","B_SUB","B_DEC"]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def csv(p):return pd.read_csv(p,parse_dates=["date"],float_precision="round_trip")
def metrics(f,y,p,q):
    s,h,c=scores(y,p,q)
    cards=[g for _,g in f.assign(hit=h,confidence=c).sort_values(["date","event","confidence","fight_id"],ascending=[True,True,False,True]).groupby(["date","event"]) if 11<=len(g)<=14]
    s["top"]={str(k):dict(cards=len(cards),picks=k*len(cards),hits=int(sum(g.head(k).hit.sum() for g in cards)),perfect_cards=int(sum(g.head(k).hit.all() for g in cards))) for k in (2,3,5)}
    return s,h
def fit_c(x,y,c):
    with warnings.catch_warnings():
        warnings.simplefilter("error",ConvergenceWarning)
        return make_pipeline(SimpleImputer(strategy="median",add_indicator=True,keep_empty_features=True),
            StandardScaler(),LogisticRegression(C=c,max_iter=5000,random_state=23)).fit(x,y)
def logloss(y,p):
    return float(-np.log(np.clip(p[np.arange(len(y)),y],1e-12,1)).mean())
from collections import Counter
from refit_ufc335_research_heads import load
from wshlx_ufc.historical_data import normalize_events,txt,bout,outcome,method,col
from wshlx_ufc.opponent_grappling_shadow import integer,seconds
from wshlx_ufc.career_progression_shadow import standard_format
STATES=[f"P_R{r}_{part}" for r in range(1,6) for part in ("before_half","half_exact","after_half")]+["P_GTD"]
EPS=1e-9
def state(R,elapsed,mg):
    assert R in (3,5) and 1<=elapsed<=300*R
    if mg=="DEC" and elapsed==300*R:return 15
    r=(elapsed-1)//300
    within=elapsed-r*300
    return 3*r+(0 if within<150 else 1 if within==150 else 2)
def label_times(t,f):
    days=normalize_events(t["events"]).set_index("event").date.to_dict()
    raw={};seen=set()
    for row in t["results"].to_dict("records"):
        e,b=txt(row["EVENT"]),txt(row["BOUT"]);p=bout(b);res=outcome(row["OUTCOME"]);d=days.get(e)
        if p is None or res is None or d is None or pd.isna(d) or d.year<2001:continue
        mg=method(row["METHOD"])
        if set(res)!={"W","L"} or mg not in METHODS:continue
        fid=f"{d.date()}::{e}::{p[0]}::{p[1]}"
        assert fid not in seen,fid;seen.add(fid)
        fmt=row.get("TIME FORMAT",row.get("TIME_FORMAT",""))
        R=standard_format(fmt);rnd=integer(row["ROUND"]);sec=seconds(row["TIME"])
        status="valid";elapsed=None
        if R not in (3,5):status="nonstandard_format"
        elif rnd is None or sec is None or not 1<=rnd<=R or not 0<=sec<=300:status="invalid_round_time"
        else:
            elapsed=(rnd-1)*300+sec
            if elapsed<=0:status="nonpositive_duration"
        raw[fid]=(R,elapsed,mg,status,rnd)
    assert set(raw)==set(f.fight_id)
    truth=[];audit=Counter();byyear={}
    for r in f.iloc[::2].itertuples(index=False):
        R,elapsed,mg,status,rnd=raw[r.fight_id]
        assert mg==r.fight_method
        if status=="valid" and R!=r.scheduled_rounds:status="schedule_mismatch"
        audit[status]+=1;byyear.setdefault(str(r.date.year),Counter())[status]+=1
        if status!="valid":
            truth.append((False,-1,-1));continue
        y=state(R,elapsed,mg)
        if y==15:audit["full_decision"]+=1
        elif mg=="DEC":audit["early_decision"]+=1
        elif elapsed==R*300:audit["full_time_nondecision"]+=1
        if elapsed%300==150:audit["half_round_tie"]+=1
        if elapsed%300==0 and elapsed//300!=rnd:audit["recorded_round_elapsed_boundary_difference"]+=1
        truth.append((True,int(elapsed),y))
    tr=np.repeat(np.asarray(truth,int),2,axis=0)
    assert len(tr)==len(f)
    return tr[:,0].astype(bool),tr[:,1],tr[:,2],dict(audit),{k:dict(v) for k,v in byyear.items()}
def possible(R):return list(range(3*R))+[15]
def predict_time(model,x,R):
    cls=possible(R);q=np.full((len(x),len(cls)),EPS)
    a=model.predict_proba(x)
    for i,k in enumerate(model.classes_):q[:,cls.index(k)]=a[:,i]
    q=q/q.sum(1,keepdims=True)
    q=q.reshape(-1,2,len(cls)).mean(1)
    z=np.zeros((len(q),16));z[:,cls]=q
    return z
def tune_time(xt,yt,xv,yv,R,grid):
    assert np.array_equal(yt[::2],yt[1::2]) and np.array_equal(yv[::2],yv[1::2])
    trials={}
    for C in grid:
        h=fit_c(xt,yt,C);q=predict_time(h,xv,R)
        trials[str(C)]=dict(logloss=logloss(yv[::2],q),missing_states=sorted(set(possible(R))-set(map(int,h.classes_))))
    chosen=min(grid,key=lambda C:(trials[str(C)]["logloss"],C))
    return chosen,trials
def market_specs(R):
    cls=possible(R)
    # Every state has a known relation to the exact half-round and full-round thresholds.
    low={k:(k//3)*300+(1,150,151)[k%3] for k in cls if k!=15}
    high={k:(k//3)*300+(149,150,300)[k%3] for k in cls if k!=15}
    low[15]=high[15]=R*300
    yield "GTD","GTD", [15],[],[k for k in cls if k!=15]
    for r in range(1,R+1):
        mid=(r-1)*300+150
        over=[k for k in cls if low[k]>mid]
        push=[k for k in cls if low[k]==high[k]==mid]
        under=[k for k in cls if high[k]<mid]
        assert set(over+push+under)==set(cls)
        yield "totals",f"OVER_{r-.5:.1f}",over,push,under
    for r in range(2,R+1):
        bound=(r-1)*300
        yes=[k for k in cls if low[k]>bound]
        no=[k for k in cls if high[k]<=bound]
        assert set(yes+no)==set(cls)
        yield "round_start",f"ROUND_{r}_STARTS",yes,[],no
def state_round(q,R):
    z=np.c_[q[:,:3*R].reshape(-1,R,3).sum(2),q[:,15]]
    return z
def summarize(z):
    q=z[STATES].to_numpy(float);y=z.actual_state.to_numpy(int);R=z.scheduled_rounds.to_numpy(int)
    assert np.isfinite(q).all() and (q>=0).all() and np.allclose(q.sum(1),1)
    state_hit=q.argmax(1)==y;end_hit=np.zeros(len(z),bool);markets=[]
    for n in (3,5):
        idx=np.flatnonzero(R==n)
        if not len(idx):continue
        a=q[idx];v=y[idx];rr=state_round(a,n);target=np.where(v==15,n,v//3)
        end_hit[idx]=rr.argmax(1)==target
        assert (a[:,3*n:15]==0).all()
        for family,name,yes,push,no in market_specs(n):
            py=a[:,yes].sum(1);pp=a[:,push].sum(1);pn=a[:,no].sum(1)
            assert np.allclose(py+pp+pn,1)
            p=py/(py+pn);actual=np.isin(v,yes);valid=~np.isin(v,push)
            for j,k in enumerate(idx):
                markets.append(dict(fight_id=z.fight_id.iloc[k],date=z.date.iloc[k],event=z.event.iloc[k],scheduled_rounds=n,market=name,family=family,prob_yes=float(py[j]),prob_push=float(pp[j]),prob_no=float(pn[j]),actual=None if not valid[j] else int(actual[j]),conditional_yes=float(p[j]),hit=None if not valid[j] else int((p[j]>=.5)==actual[j])))
    markets=pd.DataFrame(markets);families={}
    def stat(f):
        valid=f[f.actual.notna()];actual=valid.actual.to_numpy(float);p=valid.conditional_yes.to_numpy(float)
        return dict(n=len(valid),pushes=len(f)-len(valid),hits=int(valid.hit.sum()),accuracy=float(valid.hit.mean()),brier=float(np.mean((p-actual)**2)),logloss=logloss(actual.astype(int),np.c_[1-p,p]))
    for name,f in markets.groupby("family"):families[name]=stat(f)
    return dict(n=len(z),state_hits=int(state_hit.sum()),state_logloss=logloss(y,q),state_brier=float(((q-np.eye(16)[y])**2).sum(1).mean()),end_round_or_gtd_hits=int(end_hit.sum()),end_round_or_gtd_accuracy=float(end_hit.mean()),families=families,markets={str(k):stat(f) for k,f in markets.groupby("market")}),end_hit.astype(int),markets
def synthetic():
    assert state(3,149,"KO_TKO")==0 and state(3,150,"SUB")==1 and state(3,151,"KO_TKO")==2
    assert state(3,300,"SUB")==2 and state(3,301,"KO_TKO")==3 and state(3,900,"DEC")==15
    assert state(3,900,"KO_TKO")==8 and state(5,1500,"DEC")==15 and state(3,450,"DEC")==4
    for R in (3,5):
        for _,_,a,b,c in market_specs(R):assert sorted(a+b+c)==sorted(possible(R))
    return True
def main():
    a=argparse.ArgumentParser()
    for k in ("dataset","matrix","baseline","nested","rates","output"):a.add_argument("--"+k,type=Path,required=True)
    a=a.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    cfg=ROOT/"research/config/2027_comprehensive_timing_distribution_v1.json";reg=read(cfg)
    rec=read(ROOT/reg["source_receipt"]);v1=read(ROOT/reg["v1_receipt"]);v3=read(ROOT/reg["nested_receipt"])
    m=read(a.matrix/"manifest.json");b=read(a.baseline/"manifest.json");b3=read(a.nested/"manifest.json")
    # Verify complete archived manifests against the logged subset and byte hashes.
    for k,v in rec["report"].items():assert m[k]==v,k
    for k,v in v1["report"].items():assert b[k]==v,k
    for k,v in v3["report"].items():assert b3[k]==v,k
    assert sha(a.nested/"forecasts.csv")==b3["forecast_sha256"]
    for k,v in m["files"].items():assert sha(a.matrix/k)==v
    assert sha(a.baseline/"forecasts.csv")==b["forecast_sha256"]
    x=csv(a.matrix/"features.csv");labels=csv(a.matrix/"labels.csv")
    pd.testing.assert_frame_equal(x[KEY],labels[KEY]);assert not x.duplicated(KEY).any()
    f=order(x.merge(labels,on=KEY,validate="one_to_one"))
    blocks=m["blocks"];base=blocks["core_numeric"];gr=blocks["grappling"];kd=blocks["knockdown"]
    rp=blocks["round_progression"]
    ss=blocks["striking_style"];sr=blocks["striking_opponent_residual"]
    assert digest(matrix(f,base+gr+kd))==b["matrix_sha256"]
    oq=blocks["opponent_quality"]
    cp=blocks["career_progression"];dv=blocks["division_history"]
    career=read(ROOT/reg["career_receipt"])["report"]
    assert digest(matrix(f,base+gr+kd+rp+ss+sr+oq))==career["prior_matrix_sha256"]
    assert digest(matrix(f,base+gr+kd+rp+ss+sr+oq+cp))==m["prior_matrix_sha256"]==career["feature_matrix_sha256"]==b3["matrix_sha256"]
    assert digest(matrix(f,base+gr+kd+rp+ss+sr+oq+cp+dv))==m["feature_matrix_sha256"]
    rr=read(ROOT/reg["rate_receipt"]);rm=read(a.rates/"manifest.json")
    for k,v in rr["report"].items():assert rm[k]==v,k
    for k,v in rm["files"].items():assert sha(a.rates/k)==v
    assert rm["prior_matrix_sha256"]==career["prior_matrix_sha256"] and rm["prior_labels_sha256"]==m["files"]["labels.csv"]
    pd.testing.assert_frame_equal(f[KEY].reset_index(drop=True),csv(a.rates/"keys.csv"))
    with np.load(a.rates/"conditional_rates.npz",allow_pickle=False) as z:
        rates_train=z["training_asof"];rates_test=z["frozen_evaluation"];ix=z["evaluation_indices"]
    assert rates_train.shape==(17196,456) and rates_test.shape==(5140,456)
    assert digest(rates_train)==rm["training_asof_sha256"] and digest(rates_test)==rm["frozen_evaluation_sha256"]
    years=f.date.dt.year.to_numpy()
    assert np.array_equal(ix,np.flatnonzero(years>=2022))
    assert len(rm["columns"])==456 and len(set(rm["columns"]))==456
    from wshlx_ufc.historical_rates import DEFAULT_SPLITS
    numeric=[i for i,k in enumerate(rm["columns"]) if any(k.startswith("cr_"+s.name+"_") and k[len("cr_"+s.name+"_"):] in ("win_ko","win_sub","win_dec","loss_ko","loss_sub","loss_dec","log_prior_bucket_n","missing_bucket") for s in DEFAULT_SPLITS)]
    assert len(numeric)==288
    assert (f.groupby("fight_id").size()==2).all() and (f.groupby("fight_id").win.sum()==1).all()
    assert len(f)==17196 and len(base)==95
    pairs=[("gr_measured_bouts","kdexp_measured_bouts"),("gr_measured_minutes","kdexp_minutes"),("gr_opp_measured_bouts","kdexp_opp_measured_bouts"),("gr_opp_measured_minutes","kdexp_opp_minutes")]
    drop=["kdexp_measured_bouts","kdexp_minutes","kdexp_opp_measured_bouts","kdexp_opp_minutes"]
    assert set(y for _,y in pairs)==set(drop)
    both=base+gr+[k for k in kd if k not in drop]
    full=both+rp+ss+sr+oq+cp
    arms={"compact_timing":(both,[]),"full_timing":(full+dv,list(range(456)))}
    assert len(both)==158 and len(full+dv)==688
    t,_=load(a.dataset,m["dataset_manifest_sha256"])
    assert synthetic()
    eligible,elapsed,truth,audit,byyear=label_times(t,f)
    assert np.array_equal(eligible[::2],eligible[1::2])
    labels_out=f.loc[eligible,KEY+["scheduled_rounds","fight_method"]].copy()
    labels_out["elapsed_seconds"]=elapsed[eligible];labels_out["actual_state"]=truth[eligible]
    labels_out.to_csv(a.output/"timing_labels.csv",index=False)
    records=[];tuning={};folds={}
    grid=reg["grid"];assert grid==[.0001,.001,.01,.1]
    sched=f.scheduled_rounds.to_numpy(int)
    with threadpool_limits(limits=1):
        for yr in reg["outer_years"]:
            inner=yr-1;tuning[str(yr)]={};folds[str(yr)]={}
            for R in (3,5):
                tr=years<yr;te=years[ix]==yr;it=years<inner;iv=years[ix]==inner
                rt=rates_train[tr];rv=rates_test[te];ri=rates_train[it];rj=rates_test[iv]
                for yy,arr,kind in ((yr,rt,"training_asof"),(yr,rv,"frozen_test"),(inner,ri,"training_asof"),(inner,rj,"frozen_test")):
                    assert digest(arr)==rm["folds"][str(yy)][kind+"_sha256"]
                ok=eligible&(sched==R);trm=tr&ok;tem=(years==yr)&ok;itm=it&ok;ivm=(years==inner)&ok
                train=f[trm];test=f[tem];ft=f[itm];fv=f[ivm]
                rt=rt[ok[tr]];rv=rv[ok[ix][te]];ri=ri[ok[it]];rj=rj[ok[ix][iv]]
                assert len(rt)==len(train) and len(rv)==len(test) and len(ri)==len(ft) and len(rj)==len(fv)
                assert ft.date.max()<fv.date.min() and fv.date.max()<test.date.min()
                for frame in (train,test,ft,fv):
                    assert np.array_equal(frame.fight_id.to_numpy()[::2],frame.fight_id.to_numpy()[1::2])
                    assert np.array_equal(frame.fighter.to_numpy()[::2],frame.opponent.to_numpy()[1::2])
                y=truth[tem][::2];yt=truth[trm];yi=truth[itm];yv=truth[ivm]
                ident=test.iloc[::2][["fight_id","date","event","fighter","opponent","scheduled_rounds"]].reset_index(drop=True)
                ident["actual_state"]=y;ident["elapsed_seconds"]=elapsed[tem][::2]
                folds[str(yr)][str(R)]=dict(train=len(train)//2,inner_train=len(ft)//2,inner_validation=len(fv)//2,test=len(y))
                tuning[str(yr)][str(R)]={}
                cls=possible(R);counts=np.array([(yt[::2]==k).sum()+1 for k in cls],float)
                z=np.zeros((len(y),16));z[:,cls]=counts/counts.sum()
                predictions={"prevalence":z}
                for name,(cols,rate_idx) in arms.items():
                    xt=np.ascontiguousarray(np.c_[matrix(train,cols),rt[:,rate_idx]],dtype=np.float64)
                    xv=np.ascontiguousarray(np.c_[matrix(test,cols),rv[:,rate_idx]],dtype=np.float64)
                    xi=np.ascontiguousarray(np.c_[matrix(ft,cols),ri[:,rate_idx]],dtype=np.float64)
                    xj=np.ascontiguousarray(np.c_[matrix(fv,cols),rj[:,rate_idx]],dtype=np.float64)
                    C,losses=tune_time(xi,yi,xj,yv,R,grid)
                    model=fit_c(xt,yt,C);q=predict_time(model,xv,R)
                    tuning[str(yr)][str(R)][name]=dict(C=C,trial_losses=losses,missing_states=sorted(set(cls)-set(map(int,model.classes_))))
                    rev=np.arange(len(xv)).reshape(-1,2)[:,::-1].ravel()
                    np.testing.assert_allclose(q,predict_time(model,xv[rev],R),atol=1e-12)
                    predictions[name]=q
                for name,q in predictions.items():
                    zz=ident.copy();zz["arm"]=name;zz[STATES]=q;records.append(zz)
                print("TIMING_FOLD",yr,R,folds[str(yr)][str(R)],flush=True)
    rows=pd.concat(records,ignore_index=True).sort_values(["arm","date","fight_id"]).reset_index(drop=True)
    summary={};hits={};parts=[];formats={};base=None
    keys=["fight_id","date","event","fighter","opponent","scheduled_rounds","actual_state","elapsed_seconds"]
    for name,z in rows.groupby("arm"):
        z=z.reset_index(drop=True)
        if base is None:base=z[keys].copy()
        pd.testing.assert_frame_equal(base,z[keys])
        summary[name],hits[name],market=summarize(z);market["arm"]=name;parts.append(market)
        formats[name]={str(R):summarize(v.reset_index(drop=True))[0] for R,v in z.groupby("scheduled_rounds")}
    assert len(base)==int((eligible&(years>=2023)).sum()//2)
    comparisons={}
    for name,ref in (("compact_timing","prevalence"),("full_timing","compact_timing"),("full_timing","prevalence")):
        a0,b0=summary[name],summary[ref]
        comparisons[name+"_vs_"+ref]=dict(end_round_or_gtd_accuracy_gain=a0["end_round_or_gtd_accuracy"]-b0["end_round_or_gtd_accuracy"],paired_ci95=paired_ci(base,hits[name]-hits[ref]),state_logloss_delta=a0["state_logloss"]-b0["state_logloss"],state_brier_delta=a0["state_brier"]-b0["state_brier"])
    rows.to_csv(a.output/"forecasts.csv",index=False,float_format="%.17g")
    pd.concat(parts,ignore_index=True).to_csv(a.output/"market_forecasts.csv",index=False,float_format="%.17g")
    report=dict(schema="WSHLX_COMPREHENSIVE_TIMING_DISTRIBUTION_RESULT_V1",config_sha256=sha(cfg),matrix_sha256=m["feature_matrix_sha256"],n=len(base),label_audit=audit,label_audit_byyear=byyear,folds=folds,feature_counts={k:len(v[0])+len(v[1]) for k,v in arms.items()},summary=summary,comparisons=comparisons,format_scores=formats,tuning=tuning,files={k:sha(a.output/k) for k in ("forecasts.csv","market_forecasts.csv","timing_labels.csv")},monte_carlo_used=False,production_migrated=False,prospective_credit=0,limits=reg["limits"])
    (a.output/"manifest.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print("COMPREHENSIVE_TIMING",json.dumps({k:v for k,v in report.items() if k not in ("format_scores","tuning","label_audit_byyear")},allow_nan=False))
if __name__=="__main__":main()
