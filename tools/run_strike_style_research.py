"""Matched Strike Style prospective sidecar; no official model or wager changes."""
import argparse,hashlib,json,sqlite3,subprocess
from datetime import date,datetime,timezone
from pathlib import Path
import joblib,numpy as np,sklearn
from run_recovered_core_research import registration,load,require,REG,sha,gate,resolve,ROOT
from wshlx_ufc.prefight_finish_resistance import _load_records,build_from_records
from wshlx_ufc.prefight_opponent_quality import build_historical_opponent_quality
from wshlx_ufc.historical_feature_matrix import RESISTANCE,QUALITY
from wshlx_ufc.finish_v1_research import method_features
from wshlx_ufc.round_method_v10 import read_rounds,build_round_history,features as round_features
from wshlx_ufc.timing_round_history_research import schedules,build as timing_build
from wshlx_ufc.strike_position_style import parse_rows,build as style_build,N
from wshlx_ufc.competing_risk_timing import mirror
from wshlx_ufc.factorized_joint_timing import predict as linear_predict
from benchmark_strike_style_joint import extra_predict,six_mass
from wshlx_ufc.joint_coherence_shadow import JOINT_KEYS
from wshlx_ufc.models import fighter_double_chance
from wshlx_ufc.simulation import simulate_joint_outcomes
REFIT=ROOT/"reports/model_health/2026-12-09_STRIKE_STYLE_REFIT_VERIFIED.json"
QUERY="__PREFIGHT_QUERY_NO_RESULTS__"
def registered_models(root,r):
    p=json.loads(REFIT.read_text());m=json.loads((root/"manifest.json").read_text())
    require(p["run_id"]==48423462703 and m["schema"]=="WSHLX_STRIKE_STYLE_DEC05_REFIT_V1" and m["registration_sha256"]==sha(REG),"Refit registration")
    for k in ("history_through","training_fights","C","artifact_hashes","feature_dimensions","sklearn_version","numpy_version"):
        require(m[k]==p["report"][k],"Refit drift: "+k)
    require(m["audit"]["source_hashes"]==r["dataset_hashes"] and m["C"]==.005 and m["training_fights"]==2999,"Refit source drift")
    require(sklearn.__version__==m["sklearn_version"] and np.__version__==m["numpy_version"],"Runtime version mismatch")
    for k,h in m["artifact_hashes"].items():require(sha(root/k)==h,"Artifact hash: "+k)
    models={k:joblib.load(root/(k+".joblib")) for k in ("linear_joint","strike_style_joint")}
    for k,v in models.items():require(v[-1].n_features_in_==m["feature_dimensions"][k] and np.array_equal(v[-1].classes_,np.arange(6)),"Head dimension")
    priors={int(k):np.asarray(v,float) for k,v in json.loads((root/"timing_priors.json").read_text()).items()}
    require(set(priors)=={900,1500} and all(v.shape==(2,k//150) and np.isfinite(v).all() and (v>0).all() and np.allclose(v.sum(1),1) for k,v in priors.items()),"Timing prior")
    return models,priors,m
def query_features(root,day,pairs):
    base=_load_records(root,date(2026,12,6))
    require(len(base)==8910 and max(r["date"] for r in base)==date(2026,12,5) and all(r["date"]<date.fromisoformat(day) for r in base),"History cutoff")
    kwargs=dict(query_date=day,query_bouts=pairs)
    rs,_=build_from_records(base,as_of_exclusive=day,query_bouts=pairs)
    qs=build_historical_opponent_quality([dict(date=r["date"].isoformat(),event=r["event"],a=r["a"],b=r["b"],outcome="/".join(r["result"])) for r in base],**kwargs)
    rl,_=build_round_history(base,read_rounds(root)[0],**kwargs)
    tl,_=timing_build(base,schedules(root),**kwargs)
    sl,_=style_build(base,parse_rows(root/"ufc_fight_stats.csv"),**kwargs)
    rs=[x for x in rs if x.get("query_only")];qs=[x for x in qs if x.get("query_only")]
    require(len(rs)==len(qs)==len(pairs),"Query count")
    out=[]
    for (a,b),x,y in zip(pairs,rs,qs,strict=True):
        require((x["a"],x["b"])==(y["a"],y["b"])==(a,b),"Query orientation")
        f=dict(event_date=day,event=QUERY,feature_as_of_exclusive=day,fighter_a=a,fighter_b=b)
        for fields,row in ((RESISTANCE,x),(QUALITY,y)):
            for k in fields:
                for side in ("a","b"):f[side+"_"+k]=row[side+"_pre"][k]
        for side in ("a","b"):require(f[side+"_prior_ufc_bouts"]==f[side+"_ufc_prior_bouts"],"History count mismatch")
        k=(day,QUERY,*sorted((a,b)))
        u,v,va,vb=tl[k];i,j,za,zb=sl[k]
        require((u,v)==(i,j)==(a,b),"Snapshot identity")
        z=np.r_[za,zb];x=np.r_[method_features(f,"a"),method_features(f,"b"),round_features(f,"a",rl),va,vb]
        require(x.shape==(158,) and z.shape==(2*N,) and np.isfinite(x).all() and np.isfinite(z).all(),"Query vector")
        out.append((x,z))
    return out
def infer(models,priors,features,rounds,index):
    x,z=features;s=rounds*300;out={}
    for name,m in models.items():
        if name=="linear_joint":
            sv,rr,t=linear_predict(m,priors,x,s)
            sv2,rr2,t2=linear_predict(m,priors,mirror(x),s)
        else:
            sv,rr,t=extra_predict(m,priors,x,z,s)
            sv2,rr2,t2=extra_predict(m,priors,mirror(x),np.r_[z[N:],z[:N]],s)
        np.testing.assert_allclose(sv,sv2,atol=1e-12,rtol=0)
        np.testing.assert_allclose(rr,rr2[:,[2,3,0,1]],atol=1e-12,rtol=0)
        np.testing.assert_allclose(t,t2[::-1],atol=1e-12,rtol=0)
        q=six_mass(rr,t);p=float(q[:3].sum());j=dict(zip(JOINT_KEYS,map(float,q)))
        require(np.isclose(q.sum(),1) and (q>=0).all(),"Joint probability mass")
        out[name]=dict(p_a=p,six_joint=j,double_chance=fighter_double_chance(j),joint_simulation_10000=simulate_joint_outcomes(j,trials=10000,seed=604+index),survival_150s=sv.tolist(),round_causes_AKO_ASUB_BKO_BSUB=rr.tolist(),decision_A_B=t.tolist(),gtd=float(t.sum()))
    return out
def main():
    p=argparse.ArgumentParser()
    for k in ("dataset","heads","db","lineup","output"):p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args();now=datetime.now(timezone.utc);r=registration()
    require(not a.output.exists() and not a.output.resolve().is_relative_to(ROOT),"Exclusive external output required")
    require(not subprocess.check_output(["git","status","--porcelain","--untracked-files=no"],cwd=ROOT,text=True).strip(),"Tracked source drift")
    raw=a.lineup.read_bytes();d=json.loads(raw);first=gate(d,now,r["history_through"])
    t,h=load(a.dataset,r["dataset_hashes"]["ufc_fight_stats.csv"]);require(h==r["dataset_hashes"] and sha(a.db)==r["identity_db"]["sha256"],"Source digest")
    con=sqlite3.connect(a.db.resolve().as_uri()+"?mode=ro",uri=True)
    try:ids=resolve(t,d["fights"],con)
    finally:con.close()
    pairs=[tuple(z["source_name"] for z in pair) for pair in ids]
    m,priors,manifest=registered_models(a.heads,r)
    ff=query_features(a.dataset,d["event_date"],pairs)
    fights=[dict(fight_no=i,identities=pair,scheduled_rounds=f["scheduled_rounds"],models=infer(m,priors,v,f["scheduled_rounds"],i)) for i,(pair,v,f) in enumerate(zip(ids,ff,d["fights"],strict=True),1)]
    created=datetime.now(timezone.utc);require(now<=created<first,"Event started during inference")
    report=dict(schema="WSHLX_STRIKE_STYLE_PROSPECTIVE_V1",run_kind="PROSPECTIVE_RESEARCH",event=d["event"],event_date=d["event_date"],first_fight_utc=first.isoformat(),generated_at_utc=created.isoformat(),lineup_sha256=hashlib.sha256(raw).hexdigest(),registration_sha256=sha(REG),refit_evidence_sha256=sha(REFIT),runner_commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),model_hashes=manifest["artifact_hashes"],dataset_hashes=h,history_through=r["history_through"],fights=fights,research_only=True,odds_used=False,bet_authorized=False,production_migrated=False,external_publication_verified=False)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    require(datetime.now(timezone.utc)<first,"Event started before output")
    with a.output.open("x") as fp:json.dump(report,fp,indent=2,allow_nan=False)
if __name__=="__main__":main()
