"""Append existing striking style/residual research features to V2. No fitting."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from refit_ufc335_research_heads import load,FILES
from audit_offseason_baseline_reproducibility import matrix,digest,order
from build_offseason_comprehensive_matrix import merge,KEY
from wshlx_ufc.historical_data import normalize_events,txt,bout,outcome,method,rounds
from wshlx_ufc.opponent_grappling_shadow import integer,seconds
from wshlx_ufc import strike_position_style as style
from wshlx_ufc import strike_opponent_residuals as residual
ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def records(t):
    days=normalize_events(t["events"]).set_index("event").date.to_dict()
    out=[]
    for r in t["results"].to_dict("records"):
        e,b=txt(r["EVENT"]),txt(r["BOUT"]);p=bout(b);res=outcome(r["OUTCOME"]);d=days.get(e)
        if p is None or res is None or d is None or pd.isna(d) or d.year<2001:continue
        R=integer(r["ROUND"]);sec=seconds(r["TIME"]);s=rounds(r.get("TIME FORMAT",r.get("TIME_FORMAT","")),r["WEIGHTCLASS"])
        valid=R is not None and s in (3,5) and 1<=R<=s and sec is not None and 0<=sec<=300
        elapsed=(R-1)*300+sec if valid else 0
        out.append(dict(date=d.date(),event=e,a=p[0],b=p[1],elapsed_seconds=elapsed,round_format_mismatch=not valid))
    return out
def names():
    st=["log_bouts","log_exposure15"]
    for cat in style.CATS:
        for role in ("own","faced"):
            st.extend([f"{cat.lower()}_{role}_log_attempt_rate",f"{cat.lower()}_{role}_accuracy"])
    for cat in ("nonsig_landed","reversals"):
        for role in ("own","faced"):st.append(f"{cat}_{role}_log_rate")
    re=["log_adjusted_bouts","log_adjusted_exposure15"]
    for metric in ("volume_residual","accuracy_residual","log_attempts"):
        for role in ("own","faced"):
            for cat in style.CATS:re.append(f"{cat.lower()}_{role}_{metric}")
    assert len(st)==30 and len(re)==38
    return st,re
def synthetic():
    from datetime import date
    def row(day,event,opp):return dict(date=date(2020,1,day),event=event,a="A",b=opp,elapsed_seconds=300)
    rec=[row(1,"one","B"),row(1,"two","C"),row(2,"three","B"),row(3,"four","B")]
    def raw(r,changed=False):
        z={"SIG.STR.":(6,12),"TOTAL STR.":(6,12),"HEAD":(6,12),"BODY":(0,0),"LEG":(0,0),"DISTANCE":(6,12),"CLINCH":(0,0),"GROUND":(0,0),"rev":0}
        if changed:z={**z,"SIG.STR.":(8,12),"TOTAL STR.":(8,12),"HEAD":(8,12),"DISTANCE":(8,12)}
        return [(1,z)]
    rows={(r["event"],*sorted((r["a"],r["b"])),n):raw(r) for r in rec for n in (r["a"],r["b"])}
    change={**rows,("three","A","B","A"):raw(rec[2],True)}
    for builder in (style.build,residual.build):
        x,_=builder(rec,rows);y,_=builder(rec[::-1],rows);z,_=builder(rec,change)
        assert x.keys()==y.keys()==z.keys()
        for k in x:
            for i in (2,3):np.testing.assert_array_equal(x[k][i],y[k][i])
            if k[0]<="2020-01-02":
                for i in (2,3):np.testing.assert_array_equal(x[k][i],z[k][i])
        assert not np.array_equal(x[("2020-01-03","four","A","B")][2],z[("2020-01-03","four","A","B")][2])
    return True
def main():
    p=argparse.ArgumentParser()
    for k in ("dataset","matrix","output"):p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    cfg=ROOT/"research/config/2027_comprehensive_striking_matrix_v3.json";reg=read(cfg)
    receipt=read(ROOT/reg["previous_matrix"]);m=read(a.matrix/"manifest.json")
    for k,v in receipt["report"].items():assert m[k]==v,k
    for k,v in m["files"].items():assert sha(a.matrix/k)==v
    t,_=load(a.dataset,m["dataset_manifest_sha256"])
    assert synthetic()
    rec=records(t);raw=style.parse_rows(a.dataset/FILES["stats"])
    st,sc=style.build(rec,raw);re,rc=residual.build(rec,raw)
    assert st.keys()==re.keys()
    f=pd.read_csv(a.matrix/"features.csv",parse_dates=["date"],float_precision="round_trip")
    labels=pd.read_csv(a.matrix/"labels.csv",parse_dates=["date"])
    pd.testing.assert_frame_equal(f[KEY],labels[KEY])
    prior=sum(m["blocks"].values(),[])
    assert digest(matrix(f,prior))==m["feature_matrix_sha256"]
    names_st,names_re=names()
    out=[]
    for r in labels.itertuples(index=False):
        k=(r.date.date().isoformat(),r.event,*sorted((r.fighter,r.opponent)))
        row=dict(fight_id=r.fight_id,fighter=r.fighter,date=r.date)
        for lookup,cols,prefix in ((st,names_st,"ss_"),(re,names_re,"sr_")):
            a0,b0,u,v=lookup[k];assert {a0,b0}=={r.fighter,r.opponent}
            if r.fighter==b0:u,v=v,u
            for arr,side in ((u,""),(v,"opp_")):
                arr=arr.copy()
                # Preserve exposure counters, mark wholly unobserved rates missing.
                if arr[0]==0:arr[2:]=np.nan
                row.update({prefix+side+c:float(x) for c,x in zip(cols,arr)})
        out.append(row)
    g=pd.DataFrame(out);z=merge(f,g)
    assert digest(matrix(z,prior))==m["feature_matrix_sha256"]
    new_st=[k for k in g if k.startswith("ss_")];new_re=[k for k in g if k.startswith("sr_")]
    assert len(new_st)==60 and len(new_re)==76 and len(z)==17196 and not np.isinf(matrix(z,new_st+new_re)).any()
    pd.testing.assert_frame_equal(z[KEY],labels[KEY])
    test=z[z.date.dt.year>=2022];dev=z[z.date.dt.year<2022]
    groups={}
    for prefix,count in (("ss_","log_bouts"),("sr_","log_adjusted_bouts")):
        u=test[prefix+count]>0;v=test[prefix+"opp_"+count]>0
        groups[prefix]=dict(both_prior_measured_fights=int((u&v).sum()//2),either_prior_measured_fights=int((u|v).sum()//2),evaluation_nonmissing={k:int(test[k].notna().sum()) for k in g if k.startswith(prefix)})
    z.to_csv(a.output/"features.csv",index=False,float_format="%.17g")
    labels.to_csv(a.output/"labels.csv",index=False)
    report=dict(schema="WSHLX_COMPREHENSIVE_STRIKING_MATRIX_RESULT_V3",config_sha256=sha(cfg),dataset_manifest_sha256=m["dataset_manifest_sha256"],prior_matrix_sha256=m["feature_matrix_sha256"],feature_matrix_sha256=digest(matrix(z,prior+new_st+new_re)),blocks={**m["blocks"],"striking_style":new_st,"striking_opponent_residual":new_re},features=len(prior)+len(new_st)+len(new_re),fights=len(z)//2,rows=len(z),development_fights=len(dev)//2,evaluation_fights=len(test)//2,coverage={"style":sc,"residual":rc},groups=groups,synthetic_tests_passed=True,files={k:sha(a.output/k) for k in ("features.csv","labels.csv")},model_fit=False,production_migrated=False,prospective_credit=0,limits="Existing style and residual features reused; no cage tracking, damage attribution or direct pressure measurement. Shrunk rates and exposures retain source limitations; unobserved histories marked missing. Expanded matrix not benchmarked.")
    with (a.output/"manifest.json").open("x") as h:json.dump(report,h,indent=2,allow_nan=False)
    print("STRIKING_MATRIX_V3",json.dumps({k:v for k,v in report.items() if k not in ("blocks",)},allow_nan=False))
if __name__=="__main__":main()
