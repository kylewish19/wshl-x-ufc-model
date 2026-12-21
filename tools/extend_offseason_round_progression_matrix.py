"""Check round progression and append to the comprehensive feature library.
No training, selection, or production changes.
"""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from refit_ufc335_research_heads import load
from audit_offseason_baseline_reproducibility import matrix,digest,order
from build_offseason_comprehensive_matrix import merge,KEY
from wshlx_ufc.round_progression_shadow import build,PHASES,FIELDS
ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def synthetic():
    ev=pd.DataFrame({"EVENT":["one","two","three"],"DATE":["2020-01-01","2020-01-02","2020-01-03"]})
    rs=pd.DataFrame([dict(EVENT=e,BOUT=b,OUTCOME="W/L",METHOD="Decision",ROUND=R,TIME=time,WEIGHTCLASS="Lightweight Bout",**{"TIME FORMAT":fmt}) for e,b,R,time,fmt in [("one","A vs. B",3,"2:00","3 Rnd"),("one","A vs. C",3,"5:00","3 Rnd"),("two","A vs. D",5,"5:00","5 Rnd"),("three","A vs. E",3,"5:00","3 Rnd")]])
    stats=[]
    for r in rs.itertuples():
        for n in r.BOUT.split(" vs. "):
            for i in range(1,r.ROUND+1):
                stats.append(dict(EVENT=r.EVENT,BOUT=r.BOUT,FIGHTER=n,ROUND=f"Round {i}",TD="0 of 0",**{"SIG.STR.":f"{i} of {2*i}"}))
    s=pd.DataFrame(stats);t={"events":ev,"results":rs,"stats":s}
    f,_,_=build(t);g,_,_=build({**t,"results":rs.iloc[::-1],"stats":s.iloc[::-1]})
    pd.testing.assert_frame_equal(f,g)
    a=f[(f.fighter=="A")&(f.date==pd.Timestamp("2020-01-02"))].iloc[0]
    assert a.rp_3r_r2_pairs==2 and a.rp_3r_r3_pairs==1 and a.rp_5r_r2_pairs==0
    assert a.rp_3r_r2_sig_attempt_delta==2 and a.rp_3r_r2_sig_accuracy_delta==0
    assert pd.isna(a.rp_3r_r2_td_accuracy_delta)
    after=f[(f.fighter=="A")&(f.date==pd.Timestamp("2020-01-03"))].iloc[0]
    assert after.rp_5r_r5_pairs==1
    changed=s.copy();changed.loc[(changed.EVENT=="one")&(changed.BOUT=="A vs. B")&(changed.FIGHTER=="A")&(changed.ROUND=="Round 2"),"SIG.STR."]="4 of 8"
    z,_,_=build({**t,"stats":changed})
    first=f.date==pd.Timestamp("2020-01-01")
    pd.testing.assert_frame_equal(f[first],z[first])
    assert not f[~first].equals(z[~first])
    return True
def main():
    p=argparse.ArgumentParser()
    for k in ("dataset","matrix","output"):p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    receipt=read(ROOT/"reports/model_health/2026-12-15_COMPREHENSIVE_MATRIX_BASELINE_VERIFIED.json")
    m=read(a.matrix/"manifest.json")
    for k,v in receipt["matrix"]["report"].items():assert m[k]==v,k
    for k,v in m["files"].items():assert sha(a.matrix/k)==v
    t,_=load(a.dataset,m["dataset_manifest_sha256"])
    assert synthetic()
    r,coverage,duplicates=build(t)
    f=pd.read_csv(a.matrix/"features.csv",parse_dates=["date"],float_precision="round_trip")
    labels=pd.read_csv(a.matrix/"labels.csv",parse_dates=["date"])
    pd.testing.assert_frame_equal(f[KEY],labels[KEY])
    prior=sum(m["blocks"].values(),[])
    assert digest(matrix(f,prior))==m["feature_matrix_sha256"]
    assert len(r)==len(f)==17196
    z=merge(f,r)
    assert digest(matrix(z,prior))==m["feature_matrix_sha256"]
    fields=[k for k in r if k not in KEY]
    assert len(fields)==2*len(PHASES)*len(FIELDS)==132
    assert not np.isinf(matrix(z,fields)).any()
    test=z[z.date.dt.year>=2022];dev=z[z.date.dt.year<2022]
    groups={}
    for sched,rnd in PHASES:
        k=f"rp_{sched}r_r{rnd}_pairs"
        both=(test[k]>0)&(test["opp_"+k]>0)
        groups[f"{sched}r_r{rnd}"]=dict(both_prior_measured_fights=int(both.sum()//2),either_prior_measured_fights=int(((test[k]>0)|(test["opp_"+k]>0)).sum()//2),evaluation_nonmissing={n:int(test[n].notna().sum()) for n in fields if f"rp_{sched}r_r{rnd}_" in n})
    pd.testing.assert_frame_equal(z[KEY],labels[KEY])
    z.to_csv(a.output/"features.csv",index=False,float_format="%.17g")
    labels.to_csv(a.output/"labels.csv",index=False)
    report=dict(schema="WSHLX_COMPREHENSIVE_MATRIX_ROUND_EXTENSION_V2",dataset_manifest_sha256=m["dataset_manifest_sha256"],prior_matrix_sha256=m["feature_matrix_sha256"],feature_matrix_sha256=digest(matrix(z,prior+fields)),blocks={**m["blocks"],"round_progression":fields},features=len(prior)+len(fields),fights=len(z)//2,rows=len(z),development_fights=len(dev)//2,evaluation_fights=len(test)//2,coverage=coverage,groups=groups,duplicate_source_round_keys=duplicates,synthetic_tests_passed=True,files={k:sha(a.output/k) for k in ("features.csv","labels.csv")},model_fit=False,production_migrated=False,prospective_credit=0,limits="Full-round survivor-conditioned count and accuracy changes; not causal fatigue or measured cardiovascular capacity. No inference for missing full rounds. Five-round history may be sparse. Historical profile identities retain inherited limitations. Expanded matrix has not been benchmarked.")
    with (a.output/"manifest.json").open("x") as h:json.dump(report,h,indent=2,allow_nan=False)
    print("ROUND_PROGRESSION_MATRIX",json.dumps({k:v for k,v in report.items() if k not in ("blocks",)},allow_nan=False))
if __name__=="__main__":main()
