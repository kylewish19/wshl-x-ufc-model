"""Assemble initial comprehensive matrix without fitting or altering production."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
from refit_ufc335_research_heads import load
from wshlx_ufc.historical_strict_day_shadow import build_strict_day_perspective_rows
from wshlx_ufc.historical_data import METRICS
from wshlx_ufc.opponent_grappling_shadow import build as grappling
from audit_offseason_kd_head_exposure import build as knockdown
from audit_offseason_baseline_reproducibility import matrix,digest,order
ROOT=Path(__file__).resolve().parents[1]
KEY=["fight_id","fighter","date"]
METHODS=("KO_TKO","SUB","DEC")
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def merge(f,g):
    assert not (set(f.columns)&set(g.columns)-set(KEY)), "Column collision"
    assert not f.duplicated(KEY).any() and not g.duplicated(KEY).any()
    z=f.merge(g,on=KEY,how="outer",validate="one_to_one",indicator=True)
    assert (z._merge=="both").all()
    return order(z.drop(columns="_merge"))
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--dataset",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    cfg=ROOT/"research/config/2027_comprehensive_feature_matrix_v1.json"
    reg=json.loads(cfg.read_text())
    t,_=load(a.dataset,reg["source_dataset_manifest"])
    f=build_strict_day_perspective_rows(t["events"],t["results"],t["stats"],t["fighters"])
    f=order(f[(f.date.dt.year>=2001)&f.fight_method.isin(METHODS)])
    base=[k for m in METRICS for k in (m,"opp_"+m,m+"_diff")]+["sig_str_diff","sig_str_diff_diff","scheduled_rounds","title_fight","rematch_number"]
    assert len(base)==95 and len(f)==17196
    assert (f.groupby("fight_id").size()==2).all() and (f.groupby("fight_id").win.sum()==1).all()
    assert np.array_equal(f.fighter.to_numpy()[::2],f.opponent.to_numpy()[1::2])
    assert np.array_equal(f.fighter.to_numpy()[1::2],f.opponent.to_numpy()[::2])
    base_hash=digest(matrix(f,base))
    labels=f[KEY+["event","opponent","win","fight_method"]].copy()
    z=f[KEY+base].copy()
    gr,gr_cov=grappling(t["events"],t["results"],t["stats"])
    gr_fields=[c for c in gr if c.startswith("gr_")]
    assert len(gr_fields)==39 and set(gr.columns)==set(KEY+gr_fields)
    z=merge(z,gr)
    k,k_cov=knockdown(t)
    own=["measured_bouts","kd_for","head_for","sig_for","kd_against","head_against","sig_against","minutes","kd_per15","kd_absorbed_per15","kd_per100_sig","kd_absorbed_per100_sig","kd_per100_head","kd_absorbed_per100_head"]
    k=k[KEY+own].rename(columns={c:"kdexp_"+c for c in own})
    q=labels[KEY+["opponent"]].merge(k,on=KEY,validate="one_to_one")
    opp=q.drop(columns="fighter").rename(columns={"opponent":"fighter",**{"kdexp_"+c:"kdexp_opp_"+c for c in own}})
    k=merge(k,opp)
    kd_fields=[c for c in k if c.startswith("kdexp_")]
    assert len(kd_fields)==28
    z=merge(z,k)
    pd.testing.assert_frame_equal(z[KEY],labels[KEY])
    assert digest(matrix(z,base))==base_hash
    blocks={"core_numeric":base,"grappling":gr_fields,"knockdown":kd_fields}
    cols=sum(blocks.values(),[])
    assert len(cols)==162 and len(set(cols))==162 and set(z)==set(KEY+cols)
    assert not np.isinf(matrix(z,cols)).any()
    # Flag exact duplicates on earlier development period only; preserve all.
    dev=z[z.date.dt.year<2022]
    hashes={};dupes=[]
    for c in cols:
        h=digest(matrix(dev,[c]))
        if h in hashes:dupes.append([hashes[h],c])
        else:hashes[h]=c
    test=z[z.date.dt.year>=2022]
    assert len(test)==5140
    coverage={n:{"features":len(cs),"development_nonmissing":{c:int(dev[c].notna().sum()) for c in cs},"evaluation_nonmissing":{c:int(test[c].notna().sum()) for c in cs}} for n,cs in blocks.items()}
    z.to_csv(a.output/"features.csv",index=False,float_format="%.17g")
    labels.to_csv(a.output/"labels.csv",index=False)
    report=dict(schema="WSHLX_COMPREHENSIVE_FEATURE_MATRIX_RESULT_V1",config_sha256=sha(cfg),dataset_manifest_sha256=reg["source_dataset_manifest"],rows=len(z),fights=len(z)//2,development_fights=len(dev)//2,evaluation_fights=len(test)//2,feature_count=len(cols),blocks=blocks,base_matrix_sha256=base_hash,feature_matrix_sha256=digest(matrix(z,cols)),development_exact_duplicate_pairs=dupes,coverage=coverage,source_coverage={"grappling":gr_cov,"knockdown":k_cov},files={name:sha(a.output/name) for name in ("features.csv","labels.csv")},labels_separate=True,model_fit=False,production_migrated=False,prospective_credit=0,limits=reg["limitations"])
    with (a.output/"manifest.json").open("x") as h:json.dump(report,h,indent=2,allow_nan=False)
    print("COMPREHENSIVE_MATRIX",json.dumps({k:v for k,v in report.items() if k not in ("coverage","blocks")},allow_nan=False))
if __name__=="__main__":main()
