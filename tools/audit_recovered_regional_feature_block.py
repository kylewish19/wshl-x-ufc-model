"""Recover pinned November regional summaries; exact match to comprehensive cohort.
Research-only coverage audit. Never treat missing external evidence as a zero record.
"""
import argparse,hashlib,json
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
from benchmark_worldwide_mma_winner_v4 import features as encode, EXTRA
from audit_offseason_baseline_reproducibility import matrix,digest
from build_offseason_comprehensive_matrix import KEY
ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def unique_file(root,name):
    paths=list(root.rglob(name))
    if len(paths)!=1:raise ValueError(f"Expected exactly one {name}; found {len(paths)}")
    return paths[0]
def key(day,a,b):return (str(day)[:10],*sorted((str(a),str(b))))
def main():
    p=argparse.ArgumentParser()
    for k in ("source","matrix","output"):p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    receipt=read(ROOT/"reports/model_health/2026-12-15_REGIONAL_SOURCE_RECOVERY_RECEIPT_V1.json")
    mrec=read(ROOT/"reports/model_health/2026-12-15_COMPREHENSIVE_OPPONENT_QUALITY_MATRIX_V4_VERIFIED.json")
    manifest_file=unique_file(a.source,"identity_and_regional_data_coverage.json")
    source_file=unique_file(a.source,"verified_bout_prior_pro_history.json")
    sm=read(manifest_file);rows=read(source_file)
    assert sm["db_sha256"]==receipt["recovered_candidate"]["expected_db_sha256"]
    for flag in ("no_naive_name_only_identity_linkage","matches_use_UFC_fight_date_and_BOTH_fighter_aliases","no_current_bout_or_future_bouts_for_features","no_betting_odds_used"):
        assert sm[flag],flag
    assert len(rows)==sm["modern_feature_rows_with_both_vetted"]
    disputed=set(sm["identity_ambiguity_audit"]["multiple_FightCanon_fighterIDs_same_UFC_normalized_name"])
    from audit_worldwide_mma_history_v4 import namekey
    lookup={};duplicate=set()
    for r in rows:
        k=key(r["date"],r["fighter_a"],r["fighter_b"])
        assert "2021-01-01"<=k[0]<"2026-11-08"
        assert int(r["a_verified_id"])>0 and int(r["b_verified_id"])>0 and r["a_verified_id"]!=r["b_verified_id"]
        if k in lookup:duplicate.add(k)
        lookup[k]=r
    m=read(a.matrix/"manifest.json")
    for k,v in mrec["report"].items():assert m[k]==v,k
    for k,v in m["files"].items():assert sha(a.matrix/k)==v
    x=pd.read_csv(a.matrix/"features.csv",parse_dates=["date"],float_precision="round_trip")
    labels=pd.read_csv(a.matrix/"labels.csv",parse_dates=["date"])
    pd.testing.assert_frame_equal(x[KEY],labels[KEY])
    assert digest(matrix(x,sum(m["blocks"].values(),[])))==m["feature_matrix_sha256"]
    assert len(x)==17196 and (labels.groupby("fight_id").size()==2).all()
    f=labels.merge(x[KEY+["ufc_fights","opp_ufc_fights"]],on=KEY,validate="one_to_one")
    kcount=Counter(key(r.date,r.fighter,r.opponent) for r in f.iloc[::2].itertuples(index=False))
    out=[];audit=Counter();byyear={}
    for r in f.iloc[::2].itertuples(index=False):
        k=key(r.date,r.fighter,r.opponent);z=lookup.get(k)
        stat="verified"
        if not "2021-01-01"<=k[0]<"2026-11-08":stat="outside_source_window"
        elif k in duplicate or kcount[k]!=1:stat="ambiguous_dated_matchup"
        elif namekey(r.fighter) in disputed or namekey(r.opponent) in disputed or any(namekey(n)=="brunosilva" for n in (r.fighter,r.opponent)):stat="disputed_identity"
        elif z is None:stat="not_in_verified_source"
        else:
            own,opp=("a","b") if r.fighter==z["fighter_a"] else ("b","a")
            assert r.fighter==z["fighter_"+own] and r.opponent==z["fighter_"+opp]
            if int(z[own+"_prior_ufc_bouts"])!=r.ufc_fights or int(z[opp+"_prior_ufc_bouts"])!=r.opp_ufc_fights:stat="prior_ufc_count_mismatch"
        if stat=="verified":
            u=encode(z[own],verified=True);v=encode(z[opp],verified=True)
            assert len(u)==len(v)==16
        else:
            # Preserve flag; no fabricated regional counts or probabilities.
            u=np.full(16,np.nan);v=u.copy()
            u[EXTRA.index("externally_vetted_UFC_identity")]=0.
            v[EXTRA.index("externally_vetted_UFC_identity")]=0.
        for name,aa,bb in ((r.fighter,u,v),(r.opponent,v,u)):
            out.append(dict(fight_id=r.fight_id,fighter=name,date=r.date,
                **{"reg_"+n:float(q) for n,q in zip(EXTRA,aa)},
                **{"reg_opp_"+n:float(q) for n,q in zip(EXTRA,bb)}))
        audit[stat]+=1;byyear.setdefault(str(r.date.year),Counter())[stat]+=1
    g=pd.DataFrame(out).sort_values(["date","fight_id","fighter"],kind="stable").reset_index(drop=True)
    pd.testing.assert_frame_equal(g[KEY],x[KEY])
    assert len(g)==17196 and not g.duplicated(KEY).any()
    cols=[k for k in g if k not in KEY];assert len(cols)==32
    g.to_csv(a.output/"regional_features.csv",index=False,float_format="%.17g")
    report=dict(schema="WSHLX_RECOVERED_REGIONAL_FEATURE_BLOCK_V1",source_archive_id=receipt["recovered_candidate"]["artifact"],source_db_sha256=sm["db_sha256"],source_manifest_sha256=sha(manifest_file),source_rows_sha256=sha(source_file),source_rows=len(rows),source_summary={k:sm[k] for k in ("pinned_ufc_modern_source_fights","ufc_fights_exact_two_opponent_match","modern_feature_rows_with_both_vetted","unique_fighters_vetted")},prior_matrix_sha256=m["feature_matrix_sha256"],fights=len(g)//2,features=len(cols),coverage=dict(audit),byyear={k:dict(v) for k,v in byyear.items()},verified_feature_rows=2*audit["verified"],source_duplicate_keys=len(duplicate),source_window="2021-01-01 through 2026-11-07",feature_sha256=sha(a.output/"regional_features.csv"),model_fit=False,production_migrated=False,prospective_credit=0,limits="Reconstructed later-vintage regional record, not contemporary archived snapshots. Coverage outside source window unavailable. Unmatched histories withheld. No full-history regional integration or promotion quality inferred; count disagreements are withheld, not proven erroneous. Restricted-era coverage must be accounted for before modeling.")
    (a.output/"manifest.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print("RECOVERED_REGIONAL_BLOCK",json.dumps(report,allow_nan=False))
if __name__=="__main__":main()
