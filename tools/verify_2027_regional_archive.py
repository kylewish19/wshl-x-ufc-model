"""Offline compatibility of the original dated summaries, matrix and paired shadow.

No raw database substitution. No retraining, live prediction or performance estimate.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from audit_recovered_regional_feature_block import unique_file, key, sha, read, encode, EXTRA, KEY
from audit_worldwide_mma_history_v4 import namekey
from refit_2027_comprehensive_shadow import component, inputs, verified
from wshlx_ufc.season_markets import ROOT, digest


def replay(source, matched, matrix, refit, output):
    g = verified(matched,"reports/model_health/2026-12-15_RECOVERED_REGIONAL_BLOCK_VERIFIED.json")
    m = verified(matrix,"reports/model_health/2026-12-17_DIVISION_HISTORY_LABEL_REVISION_VERIFIED.json")
    r = verified(refit,"reports/model_health/2026-12-18_COMPREHENSIVE_REFIT_VERIFIED.json")
    assert sha(matched/"regional_features.csv") == g["feature_sha256"]
    assert m["feature_matrix_sha256"] == r["matrix_sha256"]
    for directory,manifest in ((matrix,m),(refit,r)):
        for file,h in manifest["files"].items():
            assert sha(directory/file) == h, file
    manifest = unique_file(source,"identity_and_regional_data_coverage.json")
    rows = unique_file(source,"verified_bout_prior_pro_history.json")
    assert sha(manifest) == g["source_manifest_sha256"] and sha(rows) == g["source_rows_sha256"]
    meta = read(manifest)
    assert meta["db_sha256"] == g["source_db_sha256"]
    assert all(meta[k] is True for k in ("no_naive_name_only_identity_linkage",
        "matches_use_UFC_fight_date_and_BOTH_fighter_aliases","no_betting_odds_used",
        "no_current_bout_or_future_bouts_for_features"))
    lookup = {}
    for row in read(rows):
        k = key(row["date"],row["fighter_a"],row["fighter_b"])
        assert k not in lookup and "2021-01-01" <= k[0] < "2026-11-08"
        assert min(row["a_verified_id"],row["b_verified_id"]) > 0
        assert row["a_verified_id"] != row["b_verified_id"]
        lookup[k] = row
    assert len(lookup) == g["source_rows"] == 3016
    # Read no label data. Infer the opponent from the other perspective and check both counts.
    def table(path):
        return pd.read_csv(path,parse_dates=["date"],float_precision="round_trip")
    frame = table(matrix/"features.csv")
    block = table(matched/"regional_features.csv")
    pd.testing.assert_frame_equal(frame[KEY],block[KEY])
    assert len(block) == 17196 and not frame.duplicated(KEY).any()
    cols = ["reg_"+prefix+k for prefix in ("","opp_") for k in EXTRA]
    assert [k for k in block if k not in KEY] == cols
    values = block[cols].to_numpy(float)
    pairs = frame[["fight_id","date","fighter","ufc_fights","opp_ufc_fights"]].to_dict("records")
    disputed = set(meta["identity_ambiguity_audit"]["multiple_FightCanon_fighterIDs_same_UFC_normalized_name"])
    confirmed = []
    coverage = Counter()
    missing = np.full(32,np.nan)
    missing[[EXTRA.index("externally_vetted_UFC_identity")+off for off in (0,16)]] = 0
    for i in range(0,len(pairs),2):
        a,b = pairs[i:i+2]
        assert a["fight_id"] == b["fight_id"] and a["date"] == b["date"]
        assert a["fighter"] != b["fighter"] and a["ufc_fights"] == b["opp_ufc_fights"]
        assert b["ufc_fights"] == a["opp_ufc_fights"]
        k = key(a["date"],a["fighter"],b["fighter"])
        row = lookup.get(k)
        if not "2021-01-01" <= k[0] < "2026-11-08":
            status = "outside_source_window"
        elif any(namekey(n) in disputed for n in k[1:]):
            status = "disputed_identity"
        elif row is None:
            status = "not_in_verified_source"
        else:
            sides = "ab" if row["fighter_a"] == a["fighter"] else "ba"
            status = "verified" if all(int(row[s+"_prior_ufc_bouts"]) == f["ufc_fights"]
                                         for s,f in zip(sides,(a,b))) else "prior_ufc_count_mismatch"
        coverage[status] += 1
        if status != "verified":
            np.testing.assert_equal(values[i:i+2],np.stack([missing,missing]))
            continue
        x,y = (encode(row[s],verified=True) for s in sides)
        np.testing.assert_allclose(values[i:i+2],np.array([np.r_[x,y],np.r_[y,x]]),rtol=0,atol=1e-14)
        confirmed.extend([i,i+1])
    assert dict(coverage) == g["coverage"] and len(confirmed) == 5036
    f = pd.concat([frame,block[cols]],axis=1).iloc[confirmed]
    schema = read(refit/"feature_schema.json")
    bundle = joblib.load(refit/"heads.joblib")["components"]
    reversed_order = np.arange(len(f)).reshape(-1,2)[:,::-1].ravel()
    checks = {}
    for arm,width in (("compact_control",158),("compact_regional",190)):
        spec = schema[arm]
        assert not spec["rate_indices"] and len(spec["static_columns"]) == width
        if arm == "compact_regional":
            assert spec["static_columns"][-32:] == cols
        x = inputs(f,np.empty((len(f),0)),spec["static_columns"],[])
        p,q = component(bundle,arm,x)
        pr,qr = component(bundle,arm,x[reversed_order])
        assert q.shape == (2518,6) and np.isfinite(q).all() and np.min(q) >= 0
        np.testing.assert_allclose(q.sum(1),1.,atol=1e-12,rtol=0)
        np.testing.assert_allclose(q[:,:3].sum(1),p,atol=1e-12,rtol=0)
        np.testing.assert_allclose(pr,1-p,atol=1e-12,rtol=0)
        np.testing.assert_allclose(qr,q[:,[3,4,5,0,1,2]],atol=1e-12,rtol=0)
        checks[arm] = dict(rows=len(f),width=width,paired_bouts=len(p),reversal_passed=True,
                           six_state_sha256=digest(q.astype("<f8").tobytes()))
    report = dict(schema="WSHLX_REGIONAL_ARCHIVE_REPLAY_V1",source_rows=len(lookup),coverage=dict(coverage),
        matched_feature_cells=len(confirmed)*32,withheld_rows=len(block)-len(confirmed),
        verified_pairs=checks,original_database_recovered=False,original_integration_test_replaced=False,
        source_rows_sha256=sha(rows),features_sha256=g["feature_sha256"],model_sha256=r["files"]["heads.joblib"],
        future_coverage_verified=False,model_fit=False,performance_scored=False,
        production_changes=False,prospective_credit=0)
    with output.open("x") as fp:
        json.dump(report,fp,indent=2,allow_nan=False)
    print("REGIONAL_ARCHIVE_REPLAY",json.dumps(report))


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    for name in ("source","matched","matrix","refit","output"):
        parser.add_argument(name,type=Path)
    replay(**vars(parser.parse_args()))
