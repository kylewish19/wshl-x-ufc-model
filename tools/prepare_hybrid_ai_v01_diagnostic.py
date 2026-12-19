"""Prepare a fixed, anonymized historical diagnostic cohort for Hybrid AI v0.1.

Use existing corrected pre-fight reconstruction, never production model artifacts
trained on these held-out results. This is NOT prospective validation.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import rebuild_v027 as rb
from run_refreshed_three_view_card import source, prepare
from refit_reference_identity_corrected import rebuild, FILES
from wshlx_ufc.hybrid_ai_v01 import FEATURES, OUTCOMES, anonymous_profile, validate
from wshlx_ufc.models import WinnerModel, ConditionalMethodModel, joint_outcome_probabilities
import tempfile

TRAIN_START = "2021-01-01"
TEST_START = "2026-01-01"
TEST_END = "2026-02-01"  # Fixed full month; no outcome-driven selection.

def flip_key(row):
    # Canonical orientation independent of recorded result-first ordering.
    names = sorted([str(row["fighter_a"]), str(row["fighter_b"])])
    key = str(row["event_date"]) + "|" + "|".join(names)
    h = hashlib.sha256(key.encode()).hexdigest()
    a = names[int(h[-1], 16) % 2]
    return str(row["fighter_a"]) != a, h

def winner_frame(w, flip=False):
    out = w[rb.WINNER_FEATURES].copy()
    if flip:
        for k in rb.SIDE_RATE_FIELDS:
            out["a_"+k] = w["b_"+k]
            out["b_"+k] = w["a_"+k]
        for k in rb.SIDE_RATE_FIELDS:
            if "diff_"+k in out:
                out["diff_"+k] = -w["diff_"+k]
    return out

def method_frame(w, side):
    opp = "b" if side=="a" else "a"
    out = pd.DataFrame(index=w.index)
    for k in rb.SIDE_RATE_FIELDS:
        out["winner_"+k] = w[side+"_"+k]
        out["opponent_"+k] = w[opp+"_"+k]
        if "diff_"+k in w:
            out["diff_"+k] = w["diff_"+k] * (1 if side=="a" else -1)
    for k in ("scheduled_five_round","is_heavyweight","is_womens","same_stance"):
        out[k] = w[k]
    return out[rb.METHOD_BASE_FEATURES]

def swap(q):
    return {k:q[("B" if k[0]=="A" else "A")+k[1:]] for k in OUTCOMES}

def write(path,obj):
    data=(json.dumps(obj,indent=2,allow_nan=False)+"\n").encode()
    with path.open("xb") as f: f.write(data)
    return hashlib.sha256(data).hexdigest()

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--output",required=True,type=Path)
    args=p.parse_args()
    assert not args.output.exists()
    t=source()
    # Match the same cutoff and reconstruction as registered refreshed inputs.
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        for k,v in FILES.items(): t[k].to_csv(root/v,index=False)
        rb.TRAINING_CUTOFF=pd.Timestamp("2026-11-22",tz="UTC")
        fights,stats,static=rb.load_fights(root)
    (w,m,_),_,coverage=rebuild(fights,rb.aggregate_fight_stats(fights,stats),static)
    assert len(w)==8831 and coverage=={"paired":8786,"missing":45}
    assert w["fight_key"].is_unique and m["fight_key"].is_unique
    assert w["fight_key"].equals(m["fight_key"])
    dates=pd.to_datetime(w["event_date"],utc=True)
    train=(dates>=pd.Timestamp(TRAIN_START,tz="UTC")) & (dates<pd.Timestamp(TEST_START,tz="UTC"))
    test=(dates>=pd.Timestamp(TEST_START,tz="UTC")) & (dates<pd.Timestamp(TEST_END,tz="UTC"))
    assert train.sum()>2000 and test.sum()>0
    tw=w.loc[train]; tm=m.loc[train]
    # Mirror training examples to remove archive winner-first position bias.
    x=pd.concat([winner_frame(tw),winner_frame(tw,True)],ignore_index=True)
    y=np.concatenate([tw["winner_is_a"].to_numpy(),1-tw["winner_is_a"].to_numpy()])
    wm=WinnerModel(c=.25).fit(x,y)
    mm=ConditionalMethodModel(finish_c=.1,sub_c=.1).fit(
        tm[rb.METHOD_BASE_FEATURES],tm["method"])
    testw=w.loc[test].sort_values(["event_date","event","fight_key"])
    pa=(wm.predict_proba(winner_frame(testw))[:,0]+
        1-wm.predict_proba(winner_frame(testw,True))[:,0])/2
    ma=mm.predict_proba(method_frame(testw,"a"))
    mb=mm.predict_proba(method_frame(testw,"b"))
    inputs=[];truth=[];seen=set()
    for i,(_,r) in enumerate(testw.iterrows()):
        flip,fid=flip_key(r)
        assert fid not in seen
        seen.add(fid)
        a=anonymous_profile({k:float(r["a_"+k]) if "a_"+k in r else None for k in FEATURES})
        b=anonymous_profile({k:float(r["b_"+k]) if "b_"+k in r else None for k in FEATURES})
        q=joint_outcome_probabilities(float(pa[i]),ma.iloc[i].to_dict(),mb.iloc[i].to_dict())
        winner="A" if r["winner_is_a"] else "B"
        if flip:
            a,b=b,a
            q=swap(q)
            winner="A" if winner=="B" else "B"
        label=winner+"_"+r["method"]
        assert label in OUTCOMES
        inputs.append(dict(id=fid,A=a,B=b,rounds=int(r["scheduled_seconds"])//300,baseline=validate(q)))
        truth.append(dict(id=fid,label=label,event=str(r["event"]),event_date=str(r["event_date"])))
    args.output.mkdir(parents=True,exist_ok=False)
    manifest=dict(schema="WSHLX_HYBRID_DIAGNOSTIC_COHORT_V1",training_start=TRAIN_START,
        training_end_exclusive=TEST_START,test_start=TEST_START,test_end_exclusive=TEST_END,
        training_fights=int(train.sum()),test_fights=len(inputs),events=len({x["event"] for x in truth}),
        historical_diagnostic_only=True,production_reference_comparison=False,
        baseline="Chronological Reference-style winner and conditional method refit; no incumbent trained artifacts used",
        limitations=["Latest archived physical profiles may differ from historical measurements",
          "Pretrained language model may encode historical results despite anonymization",
          "Paired stats count and minutes unavailable in rebuilt feature frame; emitted null",
          "Source reconstruction retains legacy partial-row limitations",
          "Only decisive three/five-round outcomes from pinned source",
          "No prospective inference or wagering authorization"],
        odds_used=False,actual_future_predictions=0)
    manifest["inputs_sha256"]=write(args.output/"inputs.json",inputs)
    manifest["labels_sha256"]=write(args.output/"labels.json",truth)
    write(args.output/"manifest.json",manifest)
    print(json.dumps(manifest,allow_nan=False))
if __name__=="__main__":main()
