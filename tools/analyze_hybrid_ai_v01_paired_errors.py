"""Paired error analysis for the locked Hybrid AI v0.1 historical diagnostic.

Read only after inference is frozen. Report subgroup results descriptively.
No weight search, model selection, promotion, or historical lock modification.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
from collections import Counter
from wshlx_ufc.hybrid_ai_v01 import OUTCOMES, derive, blend, symmetric_scores, validate

def require(ok, msg):
    if not ok:
        raise ValueError(msg)

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def pick(q, mode):
    d=derive(q)
    if mode=="winner":
        return d["winner"]
    if mode=="winner_method":
        return d["winner"]+"_"+d["winner_conditional_method"]
    if mode=="joint_argmax":
        return d["most_likely_exact_outcome"]
    raise ValueError("Unknown scoring mode")

def transition(rows, arm, mode):
    counts=Counter()
    for row in rows:
        y=row["label"][0] if mode=="winner" else row["label"]
        old=pick(row["baseline"],mode)
        new=pick(row[arm],mode)
        counts["changed"]+=old!=new
        counts["corrected"]+=old!=y and new==y
        counts["regressed"]+=old==y and new!=y
        counts["both_correct"]+=old==y and new==y
        counts["both_wrong"]+=old!=y and new!=y
        counts["changed_wrong_to_wrong"]+=old!=new and old!=y and new!=y
    counts["net_correct"]=counts["corrected"]-counts["regressed"]
    return dict(counts)

def summarize(rows, arm):
    n=len(rows)
    require(n>0,"Empty subgroup")
    base_loss=sum(-math.log(max(r["baseline"][r["label"]],1e-15)) for r in rows)/n
    arm_loss=sum(-math.log(max(r[arm][r["label"]],1e-15)) for r in rows)/n
    base_brier=sum(sum((r["baseline"][k]-(k==r["label"]))**2 for k in OUTCOMES) for r in rows)/n
    arm_brier=sum(sum((r[arm][k]-(k==r["label"]))**2 for k in OUTCOMES) for r in rows)/n
    return {"n":n,"baseline_log_loss":base_loss,"candidate_log_loss":arm_loss,
        "delta_log_loss":arm_loss-base_loss,"delta_brier":arm_brier-base_brier,
        "paired":{m:transition(rows,arm,m) for m in ("winner","winner_method","joint_argmax")},
        "predicted_method_counts":dict(Counter(pick(r[arm],"winner_method")[2:] for r in rows)),
        "actual_method_counts":dict(Counter(r["label"][2:] for r in rows))}

def analyze(inputs, labels, predictions, manifest):
    require(manifest["test_fights"]==len(inputs)==len(labels)==len(predictions["rows"])==24,"Fixed cohort count changed")
    require(predictions["inputs_sha256"]==manifest["inputs_sha256"] and
            predictions["historical_diagnostic_only"] is True and predictions["bet_authorized"] is False,
            "Wrong prediction provenance")
    by_label={r["id"]:r for r in labels}
    by_prediction={r["id"]:r for r in predictions["rows"]}
    require(len(by_label)==len(by_prediction)==24 and set(by_label)==set(by_prediction)=={r["id"] for r in inputs},"ID mismatch")
    rows=[]
    for r in inputs:
        t=by_label[r["id"]]; p=by_prediction[r["id"]]
        require(t["label"] in OUTCOMES and p["baseline"]==r["baseline"],"Truth or baseline mismatch")
        require(symmetric_scores(p["forward"],p["reverse"])==p["ai"] and blend(p["baseline"],p["ai"])==p["hybrid"],"Blend drift")
        require(all(r[s]["prior_bouts"] is not None for s in ("A","B")),"Missing bout count")
        rows.append({**p,"label":t["label"],"event":t["event"],
            "sparse":min(r["A"]["prior_bouts"],r["B"]["prior_bouts"])<2})
    groups={"all":rows,"sparse": [r for r in rows if r["sparse"]],
            "established":[r for r in rows if not r["sparse"]]}
    require(len(groups["sparse"])==8 and len(groups["established"])==16,"Subgroup drift")
    by_event={e:[r for r in rows if r["event"]==e] for e in sorted({r["event"] for r in rows})}
    return {"schema":"WSHLX_HYBRID_PAIRED_ERROR_ANALYSIS_V1","historical_diagnostic_only":True,
        "groups":{name:{arm:summarize(group,arm) for arm in ("ai","hybrid")} for name,group in groups.items()},
        "events":{name:{arm:summarize(group,arm) for arm in ("ai","hybrid")} for name,group in by_event.items()},
        "promotion_authorized":False,
        "limitations":["Only 24 bouts and two events. Subgroup findings are descriptive.",
            "Retrospective pretrained model leakage cannot be ruled out.",
            "No inference about future accuracy from changed-pick counts."]}

def main():
    p=argparse.ArgumentParser()
    for k in ("inputs","labels","predictions","manifest","output"):
        p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args()
    m=json.loads(a.manifest.read_text())
    require(sha(a.inputs)==m["inputs_sha256"]=="cd37ef7c6cb7bd46c3b0e96035abe5afe574325dc42071d46d74bafcd4410294","Input hash mismatch")
    require(sha(a.labels)==m["labels_sha256"]=="8d807f809610fa03a491079a83cab92c1d0c5a54e3b08197c184e04ed84d6223","Label hash mismatch")
    report=analyze(json.loads(a.inputs.read_text()),json.loads(a.labels.read_text()),json.loads(a.predictions.read_text()),m)
    report["predictions_sha256"]=sha(a.predictions)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open("x") as f:json.dump(report,f,indent=2,allow_nan=False)
    print(json.dumps(report,allow_nan=False))
if __name__=="__main__":main()
