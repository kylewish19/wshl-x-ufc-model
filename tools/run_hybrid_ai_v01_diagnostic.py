"""Score the locked historical diagnostic cohort, then grade separately.
No outcome labels are read in infer mode. Never change the frozen card.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import time

from wshlx_ufc.hybrid_ai_v01 import (
    MODEL_ID, MODEL_REVISION, OUTCOMES, FEATURES, blend, derive,
    load_scorer, symmetric_scores, validate,
)

def require(ok, msg):
    if not ok:
        raise ValueError(msg)

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write("\n")

def inputs(root):
    manifest = json.loads((root / "manifest.json").read_text())
    require(manifest["schema"] == "WSHLX_HYBRID_DIAGNOSTIC_COHORT_V1",
            "Unexpected cohort")
    require(manifest["test_start"] == "2026-01-01" and
            manifest["test_end_exclusive"] == "2026-02-01" and
            manifest["historical_diagnostic_only"] is True and
            manifest["odds_used"] is False, "Cohort drift")
    require(digest(root / "inputs.json") == manifest["inputs_sha256"],
            "Input digest mismatch")
    rows = json.loads((root / "inputs.json").read_text())
    require(len(rows) == manifest["test_fights"] > 0, "Wrong count")
    require(len({x["id"] for x in rows}) == len(rows), "Duplicate IDs")
    for x in rows:
        require(set(x) == {"id", "A", "B", "rounds", "baseline"},
                "Unexpected inference fields")
        require(set(x["A"]) == set(x["B"]) == set(FEATURES), "Profile schema")
        validate(x["baseline"])
    return rows, manifest

def infer(root, out):
    require(not out.exists(), "Never overwrite diagnostic predictions")
    import torch
    torch.set_num_threads(2)
    rows, manifest = inputs(root)
    score = load_scorer()
    predictions = []
    started = time.monotonic()
    for i, x in enumerate(rows, 1):
        f, fm = score(x["A"], x["B"], x["rounds"])
        r, rm = score(x["B"], x["A"], x["rounds"])
        require(all(math.isfinite(z) and 0 <= z <= 1 for z in (fm, rm)), "Invalid token mass")
        q = symmetric_scores(f, r)
        p = blend(x["baseline"], q)
        # Total variation before swapping/averaging: raw order sensitivity.
        reversed_aligned = {k:r[("B" if k[0]=="A" else "A")+k[1:]] for k in OUTCOMES}
        tv = 0.5*sum(abs(f[k]-reversed_aligned[k]) for k in OUTCOMES)
        predictions.append({"id":x["id"],"baseline":x["baseline"],"ai":q,
                            "hybrid":p,"forward":f,"reverse":r,
                            "label_mass":[fm,rm],"orientation_tv":tv})
        print("DIAGNOSTIC_PROGRESS",i,len(rows),flush=True)
    write(out, {"schema":"WSHLX_HYBRID_DIAGNOSTIC_PREDICTIONS_V1",
        "inputs_sha256":manifest["inputs_sha256"],"model":MODEL_ID,
        "revision":MODEL_REVISION,"rows":predictions,
        "historical_diagnostic_only":True,"bet_authorized":False,
        "runtime_seconds":time.monotonic()-started})

def metrics(rows, arm):
    n = len(rows)
    ll, brier, win, exact, argmax = [], [], [], [], []
    methods = Counter()
    actual = Counter()
    correct = Counter()
    for row in rows:
        y = row["label"]
        q = validate(row[arm])
        d = derive(q)
        pred = d["winner"]+"_"+d["winner_conditional_method"]
        ll.append(-math.log(max(q[y],1e-15)))
        brier.append(sum((q[k]-float(k==y))**2 for k in OUTCOMES))
        win.append(d["winner"]==y[0])
        exact.append(pred==y)
        argmax.append(d["most_likely_exact_outcome"]==y)
        m = pred[2:]
        actual[y[2:]] += 1
        methods[m] += 1
        if pred == y:
            correct[m] += 1
    return {"n":n,"six_log_loss":sum(ll)/n,"six_brier":sum(brier)/n,
            "winner_correct":sum(win),"winner_method_correct":sum(exact),
            "exact_argmax_correct":sum(argmax),
            "predicted_methods":dict(methods),"actual_methods":dict(actual),
            "correct_winner_method_by_method":dict(correct)}

def grade(root, predictions, labels, out):
    data, manifest = inputs(root)
    require(digest(labels)==manifest["labels_sha256"],"Label digest mismatch")
    p = json.loads(predictions.read_text())
    require(p["schema"]=="WSHLX_HYBRID_DIAGNOSTIC_PREDICTIONS_V1" and
            p["inputs_sha256"]==manifest["inputs_sha256"] and
            p["revision"]==MODEL_REVISION and p["model"]==MODEL_ID and
            p["historical_diagnostic_only"] is True and p["bet_authorized"] is False,
            "Prediction provenance mismatch")
    truth = json.loads(labels.read_text())
    byid = {x["id"]:x for x in truth}
    require(len(byid)==len(truth)==len(data),"Invalid label count")
    require(set(byid)=={x["id"] for x in data},"Wrong labels")
    byp={x["id"]:x for x in p["rows"]}
    require(len(byp)==len(p["rows"])==len(data) and set(byp)==set(byid),"Wrong prediction IDs")
    rows=[]
    for x in data:
        t=byid[x["id"]];r=byp[x["id"]]
        require(t["label"] in OUTCOMES and "2026-01-01"<=t["event_date"][:10]<"2026-02-01","Bad label")
        require(r["baseline"]==x["baseline"],"Baseline changed")
        require(symmetric_scores(r["forward"],r["reverse"])==r["ai"],"AI arithmetic mismatch")
        require(blend(r["baseline"],r["ai"])==r["hybrid"],"Blend arithmetic mismatch")
        rows.append({**r,"label":t["label"],"event":t["event"]})
    result={arm:metrics(rows,arm) for arm in ("baseline","ai","hybrid")}
    event_count=len({x["event"] for x in rows})
    report={"schema":"WSHLX_HYBRID_DIAGNOSTIC_GRADE_V1","metrics":result,
            "events":event_count,"prediction_sha256":digest(predictions),
            "inputs_sha256":manifest["inputs_sha256"],"labels_sha256":manifest["labels_sha256"],
            "mean_orientation_tv":sum(x["orientation_tv"] for x in rows)/len(rows),
            "mean_label_mass":sum(sum(x["label_mass"]) for x in rows)/(2*len(rows)),
            "hybrid_minus_baseline_log_loss":result["hybrid"]["six_log_loss"]-result["baseline"]["six_log_loss"],
            "historical_diagnostic_only":True,"promotion_authorized":False,
            "limitations":manifest["limitations"]+["Small fixed one-month cohort; no statistical promotion criterion"]}
    write(out,report)
    print(json.dumps(report,allow_nan=False))

def main():
    ap=argparse.ArgumentParser()
    sub=ap.add_subparsers(dest="mode",required=True)
    for mode in ("infer","grade"):
        p=sub.add_parser(mode)
        p.add_argument("--inputs",type=Path,required=True)
        p.add_argument("--output",type=Path,required=True)
        if mode=="grade":
            p.add_argument("--predictions",type=Path,required=True)
            p.add_argument("--labels",type=Path,required=True)
    a=ap.parse_args()
    if a.mode=="infer":
        infer(a.inputs,a.output)
    else:
        grade(a.inputs,a.predictions,a.labels,a.output)
if __name__=="__main__":
    main()
