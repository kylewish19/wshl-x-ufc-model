"""Locked April comparison of baseline and three hybrid configurations."""
import argparse
from collections import Counter
import gc
import json
import math
from pathlib import Path
import time
import run_hybrid_ai_v02_benchmark as prev
from wshlx_ufc.hybrid_ai_v01 import OUTCOMES, derive, load_scorer, validate
from wshlx_ufc.hybrid_ai_v03 import METHODS, load_direct_scorer, score_both_winners, direct_method_blend, symmetric_methods

WINDOW="april"
prev.WINDOWS[WINDOW]=("2026-04-01","2026-05-01",48,4,"14031c23cc6a6fe7bd4f62a9894f1db1d03c723d4177141c3072e0812e888373","55df24a6a2c544562e284c3a5e578221dd6a567c5538fbdd3fa523139109faa3")
SIZE=3
ARMS=("baseline","hybrid","method_only","direct")
require=prev.require
write=prev.write
def cohort(root):
    return prev.cohort(WINDOW,root)
def provenance():
    return prev.provenance(WINDOW)
def infer(root,index,out):
    rows,m=cohort(root)
    require(0<=index<16 and not out.exists(),"Invalid shard or existing output")
    require(not (root/"labels.json").exists(),"Labels present during inference")
    import torch
    torch.set_num_threads(2)
    start=time.monotonic()
    batch=rows[index*SIZE:(index+1)*SIZE]
    scorer=load_scorer()
    pred=prev.infer_rows(batch,scorer)
    del scorer
    gc.collect()
    scorer=load_direct_scorer()
    for x,r in zip(batch,pred,strict=True):
        r["method_only"]=prev.method_only_blend(r["baseline"],r["ai"])
        raw=score_both_winners(scorer,x["A"],x["B"],x["rounds"])
        r["direct_raw"]=raw
        r["direct"]=direct_method_blend(r["baseline"],raw["A"]["symmetric"],raw["B"]["symmetric"])
        print("DIRECT_PROGRESS",r["id"],flush=True)
    write(out,dict(**provenance(),schema="WSHLX_HYBRID_V02_SHARD_V1",index=index,rows=pred,runtime_seconds=time.monotonic()-start))

def check_direct(r):
    raw=r["direct_raw"]
    require(set(raw)=={"A","B"},"Missing conditional side")
    for side in ("A","B"):
        q=raw[side]
        require(q["symmetric"]==symmetric_methods(q["forward"],q["reverse"]),"Direct orientation arithmetic mismatch")
        require(len(q["label_mass"])==2 and all(math.isfinite(m) and 0<=m<=1 for m in q["label_mass"]),"Invalid direct token mass")
        require(q["orientation_tv"]==.5*sum(abs(q["forward"][k]-q["reverse"][k]) for k in METHODS),"Direct orientation metric drift")
    require(r["direct"]==direct_method_blend(r["baseline"],raw["A"]["symmetric"],raw["B"]["symmetric"]),"Direct blend drift")
    for side in ("A","B"):
        require(math.isclose(sum(r["direct"][k] for k in OUTCOMES if k[0]==side),sum(r["baseline"][k] for k in OUTCOMES if k[0]==side),rel_tol=0,abs_tol=1e-12),"Direct winner marginal drift")

def combine(rows,parts):
    old_size=prev.SIZE
    try:
        prev.SIZE=SIZE
        merged=prev.combine(WINDOW,rows,parts)
    finally:
        prev.SIZE=old_size
    for r in merged["rows"]:check_direct(r)
    merged["schema"]="WSHLX_HYBRID_V03_PREDICTIONS_V1"
    return merged

def metrics(rows,arm):
    # prev.selections uses the baseline winner for the method_only key.
    data=[dict(r,method_only=r["direct"]) for r in rows] if arm=="direct" else rows
    return prev.metrics(data,"method_only" if arm=="direct" else arm)

def grade(root,predfile,labels,out):
    rows,m=cohort(root)
    p=json.loads(predfile.read_text())
    require(p["schema"]=="WSHLX_HYBRID_V03_PREDICTIONS_V1" and all(p[k]==v for k,v in provenance().items()),"Prediction provenance mismatch")
    require(prev.digest(labels)==m["labels_sha256"],"Label hash mismatch")
    truth=json.loads(labels.read_text()); by={x["id"]:x for x in truth}
    require(len(truth)==len(by)==len(rows)==48 and set(by)=={x["id"] for x in rows},"Label coverage")
    require([r["id"] for r in p["rows"]]==[r["id"] for r in rows],"Prediction coverage")
    scored=[]
    for x,r in zip(rows,p["rows"],strict=True):
        t=by[x["id"]]
        require(t["label"] in OUTCOMES and "2026-04-01"<=t["event_date"][:10]<"2026-05-01","Invalid label")
        require(r["baseline"]==x["baseline"] and r["ai"]==prev.symmetric_scores(r["forward"],r["reverse"]) and r["hybrid"]==prev.blend(r["baseline"],r["ai"]) and r["method_only"]==prev.method_only_blend(r["baseline"],r["ai"]),"Original arm drift")
        check_direct(r)
        scored.append(dict(**r,label=t["label"],event=t["event"]))
    require(len({r["event"] for r in scored})==4,"Event count drift")
    result={a:metrics(scored,a) for a in ARMS}
    d=result["direct"]
    require(d["paired"]["winner"]["changed"]==0,"Winner changed")
    passed=all(d["six_log_loss"]<result[a]["six_log_loss"] and d["winner_method_correct"]>result[a]["winner_method_correct"] and d["exact_correct_by_method"].get("SUB",0)>=result[a]["exact_correct_by_method"].get("SUB",0) for a in ("baseline","method_only"))
    sub={}
    for a,v in result.items():
        tp=v["method_correct_by_method"].get("SUB",0); pred=v["predicted_methods"].get("SUB",0); actual=v["actual_methods"].get("SUB",0)
        sub[a]=dict(method_true_positive=tp,predicted=pred,actual=actual,recall=tp/actual if actual else None,precision=tp/pred if pred else None,exact_correct=v["exact_correct_by_method"].get("SUB",0))
    # Raw direct method argmax on the statistical-selected side, not hindsight winner.
    raw_pred=Counter();raw_correct=Counter()
    for r in scored:
        side=derive(r["baseline"])["winner"]
        method=max(METHODS,key=r["direct_raw"][side]["symmetric"].get)
        raw_pred[method]+=1
        raw_correct[method]+=method==r["label"][2:]
    raw=[r["direct_raw"][s] for r in scored for s in ("A","B")]
    report=dict(**provenance(),schema="WSHLX_HYBRID_V03_GRADE_V1",events=4,metrics=result,submission=sub,
        raw_direct_selected_side_predicted_methods=dict(raw_pred),raw_direct_selected_side_correct_methods=dict(raw_correct),
        mean_direct_orientation_tv=sum(r["orientation_tv"] for r in raw)/len(raw),
        mean_direct_label_mass=sum(sum(r["label_mass"]) for r in raw)/(2*len(raw)),
        prediction_sha256=prev.digest(predfile),labels_sha256=m["labels_sha256"],research_screen_passed=passed,promotion_authorized=False,
        limitations=m["limitations"]+["One retrospective month; no probability calibration or fine-tuning."])
    write(out,report);print(json.dumps(report,allow_nan=False))

def main():
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=("infer","merge","grade"));p.add_argument("--inputs",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    p.add_argument("--index",type=int);p.add_argument("--shards",type=Path);p.add_argument("--predictions",type=Path);p.add_argument("--labels",type=Path)
    a=p.parse_args()
    if a.mode=="infer":infer(a.inputs,a.index,a.output)
    elif a.mode=="merge":
        rows,_=cohort(a.inputs);write(a.output,combine(rows,[json.loads(x.read_text()) for x in sorted(a.shards.glob("shard-*.json"))]))
    else:grade(a.inputs,a.predictions,a.labels,a.output)
if __name__=="__main__":main()
