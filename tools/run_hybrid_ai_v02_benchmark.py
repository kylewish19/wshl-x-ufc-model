"""Frozen February/March research experiment: four arms, no weight fitting."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import time
from run_hybrid_ai_v01_diagnostic import require, digest, write
from recover_hybrid_ai_v01_sharded import infer_rows
from wshlx_ufc.hybrid_ai_v01 import FEATURES, OUTCOMES, MODEL_ID, MODEL_REVISION, validate, derive, blend, symmetric_scores, load_scorer
from wshlx_ufc.hybrid_ai_v02 import method_only_blend

WINDOWS = {
 "development": ("2026-02-01","2026-03-01",40,3,"2db524a74a3f50a1202022b6922070ee309ba314d7ab1e55d028ddc7d8060228","a22cb428020f4023e03cb9e1ba9fb57bc90f577e6e58077604e08f046cbd2e34"),
 "evaluation": ("2026-03-01","2026-04-01",51,4,"4c57d8ddf42fb0b2567b01be862f3813bc35dd6c687f2db05c67eb0903766924","b83a5c3e0b735f3621be390869e3abf755d3476dc162ead56c0bf2b4152b4ce3"),
}
SIZE=6
ARMS=("baseline","ai","hybrid","method_only")

def cohort(window,root):
    start,end,n,events,ih,lh=WINDOWS[window]
    m=json.loads((root/"manifest.json").read_text())
    require(m["schema"]=="WSHLX_HYBRID_DIAGNOSTIC_COHORT_V1" and
            m["test_start"]==start and m["test_end_exclusive"]==end and
            m["training_end_exclusive"]==start and m["test_fights"]==n and m["events"]==events and
            m["historical_diagnostic_only"] is True and m["odds_used"] is False,"Cohort drift")
    require(digest(root/"inputs.json")==m["inputs_sha256"]==ih and m["labels_sha256"]==lh,"Hash mismatch")
    rows=json.loads((root/"inputs.json").read_text())
    require(len(rows)==len({r["id"] for r in rows})==n,"Missing or duplicate inputs")
    for r in rows:
        require(set(r)=={"id","A","B","rounds","baseline"} and set(r["A"])==set(r["B"])==set(FEATURES),"Invalid profile schema")
        validate(r["baseline"])
        require(type(r["rounds"]) is int and r["rounds"] in (3,5),"Invalid rounds")
    return rows,m

def provenance(window):
    return dict(window=window,inputs_sha256=WINDOWS[window][4],model=MODEL_ID,revision=MODEL_REVISION,historical_diagnostic_only=True,bet_authorized=False)

def infer(window,root,index,out):
    rows,m=cohort(window,root)
    require(0<=index<math.ceil(len(rows)/SIZE),"Invalid shard")
    require(not out.exists(),"Output exists")
    require(not (root/"labels.json").exists(),"Labels present during inference")
    import torch
    torch.set_num_threads(2)
    t=time.monotonic()
    pred=infer_rows(rows[index*SIZE:(index+1)*SIZE],load_scorer())
    for r in pred:r["method_only"]=method_only_blend(r["baseline"],r["ai"])
    write(out,dict(**provenance(window),schema="WSHLX_HYBRID_V02_SHARD_V1",index=index,rows=pred,runtime_seconds=time.monotonic()-t))

def combine(window,rows,parts):
    k=math.ceil(len(rows)/SIZE)
    require(len(parts)==k,"Incomplete shards")
    by={p["index"]:p for p in parts}
    require(set(by)==set(range(k)),"Duplicate or invalid shard index")
    result=[]
    for i in range(k):
        p=by[i]
        require(p["schema"]=="WSHLX_HYBRID_V02_SHARD_V1" and all(p[a]==b for a,b in provenance(window).items()),"Provenance mismatch")
        expected=rows[i*SIZE:(i+1)*SIZE]
        require([r["id"] for r in p["rows"]]==[x["id"] for x in expected],"Shard coverage mismatch")
        for x,r in zip(expected,p["rows"],strict=True):
            require(r["baseline"]==x["baseline"] and r["ai"]==symmetric_scores(r["forward"],r["reverse"]) and r["hybrid"]==blend(r["baseline"],r["ai"]) and r["method_only"]==method_only_blend(r["baseline"],r["ai"]),"Arithmetic drift")
            require(len(r["label_mass"])==2 and all(math.isfinite(z) and 0<=z<=1 for z in r["label_mass"]),"Invalid token mass")
            tv=.5*sum(abs(r["forward"][j]-r["reverse"][("B" if j[0]=="A" else "A")+j[1:]]) for j in OUTCOMES)
            require(r["orientation_tv"]==tv,"Orientation metric drift")
            for s in ("A","B"):
                require(math.isclose(sum(r["baseline"][j] for j in OUTCOMES if j[0]==s),sum(r["method_only"][j] for j in OUTCOMES if j[0]==s),rel_tol=0,abs_tol=1e-12),"Winner drift")
            result.append(r)
    require(len(result)==len(rows)==len({r["id"] for r in result}),"Coverage failure")
    return dict(**provenance(window),schema="WSHLX_HYBRID_V02_PREDICTIONS_V1",rows=result)

def selections(r,arm):
    q=validate(r[arm])
    # Preserve baseline side including exact numerical ties.
    w=derive(r["baseline"] if arm=="method_only" else q)["winner"]
    method=max((k for k in OUTCOMES if k[0]==w),key=q.get)
    return w,method,max(OUTCOMES,key=q.get)

def metrics(rows,arm):
    n=len(rows); ll=[]; br=[]; win=exact=argmax=method=0
    predicted=Counter(); actual=Counter(); exact_by=Counter(); method_by=Counter()
    paired={m:Counter(changed=0,corrected=0,regressed=0) for m in ("winner","winner_method","argmax")}
    for r in rows:
        y=r["label"]; q=r[arm]; w,e,a=selections(r,arm)
        truth=(y[0],y,y); base=selections(r,"baseline")
        ll.append(-math.log(max(q[y],1e-15)))
        br.append(sum((q[k]-(k==y))**2 for k in OUTCOMES))
        win+=w==y[0];exact+=e==y;argmax+=a==y;method+=e[2:]==y[2:]
        predicted[e[2:]]+=1;actual[y[2:]]+=1
        exact_by[y[2:]]+=e==y;method_by[y[2:]]+=e[2:]==y[2:]
        for name,b,c,t in zip(paired,base,(w,e,a),truth):
            paired[name]["changed"]+=b!=c
            paired[name]["corrected"]+=b!=t and c==t
            paired[name]["regressed"]+=b==t and c!=t
    return dict(n=n,six_log_loss=sum(ll)/n,six_brier=sum(br)/n,winner_correct=win,winner_method_correct=exact,exact_argmax_correct=argmax,method_correct_ignoring_winner=method,predicted_methods=dict(predicted),actual_methods=dict(actual),exact_correct_by_method=dict(exact_by),method_correct_by_method=dict(method_by),paired={k:dict(v) for k,v in paired.items()})

def grade(window,root,predfile,labels,out):
    rows,m=cohort(window,root); start,end,n,events,ih,lh=WINDOWS[window]
    require(digest(labels)==lh,"Label hash mismatch")
    p=json.loads(predfile.read_text())
    require(p["schema"]=="WSHLX_HYBRID_V02_PREDICTIONS_V1" and all(p[a]==b for a,b in provenance(window).items()),"Wrong predictions")
    truth=json.loads(labels.read_text()); by={x["id"]:x for x in truth}
    require(len(truth)==len(by)==n and set(by)=={x["id"] for x in rows},"Label coverage mismatch")
    require([x["id"] for x in p["rows"]]==[x["id"] for x in rows],"Prediction ID mismatch")
    scored=[]
    for x,r in zip(rows,p["rows"],strict=True):
        y=by[x["id"]]
        require(y["label"] in OUTCOMES and start<=y["event_date"][:10]<end,"Invalid label")
        require(r["baseline"]==x["baseline"] and r["ai"]==symmetric_scores(r["forward"],r["reverse"]) and r["hybrid"]==blend(r["baseline"],r["ai"]) and r["method_only"]==method_only_blend(r["baseline"],r["ai"]),"Prediction drift")
        scored.append(dict(**r,label=y["label"],event=y["event"]))
    require(len({r["event"] for r in scored})==events,"Event coverage mismatch")
    allmetrics={a:metrics(scored,a) for a in ARMS}
    b,v=allmetrics["baseline"],allmetrics["method_only"]
    require(v["paired"]["winner"]["changed"]==0,"Winner selection changed")
    passed=v["six_log_loss"]<b["six_log_loss"] and v["winner_method_correct"]>b["winner_method_correct"]
    report=dict(**provenance(window),schema="WSHLX_HYBRID_V02_GRADE_V1",events=events,metrics=allmetrics,mean_orientation_tv=sum(r["orientation_tv"] for r in scored)/n,mean_label_mass=sum(sum(r["label_mass"]) for r in scored)/(2*n),prediction_sha256=digest(predfile),labels_sha256=lh,research_screen_passed=passed if window=="evaluation" else None,promotion_authorized=False,limitations=m["limitations"]+["Small retrospective window; no tuning or promotion from these results"])
    write(out,report);print(json.dumps(report,allow_nan=False))

def main():
    p=argparse.ArgumentParser();p.add_argument("mode",choices=("infer","merge","grade"));p.add_argument("--window",choices=WINDOWS,required=True);p.add_argument("--inputs",type=Path,required=True);p.add_argument("--output",type=Path,required=True);p.add_argument("--index",type=int);p.add_argument("--shards",type=Path);p.add_argument("--predictions",type=Path);p.add_argument("--labels",type=Path)
    a=p.parse_args()
    if a.mode=="infer":infer(a.window,a.inputs,a.index,a.output)
    elif a.mode=="merge":
        rows,_=cohort(a.window,a.inputs)
        write(a.output,combine(a.window,rows,[json.loads(x.read_text()) for x in sorted(a.shards.glob("shard-*.json"))]))
    else:grade(a.window,a.inputs,a.predictions,a.labels,a.output)
if __name__=="__main__":main()
