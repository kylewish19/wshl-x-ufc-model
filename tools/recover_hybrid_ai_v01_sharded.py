"""Recovery for the original 24-fight diagnostic, not a new experiment.
Four disjoint six-fight shards, unchanged prompts, model revision, arithmetic
and cohort. Only run after original benchmark terminates unsuccessfully.
"""
import argparse
import json
import math
from pathlib import Path
import time
from run_hybrid_ai_v01_diagnostic import inputs, require, write
from wshlx_ufc.hybrid_ai_v01 import (
    MODEL_ID, MODEL_REVISION, OUTCOMES, load_scorer, symmetric_scores, blend, validate,
)
PIN = "cd37ef7c6cb7bd46c3b0e96035abe5afe574325dc42071d46d74bafcd4410294"
SHARDS = 4
SIZE = 6

def get_cohort(root):
    rows, m = inputs(root)
    require(len(rows) == SHARDS*SIZE and m["inputs_sha256"] == PIN,
            "Locked cohort mismatch")
    return rows

def infer_rows(rows, score):
    predictions = []
    for i, x in enumerate(rows, 1):
        f, fm = score(x["A"], x["B"], x["rounds"])
        r, rm = score(x["B"], x["A"], x["rounds"])
        require(all(math.isfinite(z) and 0 <= z <= 1 for z in (fm, rm)), "Invalid token mass")
        q = symmetric_scores(f, r)
        p = blend(x["baseline"], q)
        reversed_aligned = {k:r[("B" if k[0]=="A" else "A")+k[1:]] for k in OUTCOMES}
        tv = 0.5*sum(abs(f[k]-reversed_aligned[k]) for k in OUTCOMES)
        predictions.append({"id":x["id"],"baseline":x["baseline"],"ai":q,
                            "hybrid":p,"forward":f,"reverse":r,
                            "label_mass":[fm,rm],"orientation_tv":tv})
        print("SHARD_PROGRESS",i,len(rows),flush=True)
    return predictions

def common():
    return dict(inputs_sha256=PIN,model=MODEL_ID,revision=MODEL_REVISION,
                historical_diagnostic_only=True,bet_authorized=False)

def shard(root, out, idx):
    require(0 <= idx < SHARDS and not out.exists(),"Invalid shard or existing output")
    rows=get_cohort(root)
    import torch
    torch.set_num_threads(2)
    start=time.monotonic()
    scores=infer_rows(rows[idx*SIZE:(idx+1)*SIZE],load_scorer())
    write(out,dict(**common(),schema="WSHLX_HYBRID_DIAGNOSTIC_SHARD_V1",
                   shard=idx,rows=scores,runtime_seconds=time.monotonic()-start))

def combine(rows, parts):
    require(len(rows)==SHARDS*SIZE and len(parts)==SHARDS,"Incomplete cohort or shard set")
    by_idx={p["shard"]:p for p in parts}
    require(set(by_idx)==set(range(SHARDS)),"Duplicate or invalid shard index")
    merged=[]
    for idx in range(SHARDS):
        p=by_idx[idx]
        require(p["schema"]=="WSHLX_HYBRID_DIAGNOSTIC_SHARD_V1" and
                all(p[k]==v for k,v in common().items()),"Shard provenance mismatch")
        expected=rows[idx*SIZE:(idx+1)*SIZE]
        require([r["id"] for r in p["rows"]]==[r["id"] for r in expected],"Shard IDs mismatch")
        for x,r in zip(expected,p["rows"],strict=True):
            require(r["baseline"]==x["baseline"] and symmetric_scores(r["forward"],r["reverse"])==r["ai"]
                    and blend(r["baseline"],r["ai"])==r["hybrid"],"Prediction arithmetic mismatch")
            require(len(r["label_mass"])==2 and all(math.isfinite(m) and 0<=m<=1 for m in r["label_mass"]),"Invalid label mass")
            tv=0.5*sum(abs(r["forward"][k]-r["reverse"][("B" if k[0]=="A" else "A")+k[1:]]) for k in OUTCOMES)
            require(r["orientation_tv"]==tv,"Orientation diagnostic mismatch")
            merged.append(r)
    require(len({r["id"] for r in merged})==len(merged)==24,"Duplicate or missing fights")
    return dict(**common(),schema="WSHLX_HYBRID_DIAGNOSTIC_PREDICTIONS_V1",
                rows=merged,runtime_seconds=sum(p["runtime_seconds"] for p in parts),
                recovery="four independent six-fight shards; summed runtime, not wall time")

def main():
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=("infer","merge"))
    p.add_argument("--inputs",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--index",type=int)
    p.add_argument("--shards",type=Path,nargs=4)
    args=p.parse_args()
    if args.mode=="infer":
        require(args.index is not None and args.shards is None,"Specify one index")
        shard(args.inputs,args.output,args.index)
    else:
        require(args.shards is not None and args.index is None,"Specify all four shards")
        write(args.output,combine(get_cohort(args.inputs),[json.loads(x.read_text()) for x in args.shards]))
if __name__=="__main__":
    main()
