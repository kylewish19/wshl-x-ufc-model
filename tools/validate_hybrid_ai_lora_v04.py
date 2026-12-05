"""Locked 64-fight v0.4 conditional method screen.

Separate validation inputs from labels before scoring. Compare the same
frozen backbone with and without the registered adapter. This is conditional
on the observed winner, not a prospective winner prediction.
"""
import argparse
from collections import defaultdict, Counter
import hashlib
import json
import math
from pathlib import Path
from wshlx_ufc.hybrid_ai_v01 import MODEL_ID, MODEL_REVISION
from wshlx_ufc.hybrid_ai_v03 import METHODS, validate_methods, symmetric_methods

TRAIN_HASH="1749a86cffca279d574761e6162084ccc083c355a1c3210ddd811698c5d2e848"
VAL_HASH="820ccb3591080469aa506cabf0a4d4b0eb1777b0ad176d58dac435ade6ae7d72"
ADAPTER_HASH="b486d2a60d1a092f5fb141e7b61cbdd0154e964ee037d9971d035fab60ddb006"
SIZE=4
N=64
LABELS=dict(zip(("1","2","3"),METHODS))
ARMS=("base","adapted")

def require(ok,msg):
    if not ok:raise ValueError(msg)

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def write(p,x):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open("x") as f:json.dump(x,f,indent=2,allow_nan=False)

def read(p):return json.loads(p.read_text())

def sample(root):
    m=read(root/"manifest.json")
    p=root/"validation.jsonl"
    require(sha(p)==m["partitions"]["validation"]["sha256"]==VAL_HASH,"Wrong validation corpus")
    require(m["partitions"]["train"]["sha256"]==TRAIN_HASH and m["cutoff_exclusive"]=="2026-01-01","Manifest drift")
    require(not (root/"train.jsonl").exists(),"Training data in validation job")
    groups=defaultdict(list)
    rows=[json.loads(l) for l in p.read_text().splitlines()]
    for r in rows:
        require(set(r)=={"fight_id","orientation","prompt","completion"} and r["completion"] in LABELS,"Invalid record")
        groups[r["fight_id"]].append(r)
    require(len(rows)==1024 and len(groups)==512,"Corpus size drift")
    for g in groups.values():
        require(len(g)==2 and {r["orientation"] for r in g}=={0,1} and len({r["completion"] for r in g})==1,"Invalid group")
    ids=sorted(groups,key=lambda f:hashlib.sha256(("604|validation|"+f).encode()).hexdigest())[:N]
    inputs=[]; labels=[]
    for f in ids:
        g=sorted(groups[f],key=lambda r:r["orientation"])
        inputs.append(dict(id=f,prompts=[r["prompt"] for r in g]))
        labels.append(dict(id=f,method=LABELS[g[0]["completion"]]))
    require(set(r["method"] for r in labels)==set(METHODS),"Registered sample lacks class; do not resample")
    return inputs,labels

def provenance():
    return dict(model=MODEL_ID,revision=MODEL_REVISION,adapter_sha256=ADAPTER_HASH,
                validation_corpus_sha256=VAL_HASH,conditional_on_observed_winner=True,
                research_only=True,promotion_authorized=False)

def prepare(root,out):
    x,y=sample(root)
    require(not out.exists(),"Existing output")
    write(out/"inputs.json",x);write(out/"labels.json",y)
    write(out/"manifest.json",dict(**provenance(),schema="WSHLX_LORA_V04_SCREEN_INPUT_V1",
                                  n=N,inputs_sha256=sha(out/"inputs.json"),labels_sha256=sha(out/"labels.json")))
    print("LOCKED_VALIDATION_INPUTS",sha(out/"inputs.json"),"LABEL_HASH",sha(out/"labels.json"))

def inputs(root):
    m=read(root/"manifest.json")
    require(m["schema"]=="WSHLX_LORA_V04_SCREEN_INPUT_V1" and m["n"]==N and all(m[k]==v for k,v in provenance().items()),"Wrong manifest")
    require(sha(root/"inputs.json")==m["inputs_sha256"],"Input hash mismatch")
    rows=read(root/"inputs.json")
    require(len(rows)==len({r["id"] for r in rows})==N,"Input coverage")
    require(all(set(r)=={"id","prompts"} and len(r["prompts"])==2 for r in rows),"Prompt schema")
    return rows,m

def load(adapter):
    import torch
    from transformers import AutoTokenizer,AutoModelForCausalLM
    from peft import PeftModel
    r=read(adapter/"report.json")
    require(r["schema"]=="WSHLX_HYBRID_LORA_V04_TRAIN_V1" and r["training_hash"]==TRAIN_HASH and r["model"]==MODEL_ID and r["revision"]==MODEL_REVISION and r["optimizer_steps"]==96 and r["validation_performed"] is False,"Wrong training provenance")
    require(sha(adapter/"adapter"/"adapter_model.safetensors")==r["adapter_sha256"]==ADAPTER_HASH,"Adapter hash mismatch")
    torch.set_num_threads(2)
    tokenizer=AutoTokenizer.from_pretrained(MODEL_ID,revision=MODEL_REVISION,trust_remote_code=False)
    base=AutoModelForCausalLM.from_pretrained(MODEL_ID,revision=MODEL_REVISION,trust_remote_code=False,torch_dtype=torch.bfloat16,low_cpu_mem_usage=True,use_safetensors=True)
    model=PeftModel.from_pretrained(base,adapter/"adapter",is_trainable=False).eval()
    ids=[tokenizer.encode(k,add_special_tokens=False) for k in LABELS]
    require(all(len(x)==1 for x in ids) and len({x[0] for x in ids})==3,"Invalid token labels")
    ids=[x[0] for x in ids]
    def score(prompt,arm):
        import contextlib
        context=model.disable_adapter() if arm=="base" else contextlib.nullcontext()
        x=tokenizer.apply_chat_template([{"role":"user","content":prompt}],tokenize=True,
            add_generation_prompt=True,enable_thinking=False,return_tensors="pt",return_dict=True)
        with context,torch.inference_mode():
            logits=model(**x,use_cache=False,logits_to_keep=1).logits[0,-1].float()
            q=torch.softmax(logits[ids],dim=0).tolist()
            mass=float(torch.softmax(logits,dim=0)[ids].sum())
        require(math.isfinite(mass) and 0<=mass<=1,"Invalid token mass")
        return validate_methods(dict(zip(METHODS,q))),mass
    return score

def infer_rows(rows,score):
    out=[]
    for x in rows:
        r=dict(id=x["id"])
        for arm in ARMS:
            f,fm=score(x["prompts"][0],arm);rev,rm=score(x["prompts"][1],arm)
            r[arm]=dict(forward=f,reverse=rev,q=symmetric_methods(f,rev),mass=[fm,rm],
                        tv=.5*sum(abs(f[k]-rev[k]) for k in METHODS))
        out.append(r)
        print("VALIDATION_PROGRESS",len(out),len(rows),flush=True)
    return out

def infer(root,adapter,index,out):
    rows,m=inputs(root)
    require(not (root/"labels.json").exists(),"Labels present in inference job")
    require(0<=index<N//SIZE,"Invalid shard")
    write(out,dict(**provenance(),schema="WSHLX_LORA_V04_SCREEN_SHARD_V1",index=index,
                   inputs_sha256=m["inputs_sha256"],rows=infer_rows(rows[index*SIZE:(index+1)*SIZE],load(adapter))))

def check_row(r):
    for arm in ARMS:
        x=r[arm];require(x["q"]==symmetric_methods(x["forward"],x["reverse"]),"Score drift")
        require(len(x["mass"])==2 and all(math.isfinite(m) and 0<=m<=1 for m in x["mass"]),"Mass drift")
        require(x["tv"]==.5*sum(abs(x["forward"][k]-x["reverse"][k]) for k in METHODS),"TV drift")

def combine(rows,parts,inputhash):
    require(len(parts)==N//SIZE,"Missing shards")
    by={p["index"]:p for p in parts}
    require(set(by)==set(range(N//SIZE)),"Duplicate or invalid shard")
    out=[]
    for i in range(N//SIZE):
        p=by[i]
        require(p["schema"]=="WSHLX_LORA_V04_SCREEN_SHARD_V1" and p["inputs_sha256"]==inputhash and all(p[k]==v for k,v in provenance().items()),"Shard provenance")
        require([r["id"] for r in p["rows"]]==[r["id"] for r in rows[i*SIZE:(i+1)*SIZE]],"Shard coverage")
        for r in p["rows"]:check_row(r)
        out+=p["rows"]
    return dict(**provenance(),schema="WSHLX_LORA_V04_SCREEN_PREDICTIONS_V1",inputs_sha256=inputhash,rows=out)

def metrics(rows,arm):
    n=len(rows);actual=Counter();pred=Counter();tp=Counter();conf=defaultdict(Counter)
    ll=br=0.0;changed=corrected=regressed=0
    for r in rows:
        y=r["method"];q=r[arm]["q"];k=max(METHODS,key=q.get);b=max(METHODS,key=r["base"]["q"].get)
        actual[y]+=1;pred[k]+=1;tp[y]+=k==y;conf[y][k]+=1
        ll-=math.log(max(q[y],1e-15));br+=sum((q[j]-(j==y))**2 for j in METHODS)
        changed+=b!=k;corrected+=b!=y and k==y;regressed+=b==y and k!=y
    per={k:dict(actual=actual[k],predicted=pred[k],correct=tp[k],
            recall=tp[k]/actual[k] if actual[k] else None,
            precision=tp[k]/pred[k] if pred[k] else None) for k in METHODS}
    require(all(actual[k]>0 for k in METHODS),"Missing actual class")
    return dict(n=n,correct=sum(tp.values()),log_loss=ll/n,brier=br/n,
                macro_recall=sum(per[k]["recall"] for k in METHODS)/3,
                by_method=per,confusion={k:dict(v) for k,v in conf.items()},
                changed=changed,corrected=corrected,regressed=regressed,
                mean_orientation_tv=sum(r[arm]["tv"] for r in rows)/n,
                mean_label_mass=sum(sum(r[arm]["mass"]) for r in rows)/(2*n))

def grade(root,predfile,labels,out):
    x,m=inputs(root);p=read(predfile);y=read(labels)
    require(sha(labels)==m["labels_sha256"],"Label hash mismatch")
    require(p["schema"]=="WSHLX_LORA_V04_SCREEN_PREDICTIONS_V1" and p["inputs_sha256"]==m["inputs_sha256"] and all(p[k]==v for k,v in provenance().items()),"Prediction provenance")
    require([r["id"] for r in p["rows"]]==[r["id"] for r in x]==[r["id"] for r in y],"Prediction/label coverage")
    rows=[]
    for r,t in zip(p["rows"],y,strict=True):
        check_row(r);require(t["method"] in METHODS,"Invalid truth")
        rows.append(dict(**r,method=t["method"]))
    scores={a:metrics(rows,a) for a in ARMS};b,v=scores["base"],scores["adapted"]
    passed=v["log_loss"]<b["log_loss"] and v["correct"]>b["correct"] and v["by_method"]["SUB"]["correct"]>=b["by_method"]["SUB"]["correct"]
    result=dict(**provenance(),schema="WSHLX_LORA_V04_SCREEN_GRADE_V1",metrics=scores,
                prediction_sha256=sha(predfile),labels_sha256=sha(labels),research_screen_passed=passed,
                limitations=["64-fight 2025 validation subset; observed winner supplied. Not winner or winner-method forecast accuracy.",
                             "No 2026 evaluation or betting authorization."])
    write(out,result);print(json.dumps(result,allow_nan=False))

def main():
    p=argparse.ArgumentParser();p.add_argument("mode",choices=("prepare","infer","merge","grade"))
    p.add_argument("--inputs",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    p.add_argument("--adapter",type=Path);p.add_argument("--index",type=int);p.add_argument("--shards",type=Path)
    p.add_argument("--predictions",type=Path);p.add_argument("--labels",type=Path)
    a=p.parse_args()
    if a.mode=="prepare":prepare(a.inputs,a.output)
    elif a.mode=="infer":infer(a.inputs,a.adapter,a.index,a.output)
    elif a.mode=="merge":
        x,m=inputs(a.inputs);write(a.output,combine(x,[read(f) for f in sorted(a.shards.glob("shard-*.json"))],m["inputs_sha256"]))
    else:grade(a.inputs,a.predictions,a.labels,a.output)
if __name__=="__main__":main()
