"""Registered v0.5 class-weighted fresh 96-fight LoRA screen. No validation read."""
import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

from wshlx_ufc.hybrid_ai_v01 import MODEL_ID, MODEL_REVISION

TRAIN_HASH="1749a86cffca279d574761e6162084ccc083c355a1c3210ddd811698c5d2e848"
SEED=604
LABELS=("1","2","3")

def require(ok,msg):
    if not ok:raise ValueError(msg)

def sample(root):
    m=json.loads((root/"manifest.json").read_text())
    p=root/"train.jsonl"
    require(m["schema"]=="WSHLX_HYBRID_SUPERVISED_METHOD_DATA_V1" and m["cutoff_exclusive"]=="2026-01-01" and m["training_performed"] is False,"Wrong corpus")
    require(hashlib.sha256(p.read_bytes()).hexdigest()==m["partitions"]["train"]["sha256"]==TRAIN_HASH,"Training hash mismatch")
    require(not (root/"validation.jsonl").exists(),"Validation corpus must not be present")
    rows=[json.loads(l) for l in p.read_text().splitlines()]
    groups=defaultdict(list)
    for r in rows:
        require(set(r)=={"fight_id","orientation","prompt","completion"} and r["completion"] in LABELS,"Invalid record")
        groups[r["fight_id"]].append(r)
    require(len(rows)==4028 and len(groups)==2014,"Corpus count drift")
    bylabel=defaultdict(list)
    for fid,g in groups.items():
        require(len(g)==2 and {r["orientation"] for r in g}=={0,1} and len({r["completion"] for r in g})==1,"Broken fight group")
        bylabel[g[0]["completion"]].append(fid)
    chosen=sorted(groups,key=lambda f:hashlib.sha256(("604|train|"+f).encode()).hexdigest())[:96]
    require(len(chosen)==96,"Wrong registered sample size")
    return [sorted(groups[f],key=lambda r:r["orientation"]) for f in chosen]

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    require(not a.output.exists(),"Never overwrite training output")
    groups=sample(a.data)
    counts={k:sum(g[0]["completion"]==k for g in groups) for k in LABELS}
    require(counts=={"1":34,"2":18,"3":44},"Registered sample counts drift")
    weights={k:len(groups)/(3*counts[k]) for k in LABELS}
    import torch
    from transformers import AutoTokenizer,AutoModelForCausalLM
    from peft import LoraConfig,get_peft_model
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    tokenizer=AutoTokenizer.from_pretrained(MODEL_ID,revision=MODEL_REVISION,trust_remote_code=False)
    base=AutoModelForCausalLM.from_pretrained(MODEL_ID,revision=MODEL_REVISION,trust_remote_code=False,
          torch_dtype=torch.bfloat16,low_cpu_mem_usage=True,use_safetensors=True)
    last=base.config.num_hidden_layers-1
    targets=[f"model.layers.{last}.self_attn.{name}" for name in ("q_proj","v_proj")]
    require(all(t in dict(base.named_modules()) for t in targets),"Unexpected model architecture")
    model=get_peft_model(base,LoraConfig(r=4,lora_alpha=8,lora_dropout=0.0,
                target_modules=targets,bias="none",task_type="CAUSAL_LM"))
    model.train()
    named={n:v for n,v in model.named_parameters() if v.requires_grad}
    require(bool(named) and all("lora_" in n and f"layers.{last}." in n for n in named),"Unexpected trainable parameters")
    before={n:v.detach().float().clone() for n,v in named.items()}
    opt=torch.optim.AdamW(list(named.values()),lr=1e-4,weight_decay=0.0)
    ids=[tokenizer.encode(i,add_special_tokens=False) for i in LABELS]
    require(all(len(i)==1 for i in ids) and len({i[0] for i in ids})==3,"Invalid label tokens")
    label_ids=[i[0] for i in ids]
    history=[]
    a.output.mkdir(parents=True,exist_ok=False)
    for step,g in enumerate(groups,1):
        opt.zero_grad(set_to_none=True)
        losses=[]
        for row in g:
            inputs=tokenizer.apply_chat_template([{"role":"user","content":row["prompt"]}],
                tokenize=True,add_generation_prompt=True,enable_thinking=False,return_tensors="pt",return_dict=True)
            logits=model(**inputs,use_cache=False,logits_to_keep=1).logits[0,-1].float()[label_ids]
            label=torch.tensor([LABELS.index(row["completion"])])
            loss=torch.nn.functional.cross_entropy(logits.unsqueeze(0),label)
            require(torch.isfinite(loss).item(),"Nonfinite loss")
            (weights[row["completion"]]*loss/2).backward()
            losses.append(float(loss.detach()))
        grad=float(torch.nn.utils.clip_grad_norm_(list(named.values()),1.0))
        require(math.isfinite(grad) and grad>0,"Invalid or absent gradient")
        opt.step()
        require(all(torch.isfinite(v).all().item() for v in named.values()),"Nonfinite adapter")
        record=dict(step=step,fight_id=g[0]["fight_id"],label=g[0]["completion"],mean_training_loss=sum(losses)/2,gradient_norm=grad,weight=weights[g[0]["completion"]],weighted_training_loss=weights[g[0]["completion"]]*sum(losses)/2)
        history.append(record)
        print("TRAIN_STEP",json.dumps(record),flush=True)
    delta={n:float((v.detach().float()-before[n]).norm()) for n,v in named.items()}
    require(all(math.isfinite(v) for v in delta.values()) and any(v>0 for v in delta.values()),"No learned adapter change")
    model.save_pretrained(a.output/"adapter",safe_serialization=True)
    weight=a.output/"adapter"/"adapter_model.safetensors"
    require(weight.exists(),"Missing adapter")
    report=dict(schema="WSHLX_HYBRID_LORA_V05_TRAIN_V1",model=MODEL_ID,revision=MODEL_REVISION,
        training_hash=TRAIN_HASH,seed=SEED,training_fights=len(groups),training_examples=2*len(groups),
        optimizer_steps=len(history),trainable_parameters=sum(v.numel() for v in named.values()),
        frozen_backbone=True,rank=4,alpha=8,target_modules=targets,learning_rate=1e-4,
        training_objective="Inverse-frequency weighted restricted three-token cross entropy on observed winner's method",class_weights=weights,
        history=history,training_sample_method_counts={k:sum(g[0]["completion"]==k for g in groups) for k in LABELS},parameter_change_norms=delta,adapter_sha256=hashlib.sha256(weight.read_bytes()).hexdigest(),
        validation_performed=False,actual_gradient_updates=True,research_only=True,promotion_authorized=False,
        limitations=["Fixed 96-fight subset; not full corpus training.",
          "Base weights unchanged; only low-rank adapter trained.","No validation or 2026 outcomes used."])
    (a.output/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(json.dumps(report,allow_nan=False))
if __name__=="__main__":main()
