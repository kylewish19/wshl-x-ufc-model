"""Hybrid AI v0.3: direct conditional method scoring, research only.

Ask how the designated fighter would win, conditional on that fighter winning.
Do not ask the language model to choose a winner. Evaluate both profile orders
for each designated winner to reduce position sensitivity. Keep statistical
winner marginals and the registered 15% method blend.
"""
import json
import math
from wshlx_ufc.hybrid_ai_v01 import (
    MODEL_ID, MODEL_REVISION, OUTCOMES, WEIGHT, anonymous_profile, validate,
)
from wshlx_ufc.hybrid_ai_v02 import method_only_blend

METHODS=("KO","SUB","DEC")

def validate_methods(q):
    if set(q)!=set(METHODS) or any(not isinstance(v,(int,float)) or not math.isfinite(v) or v<0 for v in q.values()) or not math.isclose(sum(q.values()),1,abs_tol=1e-6):
        raise ValueError("Invalid conditional method scores")
    return dict(q)

def conditional_prompt(a,b,rounds,winner):
    if type(rounds) is not int or rounds not in (3,5) or winner not in ("A","B"):
        raise ValueError("Invalid rounds or designated winner")
    data=json.dumps(dict(scheduled_rounds=rounds,A=anonymous_profile(a),B=anonymous_profile(b)),sort_keys=True,allow_nan=False)
    return (
        "Analyze an anonymized professional MMA matchup using ONLY the supplied pre-fight UFC history. "
        "null means missing evidence, not zero. Rates use prior bouts as denominators for win/loss/finish rates; "
        "per15 is per 15 minutes, per_min is per minute, control is seconds per 15 minutes. "
        "Avoid inferring missing statistics or fighter identity. "
        "Consider striking offense and defense, takedowns, submission attempts and losses, control, "
        "durability, sample size, age, reach, recent form and scheduled duration. "
        f"Assume Fighter {winner} wins. Do NOT decide which fighter wins. Conditional on Fighter {winner} winning, "
        "which single method is most likely? Consider all three methods. "
        "Answer exactly one digit: 1=KO/TKO; 2=submission; 3=decision. "
        "Conditional on a decisive result (no draw, no contest or DQ).\n"+data
    )

def symmetric_methods(f,r):
    f,r=validate_methods(f),validate_methods(r)
    return validate_methods({k:(f[k]+r[k])/2 for k in METHODS})

def direct_conditional_joint(a,b):
    a,b=validate_methods(a),validate_methods(b)
    # Arbitrary equal side mass: method_only_blend normalizes it away.
    # This is not an AI winner forecast.
    return validate({k:.5*(a if k[0]=="A" else b)[k[2:]] for k in OUTCOMES})

def direct_method_blend(baseline,a,b):
    return method_only_blend(baseline,direct_conditional_joint(a,b))

def load_direct_scorer():
    import torch
    from transformers import AutoTokenizer,AutoModelForCausalLM
    tokenizer=AutoTokenizer.from_pretrained(MODEL_ID,revision=MODEL_REVISION,trust_remote_code=False)
    model=AutoModelForCausalLM.from_pretrained(MODEL_ID,revision=MODEL_REVISION,
        trust_remote_code=False,torch_dtype=torch.bfloat16,low_cpu_mem_usage=True,use_safetensors=True).eval()
    ids=[tokenizer.encode(str(i),add_special_tokens=False) for i in range(1,4)]
    if any(len(x)!=1 for x in ids) or len({x[0] for x in ids})!=3:
        raise ValueError("Three distinct single-token labels required")
    labels=[x[0] for x in ids]
    def score(a,b,rounds,winner):
        messages=[{"role":"user","content":conditional_prompt(a,b,rounds,winner)}]
        inputs=tokenizer.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,
            enable_thinking=False,return_tensors="pt",return_dict=True)
        with torch.inference_mode():
            logits=model(**inputs,use_cache=False).logits[0,-1].float()
            q=torch.softmax(logits[labels],dim=0).tolist()
            mass=float(torch.softmax(logits,dim=0)[labels].sum())
        return validate_methods(dict(zip(METHODS,q))),mass
    return score

def score_both_winners(score,a,b,rounds):
    raw={}
    for side,other in (("A","B"),("B","A")):
        f,fm=score(a,b,rounds,side)
        r,rm=score(b,a,rounds,other)
        if not all(math.isfinite(m) and 0<=m<=1 for m in (fm,rm)):
            raise ValueError("Invalid label mass")
        raw[side]=dict(forward=f,reverse=r,symmetric=symmetric_methods(f,r),label_mass=[fm,rm],
                       orientation_tv=.5*sum(abs(f[k]-r[k]) for k in METHODS))
    return raw
