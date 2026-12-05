"""Hybrid AI v0.1: anonymized six-outcome research adapter.

No sportsbook odds, outcomes, fighter identities or incumbent predictions in the
language-model prompt. Scores are relative next-token likelihoods, NOT calibrated
probabilities. Fixed 15% arithmetic blend is a preregistered candidate only.
"""
import json
import math

MODEL_ID = "Qwen/Qwen3-1.7B"
MODEL_REVISION = "026ef898ee93472ecf27df9ea89c651fba82ad6a"
OUTCOMES = ("A_KO", "A_SUB", "A_DEC", "B_KO", "B_SUB", "B_DEC")
FEATURES = (
    "prior_bouts", "win_rate", "finish_win_rate", "ko_win_rate", "sub_win_rate",
    "ko_loss_rate", "sub_loss_rate", "kd_for_per15", "kd_against_per15",
    "sig_landed_per_min", "sig_absorbed_per_min", "sig_accuracy", "sig_defense",
    "td_landed_per15", "td_attempts_per15", "td_accuracy", "td_defense",
    "sub_att_per15", "sub_att_against_per15", "ctrl_for_per15",
    "ctrl_against_per15", "r3_retention", "recent5_win_rate",
    "recent5_finish_rate", "recent5_sig_diff_per_min", "days_since_last",
    "age_years", "height_inches", "reach_inches", "southpaw",
    "paired_stats_bouts", "paired_stats_minutes",
)
WEIGHT = 0.15

def anonymous_profile(summary):
    # Only explicit pre-fight numeric fields; never pass names, notes or raw metadata.
    result = {}
    for key in FEATURES:
        value = summary.get(key)
        if value is None:
            result[key] = None
        elif isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("Expected numeric pre-fight value: " + key)
        else:
            result[key] = round(value, 2) if math.isfinite(value) else None
    return result

def prompt(a, b, rounds):
    if type(rounds) is not int or rounds not in (3, 5):
        raise ValueError("Unsupported scheduled rounds")
    data = json.dumps({"scheduled_rounds": rounds, "A": anonymous_profile(a),
                       "B": anonymous_profile(b)}, sort_keys=True, allow_nan=False)
    return (
        "Analyze an anonymized professional MMA matchup using ONLY the supplied "
        "pre-fight UFC history. null means missing evidence, not zero. Rates use "
        "prior bouts as denominators for win/loss/finish rates; per15 is per 15 "
        "minutes, per_min is per minute, control is seconds per 15 minutes. "
        "Avoid inferring missing statistics or fighter identity. Consider "
        "sample size, striking offense and defense, takedowns, submissions, "
        "durability, age, reach, recent form and scheduled duration. "
        "Choose the most likely single outcome. Answer exactly one digit: "
        "1=A KO/TKO; 2=A submission; 3=A decision; "
        "4=B KO/TKO; 5=B submission; 6=B decision. "
        "Conditional on a decisive result (no draw, no contest or DQ).\n" + data
    )

def validate(q):
    if set(q) != set(OUTCOMES):
        raise ValueError("Exactly six outcomes required")
    if any(not isinstance(x, (int, float)) or not math.isfinite(x) or x < 0
           for x in q.values()) or not math.isclose(sum(q.values()), 1, abs_tol=1e-6):
        raise ValueError("Invalid normalized six-outcome distribution")
    return dict(q)

def symmetric_scores(forward, reverse):
    f, r = validate(forward), validate(reverse)
    return validate({k: (f[k] + r[("B" if k[0] == "A" else "A") + k[1:]]) / 2
                     for k in OUTCOMES})

def blend(reference, llm):
    p, q = validate(reference), validate(llm)
    return validate({k: (1-WEIGHT)*p[k] + WEIGHT*q[k] for k in OUTCOMES})

def derive(q):
    q = validate(q)
    pa = sum(q[k] for k in OUTCOMES[:3])
    side = "A" if pa >= 0.5 else "B"
    return {"winner_p_a": pa, "winner": side,
            "winner_conditional_method": max((k for k in OUTCOMES if k[0] == side),
                                             key=q.get).split("_")[1],
            "most_likely_exact_outcome": max(OUTCOMES, key=q.get),
            "six_joint": q}

def load_scorer():
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION,
                                               trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION, trust_remote_code=False,
        torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, use_safetensors=True).eval()
    ids = [tokenizer.encode(str(i), add_special_tokens=False) for i in range(1, 7)]
    if any(len(x) != 1 for x in ids) or len({x[0] for x in ids}) != 6:
        raise ValueError("Six distinct single-token labels required")
    labels = [x[0] for x in ids]

    def score(a, b, rounds):
        messages = [{"role":"user", "content":prompt(a,b,rounds)}]
        inputs = tokenizer.apply_chat_template(messages, tokenize=True,
                   add_generation_prompt=True, enable_thinking=False,
                   return_tensors="pt", return_dict=True)
        with torch.inference_mode():
            logits = model(**inputs, use_cache=False).logits[0, -1].float()
            q = torch.softmax(logits[labels], dim=0).tolist()
            mass = float(torch.softmax(logits, dim=0)[labels].sum())
        return validate(dict(zip(OUTCOMES,q))), mass
    return score
