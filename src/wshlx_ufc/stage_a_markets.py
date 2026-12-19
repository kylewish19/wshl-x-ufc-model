"""Odds-blind market summaries; portable extraction of Qatar/334 Stage A rules."""
from math import isfinite
METHODS=("KO","SUB","DEC")
KEYS={f"{s}_{m}" for s in "AB" for m in METHODS}
TIMING=(
 ("GTD_YES","Fight goes distance YES","goes_distance"),
 ("GTD_NO","Fight goes distance NO","goes_distance"),
 ("OVER_1.5","Over 1.5 rounds","total_rounds"),
 ("UNDER_1.5","Under 1.5 rounds","total_rounds"),
 ("OVER_2.5","Over 2.5 rounds","total_rounds"),
 ("UNDER_2.5","Under 2.5 rounds","total_rounds"),
 ("ROUND_3_STARTS_YES","Round 3 starts YES","round_to_start"),
 ("ROUND_3_STARTS_NO","Round 3 starts NO","round_to_start"),
)

def probability(x):
    if isinstance(x,bool) or not isfinite(float(x)) or not 0<=float(x)<=1:
        raise ValueError("Invalid probability")
    return float(x)

def joint(j):
    if set(j)!=KEYS:raise ValueError("Expected six joint states")
    q={k:probability(v) for k,v in j.items()}
    if abs(sum(q.values())-1)>1e-8:raise ValueError("Joint mass")
    return q

def conditional(q,side):
    vals={m:q[f"{side}_{m}"] for m in METHODS}
    total=sum(vals.values())
    return {m:v/total if total else 0. for m,v in vals.items()}

def method_summary(row):
    a,b=row["a"],row["b"]
    if a==b:raise ValueError("Distinct fighters")
    views=(row, row["historical_shadow"],row["oof_unified_shadow"])
    picks=(row["winner_reference_pick"],views[1]["winner_pick"],views[2]["winner_pick"])
    if any(p not in (a,b) for p in picks):raise ValueError("Invalid fighter pick")
    sides=["A" if p==a else "B" for p in picks]
    q=[joint(row["joint_calibrated"]),joint(views[1]["joint_method"]),joint(views[2]["joint_method"])]
    sim=joint(row["joint_calibrated_sim_10000"])
    side=sides[0]
    ref=row[f"method_if_{side.lower()}_wins_calibrated"]
    if set(ref)!=set(METHODS):raise ValueError("Conditional method keys")
    ref={m:probability(v) for m,v in ref.items()}
    if abs(sum(ref.values())-1)>1e-8:raise ValueError("Conditional mass")
    d=[ref,conditional(q[1],side),conditional(q[2],side)]
    tops=[max(x,key=x.get) for x in d]
    top_p=[x[m] for x,m in zip(d,tops)]
    label=lambda m:"KO/TKO" if m=="KO" else m
    score=(sum(top_p)/3 if len(set(tops))==1 else min(top_p))*10
    dc={f"{m}_OR_{n}":q[0][f"{side}_{m}"]+q[0][f"{side}_{n}"] for m,n in (("KO","SUB"),("KO","DEC"),("SUB","DEC"))}
    return {
        "current_conditional_if_official_winner":d[0],
        "historical_conditional_if_official_winner":d[1],
        "oof_unified_conditional_if_official_winner":d[2],
        "top_method_current":label(tops[0]),
        "top_method_historical":label(tops[1]),
        "top_method_unified":label(tops[2]),
        "method_score_10":round(score,3),
        "winner_plus_method_current_direct":{("KO_TKO" if m=="KO" else m):q[0][f"{side}_{m}"] for m in METHODS},
        "winner_plus_method_current_sim_10000":{("KO_TKO" if m=="KO" else m):sim[f"{side}_{m}"] for m in METHODS},
        "primary_method_forecast_for_grade":{"reference":label(tops[0]),"historical_own_fighter":max(METHODS,key=lambda m:q[1][f"{sides[1]}_{m}"]),"unified_own_fighter":max(METHODS,key=lambda m:q[2][f"{sides[2]}_{m}"]),"all_three_model_methods_use_own_selected_fighter":True},
        "double_chance_current":dc,
        "official_method_if_any":None,
        "bet_authorized":False,
    }

def primary_timing(current,unified):
    rows=[]
    for key,market,family in TIMING:
        pc,pu=probability(current[key]),probability(unified[key])
        rows.append(dict(market_key=key,market=market,family=family,current_probability=pc,unified_shadow_probability=pu,min_two_model_probability=min(pc,pu)))
    selected=min(rows,key=lambda x:(-x["min_two_model_probability"],-x["current_probability"],x["market_key"]))
    return {**selected,"selected_pre_fanduel_prop_prices":True,"selection_policy":"maximize min(current and unified simulated timing P), then reference P, then deterministic metric label; eligible standard GTD, O/U 1.5 or 2.5, Round3 starts; never routine Round2 YES chalk","not_a_betting_recommendation":True,"stage_a_primary_timing_for_grade":True}

def timing_consistency(q,current,unified):
    q=joint(q)
    p=sum(q[k] for k in ("A_KO","A_SUB","B_KO","B_SUB"))
    c,u=probability(current["GTD_NO"]),probability(unified["GTD_NO"])
    gap=abs(p-c)
    return dict(reference_method_joint_finish_probability=p,current_timing_simulated_finish_probability=c,unified_timing_simulated_finish_probability=u,method_vs_current_timing_finish_discrepancy_pp=100*gap,method_market_blocked_if_discrepancy_over_15pp=gap>.15,market_family_coherence_not_automatically_solved=True)

def exact_rounds(timing,scheduled_seconds):
    if scheduled_seconds not in (900,1500):raise ValueError("Invalid duration")
    n=scheduled_seconds//300
    starts=[1.]+[probability(timing[f"ROUND_{i}_STARTS_YES"]) for i in range(2,n+1)]+[probability(timing["GTD_YES"])]
    if any(a+1e-8<b for a,b in zip(starts,starts[1:])):raise ValueError("Nonmonotonic timing")
    return {**{f"FINISH_ROUND_{i}":max(0.,starts[i-1]-starts[i]) for i in range(1,n+1)},"GTD":starts[-1]}
