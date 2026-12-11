"""Pure Stage A assembly for an already generated LEGACY raw row.

Does not run a model, authenticate its provenance, publish a lock, or authorize
a wager. Caller must separately verify the event, source, lineage and clock.
Never adapt refreshed research output by relabeling it as legacy raw.
"""
from copy import deepcopy
from .stage_a_posture import stage_a_posture
from .stage_a_markets import method_summary, primary_timing, timing_consistency, exact_rounds
from .selection_policy import evidence_adjusted_confidence

def assemble_row(row, *, provisional, research_reason, manual_downgrade_reason=None):
    if not isinstance(research_reason,str) or not research_reason.strip():
        raise ValueError("Documented matchup evidence required")
    a,b=row["a"],row["b"]
    e=row["evidence_density"]
    h,u=row["historical_shadow"],row["oof_unified_shadow"]
    p=stage_a_posture(a=a,b=b,reference_p_a=row["winner_reference_p_a"],
        reference_pick=row["winner_reference_pick"],historical_pick=h["winner_pick"],
        unified_pick=u["winner_pick"],a_prior_ufc_bouts=e["a_prior_ufc_bouts"],
        b_prior_ufc_bouts=e["b_prior_ufc_bouts"],a_days_since_last=e["a_days_since_last"],
        b_days_since_last=e["b_days_since_last"],sparse_ufc_evidence=row["sparse_ufc_evidence"],
        provisional=provisional,manual_downgrade_reason=manual_downgrade_reason)
    for v in (h,u):
        if not 0<=v["winner_p_a"]<=1 or v["winner_pick"]!=(a if v["winner_p_a"]>=.5 else b):
            raise ValueError("Comparator pick inconsistent with probability")
    c=row["timing_v033_sim_10000"]
    t=u["timing_sim_10000"]
    seconds=row["scheduled_seconds"]
    m=method_summary(row)
    dc=m.pop("double_chance_current")
    m["official_gate"]="PASS — NO METHOD BET" if p.status=="PASS" else "SIDE ONLY — NO METHOD BET"
    m["betting_status"]="UNPRICED_RESEARCH_ONLY_NO_APPROVED_FIGHTER_METHOD_BET"
    m["score_definition"]="Cross-model conditional-method concentration; average top-method probability x10 when current/historical/unified agree, otherwise conservative minimum x10."
    out={
        "fight_no":row["fight_no"],"a":a,"b":b,"weight_class":row["weight_class"],
        "scheduled_rounds":seconds//300,
        "official_reference_pick":p.reference_pick,"official_reference_probability":p.reference_probability,
        "official_reference_probability_a":row["winner_reference_p_a"],
        "confidence_10_model_raw":evidence_adjusted_confidence(10*p.reference_probability,e["a_prior_ufc_bouts"],e["b_prior_ufc_bouts"]),
        "confidence_tier_after_research":p.tier,"stage_a_posture":p.status,
        "research_override":"NONE — reference side preserved",
        "winner_views":{"reference":{"pick":p.reference_pick,"probability":p.reference_probability},
            **{name:{"pick":v["winner_pick"],"probability":max(v["winner_p_a"],1-v["winner_p_a"])} for name,v in (("historical_shadow",h),("oof_unified_shadow",u))}},
        "shadow_disagreement":{"historical_vs_reference":h["winner_pick"]!=p.reference_pick,"unified_vs_reference":u["winner_pick"]!=p.reference_pick},
        "method":m,"double_chance_current":dc,
        "timing_current":{"direct":deepcopy(row["timing_v033_direct"]),"sim_10000":deepcopy(c),"exact_finish_round_from_sim_10000":exact_rounds(c,seconds)},
        "timing_oof_unified_shadow":{"sim_10000":deepcopy(t),"exact_finish_round_sim_10000":{k:v for k,v in t.items() if k.startswith("FINISH_ROUND_")}},
        "primary_timing_forecast":primary_timing(c,t),
        "method_timing_coherence":timing_consistency(row["joint_calibrated"],c,t),
        "evidence_density":deepcopy(e),"sparse_ufc_evidence":row["sparse_ufc_evidence"],
        "research_reason":research_reason,"posture_reasons":list(p.reasons),
        "missing_layoff_evidence":p.missing_layoff_evidence,
        "provisional_lineup_or_identity":provisional,"model_extrapolation_quarantine":p.model_extrapolation_quarantine,
        "tape_provenance":{"classification":"VISUAL_REVIEW_NOT_ATTESTED","note":"No visual tape review claimed by this assembler."},
        "bet_authorized":False,
    }
    return out
