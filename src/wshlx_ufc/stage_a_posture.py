"""Portable, odds-blind Stage A posture policy extracted from the Nov21 finalizer.

This module selects presentation posture, not model probabilities or wagers.
No event-specific fight numbers, result labels, or market prices are inputs.
"""
from dataclasses import dataclass
from math import isfinite

@dataclass(frozen=True)
class Posture:
    reference_pick: str
    reference_probability: float
    tier: str
    status: str
    reasons: tuple[str, ...]
    missing_layoff_evidence: bool
    model_extrapolation_quarantine: bool
    bet_authorized: bool = False

def stage_a_posture(*, a: str, b: str, reference_p_a: float,
                    reference_pick: str, historical_pick: str, unified_pick: str,
                    a_prior_ufc_bouts: int, b_prior_ufc_bouts: int,
                    a_days_since_last: float | None, b_days_since_last: float | None,
                    sparse_ufc_evidence: bool, provisional: bool,
                    manual_downgrade_reason: str | None = None) -> Posture:
    if not all(isinstance(x,str) and x.strip() for x in (a,b)) or a==b:
        raise ValueError("Distinct fighter identities required")
    if isinstance(reference_p_a,bool) or not isfinite(reference_p_a) or not 0<=reference_p_a<=1:
        raise ValueError("Invalid Reference probability")
    if reference_pick != (a if reference_p_a>=.5 else b):
        raise ValueError("Reference pick inconsistent with probability")
    if historical_pick not in (a,b) or unified_pick not in (a,b):
        raise ValueError("Invalid comparator pick")
    counts=(a_prior_ufc_bouts,b_prior_ufc_bouts)
    if any(type(n) is not int or n<0 for n in counts):
        raise ValueError("Explicit nonnegative UFC counts required")
    if type(sparse_ufc_evidence) is not bool or type(provisional) is not bool:
        raise ValueError("Explicit evidence flags required")
    days=(a_days_since_last,b_days_since_last)
    if any(d is not None and (isinstance(d,bool) or not isfinite(d) or d<0) for d in days):
        raise ValueError("Invalid layoff evidence")
    if manual_downgrade_reason is not None and (not isinstance(manual_downgrade_reason,str) or not manual_downgrade_reason.strip()):
        raise ValueError("Document manual downgrade reason")
    p=max(reference_p_a,1-reference_p_a)
    missing=any(d is None for d in days)
    extreme=provisional and counts==(0,0) and p>.90
    reasons=[]
    if len({reference_pick,historical_pick,unified_pick})!=1:
        reasons.append("model_winner_disagreement")
    if min(counts)<2:
        reasons.append("sparse_ufc_sample")
    if any(d is not None and d>730 for d in days):
        reasons.append("long_known_layoff")
    if provisional:
        reasons.append("provisional_lineup_or_identity")
    if p<.56:
        reasons.append("reference_probability_below_56pct")
    if extreme:
        reasons.append("provisional_double_debutant_extrapolation")
    if reasons:
        tier,status="PASS","PASS"
    elif min(counts)>=5 and p>=.66 and not sparse_ufc_evidence:
        tier,status="B","SIDE"
    else:
        tier,status="C","LEAN"
    if manual_downgrade_reason is not None and status=="SIDE":
        tier,status="C","LEAN"
        reasons.append("documented_manual_downgrade: "+manual_downgrade_reason)
    if missing:
        reasons.append("layoff_evidence_missing")
    return Posture(reference_pick,p,tier,status,tuple(reasons),missing,extreme)
