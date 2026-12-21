"""Hybrid AI v0.2 method-only research challenger.

Retain the baseline winner marginal; blend only the conditional method
distribution for each possible winner. The weight is fixed at 0.15.
No new language-model prompt, no odds, and no promotion.
"""
import math
from wshlx_ufc.hybrid_ai_v01 import OUTCOMES, WEIGHT, validate

def method_only_blend(reference, llm):
    p, q = validate(reference), validate(llm)
    result = {}
    for side in ("A", "B"):
        keys = [k for k in OUTCOMES if k.startswith(side+"_")]
        pm = sum(p[k] for k in keys)
        qm = sum(q[k] for k in keys)
        if pm == 0 or qm == 0:
            # No conditional AI evidence for this winner: retain baseline.
            result.update({k:p[k] for k in keys})
            continue
        for k in keys[:-1]:
            result[k] = (1-WEIGHT)*p[k] + WEIGHT*pm*q[k]/qm
        # Use the residual to minimize numerical drift of the winner marginal.
        result[keys[-1]] = max(0.0,pm-sum(result[k] for k in keys[:-1]))
        if not math.isclose(sum(result[k] for k in keys),pm,rel_tol=0,abs_tol=1e-12):
            raise ValueError("Winner marginal drift")
    return validate(result)
