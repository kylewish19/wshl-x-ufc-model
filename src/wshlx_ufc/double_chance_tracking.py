"""Fixed own-winner top-two-method research policy, no betting authorization."""
from collections import defaultdict
from math import isfinite
from .models import fighter_double_chance
from .joint_coherence_shadow import JOINT_KEYS

PAIRS=("KO_OR_DEC","KO_OR_SUB","SUB_OR_DEC")

def choose(p_a,joint):
    if not isfinite(p_a) or not 0<=p_a<=1 or set(joint)!=set(JOINT_KEYS) or any(not isfinite(v) or not 0<=v<=1 for v in joint.values()) or abs(sum(joint.values())-1)>1e-8:
        raise ValueError("Invalid winner or joint probability")
    side="A" if p_a>=.5 else "B"
    dc=fighter_double_chance(joint)
    # Lexical tie-break reproduces archived audit; never select using actual outcome.
    pair=min(PAIRS,key=lambda k:(-dc[side+"_"+k],k))
    return {"selected_side":side,"pair":pair,"probability":float(dc[side+"_"+pair])}

def score(selection,true_side,method):
    if true_side not in ("A","B") or method not in ("KO","KO_TKO","SUB","DEC"):
        raise ValueError("Decisive outcome required")
    method="KO" if method=="KO_TKO" else method
    correct=selection["selected_side"]==true_side
    hit=correct and method in selection["pair"].split("_OR_")
    return {**selection,"winner_correct":int(correct),"hit":int(hit)}

def one_unit(hit,odds):
    if type(hit) not in (int,bool) or hit not in (0,1) or type(odds) is not int or abs(odds)<100:
        raise ValueError("Verified American odds and binary result required")
    return (odds/100 if odds>0 else 100/abs(odds)) if hit else -1.

def summarize(rows):
    n=len(rows);w=sum(r["hit"] for r in rows);winner=sum(r["winner_correct"] for r in rows)
    priced=[r for r in rows if r.get("price_status")=="SETTLED_HYPOTHETICAL"]
    pnl=sum(one_unit(r["hit"],r["american_odds"]) for r in priced)
    out={"fights":n,"W":w,"L":n-w,"accuracy":w/n if n else None,"winner_hits":winner,"coverage_given_correct_winner":w/winner if winner else None,"priced_fights":len(priced),"priced_W":sum(r["hit"] for r in priced),"priced_L":sum(1-r["hit"] for r in priced),"risk_units":len(priced),"net_units":pnl if priced else None,"roi":pnl/len(priced) if priced else None}
    return out

def by_type(rows):
    return {"overall":summarize(rows),"by_method":{p:summarize([r for r in rows if r["pair"]==p]) for p in PAIRS}}
