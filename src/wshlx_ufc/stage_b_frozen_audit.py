"""Strict frozen-card FanDuel research price audit. No wager approval.

Caller verifies actual source screenshots and pre-event timestamps separately.
No inferred quotes, no conservative calibrated probability floor, no forced bets.
"""
from datetime import datetime, timezone
import hashlib,json,math
from .market_compatibility import validate_market_spec,MARKET_FAMILY_FOR_KIND
from .two_tier_card import break_even,expected_value,tier_for_odds
from .stage_a_markets import joint,probability
from .stage_a_publication_receipt import verify_archive

def stamp(s):
    d=datetime.fromisoformat(s.replace("Z","+00:00"))
    if d.tzinfo is None:raise ValueError("Explicit timezone required")
    return d.astimezone(timezone.utc)

def digest(b):return hashlib.sha256(b).hexdigest()

def market_probabilities(raw,spec):
    kind=spec["kind"]
    j=joint(raw["joint_calibrated"])
    u=joint(raw["oof_unified_shadow"]["joint_method"])
    if kind=="moneyline":
        a,b=probability(raw["winner_reference_p_a"]),probability(raw["oof_unified_shadow"]["winner_p_a"])
        return (a,b) if spec["side"]=="a" else (1-a,1-b)
    if kind in ("method","double_chance","fight_end_method"):
        sides="AB" if kind=="fight_end_method" else spec["side"].upper()
        methods=spec["methods"] if kind=="double_chance" else [spec["method"]]
        keys=[s+"_"+("KO" if m=="KO_TKO" else m) for s in sides for m in methods]
        return tuple(sum(q[k] for k in keys) for q in (j,u))
    if kind=="goes_distance":key="GTD_"+spec["outcome"]
    elif kind=="total_rounds":key=f'{spec["direction"]}_{float(spec["threshold"])}'
    elif kind=="round_to_start":key=f'ROUND_{spec["round"]}_STARTS_{spec["outcome"]}'
    else:raise ValueError("Unmodeled market")
    return (probability(raw["timing_v033_sim_10000"][key]),probability(raw["oof_unified_shadow"]["timing_sim_10000"][key]))

def audit(stage_bytes,raw_bytes,quotes,*,first_fight_utc,now,synthetic=False,publication_archive=None,publication_artifact=None,publication_run=None):
    stage,raw=json.loads(stage_bytes),json.loads(raw_bytes)
    if stage.get("stage_a_frozen") is not True or stage.get("odds_used") is not False or raw.get("odds_used") is not False:
        raise ValueError("Frozen odds-blind Stage A required")
    if stage.get("raw_model_sha256")!=digest(raw_bytes) or quotes.get("stage_a_sha256")!=digest(stage_bytes):
        raise ValueError("Frozen input digest mismatch")
    if any(stage[k]!=raw[k] for k in ("event","event_date")) or stage["event_date"]!=quotes.get("event_date"):
        raise ValueError("Event mismatch")
    if quotes.get("sportsbook")!="FanDuel" or quotes.get("prices_verified_before_fight") is not True:
        raise ValueError("Verified FanDuel quotes required")
    if type(synthetic) is not bool or quotes.get("synthetic_fixture") is not synthetic:
        raise ValueError("Fixture/live separation required")
    if not synthetic and (stage.get("run_kind")!="OFFICIAL_STAGE_A" or stage.get("first_fight_utc")!=first_fight_utc):
        raise ValueError("New official Stage A publication contract required")
    first=stamp(first_fight_utc);clock=stamp(now);frozen=stamp(stage["frozen_at_utc"])
    if not frozen<=clock<first or first.date().isoformat()!=stage["event_date"]:
        raise ValueError("Pre-event clock required")
    receipt=None
    if not synthetic:
        if any(v is None for v in (publication_archive,publication_artifact,publication_run)):
            raise ValueError("Independent publication evidence required")
        receipt=verify_archive(publication_archive,publication_artifact,publication_run,retrieved_at=now)
        if receipt["stage_a_sha256"]!=digest(stage_bytes) or receipt["raw_sha256"]!=digest(raw_bytes):
            raise ValueError("Publication evidence does not match frozen forecasts")
        if stamp(receipt["first_fight_utc"])!=first:
            raise ValueError("Publication schedule mismatch")
    rr={r["fight_no"]:r for r in raw["fights"]}
    ff={r["fight_no"]:r for r in stage["fights"]}
    if len(rr)!=len(raw["fights"]) or len(ff)!=len(stage["fights"]) or set(rr)!=set(ff) or not ff:
        raise ValueError("Card mismatch")
    for n,f in ff.items():
        r=rr[n]
        if (f["a"],f["b"],f["scheduled_rounds"]*300)!=(r["a"],r["b"],r["scheduled_seconds"]):
            raise ValueError("Frozen fight orientation or schedule mismatch")
    rows=[];ids=set();seen=set()
    for q in quotes["candidates"]:
        if set(q)!={"candidate_id","fight_no","fighter_a","fighter_b","market_spec","american_odds","quoted_at_utc","source_reference"}:
            raise ValueError("Exact quote fields required; no caller probabilities or gates")
        cid=q["candidate_id"]
        if not isinstance(cid,str) or not cid.strip() or cid in ids:raise ValueError("Duplicate/invalid quote ID")
        ids.add(cid);n=q["fight_no"];f=ff[n]
        if (q["fighter_a"],q["fighter_b"])!=(f["a"],f["b"]):raise ValueError("Quote fighter orientation mismatch")
        if not isinstance(q["source_reference"],str) or not q["source_reference"].strip():raise ValueError("Source required")
        qt=stamp(q["quoted_at_utc"])
        if not frozen<=qt<=clock or qt>=first:raise ValueError("Quote outside frozen pre-event window")
        if receipt is not None and qt<stamp(receipt["published_at_utc"]):
            raise ValueError("Quote predates external Stage A publication")
        family=MARKET_FAMILY_FOR_KIND.get(q["market_spec"].get("kind"))
        spec=validate_market_spec(q["market_spec"],market_family=family,scheduled_rounds=f["scheduled_rounds"])
        key=(n,json.dumps(spec,sort_keys=True))
        if key in seen:raise ValueError("Duplicate market quote")
        seen.add(key)
        p,u=market_probabilities(rr[n],spec)
        price=q["american_odds"];be=break_even(price)
        reasons=["independent_calibrated_conservative_probability_not_established"]
        if f["stage_a_posture"]=="PASS":reasons.append("stage_a_pass")
        if min(f["evidence_density"]["a_prior_ufc_bouts"],f["evidence_density"]["b_prior_ufc_bouts"])<2:reasons.append("sparse_ufc_sample")
        if family in ("method","double_chance","timing") and f["method_timing_coherence"]["method_market_blocked_if_discrepancy_over_15pp"]:
            reasons.append("method_timing_inconsistency")
        rows.append({**q,"market_spec":spec,"market_family":family,"tier":tier_for_odds(price),
            "reference_probability":p,"unified_probability":u,"break_even":be,
            "raw_reference_ev":expected_value(price,p),"raw_unified_ev":expected_value(price,u),
            "calibrated_conservative_probability":None,"approved_official":False,"block_reasons":reasons})
    if not rows:raise ValueError("No quoted markets")
    return dict(schema="WSHLX_STRICT_PRICE_RESEARCH_V1",run_kind="SYNTHETIC_FIXTURE" if synthetic else "RESEARCH_ONLY",stage_a_sha256=digest(stage_bytes),raw_sha256=digest(raw_bytes),publication_receipt=receipt,quote_count=len(rows),quotes=rows,official_approved_wagers=0,external_quote_authenticity_verified_by_code=False)
