"""Riyadh snapshot diagnostic, not approval. Read immutable Stage A and conditional replacement only."""
import argparse,json,hashlib,math
from pathlib import Path
from wshlx_ufc.stage_b_frozen_audit import market_probabilities
from wshlx_ufc.market_compatibility import MARKET_FAMILY_FOR_KIND,validate_market_spec,can_both_win
from wshlx_ufc.two_tier_card import break_even,expected_value,tier_for_odds
from wshlx_ufc.stage_a_markets import joint
def require(ok,msg):
    if not ok:raise ValueError(msg)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def expand(q):
    a,b,ml,exact,dc,gtd,total,end,starts=q
    for i,s in enumerate(("a","b")):
        name=q[i]
        yield name+" ML",{"kind":"moneyline","side":s},ml[i]
        for k,m in enumerate(("KO_TKO","SUB","DEC")):
            yield name+" "+m,{"kind":"method","side":s,"method":m},exact[3*i+k]
        for k,ms in enumerate((("KO_TKO","SUB"),("KO_TKO","DEC"),("SUB","DEC"))):
            yield name+" "+"/".join(ms),{"kind":"double_chance","side":s,"methods":list(ms)},dc[3*i+k]
    if gtd is not None:
        for i,o in enumerate(("YES","NO")):yield "GTD "+o,{"kind":"goes_distance","outcome":o},gtd[i]
    for i,d in enumerate(("OVER","UNDER")):yield d+" "+str(total[0]),{"kind":"total_rounds","direction":d,"threshold":total[0]},total[i+1]
    for i,m in enumerate(("KO_TKO","SUB","DEC")):yield "Fight ends "+m,{"kind":"fight_end_method","method":m},end[i]
    for i,o in enumerate(starts):
        r=2+i//2;s=("YES","NO")[i%2]
        yield f"Round {r} starts {s}",{"kind":"round_to_start","round":r,"outcome":s},o
def historical(r,s):
    h=r["historical_shadow"];k=s["kind"]
    if k=="moneyline":return h["winner_p_a"] if s["side"]=="a" else 1-h["winner_p_a"]
    if k in ("method","double_chance","fight_end_method"):
        sides="AB" if k=="fight_end_method" else s["side"].upper()
        ms=s["methods"] if k=="double_chance" else [s["method"]]
        return sum(joint(h["joint_method"])[side+"_"+("KO" if m=="KO_TKO" else m)] for side in sides for m in ms)
    key="GTD_"+s["outcome"] if k=="goes_distance" else f'{s["direction"]}_{float(s["threshold"])}' if k=="total_rounds" else f'ROUND_{s["round"]}_STARTS_{s["outcome"]}'
    return h["timing_direct"].get(key)
def compute(official,replacement,quotes):
    sp=official/"stage_a_final_selection.json";rp=official/"stage_a_model_raw_three_view.json"
    f,r,q=read(sp),read(rp),read(quotes)
    require(sha(sp)==q["stage_a_sha256"] and f["raw_model_sha256"]==sha(rp),"Frozen checksum mismatch")
    require(f["stage_a_frozen"] is True and r["odds_used"] is False and f["odds_used"] is False and f["run_kind"]=="OFFICIAL_STAGE_A","Not frozen odds-blind archive")
    require(q["sportsbook"]=="FanDuel" and q["event_date"]==f["event_date"]==r["event_date"]=="2026-12-05","Wrong event")
    require(len(f["fights"])==len(r["fights"])==len(q["rows"])==14,"Fight count mismatch")
    repl=read(replacement/"predictions.json")
    require(sha(replacement/"predictions.json")==q["replacement_sha256"] and repl["parent_official_stage_sha256"]==sha(sp) and repl["odds_used"] is False and repl["stage_b_eligible"] is False,"Replacement provenance")
    require(f["fights"][13]["b"]=="Shara Magomedov","Wrong original main")
    out=[];overview=[]
    for i,row in enumerate(q["rows"],1):
        a,b=row[:2]
        ff=f["fights"][i-1] if i!=14 else repl["legacy_selection"]
        rr=r["fights"][i-1] if i!=14 else repl["legacy_raw"]
        require((ff["a"],ff["b"])==(rr["a"],rr["b"])==(a,b) and ff["fight_no"]==rr["fight_no"]==i,"Identity drift: "+str((i,a,b,ff["a"],ff["b"])))
        rounds=ff["scheduled_rounds"]
        require(rounds==(5 if i>=13 else 3) and len(row[-1])==2*(rounds-1),"Round schedule")
        overview.append(dict(n=i,a=a,b=b,posture=ff["stage_a_posture"],reference=rr["winner_reference_p_a"],historical=rr["historical_shadow"]["winner_p_a"],unified=rr["oof_unified_shadow"]["winner_p_a"],method=ff["method"]["primary_method_forecast_for_grade"],timing=ff["primary_timing_forecast"],gap=ff["method_timing_coherence"]["method_vs_current_timing_finish_discrepancy_pp"],density=[ff["evidence_density"][s+"_prior_ufc_bouts"] for s in ("a","b")]))
        for label,s,price in expand(row):
            family=MARKET_FAMILY_FOR_KIND[s["kind"]]
            s=validate_market_spec(s,market_family=family,scheduled_rounds=rounds)
            p,u=market_probabilities(rr,s)
            h=historical(rr,s)
            be=break_even(price);lo=min(p,u)
            reasons=["no_independent_calibrated_conservative_probability","screenshot_capture_time_not_independently_verified"]
            if ff["stage_a_posture"]=="PASS":reasons.append("stage_a_PASS")
            if i==14:reasons.append("conditional_replacement_not_official")
            if min(overview[-1]["density"])<2:reasons.append("sparse_UFC_evidence")
            if family in ("method","double_chance","timing") and ff["method_timing_coherence"]["method_market_blocked_if_discrepancy_over_15pp"]:reasons.append("method_timing_conflict")
            if family in ("method","double_chance"):reasons.append("method_calibration_not_validated")
            if family=="timing" and lo-be<.12:reasons.append("timing_edge_under_12pp")
            if family=="moneyline" and row[0 if s["side"]=="a" else 1]!=ff["official_reference_pick"]:reasons.append("opposes_reference")
            if lo<=be:reasons.append("two_view_raw_edge_nonpositive")
            if tier_for_odds(price) is None:reasons.append("outside_two_tier_price_bands")
            out.append(dict(n=i,market=label,spec=s,rounds=rounds,family=family,price=price,ref=p,hist=h,unified=u,break_even=be,raw_two_view_min=lo,raw_min_ev=expected_value(price,lo),tier=tier_for_odds(price),posture=ff["stage_a_posture"],approved=False,reasons=reasons))
        for market in ("Draw (method)","Draw (double chance)"):
            out.append(dict(n=i,market=market,price=q["draw_each_market"],approved=False,reasons=["unmodeled_draw"]))
    require(len(out)==384 and sum("spec" in x for x in out)==356,"Quote count mismatch")
    # Descriptive rankings only: do not call raw min a calibrated lower bound.
    candidates=sorted([x for x in out if x.get("tier") and x["raw_min_ev"]>0 and x["n"]!=14],key=lambda x:(-x["raw_min_ev"],x["n"],x["market"]))
    top={k:[] for k in ("top_5_best_bets","top_5_longshots")};seen={}
    for x in candidates:
        t=x["tier"];prior=seen.get(x["n"],[])
        if len(top[t])>=5 or any(y["tier"]==t or not can_both_win(y["spec"],x["spec"],scheduled_rounds=x["rounds"]) for y in prior):continue
        top[t].append(x);seen.setdefault(x["n"],[]).append(x)
    ml=[x for x in out if x.get("family")=="moneyline"]
    return dict(schema="WSHLX_RIYADH_SCREENSHOT_RESEARCH_AUDIT_V1",event_date=q["event_date"],stage_sha256=sha(sp),raw_sha256=sha(rp),replacement_sha256=sha(replacement/"predictions.json"),quote_sha256=sha(quotes),first_fight_utc=f["first_fight_utc"],quote_count=len(out),modeled_count=356,official_approved_wagers=0,stage_a_unchanged=True,quote_time_verified=False,overview=overview,moneyline=ml,raw_ranked_research_only=top,rows=out)
def main():
    p=argparse.ArgumentParser()
    for n in ("official","replacement","quotes","output"):p.add_argument("--"+n,type=Path,required=True)
    a=p.parse_args();result=compute(a.official,a.replacement,a.quotes)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open("x") as f:json.dump(result,f,indent=2,allow_nan=False)
    print("STAGE_B_SUMMARY",json.dumps({k:v for k,v in result.items() if k!="rows"},allow_nan=False))
if __name__=="__main__":main()
