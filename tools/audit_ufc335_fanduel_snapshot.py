"""UFC335 FanDuel screenshot research audit against independently verified Friday lock."""
import argparse,json,hashlib
from pathlib import Path
from datetime import datetime,timezone
from collections import Counter
from wshlx_ufc.stage_b_frozen_audit import market_probabilities
from wshlx_ufc.market_compatibility import MARKET_FAMILY_FOR_KIND,validate_market_spec,can_both_win
from wshlx_ufc.two_tier_card import break_even,expected_value,tier_for_odds
from audit_riyadh_fanduel_snapshot import historical
from verify_ufc335_final_stage_a import verify,require,sha,FINAL,RAW,stamp
def expand(q):
    a,b,ml,exact,dc,gtd,total,end,starts=q
    for i,s in enumerate(("a","b")):
        name=q[i]
        yield name+" ML",{"kind":"moneyline","side":s},ml[i]
        for k,m in enumerate(("KO_TKO","SUB","DEC")):
            yield name+" "+m,{"kind":"method","side":s,"method":m},exact[3*i+k]
        for k,ms in enumerate((("KO_TKO","SUB"),("KO_TKO","DEC"),("SUB","DEC"))):
            yield name+" "+"/".join(ms),{"kind":"double_chance","side":s,"methods":list(ms)},dc[3*i+k]
    for i,o in enumerate(("YES","NO")):yield "GTD "+o,{"kind":"goes_distance","outcome":o},gtd[i]
    if total is not None:
        for i,d in enumerate(("OVER","UNDER")):yield d+" "+str(total[0]),{"kind":"total_rounds","direction":d,"threshold":total[0]},total[i+1]
    for i,m in enumerate(("KO_TKO","SUB","DEC")):yield "Fight ends "+m,{"kind":"fight_end_method","method":m},end[i]
    for i,o in enumerate(starts):
        r=2+i//2;s=("YES","NO")[i%2]
        yield f"Round {r} starts {s}",{"kind":"round_to_start","round":r,"outcome":s},o
def main():
    import zipfile
    from io import BytesIO
    p=argparse.ArgumentParser()
    for k in ("run","artifact","archive","quotes","output"):p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args();now=datetime.now(timezone.utc);blob=a.archive.read_bytes()
    receipt=verify(json.loads(a.run.read_bytes()),json.loads(a.artifact.read_bytes()),blob,now)
    require(stamp(receipt["published_at_utc"])<=now<stamp(receipt["first_fight_utc"]),"Pre-event analysis required")
    with zipfile.ZipFile(BytesIO(blob)) as z:
        f=json.loads(z.read("stage_a_final_selection.json"));r=json.loads(z.read("stage_a_model_raw_three_view.json"))
    qb=a.quotes.read_bytes();q=json.loads(qb)
    require(q["stage_a_sha256"]==FINAL and q["sportsbook"]=="FanDuel" and q["event_date"]==f["event_date"] and q["prices_verified_before_fight"] is False,"Quote scope")
    require(len(q["rows"])==len(f["fights"])==len(r["fights"])==13,"Card coverage")
    def norm(n):
        import unicodedata,re
        return re.sub("[^a-z0-9]","",unicodedata.normalize("NFKD",n).encode("ascii","ignore").decode().lower())
    out=[];overview=[];seen=set()
    for i,(row,ff,rr) in enumerate(zip(q["rows"],f["fights"],r["fights"],strict=True),1):
        require(ff["fight_no"]==rr["fight_no"]==i and list(map(norm,row[:2]))==list(map(norm,(rr["a"],rr["b"])))==list(map(norm,(ff["a"],ff["b"]))),"Identity")
        rounds=ff["scheduled_rounds"];require(len(row[-1])==2*(rounds-1) and (row[6] is None)==(i==9),"Market coverage")
        density=[ff["evidence_density"][s+"_prior_ufc_bouts"] for s in ("a","b")]
        overview.append(dict(n=i,a=row[0],b=row[1],posture=ff["stage_a_posture"],reference=rr["winner_reference_p_a"],historical=rr["historical_shadow"]["winner_p_a"],unified=rr["oof_unified_shadow"]["winner_p_a"],method=ff["method"]["primary_method_forecast_for_grade"],timing=ff["primary_timing_forecast"],gap=ff["method_timing_coherence"]["method_vs_current_timing_finish_discrepancy_pp"],density=density))
        for label,s,price in expand(row):
            family=MARKET_FAMILY_FOR_KIND[s["kind"]];s=validate_market_spec(s,market_family=family,scheduled_rounds=rounds)
            key=(i,json.dumps(s,sort_keys=True));require(key not in seen,"Duplicate market");seen.add(key)
            p,u=market_probabilities(rr,s);h=historical(rr,s);be=break_even(price);lo=min(p,u);tier=tier_for_odds(price)
            reasons=["no_independent_calibrated_conservative_probability","screenshot_capture_time_not_independently_verified"]
            if ff["stage_a_posture"]=="PASS":reasons.append("stage_a_PASS")
            if min(density)<2:reasons.append("sparse_UFC_evidence")
            if family in ("method","double_chance","timing") and ff["method_timing_coherence"]["method_market_blocked_if_discrepancy_over_15pp"]:reasons.append("method_timing_conflict")
            if family in ("method","double_chance"):reasons.append("method_calibration_not_validated")
            if family=="timing" and lo-be<.12:reasons.append("timing_edge_under_12pp")
            if family=="moneyline" and rr[s["side"]]!=ff["official_reference_pick"]:reasons.append("opposes_reference")
            if lo<=be:reasons.append("two_view_raw_edge_nonpositive")
            if tier is None:reasons.append("outside_two_tier_price_bands")
            out.append(dict(n=i,market=label,spec=s,rounds=rounds,family=family,price=price,ref=p,hist=h,unified=u,break_even=be,raw_two_view_min=lo,raw_min_ev=expected_value(price,lo),tier=tier,posture=ff["stage_a_posture"],approved=False,reasons=reasons))
        for market in ("Draw (method)","Draw (double chance)"):out.append(dict(n=i,market=market,price=q["draw_each_market"],approved=False,reasons=["unmodeled_draw"]))
    require(len(out)==357 and len(seen)==331,"Quote count")
    candidates=sorted([x for x in out if x.get("tier") and x["raw_min_ev"]>0],key=lambda x:(-x["raw_min_ev"],x["n"],x["market"]))
    top={k:[] for k in ("top_5_best_bets","top_5_longshots")};used={}
    for x in candidates:
        t=x["tier"];prior=used.get(x["n"],[])
        if len(top[t])>=5 or any(y["tier"]==t or not can_both_win(y["spec"],x["spec"],scheduled_rounds=x["rounds"]) for y in prior):continue
        top[t].append(x);used.setdefault(x["n"],[]).append(x)
    counts=Counter(x["family"] for x in out if "spec" in x)
    pos=Counter(x["family"] for x in out if x.get("raw_min_ev",0)>0)
    timing=sorted([x for x in out if x.get("family")=="timing" and x["raw_two_view_min"]-x["break_even"]>=.12],key=lambda x:-(x["raw_two_view_min"]-x["break_even"]))
    result=dict(schema="WSHLX_UFC335_SCREENSHOT_RESEARCH_AUDIT_V1",event_date=q["event_date"],stage_sha256=FINAL,raw_sha256=RAW,quote_sha256=sha(qb),receipt=receipt,generated_at_utc=now.isoformat(),quote_count=len(out),modeled_count=len(seen),official_approved_wagers=0,stage_a_unchanged=True,quote_time_verified=False,market_counts=dict(counts),positive_raw_two_view_counts=dict(pos),overview=overview,moneyline=[x for x in out if x.get("family")=="moneyline"],raw_ranked_research_only=top,timing_raw_12pp=timing,rows=out,limits="Raw min of Reference and Unified (timing simulations), NOT calibrated conservative probability; Historical timing is direct, not simulated. No official bets. All quotes user screenshots; independent capture timestamps missing. No odds inferred.")
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open("x") as fp:json.dump(result,fp,indent=2,allow_nan=False)
    print("UFC335_STAGE_B_SUMMARY",json.dumps({k:v for k,v in result.items() if k!="rows"},allow_nan=False))
if __name__=="__main__":main()
