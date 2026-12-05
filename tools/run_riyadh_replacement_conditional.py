"""One-bout conditional analysis, NOT an official lineup amendment.
Never overwrite original locks or authorize Stage B. No odds or new training.
"""
from datetime import datetime,timezone
from pathlib import Path
import argparse,hashlib,json,subprocess,tempfile
import pandas as pd
import rebuild_v027 as rb
from run_refreshed_three_view_card import (ROOT,DB,SHA,a,source,prepare,resolve,gate,
    batch_historical,evaluate,checked_load,REFERENCE,OFFSETS,HISTORICAL,FILES)
from smoke_legacy_stage_a_refreshed_history import models,infer_row,ARTIFACTS
from prepare_legacy_stage_a_physical_v3 import relabel
from run_combined_refreshed_research import bridge,attach,panel
from wshlx_ufc.nonperformance import activity_dates_from_raw
from wshlx_ufc.stage_a_assembly import assemble_row

LINEUP=ROOT/"research/lineups/ufcriyadh_2026-12-05_verified.json"
NOTICE=ROOT/"research/lineups/ufcriyadh_2026-12-05_main_event_replacement_notice_2026-12-02.json"
PARENT="beb540376eac8e56144a36a9eae747c06be61daf76b12cbdde1c93d061384aab"
def require(ok,msg):
    if not ok:raise ValueError(msg)
def digest(b):return hashlib.sha256(b).hexdigest()
def main():
    ap=argparse.ArgumentParser()
    for n in ("reference","offsets","historical","output"):ap.add_argument("--"+n,type=Path,required=True)
    args=ap.parse_args();now=datetime.now(timezone.utc)
    require(not args.output.exists() and not args.output.resolve().is_relative_to(ROOT),"New output outside repo required")
    require(not subprocess.check_output(["git","status","--porcelain","--untracked-files=no"],cwd=ROOT,text=True).strip(),"Tracked source drift")
    raw=LINEUP.read_bytes();require(digest(raw)==PARENT,"Original lineup mismatch")
    original=json.loads(raw);first=gate(original,now)
    require(original["event_date"]=="2026-12-05" and len(original["fights"])==14,"Wrong event")
    old=original["fights"][13];require(old["a"]["regional_id"]==64102 and old["b"]["regional_id"]==117117 and old["scheduled_rounds"]==5,"Wrong old bout")
    notice=json.loads(NOTICE.read_bytes())
    require(notice["schema"]=="WSHLX_LATE_REPLACEMENT_NOTICE_V1" and notice["replacement"]["b"]=="Roman Kopylov" and notice["replacement"]["scheduled_rounds_candidate"]==5 and notice["odds_used"] is False,"Wrong conditional replacement")
    require(digest(DB.read_bytes())==SHA,"DB mismatch")
    t=source();_,static,history,coverage=prepare(t)
    con=a.get_tables(DB)
    try:
        # Require exact archived name, unique regional ID and Sherdog crosswalk,
        # and the existing raw UFCStats profile ID. No fuzzy or manual ID guesses.
        candidates={i for i,keys in a.aliases(con).items() if a.namekey("Roman Kopylov") in keys}
        sherdog={x[0] for x in con.execute("SELECT fighter_id FROM fighter_aliases WHERE source='sherdog' AND source_id='232601'")}
        require(len(candidates)==1 and candidates==sherdog,"Kopylov regional ID unresolved")
        fid=next(iter(candidates))
        sid={x[0] for x in con.execute("SELECT source_id FROM fighter_aliases WHERE fighter_id=? AND source='ufcstats'",(fid,))}
        require(len(sid)==1,"Kopylov UFCStats ID unresolved")
        profile=next(iter(sid))
        new=dict(a=old["a"],b=dict(name="Roman Kopylov",regional_id=fid,ufcstats_profile_id=profile,identity_source_url="https://www.sherdog.com/fighter/Roman-Kopylov-232601"),scheduled_rounds=5,weight_class="Middleweight Bout")
        require(fid not in {f[s]["regional_id"] for f in original["fights"] for s in ("a","b")},"Replacement already in original roster")
        pairs=resolve(t,[new],con)
        cp,ids,details=bridge(pairs,original["event_date"],con)
    finally:con.close()
    pair=pairs[0];day=pd.Timestamp(original["event_date"],tz="UTC")
    row=dict(names=tuple(z["source_name"] for z in pair),rounds=5,weight_class=new["weight_class"])
    fighter_data=[]
    for z in pair:
        key=rb.norm_name(z["source_name"]);st=static[key];h=history.get(key,[])
        require(all(pd.notna(st.get(k)) for k in ("height_inches","reach_inches","dob")),"Replacement physical field missing")
        fighter_data.append(dict(identity=z,height_inches=float(st["height_inches"]),reach_inches=float(st["reach_inches"]),dob=str(st["dob"]),prior_decisive_ufc_bouts=len(h),paired_stats_bouts=sum(x["paired_stats_available"] for x in h)))
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)
        for k,v in FILES.items():t[k].to_csv(p/v,index=False)
        activity=activity_dates_from_raw(p)
    require(max(activity.values())<=pd.Timestamp("2026-11-21",tz="UTC"),"History drift")
    mods=models()
    hv=batch_historical(t,[row],day,{k:mods["historical_"+k] for k in ("winner","method","timing")})
    legacy=relabel(infer_row(14,row,day,history,static,activity,mods,hv[0]),pair)
    final=assemble_row(legacy,provisional=True,research_reason="Conditional five-round replacement: reported short-notice booking, southpaw striking, recent form and opponent quality; written evidence only. Camp readiness unknown.",manual_downgrade_reason="Replacement and duration not yet officially verified")
    require(final["stage_a_posture"]=="PASS" and not final["bet_authorized"],"Conditional forecast cannot qualify")
    ref={**{n:checked_load(args.reference,n,s) for n,s in REFERENCE.items()},**{n:checked_load(args.offsets,n,s) for n,s in OFFSETS.items()}}
    hist={n:checked_load(args.historical,"historical_"+n,s) for n,s in HISTORICAL.items()}
    core=evaluate(t,[row],day,static,history,ref,hist)
    ch,audit=panel(original["event_date"],cp,ids)
    research=attach(core,ch,details)[0]
    research["identities"]=pair;research["fight_no"]=14
    require(len(research["challengers"])==4 and research["regional_status"]=="ELIGIBLE","Research panel incomplete")
    created=datetime.now(timezone.utc);require(now<=created<first,"Pre-event window closed")
    report=dict(schema="WSHLX_CONDITIONAL_REPLACEMENT_RESEARCH_V1",run_kind="PROVISIONAL_NOT_OFFICIAL_STAGE_A",event_date=original["event_date"],first_fight_utc=first.isoformat(),created_at_utc=created.isoformat(),runner_commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),parent_lineup_sha256=PARENT,parent_official_stage_sha256="4799df4a90711366d212bb0342f6323f5d5a051f301b3e18578e2b6a79709ba1",notice_sha256=digest(NOTICE.read_bytes()),old_pair=old,new_pair=new,fighter_data=fighter_data,source_coverage=coverage,legacy_model_artifacts={k:v[1] for k,v in ARTIFACTS.items()},research_artifacts=dict(reference=REFERENCE,offsets=OFFSETS,historical=HISTORICAL),legacy_raw=legacy,legacy_selection=final,research=research,challenger_audit=audit,actual_conditional_matchups=1,original_unchanged_fights=13,official_replacement_confirmed=False,official_stage_a_frozen=False,stage_b_eligible=False,bet_authorized=False,odds_used=False,visual_tape_reviewed=False,limitations="Conditional five-round scenario only. Both fighters have archived physical values, so no physical fill is needed. Refreshed core uses single-bout simulation indexing; legacy seed preserves original fight number. No official amendment or automatic grading eligibility.")
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open("x") as f:json.dump(report,f,indent=2,allow_nan=False)
    print("CONDITIONAL_REPLACEMENT",json.dumps(dict(identity=fighter_data,legacy_winner_p_a=legacy["winner_reference_p_a"],legacy_joint=legacy["joint_calibrated"],historical=legacy["historical_shadow"],unified=legacy["oof_unified_shadow"],research_winners={k:v["winner_p_a"] for k,v in research["models"].items()},challengers={k:{"p_a":v["p_a"],"six_joint":v["six_joint"]} for k,v in research["challengers"].items()},stage_b_eligible=False,official_stage_a_frozen=False,sha256=digest(args.output.read_bytes())),allow_nan=False))
if __name__=="__main__":main()
