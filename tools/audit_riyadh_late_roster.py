"""Identify late roster additions in pinned source without inferring or mutating IDs."""
import json,hashlib
from collections import Counter
from pathlib import Path
import pandas as pd
import audit_worldwide_mma_history_v4 as a
import rebuild_v027 as rb
from audit_ufc_identity_overlay import DB,SHA
from run_refreshed_three_view_card import source,prepare,resolve
from audit_low_sample_history import class_method
from wshlx_ufc.historical_data import normalize_events,bout,txt
TARGETS=[("Anvarbek Daniyalbekov","274397","1995-05-27"),("Robert Bryczek","85060","1990-07-04")]
CUTOFF="2026-11-25"
def main():
    assert hashlib.sha256(DB.read_bytes()).hexdigest()==SHA
    a.DATE_CUTOFF=CUTOFF
    t=source();_,static,history,coverage=prepare(t)
    dates={txt(x.event):str(x.date.date()) for x in normalize_events(t["events"]).itertuples(index=False) if pd.notna(x.date)}
    con=a.get_tables(DB);out=[];bouts=[]
    try:
        aliases=a.aliases(con)
        for name,sher,dob in TARGETS:
            candidates={i for i,v in aliases.items() if a.namekey(name) in v}
            sh={r[0] for r in con.execute("SELECT fighter_id FROM fighter_aliases WHERE source='sherdog' AND source_id=?",(sher,))}
            ids=sorted(candidates|sh);dossiers=[]
            for fid in ids:
                profile=dict(con.execute("SELECT fighter_id,name,dob FROM fighters WHERE fighter_id=?",(fid,)).fetchone())
                mapped=[dict(r) for r in con.execute("SELECT source,source_id,name FROM fighter_aliases WHERE fighter_id=?",(fid,))]
                rr=[dict(r) for r in con.execute("""SELECT e.date AS day,e.promotion,f.fight_id,f.bout_type,f.method,p.result,o.fighter_id AS opponent_id,op.name AS opponent FROM fight_participants p JOIN fights f ON f.fight_id=p.fight_id JOIN events e ON e.event_id=f.event_id LEFT JOIN fight_participants o ON o.fight_id=f.fight_id AND o.fighter_id<>p.fighter_id LEFT JOIN fighters op ON op.fighter_id=o.fighter_id WHERE p.fighter_id=? AND e.date IS NOT NULL AND e.date<? ORDER BY e.date,f.fight_id""",(fid,CUTOFF))]
                h=a.history_for_ids(con,[fid])[fid];kept={r["fight_id"] for r in h}
                counts=Counter(r["fight_id"] for r in rr)
                oh=a.history_for_ids(con,{r["opponent_id"] for r in rr if r["opponent_id"] is not None})
                for r in rr:
                    r["included_in_history"]=r["fight_id"] in kept;r["class"]=class_method(r["method"])
                    r["opponent_prior"]={k:sum(x["result"]==k for x in oh.get(r["opponent_id"],[]) if x["date"]<r["day"]) for k in ("W","L","D")} if r["opponent_id"] is not None and counts[r["fight_id"]]==1 else None
                dossiers.append({"profile":profile,"aliases":mapped,"record":dict(Counter(r["result"] for r in h)),"wins_by_method":dict(Counter(class_method(r["method"]) for r in h if r["result"]=="W")),"losses_by_method":dict(Counter(class_method(r["method"]) for r in h if r["result"]=="L")),"promotions":dict(Counter(r["promotion"] for r in h)),"prior":a.prior(h,"2026-12-05"),"rows":rr,"ambiguous_fights":[k for k,v in counts.items() if v!=1],"missing_opponents":sum(r["opponent_id"] is None for r in rr)})
            rawprof=[{k:txt(r.get(k)) for k in ("FIGHTER","URL","DOB","HEIGHT","REACH","WEIGHT")} for r in t["fighters"].to_dict("records") if a.namekey(txt(r["FIGHTER"]))==a.namekey(name)]
            raw=[]
            for r in t["results"].to_dict("records"):
                pair=bout(r["BOUT"]);day=dates.get(txt(r["EVENT"]))
                if pair and day and day<CUTOFF and a.namekey(name) in [a.namekey(n) for n in pair]:raw.append({k:txt(r.get(k)) for k in ("EVENT","BOUT","OUTCOME","METHOD")}|{"date":day})
            hh=history.get(rb.norm_name(name),[]);st=static.get(rb.norm_name(name),{})
            match=[d for d in dossiers if d["profile"]["fighter_id"] in sh and d["profile"]["fighter_id"] in candidates and d["profile"]["dob"]==dob]
            identity=None
            if len(match)==1:
                d=match[0];sid=[r["source_id"] for r in d["aliases"] if r["source"]=="ufcstats"]
                if len(sid)<=1:identity={"name":name,"regional_id":d["profile"]["fighter_id"],"ufcstats_profile_id":sid[0] if sid else None}
            # Specific reviewed split crosswalk, not a general fuzzy matching rule.
            if name=="Anvarbek Daniyalbekov" and identity is not None:
                assert identity=={"name":name,"regional_id":117690,"ufcstats_profile_id":None}
                assert {d["profile"]["fighter_id"] for d in dossiers}=={117690,180005}
                identity={**identity,"ufcstats_profile_id":"859e0dafd04fe1ca"}
            bouts.append(identity)
            out.append({"name":name,"sherdog_id":sher,"expected_dob":dob,"candidates":dossiers,"archive_profiles":rawprof,"archive_results":raw,"reference_decisive_prior":len(hh),"reference_paired_stats_prior":sum(r["paired_stats_available"] for r in hh),"archive_physical":{"height_known":bool(pd.notna(st.get("height_inches"))),"reach_known":bool(pd.notna(st.get("reach_inches")))},"candidate_identity":identity})
        resolved=None;error=None
        if all(bouts):
            try:resolved=resolve(t,[{"a":bouts[0],"b":bouts[1]}],con)
            except ValueError as e:error=str(e)
        if resolved is None:raise ValueError("Late addition identity resolver failed: "+str(error))
        assert [x["regional_id"] for x in resolved[0]]==[117690,59865]
        assert [x["identity_status"] for x in resolved[0]]==["CORROBORATED_SPLIT_ID_PROFILE_CROSSWALK","PROFILE_ID_MATCH"]
        result={"schema":"WSHLX_LATE_ROSTER_SOURCE_AUDIT_V1","source_sha256":SHA,"cutoff_exclusive":CUTOFF,"fighters":out,"resolved_candidate":resolved,"resolution_error":error,"reference_coverage":coverage,"lineup_attested":False,"actual_predictions":0,"inputs_changed":False}
        Path("riyadh_late_roster_audit.json").write_text(json.dumps(result,indent=2,allow_nan=False))
        compact=[{**{k:v for k,v in x.items() if k!="candidates"},"candidates":[{**{k:v for k,v in d.items() if k!="rows"},"recent_rows":d["rows"][-5:]} for d in x["candidates"]]} for x in out]
        print("LATE_ROSTER_AUDIT",json.dumps({"fighters":compact,"resolved_candidate":resolved,"resolution_error":error,"actual_predictions":0},allow_nan=False))
    finally:con.close()
if __name__=="__main__":main()
