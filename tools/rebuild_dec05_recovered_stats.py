"""Versioned stats-only recovery over the registered Dec5 source.
Never change results, profiles, or frozen forecasts. Validate as-of feature deltas.
"""
import argparse,json,hashlib,math
from collections import Counter
from pathlib import Path
import pandas as pd
import numpy as np
from refit_dec05_research_heads import load,ref_rows,HASHES
from audit_identity_safe_csv import frame,FILES
from extend_identity_safe_history_dec05 import reference
from wshlx_ufc.historical_data import normalize_events,txt

def require(ok,msg):
    if not ok:raise ValueError(msg)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def clock(s):return f"{s//60}:{s%60:02d}"
def count(r,k):
    l,a=r.get(k+"_land"),r.get(k+"_att")
    if l is None or a is None:return None
    require(type(l) is int and type(a) is int and 0<=l<=a,"Invalid counts "+k)
    return f"{l} of {a}"
def pct(r,k):
    l,a=r.get(k+"_land"),r.get(k+"_att")
    return str(int(100*l/a))+"%" if a else "---"
def changed_rows(a,b,day_col,side_cols,first,keys,labels):
    require(len(a)==len(b) and list(a.columns)==list(b.columns),"Feature shape drift")
    pd.testing.assert_frame_equal(a[keys+labels],b[keys+labels])
    eq=a.eq(b)|(a.isna()&b.isna())
    # pandas nullable comparison may propagate NA; treat one-sided NA as a change.
    changed=~eq.fillna(False).all(axis=1)
    days=pd.to_datetime(a[day_col],utc=True)
    require(not changed[days<=pd.Timestamp("2026-11-14",tz="UTC")].any(),"Pre-event leakage")
    for i in a.index[changed]:
        day=days.loc[i].date().isoformat()
        require(any(first.get(str(a.at[i,k]),"9999")<day for k in side_cols),"Unexpected nonhistorical feature delta")
    return {"changed":int(changed.sum()),"by_date":dict(Counter(days.loc[changed].dt.strftime("%Y-%m-%d")))}
def main():
    p=argparse.ArgumentParser()
    for k in ("dataset","reconciled","output"):p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args();require(not a.output.exists(),"No overwrite")
    old=load(a.dataset);r=json.loads(a.reconciled.read_text())
    require(r["schema"]=="WSHLX_RECOVERED_RECENT_STATS_RECONCILIATION_V1" and r["training_eligible"] is False and r["summary"]=={"MATCHED_ALL_AVAILABLE_FIELDS":24},"Reconciliation gate")
    require(r["quarantine_sha256"]=="d9197466378e6de3f69cc953b54236731c9c0b2243cf04149bea7a1076adfb02","Quarantine identity")
    require(r["source_sha256"]=="3346430cbc45a553f391d7fce9028a29f975da419bf3ffb2b467ab34d22435ff" and r["compared"]=={"2026-11-14_round":396,"2026-11-21_round":384,"2026-11-21_total":240},"Source coverage")
    require(all(not x["differences"] for x in r["findings"]),"Disagreement")
    hits={x["fight_key"]:x["canonical_id"] for x in r["findings"]}
    require(len(hits)==24 and len(r["matched_candidates"])==24,"Candidate drift")
    dates={txt(x.event):x.date.date().isoformat() for x in normalize_events(old["events"]).itertuples(index=False) if pd.notna(x.date)}
    result_rows={}
    for x in old["results"].to_dict("records"):
        day=dates.get(txt(x["EVENT"]))
        if day not in ("2026-11-14","2026-11-21"):continue
        key=day+"|"+txt(x["BOUT"])
        require(key not in result_rows,"Duplicate result")
        result_rows[key]=x
    existing=set(zip(old["stats"]["EVENT"].map(txt),old["stats"]["BOUT"].map(txt)))
    rows=[];first={};seen=set();day_sides=set()
    required=("knockdowns","sig_str_land","sig_str_att","ground_land","ground_att","td_land","td_att","sub_att","ctrl_sec")
    for f in r["matched_candidates"]:
        key=f["fight_key"];require(key not in seen and hits[key]==f["canonical_id"],"Identity drift");seen.add(key)
        x=result_rows[key];day=f["date"];ev,b=txt(x["EVENT"]),txt(x["BOUT"])
        require((ev,b) not in existing and b==" vs. ".join(f["fighters"]),"Bout or existing stats drift")
        require(f["winner_match"] and f["method_match"] and f["duration_match"],"Outcome drift")
        n=int(x["ROUND"]);elapsed=int(f["canonical_duration"])
        require(0<elapsed-(n-1)*300<=300,"Invalid terminal duration")
        require([s["name"] for s in f["sides"]]==f["fighters"],"Side order")
        for s in f["sides"]:
            name=s["name"];require((day,name) not in day_sides,"Same-day repeat fighter");day_sides.add((day,name))
            first[name]=min(day,first.get(name,day))
            rr=s["rounds"];require([z["round"] for z in rr]==list(range(1,n+1)),"Round sequence")
            for z in rr:
                require(z["fighter_id"]==s["fighter_id"] and z["fight_id"]==f["canonical_id"] and z["source"]=="ufcstats","Source row identity")
                require(all(type(z.get(k)) is int and z[k]>=0 for k in required),"Missing required stat")
                dur=elapsed-(n-1)*300 if z["round"]==n else 300
                require(z["ctrl_sec"]<=dur,"Control exposure")
                rows.append({"EVENT":ev,"BOUT":b,"ROUND":f"Round {z['round']}","FIGHTER":name,"KD":z["knockdowns"],
                    "SIG.STR.":count(z,"sig_str"),"TOTAL STR.":count(z,"total_str"),"TD":count(z,"td"),"SUB.ATT":z["sub_att"],"REV.":z.get("reversals"),"CTRL":clock(z["ctrl_sec"]),
                    "HEAD":count(z,"head"),"BODY":count(z,"body"),"LEG":count(z,"leg"),"DISTANCE":count(z,"dist"),"CLINCH":count(z,"clinch"),"GROUND":count(z,"ground"),
                    "SIG.STR. %":pct(z,"sig_str"),"TD %":pct(z,"td")})
    require(seen==set(hits) and len(rows)==130,"Recovered row count")
    new={k:v.copy(deep=True) for k,v in old.items()}
    delta=pd.DataFrame(rows)
    require(set(("EVENT","BOUT","ROUND","FIGHTER","KD","SIG.STR.","TD","SUB.ATT","CTRL","GROUND"))<=set(old["stats"]),"Source schema")
    require(not delta.duplicated(["EVENT","BOUT","ROUND","FIGHTER"]).any(),"Duplicate round")
    new["stats"]=pd.concat([old["stats"],delta.reindex(columns=old["stats"].columns)],ignore_index=True)
    pd.testing.assert_frame_equal(old["stats"].reset_index(drop=True),new["stats"].iloc[:len(old["stats"])].reset_index(drop=True),check_dtype=False)
    for k in ("events","results","fighters"):pd.testing.assert_frame_equal(old[k],new[k])
    rb0,_,cov0=reference(old);rb1,hist,cov1=reference(new)
    require(cov0=={"paired":8800,"missing":45} and cov1=={"paired":8824,"missing":21},"Reference coverage")
    reports={}
    for label,x,y in zip(("winner","method","timing"),rb0,rb1,strict=True):
        reports[label]=changed_rows(x,y,"event_date",["fighter_a","fighter_b"],first,
            ["fight_key","event_date","fighter_a","fighter_b"],["winner","method","winner_is_a","scheduled_seconds","duration_seconds"])
    h0,h1=frame(old),frame(new)
    require(len(h0)==len(h1)==17740,"Historical perspective count")
    reports["historical"]=changed_rows(h0,h1,"date",["fighter","opponent"],first,
        ["fight_id","date","fighter","opponent"],["win","fight_method","scheduled_rounds","weight_class"])
    # Every recovered bout must have measured stats for both sides; check exact dates and names.
    import rebuild_v027 as rb
    for day,name in day_sides:
        items=[v for v in hist[rb.norm_name(name)] if v["event_date"].date().isoformat()==day]
        require(len(items)==1 and items[0]["paired_stats_available"],"History recovery not applied")
    a.output.mkdir(parents=True)
    hashes={}
    for k,n in FILES.items():
        q=a.output/n
        if k=="stats":new[k].to_csv(q,index=False)
        else:q.write_bytes((a.dataset/n).read_bytes())
        hashes[n]=sha(q)
    require(all(hashes[n]==HASHES[n] for k,n in FILES.items() if k!="stats"),"Nonstats hash drift")
    out=dict(schema="WSHLX_DEC05_RECOVERED_STATS_DATASET_V1",history_through="2026-12-05",base_hashes=HASHES,files=hashes,reconciliation_sha256=sha(a.reconciled),
        recovered_fights=24,recovered_round_rows=130,coverage_before=cov0,coverage_after=cov1,reference_fights=8845,historical_perspectives=17740,
        unchanged_through_first_recovery_event=True,changed_feature_rows=reports,only_earlier_affected_fighter_history=True,results_and_profiles_unchanged=True,
        source_odds_used=False,research_only=True,production_migrated=False,model_refit_performed=False,limits="Canonical UFCStats-derived, partial secondary overlap; 21 early fights remain missing. No new fight results or URL aliases invented.")
    (a.output/"manifest.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    print("RECOVERED_DATASET",json.dumps(out,allow_nan=False))
if __name__=="__main__":main()
