"""UFC 335 odds-free source audit. No invented identities or model picks."""
import argparse,json,sqlite3
from pathlib import Path
from collections import defaultdict
from datetime import date
import pandas as pd
import rebuild_v027 as rb
from run_recovered_core_research import registration,load,require,sha,resolve,ROOT
from audit_worldwide_mma_history_v4 import aliases,namekey
from wshlx_ufc.historical_data import txt,bout
from wshlx_ufc.prefight_finish_resistance import _load_records
DRAFT=ROOT/"research/lineups/ufc335_2026-12-12_stage_a_draft.json"
def main():
    p=argparse.ArgumentParser()
    for k in ("dataset","db","output"):p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args();r=registration();d=json.loads(DRAFT.read_text());t,h=load(a.dataset,r["dataset_hashes"]["ufc_fight_stats.csv"])
    require(h==r["dataset_hashes"] and sha(a.db)==r["identity_db"]["sha256"],"Source drift")
    require(len(d["fights"])==13 and d["odds_used"] is False and d["stage_a_frozen"] is False,"Draft drift")
    con=sqlite3.connect(a.db.resolve().as_uri()+"?mode=ro",uri=True);ali=aliases(con);idx=defaultdict(set)
    for i,keys in ali.items():
        for k in keys:idx[k].add(i)
    profiles=defaultdict(set);archive_names=set()
    for x in t["fighters"].to_dict("records"):
        n=txt(x["FIGHTER"]);u=txt(x["URL"]);archive_names.add(n)
        if "/fighter-details/" in u:profiles[u.rstrip("/").rsplit("/",1)[-1]].add(n)
    for x in t["results"]["BOUT"]:archive_names.update(bout(x) or ())
    rb.TRAINING_CUTOFF=pd.Timestamp("2026-12-06",tz="UTC")
    bouts,stats,static=rb.load_fights(a.dataset)
    records=_load_records(a.dataset,date(2026,12,6));by=defaultdict(list)
    for x in records:
        for side in ("a","b"):by[x[side]].append(x)
    output=[];candidate=[];used=set()
    for f in d["fights"]:
        pair=[];sides={}
        for side in ("a","b"):
            n=f[side];ids=sorted(idx[namekey(n)])
            z=dict(name=n,regional_candidates=ids,status="REVIEW_REQUIRED",profile_candidates=[])
            if len(ids)==1:
                fid=ids[0];owned={x[0] for x in con.execute("SELECT source_id FROM fighter_aliases WHERE source='ufcstats' AND fighter_id=?",(fid,))}
                z["profile_candidates"]=[dict(profile_id=sid,archive_names=sorted(profiles[sid])) for sid in sorted(owned)]
                good=[sid for sid in owned if len(profiles[sid])==1 and namekey(next(iter(profiles[sid]))) in ali[fid] and {x[0] for x in con.execute("SELECT fighter_id FROM fighter_aliases WHERE source='ufcstats' AND source_id=?",(sid,))}=={fid}]
                if len(good)==1 and fid not in used:
                    sid=good[0];source=next(iter(profiles[sid]));z.update(status="EXACT_PROFILE_CANDIDATE",regional_id=fid,ufcstats_profile_id=sid,source_name=source,identity_source_url="https://ufcstats.com/fighter-details/"+sid)
                    pair.append({k:z[k] for k in ("name","regional_id","ufcstats_profile_id","identity_source_url")});used.add(fid)
                    hist=sorted(by[source],key=lambda x:x["date"])
                    z["prior_ufc_record_rows"]=len(hist);z["prior_paired_stats_rows"]=sum(x["stats_a"] is not None and x["stats_b"] is not None for x in hist);z["last_recorded_fight"]=hist[-1]["date"].isoformat() if hist else None
                    st=static.get(rb.norm_name(source),{});z["physical_archive"]={k:str(st[k]) if k in st and pd.notna(st[k]) else None for k in ("height_inches","reach_inches","dob")}
                elif not owned and not any(namekey(a0) in ali[fid] for a0 in archive_names):
                    z["status"]="REGIONAL_ONLY_REQUIRES_EXTERNAL_IDENTITY_REVIEW"
                    z["regional_id"]=fid
                    z["regional_aliases"]=list(con.execute("SELECT source,source_id,name FROM fighter_aliases WHERE fighter_id=? AND source IN ('sherdog','ufcstats')",(fid,)))
            sides[side]=z
        if len(pair)==2:
            item=dict(a=pair[0],b=pair[1],scheduled_rounds=f["scheduled_rounds"],weight_class=f["weight_class"])
            try:resolved=resolve(t,[item],con)
            except ValueError as exc:
                sides["resolve_error"]=str(exc)
            else:candidate.append(item)
        output.append(dict(fight_no=f["fight_no"],weight_class=f["weight_class"],scheduled_rounds=f["scheduled_rounds"],**sides))
    con.close()
    out=dict(schema="WSHLX_UFC335_IDENTITY_INPUT_AUDIT_V1",draft_sha256=sha(DRAFT),history_through=r["history_through"],dataset_hashes=h,identity_db_sha256=sha(a.db),fighters=26,fights=output,exact_profile_candidates=sum(z[s]["status"]=="EXACT_PROFILE_CANDIDATE" for z in output for s in ("a","b")),both_sides_resolver_passed=len(candidate),candidate_fights=candidate,identity_verification_complete=False,stage_a_frozen=False,odds_used=False,actual_predictions=0,limits="Exact database aliases and profile ownership are candidates, not external fighter verification. Regional-only and ambiguity require separate source review. Legacy physical approvals and Stage A request are event-specific.")
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open("x") as fp:json.dump(out,fp,indent=2,allow_nan=False)
    print("UFC335_INPUT_AUDIT",json.dumps(out,allow_nan=False))
if __name__=="__main__":main()
