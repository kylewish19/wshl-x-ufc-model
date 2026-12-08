"""Quarantine possible missing-stat recoveries; no source mutation or training."""
import argparse,hashlib,json,sqlite3,math
from pathlib import Path
from collections import Counter
from audit_worldwide_mma_history_v4 import aliases,namekey
from wshlx_ufc.historical_data import method,secs

ROOT=Path(__file__).resolve().parents[1]
SHA="3346430cbc45a553f391d7fce9028a29f975da419bf3ffb2b467ab34d22435ff"
FIELDS=("knockdowns","sig_str_land","sig_str_att","ground_land","ground_att","td_land","td_att","sub_att","ctrl_sec")
PAIRS=("sig_str","ground","td")
def require(ok,msg):
    if not ok:raise ValueError(msg)
def read(p):return json.loads(Path(p).read_text())
def main():
    p=argparse.ArgumentParser()
    for k in ("db","inventory","output"):p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args()
    require(hashlib.sha256(a.db.read_bytes()).hexdigest()==SHA,"Source hash drift")
    inv=read(a.inventory)
    require(inv["missing"]==len(inv["rows"])==45,"Inventory drift")
    expected={}
    for fn in ("ufc334_2026-11-14_verified_outcomes.json","ufcqatar_2026-11-21/verified_event_results_2026-11-24.json"):
        src=read(ROOT/"data/results"/fn)
        for f in src["fights"]:
            if f["method"] not in ("KO","SUB","DEC"):continue
            names=[f["a"],f["b"]] if "a" in f else [f["winner"],f["loser"]]
            expected[(src["event_date"],*sorted(map(namekey,names)))]=f["winner"]
    require(len(expected)==24,"Recent decisive results drift")
    con=sqlite3.connect("file:"+str(a.db)+"?mode=ro",uri=True);con.row_factory=sqlite3.Row
    ali=aliases(con)
    rows=[]
    for r in inv["rows"]:
        day=r["date"];pair=(r["fighter_a"],r["fighter_b"]);key=tuple(map(namekey,pair))
        recent=day in ("2026-11-14","2026-11-21")
        u=r.get("fight_url") or ""
        sid=u.rsplit("/",1)[-1] if "/fight-details/" in u else None
        candidates=list(con.execute("""SELECT f.*, e.date AS event_date FROM fights f JOIN events e ON e.event_id=f.event_id
            WHERE e.date=? AND EXISTS(SELECT 1 FROM fight_aliases z WHERE z.fight_id=f.fight_id AND z.source='ufcstats' AND (? IS NULL OR z.source_id=?))""",(day,sid,sid)))
        matches=[]
        for f in candidates:
            people=list(con.execute("SELECT p.*,n.name FROM fight_participants p JOIN fighters n ON n.fighter_id=p.fighter_id WHERE p.fight_id=?",(f["fight_id"],)))
            if len(people)!=2:continue
            x,y=people
            if key[0] in ali[x["fighter_id"]] and key[1] in ali[y["fighter_id"]]:matches.append((f,[x,y]))
            elif key[0] in ali[y["fighter_id"]] and key[1] in ali[x["fighter_id"]]:matches.append((f,[y,x]))
        out=dict(fight_key=r["fight_key"],date=day,fighters=pair,source_id=sid,recent=recent,match_count=len(matches),status="UNRESOLVED_IDENTITY")
        if len(matches)==1:
            f,people=matches[0];fid=f["fight_id"];out["canonical_id"]=fid
            mm=method(f["method"]);duration=(f["end_round"]-1)*300+secs(f["end_time"]) if f["end_round"] and f["end_time"] else None
            match_method=mm==("KO_TKO" if r["method"]=="KO" else r["method"])
            match_duration=duration==r["duration_seconds"]
            winner_ok=None
            if recent:
                winner=expected[(day,*sorted(key))]
                winner_ok=[p["result"] for p in people]==["W" if namekey(n)==namekey(winner) else "L" for n in pair]
            out.update(method_match=match_method,duration_match=match_duration,winner_match=winner_ok,canonical_duration=duration)
            ss=[]
            for n,person in zip(pair,people):
                rr=[dict(x) for x in con.execute("SELECT * FROM round_stats WHERE fight_id=? AND fighter_id=? AND source='ufcstats' ORDER BY round",(fid,person["fighter_id"]))]
                complete=bool(rr) and [x["round"] for x in rr]==list(range(1,(f["end_round"] or 0)+1))
                valid=complete and all(type(x.get(k)) is int and x[k]>=0 for x in rr for k in FIELDS)
                if valid:
                    valid=all(x[k+"_land"]<=x[k+"_att"] for x in rr for k in PAIRS)
                    if recent:valid=valid and all(x["ctrl_sec"]<= (secs(f["end_time"]) if x["round"]==f["end_round"] else 300) for x in rr)
                ss.append(dict(name=n,canonical_name=person["name"],fighter_id=person["fighter_id"],rounds_complete=complete,required_fields_valid=valid,rounds=rr))
            out["sides"]=ss
            if match_method and match_duration and (winner_ok if recent else True):
                out["status"]="CANDIDATE_COMPLETE_REQUIRED_FIELDS" if all(s["required_fields_valid"] for s in ss) else "MATCHED_INCOMPLETE_STATS"
            else:out["status"]="OUTCOME_MISMATCH"
        rows.append(out)
    con.close()
    report=dict(schema="WSHLX_MISSING_STATS_CANONICAL_QUARANTINE_V1",source_sha256=SHA,inventory_sha256=hashlib.sha256(a.inventory.read_bytes()).hexdigest(),
        source_tag="db-2026-12-06-1926",rows=rows,summary=dict(Counter(x["status"] for x in rows)),recent_summary=dict(Counter(x["status"] for x in rows if x["recent"])),training_eligible=False,repairs=0,
        limits="Canonical UFCStats-derived, not direct official scrape. Recent result and date/alias checks, older outcome winner not verified here. Required-field checks only; secondary comparison and chronological rebuild still required. No automatic fill.")
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open("x") as h:json.dump(report,h,indent=2,allow_nan=False)
    print("RECOVERY_QUARANTINE",json.dumps({**{k:v for k,v in report.items() if k!="rows"},"cases":[{k:v for k,v in x.items() if k!="sides"} for x in rows]},allow_nan=False))
if __name__=="__main__":main()
