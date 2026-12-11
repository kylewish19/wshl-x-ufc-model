"""Reconcile quarantined recent round stats with archived secondary sources.
Only exact dated participant/round joins. No training or source mutation.
"""
import argparse,csv,json,hashlib
from pathlib import Path
from collections import Counter
ROOT=Path(__file__).resolve().parents[1]
SOURCES={
"2026-11-14":("data/results/ufc334_2026-11-14_verified_outcomes.json","data/raw/ufc334_2026-11-14/ufc334_fighter_mirror_per_round_PROVISIONAL.csv"),
"2026-11-21":("data/results/ufcqatar_2026-11-21/verified_event_results_2026-11-24.json","data/results/ufcqatar_2026-11-21/fightingdata_round_stats_secondary_2026-11-24.csv")}
TOTAL="data/results/ufcqatar_2026-11-21/ufcstats_derived_postevent_fight_totals_2026-11-24.json"
ROUND_FIELDS=("sig_str_land","sig_str_att","td_land","td_att","ctrl_sec","knockdowns")
TOTAL_FIELDS={"knockdowns":"knockdowns","significant_strikes_landed":"sig_str_land","significant_strikes_attempted":"sig_str_att","total_strikes_landed":"total_str_land","total_strikes_attempted":"total_str_att","takedowns_landed":"td_land","takedowns_attempted":"td_att","submission_attempts":"sub_att","reversals":"reversals","control_time_mmss":"ctrl_sec"}
def require(ok,msg):
    if not ok:raise ValueError(msg)
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def clock(s):
    m,t=map(int,s.split(":"));return m*60+t
def index(rows,key):
    out={}
    for r in rows:
        k=key(r);require(k not in out,"Duplicate source key "+str(k));out[k]=r
    return out
def main():
    p=argparse.ArgumentParser()
    for k in ("quarantine","output"):p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args();q=read(a.quarantine)
    require(q["schema"]=="WSHLX_MISSING_STATS_CANONICAL_QUARANTINE_V1" and q["training_eligible"] is False and q["source_sha256"]=="3346430cbc45a553f391d7fce9028a29f975da419bf3ffb2b467ab34d22435ff","Quarantine provenance")
    recent=[r for r in q["rows"] if r["recent"]]
    require(len(recent)==24 and len({r["canonical_id"] for r in recent})==24,"Recent population")
    totals=index(read(ROOT/TOTAL)["fights"],lambda f:f["fight_no"])
    findings=[];matched=[];comparisons=Counter();source_hashes={TOTAL:sha(ROOT/TOTAL)}
    for day,(rp,sp) in SOURCES.items():
        source_hashes.update({rp:sha(ROOT/rp),sp:sha(ROOT/sp)})
        outcomes=read(ROOT/rp)["fights"]
        def pair(f):return tuple(sorted([f["a"],f["b"]] if "a" in f else [f["winner"],f["loser"]]))
        decisive=index([f for f in outcomes if f["method"] in ("KO","SUB","DEC")],pair)
        require(len(decisive)==12,"Outcome population")
        with (ROOT/sp).open() as h:
            raw=list(csv.DictReader(h))
        allowed={f["fight_no"] for f in decisive.values()}
        sec=index([x for x in raw if int(x["fight_no"]) in allowed],lambda x:(int(x["fight_no"]),x["fighter"],int(x["round"])))
        seen=set()
        for r in [v for v in recent if v["date"]==day]:
            require(r["status"]=="CANDIDATE_COMPLETE_REQUIRED_FIELDS" and r["winner_match"] and r["method_match"] and r["duration_match"],"Unverified candidate")
            f=decisive[tuple(sorted(r["fighters"]))];n=f["fight_no"];diff=[]
            require(r["canonical_duration"]==(f["round"]-1)*300+clock(f.get("time",f.get("round_clock"))),"Duration mismatch")
            require({s["name"] for s in r["sides"]}==set(r["fighters"]),"Side mismatch")
            for s in r["sides"]:
                name=s["name"];rr=s["rounds"]
                require([x["round"] for x in rr]==list(range(1,f["round"]+1)),"Round sequence mismatch")
                for z in rr:
                    k=(n,name,z["round"]);require(k in sec and k not in seen,"Missing or duplicate comparison "+str(k));seen.add(k)
                    t=sec[k]
                    cols=("sig_str_landed","sig_str_attempted","takedowns_landed","takedowns_attempted","control_seconds","knockdowns") if day=="2026-11-14" else ("sig_landed","sig_attempted","td_landed","td_attempted","control_seconds","knockdowns")
                    for ck,sk in zip(ROUND_FIELDS,cols,strict=True):
                        comparisons[day+"_round"]+=1;v=int(t[sk])
                        if z[ck]!=v:diff.append(dict(name=name,round=z["round"],field=ck,canonical=z[ck],secondary=v))
                if day=="2026-11-21":
                    t=index(totals[n]["fighter_stats"],lambda x:x["name"])[name]
                    require(t["result"]==("W" if name==f["winner"] else "L"),"Total source result mismatch")
                    for sk,ck in TOTAL_FIELDS.items():
                        comparisons[day+"_total"]+=1;v=clock(t[sk]) if sk=="control_time_mmss" else t[sk]
                        canonical=sum(z[ck] for z in rr) if all(type(z.get(ck)) is int for z in rr) else None
                        if canonical!=v:diff.append(dict(name=name,round=None,field=ck,canonical=canonical,secondary=v))
            findings.append(dict(date=day,fight_no=n,fight_key=r["fight_key"],canonical_id=r["canonical_id"],differences=diff,status="MATCHED_ALL_AVAILABLE_FIELDS" if not diff else "DISAGREEMENT"))
            if not diff:matched.append(r)
        require(seen==set(sec),"Unused secondary rows")
    require(len(findings)==24,"Coverage drift")
    out=dict(schema="WSHLX_RECOVERED_RECENT_STATS_RECONCILIATION_V1",quarantine_sha256=sha(a.quarantine),source_sha256=q["source_sha256"],secondary_file_sha256=source_hashes,compared=dict(comparisons),summary=dict(Counter(x["status"] for x in findings)),findings=findings,matched_candidates=matched,training_eligible=False,repairs=0,limitations="Only overlapping secondary fields crosschecked. Ground strikes and some submission data lack independent per-round comparison; canonical source is UFCStats-derived, not a direct scrape. Matched candidates still require chronological rebuild, identity and data-quality tests. Older 21 remain missing.")
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open("x") as h:json.dump(out,h,indent=2,allow_nan=False)
    print("RECENT_RECOVERY_RECONCILIATION",json.dumps({k:v for k,v in out.items() if k!="matched_candidates"},allow_nan=False))
if __name__=="__main__":main()
