"""Audit terminal-round omission and exposure in historical submission data.
Research only; no forecast or production changes. Uses pinned Nov7 archive
for a matched comparison with prior Round86, not latest production history.
"""
from collections import Counter,defaultdict
from datetime import date
from pathlib import Path
import hashlib,json,math
from wshlx_ufc.prefight_finish_resistance import _load_records,ARCHIVE
from wshlx_ufc.round_method_v10 import read_rounds

def require(ok,msg):
    if not ok: raise ValueError(msg)

def audit(records,rounds):
    counts=Counter(); by=defaultdict(Counter)
    for r in records:
        counts["all_bouts"]+=1
        elapsed=r["elapsed_seconds"]
        if r["date"].year<2001 or r.get("round_format_mismatch") or not 0<elapsed<=1500:
            counts["excluded_format_or_duration"]+=1
            continue
        counts["eligible_bouts"]+=1
        terminal=int(math.ceil(elapsed/300))
        key=(r["event"],*sorted((r["a"],r["b"])))
        outcome=r["method"]
        group=by[outcome]
        group["bouts"]+=1
        if outcome=="SUB":counts["submission_bouts"]+=1
        for rnd in range(1,terminal+1):
            seconds=min(300,elapsed-(rnd-1)*300)
            a,b=(rounds.get((key,r[s],rnd)) for s in ("a","b"))
            part="partial_terminal" if seconds<300 else "full_terminal" if rnd==terminal else "nonterminal_full"
            group[part+"_expected_rounds"]+=1
            if a is None or b is None:
                group[part+"_missing_pair"]+=1
                continue
            for s,x in enumerate((a,b)):
                if x["sub"] is not None:
                    group[part+"_observed_fighter_rounds"]+=1
                    group[part+"_observed_seconds"]+=seconds
                    group[part+"_attempts"]+=x["sub"]
                    group[part+"_positive_attempt_rounds"]+=int(x["sub"]>0)
                else:group[part+"_missing_sub_fields"]+=1
                if x["ctrl"] is not None:
                    group[part+"_control_observed"]+=1
                    group[part+"_invalid_control"]+=int(x["ctrl"]>seconds)
            if outcome=="SUB" and rnd==terminal:
                require(r["result"] in (("W","L"),("L","W")),"Invalid submission result")
                win=a if r["result"][0]=="W" else b
                group[part+"_submission_winner_rounds"]+=1
                if win["sub"] is None:
                    group[part+"_winner_attempt_unknown"]+=1
                elif win["sub"]==0:
                    group[part+"_winner_attempt_zero"]+=1
                else:
                    group[part+"_winner_attempt_positive"]+=1
    out={}
    for meth,c in by.items():
        row=dict(c)
        for part in ("nonterminal_full","full_terminal","partial_terminal"):
            sec=c[part+"_observed_seconds"]
            row[part+"_attempts_per15"]=900*c[part+"_attempts"]/sec if sec else None
        out[meth]=row
    return {"counts":dict(counts),"by_method":out}

def self_test():
    r={"date":date(2025,1,1),"event":"test","a":"A","b":"B","result":("W","L"),"method":"SUB","elapsed_seconds":350}
    key=("test","A","B")
    rows={(key,"A",1):{"sub":0,"ctrl":30},(key,"B",1):{"sub":None,"ctrl":0},
          (key,"A",2):{"sub":1,"ctrl":20},(key,"B",2):{"sub":0,"ctrl":60}}
    a=audit([r],rows)["by_method"]["SUB"]
    require(a["nonterminal_full_observed_seconds"]==300,"Missing-as-zero regression")
    require(a["partial_terminal_observed_seconds"]==100,"Exposure regression")
    require(a["partial_terminal_winner_attempt_positive"]==1,"Terminal winner regression")
    require(a["partial_terminal_invalid_control"]==1,"Control validation regression")
    require(a["partial_terminal_attempts_per15"]==9,"Rate regression")

def main():
    self_test()
    manifest=json.loads((ARCHIVE/"availability.json").read_text())
    hashes={}
    for name in ("ufc_event_details.csv","ufc_fight_results.csv","ufc_fight_stats.csv"):
        path=ARCHIVE/name
        sha=hashlib.sha256(path.read_bytes()).hexdigest()
        require(sha==manifest["source_csv_files"][name]["sha256"] and path.stat().st_size==manifest["source_csv_files"][name]["bytes"],"Pinned source drift "+name)
        hashes[name]=sha
    records=_load_records(ARCHIVE,date(2026,11,14))
    require(len(records)==8871,"Historical archive drift")
    rows,parse=read_rounds()
    report=dict(schema="WSHLX_SUBMISSION_ROUND_EXPOSURE_AUDIT_V1",research_only=True,
        new_training=False,no_model_promoted=True,prospective_credit=0,source_sha256=hashes,
        source_cutoff_exclusive="2026-11-14",round_parse=parse,**audit(records,rows),
        limitations="Descriptive audit of completed fights. Attempts are not unique submission opportunities or escapes. Partial-round rates are subject to informative stopping and must not be interpreted causally. Zero attempts can coexist with a recorded submission win. No target fight stats allowed in future predictors.")
    print("SUBMISSION_EXPOSURE_AUDIT",json.dumps(report,allow_nan=False))
    with Path("submission_round_exposure_audit.json").open("x") as f:json.dump(report,f,indent=2,allow_nan=False)
if __name__=="__main__":main()
