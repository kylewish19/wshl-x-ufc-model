"""Reconstruct only from frozen pre-event model probabilities and archived FanDuel prices.
No retroactive official wager, no refit, no prospective validation count.
"""
import hashlib,json,argparse
from pathlib import Path
from collections import defaultdict
from wshlx_ufc import double_chance_tracking as dc
ROOT=Path(__file__).resolve().parents[1]
EVENTS=[
("ufc333_2026-10-24","data/grades/ufc333_2026-10-24_stage_a_grade.json",False),
("ufcvegas124_2026-11-07","data/results/ufcvegas124_2026-11-07_all_models_grading.json",True),
("ufc334_2026-11-14","data/results/ufc334_2026-11-14_all_models_grading.json",True),
("ufcqatar_2026-11-21","data/grades/ufcqatar_2026_11_21_all_frozen_models_and_public_card_grade.json",False)]
def audit():
    hashes={};allrows=defaultdict(list);events={}
    def read(p):
        b=(ROOT/p).read_bytes();hashes[p]=hashlib.sha256(b).hexdigest();return json.loads(b)
    for slug,gpath,priced in EVENTS:
        rawpath="data/locks/"+slug+"/stage_a_model_raw_three_view.json"
        raw=read(rawpath)
        final=read("data/locks/"+slug+"/stage_a_final_selection.json")
        if raw["odds_used"] is not False or final["odds_used"] is not False or final["stage_a_frozen"] is not True or final["raw_model_path"]!=rawpath or final["raw_model_sha256"]!=hashes[rawpath]:
            raise ValueError("Raw prediction not bound to frozen final Stage A: "+slug)
        if raw["event_date"]!=final["event_date"] or final["frozen_at_utc"][:10]>=final["event_date"]:
            raise ValueError("Archive event or freeze date mismatch: "+slug)
        if [(r["fight_no"],r["a"],r["b"],r["winner_reference_pick"]) for r in raw["fights"]]!=[(r["fight_no"],r["a"],r["b"],r["official_reference_pick"]) for r in final["fights"]]:
            raise ValueError("Final Stage A identity mismatch: "+slug)
        g=read(gpath);truth=g.get("bouts",g.get("fights",g.get("per_fight")))
        results={r["fight_no"]:r for r in truth}
        if len(results)!=len(truth) or set(results)!={r["fight_no"] for r in raw["fights"]}:raise ValueError("Result cardinality")
        quotes={}
        if priced:
            q=read("data/quotes/"+slug+"_fanduel_user_screenshots.json")
            if q["sportsbook"]!="FanDuel":raise ValueError("Wrong sportsbook")
            quotes={r["fight_no"]:r for r in q["quoted_markets"]}
            if len(quotes)!=len(q["quoted_markets"]):raise ValueError("Duplicate quote")
        rows=defaultdict(list);excluded=[]
        for x in raw["fights"]:
            n=x["fight_no"];y=results[n];a=y.get("actual",y.get("result",y));winner=a["winner"];method=a.get("method_class",a.get("method"))
            if method not in ("KO","SUB","DEC"):
                excluded.append({"fight_no":n,"status":"NONDECISIVE_SETTLEMENT_NOT_ASSUMED","method":method});continue
            if winner not in (x["a"],x["b"]):raise ValueError("Outcome identity mismatch")
            q=quotes.get(n)
            if q and (q["a"],q["b"])!=(x["a"],x["b"]):raise ValueError("Quote orientation mismatch")
            for name,pick,p,j,stored in [
                ("reference",x["winner_reference_pick"],x["winner_reference_p_a"],x["joint_calibrated"],x["double_chance_calibrated"]),
                *[(name,x[k]["winner_pick"],x[k]["winner_p_a"],x[k]["joint_method"],x[k]["double_chance"]) for name,k in (("historical","historical_shadow"),("unified","oof_unified_shadow"))]]:
                s=dc.choose(p,j)
                side="A" if pick==x["a"] else "B" if pick==x["b"] else None
                if side!=s["selected_side"]:raise ValueError("Winner orientation mismatch")
                # Compare chosen market to originally serialized probabilities.
                k=side+"_"+s["pair"]
                if abs(stored[k]-s["probability"])>1e-8 or any(stored[z]>stored[k]+1e-8 for z in stored if z.startswith(side+"_")):raise ValueError("Stored DC mismatch")
                r=dc.score(s,"A" if winner==x["a"] else "B",method)
                odds=((q or {}).get("double_chance") or {}).get(side.lower(),{}).get(s["pair"])
                r.update(event=slug,fight_no=n,pick=pick,actual_winner=winner,actual_method=method,american_odds=odds,price_status="SETTLED_HYPOTHETICAL" if odds is not None else "MISSING_PRICE")
                if odds is not None:r["hypothetical_pnl_units"]=dc.one_unit(r["hit"],odds)
                rows[name].append(r);allrows[name].append(r)
        events[slug]={"excluded":excluded,"models":{n:dc.by_type(r) for n,r in rows.items()},"rows":dict(rows)}
    return {"schema":"WSHLX_ARCHIVED_DOUBLE_CHANCE_RECONSTRUCTION_V1","research_only":True,"prospective_count":0,"actual_wagers":False,"source_sha256":hashes,"events":events,"models":{n:dc.by_type(r) for n,r in allrows.items()}}
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--output",type=Path);args=ap.parse_args()
    out=audit()
    print("DOUBLE_CHANCE_ARCHIVE",json.dumps(out["models"],allow_nan=False))
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        with args.output.open("x") as f:json.dump(out,f,indent=2,allow_nan=False)
if __name__=="__main__":main()
