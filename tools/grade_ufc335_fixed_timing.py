"""UFC335 fixed all-bout timing diagnostic from immutable Stage A, never rerun model.
Direct and simulation forecasts remain separate; no quote imputation or wagers.
"""
import argparse,json,hashlib,math,unicodedata,re
from pathlib import Path
from collections import defaultdict
from wshlx_ufc.double_chance_tracking import one_unit
ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def norm(s):return re.sub("[^a-z0-9]","",unicodedata.normalize("NFKD",s).encode("ascii","ignore").decode().lower())
def summary(rows):
    decided=[x for x in rows if x["hit"] is not None]
    priced=[x for x in decided if x["price"] is not None]
    w=sum(x["hit"] for x in decided)
    units=sum(one_unit(x["hit"],x["price"]) for x in priced)
    return dict(n=len(decided),w=w,l=len(decided)-w,accuracy=w/len(decided) if decided else None,priced=len(priced),priced_w=sum(x["hit"] for x in priced),priced_l=sum(1-x["hit"] for x in priced),units=units if priced else None,roi=units/len(priced) if priced else None,unresolved=len(rows)-len(decided),brier=sum((x["prob_yes"]-x["actual_yes"])**2 for x in decided)/len(decided) if decided else None)
def main():
    p=argparse.ArgumentParser();p.add_argument("--lock",type=Path,required=True);p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    raw=a.lock/"stage_a_model_raw_three_view.json";final=a.lock/"stage_a_final_selection.json"
    assert sha(raw)=="d789de2454773d360752b04907f2992756d016928a311032284c84a40fc01013"
    assert sha(final)=="d7dd314a56c43fda3654a0f79bfd4d9d33c0afda30bbe2653501684b9cf2e583"
    lock,freeze=read(raw),read(final)
    q=read(ROOT/"data/quotes/ufc335_2026-12-12_fanduel_user_screenshots.json")
    actual=read(ROOT/"reports/model_health/2026-12-14_UFC335_POSTEVENT_SECONDARY_CHECKPOINT.json")
    assert lock["odds_used"] is False and freeze["stage_a_frozen"] and freeze["odds_used"] is False
    assert q["sportsbook"]=="FanDuel" and not q["prices_verified_before_fight"] and q["stage_a_sha256"]==sha(final)
    assert lock["event_date"]==freeze["event_date"]==q["event_date"]==actual["event_date"]=="2026-12-12"
    assert len(lock["fights"])==len(freeze["fights"])==len(q["rows"])==len(actual["fights"])==13
    data=defaultdict(list)
    for i,(f,ff,price,truth) in enumerate(zip(lock["fights"],freeze["fights"],q["rows"],actual["fights"],strict=True),1):
        assert f["fight_no"]==ff["fight_no"]==truth["n"]==i
        assert list(map(norm,[f["a"],f["b"]]))==list(map(norm,price[:2]))==list(map(norm,[truth["a"],truth["b"]]))
        rounds=ff["scheduled_rounds"];seconds=rounds*300
        assert rounds in (3,5) and f["scheduled_seconds"]==seconds
        if truth["winner_side"] is None:assert i==6;continue
        elapsed=truth["elapsed_seconds"];method=truth["method"]
        assert 0<elapsed<=seconds and method in ("KO","SUB","DEC")
        assert method!="DEC" or elapsed==seconds
        markets=[("GTD","GTD_YES","GTD_NO",method=="DEC",price[5])]
        for threshold in (1.5,2.5):
            px=price[6];odds=px[1:] if px is not None and px[0]==threshold else None
            y=None if elapsed==threshold*300 else elapsed>threshold*300
            markets.append(("totals",f"OVER_{threshold}",f"UNDER_{threshold}",y,odds))
        for rnd in range(2,rounds+1):
            markets.append(("round_start",f"ROUND_{rnd}_STARTS_YES",f"ROUND_{rnd}_STARTS_NO",elapsed>(rnd-1)*300,price[8][2*(rnd-2):2*(rnd-2)+2]))
        h=f["historical_shadow"];u=f["oof_unified_shadow"]
        views={"reference_direct":f["timing_v033_direct"],"historical_direct":h["timing_direct"],"unified_direct":u["timing_direct"],"reference_simulated":f["timing_v033_sim_10000"],"unified_simulated":u["timing_sim_10000"]}
        for k,v in views.items():
            for family,yes,no,y,odds in markets:
                py,pn=float(v[yes]),float(v[no])
                assert math.isfinite(py) and math.isfinite(pn) and 0<=py<=1 and 0<=pn<=1 and abs(py+pn-1)<1e-5
                chosen=py>=pn
                hit=None if y is None else int(chosen==y)
                px=None if odds is None else odds[0 if chosen else 1]
                assert px is None or type(px) is int and abs(px)>=100
                data[k].append(dict(n=i,family=family,market=yes if chosen else no,prob_yes=py,actual_yes=None if y is None else int(y),hit=hit,price=px))
    assert all(len(r)==64 for r in data.values()),{k:len(v) for k,v in data.items()}
    models={k:{**{family:summary([x for x in r if x["family"]==family]) for family in ("GTD","totals","round_start")},"all":summary(r)} for k,r in data.items()}
    report=dict(schema="WSHLX_UFC335_FIXED_TIMING_DIAGNOSTIC_V1",event_date="2026-12-12",rules="Maximum probability side of each fixed binary pair (YES/OVER tie), 1.5 and 2.5 totals, all scheduled round starts; exact halfway tie unresolved; exclude NC; use exact available quote only.",models=models,rows=data,excluded_nc=[6],official_approved_wagers=0,actual_wagers=False,quote_time_verified=False,prospective_credit=0,limits="Direct vs simulated are separate. Do not append to prior timing ledger until selection convention is verified. Correlated markets; hypothetical one-unit returns, not independent observations.")
    with a.output.open("x") as out:json.dump(report,out,indent=2,allow_nan=False)
    print("UFC335_TIMING_DIAGNOSTIC",json.dumps(models,allow_nan=False))
if __name__=="__main__":main()
