"""Research-only December 5 DC settlement at archived screenshot prices.
Reuse the November 30 selector, full precision frozen probabilities, and exact
market identities. Not a verified pre-event price lock or official wager grade.
"""
import argparse,hashlib,json,math
from pathlib import Path
from wshlx_ufc.double_chance_tracking import choose,score,one_unit,by_type
from wshlx_ufc.stage_a_markets import joint
from wshlx_ufc.combined_research_grade import distributions

def require(ok,msg):
    if not ok:raise ValueError(msg)
def read(p,expected=None):
    b=p.read_bytes()
    if expected:require(hashlib.sha256(b).hexdigest()==expected,"Frozen hash drift")
    return json.loads(b)
PAIRS=("KO_OR_SUB","KO_OR_DEC","SUB_OR_DEC")
def evaluate(original,research,replacement,actual,quotes):
    require(all(x["odds_used"] is False for x in (original,research,replacement)),"Odds leakage")
    require(original["event_date"]==research["event_date"]==replacement["event_date"]==actual["event_date"]==quotes["event_date"]=="2026-12-05","Event drift")
    require(quotes["sportsbook"]=="FanDuel" and quotes["prices_verified_before_fight"] is False,"Unexpected source status")
    require(len(original["fights"])==len(research["fights"])==len(actual["fights"])==len(quotes["rows"])==14,"Card count")
    rows={}
    for i,f in enumerate(actual["fights"]):
        o=original["fights"][i] if i<13 else replacement["legacy_raw"]
        r=research["fights"][i] if i<13 else replacement["research"]
        a,b,_,_,dc,*_=quotes["rows"][i]
        require(f["fight_no"]==i+1 and (a,b)==(f["a"],f["b"])==(o["a"],o["b"]),"Quote or outcome identity")
        require([z["regional_id"] for z in o["identities"]]==[z["regional_id"] for z in r["identities"]],"Research identity")
        require(len(dc)==6,"Missing DC quote")
        h,u=o["historical_shadow"],o["oof_unified_shadow"]
        views=[("original_reference",o["winner_reference_p_a"],joint(o["joint_calibrated"])),("original_historical",h["winner_p_a"],joint(h["joint_method"])),("original_unified",u["winner_p_a"],joint(u["joint_method"]))]
        views+=list(distributions(r))
        require(len(views)==16 and len({v[0] for v in views})==16,"Missing research arms")
        for name,p,j in views:
            selected=choose(p,j)
            s=score(selected,f["winner_side"],f["method"])
            side="AB".index(s["selected_side"]);k=PAIRS.index(s["pair"])
            price=dc[side*3+k]
            row=dict(**s,fight_no=i+1,fighter=[a,b][side],actual_side=f["winner_side"],actual_method=f["method"],american_odds=price,price_status="SETTLED_HYPOTHETICAL",hypothetical_pnl_units=one_unit(s["hit"],price),conditional_replacement=i==13,price_time_verified=False)
            rows.setdefault(name,[]).append(row)
    require(len(rows)==16 and all(len(v)==14 for v in rows.values()),"Arm coverage drift")
    def summarize(v):
        d=by_type(v)
        d["selected_binary_brier"]=sum((x["probability"]-x["hit"])**2 for x in v)/len(v)
        d["selected_binary_logloss"]=-sum(math.log(max(1e-12,x["probability"] if x["hit"] else 1-x["probability"])) for x in v)/len(v)
        return d
    return dict(schema="WSHLX_RIYADH_DC_FULL_PANEL_DIAGNOSTIC_V1",event_date="2026-12-05",source="Frozen pre-event model archives; user screenshot prices with unverified capture timestamps",strict_13={k:summarize(v[:13]) for k,v in rows.items()},all14_conditional_diagnostic={k:summarize(v) for k,v in rows.items()},rows=rows,actual_wagers=False,official_approved_wagers=0,eligible_for_prospective_price_ledger=False,model_promoted=False,selection_rule="November 30 registered own-winner top-two-method rule; full precision, lexical tie break")
def main():
    p=argparse.ArgumentParser()
    for k in ("official","research","replacement","results","quotes","output"):p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args()
    r=evaluate(read(a.official,"d45959a4efb8585fcc76a478885ec1a8ef7825524772c5b3ced3bc9b72b1131a"),read(a.research,"fe22946bc9363d7b75f21d66791aed66b794d1076436c39abc2ad9d1f12b9b54"),read(a.replacement,"96e457cf23f80bbc454499c0fa7027386a849461d98cf8817d7b39ee96c8dab7"),read(a.results),read(a.quotes))
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open("x") as f:json.dump(r,f,indent=2,allow_nan=False)
    print("DC_FULL_PANEL",json.dumps({k:{m:{**v["overall"],"brier":v["selected_binary_brier"],"logloss":v["selected_binary_logloss"]} for m,v in r[k].items()} for k in ("strict_13","all14_conditional_diagnostic")},allow_nan=False))
if __name__=="__main__":main()
