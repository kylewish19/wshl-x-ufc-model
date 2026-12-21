"""Post-event settlement of existing Riyadh snapshot diagnostic.
No new approval, no actual wager, no unquoted exact rounds. Original 13 separate.
"""
import argparse,json,math
from pathlib import Path
from audit_riyadh_fanduel_snapshot import compute
from wshlx_ufc.market_compatibility import _wins

def require(ok,msg):
    if not ok:raise ValueError(msg)

def settle(x,f):
    if "spec" not in x:return "UNMODELED"
    spec=x["spec"];elapsed=f["elapsed_seconds"];horizon=f["scheduled_rounds"]*300
    method={"KO":"KO_TKO","KO_TKO":"KO_TKO","SUB":"SUB","DEC":"DEC"}.get(f["method"])
    if method is None or (method=="DEC" and elapsed!=horizon):return "UNRESOLVED"
    if spec["kind"]=="total_rounds" and elapsed==round(spec["threshold"]*300):return "UNRESOLVED"
    if spec["kind"]=="round_to_start" and elapsed==(spec["round"]-1)*300:return "UNRESOLVED"
    return "W" if _wins(spec,f["winner_side"].lower(),method,elapsed,horizon) else "L"

def summarize(rows):
    w=sum(x["result"]=="W" for x in rows);l=sum(x["result"]=="L" for x in rows)
    pnl=sum((x["price"]/100 if x["price"]>0 else 100/abs(x["price"])) if x["result"]=="W" else -1 if x["result"]=="L" else 0 for x in rows)
    return dict(n=len(rows),w=w,l=l,unresolved=len(rows)-w-l,units=pnl,roi=pnl/(w+l) if w+l else None)

def main():
    p=argparse.ArgumentParser()
    for n in ("official","replacement","quotes","results","output"):p.add_argument("--"+n,type=Path,required=True)
    a=p.parse_args()
    audit=compute(a.official,a.replacement,a.quotes)
    actual=json.loads(a.results.read_text())
    require(actual["event_date"]==audit["event_date"] and len(actual["fights"])==14,"Result drift")
    fs={f["fight_no"]:f for f in actual["fights"]}
    require(len(fs)==14,"Duplicate result")
    for m in audit["overview"]:
        f=fs[m["n"]]
        require((m["a"],m["b"])==(f["a"],f["b"]),"Identity mismatch")
    rows=[dict(x,result=settle(x,fs[x["n"]])) for x in audit["rows"]]
    require(all(not x["approved"] for x in rows),"Unexpected approval")
    def scope(rs):
        modeled=[x for x in rs if "spec" in x]
        # All outcomes are correlated and not picks. Descriptive price opportunity counts.
        return dict(quotes=len(rs),modeled=len(modeled),families={
            k:dict(all_quotes=summarize([x for x in modeled if x["spec"]["kind"]==k]),
              raw_positive_two_view=summarize([x for x in modeled if x["spec"]["kind"]==k and x["raw_min_ev"]>0]))
            for k in sorted({x["spec"]["kind"] for x in modeled})})
    lookup={(x["n"],x["market"]):x for x in rows}
    tiers={k:summarize([lookup[(x["n"],x["market"])] for x in v]) for k,v in audit["raw_ranked_research_only"].items()}
    out=dict(schema="WSHLX_RIYADH_ALL_QUOTE_SETTLEMENT_RESEARCH_V1",strict13=scope([x for x in rows if x["n"]<14]),
        conditional14=scope(rows),raw_ranked_snapshot_tiers=tiers,official_approved=0,actual_wagers=False,
        quote_time_verified=False,exact_round_price_available=False,rows=rows,
        limitations="All-quote and positive-raw-edge settlement are retrospective diagnostics, not a selection strategy or independent wagers. Screenshot capture time unverified. Conditional replacement excluded from strict13. Unmodeled draw and ambiguous boundary rows not assigned P/L.")
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open("x") as f:json.dump(out,f,indent=2,allow_nan=False)
    print("RIYADH_ALL_QUOTE_SETTLEMENT",json.dumps({k:v for k,v in out.items() if k!="rows"},allow_nan=False))
if __name__=="__main__":main()
