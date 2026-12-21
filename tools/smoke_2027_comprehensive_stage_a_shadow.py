"""End-to-end hypothetical Stage A contract and immutable replay checks."""
import argparse,copy,json
from pathlib import Path
import numpy as np
from benchmark_offseason_nested_architecture import sha,csv,JOINT
from run_2027_comprehensive_stage_a_shadow import load_context,write_freeze,validate,generate
from wshlx_ufc.historical_data import normalize_fighters,bout,txt
def reject(fn):
    try:fn()
    except (ValueError,AssertionError,FileExistsError):return True
    raise AssertionError("Invalid request accepted")
def main():
    ap=argparse.ArgumentParser()
    for k in ("dataset","matrix","refit","output"):ap.add_argument("--"+k,type=Path,required=True)
    a=ap.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    ctx=load_context(a.dataset,a.matrix,a.refit);t=ctx["t"]
    known=set(normalize_fighters(t["fighters"]).fighter)
    f=csv(a.matrix/"features.csv").merge(csv(a.matrix/"labels.csv"),on=["fight_id","fighter","date"],validate="one_to_one")
    used=set();fights=[]
    for R in (3,5):
        for r in f[f.scheduled_rounds==R].iloc[::-1].itertuples(index=False):
            pair={r.fighter,r.opponent}
            if pair&used or not pair<=known or any(n.casefold()=="bruno silva" for n in pair):continue
            fights.append(dict(a=r.fighter,b=r.opponent,rounds=R,weight_class="Lightweight Bout"));used|=pair;break
    hist={n for v in t["results"].BOUT for n in (bout(v) or ())}
    debut=sorted(n for n in known-hist-used if n and n==txt(n) and "::" not in n and " vs. " not in n and n.casefold()!="bruno silva")
    if len(debut)>=2:fights.append(dict(a=debut[0],b=debut[1],rounds=3,weight_class="Lightweight Bout"))
    assert len(fights)>=2
    card=dict(schema="WSHLX_SHADOW_CARD_V1",hypothetical=True,event="SYNTHETIC TEST ONLY",event_date="2027-01-01",as_of_utc="2026-12-31T12:00:00Z",first_fight_utc="2027-01-01T12:00:00Z",fights=fights)
    base,man=write_freeze(card,ctx,a.output/"lock")
    again,man2=write_freeze(card,ctx,a.output/"repeat")
    assert base==again and man==man2
    for k in ("card.json","forecasts.json","manifest.json"):assert sha(a.output/"lock"/k)==sha(a.output/"repeat"/k)
    assert reject(lambda:write_freeze(card,ctx,a.output/"lock"))
    rev=copy.deepcopy(card)
    for row in rev["fights"]:row["a"],row["b"]=row["b"],row["a"]
    reversed_forecast=generate(rev,ctx)
    for x,y in zip(base["fights"],reversed_forecast["fights"],strict=True):
        assert x["a"]==y["b"] and x["b"]==y["a"]
        assert x["exact_rank"]==y["exact_rank"]
        for left,right in [(x["ensemble"],y["ensemble"])]+[(x["components"][k],y["components"][k]) for k in x["components"]]:
            assert left["selection"]["winner"]==right["selection"]["winner"] and left["selection"]["method"]==right["selection"]["method"]
            p=np.array([left["joint"][k] for k in JOINT]);q=np.array([right["joint"][k] for k in JOINT])
            np.testing.assert_allclose(q,p[[3,4,5,0,1,2]],atol=1e-12)
        for k in ("timing_raw","timing_method_anchor"):
            np.testing.assert_allclose(list(x[k]["states"].values()),list(y[k]["states"].values()),atol=1e-12)
    failures={}
    for name,mutate in (
        ("odds",lambda c:c["fights"][0].update(odds=-110)),
        ("top_level_odds",lambda c:c.update(odds={})),
        ("format",lambda c:c["fights"][0].update(rounds=4)),
        ("division",lambda c:c["fights"][0].update(weight_class="Unknown")),
        ("duplicate",lambda c:c["fights"][1].update(a=c["fights"][0]["a"])),
        ("after_start",lambda c:c.update(as_of_utc=c["first_fight_utc"])),
        ("cutoff",lambda c:c.update(event_date=ctx["ref"]["history_through"])),
        ("live_card",lambda c:c.update(hypothetical=False))):
        bad=copy.deepcopy(card);mutate(bad);failures[name]=reject(lambda:validate(bad,ctx["ref"]["history_through"]))
    bad=copy.deepcopy(card);bad["fights"][0]["a"]="__UNKNOWN_PROFILE__"
    failures["unknown_profile"]=reject(lambda:generate(bad,ctx))
    assert all(failures.values())
    assert len(base["fights"])==len(fights) and all(len(r["components"])==10 for r in base["fights"])
    assert sorted(r["exact_rank"] for r in base["fights"])==list(range(1,len(fights)+1))
    for r in base["fights"]:
        assert r["regional_status"].startswith("UNAVAILABLE")
        assert not any(k in r for k in ("actual_joint_class","actual_state","odds","win","fight_method"))
        q=r["ensemble"]["joint"];g=r["timing_method_anchor"]["markets"]["GTD"]["yes"]
        assert np.isclose(sum(q.values()),1) and g<=q["A_DEC"]+q["B_DEC"]+1e-12
    report=dict(schema="WSHLX_STAGE_A_SHADOW_SMOKE_V1",hypothetical_fights=len(fights),components_per_fight=10,repeat_hashes_identical=True,overwrite_rejected=True,reversal_passed=True,rejected_inputs=failures,freeze_sha256=sha(a.output/"lock"/"manifest.json"),forecast_sha256=man["files"]["forecasts.json"],regional_future_verified=False,real_card_predictions=0,stage_a_ready=False,stage_b_ready=False,prospective_credit=0,production_migrated=False,limits="Hypothetical only, frozen history, no live input provenance or new profiles, no price gate. Output is not a real card lock.")
    (a.output/"manifest.json").write_text(json.dumps(report,indent=2)+"\n")
    print("STAGE_A_SHADOW_SMOKE",json.dumps(report))
if __name__=="__main__":main()
