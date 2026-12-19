"""Grade already frozen December 5 coherence arms, no refitting or selection.

Strict original 13 bouts; conditional replacement reported separately.
Read full precision forecast distributions and retain actual winner separately.
"""
import argparse,hashlib,json,math
from pathlib import Path
from wshlx_ufc.joint_coherence_shadow import project,JOINT_KEYS,six_way_scores
from wshlx_ufc.stage_a_markets import joint

def require(ok,msg):
    if not ok:raise ValueError(msg)
def load(path,expected=None):
    b=path.read_bytes()
    if expected:require(hashlib.sha256(b).hexdigest()==expected,"Frozen SHA mismatch")
    return json.loads(b)
def evaluate(q,pa,actual):
    q=joint(q)
    side="A" if pa>=.5 else "B"
    chosen=max(("KO","SUB","DEC"),key=lambda m:q[side+"_"+m])
    target=actual["winner_side"]+"_"+actual["method"]
    result=six_way_scores(q,fighter_side=actual["winner_side"],method=actual["method"])
    return dict(**result,winner_hit=side==actual["winner_side"],exact_hit=side+"_"+chosen==target,
        method_only_hit=chosen==actual["method"],joint_argmax_hit=max(q,key=q.get)==target,
        selected_side=side,selected_method=chosen,finish_p=sum(q[k] for k in JOINT_KEYS if not k.endswith("_DEC")))
def projections(q,pa,finish):
    return {"raw":q,"winner_aligned":project(q,winner_p_a=pa),
        "winner_and_timing_aligned":project(q,winner_p_a=pa,finish_p=finish)}
def summary(rows):
    n=len(rows)
    return dict(n=n,winner_hits=sum(x["winner_hit"] for x in rows),exact_hits=sum(x["exact_hit"] for x in rows),
        method_only_hits=sum(x["method_only_hit"] for x in rows),joint_argmax_hits=sum(x["joint_argmax_hit"] for x in rows),
        logloss=sum(x["logloss"] for x in rows)/n,brier=sum(x["brier"] for x in rows)/n,
        mean_finish_p=sum(x["finish_p"] for x in rows)/n,method_counts={m:sum(x["selected_method"]==m for x in rows) for m in ("KO","SUB","DEC")})
def main():
    p=argparse.ArgumentParser()
    for k in ("official","research","replacement","results","output"):p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args()
    original=load(a.official,"d45959a4efb8585fcc76a478885ec1a8ef7825524772c5b3ced3bc9b72b1131a")
    research=load(a.research,"fe22946bc9363d7b75f21d66791aed66b794d1076436c39abc2ad9d1f12b9b54")
    repl=load(a.replacement,"96e457cf23f80bbc454499c0fa7027386a849461d98cf8817d7b39ee96c8dab7")
    actual=load(a.results)
    require(all(x["odds_used"] is False for x in (original,research,repl)),"Odds leakage")
    require(original["event_date"]==research["event_date"]==repl["event_date"]==actual["event_date"]=="2026-12-05","Event drift")
    rows={}
    for i,f in enumerate(actual["fights"]):
        require(f["fight_no"]==i+1,"Result order")
        o=original["fights"][i] if i<13 else repl["legacy_raw"]
        r=research["fights"][i] if i<13 else repl["research"]
        require((o["a"],o["b"])==(f["a"],f["b"]),"Result identity")
        require([x["regional_id"] for x in o["identities"]]==[x["regional_id"] for x in r["identities"]],"Research orientation")
        h,u=o["historical_shadow"],o["oof_unified_shadow"]
        for name,q,pa,finish in (
            ("Reference",o["joint_calibrated"],o["winner_reference_p_a"],o["timing_v033_direct"]["GTD_NO"]),
            ("Historical",h["joint_method"],h["winner_p_a"],h["timing_direct"]["GTD_NO"]),
            ("Unified",u["joint_method"],u["winner_p_a"],u["timing_direct"]["GTD_NO"])):
            for arm,j in projections(q,pa,finish).items():
                rows.setdefault(name+" / "+arm,[]).append(evaluate(j,pa,f))
        for name,v in r["models"].items():
            require(set(v["coherence"])=={"raw","winner_aligned","winner_and_timing_aligned"},"Research variants drift")
            for arm,j in v["coherence"].items():
                rows.setdefault("Refreshed "+name+" / "+arm,[]).append(evaluate(j,v["winner_p_a"],f))
    strict={k:summary(v[:13]) for k,v in rows.items()}
    all14={k:summary(v) for k,v in rows.items()}
    require(len(rows)==18 and all(len(v)==14 for v in rows.values()),"Coverage")
    report=dict(schema="WSHLX_RIYADH_COHERENCE_GRADE_V1",event_date=actual["event_date"],
        strict_13=strict,all_14_diagnostic=all14,rows=rows,
        original_projection_status="Post-event diagnostic only; fixed existing algorithm, not retroactively frozen",
        refreshed_projection_status="Pre-event frozen registered arms",
        no_model_promoted=True,odds_used=False,new_training=False)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open("x") as f:json.dump(report,f,indent=2,allow_nan=False)
    print("COHERENCE_GRADE",json.dumps({k:v for k,v in report.items() if k!="rows"},allow_nan=False))
if __name__=="__main__":main()
