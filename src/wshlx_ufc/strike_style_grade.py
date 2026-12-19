"""Matched prospective Strike Style scoring; independent external proof required."""
import hashlib,json,re
from datetime import timedelta
from collections import defaultdict
import numpy as np
from .recovered_core_grade import require,stamp,prob,NONDECISIVE
from .finish_v1_research import score_six,aggregate
from .joint_coherence_shadow import JOINT_KEYS
from . import double_chance_tracking as dc
from .competing_risk_timing import score
ARMS=("linear_joint","strike_style_joint")
def distribution(v,s):
    j=v["six_joint"];require(set(j)==set(JOINT_KEYS),"Six states")
    q=np.array([prob(j[k]) for k in JOINT_KEYS]);p=prob(v["p_a"])
    rr=np.asarray(v["round_causes_AKO_ASUB_BKO_BSUB"],float);t=np.asarray(v["decision_A_B"],float);sv=np.asarray(v["survival_150s"],float)
    require(rr.shape==(s//300,4) and t.shape==(2,) and sv.shape==(s//150,),"Timing shape")
    require(all(np.isfinite(x).all() and (x>=-1e-10).all() and (x<=1+1e-10).all() for x in (rr,t,sv)),"Timing probability")
    require(np.isclose(q.sum(),1) and np.isclose(q[:3].sum(),p) and np.isclose(rr.sum()+t.sum(),1),"Joint mass")
    require(np.allclose(q,np.r_[rr[:,0].sum(),rr[:,1].sum(),t[0],rr[:,2].sum(),rr[:,3].sum(),t[1]]) and np.allclose(sv[1::2],1-np.cumsum(rr.sum(1))) and (np.diff(sv)<=1e-10).all() and np.isclose(prob(v["gtd"]),t.sum()),"Timing coherence")
    return q,p,rr,t,sv
def grade(blob,actual,evidence,*,synthetic=False):
    d=json.loads(blob);kind="SYNTHETIC_CONTRACT_TEST" if synthetic else "PROSPECTIVE_RESEARCH"
    require(d["schema"]=="WSHLX_STRIKE_STYLE_PROSPECTIVE_V1" and d["run_kind"]==kind,"Wrong schema or run kind")
    require(d["research_only"] is True and d["odds_used"] is False and d["bet_authorized"] is False and d["production_migrated"] is False,"Research only")
    for k in ("registration_sha256","refit_evidence_sha256","lineup_sha256"):require(re.fullmatch(r"[0-9a-f]{64}",d[k]),"Lineage digest")
    require(re.fullmatch(r"[0-9a-f]{40}",d["runner_commit"]) and d["history_through"]<d["event_date"],"History lineage")
    require(set(d["model_hashes"])=={"linear_joint.joblib","strike_style_joint.joblib","timing_priors.json","training_matrix.npz"} and all(re.fullmatch(r"[0-9a-f]{64}",v) for v in d["model_hashes"].values()),"Model hashes")
    digest=hashlib.sha256(blob).hexdigest()
    require(evidence["sha256"]==digest and evidence["externally_verified_by_caller"] is True and evidence["evidence_url"].startswith("https://"),"External proof")
    first,created,published=map(stamp,(d["first_fight_utc"],d["generated_at_utc"],evidence["published_at_utc"]))
    require(created<=published<first and first-created<=timedelta(hours=72),"Pre-event publication")
    require(actual["event"]==d["event"] and actual["event_date"]==d["event_date"] and actual["results_verified_by_caller"] is True and stamp(actual["verified_at_utc"])>=first,"Verified results")
    rows=d["fights"];truth={r["fight_no"]:r for r in actual["fights"]}
    require(1<=len(rows)<=20 and len(rows)==len(truth)==len(actual["fights"]) and set(truth)=={r["fight_no"] for r in rows},"Result coverage")
    groups=defaultdict(list);excluded=[];keys=set();seen=set()
    for r in rows:
        ids=[z["regional_id"] for z in r["identities"]];key=tuple(sorted(ids));a=truth[r["fight_no"]]
        require(len(ids)==2 and len(set(ids))==2 and key not in seen and set(ids)==set(a["regional_ids"]) and len(a["regional_ids"])==2,"Identity mismatch")
        seen.add(key)
        require(type(r["scheduled_rounds"]) is int and r["scheduled_rounds"] in (3,5) and set(r["models"])==set(ARMS),"Schedule or arm mismatch")
        s=r["scheduled_rounds"]*300
        views={n:distribution(v,s) for n,v in r["models"].items()}
        if a["status"] in NONDECISIVE:
            excluded.append(dict(fight_no=r["fight_no"],status=a["status"]));continue
        require(a["status"]=="DECISIVE" and a["winner_id"] in ids and a["method"] in ("KO_TKO","SUB","DEC"),"Result label")
        side=ids.index(a["winner_id"]);keys.add(key)
        for n,(q,p,rr,t,sv) in views.items():
            row=score_six(q,side,a["method"],p_a=p)
            row["regional_ids"]=list(key);row["fight_no"]=r["fight_no"]
            sel=dc.choose(p,r["models"][n]["six_joint"]);row["double_chance"]=dc.score(sel,"AB"[side],a["method"])
            row["timing"]=None
            if a.get("timing_eligible") is True:
                elapsed=a["elapsed_seconds"];require(type(elapsed) is int and 0<elapsed<=s and (a["method"]!="DEC" or elapsed==s),"Timing truth")
                row["timing"]=score(dict(a_win=1-side,method=a["method"],elapsed=elapsed),sv,rr,t)
            groups[n].append(row)
    require(all(len(groups[n])==len(keys) for n in ARMS),"Paired coverage")
    metrics={n:aggregate(g) for n,g in groups.items() if g}
    timing={}
    for n,g in groups.items():
        t=[x["timing"] for x in g if x["timing"] is not None]
        if t:timing[n]={"n":len(t),**{k:float(np.mean([x[k] for x in t])) for k in ("joint_logloss","joint_hit","round_logloss","round_hit")}}
    return dict(schema="WSHLX_STRIKE_STYLE_EVENT_GRADE_V1",run_kind=kind,event=d["event"],event_date=d["event_date"],runner_commit=d["runner_commit"],registration_sha256=d["registration_sha256"],refit_evidence_sha256=d["refit_evidence_sha256"],model_hashes=d["model_hashes"],dataset_hashes=d["dataset_hashes"],lock_sha256=digest,publication_evidence=evidence,unique_decisive_bouts=len(keys),decisive_bout_keys=[list(k) for k in sorted(keys)],per_bout_scores=dict(groups),models=metrics,double_chance_accuracy={n:dc.by_type([x["double_chance"] for x in g]) for n,g in groups.items() if g},timing=timing,non_gradeable=excluded,prospective_promotion_authorized=False,research_only=True,external_evidence_authenticity_checked_by_caller_not_code=True)
