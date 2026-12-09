"""Synthetic grading regression: no real forecasts."""
import copy,hashlib,json
import numpy as np
import pytest
from wshlx_ufc.strike_style_grade import grade,ARMS
from wshlx_ufc.strike_style_cumulative import summarize
from wshlx_ufc.joint_coherence_shadow import JOINT_KEYS

def fixture():
    rr=np.array([[.1,.05,.04,.01],[.08,.03,.03,.01],[.06,.02,.05,.02]])
    t=np.array([.3,.2])
    sv=(1-np.cumsum(np.repeat(rr.sum(1)/2,2))).tolist()
    q=np.r_[rr[:,0].sum(),rr[:,1].sum(),t[0],rr[:,2].sum(),rr[:,3].sum(),t[1]]
    v=dict(p_a=float(q[:3].sum()),six_joint=dict(zip(JOINT_KEYS,q.tolist())),round_causes_AKO_ASUB_BKO_BSUB=rr.tolist(),decision_A_B=t.tolist(),survival_150s=sv,gtd=.5)
    d=dict(schema="WSHLX_STRIKE_STYLE_PROSPECTIVE_V1",run_kind="SYNTHETIC_CONTRACT_TEST",research_only=True,odds_used=False,bet_authorized=False,production_migrated=False,registration_sha256="1"*64,refit_evidence_sha256="2"*64,lineup_sha256="3"*64,runner_commit="4"*40,history_through="2026-12-05",model_hashes={k:"5"*64 for k in ("linear_joint.joblib","strike_style_joint.joblib","timing_priors.json","training_matrix.npz")},dataset_hashes={"stats":"6"*64},event="Synthetic",event_date="2026-12-12",first_fight_utc="2026-12-12T15:00:00Z",generated_at_utc="2026-12-12T10:00:00Z",fights=[dict(fight_no=1,identities=[dict(regional_id=1),dict(regional_id=2)],scheduled_rounds=3,models={n:copy.deepcopy(v) for n in ARMS})])
    a=dict(event=d["event"],event_date=d["event_date"],results_verified_by_caller=True,verified_at_utc="2026-12-13T00:00:00Z",fights=[dict(fight_no=1,regional_ids=[2,1],status="DECISIVE",winner_id=1,method="KO_TKO",elapsed_seconds=200,timing_eligible=True)])
    return d,a
def evaluate(d,a,synthetic=True):
    b=json.dumps(d).encode();e=dict(sha256=hashlib.sha256(b).hexdigest(),externally_verified_by_caller=True,evidence_url="https://example.invalid/fixture",published_at_utc="2026-12-12T11:00:00Z")
    return grade(b,a,e,synthetic=synthetic)
def test_matched():
    d,a=fixture();g=evaluate(d,a)
    assert g["unique_decisive_bouts"]==1 and set(g["models"])==set(ARMS)
    assert g["timing"]["linear_joint"]["n"]==1
    s=summarize([g],synthetic=True)
    assert s["unique_decisive_bouts"]==1
    assert s["paired_vs_linear_joint"]["strike_style_joint"]["six_log_loss_delta"]==0
    assert s["timing"]["strike_style_joint"]["n"]==1
    with pytest.raises(ValueError,match="run kind"):evaluate(d,a,False)
    with pytest.raises(ValueError,match="run kind"):summarize([g])
    with pytest.raises(ValueError,match="Duplicate"):summarize([g,g],synthetic=True)
    h=copy.deepcopy(g);h["model_hashes"]["linear_joint.joblib"]="7"*64
    with pytest.raises(ValueError,match="registrations"):summarize([g,h],synthetic=True)
def test_incoherent_and_nondecisive():
    d,a=fixture();d["fights"][0]["models"]["linear_joint"]["gtd"]=.6
    with pytest.raises(ValueError,match="coherence"):evaluate(d,a)
    d,a=fixture();a["fights"][0]["status"]="NC"
    g=evaluate(d,a)
    assert g["unique_decisive_bouts"]==0 and not g["models"]
    assert summarize([g],synthetic=True)["unique_decisive_bouts"]==0
def test_late_and_identity():
    d,a=fixture();d["first_fight_utc"]="2026-12-12T11:00:00Z"
    with pytest.raises(ValueError,match="publication"):evaluate(d,a)
    d,a=fixture();a["fights"][0]["regional_ids"]=[2,3]
    with pytest.raises(ValueError,match="Identity"):evaluate(d,a)
