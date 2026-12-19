"""Synthetic regression tests for the locked v0.5 screen; no real validation data."""
import copy
import json
from pathlib import Path
import pytest

@pytest.fixture
def runners(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"tools"))
    import validate_hybrid_ai_lora_v04 as old
    import validate_hybrid_ai_lora_v05 as new
    return old,new

def test_disjoint_registered_sample(runners,monkeypatch,tmp_path):
    old,new=runners
    corpus=tmp_path/"validation.jsonl"
    rows=[dict(fight_id=f"synthetic-{i}",orientation=j,prompt=f"fixture {i} {j}",completion=str(i%3+1)) for i in range(512) for j in (1,0)]
    corpus.write_text("\n".join(json.dumps(x) for x in rows)+"\n")
    digest=new.sha(corpus)
    for r in (old,new):monkeypatch.setattr(r,"VAL_HASH",digest)
    new.write(tmp_path/"manifest.json",dict(cutoff_exclusive="2026-01-01",partitions=dict(train=dict(sha256=new.TRAIN_HASH),validation=dict(sha256=digest))))
    a,_=old.sample(tmp_path)
    b,y=new.sample(tmp_path)
    assert len(a)==len(b)==len(y)==64
    assert not ({r["id"] for r in a}&{r["id"] for r in b})
    assert [r["id"] for r in b]==[r["id"] for r in y]
    assert all(set(r)=={"id","prompts"} for r in b)
    assert all(set(r)=={"id","method"} for r in y)
    (tmp_path/"train.jsonl").write_text("should not be present")
    with pytest.raises(ValueError,match="Training data"):new.sample(tmp_path)

def synthetic_screen(r,tmp_path,monkeypatch,perfect):
    monkeypatch.setattr(r,"N",8)
    truth=["KO","SUB","DEC","DEC","KO","SUB","DEC","DEC"]
    x=[dict(id=str(i),prompts=[str(i),str(i)]) for i in range(8)]
    y=[dict(id=str(i),method=k) for i,k in enumerate(truth)]
    inputs=tmp_path/"inputs"
    r.write(inputs/"inputs.json",x)
    r.write(inputs/"labels.json",y)
    h=r.sha(inputs/"inputs.json")
    r.write(inputs/"manifest.json",dict(**r.provenance(),schema="WSHLX_LORA_V05_SCREEN_INPUT_V1",n=8,inputs_sha256=h,labels_sha256=r.sha(inputs/"labels.json")))
    def score(prompt,arm):
        chosen=truth[int(prompt)] if arm=="v05" and perfect else "KO"
        if arm=="v04":chosen="DEC"
        return {k:.8 if k==chosen else .1 for k in r.METHODS},.8
    parts=[dict(**r.provenance(),schema="WSHLX_LORA_V05_SCREEN_SHARD_V1",index=i,inputs_sha256=h,rows=r.infer_rows(x[i*4:(i+1)*4],score)) for i in range(2)]
    return inputs,x,y,h,parts

@pytest.mark.parametrize("perfect",[True,False])
def test_four_arm_screen_and_paired_decision(runners,monkeypatch,tmp_path,perfect):
    _,r=runners
    inputs,x,y,h,parts=synthetic_screen(r,tmp_path,monkeypatch,perfect)
    p=tmp_path/"predictions.json";g=tmp_path/"grade.json"
    r.write(p,r.combine(x,parts[::-1],h))
    r.grade(inputs,p,inputs/"labels.json",g)
    d=r.read(g);m=d["metrics"]
    assert set(m)=={"base","v04","v05","training_prior"}
    assert m["training_prior"]["correct"]==4
    assert m["training_prior"]["mean_label_mass"] is None
    assert d["research_screen_passed"] is perfect
    assert d["promotion_authorized"] is False
    assert d["validation_slice"]==[64,128]
    if perfect:
        assert all(d["screen_checks"].values())
        assert m["v05"]["correct"]==8
        assert m["v05"]["by_method"]["SUB"]["correct"]==2
        assert d["paired_vs_v04"]==dict(corrected=4,regressed=0,changed=4)
    else:
        assert not d["screen_checks"]["submission_gain_vs_v04"]

def test_reject_incomplete_or_tampered_shards(runners,monkeypatch,tmp_path):
    _,r=runners
    _,x,_,h,parts=synthetic_screen(r,tmp_path,monkeypatch,True)
    with pytest.raises(ValueError,match="Missing shards"):r.combine(x,parts[:1],h)
    bad=copy.deepcopy(parts);bad[1]["index"]=0
    with pytest.raises(ValueError,match="Duplicate"):r.combine(x,bad,h)
    bad=copy.deepcopy(parts);bad[0]["v05_adapter_sha256"]="wrong"
    with pytest.raises(ValueError,match="provenance"):r.combine(x,bad,h)
    bad=copy.deepcopy(parts);bad[0]["rows"][0]["v05"]["q"]["SUB"]=0
    with pytest.raises(ValueError,match="Score drift"):r.combine(x,bad,h)

def test_inference_refuses_labels(runners,monkeypatch,tmp_path):
    _,r=runners
    inputs,_,_,_,_=synthetic_screen(r,tmp_path,monkeypatch,True)
    with pytest.raises(ValueError,match="Labels present"):
        r.infer(inputs,tmp_path/"unused04",tmp_path/"unused05",0,tmp_path/"unused-output.json")
