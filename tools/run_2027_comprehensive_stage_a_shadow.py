"""Hypothetical-only Stage A shadow interface. No odds, no live freeze."""
import argparse,json,hashlib
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from benchmark_offseason_nested_architecture import ROOT,JOINT,sha,read
from refit_ufc335_research_heads import load
from refit_2027_comprehensive_shadow import verified,encode_tables,inputs,component
from future_comprehensive_features import assemble
from extend_offseason_striking_matrix_v3 import style,FILES
from benchmark_offseason_comprehensive_timing import STATES,predict_time,market_specs,state_round
from benchmark_offseason_winner_method_timing_coherence import coherent
from benchmark_offseason_chronological_ensemble import pool
from wshlx_ufc.division_history_shadow import division
METHODS=("KO_TKO","SUB","DEC")
SWAP=np.array([3,4,5,0,1,2])
def canonical(x):
    return (json.dumps(x,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False)+"\n").encode()
def hash_obj(x):return hashlib.sha256(canonical(x)).hexdigest()
def utc(x):
    if not isinstance(x,str):raise ValueError("UTC timestamp required")
    z=pd.Timestamp(x)
    if z.tzinfo is None or z.utcoffset().total_seconds()!=0:raise ValueError("UTC timestamp required")
    return z
def validate(card,cutoff):
    if not isinstance(card,dict) or set(card)!={"schema","hypothetical","event","event_date","as_of_utc","first_fight_utc","fights"}:raise ValueError("Unexpected card fields")
    if card["schema"]!="WSHLX_SHADOW_CARD_V1" or card["hypothetical"] is not True:raise ValueError("Hypothetical cards only")
    if not isinstance(card["event"],str) or not card["event"].strip():raise ValueError("Event label required")
    d=pd.Timestamp(card["event_date"])
    if d.tzinfo is not None or d!=d.normalize() or d.date().isoformat()!=card["event_date"] or d<=pd.Timestamp(cutoff):raise ValueError("Invalid date/cutoff")
    a,b=utc(card["as_of_utc"]),utc(card["first_fight_utc"])
    if a>=b or a.tz_localize(None).normalize()<=pd.Timestamp(cutoff) or b.date()!=d.date():raise ValueError("Invalid freeze chronology")
    if not isinstance(card["fights"],list) or not 1<=len(card["fights"])<=20:raise ValueError("Invalid card size")
    seen=set();matches=[]
    for f in card["fights"]:
        if not isinstance(f,dict) or set(f)!={"a","b","rounds","weight_class"}:raise ValueError("Unexpected fight fields")
        x,y,R,wc=f["a"],f["b"],f["rounds"],f["weight_class"]
        if not all(isinstance(n,str) and n.strip()==n and n for n in (x,y)) or x==y or x in seen or y in seen:raise ValueError("Duplicate/invalid fighter")
        if type(R) is not int or R not in (3,5) or not isinstance(wc,str) or division(wc) is None:raise ValueError("Unsupported format or division")
        seen.update((x,y));matches.append((x,y,R,wc))
    return matches
def selection(q,names):
    p=q[:3].sum();side=int(p<.5)
    m=q[side*3:side*3+3];k=int(m.argmax());excluded=int(m.argmin())
    # Double chance matches existing winner-first scorer: omit the least likely method.
    return dict(winner=names[side],winner_probability=float(q[side*3:side*3+3].sum()),method=METHODS[k],exact_probability=float(m[k]),double_chance_methods=[METHODS[j] for j in range(3) if j!=excluded],double_chance_probability=float(sum(m[j] for j in range(3) if j!=excluded)),method_only=METHODS[int((q[:3]+q[3:]).argmax())])
def timing_output(t,R):
    markets={}
    for _,name,yes,push,no in market_specs(R):
        py,pp,pn=[float(t[ix].sum()) for ix in (yes,push,no)]
        assert np.isclose(py+pp+pn,1)
        markets[name]={"yes":py,"no":pn,"push":pp}
    return dict(states=dict(zip(STATES,t.tolist())),markets=markets,ending_round_or_gtd=dict(zip([str(r) for r in range(1,R+1)]+["GTD"],state_round(t[None,:],R)[0].tolist())))
def load_context(dataset,matrix,refit):
    cfg=ROOT/"research/config/2027_comprehensive_stage_a_shadow_v1.json";reg=read(cfg)
    ref=verified(refit,reg["refit_receipt"]);m=verified(matrix,reg["matrix_receipt"])
    smoke=read(ROOT/reg["future_feature_receipt"])["report"]
    assert smoke["historical_replay"] and smoke["placeholder_outcome_invariance"]
    for k,v in ref["files"].items():assert sha(refit/k)==v,k
    for k,v in m["files"].items():assert sha(matrix/k)==v,k
    assert m["feature_matrix_sha256"]==ref["matrix_sha256"]
    t,_=load(dataset,ref["dataset_manifest_sha256"])
    raw=style.parse_rows(dataset/FILES["stats"])
    return dict(t=t,raw=raw,blocks=m["blocks"],ref=ref,table=read(refit/"rate_tables.json"),schema=read(refit/"feature_schema.json"),plan=read(refit/"fit_plan.json"),saved=joblib.load(refit/"heads.joblib"),config_hash=sha(cfg))
def generate(card,ctx):
    ref=ctx["ref"];matches=validate(card,ref["history_through"])
    with threadpool_limits(limits=1):
        q,b,ids,audit,_=assemble(ctx["t"],ctx["raw"],card["event_date"],matches,ctx["blocks"],ref["history_through"])
        rate=encode_tables(b,ctx["table"]);plan=ctx["plan"];saved=ctx["saved"];schema=ctx["schema"]
        names=plan["component_order"];ps=[];qs=[]
        for n in names:
            s=schema[n];x=inputs(q,rate,s["static_columns"],s["rate_indices"])
            p,j=component(saved["components"],n,x);ps.append(p);qs.append(j)
        p=np.stack(ps,1);j=np.stack(qs,1);m=j.reshape(-1,len(names),2,3);m=m/m.sum(3,keepdims=True)
        u,z=pool(j,p,m,ww=np.array(plan["winner_weights"]["weights"]),wm=np.array(plan["method_weights"]["weights"]))
        R=ids.scheduled_rounds.to_numpy()[::2];time=np.zeros((len(R),16))
        for n in (3,5):
            if not (R==n).any():continue
            mask=np.repeat(R==n,2);s=schema["timing"]
            x=inputs(q.loc[mask],rate[mask],s["static_columns"],s["rate_indices"])
            time[R==n]=predict_time(saved["timing"][str(n)],x,n)
        early=np.array([plan["early_decision"][str(int(r))]["rate"] for r in R])
        zz,tt=coherent(z,time,early,"method_anchor")
        np.testing.assert_array_equal(zz,z)
        np.testing.assert_allclose(tt[:,15],z[:,[2,5]].sum(1)*(1-early))
    index={frozenset((r.fighter,r.opponent)):(i,r.fighter,r.opponent) for i,r in enumerate(ids.iloc[::2].itertuples(index=False))}
    assert len(index)==len(matches)
    rows=[]
    for a,b,n,wc in matches:
        i,x,y=index[frozenset((a,b))]
        canonical_names=(x,y);flip=x!=a
        joint=z[i];s=selection(joint,canonical_names)
        votes=[selection(j[i,k],canonical_names) for k in range(len(names))]
        agreement=float(sum(w for w,v in zip(plan["family_prior"],votes,strict=True) if (v["winner"],v["method"])==(s["winner"],s["method"])))
        def orient(arr):return dict(zip(JOINT,(arr[SWAP] if flip else arr).tolist()))
        rows.append(dict(a=a,b=b,scheduled_rounds=n,weight_class=wc,components={name:{"joint":orient(j[i,k]),"selection":votes[k]} for k,name in enumerate(names)},ensemble={"joint":orient(joint),"selection":s,"family_exact_agreement":agreement},timing_raw=timing_output(time[i],n),timing_method_anchor=timing_output(tt[i],n),regional_status="UNAVAILABLE_UNVERIFIED_FUTURE_SOURCE"))
    ranked=sorted(rows,key=lambda r:(-r["ensemble"]["selection"]["exact_probability"],*sorted((r["a"],r["b"]))))
    for k,r in enumerate(ranked,1):r["exact_rank"]=k
    return dict(schema="WSHLX_STAGE_A_SHADOW_FORECAST_V1",hypothetical=True,event=card["event"],event_date=card["event_date"],source_cutoff=ref["history_through"],fights=rows)
def write_freeze(card,ctx,output):
    # Exclusive destination; no existing locks may be changed.
    if output.exists():raise FileExistsError(output)
    forecast=generate(card,ctx)
    output.mkdir(parents=True,exist_ok=False)
    (output/"card.json").write_bytes(canonical(card))
    (output/"forecasts.json").write_bytes(canonical(forecast))
    manifest=dict(schema="WSHLX_STAGE_A_HYPOTHETICAL_FREEZE_V1",hypothetical=True,as_of_utc=card["as_of_utc"],first_fight_utc=card["first_fight_utc"],config_sha256=ctx["config_hash"],dataset_manifest_sha256=ctx["ref"]["dataset_manifest_sha256"],matrix_sha256=ctx["ref"]["matrix_sha256"],model_files=ctx["ref"]["files"],files={k:sha(output/k) for k in ("card.json","forecasts.json")},fights=len(forecast["fights"]),stage_a_ready=False,stage_b_ready=False,real_card_predictions=0,prospective_credit=0,production_migrated=False)
    (output/"manifest.json").write_bytes(canonical(manifest))
    return forecast,manifest
def main():
    ap=argparse.ArgumentParser()
    for k in ("dataset","matrix","refit","card","output"):ap.add_argument("--"+k,type=Path,required=True)
    a=ap.parse_args()
    _,manifest=write_freeze(read(a.card),load_context(a.dataset,a.matrix,a.refit),a.output)
    print("STAGE_A_HYPOTHETICAL_FREEZE",json.dumps(manifest))
if __name__=="__main__":main()
