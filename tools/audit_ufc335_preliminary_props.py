"""UFC335 comparison of archived preliminary outputs, no model reruns or odds.
Keep each configuration labeled; do not treat correlated arms as independent.
"""
import argparse,json,hashlib
from pathlib import Path
from collections import Counter
from wshlx_ufc.double_chance_tracking import choose
from run_recovered_core_research import require
NAMES=("legacy_reference","legacy_historical","legacy_unified","reference:raw","historical:raw","unified:raw","legacy_updated_v3_identity_corrected","strict_updated_v3_identity_corrected","round86_identity_corrected","regional_v5_refreshed_identity_corrected","linear_joint","strike_style_joint")
HASHES={"core":"b69febb8f9be2fcfb1931af3750e86748c23fadbffc7fa40ddc56dc9eaafc8d0","style":"0d02cb0fde457327a742260d72335c44fe8911dab7b0c88fb95581345f15d026","legacy":"04ff83eb948a4a910ffefb278ea1bf012ed9338de72ef1ece6383ed8ee3224a8","challengers":"741344819ba4ca85469eef097c7fb44057049b1bc3150324a095874976b3c32b"}
def main():
    p=argparse.ArgumentParser()
    for k in (*HASHES,"output"):p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args();reports={}
    for k,h in HASHES.items():
        b=getattr(a,k).read_bytes();require(hashlib.sha256(b).hexdigest()==h,"Source digest "+k)
        d=json.loads(b);require(d["run_kind"]=="PRELIMINARY_NOT_FROZEN" and not d["odds_used"] and not d["official_stage_a_frozen"] and len(d["fights"])==13,"Source scope")
        reports[k]=d
    out=[]
    for i in range(13):
        l,c,s,h=(reports[k]["fights"][i] for k in ("legacy","core","style","challengers"))
        ids=l["identities"];require(all(x["identities"]==ids and x["fight_no"]==i+1 for x in (l,c,s,h)),"Identity mismatch")
        names=[x["display_name"] for x in ids];r=l["scheduled_rounds"];views={}
        def add(n,p,j,t=None):
            z=choose(p,j);side=z["selected_side"];method=max(("KO","SUB","DEC"),key=lambda m:j[side+"_"+m])
            timing=None if t is None else {k:float(v) for k,v in t.items()}
            views[n]=dict(winner=names[side=="B"],winner_probability=max(p,1-p),method=method,exact_probability=j[side+"_"+method],double_chance=z,timing=timing)
        add("legacy_reference",l["winner_reference_p_a"],l["joint_calibrated"],l["timing_v033_direct"])
        for n,key in (("legacy_historical","historical_shadow"),("legacy_unified","oof_unified_shadow")):
            v=l[key];add(n,v["winner_p_a"],v["joint_method"],v["timing_direct"])
        for n,v in c["models"].items():add(n+":raw",v["winner_p_a"],v["coherence"]["raw"],v["timing_direct"])
        for n,v in h["models"].items():add(n,v["p_a"],v["six_joint"])
        for n,v in s["models"].items():
            sv=v["survival_150s"];rr=v["round_causes_AKO_ASUB_BKO_BSUB"];t={"GTD_YES":v["gtd"],"GTD_NO":1-v["gtd"]}
            for k in range(r):
                t[f"OVER_{k+.5}"]=sv[2*k];t[f"UNDER_{k+.5}"]=1-sv[2*k]
                t[f"FINISH_ROUND_{k+1}"]=sum(rr[k])
                if k:t[f"ROUND_{k+1}_STARTS_YES"]=sv[2*k-1];t[f"ROUND_{k+1}_STARTS_NO"]=1-sv[2*k-1]
            add(n,v["p_a"],v["six_joint"],t)
        require(set(views)==set(NAMES),"Panel mismatch")
        for n,v in views.items():
            prior=next(x["picks"][n] for d in reports.values() for x in [d["summary"][i]] if n in x["picks"])
            require(v["winner"]==prior["winner"] and v["method"]==prior["method"] and abs(v["exact_probability"]-prior["exact_probability"])<1e-10,"Summary mismatch")
        w=Counter(v["winner"] for v in views.values());e=Counter(v["winner"]+" "+v["method"] for v in views.values())
        out.append(dict(fight_no=i+1,names=names,rounds=r,winner_counts=dict(w),exact_counts=dict(e),views=views))
    report=dict(schema="WSHLX_UFC335_PRELIMINARY_PROP_COMPARISON_V1",source_hashes=HASHES,fights=out,odds_used=False,official_stage_a_frozen=False,bet_authorized=False,limits="Direct timing only; 4 method challengers do not model timing. Style half-round survival is discrete-bin boundary survival, not sportsbook settlement verification. No independent votes or wagering qualification.")
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open("x") as f:json.dump(report,f,indent=2,allow_nan=False)
    # Print compact chart data for verification, preserve complete probabilities in artifact.
    print("UFC335_PROPS",json.dumps([dict(fight_no=x["fight_no"],winner_counts=x["winner_counts"],exact_counts=x["exact_counts"],dc={n:v["double_chance"] for n,v in x["views"].items()},timing={n:v["timing"] for n,v in x["views"].items() if n.startswith("legacy_") and v["timing"] is not None}) for x in out],allow_nan=False))
if __name__=="__main__":main()
