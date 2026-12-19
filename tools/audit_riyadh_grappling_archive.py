"""Read-only fight-stat reconciliation against the exact corrected legacy source.
Never infer target fights, change historical data, or treat missing fields as zero.
"""
import hashlib,json,re,tempfile
from pathlib import Path
import pandas as pd
import rebuild_v027 as rb
from refit_reference_identity_corrected import source,FILES
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/"research/lineups"
INPUTS=("ufcriyadh_2026-12-05_grappling_context_recheck_2026-11-30.json","ufcriyadh_2026-12-05_grappling_context_recheck_02_2026-11-30.json")
# Explicit known display spelling only; no fuzzy matching.
def name(x):
    return rb.norm_name({"Mateusz Rębecki":"Mateusz Rebecki","Ilimbek Akylbek":"Ilimbek Akylbek"}.get(x,x))
FIELDS={"sig_landed":("SIG.STR.","count",0),"td_landed":("TD","count",0),"td_attempted":("TD","count",1),"control_seconds":("CTRL","clock",0),"sub_attempts":("SUB.ATT","int",0),"reversals":("REV.","int",0)}
def parse(v,kind,index):
    s=str(v).strip()
    if kind=="count":
        m=re.fullmatch(r"(\d+)\s+of\s+(\d+)",s)
        if m and int(m[1])<=int(m[2]):return int(m[index+1])
    elif kind=="clock":
        m=re.fullmatch(r"(\d+):(\d{2})",s)
        if m and int(m[2])<60:return 60*int(m[1])+int(m[2])
    elif kind=="int":
        m=re.fullmatch(r"(\d+)(?:\.0+)?",s)
        if m:return int(m[1])
    return None
def claims(o):
    ret={}
    for side in ("own","opponent"):
        for k in FIELDS:
            field=side+"_"+k
            if field in o:ret[field]=o[field]
            elif side=="own" and k in o:ret[field]=o[k]
        if side+"_td" in o:
            for k,v in zip(("td_landed","td_attempted"),o[side+"_td"],strict=True):
                assert side+"_"+k not in ret
                ret[side+"_"+k]=v
    return ret
def strict_total(rows,field,expected_rounds):
    col,kind,i=FIELDS[field]
    if field=="reversals":
        candidates=[c for c in ("REV.","REV") if c in rows.columns]
        if len(candidates)>1:raise ValueError("Ambiguous reversal columns")
        if candidates:col=candidates[0]
    if col not in rows.columns:return None,"COLUMN_MISSING"
    if len(rows)!=expected_rounds:return None,"ROUND_COUNT_MISMATCH"
    round_ids=[re.search(r"\d+",str(x)) for x in rows["ROUND"]]
    if any(x is None for x in round_ids) or sorted(int(x[0]) for x in round_ids)!=list(range(1,expected_rounds+1)):return None,"ROUND_KEYS_INVALID"
    values=[parse(v,kind,i) for v in rows[col]]
    if any(v is None for v in values):return None,"FIELD_MISSING_OR_INVALID"
    return sum(values),"MEASURED"
def main():
    obs=[];digests={}
    for file in INPUTS:
        raw=(BASE/file).read_bytes();digests[file]=hashlib.sha256(raw).hexdigest()
        d=json.loads(raw)
        assert d["research_only"] and not d["training_changed"] and d["actual_forecasts"]==0
        obs+=d["observations"]
    assert len(obs)==11
    t=source()
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)
        for k,v in FILES.items():t[k].to_csv(p/v,index=False)
        rb.TRAINING_CUTOFF=pd.Timestamp("2026-11-22",tz="UTC")
        fights,stats,_=rb.load_fights(p)
    assert len(fights)==8831 and str(fights.event_date.max().date())=="2026-11-21"
    agg=rb.aggregate_fight_stats(fights,stats)
    records=[]
    mapping={"sig_landed":"sig_landed","td_landed":"td_landed","td_attempted":"td_attempted","control_seconds":"ctrl_seconds","sub_attempts":"sub_att"}
    for o in obs:
        n,opp=o["fighter"],o["opponent"];day=pd.Timestamp(o["date"],tz="UTC")
        row={"fighter":n,"opponent":opp,"observed_date":o["date"],"comparisons":{}}
        hit=fights[(fights.event_date==day)&fights.apply(lambda f:{name(f.fighter_a),name(f.fighter_b)}=={name(n),name(opp)},axis=1)]
        if o["result"]=="L_DQ":
            # Excluded from modeled decisive cohort by design. Check exact raw record separately.
            matches=t["results"][t["results"]["BOUT"].map(lambda x:set(map(name,str(x).split(" vs. ")))=={name(n),name(opp)})]
            row.update(status="DQ_EXCLUDED_FROM_DECISIVE_COHORT",decisive_matches=len(hit),raw_name_pair_records=[{"event":str(x["EVENT"]),"method":str(x["METHOD"]),"time":str(x["TIME"])} for _,x in matches.iterrows()])
            assert len(hit)==0
        elif len(hit)!=1:
            row.update(status="MISSING_OR_AMBIGUOUS",matches=len(hit))
        else:
            f=hit.iloc[0]
            ek,bk=map(rb.norm_text,(f.event,f.bout))
            row.update(status="COMPARED",archive_winner=f.winner,archive_method=f.method,finish_round=int(f.finish_round),archive_fight_url=f.fight_url)
            for label,value in claims(o).items():
                side,field=label.split("_",1)
                nn=n if side=="own" else opp
                key=name(nn)
                rr=stats[(stats.EVENT_KEY==ek)&(stats.BOUT_KEY==bk)&(stats.FIGHTER_KEY==key)]
                strict,status=strict_total(rr,field,int(f.finish_round))
                legacy=agg.get((ek,bk,key),{}).get(mapping.get(field,"__unused__"))
                row["comparisons"][label]=dict(written=value,strict_archive=strict,legacy_aggregate=legacy,status=status if strict is None else ("MATCH" if strict==value else "DISAGREEMENT"),legacy_consumed_field=field in mapping)
            if o.get("conflicting_source"):
                c=o["conflicting_source"];row["alternate_source_comparison"]={k:{"alternate":v,"strict_archive":row["comparisons"][k]["strict_archive"],"matches":row["comparisons"][k]["strict_archive"]==v} for k,v in c.items() if k in row["comparisons"]}
        records.append(row)
    counts={}
    for r in records:
        for c in r["comparisons"].values():counts[c["status"]]=counts.get(c["status"],0)+1
    out=dict(schema="WSHLX_GRAPPLING_ARCHIVE_RECONCILIATION_V1",source_cutoff="2026-11-21",evidence_sha256=digests,observations=len(obs),compared=sum(r["status"]=="COMPARED" for r in records),field_counts=counts,records=records,archive_changed=False,actual_forecasts=0,training_changed=False,visual_tape_reviewed=False)
    with Path("grappling_archive_reconciliation.json").open("x") as fp:json.dump(out,fp,indent=2,allow_nan=False)
    print("GRAPPLING_RECONCILIATION",json.dumps(out,allow_nan=False))
if __name__=="__main__":main()
