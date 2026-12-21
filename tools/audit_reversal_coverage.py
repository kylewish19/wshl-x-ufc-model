"""Coverage-only reversal audit using corrected, pinned historical round data.
No feature training, target matchups, forecasts, or changes to source data.
"""
import json,tempfile
from collections import defaultdict,Counter
from pathlib import Path
import pandas as pd
import rebuild_v027 as rb
from refit_reference_identity_corrected import source,FILES
from audit_riyadh_grappling_archive import strict_total,parse

def main():
    t=source()
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)
        for k,v in FILES.items():t[k].to_csv(p/v,index=False)
        rb.TRAINING_CUTOFF=pd.Timestamp("2026-11-22",tz="UTC")
        fights,stats,_=rb.load_fights(p)
    assert len(fights)==8831 and str(fights.event_date.max().date())=="2026-11-21"
    cols=[c for c in ("REV.","REV") if c in stats.columns]
    assert len(cols)==1,"Reversal column unavailable or ambiguous"
    col=cols[0]
    grouped=dict(tuple(stats.groupby(["EVENT_KEY","BOUT_KEY","FIGHTER_KEY"],sort=False)))
    empty=stats.iloc[:0]
    annual=defaultdict(Counter);methods=defaultdict(Counter);athletes=defaultdict(Counter)
    statuses=Counter()
    for f in fights.itertuples(index=False):
        ek,bk=map(rb.norm_text,(f.event,f.bout))
        aa,bb=map(rb.norm_name,(f.fighter_a,f.fighter_b))
        sides=[grouped.get((ek,bk,k),empty) for k in (aa,bb)]
        values=[]
        for rr in sides:
            v,status=strict_total(rr,"reversals",int(f.finish_round))
            values.append(v);statuses[status]+=1
        paired=all(v is not None for v in values)
        anyrev=paired and sum(values)>0
        for c in (annual[str(f.event_date.year)],methods[f.method]):
            c["fights"]+=1;c["paired_reversal_fights"]+=int(paired);c["fights_with_reversal"]+=int(anyrev)
            if paired:c["reversals"]+=sum(values)
        for k,v,u in zip((aa,bb),values,values[::-1],strict=True):
            c=athletes[k];c["decisive_bouts"]+=1
            if paired:
                c["paired_bouts"]+=1;c["own_reversals"]+=v;c["opponent_reversals"]+=u
    roster=json.loads(Path("research/lineups/ufcriyadh_2026-12-05_roster_observed_2026-11-30.json").read_text())
    names=[f[s] for f in roster["fights"] for s in ("a","b")]
    # Explicit already audited aliases only. Distinguish the two Bruno Silva identities.
    aliases={"Mateusz Rębecki":"Mateusz Rebecki","Bruno Silva":"Bruno Silva [Bulldog]"}
    profiles={n:dict(athletes.get(rb.norm_name(aliases.get(n,n)),{})) for n in names}
    totals=Counter()
    for c in annual.values():totals.update(c)
    out=dict(schema="WSHLX_REVERSAL_COVERAGE_V1",source_cutoff="2026-11-21",source_column=col,raw_rows=len(stats),raw_measured_reversal_rows=sum(parse(v,"int",0) is not None for v in stats[col]),total=dict(totals),fighter_bout_status=dict(statuses),annual={k:dict(v) for k,v in sorted(annual.items())},by_method={k:dict(v) for k,v in methods.items()},provisional_roster_history=profiles,limitations="Strict complete fight totals only, not measured escapes or getups. Name coverage display is provisional and not an identity attestation. No prediction or new model. Recent supplemental data may omit reversal fields.",actual_forecasts=0,training_changed=False)
    with Path("reversal_coverage.json").open("x") as fp:json.dump(out,fp,indent=2,allow_nan=False)
    print("REVERSAL_COVERAGE",json.dumps(out,allow_nan=False))
if __name__=="__main__":main()
