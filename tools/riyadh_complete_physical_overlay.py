"""Complete event-specific physical overlay, not a training data change."""
import json
import pandas as pd
from riyadh_user_physical_overlay import ROOT,blob,build as user_build,need
from prospective_physical_overlay import build_overrides,patch_static

OFFICIAL=ROOT/"research/lineups/ufcriyadh_2026-12-05_physical_observed_2026-11-25.json"
OFFICIAL_BLOB="a0e85208f72aa8efe3bdcbbdfb1d5bf436a8ac5c"

def prepare(identities,static,day):
    b=OFFICIAL.read_bytes()
    need(blob(b)==OFFICIAL_BLOB,"Official source fingerprint mismatch")
    d=json.loads(b)
    official,ol=build_overrides(d,identities,str(pd.Timestamp(day).date()),static)
    intermediate=patch_static(static,official)
    user,ul=user_build(identities,intermediate,day)
    combined={n:dict(v) for n,v in official.items()}
    for n,fields in user.items():
        dest=combined.setdefault(n,{})
        need(not set(dest)&set(fields),"Duplicate physical field")
        dest.update(fields)
    effective=patch_static(static,combined)
    # Official ledger preserves its original field provenance. User ledger
    # separately records the two overlapping heights as preserved.
    need(len(ol)==12 and len(ul)==10,"Unexpected event-specific ledger coverage")
    need(sum(len(v) for v in combined.values())==20,"Expected 20 missing field fills")
    return effective,combined,ul,ol
