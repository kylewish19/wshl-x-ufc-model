"""Apply user-approved provisional measurements to missing query fields only.
Separate from registered official-only research. No historical or model edits.
"""
import hashlib,json,math
from pathlib import Path
from urllib.parse import urlparse
import pandas as pd
import rebuild_v027 as rb
from prospective_physical_overlay import patch_static

ROOT=Path(__file__).resolve().parents[1]
APPROVAL=ROOT/"research/lineups/ufcriyadh_2026-12-05_user_approved_physical_inputs_2026-11-30.json"
APPROVAL_BLOB="660bcff3f0453b09ad4c6d93b76cc4049aa832f7"
EXPECTED={117690,107541,121393,166491,138491}
DAY="2026-12-05"

def need(ok,msg):
    if not ok:raise ValueError(msg)
def blob(b):
    return hashlib.sha1(b"blob "+str(len(b)).encode()+b"\x00"+b).hexdigest()
def build(identities,static,day):
    need(str(pd.Timestamp(day).date())==DAY,"Wrong event date")
    b=APPROVAL.read_bytes();need(blob(b)==APPROVAL_BLOB,"Approval fingerprint mismatch")
    d=json.loads(b)
    need(d["schema"]=="WSHLX_USER_APPROVED_PROVISIONAL_PHYSICAL_INPUTS_V1" and d["event_date"]==DAY and d["user_authorized"] is True and d["units"]=="inches","Invalid approval")
    src=(ROOT/d["source_path"]).read_bytes()
    need(blob(src)==d["source_git_blob_sha1"],"Source fingerprint mismatch")
    candidates={x["regional_id"]:x for x in json.loads(src)["fighters"]}
    ids={x["regional_id"]:x for pair in identities for x in pair}
    need(len(ids)==sum(map(len,identities)),"Duplicate identity")
    need({x["regional_id"] for x in d["fighters"]}==EXPECTED and len(d["fighters"])==5,"Unexpected approval scope")
    overrides={};ledger=[]
    for row in d["fighters"]:
        fid=row["regional_id"];need(fid in ids,"Approved fighter absent")
        x=ids[fid];c=candidates[fid]
        need(x["display_name"]==row["name"]==c["name"],"Display name mismatch")
        name=x["source_name"];k=rb.norm_name(name)
        need(k in static,"Missing source profile")
        for f in ("height","reach"):
            val=row[f+"_in"];url=row[f+"_source"]
            need(type(val) in (int,float) and math.isfinite(val) and 50<=val<=90 and val in c[f+"_candidates"],"Unsupported measurement")
            need(urlparse(url).scheme=="https" and url in [s[0] for s in c["sources"]],"Unbound source")
            old=static[k].get(f+"_inches")
            missing=pd.isna(old)
            if missing:overrides.setdefault(name,{})[f]=float(val)
            ledger.append(dict(regional_id=fid,source_name=name,field=f,approved=float(val),source_url=url,existing=None if missing else float(old),effective=float(val) if missing else float(old),action="FILL_MISSING" if missing else "PRESERVE_EXISTING",provisional=True))
    return overrides,ledger

def prepare(identities,static,day):
    overrides,ledger=build(identities,static,day)
    return patch_static(static,overrides),overrides,ledger
