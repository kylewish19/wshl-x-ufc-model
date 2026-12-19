"""Freeze prices before event, settle after results, summarize separate price grades."""
import argparse,json
from datetime import datetime,timezone
from pathlib import Path
from wshlx_ufc.double_chance_price_ledger import freeze,settle,cumulative

def read(p):
    return json.loads(p.read_bytes())

def main():
    ap=argparse.ArgumentParser()
    sub=ap.add_subparsers(dest="command",required=True)
    for command in ("freeze","settle"):
        s=sub.add_parser(command)
        for k in ("lock","lock-evidence","quotes","output")+(("price-lock","price-evidence","actual") if command=="settle" else ()):
            s.add_argument("--"+k,type=Path,required=True)
    s=sub.add_parser("cumulative")
    s.add_argument("--grades",nargs="*",type=Path,default=[])
    s.add_argument("--output",type=Path,required=True)
    a=ap.parse_args()
    if a.output.exists():raise FileExistsError("Never overwrite price ledger")
    if a.command=="cumulative":
        out=cumulative([read(p) for p in a.grades])
    elif a.command=="freeze":
        out=freeze(a.lock.read_bytes(),read(a.lock_evidence),a.quotes.read_bytes(),datetime.now(timezone.utc))
    else:
        out=settle(a.lock.read_bytes(),read(a.lock_evidence),a.quotes.read_bytes(),a.price_lock.read_bytes(),read(a.price_evidence),read(a.actual))
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open("x") as f:json.dump(out,f,indent=2,allow_nan=False)
if __name__=="__main__":main()
