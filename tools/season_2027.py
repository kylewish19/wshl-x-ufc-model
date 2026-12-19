"""One manual journal command. No scheduled jobs, network access, wagers or model fitting."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from wshlx_ufc.season_journal import Season
from wshlx_ufc.season_board import evidence_file, transcribe
from wshlx_ufc.season_markets import check, shadow_input, ROOT
from wshlx_ufc.season_inputs import verified_publication

ACTIONS = ("init","restore","stage","card","snapshot","issue","tag","official","ticket","result","settle",
           "report","export","verify")


def load(path):
    def strict(rows):
        obj = {}
        for key, val in rows:
            check(key not in obj, "duplicate JSON key")
            obj[key] = val
        return obj
    return json.loads(Path(path).read_bytes(), object_pairs_hook=strict)


def check_evidence(request, root):
    """Locally retained bytes for each live price, decision or grading source."""
    if isinstance(request, dict):
        sha = request.get("source_sha256", request.get("sha") if "source" in request else None)
        if "reference" in request and "observed_at_utc" in request:
            sha = request["sha256"]
        if sha is not None:
            evidence_file(root, sha)
        for item in request.values():
            check_evidence(item, root)
    if isinstance(request, list):
        for item in request:
            check_evidence(item, root)


def run(args):
    path, action, scope = args.db, args.action, args.scope
    if scope == "LIVE":
        check(not path.resolve().is_relative_to(ROOT), "keep personal tickets outside the public repository")
        for output in (args.output, args.evidence):
            if output is not None:
                check(not output.resolve().is_relative_to(ROOT), "private files only")
        if action not in ("init", "report", "verify", "export"):
            check(args.head is not None, "pin the last independently recorded LIVE head")
    if action == "restore":
        check(args.head and args.request, "a complete export and its independent head are required")
        s = Season.restore(path, scope, args.request, pinned_head=args.head)
    elif action == "init":
        s = Season.create(path,scope,hypothetical_units=args.hypothetical_units)
    else:
        s = Season(path,scope,expected_head=args.head)
    entries = s.entries(args.head)
    result = None
    if action == "report":
        report = s.report(args.head)
        if args.output:
            import os
            with os.fdopen(os.open(args.output, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w") as handle:
                json.dump(report,handle,allow_nan=False,indent=2)
        else:
            return report
    elif action == "export":
        check(args.output, "provide a fresh export path")
        result = s.export(args.output, args.head)
    elif action == "stage":
        cmd = load(args.request)
        if scope == "LIVE":
            archive = Path(cmd.pop("archive")).read_bytes()
            proof = dict(archive=archive,run=load(cmd.pop("run")),artifact=load(cmd.pop("artifact")))
            a = verified_publication(archive, proof["run"], proof["artifact"], datetime.now(timezone.utc))
            check_evidence(a["inputs"], args.evidence)
            from io import BytesIO
            from zipfile import ZipFile
            with ZipFile(BytesIO(archive)) as z:
                check_evidence(json.loads(z.read("stage_a_final_selection.json"))["review"], args.evidence)
            result = s.stage(a,proof=proof,**cmd)
        else:
            receipt = load(ROOT/"reports/model_health/2026-12-18_STAGE_A_SHADOW_SMOKE_VERIFIED.json")
            a = shadow_input(Path(cmd.pop("lock")),receipt["report"],cmd.pop("event_id"))
            result = s.stage(a,**cmd)
    elif action not in ("init","restore","verify"):
        cmd = load(args.request)
        if action in ("card", "snapshot") and ("transcription" in cmd or scope == "LIVE"):
            check("transcription" in cmd and "quotes" not in cmd, "use one reviewed FanDuel transcription")
            stage = next(e["data"]["stage"] for e in entries if e["kind"] == "STAGE_A"
                         and e["data"]["freeze"] == cmd["freeze"])
            cmd["quotes"] = transcribe(stage, cmd["transcription"], cmd["at"], args.evidence)
        elif scope == "LIVE":
            check_evidence(cmd,args.evidence)
        result = getattr(s,action)(**cmd)
    rows = s.entries()
    return dict(scope=scope, action=action, result=result, appended=len(rows)-len(entries),
                count=len(rows), head=rows[-1]["sha256"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("db", type=Path)
    p.add_argument("scope", choices=("FIXTURE","LIVE"))
    p.add_argument("action", choices=ACTIONS)
    p.add_argument("--request", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--evidence", type=Path)
    p.add_argument("--head")
    p.add_argument("--hypothetical-units")
    print(json.dumps(run(p.parse_args()),indent=2,allow_nan=False))
