"""Prepare the two registered v0.2 windows with the unchanged v0.1 reconstruction.

No changes to January artifacts. Each baseline refit only sees prior dates.
"""
import argparse
from pathlib import Path
import sys
import prepare_hybrid_ai_v01_diagnostic as original

WINDOWS = {
    "development": ("2026-02-01", "2026-03-01"),
    "evaluation": ("2026-03-01", "2026-04-01"),
}

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--window", choices=WINDOWS, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    original.TEST_START, original.TEST_END = WINDOWS[a.window]
    sys.argv = [sys.argv[0], "--output", str(a.output)]
    original.main()
if __name__ == "__main__":
    main()
