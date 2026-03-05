"""
Full pipeline: transcribe → analyze → retell_spec for a given account and version.

Version behaviour
-----------------
v1  (demo call):
    transcribe : dataset/<id>/demo.mp4       → v1/transcripts/demo.txt
    analyze    : v1/transcripts/*.txt         → v1/memo.json  (built from scratch)
    retell_spec: v1/memo.json                 → v1/spec.json  (drafted from scratch)

v2  (onboarding call):
    transcribe : dataset/<id>/onboarding.mp4 → v2/transcripts/onboarding.txt
    analyze    : v1/memo.json + v2 transcript → v2/memo.json  (targeted update)
    retell_spec: v2/memo.json + v1/spec.json  → v2/spec.json  (refined spec)

Usage:
    python scripts/pipeline.py --account-id bens-electric-solutions --version v1
    python scripts/pipeline.py --account-id bens-electric-solutions --version v2

    # Skip transcription if the transcript already exists:
    python scripts/pipeline.py --account-id bens-electric-solutions --version v2 --skip-transcribe
"""

import argparse
import sys
from pathlib import Path

# Allow importing sibling scripts
sys.path.insert(0, str(Path(__file__).resolve().parent))

import transcribe as transcribe_module
import analyze as analyze_module
import retell_spec as retell_spec_module


def run(account_id: str, version: str = "v1", skip_transcribe: bool = False) -> None:
    print(f"\n{'='*60}")
    print(f"  PIPELINE  |  Account: {account_id}  |  Version: {version}")
    print(f"{'='*60}\n")

    if not skip_transcribe:
        transcribe_module.run(account_id, version)
    else:
        print("[pipeline] Skipping transcription step.\n")

    analyze_module.run(account_id, version)
    retell_spec_module.run(account_id, version)

    print(f"\n{'='*60}")
    print(f"  PIPELINE COMPLETE")
    print(f"  Outputs: outputs/accounts/{account_id}/{version}/")
    print(f"{'='*60}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the full Clara AI pipeline for an account.")
    parser.add_argument("--account-id", required=True, help="Account ID (folder under dataset/)")
    parser.add_argument("--version", default="v1", help="Output version (default: v1)")
    parser.add_argument(
        "--skip-transcribe",
        action="store_true",
        help="Skip transcription step if transcripts already exist",
    )
    args = parser.parse_args()
    run(args.account_id, args.version, args.skip_transcribe)


if __name__ == "__main__":
    main()
