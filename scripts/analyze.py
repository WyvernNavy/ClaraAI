"""
Analyse transcripts for a given account/version and produce a structured business memo (memo.json).

v1 flow: transcripts in v1/transcripts/ --> memo.json (built from scratch)
v2 flow: v1/memo.json + v2/transcripts/onboarding.txt --> v2/memo.json (targeted update)

Usage:
    python scripts/analyze.py --account-id bens-electric-solutions --version v1
    python scripts/analyze.py --account-id bens-electric-solutions --version v2
"""

import argparse
import json
from pathlib import Path

from openai import OpenAI

from utils import ROOT, MODEL, create_kilo_client, extract_json_from_response

# ── v1 system prompt: build memo from scratch ─────────────────────────────────

SYSTEM_PROMPT_V1 = """\
You are an expert business analyst specializing in trades businesses (electrical, plumbing, HVAC, etc.).

You will receive one or more call transcripts (sales/demo and/or onboarding) for a trades company.
Your job is to extract a structured JSON configuration profile for onboarding this business into an AI receptionist platform.

Return ONLY a valid JSON object — no markdown, no explanation, no code fences.

The JSON must contain exactly these fields:

{
  "account_id": "slug derived from company name, lowercase, hyphens",
  "company_name": "full company name as mentioned",
  "business_hours": {
    "days": ["Monday", ...],
    "start": "HH:MM",
    "end": "HH:MM",
    "timezone": "e.g. America/Edmonton"
  },
  "office_address": "full address or null if not mentioned",
  "services_supported": ["list", "of", "services"],
  "services_not_supported": ["list of explicitly declined services"],
  "emergency_definition": ["what counts as an emergency, e.g. pump failure, power outage"],
  "emergency_routing_rules": {
    "primary_contact": "name or role",
    "fallback_contacts": ["ordered list of fallback names/roles"],
    "action": "e.g. forward call immediately"
  },
  "non_emergency_routing_rules": {
    "action": "e.g. take message, book appointment",
    "after_hours_action": "e.g. defer to next business day"
  },
  "call_transfer_rules": {
    "whitelist_numbers": ["numbers that bypass AI screening"],
    "screening_enabled": true,
    "transfer_on_request": "description of how personal transfer requests are handled"
  },
  "integration_constraints": ["e.g. Jobber integration pending, no direct booking confirmation"],
  "crm_system": "e.g. Jobber",
  "accounting_system": "e.g. QuickBooks or null",
  "after_hours_flow_summary": "short paragraph describing after-hours call handling",
  "office_hours_flow_summary": "short paragraph describing in-hours call handling",
  "upsell_targets": ["e.g. club membership, EV chargers"],
  "plan_details": {
    "plan_name": "e.g. Starter",
    "price_usd_per_month": 0,
    "minutes_included": 0,
    "contract_months": 0
  },
  "questions_or_unknowns": ["only include if truly missing from the transcript"],
  "notes": "any short observations about the business or setup not captured above"
}
"""

# Alias for import compatibility
SYSTEM_PROMPT = SYSTEM_PROMPT_V1

# ── v2 system prompt: update existing memo with onboarding data ─────────────────────

SYSTEM_PROMPT_V2 = """\
You are an expert business analyst specializing in trades businesses.

You will receive:
1. An existing v1 business memo (JSON) extracted from a sales/demo call.
2. A new onboarding call transcript where the business owner provides corrected,
   clarified, or additional information.

Your task is to produce an UPDATED memo JSON that:
- Keeps all v1 fields that are NOT contradicted or supplemented by the onboarding call.
- Overwrites or extends any field where the onboarding call provides new or corrected data.
- Fills in any fields that were null or listed in questions_or_unknowns if the onboarding call answered them.
- Clears resolved items from questions_or_unknowns.
- Sets "version": "v2" in the notes or as an extra top-level field.

Return ONLY a valid JSON object using the exact same schema as the v1 memo — no markdown, no explanation.
"""


# ── File helpers ──────────────────────────────────────────────────────────────

def get_transcript_files(transcripts_dir: Path) -> list[Path]:
    """Return all .txt transcript files sorted by name (demo before onboarding)."""
    if not transcripts_dir.exists():
        raise FileNotFoundError(f"Transcripts folder not found: {transcripts_dir}")
    return sorted(transcripts_dir.glob("*.txt"))


def build_combined_transcript(files: list[Path]) -> str:
    """Concatenate multiple transcript files with section headers."""
    sections = []
    for f in files:
        label = f.stem.upper()
        content = f.read_text(encoding="utf-8").strip()
        sections.append(f"=== TRANSCRIPT: {label} ===\n{content}")
    return "\n\n".join(sections)


# ── LLM extraction ────────────────────────────────────────────────────────────

def analyze_transcripts(client: OpenAI, combined_text: str) -> dict:
    """v1: Send transcripts to the LLM and return the structured memo as a dict."""
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT_V1},
            {"role": "user", "content": f"Here are the call transcripts:\n\n{combined_text}"},
        ],
        temperature=0.1,
    )
    raw = response.choices[0].message.content
    return extract_json_from_response(raw)


def update_memo_v2(client: OpenAI, v1_memo: dict, onboarding_transcript: str) -> dict:
    """v2: Update an existing memo using the onboarding call transcript."""
    user_message = (
        f"=== EXISTING V1 MEMO ===\n{json.dumps(v1_memo, indent=2)}\n\n"
        f"=== ONBOARDING CALL TRANSCRIPT ===\n{onboarding_transcript}"
    )
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT_V2},
            {"role": "user", "content": user_message},
        ],
        temperature=0.1,
    )
    raw = response.choices[0].message.content
    return extract_json_from_response(raw)


def save_memo(data: dict, output_path: Path) -> None:
    """Write the memo JSON to a file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  Saved: {output_path.relative_to(ROOT)}")


# ── Entrypoint ────────────────────────────────────────────────────────────────

def run(account_id: str, version: str = "v1") -> None:
    accounts_base = ROOT / "outputs" / "accounts" / account_id
    output_path   = accounts_base / version / "memo.json"

    client = create_kilo_client()

    print(f"\n[analyze] Account: {account_id} | Version: {version}")

    if version == "v1":
        # Build memo from scratch using v1 transcripts
        transcripts_dir = accounts_base / "v1" / "transcripts"
        transcript_files = get_transcript_files(transcripts_dir)
        if not transcript_files:
            print(f"No transcript files found in {transcripts_dir}")
            return
        print(f"Transcripts: {[f.name for f in transcript_files]}")
        combined = build_combined_transcript(transcript_files)
        memo = analyze_transcripts(client, combined)

    else:
        # v2: update v1 memo with the onboarding transcript
        v1_memo_path   = accounts_base / "v1" / "memo.json"
        transcripts_dir = accounts_base / version / "transcripts"

        if not v1_memo_path.exists():
            raise FileNotFoundError(f"v1 memo not found at {v1_memo_path}. Run v1 first.")

        v1_memo = json.loads(v1_memo_path.read_text(encoding="utf-8"))
        transcript_files = get_transcript_files(transcripts_dir)
        if not transcript_files:
            print(f"No transcript files found in {transcripts_dir}")
            return

        print(f"Base memo : v1/memo.json")
        print(f"New transcripts: {[f.name for f in transcript_files]}")
        combined = build_combined_transcript(transcript_files)
        memo = update_memo_v2(client, v1_memo, combined)

    save_memo(memo, output_path)
    print("[analyze] Done.\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyse transcripts and produce a business memo.")
    parser.add_argument("--account-id", required=True, help="Account ID (folder under outputs/accounts/)")
    parser.add_argument("--version", default="v1", help="Version to process (default: v1)")
    args = parser.parse_args()
    run(args.account_id, args.version)


if __name__ == "__main__":
    main()
