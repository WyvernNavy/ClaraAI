"""
Generate a Retell Agent Draft Spec from a business memo.

v1 flow: v1/memo.json --> v1/spec.json  (draft spec from scratch)
v2 flow: v2/memo.json + v1/spec.json --> v2/spec.json  (refined spec after onboarding)

Usage:
    python scripts/retell_spec.py --account-id bens-electric-solutions --version v1
    python scripts/retell_spec.py --account-id bens-electric-solutions --version v2
"""

import argparse
import json
from pathlib import Path

from openai import OpenAI

from utils import ROOT, MODEL, create_kilo_client, extract_json_from_response

# ── v1 system prompt: generate spec from scratch ─────────────────────────────────

SYSTEM_PROMPT = """\
You are a senior conversational AI architect specialising in Retell AI voice agents for trades businesses.

You will receive a structured business memo (JSON) about a trades company onboarding onto an AI receptionist platform.

Your task is to produce a complete Retell Agent Draft Spec in JSON format.

Return ONLY a valid JSON object — no markdown, no explanation, no code fences.

Schema to follow exactly:

{
  "version": "v1",
  "agent_name": "Clara - <Company Name>",
  "voice_style": {
    "persona": "friendly, professional, knowledgeable trades receptionist",
    "tone": "warm but efficient",
    "pace": "moderate",
    "language": "en-US",
    "filler_words_enabled": false
  },
  "system_prompt": "A full, production-ready system prompt for the Retell agent written in plain English. It must cover: who the agent is, what company it represents, what services the company offers and does NOT offer, business hours and timezone, how to handle emergency vs non-emergency calls, how to qualify a lead (what questions to ask), how to handle after-hours calls, upsell behaviour (e.g. club membership), tone guidelines, and what to say if the caller asks something the agent does not know. Write this as a single multi-paragraph string.",
  "key_variables": {
    "timezone": "",
    "business_hours_start": "",
    "business_hours_end": "",
    "business_days": [],
    "office_address": "",
    "emergency_primary_contact": "",
    "emergency_fallback_contacts": [],
    "crm_system": "",
    "services_supported": [],
    "services_not_supported": []
  },
  "tool_invocation_placeholders": [
    {
      "tool_id": "check_calendar_availability",
      "trigger": "caller requests an appointment or site visit",
      "internal_note": "Do not mention this tool to the caller. Use it silently and present results naturally.",
      "caller_facing_phrase": "Let me check availability for you..."
    },
    {
      "tool_id": "create_lead",
      "trigger": "caller has been qualified and consents to booking",
      "internal_note": "Capture: name, phone, address, job type, preferred date/time. Do not mention tool.",
      "caller_facing_phrase": "I will get that noted down for the team..."
    },
    {
      "tool_id": "transfer_call",
      "trigger": "emergency detected or caller explicitly requests to speak to someone",
      "internal_note": "Attempt transfer silently. Do not say I am transferring you to our system.",
      "caller_facing_phrase": "Let me connect you with the right person right away."
    },
    {
      "tool_id": "send_summary_notification",
      "trigger": "end of every call",
      "internal_note": "Push call summary (intent, caller info, job details, preferred time) via email and SMS to owner.",
      "caller_facing_phrase": null
    }
  ],
  "call_transfer_protocol": {
    "emergency_transfer": {
      "condition": "Caller describes a safety hazard, power outage, equipment failure, or known VIP client emergency",
      "action": "Immediately attempt warm transfer to primary emergency contact",
      "primary_contact_role": "",
      "script_before_transfer": "This sounds urgent. Let me get someone on the line for you right away - please stay on."
    },
    "requested_transfer": {
      "condition": "Caller asks to speak to a specific person or the owner",
      "action": "Screen briefly, then attempt transfer if validated",
      "script_before_transfer": "Of course, let me see if they are available. Can I ask what this is regarding?"
    },
    "whitelist_bypass": {
      "condition": "Inbound number matches whitelist",
      "action": "Skip screening and connect directly"
    }
  },
  "fallback_protocol": {
    "transfer_fails": {
      "max_attempts": 2,
      "wait_between_attempts_seconds": 5,
      "script_on_failure": "I was not able to reach them directly, but I have flagged this as urgent and they will call you back as soon as possible. Can I take your best contact number?",
      "action_after_failure": "Capture callback number, flag call as urgent in dashboard, send priority SMS to owner"
    },
    "unknown_question": {
      "script": "That is a great question - I want to make sure you get the right answer. Let me have one of our team members follow up with you on that specifically. Can I grab your name and number?"
    },
    "out_of_scope_service": {
      "script": "That is not something we currently handle, but I do not want to leave you without help. I would recommend reaching out to a specialist in that area. Is there anything else I can help you with today?"
    }
  },
  "after_hours_flow_summary": "",
  "office_hours_flow_summary": "",
  "upsell_rules": {
    "targets": [],
    "timing": "offer once per call, after the primary request is handled",
    "script_template": "By the way, many of our customers find our [UPSELL_TARGET] really valuable - it includes [BENEFIT]. Would you like me to share a quick overview?"
  },
  "notes": ""
}

Populate every field using the memo data. The system_prompt field must be a complete, detailed, production-quality prompt - not a placeholder.
"""

# ── v2 system prompt: refine existing spec with updated memo ─────────────────────

SYSTEM_PROMPT_V2 = """\
You are a senior conversational AI architect specialising in Retell AI voice agents for trades businesses.

You will receive:
1. An updated v2 business memo (JSON) that reflects corrections and new information gathered during the onboarding call.
2. The existing v1 Retell Agent spec (JSON) that was drafted from the initial sales/demo call.

Your task is to produce a refined v2 spec that:
- Updates the system_prompt to reflect all changes in the v2 memo (new services, corrected hours, routing changes, etc.).
- Updates key_variables to match the v2 memo exactly.
- Keeps all tool_invocation_placeholders, call_transfer_protocol, and fallback_protocol unchanged UNLESS the v2 memo explicitly changes routing or handling rules.
- Sets "version": "v2" at the top level.
- Updates after_hours_flow_summary and office_hours_flow_summary if the memo changed them.
- Updates upsell_rules.targets if new upsell targets were identified.
- Updates notes to reflect what changed from v1.

Return ONLY a valid JSON object using the exact same schema as the v1 spec - no markdown, no explanation.
"""


# ── Client ────────────────────────────────────────────────────────────────────

# ── File helpers ──────────────────────────────────────────────────────────────

def read_memo(memo_path: Path) -> dict:
    """Read and parse the memo JSON file."""
    if not memo_path.exists():
        raise FileNotFoundError(f"Memo not found: {memo_path}")
    return json.loads(memo_path.read_text(encoding="utf-8"))


# ── LLM generation ────────────────────────────────────────────────────────────

def generate_retell_spec(client: OpenAI, memo: dict) -> dict:
    """v1: Generate a Retell spec from a memo."""
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Here is the business memo:\n\n{json.dumps(memo, indent=2)}",
            },
        ],
        temperature=0.2,
    )
    raw = response.choices[0].message.content
    return extract_json_from_response(raw)


def update_spec_v2(client: OpenAI, v2_memo: dict, v1_spec: dict) -> dict:
    """v2: Refine the v1 spec using the updated v2 memo."""
    user_message = (
        f"=== V2 MEMO (updated after onboarding) ===\n{json.dumps(v2_memo, indent=2)}\n\n"
        f"=== V1 SPEC (to be refined) ===\n{json.dumps(v1_spec, indent=2)}"
    )
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT_V2},
            {"role": "user", "content": user_message},
        ],
        temperature=0.2,
    )
    raw = response.choices[0].message.content
    return extract_json_from_response(raw)


def save_spec(data: dict, output_path: Path) -> None:
    """Write the Retell spec JSON to a file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  Saved: {output_path.relative_to(ROOT)}")


# ── Entrypoint ────────────────────────────────────────────────────────────────

def run(account_id: str, version: str = "v1") -> None:
    accounts_base = ROOT / "outputs" / "accounts" / account_id
    output_path   = accounts_base / version / "spec.json"

    client = create_kilo_client()

    print(f"\n[retell_spec] Account: {account_id} | Version: {version}")

    if version == "v1":
        memo = read_memo(accounts_base / "v1" / "memo.json")
        print("  Source: v1/memo.json")
        spec = generate_retell_spec(client, memo)

    else:
        # v2: refine v1 spec using the updated v2 memo
        v2_memo_path = accounts_base / "v2" / "memo.json"
        v1_spec_path = accounts_base / "v1" / "spec.json"

        if not v1_spec_path.exists():
            raise FileNotFoundError(f"v1 spec not found at {v1_spec_path}. Run v1 first.")

        v2_memo = read_memo(v2_memo_path)
        v1_spec = json.loads(v1_spec_path.read_text(encoding="utf-8"))
        print("  Sources: v2/memo.json + v1/spec.json")
        spec = update_spec_v2(client, v2_memo, v1_spec)

    save_spec(spec, output_path)
    print("[retell_spec] Done.\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a Retell Agent spec from a business memo.")
    parser.add_argument("--account-id", required=True, help="Account ID")
    parser.add_argument("--version", default="v1", help="Version to process (default: v1)")
    args = parser.parse_args()
    run(args.account_id, args.version)


if __name__ == "__main__":
    main()
