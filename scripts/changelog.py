"""
Generate a changelog markdown file comparing v1 and v2 outputs for an account.

Compares both memo.json and spec.json, shows exact JSON diffs, and asks the LLM
to explain what changed and why it matters.

Usage:
    python scripts/changelog.py --account-id bens-electric-solutions

Output: changelog/accounts/<account_id>/v1-v2.md
"""

import argparse
import json
from pathlib import Path
from typing import Any

from deepdiff import DeepDiff
from openai import OpenAI

from utils import ROOT, MODEL, create_kilo_client


# ── JSON loading ──────────────────────────────────────────────────────────────

def load_json(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


# ── Deep diff → markdown ──────────────────────────────────────────────────────

def _fmt(value: Any) -> str:
    """Format a value compactly for display in the diff table."""
    if isinstance(value, (dict, list)):
        return f"`{json.dumps(value, ensure_ascii=False)}`"
    return f"`{value}`"


def _clean_path(path: str) -> str:
    """Convert deepdiff path string like root['key']['sub'] to key.sub."""
    return path.replace("root", "").strip("[]'\"").replace("']['", ".").replace("']['", ".")


def build_diff_table(label: str, v1: dict, v2: dict) -> str:
    """
    Run DeepDiff between v1 and v2 and format the result as a Markdown section.
    Returns a string with:
      - a values-changed table
      - added keys / items
      - removed keys / items
    """
    diff = DeepDiff(v1, v2, ignore_order=True, verbose_level=2)
    lines: list[str] = [f"## {label}\n"]

    # ── Values changed ────────────────────────────────────────────────────────
    changed = diff.get("values_changed", {})
    if changed:
        lines.append("### Changed values\n")
        lines.append("| Field | v1 | v2 |")
        lines.append("|---|---|---|")
        for path, change in sorted(changed.items()):
            field = _clean_path(str(path))
            old = _fmt(change["old_value"])
            new = _fmt(change["new_value"])
            lines.append(f"| `{field}` | {old} | {new} |")
        lines.append("")

    # ── Items added (to lists) ────────────────────────────────────────────────
    iterable_added = diff.get("iterable_item_added", {})
    dict_added     = diff.get("dictionary_item_added", set())

    if iterable_added or dict_added:
        lines.append("### Added\n")
        for path, value in sorted(iterable_added.items()):
            lines.append(f"- `{_clean_path(str(path))}` → {_fmt(value)}")
        for path in sorted(str(p) for p in dict_added):
            # Get nested value from v2
            try:
                keys = [k.strip("'\"") for k in path.replace("root", "").strip("[]").split("']['")]
                val = v2
                for k in keys:
                    val = val[k]
                lines.append(f"- **New field** `{_clean_path(path)}` = {_fmt(val)}")
            except Exception:
                lines.append(f"- **New field** `{_clean_path(path)}`")
        lines.append("")

    # ── Items removed (from lists) ───────────────────────────────────────────
    iterable_removed = diff.get("iterable_item_removed", {})
    dict_removed     = diff.get("dictionary_item_removed", set())

    if iterable_removed or dict_removed:
        lines.append("### Removed\n")
        for path, value in sorted(iterable_removed.items()):
            lines.append(f"- `{_clean_path(str(path))}` was {_fmt(value)}")
        for path in sorted(str(p) for p in dict_removed):
            try:
                keys = [k.strip("'\"") for k in path.replace("root", "").strip("[]").split("']['")]
                val = v1
                for k in keys:
                    val = val[k]
                lines.append(f"- **Removed field** `{_clean_path(path)}` was {_fmt(val)}")
            except Exception:
                lines.append(f"- **Removed field** `{_clean_path(path)}`")
        lines.append("")

    if not changed and not iterable_added and not dict_added and not iterable_removed and not dict_removed:
        lines.append("_No differences detected._\n")

    return "\n".join(lines)


# ── LLM explanation ───────────────────────────────────────────────────────────

EXPLANATION_PROMPT = """\
You are a Clara AI onboarding specialist reviewing the differences between a v1 draft
(from the initial sales/demo call) and a v2 update (from the onboarding call) for a trades business account.

You will receive the v1 and v2 versions of the business memo and the Retell agent spec.

Write a concise, professional changelog explanation in Markdown covering:
1. **What changed** - summarise the key differences across memo and spec in plain English.
2. **Why it matters** - explain the operational impact of each change for the AI receptionist.
3. **Action items** - list anything the onboarding team should double-check or configure manually.

Use headers, bullet points, and be specific. Do not repeat the raw JSON values verbatim.
Write as if this will be read by an onboarding manager handing the account to the technical team.
"""


def get_llm_explanation(
    client: OpenAI,
    v1_memo: dict, v2_memo: dict,
    v1_spec: dict, v2_spec: dict,
) -> str:
    user_msg = (
        f"### V1 Memo\n```json\n{json.dumps(v1_memo, indent=2)}\n```\n\n"
        f"### V2 Memo\n```json\n{json.dumps(v2_memo, indent=2)}\n```\n\n"
        f"### V1 Spec\n```json\n{json.dumps(v1_spec, indent=2)}\n```\n\n"
        f"### V2 Spec\n```json\n{json.dumps(v2_spec, indent=2)}\n```"
    )
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": EXPLANATION_PROMPT},
            {"role": "user", "content": user_msg},
        ],
        temperature=0.3,
    )
    return response.choices[0].message.content.strip()


# ── Markdown assembly ─────────────────────────────────────────────────────────

def build_changelog(
    account_id: str,
    v1_memo: dict, v2_memo: dict,
    v1_spec: dict, v2_spec: dict,
    llm_explanation: str,
) -> str:
    memo_diff = build_diff_table("memo.json — Diff", v1_memo, v2_memo)
    spec_diff = build_diff_table("spec.json — Diff", v1_spec, v2_spec)

    return f"""# Changelog — {account_id}

**v1 → v2** · Generated {_today()}

---

## LLM Analysis — What Changed & Why It Matters

{llm_explanation}

---

{memo_diff}

---

{spec_diff}
"""


def _today() -> str:
    from datetime import date
    return date.today().isoformat()


# ── Save ──────────────────────────────────────────────────────────────────────

def save_changelog(content: str, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(content, encoding="utf-8")
    print(f"  Saved: {output_path.relative_to(ROOT)}")


# ── Entrypoint ────────────────────────────────────────────────────────────────

def run(account_id: str) -> None:
    base = ROOT / "outputs" / "accounts" / account_id

    v1_memo = load_json(base / "v1" / "memo.json")
    v2_memo = load_json(base / "v2" / "memo.json")
    v1_spec = load_json(base / "v1" / "spec.json")
    v2_spec = load_json(base / "v2" / "spec.json")

    print(f"\n[changelog] Account: {account_id}")
    print("  Comparing v1 ↔ v2 memo and spec ...")

    client = create_kilo_client()

    print("  Getting LLM explanation ...")
    explanation = get_llm_explanation(client, v1_memo, v2_memo, v1_spec, v2_spec)

    print("  Building diff tables ...")
    content = build_changelog(account_id, v1_memo, v2_memo, v1_spec, v2_spec, explanation)

    output_path = ROOT / "changelog" / "accounts" / account_id / "v1-v2.md"
    save_changelog(content, output_path)

    print("[changelog] Done.\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a v1→v2 changelog for an account.")
    parser.add_argument("--account-id", required=True, help="Account ID")
    args = parser.parse_args()
    run(args.account_id)


if __name__ == "__main__":
    main()
