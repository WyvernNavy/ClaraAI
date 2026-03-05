"""
Shared utilities for the ClaraAI pipeline scripts.

Centralises:
  - ROOT path and .env loading
  - Kilo AI client creation
  - LLM JSON response parsing
  - Default model name
"""

import json
import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

# ── Paths & environment ───────────────────────────────────────────────────────

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

# ── Config ────────────────────────────────────────────────────────────────────

MODEL = "minimax/minimax-m2.5:free"

# ── Kilo AI client ────────────────────────────────────────────────────────────

def create_kilo_client() -> OpenAI:
    """Initialise and return a Kilo AI OpenAI-compatible client."""
    api_key = os.getenv("KILO_API_KEY")
    if not api_key:
        raise EnvironmentError("KILO_API_KEY not found in .env")
    return OpenAI(
        base_url="https://api.kilo.ai/api/gateway",
        api_key=api_key,
    )

# ── LLM response parsing ──────────────────────────────────────────────────────

def extract_json_from_response(raw: str) -> dict:
    """Parse JSON from an LLM response, stripping markdown fences if present."""
    text = raw.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        text = "\n".join(lines[1:-1]).strip()
    return json.loads(text)
