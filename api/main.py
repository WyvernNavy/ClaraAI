"""
ClaraAI REST API
================
Runs the V1 or V2 pipeline for an account whose video is already in dataset/.

Endpoints:
    POST /v1/run   { "account_id": "bens-electric-solutions" }
    POST /v2/run   { "account_id": "bens-electric-solutions" }

Start the server:
    uvicorn api.main:app --reload --port 8000
"""

import sys
from pathlib import Path

# Allow importing scripts/ as a package
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import transcribe as transcribe_module
import analyze    as analyze_module
import retell_spec as retell_spec_module

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

app = FastAPI(
    title="ClaraAI Pipeline API",
    description="Trigger V1 or V2 pipeline for a given account.",
    version="1.0.0",
)


# ── Request / Response models ─────────────────────────────────────────────────

class RunRequest(BaseModel):
    account_id: str


class OutputPaths(BaseModel):
    transcript: str
    memo: str
    spec: str


class RunResponse(BaseModel):
    status: str
    account_id: str
    version: str
    outputs: OutputPaths


# ── Shared pipeline runner ────────────────────────────────────────────────────

def run_pipeline(account_id: str, version: str) -> RunResponse:
    account_id = account_id.strip()
    if not account_id:
        raise HTTPException(status_code=422, detail="account_id must not be empty.")

    accounts_base = ROOT / "outputs" / "accounts" / account_id
    dataset_dir   = ROOT / "dataset" / account_id

    # Validate dataset folder exists
    if not dataset_dir.exists():
        raise HTTPException(
            status_code=404,
            detail=f"No dataset folder found for '{account_id}'. "
                   f"Expected: {dataset_dir}"
        )

    # For v2, v1 outputs must already exist
    if version == "v2":
        for fname in ("memo.json", "spec.json"):
            p = accounts_base / "v1" / fname
            if not p.exists():
                raise HTTPException(
                    status_code=400,
                    detail=f"v1/{fname} not found for '{account_id}'. Run V1 pipeline first."
                )

    try:
        print(f"\n[API] Starting {version.upper()} pipeline for '{account_id}' ...")
        transcribe_module.run(account_id, version)
        analyze_module.run(account_id, version)
        retell_spec_module.run(account_id, version)
        print(f"[API] {version.upper()} pipeline complete for '{account_id}'.")
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    # Build output paths
    stem = "demo" if version == "v1" else "onboarding"
    out  = accounts_base / version

    return RunResponse(
        status="complete",
        account_id=account_id,
        version=version,
        outputs=OutputPaths(
            transcript=str(out / "transcripts" / f"{stem}.txt"),
            memo=str(out / "memo.json"),
            spec=str(out / "spec.json"),
        ),
    )


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.post("/v1/run", response_model=RunResponse, summary="Run V1 pipeline (demo call)")
def run_v1(body: RunRequest):
    """
    Runs the full V1 pipeline for the given account:
    transcribe demo video → extract memo → generate Retell spec.

    The video must already be in `dataset/<account_id>/demo.<ext>`.
    """
    return run_pipeline(body.account_id, "v1")


@app.post("/v2/run", response_model=RunResponse, summary="Run V2 pipeline (onboarding call)")
def run_v2(body: RunRequest):
    """
    Runs the full V2 pipeline for the given account:
    transcribe onboarding video → update memo → refine Retell spec.

    Requirements:
    - Video must be in `dataset/<account_id>/onboarding.<ext>`
    - V1 pipeline must have been run first (v1/memo.json and v1/spec.json must exist)
    """
    return run_pipeline(body.account_id, "v2")


@app.get("/accounts", summary="List existing accounts")
def list_accounts():
    """Returns all account IDs that have an outputs folder."""
    base = ROOT / "outputs" / "accounts"
    if not base.exists():
        return {"accounts": []}
    return {"accounts": sorted(p.name for p in base.iterdir() if p.is_dir())}


@app.get("/health", summary="Health check")
def health():
    return {"status": "ok"}
