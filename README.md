# Clara AI — Account Onboarding Pipeline

Automated pipeline for transcribing sales/onboarding calls, extracting structured business memos, and generating Retell AI agent specs — tailor-made for trades businesses.

---

## Project Structure

```
ClaraAi/
├── .env                          # API keys (never commit)
├── README.md
│
├── dataset/
│   └── <account_id>/
│       ├── demo.mp4              # Sales/demo call recording
│       └── onboarding.mp4        # Onboarding call recording
│
├── scripts/
│   ├── transcribe.py             # Step 1: Video → transcript (Groq Whisper)
│   ├── analyze.py                # Step 2: Transcript → memo.json (Kilo AI / MiniMax)
│   ├── retell_spec.py            # Step 3: memo.json → spec.json (Kilo AI / MiniMax)
│   └── pipeline.py               # Runs all 3 steps in sequence
│
├── outputs/
│   └── accounts/
│       └── <account_id>/
│           ├── v1/
│           │   ├── transcripts/
│           │   │   ├── demo.txt
│           │   │   └── onboarding.txt
│           │   ├── memo.json     # Structured business configuration
│           │   └── spec.json     # Retell Agent draft spec
│           └── v2/
│               ├── transcripts/
│               ├── memo.json
│               └── spec.json
│
└── changelog/
    └── <account_id>.md           # v1 → v2 change notes per account
```

---

## Setup

### 1. Install dependencies

```bash
pip install groq openai python-dotenv imageio-ffmpeg
```

### 2. Configure `.env`

```
GROQ_API_KEY=your_groq_key_here
KILO_API_KEY=your_kilo_key_here
```

### 3. Add videos

Place the recordings in `dataset/<account_id>/`:
- `demo.mp4` — the sales/demo call
- `onboarding.mp4` — the onboarding call (used for v2)

---

## Usage

### Run the full pipeline

```bash
python scripts/pipeline.py --account-id bens-electric-solutions --version v1
```

### Run individual steps

```bash
# Step 1 — Transcribe videos
python scripts/transcribe.py --account-id bens-electric-solutions --version v1

# Step 2 — Extract business memo
python scripts/analyze.py --account-id bens-electric-solutions --version v1

# Step 3 — Generate Retell Agent spec
python scripts/retell_spec.py --account-id bens-electric-solutions --version v1
```

### Skip transcription (if transcripts already exist)

```bash
python scripts/pipeline.py --account-id bens-electric-solutions --version v1 --skip-transcribe
```

---

## Versioning

| Version | Source | Description |
|---------|--------|-------------|
| `v1` | `demo.mp4` | Initial spec generated from the sales/demo call |
| `v2` | `demo.mp4` + `onboarding.mp4` | Updated after onboarding call with corrected details |

Changes between versions are tracked in `changelog/<account_id>.md`.

---

## Output Files

| File | Description |
|------|-------------|
| `transcripts/demo.txt` | Raw transcript of the demo call |
| `transcripts/onboarding.txt` | Raw transcript of the onboarding call |
| `memo.json` | Structured business profile (hours, services, routing rules, etc.) |
| `spec.json` | Retell Agent draft spec (system prompt, tools, transfer protocol, fallbacks) |

---

## Models Used

| Task | Provider | Model |
|------|----------|-------|
| Transcription | Groq | `whisper-large-v3-turbo` |
| Memo extraction | Kilo AI / MiniMax | `minimax/minimax-m2.5` |
| Retell spec generation | Kilo AI / MiniMax | `minimax/minimax-m2.5` |
