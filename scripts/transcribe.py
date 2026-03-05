"""
Transcribe the video associated with a given version for an account.

Version → video mapping:
    v1  →  demo.mp4        (sales / demo call)
    v2  →  onboarding.mp4  (onboarding call)

Usage:
    python scripts/transcribe.py --account-id bens-electric-solutions --version v1
    python scripts/transcribe.py --account-id bens-electric-solutions --version v2

Input:  dataset/<account_id>/<video_for_version>.mp4
Output: outputs/accounts/<account_id>/<version>/transcripts/<stem>.txt
"""

import argparse
import os
import subprocess
import tempfile
import time
from pathlib import Path

import imageio_ffmpeg
from dotenv import load_dotenv
from groq import Groq

# ── Paths ─────────────────────────────────────────────────────────────────────

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

# ── Config ────────────────────────────────────────────────────────────────────

WHISPER_MODEL = "whisper-large-v3"
VIDEO_EXTENSIONS = {".mp4", ".mkv", ".avi", ".mov", ".webm", ".m4a", ".mp3", ".wav", ".mpeg", ".mpga"}

# Which video file to use for each version (stem only, extension resolved at runtime)
VIDEO_BY_VERSION: dict[str, str] = {
    "v1": "demo",
    "v2": "onboarding",
}


# ── Client ────────────────────────────────────────────────────────────────────

def create_groq_client() -> Groq:
    """Initialise and return a Groq client using the key from .env."""
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise EnvironmentError("GROQ_API_KEY not found in .env")
    return Groq(api_key=api_key)


# ── File helpers ──────────────────────────────────────────────────────────────

def get_video_for_version(account_dir: Path, version: str) -> Path:
    """
    Resolve the single video file that belongs to this version.
    Looks for a file whose stem matches VIDEO_BY_VERSION[version].
    """
    if not account_dir.exists():
        raise FileNotFoundError(f"Dataset folder not found: {account_dir}")

    stem = VIDEO_BY_VERSION.get(version)
    if stem is None:
        raise ValueError(f"Unknown version '{version}'. Supported: {list(VIDEO_BY_VERSION)}")

    for f in account_dir.iterdir():
        if f.stem.lower() == stem and f.suffix.lower() in VIDEO_EXTENSIONS:
            return f

    raise FileNotFoundError(
        f"Expected file '{stem}.*' in {account_dir} for version {version}. "
        f"Please add the video before running."
    )


# ── Audio compression ─────────────────────────────────────────────────────────

def compress_audio(input_path: Path) -> Path:
    """
    Extract and compress audio from a video using ffmpeg (bundled via imageio-ffmpeg).

    - Video stream is dropped (-vn) — only audio is processed.
    - Output: temporary mono MP3 at 16 kHz / 16 kbps.
    - Caller is responsible for deleting the returned temp file.
    """
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()

    tmp = tempfile.NamedTemporaryFile(suffix=".mp3", delete=False)
    tmp.close()
    out_path = Path(tmp.name)

    cmd = [
        ffmpeg_exe, "-y",
        "-i", str(input_path),
        "-vn",           # drop video stream
        "-ac", "1",      # mono
        "-ar", "16000",  # 16 kHz (sufficient for speech recognition)
        "-b:a", "16k",   # 16 kbps (keeps file well under Groq's 25 MB limit)
        str(out_path),
    ]

    print(f"    Compressing audio with ffmpeg ...")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        out_path.unlink(missing_ok=True)
        raise RuntimeError(f"ffmpeg failed:\n{result.stderr}")

    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"    Compressed audio size: {size_mb:.2f} MB")
    return out_path


# ── Transcription ─────────────────────────────────────────────────────────────

def transcribe_audio(client: Groq, audio_path: Path, retries: int = 3) -> str:
    """Send a compressed audio file to Groq Whisper and return the transcript text."""
    for attempt in range(1, retries + 1):
        try:
            with open(audio_path, "rb") as f:
                result = client.audio.transcriptions.create(
                    file=(audio_path.name, f),
                    model=WHISPER_MODEL,
                    response_format="text",
                )
            return result
        except Exception as exc:
            if attempt == retries:
                raise
            wait = 2 ** attempt
            print(f"    Attempt {attempt} failed ({exc}). Retrying in {wait}s ...")
            time.sleep(wait)


def save_transcript(text: str, output_path: Path) -> None:
    """Write transcript text to a .txt file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(text, encoding="utf-8")
    print(f"    Saved: {output_path.relative_to(ROOT)}")


# ── Per-video processing ──────────────────────────────────────────────────────

def process_video(client: Groq, video_path: Path, output_dir: Path) -> None:
    """Compress audio, transcribe, save, and delete the temp file."""
    print(f"  Processing: {video_path.name}")
    compressed = None
    try:
        compressed = compress_audio(video_path)
        text = transcribe_audio(client, compressed)
    finally:
        if compressed and compressed.exists():
            compressed.unlink()

    output_path = output_dir / (video_path.stem + ".txt")
    save_transcript(text, output_path)


# ── Entrypoint ────────────────────────────────────────────────────────────────

def run(account_id: str, version: str = "v1") -> None:
    account_dir = ROOT / "dataset" / account_id
    output_dir  = ROOT / "outputs" / "accounts" / account_id / version / "transcripts"
    output_dir.mkdir(parents=True, exist_ok=True)

    client = create_groq_client()
    video_path = get_video_for_version(account_dir, version)

    print(f"\n[transcribe] Account: {account_id} | Version: {version}")
    print(f"Video: {video_path.name}")
    process_video(client, video_path, output_dir)

    print("[transcribe] Done.\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Transcribe videos for an account.")
    parser.add_argument("--account-id", required=True, help="Folder name under dataset/")
    parser.add_argument("--version", default="v1", help="Output version (default: v1)")
    args = parser.parse_args()
    run(args.account_id, args.version)


if __name__ == "__main__":
    main()
