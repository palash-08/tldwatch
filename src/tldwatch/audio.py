"""Audio helpers: pull audio out of a video and load it as a numpy array.

Whisper wants 16 kHz, mono, float32 samples in [-1, 1]. We use ffmpeg to
produce a 16 kHz mono WAV, then read it with the stdlib `wave` module so we
never depend on PyAV's decoder (faster-whisper's own `decode_audio`).
"""

from __future__ import annotations

import shutil
import subprocess
import wave
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16_000


def _require(binary: str) -> str:
    path = shutil.which(binary)
    if path is None:
        raise RuntimeError(f"{binary} not found on PATH. Install ffmpeg first.")
    return path


def extract_wav(video: Path, wav_out: Path) -> Path:
    """Convert any video/audio file to a 16 kHz mono 16-bit PCM WAV."""
    cmd = [
        _require("ffmpeg"),
        "-y",                    # overwrite output without asking
        "-loglevel", "error",    # only show real problems
        "-i", str(video),        # input file
        "-vn",                   # drop the video stream
        "-ac", "1",              # mono
        "-ar", str(SAMPLE_RATE), # 16 kHz
        "-c:a", "pcm_s16le",     # uncompressed 16-bit PCM
        str(wav_out),
    ]
    # A list (not a shell string) keeps spaces/commas in filenames safe.
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg failed:\n{result.stderr.strip()}")
    return wav_out


def probe_duration(media: Path) -> float | None:
    """Return the media duration in seconds via ffprobe, or None if unknown."""
    ffprobe = shutil.which("ffprobe")
    if ffprobe is None:
        return None
    cmd = [
        ffprobe, "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(media),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    try:
        return float(result.stdout.strip())
    except ValueError:
        return None


def load_wav_float32(wav_path: Path) -> np.ndarray:
    """Read a 16 kHz mono 16-bit WAV into a float32 array in [-1, 1]."""
    with wave.open(str(wav_path), "rb") as wav:
        if wav.getframerate() != SAMPLE_RATE or wav.getnchannels() != 1 or wav.getsampwidth() != 2:
            raise ValueError("Expected a 16 kHz mono 16-bit WAV (use extract_wav first).")
        frames = wav.readframes(wav.getnframes())
    # int16 range is [-32768, 32767]; dividing by 32768 maps it into [-1, 1).
    return np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
