"""Audio helpers: pull audio out of a video and load it as a numpy array.

Whisper wants 16 kHz, mono, float32 samples in [-1, 1]. We use ffmpeg to
produce a 16 kHz mono WAV, then read it with the stdlib `wave` module so we
never depend on PyAV's decoder (faster-whisper's own `decode_audio`).
"""

from __future__ import annotations

import shutil
import subprocess
import threading
import wave
from collections.abc import Callable
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16_000


def _require(binary: str) -> str:
    path = shutil.which(binary)
    if path is None:
        raise RuntimeError(f"{binary} not found on PATH. Install ffmpeg first.")
    return path


def _drain_stream(stream, chunks: list[str]) -> None:
    """Read a subprocess pipe to EOF so it cannot block the main loop."""
    if stream is None:
        return
    try:
        chunks.append(stream.read())
    finally:
        stream.close()


def extract_wav(
    video: Path,
    wav_out: Path,
    *,
    on_progress: Callable[[float], None] | None = None,
) -> Path:
    """Convert any video/audio file to a 16 kHz mono 16-bit PCM WAV."""
    cmd = [
        _require("ffmpeg"),
        "-y",                    # overwrite output without asking
        "-loglevel", "error",    # only show real problems
        "-progress", "pipe:1",   # emit key=value progress updates on stdout
        "-nostats",
        "-i", str(video),        # input file
        "-vn",                   # drop the video stream
        "-ac", "1",              # mono
        "-ar", str(SAMPLE_RATE), # 16 kHz
        "-c:a", "pcm_s16le",     # uncompressed 16-bit PCM
        str(wav_out),
    ]
    # A list (not a shell string) keeps spaces/commas in filenames safe.
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )
    stderr_chunks: list[str] = []
    err_thread = threading.Thread(
        target=_drain_stream,
        args=(proc.stderr, stderr_chunks),
        daemon=True,
    )
    err_thread.start()

    try:
        assert proc.stdout is not None
        for line in proc.stdout:
            if on_progress is not None and line.startswith("out_time_us="):
                raw_us = line.split("=", 1)[1].strip()
                try:
                    on_progress(max(0.0, int(raw_us) / 1_000_000))
                except ValueError:
                    pass
        returncode = proc.wait()
    except BaseException:
        proc.kill()
        proc.wait()
        raise
    finally:
        if proc.stdout is not None:
            proc.stdout.close()
        err_thread.join(timeout=2)

    if returncode != 0:
        stderr_text = "".join(stderr_chunks).strip()
        if "does not contain any stream" in stderr_text:
            raise RuntimeError(f"No audio stream found in {video.name}.")
        raise RuntimeError(f"ffmpeg failed:\n{stderr_text}")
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
        duration = float(result.stdout.strip())
        return duration if duration > 0 else None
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
