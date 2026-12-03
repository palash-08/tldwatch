"""Run faster-whisper on a WAV file and collect the results."""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from tldwatch.audio import SAMPLE_RATE, load_wav_float32
from tldwatch.cuda import cuda_available

DEFAULT_LOCAL_MODEL = Path.home() / "tldwatch-pilot" / "model"
DEFAULT_MODEL_NAME = "large-v3-turbo"


def default_model() -> str:
    """Prefer the already-downloaded local model, else let faster-whisper fetch it."""
    if DEFAULT_LOCAL_MODEL.is_dir():
        return str(DEFAULT_LOCAL_MODEL)
    return DEFAULT_MODEL_NAME


@dataclass
class Segment:
    start: float
    end: float
    text: str


@dataclass
class TranscriptResult:
    segments: list[Segment] = field(default_factory=list)
    audio_duration: float = 0.0   # seconds of audio
    wall_time: float = 0.0        # seconds it took to transcribe
    model: str = ""
    device: str = ""
    compute_type: str = ""
    language: str = ""
    language_probability: float = 0.0

    @property
    def realtime_factor(self) -> float:
        return self.audio_duration / self.wall_time if self.wall_time else 0.0


def fmt_hms(seconds: float) -> str:
    """Seconds -> H:MM:SS."""
    s = int(seconds)
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}"


def _print_progress(done: float, total: float, started: float) -> None:
    """Overwrite a single stderr line: [ 42.3%] 0:48:10 / 1:54:23 (35.2x)"""
    pct = 100 * done / total if total else 0.0
    elapsed = time.perf_counter() - started
    speed = done / elapsed if elapsed else 0.0
    sys.stderr.write(
        f"\r[{pct:5.1f}%] {fmt_hms(done)} / {fmt_hms(total)} ({speed:.1f}x)   "
    )
    sys.stderr.flush()


def resolve_device(device: str, compute_type: str) -> tuple[str, str]:
    """Turn 'auto' choices into a concrete (device, compute_type)."""
    if device == "auto":
        device = "cuda" if cuda_available() else "cpu"
    elif device == "cuda":
        if not cuda_available():
            raise RuntimeError(
                "CUDA requested but unavailable. Run `uv sync --extra cuda` "
                "or use --device cpu."
            )
    if compute_type == "auto":
        compute_type = "float16" if device == "cuda" else "int8"
    return device, compute_type


def transcribe_wav(
    wav_path: Path,
    *,
    model: str,
    device: str = "auto",
    compute_type: str = "auto",
    language: str | None = "en",
    beam_size: int = 5,
    vad: bool = True,
    show_progress: bool = True,
) -> TranscriptResult:
    device, compute_type = resolve_device(device, compute_type)

    # Imported here (not at the top) so CUDA libs are loaded first.
    from faster_whisper import WhisperModel

    audio = load_wav_float32(wav_path)
    total = len(audio) / SAMPLE_RATE

    whisper = WhisperModel(model, device=device, compute_type=compute_type)
    seg_iter, info = whisper.transcribe(
        audio,
        language=language,
        beam_size=beam_size,
        vad_filter=vad,
    )

    result = TranscriptResult(
        audio_duration=total,
        model=model,
        device=device,
        compute_type=compute_type,
        language=info.language,
        language_probability=info.language_probability,
    )

    # Segments are generated lazily: the real work happens as we loop.
    started = time.perf_counter()
    for seg in seg_iter:
        text = seg.text.strip()
        if text:
            result.segments.append(Segment(seg.start, seg.end, text))
        if show_progress:
            _print_progress(seg.end, total, started)
    result.wall_time = time.perf_counter() - started

    if show_progress:
        _print_progress(total, total, started)
        sys.stderr.write("\n")
    return result
