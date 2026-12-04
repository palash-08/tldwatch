"""Run faster-whisper on a WAV file and collect the results."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from tldwatch.audio import SAMPLE_RATE, load_wav_float32
from tldwatch.cleanup import ScreenText
from tldwatch.cuda import cuda_available
from tldwatch.progress import ProgressBar, fmt_hms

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
    speech_duration: float = 0.0  # seconds of speech retained after VAD
    wall_time: float = 0.0        # seconds it took to transcribe
    model: str = ""
    device: str = ""
    compute_type: str = ""
    language: str = ""
    language_probability: float = 0.0
    screen: list[ScreenText] = field(default_factory=list)  # filled by --ocr

    @property
    def realtime_factor(self) -> float:
        return self.audio_duration / self.wall_time if self.wall_time else 0.0


def resolve_device(device: str, compute_type: str) -> tuple[str, str]:
    """Turn 'auto' choices into a concrete (device, compute_type) and validate compatibility."""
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
    elif device == "cpu" and compute_type == "float16":
        raise ValueError(
            "float16 compute type is not supported on CPU; use --compute-type int8, float32, or auto."
        )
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
    on_status: Callable[[str], None] | None = None,
) -> TranscriptResult:
    device, compute_type = resolve_device(device, compute_type)

    audio = load_wav_float32(wav_path)
    total = len(audio) / SAMPLE_RATE
    if total == 0:
        raise ValueError("Audio track is empty (0 seconds).")

    if on_status is not None:
        on_status(f"Loading      {model} ({device}, {compute_type})...")

    # Imported here (not at the top) so CUDA libs are loaded first.
    from faster_whisper import WhisperModel

    whisper = WhisperModel(model, device=device, compute_type=compute_type)
    seg_iter, info = whisper.transcribe(
        audio,
        language=language,
        beam_size=beam_size,
        vad_filter=vad,
    )

    result = TranscriptResult(
        audio_duration=total,
        speech_duration=getattr(info, "duration_after_vad", total),
        model=model,
        device=device,
        compute_type=compute_type,
        language=info.language,
        language_probability=info.language_probability,
    )

    # Segments are generated lazily: the real work happens as we loop.
    started = time.perf_counter()
    with ProgressBar("Transcribing", total=total, enabled=show_progress) as bar:
        for seg in seg_iter:
            text = seg.text.strip()
            if text:
                result.segments.append(Segment(seg.start, seg.end, text))
            bar.update(seg.end)
        result.wall_time = time.perf_counter() - started
        bar.finish(total)
    return result


__all__ = [
    "DEFAULT_LOCAL_MODEL",
    "DEFAULT_MODEL_NAME",
    "Segment",
    "TranscriptResult",
    "default_model",
    "fmt_hms",
    "resolve_device",
    "transcribe_wav",
]
