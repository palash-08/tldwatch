"""Turn a TranscriptResult into text, Markdown, or JSON."""

from __future__ import annotations

import json
from pathlib import Path

from tldwatch.transcribe import TranscriptResult, fmt_hms

PARAGRAPH_SECONDS = 60  # Markdown groups lines into ~1 minute blocks


def to_txt(result: TranscriptResult, source: Path) -> str:
    """One line per segment: `[0:00:03] text`."""
    if not result.segments:
        return ""
    return "\n".join(f"[{fmt_hms(s.start)}] {s.text}" for s in result.segments) + "\n"


def to_md(result: TranscriptResult, source: Path) -> str:
    """Header with metadata, then a timestamped paragraph per ~minute."""
    lines = [
        f"# {source.stem}",
        "",
        f"- **Source:** `{source.name}`",
        f"- **Duration:** {fmt_hms(result.audio_duration)}",
        f"- **Model:** {result.model} ({result.device}, {result.compute_type})",
        f"- **Language:** {result.language} ({result.language_probability:.0%})",
        f"- **Transcribed in:** {fmt_hms(result.wall_time)} ({result.realtime_factor:.1f}x realtime)",
        "",
    ]
    block_start: float | None = None
    block: list[str] = []

    def flush() -> None:
        if block and block_start is not None:
            lines.extend([f"**[{fmt_hms(block_start)}]** {' '.join(block)}", ""])

    for seg in result.segments:
        if block_start is None or seg.start - block_start >= PARAGRAPH_SECONDS:
            flush()
            block_start, block = seg.start, []
        block.append(seg.text)
    flush()
    return "\n".join(lines)


def to_json(result: TranscriptResult, source: Path) -> str:
    data = {
        "source": str(source),
        "duration": round(result.audio_duration, 2),
        "wall_time": round(result.wall_time, 2),
        "realtime_factor": round(result.realtime_factor, 2),
        "model": result.model,
        "device": result.device,
        "compute_type": result.compute_type,
        "language": result.language,
        "language_probability": round(result.language_probability, 4),
        "segments": [
            {"start": round(s.start, 2), "end": round(s.end, 2), "text": s.text}
            for s in result.segments
        ],
    }
    return json.dumps(data, indent=2, ensure_ascii=False) + "\n"


FORMATTERS = {"txt": to_txt, "md": to_md, "json": to_json}
