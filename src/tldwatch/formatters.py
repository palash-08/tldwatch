"""Turn a TranscriptResult into text, Markdown, or JSON.

When the run used `--ocr`, `result.screen` holds the cleaned on-screen text and
every format merges it with the speech by timestamp.
"""

from __future__ import annotations

import json
from pathlib import Path

from tldwatch.transcribe import TranscriptResult, fmt_hms

PARAGRAPH_SECONDS = 60   # plain Markdown groups speech into ~1 minute blocks
SECTION_SECONDS = 120    # with OCR, Markdown uses ~2 minute sections


def to_txt(result: TranscriptResult, source: Path) -> str:
    """One line per segment (`[0:00:03] text`); screen text as `[screen]` lines."""
    entries: list[tuple[float, int, str]] = [
        (s.start, 1, f"[{fmt_hms(s.start)}] {s.text}") for s in result.segments
    ]
    for shot in result.screen:
        entries += [(shot.time, 0, f"[{fmt_hms(shot.time)}] [screen] {line}") for line in shot.lines]
    if not entries:
        return ""
    # Sort by time; at the same instant the screen text comes before speech.
    # (Python's sort is stable, so lines of one frame keep their order.)
    entries.sort(key=lambda e: (e[0], e[1]))
    return "\n".join(text for _, _, text in entries) + "\n"


def _header(result: TranscriptResult, source: Path) -> list[str]:
    return [
        f"# {source.stem}",
        "",
        f"- **Source:** `{source.name}`",
        f"- **Duration:** {fmt_hms(result.audio_duration)}",
        f"- **Model:** {result.model} ({result.device}, {result.compute_type})",
        f"- **Language:** {result.language} ({result.language_probability:.0%})",
        f"- **Transcribed in:** {fmt_hms(result.wall_time)} ({result.realtime_factor:.1f}x realtime)",
        "",
    ]


def _md_sections(result: TranscriptResult) -> list[str]:
    """Markdown body with `--ocr`: a Spoken and an On screen part per section."""
    spoken: dict[int, list[str]] = {}
    screen: dict[int, list] = {}
    for seg in result.segments:
        spoken.setdefault(int(seg.start // SECTION_SECONDS), []).append(seg.text)
    for shot in result.screen:
        screen.setdefault(int(shot.time // SECTION_SECONDS), []).append(shot)

    lines: list[str] = []
    for index in sorted(spoken.keys() | screen.keys()):
        start = index * SECTION_SECONDS
        end = min(start + SECTION_SECONDS, result.audio_duration or start + SECTION_SECONDS)
        lines += [f"## [{fmt_hms(start)} - {fmt_hms(end)}]", ""]
        if index in spoken:
            lines += ["**Spoken**", "", " ".join(spoken[index]), ""]
        if index in screen:
            lines += ["**On screen**", ""]
            for shot in screen[index]:
                # A fenced block keeps line breaks, which matters for code.
                lines += [f"`[{fmt_hms(shot.time)}]`", "", "```", *shot.lines, "```", ""]
    return lines


def to_md(result: TranscriptResult, source: Path) -> str:
    """Header with metadata, then timestamped paragraphs (or OCR sections)."""
    lines = _header(result, source)
    if result.screen:
        return "\n".join(lines + _md_sections(result))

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
    if result.screen:
        data["screen"] = [
            {"time": round(shot.time, 2), "lines": shot.lines} for shot in result.screen
        ]
    return json.dumps(data, indent=2, ensure_ascii=False) + "\n"


FORMATTERS = {"txt": to_txt, "md": to_md, "json": to_json}
