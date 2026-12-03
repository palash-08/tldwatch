"""Terminal formatting and single-line progress bar utilities."""

from __future__ import annotations

import os
import shutil
import sys
import time
from typing import TextIO

_SPINNER_UNICODE = ("⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏")
_SPINNER_ASCII = ("|", "/", "-", "\\")
_PARTIAL_BLOCKS = (" ", "▏", "▎", "▍", "▌", "▋", "▊", "▉")


def fmt_hms(seconds: float) -> str:
    """Format seconds as H:MM:SS."""
    s = max(0, int(seconds))
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}"


def fmt_eta(seconds: float) -> str:
    """Format short durations as M:SS, or H:MM:SS when >= 1 hour."""
    s = max(0, int(round(seconds)))
    if s >= 3600:
        return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}"
    return f"{s // 60}:{s % 60:02d}"


def format_size(num_bytes: int) -> str:
    """Format byte counts into a compact human-readable string."""
    if num_bytes < 1024:
        return f"{num_bytes} B"
    value = float(num_bytes)
    for unit in ("KB", "MB", "GB", "TB"):
        value /= 1024.0
        if value < 1024.0 or unit == "TB":
            decimals = 0 if unit == "KB" else (2 if unit in ("GB", "TB") else 1)
            return f"{value:.{decimals}f} {unit}"
    return f"{num_bytes} B"


def supports_color(stream: TextIO) -> bool:
    """Return True when ANSI color escapes are safe and desirable for stream."""
    if os.environ.get("NO_COLOR") is not None or os.environ.get("TERM") == "dumb":
        return False
    try:
        return stream.isatty()
    except Exception:
        return False


def supports_unicode(stream: TextIO) -> bool:
    """Return True when stream encoding handles Unicode box/block glyphs."""
    encoding = getattr(stream, "encoding", None) or ""
    return "utf" in encoding.lower()


def style(text: str, code: str, *, enabled: bool) -> str:
    """Wrap text in an ANSI SGR sequence when color is enabled."""
    return f"\x1b[{code}m{text}\x1b[0m" if enabled else text


class ProgressBar:
    """Single-line terminal progress bar with adaptive width, speed, and ETA."""

    def __init__(
        self,
        label: str,
        total: float | None = None,
        *,
        stream: TextIO | None = None,
        enabled: bool = True,
        min_interval: float = 0.05,
        bar_width: int = 28,
    ) -> None:
        self.label = label
        self.total = total if total is not None and total > 0 else None
        self.stream = stream if stream is not None else sys.stderr
        self.enabled = enabled
        self.min_interval = min_interval
        self.bar_width = bar_width

        self._is_tty = self._check_tty()
        self._color = self._is_tty and supports_color(self.stream)
        self._unicode = supports_unicode(self.stream)
        self._started = time.perf_counter()
        self._last_render = 0.0
        self._done = 0.0
        self._tick = 0
        self._rendered = False
        self._finished = False

    def _check_tty(self) -> bool:
        try:
            return self.stream.isatty()
        except Exception:
            return False

    def __enter__(self) -> ProgressBar:
        self._started = time.perf_counter()
        if self.enabled and self._is_tty:
            self._render(force=True)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if exc_type is not None:
            if self._rendered and not self._finished:
                self.stream.write("\n")
                self.stream.flush()
                self._finished = True
            return
        self.finish()

    def update(self, done: float) -> None:
        """Advance progress monotonically toward total and redraw if due."""
        if self._finished:
            return
        value = max(0.0, done)
        if self.total is not None:
            value = min(value, self.total)
        self._done = max(self._done, value)
        if self.enabled and self._is_tty:
            self._render(force=False)

    def finish(self, done: float | None = None) -> None:
        """Render the final state and end the progress line."""
        if self._finished:
            return
        if done is not None:
            value = max(0.0, done)
            if self.total is not None:
                value = min(value, self.total)
            self._done = max(self._done, value)
        elif self.total is not None:
            self._done = self.total

        if self.enabled and self._is_tty:
            self._render(force=True, complete=True)
            self.stream.write("\n")
            self.stream.flush()
        self._finished = True

    def _build_bar(self, ratio: float, width: int, *, complete: bool) -> str:
        fill_code = "32" if complete else "36"
        if not self._unicode:
            filled = int(round(ratio * width)) if complete else int(ratio * width)
            filled = max(0, min(width, filled))
            bar = "#" * filled + "-" * (width - filled)
            return f"[{style(bar[:filled], fill_code, enabled=self._color)}{bar[filled:]}]"

        exact = max(0.0, min(1.0, ratio)) * width
        full = int(exact)
        partial_idx = int((exact - full) * 8) if full < width else 0
        if complete:
            full, partial_idx = width, 0

        filled_part = "█" * full
        partial_part = _PARTIAL_BLOCKS[partial_idx] if partial_idx > 0 else ""
        empty_count = max(0, width - full - (1 if partial_part else 0))
        empty_part = "░" * empty_count

        fg_chars = filled_part + partial_part
        fg = style(fg_chars, fill_code, enabled=self._color) if fg_chars else ""
        bg = style(empty_part, "2", enabled=self._color) if empty_part else ""
        return fg + bg

    def _format_determinate(self, elapsed: float, cols: int, *, complete: bool) -> str:
        assert self.total is not None
        ratio = 1.0 if complete else min(1.0, self._done / self.total)
        pct = ratio * 100.0
        speed = self._done / elapsed if elapsed >= 0.05 and self._done > 0 else 0.0

        prefix = f"{self.label:<12}"
        pct_str = style(f"{pct:5.1f}%", "1", enabled=self._color)
        plain_pct = f"{pct:5.1f}%"
        pos_str = f"{fmt_hms(self._done)} / {fmt_hms(self.total)}"
        if speed <= 0:
            speed_str = " --.-x"
        elif speed >= 100:
            speed_str = f"{min(speed, 99999.0):5.0f}x"
        else:
            speed_str = f"{speed:5.1f}x"

        if complete:
            eta_str = f"in {fmt_eta(elapsed)}".ljust(9)
        elif speed > 0:
            eta_str = f"ETA {fmt_eta((self.total - self._done) / speed)}".ljust(9)
        else:
            eta_str = "ETA --:--"

        # Measure plain-text widths so ANSI codes never distort terminal wrapping math.
        tail_plain = f"{plain_pct}  {pos_str}  {speed_str}  {eta_str}"
        tail_styled = f"{pct_str}  {pos_str}  {speed_str}  {style(eta_str, '2', enabled=self._color)}"

        overhead = len(prefix) + 2 + len(tail_plain) + (2 if not self._unicode else 0)
        if cols - overhead < 8:
            # Drop speed/ETA on very narrow terminals so the line never wraps.
            tail_plain = f"{plain_pct}  {pos_str}"
            tail_styled = f"{pct_str}  {pos_str}"
            overhead = len(prefix) + 2 + len(tail_plain) + (2 if not self._unicode else 0)

        width = max(8, min(self.bar_width, cols - overhead))
        bar = self._build_bar(ratio, width, complete=complete)
        label_styled = style(prefix, "1", enabled=self._color)
        return f"{label_styled} {bar} {tail_styled}"

    def _format_spinner(self, elapsed: float, *, complete: bool) -> str:
        prefix = f"{self.label:<12}"
        label_styled = style(prefix, "1", enabled=self._color)
        if complete:
            mark = "✓" if self._unicode else "ok"
            glyph = style(mark, "32", enabled=self._color)
        else:
            frames = _SPINNER_UNICODE if self._unicode else _SPINNER_ASCII
            glyph = style(frames[self._tick % len(frames)], "36", enabled=self._color)
            self._tick += 1
        time_info = f"{fmt_hms(self._done)}  " if self._done > 0 else ""
        return f"{label_styled} {glyph}  {time_info}{fmt_eta(elapsed)}"

    def _render(self, *, force: bool, complete: bool = False) -> None:
        now = time.perf_counter()
        if not force and (now - self._last_render) < self.min_interval:
            return
        self._last_render = now
        elapsed = max(0.0, now - self._started)
        cols = shutil.get_terminal_size(fallback=(80, 24)).columns

        if self.total is not None:
            line = self._format_determinate(elapsed, cols, complete=complete)
        else:
            line = self._format_spinner(elapsed, complete=complete)

        self.stream.write(f"\r{line}\x1b[K")
        self.stream.flush()
        self._rendered = True
