"""Read text off keyframes with the system `tesseract` binary.

Why tesseract: it is a tiny pacman/apt package (`tesseract` + `tesseract-data-eng`),
needs no Python wheels or GPU, and its TSV output gives a confidence score per
word, which `cleanup.py` uses to throw away guesses.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from statistics import median

import numpy as np

from tldwatch.cleanup import RawFrame, ScreenLine, ScreenText, clean_frames
from tldwatch.frames import Frame, extract_keyframes
from tldwatch.progress import ProgressBar

MIN_WORD_CONF = 50.0   # drop individual words tesseract is unsure about
ROW_TOLERANCE = 0.6    # words are on one row if centres are within 0.6 x height
COLUMN_GAP = 3.0       # a gap wider than 3 x text height starts a new column


@dataclass
class ScreenResult:
    texts: list[ScreenText]
    frames_scanned: int
    wall_time: float


@dataclass
class Word:
    text: str
    conf: float
    left: int
    top: int
    width: int
    height: int

    @property
    def right(self) -> int:
        return self.left + self.width

    @property
    def center_y(self) -> float:
        return self.top + self.height / 2


def require_tesseract() -> str:
    """Return the tesseract path, or explain how to install it."""
    path = shutil.which("tesseract")
    if path is None:
        raise RuntimeError(
            "--ocr needs the tesseract binary. Install it with: "
            "sudo pacman -S tesseract tesseract-data-eng  (Debian: apt install tesseract-ocr)"
        )
    return path


def _prepare(path: Path) -> None:
    """Make dark-theme frames dark-on-light in place; tesseract reads those best."""
    data = path.read_bytes()
    # ffmpeg writes a binary PGM: "P5\n<width> <height>\n255\n" + one byte/pixel.
    magic, size, maxval, pixels = data.split(b"\n", 3)
    gray = np.frombuffer(pixels, dtype=np.uint8)
    if gray.mean() < 128:
        header = b"\n".join([magic, size, maxval]) + b"\n"
        path.write_bytes(header + (255 - gray).tobytes())


def _tesseract_words(path: Path, binary: str) -> list[Word]:
    """Run tesseract on one image and parse its TSV into confident words."""
    _prepare(path)
    cmd = [binary, str(path), "stdout", "-l", "eng", "--psm", "11", "--dpi", "200", "tsv"]
    # One thread per tesseract process: we parallelise across frames instead.
    env = {**os.environ, "OMP_THREAD_LIMIT": "1"}
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if proc.returncode != 0:
        raise RuntimeError(f"tesseract failed on {path.name}: {proc.stderr.strip()}")

    words = []
    for row in proc.stdout.splitlines()[1:]:           # skip the header row
        cols = row.split("\t")
        if len(cols) < 12 or cols[0] != "5" or not cols[11].strip():  # level 5 = word
            continue
        conf = float(cols[10])
        if conf >= MIN_WORD_CONF:
            words.append(Word(cols[11].strip(), conf, *map(int, cols[6:10])))
    return words


def words_to_lines(words: list[Word]) -> list[ScreenLine]:
    """Group words into reading-order lines (rows, split into columns)."""
    # Sort top-to-bottom, then start a new row when a word's centre is too far
    # from the row we are building.
    rows: list[list[Word]] = []
    for word in sorted(words, key=lambda w: w.center_y):
        if rows and abs(word.center_y - rows[-1][0].center_y) <= ROW_TOLERANCE * word.height:
            rows[-1].append(word)
        else:
            rows.append([word])

    lines = []
    for row in rows:
        row.sort(key=lambda w: w.left)
        limit = COLUMN_GAP * median(w.height for w in row)
        group = [row[0]]
        for word in row[1:]:
            if word.left - group[-1].right > limit:   # big gap: separate column
                lines.append(_make_line(group))
                group = []
            group.append(word)
        lines.append(_make_line(group))
    return lines


def _make_line(group: list[Word]) -> ScreenLine:
    return ScreenLine(
        " ".join(w.text for w in group),
        sum(w.conf for w in group) / len(group),
    )


def read_screen(
    video: Path,
    workdir: Path,
    *,
    threshold: float = 0.3,
    duration: float | None = None,
    show_progress: bool = True,
) -> ScreenResult:
    """Keyframes -> OCR -> cleanup. Returns the cleaned on-screen text."""
    binary = require_tesseract()
    started = time.perf_counter()

    frame_dir = Path(tempfile.mkdtemp(prefix="frames_", dir=workdir))
    with ProgressBar("Scanning", total=duration, enabled=show_progress) as bar:
        frames = extract_keyframes(
            video, frame_dir, threshold=threshold, on_progress=bar.update
        )
        bar.finish(duration)

    def ocr_one(frame: Frame) -> RawFrame:
        return RawFrame(frame.time, words_to_lines(_tesseract_words(frame.path, binary)))

    raw: list[RawFrame] = []
    workers = min(8, os.cpu_count() or 1)
    with ProgressBar("Reading", total=len(frames), enabled=show_progress) as bar:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for done, result in enumerate(pool.map(ocr_one, frames), start=1):
                raw.append(result)
                bar.update(done)
        bar.finish(len(frames))
    shutil.rmtree(frame_dir, ignore_errors=True)

    return ScreenResult(clean_frames(raw), len(frames), time.perf_counter() - started)
