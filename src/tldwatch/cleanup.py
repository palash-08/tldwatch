"""Clean raw OCR output so only readable, *new* on-screen text survives.

Raw OCR of a lecture screen recording is noisy: browser tabs, the menu bar,
the dock, file trees and a ticking clock show up in every frame, and tesseract
invents junk like `e - ® ©` from icons. This module is pure Python (no ffmpeg,
no tesseract), so each rule can be read and tested on its own.

Pipeline, in order (see `clean_frames`):
  1. per frame: tidy punctuation, drop low-confidence / chrome / junk lines,
     strip the editor's line-number gutter, then refine the frame
     (keep code + comments; keep slide lists; drop button-row clutter)
  2. drop frames that are near-copies of the previous frame
  3. drop *non-code* lines that fuzzily recur across many frames (leftover UI)
  4. keep only lines that are new compared with the previous kept frame
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher

MIN_LINE_CONF = 60.0       # mean tesseract confidence (0-100) a line must reach
SIMILAR = 0.88             # difflib ratio above which two texts count as "the same"
FUZZY_CHROME = 0.72        # looser ratio used only to recognise repeated UI
CHROME_SHARE = 0.5         # a non-code line in >= 50% of frames is UI chrome
CHROME_MIN_FRAMES = 3      # need at least this many frames to judge what is chrome

# Phrases that are almost always browser / IDE / dock chrome, not lecture content.
# Typo-tolerant on purpose: tesseract often reads "commands" as "comsands".
CHROME_RE = re.compile(
    r"did you know|"
    r"type the library|"
    r"(?:s?v)?ailable com[msa]*nds|"
    r"cook(?:book|bock) team|"
    r"action hash|"
    r"remix[.\s]?ethereum|"
    r"solidity question|"
    r"sol[- ]?gpt|"
    r"\b(?:google )?chrome\b|\bchromium\b|\bfirefox\b|"
    r"\bbookmarks\b|"
    r"\bprof(?:iles?|les?)\b|"
    r"new ta[bd]|"
    r"sign\s*in|"
    r"\d{1,2}:\d{2}\s*(?:am|pm)|"
    r"\b(?:mon|tue|wed|thu|fri|sat|sun)[a-z]*\s+\d{1,2}|"
    r"file explorer|"
    r"\bworkspaces\b|"
    r"default[_ ]workspace|"
    r"local filesystem|"
    r"release highlights|"
    r"featured plugins|"
    r"the only url|"
    r"additional safety tips|"
    r"front runner|"
    r"videos promoting|"
    r"^https?\b|"
    r"listen on all transactions",
    re.IGNORECASE,
)

# Single tokens that make up a menu bar. A line of only these is chrome.
MENU_WORDS = {
    "file", "edit", "view", "history", "bookmarks", "bookmark",
    "profiles", "profile", "profles", "tab", "tabs", "window",
    "help", "chrome", "firefox", "chromium",
}

# A line that is only one of these is never useful on its own.
STOP_LINES = {"and", "or", "the", "to", "of", "a", "an", "in", "on", "for", "to see"}


@dataclass
class ScreenLine:
    """One line of OCR text with its mean confidence."""
    text: str
    conf: float


@dataclass
class RawFrame:
    """OCR result for one keyframe, before cleanup."""
    time: float
    lines: list[ScreenLine] = field(default_factory=list)


@dataclass
class ScreenText:
    """Cleaned, new-only text that appeared on screen at `time` (seconds)."""
    time: float
    lines: list[str] = field(default_factory=list)


# --- step 1: per-line rules -------------------------------------------------

def normalize(text: str) -> str:
    """Collapse whitespace, strip OCR ornaments, and drop a leading stray letter."""
    text = re.sub(r"\s+", " ", text).strip()
    text = text.strip("|«»<>").strip()
    # "e Name of the contract" — tesseract often leaves a stray letter at the start.
    text = re.sub(r"^[a-z]\s+(?=[A-Z])", "", text)
    return text.strip()


def is_code(text: str) -> bool:
    """True if the line looks like source code we should be careful not to drop.

    Intentionally narrow: slide headings like "Function visibility" or
    "contract keyword" should *not* count, so a bullet slide is not treated
    as an editor frame (which would drop all the short headings).
    """
    if re.search(r"[{};]|=>|:=|&&|\|\||===|#include|SPDX", text):
        return True
    if re.match(r"\s*(//|/\*|\*|/7)", text) and len(text) > 12:
        return True
    if re.fullmatch(r"(?:uint\d*|bytes\d+|address|bool)", text, re.I):
        return False                     # a bare type name, not a declaration
    # "function" only counts with a signature, not in "Function visibility".
    return bool(re.search(
        r"(?im)(?:\bpragma\b|\bfunction\b.{0,40}\(|"
        r"\bstruct\s+\w|\benum\s+\w|\bmapping\s*\(|"
        r"\btypedef\b|^\s*(?:uint\d*|bytes\d+|address|bool)\b|"
        r"\bconst\b|\blet\b|\bvar\b|\bdef\s+\w|\bclass\s+\w|"
        r"\bimport\b|\bexport\b)",
        text,
    ))


def is_chrome(text: str) -> bool:
    """True for known UI chrome (menu bar, dock tip, Remix footer, clock)."""
    if CHROME_RE.search(text):
        return True
    words = re.findall(r"[a-z]+", text.lower())
    return bool(words) and all(w in MENU_WORDS or len(w) <= 1 for w in words)


def is_junk(text: str) -> bool:
    """True for lines that are almost certainly OCR noise, not real text."""
    if is_code(text):
        return False
    if text.lower().strip(".,:;") in STOP_LINES:
        return True
    if text.endswith(",") and len(text.split()) <= 2:
        return True                      # wrapped leftover: "contracts,"
    chars = text.replace(" ", "")
    alnum = sum(c.isalnum() for c in chars)
    if alnum < 3:                        # "e -", "}", "|"
        return True
    if alnum / len(chars) < 0.5:         # mostly symbols: "~ -- ® ©=a"
        return True
    tokens = text.split()
    if len(tokens) >= 3 and sum(map(len, tokens)) / len(tokens) < 2.0:
        return True                      # "a b c d": scattered single letters
    letters = re.findall(r"[A-Za-z]+", text)
    if letters and sum(len(w) <= 2 for w in letters) / len(letters) > 0.6:
        return True                      # "O New & Open O Gist"-style icon rows
    if sum(len(tok) == 1 for tok in tokens) >= 2:
        return True                      # icon/button rows with leftover letters
    # A file-tab label with the close-button "X" that OCR often keeps: "Home X".
    if re.search(r"\bX$", text) and len(text) < 24:
        return True
    return False


def strip_line_numbers(lines: list[str]) -> list[str]:
    """Remove a code editor's line-number gutter (`3 pragma solidity ...`).

    Only done when several lines of the frame start with a small number, so a
    slide that happens to say "2 reasons to care" is left alone.
    """
    pattern = re.compile(r"^\d{1,3}\s+(?=\S)")
    numbered = sum(bool(pattern.match(line)) for line in lines)
    if numbered < 3:
        return lines
    return [pattern.sub("", line) for line in lines]


def is_slide_list(lines: list[str]) -> bool:
    """True for a bullet/agenda slide, not a busy IDE home screen.

    Both are mostly short lines. Home screens also have ALL-CAPS buttons
    (REMIX, ANALYZERS) and wrapped leftovers ("and discover", trailing commas).
    """
    if len(lines) < 6:
        return False
    short = sum(1 for t in lines if len(t.split()) <= 5)
    if short / len(lines) < 0.75:
        return False
    caps = sum(1 for t in lines if t.replace(" ", "").isupper() and len(t) >= 3)
    wraps = sum(1 for t in lines if t.endswith((",", "&")) or t.lower().startswith("and "))
    return caps < 3 and wraps < 3


def refine_frame(lines: list[str]) -> list[str]:
    """Drop leftover chrome once we know what kind of frame this is.

    * Editor/code frames: keep code and // comments; drop the file tree and stray prose.
    * Slides (a list of short headings): keep everything that survived step 1.
    * Busy UI (home screens, dashboards): keep only sentence-like lines.
    """
    if any(is_code(t) for t in lines):
        return [t for t in lines if is_code(t)]
    if is_slide_list(lines):
        return lines
    return [t for t in lines if len(t) >= 28 or len(t.split()) >= 5]


def clean_lines(raw: list[ScreenLine]) -> list[str]:
    """Apply the per-line rules, then the per-frame refinement, to one frame."""
    kept = []
    for line in raw:
        text = normalize(line.text)
        if line.conf >= MIN_LINE_CONF and text and not is_chrome(text) and not is_junk(text):
            kept.append(text)
    kept = strip_line_numbers(kept)
    kept = [t for t in kept if not is_chrome(t) and not is_junk(t)]
    return refine_frame(kept)


# --- steps 2-4: comparing frames --------------------------------------------

def similarity(a: str, b: str) -> float:
    """0..1 text similarity, case-insensitive (1.0 = identical)."""
    return SequenceMatcher(None, a.lower(), b.lower(), autojunk=False).ratio()


def chrome_key(text: str) -> str:
    """Key for 'is this the same UI element?': lowercase, digits -> #.

    The menu bar clock reads `8:29 PM` then `8:30 PM`; mapping digits to `#`
    makes those the same key so the clock is still recognised as chrome.
    """
    return re.sub(r"[^a-z#]+", "", re.sub(r"\d", "#", text.lower()))


def is_new(text: str, previous: list[str], *, ratio: float = SIMILAR) -> bool:
    """True unless `text` is (nearly) a line of `previous`."""
    return all(similarity(text, old) < ratio for old in previous)


def _is_frequent(text: str, frames: list[tuple[float, list[str]]], limit: float) -> bool:
    """True if enough frames have a line similar to `text` (repeated UI).

    Code is excluded: a function can sit on screen for minutes and still be
    lecture content, not chrome. Duplicate-frame and new-only steps handle that.
    """
    if is_code(text):
        return False
    hits = 0
    for _, lines in frames:
        if any(
            chrome_key(text) == chrome_key(other) or similarity(text, other) >= FUZZY_CHROME
            for other in lines
        ):
            hits += 1
            if hits >= limit:
                return True
    return False


def clean_frames(raw_frames: list[RawFrame]) -> list[ScreenText]:
    """Turn raw per-frame OCR into the short, non-repetitive list we output."""
    # 1. per-line rules, then 2. collapse near-duplicate consecutive frames.
    #    (Frames come from scene changes *and* a timed fallback, so a slide
    #    that sits on screen for minutes is sampled several times.)
    frames: list[tuple[float, list[str]]] = []
    for raw in raw_frames:
        lines = clean_lines(raw.lines)
        if not lines:
            continue
        if frames and similarity("\n".join(lines), "\n".join(frames[-1][1])) >= SIMILAR:
            continue
        frames.append((raw.time, lines))

    # 3. chrome: a non-code line that (fuzzily) appears on many frames is UI.
    if len(frames) >= CHROME_MIN_FRAMES:
        limit = max(2, math.ceil(CHROME_SHARE * len(frames)))
        frames = [
            (time, [t for t in lines if not _is_frequent(t, frames, limit)])
            for time, lines in frames
        ]

    # 4. only text that is new relative to the previous frame.
    result: list[ScreenText] = []
    previous: list[str] = []
    for time, lines in frames:
        fresh: list[str] = []
        for text in lines:
            if is_new(text, previous) and is_new(text, fresh):
                fresh.append(text)
        previous = lines or previous
        if fresh:
            result.append(ScreenText(time, fresh))
    return result
