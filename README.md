# tldwatch

Local CLI for turning lecture videos into timestamped text with [faster-whisper](https://github.com/SYSTRAN/faster-whisper) (`large-v3-turbo`), with optional on-screen OCR.

## Requirements

- Python 3.12+ and [uv](https://docs.astral.sh/uv/)
- `ffmpeg` and `ffprobe` on `PATH`
- NVIDIA GPU (optional; falls back to CPU)
- `tesseract` + English data (only for `--ocr`): `sudo pacman -S tesseract tesseract-data-eng`

## Setup

```bash
uv sync --extra cuda       # GPU: installs NVIDIA cuBLAS/cuDNN (~1 GB, once)
# or: uv sync              # CPU only

uv tool install ".[cuda]"  # optional: install `tldw` globally (~/.local/bin)
```

On the first run, `large-v3-turbo` (~1.6 GB) downloads from Hugging Face and is cached locally. `-m large-v3` (~3 GB) is slower and slightly more accurate.

## Usage

```bash
tldw lecture.mp4                      # writes lecture.txt next to the video
tldw lecture.mp4 -f md -o notes.md    # Markdown with metadata header
tldw lecture.mp4 -f json              # segments + timing stats
tldw lecture.mp4 --device cpu         # force CPU
tldw lecture.mp4 --ocr -f md          # speech + on-screen text, in ~2 minute sections
```

Key flags: `-o/--out`, `-f txt|md|json`, `-m/--model`, `--device auto|cuda|cpu`, `--compute-type auto|float16|int8|float32`, `--language en|auto|...`, `--beam-size 5`, `--no-vad`, `--ocr`, `--scene-threshold 0.3`, `-q/--quiet`.

## Project structure

Pipeline: `video -> 16 kHz mono WAV -> faster-whisper -> formatter -> file`

With `--ocr`: `video -> scene-change keyframes -> tesseract -> cleanup` is merged with the speech by timestamp. Cleanup drops low-confidence and junk lines, near-duplicate frames, UI chrome that repeats on most frames (menu bar, tabs, dock, clock), and anything already shown in the previous frame. Markdown gets **Spoken** and **On screen** parts per section, JSON a `screen` list, and txt `[screen]` lines.

| File | Responsibility |
| --- | --- |
| `src/tldwatch/cli.py` | `argparse` CLI flags, parameter guide, pipeline wiring, and summary output |
| `src/tldwatch/progress.py` | Adaptive terminal progress bar, spinner, and size/duration formatters |
| `src/tldwatch/audio.py` | `ffmpeg` WAV extraction with progress, `ffprobe` duration, and `wave` + `numpy` loader |
| `src/tldwatch/cuda.py` | Preloads `libcublas.so.12` and `libcudnn.so.9` before CTranslate2 initializes |
| `src/tldwatch/transcribe.py` | `WhisperModel` wrapper with live bar, speed, and ETA progress |
| `src/tldwatch/frames.py` | `ffmpeg` scene-detection keyframes (`--ocr`) |
| `src/tldwatch/ocr.py` | `tesseract` TSV reader that rebuilds lines from word boxes (`--ocr`) |
| `src/tldwatch/cleanup.py` | Pure-Python OCR cleanup: confidence, junk, chrome, and duplicate filters |
| `src/tldwatch/formatters.py` | `.txt`, `.md`, and `.json` output renderers |
