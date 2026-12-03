# tldwatch

Local CLI for turning lecture videos into timestamped text with [faster-whisper](https://github.com/SYSTRAN/faster-whisper) (`large-v3`).

## Requirements

- Python 3.12+ and [uv](https://docs.astral.sh/uv/)
- `ffmpeg` and `ffprobe` on `PATH`
- NVIDIA GPU (optional; falls back to CPU)

## Setup

```bash
uv sync --extra cuda       # GPU: installs NVIDIA cuBLAS/cuDNN (~1 GB, once)
# or: uv sync              # CPU only

uv tool install ".[cuda]"  # optional: install `tldw` globally (~/.local/bin)
```

On the first run, `large-v3` (~3 GB) downloads from Hugging Face and is cached locally.

## Usage

```bash
tldw lecture.mp4                      # writes lecture.txt next to the video
tldw lecture.mp4 -f md -o notes.md    # Markdown with metadata header
tldw lecture.mp4 -f json              # segments + timing stats
tldw lecture.mp4 --device cpu         # force CPU
```

Key flags: `-o/--out`, `-f txt|md|json`, `-m/--model`, `--device auto|cuda|cpu`, `--compute-type auto|float16|int8|float32`, `--language en|auto|...`, `--beam-size 5`, `--no-vad`, `-q/--quiet`.

## Project structure

Pipeline: `video -> 16 kHz mono WAV -> faster-whisper -> formatter -> file`

| File | Responsibility |
| --- | --- |
| `src/tldwatch/cli.py` | `argparse` CLI flags, parameter guide, pipeline wiring, and summary output |
| `src/tldwatch/progress.py` | Adaptive terminal progress bar, spinner, and size/duration formatters |
| `src/tldwatch/audio.py` | `ffmpeg` WAV extraction with progress, `ffprobe` duration, and `wave` + `numpy` loader |
| `src/tldwatch/cuda.py` | Preloads `libcublas.so.12` and `libcudnn.so.9` before CTranslate2 initializes |
| `src/tldwatch/transcribe.py` | `WhisperModel` wrapper with live bar, speed, and ETA progress |
| `src/tldwatch/formatters.py` | `.txt`, `.md`, and `.json` output renderers |
