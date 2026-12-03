"""Command-line entry point: `tldw <video>`."""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

from tldwatch import __version__
from tldwatch.audio import extract_wav, probe_duration
from tldwatch.formatters import FORMATTERS
from tldwatch.transcribe import default_model, fmt_hms, transcribe_wav


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tldw",
        description="Transcribe a lecture video to text with local faster-whisper.",
    )
    parser.add_argument("video", type=Path, help="path to the video (or audio) file")
    parser.add_argument("-o", "--out", type=Path, help="output file (default: next to the video)")
    parser.add_argument("-f", "--format", choices=sorted(FORMATTERS), default="txt",
                        help="output format (default: txt)")
    parser.add_argument("-m", "--model", default=default_model(),
                        help="model folder or name (default: %(default)s)")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--compute-type", choices=["auto", "float16", "int8"], default="auto",
                        help="auto = float16 on GPU, int8 on CPU")
    parser.add_argument("--language", default="en",
                        help="language code, or 'auto' to detect (default: en)")
    parser.add_argument("--beam-size", type=int, default=5)
    parser.add_argument("--no-vad", action="store_true", help="disable silence skipping")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return parser


def main() -> None:
    args = build_parser().parse_args()

    video = args.video.expanduser().resolve()
    if not video.is_file():
        sys.exit(f"Error: file not found: {video}")

    out = args.out.expanduser().resolve() if args.out else video.with_suffix(f".{args.format}")
    duration = probe_duration(video)
    print(f"Input:  {video} ({video.stat().st_size / 2**20:.1f} MB"
          + (f", {fmt_hms(duration)}" if duration else "") + ")")

    try:
        # The temp folder (and the big WAV in it) is deleted when the block ends.
        with tempfile.TemporaryDirectory(prefix="tldw_") as tmp:
            wav = extract_wav(video, Path(tmp) / "audio.wav")
            language = None if args.language == "auto" else args.language
            result = transcribe_wav(
                wav,
                model=args.model,
                device=args.device,
                compute_type=args.compute_type,
                language=language,
                beam_size=args.beam_size,
                vad=not args.no_vad,
            )
    except (RuntimeError, ValueError) as err:
        sys.exit(f"Error: {err}")

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(FORMATTERS[args.format](result, video), encoding="utf-8")
    print(f"Device: {result.device} ({result.compute_type}), model: {result.model}")
    print(f"Done:   {len(result.segments)} segments in {fmt_hms(result.wall_time)} "
          f"({result.realtime_factor:.1f}x realtime)")
    print(f"Output: {out}")


if __name__ == "__main__":
    main()
