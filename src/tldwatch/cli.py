"""Command-line entry point: `tldw <video>`."""

from __future__ import annotations

import argparse
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path
from typing import NoReturn, TextIO

from tldwatch import __version__
from tldwatch.audio import extract_wav, probe_duration
from tldwatch.formatters import FORMATTERS
from tldwatch.ocr import read_screen, require_tesseract
from tldwatch.progress import ProgressBar, fmt_hms, format_size, style, supports_color
from tldwatch.transcribe import default_model, resolve_device, transcribe_wav

_EXAMPLES = """\
Examples:
  tldw lecture.mp4
  tldw lecture.mp4 -f md -o notes.md
  tldw lecture.mp4 --ocr -f md          # speech + cleaned on-screen text
  tldw lecture.mp4 -o ./notes/ --language auto
  tldw lecture.mp4 --device cpu --model medium"""

_SECTION_RE = re.compile(
    r"^(Usage|Arguments|Output|Model & Device|Transcription|Screen text|General|Examples):",
    re.MULTILINE,
)
_OPTION_LINE_RE = re.compile(
    r"^(  )(video\b|-[\w,-]+(?:, --[\w-]+)?|--[\w-]+)",
    re.MULTILINE,
)


class _TldwHelpFormatter(argparse.RawDescriptionHelpFormatter):
    """Clean aligned help formatter with single-metavar flag display."""

    def __init__(self, prog: str) -> None:
        cols = shutil.get_terminal_size(fallback=(96, 24)).columns
        width = max(80, min(100, cols))
        super().__init__(prog, indent_increment=2, max_help_position=28, width=width)

    def _format_usage(self, usage, actions, groups, prefix) -> str:
        return f"Usage:\n  {self._prog} <video> [options]\n\n"

    def _format_action_invocation(self, action: argparse.Action) -> str:
        if not action.option_strings or action.nargs == 0:
            return super()._format_action_invocation(action)
        default = self._get_default_metavar_for_optional(action)
        args_string = self._format_args(action, default)
        return f"{', '.join(action.option_strings)} {args_string}"


def _style_help(text: str, *, color: bool) -> str:
    """Apply subtle ANSI styling to section headers and option flags on TTYs."""
    if not color:
        return text
    text = _SECTION_RE.sub(lambda m: style(f"{m.group(1)}:", "1", enabled=True), text)
    text = _OPTION_LINE_RE.sub(
        lambda m: f"{m.group(1)}{style(m.group(2), '36', enabled=True)}",
        text,
    )
    return text


class _TldwArgumentParser(argparse.ArgumentParser):
    """ArgumentParser with clean usage output and full guide hints."""

    def print_usage(self, file: TextIO | None = None) -> None:
        target = sys.stdout if file is None else file
        target.write(_style_help(self.format_usage(), color=supports_color(target)))

    def print_help(self, file: TextIO | None = None) -> None:
        target = sys.stdout if file is None else file
        target.write(_style_help(self.format_help(), color=supports_color(target)))

    def error(self, message: str) -> NoReturn:
        self.print_usage(sys.stderr)
        self.exit(
            2,
            f"\n{self.prog}: error: {message}\n"
            f"Run '{self.prog} --help' for the full parameter guide.\n",
        )


def _positive_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as err:
        raise argparse.ArgumentTypeError(f"invalid int value: {value!r}") from err
    if parsed < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, got {parsed}")
    return parsed


def _unit_float(value: str) -> float:
    try:
        parsed = float(value)
    except ValueError as err:
        raise argparse.ArgumentTypeError(f"invalid float value: {value!r}") from err
    if not 0 < parsed < 1:
        raise argparse.ArgumentTypeError(f"must be between 0 and 1, got {parsed}")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = _TldwArgumentParser(
        prog="tldw",
        description="Transcribe a lecture video to text with local faster-whisper.",
        epilog=_EXAMPLES,
        formatter_class=_TldwHelpFormatter,
        add_help=False,
    )

    pos_group = parser.add_argument_group("Arguments")
    pos_group.add_argument("video", type=Path, help="Path to the video or audio file")

    out_group = parser.add_argument_group("Output")
    out_group.add_argument(
        "-o", "--out", type=str, metavar="<path>",
        help="Output file or directory (default: next to video)",
    )
    out_group.add_argument(
        "-f", "--format", choices=sorted(FORMATTERS), default=None, metavar="<fmt>",
        help="Output format: txt|md|json (default: from -o or txt)",
    )

    model_group = parser.add_argument_group("Model & Device")
    model_group.add_argument(
        "-m", "--model", default=default_model(), metavar="<name|path>",
        help="Model name or local folder (default: %(default)s)",
    )
    model_group.add_argument(
        "--device", choices=["auto", "cuda", "cpu"], default="auto", metavar="<dev>",
        help="Compute device: auto|cuda|cpu (default: auto)",
    )
    model_group.add_argument(
        "--compute-type", choices=["auto", "float16", "int8", "float32"],
        default="auto", metavar="<type>",
        help="Precision: auto|float16|int8|float32 (default: auto)",
    )

    tx_group = parser.add_argument_group("Transcription")
    tx_group.add_argument(
        "--language", default="en", metavar="<code>",
        help="Language code, or 'auto' to detect (default: en)",
    )
    tx_group.add_argument(
        "--beam-size", type=_positive_int, default=5, metavar="<n>",
        help="Beam search width >= 1 (default: 5)",
    )
    tx_group.add_argument(
        "--no-vad", action="store_true",
        help="Disable Silero VAD silence skipping",
    )

    ocr_group = parser.add_argument_group("Screen text")
    ocr_group.add_argument(
        "--ocr", action="store_true",
        help="Also read on-screen text (slides, code) with tesseract",
    )
    ocr_group.add_argument(
        "--scene-threshold", type=_unit_float, default=0.3, metavar="<0-1>",
        help="Frame sensitivity for --ocr, lower = more (default: 0.3)",
    )

    gen_group = parser.add_argument_group("General")
    gen_group.add_argument(
        "-q", "--quiet", action="store_true",
        help="Suppress progress and summary output",
    )
    gen_group.add_argument(
        "-h", "--help", action="help",
        help="Show this help message and exit",
    )
    gen_group.add_argument(
        "--version", action="version", version=f"%(prog)s {__version__}",
        help="Show program version and exit",
    )
    return parser


def resolve_output_path(
    video: Path,
    out_arg: str | Path | None,
    format_arg: str | None,
) -> tuple[Path, str]:
    """Determine concrete (output_path, format_name) from CLI flags."""
    raw_str = str(out_arg) if out_arg is not None else ""
    expanded = Path(out_arg).expanduser() if out_arg is not None else None
    is_dir_hint = expanded is not None and (
        expanded.is_dir() or raw_str.endswith(("/", os.sep))
    )

    if format_arg is not None:
        fmt = format_arg
    elif expanded is not None and not is_dir_hint and expanded.suffix.lower().lstrip(".") in FORMATTERS:
        fmt = expanded.suffix.lower().lstrip(".")
    else:
        fmt = "txt"

    if expanded is None:
        return video.with_suffix(f".{fmt}"), fmt
    if is_dir_hint:
        return (expanded / f"{video.stem}.{fmt}").resolve(), fmt
    return expanded.resolve(), fmt


def _validate_output_target(out: Path) -> None:
    """Fail fast before transcribing if the output path cannot be created."""
    if out.exists() and out.is_dir():
        raise ValueError(f"output path is a directory: {out}")
    for parent in (out.parent, *out.parent.parents):
        if parent.exists():
            if not parent.is_dir():
                raise ValueError(f"parent path is not a directory: {parent}")
            break


def main(argv: list[str] | None = None) -> None:
    args_list = sys.argv[1:] if argv is None else argv
    parser = build_parser()
    if not args_list:
        parser.print_help(sys.stderr)
        sys.exit(2)

    args = parser.parse_args(args_list)

    video = args.video.expanduser().resolve()
    if not video.exists():
        sys.exit(f"Error: file not found: {video}")
    if not video.is_file():
        sys.exit(f"Error: not a file: {video}")

    out, fmt = resolve_output_path(video, args.out, args.format)

    try:
        _validate_output_target(out)
        # Validate device/compute-type compatibility before running ffmpeg.
        resolve_device(args.device, args.compute_type)
        if args.ocr:
            require_tesseract()
    except (RuntimeError, ValueError) as err:
        sys.exit(f"Error: {err}")

    duration = probe_duration(video)
    if not args.quiet:
        size_str = format_size(video.stat().st_size)
        dur_str = f", {fmt_hms(duration)}" if duration else ""
        print(f"Input:  {video} ({size_str}{dur_str})")

    def report_status(message: str) -> None:
        if not args.quiet:
            sys.stderr.write(f"{message}\n")
            sys.stderr.flush()

    try:
        # The temp folder (and the big WAV in it) is deleted when the block ends.
        with tempfile.TemporaryDirectory(prefix="tldw_") as tmp:
            with ProgressBar("Extracting", total=duration, enabled=not args.quiet) as bar:
                wav = extract_wav(
                    video,
                    Path(tmp) / "audio.wav",
                    on_progress=bar.update,
                )
                bar.finish(duration)

            language = None if args.language == "auto" else args.language
            result = transcribe_wav(
                wav,
                model=args.model,
                device=args.device,
                compute_type=args.compute_type,
                language=language,
                beam_size=args.beam_size,
                vad=not args.no_vad,
                show_progress=not args.quiet,
                on_status=report_status,
            )

            screen_info = None
            if args.ocr:
                screen_info = read_screen(
                    video,
                    Path(tmp),
                    threshold=args.scene_threshold,
                    duration=duration,
                    show_progress=not args.quiet,
                )
                result.screen = screen_info.texts
    except KeyboardInterrupt:
        sys.stderr.write("\nInterrupted.\n")
        sys.exit(130)
    except (RuntimeError, ValueError, OSError) as err:
        sys.exit(f"Error: {err}")

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(FORMATTERS[fmt](result, video), encoding="utf-8")

    if not result.segments:
        hint = " (try --no-vad if the audio is very quiet)" if not args.no_vad else ""
        sys.stderr.write(f"Warning: no speech detected{hint}.\n")

    if not args.quiet:
        lang_info = (
            f"{result.language} ({result.language_probability:.0%})"
            if result.language
            else "unknown"
        )
        seg_label = "segment" if len(result.segments) == 1 else "segments"
        print(f"Model:  {result.model} ({result.device}, {result.compute_type}) | Language: {lang_info}")
        print(
            f"Done:   {len(result.segments):,} {seg_label} in {fmt_hms(result.wall_time)} "
            f"({result.realtime_factor:.1f}x realtime)"
        )
        if screen_info is not None:
            n_lines = sum(len(s.lines) for s in screen_info.texts)
            print(
                f"Screen: {screen_info.frames_scanned:,} frames scanned, "
                f"{len(screen_info.texts):,} with new text ({n_lines:,} lines) "
                f"in {fmt_hms(screen_info.wall_time)}"
            )
        print(f"Output: {out}")


if __name__ == "__main__":
    main()
