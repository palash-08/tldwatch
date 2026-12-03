"""Unit tests for tldwatch CLI, progress bar, audio extraction, and formatters."""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tldwatch import cli
from tldwatch.audio import extract_wav, load_wav_float32, probe_duration
from tldwatch.formatters import FORMATTERS
from tldwatch.progress import ProgressBar, fmt_eta, fmt_hms, format_size
from tldwatch.transcribe import Segment, TranscriptResult, resolve_device


class _FakeTty(io.StringIO):
    encoding = "utf-8"

    def isatty(self) -> bool:
        return True


class _FakeAsciiTty(io.StringIO):
    encoding = "ascii"

    def isatty(self) -> bool:
        return True


class ProgressBarTests(unittest.TestCase):
    def test_format_helpers(self) -> None:
        self.assertEqual(fmt_hms(0), "0:00:00")
        self.assertEqual(fmt_hms(3723.9), "1:02:03")
        self.assertEqual(fmt_hms(-5), "0:00:00")
        self.assertEqual(fmt_eta(65), "1:05")
        self.assertEqual(fmt_eta(3661), "1:01:01")
        self.assertEqual(format_size(512), "512 B")
        self.assertEqual(format_size(4096), "4 KB")
        self.assertEqual(format_size(5 * 1024 * 1024), "5.0 MB")

    def test_determinate_bar_clamped_and_monotonic(self) -> None:
        buf = _FakeTty()
        with mock.patch.dict(os.environ, {"NO_COLOR": "1"}):
            with ProgressBar("Transcribing", total=100.0, stream=buf, min_interval=0.0) as bar:
                bar.update(50.0)
                bar.update(20.0)  # must not move backwards
                self.assertEqual(bar._done, 50.0)
                bar.update(150.0)  # must clamp to total
                self.assertEqual(bar._done, 100.0)
        text = buf.getvalue()
        self.assertIn("  0.0%", text)
        self.assertIn(" 50.0%", text)
        self.assertIn("100.0%", text)
        self.assertIn("█", text)
        self.assertTrue(text.endswith("\n"))

    def test_ascii_fallback_and_non_tty_silence(self) -> None:
        ascii_tty = _FakeAsciiTty()
        with mock.patch.dict(os.environ, {"NO_COLOR": "1"}):
            with ProgressBar("Extracting", total=10.0, stream=ascii_tty, min_interval=0.0) as bar:
                bar.update(5.0)
        self.assertIn("[#", ascii_tty.getvalue())

        non_tty = io.StringIO()
        with ProgressBar("Extracting", total=10.0, stream=non_tty, min_interval=0.0) as bar:
            bar.update(5.0)
        self.assertEqual(non_tty.getvalue(), "")

    def test_spinner_mode_when_total_unknown(self) -> None:
        buf = _FakeTty()
        with mock.patch.dict(os.environ, {"NO_COLOR": "1"}):
            with ProgressBar("Extracting", total=None, stream=buf, min_interval=0.0) as bar:
                bar.update(3.0)
        self.assertIn("✓", buf.getvalue())


class CliTests(unittest.TestCase):
    def test_no_args_prints_grouped_help_and_exits_2(self) -> None:
        err = io.StringIO()
        with mock.patch.object(sys, "stderr", err):
            with self.assertRaises(SystemExit) as ctx:
                cli.main([])
        self.assertEqual(ctx.exception.code, 2)
        help_text = err.getvalue()
        self.assertIn("Usage:\n  tldw <video> [options]", help_text)
        for heading in ("Arguments:", "Output:", "Model & Device:", "Transcription:", "General:", "Examples:"):
            self.assertIn(heading, help_text)
        self.assertNotIn("-f {json,md,txt}, --format", help_text)

    def test_beam_size_validation(self) -> None:
        parser = cli.build_parser()
        err = io.StringIO()
        with mock.patch.object(sys, "stderr", err):
            with self.assertRaises(SystemExit) as ctx:
                parser.parse_args(["lecture.mp4", "--beam-size", "0"])
        self.assertEqual(ctx.exception.code, 2)
        self.assertIn("must be >= 1", err.getvalue())

    def test_resolve_output_path_infers_format_and_handles_directories(self) -> None:
        video = Path("/tmp/lecture.mp4")

        out, fmt = cli.resolve_output_path(video, None, None)
        self.assertEqual((out, fmt), (Path("/tmp/lecture.txt"), "txt"))

        out, fmt = cli.resolve_output_path(video, Path("/tmp/notes.md"), None)
        self.assertEqual((out, fmt), (Path("/tmp/notes.md").resolve(), "md"))

        out, fmt = cli.resolve_output_path(video, Path("/tmp/notes.md"), "json")
        self.assertEqual((out, fmt), (Path("/tmp/notes.md").resolve(), "json"))

        out, fmt = cli.resolve_output_path(video, "/tmp/out_dir/", "md")
        self.assertEqual((out, fmt), (Path("/tmp/out_dir/lecture.md").resolve(), "md"))

        out, fmt = cli.resolve_output_path(video, "/tmp/notes.md/", None)
        self.assertEqual((out, fmt), (Path("/tmp/notes.md/lecture.txt").resolve(), "txt"))

        with tempfile.TemporaryDirectory() as tmp:
            out, fmt = cli.resolve_output_path(video, Path(tmp), None)
            self.assertEqual((out, fmt), (Path(tmp).resolve() / "lecture.txt", "txt"))

    def test_end_to_end_cli_pipeline_with_mock_whisper(self) -> None:
        class FakeSeg:
            def __init__(self, start: float, end: float, text: str) -> None:
                self.start, self.end, self.text = start, end, text

        class FakeInfo:
            language = "en"
            language_probability = 0.98
            duration_after_vad = 1.2

        class FakeWhisperModel:
            def __init__(self, *args, **kwargs) -> None:
                pass

            def transcribe(self, audio, **kwargs):
                return iter([FakeSeg(0.1, 1.2, "Welcome to lecture one.")]), FakeInfo()

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            video = tmp_dir / "lecture.mp4"
            subprocess.run(
                [
                    "ffmpeg", "-y", "-loglevel", "error",
                    "-f", "lavfi", "-i", "testsrc=duration=1.5:size=160x120",
                    "-f", "lavfi", "-i", "sine=frequency=440:duration=1.5",
                    "-c:v", "libx264", "-c:a", "aac", str(video),
                ],
                check=True,
            )

            out_file = tmp_dir / "notes.md"
            stdout_buf, stderr_buf = _FakeTty(), _FakeTty()
            with (
                mock.patch.dict(os.environ, {"NO_COLOR": "1"}),
                mock.patch("faster_whisper.WhisperModel", FakeWhisperModel),
                mock.patch("tldwatch.transcribe.resolve_device", return_value=("cpu", "int8")),
                mock.patch("tldwatch.cli.resolve_device", return_value=("cpu", "int8")),
                mock.patch.object(sys, "stdout", stdout_buf),
                mock.patch.object(sys, "stderr", stderr_buf),
            ):
                cli.main([str(video), "-o", str(out_file)])

            self.assertTrue(out_file.is_file())
            md = out_file.read_text(encoding="utf-8")
            self.assertIn("# lecture", md)
            self.assertIn("Welcome to lecture one.", md)
            self.assertIn("Extracting", stderr_buf.getvalue())
            self.assertIn("Transcribing", stderr_buf.getvalue())
            self.assertIn("100.0%", stderr_buf.getvalue())
            self.assertIn("Language: en (98%)", stdout_buf.getvalue())

            # Verify --quiet suppresses stdout and stderr chatter
            quiet_out = tmp_dir / "quiet.txt"
            q_stdout, q_stderr = _FakeTty(), _FakeTty()
            with (
                mock.patch("faster_whisper.WhisperModel", FakeWhisperModel),
                mock.patch("tldwatch.transcribe.resolve_device", return_value=("cpu", "int8")),
                mock.patch("tldwatch.cli.resolve_device", return_value=("cpu", "int8")),
                mock.patch.object(sys, "stdout", q_stdout),
                mock.patch.object(sys, "stderr", q_stderr),
            ):
                cli.main([str(video), "-o", str(quiet_out), "-q"])
            self.assertTrue(quiet_out.is_file())
            self.assertEqual(q_stdout.getvalue(), "")
            self.assertEqual(q_stderr.getvalue(), "")

    def test_resolve_device_rejects_cpu_float16(self) -> None:
        with self.assertRaises(ValueError):
            resolve_device("cpu", "float16")


class AudioAndFormatterTests(unittest.TestCase):
    def test_extract_wav_reports_progress_and_loads_float32(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            src_m4a = tmp_dir / "tone.m4a"
            wav_out = tmp_dir / "audio.wav"
            subprocess.run(
                [
                    "ffmpeg", "-y", "-loglevel", "error",
                    "-f", "lavfi", "-i", "sine=frequency=440:duration=1.5",
                    "-c:a", "aac", str(src_m4a),
                ],
                check=True,
            )

            duration = probe_duration(src_m4a)
            self.assertIsNotNone(duration)
            assert duration is not None
            self.assertGreater(duration, 1.0)

            updates: list[float] = []
            extract_wav(src_m4a, wav_out, on_progress=updates.append)
            self.assertTrue(updates)
            samples = load_wav_float32(wav_out)
            self.assertGreater(len(samples), 16_000)

    def test_extract_wav_no_audio_stream_raises_clean_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            silent_mp4 = tmp_dir / "video_only.mp4"
            subprocess.run(
                [
                    "ffmpeg", "-y", "-loglevel", "error",
                    "-f", "lavfi", "-i", "testsrc=duration=1:size=160x120",
                    "-c:v", "libx264", "-an", str(silent_mp4),
                ],
                check=True,
            )
            with self.assertRaises(RuntimeError) as ctx:
                extract_wav(silent_mp4, tmp_dir / "out.wav")
            self.assertIn("No audio stream found", str(ctx.exception))

    def test_formatters(self) -> None:
        res = TranscriptResult(
            segments=[Segment(1.0, 4.5, "Hello world")],
            audio_duration=5.0,
            speech_duration=3.5,
            wall_time=0.5,
            model="large-v3",
            device="cuda",
            compute_type="float16",
            language="en",
            language_probability=0.99,
        )
        src = Path("/tmp/lecture.mp4")
        self.assertEqual(FORMATTERS["txt"](res, src), "[0:00:01] Hello world\n")
        self.assertIn("# lecture", FORMATTERS["md"](res, src))
        payload = json.loads(FORMATTERS["json"](res, src))
        self.assertEqual(payload["language"], "en")
        self.assertEqual(len(payload["segments"]), 1)

        empty = TranscriptResult()
        self.assertEqual(FORMATTERS["txt"](empty, src), "")


if __name__ == "__main__":
    unittest.main()
