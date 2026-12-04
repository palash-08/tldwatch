"""Pull keyframes out of a video with ffmpeg scene detection.

A lecture rarely changes the whole screen: slides flip, the editor scrolls, a
new tab opens. ffmpeg can score how different each frame is from the one
before it (`scene`, 0..1); we keep the frames above a threshold. A timed
fallback also keeps a frame every `FALLBACK_SECONDS`, so slow changes (typing
code line by line) are still sampled.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

OCR_SCALE = 3            # upscale frames 3x: lecture video text is small
FALLBACK_SECONDS = 30    # keep a frame at least this often
# Most lecture recordings have a menu bar at the top and a dock or
# meeting controls at the bottom. Cropping them before OCR removes a
# lot of repeated chrome (clock, tabs, tips) without touching slide or
# editor text, which almost always sits in the middle of the frame.
CROP_TOP = 0.08
CROP_BOTTOM = 0.10
_PTS_RE = re.compile(r"pts_time:(\d+(?:\.\d+)?)")


@dataclass
class Frame:
    time: float   # seconds into the video
    path: Path    # grayscale, upscaled .pgm image


def extract_keyframes(
    video: Path,
    out_dir: Path,
    *,
    threshold: float = 0.3,
    on_progress: Callable[[float], None] | None = None,
) -> list[Frame]:
    """Write scene-change keyframes to `out_dir` and return them in order."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg not found on PATH. Install ffmpeg first.")

    # select: the first frame, any scene change, or FALLBACK_SECONDS since the
    #         last kept frame. Then upscale and convert to gray for OCR.
    # showinfo: prints each kept frame's timestamp on stderr.
    vf = (
        f"select='isnan(prev_selected_t)+gt(scene,{threshold})"
        f"+gte(t-prev_selected_t,{FALLBACK_SECONDS})',"
        f"crop=iw:ih*{1-CROP_TOP-CROP_BOTTOM}:0:ih*{CROP_TOP},"
        f"scale=iw*{OCR_SCALE}:-2:flags=lanczos,format=gray,showinfo"
    )
    cmd = [
        ffmpeg, "-y", "-hide_banner", "-nostats",
        "-loglevel", "info",     # showinfo only prints at info level
        "-progress", "pipe:1",
        "-i", str(video),
        "-an", "-sn",            # video only
        "-vf", vf,
        "-fps_mode", "vfr",      # write only the selected frames
        str(out_dir / "frame_%05d.pgm"),
    ]
    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1
    )

    times: list[float] = []
    errors: list[str] = []

    def read_stderr() -> None:
        assert proc.stderr is not None
        for line in proc.stderr:
            match = _PTS_RE.search(line)
            if match:
                times.append(float(match.group(1)))
            elif "error" in line.lower():
                errors.append(line.strip())

    reader = threading.Thread(target=read_stderr, daemon=True)
    reader.start()
    try:
        assert proc.stdout is not None
        for line in proc.stdout:
            if on_progress is not None and line.startswith("out_time_us="):
                try:
                    on_progress(max(0.0, int(line.split("=", 1)[1]) / 1_000_000))
                except ValueError:
                    pass
        returncode = proc.wait()
    except BaseException:
        proc.kill()
        proc.wait()
        raise
    finally:
        reader.join(timeout=5)

    if returncode != 0:
        raise RuntimeError("ffmpeg frame extraction failed:\n" + "\n".join(errors[-5:]))

    paths = sorted(out_dir.glob("frame_*.pgm"))
    # Frame N of the output is the Nth timestamp showinfo printed.
    return [Frame(t, p) for t, p in zip(times, paths)]
