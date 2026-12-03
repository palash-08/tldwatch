"""Make NVIDIA's CUDA libraries loadable before CTranslate2 needs them.

CTranslate2 (the engine under faster-whisper) dlopen()s `libcublas.so.12` and
`libcudnn.so.9` by name. If they live in a Python wheel (pip's
`nvidia-cublas-cu12` / `nvidia-cudnn-cu12`) the dynamic linker can't see them.

Trick: load them ourselves by full path with RTLD_GLOBAL *before* importing
ctranslate2. Once a library with that soname is already loaded in the process,
later dlopen("libcublas.so.12") calls are satisfied by it. No LD_LIBRARY_PATH
and no re-exec needed.
"""

from __future__ import annotations

import ctypes
import glob
import site
import sys
from pathlib import Path

# Libraries we need, in load order (cudnn depends on cublas).
REQUIRED_LIBS = ("libcublas.so.12", "libcudnn.so.9")

# Fallback: an older venv that already has the wheels downloaded.
PILOT_VENV_GLOB = str(
    Path.home() / "tldwatch-pilot/.venv/lib/python*/site-packages/nvidia/*/lib"
)


def _site_packages_dirs() -> list[Path]:
    dirs = [Path(p) for p in site.getsitepackages()]
    dirs += [Path(p) for p in sys.path if p.endswith("site-packages")]
    return dirs


def _candidate_dirs() -> list[Path]:
    """Folders that might contain the CUDA libs, most specific first."""
    found: list[Path] = []
    for sp in _site_packages_dirs():
        found += [Path(p) for p in glob.glob(str(sp / "nvidia" / "*" / "lib"))]
    found += [Path(p) for p in glob.glob(PILOT_VENV_GLOB)]
    return found


def _load(soname: str) -> bool:
    """Try the system linker first, then each candidate folder."""
    try:
        ctypes.CDLL(soname, mode=ctypes.RTLD_GLOBAL)
        return True
    except OSError:
        pass
    for folder in _candidate_dirs():
        lib = folder / soname
        if lib.exists():
            try:
                ctypes.CDLL(str(lib), mode=ctypes.RTLD_GLOBAL)
                return True
            except OSError:
                continue
    return False


def ensure_cuda_libs() -> bool:
    """Return True if all CUDA runtime libs are loaded and usable."""
    return all(_load(name) for name in REQUIRED_LIBS)


def cuda_available() -> bool:
    """True if the libs load AND CTranslate2 sees a GPU."""
    if not ensure_cuda_libs():
        return False
    try:
        import ctranslate2  # imported late on purpose, after the libs are loaded

        return ctranslate2.get_cuda_device_count() > 0
    except (RuntimeError, OSError):
        return False
