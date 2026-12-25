"""ctypes wrapper around C++20 ``libbitmask`` with NumPy/Python fallback."""

from __future__ import annotations

import ctypes
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

_NEG_INF = np.float32(-np.inf)
_LIB: ctypes.CDLL | None = None
_LIB_SEARCHED = False


def bitmask_words(vocab_size: int) -> int:
    """Return the number of packed uint64 words needed for ``vocab_size`` tokens."""
    if vocab_size < 0:
        raise ValueError("vocab_size must be non-negative")
    return (vocab_size + 63) // 64


def _candidate_library_paths() -> list[Path]:
    ext = "dylib" if sys.platform == "darwin" else "so"
    name = f"libbitmask.{ext}"
    repo_root = Path(__file__).resolve().parents[2]
    return [
        Path.cwd() / "build" / name,
        repo_root / "build" / name,
    ]


def _load_library() -> ctypes.CDLL | None:
    global _LIB, _LIB_SEARCHED
    if _LIB_SEARCHED:
        return _LIB
    _LIB_SEARCHED = True

    for path in _candidate_library_paths():
        if path.is_file():
            try:
                lib = ctypes.CDLL(str(path))
            except OSError:
                continue
            lib.mx_bitmask_words.argtypes = [ctypes.c_size_t]
            lib.mx_bitmask_words.restype = ctypes.c_size_t
            lib.mx_has_neon.argtypes = []
            lib.mx_has_neon.restype = ctypes.c_int
            lib.mx_kernel_variant.argtypes = []
            lib.mx_kernel_variant.restype = ctypes.c_char_p
            lib.mx_apply_bitmask_f32.argtypes = [
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_uint64),
                ctypes.c_size_t,
            ]
            lib.mx_apply_bitmask_f32.restype = ctypes.c_int
            lib.mx_apply_bitmask_batch_f32.argtypes = [
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_uint64),
                ctypes.c_size_t,
                ctypes.c_size_t,
                ctypes.c_size_t,
            ]
            lib.mx_apply_bitmask_batch_f32.restype = ctypes.c_int
            _LIB = lib
            return lib
    return None


def has_native_kernel() -> bool:
    """Return True if the compiled C++20 ``libbitmask`` shared library is loaded."""
    return _load_library() is not None


def kernel_variant() -> str:
    """Return active native kernel identifier, or ``numpy-fallback``."""
    lib = _load_library()
    if lib is None:
        return "numpy-fallback"
    raw: bytes | None = lib.mx_kernel_variant()
    return raw.decode("ascii") if raw is not None else "unknown"


def pack_allowed_ids(allowed_ids: Iterable[int], vocab_size: int) -> NDArray[np.uint64]:
    """Pack an iterable of allowed token IDs into a LSB-first uint64 bitmask."""
    words = np.zeros(bitmask_words(vocab_size), dtype=np.uint64)
    for tid in allowed_ids:
        if 0 <= tid < vocab_size:
            words[tid >> 6] |= np.uint64(1) << np.uint64(tid & 63)
    return words


def unpack_allowed_ids(bitmask: NDArray[np.uint64], vocab_size: int) -> list[int]:
    """Return sorted list of allowed token IDs encoded in ``bitmask``."""
    if vocab_size == 0:
        return []
    raw_bytes = bitmask.view(np.uint8)
    bits = np.unpackbits(raw_bytes, bitorder="little")[:vocab_size]
    indices: NDArray[np.intp] = np.flatnonzero(bits)
    return [int(i) for i in indices]


def apply_bitmask_numpy(
    logits: NDArray[np.float32],
    bitmask: NDArray[np.uint64],
) -> NDArray[np.float32]:
    """Apply a packed uint64 bitmask in-place using NumPy ``unpackbits``."""
    vocab_size = int(logits.shape[0])
    if vocab_size == 0:
        return logits
    needed = bitmask_words(vocab_size)
    if bitmask.shape[0] < needed:
        raise ValueError(f"bitmask too short: got {bitmask.shape[0]}, need {needed}")
    raw_bytes = bitmask[:needed].view(np.uint8)
    allowed = np.unpackbits(raw_bytes, bitorder="little")[:vocab_size].astype(bool)
    logits[~allowed] = _NEG_INF
    return logits


def apply_bitmask_python(
    logits: NDArray[np.float32],
    bitmask: NDArray[np.uint64],
) -> NDArray[np.float32]:
    """Apply a packed uint64 bitmask in-place using a pure-Python loop (baseline)."""
    vocab_size = int(logits.shape[0])
    if vocab_size == 0:
        return logits
    needed = bitmask_words(vocab_size)
    if bitmask.shape[0] < needed:
        raise ValueError(f"bitmask too short: got {bitmask.shape[0]}, need {needed}")
    neg_inf = float("-inf")
    mask_list = [int(w) for w in bitmask[:needed]]
    for i in range(vocab_size):
        if ((mask_list[i >> 6] >> (i & 63)) & 1) == 0:
            logits[i] = neg_inf
    return logits


def apply_bitmask_f32(
    logits: NDArray[np.float32],
    bitmask: NDArray[np.uint64],
    *,
    force_python_fallback: bool = False,
) -> NDArray[np.float32]:
    """Apply a packed uint64 bitmask in-place to contiguous float32 logits.

    Uses the C++20 shared library when available, otherwise falls back to NumPy.
    """
    if logits.dtype != np.float32 or not logits.flags.c_contiguous:
        raise TypeError("logits must be a C-contiguous float32 numpy array")
    if bitmask.dtype != np.uint64 or not bitmask.flags.c_contiguous:
        raise TypeError("bitmask must be a C-contiguous uint64 numpy array")
    vocab_size = int(logits.shape[0])
    if vocab_size == 0:
        return logits
    needed = bitmask_words(vocab_size)
    if bitmask.shape[0] < needed:
        raise ValueError(f"bitmask too short: got {bitmask.shape[0]}, need {needed}")

    if not force_python_fallback:
        lib: Any = _load_library()
        if lib is not None:
            logits_ptr = logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            mask_ptr = bitmask.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64))
            rc = int(lib.mx_apply_bitmask_f32(logits_ptr, mask_ptr, ctypes.c_size_t(vocab_size)))
            if rc != 0:
                raise RuntimeError(f"mx_apply_bitmask_f32 failed with status {rc}")
            return logits

    return apply_bitmask_numpy(logits, bitmask)


def apply_bitmask_batch_f32(
    logits: NDArray[np.float32],
    bitmask: NDArray[np.uint64],
    *,
    force_python_fallback: bool = False,
) -> NDArray[np.float32]:
    """Apply a 2D packed bitmask ``[B, W]`` in-place to logits ``[B, V]``."""
    if logits.ndim != 2 or logits.dtype != np.float32 or not logits.flags.c_contiguous:
        raise TypeError("logits must be a 2D C-contiguous float32 numpy array")
    if bitmask.ndim != 2 or bitmask.dtype != np.uint64 or not bitmask.flags.c_contiguous:
        raise TypeError("bitmask must be a 2D C-contiguous uint64 numpy array")
    batch_size, vocab_size = int(logits.shape[0]), int(logits.shape[1])
    if bitmask.shape[0] != batch_size:
        raise ValueError("bitmask batch dimension must match logits batch dimension")
    words = int(bitmask.shape[1])
    if words < bitmask_words(vocab_size):
        raise ValueError("bitmask word width too small for vocab_size")
    if batch_size == 0 or vocab_size == 0:
        return logits

    if not force_python_fallback:
        lib = _load_library()
        if lib is not None:
            logits_ptr = logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            mask_ptr = bitmask.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64))
            rc = int(
                lib.mx_apply_bitmask_batch_f32(
                    logits_ptr,
                    mask_ptr,
                    ctypes.c_size_t(batch_size),
                    ctypes.c_size_t(vocab_size),
                    ctypes.c_size_t(words),
                )
            )
            if rc != 0:
                raise RuntimeError(f"mx_apply_bitmask_batch_f32 failed with status {rc}")
            return logits

    for b in range(batch_size):
        apply_bitmask_numpy(logits[b], bitmask[b])
    return logits
