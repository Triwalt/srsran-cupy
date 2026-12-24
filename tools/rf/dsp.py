"""Pure NumPy + optional CuPy-accelerated DSP primitives matching SciPy 1.11.4.

No SciPy dependency is imported at runtime. CuPy is imported lazily only when
explicitly requested (``backend="cupy"``), when an input is already a CuPy
array, or when ``backend="auto"`` observes ``srsran_cupy.common.backend.GPU``.
"""

from __future__ import annotations

import math
import operator
import os
import sys
from typing import Any, Sequence

import numpy as np

__all__ = [
    "correlate",
    "firwin",
    "oaconvolve",
    "resample_poly",
    "resample_poly_metadata",
    "resolve_dsp_backend",
    "search_bandpass_metadata",
]

_VALID_MODES = ("full", "same", "valid")
_PADTYPE_BG_FUNCS = {
    "mean": "mean",
    "median": "median",
    "minimum": "amin",
    "maximum": "amax",
}
_PADTYPE_NP_MODES = ("constant", "edge", "wrap", "symmetric", "reflect")


def _is_cupy_array(obj: Any) -> bool:
    return obj is not None and type(obj).__module__.startswith("cupy")


def _import_cupy() -> Any:
    """Lazily import CuPy and verify at least one CUDA device is visible."""
    try:
        import cupy as cp

        if not cp.cuda.runtime.getDeviceCount():
            raise RuntimeError("No CUDA device")
        return cp
    except (ImportError, OSError, RuntimeError) as exc:
        raise RuntimeError("CuPy was requested but is unavailable") from exc


def resolve_dsp_backend(backend: str = "auto", *, array: Any = None) -> str:
    """Resolve execution backend to ``"numpy"`` or ``"cupy"``.

    - ``"numpy"`` always returns ``"numpy"`` and never imports CuPy.
    - ``"cupy"`` verifies CuPy + CUDA device availability or raises
      ``RuntimeError("CuPy was requested but is unavailable")``.
    - ``"auto"`` uses ``"cupy"`` if ``array`` is a CuPy array or if
      ``srsran_cupy.common.backend.GPU`` is True (without forcing a CuPy import
      when ``SRSRAN_CUPY_BACKEND == "numpy"``); otherwise returns ``"numpy"``.
    """
    if not isinstance(backend, str):
        raise ValueError("backend must be 'auto', 'numpy', or 'cupy'")
    req = backend.strip().lower()
    if req not in ("auto", "numpy", "cupy"):
        raise ValueError(f"backend must be 'auto', 'numpy', or 'cupy', got {backend!r}")
    if req == "numpy":
        return "numpy"
    if req == "cupy":
        _import_cupy()
        return "cupy"
    # req == "auto"
    if _is_cupy_array(array):
        _import_cupy()
        return "cupy"
    env_req = os.environ.get("SRSRAN_CUPY_BACKEND", "auto").strip().lower()
    if env_req == "numpy":
        return "numpy"
    if env_req == "cupy":
        _import_cupy()
        return "cupy"
    mod = sys.modules.get("srsran_cupy.common.backend")
    if mod is not None:
        return "cupy" if bool(getattr(mod, "GPU", False)) else "numpy"
    try:
        from srsran_cupy.common import backend as common_backend
    except (ImportError, OSError):
        return "numpy"
    except RuntimeError:
        if env_req == "cupy":
            raise
        return "numpy"
    return "cupy" if bool(getattr(common_backend, "GPU", False)) else "numpy"


def _resolve_inputs_backend(
    backend: str,
    *arrays: Any,
) -> tuple[str, Any, bool]:
    """Return ``(resolved_name, xp_module, return_cupy)`` for given inputs."""
    any_cupy = any(_is_cupy_array(a) for a in arrays)
    probe = next((a for a in arrays if _is_cupy_array(a)), None)
    name = resolve_dsp_backend(backend, array=probe)
    if name == "cupy":
        return "cupy", _import_cupy(), any_cupy
    return "numpy", np, False


def _to_xp(arr: Any, xp: Any, dtype: Any | None = None) -> Any:
    """Convert array-like to module ``xp`` without unnecessary copies."""
    if xp is np:
        if _is_cupy_array(arr):
            out = arr.get()
        else:
            out = np.asarray(arr)
        if dtype is not None and out.dtype != dtype:
            out = out.astype(dtype, copy=False)
        return out
    out = xp.asarray(arr)
    if dtype is not None and out.dtype != dtype:
        out = out.astype(dtype, copy=False)
    return out


def _maybe_to_host(arr: Any, return_cupy: bool) -> Any:
    if not return_cupy and _is_cupy_array(arr):
        return arr.get()
    return arr


def _symmetric_window(window: Any, numtaps: int) -> np.ndarray:
    """Compute a symmetric (``fftbins=False``) window matching SciPy."""
    if isinstance(window, str):
        wname = window.lower()
        if wname == "hamming":
            return np.hamming(numtaps).astype(np.float64, copy=False)
        if wname in ("hann", "hanning"):
            return np.hanning(numtaps).astype(np.float64, copy=False)
        if wname in ("boxcar", "rectangular"):
            return np.ones(numtaps, dtype=np.float64)
        raise ValueError(f"Unsupported window name: {window!r}")
    if isinstance(window, tuple) and len(window) == 2 and isinstance(window[0], str):
        wname = window[0].lower()
        if wname == "kaiser":
            return np.kaiser(numtaps, float(window[1])).astype(np.float64, copy=False)
        raise ValueError(f"Unsupported window specification: {window!r}")
    raise ValueError(f"Unsupported window specification: {window!r}")


def firwin(
    numtaps: int,
    cutoff: float | Sequence[float] | np.ndarray,
    *,
    window: str | tuple[str, float] = "hamming",
    pass_zero: bool | str = True,
    scale: bool = True,
    fs: float = 2.0,
) -> np.ndarray:
    """Design a linear-phase FIR filter via window method (matches SciPy 1.11.4)."""
    if isinstance(numtaps, bool) or numtaps != int(numtaps) or int(numtaps) < 1:
        raise ValueError(f"numtaps must be a positive integer, got {numtaps!r}")
    numtaps = int(numtaps)

    fs_val = float(fs)
    if fs_val <= 0.0 or not math.isfinite(fs_val):
        raise ValueError(f"fs must be positive and finite, got {fs!r}")
    nyq = 0.5 * fs_val

    cutoff_arr = np.atleast_1d(np.asarray(cutoff, dtype=np.float64)) / nyq
    if cutoff_arr.ndim > 1:
        raise ValueError("The cutoff argument must be at most one-dimensional.")
    if cutoff_arr.size == 0:
        raise ValueError("At least one cutoff frequency must be given.")
    if not np.all(np.isfinite(cutoff_arr)):
        raise ValueError("cutoff frequencies must be finite.")
    if cutoff_arr.min() <= 0.0 or cutoff_arr.max() >= 1.0:
        raise ValueError(
            "Invalid cutoff frequency: frequencies must be greater than 0 and less than fs/2."
        )
    if np.any(np.diff(cutoff_arr) <= 0.0):
        raise ValueError("Invalid cutoff frequencies: the frequencies must be strictly increasing.")

    if isinstance(pass_zero, str):
        if pass_zero in ("bandstop", "lowpass"):
            if pass_zero == "lowpass" and cutoff_arr.size != 1:
                raise ValueError(
                    f"cutoff must have one element if pass_zero=='lowpass', got {cutoff_arr.shape}"
                )
            if pass_zero == "bandstop" and cutoff_arr.size <= 1:
                raise ValueError(
                    f"cutoff must have at least two elements if pass_zero=='bandstop', got {cutoff_arr.shape}"
                )
            pass_zero_bool = True
        elif pass_zero in ("bandpass", "highpass"):
            if pass_zero == "highpass" and cutoff_arr.size != 1:
                raise ValueError(
                    f"cutoff must have one element if pass_zero=='highpass', got {cutoff_arr.shape}"
                )
            if pass_zero == "bandpass" and cutoff_arr.size <= 1:
                raise ValueError(
                    f"cutoff must have at least two elements if pass_zero=='bandpass', got {cutoff_arr.shape}"
                )
            pass_zero_bool = False
        else:
            raise ValueError(
                "pass_zero must be True, False, 'bandpass', 'lowpass', 'highpass', or 'bandstop'"
            )
    else:
        pass_zero_bool = bool(operator.index(pass_zero))

    pass_nyquist = bool(cutoff_arr.size & 1) ^ pass_zero_bool
    if pass_nyquist and numtaps % 2 == 0:
        raise ValueError(
            "A filter with an even number of coefficients must have zero response at the Nyquist frequency."
        )

    edges = np.hstack(([0.0] * pass_zero_bool, cutoff_arr, [1.0] * pass_nyquist))
    bands = edges.reshape(-1, 2)

    alpha = 0.5 * (numtaps - 1)
    m = np.arange(0, numtaps, dtype=np.float64) - alpha
    h = np.zeros(numtaps, dtype=np.float64)
    for left, right in bands:
        h += right * np.sinc(right * m)
        h -= left * np.sinc(left * m)

    win = _symmetric_window(window, numtaps)
    h *= win

    if scale:
        left, right = bands[0]
        if left == 0.0:
            scale_frequency = 0.0
        elif right == 1.0:
            scale_frequency = 1.0
        else:
            scale_frequency = 0.5 * (left + right)
        c = np.cos(np.pi * m * scale_frequency)
        s = float(np.sum(h * c))
        h /= s

    return h


def _next_fast_len(target: int) -> int:
    """Smallest 5-smooth integer ``2^a * 3^b * 5^c >= target``."""
    if target <= 1:
        return 1
    best = 1 << (target - 1).bit_length()
    p5 = 1
    while p5 < best:
        p3 = p5
        while p3 < best:
            # Find smallest p2 >= target / p3
            rem = (target + p3 - 1) // p3
            p2 = 1 if rem <= 1 else 1 << (rem - 1).bit_length()
            cand = p3 * p2
            if cand < best:
                best = cand
            if cand == target:
                return target
            p3 *= 3
        p5 *= 5
    return best


def _lambertw_m1(y: float) -> float:
    """Real lower branch W_{-1}(y) for ``-1/e < y < 0`` via Halley iteration."""
    if y >= 0.0 or y <= -1.0 / math.e:
        raise ValueError(f"y out of domain (-1/e, 0): {y}")
    ln_neg_y = math.log(-y)
    w = ln_neg_y - math.log(-ln_neg_y)
    for _ in range(32):
        ew = math.exp(w)
        f = w * ew - y
        wp1 = w + 1.0
        denom = ew * wp1 - (w + 2.0) * f / (2.0 * wp1)
        delta = f / denom
        w -= delta
        if abs(delta) <= 1e-15 * max(1.0, abs(w)):
            break
    return w


def _calc_oa_lens(s1: int, s2: int) -> tuple[int, int | None, int, int]:
    """Compute optimal overlap-add block length matching SciPy 1.11.4."""
    fallback = (s1 + s2 - 1, None, s1, s2)
    if s1 == s2 or s1 == 1 or s2 == 1:
        return fallback
    if s2 > s1:
        s1, s2 = s2, s1
        swapped = True
    else:
        swapped = False
    if s2 >= s1 / 2.0:
        return fallback
    overlap = s2 - 1
    opt_size = -overlap * _lambertw_m1(-1.0 / (2.0 * math.e * overlap))
    block_size = _next_fast_len(math.ceil(opt_size))
    if block_size >= s1:
        return fallback
    if not swapped:
        in1_step = block_size - s2 + 1
        in2_step = s2
    else:
        in1_step = s2
        in2_step = block_size - s2 + 1
    return block_size, overlap, in1_step, in2_step


def _normalize_axes(
    in1_shape: tuple[int, ...],
    in2_shape: tuple[int, ...],
    mode: str,
    axes: int | Sequence[int] | None,
    *,
    sorted_axes: bool,
) -> tuple[list[int], bool]:
    """Validate shapes/axes and return ``(active_axes, swap_inputs)``."""
    if mode not in _VALID_MODES:
        raise ValueError(f"Acceptable mode flags are 'valid', 'same', or 'full', got {mode!r}")
    ndim = len(in1_shape)
    if axes is None:
        norm_axes = list(range(ndim))
    else:
        if isinstance(axes, (int, np.integer)):
            raw_axes = [int(axes)]
        else:
            raw_axes = [int(a) for a in axes]
        if len(raw_axes) == 0:
            raise ValueError("when provided, axes cannot be empty")
        norm_axes = []
        seen: set[int] = set()
        for a in raw_axes:
            if a < -ndim or a >= ndim:
                raise ValueError(f"axis {a} is out of bounds for array of dimension {ndim}")
            a_pos = a % ndim
            if a_pos in seen:
                raise ValueError(f"duplicate value in axes: {a_pos}")
            seen.add(a_pos)
            norm_axes.append(a_pos)

    active_axes = [a for a in norm_axes if in1_shape[a] != 1 and in2_shape[a] != 1]
    if sorted_axes:
        active_axes.sort()

    for a in range(ndim):
        if a not in active_axes:
            if not (in1_shape[a] == in2_shape[a] or in1_shape[a] == 1 or in2_shape[a] == 1):
                raise ValueError(f"incompatible shapes for in1 and in2: {in1_shape} and {in2_shape}")

    swap = False
    if mode == "valid" and active_axes:
        s1_sub = [in1_shape[a] for a in active_axes]
        s2_sub = [in2_shape[a] for a in active_axes]
        s1_smaller = any(a < b for a, b in zip(s1_sub, s2_sub))
        s2_smaller = any(b < a for a, b in zip(s1_sub, s2_sub))
        if s1_smaller and s2_smaller:
            raise ValueError(
                "For 'valid' mode, one must be at least as large as the other in every dimension"
            )
        swap = s1_smaller
    return active_axes, swap


def _centered(arr: Any, newshape: Sequence[int]) -> Any:
    slices = []
    for curr, new in zip(arr.shape, newshape):
        start = (curr - new) // 2
        slices.append(slice(start, start + new))
    return arr[tuple(slices)]


def _apply_conv_mode(
    ret: Any,
    s1: tuple[int, ...],
    s2: tuple[int, ...],
    mode: str,
    axes: Sequence[int],
) -> Any:
    if mode == "full":
        return ret.copy()
    if mode == "same":
        return _centered(ret, s1).copy()
    shape_valid = [ret.shape[a] if a not in axes else s1[a] - s2[a] + 1 for a in range(ret.ndim)]
    return _centered(ret, shape_valid).copy()


def _freq_domain_conv_xp(
    in1: Any,
    in2: Any,
    axes: Sequence[int],
    shape: Sequence[int],
    xp: Any,
    out_dtype: np.dtype[Any],
    *,
    calc_fast_len: bool,
) -> Any:
    if not axes:
        return (in1 * in2).astype(out_dtype, copy=False)

    complex_result = np.issubdtype(out_dtype, np.complexfloating)
    if calc_fast_len:
        fshape = [_next_fast_len(shape[a]) for a in axes]
    else:
        fshape = list(shape)

    # Run FFT in float64/complex128 only if out_dtype is float64/complex128;
    # for float32/complex64 keep native precision on GPU or NumPy float64 -> cast.
    if complex_result:
        sp1 = xp.fft.fftn(in1, s=fshape, axes=axes)
        sp2 = xp.fft.fftn(in2, s=fshape, axes=axes)
        ret = xp.fft.ifftn(sp1 * sp2, s=fshape, axes=axes)
    else:
        sp1 = xp.fft.rfftn(in1, s=fshape, axes=axes)
        sp2 = xp.fft.rfftn(in2, s=fshape, axes=axes)
        ret = xp.fft.irfftn(sp1 * sp2, s=fshape, axes=axes)

    if calc_fast_len:
        ret = ret[tuple(slice(sz) for sz in shape)]
    if ret.dtype != out_dtype:
        ret = ret.astype(out_dtype, copy=False)
    return ret


def _fftconvolve_xp(
    in1: Any,
    in2: Any,
    mode: str,
    axes: int | Sequence[int] | None,
    xp: Any,
    out_dtype: np.dtype[Any],
) -> Any:
    active_axes, swap = _normalize_axes(in1.shape, in2.shape, mode, axes, sorted_axes=False)
    if swap:
        in1, in2 = in2, in1
    s1 = in1.shape
    s2 = in2.shape
    shape = [
        max(s1[i], s2[i]) if i not in active_axes else s1[i] + s2[i] - 1
        for i in range(in1.ndim)
    ]
    ret = _freq_domain_conv_xp(
        in1,
        in2,
        active_axes,
        shape,
        xp,
        out_dtype,
        calc_fast_len=True,
    )
    return _apply_conv_mode(ret, s1, s2, mode, active_axes)


def oaconvolve(
    in1: Any,
    in2: Any,
    mode: str = "full",
    axes: int | Sequence[int] | None = None,
    *,
    backend: str = "auto",
) -> Any:
    """Overlap-add FFT convolution matching SciPy 1.11.4 ``scipy.signal.oaconvolve``."""
    _, xp, return_cupy = _resolve_inputs_backend(backend, in1, in2)
    if mode not in _VALID_MODES:
        raise ValueError(f"Acceptable mode flags are 'valid', 'same', or 'full', got {mode!r}")

    in1_dt = np.dtype(in1.dtype) if _is_cupy_array(in1) else np.asarray(in1).dtype
    in2_dt = np.dtype(in2.dtype) if _is_cupy_array(in2) else np.asarray(in2).dtype
    out_dtype = np.result_type(in1_dt, in2_dt, np.float32)

    a1 = _to_xp(in1, xp, out_dtype)
    a2 = _to_xp(in2, xp, out_dtype)

    if a1.ndim == a2.ndim == 0:
        return _maybe_to_host((a1 * a2).astype(out_dtype, copy=False), return_cupy)
    if a1.ndim != a2.ndim:
        raise ValueError("in1 and in2 should have the same dimensionality")
    if a1.size == 0 or a2.size == 0:
        return _maybe_to_host(xp.array([], dtype=out_dtype), return_cupy)
    if a1.shape == a2.shape:
        return _maybe_to_host(
            _fftconvolve_xp(a1, a2, mode, axes, xp, out_dtype),
            return_cupy,
        )

    active_axes, swap = _normalize_axes(a1.shape, a2.shape, mode, axes, sorted_axes=True)
    if swap:
        a1, a2 = a2, a1

    s1 = a1.shape
    s2 = a2.shape
    if not active_axes:
        return _maybe_to_host(
            _apply_conv_mode((a1 * a2).astype(out_dtype, copy=False), s1, s2, mode, active_axes),
            return_cupy,
        )

    shape_final = [
        max(s1[i], s2[i]) if i not in active_axes else s1[i] + s2[i] - 1
        for i in range(a1.ndim)
    ]

    optimal_sizes = [
        (-1, None, s1[i], s2[i]) if i not in active_axes else _calc_oa_lens(s1[i], s2[i])
        for i in range(a1.ndim)
    ]
    block_size, overlaps, in1_step, in2_step = zip(*optimal_sizes)

    if tuple(in1_step) == s1 and tuple(in2_step) == s2:
        return _maybe_to_host(
            _fftconvolve_xp(a1, a2, mode, active_axes, xp, out_dtype),
            return_cupy,
        )

    nsteps1: list[int] = []
    nsteps2: list[int] = []
    pad_size1: list[tuple[int, int]] = []
    pad_size2: list[tuple[int, int]] = []
    for i in range(a1.ndim):
        if i not in active_axes:
            pad_size1.append((0, 0))
            pad_size2.append((0, 0))
            continue
        ov = overlaps[i] or 0
        if s1[i] > in1_step[i]:
            c1 = math.ceil((s1[i] + 1) / in1_step[i])
            if (block_size[i] - ov) * c1 < shape_final[i]:
                c1 += 1
            p1 = c1 * in1_step[i] - s1[i]
        else:
            c1 = 1
            p1 = 0
        if s2[i] > in2_step[i]:
            c2 = math.ceil((s2[i] + 1) / in2_step[i])
            if (block_size[i] - ov) * c2 < shape_final[i]:
                c2 += 1
            p2 = c2 * in2_step[i] - s2[i]
        else:
            c2 = 1
            p2 = 0
        nsteps1.append(c1)
        nsteps2.append(c2)
        pad_size1.append((0, p1))
        pad_size2.append((0, p2))

    if any(p != (0, 0) for p in pad_size1):
        a1 = xp.pad(a1, pad_size1, mode="constant", constant_values=0)
    if any(p != (0, 0) for p in pad_size2):
        a2 = xp.pad(a2, pad_size2, mode="constant", constant_values=0)

    split_axes = [iax + i for i, iax in enumerate(active_axes)]
    fft_axes = [iax + 1 for iax in split_axes]

    reshape_size1 = list(in1_step)
    reshape_size2 = list(in2_step)
    for i, iax in enumerate(split_axes):
        reshape_size1.insert(iax, nsteps1[i])
        reshape_size2.insert(iax, nsteps2[i])

    a1 = a1.reshape(*reshape_size1)
    a2 = a2.reshape(*reshape_size2)

    fft_shape = [block_size[i] for i in active_axes]
    ret = _freq_domain_conv_xp(
        a1,
        a2,
        fft_axes,
        fft_shape,
        xp,
        out_dtype,
        calc_fast_len=False,
    )

    for ax, ax_fft, ax_split in zip(active_axes, fft_axes, split_axes):
        overlap = overlaps[ax]
        if overlap is None or ret.shape[ax_split] <= 1:
            continue
        src_sl = [slice(None)] * ret.ndim
        src_sl[ax_fft] = slice(-overlap, None)
        src_sl[ax_split] = slice(None, -1)
        dst_sl = [slice(None)] * ret.ndim
        dst_sl[ax_fft] = slice(None, overlap)
        dst_sl[ax_split] = slice(1, None)
        ret[tuple(dst_sl)] += ret[tuple(src_sl)]

    # Trim overlap tail along each fft axis before flattening split+fft pairs.
    keep_fft_sl = [slice(None)] * ret.ndim
    for ax, ax_fft in zip(active_axes, fft_axes):
        overlap = overlaps[ax]
        if overlap is not None:
            keep_fft_sl[ax_fft] = slice(None, ret.shape[ax_fft] - overlap)
    ret = ret[tuple(keep_fft_sl)]
    shape_ret = [
        ret.shape[i] if i not in fft_axes else ret.shape[i] * ret.shape[i - 1]
        for i in range(ret.ndim)
        if i not in split_axes
    ]
    ret = ret.reshape(*shape_ret)
    ret = ret[tuple(slice(sz) for sz in shape_final)]
    return _maybe_to_host(_apply_conv_mode(ret, s1, s2, mode, active_axes), return_cupy)


def correlate(
    in1: Any,
    in2: Any,
    mode: str = "full",
    method: str = "fft",
    *,
    backend: str = "auto",
) -> Any:
    """Cross-correlate two arrays matching SciPy 1.11.4 ``scipy.signal.correlate``."""
    if mode not in _VALID_MODES:
        raise ValueError(f"Acceptable mode flags are 'valid', 'same', or 'full', got {mode!r}")
    if method not in ("fft", "auto", "direct"):
        raise ValueError(f"method must be 'fft', 'auto', or 'direct', got {method!r}")

    _, xp, return_cupy = _resolve_inputs_backend(backend, in1, in2)
    in1_dt = np.dtype(in1.dtype if hasattr(in1, "dtype") else np.asarray(in1).dtype)
    in2_dt = np.dtype(in2.dtype if hasattr(in2, "dtype") else np.asarray(in2).dtype)

    if method == "direct":
        a1_np = _to_xp(in1, np)
        a2_np = _to_xp(in2, np)
        if a1_np.ndim == a2_np.ndim == 0:
            res = a1_np * np.conj(a2_np)
        elif a1_np.ndim != a2_np.ndim:
            raise ValueError("in1 and in2 should have the same dimensionality")
        elif a1_np.ndim != 1:
            raise ValueError("method='direct' currently supports 0-D and 1-D inputs")
        else:
            if mode == "same" and a1_np.size < a2_np.size:
                full = np.correlate(a1_np, a2_np, mode="full")
                res = _centered(full, a1_np.shape).copy()
            else:
                res = np.correlate(a1_np, a2_np, mode=mode)
        return _to_xp(res, xp) if return_cupy else res

    out_dtype = np.result_type(in1_dt, in2_dt, np.float32)
    a1 = _to_xp(in1, xp, out_dtype)
    a2 = _to_xp(in2, xp, out_dtype)

    if a1.ndim == a2.ndim == 0:
        return _maybe_to_host((a1 * xp.conj(a2)).astype(out_dtype, copy=False), return_cupy)
    if a1.ndim != a2.ndim:
        raise ValueError("in1 and in2 should have the same dimensionality")
    if a1.size == 0 or a2.size == 0:
        return _maybe_to_host(xp.array([], dtype=out_dtype), return_cupy)

    rev_conj = xp.conj(a2[(slice(None, None, -1),) * a2.ndim])
    res = _fftconvolve_xp(a1, rev_conj, mode, None, xp, out_dtype)
    return _maybe_to_host(res, return_cupy)


def _design_resample_filter(
    up: int,
    down: int,
    window: str | tuple[str, float] | Sequence[float] | np.ndarray,
    x_dtype: np.dtype[Any],
) -> tuple[np.ndarray, int, int, int, int]:
    """Build prototype filter and SciPy-exact padding/trimming indices."""
    if np.issubdtype(x_dtype, np.complexfloating):
        h_dtype = np.float32 if x_dtype == np.dtype(np.complex64) else np.float64
    elif np.issubdtype(x_dtype, np.floating):
        h_dtype = np.float32 if x_dtype == np.dtype(np.float32) else np.float64
    else:
        h_dtype = np.float32

    is_tap_seq = isinstance(window, np.ndarray) or (
        isinstance(window, Sequence)
        and not isinstance(window, (str, bytes, bytearray))
        and (len(window) == 0 or not isinstance(window[0], str))
    )
    if is_tap_seq:
        w_arr = np.array(window, copy=True)
        if w_arr.ndim != 1 or w_arr.size == 0:
            raise ValueError("window must be a non-empty 1-D array")
        half_len = (w_arr.size - 1) // 2
        h = w_arr.astype(h_dtype, copy=False) if not np.iscomplexobj(w_arr) else w_arr
    else:
        max_rate = max(up, down)
        f_c = 1.0 / max_rate
        half_len = 10 * max_rate
        h = firwin(2 * half_len + 1, f_c, window=window).astype(h_dtype)
    h = h * up
    return h, half_len, 0, 0, 0


def _polyphase_filter_general(
    x_2d: Any,
    h: np.ndarray,
    half_len: int,
    up: int,
    down: int,
    n_out: int,
    cval: float,
    xp: Any,
    out_dtype: np.dtype[Any],
) -> Any:
    """Exact polyphase resampling on shape ``(batch, n_in)`` with zero upsampled buffer."""
    batch, n_in = x_2d.shape
    len_h = len(h)
    h_dtype = h.dtype

    # Fast path 1: pure decimation (up == 1, down > 1)
    if up == 1:
        # y[j] = sum_s x[j*D + half_len - s] * h[s]
        q_min = (half_len - (len_h - 1)) // down
        q_max = half_len // down
        n_q = q_max - q_min + 1
        h_poly = np.zeros((n_q, down), dtype=h_dtype)
        for s in range(len_h):
            t = half_len - s
            h_poly[t // down - q_min, t % down] = h[s]
        h_poly_xp = _to_xp(h_poly, xp)

        pad_left_blocks = max(0, -q_min)
        pad_left = pad_left_blocks * down
        total_blocks = n_out + pad_left_blocks + q_max
        total_len = total_blocks * down
        x_pad = xp.full((batch, total_len), cval, dtype=out_dtype)
        n_copy = max(0, min(n_in, total_len - pad_left))
        if n_copy > 0:
            x_pad[:, pad_left : pad_left + n_copy] = x_2d[:, :n_copy]
        x_blk = x_pad.reshape(batch, total_blocks, down)

        base = pad_left_blocks + q_min
        out = xp.zeros((batch, n_out), dtype=out_dtype)
        for q_idx in range(n_q):
            w_q = h_poly_xp[q_idx]
            if not np.any(h_poly[q_idx]):
                continue
            start = base + q_idx
            out += x_blk[:, start : start + n_out, :] @ w_q
        return out

    # Fast path 2: pure interpolation (down == 1, up > 1)
    if down == 1:
        # y[j*U + p] = sum_d x[j - d] * h[d*U + p + half_len]
        d_min = (-half_len) // up
        d_max = (len_h - 1 - half_len) // up
        n_d = d_max - d_min + 1
        h_poly = np.zeros((n_d, up), dtype=h_dtype)
        for s in range(len_h):
            off = s - half_len
            h_poly[off // up - d_min, off % up] = h[s]
        h_poly_xp = _to_xp(h_poly, xp)

        pad_left = max(0, d_max)
        pad_right = max(0, -d_min)
        x_pad = xp.full((batch, n_in + pad_left + pad_right), cval, dtype=out_dtype)
        x_pad[:, pad_left : pad_left + n_in] = x_2d

        out = xp.zeros((batch, n_in, up), dtype=out_dtype)
        for d_idx in range(n_d):
            if not np.any(h_poly[d_idx]):
                continue
            d = d_min + d_idx
            start = pad_left - d
            out += x_pad[:, start : start + n_in, None] * h_poly_xp[d_idx][None, None, :]
        return out.reshape(batch, n_in * up)

    # General rational path (up > 1, down > 1)
    # Write output index m = j*up + r (0 <= r < up).
    # y[j*up + r] = sum_d x[j*down - d] * h[d*up + r*down + half_len]
    out = xp.zeros((batch, n_out), dtype=out_dtype)
    phase_info: list[tuple[int, int, int, np.ndarray]] = []
    global_k_min = 0
    global_k_max = n_in
    for r in range(up):
        if r >= n_out:
            continue
        n_j = (n_out - 1 - r) // up + 1
        bias = r * down + half_len
        taps: list[tuple[int, Any]] = []
        for s in range(len_h):
            rem = s - bias
            if rem % up == 0:
                taps.append((rem // up, h[s]))
        if not taps:
            continue
        d_min = min(d for d, _ in taps)
        d_max = max(d for d, _ in taps)
        global_k_min = min(global_k_min, -d_max)
        global_k_max = max(global_k_max, (n_j - 1) * down - d_min + 1)
        w = np.zeros(d_max - d_min + 1, dtype=h_dtype)
        for d, coef in taps:
            w[d - d_min] = coef
        phase_info.append((r, n_j, d_min, w))

    pad_left = max(0, -global_k_min)
    pad_right = max(0, global_k_max - n_in)
    x_pad = xp.full((batch, n_in + pad_left + pad_right), cval, dtype=out_dtype)
    x_pad[:, pad_left : pad_left + n_in] = x_2d

    for r, n_j, d_min, w in phase_info:
        acc = xp.zeros((batch, n_j), dtype=out_dtype)
        w_type = np.dtype(h_dtype).type
        for idx, coef in enumerate(w):
            if coef == 0:
                continue
            d = d_min + idx
            start = pad_left - d
            stop = start + n_j * down
            acc += x_pad[:, start:stop:down] * w_type(coef)
        out[:, r::up] = acc
    return out


def resample_poly(
    x: Any,
    up: int,
    down: int,
    axis: int = -1,
    window: str | tuple[str, float] | Sequence[float] | np.ndarray = ("kaiser", 5.0),
    padtype: str = "constant",
    cval: float | None = 0.0,
    *,
    backend: str = "auto",
) -> Any:
    """Polyphase rational resampler matching SciPy 1.11.4 ``scipy.signal.resample_poly``."""
    if isinstance(up, bool) or up != int(up):
        raise ValueError("up must be an integer")
    if isinstance(down, bool) or down != int(down):
        raise ValueError("down must be an integer")
    up = int(up)
    down = int(down)
    if up < 1 or down < 1:
        raise ValueError("up and down must be >= 1")
    if padtype not in _PADTYPE_BG_FUNCS and padtype not in _PADTYPE_NP_MODES:
        raise ValueError(
            f"Unsupported padtype {padtype!r}; supported: "
            f"{sorted((*_PADTYPE_BG_FUNCS.keys(), *_PADTYPE_NP_MODES))}"
        )
    if padtype != "constant" and cval not in (None, 0, 0.0):
        raise ValueError(f"cval has no effect when padtype is {padtype!r}")
    cval_eff = 0.0 if cval is None else float(cval)

    _, xp, return_cupy = _resolve_inputs_backend(backend, x)
    x_arr = _to_xp(x, xp)
    if x_arr.ndim == 0:
        raise ValueError("x must have at least 1 dimension")
    axis_norm = axis % x_arr.ndim if -x_arr.ndim <= axis < x_arr.ndim else None
    if axis_norm is None:
        raise ValueError(f"axis {axis} is out of bounds for array of dimension {x_arr.ndim}")

    g = math.gcd(up, down)
    up //= g
    down //= g
    if up == down == 1:
        return _maybe_to_host(x_arr.copy(), return_cupy)

    n_in = int(x_arr.shape[axis_norm])
    if n_in == 0:
        return _maybe_to_host(x_arr.copy(), return_cupy)
    n_out_num = n_in * up
    n_out = n_out_num // down + bool(n_out_num % down)

    h, half_len, _, _, _ = _design_resample_filter(up, down, window, x_arr.dtype)
    out_dtype = np.result_type(h.dtype, x_arr.dtype, np.float32)
    x_work = x_arr.astype(out_dtype, copy=False)

    background = None
    if padtype in _PADTYPE_BG_FUNCS:
        bg_fn = getattr(xp, _PADTYPE_BG_FUNCS[padtype])
        background = bg_fn(x_work, axis=axis_norm, keepdims=True)
        x_work = x_work - background
        cval_work = 0.0
    elif padtype == "constant":
        cval_work = cval_eff
    else:
        # Extend boundaries using NumPy/CuPy pad semantics and filter with zero-pad tails.
        min_pad = max(len(h), half_len + max(up, down) * 2)
        pad_n_aligned = ((min_pad + down - 1) // down) * down
        pad_widths = [(0, 0)] * x_work.ndim
        pad_widths[axis_norm] = (pad_n_aligned, pad_n_aligned)
        x_ext = xp.pad(x_work, pad_widths, mode=padtype)
        x_moved = xp.moveaxis(x_ext, axis_norm, -1)
        lead_shape = x_moved.shape[:-1]
        batch = int(np.prod(lead_shape)) if lead_shape else 1
        n_ext_out_num = x_moved.shape[-1] * up
        n_ext_out = n_ext_out_num // down + bool(n_ext_out_num % down)
        y_ext = _polyphase_filter_general(
            x_moved.reshape(batch, x_moved.shape[-1]),
            h,
            half_len,
            up,
            down,
            n_ext_out,
            0.0,
            xp,
            out_dtype,
        )
        start_out = (pad_n_aligned * up) // down
        y_keep = y_ext[:, start_out : start_out + n_out].reshape(*lead_shape, n_out)
        y_out = xp.moveaxis(y_keep, -1, axis_norm).copy()
        return _maybe_to_host(y_out, return_cupy)

    x_moved = xp.moveaxis(x_work, axis_norm, -1)
    lead_shape = x_moved.shape[:-1]
    batch = int(np.prod(lead_shape)) if lead_shape else 1
    y_2d = _polyphase_filter_general(
        x_moved.reshape(batch, n_in),
        h,
        half_len,
        up,
        down,
        n_out,
        cval_work,
        xp,
        out_dtype,
    )
    y_out = xp.moveaxis(y_2d.reshape(*lead_shape, n_out), -1, axis_norm).copy()
    if background is not None:
        y_out = y_out + background
    return _maybe_to_host(y_out, return_cupy)


def resample_poly_metadata(
    step: int,
    *,
    guard_bb: int = 32,
    backend: str = "auto",
) -> dict[str, Any]:
    """Return RFC-0008 audit metadata for decimation by ``step``."""
    if isinstance(step, bool) or step != int(step) or int(step) < 1:
        raise ValueError(f"step must be a positive integer, got {step!r}")
    if isinstance(guard_bb, bool) or guard_bb != int(guard_bb) or int(guard_bb) < 0:
        raise ValueError(f"guard_bb must be a non-negative integer, got {guard_bb!r}")
    step_i = int(step)
    guard_i = int(guard_bb)
    resolved = resolve_dsp_backend(backend)
    cupy_version: str | None = None
    if resolved == "cupy":
        cupy_version = str(_import_cupy().__version__)
    half_len = 10 * step_i
    fir_taps = 2 * half_len + 1
    n_pre_pad = step_i - (half_len % step_i)
    n_pre_remove = (half_len + n_pre_pad) // step_i
    return {
        "function": "tools.rf.dsp.resample_poly",
        "dsp_backend": resolved,
        "numpy_version": str(np.__version__),
        "cupy_version": cupy_version,
        "up": 1,
        "down": step_i,
        "window": ["kaiser", 5.0],
        "cutoff_rel_nyquist": float(1.0 / step_i),
        "half_len": half_len,
        "fir_taps": fir_taps,
        "nominal_group_delay_rf_before_trim": float(half_len),
        "n_pre_pad_rf": n_pre_pad,
        "n_pre_remove_bb": n_pre_remove,
        "zero_phase_after_trim": True,
        "net_group_delay_samples": 0.0,
        "guard_bb": guard_i,
        "guard_rf": guard_i * step_i,
    }


def search_bandpass_metadata(
    fs: int = 61_440_000,
    *,
    numtaps: int = 193,
    cutoff_hz: float = 2.0e6,
    center_hz: float = 21.06e6,
) -> dict[str, Any]:
    """Return RFC-0008 audit metadata for the UL acquisition search bandpass FIR."""
    if isinstance(fs, bool) or fs != int(fs) or int(fs) < 1:
        raise ValueError(f"fs must be a positive integer, got {fs!r}")
    if isinstance(numtaps, bool) or numtaps != int(numtaps) or int(numtaps) < 1:
        raise ValueError(f"numtaps must be a positive integer, got {numtaps!r}")
    fs_i = int(fs)
    taps_i = int(numtaps)
    cut_f = float(cutoff_hz)
    ctr_f = float(center_hz)
    if not (0.0 < cut_f < 0.5 * fs_i):
        raise ValueError(f"cutoff_hz must be in (0, fs/2), got {cutoff_hz!r}")
    zero_phase = (taps_i % 2) == 1
    half_len: int | float = (taps_i - 1) // 2 if zero_phase else 0.5 * (taps_i - 1)
    return {
        "function": "tools.rf.dsp.firwin+oaconvolve",
        "fs_hz": fs_i,
        "numtaps": taps_i,
        "window": "hamming",
        "cutoff_hz": cut_f,
        "center_hz": ctr_f,
        "mode": "same",
        "half_len": half_len,
        "nominal_group_delay_samples_before_trim": float(0.5 * (taps_i - 1)),
        "zero_phase_after_trim": zero_phase,
        "net_group_delay_samples": 0.0 if zero_phase else 0.5,
        "applied_on_search_branch_only": True,
    }
