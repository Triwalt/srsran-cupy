"""Shared SISO and 2x2 MIMO framing, training markers, and burst acquisition.

Pure NumPy implementation using ``tools.rf.dsp`` (no SciPy dependency).
CuPy is never imported at module load time; GPU acceleration is delegated
lazily to ``tools.rf.dsp`` according to the ``backend`` argument.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from . import dsp

MIN_CYCLE_CORR = 0.5
DEFAULT_CORR_THRESHOLD = 0.55
GUARD_BB = 32
NARROWBAND_PARAMS: dict[int, tuple[int, int]] = {
    7_680_000: (72, 32),
    61_440_000: (702, 64),
}

__all__ = [
    "DEFAULT_CORR_THRESHOLD",
    "GUARD_BB",
    "MIN_CYCLE_CORR",
    "NARROWBAND_PARAMS",
    "acquire_burst",
    "acquire_mimo_burst",
    "coax_frequency",
    "diagnose_complete_cycles",
    "locate",
    "marker",
    "parabolic_peak",
    "prepare_search_signal",
]


def _is_cupy_array(obj: Any) -> bool:
    return obj is not None and type(obj).__module__.startswith("cupy")


def _to_host_ndarray(arr: Any) -> np.ndarray:
    if _is_cupy_array(arr):
        return np.asarray(arr.get())
    return np.asarray(arr)


def marker(i: int, fs: int, narrowband: bool = False) -> np.ndarray:
    """Return two repeated training halves deterministic for ``(i, fs, narrowband)``.

    Broadband mode generates a BPSK sequence. Narrowband mode generates a
    constant-envelope phase-interpolated sequence near the allocated RBs.
    """
    n_half = int(fs) // 30_000
    if n_half < 1:
        raise ValueError(f"unsupported sample rate fs={fs!r}")
    if narrowband:
        if fs not in NARROWBAND_PARAMS:
            raise ValueError(
                f"narrowband marker only supports fs in {sorted(NARROWBAND_PARAMS)}, got {fs!r}"
            )
        center, chips = NARROWBAND_PARAMS[fs]
        rng = np.random.default_rng(51_000 + int(i))
        phases = rng.uniform(-np.pi, np.pi, chips)
        t = np.arange(n_half)
        phase = np.interp(t, np.arange(chips) * n_half / chips, phases, period=n_half)
        half = np.exp(1j * (phase + (2.0 * np.pi * center / n_half) * t))
        return np.tile(half, 2).astype(np.complex64)
    half = np.random.default_rng(51_000 + int(i)).choice([-1.0, 1.0], n_half)
    return np.tile(half, 2).astype(np.complex64)


def prepare_search_signal(
    x: np.ndarray,
    fs: int,
    narrowband: bool = False,
    *,
    backend: str = "auto",
) -> np.ndarray:
    """Apply the zero-delay 193-tap Hamming search filter for 61.44 MS/s narrowband UL.

    Applied on the acquisition search branch only; the original unfiltered slot
    is always passed to the receiver.
    """
    if narrowband and fs == 61_440_000:
        t = np.arange(-96, 97)
        taps = dsp.firwin(len(t), 2.0e6, fs=fs) * np.exp(2j * np.pi * 21.06e6 * t / fs)
        return dsp.oaconvolve(x, taps.astype(np.complex64), mode="same", backend=backend)
    return x


def parabolic_peak(mag: np.ndarray, idx: int) -> tuple[float, float]:
    """Sub-sample quadratic peak interpolation around ``idx``.

    Returns ``(delta, peak_val)`` where ``delta`` is clamped to ``[-0.5, 0.5]``.
    """
    arr = np.asarray(mag, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("mag must be a non-empty 1-D array")
    i = int(idx)
    if i < 0 or i >= arr.size:
        raise IndexError(f"peak index {i} out of bounds for length {arr.size}")
    y1 = float(arr[i])
    if i == 0 or i == arr.size - 1:
        return 0.0, y1
    y0 = float(arr[i - 1])
    y2 = float(arr[i + 1])
    denom = y0 - 2.0 * y1 + y2
    if not math.isfinite(denom) or denom >= -1e-18:
        return 0.0, y1
    raw_delta = 0.5 * (y0 - y2) / denom
    delta = float(max(-0.5, min(0.5, raw_delta)))
    peak_val = float(y1 + 0.5 * (y2 - y0) * delta + 0.5 * denom * delta * delta)
    return delta, peak_val


def locate(
    x: np.ndarray,
    fs: int,
    i: int,
    *,
    narrowband: bool = False,
    amplitude: float = 4.0,
    corr_threshold: float = DEFAULT_CORR_THRESHOLD,
    backend: str = "auto",
) -> tuple[int, float, float, complex] | None:
    """Locate marker ``i`` using normalized FFT cross-correlation.

    Returns ``(pos, score, omega, gain)`` or ``None`` if no valid peak meets
    ``corr_threshold``, minimum energy, and finite gain requirements.
    """
    amp = float(amplitude)
    if not math.isfinite(amp) or amp <= 0.0:
        raise ValueError(f"amplitude must be positive and finite, got {amplitude!r}")
    x_host = _to_host_ndarray(x)
    pre = marker(i, fs, narrowband)
    size = len(pre)
    if x_host.shape[0] < size:
        return None
    s = np.r_[0.0, np.cumsum(np.abs(x_host) ** 2, dtype=np.float64)]
    power = s[size:] - s[:-size]
    corr = _to_host_ndarray(
        dsp.correlate(x_host, pre, mode="valid", method="fft", backend=backend)
    )
    score = np.abs(corr) / np.sqrt(size * np.maximum(power, 1.0))
    p = int(np.argmax(score))
    if score[p] < corr_threshold or power[p] < size:
        return None
    a, b = np.split(x_host[p : p + size], 2)
    omega = float(np.angle(np.vdot(a, b)) / (size // 2))
    train = x_host[p : p + size] * np.exp(-1j * omega * np.arange(size))
    gain = complex(np.vdot(pre, train) / (size * amp))
    if not np.isfinite(gain) or abs(gain) < 1e-6:
        return None
    return p, float(score[p]), omega, gain


def coax_frequency(
    x: np.ndarray,
    pos: int,
    period: int,
    fs: int,
    i: int,
    *,
    narrowband: bool = False,
    backend: str = "auto",
) -> tuple[float, float]:
    """Fine residual CFO estimate for common-clock cyclic captures, modulo ``fs/period``."""
    if backend not in ("auto", "numpy", "cupy"):
        # Reuse dsp backend validation for consistent error behavior.
        dsp.resolve_dsp_backend(backend)
    x_host = _to_host_ndarray(x)
    size = len(marker(i, fs, narrowband))
    candidates = [
        other
        for other in (pos + period, pos - period)
        if 0 <= other and other + size <= len(x_host)
    ]
    if not candidates:
        raise ValueError("missing second training period")
    a = x_host[pos : pos + size]
    best: tuple[float, float] | None = None
    for other in candidates:
        b = x_host[other : other + size]
        cross = np.vdot(a, b)
        den = float(np.linalg.norm(a) * np.linalg.norm(b))
        if not math.isfinite(den) or den == 0.0:
            continue
        corr = float(abs(cross) / den)
        omega = float(np.angle(cross) / (other - pos))
        if best is None or corr > best[1]:
            best = (omega, corr)
    if best is None:
        raise ValueError("invalid repeated preamble")
    return best


def _find_initial_anchor(
    search: np.ndarray,
    fs: int,
    count: int,
    n: int,
    period: int,
    pre_len: int,
    *,
    narrowband: bool,
    amplitude: float,
    backend: str,
) -> tuple[int | None, int | None, int | None]:
    """Return ``(first_hit_id, raw_anchor, mod_anchor)`` from the first cycle search window."""
    if len(search) < pre_len:
        return None, None, None
    window = search[: period + pre_len - 1]
    for i in range(count):
        hit = locate(
            window,
            fs,
            i,
            narrowband=narrowband,
            amplitude=amplitude,
            backend=backend,
        )
        if hit is not None:
            raw_anchor = int(hit[0] - 2 * n * i)
            mod_anchor = raw_anchor % period
            if mod_anchor < n // 16:
                mod_anchor += period
            return int(i), raw_anchor, int(mod_anchor)
    return None, None, None


def diagnose_complete_cycles(
    x: np.ndarray,
    plan: dict[str, Any],
    *,
    backend: str = "auto",
) -> dict[str, Any]:
    """Report preamble-only lock counts across every complete cycle fitting in ``x``.

    Diagnostic helper: performs zero CRC checks and zero cross-cycle splicing.
    """
    narrowband = bool(plan.get("narrowband_training", plan.get("ota_training", False)))
    amplitude = float(plan.get("training_amplitude", 4.0))
    fs = int(plan["fs"])
    count = int(plan["count"])
    n = fs // 1000
    period = 2 * n * count
    x_host = _to_host_ndarray(x)
    search = _to_host_ndarray(
        prepare_search_signal(x_host, fs, narrowband, backend=backend)
    )
    pre_len = len(marker(0, fs, narrowband))
    first_hit_id, raw_anchor, mod_anchor = _find_initial_anchor(
        search,
        fs,
        count,
        n,
        period,
        pre_len,
        narrowband=narrowband,
        amplitude=amplitude,
        backend=backend,
    )
    cycles: list[dict[str, Any]] = []
    if mod_anchor is not None:
        cycle_index = 0
        while mod_anchor + (cycle_index + 1) * period <= len(search):
            cycle_origin = mod_anchor + cycle_index * period
            locked_ids: list[int] = []
            for i in range(count):
                expected = cycle_origin + 2 * n * i
                w0 = max(0, expected - n // 16)
                w1 = min(len(search), expected + 3 * n // 16)
                if w1 - w0 < pre_len:
                    continue
                hit = locate(
                    search[w0:w1],
                    fs,
                    i,
                    narrowband=narrowband,
                    amplitude=amplitude,
                    backend=backend,
                )
                if hit is not None:
                    locked_ids.append(int(i))
            cycles.append(
                {
                    "cycle_index": cycle_index,
                    "cycle_origin": int(cycle_origin),
                    "locked_count": len(locked_ids),
                    "total_count": count,
                    "locked_ids": locked_ids,
                }
            )
            cycle_index += 1
    return {
        "first_hit_id": first_hit_id,
        "raw_anchor": raw_anchor,
        "mod_anchor": mod_anchor,
        "period_samples": int(period),
        "total_samples": int(len(search)),
        "cycles": cycles,
    }


def acquire_burst(
    x: np.ndarray,
    plan: dict[str, Any],
    *,
    shared_coax: bool = False,
    min_cycle_corr: float = MIN_CYCLE_CORR,
    backend: str = "auto",
) -> list[dict[str, Any]]:
    """Two-pass sequential tracking, bounded forward slip re-acquisition, and guarded CFO."""
    narrowband = bool(plan.get("narrowband_training", plan.get("ota_training", False)))
    amplitude = float(plan.get("training_amplitude", 4.0))
    fs = int(plan["fs"])
    count = int(plan["count"])
    n = fs // 1000
    period = 2 * n * count
    x_host = _to_host_ndarray(x)
    search = _to_host_ndarray(
        prepare_search_signal(x_host, fs, narrowband, backend=backend)
    )
    pre_len = len(marker(0, fs, narrowband))
    max_slip = min(16 * n, period - n)

    first_hit_id, raw_anchor, mod_anchor = _find_initial_anchor(
        search,
        fs,
        count,
        n,
        period,
        pre_len,
        narrowband=narrowband,
        amplitude=amplitude,
        backend=backend,
    )
    anchor = mod_anchor

    acqs: list[dict[str, Any]] = []
    track_anchor = anchor
    for i in range(count):
        entry: dict[str, Any] = {
            "synced": False,
            "offset": None,
            "score": None,
            "omega": None,
            "cfo_hz": None,
            "short_cfo_hz": None,
            "cycle_correlation": None,
            "raw_cycle_cfo_hz": None,
            "cfo_fallback": False,
            "reacquired": False,
            "timing_slip_samples": None,
            "gain": None,
            "gain_abs": None,
            "first_hit_id": first_hit_id,
            "raw_anchor": raw_anchor,
            "mod_anchor": mod_anchor,
            "_short_omega": None,
            "_raw_cycle_omega": None,
        }
        if track_anchor is not None:
            expected = track_anchor + 2 * n * i
            w0 = max(0, expected - n // 16)
            w1 = min(len(search), expected + 3 * n // 16)
            hit = None
            reacquired = False
            base = w0
            if w1 - w0 >= pre_len:
                hit = locate(
                    search[w0:w1],
                    fs,
                    i,
                    narrowband=narrowband,
                    amplitude=amplitude,
                    backend=backend,
                )
                # Guard against a -pre_len//2 half-preamble sidelobe when w1 clips the true marker.
                if hit is not None and w0 + hit[0] + 3 * pre_len // 2 > w1 and w1 < len(search):
                    w1_ext = min(len(search), w1 + pre_len, expected + max_slip)
                    ext_hit = locate(
                        search[w0:w1_ext],
                        fs,
                        i,
                        narrowband=narrowband,
                        amplitude=amplitude,
                        backend=backend,
                    )
                    if ext_hit is not None and ext_hit[1] > hit[1]:
                        hit = ext_hit
                        reacquired = (w0 + hit[0] + pre_len) > w1
            if hit is None:
                rw0 = max(0, expected + 3 * n // 16 - pre_len)
                rw1 = min(len(search), expected + max_slip)
                if rw1 - rw0 >= pre_len:
                    hit = locate(
                        search[rw0:rw1],
                        fs,
                        i,
                        narrowband=narrowband,
                        amplitude=amplitude,
                        backend=backend,
                    )
                    if hit is not None:
                        reacquired = True
                        base = rw0
            if hit is not None:
                offset, score, short_omega, gain = hit
                pos = base + offset
                track_anchor = pos - 2 * n * i
                entry.update(
                    synced=True,
                    offset=int(pos),
                    score=float(score),
                    reacquired=reacquired,
                    timing_slip_samples=int(pos - expected),
                    gain=gain,
                    gain_abs=float(abs(gain)),
                    _short_omega=float(short_omega),
                )
                if shared_coax:
                    short_cfo_hz = float(short_omega * fs / (2.0 * np.pi))
                    entry["short_cfo_hz"] = short_cfo_hz if math.isfinite(short_cfo_hz) else None
                    try:
                        raw_cycle_omega, cycle_corr = coax_frequency(
                            search,
                            pos,
                            period,
                            fs,
                            i,
                            narrowband=narrowband,
                            backend=backend,
                        )
                    except ValueError:
                        raw_cycle_omega, cycle_corr = None, 0.0
                    entry["_raw_cycle_omega"] = raw_cycle_omega
                    cycle_corr_f = float(cycle_corr)
                    entry["cycle_correlation"] = cycle_corr_f if math.isfinite(cycle_corr_f) else None
                    raw_cycle_cfo_hz = (
                        float(raw_cycle_omega * fs / (2.0 * np.pi))
                        if raw_cycle_omega is not None
                        else None
                    )
                    entry["raw_cycle_cfo_hz"] = (
                        raw_cycle_cfo_hz
                        if raw_cycle_cfo_hz is not None and math.isfinite(raw_cycle_cfo_hz)
                        else None
                    )
        acqs.append(entry)

    valid_omegas = [
        float(a["_raw_cycle_omega"])
        for a in acqs
        if a["synced"]
        and a["_raw_cycle_omega"] is not None
        and a["cycle_correlation"] is not None
        and math.isfinite(a["_raw_cycle_omega"])
        and math.isfinite(a["cycle_correlation"])
        and a["cycle_correlation"] >= min_cycle_corr
    ]
    fallback_omega = float(np.median(valid_omegas)) if valid_omegas else 0.0
    if not math.isfinite(fallback_omega):
        fallback_omega = 0.0

    for i, a in enumerate(acqs):
        short_omega = a.pop("_short_omega")
        raw_cycle_omega = a.pop("_raw_cycle_omega")
        if not a["synced"]:
            continue
        if shared_coax:
            if (
                raw_cycle_omega is not None
                and a["cycle_correlation"] is not None
                and a["cycle_correlation"] >= min_cycle_corr
            ):
                omega = raw_cycle_omega
                cfo_fallback = False
            else:
                omega = fallback_omega
                cfo_fallback = True
            pre = marker(i, fs, narrowband)
            pos = int(a["offset"])
            train = search[pos : pos + len(pre)] * np.exp(-1j * omega * np.arange(len(pre)))
            gain = complex(np.vdot(pre, train) / (len(pre) * amplitude))
            if not np.isfinite(gain) or abs(gain) < 1e-6:
                a.update(
                    synced=False,
                    offset=None,
                    score=None,
                    omega=None,
                    cfo_hz=None,
                    short_cfo_hz=None,
                    cycle_correlation=None,
                    raw_cycle_cfo_hz=None,
                    gain=None,
                    gain_abs=None,
                    reacquired=False,
                    timing_slip_samples=0,
                    cfo_fallback=False,
                )
                continue
            a["gain"] = gain
            a["gain_abs"] = float(abs(gain))
        else:
            omega = short_omega
            cfo_fallback = False
        omega_f = float(omega)
        if math.isfinite(omega_f):
            cfo_hz = float(omega_f * fs / (2.0 * np.pi))
            a["omega"] = omega_f
            a["cfo_hz"] = cfo_hz if math.isfinite(cfo_hz) else None
        else:
            a["omega"] = None
            a["cfo_hz"] = None
        a["cfo_fallback"] = cfo_fallback
    return acqs


def acquire_mimo_burst(
    raw_rf: np.ndarray,
    *,
    fs: int,
    step: int,
    amp: float,
    burst_tbs: int = 5,
    guard_bb: int = GUARD_BB,
    expected_port_order: tuple[int, int] | None = (0, 1),
    marker_ids: tuple[int, int] = (801, 802),
    narrowband: bool = True,
    corr_threshold: float = DEFAULT_CORR_THRESHOLD,
    max_diff_steps: int = 6,
    backend: str = "auto",
) -> dict[str, Any]:
    """Acquire shared cyclic burst origin and gain for a 2x2 MIMO capture.

    ``slot_rf_ranges`` entries are ``[start_rf, end_rf]`` inclusive of the
    ``±guard_bb * step`` resampling guard margins around each TB slot.
    """
    raw_host = _to_host_ndarray(raw_rf)
    if raw_host.ndim != 2 or raw_host.shape[0] != 2 or raw_host.shape[1] < 1:
        raise ValueError(f"raw_rf must have shape (2, nr) with nr >= 1, got {raw_host.shape}")
    if isinstance(step, bool) or int(step) < 1 or int(step) != step:
        raise ValueError(f"step must be a positive integer, got {step!r}")
    if isinstance(burst_tbs, bool) or int(burst_tbs) < 1 or int(burst_tbs) != burst_tbs:
        raise ValueError(f"burst_tbs must be a positive integer, got {burst_tbs!r}")
    if isinstance(guard_bb, bool) or int(guard_bb) < 0 or int(guard_bb) != guard_bb:
        raise ValueError(f"guard_bb must be a non-negative integer, got {guard_bb!r}")
    amp_f = float(amp)
    if not math.isfinite(amp_f) or amp_f <= 0.0:
        raise ValueError(f"amp must be positive and finite, got {amp!r}")
    if len(marker_ids) != 2:
        raise ValueError(f"marker_ids must contain 2 IDs, got {marker_ids!r}")
    if expected_port_order is not None:
        if (
            len(expected_port_order) != 2
            or any(p not in (0, 1) for p in expected_port_order)
            or expected_port_order[0] == expected_port_order[1]
        ):
            raise ValueError(
                f"expected_port_order must be a permutation of (0, 1) or None, got {expected_port_order!r}"
            )

    fs_i = int(fs)
    step_i = int(step)
    tbs_i = int(burst_tbs)
    guard_i = int(guard_bb)
    n = fs_i // 1000
    period_rf = 2 * n * tbs_i * step_i
    guard_rf = guard_i * step_i
    t_marks = [
        (n // 4, marker(marker_ids[0], fs_i, narrowband)),
        (5 * n // 8, marker(marker_ids[1], fs_i, narrowband)),
    ]

    resample_meta = dsp.resample_poly_metadata(step_i, guard_bb=guard_i, backend=backend)
    search_bp_meta = (
        dsp.search_bandpass_metadata(fs_i)
        if (narrowband and fs_i == 61_440_000)
        else None
    )

    search_len = min(raw_host.shape[1], period_rf + 2 * n * step_i)
    search_bb = _to_host_ndarray(
        dsp.resample_poly(raw_host[:, :search_len], 1, step_i, axis=1, backend=backend)
    )

    hits: list[dict[str, Any]] = []
    for tx_i, (t_off, m) in enumerate(t_marks):
        for rx_j, z in enumerate(search_bb):
            v = _to_host_ndarray(
                prepare_search_signal(z, fs_i, narrowband, backend=backend)
            )
            v = v[t_off + n // 8 : t_off + n // 8 + 2 * n * tbs_i + len(m) - 1]
            if len(v) < len(m):
                hits.append({"tx": tx_i, "rx": rx_j, "peak": 0.0, "start": 0})
                continue
            r = _to_host_ndarray(
                dsp.correlate(v, m, mode="valid", method="fft", backend=backend)
            )
            s = np.r_[0.0, np.cumsum(np.abs(v) ** 2, dtype=np.float64)]
            scores = np.abs(r) / np.sqrt(len(m) * np.maximum(s[len(m) :] - s[: -len(m)], 1.0))
            a = int(np.argmax(scores))
            hits.append(
                {
                    "tx": tx_i,
                    "rx": rx_j,
                    "peak": float(scores[a]),
                    "start": int((a + n // 8) * step_i),
                }
            )

    best = [max(hits[j : j + 2], key=lambda h: h["peak"]) for j in (0, 2)]
    peaks = [float(h["peak"]) for h in best]
    port_map = [int(best[0]["rx"]), int(best[1]["rx"])]
    port_order_ok = (
        True if expected_port_order is None else (port_map == list(expected_port_order))
    )
    origin = int(best[0]["start"])
    diff = int((best[1]["start"] - origin + period_rf // 2) % period_rf - period_rf // 2)
    locked = (
        min(peaks) >= corr_threshold
        and abs(diff) <= max_diff_steps * step_i
        and port_order_ok
    )

    gain_rf: float | None = None
    slot_rf_ranges: list[list[int]] = []
    if locked:
        last_end = origin + (2 * (tbs_i - 1) + 1) * n * step_i + n * step_i + guard_rf
        if last_end > raw_host.shape[1] and origin - period_rf >= 0:
            origin -= period_rf

        power: Any = 0.0
        for t_off, m in t_marks:
            m_rf = _to_host_ndarray(dsp.resample_poly(m, step_i, 1, backend=backend))
            p = origin + t_off * step_i
            w0 = p - 4 * step_i
            w1 = p + len(m_rf) + 4 * step_i
            if w0 < 0 or w1 > raw_host.shape[1]:
                locked = False
                break
            seg = raw_host[:, w0:w1]
            acc = np.zeros(w1 - w0 - len(m_rf) + 1, dtype=np.float64)
            for rx_idx in range(2):
                corr = _to_host_ndarray(
                    dsp.correlate(seg[rx_idx], m_rf, mode="valid", method="fft", backend=backend)
                )
                acc += np.abs(corr / len(m_rf)) ** 2
            power = power + acc

        if locked:
            origin += int(np.argmax(power)) - 4 * step_i
            first_start = origin + n * step_i - guard_rf
            last_end = origin + (2 * (tbs_i - 1) + 1) * n * step_i + n * step_i + guard_rf
            if first_start < 0 or last_end > raw_host.shape[1]:
                locked = False
            else:
                cand_gain = float(np.sqrt(float(np.max(power)) / 2.0) / amp_f)
                if not math.isfinite(cand_gain) or cand_gain <= 0.0:
                    raise ValueError(f"invalid shared gain_rf={cand_gain}")
                gain_rf = cand_gain
                slot_rf_ranges = [
                    [
                        int(origin + (2 * idx + 1) * n * step_i - guard_rf),
                        int(origin + (2 * idx + 2) * n * step_i + guard_rf),
                    ]
                    for idx in range(tbs_i)
                ]

    return {
        "synced": bool(locked),
        "origin_rf": int(origin),
        "step": step_i,
        "port_map": port_map,
        "port_order_ok": port_order_ok,
        "expected_port_order": (
            list(expected_port_order) if expected_port_order is not None else None
        ),
        "inter_port_diff_rf": diff,
        "max_diff_rf": int(max_diff_steps * step_i),
        "min_peak_threshold": float(corr_threshold),
        "peaks": peaks,
        "gain_rf": gain_rf,
        "hits": hits,
        "slot_rf_ranges": slot_rf_ranges,
        "resample_metadata": resample_meta,
        "search_bandpass_metadata": search_bp_meta,
    }
