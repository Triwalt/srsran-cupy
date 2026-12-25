"""Offline 2x2 MIMO probe, coax/OTA burst capture, replay, and matrix evaluation.

Consolidates:
- Stage 1 dual-channel probe waveform generation and analysis (TDM markers + FDM tones,
  sub-sample arrival offset, cross-port isolation, phase stability, CFO, and first-CP
  shared-phase decimation audit).
- Stage 2 dual-layer PDSCH / PUSCH (TPMI 0/1) framing, H=I2 software control,
  capture/acquisition/decimation/decoding, cross-backend exact-IQ replay, and batch
  summarization.
- 2x2 OTA matrix sweep execution (with disk/time/invalid-run guards) and independent
  CSV/Wilson/burst-bootstrap evaluation.

Zero SciPy dependency and zero top-level CuPy or ``srsran_cupy`` imports.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from . import bhsdr_ctypes, continuity, dsp, framing, siso

BURST_TBS = 5
GUARD_BB = 32
RATE = bhsdr_ctypes.RATE
BLOCK_SAMPLES = bhsdr_ctypes.BLOCK_SAMPLES
DEFAULT_LO_HZ = 2_450_000_000
DEFAULT_ATT_DB = 25.0
DEFAULT_GAIN_DB = 26.0
DEFAULT_PEAK = 3072
DEFAULT_WARM = 8
DEFAULT_COUNT = 44

MIMO_CONFIGS: dict[str, dict[str, Any]] = {
    "pdsch": {
        "up": False,
        "tpmi": None,
        "nfft": 512,
        "fs": 7_680_000,
        "step": 32,
        "amp": 8.0,
        "bw_hz": 10_000_000,
        "band": (1973, 2333),
        "expected_erased": 0,
        "default_seed": 2_000_000,
    },
    "pusch_tpmi0": {
        "up": True,
        "tpmi": 0,
        "nfft": 4096,
        "fs": 61_440_000,
        "step": 4,
        "amp": 23.0,
        "bw_hz": 61_440_000,
        "band": (19973, 22133),
        "expected_erased": 13,
        "default_seed": 2_010_000,
    },
    "pusch_tpmi1": {
        "up": True,
        "tpmi": 1,
        "nfft": 4096,
        "fs": 61_440_000,
        "step": 4,
        "amp": 23.0,
        "bw_hz": 61_440_000,
        "band": (19973, 22133),
        "expected_erased": 13,
        "default_seed": 2_020_000,
    },
}

PROBE_SPECS: dict[str, dict[str, Any]] = {
    "pdsch": {
        "fs": 7_680_000,
        "step": 32,
        "cp0_len": 40,
        "center_hz": 2.16e6,
        "offset_hz": 45e3,
        "amp": 8.0,
        "bw_hz": 10_000_000,
    },
    "pusch": {
        "fs": 61_440_000,
        "step": 4,
        "cp0_len": 320,
        "center_hz": 21.06e6,
        "offset_hz": 120e3,
        "amp": 23.0,
        "bw_hz": 61_440_000,
    },
}

_TRANSIENT_CAPTURE_ERRORS = (
    "rx discontinuity",
    "rx skew",
    "dma header",
    "tx timeout",
)

__all__ = [
    "BLOCK_SAMPLES",
    "BURST_TBS",
    "DEFAULT_ATT_DB",
    "DEFAULT_GAIN_DB",
    "DEFAULT_LO_HZ",
    "DEFAULT_PEAK",
    "DEFAULT_WARM",
    "DEFAULT_COUNT",
    "GUARD_BB",
    "MIMO_CONFIGS",
    "PROBE_SPECS",
    "RATE",
    "SrsEnv",
    "analyze_probe",
    "build_probe_waveform",
    "burst_bootstrap_95_ci",
    "decode_slot",
    "evaluate_ota_matrix",
    "frame_burst",
    "replay_mimo_run",
    "run_mimo_config",
    "run_mimo_probe",
    "run_ota_matrix",
    "summarize_mimo_batch",
    "validate_ota_matrix_plan",
]


@dataclass(frozen=True)
class SrsEnv:
    """Lazily imported ``srsran_cupy`` and ``examples/channel_processors/dual.py`` handles."""

    sch: Any
    xp: Any
    gpu: bool
    to_host: Any
    OfdmModulator: Any
    OfdmDemodulator: Any
    dual: Any
    backend: str
    root: Path


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _sha256_bytes(data: Any) -> str:
    if isinstance(data, np.ndarray):
        view = np.ascontiguousarray(data).tobytes()
    else:
        view = bytes(data)
    return hashlib.sha256(view).hexdigest()


def _to_host_np(arr: Any) -> np.ndarray:
    if hasattr(arr, "get") and type(arr).__module__.startswith("cupy"):
        return np.asarray(arr.get())
    return np.asarray(arr)


def _sync_device(xp: Any, gpu: bool) -> None:
    if gpu:
        xp.cuda.runtime.deviceSynchronize()


def _energy(arr: np.ndarray) -> float:
    return float(np.sum(np.abs(arr.astype(np.complex128)) ** 2))


def _p50_min_max(values: np.ndarray) -> list[Optional[float]]:
    finite = values[np.isfinite(values) & (values > 0)]
    if finite.size == 0:
        return [None, None, None]
    return [float(np.percentile(finite, 50)), float(np.min(finite)), float(np.max(finite))]


def _git_is_dirty(root: Path) -> tuple[bool, list[str]]:
    if not (root / ".git").exists():
        return False, []
    try:
        out = subprocess.check_output(
            ["git", "-C", str(root), "status", "--porcelain"],
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return False, []
    lines = [line for line in out.splitlines() if line.strip()]
    return bool(lines), lines


def _check_revision(root: Path, expected_revision: Optional[str]) -> str:
    rev = siso.source_revision(root)
    if expected_revision is not None:
        _require(
            rev == expected_revision,
            f"source revision mismatch: got {rev!r}, expected {expected_revision!r}",
        )
    return rev


def _min_blocks_for_burst(fs: int, step: int, burst_tbs: int, block_samples: int = BLOCK_SAMPLES) -> int:
    n = fs // 1000
    period_rf = 2 * n * burst_tbs * step
    return 2 * int(math.ceil(period_rf / block_samples)) + 2


def _load_srs(root: Optional[Path | str] = None) -> SrsEnv:
    """Lazily import ``srsran_cupy`` and ``examples/channel_processors/dual.py``."""
    target = siso.repo_root() if root is None else Path(root).resolve()
    src_root = (target / "src").resolve()
    ex_root = (target / "examples" / "channel_processors").resolve()
    for p in (str(ex_root), str(src_root)):
        if p not in sys.path:
            sys.path.insert(0, p)

    from srsran_cupy import channel_processors as sch
    from srsran_cupy.common.backend import GPU, to_host, xp
    from srsran_cupy.lower_phy import OfdmDemodulator, OfdmModulator
    import dual  # type: ignore[import-not-found]

    sch_path = Path(sch.__file__).resolve()
    _require(
        sch_path.is_relative_to(src_root),
        f"srsran_cupy imported from {sch_path}, outside {src_root}",
    )
    env_backend = os.environ.get("SRSRAN_CUPY_BACKEND")
    if env_backend in ("numpy", "cupy"):
        _require(
            xp.__name__ == env_backend,
            f"backend mismatch: SRSRAN_CUPY_BACKEND={env_backend!r} but xp={xp.__name__!r}",
        )
        if env_backend == "cupy":
            _require(bool(GPU), "SRSRAN_CUPY_BACKEND=cupy requested but GPU is unavailable")
            dev_count = int(xp.cuda.runtime.getDeviceCount())
            _require(dev_count >= 1, f"no CUDA devices available for cupy backend (count={dev_count})")
    backend_name = str(xp.__name__)
    return SrsEnv(
        sch=sch,
        xp=xp,
        gpu=bool(GPU),
        to_host=to_host,
        OfdmModulator=OfdmModulator,
        OfdmDemodulator=OfdmDemodulator,
        dual=dual,
        backend=backend_name,
        root=target,
    )


def _cyclic_resample_up(
    bb_full: np.ndarray,
    *,
    step: int,
    guard_bb: int,
    backend: str = "auto",
) -> np.ndarray:
    """Wrap-pad ``±guard_bb`` samples cyclically, interpolate by ``step``, and trim."""
    n_bb = int(bb_full.shape[1])
    _require(guard_bb <= n_bb, f"guard_bb={guard_bb} exceeds baseband period length {n_bb}")
    if guard_bb > 0:
        bb_padded = np.concatenate(
            [bb_full[:, -guard_bb:], bb_full, bb_full[:, :guard_bb]],
            axis=1,
        )
    else:
        bb_padded = bb_full
    up_padded = _to_host_np(dsp.resample_poly(bb_padded, step, 1, axis=1, backend=backend))
    guard_rf = guard_bb * step
    period_rf = n_bb * step
    return np.ascontiguousarray(up_padded[:, guard_rf : guard_rf + period_rf], dtype=np.complex64)


def _quantize_ci16(rf_float: np.ndarray, peak: int) -> tuple[np.ndarray, float]:
    ci = np.stack((rf_float.real, rf_float.imag), axis=2)
    max_abs = float(np.max(np.abs(ci)))
    _require(math.isfinite(max_abs) and max_abs > 0.0, f"invalid TX RF peak {max_abs}")
    scale = float(peak) / max_abs
    tx_ci16 = np.rint(ci * scale).astype("<i2")
    return tx_ci16, scale


def _fractional_delay_circular(x: np.ndarray, delay_rf: float) -> np.ndarray:
    freqs = np.fft.fftfreq(len(x))
    spec = np.fft.fft(x.astype(np.complex128))
    return np.fft.ifft(spec * np.exp(-2j * np.pi * freqs * delay_rf)).astype(np.complex64)


def _preamble_specs(fs: int) -> list[tuple[int, np.ndarray]]:
    n = fs // 1000
    return [
        (n // 4, framing.marker(801, fs, True)),
        (5 * n // 8, framing.marker(802, fs, True)),
    ]


def _validate_port_order(expected_port_order: Optional[tuple[int, int]]) -> Optional[tuple[int, int]]:
    if expected_port_order is None:
        return None
    _require(
        len(expected_port_order) == 2
        and all(p in (0, 1) for p in expected_port_order)
        and expected_port_order[0] != expected_port_order[1],
        f"expected_port_order must be a permutation of (0, 1) or None, got {expected_port_order!r}",
    )
    return (int(expected_port_order[0]), int(expected_port_order[1]))


def _simulate_rf_slab(
    tx_ci16: np.ndarray,
    *,
    warm: int,
    count: int,
    dt: int,
    startup_gap: int,
    h_matrix: np.ndarray,
    shift: int = 0,
    snr_db: Optional[float] = None,
    cfo_hz: float = 0.0,
    delay_ch1_rf: float = 0.0,
    seed: int = 9001,
    channels: tuple[int, int] = (0, 1),
) -> tuple[np.ndarray, list[list[int]]]:
    z = tx_ci16[:, :, 0].astype(np.complex64) + 1j * tx_ci16[:, :, 1].astype(np.complex64)
    z_ch = np.empty_like(z)
    z_ch[0] = z[0]
    z_ch[1] = _fractional_delay_circular(z[1], delay_ch1_rf) if delay_ch1_rf != 0.0 else z[1]
    sig_rf = (np.asarray(h_matrix, dtype=np.complex128) @ z_ch.astype(np.complex128)).astype(np.complex64)
    if cfo_hz == 0.0:
        sig_rf = np.tile(sig_rf, 3)
    if shift != 0:
        sig_rf = np.roll(sig_rf, int(shift), axis=1)
    if snr_db is not None and math.isfinite(float(snr_db)):
        rng = np.random.default_rng(int(seed))
        sig_pwr = float(np.mean(np.abs(sig_rf.astype(np.complex128)) ** 2))
        sigma = math.sqrt(sig_pwr * (10.0 ** (-float(snr_db) / 10.0)) / 2.0)
        noise = sigma * (rng.standard_normal(sig_rf.shape) + 1j * rng.standard_normal(sig_rf.shape))
        sig_rf = (sig_rf + noise).astype(np.complex64)

    slab, _expected, host_times = bhsdr_ctypes.build_simulated_slab(
        sig_rf,
        warm=warm,
        count=count,
        channels=channels,
        dt=dt,
        startup_gap_samples=startup_gap,
    )
    if cfo_hz != 0.0:
        ts_ref = continuity.unpack_header(slab[warm], 0)["ts"]
        slot_size = bhsdr_ctypes.HEADER_BYTES + 4 * BLOCK_SAMPLES
        for idx in range(warm + count):
            for slot in range(2):
                off = slot * slot_size
                hdr = continuity.unpack_header(slab[idx], off)
                t_s = (hdr["ts"] - ts_ref + np.arange(BLOCK_SAMPLES, dtype=np.float64)) / RATE
                data_off = off + bhsdr_ctypes.HEADER_BYTES
                ci = slab[idx, data_off : data_off + 4 * BLOCK_SAMPLES].view("<i2").reshape(BLOCK_SAMPLES, 2)
                z_blk = (
                    ci[:, 0].astype(np.complex128) + 1j * ci[:, 1].astype(np.complex128)
                ) * np.exp(2j * math.pi * float(cfo_hz) * t_s)
                ci[:, 0] = np.clip(np.rint(z_blk.real), -32768, 32767).astype("<i2")
                ci[:, 1] = np.clip(np.rint(z_blk.imag), -32768, 32767).astype("<i2")
    return slab, host_times


# ---------------------------------------------------------------------------
# Stage 1: Dual-channel coax/OTA probe
# ---------------------------------------------------------------------------


def build_probe_waveform(
    direction: str,
    *,
    burst_tbs: int = BURST_TBS,
    guard_bb: int = GUARD_BB,
    peak: int = DEFAULT_PEAK,
    backend: str = "auto",
) -> dict[str, Any]:
    """Build cyclic dual-port Stage 1 probe waveform with wrap-padded interpolation."""
    _require(direction in PROBE_SPECS, f"unsupported probe direction {direction!r}")
    _require(_is_strict_int(burst_tbs) and burst_tbs >= 1, f"burst_tbs must be >= 1, got {burst_tbs!r}")
    _require(_is_strict_int(guard_bb) and guard_bb >= 0, f"guard_bb must be >= 0, got {guard_bb!r}")
    _require(_is_strict_int(peak) and 1 <= peak <= 32767, f"peak must be in [1, 32767], got {peak!r}")

    spec = dict(PROBE_SPECS[direction])
    fs = int(spec["fs"])
    step = int(spec["step"])
    n = fs // 1000
    amp = float(spec["amp"])
    f0 = float(spec["center_hz"] - spec["offset_hz"])
    f1 = float(spec["center_hz"] + spec["offset_hz"])
    _require(abs(f0 * n / fs - round(f0 * n / fs)) < 1e-9, "tone f0 must complete integer cycles in 1 ms")
    _require(abs(f1 * n / fs - round(f1 * n / fs)) < 1e-9, "tone f1 must complete integer cycles in 1 ms")

    t_tone = np.arange(n, dtype=np.float64) / fs
    tone0 = np.exp(1j * 2.0 * math.pi * f0 * t_tone).astype(np.complex64)
    tone1 = np.exp(1j * 2.0 * math.pi * f1 * t_tone).astype(np.complex64)
    t_marks = _preamble_specs(fs)

    bb_frames: list[np.ndarray] = []
    for b in range(burst_tbs):
        buf = np.zeros((2, 2 * n), dtype=np.complex64)
        m0 = framing.marker(801 + 2 * b, fs, True)
        m1 = framing.marker(802 + 2 * b, fs, True)
        buf[0, t_marks[0][0] : t_marks[0][0] + len(m0)] = amp * m0
        buf[1, t_marks[1][0] : t_marks[1][0] + len(m1)] = amp * m1
        buf[0, n:] = amp * tone0
        buf[1, n:] = amp * tone1
        bb_frames.append(buf)

    bb_full = np.ascontiguousarray(np.concatenate(bb_frames, axis=1), dtype=np.complex64)
    rf_float = _cyclic_resample_up(bb_full, step=step, guard_bb=guard_bb, backend=backend)
    tx_ci16, scale_rf_per_bb = _quantize_ci16(rf_float, peak)
    resample_meta = dsp.resample_poly_metadata(step, guard_bb=guard_bb, backend=backend)
    return {
        "tx_ci16": tx_ci16,
        "bb_full": bb_full,
        "rf_float": rf_float,
        "spec": {
            **spec,
            "direction": direction,
            "n": n,
            "rate": RATE,
            "burst_tbs": int(burst_tbs),
            "guard_bb": int(guard_bb),
            "period_rf": int(2 * n * burst_tbs * step),
            "peak": int(peak),
            "marker_amp_bb": amp,
            "tone_amp_bb": amp,
            "scale_rf_per_bb": float(scale_rf_per_bb),
            "tone_f0_hz": f0,
            "tone_f1_hz": f1,
            "tone_delta_f_hz": f1 - f0,
            "cp0_len_bb": int(spec["cp0_len"]),
        },
        "resample_metadata": resample_meta,
    }


def _first_cp_comparison(
    raw: np.ndarray,
    slot_rf: int,
    n: int,
    step: int,
    cp0_len: int,
    guard_bb: int,
    tone0_ref: np.ndarray,
    backend: str,
) -> dict[str, Any]:
    guard_rf = guard_bb * step
    data_guarded = raw[:, slot_rf - guard_rf : slot_rf + n * step + guard_rf]
    iq_aligned = _to_host_np(dsp.resample_poly(data_guarded, 1, step, axis=1, backend=backend))[
        :, guard_bb : guard_bb + n
    ]
    iq_unguarded = _to_host_np(
        dsp.resample_poly(raw[:, slot_rf : slot_rf + n * step], 1, step, axis=1, backend=backend)
    )
    shift = step // 2
    iq_shifted: Optional[np.ndarray] = None
    if (
        shift > 0
        and slot_rf - guard_rf + shift >= 0
        and slot_rf + n * step + guard_rf + shift <= raw.shape[1]
    ):
        data_shifted = raw[:, slot_rf - guard_rf + shift : slot_rf + n * step + guard_rf + shift]
        iq_shifted = _to_host_np(dsp.resample_poly(data_shifted, 1, step, axis=1, backend=backend))[
            :, guard_bb : guard_bb + n
        ]

    def _rel_err_db(a: np.ndarray, b: np.ndarray) -> float:
        num = float(np.sum(np.abs(a - b) ** 2))
        den = float(np.sum(np.abs(a) ** 2))
        if num <= 0.0:
            return -300.0
        return float(10.0 * math.log10(num / max(den, 1e-30)))

    ref_proj = np.vdot(tone0_ref, iq_aligned[0]) / n
    interior_diff = iq_aligned[0, cp0_len:-cp0_len] - iq_unguarded[0, cp0_len:-cp0_len]
    cp_diff = iq_aligned[0, :cp0_len] - iq_unguarded[0, :cp0_len]
    out: dict[str, Any] = {
        "shared_slot_rf": int(slot_rf),
        "shared_decimation_phase": int(slot_rf % step),
        "cp0_len_bb": int(cp0_len),
        "unguarded_full_nmse_db": _rel_err_db(iq_aligned, iq_unguarded),
        "unguarded_first_cp_nmse_db": _rel_err_db(iq_aligned[:, :cp0_len], iq_unguarded[:, :cp0_len]),
        "unguarded_interior_rms_ratio": float(
            np.sqrt(np.mean(np.abs(cp_diff) ** 2))
            / max(np.sqrt(np.mean(np.abs(interior_diff) ** 2)), 1e-18)
        ),
        "aligned_ch0_tone0_abs": float(abs(ref_proj)),
    }
    if iq_shifted is not None:
        out["half_step_shift_samples_rf"] = int(shift)
        out["half_step_shift_first_cp_nmse_db"] = _rel_err_db(
            iq_aligned[:, :cp0_len], iq_shifted[:, :cp0_len]
        )
        out["half_step_shift_full_nmse_db"] = _rel_err_db(iq_aligned, iq_shifted)
    return out


def analyze_probe(
    raw_rf: np.ndarray,
    *,
    direction: str,
    burst_tbs: int = BURST_TBS,
    guard_bb: int = GUARD_BB,
    expected_port_order: Optional[tuple[int, int]] = (0, 1),
    peak: int = DEFAULT_PEAK,
    scale_rf_per_bb: Optional[float] = None,
    backend: str = "auto",
) -> dict[str, Any]:
    """Analyze a dual-channel Stage 1 probe capture for timing, isolation, phase, CFO, and CP."""
    _require(direction in PROBE_SPECS, f"unsupported probe direction {direction!r}")
    exp_order = _validate_port_order(expected_port_order)
    raw = np.asarray(raw_rf, dtype=np.complex64)
    _require(raw.ndim == 2 and raw.shape[0] == 2 and raw.shape[1] >= 1, f"invalid raw_rf shape {raw.shape}")

    spec = PROBE_SPECS[direction]
    fs = int(spec["fs"])
    step = int(spec["step"])
    n = fs // 1000
    amp = float(spec["amp"])
    cp0_len = int(spec["cp0_len"])
    f0 = float(spec["center_hz"] - spec["offset_hz"])
    f1 = float(spec["center_hz"] + spec["offset_hz"])
    guard_rf = guard_bb * step
    sub_len_rf = 2 * n * step

    if scale_rf_per_bb is None:
        probe_wave = build_probe_waveform(
            direction,
            burst_tbs=burst_tbs,
            guard_bb=guard_bb,
            peak=peak,
            backend=backend,
        )
        scale = float(probe_wave["spec"]["scale_rf_per_bb"])
    else:
        scale = float(scale_rf_per_bb)
    norm_amp = amp * scale

    resample_meta = dsp.resample_poly_metadata(step, guard_bb=guard_bb, backend=backend)
    search_bp_meta = dsp.search_bandpass_metadata(fs) if fs == 61_440_000 else None

    # Pass expected_port_order=None so swapped cabling is measured and reported explicitly.
    acq = framing.acquire_mimo_burst(
        raw,
        fs=fs,
        step=step,
        amp=amp,
        burst_tbs=burst_tbs,
        guard_bb=guard_bb,
        expected_port_order=None,
        narrowband=True,
        backend=backend,
    )
    if not acq["synced"]:
        return {
            "synced": False,
            "direction": direction,
            "fs": fs,
            "step": step,
            "rate": RATE,
            "origin_rf": int(acq["origin_rf"]),
            "port_map": acq["port_map"],
            "expected_port_order": list(exp_order) if exp_order is not None else None,
            "port_order_ok": False,
            "hits": acq["hits"],
            "resample_metadata": resample_meta,
            "search_bandpass_metadata": search_bp_meta,
            "subframes": [],
        }

    origin = int(acq["origin_rf"])
    k_min = math.ceil((guard_rf - origin) / sub_len_rf)
    k_max = math.floor((raw.shape[1] - guard_rf - sub_len_rf - origin) / sub_len_rf)
    t_marks = [t_off for t_off, _m in _preamble_specs(fs)]
    t_tone = np.arange(n, dtype=np.float64) / fs
    e0 = np.exp(1j * 2.0 * math.pi * f0 * t_tone)
    e1 = np.exp(1j * 2.0 * math.pi * f1 * t_tone)

    rf_markers = {
        (b, tx_i): _to_host_np(
            dsp.resample_poly(framing.marker(801 + 2 * b + tx_i, fs, True), step, 1, backend=backend)
        )
        for b in range(burst_tbs)
        for tx_i in (0, 1)
    }

    p0_rx, p1_rx = (0, 1) if exp_order is None else exp_order
    rows: list[dict[str, Any]] = []
    h00_list: list[complex] = []
    h11_list: list[complex] = []
    rel_phase_raw_rad: list[float] = []
    rel_phase_comp_rad: list[float] = []
    rel_amp_db_list: list[float] = []
    delta_tau_rf_list: list[float] = []
    first_cp_cmp: Optional[dict[str, Any]] = None
    search_half = 16 * step

    for seq_idx, k in enumerate(range(k_min, k_max + 1)):
        sub_rf = origin + k * sub_len_rf
        b = k % burst_tbs
        H_tdm = np.zeros((2, 2), dtype=np.complex128)
        taus_rf = [0.0, 0.0]
        peak_rx = [0, 0]
        for tx_i in (0, 1):
            m_rf = rf_markers[(b, tx_i)].astype(np.complex128)
            m_energy = float(np.sum(np.abs(m_rf) ** 2))
            p_exp = sub_rf + t_marks[tx_i] * step
            w0 = max(0, p_exp - search_half)
            w1 = min(raw.shape[1], p_exp + len(m_rf) + search_half)
            corrs = [
                _to_host_np(
                    dsp.correlate(
                        raw[rx_j, w0:w1].astype(np.complex128),
                        m_rf,
                        mode="valid",
                        method="fft",
                        backend=backend,
                    )
                )
                / (m_energy * norm_amp)
                for rx_j in (0, 1)
            ]
            mags = [np.abs(c) for c in corrs]
            peaks = [float(np.max(mg)) for mg in mags]
            best_j = int(np.argmax(peaks))
            peak_rx[tx_i] = best_j
            u_max = int(np.argmax(mags[best_j]))
            frac, _ = framing.parabolic_peak(mags[best_j], u_max)
            taus_rf[tx_i] = float(w0 + u_max + frac - p_exp)
            for rx_j in (0, 1):
                H_tdm[rx_j, tx_i] = corrs[rx_j][u_max]

        delta_tau_rf = taus_rf[1] - taus_rf[0]
        delta_tau_rf_list.append(delta_tau_rf)

        tone_rf = sub_rf + n * step
        tone_guarded = raw[:, tone_rf - guard_rf : tone_rf + n * step + guard_rf]
        iq_tone = _to_host_np(
            dsp.resample_poly(tone_guarded, 1, step, axis=1, backend=backend)
        )[:, guard_bb : guard_bb + n]
        H_fdm = np.zeros((2, 2), dtype=np.complex128)
        for rx_j in (0, 1):
            sig = iq_tone[rx_j].astype(np.complex128)
            H_fdm[rx_j, 0] = np.vdot(e0, sig) / (n * norm_amp)
            H_fdm[rx_j, 1] = np.vdot(e1, sig) / (n * norm_amp)

        if first_cp_cmp is None:
            first_cp_cmp = _first_cp_comparison(
                raw, tone_rf, n, step, cp0_len, guard_bb, e0, backend
            )

        h00, h11 = H_fdm[p0_rx, 0], H_fdm[p1_rx, 1]
        h01, h10 = H_fdm[p0_rx, 1], H_fdm[p1_rx, 0]
        h00_list.append(h00)
        h11_list.append(h11)

        ratio = h11 / h00 if abs(h00) > 1e-12 else 0j
        ratio_comp = ratio * np.exp(1j * 2.0 * math.pi * (f1 * taus_rf[1] - f0 * taus_rf[0]) / RATE)
        rel_phase_raw_rad.append(float(np.angle(ratio)))
        rel_phase_comp_rad.append(float(np.angle(ratio_comp)))
        rel_amp_db_list.append(float(20.0 * math.log10(max(abs(h11), 1e-12) / max(abs(h00), 1e-12))))

        rows.append(
            {
                "seq_idx": seq_idx,
                "cyclic_k": int(k),
                "pattern_b": int(b),
                "sub_rf": int(sub_rf),
                "tone_rf": int(tone_rf),
                "shared_decimation_phase": int(tone_rf % step),
                "tdm_port_map": peak_rx,
                "tdm_tau0_rf": taus_rf[0],
                "tdm_tau1_rf": taus_rf[1],
                "tdm_delta_tau_rf": delta_tau_rf,
                "tdm_delta_tau_ns": delta_tau_rf / RATE * 1e9,
                "tdm_h_abs": np.abs(H_tdm).tolist(),
                "tdm_iso_tx0_db": float(
                    20.0 * math.log10(max(abs(H_tdm[p0_rx, 0]), 1e-12) / max(abs(H_tdm[p1_rx, 0]), 1e-12))
                ),
                "tdm_iso_tx1_db": float(
                    20.0 * math.log10(max(abs(H_tdm[p1_rx, 1]), 1e-12) / max(abs(H_tdm[p0_rx, 1]), 1e-12))
                ),
                "fdm_h_real": H_fdm.real.tolist(),
                "fdm_h_imag": H_fdm.imag.tolist(),
                "fdm_h_abs": np.abs(H_fdm).tolist(),
                "fdm_iso_tx0_db": float(
                    20.0 * math.log10(max(abs(h00), 1e-12) / max(abs(h10), 1e-12))
                ),
                "fdm_iso_tx1_db": float(
                    20.0 * math.log10(max(abs(h11), 1e-12) / max(abs(h01), 1e-12))
                ),
                "fdm_rel_phase_deg": float(np.degrees(np.angle(ratio))),
                "fdm_rel_phase_delay_comp_deg": float(np.degrees(np.angle(ratio_comp))),
                "fdm_rel_amp_db": rel_amp_db_list[-1],
            }
        )

    _require(len(rows) >= 1, "no complete probe subframes inside captured business window")
    unwrapped_raw_deg = np.degrees(np.unwrap(rel_phase_raw_rad))
    unwrapped_comp_deg = np.degrees(np.unwrap(rel_phase_comp_rad))
    tau0_mean_rf = float(np.mean([r["tdm_tau0_rf"] for r in rows]))
    tau1_mean_rf = float(np.mean([r["tdm_tau1_rf"] for r in rows]))
    ratio_mean_comp = np.mean(
        [
            (h11 / h00 if abs(h00) > 1e-12 else 0j)
            * np.exp(1j * 2.0 * math.pi * (f1 * tau1_mean_rf - f0 * tau0_mean_rf) / RATE)
            for h00, h11 in zip(h00_list, h11_list)
        ]
    )
    dt_sub_s = 2.0 * n / fs

    def _cfo_hz(vals: list[complex]) -> Optional[float]:
        if len(vals) < 2:
            return None
        arr = np.asarray(vals, dtype=np.complex128)
        dphi = float(np.angle(np.mean(np.conj(arr[:-1]) * arr[1:])))
        return float(dphi / (2.0 * math.pi * dt_sub_s))

    tdm_h_abs_mean = np.mean([r["tdm_h_abs"] for r in rows], axis=0)
    fdm_h_abs_mean = np.mean([r["fdm_h_abs"] for r in rows], axis=0)
    if exp_order is None:
        port_order_tdm_ok = all(sorted(r["tdm_port_map"]) == [0, 1] for r in rows)
        port_order_fdm_ok = True
    else:
        port_order_tdm_ok = all(r["tdm_port_map"] == list(exp_order) for r in rows)
        port_order_fdm_ok = bool(
            fdm_h_abs_mean[p0_rx, 0] > fdm_h_abs_mean[p1_rx, 0]
            and fdm_h_abs_mean[p1_rx, 1] > fdm_h_abs_mean[p0_rx, 1]
        )

    return {
        "synced": True,
        "direction": direction,
        "fs": fs,
        "step": step,
        "rate": RATE,
        "origin_rf": origin,
        "shared_decimation_phase": int(origin % step),
        "port_map": acq["port_map"],
        "expected_port_order": list(exp_order) if exp_order is not None else None,
        "port_order_tdm_ok": port_order_tdm_ok,
        "port_order_fdm_ok": port_order_fdm_ok,
        "port_order_ok": bool(port_order_tdm_ok and port_order_fdm_ok),
        "hits": acq["hits"],
        "captured_subframes": len(rows),
        "tdm_h_abs_mean": tdm_h_abs_mean.tolist(),
        "tdm_iso_tx0_db_mean": float(np.mean([r["tdm_iso_tx0_db"] for r in rows])),
        "tdm_iso_tx1_db_mean": float(np.mean([r["tdm_iso_tx1_db"] for r in rows])),
        "tdm_delta_tau_rf_mean": float(np.mean(delta_tau_rf_list)),
        "tdm_delta_tau_rf_std": float(np.std(delta_tau_rf_list)),
        "tdm_delta_tau_ns_mean": float(np.mean(delta_tau_rf_list) / RATE * 1e9),
        "fdm_h_abs_mean": fdm_h_abs_mean.tolist(),
        "fdm_iso_tx0_db_mean": float(np.mean([r["fdm_iso_tx0_db"] for r in rows])),
        "fdm_iso_tx1_db_mean": float(np.mean([r["fdm_iso_tx1_db"] for r in rows])),
        "rel_phase_deg_mean": float(np.mean(unwrapped_raw_deg)),
        "rel_phase_deg_std": float(np.std(unwrapped_raw_deg)),
        "rel_phase_deg_ptp": float(np.ptp(unwrapped_raw_deg)),
        "rel_phase_delay_comp_deg_mean": float(np.degrees(np.angle(ratio_mean_comp))),
        "rel_phase_delay_comp_deg_std": float(np.std(unwrapped_comp_deg)),
        "rel_amp_db_mean": float(np.mean(rel_amp_db_list)),
        "rel_amp_db_std": float(np.std(rel_amp_db_list)),
        "cfo_port0_hz": _cfo_hz(h00_list),
        "cfo_port1_hz": _cfo_hz(h11_list),
        "cfo_unambiguous_range_hz": [-0.5 / dt_sub_s, 0.5 / dt_sub_s],
        "resample_metadata": resample_meta,
        "search_bandpass_metadata": search_bp_meta,
        "first_cp_comparison": first_cp_cmp,
        "subframes": rows,
    }


def _validate_mimo_hw_settings(
    mode: str,
    *,
    lo_hz: int,
    att_db: float,
    gain_db: float,
    bw_hz: int,
    lib_path: Optional[Path | str],
    confirm_coax_mimo: bool,
    confirm_ota_mimo: bool,
    warm: int,
    count: int,
) -> None:
    if mode == "sim":
        _require(
            not confirm_coax_mimo and not confirm_ota_mimo,
            "hardware confirm flags are invalid in sim mode",
        )
        return
    if mode == "coax":
        _require(not confirm_ota_mimo, "confirm_ota_mimo is invalid in coax mode")
        profile = bhsdr_ctypes.COAX_2X2_PROFILE
        confirm = confirm_coax_mimo
        eff_bw: Optional[int] = None
    else:
        _require(not confirm_coax_mimo, "confirm_coax_mimo is invalid in ota mode")
        profile = bhsdr_ctypes.OTA_2X2_PROFILE
        confirm = confirm_ota_mimo
        eff_bw = int(bw_hz)
    bhsdr_ctypes.validate_capture_settings(
        profile,
        lo_hz=lo_hz,
        att_db=att_db,
        gain_db=gain_db,
        tx_ci16=None,
        confirm=confirm,
        bw_hz=eff_bw,
        warm=warm,
        count=count,
    )
    bhsdr_ctypes._resolve_library_path(lib_path)


def run_mimo_probe(
    mode: str,
    out_dir: Path | str,
    *,
    direction: str = "pdsch",
    lo_hz: int = DEFAULT_LO_HZ,
    att_db: float = DEFAULT_ATT_DB,
    gain_db: float = DEFAULT_GAIN_DB,
    peak: int = DEFAULT_PEAK,
    lib_path: Optional[Path | str] = None,
    confirm_coax_mimo: bool = False,
    confirm_ota_mimo: bool = False,
    warm: int = DEFAULT_WARM,
    count: int = DEFAULT_COUNT,
    keep_raw: bool = False,
    sim_dt: int = 142,
    sim_startup_gap: int = 0,
    sim_snr_db: Optional[float] = None,
    sim_phase_deg: float = 25.0,
    sim_cfo_hz: float = 0.0,
    sim_crosstalk: float = 0.03,
    sim_delay_ch1_rf: float = 2.35,
    sim_seed: int = 9001,
    expected_port_order: Optional[tuple[int, int]] = (0, 1),
    root: Optional[Path | str] = None,
    backend: str = "auto",
) -> dict[str, Any]:
    """Run Stage 1 dual-channel probe in ``sim``, ``coax``, or ``ota`` mode."""
    _require(mode in ("sim", "coax", "ota"), f"unsupported probe mode {mode!r}")
    _require(direction in PROBE_SPECS, f"unsupported probe direction {direction!r}")
    spec = PROBE_SPECS[direction]
    min_blocks = _min_blocks_for_burst(int(spec["fs"]), int(spec["step"]), BURST_TBS)
    _require(
        _is_strict_int(count) and count >= min_blocks,
        f"B={BURST_TBS} cyclic probe requires count >= {min_blocks} business blocks, got {count!r}",
    )
    _validate_mimo_hw_settings(
        mode,
        lo_hz=lo_hz,
        att_db=att_db,
        gain_db=gain_db,
        bw_hz=int(spec["bw_hz"]),
        lib_path=lib_path,
        confirm_coax_mimo=confirm_coax_mimo,
        confirm_ota_mimo=confirm_ota_mimo,
        warm=warm,
        count=count,
    )

    folder = Path(out_dir)
    folder.mkdir(parents=True, exist_ok=True)
    probe_wave = build_probe_waveform(
        direction,
        burst_tbs=BURST_TBS,
        guard_bb=GUARD_BB,
        peak=peak,
        backend=backend,
    )
    tx_ci16 = probe_wave["tx_ci16"]

    if mode == "sim":
        _require(
            not confirm_coax_mimo and not confirm_ota_mimo,
            "hardware confirm flags are invalid in sim mode",
        )
        eff_snr_db: Optional[float] = 40.0 if sim_snr_db is None else float(sim_snr_db)
        if math.isinf(eff_snr_db) and eff_snr_db > 0:
            eff_snr_db = None
        ph = math.radians(sim_phase_deg)
        h_sim = np.array(
            [
                [0.92, sim_crosstalk * 1j],
                [sim_crosstalk * np.exp(-1j * 0.4), 0.86 * np.exp(1j * ph)],
            ],
            dtype=np.complex128,
        )
        slab, host_times = _simulate_rf_slab(
            tx_ci16,
            warm=warm,
            count=count,
            dt=sim_dt,
            startup_gap=sim_startup_gap,
            h_matrix=h_sim,
            snr_db=eff_snr_db,
            cfo_hz=sim_cfo_hz,
            delay_ch1_rf=sim_delay_ch1_rf,
            seed=sim_seed,
        )
        siso.write_json(
            folder / "capture.json",
            {
                "mode": "sim",
                "rate": RATE,
                "n": BLOCK_SAMPLES,
                "warm": warm,
                "count": count,
                "sim_params": {
                    "dt": sim_dt,
                    "startup_gap_samples": sim_startup_gap,
                    "phase_deg": sim_phase_deg,
                    "cfo_hz": sim_cfo_hz,
                    "crosstalk": sim_crosstalk,
                    "snr_db": eff_snr_db,
                    "delay_ch1_rf": sim_delay_ch1_rf,
                    "seed": sim_seed,
                },
                "times": host_times,
            },
            overwrite=True,
        )
        raw_rf, device_report = continuity.analyze_and_split(
            slab,
            out_dir=folder,
            warm=warm,
            count=count,
            expected_channels=(0, 1),
            sample_rate_hz=RATE,
            block_samples=BLOCK_SAMPLES,
            host_times=host_times,
            keep_raw=keep_raw,
        )
    elif mode == "coax":
        _require(not confirm_ota_mimo, "confirm_ota_mimo is invalid in coax mode")
        raw_rf, device_report = bhsdr_ctypes.capture_coax_2x2(
            tx_ci16,
            out_dir=folder,
            lib_path=lib_path,
            lo_hz=lo_hz,
            att_db=att_db,
            gain_db=gain_db,
            confirm_coax_mimo=confirm_coax_mimo,
            warm=warm,
            count=count,
            keep_raw=keep_raw,
        )
    else:
        _require(not confirm_coax_mimo, "confirm_coax_mimo is invalid in ota mode")
        raw_rf, device_report = bhsdr_ctypes.capture_ota_2x2(
            tx_ci16,
            out_dir=folder,
            lo_hz=lo_hz,
            att_db=att_db,
            gain_db=gain_db,
            bw_hz=int(spec["bw_hz"]),
            lib_path=lib_path,
            confirm_ota_mimo=confirm_ota_mimo,
            warm=warm,
            count=count,
            keep_raw=keep_raw,
        )

    analysis = analyze_probe(
        raw_rf,
        direction=direction,
        burst_tbs=BURST_TBS,
        guard_bb=GUARD_BB,
        expected_port_order=expected_port_order,
        peak=peak,
        scale_rf_per_bb=float(probe_wave["spec"]["scale_rf_per_bb"]),
        backend=backend,
    )
    subframes = analysis.pop("subframes")
    summary: dict[str, Any] = {
        **analysis,
        "mode": mode,
        "source_revision": siso.source_revision(Path(root) if root is not None else None),
        "probe_meta": probe_wave["spec"],
        "device_aligned_valid": device_report["aligned_valid"],
        "device_delta": device_report["delta"],
        "device_clips": device_report["clips"],
    }
    siso.write_json(folder / "probe_summary.json", summary, overwrite=True)
    siso.write_json(folder / "subframes.json", subframes, overwrite=True)
    return summary


# ---------------------------------------------------------------------------
# Stage 2: Dual-layer MIMO framing, decoding, replay, and batch summary
# ---------------------------------------------------------------------------


def frame_burst(
    slots_bb: Sequence[np.ndarray],
    *,
    fs: int,
    step: int,
    amp: float,
    burst_tbs: int = BURST_TBS,
    guard_bb: int = GUARD_BB,
    peak: int = DEFAULT_PEAK,
    backend: str = "auto",
) -> dict[str, Any]:
    """Assemble 10 ms cyclic TDM preamble + ``burst_tbs`` data slots and resample to CI16."""
    _require(_is_strict_int(fs) and fs > 0 and fs % 1000 == 0, f"invalid fs {fs!r}")
    _require(_is_strict_int(step) and step >= 1, f"invalid step {step!r}")
    _require(_is_strict_int(burst_tbs) and burst_tbs >= 1, f"invalid burst_tbs {burst_tbs!r}")
    _require(_is_strict_int(guard_bb) and guard_bb >= 0, f"invalid guard_bb {guard_bb!r}")
    _require(_is_strict_int(peak) and 1 <= peak <= 32767, f"peak must be in [1, 32767], got {peak!r}")
    amp_f = float(amp)
    _require(math.isfinite(amp_f) and amp_f > 0.0, f"amp must be positive and finite, got {amp!r}")
    _require(len(slots_bb) == burst_tbs, f"expected {burst_tbs} slots, got {len(slots_bb)}")

    n = fs // 1000
    t_marks = _preamble_specs(fs)
    bb_frames: list[np.ndarray] = []
    for i, slot in enumerate(slots_bb):
        arr = np.asarray(slot, dtype=np.complex64)
        _require(
            arr.shape == (2, n) and bool(np.all(np.isfinite(arr))),
            f"slot {i} must be finite complex64 with shape (2, {n}), got {arr.shape}",
        )
        buf = np.zeros((2, 2 * n), dtype=np.complex64)
        for j, (t_off, _m) in enumerate(t_marks):
            m = framing.marker(801 + 2 * i + j, fs, True)
            buf[j, t_off : t_off + len(m)] = amp_f * m
        buf[:, n:] = arr
        bb_frames.append(buf)

    bb_full = np.ascontiguousarray(np.concatenate(bb_frames, axis=1), dtype=np.complex64)
    rf_float = _cyclic_resample_up(bb_full, step=step, guard_bb=guard_bb, backend=backend)
    tx_ci16, scale_rf_per_bb = _quantize_ci16(rf_float, peak)
    return {
        "tx_ci16": tx_ci16,
        "bb_full": bb_full,
        "rf_float": rf_float,
        "fs": int(fs),
        "step": int(step),
        "n": n,
        "amp": amp_f,
        "burst_tbs": int(burst_tbs),
        "guard_bb": int(guard_bb),
        "period_rf": int(bb_full.shape[1] * step),
        "peak": int(peak),
        "scale_rf_per_bb": float(scale_rf_per_bb),
        "resample_metadata": dsp.resample_poly_metadata(step, guard_bb=guard_bb, backend=backend),
    }


def _rx_outcome(idx: int, tb: np.ndarray, rx: Any, to_host: Any) -> dict[str, Any]:
    out = to_host(rx.tb_bytes)
    if out is None or out.shape != tb.shape:
        return {
            "id": idx,
            "state": "missing",
            "missing": True,
            "crc_ok": False,
            "error_bits": None,
            "tb_match": False,
        }
    _require(out.dtype == np.uint8, f"unexpected decoded TB dtype {out.dtype}")
    error_bits = int(np.unpackbits(tb ^ out).sum())
    crc_ok = bool(rx.tb_crc_ok)
    iterations = [int(cb["iterations"]) for cb in rx.diagnostics["coding"]["codeblocks"]]
    return {
        "id": idx,
        "state": "complete",
        "missing": False,
        "crc_ok": crc_ok,
        "error_bits": error_bits,
        "tb_match": error_bits == 0,
        "output_sha256": _sha256_bytes(out),
        "iterations": iterations,
    }


def _infer_band(cfg: Mapping[str, Any], dft_size: int) -> tuple[int, int]:
    if cfg["direction"] == "pusch" and dft_size == 4096:
        return MIMO_CONFIGS["pusch_tpmi0"]["band"]
    if cfg["direction"] == "pdsch" and dft_size == 512:
        return MIMO_CONFIGS["pdsch"]["band"]
    half_rb = int(cfg["rb_count"]) * 6
    center = int(cfg["rb_start"] + cfg["rb_count"] // 2) * 12
    return (max(0, center - half_rb), min(dft_size, center + half_rb))


def decode_slot(
    srs: SrsEnv,
    cfg: Mapping[str, Any],
    rx_bb: np.ndarray,
    tx_ref: Mapping[str, Any],
    *,
    dft_size: int,
    out_dir: Optional[Path | str] = None,
    save_artifacts: bool = True,
    slot_meta: Optional[Mapping[str, Any]] = None,
    band: Optional[tuple[int, int]] = None,
    expected_erased: Optional[int] = None,
) -> dict[str, Any]:
    """Demodulate and decode one aligned ``complex64 (2, n)`` 2x2 MIMO slot."""
    iq_c = np.ascontiguousarray(rx_bb, dtype=np.complex64)
    _require(
        iq_c.ndim == 2 and iq_c.shape[0] == 2 and iq_c.shape[1] >= 1 and bool(np.all(np.isfinite(iq_c))),
        f"rx_bb must be finite complex64 with shape (2, n), got {iq_c.shape}",
    )
    up = cfg["direction"] == "pusch"
    cfg_dict = dict(cfg)
    demod = srs.OfdmDemodulator(0, cfg_dict["grid_n_rb"], int(dft_size), scale=1 / int(dft_size))
    rx_fn = srs.sch.pusch_rx if up else srs.sch.pdsch_rx_offline

    dest: Optional[Path] = None
    if save_artifacts and out_dir is not None:
        dest = Path(out_dir)
        dest.mkdir(parents=True, exist_ok=True)
        np.save(dest / "rx.npy", iq_c, allow_pickle=False)

    grid = demod.demodulate_batch(srs.xp.asarray(iq_c), 1, cfg_dict["slot_index"])[0]
    _sync_device(srs.xp, srs.gpu)
    t0 = time.perf_counter_ns()
    rx = rx_fn(grid, cfg_dict)
    _sync_device(srs.xp, srs.gpu)
    rx_only_ms = (time.perf_counter_ns() - t0) / 1e6

    host_fallback = rx.diagnostics.get("host_payload_fallback")
    if srs.backend == "cupy" and "host_payload_fallback" in rx.diagnostics:
        _require(
            host_fallback is False,
            f"unexpected host_payload_fallback={host_fallback!r} on cupy backend",
        )

    tb = np.asarray(tx_ref["tb"], dtype=np.uint8)
    idx = int(tx_ref.get("id", 0))
    row = _rx_outcome(idx, tb, rx, srs.to_host)
    row.update(
        {
            "seed": int(tx_ref["seed"]) if "seed" in tx_ref else None,
            "payload_sha256": str(tx_ref.get("payload_sha256") or _sha256_bytes(tb)),
            "synced": True,
            "rx_iq_sha256": _sha256_bytes(iq_c),
            "rx_only_ms": float(rx_only_ms),
            "backend": srs.backend,
            "actual_xp": str(srs.xp.__name__),
            "payload_backend": rx.diagnostics.get("payload_backend"),
            "host_payload_fallback": host_fallback,
        }
    )
    if slot_meta is not None:
        row.update(
            {
                "raw_slice_sha256": slot_meta.get("raw_slice_sha256"),
                "slot_rf": int(slot_meta["slot_rf"]) if "slot_rf" in slot_meta else None,
                "decimation_phase": (
                    int(slot_meta["decimation_phase"]) if "decimation_phase" in slot_meta else None
                ),
                "gain_rf": float(slot_meta["gain_rf"]) if "gain_rf" in slot_meta else None,
            }
        )

    decoded_bytes = srs.to_host(rx.tb_bytes)
    if dest is not None and decoded_bytes is not None:
        np.save(dest / "decoded.npy", decoded_bytes, allow_pickle=False)

    st = rx.stages
    k = srs.to_host(st["data_k"]).ravel()
    l = srs.to_host(st["data_l"]).ravel()
    keep = np.ones(k.size, dtype=bool) if not up else (k != cfg_dict["dc_position"])
    erased = int((~keep).sum())
    if expected_erased is not None:
        _require(erased == int(expected_erased), f"unexpected DC erased count {erased} != {expected_erased}")

    H_full = srs.to_host(st["channel_estimate"])
    H = np.ascontiguousarray(H_full[:, :, l[keep], k[keep]].transpose(2, 0, 1))
    if dest is not None:
        np.save(dest / "H_eff.npy", H, allow_pickle=False)
    cond = np.linalg.cond(H)

    noise_variances = srs.to_host(st["noise_variances"]).astype(np.float32)
    eq_var_all = srs.to_host(st["equalized_variance"]).reshape(-1, 2).astype(np.float32)
    eq_var_keep = eq_var_all[keep]
    dc_var_all_posinf = bool(np.all(np.isposinf(eq_var_all[~keep]))) if erased > 0 else True

    eq = srs.to_host(st["equalized_symbols"]).reshape(-1, 2)[keep]
    expected = np.asarray(tx_ref["layer_symbols"]).reshape(2, -1).T[keep]
    evm_err_energy = np.sum(np.abs(eq - expected) ** 2, axis=0)
    evm_ref_energy = np.sum(np.abs(expected) ** 2, axis=0)
    evm = 100.0 * np.sqrt(evm_err_energy / np.maximum(evm_ref_energy, 1e-30))

    llr_raw = srs.to_host(st["data_llr"])
    bits_raw = np.asarray(tx_ref["rate_matched_bits"])
    _require(
        llr_raw.size == bits_raw.size and llr_raw.size % k.size == 0,
        f"unexpected LLR/bit sizes: llr={llr_raw.size}, bits={bits_raw.size}, n_re={k.size}",
    )
    bits_per_re = llr_raw.size // k.size
    llr = llr_raw.reshape(-1, bits_per_re)
    bits = bits_raw.reshape(-1, bits_per_re)
    dc_erased_all_zero = bool(np.all(llr[~keep] == 0)) if erased > 0 else True
    if erased > 0:
        _require(
            dc_erased_all_zero,
            f"PUSCH DC LLR erasure failed (nonzero LLR at DC) for TB {idx}",
        )
        _require(
            dc_var_all_posinf,
            f"PUSCH DC equalized_variance must be +inf for TB {idx}",
        )
    pre_errors = int(((llr[keep] <= 0) != bits[keep]).sum())
    pre_bits = int(bits_per_re * keep.sum())

    if dest is not None:
        np.savez(
            dest / "metrics.npz",
            eq=eq,
            expected=expected,
            eq_var=eq_var_all,
            k=k,
            l=l,
            keep=keep,
            data_llr=llr,
            noise_variances=noise_variances,
        )

    b0, b1 = _infer_band(cfg_dict, int(dft_size)) if band is None else (int(band[0]), int(band[1]))
    samples = np.asarray(tx_ref["samples"], dtype=np.complex64)
    spec_fft = srs.to_host(
        srs.xp.fft.fft(srs.xp.asarray(np.vstack((samples, iq_c))), axis=1)[:, slice(b0, b1)]
    ).astype(np.complex128)
    x_f, y_f = spec_fft[:2], spec_fft[2:]
    h_ls = y_f @ np.linalg.pinv(x_f)
    fit = h_ls @ x_f
    sinr_db = float(10.0 * math.log10(_energy(fit) / max(_energy(y_f - fit), 1e-30)))

    row.update(
        {
            "noise_variances": [float(v) for v in noise_variances],
            "eq_var_layer0_p50_min_max": _p50_min_max(eq_var_keep[:, 0]),
            "eq_var_layer1_p50_min_max": _p50_min_max(eq_var_keep[:, 1]),
            "dc_var_all_posinf": dc_var_all_posinf,
            "evm_pct": [float(v) for v in evm],
            "evm_err_energy": [float(v) for v in evm_err_energy],
            "evm_ref_energy": [float(v) for v in evm_ref_energy],
            "kappa_p50_p95_max": [float(v) for v in np.percentile(cond, [50, 95, 100])],
            "h_abs_mean": np.mean(np.abs(H), axis=0).tolist(),
            "h_real": h_ls.real.tolist(),
            "h_imag": h_ls.imag.tolist(),
            "sinr": sinr_db,
            "condition": float(np.linalg.cond(h_ls)),
            "erased": erased,
            "dc_erased_all_zero": dc_erased_all_zero,
            "pre_errors": pre_errors,
            "pre_bits": pre_bits,
            "ok": bool(row["crc_ok"] and row["tb_match"]),
        }
    )
    return row


def run_mimo_config(
    mode: str,
    config_name: str,
    out_dir: Path | str,
    *,
    seed: Optional[int] = None,
    lo_hz: int = DEFAULT_LO_HZ,
    att_db: float = DEFAULT_ATT_DB,
    gain_db: float = DEFAULT_GAIN_DB,
    peak: int = DEFAULT_PEAK,
    backoff: float = 0.0,
    lib_path: Optional[Path | str] = None,
    confirm_coax_mimo: bool = False,
    confirm_ota_mimo: bool = False,
    warm: int = DEFAULT_WARM,
    count: int = DEFAULT_COUNT,
    keep_raw: bool = True,
    sim_dt: int = 142,
    sim_startup_gap: int = 0,
    sim_shift: int = -1_562_730,
    sim_h: Optional[np.ndarray] = None,
    sim_snr_db: Optional[float] = None,
    expected_revision: Optional[str] = None,
    root: Optional[Path | str] = None,
    backend: str = "auto",
) -> dict[str, Any]:
    """Generate a B=5 dual-layer burst, verify H=I2 control, capture, and decode."""
    _require(mode in ("sim", "coax", "ota"), f"unsupported mode {mode!r}")
    _require(config_name in MIMO_CONFIGS, f"unknown MIMO config {config_name!r}")
    _require(0.0 <= float(backoff) <= 55.0, f"backoff must be in [0, 55], got {backoff!r}")
    spec = MIMO_CONFIGS[config_name]
    fs = int(spec["fs"])
    step = int(spec["step"])
    nfft = int(spec["nfft"])
    n = fs // 1000
    guard_rf = GUARD_BB * step
    min_blocks = _min_blocks_for_burst(fs, step, BURST_TBS)
    _require(
        _is_strict_int(count) and count >= min_blocks,
        f"B={BURST_TBS} cyclic burst requires count >= {min_blocks} business blocks, got {count!r}",
    )
    _validate_mimo_hw_settings(
        mode,
        lo_hz=lo_hz,
        att_db=att_db,
        gain_db=gain_db,
        bw_hz=int(spec["bw_hz"]),
        lib_path=lib_path,
        confirm_coax_mimo=confirm_coax_mimo,
        confirm_ota_mimo=confirm_ota_mimo,
        warm=warm,
        count=count,
    )

    eff_seed = int(spec["default_seed"]) if seed is None else int(seed)
    srs = _load_srs(root)
    revision = _check_revision(srs.root, expected_revision)
    source_dirty, git_status_lines = _git_is_dirty(srs.root)

    up = bool(spec["up"])
    cfg = srs.dual.config(up, spec["tpmi"])
    tx_args = dict(cfg)
    if not up:
        tx_args["precoding_weights"] = (
            srs.xp.asarray([[1, 1j], [1, -1j]], srs.xp.complex64) / 2
        )
    mod = srs.OfdmModulator(0, cfg["grid_n_rb"], nfft)
    demod = srs.OfdmDemodulator(0, cfg["grid_n_rb"], nfft, scale=1 / nfft)
    tx_fn = srs.sch.pusch_tx_offline if up else srs.sch.pdsch_tx
    rx_fn = srs.sch.pusch_rx if up else srs.sch.pdsch_rx_offline
    amp = float(spec["amp"]) * (10.0 ** (float(backoff) / 20.0))

    refs: list[dict[str, Any]] = []
    software: list[dict[str, Any]] = []
    slots_bb: list[np.ndarray] = []
    for i in range(BURST_TBS):
        tb = np.random.default_rng(eff_seed + i).integers(
            256, size=cfg["tbs_bits"] // 8, dtype=np.uint8
        )
        tx = tx_fn(srs.xp.asarray(tb), tx_args)
        samples = np.ascontiguousarray(
            srs.to_host(mod.modulate_batch(tx.grid[None], cfg["slot_index"])),
            dtype=np.complex64,
        )
        _require(samples.shape == (2, n), f"unexpected TX waveform shape {samples.shape}")
        grid = demod.demodulate_batch(srs.xp.asarray(samples), 1, cfg["slot_index"])[0]
        _sync_device(srs.xp, srs.gpu)
        t0 = time.perf_counter_ns()
        clean_rx = rx_fn(grid, cfg)
        _sync_device(srs.xp, srs.gpu)
        clean_ms = (time.perf_counter_ns() - t0) / 1e6
        clean = _rx_outcome(i, tb, clean_rx, srs.to_host)
        clean["seed"] = eff_seed + i
        clean["payload_sha256"] = _sha256_bytes(tb)
        clean["rx_only_ms"] = float(clean_ms)
        clean["ok"] = bool(clean["crc_ok"] and clean["tb_match"])
        _require(
            clean["ok"],
            f"software identity-channel control failed for {config_name} TB {i}: {clean}",
        )
        software.append(clean)
        refs.append(
            {
                "id": i,
                "seed": eff_seed + i,
                "tb": tb,
                "payload_sha256": clean["payload_sha256"],
                "samples": samples,
                "layer_symbols": np.ascontiguousarray(srs.to_host(tx.stages["layer_symbols"])),
                "rate_matched_bits": np.ascontiguousarray(srs.to_host(tx.stages["rate_matched_bits"])),
            }
        )
        slots_bb.append(samples)

    framed = frame_burst(
        slots_bb,
        fs=fs,
        step=step,
        amp=amp,
        burst_tbs=BURST_TBS,
        guard_bb=GUARD_BB,
        peak=peak,
        backend=backend,
    )
    tx_ci16 = framed["tx_ci16"]

    run_dir = Path(out_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    tx_path = run_dir / "tx.ci16"
    tx_ci16.tofile(tx_path)
    for ref in refs:
        sub = run_dir / str(ref["id"])
        sub.mkdir(exist_ok=True)
        np.savez(
            sub / "tx_expected.npz",
            tb=ref["tb"],
            samples=ref["samples"],
            layer_symbols=ref["layer_symbols"],
            rate_matched_bits=ref["rate_matched_bits"],
        )

    search_bp_meta = dsp.search_bandpass_metadata(fs) if fs == 61_440_000 else None
    plan: dict[str, Any] = {
        "schema_version": 1,
        "config_name": config_name,
        "direction": cfg["direction"],
        "tpmi": spec["tpmi"],
        "mode": mode,
        "seed": eff_seed,
        "count": BURST_TBS,
        "clean_pass": sum(1 for r in software if r["ok"]),
        "payloads": [r["payload_sha256"] for r in refs],
        "tx_sha256": siso.file_sha256(tx_path),
        "peak": int(peak),
        "backoff": float(backoff),
        "amp": float(amp),
        "scale_rf_per_bb": float(framed["scale_rf_per_bb"]),
        "lo_hz": int(lo_hz),
        "att_db": float(att_db),
        "gain_db": float(gain_db),
        "bw_hz": int(spec["bw_hz"]),
        "warm": int(warm),
        "blocks": int(count),
        "rate": RATE,
        "fs": fs,
        "step": step,
        "dft_size": nfft,
        "band": list(spec["band"]),
        "expected_erased": int(spec["expected_erased"]),
        "backend": srs.backend,
        "actual_xp": str(srs.xp.__name__),
        "xp_version": str(srs.xp.__version__),
        "revision": revision,
        "source_dirty": source_dirty,
        "git_status_porcelain": git_status_lines,
        "cfg": cfg,
        "resample_metadata": framed["resample_metadata"],
        "search_bandpass_metadata": search_bp_meta,
    }
    siso.write_json(run_dir / "plan.json", plan, overwrite=True)
    siso.write_json(run_dir / "software.json", software, overwrite=True)

    if mode == "sim":
        _require(
            not confirm_coax_mimo and not confirm_ota_mimo,
            "hardware confirm flags are invalid in sim mode",
        )
        eff_snr_db: Optional[float] = 35.0 if sim_snr_db is None else float(sim_snr_db)
        if math.isinf(eff_snr_db) and eff_snr_db > 0:
            eff_snr_db = None
        default_h = np.array(
            [[0.90, 0.04j], [0.03 * np.exp(-0.4j), 0.85 * np.exp(0.436j)]],
            dtype=np.complex128,
        )
        h_mat = default_h if sim_h is None else np.asarray(sim_h, dtype=np.complex128)
        _require(h_mat.shape == (2, 2), f"sim_h must have shape (2, 2), got {h_mat.shape}")
        slab, host_times = _simulate_rf_slab(
            tx_ci16,
            warm=warm,
            count=count,
            dt=sim_dt,
            startup_gap=sim_startup_gap,
            h_matrix=h_mat,
            shift=sim_shift,
            snr_db=eff_snr_db,
            seed=eff_seed + 777,
        )
        siso.write_json(
            run_dir / "capture.json",
            {
                "mode": "sim",
                "rate": RATE,
                "n": BLOCK_SAMPLES,
                "warm": warm,
                "count": count,
                "sim_params": {
                    "dt": sim_dt,
                    "startup_gap_samples": sim_startup_gap,
                    "shift": sim_shift,
                    "snr_db": eff_snr_db,
                },
                "times": host_times,
            },
            overwrite=True,
        )
        raw_rf, device_report = continuity.analyze_and_split(
            slab,
            out_dir=run_dir,
            warm=warm,
            count=count,
            expected_channels=(0, 1),
            sample_rate_hz=RATE,
            block_samples=BLOCK_SAMPLES,
            host_times=host_times,
            keep_raw=keep_raw,
        )
    elif mode == "coax":
        _require(not confirm_ota_mimo, "confirm_ota_mimo is invalid in coax mode")
        raw_rf, device_report = bhsdr_ctypes.capture_coax_2x2(
            tx_ci16,
            out_dir=run_dir,
            lib_path=lib_path,
            lo_hz=lo_hz,
            att_db=att_db,
            gain_db=gain_db,
            confirm_coax_mimo=confirm_coax_mimo,
            warm=warm,
            count=count,
            keep_raw=keep_raw,
        )
    else:
        _require(not confirm_coax_mimo, "confirm_coax_mimo is invalid in ota mode")
        raw_rf, device_report = bhsdr_ctypes.capture_ota_2x2(
            tx_ci16,
            out_dir=run_dir,
            lo_hz=lo_hz,
            att_db=att_db,
            gain_db=gain_db,
            bw_hz=int(spec["bw_hz"]),
            lib_path=lib_path,
            confirm_ota_mimo=confirm_ota_mimo,
            warm=warm,
            count=count,
            keep_raw=keep_raw,
        )

    sync = framing.acquire_mimo_burst(
        raw_rf,
        fs=fs,
        step=step,
        amp=amp,
        burst_tbs=BURST_TBS,
        guard_bb=GUARD_BB,
        expected_port_order=(0, 1),
        narrowband=True,
        backend=backend,
    )
    siso.write_json(run_dir / "sync.json", sync, overwrite=True)

    rows: list[dict[str, Any]] = []
    with (run_dir / "rows.jsonl").open("w", encoding="utf-8") as stream:
        for ref in refs:
            idx = int(ref["id"])
            if not sync["synced"]:
                row = {
                    "id": idx,
                    "seed": int(ref["seed"]),
                    "payload_sha256": ref["payload_sha256"],
                    "synced": False,
                    "state": "missing",
                    "missing": True,
                    "crc_ok": False,
                    "error_bits": None,
                    "tb_match": False,
                    "ok": False,
                }
            else:
                r0, r1 = sync["slot_rf_ranges"][idx]
                slot_rf = int(r0) + guard_rf
                raw_slice = np.ascontiguousarray(raw_rf[:, r0:r1])
                expected_len = n * step + 2 * guard_rf
                _require(
                    raw_slice.shape == (2, expected_len),
                    f"slot {idx} slice shape {raw_slice.shape} != (2, {expected_len})",
                )
                gain_rf = float(sync["gain_rf"])
                iq = np.ascontiguousarray(
                    _to_host_np(
                        dsp.resample_poly(raw_slice, 1, step, axis=1, backend=backend)
                    )[:, GUARD_BB : GUARD_BB + n]
                    / gain_rf,
                    dtype=np.complex64,
                )
                _require(
                    iq.shape == (2, n) and bool(np.all(np.isfinite(iq))),
                    f"invalid decimated slot IQ for TB {idx}: shape={iq.shape}",
                )
                slot_meta = {
                    "slot_rf": slot_rf,
                    "decimation_phase": slot_rf % step,
                    "gain_rf": gain_rf,
                    "raw_slice_sha256": _sha256_bytes(raw_slice),
                    "guard_bb": GUARD_BB,
                    "guard_rf": guard_rf,
                }
                row = decode_slot(
                    srs,
                    cfg,
                    iq,
                    ref,
                    dft_size=nfft,
                    out_dir=run_dir / str(idx),
                    save_artifacts=True,
                    slot_meta=slot_meta,
                    band=tuple(spec["band"]),
                    expected_erased=int(spec["expected_erased"]),
                )
            rows.append(row)
            stream.write(json.dumps(row, allow_nan=False) + "\n")

    passed = sum(1 for r in rows if r.get("ok"))
    failed = len(rows) - passed
    report = {
        "schema_version": 1,
        "status": "passed" if (failed == 0 and device_report["aligned_valid"]) else "failed",
        "config_name": config_name,
        "direction": cfg["direction"],
        "mode": mode,
        "backend": srs.backend,
        "revision": revision,
        "seed": eff_seed,
        "planned": len(rows),
        "synced": sum(1 for r in rows if r.get("synced")),
        "crc_ok": sum(1 for r in rows if r.get("crc_ok")),
        "tb_match": sum(1 for r in rows if r.get("tb_match")),
        "passed": passed,
        "failed": failed,
        "bler": failed / len(rows) if rows else None,
        "bler_wilson_95_ci": siso.wilson_95_ci(failed, len(rows)),
        "software_passed": sum(1 for r in software if r.get("ok")),
        "device_aligned_valid": device_report["aligned_valid"],
        "device_delta": device_report["delta"],
        "device_clips": device_report["clips"],
        "run_dir": str(run_dir),
    }
    siso.write_json(run_dir / "report.json", report, overwrite=True)
    return {
        "run_dir": str(run_dir),
        "plan": plan,
        "device": device_report,
        "sync": sync,
        "software": software,
        "rows": rows,
        "report": report,
    }


def _load_run_rows(run_dir: Path) -> list[dict[str, Any]]:
    jsonl_path = run_dir / "rows.jsonl"
    if jsonl_path.is_file():
        return [
            json.loads(line)
            for line in jsonl_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    json_path = run_dir / "rows.json"
    if json_path.is_file():
        return json.loads(json_path.read_text(encoding="utf-8"))
    raise FileNotFoundError(f"missing rows.jsonl or rows.json in {run_dir}")


def replay_mimo_run(
    run_dir: Path | str,
    out_dir: Path | str,
    *,
    expected_revision: Optional[str] = None,
    root: Optional[Path | str] = None,
) -> dict[str, Any]:
    """Verify ``rx.npy`` SHA-256 and re-decode a saved MIMO run under the current backend."""
    src = Path(run_dir)
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    srs = _load_srs(root)
    revision = _check_revision(srs.root, expected_revision)

    plan = json.loads((src / "plan.json").read_text(encoding="utf-8"))
    _require(
        plan["revision"] == revision,
        f"revision mismatch in {src}: plan={plan['revision']!r} != head={revision!r}",
    )
    orig_rows = _load_run_rows(src)
    cfg = plan["cfg"]
    dft_size = int(plan["dft_size"])
    band = tuple(plan["band"]) if "band" in plan else _infer_band(cfg, dft_size)
    expected_erased = int(plan.get("expected_erased", 13 if cfg["direction"] == "pusch" else 0))

    replay_rows: list[dict[str, Any]] = []
    with (dest / "replay_rows.jsonl").open("w", encoding="utf-8") as stream:
        for orig in orig_rows:
            idx = int(orig["id"])
            if (
                not orig.get("synced")
                or orig.get("missing")
                or orig.get("state") == "missing"
                or orig.get("output_sha256") is None
            ):
                rec = {
                    "id": idx,
                    "synced": bool(orig.get("synced")),
                    "missing": True,
                    "compared": False,
                }
                replay_rows.append(rec)
                stream.write(json.dumps(rec, allow_nan=False) + "\n")
                continue

            sub_src = src / str(idx)
            iq = np.load(sub_src / "rx.npy", allow_pickle=False)
            rx_sha = _sha256_bytes(iq)
            _require(
                rx_sha == orig["rx_iq_sha256"],
                f"rx.npy SHA-256 mismatch in {sub_src}: {rx_sha} != {orig['rx_iq_sha256']}",
            )
            with np.load(sub_src / "tx_expected.npz", allow_pickle=False) as exp_npz:
                ref = {
                    "id": idx,
                    "seed": int(orig["seed"]),
                    "tb": exp_npz["tb"],
                    "payload_sha256": orig["payload_sha256"],
                    "samples": exp_npz["samples"],
                    "layer_symbols": exp_npz["layer_symbols"],
                    "rate_matched_bits": exp_npz["rate_matched_bits"],
                }
            slot_meta = {
                "slot_rf": orig.get("slot_rf"),
                "decimation_phase": orig.get("decimation_phase"),
                "gain_rf": orig.get("gain_rf"),
                "raw_slice_sha256": orig.get("raw_slice_sha256"),
            }
            slot_meta_clean = {k: v for k, v in slot_meta.items() if v is not None}
            rep = decode_slot(
                srs,
                cfg,
                iq,
                ref,
                dft_size=dft_size,
                out_dir=dest / str(idx),
                save_artifacts=True,
                slot_meta=slot_meta_clean,
                band=band,
                expected_erased=expected_erased,
            )

            orig_h = np.load(sub_src / "H_eff.npy", allow_pickle=False)
            rep_h = np.load(dest / str(idx) / "H_eff.npy", allow_pickle=False)
            with (
                np.load(sub_src / "metrics.npz", allow_pickle=False) as om,
                np.load(dest / str(idx) / "metrics.npz", allow_pickle=False) as rm,
            ):
                orig_nv = om["noise_variances"]
                rep_nv = rm["noise_variances"]
                orig_ev = om["eq_var"]
                rep_ev = rm["eq_var"]
                orig_llr = om["data_llr"]
                rep_llr = rm["data_llr"]

            inf_match = bool(np.array_equal(np.isposinf(orig_ev), np.isposinf(rep_ev)))
            fin_match = bool(np.array_equal(np.isfinite(orig_ev), np.isfinite(rep_ev)))
            nan_match = bool(np.array_equal(np.isnan(orig_ev), np.isnan(rep_ev)))
            fin_mask = np.isfinite(orig_ev) & np.isfinite(rep_ev)
            max_diff_ev = (
                float(np.max(np.abs(orig_ev[fin_mask] - rep_ev[fin_mask])))
                if bool(np.any(fin_mask))
                else 0.0
            )
            rep["comparison"] = {
                "orig_backend": orig.get("backend"),
                "replay_backend": srs.backend,
                "rx_iq_sha256_match": rx_sha == orig["rx_iq_sha256"],
                "crc_ok_match": rep["crc_ok"] == orig["crc_ok"],
                "error_bits_match": rep.get("error_bits") == orig.get("error_bits"),
                "decoded_sha256_match": (
                    (not rep.get("missing")) and rep.get("output_sha256") == orig.get("output_sha256")
                ),
                "eq_var_posinf_mask_match": inf_match,
                "eq_var_finite_mask_match": fin_match,
                "eq_var_nan_mask_match": nan_match,
                "max_abs_diff_h_eff": float(np.max(np.abs(orig_h - rep_h))),
                "max_abs_diff_noise_variances": float(np.max(np.abs(orig_nv - rep_nv))),
                "max_abs_diff_eq_var": max_diff_ev,
                "max_abs_diff_data_llr": float(
                    np.max(np.abs(orig_llr.astype(np.int32) - rep_llr.astype(np.int32)))
                ),
            }
            replay_rows.append(rep)
            stream.write(json.dumps(rep, allow_nan=False) + "\n")

    compared = [r for r in replay_rows if "comparison" in r]
    summary = {
        "schema_version": 1,
        "run_name": src.name,
        "config_name": plan["config_name"],
        "orig_backend": plan["backend"],
        "replay_backend": srs.backend,
        "actual_xp": str(srs.xp.__name__),
        "revision": revision,
        "compared_tbs": len(compared),
        "skipped_missing_tbs": len(replay_rows) - len(compared),
        "all_rx_sha_match": all(r["comparison"]["rx_iq_sha256_match"] for r in compared),
        "all_crc_match": all(r["comparison"]["crc_ok_match"] for r in compared),
        "all_error_bits_match": all(r["comparison"]["error_bits_match"] for r in compared),
        "all_decoded_sha_match": all(r["comparison"]["decoded_sha256_match"] for r in compared),
        "all_eq_var_posinf_match": all(r["comparison"]["eq_var_posinf_mask_match"] for r in compared),
        "all_eq_var_finite_match": all(r["comparison"]["eq_var_finite_mask_match"] for r in compared),
        "all_eq_var_nan_match": all(r["comparison"]["eq_var_nan_mask_match"] for r in compared),
        "all_eq_var_masks_match": all(
            r["comparison"]["eq_var_posinf_mask_match"]
            and r["comparison"]["eq_var_finite_mask_match"]
            and r["comparison"]["eq_var_nan_mask_match"]
            for r in compared
        ),
        "max_abs_diff_h_eff": max((r["comparison"]["max_abs_diff_h_eff"] for r in compared), default=0.0),
        "max_abs_diff_noise_variances": max(
            (r["comparison"]["max_abs_diff_noise_variances"] for r in compared), default=0.0
        ),
        "max_abs_diff_eq_var": max((r["comparison"]["max_abs_diff_eq_var"] for r in compared), default=0.0),
        "max_abs_diff_data_llr": max(
            (r["comparison"]["max_abs_diff_data_llr"] for r in compared), default=0.0
        ),
    }
    siso.write_json(dest / "replay_summary.json", summary, overwrite=True)
    return summary


def _find_run_dirs(root: Path, *, include_rejected: bool = True) -> list[Path]:
    if (root / "plan.json").is_file() or (
        include_rejected and ((root / "device.json").is_file() or (root / "capture.json").is_file())
    ):
        return [root]
    found: set[Path] = {p.parent for p in root.rglob("plan.json")}
    if include_rejected:
        for marker_name in ("device.json", "capture.json"):
            for p in root.rglob(marker_name):
                if not (p.parent / "probe_summary.json").is_file():
                    found.add(p.parent)
    ordered = sorted(found)
    _require(bool(ordered), f"no MIMO run directories found under {root}")
    return ordered


def _aggregate_mimo_config(
    runs: list[tuple[Path, dict[str, Any], dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]]
) -> dict[str, Any]:
    rows = [r for (_d, _p, _dev, _sw, rs) in runs for r in rs]
    sw_rows = [r for (_d, _p, _dev, sw, _rs) in runs for r in sw]
    planned = len(rows)
    synced = sum(1 for r in rows if r.get("synced"))
    complete = [r for r in rows if r.get("state") == "complete"]
    missing = planned - len(complete)
    crc_ok = sum(1 for r in complete if r.get("crc_ok"))
    tb_match = sum(1 for r in complete if r.get("tb_match"))
    both_ok = sum(1 for r in complete if r.get("ok"))
    failed = planned - both_ok
    tbs_bits = int(runs[0][1]["cfg"]["tbs_bits"])
    err_bits = sum(int(r["error_bits"]) for r in complete)
    cmp_bits = len(complete) * tbs_bits
    pre_err = sum(int(r["pre_errors"]) for r in complete)
    pre_bits = sum(int(r["pre_bits"]) for r in complete)

    def _med(vals: list[float]) -> Optional[float]:
        return float(np.median(vals)) if vals else None

    def _pooled_evm(layer: int) -> Optional[float]:
        pairs = [
            (r["evm_err_energy"][layer], r["evm_ref_energy"][layer])
            for r in complete
            if "evm_err_energy" in r and "evm_ref_energy" in r
        ]
        if not pairs:
            return None
        num = sum(a for a, _b in pairs)
        den = sum(b for _a, b in pairs)
        return float(100.0 * math.sqrt(num / den)) if den > 0 else None

    return {
        "planned": planned,
        "synced": synced,
        "complete": len(complete),
        "missing": missing,
        "crc_ok": crc_ok,
        "tb_match": tb_match,
        "both_ok": both_ok,
        "failed": failed,
        "bler": failed / planned if planned else None,
        "bler_wilson_95_ci": siso.wilson_95_ci(failed, planned),
        "post_error_bits": err_bits,
        "post_compared_bits": cmp_bits,
        "post_ber": err_bits / cmp_bits if cmp_bits else None,
        "pre_error_bits": pre_err,
        "pre_compared_bits": pre_bits,
        "pre_ber": pre_err / pre_bits if pre_bits else None,
        "evm_pct_p50": [
            _med([r["evm_pct"][0] for r in complete]),
            _med([r["evm_pct"][1] for r in complete]),
        ],
        "evm_pct_pooled_rms": [_pooled_evm(0), _pooled_evm(1)],
        "kappa_p50_med": _med([r["kappa_p50_p95_max"][0] for r in complete]),
        "noise_variances_med": [
            _med([r["noise_variances"][0] for r in complete]),
            _med([r["noise_variances"][1] for r in complete]),
        ],
        "eq_var_layer0_p50_med": _med(
            [r["eq_var_layer0_p50_min_max"][0] for r in complete if r["eq_var_layer0_p50_min_max"][0] is not None]
        ),
        "eq_var_layer1_p50_med": _med(
            [r["eq_var_layer1_p50_min_max"][0] for r in complete if r["eq_var_layer1_p50_min_max"][0] is not None]
        ),
        "dc_erased_all_zero": all(r["dc_erased_all_zero"] for r in complete) if complete else None,
        "dc_var_all_posinf": all(r["dc_var_all_posinf"] for r in complete) if complete else None,
        "software_control": {
            "planned": len(sw_rows),
            "both_ok": sum(1 for r in sw_rows if r.get("ok")),
            "crc_ok": sum(1 for r in sw_rows if r.get("crc_ok")),
            "error_bits": sum(int(r.get("error_bits") or 0) for r in sw_rows),
        },
        "device_continuity": [
            {
                "run": d.name,
                "aligned_valid": dev.get("aligned_valid"),
                "delta": dev.get("delta"),
                "clips": dev.get("clips"),
                "business_all_continuous": dev.get("business_all_continuous"),
                "business_port_order_ok": dev.get("business_port_order_ok"),
                "business_dt_constant": dev.get("business_dt_constant"),
                "startup_gap_0_to_1": dev.get("startup_gap_0_to_1"),
            }
            for (d, _p, dev, _sw, _rs) in runs
        ],
    }


def summarize_mimo_batch(
    batch_root: Path | str,
    *,
    probe_dir: Optional[Path | str] = None,
    replay_dir: Optional[Path | str] = None,
) -> dict[str, Any]:
    """Generate ``summary.json`` and ``README.md`` across Stage 1/2, continuity, and replay."""
    root = Path(batch_root)
    run_dirs = _find_run_dirs(root, include_rejected=True)
    grouped: dict[str, list[Any]] = {}
    rejected_runs: list[dict[str, Any]] = []
    batch_keys: set[tuple[str, str, str]] = set()

    for d in run_dirs:
        plan_path = d / "plan.json"
        dev_path = d / "device.json"
        cap_path = d / "capture.json"
        has_rows = (d / "rows.jsonl").is_file() or (d / "rows.json").is_file()
        plan = json.loads(plan_path.read_text(encoding="utf-8")) if plan_path.is_file() else None
        if plan is not None:
            batch_keys.add((plan["revision"], plan["mode"], plan["backend"]))
        if not has_rows:
            dev = json.loads(dev_path.read_text(encoding="utf-8")) if dev_path.is_file() else {}
            cap = json.loads(cap_path.read_text(encoding="utf-8")) if cap_path.is_file() else {}
            rejected_runs.append(
                {
                    "run": d.name,
                    "config_name": plan["config_name"] if plan is not None else None,
                    "aligned_valid": dev.get("aligned_valid", False),
                    "rejection_reasons": dev.get("rejection_reasons", []),
                    "delta": dev.get("delta"),
                    "clips": dev.get("clips"),
                    "error": cap.get("error"),
                    "cleanup_errors": cap.get("cleanup_errors", []),
                }
            )
            continue
        _require(plan is not None, f"completed run {d} missing plan.json")
        dev = json.loads(dev_path.read_text(encoding="utf-8")) if dev_path.is_file() else {}
        sw = json.loads((d / "software.json").read_text(encoding="utf-8"))
        rs = _load_run_rows(d)
        grouped.setdefault(plan["config_name"], []).append((d, plan, dev, sw, rs))

    _require(
        len(batch_keys) <= 1,
        f"inhomogeneous batch (revision, mode, backend) combinations: {sorted(batch_keys)}",
    )
    batch_rev, batch_mode, batch_backend = next(iter(batch_keys)) if batch_keys else ("unknown", "unknown", "unknown")

    stage1: dict[str, Any] = {}
    p_root = Path(probe_dir) if probe_dir is not None else root
    for pjson in sorted(p_root.rglob("probe_summary.json")):
        ps = json.loads(pjson.read_text(encoding="utf-8"))
        rel = pjson.parent.relative_to(p_root).as_posix()
        key = rel if rel != "." else f"{ps.get('mode', 'unknown')}_{ps['direction']}"
        stage1[key] = ps

    replay_entries: list[dict[str, Any]] = []
    r_root = Path(replay_dir) if replay_dir is not None else root
    for rjson in sorted(r_root.rglob("replay_summary.json")):
        rdata = json.loads(rjson.read_text(encoding="utf-8"))
        if "runs" in rdata and isinstance(rdata["runs"], list):
            replay_entries.extend(rdata["runs"])
        else:
            replay_entries.append(rdata)

    stage2 = {name: _aggregate_mimo_config(items) for name, items in sorted(grouped.items())}
    summary = {
        "schema_version": 1,
        "revision": batch_rev,
        "mode": batch_mode,
        "backend": batch_backend,
        "stage1_probe": stage1,
        "stage2_decoding": stage2,
        "rejected_runs": rejected_runs,
        "dual_backend_replay": replay_entries,
    }
    siso.write_json(root / "summary.json", summary, overwrite=True)

    def _fmt(v: Any) -> str:
        if v is None:
            return "N/A"
        if isinstance(v, float):
            return f"{v:.4g}"
        return str(v)

    lines = [
        f"# 2×2 MIMO Offline Integration Summary (`{batch_rev[:7]}` · `{batch_mode}` · `{batch_backend}`)",
        "",
        "## Stage 1 · Dual-Channel Probe",
        "",
    ]
    if stage1:
        lines.extend(
            [
                "| Probe | Synced | Subframes | Port Order (TDM/FDM) | Δτ (ns) | Rel Phase (deg) | CFO P0/P1 (Hz) |",
                "| --- | --- | ---: | --- | ---: | --- | --- |",
            ]
        )
        for k, ps in stage1.items():
            lines.append(
                f"| {k} | {ps.get('synced')} | {ps.get('captured_subframes', 'N/A')} | "
                f"{ps.get('port_order_tdm_ok')}/{ps.get('port_order_fdm_ok')} | "
                f"{_fmt(ps.get('tdm_delta_tau_ns_mean'))} | "
                f"{_fmt(ps.get('rel_phase_deg_mean'))}±{_fmt(ps.get('rel_phase_deg_std'))} | "
                f"{_fmt(ps.get('cfo_port0_hz'))}/{_fmt(ps.get('cfo_port1_hz'))} |"
            )
    else:
        lines.append("No Stage 1 probe results found.")

    lines.extend(
        [
            "",
            "## Stage 2 · Dual-Layer Decoding (vs Software Control)",
            "",
            "| Config | Path | Planned | Synced | Complete | Missing | CRC OK | TB Match | Both OK | BLER [Wilson 95% CI] | Pre-BER | Post-BER | EVM% Pooled RMS (L0/L1) | EVM% P50 (L0/L1) | κ(H) p50 | DC LLR=0 / var=+inf |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | --- | --- | ---: | --- |",
        ]
    )
    for name, agg in stage2.items():
        sw = agg["software_control"]
        ci = agg["bler_wilson_95_ci"] or [None, None]
        lines.append(
            f"| {name} | software (H=I₂) | {sw['planned']} | N/A | {sw['planned']} | 0 | "
            f"{sw['crc_ok']} | N/A | {sw['both_ok']} | N/A | N/A | {sw['error_bits']} err | N/A | N/A | N/A | N/A |"
        )
        lines.append(
            f"| {name} | {batch_mode} | {agg['planned']} | {agg['synced']} | {agg['complete']} | {agg['missing']} | "
            f"{agg['crc_ok']} | {agg['tb_match']} | {agg['both_ok']} | "
            f"{_fmt(agg['bler'])} [{_fmt(ci[0])}, {_fmt(ci[1])}] | "
            f"{_fmt(agg['pre_ber'])} | {_fmt(agg['post_ber'])} | "
            f"{_fmt(agg['evm_pct_pooled_rms'][0])}/{_fmt(agg['evm_pct_pooled_rms'][1])} | "
            f"{_fmt(agg['evm_pct_p50'][0])}/{_fmt(agg['evm_pct_p50'][1])} | "
            f"{_fmt(agg['kappa_p50_med'])} | "
            f"{agg['dc_erased_all_zero']}/{agg['dc_var_all_posinf']} |"
        )

    lines.extend(["", "## Rejected / Incomplete Runs", ""])
    if rejected_runs:
        lines.extend(
            [
                "| Run | Config | Aligned Valid | Δt | Clips | Reason / Error |",
                "| --- | --- | --- | ---: | --- | --- |",
            ]
        )
        for rr in rejected_runs:
            detail = "; ".join(rr["rejection_reasons"]) or rr.get("error") or "incomplete"
            lines.append(
                f"| {rr['run']} | {rr.get('config_name') or 'N/A'} | {rr['aligned_valid']} | "
                f"{_fmt(rr.get('delta'))} | {rr.get('clips')} | {detail} |"
            )
    else:
        lines.append("None.")

    lines.extend(
        [
            "",
            "## Startup vs Business-Window Continuity",
            "",
            "| Run | Aligned Valid | Δt | Startup 0→1 Gap (samples) | Startup 0→1 Step (ms) | Biz Continuous | Port Order OK | Δt Constant | Clips |",
            "| --- | --- | ---: | ---: | ---: | --- | --- | --- | --- |",
        ]
    )
    for _name, agg in stage2.items():
        for dc in agg["device_continuity"]:
            sg = dc.get("startup_gap_0_to_1") or {}
            dev_gap = (sg.get("device_domain") or {}).get("ch0_gap_samples")
            host_step = (sg.get("host_domain") or {}).get("step_ms")
            lines.append(
                f"| {dc['run']} | {dc['aligned_valid']} | {_fmt(dc['delta'])} | "
                f"{_fmt(dev_gap)} | {_fmt(host_step)} | "
                f"{dc['business_all_continuous']} | {dc['business_port_order_ok']} | "
                f"{dc['business_dt_constant']} | {dc['clips']} |"
            )

    lines.extend(["", "## Dual-Backend Exact-IQ Replay", ""])
    if replay_entries:
        lines.extend(
            [
                "| Run | Orig→Replay | TBs | rx SHA | CRC | ErrBits | Decoded SHA | eq_var masks (inf/fin/nan) | max|ΔH| | max|Δnv| | max|Δeq_var| | max|ΔLLR| |",
                "| --- | --- | ---: | --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: |",
            ]
        )
        for r in replay_entries:
            masks = f"{r['all_eq_var_posinf_match']}/{r['all_eq_var_finite_match']}/{r['all_eq_var_nan_match']}"
            lines.append(
                f"| {r['run_name']} | {r['orig_backend']}→{r['replay_backend']} | {r['compared_tbs']} | "
                f"{r['all_rx_sha_match']} | {r['all_crc_match']} | {r['all_error_bits_match']} | "
                f"{r['all_decoded_sha_match']} | {masks} | {_fmt(r['max_abs_diff_h_eff'])} | "
                f"{_fmt(r['max_abs_diff_noise_variances'])} | {_fmt(r['max_abs_diff_eq_var'])} | "
                f"{_fmt(r['max_abs_diff_data_llr'])} |"
            )
    else:
        lines.append("No dual-backend replay results found.")

    (root / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


# ---------------------------------------------------------------------------
# OTA matrix sweep & evaluator
# ---------------------------------------------------------------------------


def burst_bootstrap_95_ci(
    burst_fails: Sequence[int | float],
    burst_totals: Sequence[int | float],
    *,
    samples: int = 10_000,
    seed: int = 2401,
) -> Optional[list[float]]:
    """Vectorized pure-NumPy burst-level bootstrap 95% confidence interval for BLER."""
    _require(_is_strict_int(samples) and samples >= 1, f"samples must be >= 1, got {samples!r}")
    fails = np.asarray(burst_fails, dtype=np.float64)
    totals = np.asarray(burst_totals, dtype=np.float64)
    _require(fails.ndim == 1 and totals.ndim == 1, "burst_fails and burst_totals must be 1-D")
    _require(fails.size == totals.size, "burst_fails and burst_totals must have the same length")
    if fails.size == 0:
        return None
    _require(
        bool(np.all(np.isfinite(fails)) and np.all(np.isfinite(totals))),
        "burst_fails and burst_totals must be finite",
    )
    _require(bool(np.all(totals >= 0) and np.all(fails >= 0) and np.all(fails <= totals)), "invalid burst counts")
    if float(np.sum(totals)) <= 0.0:
        return None

    rng = np.random.default_rng(int(seed))
    n_bursts = fails.size
    boot = np.empty(samples, dtype=np.float64)
    chunk = 1000
    for start in range(0, samples, chunk):
        stop = min(samples, start + chunk)
        idx = rng.integers(0, n_bursts, size=(stop - start, n_bursts))
        num = np.sum(fails[idx], axis=1)
        den = np.sum(totals[idx], axis=1)
        boot[start:stop] = np.where(den > 0.0, num / np.maximum(den, 1.0), 0.0)
    return [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]


def _is_transient_capture_error(exc: Exception) -> bool:
    if isinstance(exc, continuity.CaptureAlignmentError):
        return True
    msg = str(exc).lower()
    return any(tok in msg for tok in _TRANSIENT_CAPTURE_ERRORS)


def _matrix_job_dir(formal_dir: Path, config_name: str, seed: int) -> Path:
    return formal_dir / f"{config_name}-{seed}"


def validate_ota_matrix_plan(
    jobs: Sequence[Mapping[str, Any]],
    out_dir: Path | str,
    *,
    burst_tbs: int = BURST_TBS,
) -> None:
    """Validate planned OTA matrix jobs for collisions and non-empty ``out_dir`` reuse."""
    _require(_is_strict_int(burst_tbs) and burst_tbs >= 1, f"burst_tbs must be >= 1, got {burst_tbs!r}")
    _require(len(jobs) > 0, "OTA matrix plan must contain at least one job")

    out_root = Path(out_dir)
    if out_root.exists():
        _require(out_root.is_dir(), f"output path exists and is not a directory: {out_root}")
        _require(
            not any(out_root.iterdir()),
            f"refusing to reuse non-empty output directory: {out_root}",
        )

    formal_dir = out_root / "formal"
    seen_dirs: dict[Path, int] = {}
    intervals: list[tuple[int, int, int]] = []
    for idx, job in enumerate(jobs):
        seed = job.get("seed")
        _require(_is_strict_int(seed), f"job[{idx}] seed must be an integer, got {seed!r}")
        raw_cfg = job.get("config_name", "")
        _require(isinstance(raw_cfg, str), f"job[{idx}] config_name must be a string, got {raw_cfg!r}")
        config_name = raw_cfg.strip()
        _require(bool(config_name), f"job[{idx}] config_name must be non-empty")
        job_dir = _matrix_job_dir(formal_dir, config_name, seed)
        if job_dir in seen_dirs:
            raise ValueError(
                f"duplicate planned job directory {job_dir} for jobs {seen_dirs[job_dir]} and {idx}"
            )
        if job_dir.exists():
            raise ValueError(f"planned job directory already exists: {job_dir}")
        seen_dirs[job_dir] = idx
        intervals.append((seed, seed + burst_tbs - 1, idx))

    intervals.sort()
    for (prev_start, prev_end, prev_idx), (cur_start, cur_end, cur_idx) in zip(intervals, intervals[1:]):
        if cur_start <= prev_end:
            raise ValueError(
                f"overlapping payload seed intervals between job {prev_idx} "
                f"[{prev_start}, {prev_end}] and job {cur_idx} [{cur_start}, {cur_end}]"
            )


def _build_ota_matrix_summary(
    *,
    mode: str,
    revision: str,
    backend: str,
    planned_jobs: int,
    completed: int,
    invalid: int,
    stopped_reason: Optional[str],
    out_root: Path,
    stop_detail: Optional[str] = None,
) -> dict[str, Any]:
    executed = completed + invalid
    result: dict[str, Any] = {
        "schema_version": 1,
        "mode": mode,
        "revision": revision,
        "backend": backend,
        "jobs_total": planned_jobs,
        "completed": completed,
        "invalid": invalid,
        "planned_jobs": planned_jobs,
        "executed_jobs": executed,
        "completed_jobs": completed,
        "invalid_jobs": invalid,
        "unexecuted_jobs": planned_jobs - executed,
        "stopped_early": stopped_reason is not None,
        "stopped_reason": stopped_reason,
        "out_dir": str(out_root),
    }
    if stop_detail is not None:
        result["stop_detail"] = stop_detail
    return result


def run_ota_matrix(
    matrix_path: Path | str,
    out_dir: Path | str,
    *,
    lib_path: Optional[Path | str] = None,
    confirm_ota_mimo: bool = False,
    mode: str = "ota",
    min_free_gb: float = 12.0,
    max_invalid: int = 3,
    expected_revision: Optional[str] = None,
    root: Optional[Path | str] = None,
    backend: str = "auto",
) -> dict[str, Any]:
    """Execute a randomized round-based 2x2 OTA (or ``sim``) backoff matrix sweep."""
    _require(mode in ("ota", "sim"), f"unsupported matrix mode {mode!r}")
    _require(min_free_gb >= 0.0, f"min_free_gb must be >= 0, got {min_free_gb!r}")
    _require(_is_strict_int(max_invalid) and max_invalid >= 1, f"max_invalid must be >= 1, got {max_invalid!r}")
    if mode == "ota":
        _require(confirm_ota_mimo is True, "OTA matrix sweep requires confirm_ota_mimo=True")
    else:
        _require(not confirm_ota_mimo, "confirm_ota_mimo is invalid in sim mode")

    cfg = json.loads(Path(matrix_path).read_text(encoding="utf-8"))
    raw_rounds = cfg["rounds"]
    _require(_is_strict_int(raw_rounds) and raw_rounds >= 1, f"rounds must be a positive integer, got {raw_rounds!r}")
    rounds = raw_rounds
    max_seconds = float(cfg.get("max_seconds", 86_400.0))
    att_db = float(cfg.get("att_db", 10.0))
    gain_db = float(cfg.get("gain_db", DEFAULT_GAIN_DB))
    peak = int(cfg.get("peak", 19_500))
    warm = int(cfg.get("warm", DEFAULT_WARM))
    count = int(cfg.get("count", DEFAULT_COUNT))
    shuffle_seed = int(cfg.get("shuffle_seed", 760_000))
    base_seed = int(cfg.get("base_seed", 1_000_000))

    pdsch_backs = [float(b) for b in cfg["pdsch"]["back"]]
    pusch_backs = [float(b) for b in cfg["pusch"]["back"]]
    pdsch_cfg_name = str(cfg["pdsch"].get("config_name", "pdsch"))
    pusch_cfg_name = str(cfg["pusch"].get("config_name", "pusch_tpmi0"))
    _require(pdsch_cfg_name in MIMO_CONFIGS and pusch_cfg_name in MIMO_CONFIGS, "invalid config_name in matrix")

    combos: list[dict[str, Any]] = []
    for back in pdsch_backs:
        combos.append({"d": "pdsch", "config_name": pdsch_cfg_name, "lo": int(cfg["pdsch"]["lo"]), "back": back})
    for back in pusch_backs:
        combos.append({"d": "pusch", "config_name": pusch_cfg_name, "lo": int(cfg["pusch"]["lo"]), "back": back})
    n_per_round = len(combos)
    _require(n_per_round > 0, "OTA matrix must define at least one pdsch or pusch backoff level")

    seed_stride = max(2000, rounds * BURST_TBS)
    jobs: list[dict[str, Any]] = []
    for r in range(rounds):
        order = list(range(n_per_round))
        random.Random(shuffle_seed + r).shuffle(order)
        for k in order:
            entry = combos[k]
            jobs.append(
                {
                    "r": r,
                    "k": k,
                    "d": entry["d"],
                    "config_name": entry["config_name"],
                    "seed": base_seed + k * seed_stride + r * BURST_TBS,
                    "lo": entry["lo"],
                    "back": entry["back"],
                }
            )

    out_root = Path(out_dir)
    validate_ota_matrix_plan(jobs, out_root, burst_tbs=BURST_TBS)

    srs = _load_srs(root)
    revision = _check_revision(srs.root, expected_revision)
    if mode == "ota":
        _require(
            srs.backend == "cupy" and srs.gpu,
            f"OTA matrix sweep requires active CuPy GPU backend, got backend={srs.backend!r}, gpu={srs.gpu}",
        )

    out_root.mkdir(parents=True, exist_ok=True)
    formal_dir = out_root / "formal"
    formal_dir.mkdir(exist_ok=True)
    siso.write_json(out_root / "matrix.json", cfg, overwrite=True)
    siso.write_json(out_root / "jobs.json", jobs, overwrite=True)

    origin_t = time.monotonic()
    completed = 0
    invalid = 0
    stopped_reason: Optional[str] = None
    stop_detail: Optional[str] = None
    completed_loop = False
    try:
        for i, job in enumerate(jobs):
            elapsed = time.monotonic() - origin_t
            if i % n_per_round == 0 and i >= n_per_round * 5 and elapsed * (1.0 + n_per_round / i) > max_seconds:
                stopped_reason = "max_seconds"
                stop_detail = "time_guard"
                break
            if elapsed > max_seconds:
                stopped_reason = "max_seconds"
                stop_detail = "time_limit"
                break
            free_bytes = shutil.disk_usage(out_root).free
            if free_bytes <= min_free_gb * (1024**3):
                stopped_reason = "disk_low"
                raise ValueError(
                    f"insufficient disk space under {out_root}: {free_bytes / (1024**3):.2f} GiB <= {min_free_gb} GiB"
                )

            job_dir = _matrix_job_dir(formal_dir, str(job["config_name"]), int(job["seed"]))
            try:
                res = run_mimo_config(
                    mode,
                    job["config_name"],
                    job_dir,
                    seed=int(job["seed"]),
                    lo_hz=int(job["lo"]),
                    att_db=att_db,
                    gain_db=gain_db,
                    peak=peak,
                    backoff=float(job["back"]),
                    lib_path=lib_path,
                    confirm_ota_mimo=confirm_ota_mimo,
                    warm=warm,
                    count=count,
                    keep_raw=True,
                    expected_revision=revision,
                    root=srs.root,
                    backend=backend,
                )
            except Exception as exc:
                if not _is_transient_capture_error(exc):
                    raise
                job_dir.mkdir(parents=True, exist_ok=True)
                siso.write_json(job_dir / "invalid.json", {"error": str(exc)}, overwrite=True)
                invalid += 1
                if invalid >= max_invalid:
                    stopped_reason = "max_invalid"
                    raise
                continue

            _require(not any(res["device"]["clips"]), f"clipping detected in {job_dir}: {res['device']['clips']}")
            rows = res["rows"]
            keep = (
                job["r"] in (0, rounds - 1)
                or (job["r"] % 40 == 20 and any(not a.get("ok") for a in rows))
                or not bool(rows[0].get("synced"))
            )
            if not keep:
                for fname in ("tx.ci16", "rx_raw.bin"):
                    fpath = job_dir / fname
                    if fpath.is_file():
                        fpath.unlink()
            completed += 1
        completed_loop = True
    finally:
        if completed_loop or stopped_reason is not None:
            result = _build_ota_matrix_summary(
                mode=mode,
                revision=revision,
                backend=srs.backend,
                planned_jobs=len(jobs),
                completed=completed,
                invalid=invalid,
                stopped_reason=stopped_reason,
                out_root=out_root,
                stop_detail=stop_detail,
            )
            siso.write_json(out_root / "sweep_summary.json", result, overwrite=True)
    return result


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def evaluate_ota_matrix(
    root: Path | str,
    *,
    verify_board_files: bool = False,
    bootstrap_samples: int = 10_000,
    expected_revision: Optional[str] = None,
) -> dict[str, Any]:
    """Validate saved OTA (or ``sim``) matrix captures and write ``quality.csv`` / ``invalid.csv``."""
    base = Path(root)
    jobs = json.loads((base / "jobs.json").read_text(encoding="utf-8"))
    cfg = json.loads((base / "matrix.json").read_text(encoding="utf-8"))
    _require(isinstance(jobs, list) and len(jobs) > 0, "jobs.json must contain a non-empty list of planned jobs")
    formal_dir = base / "formal"

    resolved_dirs: list[Optional[Path]] = []
    present_indices: list[int] = []
    missing_indices: list[int] = []
    for i, job in enumerate(jobs):
        d = str(job["d"])
        seed = int(job["seed"])
        raw_cfg = job.get("config_name", "pdsch" if d == "pdsch" else "pusch_tpmi0")
        _require(
            isinstance(raw_cfg, str) and bool(raw_cfg.strip()),
            f"job[{i}] config_name must be a non-empty string, got {raw_cfg!r}",
        )
        config_name = raw_cfg.strip()
        job_dir = _matrix_job_dir(formal_dir, config_name, seed)
        if job_dir.exists():
            resolved_dirs.append(job_dir)
            present_indices.append(i)
        else:
            alt_dir = _matrix_job_dir(formal_dir, d, seed)
            if alt_dir.exists():
                resolved_dirs.append(alt_dir)
                present_indices.append(i)
            else:
                resolved_dirs.append(None)
                missing_indices.append(i)

    if missing_indices and present_indices and missing_indices[0] < present_indices[-1]:
        gap_missing = [idx for idx in missing_indices if idx < present_indices[-1]]
        later_present = [idx for idx in present_indices if idx > gap_missing[0]]
        raise ValueError(
            f"missing matrix job director(y/ies) before later existing job(s): "
            f"missing={gap_missing}, later_present={later_present}"
        )

    present_count = len(present_indices)
    summary_path = base / "sweep_summary.json"
    summary_data: Optional[dict[str, Any]] = None
    if summary_path.is_file():
        loaded_summary = json.loads(summary_path.read_text(encoding="utf-8"))
        _require(isinstance(loaded_summary, dict), f"{summary_path} must contain a JSON object")
        summary_data = loaded_summary

    stopped_reason: Optional[str] = None
    stopped_early = False
    if summary_data is not None:
        stopped_reason = summary_data.get("stopped_reason")
        if "stopped_early" in summary_data:
            _require(isinstance(summary_data["stopped_early"], bool), "sweep_summary.json stopped_early must be boolean")
            stopped_early = summary_data["stopped_early"]
            _require(
                stopped_early == (stopped_reason is not None),
                f"inconsistent early-stop fields in {summary_path}: "
                f"stopped_early={stopped_early}, stopped_reason={stopped_reason!r}",
            )
        else:
            stopped_early = stopped_reason is not None

        planned_val = summary_data.get("planned_jobs", summary_data.get("jobs_total"))
        if planned_val is not None:
            _require(
                _is_strict_int(planned_val) and planned_val == len(jobs),
                f"planned_jobs mismatch in {summary_path}: got {planned_val!r}, expected {len(jobs)}",
            )

    if present_count < len(jobs):
        if summary_data is None:
            raise ValueError(
                f"incomplete matrix sweep: {present_count}/{len(jobs)} jobs present "
                f"(missing trailing {missing_indices}) without sweep_summary.json early-stop record"
            )
        if stopped_reason is None or not stopped_early:
            raise ValueError(
                f"incomplete matrix sweep: {present_count}/{len(jobs)} jobs present "
                f"(missing trailing {missing_indices}), but sweep_summary.json records no early stop"
            )
        sum_completed = summary_data.get("completed_jobs", summary_data.get("completed"))
        sum_invalid = summary_data.get("invalid_jobs", summary_data.get("invalid"))
        sum_executed = summary_data.get("executed_jobs")
        _require(
            sum_executed is not None or (sum_completed is not None and sum_invalid is not None),
            f"sweep_summary.json missing executed job counts for partial matrix validation",
        )
        if sum_executed is not None:
            _require(
                _is_strict_int(sum_executed) and sum_executed == present_count,
                f"executed_jobs mismatch in {summary_path}: got {sum_executed!r}, present={present_count}",
            )
        if sum_completed is not None and sum_invalid is not None:
            _require(
                _is_strict_int(sum_completed)
                and _is_strict_int(sum_invalid)
                and sum_completed + sum_invalid == present_count,
                f"completed+invalid mismatch in {summary_path}: "
                f"{sum_completed!r}+{sum_invalid!r} != present={present_count}",
            )
        sum_unexecuted = summary_data.get("unexecuted_jobs")
        if sum_unexecuted is not None:
            _require(
                _is_strict_int(sum_unexecuted) and sum_unexecuted == len(jobs) - present_count,
                f"unexecuted_jobs mismatch in {summary_path}: "
                f"got {sum_unexecuted!r}, expected {len(jobs) - present_count}",
            )

    raw_cfg_rounds = cfg.get("rounds", 0)
    seed_stride = max(2000, (raw_cfg_rounds if _is_strict_int(raw_cfg_rounds) and raw_cfg_rounds > 0 else 0) * BURST_TBS)
    records: list[dict[str, Any]] = []
    invalid_rows: list[dict[str, Any]] = []
    deltas: dict[int, int] = {}
    seen_payloads: set[str] = set()
    combo_meta: dict[int, tuple[str, float, int]] = {}
    combo_tbs_bits: dict[int, int] = {}

    for i in present_indices:
        job = jobs[i]
        d = str(job["d"])
        seed = int(job["seed"])
        k_idx = int(job["k"])
        combo_seed0 = (
            seed - int(job["r"]) * BURST_TBS
            if _is_strict_int(job.get("r"))
            else int(cfg.get("base_seed", 1_000_000)) + seed_stride * k_idx
        )
        combo_meta.setdefault(k_idx, (d, float(job["back"]), combo_seed0))

        job_dir = resolved_dirs[i]
        assert job_dir is not None

        inv_path = job_dir / "invalid.json"
        if inv_path.is_file():
            invalid_rows.append({"index": i, **job, **json.loads(inv_path.read_text(encoding="utf-8"))})
            continue

        plan = json.loads((job_dir / "plan.json").read_text(encoding="utf-8"))
        plan_tbs_bits = plan.get("cfg", {}).get("tbs_bits")
        if plan_tbs_bits is not None:
            combo_tbs_bits.setdefault(k_idx, int(plan_tbs_bits))
        if expected_revision is not None:
            _require(plan["revision"] == expected_revision, f"revision mismatch in {job_dir}")
        _require(plan["cfg"]["nof_layers"] == 2, f"expected 2 layers in {job_dir}")
        _require(int(plan["seed"]) == seed, f"seed mismatch in {job_dir}")
        _require(int(plan["count"]) == BURST_TBS and int(plan["clean_pass"]) == BURST_TBS, f"clean control failed in {job_dir}")
        _require(plan["direction"] == d and int(plan["lo_hz"]) == int(job["lo"]), f"LO/direction mismatch in {job_dir}")
        _require(float(plan["backoff"]) == float(job["back"]), f"backoff mismatch in {job_dir}")

        cap = json.loads((job_dir / "capture.json").read_text(encoding="utf-8"))
        dev = json.loads((job_dir / "device.json").read_text(encoding="utf-8"))
        _require(dev["aligned_valid"] is True, f"device alignment invalid in {job_dir}")
        _require(not any(dev["clips"]), f"clipping recorded in {job_dir}")
        if plan["mode"] == "ota":
            _require(cap["mask"] == 12, f"unexpected OTA mask {cap.get('mask')} in {job_dir}")
            _require(cap.get("cleanup_errors", []) == [], f"cleanup errors in {job_dir}")
            _require(cap["rate_rb"] == [RATE, RATE], f"rate readback mismatch in {job_dir}")
            _require(abs(int(cap["lo_rb"]) - int(job["lo"])) < 1000, f"LO readback mismatch in {job_dir}")
            _require(cap.get("tx_timeout_before") == cap.get("tx_timeout_after"), f"TX timeout changed in {job_dir}")

        _require(
            "aligned" in dev and _is_strict_int(dev["aligned"]) and dev["aligned"] >= 0,
            f"device aligned length must be a non-negative integer in {job_dir}",
        )
        aligned_len = dev["aligned"]
        _require(_is_strict_int(dev.get("delta")), f"device delta must be an integer in {job_dir}")
        delta = dev["delta"]
        if all(k in dev for k in ("n", "warm", "count")):
            _require(
                _is_strict_int(dev["n"])
                and dev["n"] >= 1
                and _is_strict_int(dev["warm"])
                and dev["warm"] >= 0
                and _is_strict_int(dev["count"])
                and dev["count"] >= 1,
                f"invalid device block metadata in {job_dir}",
            )
            _require(
                abs(delta) < dev["n"],
                f"device delta magnitude >= block length in {job_dir}: delta={delta}, n={dev['n']}",
            )
            expected_aligned = dev["count"] * dev["n"] - abs(delta)
            _require(
                aligned_len == expected_aligned,
                f"device aligned length mismatch in {job_dir}: {aligned_len} != {expected_aligned}",
            )
            if "warm" in plan:
                _require(
                    _is_strict_int(plan["warm"]) and dev["warm"] == plan["warm"],
                    f"device warm mismatch vs plan.json in {job_dir}: {dev['warm']} != {plan['warm']!r}",
                )
            if "blocks" in plan:
                _require(
                    _is_strict_int(plan["blocks"]) and dev["count"] == plan["blocks"],
                    f"device count mismatch vs plan.json in {job_dir}: {dev['count']} != {plan['blocks']!r}",
                )
        deltas[delta] = deltas.get(delta, 0) + 1
        sync = json.loads((job_dir / "sync.json").read_text(encoding="utf-8"))
        _require(isinstance(sync, dict), f"sync.json must be a JSON object in {job_dir}")
        rows = _load_run_rows(job_dir)
        _require(
            all(_is_strict_int(r.get("id")) for r in rows) and [r["id"] for r in rows] == list(range(BURST_TBS)),
            f"row IDs mismatch in {job_dir}",
        )

        _require(_is_strict_int(plan.get("step")) and plan["step"] >= 1, f"invalid step in {job_dir}")
        _require(
            _is_strict_int(plan.get("fs")) and plan["fs"] >= 1000 and plan["fs"] % 1000 == 0,
            f"invalid fs in {job_dir}",
        )
        step = plan["step"]
        slot_len_rf = (plan["fs"] // 1000) * step
        guard_rf = GUARD_BB * step
        plan_rm = plan.get("resample_metadata")
        if plan_rm is not None:
            _require(isinstance(plan_rm, dict), f"plan.json resample_metadata must be a dict in {job_dir}")
            _require(
                _is_strict_int(plan_rm.get("down")) and plan_rm["down"] == step,
                f"plan.json resample_metadata down mismatch in {job_dir}",
            )
            _require(
                _is_strict_int(plan_rm.get("guard_bb")) and plan_rm["guard_bb"] >= 0,
                f"plan.json resample_metadata guard_bb invalid in {job_dir}",
            )
            _require(
                _is_strict_int(plan_rm.get("guard_rf")) and plan_rm["guard_rf"] == plan_rm["guard_bb"] * step,
                f"plan.json resample_metadata guard_rf invalid in {job_dir}",
            )
            guard_rf = plan_rm["guard_rf"]
        sync_rm = sync.get("resample_metadata")
        if sync_rm is not None:
            _require(isinstance(sync_rm, dict), f"sync.json resample_metadata must be a dict in {job_dir}")
            _require(
                _is_strict_int(sync_rm.get("down")) and sync_rm["down"] == step,
                f"sync.json resample_metadata down mismatch in {job_dir}",
            )
            _require(
                _is_strict_int(sync_rm.get("guard_bb")) and sync_rm["guard_bb"] * step == guard_rf,
                f"sync.json resample_metadata guard_bb mismatch in {job_dir}",
            )
            _require(
                _is_strict_int(sync_rm.get("guard_rf")) and sync_rm["guard_rf"] == guard_rf,
                f"sync.json resample_metadata guard_rf mismatch in {job_dir}",
            )
        if "step" in sync:
            _require(_is_strict_int(sync["step"]) and sync["step"] == step, f"sync.json step mismatch in {job_dir}")

        _require(
            "synced" in sync and isinstance(sync["synced"], bool),
            f"sync.json synced must be boolean in {job_dir}",
        )
        sync_locked = sync["synced"]
        _require(
            "origin_rf" in sync and _is_strict_int(sync["origin_rf"]),
            f"sync.json origin_rf must be an integer in {job_dir}",
        )
        origin_rf = sync["origin_rf"]
        _require(
            "slot_rf_ranges" in sync and isinstance(sync["slot_rf_ranges"], list),
            f"sync.json slot_rf_ranges must be a list in {job_dir}",
        )
        slot_rf_ranges = sync["slot_rf_ranges"]
        if sync_locked:
            if "gain_rf" in sync:
                gain_rf_val = sync["gain_rf"]
                _require(
                    isinstance(gain_rf_val, (int, float))
                    and not isinstance(gain_rf_val, bool)
                    and math.isfinite(gain_rf_val)
                    and gain_rf_val > 0.0,
                    f"sync.json gain_rf must be finite and positive when synced in {job_dir}: {gain_rf_val!r}",
                )
            _require(
                len(slot_rf_ranges) == BURST_TBS,
                f"sync.json slot_rf_ranges length mismatch in {job_dir}: {len(slot_rf_ranges)} != {BURST_TBS}",
            )
            for idx_rng, rng_pair in enumerate(slot_rf_ranges):
                exp_start = origin_rf + (2 * idx_rng + 1) * slot_len_rf - guard_rf
                exp_end = origin_rf + (2 * idx_rng + 2) * slot_len_rf + guard_rf
                _require(
                    isinstance(rng_pair, list)
                    and len(rng_pair) == 2
                    and _is_strict_int(rng_pair[0])
                    and _is_strict_int(rng_pair[1])
                    and rng_pair == [exp_start, exp_end],
                    f"sync.json slot_rf_ranges[{idx_rng}] mismatch in {job_dir}: "
                    f"got {rng_pair!r}, expected {[exp_start, exp_end]!r}",
                )
                _require(
                    exp_start >= 0 and exp_end <= aligned_len,
                    f"sync.json slot_rf_ranges[{idx_rng}] out of bounds [0, {aligned_len}] in {job_dir}: "
                    f"{[exp_start, exp_end]!r}",
                )
        else:
            _require(len(slot_rf_ranges) == 0, f"unsynced sync.json must have empty slot_rf_ranges in {job_dir}")
            _require(sync.get("gain_rf") is None, f"unsynced sync.json must have gain_rf=None in {job_dir}")

        for slot_i, r in enumerate(rows):
            tb = np.random.default_rng(seed + slot_i).integers(
                256, size=plan["cfg"]["tbs_bits"] // 8, dtype=np.uint8
            )
            key = _sha256_bytes(tb)
            _require(
                key == r["payload_sha256"] == plan["payloads"][slot_i] and key not in seen_payloads,
                f"payload hash mismatch or duplicate in {job_dir}/{slot_i}",
            )
            seen_payloads.add(key)
            _require(
                _is_strict_int(r.get("seed")) and r["seed"] == seed + slot_i,
                f"seed mismatch in {job_dir}/{slot_i}",
            )
            _require(
                "synced" in r and isinstance(r["synced"], bool) and r["synced"] == sync_locked,
                f"sync flag mismatch in {job_dir}/{slot_i}",
            )
            state = r.get("state")
            _require(state in ("complete", "missing"), f"invalid state {state!r} in {job_dir}/{slot_i}")
            for bfield in ("missing", "ok", "crc_ok", "tb_match"):
                _require(
                    bfield in r and isinstance(r[bfield], bool),
                    f"{bfield} must be boolean in {job_dir}/{slot_i}",
                )
            _require("error_bits" in r, f"missing error_bits in {job_dir}/{slot_i}")
            err_bits = r["error_bits"]
            if not sync_locked or state == "missing":
                _require(
                    state == "missing"
                    and r["missing"] is True
                    and r["ok"] is False
                    and r["crc_ok"] is False
                    and r["tb_match"] is False
                    and err_bits is None,
                    f"inconsistent unsynced/missing row fields in {job_dir}/{slot_i}",
                )
                if sync_locked:
                    expected_slot_rf = origin_rf + (2 * slot_i + 1) * slot_len_rf
                    if "slot_rf" in r and r["slot_rf"] is not None:
                        _require(
                            _is_strict_int(r["slot_rf"]) and r["slot_rf"] == expected_slot_rf,
                            f"slot_rf mismatch in {job_dir}/{slot_i}",
                        )
                    if "decimation_phase" in r and r["decimation_phase"] is not None:
                        _require(
                            _is_strict_int(r["decimation_phase"])
                            and r["decimation_phase"] == expected_slot_rf % step,
                            f"decimation_phase mismatch in {job_dir}/{slot_i}",
                        )
            else:
                _require(
                    r["synced"] is True and r["missing"] is False,
                    f"complete row must be synced and not missing in {job_dir}/{slot_i}",
                )
                tbs_bits = plan["cfg"].get("tbs_bits")
                _require(
                    _is_strict_int(err_bits)
                    and err_bits >= 0
                    and (not (_is_strict_int(tbs_bits) and tbs_bits > 0) or err_bits <= tbs_bits),
                    f"complete row error_bits must be an integer in [0, tbs_bits] in {job_dir}/{slot_i}",
                )
                _require(
                    r["tb_match"] is (err_bits == 0),
                    f"tb_match mismatch in {job_dir}/{slot_i}",
                )
                expected_ok = r["crc_ok"] and r["tb_match"] and err_bits == 0
                _require(r["ok"] is expected_ok, f"ok flag mismatch in {job_dir}/{slot_i}")
                _require(
                    "slot_rf" in r and _is_strict_int(r["slot_rf"]),
                    f"slot_rf must be an integer in {job_dir}/{slot_i}",
                )
                slot_rf = r["slot_rf"]
                expected_slot_rf = origin_rf + (2 * slot_i + 1) * slot_len_rf
                win_start = slot_rf - guard_rf
                win_end = slot_rf + slot_len_rf + guard_rf
                _require(
                    slot_rf == expected_slot_rf
                    and win_start >= 0
                    and win_end <= aligned_len
                    and slot_rf_ranges[slot_i] == [win_start, win_end],
                    f"slot bounds mismatch in {job_dir}/{slot_i}",
                )
                _require(
                    "decimation_phase" in r
                    and _is_strict_int(r["decimation_phase"])
                    and r["decimation_phase"] == slot_rf % step,
                    f"decimation_phase mismatch in {job_dir}/{slot_i}: "
                    f"got {r.get('decimation_phase')!r}, expected {slot_rf % step}",
                )
                exp_erased = 13 if d == "pusch" else 0
                _require(
                    "erased" in r and _is_strict_int(r["erased"]) and r["erased"] == exp_erased,
                    f"erased count mismatch in {job_dir}/{slot_i}",
                )
                if verify_board_files:
                    sub = job_dir / str(slot_i)
                    rx_arr = np.load(sub / "rx.npy", allow_pickle=False)
                    _require(
                        rx_arr.ndim == 2
                        and rx_arr.shape == (2, plan["fs"] // 1000)
                        and rx_arr.dtype == np.complex64
                        and _sha256_bytes(rx_arr) == r["rx_iq_sha256"],
                        f"rx.npy verification failed in {sub}",
                    )
                    dec = np.load(sub / "decoded.npy", allow_pickle=False)
                    _require(
                        dec.dtype == np.uint8 and dec.shape == tb.shape,
                        f"decoded.npy dtype/shape mismatch in {sub}: "
                        f"got dtype={dec.dtype}, shape={dec.shape}, expected dtype=uint8, shape={tb.shape}",
                    )
                    _require(
                        int(np.unpackbits(dec ^ tb).sum()) == err_bits
                        and _sha256_bytes(dec) == r["output_sha256"],
                        f"decoded.npy verification failed in {sub}",
                    )
                    with np.load(sub / "metrics.npz", allow_pickle=False) as mnpz:
                        eq_a, exp_a = mnpz["eq"], mnpz["expected"]
                        calc_evm = 100.0 * np.sqrt(
                            np.sum(np.abs(eq_a - exp_a) ** 2, axis=0) / np.sum(np.abs(exp_a) ** 2, axis=0)
                        )
                        np.testing.assert_allclose(calc_evm, r["evm_pct"], rtol=2e-5)
            records.append({"k": k_idx, "burst": i, **r})

        if verify_board_files:
            raw_path = job_dir / "rx_raw.bin"
            if raw_path.is_file():
                if dev.get("rx_raw_sha256"):
                    _require(siso.file_sha256(raw_path) == dev["rx_raw_sha256"], f"rx_raw.bin hash mismatch in {job_dir}")
                if all(k in dev for k in ("n", "warm", "count")):
                    slot_bytes = continuity.HEADER_BYTES + dev["n"] * 4
                    expected_raw_bytes = (dev["warm"] + dev["count"]) * 2 * slot_bytes
                    _require(
                        raw_path.stat().st_size == expected_raw_bytes,
                        f"rx_raw.bin size mismatch in {job_dir}: "
                        f"{raw_path.stat().st_size} != {expected_raw_bytes}",
                    )
            tx_path = job_dir / "tx.ci16"
            if tx_path.is_file():
                _require(siso.file_sha256(tx_path) == plan["tx_sha256"], f"tx.ci16 hash mismatch in {job_dir}")

    if invalid_rows:
        _write_csv(base / "invalid.csv", invalid_rows)

    quality_rows: list[dict[str, Any]] = []
    for k_idx in sorted(combo_meta.keys()):
        a = [r for r in records if r["k"] == k_idx]
        n_total = len(a)
        if not n_total:
            continue
        d, back, seed0 = combo_meta[k_idx]
        valid = [r for r in a if r["state"] == "complete"]
        bad = sum(1 for r in a if not r["ok"])
        ci = siso.wilson_95_ci(bad, n_total) or [None, None]
        burst_groups: dict[int, list[dict[str, Any]]] = {}
        for r in a:
            burst_groups.setdefault(int(r["burst"]), []).append(r)
        burst_fails = [sum(1 for r in grp if not r["ok"]) for grp in burst_groups.values()]
        burst_totals = [len(grp) for grp in burst_groups.values()]
        boot_ci = burst_bootstrap_95_ci(
            burst_fails, burst_totals, samples=bootstrap_samples, seed=2401
        ) or [None, None]

        def _pct(vals: list[float], q: float = 50.0) -> Optional[float]:
            return float(np.percentile(vals, q)) if vals else None

        sinrs = [float(r["sinr"]) for r in valid]
        tbs_bits = combo_tbs_bits.get(k_idx, 336 if d == "pdsch" else 1032)
        quality_rows.append(
            {
                "d": d,
                "back": back,
                "seed": seed0,
                "n": n_total,
                "passed": n_total - bad,
                "failed": bad,
                "missing": n_total - len(valid),
                "crc_fail": sum(1 for r in valid if not r["crc_ok"]),
                "undetected": sum(1 for r in valid if r["crc_ok"] and r["error_bits"]),
                "errors": sum(int(r["error_bits"]) for r in valid),
                "bits": len(valid) * tbs_bits,
                "sinr10": _pct(sinrs, 10),
                "sinr50": _pct(sinrs, 50),
                "sinr90": _pct(sinrs, 90),
                "bler": bad / n_total,
                "low": ci[0],
                "high": ci[1],
                "burst_lo": boot_ci[0],
                "burst_hi": boot_ci[1],
                "affected": sum(1 for x in burst_fails if x > 0),
                "fully_bad": sum(1 for f, t in zip(burst_fails, burst_totals) if f == t),
                "kappa": _pct([float(r["kappa_p50_p95_max"][0]) for r in valid]),
                "evm0": _pct([float(r["evm_pct"][0]) for r in valid]),
                "evm1": _pct([float(r["evm_pct"][1]) for r in valid]),
                "pre_errors": sum(int(r["pre_errors"]) for r in valid),
                "pre_bits": sum(int(r["pre_bits"]) for r in valid),
            }
        )

    completed_count = present_count - len(invalid_rows)
    if summary_data is not None:
        sum_completed = summary_data.get("completed_jobs", summary_data.get("completed"))
        sum_invalid = summary_data.get("invalid_jobs", summary_data.get("invalid"))
        if sum_completed is not None:
            _require(
                _is_strict_int(sum_completed) and sum_completed == completed_count,
                f"completed_jobs mismatch in {summary_path}: got {sum_completed!r}, actual={completed_count}",
            )
        if sum_invalid is not None:
            _require(
                _is_strict_int(sum_invalid) and sum_invalid == len(invalid_rows),
                f"invalid_jobs mismatch in {summary_path}: got {sum_invalid!r}, actual={len(invalid_rows)}",
            )

    _write_csv(base / "quality.csv", quality_rows)
    return {
        "planned_jobs": len(jobs),
        "executed_jobs": present_count,
        "completed_jobs": completed_count,
        "invalid_jobs": len(invalid_rows),
        "unexecuted_jobs": len(jobs) - present_count,
        "stopped_early": stopped_early,
        "stopped_reason": stopped_reason,
        "records_count": len(records),
        "invalid_count": len(invalid_rows),
        "unique_payloads": len(seen_payloads),
        "deltas": deltas,
        "total_passed": sum(int(r["passed"]) for r in quality_rows),
        "quality": quality_rows,
        "invalid": invalid_rows,
    }
