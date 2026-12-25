"""Unified ctypes wrapper for 2x2 coax (Chip 0) and OTA (Chip 1) BHSDR capture.

Pure NumPy + standard library implementation with no SciPy, GPU, or default driver
path baked in. Hardware access requires an explicit profile confirmation flag and
explicit ``lib_path`` (or ``BHSDR_LIB`` / ``LIB`` environment variable).
"""

from __future__ import annotations

import ctypes as C
from dataclasses import dataclass
import glob
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import time
from typing import Any, Mapping, Optional

import numpy as np

try:
    from . import continuity
except ImportError:  # pragma: no cover - direct standalone file import fallback
    import continuity  # type: ignore[no-redef]

RATE = continuity.RATE
BLOCK_SAMPLES = continuity.BLOCK_SAMPLES
HEADER_BYTES = continuity.HEADER_BYTES
HEADER_MAGIC = continuity.HEADER_MAGIC
HEADER_TYPE = continuity.HEADER_TYPE
HEADER_STRUCT = continuity.HEADER_STRUCT
BLOCK_SIZE = continuity.BLOCK_SIZE
PAGE_ALIGN = continuity.PAGE_ALIGN

_ISM_MIN_HZ = 2_400_000_000
_ISM_MAX_HZ = 2_483_500_000
_TS_MODULUS = 1 << 64

# Exact 26-symbol vendor ABI for dual-channel TX/RX capture and readback.
_BHSDR_SIGNATURES: dict[str, tuple[Any, list[Any]]] = {
    "module_open": (C.c_void_p, [C.c_int32]),
    "module_close": (C.c_int32, [C.c_void_p]),
    "get_rf_chip_num": (C.c_int32, [C.c_void_p, C.POINTER(C.c_uint8)]),
    "get_rf_chan_num": (C.c_int32, [C.c_void_p, C.POINTER(C.c_uint8)]),
    "set_tx_buffer_clear": (C.c_int32, [C.c_void_p, C.c_uint32]),
    "get_tx_timeout": (C.c_int32, [C.c_void_p, C.c_uint8, C.c_uint32, C.POINTER(C.c_uint32)]),
    "set_tx_cyclic_enable": (C.c_int32, [C.c_void_p, C.c_uint32]),
    "set_rx_lo_freq": (C.c_int32, [C.c_void_p, C.c_uint8, C.c_uint64]),
    "get_rx_lo_freq": (C.c_int32, [C.c_void_p, C.c_uint8, C.POINTER(C.c_uint64)]),
    "set_tx_lo_freq": (C.c_int32, [C.c_void_p, C.c_uint8, C.c_uint64]),
    "set_rx_sampling_freq": (C.c_int32, [C.c_void_p, C.c_uint8, C.c_uint64]),
    "get_rx_sampling_freq": (C.c_int32, [C.c_void_p, C.c_uint8, C.POINTER(C.c_uint64)]),
    "set_tx_sampling_freq": (C.c_int32, [C.c_void_p, C.c_uint8, C.c_uint64]),
    "set_rf_phase_sync": (C.c_int32, [C.c_void_p, C.c_uint8]),
    "set_rx_gain_control_mode": (C.c_int32, [C.c_void_p, C.c_uint8, C.c_uint8, C.c_uint8]),
    "set_rx_rf_gain": (C.c_int32, [C.c_void_p, C.c_uint8, C.c_uint8, C.c_float]),
    "get_rx_rf_gain": (C.c_int32, [C.c_void_p, C.c_uint8, C.c_uint8, C.POINTER(C.c_float)]),
    "set_tx_attenuation": (C.c_int32, [C.c_void_p, C.c_uint8, C.c_uint8, C.c_float]),
    "get_tx_attenuation": (C.c_int32, [C.c_void_p, C.c_uint8, C.c_uint8, C.POINTER(C.c_float)]),
    "set_tx_data_mode": (C.c_int32, [C.c_void_p, C.c_uint32]),
    "set_rx_channel_enable": (C.c_int32, [C.c_void_p, C.c_uint32]),
    "set_rx_buffer_clear": (C.c_int32, [C.c_void_p, C.c_uint32]),
    "recv_config": (C.c_int32, [C.c_void_p, C.c_uint32, C.c_uint32, C.c_uint64]),
    "recv_data_zerocopy": (C.c_int32, [C.c_void_p, C.c_uint32, C.c_void_p, C.c_uint32, C.POINTER(C.c_uint64)]),
    "send_data_zerocopy": (C.c_int32, [C.c_void_p, C.c_uint32, C.c_void_p, C.c_uint32, C.c_uint64]),
    "set_rx_start": (C.c_int32, [C.c_void_p, C.c_uint32]),
}


@dataclass(frozen=True)
class RadioProfile:
    """Hardware safety policy for a dual-channel RF chip profile."""

    name: str
    chip: int
    mask: int
    channels: tuple[int, int]
    tx_atten_min_db: float
    tx_atten_max_db: float
    safe_tx_atten_db: float
    rx_gain_min_db: float
    rx_gain_max_db: float
    max_tx_peak: int
    lo_min_hz: int
    lo_max_hz: int
    ism_guard: bool = False
    sample_rate_hz: int = RATE
    block_samples: int = BLOCK_SAMPLES


COAX_2X2_PROFILE = RadioProfile(
    name="coax_2x2",
    chip=0,
    mask=0x3,
    channels=(0, 1),
    tx_atten_min_db=25.0,
    tx_atten_max_db=25.0,
    safe_tx_atten_db=25.0,
    rx_gain_min_db=0.0,
    rx_gain_max_db=27.0,
    max_tx_peak=20_000,
    lo_min_hz=70_000_000,
    lo_max_hz=6_000_000_000,
    ism_guard=False,
)

OTA_2X2_PROFILE = RadioProfile(
    name="ota_2x2",
    chip=1,
    mask=0xC,
    channels=(2, 3),
    tx_atten_min_db=10.0,
    tx_atten_max_db=25.0,
    safe_tx_atten_db=25.0,
    rx_gain_min_db=0.0,
    rx_gain_max_db=27.0,
    max_tx_peak=20_000,
    lo_min_hz=_ISM_MIN_HZ,
    lo_max_hz=_ISM_MAX_HZ,
    ism_guard=True,
)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _is_int(value: Any) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


def _is_real(value: Any) -> bool:
    return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1_048_576), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, data: Any) -> None:
    with path.open("w", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)


def _validate_profile(profile: RadioProfile) -> None:
    _require(isinstance(profile, RadioProfile), "profile must be a RadioProfile instance")
    _require(_is_int(profile.chip) and int(profile.chip) in (0, 1), f"unsupported chip {profile.chip!r}")
    chip = int(profile.chip)
    expected_channels = (chip * 2, chip * 2 + 1)
    _require(
        isinstance(profile.channels, tuple)
        and len(profile.channels) == 2
        and all(_is_int(c) for c in profile.channels)
        and (int(profile.channels[0]), int(profile.channels[1])) == expected_channels,
        f"profile {profile.name!r} channels {profile.channels!r} do not match chip {chip} ({expected_channels})",
    )
    expected_mask = (1 << expected_channels[0]) | (1 << expected_channels[1])
    _require(
        _is_int(profile.mask) and int(profile.mask) == expected_mask,
        f"profile {profile.name!r} mask {profile.mask!r} != expected {hex(expected_mask)}",
    )
    _require(
        _is_int(profile.sample_rate_hz) and int(profile.sample_rate_hz) == RATE,
        f"only sample rate {RATE} is supported, got {profile.sample_rate_hz!r}",
    )
    _require(
        _is_int(profile.block_samples) and int(profile.block_samples) >= 1,
        f"block_samples must be positive, got {profile.block_samples!r}",
    )


def _validate_common_settings(
    profile: RadioProfile,
    *,
    lo_hz: int,
    gain_db: float,
    confirm: bool,
    warm: int,
    count: int,
) -> None:
    _validate_profile(profile)
    _require(confirm is True, f"explicit confirmation (confirm=True) required for profile {profile.name!r}")
    _require(_is_int(warm) and int(warm) >= 1, f"warm must be >= 1, got {warm!r}")
    _require(_is_int(count) and int(count) >= 1, f"count must be >= 1, got {count!r}")
    _require(_is_real(gain_db), f"RX gain must be a real number, got {gain_db!r}")
    gain_f = float(gain_db)
    _require(
        math.isfinite(gain_f) and profile.rx_gain_min_db <= gain_f <= profile.rx_gain_max_db,
        f"RX gain {gain_db!r} outside [{profile.rx_gain_min_db}, {profile.rx_gain_max_db}] dB",
    )
    _require(
        _is_int(lo_hz) and profile.lo_min_hz <= int(lo_hz) <= profile.lo_max_hz,
        f"LO frequency {lo_hz!r} Hz outside [{profile.lo_min_hz}, {profile.lo_max_hz}] Hz",
    )


def validate_capture_settings(
    profile: RadioProfile,
    *,
    lo_hz: int,
    att_db: float,
    gain_db: float,
    tx_ci16: Optional[np.ndarray],
    confirm: bool,
    bw_hz: Optional[int] = None,
    warm: int = 8,
    count: int = 44,
) -> None:
    """Validate hardware safety guardrails before opening the RF device."""
    _validate_common_settings(
        profile,
        lo_hz=lo_hz,
        gain_db=gain_db,
        confirm=confirm,
        warm=warm,
        count=count,
    )
    _require(_is_real(att_db), f"TX attenuation must be a real number, got {att_db!r}")
    att_f = float(att_db)
    _require(
        math.isfinite(att_f) and profile.tx_atten_min_db <= att_f <= profile.tx_atten_max_db,
        f"TX attenuation {att_db!r} outside [{profile.tx_atten_min_db}, {profile.tx_atten_max_db}] dB "
        f"for profile {profile.name!r}",
    )

    if profile.ism_guard:
        _require(
            bw_hz is not None and _is_int(bw_hz) and int(bw_hz) > 0,
            f"bw_hz (positive integer Hz) is required when ism_guard=True for profile {profile.name!r}",
        )
        half_bw = int(bw_hz) // 2
        lo_low = _ISM_MIN_HZ + half_bw
        lo_high = _ISM_MAX_HZ - half_bw
        _require(
            lo_low <= int(lo_hz) <= lo_high,
            f"LO {lo_hz} Hz with bw={int(bw_hz)} Hz violates ISM band guard [{lo_low}, {lo_high}] Hz",
        )

    if tx_ci16 is not None:
        _require(
            isinstance(tx_ci16, np.ndarray)
            and tx_ci16.ndim == 3
            and tx_ci16.shape[0] == 2
            and tx_ci16.shape[1] > 0
            and tx_ci16.shape[2] == 2
            and tx_ci16.dtype == np.int16,
            "TX buffer must be int16 ndarray with shape (2, samples, 2)",
        )
        peak = int(np.max(np.abs(tx_ci16.astype(np.int32))))
        _require(
            peak <= profile.max_tx_peak,
            f"TX CI16 peak {peak} exceeds safety limit {profile.max_tx_peak} for profile {profile.name!r}",
        )


def check_xdma_free() -> None:
    """Verify at least one ``/dev/xdma*`` node exists and is not busy."""
    devs = sorted(glob.glob("/dev/xdma*"))
    _require(bool(devs), "no /dev/xdma* devices found")
    rc = subprocess.run(["fuser", *devs], check=False).returncode
    _require(rc == 1, f"XDMA device busy (fuser rc={rc})")


def alloc_aligned_slab(rows: int, size: int) -> np.ndarray:
    """Allocate a 4096-byte page-aligned, zero-initialized uint8 DMA slab."""
    _require(_is_int(rows) and int(rows) >= 1, "alloc_aligned_slab requires rows >= 1")
    _require(_is_int(size) and int(size) >= 1, "alloc_aligned_slab requires size >= 1")
    rows_i = int(rows)
    size_i = int(size)
    stride = (size_i + PAGE_ALIGN - 1) // PAGE_ALIGN * PAGE_ALIGN
    mem = np.empty(rows_i * stride + (PAGE_ALIGN - 1), dtype=np.uint8)
    start = -mem.ctypes.data % PAGE_ALIGN
    slab = mem[start : start + rows_i * stride].reshape(rows_i, stride)
    slab.fill(0)
    return slab[:, :size_i]


def pack_tx_ci16(tx_ci16: np.ndarray) -> np.ndarray:
    """Pack int16 ``(2, samples, 2)`` TX samples into a 4096-aligned dual-port DMA buffer.

    Layout per port: 64-byte zero header + interleaved little-endian int16 payload + 64-byte zero pad.
    """
    _require(
        isinstance(tx_ci16, np.ndarray)
        and tx_ci16.ndim == 3
        and tx_ci16.shape[0] == 2
        and tx_ci16.shape[1] > 0
        and tx_ci16.shape[2] == 2
        and tx_ci16.dtype == np.int16,
        "tx_ci16 must be int16 ndarray with shape (2, samples, 2)",
    )
    tx_samples = int(tx_ci16.shape[1])
    stride = tx_samples * 4 + 2 * HEADER_BYTES
    buf = alloc_aligned_slab(1, 2 * stride)
    payload = np.ascontiguousarray(tx_ci16, dtype="<i2").view(np.uint8).reshape(2, -1)
    buf.reshape(2, stride)[:, HEADER_BYTES:-HEADER_BYTES] = payload
    return buf


def _resolve_library_path(lib_path: Optional[Path | str] = None) -> Path:
    if lib_path is not None:
        resolved = str(lib_path)
    else:
        resolved = os.environ.get("BHSDR_LIB") or os.environ.get("LIB") or ""
    _require(bool(resolved), "explicit lib_path or BHSDR_LIB/LIB environment variable required")
    path = Path(resolved)
    _require(path.is_file(), f"BHSDR library path does not exist or is not a file: {resolved}")
    return path


def load_bhsdr_library(lib_path: Optional[Path | str] = None) -> tuple[Any, str, str]:
    """Hash and load the vendor shared library, binding all 26 ABI signatures.

    Requires an explicit ``lib_path`` or ``BHSDR_LIB`` / ``LIB`` environment variable;
    never falls back to a hardcoded default path.
    """
    path = _resolve_library_path(lib_path)
    lib_sha = _sha256_file(path)
    lib = C.CDLL(str(path))
    for name, (restype, argtypes) in _BHSDR_SIGNATURES.items():
        fn = getattr(lib, "bhsdr_" + name)
        fn.restype = restype
        fn.argtypes = argtypes
    return lib, str(path), lib_sha


def _open_bhsdr_session(lib_path: Optional[Path | str] = None):
    lib, resolved, lib_sha = load_bhsdr_library(lib_path)
    handle = C.c_void_p(lib.bhsdr_module_open(0))
    _require(bool(handle), "bhsdr_module_open(0) failed")

    def call(name: str, *args: Any) -> int:
        _require(name in _BHSDR_SIGNATURES and name != "module_open", f"disallowed bhsdr symbol {name!r}")
        rc = getattr(lib, "bhsdr_" + name)(handle, *args)
        if rc < 0:
            raise RuntimeError(f"bhsdr_{name} failed with rc={rc}")
        return int(rc)

    def get(name: str, ctype: Any, *args: Any) -> Any:
        out = ctype()
        call("get_" + name, *args, C.byref(out))
        return out.value

    return lib, resolved, lib_sha, call, get


def _save_diagnostic_slab(folder: Path, slab: np.ndarray, warm: int, count: int, trace: dict[str, Any]) -> None:
    raw_path = folder / "rx_raw.bin"
    np.ascontiguousarray(slab).tofile(raw_path)
    trace["rx_raw_file"] = raw_path.name
    trace["rx_raw_sha256"] = _sha256_file(raw_path)
    head_count = min(warm + 2, warm + count)
    head_path = folder / "rx_head.bin"
    np.ascontiguousarray(slab[:head_count]).tofile(head_path)
    trace["rx_head_blocks"] = head_count
    trace["rx_head_file"] = head_path.name
    trace["rx_head_sha256"] = _sha256_file(head_path)


def capture_2x2(
    tx_ci16: np.ndarray,
    *,
    profile: RadioProfile,
    lib_path: Optional[Path | str],
    lo_hz: int,
    att_db: float,
    gain_db: float,
    out_dir: Path | str,
    confirm: bool = False,
    bw_hz: Optional[int] = None,
    warm: int = 8,
    count: int = 44,
    keep_raw: bool = True,
    phase_sync: bool = True,
    extra_meta: Optional[Mapping[str, Any]] = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run a SIGTERM-protected dual-channel TX cyclic + RX live capture."""
    _require(tx_ci16 is not None, "tx_ci16 is required for capture_2x2")
    validate_capture_settings(
        profile,
        lo_hz=lo_hz,
        att_db=att_db,
        gain_db=gain_db,
        tx_ci16=tx_ci16,
        confirm=confirm,
        bw_hz=bw_hz,
        warm=warm,
        count=count,
    )
    _resolve_library_path(lib_path)
    check_xdma_free()

    folder = Path(out_dir)
    folder.mkdir(parents=True, exist_ok=True)
    warm_i = int(warm)
    count_i = int(count)
    lo_i = int(lo_hz)
    att_f = float(att_db)
    gain_f = float(gain_db)
    chip = int(profile.chip)
    mask = int(profile.mask)
    rate = int(profile.sample_rate_hz)
    n_samples = int(profile.block_samples)
    slot_size = HEADER_BYTES + 4 * n_samples
    tx_samples = int(tx_ci16.shape[1])

    buf = pack_tx_ci16(tx_ci16)
    stride = buf.shape[1] // 2
    slab = alloc_aligned_slab(warm_i + count_i, 2 * slot_size)
    ptrs = [C.c_void_p(row.ctypes.data) for row in slab]

    u64 = C.c_uint64
    u32 = C.c_uint32
    u8 = C.c_uint8
    f32 = C.c_float

    times: list[list[int]] = []
    trace: dict[str, Any] = {
        "mode": f"{profile.name}_cyclic",
        "profile": profile.name,
        "chip": chip,
        "mask": mask,
        "channels": list(profile.channels),
        "rate": rate,
        "n": n_samples,
        "warm": warm_i,
        "count": count_i,
        "lo_requested_hz": lo_i,
        "bw_hz": None if bw_hz is None else int(bw_hz),
        "att_requested_db": att_f,
        "gain_requested_db": gain_f,
        "phase_sync": bool(phase_sync),
        "tx_samples_per_port": tx_samples,
        "tx_peak_ci16": int(np.max(np.abs(tx_ci16.astype(np.int32)))),
        "library": "",
        "library_sha256": "",
        "milestones_mono_ns": {},
        "times": times,
        "cleanup_errors": [],
    }
    if extra_meta is not None:
        trace["extra_meta"] = dict(extra_meta)

    cleanup: list[str] = []
    armed = False
    captured_exc: Optional[BaseException] = None
    call: Any = None
    get: Any = None
    stop_pending = False
    can_interrupt = False

    def _handle_stop(*_args: Any) -> None:
        nonlocal stop_pending
        if can_interrupt:
            raise InterruptedError("capture stopped by SIGTERM")
        stop_pending = True

    old_handler = signal.signal(signal.SIGTERM, _handle_stop)
    try:
        _lib, resolved_lib, lib_sha, call, get = _open_bhsdr_session(lib_path)
        trace["library"] = resolved_lib
        trace["library_sha256"] = lib_sha
        can_interrupt = True
        if stop_pending:
            raise InterruptedError("capture stopped by SIGTERM")
        topo = [get("rf_chip_num", u8), get("rf_chan_num", u8)]
        trace["topology_rb"] = topo
        _require(topo == [2, 2], f"expected 2-chip 2-chan (4T4R) topology, got {topo}")

        armed = True
        call("set_tx_cyclic_enable", 0)
        for port in ("rx", "tx"):
            call(f"set_{port}_lo_freq", chip, u64(lo_i))
            for chip_idx in (0, 1):
                call(f"set_{port}_sampling_freq", chip_idx, u64(rate))
        if phase_sync:
            call("set_rf_phase_sync", 1)

        lo_rb = get("rx_lo_freq", u64, chip)
        rate_rb = [get("rx_sampling_freq", u64, c) for c in (0, 1)]
        trace["lo_rb"] = int(lo_rb)
        trace["rate_rb"] = [int(r) for r in rate_rb]
        _require(abs(int(lo_rb) - lo_i) < 1000, f"RX LO readback mismatch: {lo_rb} vs {lo_i}")
        _require(trace["rate_rb"] == [rate, rate], f"RX sample-rate readback mismatch: {rate_rb}")

        for local_ch in (0, 1):
            call("set_rx_gain_control_mode", chip, local_ch, 0)
            call("set_rx_rf_gain", chip, local_ch, f32(gain_f))
            call("set_tx_attenuation", chip, local_ch, f32(att_f))

        gain_rb = [float(get("rx_rf_gain", f32, chip, local_ch)) for local_ch in (0, 1)]
        att_rb = [float(get("tx_attenuation", f32, chip, local_ch)) for local_ch in (0, 1)]
        trace["gain_rb"] = gain_rb
        trace["att_rb"] = att_rb
        _require(all(abs(x - gain_f) < 1e-3 for x in gain_rb), f"RX gain readback mismatch: {gain_rb}")
        _require(all(abs(x - att_f) < 0.25 for x in att_rb), f"TX atten readback mismatch: {att_rb}")

        tx_timeout_before = [int(get("tx_timeout", u32, chip, local_ch)) for local_ch in (0, 1)]
        trace["tx_timeout_before"] = tx_timeout_before

        call("set_tx_buffer_clear", mask)
        call("set_tx_data_mode", 0)
        call("set_tx_cyclic_enable", mask)

        tx_send_begin_ns = time.monotonic_ns()
        tx_bytes = call("send_data_zerocopy", mask, C.c_void_p(buf.ctypes.data), tx_samples, u64(0))
        tx_send_end_ns = time.monotonic_ns()
        trace["tx_bytes"] = tx_bytes
        trace["milestones_mono_ns"]["tx_send_begin_ns"] = tx_send_begin_ns
        trace["milestones_mono_ns"]["tx_send_end_ns"] = tx_send_end_ns
        _require(tx_bytes == 2 * stride, f"short TX send: {tx_bytes} != {2 * stride}")

        time.sleep(0.02)
        rx_enable_ns = time.monotonic_ns()
        call("set_rx_channel_enable", mask)
        call("set_rx_buffer_clear", mask)
        rx_config_ns = time.monotonic_ns()
        call("recv_config", n_samples, mask, u64(0))
        trace["milestones_mono_ns"]["rx_enable_ns"] = rx_enable_ns
        trace["milestones_mono_ns"]["rx_config_ns"] = rx_config_ns

        ts = u64()
        for ptr in ptrs:
            begin_ns = time.monotonic_ns()
            size = call("recv_data_zerocopy", mask, ptr, n_samples, C.byref(ts))
            end_ns = time.monotonic_ns()
            times.append([begin_ns, end_ns, int(ts.value)])
            _require(size == 2 * slot_size, f"short RX block: {size} != {2 * slot_size}")

        tx_timeout_after = [int(get("tx_timeout", u32, chip, local_ch)) for local_ch in (0, 1)]
        trace["tx_timeout_after"] = tx_timeout_after
    except BaseException as exc:
        captured_exc = exc
        raise
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        ops: list[tuple[Any, ...]] = []
        if call is not None:
            if armed:
                safe_att = float(profile.safe_tx_atten_db)
                ops = [
                    ("set_tx_cyclic_enable", 0),
                    ("set_rx_start", 0),
                    ("set_tx_data_mode", 4),
                    ("set_tx_attenuation", chip, 0, f32(safe_att)),
                    ("set_tx_attenuation", chip, 1, f32(safe_att)),
                ]
            ops.append(("module_close",))
        for name, *args in ops:
            try:
                call(name, *args)
            except Exception as exc:
                cleanup.append(f"{name}: {exc}")
        signal.signal(signal.SIGTERM, old_handler)
        trace["cleanup_errors"] = cleanup
        if captured_exc is not None:
            trace["error"] = f"{type(captured_exc).__name__}: {captured_exc}"
        if captured_exc is not None or cleanup:
            _save_diagnostic_slab(folder, slab, warm_i, count_i, trace)
        _write_json(folder / "capture.json", trace)

    _require(not cleanup, f"hardware cleanup errors: {cleanup}")
    keep_on_timeout = trace["tx_timeout_before"] != trace["tx_timeout_after"]
    samples, report = continuity.analyze_and_split(
        slab,
        out_dir=folder,
        warm=warm_i,
        count=count_i,
        expected_channels=profile.channels,
        sample_rate_hz=rate,
        block_samples=n_samples,
        host_times=trace["times"],
        keep_raw=keep_raw or keep_on_timeout,
        chip=chip,
        mask=mask,
    )
    _require(
        not keep_on_timeout,
        f"TX timeout changed: {trace['tx_timeout_before']} -> {trace['tx_timeout_after']}",
    )
    return samples, report


def capture_coax_2x2(
    tx_ci16: np.ndarray,
    *,
    out_dir: Path | str,
    lib_path: Optional[Path | str] = None,
    lo_hz: int = 2_450_000_000,
    att_db: float = 25.0,
    gain_db: float = 26.0,
    confirm_coax_mimo: bool = False,
    warm: int = 8,
    count: int = 44,
    keep_raw: bool = True,
    phase_sync: bool = True,
    extra_meta: Optional[Mapping[str, Any]] = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Convenience wrapper for Chip-0 coax 2x2 capture."""
    return capture_2x2(
        tx_ci16,
        profile=COAX_2X2_PROFILE,
        lib_path=lib_path,
        lo_hz=lo_hz,
        att_db=att_db,
        gain_db=gain_db,
        out_dir=out_dir,
        confirm=confirm_coax_mimo,
        bw_hz=None,
        warm=warm,
        count=count,
        keep_raw=keep_raw,
        phase_sync=phase_sync,
        extra_meta=extra_meta,
    )


def capture_ota_2x2(
    tx_ci16: np.ndarray,
    *,
    out_dir: Path | str,
    lo_hz: int,
    att_db: float,
    gain_db: float,
    bw_hz: int,
    lib_path: Optional[Path | str] = None,
    confirm_ota_mimo: bool = False,
    warm: int = 8,
    count: int = 44,
    keep_raw: bool = True,
    phase_sync: bool = True,
    extra_meta: Optional[Mapping[str, Any]] = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Convenience wrapper for Chip-1 OTA 2x2 capture with ISM band-edge enforcement."""
    return capture_2x2(
        tx_ci16,
        profile=OTA_2X2_PROFILE,
        lib_path=lib_path,
        lo_hz=lo_hz,
        att_db=att_db,
        gain_db=gain_db,
        out_dir=out_dir,
        confirm=confirm_ota_mimo,
        bw_hz=bw_hz,
        warm=warm,
        count=count,
        keep_raw=keep_raw,
        phase_sync=phase_sync,
        extra_meta=extra_meta,
    )


def _validate_clip_hz(
    clip_hz: Optional[tuple[float, float]],
    freq_hz: np.ndarray,
) -> tuple[Optional[np.ndarray], Optional[tuple[float, float]]]:
    if clip_hz is None:
        return None, None
    _require(len(clip_hz) == 2 and all(_is_real(v) for v in clip_hz), f"invalid clip_hz {clip_hz!r}")
    f_min = float(clip_hz[0])
    f_max = float(clip_hz[1])
    _require(math.isfinite(f_min) and math.isfinite(f_max) and f_min <= f_max, f"invalid clip_hz range {clip_hz!r}")
    sel = (freq_hz >= f_min) & (freq_hz <= f_max)
    _require(bool(np.any(sel)), f"clip_hz [{f_min}, {f_max}] selects zero FFT bins")
    return sel, (f_min, f_max)


def compute_passive_psd(
    iq: np.ndarray,
    lo_hz: float,
    fs: float = RATE,
    fft_size: int = 4096,
    clip_hz: Optional[tuple[float, float]] = None,
) -> dict[str, Any]:
    """Compute Hann-windowed periodogram summary across non-overlapping FFT frames."""
    arr = np.asarray(iq, dtype=np.complex64)
    _require(arr.ndim in (1, 2), f"iq must be 1D or 2D, got shape {arr.shape}")
    _require(_is_real(lo_hz) and math.isfinite(float(lo_hz)), f"lo_hz must be finite, got {lo_hz!r}")
    _require(_is_real(fs) and math.isfinite(float(fs)) and float(fs) > 0.0, f"fs must be positive, got {fs!r}")
    _require(_is_int(fft_size) and int(fft_size) >= 2, f"fft_size must be >= 2, got {fft_size!r}")

    fft_n = int(fft_size)
    fs_f = float(fs)
    lo_f = float(lo_hz)
    squeeze_out = arr.ndim == 1
    iq_2d = arr[np.newaxis, :] if squeeze_out else arr
    n_ch, total_samples = iq_2d.shape
    n_frames = total_samples // fft_n
    _require(n_frames >= 1, f"iq length {total_samples} is shorter than fft_size {fft_n}")

    trimmed = iq_2d[:, : n_frames * fft_n].reshape(n_ch, n_frames, fft_n)
    window = np.hanning(fft_n)
    coherent_gain = fft_n / 2.0
    spectrum = np.fft.fftshift(np.fft.fft(trimmed * window, axis=-1), axes=-1) / coherent_gain
    power = (np.abs(spectrum) ** 2).astype(np.float64)
    freq_hz = np.fft.fftshift(np.fft.fftfreq(fft_n, d=1.0 / fs_f)) + lo_f

    sel, clip_pair = _validate_clip_hz(clip_hz, freq_hz)
    if sel is not None:
        freq_hz = freq_hz[sel]
        power = power[:, :, sel]

    mean_power = np.mean(power, axis=1)
    median_power = np.median(power, axis=1)
    p95_power = np.percentile(power, 95, axis=1)
    max_power = np.max(power, axis=1)

    if squeeze_out:
        mean_power = mean_power[0]
        median_power = median_power[0]
        p95_power = p95_power[0]
        max_power = max_power[0]

    return {
        "freq_hz": np.ascontiguousarray(freq_hz, dtype=np.float64),
        "mean_power": np.ascontiguousarray(mean_power, dtype=np.float64),
        "median_power": np.ascontiguousarray(median_power, dtype=np.float64),
        "p95_power": np.ascontiguousarray(p95_power, dtype=np.float64),
        "max_power": np.ascontiguousarray(max_power, dtype=np.float64),
        "mean_power_db": np.ascontiguousarray(10.0 * np.log10(np.maximum(mean_power, 1e-30)), dtype=np.float64),
        "max_power_db": np.ascontiguousarray(10.0 * np.log10(np.maximum(max_power, 1e-30)), dtype=np.float64),
        "fft_size": fft_n,
        "frames_per_channel": int(n_frames),
        "samples_used_per_channel": int(n_frames * fft_n),
        "fs_hz": fs_f,
        "lo_hz": lo_f,
        "clip_hz": clip_pair,
    }


def passive_scan_2x2(
    *,
    profile: RadioProfile,
    lib_path: Optional[Path | str],
    lo_hz: int,
    gain_db: float = 26.0,
    out_dir: Path | str,
    confirm: bool = False,
    warm: int = 8,
    count: int = 44,
    fft_size: int = 4096,
    keep_raw: bool = False,
    phase_sync: bool = True,
    clip_hz: Optional[tuple[float, float]] = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run an RX-only quiet-TX dual-channel scan and save Hann-windowed PSD summary."""
    _validate_common_settings(
        profile,
        lo_hz=lo_hz,
        gain_db=gain_db,
        confirm=confirm,
        warm=warm,
        count=count,
    )
    _require(_is_int(fft_size) and int(fft_size) >= 2, f"fft_size must be >= 2, got {fft_size!r}")
    effective_clip = (
        clip_hz
        if clip_hz is not None
        else ((float(_ISM_MIN_HZ), float(_ISM_MAX_HZ)) if profile.ism_guard else None)
    )
    freq_grid = np.fft.fftshift(np.fft.fftfreq(int(fft_size), d=1.0 / float(profile.sample_rate_hz))) + float(int(lo_hz))
    _validate_clip_hz(effective_clip, freq_grid)
    _resolve_library_path(lib_path)
    check_xdma_free()

    folder = Path(out_dir)
    folder.mkdir(parents=True, exist_ok=True)
    warm_i = int(warm)
    count_i = int(count)
    lo_i = int(lo_hz)
    gain_f = float(gain_db)
    safe_att = float(profile.safe_tx_atten_db)
    chip = int(profile.chip)
    mask = int(profile.mask)
    rate = int(profile.sample_rate_hz)
    n_samples = int(profile.block_samples)
    slot_size = HEADER_BYTES + 4 * n_samples

    slab = alloc_aligned_slab(warm_i + count_i, 2 * slot_size)
    ptrs = [C.c_void_p(row.ctypes.data) for row in slab]
    u64 = C.c_uint64
    u8 = C.c_uint8
    f32 = C.c_float

    times: list[list[int]] = []
    trace: dict[str, Any] = {
        "mode": f"{profile.name}_passive_scan",
        "profile": profile.name,
        "chip": chip,
        "mask": mask,
        "channels": list(profile.channels),
        "rate": rate,
        "n": n_samples,
        "warm": warm_i,
        "count": count_i,
        "lo_requested_hz": lo_i,
        "att_locked_db": safe_att,
        "gain_requested_db": gain_f,
        "phase_sync": bool(phase_sync),
        "fft_size": int(fft_size),
        "library": "",
        "library_sha256": "",
        "milestones_mono_ns": {},
        "times": times,
        "cleanup_errors": [],
    }
    cleanup: list[str] = []
    armed = False
    captured_exc: Optional[BaseException] = None
    call: Any = None
    get: Any = None
    stop_pending = False
    can_interrupt = False

    def _handle_stop(*_args: Any) -> None:
        nonlocal stop_pending
        if can_interrupt:
            raise InterruptedError("passive scan stopped by SIGTERM")
        stop_pending = True

    old_handler = signal.signal(signal.SIGTERM, _handle_stop)
    try:
        _lib, resolved_lib, lib_sha, call, get = _open_bhsdr_session(lib_path)
        trace["library"] = resolved_lib
        trace["library_sha256"] = lib_sha
        can_interrupt = True
        if stop_pending:
            raise InterruptedError("passive scan stopped by SIGTERM")
        topo = [get("rf_chip_num", u8), get("rf_chan_num", u8)]
        trace["topology_rb"] = topo
        _require(topo == [2, 2], f"expected 2-chip 2-chan (4T4R) topology, got {topo}")

        # Arm teardown before changing TX state; lock TX quiet and attenuated before RX setup.
        armed = True
        call("set_tx_cyclic_enable", 0)
        call("set_tx_data_mode", 4)
        call("set_tx_buffer_clear", mask)
        for local_ch in (0, 1):
            call("set_tx_attenuation", chip, local_ch, f32(safe_att))
        att_rb = [float(get("tx_attenuation", f32, chip, local_ch)) for local_ch in (0, 1)]
        trace["att_rb"] = att_rb
        _require(all(abs(x - safe_att) < 0.25 for x in att_rb), f"TX atten readback mismatch: {att_rb}")

        call("set_rx_lo_freq", chip, u64(lo_i))
        for chip_idx in (0, 1):
            call("set_rx_sampling_freq", chip_idx, u64(rate))
        if phase_sync:
            call("set_rf_phase_sync", 1)

        lo_rb = get("rx_lo_freq", u64, chip)
        rate_rb = [get("rx_sampling_freq", u64, c) for c in (0, 1)]
        trace["lo_rb"] = int(lo_rb)
        trace["rate_rb"] = [int(r) for r in rate_rb]
        _require(abs(int(lo_rb) - lo_i) < 1000, f"RX LO readback mismatch: {lo_rb}")
        _require(trace["rate_rb"] == [rate, rate], f"RX rate readback mismatch: {rate_rb}")

        for local_ch in (0, 1):
            call("set_rx_gain_control_mode", chip, local_ch, 0)
            call("set_rx_rf_gain", chip, local_ch, f32(gain_f))
        gain_rb = [float(get("rx_rf_gain", f32, chip, local_ch)) for local_ch in (0, 1)]
        trace["gain_rb"] = gain_rb
        _require(all(abs(x - gain_f) < 1e-3 for x in gain_rb), f"RX gain readback mismatch: {gain_rb}")

        rx_enable_ns = time.monotonic_ns()
        call("set_rx_channel_enable", mask)
        call("set_rx_buffer_clear", mask)
        rx_config_ns = time.monotonic_ns()
        call("recv_config", n_samples, mask, u64(0))
        trace["milestones_mono_ns"]["rx_enable_ns"] = rx_enable_ns
        trace["milestones_mono_ns"]["rx_config_ns"] = rx_config_ns

        ts = u64()
        for ptr in ptrs:
            begin_ns = time.monotonic_ns()
            size = call("recv_data_zerocopy", mask, ptr, n_samples, C.byref(ts))
            end_ns = time.monotonic_ns()
            times.append([begin_ns, end_ns, int(ts.value)])
            _require(size == 2 * slot_size, f"short RX block: {size} != {2 * slot_size}")
    except BaseException as exc:
        captured_exc = exc
        raise
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        ops: list[tuple[Any, ...]] = []
        if call is not None:
            if armed:
                ops = [
                    ("set_rx_start", 0),
                    ("set_tx_cyclic_enable", 0),
                    ("set_tx_data_mode", 4),
                    ("set_tx_attenuation", chip, 0, f32(safe_att)),
                    ("set_tx_attenuation", chip, 1, f32(safe_att)),
                ]
            ops.append(("module_close",))
        for name, *args in ops:
            try:
                call(name, *args)
            except Exception as exc:
                cleanup.append(f"{name}: {exc}")
        signal.signal(signal.SIGTERM, old_handler)
        trace["cleanup_errors"] = cleanup
        if captured_exc is not None:
            trace["error"] = f"{type(captured_exc).__name__}: {captured_exc}"
        if captured_exc is not None or cleanup:
            _save_diagnostic_slab(folder, slab, warm_i, count_i, trace)
        _write_json(folder / "capture.json", trace)

    _require(not cleanup, f"hardware cleanup errors: {cleanup}")
    samples, report = continuity.analyze_and_split(
        slab,
        out_dir=folder,
        warm=warm_i,
        count=count_i,
        expected_channels=profile.channels,
        sample_rate_hz=rate,
        block_samples=n_samples,
        host_times=trace["times"],
        keep_raw=keep_raw,
        chip=chip,
        mask=mask,
    )

    effective_clip = clip_hz if clip_hz is not None else ((float(_ISM_MIN_HZ), float(_ISM_MAX_HZ)) if profile.ism_guard else None)
    psd = compute_passive_psd(
        samples,
        lo_i,
        fs=rate,
        fft_size=fft_size,
        clip_hz=effective_clip,
    )
    psd_path = folder / "psd.npz"
    np.savez(
        psd_path,
        freq_hz=psd["freq_hz"],
        mean_power=psd["mean_power"],
        median_power=psd["median_power"],
        p95_power=psd["p95_power"],
        max_power=psd["max_power"],
        mean_power_db=psd["mean_power_db"],
        max_power_db=psd["max_power_db"],
    )
    report["psd"] = {
        "psd_file": psd_path.name,
        "psd_sha256": _sha256_file(psd_path),
        "fft_size": psd["fft_size"],
        "frames_per_channel": psd["frames_per_channel"],
        "clip_hz": list(psd["clip_hz"]) if psd["clip_hz"] is not None else None,
        "max_power_db_by_channel": [float(np.max(psd["max_power_db"][idx])) for idx in range(2)],
        "median_power_db_by_channel": [
            float(np.median(10.0 * np.log10(np.maximum(psd["median_power"][idx], 1e-30))))
            for idx in range(2)
        ],
    }
    _write_json(folder / "device.json", report)
    return samples, report


def _resolve_slot(spec_ch: int, channels: tuple[int, int]) -> int:
    if spec_ch in channels:
        return channels.index(spec_ch)
    if spec_ch in (0, 1):
        return spec_ch
    raise ValueError(f"channel/slot {spec_ch!r} not in {channels!r} or (0, 1)")


def build_simulated_slab(
    signal_rf: np.ndarray,
    *,
    warm: int = 8,
    count: int = 44,
    channels: tuple[int, int] = (0, 1),
    sample_rate_hz: int = RATE,
    block_samples: int = BLOCK_SAMPLES,
    dt: int = 142,
    startup_gap_samples: int = 0,
    swap_ports: bool = False,
    inject_business_gap: Optional[tuple[int, int, int]] = None,
    inject_seq_jump: Optional[tuple[int, int, int]] = None,
    inject_missing_port: Optional[tuple[int, int]] = None,
    inject_bad_magic: Optional[tuple[int, int, int]] = None,
    inject_bad_samples: Optional[tuple[int, int, int]] = None,
    base_ts: int = 1_000_000_000,
    base_seq: int = 0,
    quantize_clip: bool = True,
) -> tuple[np.ndarray, np.ndarray, list[list[int]]]:
    """Pack a ``complex64[2, total_samples]`` waveform into a 4096-aligned DMA slab.

    Returns ``(slab, expected_aligned_iq, host_times)``. Injection tuples accept
    either a slot index (``0``/``1``) or a channel ID from ``channels``.
    """
    _require(
        isinstance(signal_rf, np.ndarray)
        and signal_rf.ndim == 2
        and signal_rf.shape[0] == 2
        and signal_rf.shape[1] > 0,
        "signal_rf must have shape (2, total_samples)",
    )
    _require(_is_int(warm) and int(warm) >= 1, "warm must be >= 1")
    _require(_is_int(count) and int(count) >= 1, "count must be >= 1")
    _require(_is_int(sample_rate_hz) and int(sample_rate_hz) > 0, "sample_rate_hz must be positive")
    _require(_is_int(block_samples) and int(block_samples) >= 1, "block_samples must be positive")
    _require(
        len(channels) == 2
        and all(_is_int(c) and 0 <= int(c) <= 255 for c in channels)
        and int(channels[0]) != int(channels[1]),
        f"channels must be two distinct ints in [0, 255], got {channels!r}",
    )

    warm_i = int(warm)
    count_i = int(count)
    rate_i = int(sample_rate_hz)
    n_i = int(block_samples)
    ch_pair = (int(channels[0]), int(channels[1]))
    slot_size = HEADER_BYTES + 4 * n_i
    total_blocks = warm_i + count_i
    period = int(signal_rf.shape[1])

    if quantize_clip:
        re = np.clip(np.rint(signal_rf.real), -32768, 32767).astype("<i2")
        im = np.clip(np.rint(signal_rf.imag), -32768, 32767).astype("<i2")
    else:
        re = np.rint(signal_rf.real).astype("<i2")
        im = np.rint(signal_rf.imag).astype("<i2")
    iq_i16 = np.stack((re, im), axis=2)

    slab = alloc_aligned_slab(total_blocks, 2 * slot_size)
    ts_cursor = [int(base_ts), int(base_ts) + int(dt)]
    seq_cursor = [int(base_seq), int(base_seq)]
    host_cursor_ns = 10_000_000_000
    host_times: list[list[int]] = []
    block_ts: list[list[int]] = []

    gap_spec = (
        (_resolve_slot(inject_business_gap[0], ch_pair), int(inject_business_gap[1]), int(inject_business_gap[2]))
        if inject_business_gap is not None
        else None
    )
    seq_spec = (
        (_resolve_slot(inject_seq_jump[0], ch_pair), int(inject_seq_jump[1]), int(inject_seq_jump[2]))
        if inject_seq_jump is not None
        else None
    )
    missing_spec = (
        (_resolve_slot(inject_missing_port[0], ch_pair), int(inject_missing_port[1]))
        if inject_missing_port is not None
        else None
    )
    magic_spec = (
        (_resolve_slot(inject_bad_magic[0], ch_pair), int(inject_bad_magic[1]), int(inject_bad_magic[2]))
        if inject_bad_magic is not None
        else None
    )
    samples_spec = (
        (_resolve_slot(inject_bad_samples[0], ch_pair), int(inject_bad_samples[1]), int(inject_bad_samples[2]))
        if inject_bad_samples is not None
        else None
    )

    for idx in range(total_blocks):
        if idx > 0:
            step_ts = n_i + (int(startup_gap_samples) if idx == 1 else 0)
            ts_cursor[0] += step_ts
            ts_cursor[1] += step_ts
            seq_cursor[0] += 1
            seq_cursor[1] += 1
        if gap_spec is not None and idx == gap_spec[1]:
            ts_cursor[gap_spec[0]] += gap_spec[2]
        if seq_spec is not None and idx == seq_spec[1]:
            seq_cursor[seq_spec[0]] += seq_spec[2]

        block_ts.append([ts_cursor[0], ts_cursor[1]])
        host_begin = host_cursor_ns + (int(startup_gap_samples / rate_i * 1e9) if idx == 1 else 0)
        host_end = host_begin + 450_000
        host_cursor_ns = host_begin + 500_000
        host_times.append([host_begin, host_end, ts_cursor[0] % _TS_MODULUS])

        slot_order = (1, 0) if swap_ports else (0, 1)
        for slot, logical_idx in enumerate(slot_order):
            offset = slot * slot_size
            if missing_spec is not None and idx == missing_spec[1] and logical_idx == missing_spec[0]:
                slab[idx, offset : offset + slot_size] = 0
                continue
            magic = HEADER_MAGIC
            if magic_spec is not None and idx == magic_spec[1] and logical_idx == magic_spec[0]:
                magic = magic_spec[2]
            hdr_samples = n_i
            if samples_spec is not None and idx == samples_spec[1] and logical_idx == samples_spec[0]:
                hdr_samples = samples_spec[2]

            HEADER_STRUCT.pack_into(
                slab[idx],
                offset,
                magic,
                HEADER_TYPE,
                ch_pair[logical_idx],
                hdr_samples,
                seq_cursor[logical_idx] % _TS_MODULUS,
                ts_cursor[logical_idx] % _TS_MODULUS,
            )
            rel_start = (ts_cursor[logical_idx] - int(base_ts)) % period
            indices = (rel_start + np.arange(n_i, dtype=np.int64)) % period
            payload = iq_i16[logical_idx, indices].reshape(-1).view(np.uint8)
            slab[idx, offset + HEADER_BYTES : offset + slot_size] = payload

    if abs(dt) < n_i:
        ts_start = max(block_ts[warm_i][0], block_ts[warm_i][1])
        nr = count_i * n_i - abs(dt)
        indices = ((ts_start - int(base_ts)) + np.arange(nr, dtype=np.int64)) % period
        expected = iq_i16[:, indices, 0].astype(np.complex64) + 1j * iq_i16[:, indices, 1].astype(np.complex64)
        expected = np.ascontiguousarray(expected, dtype=np.complex64)
    else:
        expected = np.empty((2, 0), dtype=np.complex64)

    return slab, expected, host_times


__all__ = [
    "BLOCK_SAMPLES",
    "BLOCK_SIZE",
    "COAX_2X2_PROFILE",
    "HEADER_BYTES",
    "HEADER_MAGIC",
    "HEADER_STRUCT",
    "HEADER_TYPE",
    "OTA_2X2_PROFILE",
    "PAGE_ALIGN",
    "RATE",
    "RadioProfile",
    "_BHSDR_SIGNATURES",
    "alloc_aligned_slab",
    "build_simulated_slab",
    "capture_2x2",
    "capture_coax_2x2",
    "capture_ota_2x2",
    "check_xdma_free",
    "compute_passive_psd",
    "load_bhsdr_library",
    "pack_tx_ci16",
    "passive_scan_2x2",
    "validate_capture_settings",
]
