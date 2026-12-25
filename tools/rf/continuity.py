"""RFC-0008 DMA header parsing, timestamp continuity checks, and BLOCK_LOG auditing.

Pure NumPy + standard library implementation with no driver, SciPy, or GPU imports.
Device timestamps and host CLOCK_MONOTONIC timestamps are always kept in separate domains.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import struct
from typing import Any, Mapping, Optional, Sequence

import numpy as np

RATE = 245_760_000
BLOCK_SAMPLES = 122_880
HEADER_BYTES = 64
HEADER_MAGIC = 0x5A5A
HEADER_TYPE = 1
HEADER_STRUCT = struct.Struct("<HBBIQ40xQ")
assert HEADER_STRUCT.size == HEADER_BYTES
BLOCK_SIZE = 4 * BLOCK_SAMPLES + HEADER_BYTES
PAGE_ALIGN = 4096

_TS_BITS = 64
_DEFAULT_WRAP_MODULUS = 1 << _TS_BITS
_PHASE_ORDER = {"prime": 0, "prefill": 1, "warmup": 2, "data": 3}


class CaptureAlignmentError(ValueError):
    """Raised when RFC-0008 business-window integrity or port alignment fails."""

    def __init__(
        self,
        message: str,
        *,
        report: Mapping[str, Any],
        rejection_reasons: Sequence[str],
    ) -> None:
        super().__init__(message)
        self.report = dict(report)
        self.rejection_reasons = list(rejection_reasons)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _is_int(value: Any) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1_048_576), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, data: Any) -> None:
    with path.open("w", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)


def _signed_mod_diff(a: int, b: int, modulus: int = _DEFAULT_WRAP_MODULUS) -> int:
    diff = (a - b) % modulus
    if diff >= modulus // 2:
        diff -= modulus
    return diff


def _unsigned_mod_diff(prev: int, cur: int, modulus: int = _DEFAULT_WRAP_MODULUS) -> int:
    """Signed step from ``prev`` to ``cur`` across unsigned ``modulus`` wraparound."""
    return _signed_mod_diff(cur, prev, modulus)


def unpack_header(buf: Any, offset: int = 0) -> dict[str, int]:
    """Unpack a 64-byte DMA block header at ``offset``."""
    magic, typ, channel, samples, seq, ts = HEADER_STRUCT.unpack_from(buf, offset)
    return {
        "magic": int(magic),
        "type": int(typ),
        "channel": int(channel),
        "samples": int(samples),
        "seq": int(seq),
        "ts": int(ts),
    }


def check_block_continuity(
    starts: Optional[Sequence[Optional[int]]],
    counts: Sequence[int],
    *,
    driver_reported_drops: int = 0,
    has_device_timestamps: bool = True,
    wrap_modulus: Optional[int] = _DEFAULT_WRAP_MODULUS,
) -> dict[str, Any]:
    """Check adjacent block continuity per RFC-0008 §2.2 and §4.1.

    Computes ``g_i = s_{i+1} - (s_i + n_i)`` after unwrapping timestamps modulo
    ``wrap_modulus``. Even when ``driver_reported_drops == 0``, any non-zero
    boundary delta fails continuity with ``status`` set to ``"gap"``,
    ``"overlap"``, or ``"anomaly"``.
    """
    _require(
        _is_int(driver_reported_drops) and int(driver_reported_drops) >= 0,
        f"driver_reported_drops must be a non-negative integer, got {driver_reported_drops!r}",
    )
    if wrap_modulus is not None:
        _require(
            _is_int(wrap_modulus) and int(wrap_modulus) > 0,
            f"wrap_modulus must be a positive integer or None, got {wrap_modulus!r}",
        )
        wrap_mod: Optional[int] = int(wrap_modulus)
    else:
        wrap_mod = None

    counts_list: list[int] = []
    for idx, cnt in enumerate(counts):
        _require(_is_int(cnt) and int(cnt) >= 0, f"counts[{idx}] must be a non-negative integer, got {cnt!r}")
        counts_list.append(int(cnt))

    drops = int(driver_reported_drops)

    if starts is not None:
        starts_raw = list(starts)
        _require(
            len(starts_raw) == len(counts_list),
            f"starts length ({len(starts_raw)}) must match counts length ({len(counts_list)})",
        )
    else:
        starts_raw = []

    if (
        has_device_timestamps is False
        or starts is None
        or any(s is None for s in starts_raw)
    ):
        return {
            "status": "unknown",
            "continuity_known": False,
            "passed": False,
            "reason": "missing_device_timestamps",
            "block_count": len(counts_list),
            "driver_reported_drops": drops,
            "has_device_timestamps": False,
            "wrap_modulus": wrap_mod,
            "wrap_events": 0,
            "unwrapped_starts": None,
            "boundary_deltas": [],
            "gaps": [],
            "overlaps": [],
        }

    if len(counts_list) == 0:
        return {
            "status": "unknown",
            "continuity_known": False,
            "passed": False,
            "reason": "empty_stream",
            "block_count": 0,
            "driver_reported_drops": drops,
            "has_device_timestamps": True,
            "wrap_modulus": wrap_mod,
            "wrap_events": 0,
            "unwrapped_starts": [],
            "boundary_deltas": [],
            "gaps": [],
            "overlaps": [],
        }

    raw_starts: list[int] = []
    for idx, s in enumerate(starts_raw):
        _require(_is_int(s), f"starts[{idx}] must be an integer or None, got {s!r}")
        raw_starts.append(int(s))

    unwrapped: list[int] = [raw_starts[0]]
    wrap_events = 0
    if wrap_mod is not None:
        half = wrap_mod // 2
        offset = 0
        for idx in range(1, len(raw_starts)):
            raw_diff = raw_starts[idx] - raw_starts[idx - 1]
            if raw_diff < -half:
                offset += wrap_mod
                wrap_events += 1
            unwrapped.append(raw_starts[idx] + offset)
    else:
        unwrapped = list(raw_starts)

    boundary_deltas: list[int] = []
    gaps: list[dict[str, int]] = []
    overlaps: list[dict[str, int]] = []

    for idx in range(len(unwrapped) - 1):
        expected_start = unwrapped[idx] + counts_list[idx]
        actual_start = unwrapped[idx + 1]
        delta = actual_start - expected_start
        boundary_deltas.append(delta)
        if delta > 0:
            gaps.append(
                {
                    "boundary": idx,
                    "from_block": idx,
                    "to_block": idx + 1,
                    "expected_start": expected_start,
                    "actual_start": actual_start,
                    "delta_samples": delta,
                }
            )
        elif delta < 0:
            overlaps.append(
                {
                    "boundary": idx,
                    "from_block": idx,
                    "to_block": idx + 1,
                    "expected_start": expected_start,
                    "actual_start": actual_start,
                    "delta_samples": delta,
                }
            )

    if gaps and overlaps:
        status = "anomaly"
        reason: Optional[str] = "timestamp_gap_and_overlap"
    elif gaps:
        status = "gap"
        reason = "timestamp_gap"
    elif overlaps:
        status = "overlap"
        reason = "timestamp_overlap_or_reorder"
    elif drops > 0:
        status = "anomaly"
        reason = "driver_reported_drops_without_timestamp_gap"
    else:
        status = "pass"
        reason = None

    return {
        "status": status,
        "continuity_known": True,
        "passed": status == "pass",
        "reason": reason,
        "block_count": len(counts_list),
        "driver_reported_drops": drops,
        "has_device_timestamps": True,
        "wrap_modulus": wrap_mod,
        "wrap_events": wrap_events,
        "unwrapped_starts": unwrapped,
        "boundary_deltas": boundary_deltas,
        "gaps": gaps,
        "overlaps": overlaps,
    }


def verify_siso_rx_blocks(
    raw_bytes: Any,
    *,
    expected_blocks: int,
    expected_samples: int,
    expected_channel: int,
    sample_rate_hz: int = RATE,
    wrap_modulus: int = _DEFAULT_WRAP_MODULUS,
    allow_discontinuity: bool = False,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Verify a single-channel RX DMA byte stream and return contiguous complex64 IQ."""
    _require(_is_int(expected_blocks) and int(expected_blocks) >= 1, "expected_blocks must be >= 1")
    _require(_is_int(expected_samples) and int(expected_samples) >= 1, "expected_samples must be >= 1")
    _require(
        _is_int(expected_channel) and 0 <= int(expected_channel) <= 255,
        "expected_channel must be within [0, 255]",
    )
    _require(_is_int(sample_rate_hz) and int(sample_rate_hz) > 0, "sample_rate_hz must be positive")

    n_blocks = int(expected_blocks)
    n_samples = int(expected_samples)
    channel = int(expected_channel)
    block_size = HEADER_BYTES + 4 * n_samples
    expected_bytes = n_blocks * block_size

    buf = np.frombuffer(raw_bytes, dtype=np.uint8)
    _require(
        buf.size == expected_bytes,
        f"unexpected SISO RX byte length: got {buf.size}, expected {expected_bytes}",
    )

    blocks = buf.reshape(n_blocks, block_size)
    starts: list[int] = []
    counts: list[int] = []
    seqs: list[int] = []

    for idx in range(n_blocks):
        hdr = unpack_header(blocks[idx], 0)
        if hdr["magic"] != HEADER_MAGIC:
            raise ValueError(f"block {idx}: bad header magic {hex(hdr['magic'])} != {hex(HEADER_MAGIC)}")
        if hdr["type"] != HEADER_TYPE:
            raise ValueError(f"block {idx}: bad header type {hdr['type']} != {HEADER_TYPE}")
        if hdr["channel"] != channel:
            raise ValueError(f"block {idx}: channel {hdr['channel']} != expected {channel}")
        if hdr["samples"] != n_samples:
            raise ValueError(f"block {idx}: samples {hdr['samples']} != expected {n_samples}")
        starts.append(hdr["ts"])
        counts.append(hdr["samples"])
        seqs.append(hdr["seq"])

    ts_cont = check_block_continuity(
        starts,
        counts,
        driver_reported_drops=0,
        has_device_timestamps=True,
        wrap_modulus=wrap_modulus,
    )
    seq_wrap_mod = int(wrap_modulus)
    seq_discontinuities: list[dict[str, int]] = []
    for idx in range(len(seqs) - 1):
        step = _unsigned_mod_diff(seqs[idx], seqs[idx + 1], seq_wrap_mod)
        if step != 1:
            seq_discontinuities.append(
                {"boundary": idx, "from_seq": seqs[idx], "to_seq": seqs[idx + 1], "step": step}
            )
    seq_passed = len(seq_discontinuities) == 0
    seq_cont: dict[str, Any] = {
        "status": "pass" if seq_passed else "discontinuity",
        "passed": seq_passed,
        "wrap_modulus": seq_wrap_mod,
        "discontinuities": seq_discontinuities,
    }
    ts_passed = bool(ts_cont["passed"])
    all_passed = ts_passed and seq_passed
    if all_passed:
        combined_status = "pass"
    elif not ts_passed:
        combined_status = str(ts_cont["status"])
    else:
        combined_status = "sequence_discontinuity"
    combined_continuity: dict[str, Any] = {
        **ts_cont,
        "status": combined_status,
        "passed": all_passed,
        "timestamp_passed": ts_passed,
        "sequence_passed": seq_passed,
    }
    if not all_passed and combined_continuity.get("reason") is None:
        combined_continuity["reason"] = "sequence_discontinuity"

    if not allow_discontinuity:
        if not ts_passed:
            raise ValueError(
                f"SISO RX timestamp continuity failed: status={ts_cont['status']} "
                f"gaps={len(ts_cont['gaps'])} overlaps={len(ts_cont['overlaps'])}"
            )
        if not seq_passed:
            raise ValueError(
                f"SISO RX sequence continuity failed: status=sequence_discontinuity "
                f"discontinuities={len(seq_discontinuities)}"
            )

    iq_i16 = np.ascontiguousarray(blocks[:, HEADER_BYTES:]).view("<i2").reshape(-1, 2)
    clips = int(((iq_i16 == -32768) | (iq_i16 == 32767)).sum())
    peak = int(np.max(np.abs(iq_i16.astype(np.int32))))
    component_rms = float(np.sqrt(np.mean(iq_i16.astype(np.float64) ** 2)))
    iq = np.ascontiguousarray(
        iq_i16[:, 0].astype(np.complex64) + 1j * iq_i16[:, 1].astype(np.complex64),
        dtype=np.complex64,
    )

    audit: dict[str, Any] = {
        "channel": channel,
        "blocks": n_blocks,
        "samples_per_block": n_samples,
        "total_samples": int(iq.size),
        "sample_rate_hz": int(sample_rate_hz),
        "timestamp_first": starts[0],
        "timestamp_last": starts[-1],
        "seq_first": seqs[0],
        "seq_last": seqs[-1],
        "passed": all_passed,
        "timestamp_continuity": ts_cont,
        "sequence_continuity": seq_cont,
        "seq_discontinuities": seq_discontinuities,
        "clips": clips,
        "peak": peak,
        "component_rms": component_rms,
        "continuity": combined_continuity,
    }
    return iq, audit


def _block_phase(idx: int, warm: int) -> str:
    if idx == 0:
        return "startup"
    if idx < warm:
        return "warmup"
    return "business"


def _boundary_label(idx: int, warm: int) -> str:
    if idx == 0:
        return "startup_0_to_1"
    if idx == warm - 1:
        return "warmup_to_business"
    if idx < warm:
        return "warmup"
    return "business"


def _format_host_entry(
    host_times: Optional[Sequence[Sequence[int]]],
    idx: int,
) -> tuple[Optional[int], Optional[int], Optional[float], Optional[float], Optional[int]]:
    if host_times is None:
        return None, None, None, None, None
    begin_ns, end_ns, api_ts = host_times[idx]
    call_ms = (int(end_ns) - int(begin_ns)) / 1e6
    step_ms = None if idx == 0 else (int(begin_ns) - int(host_times[idx - 1][0])) / 1e6
    return int(begin_ns), int(end_ns), float(call_ms), (None if step_ms is None else float(step_ms)), int(api_ts)


def analyze_and_split(
    slab: np.ndarray,
    *,
    out_dir: Optional[Path | str] = None,
    warm: int = 8,
    count: int = 44,
    expected_channels: tuple[int, int] = (0, 1),
    sample_rate_hz: int = RATE,
    block_samples: int = BLOCK_SAMPLES,
    host_times: Optional[Sequence[Sequence[int]]] = None,
    keep_raw: bool = False,
    save_rx_head: bool = True,
    chip: Optional[int] = None,
    mask: Optional[int] = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Parse dual-channel DMA blocks, audit continuity per RFC-0008, and align IQ.

    - Never subtracts device timestamps from host CLOCK_MONOTONIC timestamps.
    - Never deletes block 0 or counts startup/warmup gaps as business drops.
    - On rejection, writes diagnostic artifacts and forces ``rx_raw.bin`` dump when
      ``out_dir`` is provided before raising :class:`CaptureAlignmentError`.
    """
    _require(_is_int(warm) and int(warm) >= 1, "warm must be >= 1")
    _require(_is_int(count) and int(count) >= 1, "count must be >= 1")
    _require(_is_int(sample_rate_hz) and int(sample_rate_hz) > 0, "sample_rate_hz must be positive")
    _require(_is_int(block_samples) and int(block_samples) >= 1, "block_samples must be positive")

    warm_i = int(warm)
    count_i = int(count)
    rate_i = int(sample_rate_hz)
    n_i = int(block_samples)
    slot_size = HEADER_BYTES + 4 * n_i
    total_blocks = warm_i + count_i

    expected = [int(c) for c in expected_channels]
    _require(
        len(expected) == 2
        and all(_is_int(c) and 0 <= int(c) <= 255 for c in expected_channels)
        and expected[0] != expected[1],
        f"expected_channels must be two distinct ints in [0, 255], got {expected_channels!r}",
    )
    _require(
        isinstance(slab, np.ndarray) and slab.dtype == np.uint8 and slab.shape == (total_blocks, 2 * slot_size),
        f"expected uint8 DMA slab {(total_blocks, 2 * slot_size)}, "
        f"got {getattr(slab, 'dtype', None)} {getattr(slab, 'shape', None)}",
    )
    if host_times is not None:
        _require(
            len(host_times) == total_blocks,
            f"expected {total_blocks} host_times entries, got {len(host_times)}",
        )

    folder: Optional[Path] = None
    if out_dir is not None:
        folder = Path(out_dir)
        folder.mkdir(parents=True, exist_ok=True)

    head_count = min(warm_i + 2, total_blocks)
    head_path: Optional[Path] = None
    head_sha: Optional[str] = None
    if folder is not None and save_rx_head:
        head_path = folder / "rx_head.bin"
        np.ascontiguousarray(slab[:head_count]).tofile(head_path)
        head_sha = _sha256_file(head_path)

    records: list[dict[str, Any]] = []
    prev_hdrs: Optional[list[dict[str, int]]] = None
    for idx in range(total_blocks):
        row = slab[idx]
        hdrs = [unpack_header(row, slot * slot_size) for slot in range(2)]
        ch_entries: list[dict[str, Any]] = []
        for slot, h in enumerate(hdrs):
            if prev_hdrs is None:
                gap_samples: Optional[int] = None
                gap_ms: Optional[float] = None
                seq_step: Optional[int] = None
            else:
                prev_h = prev_hdrs[slot]
                gap_samples = _signed_mod_diff(h["ts"], prev_h["ts"]) - n_i
                gap_ms = gap_samples / rate_i * 1000.0
                seq_step = _unsigned_mod_diff(prev_h["seq"], h["seq"], _DEFAULT_WRAP_MODULUS)
            ch_entries.append(
                {
                    "chan": h["channel"],
                    "magic": h["magic"],
                    "type": h["type"],
                    "samples": h["samples"],
                    "seq": h["seq"],
                    "ts": h["ts"],
                    "gap_samples": gap_samples,
                    "gap_ms": gap_ms,
                    "seq_step": seq_step,
                }
            )
        h_begin, h_end, h_call_ms, h_step_ms, api_ts = _format_host_entry(host_times, idx)
        records.append(
            {
                "block_idx": idx,
                "phase": _block_phase(idx, warm_i),
                "host_begin_ns": h_begin,
                "host_end_ns": h_end,
                "host_call_ms": h_call_ms,
                "host_step_ms": h_step_ms,
                "api_ts": api_ts,
                "channels": ch_entries,
                "dt_ch1_minus_ch0": _signed_mod_diff(ch_entries[1]["ts"], ch_entries[0]["ts"]),
            }
        )
        prev_hdrs = hdrs

    if folder is not None:
        blocks_path = folder / "blocks.jsonl"
        with blocks_path.open("w", encoding="utf-8") as stream:
            for rec in records:
                stream.write(json.dumps(rec, allow_nan=False) + "\n")
        _write_json(folder / "headers_all.json", records)

    startup_and_warmup_boundaries: list[dict[str, Any]] = []
    business_boundaries: list[dict[str, Any]] = []
    startup_anomalies: list[str] = []
    rejection_reasons: list[str] = []
    business_port_order_ok = True
    business_all_continuous = True

    for rec in records:
        idx = rec["block_idx"]
        chs = rec["channels"]
        order = [chs[0]["chan"], chs[1]["chan"]]
        is_business = idx >= warm_i
        if order != expected:
            msg = f"block {idx} ({rec['phase']}): port order {order} != expected {expected}"
            if is_business:
                business_port_order_ok = False
                rejection_reasons.append(msg)
            else:
                startup_anomalies.append(msg)
        for slot, ch in enumerate(chs):
            if ch["magic"] != HEADER_MAGIC or ch["type"] != HEADER_TYPE or ch["samples"] != n_i:
                msg = (
                    f"block {idx} ({rec['phase']}) slot {slot} chan {ch['chan']}: "
                    f"bad header magic={hex(ch['magic'])} type={ch['type']} samples={ch['samples']}"
                )
                if is_business:
                    rejection_reasons.append(msg)
                else:
                    startup_anomalies.append(msg)

    for idx in range(total_blocks - 1):
        cur = records[idx]
        nxt = records[idx + 1]
        c0, c1 = nxt["channels"][0], nxt["channels"][1]
        boundary = {
            "from_block": idx,
            "to_block": idx + 1,
            "label": _boundary_label(idx, warm_i),
            "device_domain": {
                "ch0_chan": c0["chan"],
                "ch0_gap_samples": c0["gap_samples"],
                "ch0_gap_ms": c0["gap_ms"],
                "ch0_seq_step": c0["seq_step"],
                "ch1_chan": c1["chan"],
                "ch1_gap_samples": c1["gap_samples"],
                "ch1_gap_ms": c1["gap_ms"],
                "ch1_seq_step": c1["seq_step"],
                "dt_from": cur["dt_ch1_minus_ch0"],
                "dt_to": nxt["dt_ch1_minus_ch0"],
            },
            "host_domain": {
                "to_block_call_ms": nxt["host_call_ms"],
                "step_ms": nxt["host_step_ms"],
            },
        }
        if idx < warm_i:
            startup_and_warmup_boundaries.append(boundary)
            if (
                c0["gap_samples"] != 0
                or c1["gap_samples"] != 0
                or c0["seq_step"] != 1
                or c1["seq_step"] != 1
            ):
                startup_anomalies.append(
                    f"boundary {idx}->{idx + 1} ({boundary['label']}): "
                    f"ch0(gap={c0['gap_samples']}, seq_step={c0['seq_step']}) "
                    f"ch1(gap={c1['gap_samples']}, seq_step={c1['seq_step']})"
                )
        else:
            business_boundaries.append(boundary)
            for slot, ch in enumerate((c0, c1)):
                if ch["gap_samples"] != 0:
                    business_all_continuous = False
                    rejection_reasons.append(
                        f"business gap on ch={ch['chan']} (slot={slot}) at boundary {idx}->{idx + 1}: "
                        f"gap_samples={ch['gap_samples']}"
                    )
                if ch["seq_step"] != 1:
                    business_all_continuous = False
                    rejection_reasons.append(
                        f"business seq jump on ch={ch['chan']} (slot={slot}) at boundary {idx}->{idx + 1}: "
                        f"seq_step={ch['seq_step']}"
                    )

    biz_records = records[warm_i:]
    continuity_by_slot = [
        check_block_continuity(
            [rec["channels"][slot]["ts"] for rec in biz_records],
            [n_i] * len(biz_records),
            driver_reported_drops=0,
            has_device_timestamps=True,
            wrap_modulus=_DEFAULT_WRAP_MODULUS,
        )
        for slot in range(2)
    ]

    dt_ref = int(biz_records[0]["dt_ch1_minus_ch0"])
    if abs(dt_ref) >= n_i:
        rejection_reasons.append(f"excessive inter-channel skew at block {warm_i}: dt={dt_ref} (limit |dt| < {n_i})")
    business_dt_constant = True
    for rec in biz_records[1:]:
        if rec["dt_ch1_minus_ch0"] != dt_ref:
            business_dt_constant = False
            rejection_reasons.append(
                f"inter-channel skew changed at block {rec['block_idx']}: "
                f"dt={rec['dt_ch1_minus_ch0']} != ref {dt_ref}"
            )

    raw_biz = slab[warm_i:].reshape(count_i, 2, slot_size)[:, :, HEADER_BYTES:].view("<i2").reshape(count_i, 2, n_i, 2)
    ci_biz = raw_biz.transpose(1, 0, 2, 3).reshape(2, -1, 2)
    clips = [int(((x == -32768) | (x == 32767)).sum()) for x in ci_biz]
    peak = [int(np.max(np.abs(x.astype(np.int32)))) for x in ci_biz]
    rms = [float(np.sqrt(np.mean(x.astype(np.float64) ** 2))) for x in ci_biz]
    dc_offset = [
        [float(np.mean(x[:, 0], dtype=np.float64)), float(np.mean(x[:, 1], dtype=np.float64))]
        for x in ci_biz
    ]

    raw_warm = slab[:warm_i].reshape(warm_i, 2, slot_size)[:, :, HEADER_BYTES:].view("<i2").reshape(warm_i, 2, n_i, 2)
    ci_warm = raw_warm.transpose(1, 0, 2, 3).reshape(2, -1, 2)
    warmup_clips = [int(((x == -32768) | (x == 32767)).sum()) for x in ci_warm]

    aligned_valid = len(rejection_reasons) == 0
    raw_saved = False
    raw_path: Optional[Path] = None
    raw_sha: Optional[str] = None
    if folder is not None and (keep_raw or not aligned_valid):
        raw_path = folder / "rx_raw.bin"
        np.ascontiguousarray(slab).tofile(raw_path)
        raw_saved = True
        raw_sha = _sha256_file(raw_path)

    nr = ci_biz.shape[1] - abs(dt_ref) if abs(dt_ref) < n_i else 0
    ts_ch0 = int(biz_records[0]["channels"][0]["ts"])
    ts_ch1 = int(biz_records[0]["channels"][1]["ts"])
    ts_start = ts_ch1 if dt_ref >= 0 else ts_ch0
    ts_unit = "rf_samples_245p76msps" if rate_i == RATE else f"rf_samples_{rate_i}hz"

    report: dict[str, Any] = {
        "aligned_valid": aligned_valid,
        "rejection_reasons": rejection_reasons,
        "chip": chip,
        "mask": mask,
        "expected_channels": expected,
        "rate": rate_i,
        "n": n_i,
        "warm": warm_i,
        "count": count_i,
        "total_blocks": total_blocks,
        "delta": dt_ref,
        "ts_start": ts_start,
        "aligned": int(nr),
        "clips": clips,
        "warmup_clips": warmup_clips,
        "peak": peak,
        "component_rms": rms,
        "rms": rms,
        "rms_note": "component_rms is RMS across interleaved int16 I and Q components",
        "dc_offset": dc_offset,
        "ts_unit": ts_unit,
        "ts_bits": _TS_BITS,
        "ts_wrap_modulus": _DEFAULT_WRAP_MODULUS,
        "continuity_by_slot": continuity_by_slot,
        "startup_gap_0_to_1": startup_and_warmup_boundaries[0] if startup_and_warmup_boundaries else None,
        "startup_and_warmup_boundaries": startup_and_warmup_boundaries,
        "startup_anomalies": startup_anomalies,
        "business_boundary_count": len(business_boundaries),
        "business_all_continuous": business_all_continuous,
        "business_port_order_ok": business_port_order_ok,
        "business_dt_constant": business_dt_constant,
        "business_boundaries_with_anomaly": [
            b
            for b in business_boundaries
            if b["device_domain"]["ch0_gap_samples"] != 0
            or b["device_domain"]["ch1_gap_samples"] != 0
            or b["device_domain"]["ch0_seq_step"] != 1
            or b["device_domain"]["ch1_seq_step"] != 1
            or b["device_domain"]["dt_from"] != b["device_domain"]["dt_to"]
        ],
        "rx_head_blocks": head_count if (folder is not None and save_rx_head) else 0,
        "rx_head_file": head_path.name if head_path is not None else None,
        "rx_head_sha256": head_sha,
        "raw_saved": raw_saved,
        "rx_raw_file": raw_path.name if raw_path is not None else None,
        "rx_raw_sha256": raw_sha,
        "clock_domain_note": (
            "Device timestamps (gap_samples/gap_ms/ts/dt) and host CLOCK_MONOTONIC "
            "(host_call_ms/host_step_ms) are kept in separate clock domains; startup/warmup "
            "boundaries are reported separately and never counted as business drops."
        ),
    }

    if folder is not None:
        _write_json(folder / "device.json", report)

    if not aligned_valid:
        raise CaptureAlignmentError(
            "RFC-0008 alignment/continuity check failed: " + "; ".join(rejection_reasons),
            report=report,
            rejection_reasons=rejection_reasons,
        )

    aligned_views = [ci_biz[0, max(0, dt_ref) :][:nr], ci_biz[1, max(0, -dt_ref) :][:nr]]
    samples = np.empty((2, nr), dtype=np.complex64)
    for ch_idx, view in enumerate(aligned_views):
        samples[ch_idx] = view[:, 0].astype(np.complex64) + 1j * view[:, 1].astype(np.complex64)
    return np.ascontiguousarray(samples, dtype=np.complex64), report


def _summarize_durations_ns(values: Sequence[int]) -> dict[str, Any]:
    if not values:
        return {
            "count": 0,
            "negative_count": 0,
            "min_ns": None,
            "p50_ns": None,
            "p95_ns": None,
            "p99_ns": None,
            "max_ns": None,
            "min_ms": None,
            "p50_ms": None,
            "p95_ms": None,
            "p99_ms": None,
            "max_ms": None,
        }
    arr = np.asarray(values, dtype=np.float64)
    p50, p95, p99 = (float(x) for x in np.percentile(arr, [50, 95, 99]))
    min_ns = float(np.min(arr))
    max_ns = float(np.max(arr))
    neg = int(np.sum(arr < 0))
    return {
        "count": int(arr.size),
        "negative_count": neg,
        "min_ns": min_ns,
        "p50_ns": p50,
        "p95_ns": p95,
        "p99_ns": p99,
        "max_ns": max_ns,
        "min_ms": min_ns / 1e6,
        "p50_ms": p50 / 1e6,
        "p95_ms": p95 / 1e6,
        "p99_ms": p99 / 1e6,
        "max_ms": max_ns / 1e6,
    }


def parse_block_log(
    path: Path | str,
    *,
    block_samples: int = BLOCK_SAMPLES,
    wrap_modulus: int = _DEFAULT_WRAP_MODULUS,
) -> dict[str, Any]:
    """Parse JSONL output from the loopback collector ``BLOCK_LOG`` trace.

    Validates monotonic phase transitions (``prime`` -> ``prefill`` -> ``warmup`` -> ``data``),
    counts clipped components, checks device timestamp continuity per phase, and summarizes
    host ``CLOCK_MONOTONIC`` stage latency quantiles.
    """
    _require(_is_int(block_samples) and int(block_samples) >= 1, "block_samples must be positive")
    log_path = Path(path)
    records: list[dict[str, Any]] = []
    with log_path.open("r", encoding="utf-8") as stream:
        for line_no, raw_line in enumerate(stream, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            item = json.loads(stripped)
            if not isinstance(item, dict):
                raise ValueError(f"{log_path}:{line_no}: expected JSON object row")
            phase = item.get("phase")
            if phase not in _PHASE_ORDER:
                raise ValueError(f"{log_path}:{line_no}: unknown phase {phase!r}")
            records.append(item)

    phase_counts: dict[str, int] = {name: 0 for name in _PHASE_ORDER}
    clipped_by_phase: dict[str, int] = {name: 0 for name in _PHASE_ORDER}
    phase_order_seen: list[str] = []
    phase_violations: list[dict[str, Any]] = []
    phase_records: dict[str, list[dict[str, Any]]] = {name: [] for name in _PHASE_ORDER}

    prev_rank = -1
    prev_phase: Optional[str] = None
    prev_index: Optional[int] = None
    index_monotonic = True
    total_clipped = 0

    latency_samples: dict[str, list[int]] = {
        "wait_to_ready": [],
        "submit_to_sent": [],
        "save_to_written": [],
    }
    latency_pairs = (
        ("wait_to_ready", "wait", "ready"),
        ("submit_to_sent", "submit", "sent"),
        ("save_to_written", "save", "written"),
    )

    for row_idx, rec in enumerate(records):
        phase = rec["phase"]
        rank = _PHASE_ORDER[phase]
        if prev_phase != phase:
            phase_order_seen.append(phase)
        if rank < prev_rank:
            phase_violations.append(
                {
                    "row": row_idx,
                    "index": rec.get("index"),
                    "from_phase": prev_phase,
                    "to_phase": phase,
                }
            )
        prev_rank = max(prev_rank, rank)
        prev_phase = phase

        idx_val = rec.get("index")
        if idx_val is not None:
            _require(_is_int(idx_val), f"row {row_idx}: index must be an integer, got {idx_val!r}")
            idx_i = int(idx_val)
            if prev_index is not None and idx_i <= prev_index:
                index_monotonic = False
            prev_index = idx_i

        clipped_val = rec.get("clipped", 0)
        _require(
            _is_int(clipped_val) and int(clipped_val) >= 0,
            f"row {row_idx}: clipped must be a non-negative integer, got {clipped_val!r}",
        )
        clipped_i = int(clipped_val)
        total_clipped += clipped_i
        clipped_by_phase[phase] += clipped_i
        phase_counts[phase] += 1
        phase_records[phase].append(rec)

        for key, start_k, end_k in latency_pairs:
            t0 = rec.get(start_k)
            t1 = rec.get(end_k)
            if _is_int(t0) and _is_int(t1) and int(t0) > 0 and int(t1) > 0:
                latency_samples[key].append(int(t1) - int(t0))

    continuity_by_phase: dict[str, dict[str, Any]] = {}
    for phase in _PHASE_ORDER:
        rows = phase_records[phase]
        if not rows:
            continue
        counts = [
            int(r["samples"]) if _is_int(r.get("samples")) and int(r["samples"]) > 0 else int(block_samples)
            for r in rows
        ]
        starts: list[Optional[int]] = []
        for r in rows:
            ts_val = r.get("ts")
            recv_val = r.get("received", 0)
            has_rx_ts = _is_int(ts_val) and (int(ts_val) > 0 or (_is_int(recv_val) and int(recv_val) > 0))
            starts.append(int(ts_val) if has_rx_ts else None)
        has_all_ts = all(s is not None for s in starts)
        continuity_by_phase[phase] = check_block_continuity(
            starts if has_all_ts else None,
            counts,
            driver_reported_drops=0,
            has_device_timestamps=has_all_ts,
            wrap_modulus=wrap_modulus,
        )

    return {
        "path": str(log_path),
        "total_records": len(records),
        "phase_counts": phase_counts,
        "phase_order_seen": phase_order_seen,
        "phase_transitions_monotonic": len(phase_violations) == 0,
        "phase_violations": phase_violations,
        "index_monotonic": index_monotonic,
        "clipped_components": total_clipped,
        "clipped_by_phase": clipped_by_phase,
        "continuity_by_phase": continuity_by_phase,
        "host_latency": {
            key: _summarize_durations_ns(vals)
            for key, vals in latency_samples.items()
        },
        "host_domain_note": (
            "Host latency quantiles use CLOCK_MONOTONIC durations and are strictly "
            "separate from device sample-clock timestamps."
        ),
    }


__all__ = [
    "BLOCK_SAMPLES",
    "BLOCK_SIZE",
    "CaptureAlignmentError",
    "HEADER_BYTES",
    "HEADER_MAGIC",
    "HEADER_STRUCT",
    "HEADER_TYPE",
    "PAGE_ALIGN",
    "RATE",
    "analyze_and_split",
    "check_block_continuity",
    "parse_block_log",
    "unpack_header",
    "verify_siso_rx_blocks",
]
