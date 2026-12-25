"""Unit tests for offline SISO framing, guardrails, batch auditing, and E2E replay."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

import link_metrics  # noqa: E402
from tools.rf import continuity, dsp, framing, siso  # noqa: E402


def _make_args(**overrides) -> argparse.Namespace:
    defaults = dict(
        mode="stub",
        direction="pdsch",
        rate=245_760_000,
        count=2,
        peak=6000,
        seed=2401,
        narrowband_training=False,
        confirm_coax=False,
        confirm_ota_ism=False,
        library=None,
        rf_hz=None,
        tx_channel=None,
        rx_channel=None,
        tx_atten_db=None,
        rx_gain_db=None,
        backoff_db=0.0,
        pool_blocks=None,
        prefill_blocks=None,
    )
    defaults.update(overrides)
    return argparse.Namespace(**defaults)


def _make_batch_args(out_dir: Path, **overrides) -> argparse.Namespace:
    defaults = dict(
        out_dir=out_dir,
        mode="stub",
        direction="pdsch",
        burst_size=2,
        bursts=3,
        rate=245_760_000,
        peak=3072,
        seed=10_000,
        keep_raw="edges_and_errors",
        narrowband_training=False,
        confirm_coax=False,
        library=None,
        rf_hz=None,
        tx_channel=None,
        rx_channel=None,
        tx_atten_db=None,
        rx_gain_db=None,
    )
    defaults.update(overrides)
    return argparse.Namespace(**defaults)


def _write_mock_siso_capture(
    folder: Path,
    plan: dict,
    args: argparse.Namespace,
    *,
    tx_channel: int = 0,
    rx_channel: int = 0,
    base_ts: int = 1000,
) -> dict:
    """Synthesize valid 0x5A5A DMA rx.bin + metadata from tx.ci16 without C driver."""
    rate = int(plan["rate"])
    count = int(plan["count"])
    m = rate // 2000
    num_blocks = 8 * count + 8
    tx_bytes = (folder / "tx.ci16").read_bytes()
    block_payload_bytes = 4 * m
    assert len(tx_bytes) == 4 * count * block_payload_bytes

    slot_size = continuity.HEADER_BYTES + block_payload_bytes
    rx_buf = bytearray(num_blocks * slot_size)
    for b in range(num_blocks):
        off = b * slot_size
        continuity.HEADER_STRUCT.pack_into(
            rx_buf,
            off,
            continuity.HEADER_MAGIC,
            continuity.HEADER_TYPE,
            rx_channel,
            m,
            b,
            base_ts + b * m,
        )
        src_blk = b % (4 * count)
        src_off = src_blk * block_payload_bytes
        rx_buf[off + continuity.HEADER_BYTES : off + slot_size] = tx_bytes[
            src_off : src_off + block_payload_bytes
        ]

    (folder / "rx.bin").write_bytes(rx_buf)
    mode = str(args.mode)
    settings = {
        "rf_hz": 1_000_000_000 if mode == "stub" else int(args.rf_hz),
        "rx_gain_db": 0.0 if mode == "stub" else float(args.rx_gain_db),
        "tx_atten_db": 50.0 if mode == "stub" else float(args.tx_atten_db),
        "tx_channel": tx_channel,
        "rx_channel": rx_channel,
    }
    cap = {
        "mode": mode,
        "settings": settings,
        "command": ["mock_rfai_loopback"],
        "driver": "0" * 64,
        "library": "0" * 64,
        "plan": siso.file_sha256(folder / "plan.json"),
        "pool_blocks": getattr(args, "pool_blocks", None),
        "prefill_blocks": getattr(args, "prefill_blocks", None),
        "block_log": None,
    }
    dev = {
        "passed": True,
        "tx_mode": mode,
        "samples_per_block": m,
        "rx_blocks": num_blocks,
        "tx_blocks": num_blocks,
        "num_blocks": num_blocks,
        "dropped_blocks": 0,
        "tx_timeout_count": 0,
        "clipped_components": 0,
        "tx_channel": tx_channel,
        "rx_channel": rx_channel,
        "tx_atten_readback_db": settings["tx_atten_db"],
        "rx_rate_readback_hz": rate,
    }
    siso.write_json(folder / "capture.json", cap)
    siso.write_json(folder / "device.json", dev)
    recorded = [folder / "rx.bin", folder / "device.json", folder / "capture.json"]
    status = {"code": 0, "files": {p.name: siso.file_sha256(p) for p in recorded}}
    siso.write_json(folder / "status.json", status)
    return status


def _prepare_and_mock_capture(
    folder: Path,
    *,
    direction: str = "pdsch",
    count: int = 3,
    seed: int = 2401,
    rate: int = 245_760_000,
    peak: int = 3072,
    mode: str = "stub",
    narrowband_training: bool = False,
):
    link_mod = siso._load_link()
    link = link_mod.Link(direction, audit=True)
    args = _make_args(
        direction=direction,
        count=count,
        seed=seed,
        rate=rate,
        peak=peak,
        mode=mode,
        narrowband_training=narrowband_training,
    )
    plan = siso.prepare_siso(folder, link, args, dsp_backend="numpy")
    cap_args = _make_args(
        direction=direction,
        count=count,
        seed=seed,
        rate=rate,
        peak=peak,
        mode="stub",
        narrowband_training=narrowband_training,
    )
    _write_mock_siso_capture(folder, plan, cap_args)
    return link, plan, cap_args


# ---------------------------------------------------------------------------
# RFC-0008 §4 #2 and §4 #3
# ---------------------------------------------------------------------------


def test_rfc0008_reacq_and_missing_settlement():
    tb_bits = 336
    rows = [
        dict(
            id=0, burst=0, trial_in_burst=0, seed=1, payload_sha256="p0",
            sync=True, reacquired=False, cfo_fallback=False, complete_output=True,
            crc_ok=True, tb_exact=True, undetected_error=False, ok=True, sw_ok=True,
            error_bits=0, compared_bits=tb_bits, cfo_hz=1.0,
        ),
        dict(
            id=1, burst=0, trial_in_burst=1, seed=2, payload_sha256="p1",
            sync=True, reacquired=False, cfo_fallback=False, complete_output=True,
            crc_ok=False, tb_exact=False, undetected_error=False, ok=False, sw_ok=True,
            error_bits=12, compared_bits=tb_bits, cfo_hz=2.0,
        ),
        dict(
            id=2, burst=0, trial_in_burst=2, seed=3, payload_sha256="p2",
            sync=True, reacquired=True, cfo_fallback=False, complete_output=True,
            crc_ok=True, tb_exact=True, undetected_error=False, ok=True, sw_ok=True,
            error_bits=0, compared_bits=tb_bits, cfo_hz=3.0,
        ),
        dict(
            id=3, burst=0, trial_in_burst=3, seed=4, payload_sha256="p3",
            sync=False, reacquired=False, cfo_fallback=False, complete_output=False,
            crc_ok=False, tb_exact=False, undetected_error=False, ok=False, sw_ok=True,
            error_bits=None, compared_bits=0, cfo_hz=None,
        ),
    ]
    stats = siso.aggregate_rows(rows)
    assert stats["sent"] == 4
    assert stats["synchronized"] == 3
    assert stats["complete_output"] == 3
    assert stats["tb_exact"] == 2
    assert stats["crc_failed"] == 1
    assert stats["missing"] == 1
    assert stats["failed"] == 2
    assert stats["timing_slips"] == 1
    assert stats["bler"] == pytest.approx(0.5)
    assert stats["compared_bits"] == 3 * tb_bits
    assert stats["ber"] == pytest.approx(12.0 / (3 * tb_bits))


def test_rfc0008_cfo_fallback_excluded_from_raw_stats():
    rows = [
        dict(
            id=0, burst=0, trial_in_burst=0, seed=10, payload_sha256="a",
            sync=True, reacquired=False, cfo_fallback=False, complete_output=True,
            crc_ok=True, tb_exact=True, undetected_error=False, ok=True, sw_ok=True,
            error_bits=0, compared_bits=336, cfo_hz=4.0,
        ),
        dict(
            id=1, burst=0, trial_in_burst=1, seed=11, payload_sha256="b",
            sync=True, reacquired=False, cfo_fallback=False, complete_output=True,
            crc_ok=True, tb_exact=True, undetected_error=False, ok=True, sw_ok=True,
            error_bits=0, compared_bits=336, cfo_hz=6.0,
        ),
        dict(
            id=2, burst=0, trial_in_burst=2, seed=12, payload_sha256="c",
            sync=True, reacquired=False, cfo_fallback=True, complete_output=True,
            crc_ok=True, tb_exact=True, undetected_error=False, ok=True, sw_ok=True,
            error_bits=0, compared_bits=336, cfo_hz=999.0,
        ),
    ]
    stats = siso.aggregate_rows(rows)
    assert stats["sent"] == 3
    assert stats["tb_exact"] == 3
    assert stats["cfo_fallbacks"] == 1
    assert stats["cfo_hz"]["count"] == 2
    assert stats["cfo_hz"]["mean"] == pytest.approx(5.0)
    assert stats["cfo_hz"]["abs_max"] == pytest.approx(6.0)


# ---------------------------------------------------------------------------
# Framing, sync, slip reacquisition, guarded CFO, OOB filter
# ---------------------------------------------------------------------------


def test_phase_cfo_delay_and_lost_sync(tmp_path):
    link, plan, _ = _prepare_and_mock_capture(tmp_path, direction="pdsch", count=2, seed=2401)
    link_mod = siso._load_link()
    x, _ = siso.read_siso_iq(tmp_path, plan)

    out_ok = tmp_path / "ok"
    out_ok.mkdir()
    x_shift = np.roll(x, 371) * np.exp(1j * (0.8 + 2 * np.pi * 300 * np.arange(len(x)) / link.fs))
    rows = list(siso.decode_siso(link, x_shift, plan, tmp_path, out_ok))
    assert link_mod.quality(plan, rows)["failed"] == 0
    assert all(abs(r["cfo_hz"] - 300.0) < 2.0 for r in rows)

    out_zero = tmp_path / "zero"
    out_zero.mkdir()
    rows_lost = list(siso.decode_siso(link, x * 0, plan, tmp_path, out_zero))
    q_lost = link_mod.quality(plan, rows_lost)
    assert q_lost["missing"] == 2 and q_lost["bler"] == 1.0 and q_lost["ber"] is None


@pytest.mark.parametrize("direction,shared_coax", [("pdsch", False), ("pdsch", True), ("pusch", True)])
def test_tx_timing_slip_recovery(tmp_path, direction, shared_coax):
    link, plan, _ = _prepare_and_mock_capture(
        tmp_path, direction=direction, count=6, seed=4101, narrowband_training=True
    )
    link_mod = siso._load_link()
    x, _ = siso.read_siso_iq(tmp_path, plan)
    anchor = framing.acquire_burst(x, plan)[0]["offset"]
    n = link.fs // 1000
    cut = anchor + 2 * n * 3 - n // 4
    x_slipped = np.concatenate([x[:cut], np.zeros(8220, dtype=x.dtype), x[cut:]])

    out = tmp_path / "decode"
    out.mkdir()
    rows = list(siso.decode_siso(link, x_slipped, plan, tmp_path, out, shared_coax=shared_coax))
    assert link_mod.quality(plan, rows)["failed"] == 0
    assert rows[3]["reacquired"] is True
    assert rows[3]["timing_slip_samples"] == 8220
    assert all(rows[i]["reacquired"] is False and rows[i]["timing_slip_samples"] == 0 for i in (0, 1, 2, 4, 5))
    if shared_coax:
        assert all(np.isfinite(r["cfo_hz"]) for r in rows)


def test_acquire_burst_invalid_gain_degrades_single_trial(tmp_path, monkeypatch):
    link, plan, _ = _prepare_and_mock_capture(
        tmp_path, direction="pdsch", count=3, seed=4151, narrowband_training=True
    )
    link_mod = siso._load_link()
    x, _ = siso.read_siso_iq(tmp_path, plan)
    real_coax = framing.coax_frequency

    def nan_trial_1(sig, pos, period, fs, i, narrowband=False, backend="auto"):
        if i == 1:
            return float("nan"), 0.99
        return real_coax(sig, pos, period, fs, i, narrowband=narrowband, backend=backend)

    monkeypatch.setattr(framing, "coax_frequency", nan_trial_1)
    acqs = framing.acquire_burst(x, plan, shared_coax=True)
    assert acqs[0]["synced"] is True
    assert acqs[2]["synced"] is True
    assert acqs[1]["synced"] is False
    for key in ("offset", "score", "omega", "cfo_hz", "gain", "gain_abs"):
        assert acqs[1][key] is None
    assert acqs[1]["reacquired"] is False
    assert acqs[1]["timing_slip_samples"] == 0
    assert acqs[1]["cfo_fallback"] is False

    out = tmp_path / "decode"
    out.mkdir()
    rows = list(siso.decode_siso(link, x, plan, tmp_path, out, shared_coax=True))
    q = link_mod.quality(plan, rows)
    assert q["missing"] == 1 and q["failed"] == 1
    assert rows[0]["crc_ok"] and rows[2]["crc_ok"]


def test_no_backward_reacq_past_eof_and_anti_cherry_picking(tmp_path):
    link, plan, _ = _prepare_and_mock_capture(tmp_path, direction="pdsch", count=3, seed=4161)
    x, _ = siso.read_siso_iq(tmp_path, plan)
    n = link.fs // 1000
    pre = framing.marker(2, link.fs, False)
    acqs_full = framing.acquire_burst(x, plan)
    expected_2 = acqs_full[1]["offset"] + 2 * n
    eof = expected_2 - 1
    x_trunc = x[:eof].copy()
    x_trunc[eof - len(pre) : eof] = pre * 100.0
    acqs_trunc = framing.acquire_burst(x_trunc, plan)
    assert acqs_trunc[0]["synced"] is True
    assert acqs_trunc[1]["synced"] is True
    assert acqs_trunc[2]["synced"] is False

    # Anti-cherry-picking: zero trial 1 in cycle 0 even though cycle 1 duplicate is intact.
    period = 2 * n * 3
    pre_len = len(framing.marker(1, link.fs, False))
    anchor = acqs_full[0]["offset"]
    assert framing.locate(x[anchor + period + 2 * n : anchor + period + 2 * n + pre_len + 16], link.fs, 1, narrowband=False) is not None
    x_cut = x.copy()
    x_cut[anchor + 2 * n : anchor + 2 * n + pre_len] = 0
    out = tmp_path / "cut"
    out.mkdir()
    rows = list(siso.decode_siso(link, x_cut, plan, tmp_path, out, shared_coax=False))
    assert rows[0]["synced"] is True and rows[1]["synced"] is False and rows[2]["synced"] is True
    assert rows[1]["state"] == "missing"


def test_guarded_coax_cfo_partial_and_full_fallback(tmp_path):
    link, plan, _ = _prepare_and_mock_capture(tmp_path, direction="pdsch", count=6, seed=4301)
    link_mod = siso._load_link()
    x, _ = siso.read_siso_iq(tmp_path, plan)
    x_cfo = (x * np.exp(1j * 2 * np.pi * 5.0 * np.arange(len(x)) / link.fs)).astype(np.complex64)
    acqs = framing.acquire_burst(x_cfo, plan)
    n = link.fs // 1000
    period = 2 * n * 6
    pre_len = len(framing.marker(0, link.fs, False))
    rng = np.random.default_rng(999)
    for i in (3, 5):
        pos = acqs[i]["offset"]
        for s0 in [o for o in (pos - period, pos + period) if 0 <= o and o + pre_len <= len(x_cfo)]:
            amp = float(np.std(x_cfo[s0 : s0 + pre_len]))
            noise = (rng.standard_normal(pre_len) + 1j * rng.standard_normal(pre_len)) * (amp / math.sqrt(2))
            x_cfo[s0 : s0 + pre_len] = noise.astype(np.complex64)
    pos4 = acqs[4]["offset"]
    for s4 in [o for o in (pos4 - period, pos4 + period) if 0 <= o and o + pre_len <= len(x_cfo)]:
        x_cfo[s4 : s4 + pre_len] = 0

    out_p = tmp_path / "partial"
    out_p.mkdir()
    rows_p = list(siso.decode_siso(link, x_cfo, plan, tmp_path, out_p, shared_coax=True))
    assert link_mod.quality(plan, rows_p)["failed"] == 0
    for i in (0, 1, 2):
        assert rows_p[i]["cfo_fallback"] is False
        assert rows_p[i]["cycle_correlation"] > 0.99
        assert abs(rows_p[i]["cfo_hz"] - 5.0) < 0.05
    for i in (3, 4, 5):
        assert rows_p[i]["cfo_fallback"] is True
        assert rows_p[i]["cycle_correlation"] < 0.5
        assert abs(rows_p[i]["cfo_hz"] - 5.0) < 0.05
    assert rows_p[4]["raw_cycle_cfo_hz"] is None
    assert rows_p[4]["cycle_correlation"] == 0.0

    # Full-burst fallback defaults omega to 0.0.
    x_full = x.copy()
    for i in range(6):
        pos = acqs[i]["offset"]
        for s0 in [o for o in (pos - period, pos + period) if 0 <= o and o + pre_len <= len(x_full)]:
            amp = float(np.std(x_full[s0 : s0 + pre_len]))
            noise = (rng.standard_normal(pre_len) + 1j * rng.standard_normal(pre_len)) * (amp / math.sqrt(2))
            x_full[s0 : s0 + pre_len] = noise.astype(np.complex64)
    out_f = tmp_path / "full"
    out_f.mkdir()
    rows_f = list(siso.decode_siso(link, x_full, plan, tmp_path, out_f, shared_coax=True))
    assert link_mod.quality(plan, rows_f)["failed"] == 0
    assert all(r["cfo_fallback"] is True and r["cycle_correlation"] < 0.5 and r["cfo_hz"] == 0.0 for r in rows_f)


def test_guarded_coax_cfo_nan_raw_omega_excluded_from_fallback(tmp_path, monkeypatch):
    link, plan, _ = _prepare_and_mock_capture(tmp_path, direction="pdsch", count=4, seed=4302)
    x, _ = siso.read_siso_iq(tmp_path, plan)
    x_cfo = (x * np.exp(1j * 2 * np.pi * 5.0 * np.arange(len(x)) / link.fs)).astype(np.complex64)
    orig_coax_frequency = framing.coax_frequency

    def _patched_coax_frequency(search, pos, period, fs, idx, **kwargs):
        if idx == 0:
            return float("nan"), 0.99
        if idx == 1:
            return None, 0.0
        return orig_coax_frequency(search, pos, period, fs, idx, **kwargs)

    monkeypatch.setattr(framing, "coax_frequency", _patched_coax_frequency)
    acqs = framing.acquire_burst(x_cfo, plan, shared_coax=True)
    assert acqs[0]["synced"] is False
    for key in ("raw_cycle_cfo_hz", "cycle_correlation", "short_cfo_hz", "cfo_hz"):
        assert acqs[0][key] is None
    assert acqs[1]["synced"] is True and acqs[1]["cfo_fallback"] is True
    assert math.isfinite(acqs[1]["cfo_hz"]) and abs(acqs[1]["cfo_hz"] - 5.0) < 0.05

    out = tmp_path / "nan_fallback"
    out.mkdir()
    rows = list(siso.decode_siso(link, x_cfo, plan, tmp_path, out, shared_coax=True))
    assert rows[0]["synced"] is False
    assert rows[1]["synced"] is True
    assert rows[1]["cfo_fallback"] is True
    assert math.isfinite(rows[1]["cfo_hz"]) and abs(rows[1]["cfo_hz"] - 5.0) < 0.05
    assert rows[2]["cfo_fallback"] is False and rows[3]["cfo_fallback"] is False
    json.dumps(rows, allow_nan=False)


def test_coax_frequency_selects_best_candidate():
    fs = 7_680_000
    period = 2 * (fs // 1000) * 2
    pre = framing.marker(0, fs, narrowband=True)
    x = np.zeros(3 * period + len(pre), dtype=np.complex64)
    pos = period
    for k in (0, period, 2 * period):
        x[k : k + len(pre)] = pre
    x = (x * np.exp(1j * 2 * np.pi * 5.0 * np.arange(len(x)) / fs)).astype(np.complex64)
    rng = np.random.default_rng(7)
    x[pos + period : pos + period + len(pre)] = (
        rng.standard_normal(len(pre)) + 1j * rng.standard_normal(len(pre))
    ).astype(np.complex64)
    omega, corr = framing.coax_frequency(x, pos, period, fs, 0, narrowband=True)
    assert corr > 0.99
    assert abs(omega * fs / (2 * np.pi) - 5.0) < 0.05


def test_ul_bandpass_rejects_oob_and_leaves_demod_unfiltered(tmp_path):
    link, plan, _ = _prepare_and_mock_capture(
        tmp_path, direction="pusch", count=2, seed=4601, narrowband_training=True
    )
    x, _ = siso.read_siso_iq(tmp_path, plan)
    t = np.arange(len(x), dtype=np.float64) / link.fs
    interferer = (
        10_000.0
        + 10_000.0 * np.exp(-2j * np.pi * 10.0e6 * t)
        + 10_000.0 * np.exp(-2j * np.pi * 20.0e6 * t)
    ).astype(np.complex64)
    x_int = x + interferer
    acqs = framing.acquire_burst(x_int, plan, shared_coax=True)
    assert all(a["synced"] and a["score"] > 0.85 and a["cycle_correlation"] > 0.85 for a in acqs)

    out = tmp_path / "decode"
    out.mkdir()
    list(siso.decode_siso(link, x_int, plan, tmp_path, out, shared_coax=True))
    n = link.fs // 1000
    a0 = acqs[0]
    pos, omega, gain = a0["offset"], a0["omega"], a0["gain"]
    rx0 = np.load(out / "rx-0.npy")
    expected_slot = (
        x_int[pos + n // 2 : pos + 3 * n // 2]
        * np.exp(-1j * omega * (np.arange(n) + n // 2))
        / gain
    ).astype(np.complex64)
    np.testing.assert_array_equal(rx0, expected_slot)
    search = framing.prepare_search_signal(x_int, link.fs, True)
    filtered_slot = (
        search[pos + n // 2 : pos + 3 * n // 2]
        * np.exp(-1j * omega * (np.arange(n) + n // 2))
        / gain
    ).astype(np.complex64)
    assert not np.allclose(rx0, filtered_slot)


def test_legacy_plan_without_narrowband_training(tmp_path):
    link, plan, _ = _prepare_and_mock_capture(tmp_path, direction="pdsch", count=2, seed=4701)
    link_mod = siso._load_link()
    legacy = dict(plan)
    legacy.pop("narrowband_training", None)
    x, _ = siso.read_siso_iq(tmp_path, plan)
    out = tmp_path / "legacy"
    out.mkdir()
    rows = list(siso.decode_siso(link, x, legacy, tmp_path, out, shared_coax=True))
    assert link_mod.quality(legacy, rows)["failed"] == 0
    assert all(r["cfo_fallback"] is False for r in rows)


# ---------------------------------------------------------------------------
# Guardrails, Wilson CI, cleanup, batch pooling, paired summary
# ---------------------------------------------------------------------------


def test_validate_siso_capture_args_and_ism_edges(tmp_path):
    lib = tmp_path / "fake.so"
    lib.write_bytes(b"")

    ok_stub = siso.validate_siso_capture_args("stub", direction="pdsch", rate=245_760_000, count=2, peak=6000)
    assert ok_stub["step"] == 32
    ok_coax = siso.validate_siso_capture_args(
        "coax", direction="pusch", rate=245_760_000, count=2, peak=6000,
        library=lib, rf_hz=2_450_000_000, tx_channel=0, rx_channel=1, tx_atten_db=25.0, rx_gain_db=20.0, confirm_coax=True
    )
    assert ok_coax["step"] == 4

    # ISM band edges: 10 MHz (pdsch), 61.44 MHz (pusch narrowband), 76 MHz (pusch broadband)
    for direction, nb, bw in [("pdsch", True, 10_000_000), ("pusch", True, 61_440_000), ("pusch", False, 76_000_000)]:
        lo_edge = siso.ISM_LOW_HZ + bw // 2
        hi_edge = siso.ISM_HIGH_HZ - bw // 2
        for ok_hz in (lo_edge, hi_edge):
            res = siso.validate_siso_capture_args(
                "ota-ism", direction=direction, rate=245_760_000, count=2, peak=6000,
                library=lib, rf_hz=ok_hz, tx_channel=2, rx_channel=3, tx_atten_db=10.0, rx_gain_db=26.0,
                confirm_ota_ism=True, narrowband_training=nb, backoff_db=3.0,
            )
            assert res["tx_bandwidth_hz"] == bw
        for bad_hz in (lo_edge - 1, hi_edge + 1):
            with pytest.raises(ValueError, match="ISM band"):
                siso.validate_siso_capture_args(
                    "ota-ism", direction=direction, rate=245_760_000, count=2, peak=6000,
                    library=lib, rf_hz=bad_hz, tx_channel=2, rx_channel=3, tx_atten_db=10.0, rx_gain_db=26.0,
                    confirm_ota_ism=True, narrowband_training=nb,
                )

    with pytest.raises(ValueError, match="backoff_db"):
        siso.validate_siso_capture_args("stub", direction="pdsch", rate=245_760_000, count=2, peak=6000, backoff_db=1.0)
    with pytest.raises(ValueError, match="tx_atten_db"):
        siso.validate_siso_capture_args(
            "coax", direction="pdsch", rate=245_760_000, count=2, peak=6000,
            library=lib, rf_hz=2_450_000_000, tx_channel=0, rx_channel=0, tx_atten_db=24.0, rx_gain_db=20.0, confirm_coax=True
        )


def test_validate_stream_config_sweeps_and_rejections():
    for prefill, pool in siso.STREAM_SWEEP_1 + siso.STREAM_SWEEP_2:
        cfg = siso.validate_stream_config(pool, prefill)
        assert cfg["pool_blocks"] == pool
        assert cfg["prefill_blocks"] == prefill
        assert cfg["total_buffer_bytes"] <= cfg["max_buffer_bytes"]

    for pool, prefill in [(1, 1), (65, 1), (8, 0), (8, 9)]:
        with pytest.raises(ValueError):
            siso.validate_stream_config(pool, prefill)
    with pytest.raises(ValueError, match="exceeds limit"):
        siso.validate_stream_config(64, 16, block_size_bytes=2 * 1024 * 1024, max_buffer_bytes=64 * 1024 * 1024)


def test_wilson_95_ci_and_aggregate_rows():
    assert siso.wilson_95_ci(0, 0) is None
    for f, n in [(0, 1), (1, 1), (0, 1000), (1, 1000), (50, 100), (20, 4000)]:
        assert siso.wilson_95_ci(f, n) == pytest.approx(link_metrics._wilson95(f, n), rel=0, abs=1e-15)

    rows = [
        dict(
            id=0, burst=0, trial_in_burst=0, seed=1, payload_sha256="a",
            sync=True, complete_output=True, crc_ok=True, tb_exact=True,
            undetected_error=False, ok=True, sw_ok=True,
            pre_errors=0, pre_bits=100, error_bits=0, compared_bits=336,
            evm_error=1.0, evm_ref=100.0, evm_percent=10.0,
            cfo_hz=-1.0, corr=0.9, cycle_correlation=0.99, rx_only_ms=50.0,
        ),
        dict(
            id=1, burst=0, trial_in_burst=1, seed=2, payload_sha256="b",
            sync=True, reacquired=False, cfo_fallback=False, complete_output=True,
            crc_ok=True, tb_exact=True, undetected_error=False, ok=True, sw_ok=True,
            pre_errors=2, pre_bits=100, error_bits=0, compared_bits=336,
            evm_error=1.0, evm_ref=400.0, evm_percent=5.0,
            cfo_hz=1.0, corr=0.95, cycle_correlation=0.98, rx_only_ms=10.0,
        ),
    ]
    stats = siso.aggregate_rows(rows)
    assert stats["evm_percent"] == pytest.approx(100.0 * math.sqrt(2.0 / 500.0))
    assert stats["rx_only_ms"]["all"]["count"] == 2
    assert stats["rx_only_ms"]["warm"]["count"] == 1
    assert stats["rx_only_ms"]["warm"]["p50"] == pytest.approx(10.0)


def test_apply_raw_cleanup_policies(tmp_path):
    def _mk(name: str) -> Path:
        d = tmp_path / name
        d.mkdir()
        (d / "tx.ci16").write_bytes(b"tx")
        (d / "rx.bin").write_bytes(b"rx")
        return d

    d_all = _mk("all")
    kept, deleted = siso.apply_raw_cleanup(
        d_all, keep_raw="all", burst_index=1, total_bursts=3, driver_ok=True, all_trials_clean=True
    )
    assert kept is True and deleted == [] and (d_all / "rx.bin").is_file()

    d_mid = _mk("mid")
    kept, deleted = siso.apply_raw_cleanup(
        d_mid, keep_raw="edges_and_errors", burst_index=1, total_bursts=3, driver_ok=True, all_trials_clean=True
    )
    assert kept is False and set(deleted) == {"tx.ci16", "rx.bin"} and not (d_mid / "rx.bin").exists()

    for label, kw in [
        ("edge0", dict(burst_index=0, total_bursts=3, driver_ok=True, all_trials_clean=True)),
        ("err", dict(burst_index=1, total_bursts=3, driver_ok=True, all_trials_clean=False)),
        ("audit", dict(burst_index=1, total_bursts=3, driver_ok=True, all_trials_clean=True, keep_for_audit=True)),
    ]:
        d = _mk(label)
        kept, _ = siso.apply_raw_cleanup(d, keep_raw="edges_and_errors", **kw)
        assert kept is True and (d / "tx.ci16").is_file() and (d / "rx.bin").is_file()

    d_none_ok = _mk("none_ok")
    kept, _ = siso.apply_raw_cleanup(
        d_none_ok, keep_raw="none", burst_index=0, total_bursts=1, driver_ok=True, all_trials_clean=True
    )
    assert kept is False and not (d_none_ok / "rx.bin").exists()

    d_none_fail = _mk("none_fail")
    kept, _ = siso.apply_raw_cleanup(
        d_none_fail, keep_raw="none", burst_index=0, total_bursts=1, driver_ok=False, all_trials_clean=False
    )
    assert kept is True and (d_none_fail / "rx.bin").is_file()


def test_summarize_batch_pooling_and_crosschecks(tmp_path, monkeypatch):
    def fake_capture(folder, plan, args, **_kwargs):
        return _write_mock_siso_capture(Path(folder), plan, args)

    monkeypatch.setattr(siso, "capture_siso", fake_capture)
    seeds = {
        ("ch0", "pdsch"): 11_000,
        ("ch0", "pusch"): 12_000,
        ("ch1", "pdsch"): 13_000,
        ("ch1", "pusch"): 14_000,
    }
    for (ch, direction), seed in seeds.items():
        siso.run_batch(
            _make_batch_args(tmp_path / ch / direction, direction=direction, burst_size=2, bursts=1, seed=seed),
            require_gpu=False,
            dsp_backend="numpy",
        )
    summary = siso.summarize_batch(tmp_path, require_cupy_backend=False)
    assert summary["overall"]["sent"] == 8
    assert summary["pooled_by_direction"]["pdsch"]["sent"] == 4
    assert summary["pooled_by_direction"]["pusch"]["sent"] == 4
    assert summary["payloads_all_unique"] is True
    assert summary["seeds_all_unique"] is True
    assert summary["overall"]["wilson_95_ci"] == pytest.approx(link_metrics._wilson95(0, 8))

    bad_path = tmp_path / "ch0" / "pdsch" / "report.json"
    orig = bad_path.read_text(encoding="utf-8")
    try:
        (tmp_path / "summary.json").unlink()
        (tmp_path / "README.md").unlink()
        data = json.loads(orig)
        data["source_commit"] = "0" * 40
        bad_path.write_text(json.dumps(data), encoding="utf-8")
        with pytest.raises(ValueError, match="source_commit mismatch"):
            siso.summarize_batch(tmp_path, require_cupy_backend=False)

        data = json.loads(orig)
        data["dropped_blocks"] = 1
        bad_path.write_text(json.dumps(data), encoding="utf-8")
        with pytest.raises(ValueError, match="non-zero driver anomaly"):
            siso.summarize_batch(tmp_path, require_cupy_backend=False)

        if summary["backend"] == "numpy":
            bad_path.write_text(orig, encoding="utf-8")
            with pytest.raises(ValueError, match="backend must be 'cupy'"):
                siso.summarize_batch(tmp_path, require_cupy_backend=True)
    finally:
        bad_path.write_text(orig, encoding="utf-8")


def test_summarize_paired_backends_same_iq_check(tmp_path):
    for direction in ("pdsch", "pusch"):
        d = tmp_path / direction
        d.mkdir()
        plan = {"count": 2, "refs": [{"payload": "p0"}, {"payload": "p1"}]}
        siso.write_json(d / "plan.json", plan)
        for backend in ("numpy", "cupy"):
            sub = d / backend
            sub.mkdir()
            rep = {
                "mode": "stub",
                "backend": backend,
                "direction": direction,
                "sent": 2,
                "failed": 0,
                "synchronized": 2,
                "crc_pass": 2,
                "tb_exact": 2,
                "error_bits": 0,
                "compared_bits": 672,
                "pre_ber": 0.0,
                "ber": 0.0,
                "bler": 0.0,
                "evm_percent": 0.1,
                "rx_sha256": "a" * 64,
                "software": {"failed": 0},
            }
            siso.write_json(sub / "report.json", rep)
            rows = [{"id": 0, "payload": "p0", "iq": "h0"}, {"id": 1, "payload": "p1", "iq": "h1"}]
            (sub / "rows.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    out = siso.summarize_paired_backends(tmp_path)
    assert out["verified_identical_iq"] is True
    assert Path(out["readme_path"]).is_file()

    # Corrupt CuPy IQ hash and confirm rejection.
    (tmp_path / "README.md").unlink()
    bad_rows = tmp_path / "pdsch" / "cupy" / "rows.jsonl"
    bad_rows.write_text(
        json.dumps({"id": 0, "payload": "p0", "iq": "DIFF"})
        + "\n"
        + json.dumps({"id": 1, "payload": "p1", "iq": "h1"})
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="identical raw and synchronized IQ"):
        siso.summarize_paired_backends(tmp_path)


# ---------------------------------------------------------------------------
# Mocked-driver end-to-end SISO report (runs on BOTH NumPy and CuPy)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("direction", ["pdsch", "pusch"])
def test_mocked_driver_e2e_report_with_audits(tmp_path, direction):
    cap_dir = tmp_path / f"cap_{direction}"
    rep_dir = tmp_path / f"rep_{direction}"
    link, plan, _ = _prepare_and_mock_capture(
        cap_dir, direction=direction, count=2, seed=5501 if direction == "pdsch" else 5601
    )
    rep = siso.run_siso_report(
        cap_dir,
        plan,
        link,
        rep_dir,
        include_scalar_fit=True,
        include_inband_audit=True,
    )
    assert rep["sent"] == 2
    assert rep["synchronized"] == 2
    assert rep["crc_pass"] == 2
    assert rep["tb_exact"] == 2
    assert rep["failed"] == 0
    assert rep["evm_percent"] is not None and rep["evm_percent"] < 1.0
    assert (rep_dir / "report.json").is_file()
    assert (rep_dir / "README.md").is_file()
    rows = [json.loads(line) for line in (rep_dir / "rows.jsonl").read_text(encoding="utf-8").splitlines()]
    assert all("signal" in r and "residual" in r and "band_signal" in r and "band_residual" in r for r in rows)


@pytest.mark.cpu
def test_require_cupy_rejects_numpy_backend(monkeypatch):
    monkeypatch.setenv("SRSRAN_CUPY_BACKEND", "numpy")
    with pytest.raises(RuntimeError, match="SRSRAN_CUPY_BACKEND=cupy"):
        siso.require_cupy()


def test_read_siso_iq_rejects_sequence_jump_before_baseband(tmp_path, monkeypatch):
    rate = 256_000
    n_blocks = 2
    n_samples = rate // 2000  # 128
    ch = 0
    slot_size = continuity.HEADER_BYTES + 4 * n_samples
    rx_buf = bytearray(n_blocks * slot_size)
    for idx, seq in enumerate((10, 12)):
        continuity.HEADER_STRUCT.pack_into(
            rx_buf,
            idx * slot_size,
            continuity.HEADER_MAGIC,
            continuity.HEADER_TYPE,
            ch,
            n_samples,
            seq,
            idx * n_samples,
        )
    (tmp_path / "rx.bin").write_bytes(rx_buf)
    (tmp_path / "tx.ci16").write_bytes(b"\x00" * 16)
    plan = {"rate": rate, "fs": rate, "tx": siso.file_sha256(tmp_path / "tx.ci16")}
    siso.write_json(tmp_path / "plan.json", plan)
    cap = {
        "mode": "stub",
        "plan": siso.file_sha256(tmp_path / "plan.json"),
        "settings": {"rx_channel": ch},
    }
    dev = {
        "passed": True,
        "tx_mode": "stub",
        "samples_per_block": n_samples,
        "rx_blocks": n_blocks,
        "num_blocks": n_blocks,
        "dropped_blocks": 0,
        "tx_timeout_count": 0,
    }
    siso.write_json(tmp_path / "capture.json", cap)
    siso.write_json(tmp_path / "device.json", dev)
    siso.write_json(
        tmp_path / "status.json",
        {
            "code": 0,
            "files": {
                "capture.json": siso.file_sha256(tmp_path / "capture.json"),
                "device.json": siso.file_sha256(tmp_path / "device.json"),
                "rx.bin": siso.file_sha256(tmp_path / "rx.bin"),
            },
        },
    )

    def _fail_resample(*_args, **_kwargs):
        raise AssertionError("resample_poly must not run when sequence continuity fails")

    monkeypatch.setattr(dsp, "resample_poly", _fail_resample)
    with pytest.raises(ValueError, match="sequence continuity"):
        siso.read_siso_iq(tmp_path, plan)


def test_acquire_burst_anchor_diagnostics_and_complete_cycles():
    fs = 7_680_000
    n = fs // 1000  # 7680
    count = 25
    period = 2 * n * count  # 50 ms
    total_samples = 104 * n  # 104 ms
    origin = n // 2  # 0.5 ms (3840)
    amplitude = 4.0
    x = np.zeros(total_samples, dtype=np.complex64)

    # Cycle 0: only preamble IDs 6..24 present (0..5 missing).
    for i in range(6, count):
        pre = framing.marker(i, fs, narrowband=False) * amplitude
        pos = origin + 2 * n * i
        x[pos : pos + len(pre)] = pre
    # Cycle 1: complete (IDs 0..24 present).
    for i in range(count):
        pre = framing.marker(i, fs, narrowband=False) * amplitude
        pos = origin + period + 2 * n * i
        x[pos : pos + len(pre)] = pre

    plan = {"fs": fs, "count": count, "narrowband_training": False, "training_amplitude": amplitude}
    acqs = framing.acquire_burst(x, plan)
    assert len(acqs) == count
    assert all(a["first_hit_id"] == 6 for a in acqs)
    assert all(a["raw_anchor"] == origin for a in acqs)
    assert all(a["mod_anchor"] == origin for a in acqs)
    assert all(acqs[i]["synced"] is False for i in range(6))
    assert all(acqs[i]["synced"] is True for i in range(6, count))

    diag = framing.diagnose_complete_cycles(x, plan)
    assert diag["first_hit_id"] == 6
    assert diag["raw_anchor"] == origin
    assert diag["mod_anchor"] == origin
    assert diag["period_samples"] == period
    assert len(diag["cycles"]) == 2
    assert diag["cycles"][0]["cycle_index"] == 0
    assert diag["cycles"][0]["cycle_origin"] == origin
    assert diag["cycles"][0]["locked_count"] == 19
    assert diag["cycles"][0]["total_count"] == 25
    assert diag["cycles"][0]["locked_ids"] == list(range(6, 25))
    assert diag["cycles"][1]["cycle_index"] == 1
    assert diag["cycles"][1]["cycle_origin"] == origin + period
    assert diag["cycles"][1]["locked_count"] == 25
    assert diag["cycles"][1]["total_count"] == 25
    assert diag["cycles"][1]["locked_ids"] == list(range(25))
