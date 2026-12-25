"""Unit tests for RFC-0008 continuity, alignment, BLOCK_LOG, and BHSDR safety guards."""

from __future__ import annotations

import json
import os
from pathlib import Path
import signal
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.rf import bhsdr_ctypes, continuity  # noqa: E402


def _make_dual_wave(n_samples: int = 2048, seed: int = 123) -> np.ndarray:
    rng = np.random.default_rng(seed)
    re = rng.integers(-4000, 4001, size=(2, n_samples), dtype=np.int16)
    im = rng.integers(-4000, 4001, size=(2, n_samples), dtype=np.int16)
    return (re.astype(np.complex64) + 1j * im.astype(np.complex64))


# ---------------------------------------------------------------------------
# RFC-0008 §4 #1: Block continuity
# ---------------------------------------------------------------------------


def test_continuity_rfc0008_gap_with_zero_driver_drops():
    res = continuity.check_block_continuity([0, 128, 384], [128, 128, 128], driver_reported_drops=0)
    assert res["boundary_deltas"] == [0, 128]
    assert res["status"] == "gap"
    assert res["continuity_known"] is True
    assert res["passed"] is False
    assert len(res["gaps"]) == 1
    assert res["gaps"][0]["delta_samples"] == 128
    assert res["overlaps"] == []


def test_continuity_rfc0008_missing_timestamps():
    for starts, has_ts in [([0, 128, 256], False), (None, True), ([0, None, 256], True)]:
        res = continuity.check_block_continuity(
            starts,
            [128, 128, 128],
            driver_reported_drops=0,
            has_device_timestamps=has_ts,
        )
        assert res["status"] == "unknown"
        assert res["continuity_known"] is False
        assert res["passed"] is False
        assert res["has_device_timestamps"] is False


def test_continuity_overlap_and_mixed_anomaly():
    ov = continuity.check_block_continuity([0, 100, 228], [128, 128, 128])
    assert ov["boundary_deltas"] == [-28, 0]
    assert ov["status"] == "overlap"
    assert ov["passed"] is False
    assert len(ov["overlaps"]) == 1

    mixed = continuity.check_block_continuity([0, 100, 300], [128, 128, 128])
    assert mixed["boundary_deltas"] == [-28, 72]
    assert mixed["status"] == "anomaly"
    assert mixed["passed"] is False

    drops_only = continuity.check_block_continuity([0, 128, 256], [128, 128, 128], driver_reported_drops=1)
    assert drops_only["status"] == "anomaly"
    assert drops_only["passed"] is False


def test_continuity_64bit_wraparound():
    mod = 1 << 64
    s0 = mod - 200
    s1 = (s0 + 128) % mod
    s2 = (s1 + 128) % mod
    res = continuity.check_block_continuity([s0, s1, s2], [128, 128, 128], wrap_modulus=mod)
    assert res["status"] == "pass"
    assert res["passed"] is True
    assert res["wrap_events"] == 1
    assert res["boundary_deltas"] == [0, 0]
    assert res["unwrapped_starts"] == [s0, s0 + 128, s0 + 256]


def test_verify_siso_rx_blocks_valid_and_errors():
    n_blocks, n_samples, ch = 3, 64, 1
    slot_size = continuity.HEADER_BYTES + 4 * n_samples
    buf = bytearray(n_blocks * slot_size)
    rng = np.random.default_rng(11)
    expected_i16 = rng.integers(-1000, 1001, size=(n_blocks, n_samples, 2), dtype="<i2")
    for idx in range(n_blocks):
        off = idx * slot_size
        continuity.HEADER_STRUCT.pack_into(
            buf, off, continuity.HEADER_MAGIC, continuity.HEADER_TYPE, ch, n_samples, idx, 500 + idx * n_samples
        )
        buf[off + continuity.HEADER_BYTES : off + slot_size] = expected_i16[idx].tobytes()

    iq, audit = continuity.verify_siso_rx_blocks(
        buf, expected_blocks=n_blocks, expected_samples=n_samples, expected_channel=ch, sample_rate_hz=128_000
    )
    assert iq.dtype == np.complex64
    assert iq.shape == (n_blocks * n_samples,)
    assert audit["clips"] == 0
    assert audit["continuity"]["passed"] is True
    flat = expected_i16.reshape(-1, 2)
    np.testing.assert_array_equal(iq, flat[:, 0].astype(np.complex64) + 1j * flat[:, 1].astype(np.complex64))

    bad_magic = bytearray(buf)
    bad_magic[0] ^= 0xFF
    with pytest.raises(ValueError, match="magic"):
        continuity.verify_siso_rx_blocks(
            bad_magic, expected_blocks=n_blocks, expected_samples=n_samples, expected_channel=ch
        )

    bad_ts = bytearray(buf)
    continuity.HEADER_STRUCT.pack_into(
        bad_ts, slot_size, continuity.HEADER_MAGIC, continuity.HEADER_TYPE, ch, n_samples, 1, 500 + n_samples + 10
    )
    with pytest.raises(ValueError, match="continuity"):
        continuity.verify_siso_rx_blocks(
            bad_ts, expected_blocks=n_blocks, expected_samples=n_samples, expected_channel=ch
        )


def test_verify_siso_rx_blocks_sequence_jump_and_64bit_wraparound():
    n_samples, ch = 128, 0
    slot_size = continuity.HEADER_BYTES + 4 * n_samples

    def _build(seqs: list[int], starts: list[int]) -> bytes:
        buf = bytearray(len(seqs) * slot_size)
        for idx, (seq, ts) in enumerate(zip(seqs, starts)):
            continuity.HEADER_STRUCT.pack_into(
                buf, idx * slot_size, continuity.HEADER_MAGIC, continuity.HEADER_TYPE, ch, n_samples, seq, ts
            )
        return bytes(buf)

    # 2 blocks x 128 samples, timestamps 0/128, seqs 10/12: timestamp passes, sequence fails.
    jump_buf = _build([10, 12], [0, 128])
    with pytest.raises(ValueError, match="sequence continuity"):
        continuity.verify_siso_rx_blocks(
            jump_buf, expected_blocks=2, expected_samples=n_samples, expected_channel=ch
        )
    iq_jump, audit_jump = continuity.verify_siso_rx_blocks(
        jump_buf,
        expected_blocks=2,
        expected_samples=n_samples,
        expected_channel=ch,
        allow_discontinuity=True,
    )
    assert iq_jump.shape == (256,)
    assert audit_jump["timestamp_continuity"]["passed"] is True
    assert audit_jump["sequence_continuity"]["passed"] is False
    assert audit_jump["sequence_continuity"]["status"] == "discontinuity"
    assert audit_jump["passed"] is False
    assert audit_jump["continuity"]["passed"] is False
    assert audit_jump["continuity"]["status"] == "sequence_discontinuity"
    assert audit_jump["continuity"]["timestamp_passed"] is True
    assert audit_jump["continuity"]["sequence_passed"] is False
    assert audit_jump["seq_discontinuities"] == [{"boundary": 0, "from_seq": 10, "to_seq": 12, "step": 2}]

    # Unsigned 64-bit wraparound: 0xFFFF_FFFF_FFFF_FFFF -> 0 passes; -> 1 fails as jump.
    max_u64 = (1 << 64) - 1
    wrap_ok = _build([max_u64, 0], [0, 128])
    _, audit_ok = continuity.verify_siso_rx_blocks(
        wrap_ok, expected_blocks=2, expected_samples=n_samples, expected_channel=ch
    )
    assert audit_ok["passed"] is True
    assert audit_ok["timestamp_continuity"]["passed"] is True
    assert audit_ok["sequence_continuity"]["passed"] is True
    assert audit_ok["continuity"]["passed"] is True
    assert audit_ok["seq_discontinuities"] == []

    wrap_skip = _build([max_u64, 1], [0, 128])
    with pytest.raises(ValueError, match="sequence continuity"):
        continuity.verify_siso_rx_blocks(
            wrap_skip, expected_blocks=2, expected_samples=n_samples, expected_channel=ch
        )
    _, audit_skip = continuity.verify_siso_rx_blocks(
        wrap_skip,
        expected_blocks=2,
        expected_samples=n_samples,
        expected_channel=ch,
        allow_discontinuity=True,
    )
    assert audit_skip["sequence_continuity"]["passed"] is False
    assert audit_skip["seq_discontinuities"] == [{"boundary": 0, "from_seq": max_u64, "to_seq": 1, "step": 2}]


def test_analyze_and_split_64bit_seq_wraparound(tmp_path):
    wave = _make_dual_wave(1024, seed=789)
    max_u64 = (1 << 64) - 1
    n_samples = 256
    slot_size = continuity.HEADER_BYTES + 4 * n_samples
    warm, count = 2, 3

    def _patch_seqs(slab_in: np.ndarray, start_seq: int, biz_step: int) -> np.ndarray:
        out = slab_in.copy()
        seq = start_seq
        for idx in range(warm + count):
            if idx == warm + 1:
                seq = (seq + biz_step) % (1 << 64)
            elif idx > 0:
                seq = (seq + 1) % (1 << 64)
            for slot in range(2):
                hdr = continuity.unpack_header(out[idx], slot * slot_size)
                continuity.HEADER_STRUCT.pack_into(
                    out[idx],
                    slot * slot_size,
                    hdr["magic"],
                    hdr["type"],
                    hdr["channel"],
                    hdr["samples"],
                    seq,
                    hdr["ts"],
                )
        return out

    slab_base, expected, host_times = bhsdr_ctypes.build_simulated_slab(
        wave, warm=warm, count=count, channels=(0, 1), block_samples=n_samples, dt=0
    )
    # Business boundary warm (block 2) -> warm+1 (block 3): max_u64 -> 0 passes.
    slab_wrap_ok = _patch_seqs(slab_base, (max_u64 - warm) % (1 << 64), 1)
    aligned, report = continuity.analyze_and_split(
        slab_wrap_ok,
        out_dir=tmp_path / "wrap_ok",
        warm=warm,
        count=count,
        expected_channels=(0, 1),
        block_samples=n_samples,
        host_times=host_times,
    )
    np.testing.assert_array_equal(aligned, expected)
    assert report["aligned_valid"] is True
    assert report["business_all_continuous"] is True

    # Business boundary max_u64 -> 1 (skipping 0) is rejected as a seq jump.
    slab_wrap_skip = _patch_seqs(slab_base, (max_u64 - warm) % (1 << 64), 2)
    with pytest.raises(continuity.CaptureAlignmentError) as exc_info:
        continuity.analyze_and_split(
            slab_wrap_skip,
            out_dir=tmp_path / "wrap_skip",
            warm=warm,
            count=count,
            expected_channels=(0, 1),
            block_samples=n_samples,
            host_times=host_times,
        )
    assert any("seq jump" in msg and "seq_step=2" in msg for msg in exc_info.value.rejection_reasons)


# ---------------------------------------------------------------------------
# RFC-0008 §4 #4: Dual-port analyze_and_split rejections & startup separation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "inject_kwargs,reason_token",
    [
        (dict(swap_ports=True), "port order"),
        (dict(inject_missing_port=(0, 3)), "bad header"),
        (dict(inject_missing_port=(1, 3)), "port order"),
        (dict(inject_business_gap=(1, 4, 64)), "business gap"),
        (dict(inject_seq_jump=(0, 4, 2)), "seq jump"),
        (dict(inject_bad_magic=(1, 4, 0xDEAD)), "bad header"),
        (dict(inject_bad_samples=(0, 4, 123)), "bad header"),
    ],
)
def test_analyze_and_split_rejects_anomalies_and_saves_diagnostics(tmp_path, inject_kwargs, reason_token):
    wave = _make_dual_wave(1024)
    slab, _expected, host_times = bhsdr_ctypes.build_simulated_slab(
        wave,
        warm=2,
        count=4,
        channels=(0, 1),
        block_samples=256,
        dt=17,
        **inject_kwargs,
    )
    out = tmp_path / "rejected"
    with pytest.raises(continuity.CaptureAlignmentError) as exc_info:
        continuity.analyze_and_split(
            slab,
            out_dir=out,
            warm=2,
            count=4,
            expected_channels=(0, 1),
            block_samples=256,
            host_times=host_times,
            keep_raw=False,
        )
    assert any(reason_token in msg for msg in exc_info.value.rejection_reasons)
    assert exc_info.value.report["aligned_valid"] is False
    for name in ("rx_raw.bin", "rx_head.bin", "blocks.jsonl", "headers_all.json", "device.json"):
        assert (out / name).is_file(), f"missing diagnostic artifact {name}"
    dev = json.loads((out / "device.json").read_text(encoding="utf-8"))
    assert dev["raw_saved"] is True
    assert len(dev["rx_raw_sha256"]) == 64


@pytest.mark.parametrize("channels", [(0, 1), (2, 3)])
@pytest.mark.parametrize("dt", [19, -23])
def test_analyze_and_split_separates_startup_gap_from_business(tmp_path, channels, dt):
    wave = _make_dual_wave(1024, seed=456)
    slab, expected, host_times = bhsdr_ctypes.build_simulated_slab(
        wave,
        warm=3,
        count=4,
        channels=channels,
        block_samples=256,
        dt=dt,
        startup_gap_samples=5000,
    )
    out = tmp_path / "ok"
    aligned, report = continuity.analyze_and_split(
        slab,
        out_dir=out,
        warm=3,
        count=4,
        expected_channels=channels,
        block_samples=256,
        host_times=host_times,
        keep_raw=False,
    )
    np.testing.assert_array_equal(aligned, expected)
    assert report["aligned_valid"] is True
    assert report["delta"] == dt
    assert report["business_all_continuous"] is True
    assert report["business_port_order_ok"] is True
    assert report["business_dt_constant"] is True
    assert report["business_boundaries_with_anomaly"] == []
    assert report["raw_saved"] is False

    s01 = report["startup_gap_0_to_1"]
    assert s01["label"] == "startup_0_to_1"
    assert s01["device_domain"]["ch0_gap_samples"] == 5000
    assert s01["device_domain"]["ch1_gap_samples"] == 5000
    assert "host_call_ms" not in s01["device_domain"]
    assert "ch0_gap_samples" not in s01["host_domain"]
    assert s01["host_domain"]["step_ms"] is not None
    assert any("startup_0_to_1" in msg for msg in report["startup_anomalies"])


# ---------------------------------------------------------------------------
# parse_block_log
# ---------------------------------------------------------------------------


def test_parse_block_log_valid_and_anomalous(tmp_path):
    good_log = tmp_path / "good.jsonl"
    rows = [
        {"phase": "prime", "index": 0, "samples": 128, "ts": 0, "received": 0, "clipped": 0, "wait": 100, "ready": 200, "submit": 210, "sent": 310, "save": 320, "written": 420},
        {"phase": "prefill", "index": 1, "samples": 128, "ts": 1000, "received": 1, "clipped": 0, "wait": 500, "ready": 700, "submit": 710, "sent": 910, "save": 920, "written": 1120},
        {"phase": "warmup", "index": 2, "samples": 128, "ts": 1128, "received": 1, "clipped": 0, "wait": 1200, "ready": 1500, "submit": 1510, "sent": 1810, "save": 1820, "written": 2120},
        {"phase": "data", "index": 3, "samples": 128, "ts": 1256, "received": 1, "clipped": 2, "wait": 2200, "ready": 2600, "submit": 2610, "sent": 3010, "save": 3020, "written": 3420},
        {"phase": "data", "index": 4, "samples": 128, "ts": 1384, "received": 1, "clipped": 0, "wait": 3500, "ready": 4000, "submit": 4010, "sent": 4510, "save": 4520, "written": 5020},
    ]
    good_log.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    summary = continuity.parse_block_log(good_log, block_samples=128)
    assert summary["total_records"] == 5
    assert summary["phase_transitions_monotonic"] is True
    assert summary["index_monotonic"] is True
    assert summary["clipped_components"] == 2
    assert summary["clipped_by_phase"]["data"] == 2
    assert summary["continuity_by_phase"]["prime"]["status"] == "unknown"
    assert summary["continuity_by_phase"]["data"]["passed"] is True
    assert summary["host_latency"]["wait_to_ready"]["count"] == 5
    assert summary["host_latency"]["wait_to_ready"]["min_ns"] == 100.0
    assert summary["host_latency"]["wait_to_ready"]["max_ns"] == 500.0

    bad_log = tmp_path / "bad.jsonl"
    bad_rows = [
        {"phase": "data", "index": 2, "samples": 128, "ts": 100, "received": 1, "clipped": 0},
        {"phase": "warmup", "index": 1, "samples": 128, "ts": 400, "received": 1, "clipped": 0},
    ]
    bad_log.write_text("\n".join(json.dumps(r) for r in bad_rows) + "\n", encoding="utf-8")
    bad_sum = continuity.parse_block_log(bad_log, block_samples=128)
    assert bad_sum["phase_transitions_monotonic"] is False
    assert len(bad_sum["phase_violations"]) == 1
    assert bad_sum["index_monotonic"] is False

    unknown_phase = tmp_path / "unknown.jsonl"
    unknown_phase.write_text(json.dumps({"phase": "bogus"}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unknown phase"):
        continuity.parse_block_log(unknown_phase, block_samples=128)


# ---------------------------------------------------------------------------
# bhsdr_ctypes safety guardrails and helpers
# ---------------------------------------------------------------------------


def test_bhsdr_profiles_and_validate_capture_settings():
    assert bhsdr_ctypes.COAX_2X2_PROFILE.chip == 0
    assert bhsdr_ctypes.COAX_2X2_PROFILE.mask == 0x3
    assert bhsdr_ctypes.COAX_2X2_PROFILE.channels == (0, 1)
    assert bhsdr_ctypes.COAX_2X2_PROFILE.ism_guard is False

    assert bhsdr_ctypes.OTA_2X2_PROFILE.chip == 1
    assert bhsdr_ctypes.OTA_2X2_PROFILE.mask == 0xC
    assert bhsdr_ctypes.OTA_2X2_PROFILE.channels == (2, 3)
    assert bhsdr_ctypes.OTA_2X2_PROFILE.ism_guard is True
    assert len(bhsdr_ctypes._BHSDR_SIGNATURES) == 26

    tx_ok = np.full((2, 16, 2), 1000, dtype=np.int16)
    bhsdr_ctypes.validate_capture_settings(
        bhsdr_ctypes.COAX_2X2_PROFILE, lo_hz=2_450_000_000, att_db=25.0, gain_db=26.0, tx_ci16=tx_ok, confirm=True
    )
    bhsdr_ctypes.validate_capture_settings(
        bhsdr_ctypes.OTA_2X2_PROFILE,
        lo_hz=2_440_000_000,
        att_db=10.0,
        gain_db=26.0,
        tx_ci16=tx_ok,
        confirm=True,
        bw_hz=61_440_000,
    )

    with pytest.raises(ValueError, match="confirm=True"):
        bhsdr_ctypes.validate_capture_settings(
            bhsdr_ctypes.COAX_2X2_PROFILE, lo_hz=2_450_000_000, att_db=25.0, gain_db=20.0, tx_ci16=tx_ok, confirm=False
        )
    with pytest.raises(ValueError, match="TX attenuation"):
        bhsdr_ctypes.validate_capture_settings(
            bhsdr_ctypes.COAX_2X2_PROFILE, lo_hz=2_450_000_000, att_db=24.0, gain_db=20.0, tx_ci16=tx_ok, confirm=True
        )
    with pytest.raises(ValueError, match="bw_hz"):
        bhsdr_ctypes.validate_capture_settings(
            bhsdr_ctypes.OTA_2X2_PROFILE, lo_hz=2_440_000_000, att_db=10.0, gain_db=20.0, tx_ci16=tx_ok, confirm=True
        )
    with pytest.raises(ValueError, match="ISM band guard"):
        bhsdr_ctypes.validate_capture_settings(
            bhsdr_ctypes.OTA_2X2_PROFILE,
            lo_hz=2_400_000_000 + 5_000_000 - 1,
            att_db=10.0,
            gain_db=20.0,
            tx_ci16=tx_ok,
            confirm=True,
            bw_hz=10_000_000,
        )
    with pytest.raises(ValueError, match="safety limit"):
        tx_hot = np.full((2, 16, 2), 20_001, dtype=np.int16)
        bhsdr_ctypes.validate_capture_settings(
            bhsdr_ctypes.COAX_2X2_PROFILE, lo_hz=2_450_000_000, att_db=25.0, gain_db=20.0, tx_ci16=tx_hot, confirm=True
        )


def test_bhsdr_load_library_rejects_missing(tmp_path, monkeypatch):
    monkeypatch.delenv("BHSDR_LIB", raising=False)
    monkeypatch.delenv("LIB", raising=False)
    with pytest.raises(ValueError, match="explicit lib_path"):
        bhsdr_ctypes.load_bhsdr_library(None)
    with pytest.raises(ValueError, match="does not exist"):
        bhsdr_ctypes.load_bhsdr_library(tmp_path / "missing.so")


def test_pack_tx_ci16_layout_and_alignment():
    rng = np.random.default_rng(77)
    tx = rng.integers(-5000, 5001, size=(2, 37, 2), dtype=np.int16)
    buf = bhsdr_ctypes.pack_tx_ci16(tx)
    stride = 37 * 4 + 2 * bhsdr_ctypes.HEADER_BYTES
    assert buf.shape == (1, 2 * stride)
    assert buf.dtype == np.uint8
    assert buf.ctypes.data % bhsdr_ctypes.PAGE_ALIGN == 0
    ports = buf.reshape(2, stride)
    assert np.all(ports[:, : bhsdr_ctypes.HEADER_BYTES] == 0)
    assert np.all(ports[:, -bhsdr_ctypes.HEADER_BYTES :] == 0)
    unpacked = ports[:, bhsdr_ctypes.HEADER_BYTES : -bhsdr_ctypes.HEADER_BYTES].copy().view("<i2").reshape(2, 37, 2)
    np.testing.assert_array_equal(unpacked, tx)

    with pytest.raises(ValueError):
        bhsdr_ctypes.pack_tx_ci16(np.zeros((2, 37, 2), dtype=np.float32))


def test_compute_passive_psd_tone_and_clip():
    fs = 1_024_000.0
    lo_hz = 2_450_000_000.0
    fft_size = 1024
    tone_off = 128_000.0
    n = 4 * fft_size
    t = np.arange(n, dtype=np.float64) / fs
    sig0 = np.exp(2j * np.pi * tone_off * t).astype(np.complex64)
    sig1 = 0.5 * np.exp(-2j * np.pi * tone_off * t).astype(np.complex64)
    psd = bhsdr_ctypes.compute_passive_psd(np.stack([sig0, sig1]), lo_hz, fs=fs, fft_size=fft_size)
    assert psd["frames_per_channel"] == 4
    f_peak0 = psd["freq_hz"][int(np.argmax(psd["mean_power"][0]))]
    f_peak1 = psd["freq_hz"][int(np.argmax(psd["mean_power"][1]))]
    assert f_peak0 == pytest.approx(lo_hz + tone_off, abs=1.0)
    assert f_peak1 == pytest.approx(lo_hz - tone_off, abs=1.0)

    psd_1d = bhsdr_ctypes.compute_passive_psd(
        sig0, lo_hz, fs=fs, fft_size=fft_size, clip_hz=(lo_hz, lo_hz + 200_000.0)
    )
    assert psd_1d["mean_power"].ndim == 1
    assert np.all(psd_1d["freq_hz"] >= lo_hz)
    assert np.all(psd_1d["freq_hz"] <= lo_hz + 200_000.0)

    with pytest.raises(ValueError, match="shorter than fft_size"):
        bhsdr_ctypes.compute_passive_psd(sig0[:100], lo_hz, fs=fs, fft_size=fft_size)


def test_passive_scan_validates_clip_hz_before_hw_or_mkdir(tmp_path, monkeypatch):
    def _fail_xdma():
        raise AssertionError("check_xdma_free must not be called for invalid clip_hz")

    monkeypatch.setattr(bhsdr_ctypes, "check_xdma_free", _fail_xdma)
    out_dir = tmp_path / "scan_out"
    for bad_clip in ((2_500_000_000.0, 2_400_000_000.0), (3_000_000_000.0, 3_100_000_000.0)):
        with pytest.raises(ValueError, match="clip_hz"):
            bhsdr_ctypes.passive_scan_2x2(
                profile=bhsdr_ctypes.COAX_2X2_PROFILE,
                lib_path=tmp_path / "fake.so",
                lo_hz=2_450_000_000,
                gain_db=20.0,
                out_dir=out_dir,
                confirm=True,
                clip_hz=bad_clip,
            )
        assert not out_dir.exists()


def _raise_sigterm() -> None:
    if sys.platform == "win32":
        signal.raise_signal(signal.SIGTERM)
    else:
        os.kill(os.getpid(), signal.SIGTERM)


def test_raise_sigterm_uses_raise_signal_on_win32(monkeypatch):
    seen: list[tuple[str, object]] = []
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(signal, "raise_signal", lambda sig: seen.append(("raise_signal", sig)))
    monkeypatch.setattr(
        os,
        "kill",
        lambda *_a: (_ for _ in ()).throw(AssertionError("os.kill must not be called on win32")),
    )
    _raise_sigterm()
    assert seen == [("raise_signal", signal.SIGTERM)]


def test_capture_and_passive_scan_sigterm_during_open_closes_handle(tmp_path, monkeypatch):
    monkeypatch.setattr(bhsdr_ctypes, "check_xdma_free", lambda: None)
    monkeypatch.setattr(bhsdr_ctypes, "_resolve_library_path", lambda _p: tmp_path / "fake.so")
    orig_handler = signal.getsignal(signal.SIGTERM)
    tx_ok = np.zeros((2, 16, 2), dtype=np.int16)

    for mode in ("capture", "passive"):
        calls: list[str] = []

        def _fake_open(_lib_path):
            _raise_sigterm()

            def _call(name, *_args):
                calls.append(name)
                return 0

            def _get(name, _ctype, *_args):
                calls.append(f"get_{name}")
                return 0

            return object(), str(tmp_path / "fake.so"), "0" * 64, _call, _get

        monkeypatch.setattr(bhsdr_ctypes, "_open_bhsdr_session", _fake_open)
        out_dir = tmp_path / f"sigterm_{mode}"
        with pytest.raises(InterruptedError, match="SIGTERM"):
            if mode == "capture":
                bhsdr_ctypes.capture_2x2(
                    tx_ok,
                    profile=bhsdr_ctypes.COAX_2X2_PROFILE,
                    lib_path=tmp_path / "fake.so",
                    lo_hz=2_450_000_000,
                    att_db=25.0,
                    gain_db=20.0,
                    out_dir=out_dir,
                    confirm=True,
                    warm=1,
                    count=1,
                )
            else:
                bhsdr_ctypes.passive_scan_2x2(
                    profile=bhsdr_ctypes.COAX_2X2_PROFILE,
                    lib_path=tmp_path / "fake.so",
                    lo_hz=2_450_000_000,
                    gain_db=20.0,
                    out_dir=out_dir,
                    confirm=True,
                    warm=1,
                    count=1,
                )
        assert calls == ["module_close"]
        assert signal.getsignal(signal.SIGTERM) is orig_handler
