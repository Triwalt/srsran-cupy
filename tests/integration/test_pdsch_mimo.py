"""9 号阶段 C。复用 DL1 的几何配置，载荷、双层权重和信道均为自建。"""
import hashlib
from pathlib import Path

import numpy as np
import pytest

from srsran_cupy import channel_estimation as ce
from srsran_cupy.channel_processors import dl
from srsran_cupy.common.backend import xp, to_host
from srsran_cupy.lower_phy import OfdmModulator, OfdmDemodulator, apply_channel
from test_precoding_equalization import references, check_equalizer

pytestmark = pytest.mark.integration
W = np.array([[1, 1j], [1, -1j]], np.complex128) / 2  # [端口,层]
H = np.array([[1, .25j], [.5, 1]], np.complex128)


@pytest.fixture
def base(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "channel_processors"))
    from fixtures9 import fixture
    cfg = fixture("pdsch", 1)[0]
    cfg.pop("precoding_convention", None)
    cfg.update(nof_layers=2, nof_ports=2, precoding_weights=xp.asarray(W, dtype=xp.complex64))
    return cfg


def transmit(cfg, seed):
    payload = np.random.default_rng(seed).integers(256, size=42, dtype=np.uint8)
    tx = dl._pdsch_tx_2x2(xp.asarray(payload), cfg)
    mod = OfdmModulator(0, 26, 512)
    demod = OfdmDemodulator(0, 26, 512, scale=1/512)
    wave = mod.modulate_batch(tx.grid[None], cfg["slot_index"])
    # 单径、零延迟，时域按端口混合，避免在 Orin 上申请 cuBLAS 句柄。
    taps = xp.asarray(H[None], dtype=xp.complex64)
    mixed = apply_channel(wave, taps, delays=[0], sample_rate_hz=512 * 15_000)
    grid = demod.demodulate_batch(mixed, 1, cfg["slot_index"])[0]
    expected = H @ to_host(tx.grid).reshape(2, -1)
    np.testing.assert_allclose(to_host(grid).reshape(2, -1), expected, rtol=1e-5, atol=1e-5)
    return payload, tx, grid


def receive(grid, cfg, known):
    from srsran_cupy.channel_processors._mimo_rx import receive as decode
    radio = dict(cfg)
    radio.pop("precoding_weights")
    effective = xp.asarray(H @ W, dtype=xp.complex64) if known else None
    return decode(grid, radio, effective=effective, noise_floor=.125)


@pytest.mark.parametrize("known", [True, False], ids=["known", "dmrs"])
def test_two_layer_pdsch(base, known, monkeypatch):
    from oracle import crc_bits
    if known:
        def forbidden(*args, **kwargs):
            raise AssertionError("known channel must bypass DMRS estimation")
        monkeypatch.setattr(ce, "estimate_channel", forbidden)
    retained = []
    for seed in (2401, 2402):
        tb, tx, grid = transmit(base, seed)
        rx = receive(grid, base, known)
        t, r = tx.stages, rx.stages
        assert all(isinstance(a, xp.ndarray) for stages in (t, r) for a in stages.values())
        assert rx.tb_crc_ok
        np.testing.assert_array_equal(to_host(rx.tb_bytes), tb)
        np.testing.assert_array_equal(to_host(r["tb_with_crc"]), np.r_[np.unpackbits(tb), crc_bits(tb)])
        # 独立恢复层序，并检查数据和导频都使用同一矩阵。
        sent = to_host(t["qam"]).reshape(255, 2)
        assert not np.array_equal(sent[:, 0], sent[:, 1])
        l, k = to_host(t["data_l"]), to_host(t["data_k"])
        np.testing.assert_array_equal(to_host(r["data_l"]), l)
        np.testing.assert_array_equal(to_host(r["data_k"]), k)
        assert np.all(np.diff(l * 312 + k) > 0)
        raw = to_host(tx.grid)
        np.testing.assert_allclose(raw[:, l, k], W @ sent.T, atol=1e-7, rtol=0)
        pilots = to_host(t["dmrs_layer_symbols"])
        assert pilots.shape == (2, 12) and np.linalg.matrix_rank(pilots) == 2
        np.testing.assert_allclose(raw[:, 2, 288:312:2], W @ pilots, atol=1e-7, rtol=0)
        assert np.count_nonzero(raw[:, ~to_host(t["data_mask"] | t["dmrs_mask"].any(axis=0))]) == 0
        # 参考求解只在接收结束后进行。量化影响与估计误差分列。
        est = to_host(r["channel_estimate"])[:, :, l, k].transpose(2, 0, 1).astype(np.complex128)
        y = to_host(grid)[:, l, k].T.astype(np.complex128)
        truth = H @ W
        err = np.abs(est - truth)
        assert err.max() <= 4 * np.finfo(np.float32).eps
        ref = references(truth, est, y)
        np.testing.assert_allclose(ref.ideal.symbols, sent, rtol=0, atol=1e-6)
        values = to_host(r["equalized_symbols"]).reshape(255, 2)
        noise = to_host(r["equalized_variance"]).reshape(255, 2)
        check_equalizer(values, noise, ref.rounded)
        assert np.all(noise[:, 0] != noise[:, 1])
        np.testing.assert_array_equal(to_host(r["data_llr"]) <= 0, to_host(t["rate_matched_bits"]))
        diff = np.abs(values - sent)
        print(dict(known=known, seed=seed, tb_sha256=hashlib.sha256(tb.tobytes()).hexdigest(),
                   h_max=float(err.max()), propagation=float(np.abs(ref.propagation).max()),
                   solve=float(np.abs(values - ref.rounded.symbols).max()),
                   noise_rel=float(np.abs(noise / ref.rounded.variance - 1).max()),
                   quantization=float(np.abs(ref.quantization).max()), symbol_max=float(diff.max()),
                   worst_re_layer=np.unravel_index(diff.argmax(), diff.shape)))
        for array, previous in retained:
            assert to_host(array).tobytes() == previous
        retained = [(v, to_host(v).tobytes()) for s in (t, r) for v in s.values()]


def test_estimator_output_drives_decoder(base, monkeypatch):
    _, _, grid = transmit(base, 2401)
    real = ce.estimate_channel

    def swap(*args, **kwargs):
        result = real(*args, **kwargs)
        h = result.channel_estimates
        h[...] = h[:, ::-1].copy()
        return result

    monkeypatch.setattr(ce, "estimate_channel", swap)
    assert not receive(grid, base, False).tb_crc_ok


@pytest.mark.parametrize("offset", [0, 2**-10])
def test_singular_zf_erases_codeword(base, offset):
    from srsran_cupy.channel_processors._mimo_rx import receive as decode
    _, _, grid = transmit(base, 2401)
    # 第二例进入均衡器时仍满秩，舍入到 cbf16 后两行相同。
    effective = xp.asarray([[1, 1], [1, 1 + offset]], dtype=xp.complex64)
    rx = decode(grid, base, effective=effective)
    assert not rx.tb_crc_ok
    xp.testing.assert_array_equal(rx.stages["data_llr"], 0)
    assert bool(xp.all(xp.isposinf(rx.stages["equalized_variance"])))


def test_weights_and_public_boundary(base):
    tb = xp.zeros(42, dtype=xp.uint8)
    with pytest.raises(NotImplementedError):
        dl.pdsch_tx(tb, base)
    base["precoding_weights"] = xp.ones((2, 2), dtype=xp.complex64)
    with pytest.raises(ValueError, match="nonsingular"):
        dl._pdsch_tx_2x2(tb, base)


@pytest.mark.parametrize("known", [True, False])
def test_wrong_rnti(base, known):
    _, _, grid = transmit(base, 2402)
    assert not receive(grid, dict(base, rnti=base["rnti"] ^ 1), known).tb_crc_ok
