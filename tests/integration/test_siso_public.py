"""9 号两条同向链的公共调用、数据依赖和错误传播。"""
from pathlib import Path

import pytest

from srsran_cupy import channel_estimation, modulation, precoding, sequences
from srsran_cupy.channel_coding import ldpc
from srsran_cupy.channel_processors import _coding, dl, modem
from srsran_cupy.channel_processors._coding import _public_ldpc
from srsran_cupy.common.backend import xp

pytestmark = pytest.mark.integration


@pytest.fixture
def link(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "channel_processors"))
    import audit_siso
    return audit_siso


@pytest.mark.parametrize("direction", ["pdsch", "pusch"])
def test_siso_no_private_coding(link, direction):
    result = link.audit(direction)
    assert result["passed"] and result["tb_crc_ok"]


@pytest.mark.parametrize("direction", ["pdsch", "pusch"])
def test_corrupt_public_decoder_bit(link, direction, monkeypatch):
    decode = ldpc.decode

    def flip(*args, **kwargs):
        result = decode(*args, **kwargs)
        result.bits[0] ^= xp.uint8(1)
        return result

    monkeypatch.setattr(ldpc, "decode", flip)
    with pytest.raises(ValueError, match="TB/CRC"):
        link.loopback(direction, seed=2401)


@pytest.mark.parametrize("wrong_rnti", [False, True])
def test_public_syndrome_availability(link, wrong_rnti):
    from verify import fixture, sch

    cfg, grid, _ = fixture("pusch", 0)
    if wrong_rnti:
        cfg["rnti"] ^= 1
    result = sch.pusch_rx(xp.asarray(grid), cfg)
    block, = result.diagnostics["coding"]["codeblocks"]
    assert block["decoder_path"] == "channel_coding.ldpc.decode"
    assert result.tb_crc_ok == (not wrong_rnti)
    assert block["parity_ok"] == (not wrong_rnti)
    assert block["syndrome_weight_available"] == (not wrong_rnti)
    if wrong_rnti:
        assert block["syndrome_weight"] is None
    else:
        assert block["syndrome_weight"] == 0


@pytest.mark.parametrize("owner,name", [
    (ldpc, "encode"), (ldpc, "rate_dematch"), (ldpc, "decode"),
    (modulation.Scrambler, "scramble_bits"), (modulation.Descrambler, "descramble_soft"),
    (modulation.ModulationMapper, "modulate"), (modulation.DemodulationMapper, "demodulate_soft"),
    (precoding, "apply_precoding"), (sequences, "dmrs_generate"),
    (channel_estimation, "estimate_channel"), (channel_estimation, "equalize"),
    (_coding, "_public_crc_check"),
])
@pytest.mark.parametrize("direction", ["pdsch", "pusch"])
def test_public_errors_propagate(link, monkeypatch, owner, name, direction):
    error = RuntimeError(name)

    def fail(*args, **kwargs):
        raise error

    monkeypatch.setattr(owner, name, fail)
    with pytest.raises(RuntimeError) as caught:
        link.loopback(direction)
    assert caught.value is error


@pytest.mark.parametrize("direction", ["pdsch", "pusch"])
def test_erasing_public_equalizer_output_breaks_link(link, monkeypatch, direction):
    real = channel_estimation.equalize

    def erase(*args, **kwargs):
        symbols, noise = real(*args, **kwargs)
        return xp.zeros_like(symbols), noise

    monkeypatch.setattr(channel_estimation, "equalize", erase)
    with pytest.raises(ValueError, match="TB/CRC"):
        link.loopback(direction)


def test_weight_adapter_is_plain_transpose():
    # 非方阵只用于单测适配边界，处理器本身仍只接受缩放单位阵。
    weights = xp.asarray([[1, 2j], [3+1j, -4], [5j, 6]], dtype=xp.complex64)
    layers = xp.asarray([[1, 0], [0, 1]], dtype=xp.complex64)
    actual = precoding.apply_precoding(layers, dl._public_weights(weights), quantize_cbf16=False)
    xp.testing.assert_array_equal(actual, weights)


@pytest.mark.parametrize("observations,ordered", [
    ((80, -40, 0), False),
    ((80, -41, 0), True),
    ((100, 100, -100), True),
])
def test_recovery_checks_absolute_sum_before_combining(observations, ordered):
    # BG2、Z=2，无 filler。QPSK 交织后，恢复序号 0、100、200 分别来自下标 0、200、197。
    meta = dict(Zc=2, K=20, Kprime=20, Ncb=100, Qm=2,
                codeblocks=[dict(E=204, cw_offset=0)])
    llr = xp.zeros(204, dtype=xp.int8)
    llr[0] = observations[0]
    llr[200] = observations[1]
    llr[197] = observations[2]
    reason = _public_ldpc.recovery_restriction(llr, meta)
    assert (reason is not None) == ordered


def test_qpsk_midpoints_and_erasure():
    # 令 2√2 / variance = 1/5，缩放后正负半整数都应远离零舍入。
    symbols = xp.asarray([.5-.5j, 2.5-2.5j, 1-1j], dtype=xp.complex64)
    variance = xp.asarray([2**.5 * 10, 2**.5 * 10, xp.inf], dtype=xp.float32)
    physical, quantized = modem.public_soft_demodulate(symbols, variance, "QPSK")
    scaled = physical * xp.float32(5)
    xp.testing.assert_array_equal(scaled, xp.asarray([.5, -.5, 2.5, -2.5, 0, 0]))
    xp.testing.assert_array_equal(quantized, xp.asarray([1, -1, 3, -3, 0, 0]))
