"""记录两条同向闭环的实际 Python 调用，在测试进程内禁用私有译码和反匹配。"""
import json
import sys
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify import check, loopback, xp, to_host
from srsran_cupy import channel_coding, channel_estimation, modulation, precoding, sequences
from srsran_cupy.channel_coding import ldpc
from srsran_cupy.channel_processors import _coding, modem
from srsran_cupy.lower_phy import OfdmDemodulator, OfdmModulator


def _audit_one(direction, seed, retained):
    # 通过函数代码对象识别已经导入的别名，保留实际执行顺序。
    public = [
        ldpc.segment_tx, channel_coding.crc_bits, ldpc.encode, ldpc.rate_match,
        sequences.gold_bits, modulation.Scrambler.scramble_bits,
        modulation.ModulationMapper.modulate, precoding.map_layers,
        precoding.apply_precoding, sequences.dmrs_generate, sequences.map_reference,
        OfdmModulator.modulate_batch, OfdmDemodulator.demodulate_batch,
        channel_estimation.estimate_channel, channel_estimation.equalize,
        modulation.DemodulationMapper.demodulate_soft, modulation.Descrambler.descramble_soft,
        ldpc.segment_rx, ldpc.rate_dematch, ldpc.decode, channel_coding.crc_check,
    ]
    names = {fn.__code__: fn.__module__ + "." + fn.__qualname__ for fn in public}
    calls = []
    previous = sys.getprofile()

    def capture(frame, event, arg):
        if event == "call" and frame.f_code in names:
            calls.append(names[frame.f_code])
        if previous is not None:
            previous(frame, event, arg)

    check(modem._public_gold_bits is sequences.gold_bits, "Gold binding")
    with ExitStack() as stack:
        for key in ("ldpc_encode", "rate_match", "_recover_batch", "_decode_batch"):
            stack.enter_context(patch.object(_coding, key, side_effect=AssertionError(key)))
        sys.setprofile(capture)
        try:
            row = loopback(direction, seed=seed, retained=retained)
        finally:
            sys.setprofile(previous)
    missing = set(names.values()) - set(calls)
    check(not missing, f"{direction} missing {sorted(missing)}")
    for fn in (sequences.gold_bits, sequences.dmrs_generate):
        name = names[fn.__code__]
        split = calls.index(names[OfdmModulator.modulate_batch.__code__])
        check(name in calls[:split] and name in calls[split+1:], f"TX/RX {name}")
    row["calls"] = calls
    row["seed"] = seed
    return row


def audit(direction):
    # A 返回的数组仍由调用者持有。跑完 B 后再读同一批引用，检查缓存复用。
    first, second = {}, {}
    row = _audit_one(direction, 2401, first)
    snapshot = {k: to_host(v).tobytes() for k, v in first.items()}
    other = _audit_one(direction, 2402, second)
    check(row["input_sha256"] != other["input_sha256"], "identical A/B payload")
    check(snapshot["samples"] != to_host(second["samples"]).tobytes(), "stale OFDM samples")
    for key, value in first.items():
        check(snapshot[key] == to_host(value).tobytes(), "overwritten stage " + key)
    row["retained_arrays"] = len(first)
    row["second"] = other
    return row


def reject_replay(direction):
    # 两次都执行公共译码，但故意把 A 的有效结果交给 B。仅看 CRC 会漏检。
    real = ldpc.decode
    saved = []

    def replay(*args, **kwargs):
        saved.append(real(*args, **kwargs))
        return saved[0]

    with patch.object(ldpc, "decode", replay):
        try:
            loopback(direction, seed=2401)
            loopback(direction, seed=2402)
        except ValueError as exc:
            if len(saved) == 2 and str(exc) == direction + " TB/CRC":
                return
            raise
    raise AssertionError("stale decoded TB accepted")


if __name__ == "__main__":
    print(json.dumps(dict(backend=xp.__name__, loops=[audit(d) for d in ("pdsch", "pusch")]),
                     indent=2, allow_nan=False))
