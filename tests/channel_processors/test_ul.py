"""9 号接收链：官方上行向量、DL1 离线对端和 CPU 无 CuPy 导入检查。"""
from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from srsran_cupy.common.backend import GPU, xp, to_host
from srsran_cupy.channel_processors.ul import pusch_rx, pdsch_rx_offline, validate
from srsran_cupy.channel_processors._ul_front import soft_demodulate
from srsran_cupy.channel_processors._ul_uci_short import decode_short
from srsran_cupy.channel_processors.modem import modulate


def fixture(direction, index):
    from fixtures9 import fixture as load
    return load(direction, index)


class TestUlPrimitives(unittest.TestCase):
    def test_radio_summary_matches_actual_erasures(self):
        """DC 只是预期位置，最终统计须服从逐 RE 方差，包括额外或缺失的擦除。"""
        from srsran_cupy.channel_processors._ul_front import _radio_summary

        noise = xp.asarray([0.125, 0.375], dtype=xp.float32)
        cfg = dict(rb_count=2, bwp_start_rb=3, rb_start=4, cdm_groups_without_data=2)
        first = 12 * (cfg['bwp_start_rb'] + cfg['rb_start'])
        rng = np.random.default_rng(3410)
        for offset in (None, -1, 0, 7, 23, 24):
            cfg['dc_position'] = None if offset is None else first + offset
            values = rng.uniform(0.01, 1, size=24 * 13).astype(np.float32)
            for mode in ('all_valid', 'dc', 'unexpected', 'partial_dc', 'all_erased'):
                with self.subTest(offset=offset, mode=mode):
                    v = values.copy()
                    if offset in range(24) and mode != 'all_valid':
                        v[offset::24] = np.inf
                        if mode == 'partial_dc':
                            v[24 + offset] = 0.25
                    if mode == 'unexpected':
                        v[5:8] = [np.nan, -np.inf, np.inf]
                    if mode == 'all_erased':
                        v.fill(np.inf)
                    before = v.tobytes()
                    var = xp.asarray(np.repeat(v, 2))[::2]
                    valid = var[xp.isfinite(var)]
                    if valid.size:
                        expected = float(-10 * xp.log10(xp.mean(valid)))
                        self.assertEqual(_radio_summary(var, noise, cfg),
                                         (expected, valid.size, [0.125, 0.375]))
                    else:
                        with self.assertRaisesRegex(ValueError, 'no usable data RE'):
                            _radio_summary(var, noise, cfg)
                    self.assertEqual(to_host(var).tobytes(), before)

    def test_uci_bit_checks(self):
        from srsran_cupy.channel_processors.ul import _validate_uci

        keys = ('harq', 'csi1', 'csi2')
        for sizes in ((0, 0, 0), (0, 5, 1), (1, 0, 0), (10, 5, 1)):
            cfg = dict(zip(('uci_' + k + '_bits' for k in keys), sizes))
            parts = [xp.ones(2 * n, xp.uint8)[::2] for n in sizes]
            _validate_uci(cfg, *parts)
            for key, bits in zip(keys, parts):
                if bits.size:
                    bits[-1] = 2
                    with self.assertRaisesRegex(ValueError, 'Bad UCI bits ' + key):
                        _validate_uci(cfg, *parts)
                    bits[-1] = 0
            _validate_uci(cfg, *parts)

    def test_audit_rotation_and_residual_rounding(self):
        """用分步运算核对相位旋转和残差，包含单符号与不等间隔导频。"""
        from types import SimpleNamespace
        from srsran_cupy.channel_processors._ul_front_fast import _audit_arrays, _audit_constants

        rng = np.random.default_rng(783)
        for ports, symbols in ((1, (2,)), (2, (0, 7)), (4, (1, 5, 8, 12))):
            cfg = SimpleNamespace(rx_ports=tuple(range(ports)), rb_count=12,
                                  numerology=0, dmrs_symbols=symbols)
            constants = _audit_constants(cfg)
            epochs = constants[0]
            shape = (ports, len(symbols), 72)
            samples = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
            samples[0, :, :2] = [0, complex(-0., -0.)]
            y = xp.asarray(samples, dtype=xp.complex64)
            p = xp.asarray(rng.standard_normal(shape[1:]) + 1j * rng.standard_normal(shape[1:]),
                           dtype=xp.complex64)
            arrays = _audit_arrays(y, cfg, p, constants)
            products = y * xp.conj(p) / (p.real * p.real + p.imag * p.imag)
            tau = xp.float32(2 * np.pi)
            if len(symbols) == 1:
                rot = xp.full((ports, 1), complex(1., -0.), dtype=xp.complex64)
            else:
                phase = xp.angle(xp.sum(products[:, 1] * xp.conj(products[:, 0]), axis=-1))
                cfo = phase / (tau * (epochs[1] - epochs[0]))
                rot = xp.exp(-xp.complex64(2j * np.pi) * epochs[None, :] * cfo[:, None])
            ls = xp.mean(products * rot[:, :, None], axis=1)
            predicted = arrays[3][:, None, :] * p * xp.conj(rot[:, :, None])
            self.assertEqual(to_host(ls).tobytes(), to_host(arrays[2]).tobytes())
            self.assertEqual(to_host(y - predicted).tobytes(), to_host(arrays[-1]).tobytes())

    def test_dl_validation_reductions(self):
        from srsran_cupy.channel_processors.ul import _usable_ls, _usable_channel
        from srsran_cupy.channel_processors.modem import _all_finite, _binary_bits

        limit = np.sqrt(np.finfo(np.float32).tiny)
        cases = [(0, True, False, False), (limit, True, True, False),
                 (2 * limit, True, True, True), (1e25, True, True, False),
                 (complex(1, np.nan), False, False, False), (np.inf, False, False, False)]
        with np.errstate(over='ignore'):
            for value, finite, active, usable in cases:
                x = xp.full(513, value, dtype=xp.complex64)
                self.assertEqual(_all_finite(x), finite)
                self.assertEqual(_usable_ls(x), active)
                self.assertEqual(_usable_channel(x), usable)
                x[0] = 1
                self.assertEqual(_usable_ls(x), finite)
                self.assertEqual(_usable_channel(x), usable)
        bits = xp.ones(1026, dtype=xp.uint8)
        bits[-1] = 255
        self.assertFalse(_binary_bits(bits[1::2]))
        self.assertTrue(_binary_bits(bits[::2]))
        self.assertTrue(_binary_bits(bits[:0]))

    def test_edge_phase_boundaries(self):
        from srsran_cupy.channel_processors._ul_front_fast import _unwrap_edges

        pi = np.float32(np.pi)
        points = np.array([0., -0., pi, -pi, pi / 2, -pi / 2], np.float32)
        points = np.concatenate((points, np.nextafter(points, np.float32(0))))
        rng = np.random.default_rng(3726)
        for n in (5, 6, 7):
            phase = xp.asarray(np.concatenate((rng.choice(points, (64, n)),
                                               rng.uniform(-pi, pi, (64, n)).astype(np.float32))))
            expected = xp.unwrap(phase, axis=-1).astype(xp.float32)
            actual = _unwrap_edges(phase.copy())
            self.assertEqual(to_host(expected).tobytes(), to_host(actual).tobytes())

    def test_audit_geometry_and_interpolation(self):
        from types import SimpleNamespace
        from srsran_cupy.channel_processors._ul_front_fast import _audit_ports

        rng = np.random.default_rng(704)
        for rb, symbols in ((1, (2,)), (2, (2, 8)), (12, (3, 9)), (12, (2, 8))):
            cfg = SimpleNamespace(rb_count=rb, rx_ports=(0, 1), numerology=0, dmrs_symbols=symbols)
            size = rb * 6 * len(symbols)
            pilots = xp.ones(size, xp.complex64)
            received = xp.asarray(rng.normal(size=(2, size, 2)).astype(np.float32)
                                  .view(np.complex64).reshape(2, size))
            first, second = {}, {}
            _audit_ports(received, cfg, pilots, first)
            key = 'rx_port0_estimator_filter'
            saved = first[key].copy()
            first[key].fill(0)
            _audit_ports(received * xp.complex64(1j), cfg, pilots, second)
            np.testing.assert_array_equal(to_host(saved), to_host(second[key]))
            # 按端口批量归约，保持与原算法一致的浮点加法顺序。
            def batch(name):
                return xp.stack([second[f'rx_port{p}_{name}'] for p in cfg.rx_ports])

            residual = batch('dmrs_residual').reshape(2, len(symbols), -1)
            raw = xp.sum(xp.abs(residual) ** 2, axis=(1, 2)) / xp.float32(size - 1)
            rsrp = xp.mean(xp.abs(batch('dmrs_filtered')) ** 2, axis=-1)
            for name, ref in [('noise_raw', raw), ('rsrp', rsrp),
                              ('noise_upstream', xp.maximum(raw, rsrp * xp.float32(1e-10)))]:
                self.assertEqual(to_host(ref).tobytes(), to_host(batch(name)).tobytes())
            for port in cfg.rx_ports:
                prefix = f'rx_port{port}_'
                h = second[prefix + 'dmrs_filtered']
                actual = second[prefix + 'channel_frequency_complex64']
                expected = xp.repeat(h, 2)
                expected[1:-1:2] = h[:-1] + (h[1:] - h[:-1]) * xp.float32(.5)
                self.assertEqual(to_host(expected).tobytes(), to_host(actual).tobytes())
                self.assertFalse(bool(xp.all(h == first[prefix + 'dmrs_filtered'])))

            varied = xp.asarray(np.random.default_rng(size).normal(size=(size, 2))
                                .astype(np.float32).view(np.complex64).ravel())
            energy = varied.real * varied.real + varied.imag * varied.imag
            extra = {}
            _audit_ports(received, cfg, varied, extra)
            self.assertEqual(to_host(energy).tobytes(),
                             to_host(extra['rx_port0_dmrs_pilot_energy']).tobytes())

    def test_virtual_edges_phase_fold_and_strides(self):
        from srsran_cupy.channel_processors._ul_front_fast import _virtual_edges

        rng = np.random.default_rng(3962)
        for n in (5, 6, 7):
            z = (rng.normal(size=(32, 48)) + 1j * rng.normal(size=(32, 48))).astype(np.complex64)
            # 复乘和实数缩放对带符号零的处理不同，必须比较字节。
            z[1:24].view(np.float32)[:] = rng.choice([-0., 0., 1., -1.], (23, 96))
            z[0, ::2] = [1, -1, 1j, -1j] * 6
            ls = xp.asarray(z, dtype=xp.complex64)[:, ::2]
            edge = xp.stack((ls[:, :n], ls[:, -n:]))
            x = xp.arange(n, dtype=xp.float32) - xp.float32((n - 1) / 2)
            offsets = xp.stack((x - n, x + n))[:, None, :]
            values = xp.stack((xp.abs(edge), xp.unwrap(xp.angle(edge), axis=-1).astype(xp.float32)))
            slope = xp.sum(values * x, axis=-1, keepdims=True) / xp.sum(x * x)
            mag, angle = xp.mean(values, axis=-1, keepdims=True) + slope * offsets
            expected = mag * xp.exp(xp.complex64(1j) * angle)
            self.assertEqual(to_host(expected).tobytes(), to_host(_virtual_edges(ls, n)).tobytes())
        with self.assertRaises(ValueError):
            _virtual_edges(ls, ls.shape[-1] + 1)

    def test_short_uci_batch_matches_individual_decisions(self):
        from srsran_cupy.channel_processors._ul_uci_short import decode_blocks

        rng = np.random.default_rng(1603)
        for q in (2, 4, 6, 8):
            blocks = [(xp.zeros(32, xp.int8), 1),
                      (xp.full(48, 120, xp.int8), 2),
                      (xp.asarray(rng.integers(-120, 121, 256, dtype=np.int8))[::2], 11)]
            for count in range(4):
                result = decode_blocks(blocks[:count], q)
                self.assertEqual(len(result), count)
                for (x, n), actual in zip(blocks, result):
                    expected = decode_short(x, n, q)
                    self.assertEqual(actual[1:], expected[1:])
                    np.testing.assert_array_equal(to_host(actual[0]), to_host(expected[0]))

    def test_short_uci_order_ties_and_metric(self):
        from srsran_cupy.channel_processors._ul_uci_short import _BASIS

        rng = np.random.default_rng(1515)
        for n in range(1, 12):
            for q in (2, 4, 6, 8):
                period = q if n == 1 else 3*q if n == 2 else 32
                llr = rng.integers(-120, 121, size=3*period+1, dtype=np.int8)
                # 独立按接收顺序合并，第一列特意触发饱和再反向抵消。
                llr[::period] = [120, 120, -120, -1]
                v = np.zeros(period, np.int32)
                for j, value in enumerate(llr):
                    k = j % period
                    v[k] = max(-120, min(120, int(v[k]) + int(value)))
                if n == 1:
                    expected, metric = [1], 1.0
                else:
                    if n == 2:
                        v = np.array([v[0]+v[q+1], v[1]+v[2*q], v[q]+v[2*q+1]])
                        basis = [[1, 0, 1], [0, 1, 1]]
                    else:
                        basis = _BASIS[:n]
                    words = (np.arange(1 << n)[:, None] >> np.arange(n)) & 1
                    scores = (1 - 2 * ((words @ basis) % 2)) @ v
                    expected = words[scores.argmax()]
                    peak = int(scores.max())**2
                    den = len(v)*int(v @ v) - peak
                    metric = (len(v)-1)*peak/den if den else 1e30
                # 非连续视图也应按逻辑顺序读取。
                bits, valid, measured = decode_short(xp.asarray(llr.repeat(2))[::2], n, q)
                np.testing.assert_array_equal(to_host(bits), expected)
                self.assertAlmostEqual(measured, metric, delta=abs(metric)*2e-7)
                self.assertEqual(valid, metric > (0, 0, 12, 14, 16, 18, 20, 22, 24, 26, 29)[n-1])

        # 所有奇数编号的候选在首列同分，应选择编号 1。
        one = xp.zeros(32, xp.int8)
        one[0] = -120
        bits, valid, metric = decode_short(one, 11, 8)
        np.testing.assert_array_equal(to_host(bits), [1] + [0]*10)
        self.assertFalse(valid)
        self.assertEqual(metric, 1.0)

    def test_short_uci_uses_original_gold_positions(self):
        from srsran_cupy.channel_processors.uci import allocation, demux_decode

        cfg, _, _ = fixture('pusch', 16)
        rng = np.random.default_rng(1421)
        for modulation, q in [('QPSK', 2), ('16QAM', 4), ('64QAM', 6), ('256QAM', 8)]:
            for bits in (1, 2):
                case = dict(cfg, modulation=modulation, uci_harq_bits=bits)
                size = allocation(case)[1]['input_bits']
                llr = rng.integers(-120, 121, size=size, dtype=np.int8)
                gold = rng.integers(0, 2, size=size, dtype=np.uint8)
                stages = demux_decode(xp.asarray(llr), xp.asarray(gold), case)[-2]
                idx = to_host(stages['harq_re'])
                self.assertGreater(idx.size, 0)
                expected = llr.reshape(-1, q)[idx].copy()
                g = gold.reshape(-1, q)[idx]
                if bits == 1:
                    expected[g[:, 0] != g[:, 1], 1] *= -1
                expected[:, 2:] *= np.where(g[:, 2:], -1, 1).astype(np.int8)
                np.testing.assert_array_equal(to_host(stages['harq_llr']), expected.ravel())
                if GPU:
                    # 改写上一轮的坐标，不应污染同配置的下一次解复用。
                    stages['harq_re'].fill(-1)
                    again = demux_decode(xp.asarray(llr), xp.asarray(gold), case)[-2]
                    np.testing.assert_array_equal(to_host(again['harq_re']), idx)
                    np.testing.assert_array_equal(to_host(again['harq_llr']), expected.ravel())

    def test_float32_power_gate(self):
        from srsran_cupy.channel_processors._public_estimation import _mask_channel

        # 2**-63 的平方恰好是 float32 最小正规数，等号也应擦除。
        t = np.float32(2.0 ** -63)
        above = np.nextafter(t, np.float32(1))
        for ports in (1, 2, 4):
            h = np.zeros((ports, 8), dtype=np.complex64)
            h[-1] = [0, t, above, 2j*t, 2.0**65, np.inf, np.nan, t]
            if ports > 1:
                h[0, -1] = t
            expected = h.copy()
            expected[:, [0, 1, 4, 5, 6]] = 0
            if ports == 1:
                expected[:, -1] = 0
            # 非连续的接收端口视图也须按 RE 合计功率。
            source = xp.asarray(h.T.copy()).T
            with np.errstate(over='ignore', invalid='ignore'):
                actual = _mask_channel(source)
            np.testing.assert_array_equal(to_host(actual), expected)
            np.testing.assert_array_equal(to_host(source), h)

    def test_grid_checks_before_and_after_bf16(self):
        cfg, raw, _ = fixture('pusch', 0)
        active = xp.array(raw, copy=True)
        active[0, 0, 0] = complex(np.nan, 0)
        with self.assertRaisesRegex(ValueError, 'nonfinite'):
            pusch_rx(active, cfg)
        grid = xp.zeros_like(xp.asarray(raw))
        grid[-1, -1, -1] = complex(0, np.inf)
        with self.assertRaisesRegex(ValueError, 'nonfinite'):
            pusch_rx(grid, cfg)
        grid.fill(xp.complex64(2.0 ** -140))
        with self.assertRaisesRegex(ValueError, 'DMRS energy'):
            pusch_rx(grid, cfg)

    def test_estimator_result_checks_all_ports(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from srsran_cupy.channel_processors import _public_estimation as bridge

        cfg, grid, _ = fixture('pusch', 2)
        x = xp.asarray(grid)
        pilots = xp.ones(len(cfg['dmrs_symbols']) * cfg['rb_count'] * 6, xp.complex64)
        h = xp.zeros((x.shape[0], 1, *x.shape[1:]), xp.complex64)
        noise = xp.ones(x.shape[0], xp.float32)
        result = SimpleNamespace(channel_estimates=h, noise_variances=noise)
        with patch.object(bridge.channel_estimation, 'estimate_channel', return_value=result):
            with self.assertRaisesRegex(ValueError, 'finite channel'):
                bridge.estimate(x, cfg, pilots, 1e-6)
            h[-1, 0, -1, -1] = 1j
            self.assertIs(bridge.estimate(x, cfg, pilots, 1e-6), result)
            for bad in (np.nan, np.inf, -np.inf):
                h[0, 0, 0, 0] = complex(0, bad)
                with self.assertRaisesRegex(ValueError, 'finite channel'):
                    bridge.estimate(x, cfg, pilots, 1e-6)
            h[0, 0, 0, 0] = 0
            for bad in (0, -1, np.inf, np.nan):
                noise[-1] = bad
                with self.assertRaisesRegex(ValueError, 'nonpositive or nonfinite noise'):
                    bridge.estimate(x, cfg, pilots, 1e-6)

    def test_virtual_edges_linear_amplitude_and_wrapped_phase(self):
        from srsran_cupy.channel_processors._ul_front_fast import _virtual_edges

        for width, n in ((6, 6), (12, 5), (18, 7)):
            for ports in (1, 2, 4):
                with self.subTest(width=width, ports=ports):
                    p = np.arange(ports)[:, None]

                    def pilots(k):
                        amplitude = 1 + 0.1 * p + 0.015 * k
                        phase = (2.9 + 0.42 * k) * (-1) ** p + 0.3 * p
                        return amplitude * np.exp(1j * phase)

                    ls = xp.asarray(pilots(np.arange(width)), dtype=xp.complex64)
                    edges = _virtual_edges(ls, n)
                    expected = np.stack((pilots(np.arange(-n, 0)),
                                         pilots(np.arange(width, width + n))))
                    self.assertEqual(edges.dtype, xp.complex64)
                    np.testing.assert_allclose(to_host(edges), expected, atol=5e-6, rtol=0)

    def test_saturation_order_and_empty_observation(self):
        # 每次叠加均饱和，120+120-120 的最终结果为 0，单比特零值判 1。
        llr = xp.asarray([120, 0, 120, 0, -120, 0], dtype=xp.int8)
        bits, valid, metric = decode_short(llr, 1, 2)
        np.testing.assert_array_equal(to_host(bits), [1])
        self.assertTrue(valid)
        self.assertEqual(metric, 1.0)
        bits, valid, metric = decode_short(xp.zeros(32, dtype=xp.int8), 10, 2)
        np.testing.assert_array_equal(to_host(bits), np.ones(10, dtype=np.uint8))
        self.assertFalse(valid)
        self.assertEqual(metric, 0.0)

    def test_all_qam_labels_and_erasure(self):
        for modulation, qm in [('QPSK', 2), ('16QAM', 4), ('64QAM', 6), ('256QAM', 8)]:
            with self.subTest(modulation=modulation):
                bits = ((xp.arange(1 << qm, dtype=xp.uint32)[:, None]
                         >> xp.arange(qm - 1, -1, -1, dtype=xp.int32).astype(xp.uint32)) & 1).astype(xp.uint8).ravel()
                symbols = modulate(bits, modulation)
                floating, quantized = soft_demodulate(symbols, xp.asarray(1e-6, xp.float32), modulation)
                np.testing.assert_array_equal(to_host(quantized < 0), to_host(bits))
                self.assertEqual(quantized.dtype, xp.int8)
                self.assertTrue(bool(xp.all(xp.isfinite(floating))))
                _, erased = soft_demodulate(symbols, xp.full(symbols.shape, xp.inf, xp.float32), modulation)
                self.assertFalse(bool(xp.any(erased)))

    def test_cpu_process_never_imports_cupy(self):
        script = '''
import importlib.abc, os, sys
class DenyCupy(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in ('cupy', 'cupyx'):
            raise AssertionError('CPU attempted to import ' + fullname)
sys.meta_path.insert(0, DenyCupy())
os.environ['SRSRAN_CUPY_BACKEND'] = 'numpy'
sys.path.insert(0, sys.argv[1])
from srsran_cupy.channel_processors.ul import pusch_rx, pdsch_rx_offline
from srsran_cupy.channel_processors._ul_front import soft_demodulate
from srsran_cupy.channel_processors._ul_uci_short import decode_short
from srsran_cupy.common.backend import GPU, xp
assert not GPU and xp.__name__ == 'numpy'
assert not any(k.split('.')[0] in ('cupy', 'cupyx') for k in sys.modules)
decode_short(xp.asarray([120, 120], dtype=xp.int8), 1, 2)
'''
        done = subprocess.run([sys.executable, '-I', '-B', '-c', script, str(ROOT / 'src')],
                              capture_output=True, text=True, timeout=60)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)


class TestUlOfficial(unittest.TestCase):
    def test_capture_restores_gc_on_error(self):
        from contextlib import nullcontext
        from unittest.mock import patch
        from srsran_cupy.channel_processors import _audit_graph as graph

        # 模拟分配失败，不依赖实机或特定的 GC 触发时刻。
        with patch.object(graph, 'xp') as backend, patch.object(graph, 'gc') as collector:
            backend.cuda.using_allocator.side_effect = lambda _: nullcontext()
            for enabled in (True, False):
                collector.reset_mock()
                collector.isenabled.return_value = enabled
                with self.assertRaisesRegex(RuntimeError, 'capture failed'):
                    with graph._capture_workspace(None):
                        raise RuntimeError('capture failed')
                self.assertEqual(collector.disable.call_count, int(enabled))
                self.assertEqual(collector.enable.call_count, int(enabled))

    def test_scoped_audit_replay(self):
        from contextlib import nullcontext
        from unittest.mock import patch
        from srsran_cupy.channel_processors import _ul_front_fast as fast
        from srsran_cupy.channel_processors._audit_graph import audit_replay

        cfg, raw, _ = fixture('pusch', 0)
        grid = xp.asarray(raw)
        expected = pusch_rx(grid, cfg)
        changed = grid * xp.complex64(0.72 + 0.31j)
        other = pusch_rx(changed, cfg)
        if GPU and fast._choose_conv_method is None:
            with self.assertRaises(NotImplementedError), audit_replay(cfg):
                self.fail('missing selector must reject explicit graph preparation')
            return
        with audit_replay(cfg):
            guard = patch.object(fast, '_audit_arrays', side_effect=AssertionError) if GPU else nullcontext()
            with guard:
                first = pusch_rx(grid, cfg)
                second = pusch_rx(changed, cfg)
            # 阶段数组可写，修改历史滤波系数不能污染图持有的固定参数。
            key = 'front_rx_port0_estimator_filter'
            scratch = pusch_rx(grid, cfg)
            scratch.stages[key].fill(0)
            third = pusch_rx(grid, cfg)
            self.assertFalse(bool(xp.any(scratch.stages[key])))
            np.testing.assert_array_equal(to_host(expected.stages[key]), to_host(third.stages[key]))
            if GPU:
                with self.assertRaises(RuntimeError), audit_replay(cfg):
                    self.fail('nested session')
            alt, raw_alt, _ = fixture('pusch', 2)
            self.assertTrue(pusch_rx(xp.asarray(raw_alt), alt).tb_crc_ok)
        for ref, actual in ((expected, first), (other, second), (expected, third)):
            self.assertEqual(ref.diagnostics, actual.diagnostics)
            self.assertEqual(ref.stages.keys(), actual.stages.keys())
            for key, value in ref.stages.items():
                self.assertEqual(to_host(value).tobytes(), to_host(actual.stages[key]).tobytes(), key)
        first.stages['front_rx_port0_dmrs_ls'].fill(0)
        for ref, actual in ((expected, first), (other, second)):
            for key in ('front_rx_port0_dmrs_filtered', 'front_rx_port0_dmrs_residual'):
                self.assertEqual(to_host(ref.stages[key]).tobytes(), to_host(actual.stages[key]).tobytes())
        np.testing.assert_array_equal(to_host(other.stages['front_rx_port0_dmrs_ls']),
                                      to_host(second.stages['front_rx_port0_dmrs_ls']))

    def test_front_scalar_stages_are_arrays(self):
        from srsran_cupy.channel_processors._ul_front import receive
        cfg, grid, _ = fixture('pusch', 0)
        _, _, stages, _ = receive(xp.asarray(grid), cfg)
        for name, value in stages.items():
            with self.subTest(stage=name):
                self.assertIsInstance(value, xp.ndarray)
        for name in ('noise_raw', 'noise_upstream', 'noise_variance', 'rsrp', 'cfo_normalized'):
            self.assertEqual(stages['rx_port0_' + name].shape, ())

    def test_all_27_pusch(self):
        for index in range(27):
            with self.subTest(index=index):
                cfg, grid, expected = fixture('pusch', index)
                result = pusch_rx(xp.asarray(grid), cfg)
                self.assertTrue(result.tb_crc_ok)
                for name, reference in zip(('tb_bytes', 'harq', 'csi1', 'csi2'), expected):
                    actual = getattr(result, name)
                    self.assertIsInstance(actual, xp.ndarray)
                    np.testing.assert_array_equal(to_host(actual), reference)
                    if name != 'tb_bytes':
                        self.assertEqual(result.status[name], 'valid' if reference.size else 'unknown')
                self.assertTrue(all(isinstance(value, xp.ndarray) for value in result.stages.values()))
                self.assertEqual(result.stages['data_llr'].dtype, xp.int8)
                self.assertEqual(result.diagnostics['coding']['tb_crc_ok'], result.tb_crc_ok)
                self.assertEqual(result.diagnostics['front']['payload_backend'], 'CuPy CUDA' if GPU else 'NumPy CPU')
                front = result.diagnostics['front']
                stages = result.stages
                l, k = stages['front_rx_data_l'], stages['front_rx_data_k']
                for row, port in enumerate(cfg['rx_ports']):
                    h = stages[f'front_rx_port{port}_channel_estimate'][0]
                    for actual, source in (('front_rx_data_re', stages['front_rx_grid_bf16'][port]),
                                           ('front_rx_channel_data', h)):
                        np.testing.assert_array_equal(to_host(stages[actual][row]), to_host(source[l, k]))
                variance = result.stages['front_rx_equalized_noise_variance']
                usable = variance[xp.isfinite(variance)]
                self.assertEqual(front['sinr_valid_re_count'], usable.size)
                self.assertEqual(front['sinr_db'], float(-10 * xp.log10(xp.mean(usable))))
                self.assertEqual(front['noise_variance_per_port'],
                                 to_host(result.stages['front_rx_noise_variance']).tolist())

    def test_optional_estimator_audit(self):
        from unittest.mock import patch
        from srsran_cupy.channel_processors import _ul_front_fast
        from srsran_cupy.channel_processors.ul import _pusch_rx

        audit_keys = ('dmrs_received', 'dmrs_reference', 'dmrs_pilot_energy',
                      'dmrs_ls', 'dmrs_filtered', 'estimator_filter',
                      'channel_frequency_complex64', 'noise_raw', 'noise_upstream',
                      'rsrp', 'dmrs_residual')
        for index in (0, 2, 16):
            cfg, grid, _ = fixture('pusch', index)
            x = xp.asarray(grid)
            full = pusch_rx(x, cfg)
            with patch.object(_ul_front_fast, '_audit_ports', side_effect=AssertionError):
                lite = _pusch_rx(x, cfg, allow_empty=False, audit=False)
            omitted = {f'front_rx_port{p}_{key}' for p in cfg['rx_ports'] for key in audit_keys}
            self.assertEqual(set(full.stages) - set(lite.stages), omitted)
            self.assertTrue(full.tb_crc_ok and lite.tb_crc_ok)
            self.assertEqual(full.status, lite.status)
            for name in ('tb_bytes', 'harq', 'csi1', 'csi2'):
                np.testing.assert_array_equal(to_host(getattr(full, name)), to_host(getattr(lite, name)))
            for key, value in lite.stages.items():
                np.testing.assert_array_equal(to_host(value), to_host(full.stages[key]), err_msg=key)
        with self.assertRaises(ValueError):
            _pusch_rx(xp.zeros_like(x), cfg, allow_empty=False, audit=False)
        with self.assertRaises(TypeError):
            _pusch_rx(x, cfg, allow_empty=False, audit=None)

    def test_invalid_grid_and_config(self):
        cfg, grid, _ = fixture('pusch', 0)
        for change in (dict(extra=1), dict(rx_ports=[1]), dict(alpha=1.01), dict(low_papr_n_id=1)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate(dict(cfg, **change))
        for bad in (xp.asarray(grid.real), xp.asarray(grid)[:, :, ::-1]):
            with self.assertRaises((TypeError, ValueError)):
                pusch_rx(bad, cfg)
        for value in (xp.nan, xp.inf):
            bad = xp.asarray(grid).copy()
            bad[0, 0, 0] = value  # 位于分配区域以外，仍必须拒绝。
            with self.assertRaises(ValueError):
                pusch_rx(bad, cfg)
        bad = xp.zeros(grid.shape, xp.complex64)
        with self.assertRaises(ValueError):
            pusch_rx(bad, cfg)

    def test_dl1_dmrs_equalization(self):
        cfg, expected, grid = fixture('pdsch', 1)
        invalid = xp.array(grid, copy=True)
        invalid[0, 0, 0] = complex(0, np.inf)
        with self.assertRaisesRegex(ValueError, 'nonfinite'):
            pdsch_rx_offline(invalid, cfg)
        for gain in (1.0, 0.37 + 0.81j):
            with self.subTest(gain=gain):
                result = pdsch_rx_offline(xp.ascontiguousarray(xp.asarray(grid) * xp.complex64(gain)), cfg)
                self.assertTrue(result.tb_crc_ok)
                np.testing.assert_array_equal(to_host(result.tb_bytes), expected)
                self.assertEqual(result.diagnostics['G'], 510)
                self.assertTrue(all(isinstance(value, xp.ndarray) for value in result.stages.values()))
        for change in (dict(nof_layers=2), dict(modulation='16QAM')):
            with self.assertRaises(NotImplementedError):
                pdsch_rx_offline(xp.asarray(grid), dict(cfg, **change))
        with self.assertRaises(ValueError):
            pdsch_rx_offline(xp.zeros(grid.shape, dtype=xp.complex64), cfg)


if __name__ == '__main__':
    unittest.main()
