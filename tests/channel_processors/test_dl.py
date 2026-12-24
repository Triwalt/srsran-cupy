"""双后端发送链测试，不依赖旧项目或官方向量路径。"""

from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from srsran_cupy.common.backend import GPU, to_host, xp
from srsran_cupy.channel_processors.api import SchConfig
from srsran_cupy.channel_processors import modem
from srsran_cupy.channel_processors.dl import pdsch_tx, pusch_tx_offline
from srsran_cupy.channel_processors.resources import plan_resources


def config(direction='pdsch', layers=1, modulation='QPSK'):
    return dict(direction=direction, grid_n_rb=6, numerology=1, slot_index=23,
                cp='normal', rnti=0x1234, n_id=17, bwp_start_rb=1, bwp_size_rb=5,
                rb_start=1, rb_count=2, start_symbol=1, nof_symbols=12,
                modulation=modulation, nof_layers=layers, base_graph=2, rv=0,
                tbs_bits=80, tbs_lbrm_bytes=159749, dmrs_type=1,
                dmrs_scrambling_id=321, n_scid=1, dmrs_symbols=[2, 7],
                cdm_groups_without_data=2, reserved=[], dmrs_reference='CRB0',
                rx_ports=[] if direction == 'pdsch' else [0], dc_position=None,
                transform_precoding=False, uci_harq_bits=0, uci_csi1_bits=0,
                uci_csi2_bits=0, new_data=True)


def reference_gold(init, length):
    # 按规范直接展开两条 m 序列，独立于被测的状态寄存器/GPU 跳转实现。
    a = [1] + [0] * (1600 + length + 30)
    b = [(init >> i) & 1 for i in range(31)] + [0] * (1600 + length)
    for n in range(1600 + length):
        a[n + 31] = a[n + 3] ^ a[n]
        b[n + 31] = b[n + 3] ^ b[n + 2] ^ b[n + 1] ^ b[n]
    return np.asarray([a[n] ^ b[n] for n in range(1600, 1600 + length)], np.uint8)


class TestTransmit(unittest.TestCase):
    def setUp(self):
        self.tb = xp.asarray([19, 56, 93, 130, 167, 204, 241, 22, 59, 96], dtype=xp.uint8)

    def test_resource_templates_follow_changes_and_do_not_alias(self):
        cfg = config()
        pattern = dict(rb_begin=1, rb_end=4, rb_stride=1, re_offsets=[3], symbols=[3])
        cfg['reserved'] = [pattern]
        keys = ('allocation_mask', 'dmrs_reserved_mask', 'reserved_mask', 'data_mask',
                'data_l', 'data_k')
        first = pdsch_tx(self.tb, cfg).stages
        saved = {k: to_host(first[k]).copy() for k in keys}
        for k in keys:
            first[k].fill(0)
        second = pdsch_tx(self.tb, cfg).stages
        for k in keys:
            np.testing.assert_array_equal(to_host(second[k]), saved[k])
        # 同一字典原地修改，预留范围与实际分配只部分相交。
        pattern['re_offsets'][0] = 6
        cfg['dmrs_symbols'][1] = 8
        changed = pdsch_tx(self.tb, cfg).stages
        expected = np.zeros((14, 72), bool)
        expected[3, [30, 42]] = True
        np.testing.assert_array_equal(to_host(changed['reserved_mask']), expected)
        self.assertTrue(bool(changed['data_mask'][7, 24]))
        self.assertFalse(bool(changed['data_mask'][8, 24]))
        self.assertFalse(bool(changed['data_mask'][3, 30]))
        for k in keys:
            np.testing.assert_array_equal(to_host(second[k]), saved[k])

    def test_modulations_layers_and_mapping(self):
        for modulation in ('QPSK', '16QAM', '64QAM', '256QAM'):
            for layers in (1, 2, 3, 4):
                with self.subTest(modulation=modulation, layers=layers):
                    cfg = config(layers=layers, modulation=modulation)
                    cfg['reserved'] = [dict(rb_begin=2, rb_end=4, rb_stride=1,
                                           re_offsets=[3, 5], symbols=[3])]
                    result = pdsch_tx(self.tb, cfg)
                    s = result.stages
                    self.assertEqual(result.grid.shape, (layers, 14, 72))
                    self.assertEqual(result.grid.dtype, xp.complex64)
                    plan = plan_resources(cfg)
                    np.testing.assert_array_equal(to_host(s['data_k']), to_host(plan.data_k))
                    np.testing.assert_array_equal(to_host(s['data_l']), to_host(plan.data_l))
                    np.testing.assert_array_equal(to_host(result.grid[:, plan.data_l, plan.data_k]),
                                                  to_host(s['port_symbols']))
                    symbols = to_host(s['layer_symbols']).T.reshape(-1)
                    np.testing.assert_array_equal(symbols, to_host(s['qam']))
                    mask = np.zeros(result.grid.shape[1:], dtype=bool)
                    mask[to_host(s['data_l']), to_host(s['data_k'])] = True
                    np.testing.assert_array_equal(mask, to_host(s['data_mask']))
                    support = to_host(s['dmrs_mask']) | mask[None]
                    self.assertFalse(np.any(to_host(result.grid)[~support]))
                    self.assertTrue(all(isinstance(v, xp.ndarray) for v in s.values()))
                    if GPU:
                        self.assertTrue(all(v.device.id == xp.cuda.Device().id for v in s.values()))

    def test_stage_masks_with_partial_reservation(self):
        for cdm in (1, 2):
            cfg = config()
            cfg['cdm_groups_without_data'] = cdm
            cfg['reserved'] = [dict(rb_begin=1, rb_end=5, rb_stride=2,
                                    re_offsets=[0, 3], symbols=[0, 2, 3])]
            stages = pdsch_tx(self.tb, cfg).stages
            l, k = np.indices((14, 72))
            allocation = (l >= 1) & (l < 13) & (k >= 24) & (k < 48)
            dmrs = allocation & ((l == 2) | (l == 7)) & ((cdm == 2) | (k % 2 == 0))
            reserved = ((l == 2) | (l == 3)) & ((k == 36) | (k == 39))
            for name, expected in [('allocation', allocation), ('dmrs_reserved', dmrs),
                                   ('reserved', reserved), ('data', allocation & ~dmrs & ~reserved)]:
                np.testing.assert_array_equal(to_host(stages[name + '_mask']), expected)

    def test_explicit_identity_vs_default(self):
        cfg = config(layers=3, modulation='64QAM')
        original = pdsch_tx(self.tb, cfg)
        cfg['precoding_weights'] = [[[float(i == j), 0.0] for j in range(3)] for i in range(3)]
        explicit = pdsch_tx(self.tb, cfg)
        np.testing.assert_allclose(to_host(original.grid), to_host(explicit.grid) / np.sqrt(3),
                                   rtol=2e-7, atol=2e-7)
        np.testing.assert_array_equal(to_host(explicit.stages['precoding_weights']), np.eye(3))
        self.assertEqual(explicit.diagnostics['identity_scale'], 1.0)
        for scale in (-1, 0):
            cfg['precoding_weights'] = xp.eye(3, dtype=xp.complex64) * scale
            with self.assertRaises(NotImplementedError):
                pdsch_tx(self.tb, cfg)
        cfg['precoding_weights'] = xp.ones((3, 3), dtype=xp.complex64)
        with self.assertRaises(NotImplementedError):
            pdsch_tx(self.tb, cfg)

    def test_ul_dmrs_boost_and_cdm1(self):
        for cdm, beta in ((1, 1.0), (2, 10 ** (3 / 20))):
            cfg = config('pusch')
            cfg['cdm_groups_without_data'] = cdm
            cfg['dc_position'] = 29
            r = pusch_tx_offline(self.tb, cfg)
            s = r.stages
            self.assertEqual(r.diagnostics['direction'], 'pusch')
            np.testing.assert_allclose(np.abs(to_host(s['dmrs'])), beta, atol=2e-7)
            np.testing.assert_array_equal(to_host(s['port_symbols']), to_host(s['layer_symbols']))
            # 第一 DMRS 的独立规范序列包含 BWP 与 RB 偏移；上行以 CRB0 为原点。
            symbol = cfg['dmrs_symbols'][0]
            slot = cfg['slot_index'] % 20
            nid = cfg['dmrs_scrambling_id']
            init = ((14 * slot + symbol + 1) * (2*nid + 1) * 2**17 + 2*nid + 1) % 2**31
            first = cfg['bwp_start_rb'] + cfg['rb_start']
            bits = reference_gold(init, 12*(first + cfg['rb_count']))[12*first:]
            signs = 1 - 2 * bits.astype(np.float32).reshape(-1, 2)
            expected = (signs[:, 0] + 1j*signs[:, 1]) * np.float32(beta / np.sqrt(2))
            np.testing.assert_allclose(to_host(s['dmrs'])[0, :12], expected, atol=2e-7)

    def test_reference_point_and_slot_period(self):
        cfg = config()
        a = pdsch_tx(self.tb, cfg)
        cfg['slot_index'] += 20
        b = pdsch_tx(self.tb, cfg)
        np.testing.assert_array_equal(to_host(a.grid), to_host(b.grid))
        cfg['dmrs_reference'] = 'PRB0'
        c = pdsch_tx(self.tb, cfg)
        np.testing.assert_array_equal(to_host(a.stages['port_symbols']), to_host(c.stages['port_symbols']))
        self.assertFalse(np.array_equal(to_host(a.stages['dmrs']), to_host(c.stages['dmrs'])))

    def test_validation_and_inputs_unchanged(self):
        cfg = config()
        saved = deepcopy(cfg)
        before = to_host(self.tb).copy()
        pdsch_tx(self.tb, cfg)
        self.assertEqual(cfg, saved)
        np.testing.assert_array_equal(to_host(self.tb), before)
        for tb in (self.tb.astype(xp.int8), self.tb[None]):
            with self.assertRaises(TypeError):
                pdsch_tx(tb, cfg)
        for tb in (self.tb[:-1], xp.tile(self.tb, 2)[::2]):
            with self.assertRaises(ValueError):
                pdsch_tx(tb, cfg)
        for key, value, error in [('nof_layers', 5, NotImplementedError),
                                  ('cdm_groups_without_data', 1, ValueError),
                                  ('direction', 'pusch', ValueError),
                                  ('ptrs', {}, NotImplementedError)]:
            bad = dict(cfg, nof_layers=4)
            bad[key] = value
            with self.assertRaises(error):
                pdsch_tx(self.tb, bad)
        for key, value in [('uci_harq_bits', 1), ('transform_precoding', True),
                           ('modulation', '16QAM'), ('new_data', False)]:
            bad = config('pusch')
            bad[key] = value
            with self.assertRaises(NotImplementedError):
                pusch_tx_offline(self.tb, bad)
        with self.assertRaises(ValueError):
            pusch_tx_offline(self.tb, config())
        SchConfig.from_dict(config()).validate()


class TestModem(unittest.TestCase):
    def test_qpsk_bridge_preserves_public_rounding(self):
        # 先除以 24 再乘 120 时，部分值并不落在直接乘 5 得到的中点上。
        centers = ((np.arange(-120, 120) + 0.5) / 5).astype(np.float32)
        neighbors = np.concatenate([centers.view(np.int32) + i for i in range(-12, 13)])
        axis = neighbors.view(np.float32) / np.float32(2 * np.sqrt(2))
        symbols = xp.asarray(axis.astype(np.complex64))
        noise = xp.ones(symbols.size, xp.float32)
        expected = modem.DemodulationMapper().demodulate_soft(
            symbols, noise, modem.ModulationScheme.QPSK)
        _, actual = modem.public_soft_demodulate(symbols, noise, 'QPSK')
        np.testing.assert_array_equal(to_host(actual), to_host(expected))

    def test_adapter_reuse_and_new_inputs(self):
        from unittest.mock import patch

        bits = xp.asarray([0, 1, 1, 0], xp.uint8)
        gold = xp.asarray([1, 1, 0, 0], xp.uint8)
        first = modem.scramble_bits(bits, gold)
        second = modem.scramble_bits(1 - bits, gold)
        np.testing.assert_array_equal(to_host(first), [1, 0, 1, 0])
        np.testing.assert_array_equal(to_host(second), [0, 1, 0, 1])
        # 即使已初始化，也必须逐块调用公共接口并传播异常。
        with patch.object(modem.Scrambler, 'scramble_bits', side_effect=RuntimeError('probe')):
            with self.assertRaisesRegex(RuntimeError, 'probe'):
                modem.scramble_bits(bits, gold)
        if GPU:
            owner = modem._mapper(modem.Scrambler)
            self.assertIs(owner, modem._mapper(modem.Scrambler))
            with xp.cuda.Stream(non_blocking=True) as other:
                alternate = modem._mapper(modem.Scrambler)
                self.assertIsNot(owner, alternate)
                self.assertIs(alternate, modem._mapper(modem.Scrambler))
                other.synchronize()
            self.assertIsNot(alternate, modem._mapper(modem.Scrambler))

    def test_scramble_flags_and_strided_llr(self):
        gold = xp.asarray([0, 0, 1, 0], xp.uint8)[::2]
        llr = xp.asarray([-120, 0, 120, 0], xp.int8)[::2]
        np.testing.assert_array_equal(to_host(modem.descramble_llr(llr, gold)), [-120, -120])
        for invalid in (-128, -121, 121, 127):
            llr[1] = invalid
            with self.assertRaisesRegex(ValueError, 'LLR'):
                modem.descramble_llr(llr, gold)
        with self.assertRaisesRegex(ValueError, 'gold'):
            modem.descramble_llr(llr, gold + xp.uint8(1))
        with self.assertRaisesRegex(ValueError, 'bits must'):
            modem.scramble_bits(xp.asarray([0, 255], xp.uint8), gold)

    def test_gold_boundaries(self):
        for init in (0, 1, 2**31 - 1, 0x12345678):
            for length in (0, 1, 31, 32, 33, 1023, 1024, 1025, 4097):
                np.testing.assert_array_equal(to_host(modem.gold_bits(init, length)), reference_gold(init, length))
        for init, length in ((-1, 2), (2**31, 1), (0, -1), (True, 1), (0, True)):
            with self.assertRaises(ValueError):
                modem.gold_bits(init, length)

    def test_gray_qam_average_power(self):
        for name, qm in [('QPSK', 2), ('16QAM', 4), ('64QAM', 6), ('256QAM', 8)]:
            labels = ((np.arange(2**qm)[:, None] >> np.arange(qm - 1, -1, -1)) & 1).astype(np.uint8)
            qam = to_host(modem.modulate(xp.asarray(labels.ravel()), name))
            self.assertEqual(np.unique(qam).size, 2**qm)
            self.assertAlmostEqual(float(np.mean(np.abs(qam)**2)), 1.0, places=6)
            if qm == 2:
                llr = modem.demap(xp.asarray(qam), 1.0, name)
                np.testing.assert_array_equal(to_host(modem.hard_bits(llr)), labels.ravel())

    def test_llr_quantization_and_bf16(self):
        # 按位核对两种尾数奇偶、半点两侧和 uint32 溢出。
        words = np.array([0, 0x3f807fff, 0x3f808000, 0x3f808001, 0x3f818000,
                          0xbf818000, 0xffffffff], dtype=np.uint32)
        rounded = modem.bf16_compatible(xp.asarray(words.view(np.float32)))
        np.testing.assert_array_equal(to_host(rounded).view(np.uint32),
                                      [0, 0x3f800000, 0x3f800000, 0x3f810000,
                                       0x3f820000, 0xbf820000, 0])
        symbols = xp.ones(4, xp.complex64)
        for bad in (np.nan, -1, -np.inf):
            with self.assertRaises(ValueError):
                modem.demap(symbols, bad, 'QPSK')
        values = xp.asarray([-np.inf, -24.0, -0.1, 0.0, 0.1, 24.0, np.inf], xp.float32)
        np.testing.assert_array_equal(to_host(modem.quantize_reference_llr(values, 'QPSK')),
                                      [-120, -120, -1, 0, 1, 120, 120])
        np.testing.assert_array_equal(to_host(modem.hard_bits(xp.asarray([-1, 0, 1], xp.int8))), [1, 1, 0])
        # 两个恰好居中值分别向偶数尾数舍入，兼顾不连续复数输入。
        raw = np.asarray([0x3f808000, 0x3f818000, 0xbf808000, 0xbf818000], np.uint32)
        rounded = modem.bf16_compatible(xp.asarray(raw.view(np.float32)))
        np.testing.assert_array_equal(to_host(rounded).view(np.uint32), [0x3f800000, 0x3f820000, 0xbf800000, 0xbf820000])
        complex_values = xp.asarray([1.003 + 2.009j, 3.01 + 4.02j, 5.03 + 6.04j], xp.complex64)[::2]
        self.assertEqual(modem.bf16_compatible(complex_values).shape, (2,))
        self.assertEqual(modem.bf16_compatible(complex_values).dtype, xp.complex64)

    def test_public_gold_never_swallows_errors(self):
        saved = modem._public_gold_bits
        calls = []
        def public(init, length):
            calls.append((init, length))
            return xp.zeros(length, xp.uint8)
        try:
            modem._public_gold_bits = public
            np.testing.assert_array_equal(to_host(modem.gold_bits(1, 3)), [0, 0, 0])
            self.assertEqual(calls, [(1, 3)])
            def broken(init, length):
                raise RuntimeError('public Gold failure')
            modem._public_gold_bits = broken
            with self.assertRaisesRegex(RuntimeError, 'public Gold failure'):
                modem.gold_bits(1, 3)
        finally:
            modem._public_gold_bits = saved


if __name__ == '__main__':
    unittest.main()
