"""逐例收集官方向量。主线直接执行此脚本，迁移分支可用 pytest。"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify import COUNTS, official, loopback
from audit_siso import audit, reject_replay
from fixtures9 import fixture
from srsran_cupy.common.backend import xp
from srsran_cupy import channel_processors as sch


class TestProcessors(unittest.TestCase):
    def test_cross_direction_identity_channel(self):
        loopback("cross")

    def test_changed_payload_keeps_pilots(self):
        cfg, tb, _ = fixture("pdsch", 1)
        plan = sch.plan_resources(cfg)
        changed = tb.copy()
        changed[0] ^= 128
        before = sch.pdsch_tx(xp.asarray(tb.copy()), cfg).grid
        after = sch.pdsch_tx(xp.asarray(changed), cfg).grid
        xp.testing.assert_array_equal(
            before[:, plan.dmrs_l, plan.dmrs_k[0]], after[:, plan.dmrs_l, plan.dmrs_k[0]]
        )
        self.assertTrue(
            bool(xp.any(before[:, plan.data_l, plan.data_k] != after[:, plan.data_l, plan.data_k]))
        )

    def test_wrong_rnti_fails_crc(self):
        cfg, grid, _ = fixture("pusch", 0)
        cfg["rnti"] ^= 1
        self.assertFalse(sch.pusch_rx(xp.asarray(grid), cfg).tb_crc_ok)

    def test_pdsch_peer(self):
        loopback("pdsch")
        audit("pdsch")
        reject_replay("pdsch")

    def test_pusch_peer(self):
        loopback("pusch")
        audit("pusch")
        reject_replay("pusch")


def vector_test(direction, index):
    def run(self):
        official(direction, index)

    return run


for channel, count in COUNTS.items():
    for i in range(count):
        setattr(TestProcessors, f"test_{channel}_{i:02d}", vector_test(channel, i))


if __name__ == "__main__":
    unittest.main()
