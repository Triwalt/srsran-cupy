# 来源与替换边界

本包迁移自 `channel_processors_交付/src/rfai_sch/coding.py`、
`_coding_kernels.py` 和 `_coding_tables.json`。公共后端由 common.backend 选择。
主链调用 6 号 LDPC 及 7 号 CRC。保留本地 NumPy 和 CUDA 核以支持
固定观测、特殊缓冲区等兼容路径，详见 docs/modules/channel_processors.md。
公共反匹配输出为去除前 2Z 穿孔坐标的 int8[N]，保存阶段仍为
float32[N+2Z]，穿孔位置填零、filler 为 +127。公共译码失败时无法取得
非零校验行数，syndrome_weight 记为 None。仅本地译码路径使用
float64 后验和 float32 校验消息。

LDPC 静态表取自 srsRAN Project release_24_10：

- 上游提交：`9d5dd742a70e82c0813c34f57982f9507f1b6d5d`
- 文件：`lib/phy/upper/channel_coding/ldpc/ldpc_luts_impl.cpp`
- SHA-256：`77d58f45ffbf8723913d0c6378e473efb3b3a8524c0ffb10cfe389d30ef3bc83`
- Copyright 2021-2024 Software Radio Systems Limited
- 许可证：GNU Affero General Public License v3.0 or later，全文见本目录 LICENSE。

JSON 的 `_provenance` 完整保留原版权声明和变换过程；表是算法数据，不含测试载荷。
编码、分段、CRC 和速率匹配以该版本及 3GPP TS 38.212 为依据。
测试归档只用于离线断言，运行模块不读取归档或 oracle。
