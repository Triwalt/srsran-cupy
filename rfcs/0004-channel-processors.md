# RFC 0004 共享信道处理器与离线链路

- 状态：评审中（提请原作者及上下游确认），关联 [任务 #11](https://github.com/Triwalt/srsran-cupy/issues/11) 与 [联调讨论 #24](https://github.com/Triwalt/srsran-cupy/issues/24)
- 9 号起草，供 1–9 号接口负责人评审，整体联调由 1 号协调
- 创建于 2026-12-15

## 1. 动机

资源分配、导频功率、控制信息和预编码约定会影响链路两端。统一入口要能分开验证下行发射、上行接收和 OFDM 环回，保留定位差异所需的原始数组。

## 2. 拟议接口

- 调用方在导入前选择公共后端。处理器使用[模块说明](../docs/modules/channel_processors.md)中的四个函数，配置和结果字段见 [api.py](../src/srsran_cupy/channel_processors/api.py)、[ul.py](../src/srsran_cupy/channel_processors/ul.py)。字典承载完整链路配置，SchConfig 只验证基础单层字段。接口返回的 stages 不复用为下一次调用的输出缓存。
- 共享网格为 complex64[P,14,K]，K 从 Point A 起算。3 号 OFDM 是网格和波形之间唯一的转换边界。收端补一次 1/N。端口数不改变上行码字长度。
- TB 在入口和出口按 MSB 在前打包。编码、调制和短块输出按位用 uint8。LLR 正值倾向 0，零表示未知。量化限幅 ±120，编码适配层另识别固定 ±127。CRC 生成按名称选择 CRC16、CRC24A、CRC24B。
- 上行先均衡、解调、解扰，再解复用。小 ACK 穿孔保留 UL-SCH 位置并把对应 LLR 清零。TB 校验和各控制字段状态分别上报。上层应同时核对 CRC 和预期比特。

## 3. 对照 srsRAN

以 release_25_10 的 tests/unittests/phy/upper/channel_processors/{pdsch,pusch} 中 processor 声明和原始归档为输入，路径与哈希见[清单](../tests/vectors/channel_processors.json)。每个下行例有打包 TB 和目标网格，上行例有输入网格、TB、HARQ、CSI1、CSI2。网格每记录 12 字节，依次为端口 u8、符号 u8、子载波小端 u16 和小端 complex64。空位置补零，重复坐标或非法记录直接报错。

lib/ran/precoding/precoding_codebooks.cpp 的 make_identity(L) 约定为 I/√L。保留该默认值。归档回放在配置中统一显式提供 I，按每端口幅度核验。两者多层时不同，禁止根据输出拟合增益。当前只处理方形缩放单位阵。

### 3.1 接收诊断字段（提案，关联 [#24](https://github.com/Triwalt/srsran-cupy/issues/24)）

两个接收入口均在 `result.diagnostics["coding"]["codeblocks"]` 返回逐码块记录。请 1、6、9 号共同确认以下约定。

| 译码路径 | parity_ok | syndrome_weight_available | syndrome_weight |
|---|---|---|---|
| 6 号公共译码已收敛 | true | true | 0 |
| 6 号公共译码未收敛 | false | false | None（JSON null） |
| 9 号兼容译码 | 由实际校验确定 | true | 非负整数 |

原来按整数汇总 `syndrome_weight` 的调用方应先检查可用性标志，单独统计缺失项。公共译码器只报告收敛状态，未提供失败时的非零校验行数，不能将缺失计为 0。链路验收仍须分别检查 TB 字节和 `tb_crc_ok`。

## 4. 验收

[向量测试](../tests/channel_processors/test_processor_vectors.py) 直接运行或由 pytest 收集。下行 24 例要求支撑集一致，原始和 BF16 兼容网格最大复误差均严格小于 √2/256。上行 27 例按字节和逐位核对 TB、控制字段及状态，另独立复算 CRC。无噪声测试要求原始 TB 完全恢复，并核对附加的 CRC 比特。另测改变 TB 不改变导频、错误 RNTI 不能通过 CRC。保存方式和复跑命令见模块说明。

## 5. 备选方案

若只做同向环回，可以保留各方向完整的导频功率约定，但无法检查任务单指定的跨向调用。因此补充一例人工对齐资源的跨向 QPSK 环回，分别报告结果。上行参考导频较下行高 3 dB，此时星座幅度有系统差异，不能推广到高阶 QAM。

## 6. 已知边界和待决事项

[注册清单](../tools/modules.json)已登记 `group9`。现有 86 项/端覆盖与 [Gold、CRC 和短 UCI 对照](../tests/integration/test_processor_bridges.py)不等于所有阶段使用了公共模块。3 号 OFDM、4 号 Gold 和 7 号 CRC 生成已有接入；短 UCI 输出对照不代表已替换内部译码器。日常回归不含阶段落盘重读。

| 待评审 | 建议及验证方式 |
|---|---|
| 1、9 号：处理器与缓存边界 | 保留四个函数签名；记录哪些 stage 是视图、哪些独立持有，用连续两次调用检查生命周期。按 [RFC 0005](0005-public-chain-acceptance.md) 分开记录正确性、整链常驻内存和同步开销。 |
| 2、4、5、6、7、8、9 号：替换顺序 | 先用固定输入逐阶段比较，再切公共实现。旧权重参数是 `[P,L]`，建议由边界适配到 `[L,P]`；非对角权重未支持前须明确拒绝，不能按对角权重验收。 |
| 1、9 号：跨向范围 | 建议只保留当前人工对齐的 QPSK 回归。高阶 QAM 若另立目标，先明确导频功率与资源条件；本次不以跨向通用互通为承诺。 |
