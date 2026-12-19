# 9 号共享信道处理器

[任务 #11](https://github.com/Triwalt/srsran-cupy/issues/11) 的本地联调入口是 [verify.py](../../tests/channel_processors/verify.py)。在仓库根目录运行，依赖 NumPy，GPU 另需与 CUDA 匹配的 CuPy。无需安装本仓、pytest、下载向量或配置个人路径。验收前明确指定后端，强制 GPU 时设备不可用会报错。

```powershell
$env:SRSRAN_CUPY_BACKEND = 'numpy'
python -I -B tests/channel_processors/verify.py --output artifacts/group9-cpu
$env:SRSRAN_CUPY_BACKEND = 'cupy'
python -I -B tests/channel_processors/verify.py --output artifacts/group9-gpu
```

每次用新目录。退出码 0 表示全部断言、保存和重读通过。失败时保留已写文件，只有完成全部检查才写 summary.json。摘要包含后端和设备、源码与向量清单哈希、各例配置、误差、CRC/UCI 检查和 NPZ 的 SHA-256。每个 NPZ 以阶段名为键，可用 `np.load(path, allow_pickle=False)` 读取。51 例单独统计，另有 pdsch_loop、pusch_loop、cross_loop 三份归档，含 tx_、rx_ 阶段、原始 TB、时域 samples、还原网格和最终 TB。全套单测用 `python -B -m pytest -q tests/channel_processors`，主线 CPU 工作流通过全仓 pytest 收集测试。

## 1 号可直接调用的接口

从 `srsran_cupy.channel_processors` 导入下列函数。cfg 为普通字典，完整参数可取 summary.json 的 cases[i].config，或参考 [cross_configs](../../tests/channel_processors/verify.py) 的手写例子。调用前将输入放到公共 xp 后端，使用连续数组。

| 调用 | 输入 | 结果 |
|---|---|---|
| `pdsch_tx(tb, cfg)` | 打包 uint8[TBS/8]，MSB 在前 | grid 为 complex64[端口,14,12×网格 RB]，单码字 1–4 层 |
| `pusch_rx(grid, cfg)` | 同布局，1/2/4 个接收端口，单层 | tb_bytes、tb_crc_ok、逐位 uint8 的 harq/csi1/csi2 和 status |
| `pusch_tx_offline(tb, cfg)` | 单层 QPSK，无 UCI 和变换预编码 | 上行 grid，CDM2 导频幅度为 10^(3/20) |
| `pdsch_rx_offline(grid, cfg)` | 单层 QPSK 下行网格 | DMRS 估计均衡后返回 tb_bytes、tb_crc_ok |

四个入口另返回 stages 和 diagnostics。发端经历 TB CRC、分段、LDPC、速率匹配、加扰、调制、层与端口映射。收端按端口估计信道、合并均衡，必要时逆变换，解调解扰后分离 UCI 与 UL-SCH，再译码。LLR 正值倾向 0，有限 int8 范围 ±120。上行仅覆盖当前样本中的短控制字段组合，未实现通用 HARQ 进程管理。

数组由调用方持有，输入不原地修改。stages 中的输入或切片可能共享存储，需修改时先复制。载荷计算保留在所选后端。配置、边界检查、计数、噪声/SINR、CRC 和迭代状态等小量诊断会触发主机同步，完整数组只在测试对比和显式保存时传回。静态 LDPC 表和 CUDA 核复用，首次建表含同步。未验证多设备并发。权重按 [端口,层] 输入，仅支持正实数缩放的方形单位阵。传给 8 号前按 [层,端口] 转置，不取共轭。当前对角阵转置不改变数值。

## 验收口径

- [向量清单](../../tests/vectors/channel_processors.json) 固定上游 release_25_10 的两份头文件和两份原始归档。测试按角色和编号读取 183 个 .dat。处理器只接收输入与配置。编码基图及短低 PAPR 表沿用 release_24_10，见 [编码来源](../../src/srsran_cupy/channel_processors/_coding/NOTICE.md) 与 [_ul_front_dmrs.py](../../src/srsran_cupy/channel_processors/_ul_front_dmrs.py)。
- PDSCH 24 例检查所有端口的非零坐标、其余位置全零、原始和 BF16 兼容网格最大复误差严格小于 √2/256。归档向量统一显式用 I。该固定误差界属于原有回归。上游对归一化权重另有比较步骤，见下文。
- PUSCH 27 例保留原始输入，核对 TB 字节、CRC、HARQ-ACK、CSI1、CSI2 及状态。另用独立位运算复算 TB CRC。浮点估计和量化边缘允许出现后端舍入差别，最终比特仍要求精确相同。
- 两个同向闭环分别用下行 1、上行 0 的配置与新生成的载荷。第三个按任务单串接 PDSCH TX → 3 号 OFDM 调制 → 离线单位信道 → OFDM 解调 → PUSCH RX。两端共用时频分配、扰码和导频序列，单层 QPSK、无 UCI、无额外预留。直接传递时域样本，保留下行 0 dB 导频与上行 +3 dB 参考的差异。正实数缩放不改变 QPSK 象限。该人工用例只验证指定 1032 比特与 CRC，不能外推高阶 QAM 或真实上下行互通。

## release_25_10 处理器测试语义

选定后端后执行 `python -I -B tests/channel_processors/test_native_processors.py`。以下对照复用原有 51 个配置，不增加官方向量数量，也不改变 `verify.py` 的归档口径。

- [PDSCH 测试](https://github.com/srsran/srsRAN_Project/blob/release_25_10/tests/unittests/phy/upper/channel_processors/pdsch/pdsch_processor_vectortest.cpp) 使用默认 `make_identity` 约定，即 I/√L。24 个配置的端口数 P 等于层数 L。按[网格比较器](https://github.com/srsran/srsRAN_Project/blob/release_25_10/tests/unittests/phy/support/resource_grid_test_doubles.h)的顺序，先将发送网格按实部、虚部分别舍入到 BF16，再乘 √P，逐个非零位置检查复误差严格小于参考幅度的 1/128。√P 只用于比较，不能改写发送网格。若省略这一步，21 个多层例会出现预期的幅度差。另要求所有端口非零坐标精确一致。
- [PUSCH Zero 测试](https://github.com/srsran/srsRAN_Project/blob/release_25_10/tests/unittests/phy/upper/channel_processors/pusch/pusch_processor_vectortest.cpp) 复用 27 份接收配置。公共 `pusch_rx` 仍拒绝全零网格。私有 `_pusch_rx(..., allow_empty=True)` 仅对严格全零网格在前端按全部擦除处理，保留数据位与 Gold 序列，零 LLR 继续进入 UCI 解复用、短块检测及 UL-SCH 译码。前端 SINR 取负无穷，上游仅要求无穷。该值只用于内存对照，不导出到 JSON。TB CRC 应失败，存在的 HARQ-ACK 和 CSI1 应为 invalid 且比特全 1，缺席字段为空且 unknown。CSI2 同样检查是本仓补充。非空但没有导频能量的网格仍拒绝。

## 资源与波形

在已安装项目或已把 src 加到导入路径的环境中运行以下示例。

```python
from srsran_cupy.common.backend import xp
from srsran_cupy.channel_processors import OfflineSlot, plan_resources

cfg = dict(direction="pdsch", cp="normal", dmrs_type=1, modulation="QPSK",
           nof_layers=1, cdm_groups_without_data=2, grid_n_rb=26,
           bwp_start_rb=1, bwp_size_rb=25, rb_start=23, rb_count=2,
           start_symbol=2, nof_symbols=12, dmrs_symbols=[2])
plan = plan_resources(cfg)
assert plan.total_bits == 528  # 此例没有额外预留位置
grid = xp.zeros((1, 14, 312), dtype=xp.complex64)
grid[0, plan.data_l, plan.data_k] = 1j
trace = OfflineSlot(0, 26, 512).roundtrip(grid, slot_idx=10)
xp.testing.assert_allclose(trace.rx_grid, grid, rtol=1e-5, atol=1e-5)
```

配置字典来自主机。仅支持普通 CP、连续 PRB、type 1 DMRS、QPSK 至 256QAM。下行按 1–4 层依次分配 DMRS 端口，上行按单层计算，接收端口数不增加数据容量。rb_start 相对 BWP。可选 reserved 列表中的 rb_begin、rb_end 使用从 Point A 起算的绝对 RB，按 rb_stride 取左闭右开区间，symbols 和 re_offsets 指定符号及块内偏移。预留位置只影响数据。导频坐标表示实际导频位置，CDM 保留范围可大于导频占用范围。

坐标均为当前后端的 int32 数组。data_l 和 data_k 是一维配对坐标，先符号后子载波。dmrs_l 在各发送端口间共用，dmrs_k 每个发送端口一行。上行 total_bits 包含 UCI 资源，保留 DC 对应的位置。生成坐标时 nonzero 可能引起同步。

OfflineSlot(numerology, grid_n_rb, dft_size) 复用 3 号的两个 OFDM 实例，同一设备上串行调用。roundtrip 接收连续 complex64[P,14,12*grid_n_rb] 和从零起算的 slot_idx。发送端加一个时隙轴，接收端以 1/N 缩放并移除时隙轴。单位信道下 samples 为 complex64[P,T]。tx_grid 引用输入，samples 和 rx_grid 由调用者持有。trace.save(path) 显式拷回主机，写入新 NPZ，拒绝覆盖。

## 接入范围

[Issue #24](https://github.com/Triwalt/srsran-cupy/issues/24) 阶段 B 的两条同向链使用单层单端口 QPSK、无 UCI 和单位信道。下行取 pdsch_01 的 336 bit 配置，上行取 pusch_00 的 1032 bit 配置。每条链在发送端重新生成载荷，经 OFDM 时域往返后独立检查字节与 CRC。另列的 cross_loop 仅用于人工匹配的 QPSK 配置，不能推广到高阶跨向互通。

| 模块 | 9 号实际使用的结果 | 边界 |
|---|---|---|
| 2 | 加扰、星座映射、QPSK 软解调、解扰 | 传入 4 号 Gold。QPSK 另存解析 float32 LLR，量化半整数按原约定远离零舍入。高阶软解调仍在本地。 |
| 3 | 时隙 OFDM 调制、解调 | 仅在离线闭环调用。官方处理器向量以资源网格为界。 |
| 4 | Gold、DMRS 生成和参考信号映射 | DL 导频 0 dB，UL CDM2 为 +3 dB。 |
| 5 | 信道、噪声估计和均衡符号 | UL 的旧 LS、滤波及残差为审计独立重算，有额外开销。实际下游使用公共估计结果。 |
| 6 | 分段、LDPC 编译码、速率匹配与恢复 | 具体选择见下文。 |
| 7 | TB 与多码块 CRC 生成和校验 | 译码收敛与 CRC 分开判断。短块 UCI 保留本地实现。 |
| 8 | 层映射、预编码、上行逆变换预编码 | 发送权重限缩放单位阵，未验证跨模块 2×2 链路。 |

### 重现与判读

接收结果的逐码块诊断见 [RFC 0004 §3.1](../../rfcs/0004-channel-processors.md)。汇总前先检查 `syndrome_weight_available`。公共译码未收敛时 `syndrome_weight` 为 `None`。统一框架当前的 group9 源码指纹未覆盖 2、5、6、8 号，请同时保留 verify 生成的 summary.json 中的 hashes，其中包含整个 src/srsran_cupy 下的 Python 和 JSON 文件。

在仓库根目录选择后端后运行以下命令。第一项记录两条链的实际调用顺序，运行中禁用本地 LDPC 编码、速率匹配、批量恢复及译码。第二项是须单独执行的集成检查，含两向异常传播、受控翻转译码位、均衡输出擦除及矩阵方向。第三项使用统一框架，双后端需要可用的 GPU。

统一框架的两个同向 peer 测试保留历史载荷，另用 NumPy 的 `default_rng(seed).integers(256, size=字节数, dtype=np.uint8)` 依次生成 A（2401）和 B（2402）。每次检查原始字节及独立 CRC，并在 B 后逐字节检查 A 留存的阶段。另将 A 的有效译码结果重放给 B，要求验收器拒绝。独立审计输出包含 A、B 各自的输入 SHA-256 和调用记录。

```text
python -I -B tests/channel_processors/audit_siso.py
python -B -m pytest -q tests/integration/test_siso_public.py
python -B tools/run_tests.py --modules group9 --backend both --no-bench --check-stages
```

24 个官方下行全部走公共 6 号发送链，27 个上行全部走公共译码。其中 26 个使用公共反匹配。pusch_09 的三个码块存在重复观测绝对值和超过 120 的位置，先由本地按观测顺序做 ±120 饱和恢复。归档摘要中查看 coding、tx_coding 或 rx_coding 内的 ldpc_rate_dematch_path 和 ldpc_decode_path。固定观测 ±127、零信息、非零 RV 或受限缓冲区等输入按解码前的条件选择兼容路径，公共调用异常直接抛出，CRC 失败不切换译码器重试。

公共译码器采用 0.8 归一化、初始 ±64 限幅。原本地译码器采用 0.75 和浮点后验。人工噪声探针中，理想 ±80 LLR 加高斯噪声再取整、限幅至 ±120，A/G 为 336/510、σ=50 和 1032/3744、σ=70 或 90 时各观察到旧版 CRC 通过而公共版失败的样本。两路恢复值一致，单独调用公共译码器也复现了失败。有限样本无法估计整体误块率。

统一框架已注册 group9。跨模块源文件指纹依赖需与 1 号同步更新。每次反匹配按新数据处理，6 号内部仍可保留缓存。Orin NX 实测、长时间显存占用和并发仍需另验。

## 阶段 C · 双层 PDSCH 离线实验

在仓库根目录执行 `python -B -m pytest -q -s tests/integration/test_pdsch_mimo.py`。
分别设置 `SRSRAN_CUPY_BACKEND=numpy` 和 `SRSRAN_CUPY_BACKEND=cupy` 复测。

本例沿用 DL1 的资源几何，重新生成 42 字节载荷。每层使用 255 个数据 RE，
两层 QPSK 共 1020 个编码比特。每端口有 12 个 type-1 导频 RE。
这是自建闭环，不计入 51 条官方向量。公共 `pdsch_tx` 仍只接受缩放单位阵。

1. 私有 `dl._pdsch_tx_2x2` 对数据和同坐标的两层 DMRS 使用同一个
   `W=[[1,i],[1,-i]]/2`（端口 × 层），不再额外缩放或共轭。
2. 两端口经过 512 点 OFDM 调制，在时域左乘平坦信道
   `H=[[1,0.25i],[0.5,1]]`，解调缩放为 1/512。测试独立核对整个接收网格。
3. 私有 `_mimo_rx.receive` 的已知信道路径直接接收 `H @ W`。
   导频估计路径只得到接收网格和无线配置，测试移除了权重，也不传入真实信道。
   两路均使用 5 号 ZF 和 8 号解层，符号和等效方差按 RE 优先、层次之排列。
   未注入噪声，0.125 是接收端方差下限。
4. 检查 `channel_estimate`、`equalized_symbols`、`equalized_variance` 和
   `data_llr`，以相同 cbf16 输入的独立高精度参考核验求解误差，
   另报端到端符号偏差。逐位比较译码前硬判，逐字节核对 TB 并独立核对 CRC。
   交换估计层序、错误 RNTI、秩亏及 cbf16 舍入后秩亏均有反例。

本实验只覆盖指定的双层下行 QPSK 平坦信道，未覆盖双层 PUSCH、频率选择性信道或 Orin NX。
