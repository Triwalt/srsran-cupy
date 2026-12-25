# 统一验证框架

从公共仓库根目录运行。依赖见 [README](../README.md)，公共环境用 Python 3.10。运行前激活对应环境。根目录有 `.venv/bin/activate` 时 worker 会再次激活它以保留设备库设置。板上使用经过验证的 Jetson 官方配套 CUDA 12.6 虚拟环境，源码另行干净检出。实际依赖、库来源与预验流程见 [Orin CI 运行环境基线](../docs/ci-self-hosted-setup.md#orin-运行环境基线)。无需成员个人目录。

```bash
SRSRAN_CUPY_BACKEND=numpy python -m pytest -q -ra -m 'not gpu'
python -B tools/run_tests.py --backend numpy --no-bench
python -B tools/run_tests.py --check-registry --backend both
python -B tools/run_tests.py --backend both --no-bench
python -B tools/run_tests.py --modules group2 --backend both --no-bench
python -B tools/run_tests.py --modules group5 --backend both --no-bench
python -B tools/run_tests.py --modules group8 --backend numpy --no-bench
python -B tools/run_tests.py --modules group9 --backend both --no-bench --check-stages
SRSRAN_CUPY_BACKEND=cupy python -m pytest -q -ra -m 'not cpu' tests/common tests/integration tools/tests
python -B tools/run_tests.py --modules group4 --backend both --no-cpp
SRSRAN_UPSTREAM_ROOT="$UPSTREAM" python -B tools/run_tests.py --modules group3 --backend both --warmup 20 --repeats 100
```

最后一行需先将 UPSTREAM 设为 release_25_10 源码根目录。按环境逐条选用命令。`--backend` 取 numpy、cupy、both（默认）。`--modules` 省略时运行所有已注册模块，按[清单](modules.json)顺序及所选后端启动独立 worker。公共测试、框架自测和[跨模块联调](../tests/integration)在全仓 pytest 中另跑。`--no-bench` 只做正确性，`--no-cpp` 只关闭原生对照。未指定上游目录时，基本计时不依赖编译环境。

## 怎样查失败

- 首看 `artifacts/<运行号>/report.md` 的总判定和 `summary.csv`。退出码 0 表示所选检查通过，1 表示有失败，2 表示参数错误。显式请求 CuPy 先验证 GPU 数组平方与回读，检查公共后端和模块实际导入路径。保留失败输出并继续其他模块。
- 打开 `groupN/groupN-verification.log`、收集清单和各端 JSON。单端无 C++ 的详情位于 `results.json`，多端或带 C++ 时该文件为对照摘要，详情为 `numpy.json`、`cupy.json`、`cpp.json`。`framework.json` 保存框架文件指纹。各端记录运行选项、设备、Git 提交、源码、公共依赖、向量和实际输入指纹。
- [选择规则](pytest_gate.py)先独立收集，再在 worker 内运行 pytest。按 `coverage/<目录>-<后端>.json` 逐项核对核心用例，按模块核对循环体内执行的数据。空收集、实际设备不符、用例丢失或重复、失败、跳过、预期失败均不能通过。`-m "not gpu"` 与 `-m "not cpu"` 互补，公用项参与两端。禁用外部插件自动加载。

### 核心覆盖与新增测试

版本 2 按模块、后端分别维护已评审的最低覆盖。已注册目录里新增的 pytest 用例按原标记自动参加对应后端的收集、执行与计数。新增用例的失败、跳过、预期失败或意外通过均使任务失败。删除、改名或换掉核心 ID，即使总数增加也会失败。新增项在评审加入核心清单后才受持续保留约束。未注册目录仍需按下文显式接入。

每端全仓和模块分开收集。模块在执行前冻结本次完整 ID 列表，逐项比较实际选中与执行的 ID 和顺序。完整 CI 还将每组 ID 与全仓预收集中的对应目录逐项比较。只有核心用例的参数、属性和标准输出可用于适配器的原始向量及内部循环验收。所有用例都进入通过数和总数。

[NumPy 公共核心](coverage/common-numpy.json)与[CuPy 公共核心](coverage/common-cupy.json)首批各 6 项，覆盖后端选择、NumPy 导入隔离、枚举和整数参数名、显式 ID 与无关枚举。按 `tests/common/` 目录收集，公共项两端都跑，带 CPU 或 GPU 标记的新增项只参加对应后端。公共测试只在全仓计一次，不注册独立模块，公开摘要仍为全仓和八组各两行。`tools/tests/` 继续参与全仓对账，本次不为它建立长期清单。

私有 `pytest-<后端>.json` 中的 `common` 记录核心数、新增 ID 和总数。`common_source` 记录公共测试 Python 文件、`tests/conftest.py` 和本端清单的文件哈希与整体 SHA-256。文件指纹可追溯同名用例的内容变化，断言是否弱化仍需审查。提升核心时按后端核对完整 ID，保留原项，排序去重，并同步审阅 [registry.py](registry.py) 中以换行连接 ID 后计算的 SHA-256 及自测。主机另行按 Git 历史校验，见[部署说明](../docs/ci-self-hosted-setup.md)。

[NumPy 联调核心](coverage/integration-numpy.json)与[CuPy 联调核心](coverage/integration-cupy.json)各含 86 项，保留原 35 项、37 项同向 SISO 和 12 项双层 PDSCH，新增上下行 [test_waveform_siso](../tests/integration/test_waveform_link.py) 两项。两项均检查延迟 1 个样点时收发波形不同，且解调器实际输入逐值等于 `rx_samples`。两端预检核对完整 ID 清单的 SHA-256，提升核心时同步更新 registry.py 和联调自测。按 `tests/integration/` 目录选取完整 node ID，包含参数化拓扑、算法、调制方式及无联调标记的判据自测。各模块的 `source.files` 和 `source.sha256` 包含本组声明的联调文件内容。即使多个组引用同一文件，用例也只在全仓计一次。`pytest-<后端>.json` 的 `integration` 记录核心数、新增 ID 与总数。评审提升核心时要核对两端清单及对应指纹，保留历史 ID。未经评审的新增项只影响当次覆盖。

Python 3.11 起，`IntEnum` 的默认字符串变为整数。[公共 pytest 配置](../tests/conftest.py)为 2 号的 `ModulationScheme` 和 6 号的 `BaseGraph` 保留 Python 3.10 的自动参数名，例如 `ModulationScheme.PI_2_BPSK` 和 `BaseGraph.BG1`。显式 ID 优先，其他枚举及普通整数沿用 pytest 默认规则。收集和执行均按完整 ID 精确核对。

模块 JSON 的 `tests.core` 是核心数量，`tests.added` 列出新增 ID，`tests.selected` 与 `tests.executed_ids` 分别记录选中与实际执行 ID。CSV 和 Markdown 报告列明新增数量，Orin 公开摘要只发布计数。下表列核心数。2 号核心已包含 #22 的 4 项 Gold 非法配置、3 项全长扰码与 2 项 LLR 半整数远离零量化，CuPy 另含 3 项缓冲区复用。两项量化用例均已随 [#49](https://github.com/Triwalt/srsran-cupy/issues/49) 对齐 RFC 0001-D2 的 float32 先除后乘与半整数远离零规则，其中原名 `test_llr_quantization_rounds_half_to_even_pending_issue1_q3` 仅为满足 Orin 历史核心 ID 单调递增兼容而保留，执行独立的正负半整数与相邻 float32 边界回归。

| 模块 | 核心 NumPy / CuPy | 另核对的内部覆盖 | 计时 |
|---|---|---|---|
| group2 | 1,683 / 1,692 | 10 组调制及同输入 ci8 重建、12 组软硬解调、48 项异常边界，CuPy 另有 6 项 GPU 核对照 | 30 项，调制、软解调、扰码解扰、比特打包解包与 EVM |
| group3 | 53 / 55 | 调制和解调各 25 组，按原编号、长度及误差判据 | 单端口两档 FFT 共 4 项，A/B 套件单独运行 |
| group4 | 748 / 514 | 458 DMRS、118 低 PAPR、60 Gold，检查集合及信道计数 | 9 项，PBCH、低 PAPR、Gold |
| group5 | 137 / 137 | 72 组均衡符号与噪声数值对照、54 组不支持配置的拒绝断言、9 项功能和边界、2 项估计闭环 | 3 项，含插值的信道估计、ZF 与 MMSE |
| group6 | 366 / 366 | Encoder 1020 消息、Segmenter TX/RX 各 11、Rate matcher 75 次输入、Decoder 4400 次及边界 204 次 | 6 项，编码/匹配/译码的单条与批量 |
| group7 | 13 / 14 | 9 个 unittest 方法中的 458 次循环与输入摘要，另加公共调用、3 项分段和 1 项 GPU 缓存测试 | 16 项 UCI 编码与译码 |
| group8 | 53 / 53 | 1,001 份文件，53 组变换、288 组 TPMI 和 576 次秩检查、70 组解调输入、45 组参考 ZF、12 项 2×2 | 5 项，层映射与逆映射、预编码、DFT 与逆变换 |
| group9 | 86 / 86 | PDSCH 24、PUSCH 27、两个同向闭环和一个人工跨向闭环 | 4 项，PDSCH 与 PUSCH 各测网格发送和接收 |

3 号的 [NumPy](coverage/lower_phy-numpy.json) 和 [CuPy](coverage/lower_phy-cupy.json) 核心均包含 [时域信道测试](../tests/lower_phy/test_channel.py) 的 38 项确定性用例和 1 项禁止引入 cuBLAS 调用的源码检查。CuPy 另有 2 项 OFDM 专项，检查预热后的查表上传和流间工作区隔离。

2 号的[适配器](adapters/modulation.py)将 80 个实际 `case` 参数与用例 ID 一一对应，按两份官方参数头核对编号、符号数、调制方式和每符号比特数，复核两份归档内 68 个文件的名称和长度。调制符号逐字节比较，ci8 重建最大绝对误差小于 `1e-5`，软比特和两种硬判决均要求零差异。NumPy 路径直接使用 4 号 Gold，来源指纹包含 4 号实现。

[2、4、5、8 号联调](../tests/integration/test_modulation_link.py)由全仓 pytest 另跑。六种调制方式各用两层、每层 257 个符号。4 号输出扰码比特，2 号打包、调制，8 号映射，经过已知对角信道和 5 号 ZF 均衡后，按解层顺序将符号和逐层噪声方差送回 2 号软解调与解扰。核对设备、MSB 位序、LLR 符号和有限范围、恢复的每个比特。这里没有叠加随机噪声，两个增益对应不同均衡后方差，单独核对交织顺序。信道估计由下一组联调覆盖。

5 号的 [适配器](adapters/channel_estimation.py) 从实际 pytest 参数读取 `case_def`，核对官方编号、配置、数值与拒绝用例的分配，以及归档内 504 个文件的名称和长度。定义指纹取自 release_25_10 的 `channel_equalizer_test_data.h`，按 RE 数、层数、接收端口数、噪声方差、缩放、算法、文件编号组成元组，噪声方差和缩放用浮点数。将元组排序后以紧凑 JSON 编码，计算 SHA-256。原均衡测试沿用符号 1/16、噪声 1/64 的误差上限。估计器的两项闭环独立于均衡向量，官方估计器向量待补充。

[5、8 号联调](../tests/integration/test_precoding_equalization.py)由全仓 pytest 执行，含 12 项链路用例和 1 项判据自测，均不计入单组调度。按[接口讨论](https://github.com/Triwalt/srsran-cupy/issues/1#issuecomment-7757545047)区分空间层数 L、发送端口 P 和接收端口 Rx。

| (L, P, Rx) | 均衡算法 | 每端用例数 |
|---|---|---:|
| (1,1,1)、(1,1,2)、(1,2,1)、(1,4,2) | ZF、MMSE | 8 |
| (2,2,2)、(2,4,2)、(2,2,4)、(2,4,4) | ZF | 4 |

8 号完成层映射和复权重预编码。以 `W[L,P]` 的普通转置计算参考端口符号 `Y = W.T @ X`。将实际端口输出送入 `H_ch[Rx,P]`，5 号从接收网格和 DMRS 估计满列秩的 `H_eff = H_ch @ W.T`，均衡后交回 8 号解层映射。双层只支持 ZF。单层两种算法按公共接口的单位增益符号核验。

分别检查整网格和乱序非连续 RE，核对设备、类型、轴序、逐层符号和解映射后的码字。无加性噪声，配置噪声下限 0.125，按等效矩阵伪逆的各行模平方和独立核验输出噪声方差。方差相对误差上限保持 `1e-6`。层序、码字重排和选取的 RE 与整网格对应值必须逐点相等。

### 无噪声联调的误差分项（待评审）

本节对应 [RFC 0005 的分项提案](https://github.com/Triwalt/srsran-cupy/blob/5aa7fd651bb134977804cf1a6297a4401922edc4/rfcs/0005-public-chain-acceptance.md#L69-L83)。适用范围为上表的固定无噪声网格与[已知信道反例](../tests/integration/test_equalizer_boundaries.py)。发射缩放为 1，各接收端口噪声方差参数均为 1/8。单层 ZF、单层单位增益 MMSE 和双层 ZF 在本组约定下使用相同的左逆参考。加噪、逐 RE 变化及 9 号实际装配、TB/CRC 另验。以下检查不改变原向量或模块精度要求。

每个 RE 保留发送符号 x、真实等效信道 H、接收 y、估计 Ĥ。均衡器原样接收 Ĥ 和 y。在实际计算结束后，参考端按 float32 分量的指数确定 bfloat16 间距，以最近偶数舍入独立重建 Hq 和 yq，并逐值核对公开转换函数。这里没有读取均衡器内部缓存。原 12 条链路输入应可精确表示，再量化增量必须为零。另用非零量化误差样本区分参考输入。

1. **信道估计**　逐复系数检查 `|Ĥ−H| ≤ 4 eps32`。分别报告 DMRS 符号 2、11 的偶数子载波与其余插值位置的最大误差。
2. **同输入求解与方差**　分别对 H、Ĥ、Hq 用 complex128 SVD。要求有限且 `σmin > max(Rx,L) eps64 σmax`。以 `R(A,b) = A⁺ b` 记参考解。逐层对照 `S = R(Hq,yq)`，绝对误差不超过 `1e-6`。噪声参考为 Hq 伪逆各行模平方和乘 1/8，相对误差不超过 `1e-6`。原网格还保留真实 H 的方差检查、原 2×2 解析式和下面更严格的逐符号要求。
3. **估计与量化传播**　固定 y，分报 `D = R(Ĥ,y) − R(H,y)`、`Q = S − R(Ĥ,y)`。满列秩且 y = Hx 时，利用 Ĥ⁺Ĥ = I 得 `D = −Ĥ⁺(Ĥ−H)x`。因此 `输出 − x = (输出 − S) + Q + D`。原网格另验 R(H,y) 对 x、D 的两种算法和 `S − x − D` 的残差。
4. **恢复**　原网格整组和乱序 RE 同时核对 `|输出 − S| ≤ B` 和 `|输出 − x| ≤ |D| + B`。记录误差最大的层和 RE，复整数星座的最近点判错数须为零。六种调制闭环另按实际比特判定。以往 `rtol=0, atol=1e-6` 对发送符号的超限数量和峰值继续输出，超限必须随结果报告。

对原 12 条链路，取 `u = eps / 2`、`n = 8 (Rx + L + 2)`、`γₙ = n u64 / (1 − n u64)`。短复内积按每项最多 8 次实运算计，给求解和独立参考各计一份。固定双精度余量为 `a = 2 γₙ max(1, ‖x‖₂)`，上述三种参考残差均须不超过 a。complex64 每分量最近舍入一次，按三角不等式取 `B = a + u32 (|S| + a)`。这是指定输入的回归要求，未假定它对所有求解器或病态信道成立。

**条件数仅作诊断**　正规方程的条件数为 κ₂(Ĥ)²。早期开发版曾以 `a κ₂(Ĥ)²` 替代 a。该一阶估算未获评审，本版只输出 κ 和旧预算超限数。因 κ ≥ 1，固定要求不会比该提案更宽。双层四发两收场景 κ 约 6.687，不能代替强病态反例。

两端核心清单均保留原 27 项，并纳入 8 项均衡边界用例。已知非对角正常信道须恢复符号。病态样本 `H = [[1,1],[0,2⁻¹²]]` 在精确信道下须恢复，若估计左下元素变为 2⁻²²，两层解将分别偏离 `±x₀/1023`，即使同输入求解通过也须检出恢复超限。量化样本取 `H = 1 + 2⁻⁸`、`x = 1.5 + 0.5j`，预期 Q 为 2⁻⁷。错误层序、交换方差和误用量化前参考均须被拒绝。原始秩亏、量化后秩亏、非有限信道及非正方差样本须输出零符号与正无穷方差，不能按正常解验收。非有限接收值不进入双精度参考。

```bash
SRSRAN_CUPY_BACKEND=numpy python -B -m pytest -q -s tests/integration
SRSRAN_CUPY_BACKEND=cupy python -B -m pytest -q -s tests/integration
```

### 9 号处理器与同向 SISO

9 号的 `source` 指纹包括 2 至 8 号的运行源码与 JSON 表。7 号公共编码单独排除 6 号 LDPC 子包，因此两个依赖都需声明。8 组共享的 [同向 SISO 联调](../tests/integration/test_siso_public.py) 由全仓按目录收集，每个后端只执行一次。这 37 项和 12 项双层 PDSCH 联调均按完整 ID 长期保留。单跑 9 号模块不覆盖这批联调负例。

PDSCH 1 和 PUSCH 0 分别覆盖两条单层 QPSK 同向闭环。核对公共调用、不同载荷连续执行、TB 和独立 CRC，并验证异常传播、译码位翻转、均衡输出擦除及错误 RNTI。公共译码未收敛时，先读 `syndrome_weight_available`，不可将未知的 `syndrome_weight` 计为零。逐例按处理器诊断区分公共译码、公共反匹配和兼容路径。无噪声闭环通过不能外推到加噪译码。

9 号注册首验与 Orin 专项都要执行 `--check-stages`。每端由原始 `verify.py` 落盘并重读 2,939 个官方阶段数组及三个闭环，逐一核对形状、类型、字节与文件哈希。日常回归执行 86 项核心及本次收集的全部新增项，阶段重读标为 `not_run`，不能用过去的首验替代本次重读。8 号所用 ZF 是组内参考，9 号只有部分调用使用其他公共模块。真实跨组结论只覆盖实际直接调用的接口。

## 计时、传输和资源

[计时器](benchmark.py)预置输入，默认预热 5 次、计时 20 次，GPU 每次调用前后同步当前流。记录整次调用的墙钟毫秒中位数及每个样本。计入函数内部的分配、拷贝和同步，外部准备、摘要计算、参考输出回传与校验在计时外。原作者独立脚本的含回传均值单列。`comparison.csv` 按用例、操作、批量、形状、类型和输入 SHA-256 配对，`speedup` 为 NumPy / CuPy。大于 1 表示 GPU 延迟较低。一次批处理视为一次调用，避免按单条重复折算。CPU 和 GPU 同机、同输入、同工作量比较，频率、负载与预热仍可影响结果。

- OFDM 的独立回环使用种子 3003、μ=1、普通 CP、3.5 GHz、时隙 0。计时解调读取官方波形 6、9，避免调制误差带入。CUDA Graph 及批量结果另见 [原套件](../bench/verify.py)。
- 八组每端共 77 项（2 号 30、3 号 4、4 号 9、5 号 3、6 号 6、7 号 16、8 号 5、9 号 4）。OFDM、序列和 UCI 中的 29 项支持 C++ 对照。单端和双端运行均可查看 `latency.csv`，列出通过的 Python 后端各项样本数、中位数、P95、P99 和最大值。上分位取升序第 ceil(pN) 项，短测不能用于尾延迟验收。
- 2 号沿用 [#60](https://github.com/Triwalt/srsran-cupy/pull/60) 的 30 项：5 种调制在 N=2880、27648 下的调制与软解调，L=2880、16384 的加扰与软解扰，L=11520、165888 的比特打包与解包，以及 64QAM N=2880、256QAM N=27648 的 EVM。输入由固定种子在主机生成，计时前做闭环或自逆核对，采样期间不逐次校验输出。软解调和 EVM 的报告摘要只含首个输入 `rx_symbols`，未计入 `noise_vars` 和 `soft_bits`。EVM 计时包含 `calculate` 内 `.item()` 的主机读回及外层 `xp.asarray` 重新上传，不能视为纯设备计算。5 号使用 4 RB 恒定单径和两处 DMRS，均衡使用预置真值。8 号采用双层双端口及独立 100 RB 变换。9 号使用 PDSCH 1 和 PUSCH 0 配置、自建 TB 和发送网格，逐次核对接收 TB 与 CRC。网格收发不含 OFDM，波形与负载另见[整链专项](../bench/channel_processors/README.md)。各项可包含其他组调用，不能累加或直接折算为整链占比。
- 统一用例返回 `(输入, 调用)`，可追加在每次采样结束后执行的输出校验函数。多数组输入用元组，按顺序将每个数组的形状、类型和内容纳入同一摘要，报告中的形状和类型描述首个数组。原生对照仍使用单输入协议。
- `pool_peak_bytes` 为正确性期间 CuPy MemoryHook 跟踪的池在用峰值，计时前移除钩子。`pool_after_tests`、`pool_after_bench` 是结束时点在用和预留快照，不含驱动上下文、非池分配或其他进程。CPU 留空。2 GB 为全链路常驻设计目标，单进程结果不能证明整链路符合预算。成员维护私有缓存，1 号协调生命周期。

## C++ 补充对照

上游目录只读。工具链 g++，GNU++17、O3、NDEBUG，Orin 使用 mcpu=native，x86 使用 march=native。构建缓存位于 `artifacts/.cpp`，按架构、编译器、参数、源码和适配器指纹区分。指定上游并启动已支持对照后，若构建、参考校验或输入配对失败，则不能发布三方结果。

- **序列** 仅对照 4 项 Gold、4 项低 PAPR 和 1 项 PBCH 生成并映射。
- **OFDM** 调用官方时隙调制、解调、generic DFT 和资源栅格实现。调制输入按 cbf16 精度就近舍入，再以 complex64 交换。C++ 内部资源栅格使用 cbf16，Python 使用 complex64。C++ 计时前检查输出长度，最大绝对误差上限为参考峰值的 1/4096（调制）或 1/128（解调输出有 cbf16 量化），下限 1e-6。此处仅检查计时的有效性，原项目验收阈值保持不变。
- **UCI** A=11 直接调用官方短块编码器。A=20、360、1013 的发送由 1 号用官方 CRC、Polar 分配、编码和速率匹配组件组合，包含分段和填充。接收直接调用官方 UCI 译码器。检查编码或译码结果逐比特一致，译码还检查有效标志。C++ 单线程依次处理完整批次，Python 使用原批量接口。
- **计时边界** 第一个 Python 后端在计时外保存本次实际输入和参考输出，C++ 读取相同的二进制数据。首次调用的结果由 Python 先核验，成功后才通知同一个 C++ 进程预热和计时。临时数据在本组结束后清理。C++ 使用 `std::chrono::steady_clock`，不计入构建、进程启动、文件读写、工厂或对象初始化、外部缓冲区准备和校验。计时保留各自接口内部的分配开销。三方比较反映这些调用方式下的延迟，不能独立归因于语言或硬件。

## 数据复核和新模块注册

[注册表](registry.py)隔离目录，`tests/vectors/<测试目录>.json` 记录原路径、目标、字节数与原始 SHA-256。按目录闭集核对，无网络也可运行。3 号沿用仓库原始文件。其余模块可在配齐相同版本数据后于独立检出重建，使用事先准备的路径变量。VECTORS 是完整外层包，SOURCE_ZIP 是同版源码压缩包。UPSTREAM 为解压后的同版源码目录。下载链接、原文件与重建结果的对应关系见[数据来源](../docs/vectors.md)。提取器只用于复核，外层文件校验与内层文件校验分别记录。先检查 `artifacts/rebuild` 目标为空。

```bash
python tools/vectors/sequences/extract_dmrs_vectors.py --archive "$VECTORS" --source-archive "$SOURCE_ZIP"
python tools/vectors/sequences/extract_official_vectors.py --archive "$VECTORS" --source-archive "$SOURCE_ZIP"
python tools/vectors/channel_coding/import_upstream_vectors.py "$UPSTREAM" "$VECTORS"
mkdir -p artifacts/rebuild/channel_coding
python tools/vectors/channel_coding/generate_polar_reference.py "$UPSTREAM"
```

### 接入步骤

1. 按[交付规范](../docs/srsran-cupy项目结构与交付规范-v0.7.md)提交模块代码、原始测试和依据。`modules.json` 版本 2 只接受 `group2` 至 `group9`。代码先到时，在 `pytest_only` 写入键和 `{"folder":"modulation","package":"modulation"}` 这样的路径信息。仅在目录实际交付时声明。全仓每端必须有选中项且零跳过。待注册模块单列，不能通过 `--modules` 调度或计入框架通过。
2. 正式接入时移入 `registered`。`package` 相对 `srsran_cupy`，末段为 `folder`。`entries` 是从包导出的可调用对象，`dependencies` 记录直接使用的已注册公共模块，`integration` 对应 `tests/integration/<名称>.py`。模块文档 `docs/modules/<folder>.md` 说明轴序、位序、dtype、实际设备、缓存生命周期、同步与传输边界。调度器不替成员改算法、转换错误输出或放宽原断言。
3. `vectors` 指向 `tests/vectors/` 下互不重叠的目录。核对旁表、测试文件和数据来源，再分别在两个全新进程按原标记收集 `tests/<folder>/`。先检查原始 node ID 无重复，按字典序将 JSON 数组提交到 `tools/coverage/<folder>-{numpy,cupy}.json`。首次注册审查全部 ID。后续增加核心用例须同步复核适配器，不得用本轮输出覆盖清单或移除原核心。`tools/adapters/<folder>.py` 的 `check(audit, result)` 复核实际运行的内部循环、参数与输入，并记录到 `tests.coverage`。
4. `operations` 为独立性能操作数，0 表示尚无统一计时。非零需提供 `bench/<folder>/cases.py` 的 `workloads(xp)`。仅具备同输入、同工作量、同计时边界和输出验证的原生入口才能设 `cpp=true`，同时维护 `cpp_runner.SOURCES` 与 `cpp/<group>/main.cpp`。`unavailable` 表示尚无能力，`not_requested` 表示未要求，`not_configured` 表示缺少外部路径。仅配对成功的实测生成比值。
5. 提交前运行预检、框架自测 `python -B -m pytest -q tools/tests`、全仓与单组双端命令。CPU CI 先验静态清单和 CPU 收集，Orin 先验双端收集。框架只调度正式注册项。新增模块无需修改工作流，已注册模块不得移除或降级。按版本分开记录全仓、模块、联调、自动回归、专项、性能和 C++ 的实际状态。

### 后续交付检查

- **2、6、7、9 号**　继续核实速率恢复的 LLR 量化、舍入和饱和约定，另验重复映射和 HARQ。联调只向调制器传递 0/1，短块占位符和 LDPC filler 的处理由各链路另验。

## RFC 0007：从单组逐次记录复算（实验入口）

`python -I -B tools/link_metrics.py quality plan.json samples.jsonl` 只统计一个方向、一个 SNR 的独立 TB；`delivery` 只统计一轮固定到达计划。不运行收发、测量时钟或推断部署期限。两种模式均输出 JSON；分母为零时为 `null`。

- 先冻结计划 `{"count":2,"tb_bits":336}`。样本文件每行一个 JSON 对象，`id` 为 0 至 `count-1`，可乱序，不允许漏记或重复。上游负责逐位对比、输入指纹和实际后端核验；不同配置、失败运行不得混入。
- `quality` 的完整输出示例为 `{"id":0,"state":"complete","crc_ok":true,"error_bits":1}`，本例为 CRC 误检，算一个错块。无完整输出写 `{"id":1,"state":"missing"}`，计入 BLER 但不进入 BER 分母。两行合计 BLER 为 1，BER 为 1/336。Wilson 区间仅适用于独立样本。
- `delivery` 计划再给出正整数 `period_ns`、`deadline_ns`。首个计划到达为 0，后续为 `id * period_ns`。每行须给相对同一起点的终态时刻 `end_ns`，丢弃和超时的 `state` 分别为 `dropped`、`timeout`，均不提供 CRC 或错误位数。例：`{"id":1,"state":"dropped","end_ns":1000000}`。响应时延分位数仅含已完成项，超期和按时正确交付以全体到达为分母。按时有效吞吐量包括尾部丢弃及超时结算占用的时间。

## SISO 整链阶段诊断

在独立 Python 进程中运行，每次指定一个后端和新的输出目录。显式选择 CuPy 时必须有可用 GPU。默认上下行都跑，也可用 `--direction pdsch` 或 `--direction pusch` 单选。目录已存在时拒绝覆盖。

```sh
python -I -B tools/stage_timing.py artifacts/stages-cpu --backend numpy --warmup 2 --count 10
python -I -B tools/stage_timing.py artifacts/stages-gpu --backend cupy --warmup 2 --count 10
```

复用 [RFC 0007 波形入口](../bench/channel_processors/link.py) 的 PDSCH 1 和 PUSCH 0、单层 QPSK、单位信道、无噪声。每个时隙用同一 TB 先跑无探针设备常驻整链 `resident`，再跑带同步探针的 `traced`。两次均从已就绪的 TB 发起，经过网格、OFDM、时域信道和实际接收链。外部上传、结果回传和核对在计时外。逐次核对同端 IQ 形状、类型与哈希、恢复载荷、CRC 和迭代数。默认种子 37262220，样本 i 使用 seed+i，预热另用后续种子。跨端 IQ 受 FFT 舍入影响，不能直接认定逐字节相同。

- `plan.json` 留存版本、配置、源码摘要和本端允许缺席的可选调用 `optional_calls`。`samples.jsonl` 负编号为预热，事件中的 parent 为本行父事件索引，start 为相对首事件的纳秒偏移，ns 包含子调用，self_ns 扣除直接子调用，仍含调度、探针和未单列的工作。异常保留已写行，缺失必经边界或路径变化会报错。
- `stages.csv` 每条路径每槽先合计重复调用，再按槽统计中位数、P95、P99、最大值与自身耗时中位数，单位 ms。上下行分开。发送端包含分段、CRC、LDPC、速率匹配、Gold、加扰、调制、层映射、预编码、数据与 DMRS 映射。接收端包含导频、LS、CFO、平滑、噪声、插值、均衡、软解调、解扰、速率恢复、译码与 CRC。上行另列 DC 处理（`estimate_ports/dc_mask`）、端口审计（`estimate_ports/port_audit/_audit_arrays`，按 [#59](https://github.com/Triwalt/srsran-cupy/pull/59) 拆分后的函数边界）和 UCI 解复用。本诊断走常规入口，不开启 `audit_replay`。
- 适配 [#59](https://github.com/Triwalt/srsran-cupy/pull/59) 后，CuPy 路径会按线程、设备和流复用 2 号对象并在融合核内计算 QPSK 物理 LLR；因每槽先执行无探针 `baseline`，后续 `traced` 中 2 号构造器和 `demap` 仅作为 `optional_calls`（触发时仍记入耗时），核心方法调用与必经阶段继续严格校验。NumPy 端每槽新建对象并调用 `demap`，仍按必经项核对。
- 当前线程使用 CPython 调用和行事件，内联边界按赋值目标从源码解析，重构后需核对。与调试器或覆盖追踪分开运行。GPU 在各边界同步，探针会改变执行耗时。父子项重叠，不能相加推算整链、直接除以无探针耗时计算占比或用短测判断实时达标。独立模块基准、正式整链计时与本诊断分别运行。

## 离线射频回环工具 (`tools/rf/`)

`python -m tools.rf` 提供零 SciPy 依赖、延迟加载 GPU 的离线 SISO 与 2×2 MIMO 同轴/空口采集、同步、重放、批次汇总与被动频谱扫描入口，并包含 C11 单通道采集器 `tools/rf/c_loopback/`。构建、命令示例与安全门控见 [tools/rf/README.md](rf/README.md)。
