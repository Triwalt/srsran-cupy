# srsran-cupy 项目结构与模块交付规范

**v0.7 · 2026-12-15 · 集中迁移实施版，待团队评审**

1 号负责首次工程接入、统一测试、跨模块协调、缓存预算和 Orin 复验。3、4、7 号保留各自算法与原有验证的贡献，复核后接管维护。2 至 9 号已接入统一正确性框架。后续变更可参照[接入范例](srsran-cupy标准模块接入范例-4号序列与DMRS.md)。原交付与各次受测提交独立留档。

本轮更新公共包、后端、pytest、输入清单和 CI 边界。第 1 节查分工，第 3 节写接口，第 4 节运行测试，第 6、7 节提交和跟进。

### 规范由谁维护，遇到冲突如何处理

| 内容 | 确认后的依据与维护人 |
|---|---|
| 项目目标、快速安装与入口 | `README.md` 只保留最短可用步骤并链接详细规则，1、3 号协调 |
| 分支、目录、评审、提交清单 | [CONTRIBUTING.md](../CONTRIBUTING.md) 由维护者更新。PR 模板和 Git 指南从这里引用规则 |
| 跨模块接口和 CI 策略 | [RFC 0001](https://github.com/Triwalt/srsran-cupy/issues/1) 和 [RFC 0002](https://github.com/Triwalt/srsran-cupy/issues/2) 在 Issue 讨论，确认后以 `rfcs/` 中已接受的版本为准。1、3 号协调，受影响成员评审 |
| 模块接口与复现 | `docs/modules/<模块>.md` 由模块负责人随代码维护，遵循已接受的 RFC |
| 进度与证据 | 各模块 Issue 记录实际版本、例外和结果，#12 汇总。讨论稿、聊天、操作指南用于说明背景与操作 |

跨模块约定以已接受的 [RFC](../rfcs/README.md) 为准。当前分支记录实施方案，保留草案状态，等待评审。冲突时在关联 Issue 指明条款及影响，相关负责人协调后同步改动文档、测试和配置。CI 只证明当次实际执行的检查。

**首轮对齐清单。** 合并前逐项核查下列文件，暂未启用的工作流注明状态。

- `README.md`、`CONTRIBUTING.md`、`rfcs/` 和 `.github/PULL_REQUEST_TEMPLATE.md` 对齐 Python 3.10 必测、3.8 提示、公共后端和端口维度。允许模块内部按需加载 CuPy 专用内核，CPU 无 CuPy 仍可收集测试。
- `pyproject.toml`、`requirements*.txt` 和 `.github/workflows/ci-cpu.yml` 对齐依赖来源与 pytest 入口。采用第 4.1 节的根配置时，使用支持 `pythonpath` 配置项的 pytest 版本。若保留安装清单，用它引用项目依赖或固定环境版本，避免维护两套最低版本。同步核对分支保护要求的检查名称。
- CPU 任务覆盖 全部注册和待注册模块、公共测试、框架自测和跨模块联调。Orin GPU 工作流需在隔离验证后由维护者显式启用，见[部署条件](ci-self-hosted-setup.md)。

## 1. 第一次提交要做什么

初次使用 Git 请参照[协作指南](srsran-cupy-Git协作指南.md)。已迁移模块在集中变更合入后从新主线维护，不重复提交原交付。

1. 从下表找到自己的 Issue、源码目录和测试目录。在 Issue 中写明交付范围、依赖的模块及未确定的接口。
2. 从公共仓库最新 `main` 创建短期任务分支，例如 `feat/group2-modulation`。没有仓库写权限的成员可通过个人 Fork 提 PR。
3. 迁移本模块的源码、测试、必要向量和说明。由模块负责人提供统一的对外入口，将正确性测试接入 pytest，保留原有测试逻辑及验收标准。先验证迁移前后覆盖和结果一致，再做算法优化。
4. 在干净的仓库副本中按文档跑 CPU 测试。有 GPU 的成员补充 GPU 自测，缺少设备时明确写“待 GPU 复测”。
5. 使用第 6 节模板提交 PR。合并后继续跟进 GPU 回归和联调问题，在原 Issue 中记录对应提交和结果。

### 分支和提交约定

每个可以独立审核的任务使用一个短期分支、一个 PR。审核期间在原分支追加提交。合并后可清理已合入的分支，下一项任务重新从公共仓库最新 `main` 创建分支。成员不直接推送 `main`，也无需维护长期个人分支。

| 任务 | 分支名示例 |
|---|---|
| 功能或模块迁移 | `feat/group4-sequences` |
| 修复问题 | `fix/group3-port-axis` |
| 联调测试 | `test/group4-ofdm-grid` |
| 性能优化 | `perf/ofdm-batch` |
| 文档或接口讨论 | `docs/git-guide`、`rfc/0001-llr` |

首次迁移可在同一 PR 内按目录迁移、公共接口适配、测试与文档分次提交，每次说明具体变化。算法优化单独提 PR，便于对照迁移基线。模块仍有后续验收任务时用 `Refs #编号` 关联 Issue。

### 目录与负责人

源码路径相对于 `src/srsran_cupy/`。测试目录名同时用于新向量、专项基准和模块文档。组号用于分工、Issue 和统一框架选组。

| 负责人 / 任务 | 源码路径 | 测试目录 | 首次交付重点 |
|---|---|---|---|
| [1 号 · #3](https://github.com/Triwalt/srsran-cupy/issues/3) | `common/`、仓库根部 `tools/` | `tests/common/`、`tools/tests/` | 公共类型、后端、资源协调、测试调度与报告 |
| [2 号 · #4](https://github.com/Triwalt/srsran-cupy/issues/4) | `modulation/` | `tests/modulation/` | 调制解调、扰码、位序和 LLR 量化 |
| [3 号 · #5](https://github.com/Triwalt/srsran-cupy/issues/5) | `lower_phy/` | `tests/lower_phy/` | 保留 OFDM 向量与独立参考，补齐跨模块端口约定 |
| [4 号 · #6](https://github.com/Triwalt/srsran-cupy/issues/6) | `sequences/` | `tests/sequences/` | Gold、低 PAPR、DMRS、参考信号映射 |
| [5 号 · #7](https://github.com/Triwalt/srsran-cupy/issues/7) | `channel_estimation/` | `tests/channel_estimation/` | 信道估计与均衡，覆盖 SISO、SIMO 及双层方阵与非方阵联调 |
| [6 号 · 独立 PR 待评审 · #8](https://github.com/Triwalt/srsran-cupy/issues/8) | `channel_coding/ldpc/` | `tests/ldpc/` | LDPC、分段、速率匹配与恢复、无噪声回环 |
| [7 号 · #9](https://github.com/Triwalt/srsran-cupy/issues/9) | `channel_coding/` 中 LDPC 以外的公共编码 | `tests/channel_coding/` | CRC、Polar、交织、短块、UCI |
| [8 号 · #10](https://github.com/Triwalt/srsran-cupy/issues/10) | `precoding/` | `tests/precoding/` | 层映射、预编码及码本 |
| [9 号 · #11](https://github.com/Triwalt/srsran-cupy/issues/11) | `channel_processors/` | `tests/channel_processors/` | PDSCH、PUSCH 离线链路及测试对端 |

6 号维护 `ldpc/` 子包。涉及父包导出文件 `channel_coding/__init__.py` 的改动由 6、7 号协调，避免各自覆盖。顶层运行入口和 OFDM 由哪一层调用，待 1、9 号商定。

## 2. 仓库里放什么

```text
srsran-cupy/
├── src/srsran_cupy/           公共包，子目录见上表
├── tests/
│   ├── <模块>/                单元测试、官方向量校验、独立参考
│   ├── vectors/<模块>/        向量、参数、来源和 SHA-256 清单
│   ├── integration/           两个或多个模块的接口测试
│   └── end_to_end/            完整离线链路测试（预留）
├── bench/                     保留现有 OFDM 脚本
│   └── <模块>/                各模块性能用例和参数，本次输出统一放 artifacts/
├── tools/                     1 号统一框架、适配器、C++ 对照及框架测试
├── docs/modules/<模块>.md     模块接口及复现说明
├── examples/                  可选的最小可运行示例
├── rfcs/                      跨模块技术决策
├── .github/                   工作流和协作模板
├── docker/                    GPU 测试环境方案确定后加入
└── pyproject.toml             统一管理 Python 包、pytest 测试依赖和收集配置
```

**保留现有路径。** 3 号现有 `tests/vectors/ofdm_mod/`、`ofdm_dem/` 及 `bench/verify.py` 继续使用。新增模块放在对应子目录，避免在根目录重复创建 `src/`、`test_vectors/`、`results/` 或独立安装配置。

**区分可复现材料与运行产物。** 仓库保留用例、数据来源、许可说明、校验清单和必要的可公开向量。无法随仓库提供的数据写明版本、获取或生成命令及校验方式。原始交付包、虚拟环境、官方完整 C++ 源码、构建缓存、原始运行日志和个人设备配置留在仓库外。运行输出放在 Git 忽略的 `artifacts/<运行编号>/`。

### 2.1 1 号统一测试框架如何入库

1 号维护[调度、注册、公共适配和报告](../tools/README.md)。模块负责人提供验证入口、预期覆盖及性能用例，双方核对首轮结果。

| 仓库位置 | 迁移内容与核对点 |
|---|---|
| `tools/run_tests.py`、`worker.py` | 保留第 4.4 节命令行。每个模块、每个后端单独启动子进程，工作目录固定为仓库根。清除对个人目录、旧包名和本机 `PYTHONPATH` 的依赖，报告实际导入路径 |
| `tools/modules.json`、`tools/registry.py`、`tools/adapters/<模块>.py` | 下表登记包、测试、向量与计时项数。`tools/coverage/` 固定后端核心 ID，新增用例独立预收集后自动纳入，`pytest_gate.py` 判定执行结果，适配器复核内部覆盖 |
| `tools/benchmark.py`、`comparison.py`、`records.py` | 调用 `bench/<模块>/`，按用例 ID、输入和工作量配对。分别报告两端覆盖，处理批量与循环造成的计数差异。记录提交、公共代码、模块源码、测试、环境和输入指纹 |
| `tools/cpp_runner.py`、`tools/cpp/` | 保留对照适配代码。通过配置如 `SRSRAN_UPSTREAM_ROOT` 定位外部只读上游源码，记录版本及构建参数。未启用时 CPU/GPU 正确性和双端计时可独立运行 |
| `tools/tests/`、`artifacts/<运行编号>/<模块>/` | 前者放框架回归测试，后者存忽略提交的结果、日志和对照表。公开摘要删去个人路径、设备标识和凭据，保留版本、命令、计数与误差 |

| 注册键 | `srsran_cupy.` 后的包名 | pytest 目录 | `tests/vectors/` 下的读取范围 |
|---|---|---|---|
| `group3` | `lower_phy` | `tests/lower_phy/` | `ofdm_mod/`、`ofdm_dem/` |
| `group4` | `sequences` | `tests/sequences/` | `sequences/` |
| `group6` | `channel_coding.ldpc` | `tests/ldpc/` | `ldpc/` |
| `group7` | `channel_coding` | `tests/channel_coding/` | `channel_coding/`，动态生成项另记参数 |
| `group8` | `precoding` | `tests/precoding/` | `precoding/` |
| `group9` | `channel_processors` | `tests/channel_processors/` | `channel_processors/` |

**首次集中接入。** 依次建立公共框架、迁入 4、7 号并适配 3 号。保留 OFDM 目录与旧脚本，约束 `bench/verify.py` 的读取范围。各模块独立记录旧版与公共版。
**后续接入。** 按[框架接入流程](../tools/README.md)在[清单](../tools/modules.json)登记正式模块或仅 pytest 待注册项，将新旧测试映射和内部覆盖交给 1 号审核。新增后端用例前先核查选中清单与原基线，不能根据失败日志缩小清单。
**再接 CI。** `tests/common/` 和 `tools/tests/` 由 1 号维护。框架自测至少模拟空收集、后端回退、必测跳过、篡改或缺少向量、混入其他模块向量和无 C++ 环境。前四种须能检出，其他模块的数据不影响本模块计数，关闭 C++ 后双端测试仍可运行。

### 2.2 测试向量、版本与哈希

- **定位输入。** 每套向量保留原清单，缺失字段用旁表补齐。记录上游项目、版本或提交、来源路径、许可说明、提取命令、参数头、文件相对路径、字节数、SHA-256、分组及预期数量。无法入库的数据给出获取和复核步骤。外层归档和已提取文件分别注明校验范围。
- **明确计数。** 用“模块 / 数据集版本 / 信道或类别 / 原始编号”标识一组输入。动态用例记录参考实现版本、参数、种子、形状、dtype、字节序和实际输入摘要。相同逻辑输入在分批或传到设备前按约定顺序计算摘要。先比较用例集合，再比较结果，重复 ID 不能填补缺项。
- **保留字节。** 迁移前记录原相对路径到新路径的映射，按文件原始字节校验。首次 `git add` 前检查属性，可在根 `.gitattributes` 采用下列规则。已有清单若规定换行规范化等算法，另列算法和摘要并保留原校验。迁移后从干净检出再次核对。

```gitattributes
tests/vectors/** -text -diff
tests/vectors/**/*.dat binary
tests/vectors/**/*.h -text
tests/vectors/**/manifest.json -text
```

- **按模块验收。** 仅读取注册目录及对应清单，检查文件缺失、多余、重名、哈希不符和覆盖不足。例外文件列入说明。3 号 100 个文件、4 号 585 个文件和 7 号 9 个文件分别统计，共 694 项，另有三份旁表。公共依赖单列指纹。公共清单位于 `tests/vectors/<测试目录名>.json`，含原相对路径。
- **更新可追溯。** 同一数据集变更时列出新旧版本、来源、变更文件与摘要、受影响用例和复测结果。上游换版或算法改变与纯路径迁移分开审核。保留旧基线，遇到校验失败先查源文件与换行，禁止直接覆盖期望哈希来消除失败。

## 3. 公共接口和运行环境

### 3.1 统一对外接口，内部实现由成员决定

同一项功能在 NumPy 和 CuPy 下使用相同的导入路径、调用参数、返回结构和数据约定。调用方只需在进程启动前设置 `SRSRAN_CUPY_BACKEND`，无需选择 `_cpu`、`_gpu` 函数、实例化特定后端类或传入 `xp`。模块负责人在本模块内完成适配，9 号的链路代码和 1 号的调度代码都通过公共入口调用。

成员可以复用已有函数、类、专用内核和缓存。若现有接口已符合约定，可直接导出。公共后端由 `srsran_cupy.common.backend` 统一选择，模块不得自行覆盖选择。CPU 路径应能在未安装 CuPy 的环境中导入和运行。

| 模块 | 可保留的内部实现 | 首次接入时的工作 |
|---|---|---|
| 3 号 OFDM | 现有 `xp`、单端口方法和批处理方法 | 为跨模块调用保留端口维度，原简化方法可供独立测试继续使用 |
| 4 号序列 | 分开的 CPU、GPU 函数 | 在 `sequences` 子包导出统一函数，按公共后端选择已有实现 |
| 7 号公共编码 | 接收 `xp` 的函数 | 公共调用默认采用 `common.backend.xp`，无需调用方指定数组库 |

以 4 号的 Gold 序列为例，迁移后可在 `sequences/__init__.py` 导入原函数并导出 `gold_bits`。原函数的 `offset` 参数及默认值保持不变。

```python
from srsran_cupy.common import backend
from .gold import gold_bits_cpu, gold_bits_gpu


def gold_bits(c_init, length, offset=0):
    generate = gold_bits_gpu if backend.GPU else gold_bits_cpu
    return generate(c_init, length, offset=offset)
```

### 3.2 跨模块数据约定

| 项目 | 约定 |
|---|---|
| 后端选择 | 正式验收显式指定 `numpy` 或 `cupy`。请求 `cupy` 时，缺少设备应报告失败，不允许静默回退 |
| 网格 | 单时隙 `[P,S,K]`，多时隙 `[B,P,S,K]`。P 为端口数，单端口保留该维度。S 为符号数，K 为子载波数，B 为时隙数。模块内部可按端口或时隙循环 |
| 数组 | 复数样本和网格用 `complex64`，普通硬比特用逐位 `uint8`，打包时 MSB 在前。GPU 路径跨模块传设备数组，主机拷贝在入口、出口或测试处注明 |
| LLR | 暂定有限值为 `int8` 的 `[-120,120]`，正值倾向比特 0，零表示未知。特殊值及量化规则由 2、6 号确认。内部计算可提高精度 |
| 配置与缓存 | 共享类型由相关成员提出、1 号协调，专用配置及缓存由模块维护。全链路常驻显存以 2 GB 为设计目标，专项测试可说明原因后突破。模块不自行清空公共内存池 |

设备会话结束时由调用方释放上下文引用。分别记录内存池在用与预留量、采样范围和测量时点，跨进程峰值不能相加推算整链路常驻量。

### 3.3 个人开发环境自选，公共验收环境统一

各成员自行选择操作系统、开发工具、Python 版本及与个人硬件匹配的依赖。交付的代码和必测用例必须能在对应的公共验收环境中运行并通过。个人自测与公共验收分开记录。

| 环境 | 验收依据 |
|---|---|
| 公共 CPU CI | Python 3.10 为必测版本，使用项目统一指定的依赖，无 CUDA 也能完成 CPU 验证。Python 3.8 仅作兼容性提示 |
| Orin GPU CI | 在 Orin 独立环境中使用 Jetson 官方配套 CUDA 12.6 运行库，记录实际依赖版本，分别执行 NumPy 和 CuPy 正确性验证 |
| Orin 正式验收 | Jetson Orin NX，当前基线为 Python 3.10.12、NumPy 1.24.4、CuPy 12.3.0、CUDA 驱动 API 12.6、Jetson 官方 CUDA Runtime 12.6.68、pytest 9.2.0 |

Orin 两种验收环境的 CUDA 运行库来源、cuBLAS/cuBLASLt 和 cuSOLVER 版本、预验流程及迁移后的回归证据见 [CI 部署说明](ci-self-hosted-setup.md#orin-运行环境基线)。迁移前的验收记录保留对应实测环境。

**依赖管理。** 根目录 `pyproject.toml` 统一声明运行和测试依赖，CI 与实机环境分别记录实际安装版本。个人环境中的完整依赖清单不作为项目安装要求。新增公共依赖或提高最低版本时，模块负责人说明用途、兼容性影响和验证结果，由 1 号协调审核后统一调整。

**复测与修复。** 无相应设备的成员可以提交 PR，并注明待测范围。合入后由Orin GPU CI 执行回归，1 号安排 Orin 复测。若出现兼容问题，1 号提供受测提交、复现命令、环境和失败日志，模块负责人修复后提交 PR，再按新提交复测。未复测或未通过的项目保留对应状态。

4 号原包声明 NumPy ≥1.26。本轮在公共 NumPy 1.24.4 实测，结果见[迁移记录](migration.md)。板上使用经过验证的 Jetson CUDA 虚拟环境，依赖变动前记录清单和安装计划，涉及核心版本变更先评审，完成后复查依赖和 GPU 实算。

### 3.4 模块接口文档模板

复制以下内容到 `docs/modules/<模块>.md`。同一模块有多个入口时按函数重复接口表，公共环境和测试说明可共用。未确定项填负责人和关联 Issue，不适用项说明原因。

````markdown
# <模块名>

负责人 <组号> · 关联 <Issue> · 对应版本 <提交或原包版本>
范围 <已支持的功能、边界和暂未支持的情形>
上游 <输入来自谁> · 下游 <输出给谁> · 待协商 <问题、参与人>

## <公共函数名>

```python
from srsran_cupy.sequences import gold_bits  # 换成本模块实际入口
# 调用签名示例 gold_bits(c_init, length, offset=0)
```

| 参数或返回值 | 类型与 dtype | 形状、轴含义和单位 | 范围、默认值及特殊值 |
|---|---|---|---|
| <输入> | | | |
| <输出> | | | |

- 数据约定 <位序、符号、尺度、索引起点、打包或补齐规则>
- 批处理 <单次输入、批量维、广播规则、空输入>
- 后端与内存 <主机或设备、显式拷贝与同步、原地写入、返回值归属、缓存及释放>
- 异常 <非法类型、形状、越界、资源不足时的行为>

## 最小调用与自测

```python
# 给出可独立运行的导入、输入构造、调用和结果断言
```

- 环境与命令 <安装或数据准备、仓库根目录下的 CPU 和 GPU 收集与执行命令>
- 参考与向量 <来源版本、相对路径、清单、生成或校验方式、独立参考>
- 判定 <各端必测项、计数单位、误差公式和阈值、允许跳过的条件>
- 性能 <输入规模、计时边界、预热与重复、传输、资源峰值口径>
- 联调 <接口双方、可复跑用例、待验证项、结果所在 Issue>
````

## 4. 测试与验收

每个模块提供官方向量校验和至少一种独立验证，例如数学参考、边界样例或无噪声回环。上游没有固定向量时写明替代依据。每项分别报告通过、失败、跳过和计数单位。向量组数、测试函数数、参数化用例数分开记录。

### 4.1 统一使用 pytest

模块单测、官方向量校验、跨模块联调及端到端正确性测试统一由 pytest 收集和执行。pytest 属于测试依赖。性能计时和 C++ 对照继续由统一框架调度。

- **模块负责人**维护 `tests/<模块>/test_*.py`，使测试可从仓库根目录执行。原来的参考算法、输入、随机种子、断言、阈值和覆盖检查均保留。迁移 PR 不得通过删减用例、放宽阈值或把失败改成跳过来获得通过。
- **1 号**维护统一调度与报告。框架为 NumPy、CuPy 分别启动 pytest 进程，检查实际后端、退出状态、必测覆盖和失败日志。跨模块测试从公共包导入，避免加载个人交付目录中的旧实现。
- **1、3 号**协调根目录的 pytest 配置与 CI，按目录运行 pytest，保留原有独立对照。

成员在 `docs/modules/<模块>.md` 中写明最小调用示例、自测命令、各后端的必测范围、允许跳过的条件、向量路径和误差标准。CPU 任务可以排除声明为 GPU 专项的测试。明确要求 GPU 验收时，设备缺失、必测用例被跳过或回退到 NumPy 均不能判为通过。每个模块分别核对收集结果及实际执行结果，防止全仓测试通过却漏掉一个模块。

**公共入口也要测。** 保留原有算法测试，增加从公共包导入的调用用例。两个后端分别用相同输入调用同一入口，核对实际调用的实现、输出数组所属后端、形状、数据类型和参考结果。例如 `gold_bits` 应覆盖非零 `offset`，验证参数确实传到底层。仅直接测试内部函数无法证明公共入口选对了后端。

#### 后端选择和收集规则

根目录配置示意见下。`pythonpath` 仅用于 pytest，从源码树执行独立示例时需另行安装公共包或设置 `PYTHONPATH=src`。测试目录按模块隔离，重名测试文件可通过带 `__init__.py` 的测试子包及相对导入区分。

```toml
[tool.pytest.ini_options]
testpaths = ["tests", "tools/tests"]
pythonpath = ["src"]
addopts = "--strict-markers"
markers = [
    "cpu: 仅 NumPy 任务执行",
    "gpu: 仅 CuPy 任务执行",
    "vectors: 官方向量或等效参考数据",
    "integration: 跨模块接口验证",
    "slow: 耗时较长的验证",
]
```

| 测试类型 | 标记 | NumPy 进程 | CuPy 进程 |
|---|---|---|---|
| 公共接口或双端通用断言 | 无 `cpu`、`gpu` 标记 | 运行 | 运行 |
| 仅 CPU 的参考或原实现 | `cpu` | 运行 | 排除 |
| 需要 GPU 的实现或对照 | `gpu` | 排除 | 运行 |

- 同一测试项不能同时标 `cpu` 与 `gpu`。参数化夹具可给各参数加 `pytest.param(..., marks=pytest.mark.gpu)` 等标记，或只构造当前后端。`vectors`、`integration`、`slow` 可叠加，默认不排除。使用 `-m` 仍会导入测试文件，CuPy 导入和设备探测应推迟到相应用例或夹具运行时。
- 每个进程在导入公共包前设置后端，按第 4.4 节同一目录、同一筛选条件先收集再执行。报告按模块和后端列出收集数、筛选排除数、选中数、通过、失败、错误、跳过、预期失败和内部实际覆盖。保留失败用例 ID、原因及退出码。
- 收集报错、选中数为零、退出码非零、后端不符、必测项缺失、跳过或预期失败均不能通过。可选项仅在事先列明的条件下允许跳过并注明原因。无设备尚未执行记“待测”，显式请求 GPU 后启动失败记“失败”。单端成功只记录该端结果。

### 4.2 已交付模块如何适配

| 负责人 | 适配工作 | 迁移前后核对依据 |
|---|---|---|
| 2 号 | 核对实际调制解调参数、官方文件与两端用例清单，保留 GPU 核与主机实现的逐位对照 | 核心 NumPy 1,682 项，CuPy 1,691 项，已含 #22 的 8 / 11 项回归。调制 10 组、解调 12 组，含 68 份数据 |
| 3 号 | 在 `test_ofdm_vectors.py` 中增加 pytest 可收集的测试函数，调用原 `run_mod()`、`run_dem()` 并断言通过数。独立单测继续执行 | 每个后端分别覆盖 25 组调制和 25 组解调。即使只有两个 pytest 测试项，也要记录 50 组向量的结果 |
| 4 号 | 沿用 pytest，按公共后端选择对应测试，保留各信道覆盖统计和完整双端验收判定 | 每端 458 组 DMRS、118 组低 PAPR，另核对 Gold、网格等测试。0.2.0 的 Orin 归档为直接执行原函数，NumPy 745 项、CuPy 511 项。此前已补原 pytest 745 + 511，公共版各增加 3 项 |
| 5 号 | 区分均衡数值对照与不支持配置的拒绝断言，另测估计闭环 | 每端 137 项，含均衡向量 72 项数值、54 项拒绝，另有 9 项功能边界和 2 项估计闭环 |
| 7 号 | 由 pytest 收集现有 `unittest.TestCase` 方法，接入公共后端选择，核对实际加载的数组库 | 每端原有 9 个测试方法及其内部向量循环均应覆盖，保留 CRC、Polar、短块和 UCI 的判断条件 |

已有 `unittest.TestCase` 可以保留原断言和类结构，详见 [pytest 对 unittest 的支持](https://docs.pytest.org/en/stable/how-to/unittest.html)。仅在 `if __name__ == "__main__"` 中执行的检查要接入可收集的测试或统一验收汇总。

### 4.3 分阶段验收

| 阶段 | 谁执行 | 通过依据 |
|---|---|---|
| 迁移自测 | 模块负责人 | 记录原版与迁移版的相同用例、输入、阈值和结果。差异逐项解释 |
| PR 检查 | 云端 CPU CI、其他维护者 | Python 3.10 CPU 检查通过，至少一名有写权限的其他维护者批准，必要意见已处理。Python 3.8 仅提示 |
| 合入后回归 | Orin GPU Runner | 自动验证合入提交的 NumPy、CuPy 两端。失败在模块 Issue 中关联提交和日志，由作者修复。Runner 未就绪时标为待复测 |
| 跨模块联调 | 上下游负责人、1 号 | 使用同一份数据让上游输出直接进入下游，确认类型、形状、位序及结果，保留可复跑用例 |
| Orin 验收 | 1 号 | 按合入版本验证正确性，记录输入、环境、耗时和资源。已适配用例可附 C++ 参考结果 |

Orin GPU 任务仅面向审核后合入 `main` 的提交。自托管环境隔离与权限配置验证后启用自动调度。Orin 正式验收由 1 号另行安排，期间暂停自动调度。先验证正确性，再比较同机、同输入、同工作量的 NumPy 与 CuPy。按模块实际支持的单次或批量场景测量，允许专注单时隙优化。统一报告用同步后的墙钟耗时中位数，计时前先等待此前的任务完成，计时结束前等待 GPU 完成。加速比为 NumPy 中位耗时除以 CuPy 中位耗时。记录预热、重复次数、批量、传输边界与内存统计范围。含回传与不含回传、均值与中位数分别列示。C++ 对照仅由 1 号在独立验收环境手动运行，不要求每个模块补齐 C++ 或达到固定加速比。

### 4.4 从仓库根目录复测

按 [README](../README.md) 安装测试依赖。以 3 号为例。选中数和执行数分开记录。

```bash
SRSRAN_CUPY_BACKEND=numpy python -m pytest --collect-only -q -m "not gpu" tests/lower_phy/
SRSRAN_CUPY_BACKEND=numpy python -m pytest -q -ra -m "not gpu" tests/lower_phy/
SRSRAN_CUPY_BACKEND=cupy python -m pytest --collect-only -q -m "not cpu" tests/lower_phy/
SRSRAN_CUPY_BACKEND=cupy python -m pytest -q -ra -m "not cpu" tests/lower_phy/
```

以下命令调用已入库的框架。公共、框架和跨模块测试还需按 README 独立执行。

```bash
# 3 号示例，CPU 正确性
python -B tools/run_tests.py --modules group3 --backend numpy --no-bench

# 双后端正确性
python -B tools/run_tests.py --modules group3 --backend both --no-bench

# 双后端性能对照，跳过 C++
python -B tools/run_tests.py --modules group3 --backend both --no-cpp
```

## 5. 首轮移交和待协商接口

1. 1、3 号复核端口包装、独立向量、单时隙和批量对照及 CI 触发边界。
2. 4 号核对序列、DMRS 和预留掩码。7 号核对转由 pytest 收集的 9 个原方法及内部向量。
3. 6 号 LDPC 已由独立 PR 接入，并通过 7 号公共 CRC 接口完成无噪声回环。[分段与 CRC](../tests/integration/test_ldpc_crc.py)覆盖 CRC16、CRC24A、CRC24B 和 filler。[预编码至 OFDM](../tests/integration/test_precoding_layout.py)覆盖复数非对角权重、层和端口顺序。当前跨模块验证还包括 [DMRS 与 OFDM 回环](../tests/integration/test_dmrs_ofdm.py)和[处理器对公共 Gold 与 CRC 的调用](../tests/integration/test_processor_bridges.py)。
4. 2、4 号明确扰码和 Gold 分工，2、7 号明确短块特殊值，2、6 号确认 LLR，5、8 号准备联调数据，1、9 号确认离线链路边界。RFSoC 和完整端到端在后续阶段进行。

## 6. 可复制的 PR 模板

PR 标题可写为 `[Group 4] 迁移序列生成与 DMRS 映射，保留官方向量校验`。

```markdown
关联 Issue（例如 Refs #6）
负责人及本次交付范围
迁移前版本或原交付包 SHA-256（首次迁移填写）
模块说明、向量版本与清单、旧用例到新用例的对应关系
关联的公共规则变动、框架注册键和待联调对象
公共 API、输入输出形状、dtype、位序及特殊值
个人自测环境（Python、NumPy，GPU 测试另列设备、CuPy 和 CUDA 版本）
与公共验收基线的差异、新增依赖的用途及影响范围
需要公共 GPU 或 Orin 复测的用例和复现命令

| 环境 / 后端 | pytest 命令 | 迁移前覆盖及单位 | 迁移后通过 / 总数及单位 | 跳过、失败或未测原因 |
|---|---|---|---|---|
| CPU / NumPy | | | | |
| GPU / CuPy | | | | |

- [ ] 在仓库根目录按说明可复跑，已列出所需依赖
- [ ] 已提供统一的公共入口和双后端测试，调用方无须选择具体实现
- [ ] 已核对 pytest 收集清单及实际执行结果，列出未测范围
- [ ] 原输入、参考逻辑、断言、阈值和覆盖检查均保留，测试项与内部向量的计数差异已说明
- [ ] 测试数据有来源和校验方式，保留必要的许可说明
- [ ] 没有提交个人路径、凭据、环境目录、缓存或原始交付压缩包

需要协作确认的问题及相关成员
```

## 7. 交付完成判据与进度记录

### 7.1 什么时候可以标为完成

| 可记录的状态 | 核对依据 | 跟进人 |
|---|---|---|
| 已收件 | 原包版本或指纹、范围、已有测试证据已留档 | 负责人、1 号 |
| 可评审 | 目录、接口、文档、向量和测试齐全。干净检出可复跑 CPU，自测差异及待测项已在 PR 列明 | 模块负责人 |
| 已合入 | 第 4.3 节 PR 检查完成，已记录合入 SHA。保留待回归项 | 审核者、模块负责人 |
| 模块验收通过 | 对应合入版本已接入框架。CPU 与 Orin 双端必测覆盖完整，结果可追溯，已记录适用的性能及资源数据。Orin GPU 回归结果单列 | 1 号、模块负责人 |
| 交付完成 | 模块验收通过，约定的上下游接口已联调或经双方确认不适用，已启用的必测回归通过，无未解决的验收失败，证据已回填 Issue | 1 号、模块及联调双方 |

已有原包可直接登记“已收件”并附原版验收结果。新开发模块从“可评审”开始。缺少下游时标“模块验收通过，待联调”。Orin GPU Runner 尚未启用时，1 号记录待补测项及负责人，已有 Orin 结果可独立确认。已启用的必测任务失败须修复并复测。C++、RFSoC、统一批量支持和固定加速比均不作为通用完成条件。

### 7.2 如何追踪版本

沿用[总看板 #12](https://github.com/Triwalt/srsran-cupy/issues/12)和各模块 Issue。总看板只标进度并链接模块 Issue，详细结果留在对应 Issue 内。合并 PR 后记录实际合入的提交哈希。已有交付未入库时用原版本或文件哈希追踪。

| 受测版本 | 成员自测 | PR / 合入版本 | Orin 自动回归 | Orin 正式验收 | 跨模块联调 | 报告或待办 |
|---|---|---|---|---|---|---|
| 版本号或哈希 | 设备及结果 | PR 链接及 SHA | 状态 | 状态 | 联调对象及状态 | 证据链接或负责人 |

状态可填“待测、通过、失败、部分通过、不适用”。新版本另起一行，保留旧结果。按受测提交查询报告，避免按日期误选版本。课程基本目标是用 CuPy 转写算法。NumPy、C++ 对照、性能研究及工程化由团队拓展，RFSoC 实测与正式发版另行讨论。

同一提交关联测试命令、实际环境、数据版本、运行编号和报告位置。源码、向量、依赖或接口变化后，负责人列出影响范围，复跑受影响的两端用例及联调。公共后端或调度变化由 1 号组织相关模块回归。旧结果保留在原行，避免把历史通过状态直接沿用到新提交。
