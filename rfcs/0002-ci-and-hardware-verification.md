# RFC 0002 分层 CI 与实机验证

**已接受** · Triwalt（3 号）原拟，1 号修订 · 2026-12-16 定稿，2026-12-18 补录 · [讨论 #2](https://github.com/Triwalt/srsran-cupy/issues/2)

**签收决议**　2026-12-16，1 号先在 #25 中[确认范围](https://github.com/Triwalt/srsran-cupy/pull/25#issuecomment-7771345867)，随后在对 `5aa7fd6` 的[正式评审](https://github.com/Triwalt/srsran-cupy/pull/25#pullrequestreview-6372304332)中同意分层 CI 与实机验收规则定稿。[合入提交 `6a3d6bb`](https://github.com/Triwalt/srsran-cupy/commit/6a3d6bb1ca84a588e9fb7edd38dca34762df7022)保留了受审原文。PR 以云端必过项和维护者评审为准，主线正确性按合入 SHA 核对 Orin 回归，性能、资源与整链结论须有专项证据。三者分别记录，不能互相替代。

**后续实施**　[#26](https://github.com/Triwalt/srsran-cupy/pull/26) 补齐 2、5 号注册，2–9 号八组均可独立调度，并对模块和跨组联调实施核心保护与新增测试自动纳入。[#29](https://github.com/Triwalt/srsran-cupy/pull/29) 增加了下述主线推送路径豁免。

| 阶段 | 触发与范围 | 判据 |
|---|---|---|
| 公共 CPU | PR 和 main，托管 Python 3.10，不依赖 CuPy | 全仓收集和执行、清单内所有正式模块的覆盖、待注册模块的全仓检查、跨模块回环、原 OFDM A/B 通过。3.8 只跑独立 OFDM 脚本作兼容提示 |
| Orin 自动回归 | 仅在隔离环境就绪且维护者启用后，按路径筛选 `main` 推送，或在 `main` 手动调度 | 两端独立进程执行，GPU 实算，缺项、静默回退、跳过、环境断言失败均不得标通过。不执行性能对照 |
| Orin NX 8GB 正式验收 | 1 号手动安排，独立目录使用经验证的板端 Jetson CUDA 环境 | 记录受测提交、源码与输入 SHA-256、双端覆盖、耗时、资源及失败。手动选择三方测试，与自动回归互斥 |

## 评审与签收

- 保护分支的三个必过检查：`NumPy Tests (Python 3.10)`、`Verify Script & Baseline A/B Smoke (CPU-only)`、`PR Hygiene & Guardrails`。至少一名有写权限的其他维护者批准、解决评审对话；新提交使旧批准失效。3.8 是兼容提示，自动标签不是验收。管理员例外不作为普通合入流程。
- [Orin 工作流](../.github/workflows/ci-gpu-selfhosted.yml) 已部署，仍由 `SRSRAN_GPU_ENABLED` 开关控制。仅允许本仓 `main` 的 push 或手动调度；未启用、未执行、缺摘要均不是通过。公开 PR 不直接运行在板端。区分取码失败、计算失败、摘要拒收，不能仅凭耗时诊断超时。
- 自动回归只豁免变更全部限于 `rfcs/**`、根目录 `README.md`、`CONTRIBUTING.md`、`AGENTS.md`、`CLAUDE.md`、`.github/CODEOWNERS` 和 `.github/PULL_REQUEST_TEMPLATE.md` 的推送。记录为“路径免测（未执行）”。只要包含其他路径，仍执行完整双端回归。CPU CI、PR Hygiene 和 `main` 手动调度不受该过滤影响。详见[触发与切换说明](../docs/ci-self-hosted-setup.md#触发与结果记录)。
- 可查证样本：[主线 `0b1aa3f` 的 Orin 记录](https://github.com/Triwalt/srsran-cupy/actions/runs/49760959333)，全仓 NumPy 3,148/3,148，CuPy 2,922/2,922。3、4、6、7、8、9 号另有双端分项，2、5 号为 `pytest_only`；分项与全仓重叠，不相加。`stage_replay=not_run` 表示没有执行 9 号专项重读。这些数值不是未来版本的硬编码阈值。

### 2026-12-18 运行环境迁移补录

原定稿采用 CUDA Runtime 12.9。板端通用 ARM64 CUDA 库在 Orin `sm_87` 上出现 cuBLAS 初始化失败，通用 ARM64 PyPI cuBLAS 12.6.1.4 也复现了该问题。经实机验证，CI 独立虚拟环境和正式验收使用的虚拟环境已迁移至 Jetson R36.4 官方配套 CUDA 12.6 运行库，含 cuBLAS/cuBLASLt 12.6.1.4 与 cuSOLVER 11.6.4.69。驱动 API 和 Python 依赖版本保持原基线，历史验收仍按实际受测环境记录。

迁移后主线 [#44](https://github.com/Triwalt/srsran-cupy/pull/44) 的 [Orin 第 2 次运行](https://github.com/Triwalt/srsran-cupy/actions/runs/50323717997/attempts/2) 对应 `f9b7867`，全仓 NumPy 3,350/3,350、CuPy 3,128/3,128，八组及全仓共 18 行全部通过。首次运行在报告空间预检阶段退出，未执行测试。此次回归未执行阶段重读及性能专项。部署与预验要求见 [CI 说明](../docs/ci-self-hosted-setup.md#orin-运行环境基线)。

## 注册与报告

[注册清单](../tools/modules.json)随提交评审。注册前允许仅跑全仓 pytest，须声明待注册、每端非空、零跳过。正式接入时核对实际收集 ID、不可删减的内部输入和原始向量，再按声明分别记录正确性、双端计时、C++ 和联调。主机在计算前独立确定预期，禁止借本次结果裁减覆盖。每次处理器回归包含原始向量与闭环，注册首验和专项另做阶段保存重读。

### 版本 2 的核心覆盖与当次执行

各模块、公共测试（`tests/common/`）和跨组联调按后端分别维护[核心用例清单](../tools/coverage/)。经评审的完整 pytest ID 跨版本保留，参数化场景逐项核对。新增项按后端标记自动纳入当次全量收集与执行，经评审写入清单后才成为长期核心。公共测试和联调只计入全仓，新增通过项不能替代缺失的核心、原始向量或内部循环证据。

主机对公共测试保留首批完整 ID 和第一父历史中已提升的核心。旧提交按核准的历史范围复验，生效后不得因清单缺失退回旧规则。主机在计算前独立预收集两端完整 ID，核对受测提交和历史核心，冻结全仓与各模块的预期。执行后逐项比对实际 ID、顺序与精确计数，遗漏、重复、替换、失败或跳过均不能通过。9 号日常回归核验向量和闭环，阶段保存与重读在注册首验和专项执行，逐次标明状态。

生产验收基线为 Python 3.10.12、NumPy 1.24.4、CuPy 12.3.0、驱动 API 12.6、Jetson 官方 CUDA Runtime 12.6.68、pytest 9.2.0。Orin 自动回归与正式验收使用一致的 CUDA 运行库基线，个人环境可自选。合入前须通过 Python 3.10 检查和另一位具备写权限的维护者审核。合入提交需重新记录回归状态。RFSoC 与完整链路另行评审。

正确性按用例 ID 和内部向量分别核对。基准按同机、同输入、同工作量、同计时边界比较。以同步墙钟中位数计算 NumPy/CuPy。允许单时隙与批量并列，注明传输及预热。C++ 依赖外部只读 release_25_10，核对输入和预检输出后才能比较。无统一加速比要求。

运行原件保存在本地 `artifacts/`。外发前按模块筛选并验证校验和。公开摘要不含主机路径、设备标识、凭据和私人数据。失败由 1 号给出复现记录，原作者修复。详见 [框架说明](../tools/README.md) 和 [部署条件](../docs/ci-self-hosted-setup.md)。
