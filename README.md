# srsran-cupy

[![CPU CI](https://github.com/Triwalt/srsran-cupy/actions/workflows/ci-cpu.yml/badge.svg?branch=main)](https://github.com/Triwalt/srsran-cupy/actions/workflows/ci-cpu.yml)
[![License: AGPL v3](https://img.shields.io/badge/License-AGPL_v3-blue.svg)](LICENSE)

课程实践以 CuPy 转写为基础目标，选取 [srsRAN Project](https://github.com/srsran/srsRAN_Project) release_25_10 的部分 NR 物理层算法。团队另做 NumPy 参考、可选 C++ 对照、同机延迟与工程集成。统一框架按[模块清单](tools/modules.json)调度。注册目录按后端[自动纳入新增测试](tools/README.md#核心覆盖与新增测试)，保留全部已评审核心。全仓 pytest 另含公共测试、跨模块联调与框架自测。

## 在干净检出运行

开发机推荐 Python 3.10。以下命令使用 Bash，无需 CUDA。

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -B tools/run_tests.py --check-registry --backend numpy
SRSRAN_CUPY_BACKEND=numpy python -B tools/orin_ci.py --pytest numpy
python -B tools/run_tests.py --backend numpy --no-bench
```

在已准备好匹配 CUDA 的 CuPy 环境中，先激活环境，再运行以下命令。Orin 正式验收和合入后正确性回归使用各自独立的环境，统一采用 Jetson 官方配套 CUDA 12.6 运行库。具体版本与部署预验见 [Orin CI 说明](docs/ci-self-hosted-setup.md#orin-运行环境基线)，启用状态由维护者核实。显式请求 GPU 时必须完成设备实算。运行产物在 `artifacts/`，每次新建目录。注册模块通过统一框架运行，公共测试、联调与框架自测另跑。

```bash
python -B tools/run_tests.py --backend both --no-bench
python -B tools/run_tests.py --backend both --no-cpp
SRSRAN_CUPY_BACKEND=cupy python -B tools/orin_ci.py --pytest cupy
```

| 注册键 | 公共包 `srsran_cupy.` 下的入口 | 说明 |
|---|---|---|
| group2 | `modulation` | [调制解调、扰码与比特工具](docs/modules/modulation.md) |
| group3 | `lower_phy` | [OFDM、CP、相位与端口](docs/modules/lower_phy.md) |
| group4 | `sequences` | [Gold、低 PAPR、DMRS 与网格](docs/modules/sequences.md) |
| group5 | `channel_estimation` | [信道估计、插值与均衡](docs/modules/channel_estimation.md) |
| group6 | `channel_coding.ldpc` | [LDPC、分段、速率匹配与译码](docs/modules/ldpc.md) |
| group7 | `channel_coding` | [CRC、短块、Polar 与 UCI](docs/modules/channel_coding.md) |
| group8 | `precoding` | [层映射、预编码与码本](docs/modules/precoding.md) |
| group9 | `channel_processors` | [共享信道处理器及离线对端](docs/modules/channel_processors.md) |

6 号 LDPC 通过独立 PR 注册为 `group6`，共享 7 号公共 CRC，并通过
`SRSRAN_CUPY_BACKEND` 提供 NumPy/CuPy 双后端。

## 维护与复现

1 号负责首次集中迁移、公共接口、验收框架和资源协调。算法及原测试归原作者，作者复核后接管所属模块。新增模块时参照[注册及验收流程](tools/README.md)和 [4 号接入范例](docs/srsran-cupy标准模块接入范例-4号序列与DMRS.md)。

[交付规范 v0.7](docs/srsran-cupy项目结构与交付规范-v0.7.md) · [贡献流程](CONTRIBUTING.md) · [分工与链路](docs/architecture-and-roadmap.md) · [RFC](rfcs/README.md) · [统一测试与 C++](tools/README.md) · [迁移复核](docs/migration.md)

遵循仓库 [AGPL 许可证](LICENSE)。保留上游版权、各模块来源记录、向量清单和许可文件。向量的版本、许可和复核方法见[数据来源](docs/vectors.md)。
