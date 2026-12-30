# cann-infra

面向华为昇腾 **Ascend 910C / 910B（CANN 9.1.0+）** 的 `Causal-WAM-Veomni` **8 卡零改动** 训练加速库，基于 **9 个原生 Ascend C++ 融合核函数 + C++ CSR 倒排索引 + Wan VAE 同卡批量融合优化**，同时支持 **三专家（`feat/frame-wise-sampling-triple-expert`）** 与 **两专家（`feat/frame-wise-sampling`）** 架构。

- **0 行改动原仓代码**：运行时惰性挂载，原 `Causal-WAM-Veomni` 仓库保持 `git status` 完全干净。
- **0 改动训练命令**：安装后直接运行原 `torchrun --nproc_per_node=8` 启动命令；随时可用 `CAUSAL_WAM_ASCENDC=0` 一键回退原版。
- **8 卡算力 100% 用于训练**：无需拆卡做 VAE 解耦，全卡 FSDP2 满载，单步与全局吞吐同比例实测提速 **1.36×–1.49×**。

---

## 8 卡实测提速总览（Ascend 910C 64GB，FSDP2，`egosuite_demo_v1`）

> 计时口径：8-step 训练去除 Step 1 冷启动，统计 **Steps 2–8 稳态均值（Mean）与中位数（Median）**。

### 1. 三专家分支（`feat/frame-wise-sampling-triple-expert`，`causal_cosmos3_edge_action_28l_1024`）

| 配置（8× Ascend 910C） | 整步耗时 Mean (Median) | VAE 耗时 | DiT Forward | DiT Backward | 峰值显存 | 整步提速 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline** (`CAUSAL_WAM_ASCENDC=0, GC=True`) | **3.102s** (2.975s) | 1.068s | 0.612s | 1.297s | 10.98 GB | 1.00× |
| **零改动插件** (`CAUSAL_WAM_ASCENDC=1, GC=True`) | **2.469s** (2.306s) | **0.720s** (1.48×) | **0.526s** | **1.041s** | 25.06 GB | **1.26×** (med **1.29×**) |
| **零改动插件 + `GC=False`** *(8 卡推荐)* | **2.279s** (2.111s) | **0.715s** (1.49×) | 0.606s* | **0.778s** | 41.63 GB | **1.36×** (med **1.41×**) |

- **VAE 部分单独提速**：`1.068s → 0.715s`（**1.49×**，省 `0.353s/step`）
- **DiT 算子部分（Forward + Backward）单独提速**：`1.909s → 1.567s`（`GC=True`，**1.22×**） / `1.384s`（`GC=False`，**1.38×**，无抖动稳态 `1.233s` / **1.55×**）

### 2. 两专家分支（`feat/frame-wise-sampling`，`causal_cosmos3_edge`）

| 配置（8× Ascend 910C） | 整步耗时 Mean (Median) | VAE 耗时 | DiT (Fwd + Bwd) | 峰值显存 | 整步提速 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline** (`CAUSAL_WAM_ASCENDC=0, GC=True`) | **2.978s** | 1.066s | 1.821s (`0.529 + 1.292`) | ~10.8 GB | 1.00× |
| **零改动插件** (`CAUSAL_WAM_ASCENDC=1, GC=True`) | **2.190s** (2.164s) | **0.720s** (1.48×) | ~1.35s | ~24.5 GB | **1.36×** (med **1.38×**) |
| **零改动插件 + `GC=False`** *(8 卡推荐)* | **2.002s** (1.973s) | **0.715s** (1.49×) | ~1.15s | 42.19 GB | **1.49×** (med **1.51×**) |

- **VAE 部分单独提速**：`1.066s → 0.715s`（**1.49×**，省 `0.351s/step`）
- **DiT 算子部分（Forward + Backward）单独提速**：`1.821s → ~1.35s`（`GC=True`，**1.35×**） / `~1.15s`（`GC=False`，**1.58×**）

---

## 仓库目录结构

```text
cann-infra/
├── causal-wam-ascendc/              # 0 改动原仓的 Ascend C++ 算子加速插件（9 核函数 + 自动挂载）
│   ├── kernels/                     # 9 个 Ascend C++ 核函数源码 (.cpp)
│   ├── csrc/                        # C-ABI kernel launcher + PyBind11 绑定 + C++ CSR 构造器
│   ├── causal_wam_ascendc/          # ops.py + 惰性 import hook + 运行时 monkey-patch
│   ├── CMakeLists.txt               # 参数化 AscendC CMake 构建配置
│   ├── build_all.sh                 # 自适应一键编译脚本（自动探测 CANN/SoC/PyTorch/ABI）
│   ├── setup.py & pyproject.toml    # 标准 pip 一键编译安装（含 .pth 自动挂载）
│   └── sitecustomize.py             # 只读 conda 环境免 pip 安装自动挂载入口
├── dist/
│   └── causal-wam-ascendc-src.tar.gz # 29 KB 纯源码压缩包（可直接拷贝到新机器一键编译）
├── scripts/
│   ├── verify_ascendc_ops.py        # 编译后 5 秒一键算子加载与 FP32 精度自检
│   └── pack_source.sh               # 重新生成 dist/causal-wam-ascendc-src.tar.gz
└── docs/
    ├── architecture_and_optimizations.md  # 9 个 Ascend C++ 算子与全链路优化原理解析
    ├── benchmarks.md                      # 三专家 & 两专家完整 8 卡性能与数值一致性报告
    └── deployment_guide.md                # 8 卡可写/只读 conda 部署指南、环境变量说明与排错
```

---

## 快速开始（8 卡 0 改动原代码，3 步搞定）

### 情况 1：conda 环境可写（推荐）
```bash
source /usr/local/Ascend/cann-9.1.0/set_env.sh
conda activate <你的训练环境>

# 1. 一键编译并安装插件（约 20-40 秒；910B 请加 SOC_VERSION=Ascend910B4）
pip install --no-build-isolation --no-deps ./causal-wam-ascendc

# 2. 5 秒算子与精度自检
python3 scripts/verify_ascendc_ops.py

# 3. 直接跑原生 8 卡训练命令（无需修改 Causal-WAM-Veomni 任何代码）
export PYTORCH_NPU_ALLOC_CONF="expandable_segments:True"
export MULTI_STREAM_MEMORY_REUSE=2
torchrun --standalone --nproc_per_node=8 tasks/train_causal_cosmos3.py <your_8card_config.yaml>
```

### 情况 2：只读共享 conda 环境（零写入 conda）
```bash
source /usr/local/Ascend/cann-9.1.0/set_env.sh
conda activate <你的训练环境>

bash ./causal-wam-ascendc/build_all.sh
export PYTHONPATH="$(pwd)/causal-wam-ascendc:${PYTHONPATH:-}"
export PYTORCH_NPU_ALLOC_CONF="expandable_segments:True"
export MULTI_STREAM_MEMORY_REUSE=2
torchrun --standalone --nproc_per_node=8 tasks/train_causal_cosmos3.py <your_8card_config.yaml>
```

- 推荐在 8 卡 YAML 中将 `model.accelerator.gradient_checkpointing.enable` 设为 `false`（峰值显存 ~41.6–42.2 GB / 64 GB），获得最高 8 卡吞吐。
- 随时可通过 `CAUSAL_WAM_ASCENDC=0` 一键关闭插件回退原版。
- 详细架构原理、完整性能与精度报告、部署与排错指南请查阅 [docs/](./docs/)。
