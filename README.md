# cann-infra

面向华为昇腾 **Ascend 910C / 910B（CANN 9.1.0+）** 的 `Causal-WAM-Veomni` 训练基础设施与 Ascend C++ 算子加速库，支持 **三专家（`feat/frame-wise-sampling-triple-expert`）** 与 **双专家（`feat/frame-wise-sampling`）** 架构。

- **8 卡训练：0 行改动原仓代码、0 改动启动命令**，一行命令在新机器编译安装，实测提速 **1.36×–1.41×**（双专家 **1.49×**）。
- **12/16 卡训练：跨进程异步解耦 VAE 服务**，将 VAE 阻塞耗时从 `1.068s` 压至 `0.001s`，实测提速 **2.29×–2.40×**。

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
├── disaggregated-vae/               # 12/16 卡跨进程异步 VAE 解耦服务 (/dev/shm + Unix Socket)
│   ├── vae_async_service.py
│   ├── launch_disagg_vae.sh
│   └── README.md
├── scripts/
│   ├── verify_ascendc_ops.py        # 编译后 5 秒一键算子加载与 FP32 精度自检
│   └── pack_source.sh               # 重新生成 dist/causal-wam-ascendc-src.tar.gz
└── docs/
    ├── architecture_and_optimizations.md  # 9 个 Ascend C++ 算子与全链路优化原理解析
    ├── benchmarks.md                      # 三专家 & 双专家实测性能表与数值一致性报告
    └── deployment_guide.md                # 8 卡 / 16 卡部署指南、环境变量说明与排错手册
```

---

## 核心实测性能总览（Ascend 910C，FSDP2，`egosuite_demo_v1`）

### 三专家 `causal_cosmos3_edge_action_28l_1024`（`feat/frame-wise-sampling-triple-expert`）

| 配置 | 卡数 | 整步耗时 Mean (Median) | VAE | Forward | Backward | 峰值显存 | 加速比 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline** (`CAUSAL_WAM_ASCENDC=0, GC=True`) | 8 NPU | **3.102s** (2.975s) | 1.068s | 0.612s | 1.297s | 10.98 GB | 1.00× |
| **8 卡零改动插件** (`GC=True`) | 8 NPU | **2.469s** (2.306s) | **0.720s** | **0.526s** | **1.041s** | 25.06 GB | **1.26×** (med **1.29×**) |
| **8 卡零改动插件 + `GC=False`** *(8 卡推荐)* | 8 NPU | **2.279s** (2.111s) | **0.715s** | 0.606s | **0.778s** | 41.63 GB | **1.36×** (med **1.41×**) |
| **插件 + 跨进程异步 VAE (`8v+8d, GC=False`)** | 16 NPU | **1.356s** (1.327s) | **0.001s** | **0.452s** | **0.781s** | 40.32 GB | **2.29×** |

---

## 快速开始（8 卡 0 改动原代码，3 步搞定）

### 情况 1：conda 环境可写（推荐）
```bash
source /usr/local/Ascend/cann-9.1.0/set_env.sh
conda activate <你的训练环境>

# 1. 一键编译并安装插件（约 20-40 秒）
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

- 随时可通过 `CAUSAL_WAM_ASCENDC=0` 一键关闭插件回退原版。
- 详细架构原理、完整双/三专家 Benchmark、环境变量说明与排错指南请查阅 [docs/](./docs/)。
