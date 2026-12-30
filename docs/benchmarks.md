# 8 卡性能基准测试与数值一致性报告

所有测试均在华为云 ModelArts **8× Ascend 910C（`Ascend910_9392`，64 GB HBM / 卡）+ CANN 9.1.0 + PyTorch 2.10.0 / `torch_npu 2.10.0` + FSDP2（BF16 参数、FP32 归约）** 环境下实测完成。

- **模型权重**：`Cosmos3-Edge`
- **数据集**：`egosuite_demo_v1`（`stage=action`, `samples_per_pack=8`, `max_blocks=4`, `actions_per_block=32`）
- **计时口径**：8-step 训练中去除 Step 1 编译/冷启动，统计 **Steps 2–8 稳态均值（Mean）与中位数（Median）**。

---

## 1. 三专家分支 8 卡实测（`feat/frame-wise-sampling-triple-expert` @ `4be271c`）

配置：`causal_cosmos3_edge_action_28l_1024.json`（28 层独立 Action Expert，`action_hidden_size=1024`，`action_expert_init=random`）。

| 配置（8× Ascend 910C） | 整步耗时 Mean (Median) | VAE | Forward | Backward | Other | 峰值显存 | 整步提速 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline** (`CAUSAL_WAM_ASCENDC=0, GC=True`) | **3.102s** (2.975s) | 1.068s | 0.612s | 1.297s | 0.125s | 10.98 GB | 1.00× |
| **8 卡零改动插件** (`CAUSAL_WAM_ASCENDC=1, GC=True`) | **2.469s** (2.306s) | **0.720s** | **0.526s** | **1.041s** | 0.183s | 25.06 GB | **1.26×** (med **1.29×**) |
| **8 卡零改动插件 + `GC=False`** *(8 卡推荐)* | **2.279s** (2.111s) | **0.715s** | 0.606s* | **0.778s** | 0.180s | 41.63 GB | **1.36×** (med **1.41×**) |

*\*注：`GC=False` 均值中 Forward 含 Step 2 首次缓存抖动；无抖动稳态 Forward 为 `0.452s`，稳态 `Forward + Backward ≈ 1.233s`。*

### 三专家模块级提速拆解
- **VAE 编码器**：`1.068s → 0.715s`（**1.49×**，省 `0.353s/step`）
- **DiT 算子 + Frozen-UND（`GC=True`）**：`1.909s → 1.567s`（**1.22×**，省 `0.342s/step`）
- **DiT 算子 + `GC=False`**：`1.909s → 1.384s`（无抖动稳态 `1.233s`，**1.38×–1.55×**，省 `0.525s–0.676s/step`）

---

## 2. 两专家分支 8 卡实测（`feat/frame-wise-sampling`）

配置：`causal_cosmos3_edge.json`（共享 GEN Expert，`action_interface=shared`）。

| 配置（8× Ascend 910C） | 整步耗时 Mean (Median) | VAE | DiT (Fwd + Bwd) | 峰值显存 | 整步提速 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline** (`CAUSAL_WAM_ASCENDC=0, GC=True`) | **2.978s** | 1.066s | 1.821s (`0.529 + 1.292`) | ~10.8 GB | 1.00× |
| **8 卡零改动插件** (`CAUSAL_WAM_ASCENDC=1, GC=True`) | **2.190s** (2.164s) | **0.720s** | ~1.35s | ~24.5 GB | **1.36×** (med **1.38×**) |
| **8 卡零改动插件 + `GC=False`** *(8 卡推荐)* | **2.002s** (1.973s) | **0.715s** | ~1.15s | 42.19 GB | **1.49×** (med **1.51×**) |

### 两专家模块级提速拆解
- **VAE 编码器**：`1.066s → 0.715s`（**1.49×**，省 `0.351s/step`）
- **DiT 算子 + Frozen-UND（`GC=True`）**：`1.821s → ~1.35s`（**1.35×**，省 `~0.47s/step`）
- **DiT 算子 + `GC=False`**：`1.821s → ~1.15s`（**1.58×**，省 `~0.67s/step`）

---

## 3. 数值一致性验证汇总

### 3.1 单算子 vs FP32 基准
- **`FusedReLU2` (F+B)**：与 PyTorch 逐 bit 一致（`max_abs_diff = 0.0`）
- **`FusedDualGatherKV`**：与 `index_select` 逐 bit 一致（`max_abs_diff = 0.0`）
- **`FusedAddRmsNorm`**：输出 `cos = 0.999995 vs FP32`（高于未融合 BF16 Baseline 的 `0.999994`），`dx / dw cos = 1.000000`
- **`FusedQKRmsNormRope`（`Hq=16, Hk=8` 与 `Hq=8, Hk=8`）及 `FusedKRmsNormRope`**：前向 `oq/ok` 与反向 `dq/dk/dwq/dwk` 全部 `cos = 0.999993 – 0.999995 vs FP32`
- **`FusedSingleKVAttention + C++ CSR + FusedReLU2 + Frozen-UND`**：28 层全网梯度 `mean_cos = 0.999960`，`min_cos = 0.999406`

### 3.2 三种 `ExpertMode` 端到端单卡验证（`CAUSAL_WAM_ASCENDC=0` vs `1`）
- **Wan VAE 编码器**：`min_cos_sim = 0.999948`
- **`JOINT_ACTION`（三专家 `28l_1024`）**：Loss 相对误差 `1.79e-4`（`video=5.75e-4, action=1.27e-4`）；Action Expert 290 个参数梯度 `mean_cos = 0.999966`（`min_cos = 0.999031`）
- **`SKIP_ACTION`（三专家 `15l_1024`, `Hq=8`）**：Loss 相对误差 `1.33e-4`；Action Expert 160 个参数梯度 `mean_cos = 0.998724`
- **`SHARED_ACTION`（两专家回归）**：Loss 相对误差 `5.36e-5`

### 3.3 8 卡 FSDP2 8 步训练 Loss 对齐（三专家 `28l_1024`）
| 阶段 | Step 1 Total Loss (grad_norm) | Step 8 Total Loss (Video / Action) |
| :--- | :---: | :---: |
| **Baseline (`CAUSAL_WAM_ASCENDC=0`)** | `26.19186` (`337.83`) | `10.24185` (`2.34342` / `7.89843`) |
| **8 卡插件 (`GC=True`)** | `26.18415` (`337.72`) | `10.20993` (`2.34244` / `7.86748`) |
| **8 卡插件 (`GC=False`)** | `26.18415` (`337.72`) | `10.20993` (`2.34244` / `7.86748`) |

> 优化后的 `GC=True` 与 `GC=False` 在全部 8 步的 Loss 与梯度范数上**逐 bit 完全一致**。
