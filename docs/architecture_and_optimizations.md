# 架构与逐项优化技术文档（Ascend 910C / CANN 9.1.0）

本文档详述针对 `Causal-WAM-Veomni`（支持双专家 `feat/frame-wise-sampling` 与三专家 `feat/frame-wise-sampling-triple-expert`）在华为昇腾 **Ascend 910C（48 AIV cores / die，64 GB HBM）** 上构建的全套基础设施与 Ascend C++ 算子优化。

---

## 1. 9 个原生 Ascend C++ 核函数清单

所有核函数位于 `causal-wam-ascendc/kernels/`，通过 `ascendc.cmake` 编译为静态核函数库并链接进 `libcausal_wam_kernels.so`，由 PyBind11 扩展 `_causal_wam_ascendc*.so` 暴露至 PyTorch/NPU。

| # | 核函数文件 | 融合对象 / 作用 | 核心硬件优化技术 | 单算子实测加速 | 精度验证 |
| :-: | :--- | :--- | :--- | :---: | :---: |
| 1 | `fused_relu2_fwd.cpp` | `MLP` 三专家 ReLU² 前向 | 单 Pass BF16→FP32→`Max(0)`→`Mul`→BF16，省去中间张量写回 HBM | **6.46×** (F+B) | `max_diff = 0.0` (bit-exact) |
| 2 | `fused_relu2_bwd.cpp` | `MLP` 三专家 ReLU² 反向 | 融合梯度掩码与 `2 * relu(x) * dy` | 同上 | `max_diff = 0.0` (bit-exact) |
| 3 | `fused_dual_gather_kv.cpp` | Attention 变长 KV Gather（同时支持双表与三专家单表域序 `n_u=0`） | 48 核并行一次性同时搬运 K 和 V，替代两次 `index_select` 与中间拼接 | **6.57×** | `max_diff = 0.0` (bit-exact) |
| 4 | `fused_csr_reduce_kv.cpp` | Attention 反向 KV 梯度归约 | **零原子操作（Zero-Atomic）CSR 倒排索引**：每个 AIV 核独占连续行区间（边负载均衡），完全消除 `index_add_` 的原子写冲突 | **4.44×** | FP32 累加，`cos > 0.99999` |
| 5 | `fused_rope_fwd.cpp` | Q/K 3D M-RoPE 前向 | `BinaryRepeatParams` 全向量化旋转，单次 launch 同时完成 Q 与 K 旋转 | **2.62×** vs `npu_rotary_mul` | `cos = 0.999995` vs FP32 |
| 6 | `fused_rope_bwd.cpp` | Q/K 3D M-RoPE 反向 | 向量化逆旋转，消除多算子启动开销 | **4.77×** | `cos = 0.999995` vs FP32 |
| 7 | `fused_qk_rmsnorm_rope_fwd.cpp` | QK-RMSNorm + 3D M-RoPE 融合前向 | 硬件 `Brcb` 向量广播 + `src1BlkStride=0`，在 UB 内 FP32 直连 RMSNorm 与 RoPE（省去中间 BF16 落盘与截断）；支持 `Hq=16, Hk=8`（28L）与 `Hq=8, Hk=8`（15L）及单独 `k_norm_und_for_gen` | **1.55×** (F+B vs Baseline)<br>**1.36×** vs `npu_rms_norm+fused_rope` | `cos = 0.999994–0.999995` vs FP32 |
| 8 | `fused_qk_rmsnorm_rope_bwd.cpp` | QK-RMSNorm + 3D M-RoPE 融合反向 | 3–4 个 TQue 精简事件预算（避免 507034 超时）+ 192KB UB 紧凑分块（`TOK_TILE=3`）+ UB 二叉树归约 `dw` 部分和 | 同上 | `dq/dk/dwq/dwk cos = 0.999993–0.999995` vs FP32 |
| 9 | `fused_channel_rmsnorm_silu.cpp` | Wan VAE 编码器 `WanRMS_norm + SiLU` 融合 | 2-Pass 双缓冲 4KB 空间分块流式计算（`S_TILE=2048`），将原来多次非连续 permute/norm/silu 合并为单 Pass NCHW 原地通道归一化+激活 | **1.92× – 3.04×**（按分辨率） | `min_cos = 0.999948`（全 VAE 端到端） |

---

## 2. 其他核心 Infra 与模型图级优化

### 2.1 C++ 倒排索引构造器（`build_csr_from_kv_indexes_cpp`）
- 位于 `causal-wam-ascendc/csrc/torch_bindings.cpp`。
- 针对三专家分支的 `domain_order_kv=True`（`gen_plan`、`action_plan`、`video_only_plan`），在 CPU 侧用 C++ `O(N)` 计数排序快速构建 CSR 倒排表与 48 核边负载均衡分界表（`core_ranges`），单次构表 < 0.5ms，供 `fused_csr_reduce_kv` 零原子归约使用。

### 2.2 残差 + RMSNorm 融合（`fused_add_rmsnorm`）
- 利用昇腾原生 `torch_npu.npu_add_rms_norm` 与 `npu_rms_norm_backward`，将 UND、Video GEN、Action Expert 三路 Post-Attention 的 `x + residual` 与 `RMSNorm` 合并为单核计算，省去一次大张量 HBM 读写。

### 2.3 Text Understanding 零拷贝 Attention
- 当 pack 内文本 token 按样本连续排列（`_is_text_identity(layout) == True`）时，直接对连续 Q/K/V 调用 `npu_fusion_attention`，跳过无意义的 `index_select` 和 `index_copy`。

### 2.4 FSDP2 安全的 Frozen-UND 零重计算（`GC=True` 时生效）
- 在 `train_generation_only=True` 阶段，UND（文本理解分支）参数全部冻结（`requires_grad=False`）。
- 原版对整个 `Cosmos3DecoderLayer` 做 `checkpoint`，导致反向传播时冻结的 UND 分支也被白白重算一遍。
- 优化后在 `Cosmos3DecoderLayer.forward` 中先用 `with torch.no_grad():` 执行 UND 分支，仅对 `(gen, act)` 双流做 `checkpoint`，完全兼容 FSDP2 参数管理。

### 2.5 Wan VAE 编码器全链路优化（8 卡无需改训练循环）
1. **算子融合**：将 `WanRMS_norm` 与 `WanResidualBlock` 中的 `norm + SiLU` 替换为 `FusedChannelRmsNormSiLU`。
2. **原生空间 Padding**：`WanCausalConv3d` 将对称 HW 空间 padding 直接下沉到 `F.conv3d(..., padding=(0, h_t, w_l))`，消除大张量 `F.pad` 内存拷贝。
3. **末块跳过冗余 Cache Clone**：编码最后一个时间分块时设置 `_skip_cache_write=True`，避免多余的 `.clone()` 与 `torch.cat`。
4. **同分辨率批量编码（`COSMOS3_VAE_BATCH_SIZE=8`）**：按视频形状分组，将同一 pack 内 8 条视频合并成单次 `batch=8` 前向，大幅拉高 AI Core 利用率，单卡 VAE 从 **1.068s → 0.715s（1.49×）**。

### 2.6 关闭 Gradient Checkpointing（`GC=False`，8 卡最优收益）
- 910C 单卡拥有 64 GB HBM。实测三专家 `28L-1024` 在 FSDP2 + `GC=False` 下峰值显存仅 **41.63 GB / 64 GB**（留有 > 22 GB 安全余量）。
- 关闭 GC 后彻底消除 28 层反向重计算，Backward 耗时从 **1.041s → 0.778s**，8 卡整步耗时进一步降至 **2.279s（中位数 2.111s，1.36×–1.41×）**。

### 2.7 跨进程异步解耦 VAE 服务（12 / 16 卡，详见 `disaggregated-vae/`）
- 利用独立 OS 进程规避 `torch_npu` 单进程全局 ACL TaskQueue 串行瓶颈，通过 `/dev/shm` + Unix Socket 实现 Step `t+1` 的 VAE 与 Step `t` 的 DiT 完全物理重叠，将 VAE 阻塞耗时从 **1.068s → 0.001s**，整步提速至 **2.29×（三专家）– 2.40×（双专家）**。
