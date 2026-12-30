# Out-of-Process Disaggregated Async VAE Service (12 / 16 NPU)

将 Wan VAE 编码完全剥离至独立物理 NPU 进程（4 卡或 8 卡），与 8 卡 DiT FSDP2 训练进程通过 **`/dev/shm` 零拷贝共享内存 + Unix Domain Socket** 形成双缓冲异步流水线，将训练循环中的 VAE 阻塞耗时从 **1.068s → 0.001s（隐藏 99.9%）**。

## 为什么必须「跨进程」，而不能用「进程内多线程」？

在昇腾 `torch_npu` 架构下，**单个 Python 进程只维护一条全局 C++ ACL TaskQueue**。如果在同一训练进程里开后台线程去另一张卡跑 VAE：
1. 后台线程向 VAE 卡提交算子时，仍需与主线程争抢同一把全局 TaskQueue 锁与同步队列，导致实际执行退化为串行（实测几乎无并行收益）；
2. 自定义 Ascend C++ 算子若未在目标卡上下文内 launch，还可能出现流/指针错配。

因此将 VAE 放到**独立 OS 进程**（[vae_async_service.py](./vae_async_service.py)），每个进程独占各自的 `torch_npu` ACL TaskQueue 与 HBM，实现真正物理级硬件并行。

## 架构与数据流

```text
[DiT Rank r (NPU 8+r)]                     [VAE Server (NPU r % NUM_VAE)]
   │                                            │
   ├─ Step t 开始前：prefetch Step t+1 视频      │
   ├─ 写入 /dev/shm 共享内存 (~2ms)              │
   ├─ 通过 Unix Socket 发送 shm_name ──────────►├─ 零拷贝读取视频，Batch=8 编码
   │                                            ├─ (910C + FusedChannelRmsNormSiLU)
   ├─ 同步并行执行 Step t DiT Forward+Backward   │  (~0.68s，完全隐藏在 DiT ~1.23s 中)
   │  (~1.23s，完全无 VAE 阻塞！)                ├─ 写入 latent 到 /dev/shm
   │                                            │
   ├─ Step t 结束，recv latent shm_name ◄───────┘
   └─ D2H/H2D 极速拷入 DiT NPU (~1ms) -> 开始 Step t+1
```

## 实测效果（8 卡 DiT + 4/8 卡 VAE，Ascend 910C）

| 模型分支 | 拓扑配置 | VAE 等待耗时 | 整步耗时 | 相对 8 卡 Baseline 加速 |
| :--- | :---: | :---: | :---: | :---: |
| **三专家 `28L-1024`** (`GC=False`) | 8 VAE + 8 DiT (16 NPU) | **0.001s** | **1.356s** (med 1.327s) | **2.29×** (vs 3.102s) |
| **双专家** (`GC=True`) | 4 VAE + 8 DiT (12 NPU) | **0.002s** | **1.526s** | **1.95×** (vs 2.978s) |
| **双专家** (`GC=True`) | 8 VAE + 8 DiT (16 NPU) | **0.001s** | **1.482s** | **2.01×** (vs 2.978s) |
| **双专家** (`GC=False`) | 8 VAE + 8 DiT (16 NPU) | **0.001s** | **1.239s** | **2.40×** (vs 2.978s) |

## 启动方式

需在 `Causal-WAM-Veomni` 的 `dit_trainer.py` 与 `modeling_cosmos3_condition.py` 中启用 `COSMOS3_VAE_PARALLEL_MODE=offload_server` 对接 `AsyncVAEProcessClient`，然后一键启动：

```bash
VEOMNI_REPO=/path/to/Causal-WAM-Veomni \
VAE_PATH=/path/to/Cosmos3-Edge/vae \
bash disaggregated-vae/launch_disagg_vae.sh 8 /path/to/train.yaml /path/to/output_dir
```

> **注意**：`ASCEND_RT_VISIBLE_DEVICES` 必须严格按升序排列（如 `8,9,10,11,12,13,14,15`），不可逆序。
