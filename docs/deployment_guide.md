# 8 卡部署与使用指南（原仓 0 改动）

---

## 1. 一键编译安装（原 `Causal-WAM-Veomni` 仓库 0 改动、训练命令 0 改动）

### 方式 A：新机器 conda 环境可写（推荐）

```bash
# 1. 获取源码（直接克隆本仓，或单独拷贝 dist/causal-wam-ascendc-src.tar.gz 解压）
git clone https://github.com/Meta-Intelligence-Project/cann-infra.git
cd cann-infra

# 2. 激活 CANN 与目标 conda 环境
source /usr/local/Ascend/cann-9.1.0/set_env.sh   # 按实际 CANN 路径调整
conda activate causal-wam-veomni

# 3. 一键编译并安装（自动探测 CANN / Python / PyTorch / CXX11_ABI，并写入 .pth 自动挂载钩子）
#    910C 默认 SOC_VERSION=Ascend910_9392；若是 910B 请在命令前加 SOC_VERSION=Ascend910B4
pip install --no-build-isolation --no-deps ./causal-wam-ascendc

# 4. 运行 5 秒自检（验证全部 9 个算子加载与数值精度）
python3 scripts/verify_ascendc_ops.py
```

安装完成后，直接进入你的原生 `Causal-WAM-Veomni` 仓库执行原有 8 卡启动命令即可：

```bash
export PYTORCH_NPU_ALLOC_CONF="expandable_segments:True"
export MULTI_STREAM_MEMORY_REUSE=2
export CAUSAL_WAM_ASCENDC=1        # 默认就是 1；设为 0 可一键关闭所有优化回退原版
export COSMOS3_VAE_BATCH_SIZE=8    # 默认就是 8；高分辨率显存吃紧时可调小为 4 或 2

torchrun --standalone --nproc_per_node=8 tasks/train_causal_cosmos3.py <your_8card_config.yaml>
```

---

### 方式 B：新机器是只读共享 conda 环境（不对 conda 写入任何文件）

```bash
source /usr/local/Ascend/cann-9.1.0/set_env.sh
conda activate causal-wam-veomni

# 1. 就地一键编译（生成 causal-wam-ascendc/causal_wam_ascendc/_causal_wam_ascendc*.so 与 libcausal_wam_kernels.so）
bash ./causal-wam-ascendc/build_all.sh

# 2. 自检
PYTHONPATH="$(pwd)/causal-wam-ascendc" python3 scripts/verify_ascendc_ops.py

# 3. 训练时只需把插件目录加到 PYTHONPATH 最前面（Python 启动自动加载 sitecustomize.py）
export PYTHONPATH="$(pwd)/causal-wam-ascendc:${PYTHONPATH:-}"
export PYTORCH_NPU_ALLOC_CONF="expandable_segments:True"
export MULTI_STREAM_MEMORY_REUSE=2
torchrun --standalone --nproc_per_node=8 tasks/train_causal_cosmos3.py <your_8card_config.yaml>
```

---

## 2. 8 卡 YAML 推荐配置（关 GC 拿满 1.36×–1.49×）

在 Ascend 910C（64 GB HBM）上，三专家 `28L-1024` 与两专家（`samples_per_pack: 8`）关闭 Gradient Checkpointing 后峰值显存仅 **41.6–42.2 GB / 64 GB**，可直接省去 28 层反向重算：

```yaml
model:
  accelerator:
    gradient_checkpointing:
      enable: false
```

如果更换更大模型（如 `28L-2048`）或更长序列导致显存超限，切回 `enable: true` 即可自动启用 **Frozen-UND 零重计算**（峰值显存约 ~25 GB）。

---

## 3. 环境变量完整说明

| 环境变量 | 默认值 | 来源 | 说明 |
| :--- | :---: | :---: | :--- |
| `CAUSAL_WAM_ASCENDC` | `1` | 插件内置 | 总开关。`1` 启用全部 Ascend C++ 算子与优化；`0` 彻底禁用并回退原版。无需重编。 |
| `COSMOS3_VAE_BATCH_SIZE` | `8` | 插件内置 | Wan VAE 批处理大小。按相同分辨率聚合编码，高分辨率 OOM 时可改为 `4`/`2`/`1`。 |
| `PYTORCH_NPU_ALLOC_CONF` | 无 | `torch_npu` | 推荐设为 `"expandable_segments:True"`，大幅缓解动态序列长度与 `GC=False` 下的显存碎片。 |
| `MULTI_STREAM_MEMORY_REUSE` | 无 | CANN | 推荐设为 `2`，提升 FSDP2 计算流与 HCCL 通信流之间的 HBM 复用率。 |
| `SOC_VERSION` | `Ascend910_9392` | 编译期 | 目标芯片型号：910C 用 `Ascend910_9392`，910B 可覆盖为 `Ascend910B4` 等。 |
| `CAUSAL_WAM_NO_PTH` | `0` | 安装期 | 设为 `1` 时 `pip install` 不写入 `.pth` 自动挂载文件（改为手动 `import causal_wam_ascendc; causal_wam_ascendc.patch_veomni()`）。 |

---

## 4. 常见问题排查

1. **新机器编译报 `undefined symbol`（PyTorch ABI 不一致）**：
   - `build_all.sh` 已自动通过 `torch._C._GLIBCXX_USE_CXX11_ABI` 探测当前环境的 ABI。请确保编译时与运行时使用的是**同一个 conda 环境**。
2. **找不到 `libcausal_wam_kernels.so`**：
   - `build_all.sh` 已将其复制至 `causal_wam_ascendc/` 并写入 `-Wl,-rpath,'$ORIGIN'`，无需配置 `LD_LIBRARY_PATH`。若手动移动 `.so`，请保证两个 `.so` 位于同一目录。
3. **多卡启动卡死或设备错位**：
   - `ASCEND_RT_VISIBLE_DEVICES` 必须严格按升序填写（如 `0,1,2,3,4,5,6,7` 或 `8,9,10,11,12,13,14,15`），不可乱序。
4. **同构集群免编译分发**：
   - 若多台机器的架构（`aarch64`）、芯片（910C）、CANN、Python 及 PyTorch 版本完全一致，可在一台机器执行 `pip wheel --no-build-isolation --no-deps ./causal-wam-ascendc` 打出 `.whl`，其余机器直接 `pip install causal_wam_ascendc-*.whl` 零秒安装。
