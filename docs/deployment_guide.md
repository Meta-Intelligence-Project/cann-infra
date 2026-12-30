# 8 卡部署、开关与卸载指南（原仓 0 改动）

---

## 1. 一键编译安装并启动（原 `Causal-WAM-Veomni` 仓库 0 改动、训练命令 0 改动）

```bash
# 1. 获取源码（直接克隆本仓，或单独拷贝 dist/causal-wam-ascendc-src.tar.gz 解压）
git clone https://github.com/Meta-Intelligence-Project/cann-infra.git
cd cann-infra

# 2. 激活 CANN 与目标 conda 环境
source /usr/local/Ascend/cann-9.1.0/set_env.sh   # 按实际 CANN 路径调整
conda activate <你的训练环境>

# 3. 一键编译并安装（约 20-40 秒，自动探测 CANN / Python / PyTorch / CXX11_ABI）
#    910C 默认 SOC_VERSION=Ascend910_9392；若是 910B 请在命令前加 SOC_VERSION=Ascend910B4
pip install --no-build-isolation --no-deps ./causal-wam-ascendc

# 4. 5 秒算子与精度自检
python3 scripts/verify_ascendc_ops.py

# 5. 直接跑原生 8 卡训练命令（无需修改 Causal-WAM-Veomni 任何代码）
export PYTORCH_NPU_ALLOC_CONF="expandable_segments:True"
export MULTI_STREAM_MEMORY_REUSE=2
torchrun --standalone --nproc_per_node=8 tasks/train_causal_cosmos3.py <your_8card_config.yaml>
```

---

## 2. 如何开关与卸载算子

### 开启 / 关闭总开关（无需卸载、无需重编）
- **开启（默认）**：不传环境变量，或设置 `CAUSAL_WAM_ASCENDC=1`，所有 9 个 Ascend C++ 算子、C++ CSR、Frozen-UND 与 VAE 优化自动生效。
- **彻底关闭（100% 回退原生代码）**：在启动命令前加 `CAUSAL_WAM_ASCENDC=0`：
  ```bash
  CAUSAL_WAM_ASCENDC=0 torchrun --standalone --nproc_per_node=8 tasks/train_causal_cosmos3.py <your_8card_config.yaml>
  ```
  设为 `0` 时，`.pth` 自动挂载 hook 不会注册，训练 100% 走原版实现，效果等同于未安装插件。

### 单独调节或关闭 VAE 批处理（保留 9 个融合算子）
- `COSMOS3_VAE_BATCH_SIZE=8`（默认）：同分辨率 8 条视频合并前向（最快，VAE 瞬时峰值 ~25 GB）
- `COSMOS3_VAE_BATCH_SIZE=4` / `2`：显存减半/四分之一，保留大部分 VAE 加速
- `COSMOS3_VAE_BATCH_SIZE=1`：关闭 VAE 批处理（显存基本回到 Baseline 水平），9 个 Ascend C++ 融合算子依然全部生效

### 彻底卸载算子插件
```bash
pip uninstall -y causal-wam-ascendc
```
卸载后自动清理 `site-packages` 中的包文件与 `.pth` 自动挂载文件，环境完全还原。

---

## 3. 8 卡 YAML 推荐配置（关 GC 拿满 1.36×–1.49×）

在 Ascend 910C（64 GB HBM）上，三专家 `28L-1024` 与两专家（`samples_per_pack: 8`）关闭 Gradient Checkpointing 后峰值显存仅 **41.6–42.2 GB / 64 GB**，可直接省去 28 层反向重算：

```yaml
model:
  accelerator:
    gradient_checkpointing:
      enable: false
```

如果更换更大模型（如 `28L-2048`）或更长序列导致显存超限，切回 `enable: true` 即可自动启用 **Frozen-UND 零重计算**（峰值显存约 ~25 GB；若再配 `COSMOS3_VAE_BATCH_SIZE=4` 可降至 ~15 GB）。

---

## 4. 环境变量完整说明

| 环境变量 | 默认值 | 来源 | 说明 |
| :--- | :---: | :---: | :--- |
| `CAUSAL_WAM_ASCENDC` | `1` | 插件内置 | 总开关。`1` 启用全部 Ascend C++ 算子与优化；`0` 彻底禁用并回退原版。无需重编。 |
| `COSMOS3_VAE_BATCH_SIZE` | `8` | 插件内置 | Wan VAE 批处理大小。按相同分辨率聚合编码，显存吃紧时可改为 `4`/`2`/`1`。 |
| `PYTORCH_NPU_ALLOC_CONF` | 无 | `torch_npu` | 推荐设为 `"expandable_segments:True"`，大幅缓解动态序列长度与 `GC=False` 下的显存碎片。 |
| `MULTI_STREAM_MEMORY_REUSE` | 无 | CANN | 推荐设为 `2`，提升 FSDP2 计算流与 HCCL 通信流之间的 HBM 复用率。 |
| `SOC_VERSION` | `Ascend910_9392` | 编译期 | 目标芯片型号：910C 用 `Ascend910_9392`，910B 可覆盖为 `Ascend910B4` 等。 |

---

## 5. 常见问题排查

1. **新机器编译报 `undefined symbol`（PyTorch ABI 不一致）**：
   - `build_all.sh` 已自动通过 `torch._C._GLIBCXX_USE_CXX11_ABI` 探测当前环境的 ABI。请确保编译时与运行时使用的是**同一个 conda 环境**。
2. **找不到 `libcausal_wam_kernels.so`**：
   - `build_all.sh` 已将其复制至 `causal_wam_ascendc/` 并写入 `-Wl,-rpath,'$ORIGIN'`，无需配置 `LD_LIBRARY_PATH`。
3. **多卡启动卡死或设备错位**：
   - `ASCEND_RT_VISIBLE_DEVICES` 必须严格按升序填写（如 `0,1,2,3,4,5,6,7` 或 `8,9,10,11,12,13,14,15`），不可乱序。
4. **同构集群免编译分发**：
   - 若多台机器的架构（`aarch64`）、芯片（910C）、CANN、Python 及 PyTorch 版本完全一致，可在一台机器执行 `pip wheel --no-build-isolation --no-deps ./causal-wam-ascendc` 打出 `.whl`，其余机器直接 `pip install causal_wam_ascendc-*.whl` 零秒安装。
