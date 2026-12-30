# causal-wam-ascendc (8-Card Zero-Modification Plugin)

Zero-modification Ascend C++ kernel acceleration plugin for `Causal-WAM-Veomni` (supports both 3-expert `feat/frame-wise-sampling-triple-expert` and 2-expert `feat/frame-wise-sampling` on Ascend 910C / 910B).

- **0 lines modified** in `Causal-WAM-Veomni` (`git status` stays completely clean)
- **0 changes** to your `torchrun` training command
- Includes all **9 Ascend C++ kernels**, C++ CSR builder, Frozen-UND zero-recomputation, and Wan VAE encoder fusion + batched encoding (`COSMOS3_VAE_BATCH_SIZE=8`)

---

## Install & Run

```bash
source /usr/local/Ascend/cann-9.1.0/set_env.sh
conda activate <your_env>

# 1. Build & install (for 910B, prepend SOC_VERSION=Ascend910B4)
pip install --no-build-isolation --no-deps ./causal-wam-ascendc

# 2. Verify installation (5s self-test)
python3 ../scripts/verify_ascendc_ops.py

# 3. Run your original 8-card training command directly
export PYTORCH_NPU_ALLOC_CONF="expandable_segments:True"
export MULTI_STREAM_MEMORY_REUSE=2
torchrun --standalone --nproc_per_node=8 tasks/train_causal_cosmos3.py <your_8card_config.yaml>
```

---

## Toggle On/Off & Uninstall

- **Enable (default)**: enabled automatically after installation (`CAUSAL_WAM_ASCENDC=1`).
- **Disable completely (100% fallback to original code, no uninstall/rebuild needed)**:
  ```bash
  CAUSAL_WAM_ASCENDC=0 torchrun --standalone --nproc_per_node=8 tasks/train_causal_cosmos3.py <your_8card_config.yaml>
  ```
- **Tune or disable VAE batching only (keep all 9 Ascend C++ kernels enabled)**:
  ```bash
  COSMOS3_VAE_BATCH_SIZE=4 torchrun --standalone --nproc_per_node=8 tasks/train_causal_cosmos3.py <your_8card_config.yaml>
  # Set COSMOS3_VAE_BATCH_SIZE=1 to disable VAE batching completely
  ```
- **Uninstall completely**:
  ```bash
  pip uninstall -y causal-wam-ascendc
  ```
