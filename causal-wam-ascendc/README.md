# causal-wam-ascendc (8-Card Zero-Modification Plugin)

Zero-modification Ascend C++ kernel acceleration plugin for `Causal-WAM-Veomni` (supports both 3-expert `feat/frame-wise-sampling-triple-expert` and 2-expert `feat/frame-wise-sampling` on Ascend 910C / 910B).

- **0 lines modified** in `Causal-WAM-Veomni` (`git status` stays completely clean)
- **0 changes** to your `torchrun` training command
- Includes all **9 Ascend C++ kernels**, C++ CSR builder, Frozen-UND zero-recomputation, and Wan VAE encoder fusion + batched encoding (`COSMOS3_VAE_BATCH_SIZE=8`)
- Instant rollback at any time via `CAUSAL_WAM_ASCENDC=0`

---

## Option A: Writable Conda Environment (Recommended)

One command compiles all 9 Ascend C++ kernels and installs a lightweight `.pth` autoloader into `site-packages`:

```bash
source /usr/local/Ascend/cann-9.1.0/set_env.sh   # adjust to your CANN path
conda activate causal-wam-veomni

# Build & install (for 910B, prepend SOC_VERSION=Ascend910B4)
pip install --no-build-isolation --no-deps ./causal-wam-ascendc
```

Verify installation:

```bash
python3 -c "import torch, torch_npu, causal_wam_ascendc.ops as ops; print('enabled:', ops.is_ascendc_enabled(), 'ops:', [x for x in dir(ops._C) if not x.startswith('_')])"
```

Launch your original 8-card training command directly (no code or script changes needed):

```bash
export CAUSAL_WAM_ASCENDC=1
export COSMOS3_VAE_BATCH_SIZE=8
export PYTORCH_NPU_ALLOC_CONF="expandable_segments:True"
export MULTI_STREAM_MEMORY_REUSE=2

torchrun --standalone --nproc_per_node=8 tasks/train_causal_cosmos3.py <your_8card_config.yaml>
```

---

## Option B: Read-Only Shared Conda Environment (Zero Writes to Conda)

If the conda environment is read-only (e.g. shared `/mnt/sfs_turbo/...`):

```bash
source /usr/local/Ascend/cann-9.1.0/set_env.sh
conda activate causal-wam-veomni

# Compile locally in-place (builds causal_wam_ascendc/_causal_wam_ascendc*.so + libcausal_wam_kernels.so)
bash ./causal-wam-ascendc/build_all.sh
```

Then simply prepend the package directory to `PYTHONPATH` when running your original training command (Python automatically loads `sitecustomize.py` at startup):

```bash
export PYTHONPATH=/path/to/causal-wam-ascendc:${PYTHONPATH:-}
export CAUSAL_WAM_ASCENDC=1
export COSMOS3_VAE_BATCH_SIZE=8
export PYTORCH_NPU_ALLOC_CONF="expandable_segments:True"
export MULTI_STREAM_MEMORY_REUSE=2

torchrun --standalone --nproc_per_node=8 tasks/train_causal_cosmos3.py <your_8card_config.yaml>
```

---

## Recommended 8-Card Tuning Tip

In your training YAML, if peak VRAM allows (~41.6 GB / 64 GB on 910C for `causal_cosmos3_edge_action_28l_1024`), set:

```yaml
model:
  accelerator:
    gradient_checkpointing:
      enable: false
```

Measured 8-card steady-state speedups on `causal_cosmos3_edge_action_28l_1024` (`egosuite_demo_v1`):
- Baseline (`CAUSAL_WAM_ASCENDC=0, GC=True`): `3.102s/step` (med `2.975s`)
- Plugin (`CAUSAL_WAM_ASCENDC=1, GC=True`): `2.469s/step` (med `2.306s`, **1.26x–1.29x**)
- Plugin (`CAUSAL_WAM_ASCENDC=1, GC=False`): `2.279s/step` (med `2.111s`, **1.36x–1.41x**)
