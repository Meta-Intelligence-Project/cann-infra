"""Ascend C++ custom operators & autograd wrappers for Causal-WAM-Veomni on Ascend 910C/910B.

Controlled by environment variable CAUSAL_WAM_ASCENDC (default "1" when compiled extension is available).
Set CAUSAL_WAM_ASCENDC=0 to disable all custom operators and revert cleanly to upstream PyTorch/CANN ops.
"""

from __future__ import annotations

import os
import sys

import torch
import torch.nn.functional as F

try:
    import torch_npu
except ImportError:
    torch_npu = None

_C = None
try:
    from . import _causal_wam_ascendc as _C  # packaged alongside ops.py
except ImportError:
    _alt_dir = os.environ.get("CAUSAL_WAM_ASCENDC_DIR", "")
    if _alt_dir and os.path.isdir(_alt_dir) and _alt_dir not in sys.path:
        sys.path.insert(0, _alt_dir)
    try:
        import _causal_wam_ascendc as _C  # type: ignore[no-redef]
    except ImportError:
        _C = None


def is_ascendc_enabled() -> bool:
    if _C is None:
        return False
    return os.environ.get("CAUSAL_WAM_ASCENDC", "1") not in ("0", "false", "False", "")


class _FusedRelu2Fn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        x_c = x.contiguous()
        ctx.save_for_backward(x_c)
        return _C.fused_relu2_fwd(x_c)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (x_c,) = ctx.saved_tensors
        return _C.fused_relu2_bwd(grad_output.contiguous(), x_c)


def fused_relu2(x: torch.Tensor) -> torch.Tensor:
    if (
        is_ascendc_enabled()
        and x.device.type == "npu"
        and x.dtype == torch.bfloat16
        and x.numel() > 0
        and x.numel() % 16 == 0
    ):
        return _FusedRelu2Fn.apply(x)
    return F.relu(x).square()


class _FusedRopeQKFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
        cos_c = cos.contiguous()
        sin_c = sin.contiguous()
        ctx.save_for_backward(cos_c, sin_c)
        return _C.fused_rope_fwd(q.contiguous(), k.contiguous(), cos_c, sin_c)

    @staticmethod
    def backward(ctx, dq: torch.Tensor, dk: torch.Tensor):
        cos_c, sin_c = ctx.saved_tensors
        dq_in, dk_in = _C.fused_rope_bwd(dq.contiguous(), dk.contiguous(), cos_c, sin_c)
        return dq_in, dk_in, None, None


class _FusedRopeSingleFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
        cos_c = cos.contiguous()
        sin_c = sin.contiguous()
        ctx.save_for_backward(cos_c, sin_c)
        empty = torch.empty(0, device=x.device, dtype=x.dtype)
        _, out_x = _C.fused_rope_fwd(empty, x.contiguous(), cos_c, sin_c)
        return out_x

    @staticmethod
    def backward(ctx, dx: torch.Tensor):
        cos_c, sin_c = ctx.saved_tensors
        empty = torch.empty(0, device=dx.device, dtype=dx.dtype)
        _, dx_in = _C.fused_rope_bwd(empty, dx.contiguous(), cos_c, sin_c)
        return dx_in, None, None


def can_use_fused_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> bool:
    return (
        is_ascendc_enabled()
        and x.device.type == "npu"
        and x.dtype == torch.bfloat16
        and cos.dtype == torch.bfloat16
        and sin.dtype == torch.bfloat16
        and x.ndim == 3
        and x.shape[-1] % 16 == 0
        and x.shape[-1] <= 256
        and x.shape[0] > 0
    )


def fused_rope_qk(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    return _FusedRopeQKFn.apply(q, k, cos, sin)


def fused_rope_single(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    return _FusedRopeSingleFn.apply(x, cos, sin)


class _FusedQKRmsNormRopeFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        wq: torch.Tensor,
        wk: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        eps: float,
    ):
        q_c = q.contiguous()
        k_c = k.contiguous()
        wq_c = wq.contiguous()
        wk_c = wk.contiguous()
        cos_c = cos.contiguous()
        sin_c = sin.contiguous()
        oq, ok, rq, rk = _C.fused_qk_rmsnorm_rope_fwd(q_c, k_c, wq_c, wk_c, cos_c, sin_c, float(eps))
        ctx.save_for_backward(q_c, k_c, rq, rk, wq_c, wk_c, cos_c, sin_c)
        return oq, ok

    @staticmethod
    def backward(ctx, dq: torch.Tensor, dk: torch.Tensor):
        q_c, k_c, rq, rk, wq_c, wk_c, cos_c, sin_c = ctx.saved_tensors
        dq_in, dk_in, dwq, dwk = _C.fused_qk_rmsnorm_rope_bwd(
            dq.contiguous(), dk.contiguous(), q_c, k_c, rq, rk, wq_c, wk_c, cos_c, sin_c
        )
        return dq_in, dk_in, dwq, dwk, None, None, None


class _FusedKRmsNormRopeFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        k: torch.Tensor,
        wk: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        eps: float,
    ):
        k_c = k.contiguous()
        wk_c = wk.contiguous()
        cos_c = cos.contiguous()
        sin_c = sin.contiguous()
        empty = torch.empty(0, device=k.device, dtype=k.dtype)
        _, ok, _, rk = _C.fused_qk_rmsnorm_rope_fwd(empty, k_c, empty, wk_c, cos_c, sin_c, float(eps))
        ctx.save_for_backward(k_c, rk, wk_c, cos_c, sin_c)
        return ok

    @staticmethod
    def backward(ctx, dk: torch.Tensor):
        k_c, rk, wk_c, cos_c, sin_c = ctx.saved_tensors
        empty = torch.empty(0, device=dk.device, dtype=dk.dtype)
        empty_f = torch.empty(0, device=dk.device, dtype=torch.float32)
        _, dk_in, _, dwk = _C.fused_qk_rmsnorm_rope_bwd(
            empty, dk.contiguous(), empty, k_c, empty_f, rk, empty, wk_c, cos_c, sin_c
        )
        return dk_in, dwk, None, None, None


def can_use_fused_qk_rmsnorm_rope(x: torch.Tensor, w: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> bool:
    return (
        is_ascendc_enabled()
        and x.device.type == "npu"
        and x.dtype == torch.bfloat16
        and w.dtype == torch.bfloat16
        and cos.dtype == torch.bfloat16
        and sin.dtype == torch.bfloat16
        and x.ndim == 3
        and x.shape[0] > 0
        and x.shape[1] in (8, 16)
        and x.shape[2] == 128
    )


def fused_qk_rmsnorm_rope(q, k, wq, wk, cos, sin, eps: float):
    return _FusedQKRmsNormRopeFn.apply(q, k, wq, wk, cos, sin, eps)


def fused_k_rmsnorm_rope(k, wk, cos, sin, eps: float):
    return _FusedKRmsNormRopeFn.apply(k, wk, cos, sin, eps)


class _FusedAddRmsNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float):
        y, rstd, updated_res = torch_npu.npu_add_rms_norm(x, residual, weight, epsilon=eps)
        ctx.save_for_backward(updated_res, weight, rstd)
        return y, updated_res

    @staticmethod
    def backward(ctx, grad_y: torch.Tensor, grad_res: torch.Tensor):
        updated_res, weight, rstd = ctx.saved_tensors
        dx_norm, dw = torch.ops.npu.npu_rms_norm_backward(grad_y.contiguous(), updated_res, weight, rstd)
        dsum = dx_norm + grad_res if grad_res is not None else dx_norm
        return dsum, dsum, dw.to(weight.dtype), None


def fused_add_rmsnorm(x: torch.Tensor, residual: torch.Tensor, norm_mod) -> tuple[torch.Tensor, torch.Tensor]:
    if (
        is_ascendc_enabled()
        and torch_npu is not None
        and x.device.type == "npu"
        and x.dtype == torch.bfloat16
        and residual.dtype == torch.bfloat16
        and norm_mod.weight.dtype == torch.bfloat16
    ):
        return _FusedAddRmsNormFn.apply(x, residual, norm_mod.weight, float(norm_mod.eps))
    updated = x + residual
    return norm_mod(updated), updated


def fused_channel_rmsnorm_silu(x: torch.Tensor, gamma_scaled_f32: torch.Tensor, apply_silu: bool) -> torch.Tensor:
    return _C.fused_channel_rmsnorm_silu(x, gamma_scaled_f32, bool(apply_silu))


class _NPUTeacherForcingFusedSingleKV(torch.autograd.Function):
    """Fused Ascend C++ KV gather + NPU FlashAttention TND + zero-atomic CSR KV gradient reduce
    for domain-ordered concatenated KV (supports SHARED_ACTION, JOINT_ACTION, and SKIP_ACTION)."""

    @staticmethod
    def forward(ctx, query, key, value, chunks):
        outputs, statistics, rng = [], [], []
        empty_k = key[:0]
        empty_v = value[:0]
        offset = 0
        for chunk in chunks:
            end = offset + chunk.query_ends[-1]
            q = query[offset:end].contiguous()
            offset = end
            k, v = _C.fused_dual_gather_kv(empty_k, key, empty_v, value, chunk.kv_src_map)
            result = torch.ops.npu.npu_fusion_attention.default(
                q,
                k,
                v,
                q.shape[1],
                "TND",
                atten_mask=None,
                scale=q.shape[-1] ** -0.5,
                keep_prob=1.0,
                sparse_mode=0,
                actual_seq_qlen=chunk.query_ends,
                actual_seq_kvlen=chunk.kv_ends,
            )
            outputs.append(result[0])
            statistics.extend(result[1:3])
            rng.append(result[4:7])
        output = outputs[0] if len(outputs) == 1 else torch.cat(outputs)
        ctx.save_for_backward(query, key, value, output, *statistics)
        ctx.chunks = chunks
        ctx.rng = rng
        return output

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_output):
        query, key, value, output, *statistics = ctx.saved_tensors
        empty_k = key[:0]
        empty_v = value[:0]
        n_total = key.shape[0]
        if len(ctx.chunks) == 1:
            chunk = ctx.chunks[0]
            q = query.contiguous()
            k, v = _C.fused_dual_gather_kv(empty_k, key, empty_v, value, chunk.kv_src_map)
            seed, rng_offset, numels = ctx.rng[0]
            gradients = torch.ops.npu.npu_fusion_attention_grad.default(
                q,
                k,
                v,
                grad_output.contiguous(),
                q.shape[1],
                "TND",
                atten_mask=None,
                softmax_max=statistics[0],
                softmax_sum=statistics[1],
                attention_in=output.contiguous(),
                scale_value=q.shape[-1] ** -0.5,
                keep_prob=1.0,
                sparse_mode=0,
                seed=seed,
                offset=rng_offset,
                numels=numels,
                actual_seq_qlen=chunk.query_ends,
                actual_seq_kvlen=chunk.kv_ends,
            )
            _, dk, _, dv = _C.fused_csr_reduce_kv(
                gradients[1],
                gradients[2],
                chunk.csr_offsets,
                chunk.csr_gather_ids,
                chunk.csr_core_ranges,
                0,
                n_total,
            )
            return gradients[0], dk, dv, None

        query_gradients = []
        dk_acc = torch.zeros_like(key, dtype=torch.float32)
        dv_acc = torch.zeros_like(value, dtype=torch.float32)
        offset = 0
        for i, chunk in enumerate(ctx.chunks):
            end = offset + chunk.query_ends[-1]
            q = query[offset:end].contiguous()
            k, v = _C.fused_dual_gather_kv(empty_k, key, empty_v, value, chunk.kv_src_map)
            seed, rng_offset, numels = ctx.rng[i]
            gradients = torch.ops.npu.npu_fusion_attention_grad.default(
                q,
                k,
                v,
                grad_output[offset:end].contiguous(),
                q.shape[1],
                "TND",
                atten_mask=None,
                softmax_max=statistics[2 * i],
                softmax_sum=statistics[2 * i + 1],
                attention_in=output[offset:end].contiguous(),
                scale_value=q.shape[-1] ** -0.5,
                keep_prob=1.0,
                sparse_mode=0,
                seed=seed,
                offset=rng_offset,
                numels=numels,
                actual_seq_qlen=chunk.query_ends,
                actual_seq_kvlen=chunk.kv_ends,
            )
            query_gradients.append(gradients[0])
            _, c_dk, _, c_dv = _C.fused_csr_reduce_kv(
                gradients[1],
                gradients[2],
                chunk.csr_offsets,
                chunk.csr_gather_ids,
                chunk.csr_core_ranges,
                0,
                n_total,
            )
            dk_acc.add_(c_dk)
            dv_acc.add_(c_dv)
            offset = end
        dq = torch.cat(query_gradients)
        return dq, dk_acc.to(key.dtype), dv_acc.to(value.dtype), None


def fused_generation_attention_single_kv(query, key, value, chunks):
    return _NPUTeacherForcingFusedSingleKV.apply(query, key, value, chunks)


def build_csr_from_kv_indexes_cpp(kv_indexes, n_total: int, num_cores: int = 48):
    return _C.build_csr_from_kv_indexes_cpp(kv_indexes, int(n_total), int(num_cores))
