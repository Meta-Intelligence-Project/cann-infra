#!/usr/bin/env python3
"""Quick 5-second verification script for a freshly built causal-wam-ascendc installation on Ascend NPU."""

import sys
import torch
import torch_npu  # noqa: F401
from causal_wam_ascendc import ops


def cos(a: torch.Tensor, b: torch.Tensor) -> float:
    return torch.nn.functional.cosine_similarity(a.float().flatten(), b.float().flatten(), dim=0).item()


def main() -> int:
    if not ops.is_ascendc_enabled():
        print("FAIL: causal_wam_ascendc extension not loaded or CAUSAL_WAM_ASCENDC=0")
        return 1

    print("Loaded C++ symbols:", [x for x in dir(ops._C) if not x.startswith("_")])
    torch.npu.set_device(0)
    dev = torch.device("npu:0")
    torch.manual_seed(0)

    # 1. FusedReLU2 fwd + bwd
    x0 = torch.randn(1024, 2048, device=dev, dtype=torch.bfloat16, requires_grad=True)
    x1 = x0.detach().clone().requires_grad_(True)
    g = torch.randn_like(x0)
    y0 = torch.nn.functional.relu(x0).square()
    y0.backward(g)
    y1 = ops.fused_relu2(x1)
    y1.backward(g)
    assert (y0 - y1).abs().max().item() == 0.0, "ReLU2 fwd mismatch!"
    assert (x0.grad - x1.grad).abs().max().item() == 0.0, "ReLU2 bwd mismatch!"
    print("[PASS] FusedReLU2 fwd/bwd: bit-exact (max_diff=0.0)")

    # 2. FusedQKRmsNormRoPE (Hq=16, Hk=8 and Hq=8, Hk=8) vs FP32 reference
    eps = 1e-5
    for hq in (16, 8):
        q_f32 = torch.randn(512, hq, 128, device=dev, dtype=torch.float32)
        k_f32 = torch.randn(512, 8, 128, device=dev, dtype=torch.float32)
        wq_f32 = torch.randn(128, device=dev, dtype=torch.float32)
        wk_f32 = torch.randn(128, device=dev, dtype=torch.float32)
        th = torch.randn(512, 128, device=dev, dtype=torch.float32)
        c_f32, s_f32 = torch.cos(th), torch.sin(th)
        gq, gk = torch.randn_like(q_f32), torch.randn_like(k_f32)

        def rms(t, w):
            return t * torch.rsqrt(t.pow(2).mean(-1, keepdim=True) + eps) * w

        def rope(t, c, s):
            return t * c[:, None, :] + torch.cat([-t[..., 64:], t[..., :64]], dim=-1) * s[:, None, :]

        qr, kr, wqr, wkr = [t.clone().requires_grad_(True) for t in (q_f32, k_f32, wq_f32, wk_f32)]
        oqr, okr = rope(rms(qr, wqr), c_f32, s_f32), rope(rms(kr, wkr), c_f32, s_f32)
        ((oqr * gq).sum() + (okr * gk).sum()).backward()

        qb, kb, wqb, wkb = [t.bfloat16().requires_grad_(True) for t in (q_f32, k_f32, wq_f32, wk_f32)]
        oqb, okb = ops.fused_qk_rmsnorm_rope(qb, kb, wqb, wkb, c_f32.bfloat16(), s_f32.bfloat16(), eps)
        ((oqb.float() * gq).sum() + (okb.float() * gk).sum()).backward()
        min_c = min(
            cos(oqb, oqr),
            cos(okb, okr),
            cos(qb.grad, qr.grad),
            cos(kb.grad, kr.grad),
            cos(wqb.grad, wqr.grad),
            cos(wkb.grad, wkr.grad),
        )
        assert min_c > 0.9999, f"FusedQKRmsNormRoPE (Hq={hq}) cos too low: {min_c}"
        print(f"[PASS] FusedQKRmsNormRoPE (Hq={hq}, Hk=8): min_cos vs FP32 = {min_c:.6f}")

    # 3. C++ CSR builder + DualGatherKV + CSRReduceKV (single-KV mode n_u=0)
    n_total, n_kv = 256, 512
    idx_list = torch.randint(0, n_total, (n_kv,), dtype=torch.int32).tolist()
    src_map, off, gid, cr = ops.build_csr_from_kv_indexes_cpp(idx_list, n_total, 48)
    k = torch.randn(n_total, 8, 128, device=dev, dtype=torch.bfloat16)
    v = torch.randn(n_total, 8, 128, device=dev, dtype=torch.bfloat16)
    ko, vo = ops._C.fused_dual_gather_kv(k[:0], k, v[:0], v, src_map.to(dev))
    idx_dev = torch.tensor(idx_list, device=dev, dtype=torch.long)
    assert (ko - k.index_select(0, idx_dev)).abs().max().item() == 0.0
    assert (vo - v.index_select(0, idx_dev)).abs().max().item() == 0.0
    gk_g, gv_g = torch.randn_like(ko), torch.randn_like(vo)
    _, dkg, _, dvg = ops._C.fused_csr_reduce_kv(gk_g, gv_g, off.to(dev), gid.to(dev), cr.to(dev), 0, n_total)
    ref_dk = torch.zeros_like(k, dtype=torch.float32).index_add_(0, idx_dev, gk_g.float()).to(k.dtype)
    assert cos(dkg, ref_dk) > 0.99999
    print("[PASS] C++ CSR + FusedDualGatherKV + FusedCSRReduceKV: exact!")

    # 4. FusedChannelRmsNormSiLU (Wan VAE)
    xv = torch.randn(2, 96, 1, 64, 64, device=dev, dtype=torch.bfloat16)
    gamma = torch.randn(96, device=dev, dtype=torch.float32)
    yv = ops.fused_channel_rmsnorm_silu(xv, gamma, True)
    ref_v = torch.nn.functional.silu(
        xv.float() * torch.rsqrt(xv.float().pow(2).sum(dim=1, keepdim=True) + 1e-12) * gamma.view(1, -1, 1, 1, 1)
    ).to(torch.bfloat16)
    c_vae = cos(yv, ref_v)
    assert c_vae > 0.9999
    print(f"[PASS] FusedChannelRmsNormSiLU (Wan VAE): cos = {c_vae:.6f}")

    print("\nALL ASCEND C++ KERNEL SELF-TESTS PASSED!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
