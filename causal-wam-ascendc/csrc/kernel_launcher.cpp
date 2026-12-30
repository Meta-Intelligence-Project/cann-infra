#include "kernel_launcher.h"
#include "acl/acl.h"
#include "aclrtlaunch_fused_relu2_fwd.h"
#include "aclrtlaunch_fused_relu2_bwd.h"
#include "aclrtlaunch_fused_dual_gather_kv.h"
#include "aclrtlaunch_fused_csr_reduce_kv.h"
#include "aclrtlaunch_fused_rope_fwd.h"
#include "aclrtlaunch_fused_rope_bwd.h"
#include "aclrtlaunch_fused_channel_rmsnorm_silu.h"
#include "aclrtlaunch_fused_qk_rmsnorm_rope_fwd.h"
#include "aclrtlaunch_fused_qk_rmsnorm_rope_bwd.h"

extern "C" {

int launch_fused_relu2_fwd(uint32_t block_dim, void *stream, void *x, void *y, uint64_t total_elems) {
    return static_cast<int>(ACLRT_LAUNCH_KERNEL(fused_relu2_fwd)(block_dim, static_cast<aclrtStream>(stream), x, y, total_elems));
}

int launch_fused_relu2_bwd(uint32_t block_dim, void *stream, void *dy, void *x, void *dx, uint64_t total_elems) {
    return static_cast<int>(ACLRT_LAUNCH_KERNEL(fused_relu2_bwd)(block_dim, static_cast<aclrtStream>(stream), dy, x, dx, total_elems));
}

int launch_fused_dual_gather_kv(
    uint32_t block_dim, void *stream,
    void *ku, void *kg, void *vu, void *vg,
    void *src_map, void *out_k, void *out_v,
    uint32_t n_u, uint32_t n_g, uint32_t n_kv, uint32_t row_elems) {
    return static_cast<int>(ACLRT_LAUNCH_KERNEL(fused_dual_gather_kv)(
        block_dim, static_cast<aclrtStream>(stream),
        ku, kg, vu, vg, src_map, out_k, out_v, n_u, n_g, n_kv, row_elems));
}

int launch_fused_csr_reduce_kv(
    uint32_t block_dim, void *stream,
    void *grad_k, void *grad_v,
    void *offsets, void *gather_ids, void *core_ranges,
    void *out_dku, void *out_dkg, void *out_dvu, void *out_dvg,
    uint32_t n_u, uint32_t n_g, uint32_t n_kv, uint32_t row_elems) {
    return static_cast<int>(ACLRT_LAUNCH_KERNEL(fused_csr_reduce_kv)(
        block_dim, static_cast<aclrtStream>(stream),
        grad_k, grad_v, offsets, gather_ids, core_ranges,
        out_dku, out_dkg, out_dvu, out_dvg, n_u, n_g, n_kv, row_elems));
}

int launch_fused_rope_fwd(
    uint32_t block_dim, void *stream,
    void *q, void *k, void *cos_t, void *sin_t,
    void *out_q, void *out_k,
    uint32_t num_tokens, uint32_t hq, uint32_t hk, uint32_t head_dim) {
    return static_cast<int>(ACLRT_LAUNCH_KERNEL(fused_rope_fwd)(
        block_dim, static_cast<aclrtStream>(stream),
        q, k, cos_t, sin_t, out_q, out_k, num_tokens, hq, hk, head_dim));
}

int launch_fused_rope_bwd(
    uint32_t block_dim, void *stream,
    void *dq_out, void *dk_out, void *cos_t, void *sin_t,
    void *dq_in, void *dk_in,
    uint32_t num_tokens, uint32_t hq, uint32_t hk, uint32_t head_dim) {
    return static_cast<int>(ACLRT_LAUNCH_KERNEL(fused_rope_bwd)(
        block_dim, static_cast<aclrtStream>(stream),
        dq_out, dk_out, cos_t, sin_t, dq_in, dk_in, num_tokens, hq, hk, head_dim));
}

int launch_fused_channel_rmsnorm_silu(
    uint32_t block_dim, void *stream,
    void *x, void *gamma_scaled, void *y,
    uint32_t B, uint32_t C, uint32_t S, uint32_t apply_silu) {
    return static_cast<int>(ACLRT_LAUNCH_KERNEL(fused_channel_rmsnorm_silu)(
        block_dim, static_cast<aclrtStream>(stream),
        x, gamma_scaled, y, B, C, S, apply_silu));
}

int launch_fused_qk_rmsnorm_rope_fwd(
    uint32_t block_dim, void *stream,
    void *q, void *k, void *wq, void *wk, void *cos_t, void *sin_t,
    void *out_q, void *out_k, void *rstd_q, void *rstd_k,
    uint32_t num_tokens, uint32_t hq, uint32_t hk, uint32_t head_dim, float eps) {
    return static_cast<int>(ACLRT_LAUNCH_KERNEL(fused_qk_rmsnorm_rope_fwd)(
        block_dim, static_cast<aclrtStream>(stream),
        q, k, wq, wk, cos_t, sin_t, out_q, out_k, rstd_q, rstd_k,
        num_tokens, hq, hk, head_dim, eps));
}

int launch_fused_qk_rmsnorm_rope_bwd(
    uint32_t block_dim, void *stream,
    void *dq_out, void *dk_out, void *q_in, void *k_in,
    void *rstd_q, void *rstd_k, void *wq, void *wk,
    void *cos_t, void *sin_t,
    void *dq_in, void *dk_in, void *dwq_part, void *dwk_part,
    uint32_t num_tokens, uint32_t hq, uint32_t hk, uint32_t head_dim) {
    return static_cast<int>(ACLRT_LAUNCH_KERNEL(fused_qk_rmsnorm_rope_bwd)(
        block_dim, static_cast<aclrtStream>(stream),
        dq_out, dk_out, q_in, k_in, rstd_q, rstd_k, wq, wk, cos_t, sin_t,
        dq_in, dk_in, dwq_part, dwk_part, num_tokens, hq, hk, head_dim));
}

}
