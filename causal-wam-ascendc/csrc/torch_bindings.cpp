#include <torch/extension.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <algorithm>
#include <cstdint>
#include <tuple>
#include <unordered_map>
#include <vector>
#include "kernel_launcher.h"

static constexpr uint32_t DEFAULT_AIV_CORES = 48;

at::Tensor fused_relu2_fwd_op(const at::Tensor &x_in) {
    TORCH_CHECK(x_in.is_privateuseone(), "fused_relu2_fwd expects NPU tensor");
    TORCH_CHECK(x_in.scalar_type() == at::kBFloat16, "fused_relu2_fwd expects bfloat16");
    at::Tensor x = x_in.contiguous();
    at::Tensor y = at::empty_like(x);
    uint64_t total_elems = static_cast<uint64_t>(x.numel());
    if (total_elems == 0) return y;
    TORCH_CHECK(total_elems % 16 == 0, "total_elems must be multiple of 16");
    uint32_t block_dim = static_cast<uint32_t>(std::min<uint64_t>(DEFAULT_AIV_CORES, total_elems / 16));
    aclrtStream stream = c10_npu::getCurrentNPUStream().stream(true);
    int ret = launch_fused_relu2_fwd(block_dim, stream, x.data_ptr(), y.data_ptr(), total_elems);
    TORCH_CHECK(ret == 0, "CausalWamFusedRelu2Fwd failed with err=", ret);
    return y;
}

at::Tensor fused_relu2_bwd_op(const at::Tensor &dy_in, const at::Tensor &x_in) {
    TORCH_CHECK(dy_in.is_privateuseone() && x_in.is_privateuseone(), "fused_relu2_bwd expects NPU tensors");
    TORCH_CHECK(dy_in.scalar_type() == at::kBFloat16 && x_in.scalar_type() == at::kBFloat16, "expects bfloat16");
    at::Tensor dy = dy_in.contiguous();
    at::Tensor x = x_in.contiguous();
    at::Tensor dx = at::empty_like(x);
    uint64_t total_elems = static_cast<uint64_t>(x.numel());
    if (total_elems == 0) return dx;
    TORCH_CHECK(total_elems % 16 == 0, "total_elems must be multiple of 16");
    uint32_t block_dim = static_cast<uint32_t>(std::min<uint64_t>(DEFAULT_AIV_CORES, total_elems / 16));
    aclrtStream stream = c10_npu::getCurrentNPUStream().stream(true);
    int ret = launch_fused_relu2_bwd(block_dim, stream, dy.data_ptr(), x.data_ptr(), dx.data_ptr(), total_elems);
    TORCH_CHECK(ret == 0, "CausalWamFusedRelu2Bwd failed with err=", ret);
    return dx;
}

std::tuple<at::Tensor, at::Tensor> fused_dual_gather_kv_op(
    const at::Tensor &ku_in, const at::Tensor &kg_in,
    const at::Tensor &vu_in, const at::Tensor &vg_in,
    const at::Tensor &src_map_in) {
    at::Tensor ku = ku_in.contiguous();
    at::Tensor kg = kg_in.contiguous();
    at::Tensor vu = vu_in.contiguous();
    at::Tensor vg = vg_in.contiguous();
    at::Tensor src_map = src_map_in.contiguous();
    TORCH_CHECK(ku.scalar_type() == at::kBFloat16 && kg.scalar_type() == at::kBFloat16, "expects bf16");
    TORCH_CHECK(src_map.scalar_type() == at::kInt, "src_map expects int32");

    uint32_t n_u = static_cast<uint32_t>(ku.size(0));
    uint32_t n_g = static_cast<uint32_t>(kg.size(0));
    uint32_t n_kv = static_cast<uint32_t>(src_map.size(0));
    int64_t num_heads = kg.size(1);
    int64_t head_dim = kg.size(2);
    uint32_t row_elems = static_cast<uint32_t>(num_heads * head_dim);
    TORCH_CHECK(row_elems % 16 == 0, "row_elems must be multiple of 16");

    at::Tensor out_k = at::empty({n_kv, num_heads, head_dim}, kg.options());
    at::Tensor out_v = at::empty({n_kv, num_heads, head_dim}, vg.options());
    if (n_kv == 0) return {out_k, out_v};

    uint32_t block_dim = std::min<uint32_t>(DEFAULT_AIV_CORES, n_kv);
    aclrtStream stream = c10_npu::getCurrentNPUStream().stream(true);
    int ret = launch_fused_dual_gather_kv(block_dim, stream, ku.data_ptr(), kg.data_ptr(), vu.data_ptr(), vg.data_ptr(), src_map.data_ptr(), out_k.data_ptr(), out_v.data_ptr(), n_u, n_g, n_kv, row_elems);
    TORCH_CHECK(ret == 0, "CausalWamFusedDualGatherKV failed with err=", ret);
    return {out_k, out_v};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> fused_csr_reduce_kv_op(
    const at::Tensor &grad_k_in, const at::Tensor &grad_v_in,
    const at::Tensor &offsets_in, const at::Tensor &gather_ids_in,
    const at::Tensor &core_ranges_in,
    int64_t n_u, int64_t n_g) {
    at::Tensor grad_k = grad_k_in.contiguous();
    at::Tensor grad_v = grad_v_in.contiguous();
    at::Tensor offsets = offsets_in.contiguous();
    at::Tensor gather_ids = gather_ids_in.contiguous();
    at::Tensor core_ranges = core_ranges_in.contiguous();
    TORCH_CHECK(grad_k.scalar_type() == at::kBFloat16 && grad_v.scalar_type() == at::kBFloat16, "expects bf16");
    TORCH_CHECK(offsets.scalar_type() == at::kInt && gather_ids.scalar_type() == at::kInt && core_ranges.scalar_type() == at::kInt, "expects int32");

    uint32_t n_kv = static_cast<uint32_t>(grad_k.size(0));
    int64_t num_heads = grad_k.size(1);
    int64_t head_dim = grad_k.size(2);
    uint32_t row_elems = static_cast<uint32_t>(num_heads * head_dim);
    uint32_t block_dim = static_cast<uint32_t>(core_ranges.size(0) - 1);

    at::Tensor out_dku = at::empty({n_u, num_heads, head_dim}, grad_k.options());
    at::Tensor out_dkg = at::empty({n_g, num_heads, head_dim}, grad_k.options());
    at::Tensor out_dvu = at::empty({n_u, num_heads, head_dim}, grad_v.options());
    at::Tensor out_dvg = at::empty({n_g, num_heads, head_dim}, grad_v.options());
    if (n_u + n_g == 0) return {out_dku, out_dkg, out_dvu, out_dvg};

    aclrtStream stream = c10_npu::getCurrentNPUStream().stream(true);
    int ret = launch_fused_csr_reduce_kv(block_dim, stream, grad_k.data_ptr(), grad_v.data_ptr(), offsets.data_ptr(), gather_ids.data_ptr(), core_ranges.data_ptr(), out_dku.data_ptr(), out_dkg.data_ptr(), out_dvu.data_ptr(), out_dvg.data_ptr(), static_cast<uint32_t>(n_u), static_cast<uint32_t>(n_g), n_kv, row_elems);
    TORCH_CHECK(ret == 0, "CausalWamFusedCSRReduceKV failed with err=", ret);
    return {out_dku, out_dkg, out_dvu, out_dvg};
}

std::tuple<at::Tensor, at::Tensor> fused_rope_fwd_op(
    const at::Tensor &q_in, const at::Tensor &k_in,
    const at::Tensor &cos_in, const at::Tensor &sin_in) {
    at::Tensor q = q_in.contiguous();
    at::Tensor k = k_in.contiguous();
    at::Tensor cos_t = cos_in.contiguous();
    at::Tensor sin_t = sin_in.contiguous();
    TORCH_CHECK(k.scalar_type() == at::kBFloat16 && cos_t.scalar_type() == at::kBFloat16, "expects bf16");

    uint32_t num_tokens = static_cast<uint32_t>(k.size(0));
    uint32_t hq = q.numel() > 0 ? static_cast<uint32_t>(q.size(1)) : 0;
    uint32_t hk = k.numel() > 0 ? static_cast<uint32_t>(k.size(1)) : 0;
    uint32_t head_dim = static_cast<uint32_t>(k.size(2));
    TORCH_CHECK(head_dim % 32 == 0, "head_dim must be multiple of 32");

    at::Tensor out_q = hq > 0 ? at::empty_like(q) : q;
    at::Tensor out_k = hk > 0 ? at::empty_like(k) : k;
    if (num_tokens == 0) return {out_q, out_k};

    uint32_t block_dim = std::min<uint32_t>(DEFAULT_AIV_CORES, num_tokens);
    aclrtStream stream = c10_npu::getCurrentNPUStream().stream(true);
    int ret = launch_fused_rope_fwd(block_dim, stream, hq > 0 ? q.data_ptr() : k.data_ptr(), k.data_ptr(), cos_t.data_ptr(), sin_t.data_ptr(), hq > 0 ? out_q.data_ptr() : out_k.data_ptr(), out_k.data_ptr(), num_tokens, hq, hk, head_dim);
    TORCH_CHECK(ret == 0, "CausalWamFusedRopeFwd failed with err=", ret);
    return {out_q, out_k};
}

std::tuple<at::Tensor, at::Tensor> fused_rope_bwd_op(
    const at::Tensor &dq_in_arg, const at::Tensor &dk_in_arg,
    const at::Tensor &cos_in, const at::Tensor &sin_in) {
    at::Tensor dq_out = dq_in_arg.contiguous();
    at::Tensor dk_out = dk_in_arg.contiguous();
    at::Tensor cos_t = cos_in.contiguous();
    at::Tensor sin_t = sin_in.contiguous();

    uint32_t num_tokens = static_cast<uint32_t>(dk_out.size(0));
    uint32_t hq = dq_out.numel() > 0 ? static_cast<uint32_t>(dq_out.size(1)) : 0;
    uint32_t hk = dk_out.numel() > 0 ? static_cast<uint32_t>(dk_out.size(1)) : 0;
    uint32_t head_dim = static_cast<uint32_t>(dk_out.size(2));
    TORCH_CHECK(head_dim % 32 == 0, "head_dim must be multiple of 32");

    at::Tensor dq_in = hq > 0 ? at::empty_like(dq_out) : dq_out;
    at::Tensor dk_in = hk > 0 ? at::empty_like(dk_out) : dk_out;
    if (num_tokens == 0) return {dq_in, dk_in};

    uint32_t block_dim = std::min<uint32_t>(DEFAULT_AIV_CORES, num_tokens);
    aclrtStream stream = c10_npu::getCurrentNPUStream().stream(true);
    int ret = launch_fused_rope_bwd(block_dim, stream, hq > 0 ? dq_out.data_ptr() : dk_out.data_ptr(), dk_out.data_ptr(), cos_t.data_ptr(), sin_t.data_ptr(), hq > 0 ? dq_in.data_ptr() : dk_in.data_ptr(), dk_in.data_ptr(), num_tokens, hq, hk, head_dim);
    TORCH_CHECK(ret == 0, "CausalWamFusedRopeBwd failed with err=", ret);
    return {dq_in, dk_in};
}

// Fast C++ attention planner: replaces 27ms Python loops + builds dual-source src_map & edge-balanced CSR!
py::dict build_attention_plan_cpp(
    const std::vector<int32_t> &sample_ids,
    const std::vector<int32_t> &block_ids,
    const std::vector<int32_t> &roles,
    const std::vector<int32_t> &modalities,
    const std::vector<int32_t> &history_blocks,
    const std::vector<int32_t> &frame_ids,
    const std::vector<int32_t> &block_sizes,
    int32_t max_kv_tokens,
    int32_t num_cores) {

    const int32_t n = static_cast<int32_t>(sample_ids.size());
    const int32_t num_samples = static_cast<int32_t>(history_blocks.size());

    std::vector<int64_t> mod_idx[4];
    std::vector<int64_t> gen;
    gen.reserve(n);

    // Map global token index -> -(u+1) for UND (modality 0 / role -1) or g for GEN
    std::vector<int32_t> global_to_src(n, 0);
    std::vector<int32_t> text_offset_map(n, -1);

    // Track per-sample text, buckets, clean_frames
    std::vector<std::vector<int32_t>> text_by_sample(num_samples);
    std::vector<int32_t> text_sample_order;
    std::vector<uint8_t> text_sample_seen(num_samples, 0);

    // Key helpers
    auto pack_srb = [](int32_t s, int32_t r, int32_t b) -> int64_t {
        return (static_cast<int64_t>(s) << 36) | (static_cast<int64_t>(r + 2) << 32) | static_cast<uint32_t>(b + 2);
    };
    auto pack_sf = [](int32_t s, int32_t f) -> int64_t {
        return (static_cast<int64_t>(s) << 32) | static_cast<uint32_t>(f + 2);
    };

    std::unordered_map<int64_t, std::vector<int32_t>> buckets;
    std::unordered_map<int64_t, std::vector<int32_t>> clean_frames;
    buckets.reserve(512);
    clean_frames.reserve(512);

    int32_t text_cnt = 0;
    for (int32_t i = 0; i < n; ++i) {
        int32_t m = modalities[i];
        mod_idx[m].push_back(i);
        if (m == 0) {
            text_offset_map[i] = text_cnt;
            global_to_src[i] = -(text_cnt + 1);
            ++text_cnt;
        }
        int32_t s = sample_ids[i], r = roles[i], b = block_ids[i];
        if (r == -1) {
            if (!text_sample_seen[s]) {
                text_sample_seen[s] = 1;
                text_sample_order.push_back(s);
            }
            text_by_sample[s].push_back(i);
        } else {
            int32_t g_pos = static_cast<int32_t>(gen.size());
            gen.push_back(i);
            global_to_src[i] = g_pos;
            buckets[pack_srb(s, r, b)].push_back(i);
            if (r == 0) {
                clean_frames[pack_sf(s, frame_ids[i])].push_back(i);
            }
        }
    }

    const int32_t n_u = static_cast<int32_t>(mod_idx[0].size());
    const int32_t n_g = static_cast<int32_t>(gen.size());

    // Build text_samples, text_indexes, text_ends
    std::vector<int64_t> text_indexes;
    text_indexes.reserve(n_u);
    std::vector<int64_t> text_ends;
    text_ends.reserve(text_sample_order.size());
    py::list text_samples_list;
    for (int32_t s : text_sample_order) {
        const auto &ids = text_by_sample[s];
        at::Tensor ts = at::empty({static_cast<int64_t>(ids.size())}, at::kLong);
        int64_t *ptr = ts.data_ptr<int64_t>();
        for (size_t k = 0; k < ids.size(); ++k) {
            int64_t off = text_offset_map[ids[k]];
            ptr[k] = off;
            text_indexes.push_back(off);
        }
        text_samples_list.append(ts);
        text_ends.push_back(static_cast<int64_t>(text_indexes.size()));
    }

    // Group contiguous equal (sample, role, block) in gen
    py::list chunks_list;
    std::vector<int64_t> qi, ki, qe, ke;
    std::vector<int32_t> src_map_vec;

    auto flush = [&]() {
        if (qe.empty()) return;
        int32_t n_q = static_cast<int32_t>(qi.size());
        int32_t n_kv = static_cast<int32_t>(ki.size());

        // Check if qi is contiguous [q_start, q_end)
        int64_t q_start = qi[0];
        bool is_contig = true;
        for (int32_t j = 1; j < n_q; ++j) {
            if (qi[j] != q_start + j) { is_contig = false; break; }
        }

        // Build unified CSR for [0..n_u) (UND) + [n_u..n_u+n_g) (GEN)
        int32_t total_rows = n_u + n_g;
        at::Tensor csr_offsets = at::zeros({total_rows + 1}, at::kInt);
        int32_t *off_p = csr_offsets.data_ptr<int32_t>();
        for (int32_t j = 0; j < n_kv; ++j) {
            int32_t code = src_map_vec[j];
            int32_t row = (code < 0) ? (-code - 1) : (n_u + code);
            off_p[row + 1]++;
        }
        for (int32_t r = 0; r < total_rows; ++r) {
            off_p[r + 1] += off_p[r];
        }
        at::Tensor csr_gather_ids = at::empty({n_kv}, at::kInt);
        int32_t *gid_p = csr_gather_ids.data_ptr<int32_t>();
        std::vector<int32_t> write_pos(off_p, off_p + total_rows);
        for (int32_t j = 0; j < n_kv; ++j) {
            int32_t code = src_map_vec[j];
            int32_t row = (code < 0) ? (-code - 1) : (n_u + code);
            gid_p[write_pos[row]++] = j;
        }

        // Edge-balanced core partitioning across num_cores
        int32_t eff_cores = std::max(1, std::min(num_cores, total_rows));
        at::Tensor core_ranges = at::empty({eff_cores + 1}, at::kInt);
        int32_t *cr_p = core_ranges.data_ptr<int32_t>();
        cr_p[0] = 0;
        for (int32_t c = 1; c < eff_cores; ++c) {
            int32_t target_edge = static_cast<int32_t>((static_cast<int64_t>(c) * n_kv) / eff_cores);
            int32_t *it = std::lower_bound(off_p, off_p + total_rows + 1, target_edge);
            int32_t r_idx = static_cast<int32_t>(it - off_p);
            if (r_idx > total_rows) r_idx = total_rows;
            if (r_idx < cr_p[c - 1]) r_idx = cr_p[c - 1];
            cr_p[c] = r_idx;
        }
        cr_p[eff_cores] = total_rows;

        at::Tensor qi_t = at::empty({n_q}, at::kLong);
        std::copy(qi.begin(), qi.end(), qi_t.data_ptr<int64_t>());
        at::Tensor ki_t = at::empty({n_kv}, at::kLong);
        std::copy(ki.begin(), ki.end(), ki_t.data_ptr<int64_t>());
        at::Tensor src_map_t = at::empty({n_kv}, at::kInt);
        std::copy(src_map_vec.begin(), src_map_vec.end(), src_map_t.data_ptr<int32_t>());

        py::dict ch;
        ch["query_indexes"] = qi_t;
        ch["kv_indexes"] = ki_t;
        ch["kv_src_map"] = src_map_t;
        ch["csr_offsets"] = csr_offsets;
        ch["csr_gather_ids"] = csr_gather_ids;
        ch["csr_core_ranges"] = core_ranges;
        ch["query_ends"] = qe;
        ch["kv_ends"] = ke;
        ch["q_start"] = is_contig ? q_start : -1;
        ch["q_end"] = is_contig ? (q_start + n_q) : -1;
        chunks_list.append(ch);

        qi.clear(); ki.clear(); qe.clear(); ke.clear(); src_map_vec.clear();
    };

    std::vector<int32_t> keys;
    int32_t g_idx = 0;
    while (g_idx < n_g) {
        int32_t tok0 = gen[g_idx];
        int32_t sample = sample_ids[tok0];
        int32_t role = roles[tok0];
        int32_t block = block_ids[tok0];
        int32_t g_end = g_idx + 1;
        while (g_end < n_g) {
            int32_t t = gen[g_end];
            if (sample_ids[t] != sample || roles[t] != role || block_ids[t] != block) break;
            ++g_end;
        }
        int32_t q_len = g_end - g_idx;

        keys.clear();
        const auto &tvec = text_by_sample[sample];
        keys.insert(keys.end(), tvec.begin(), tvec.end());
        if (role != 3) {
            int32_t start = std::max(0, 1 + block * block_sizes[sample]);
            int32_t f_lo = std::max(0, start - history_blocks[sample]);
            for (int32_t frame = f_lo; frame < start; ++frame) {
                auto it = clean_frames.find(pack_sf(sample, frame));
                if (it != clean_frames.end()) {
                    keys.insert(keys.end(), it->second.begin(), it->second.end());
                }
            }
        }
        static const int32_t role_map[4][4] = {
            {1, 0, -1, -1},     // role 0: (0,)
            {3, 1, 2, 3},       // role 1: (1, 2, 3)
            {2, 2, 3, -1},      // role 2: (2, 3)
            {1, 3, -1, -1},     // role 3: (3,)
        };
        int32_t cnt_roles = role_map[role][0];
        for (int32_t ri = 1; ri <= cnt_roles; ++ri) {
            auto it = buckets.find(pack_srb(sample, role_map[role][ri], block));
            if (it != buckets.end()) {
                keys.insert(keys.end(), it->second.begin(), it->second.end());
            }
        }
        std::sort(keys.begin(), keys.end());
        int32_t k_len = static_cast<int32_t>(keys.size());
        TORCH_CHECK(k_len <= 1000000 && q_len <= 1000000, "One attention group exceeds NPU TND limit");

        if (!qe.empty() && (static_cast<int32_t>(ki.size()) + k_len > max_kv_tokens ||
                            static_cast<int32_t>(qi.size()) + q_len > 1000000 ||
                            qe.size() == 1000)) {
            flush();
        }
        for (int32_t q = g_idx; q < g_end; ++q) qi.push_back(q);
        for (int32_t k : keys) {
            ki.push_back(k);
            src_map_vec.push_back(global_to_src[k]);
        }
        qe.push_back(static_cast<int64_t>(qi.size()));
        ke.push_back(static_cast<int64_t>(ki.size()));
        g_idx = g_end;
    }
    flush();

    auto vec_to_tensor = [](const std::vector<int64_t> &v) {
        at::Tensor t = at::empty({static_cast<int64_t>(v.size())}, at::kLong);
        if (!v.empty()) std::copy(v.begin(), v.end(), t.data_ptr<int64_t>());
        return t;
    };

    py::dict res;
    py::list mods;
    for (int j = 0; j < 4; ++j) mods.append(vec_to_tensor(mod_idx[j]));
    res["modalities"] = mods;
    res["gen_indexes"] = vec_to_tensor(gen);
    res["text_samples"] = text_samples_list;
    res["text_indexes"] = vec_to_tensor(text_indexes);
    res["text_ends"] = text_ends;
    res["chunks"] = chunks_list;
    return res;
}


at::Tensor fused_channel_rmsnorm_silu_op(const at::Tensor &x_in, const at::Tensor &gamma_scaled_in, bool apply_silu) {
    at::Tensor x = x_in.contiguous();
    at::Tensor gamma = gamma_scaled_in.contiguous();
    TORCH_CHECK(x.scalar_type() == at::kBFloat16 && gamma.scalar_type() == at::kFloat, "expects bf16 x and fp32 gamma_scaled");
    uint32_t B = static_cast<uint32_t>(x.size(0));
    uint32_t C = static_cast<uint32_t>(x.size(1));
    uint32_t S = static_cast<uint32_t>(x.numel() / (static_cast<int64_t>(B) * C));
    TORCH_CHECK(S % 16 == 0, "S must be multiple of 16");
    at::Tensor y = at::empty_like(x);
    if (x.numel() == 0) return y;
    uint32_t s_tile = (S < 2048u) ? S : 2048u;
    uint32_t total_tiles = B * ((S + s_tile - 1) / s_tile);
    uint32_t block_dim = std::min<uint32_t>(DEFAULT_AIV_CORES, total_tiles);
    aclrtStream stream = c10_npu::getCurrentNPUStream().stream(true);
    int ret = launch_fused_channel_rmsnorm_silu(
        block_dim, stream, x.data_ptr(), gamma.data_ptr(), y.data_ptr(),
        B, C, S, apply_silu ? 1u : 0u);
    TORCH_CHECK(ret == 0, "CausalWamFusedChannelRmsNormSilu failed with err=", ret);
    return y;
}


std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> fused_qk_rmsnorm_rope_fwd_op(
    const at::Tensor &q_in, const at::Tensor &k_in,
    const at::Tensor &wq_in, const at::Tensor &wk_in,
    const at::Tensor &cos_in, const at::Tensor &sin_in,
    double eps) {
    at::Tensor cos_t = cos_in.contiguous();
    at::Tensor sin_t = sin_in.contiguous();
    uint32_t num_tokens = static_cast<uint32_t>(cos_t.size(0));
    uint32_t head_dim = static_cast<uint32_t>(cos_t.size(1));

    bool has_q = q_in.numel() > 0;
    bool has_k = k_in.numel() > 0;
    at::Tensor q = has_q ? q_in.contiguous() : q_in;
    at::Tensor k = has_k ? k_in.contiguous() : k_in;
    at::Tensor wq = has_q ? wq_in.contiguous() : wq_in;
    at::Tensor wk = has_k ? wk_in.contiguous() : wk_in;

    uint32_t hq = has_q ? static_cast<uint32_t>(q.size(1)) : 0u;
    uint32_t hk = has_k ? static_cast<uint32_t>(k.size(1)) : 0u;
    auto f32_opts = cos_t.options().dtype(at::kFloat);
    at::Tensor out_q = has_q ? at::empty_like(q) : at::empty({0}, cos_t.options());
    at::Tensor out_k = has_k ? at::empty_like(k) : at::empty({0}, cos_t.options());
    at::Tensor rstd_q = has_q ? at::empty({static_cast<int64_t>(num_tokens), static_cast<int64_t>(hq)}, f32_opts) : at::empty({0}, f32_opts);
    at::Tensor rstd_k = has_k ? at::empty({static_cast<int64_t>(num_tokens), static_cast<int64_t>(hk)}, f32_opts) : at::empty({0}, f32_opts);
    if (num_tokens == 0 || (!has_q && !has_k)) {
        return std::make_tuple(out_q, out_k, rstd_q, rstd_k);
    }
    uint32_t block_dim = std::min<uint32_t>(DEFAULT_AIV_CORES, num_tokens);
    aclrtStream stream = c10_npu::getCurrentNPUStream().stream(true);
    int ret = launch_fused_qk_rmsnorm_rope_fwd(
        block_dim, stream,
        has_q ? q.data_ptr() : nullptr,
        has_k ? k.data_ptr() : nullptr,
        has_q ? wq.data_ptr() : nullptr,
        has_k ? wk.data_ptr() : nullptr,
        cos_t.data_ptr(), sin_t.data_ptr(),
        has_q ? out_q.data_ptr() : nullptr,
        has_k ? out_k.data_ptr() : nullptr,
        has_q ? rstd_q.data_ptr() : nullptr,
        has_k ? rstd_k.data_ptr() : nullptr,
        num_tokens, hq, hk, head_dim, static_cast<float>(eps));
    TORCH_CHECK(ret == 0, "CausalWamFusedQKRmsNormRopeFwd failed with err=", ret);
    return std::make_tuple(out_q, out_k, rstd_q, rstd_k);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> fused_qk_rmsnorm_rope_bwd_op(
    const at::Tensor &dq_out_in, const at::Tensor &dk_out_in,
    const at::Tensor &q_in, const at::Tensor &k_in,
    const at::Tensor &rstd_q_in, const at::Tensor &rstd_k_in,
    const at::Tensor &wq_in, const at::Tensor &wk_in,
    const at::Tensor &cos_in, const at::Tensor &sin_in) {
    at::Tensor cos_t = cos_in.contiguous();
    at::Tensor sin_t = sin_in.contiguous();
    uint32_t num_tokens = static_cast<uint32_t>(cos_t.size(0));
    uint32_t head_dim = static_cast<uint32_t>(cos_t.size(1));

    bool has_q = q_in.numel() > 0;
    bool has_k = k_in.numel() > 0;
    at::Tensor dq_out = has_q ? dq_out_in.contiguous() : dq_out_in;
    at::Tensor dk_out = has_k ? dk_out_in.contiguous() : dk_out_in;
    at::Tensor q = has_q ? q_in.contiguous() : q_in;
    at::Tensor k = has_k ? k_in.contiguous() : k_in;
    at::Tensor rstd_q = has_q ? rstd_q_in.contiguous() : rstd_q_in;
    at::Tensor rstd_k = has_k ? rstd_k_in.contiguous() : rstd_k_in;
    at::Tensor wq = has_q ? wq_in.contiguous() : wq_in;
    at::Tensor wk = has_k ? wk_in.contiguous() : wk_in;

    uint32_t hq = has_q ? static_cast<uint32_t>(q.size(1)) : 0u;
    uint32_t hk = has_k ? static_cast<uint32_t>(k.size(1)) : 0u;
    auto f32_opts = cos_t.options().dtype(at::kFloat);
    uint32_t block_dim = std::max<uint32_t>(1u, std::min<uint32_t>(DEFAULT_AIV_CORES, num_tokens));
    at::Tensor dq_in = has_q ? at::empty_like(q) : at::empty({0}, cos_t.options());
    at::Tensor dk_in = has_k ? at::empty_like(k) : at::empty({0}, cos_t.options());
    at::Tensor dwq_part = has_q ? at::empty({static_cast<int64_t>(block_dim), static_cast<int64_t>(head_dim)}, f32_opts) : at::empty({0}, f32_opts);
    at::Tensor dwk_part = has_k ? at::empty({static_cast<int64_t>(block_dim), static_cast<int64_t>(head_dim)}, f32_opts) : at::empty({0}, f32_opts);

    if (num_tokens == 0 || (!has_q && !has_k)) {
        at::Tensor dwq = has_q ? at::zeros_like(wq) : at::empty({0}, cos_t.options());
        at::Tensor dwk = has_k ? at::zeros_like(wk) : at::empty({0}, cos_t.options());
        return std::make_tuple(dq_in, dk_in, dwq, dwk);
    }
    aclrtStream stream = c10_npu::getCurrentNPUStream().stream(true);
    int ret = launch_fused_qk_rmsnorm_rope_bwd(
        block_dim, stream,
        has_q ? dq_out.data_ptr() : nullptr,
        has_k ? dk_out.data_ptr() : nullptr,
        has_q ? q.data_ptr() : nullptr,
        has_k ? k.data_ptr() : nullptr,
        has_q ? rstd_q.data_ptr() : nullptr,
        has_k ? rstd_k.data_ptr() : nullptr,
        has_q ? wq.data_ptr() : nullptr,
        has_k ? wk.data_ptr() : nullptr,
        cos_t.data_ptr(), sin_t.data_ptr(),
        has_q ? dq_in.data_ptr() : nullptr,
        has_k ? dk_in.data_ptr() : nullptr,
        has_q ? dwq_part.data_ptr() : nullptr,
        has_k ? dwk_part.data_ptr() : nullptr,
        num_tokens, hq, hk, head_dim);
    TORCH_CHECK(ret == 0, "CausalWamFusedQKRmsNormRopeBwd failed with err=", ret);
    at::Tensor dwq = has_q ? dwq_part.sum(0).to(wq.scalar_type()) : at::empty({0}, cos_t.options());
    at::Tensor dwk = has_k ? dwk_part.sum(0).to(wk.scalar_type()) : at::empty({0}, cos_t.options());
    return std::make_tuple(dq_in, dk_in, dwq, dwk);
}


std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> build_csr_from_kv_indexes_cpp(
    const std::vector<int32_t> &kv_indexes, int32_t n_total, int32_t num_cores) {
    int32_t n_kv = static_cast<int32_t>(kv_indexes.size());
    at::Tensor src_map_t = at::empty({n_kv}, at::kInt);
    if (n_kv > 0) {
        std::copy(kv_indexes.begin(), kv_indexes.end(), src_map_t.data_ptr<int32_t>());
    }
    at::Tensor csr_offsets = at::zeros({n_total + 1}, at::kInt);
    int32_t *off_p = csr_offsets.data_ptr<int32_t>();
    for (int32_t j = 0; j < n_kv; ++j) {
        off_p[kv_indexes[j] + 1]++;
    }
    for (int32_t r = 0; r < n_total; ++r) {
        off_p[r + 1] += off_p[r];
    }
    at::Tensor csr_gather_ids = at::empty({n_kv}, at::kInt);
    int32_t *gid_p = csr_gather_ids.data_ptr<int32_t>();
    std::vector<int32_t> write_pos(off_p, off_p + n_total);
    for (int32_t j = 0; j < n_kv; ++j) {
        int32_t row = kv_indexes[j];
        gid_p[write_pos[row]++] = j;
    }
    int32_t eff_cores = std::max(1, std::min(num_cores, n_total));
    at::Tensor core_ranges = at::empty({eff_cores + 1}, at::kInt);
    int32_t *cr_p = core_ranges.data_ptr<int32_t>();
    cr_p[0] = 0;
    for (int32_t c = 1; c < eff_cores; ++c) {
        int32_t target_edge = static_cast<int32_t>((static_cast<int64_t>(c) * n_kv) / eff_cores);
        int32_t *it = std::lower_bound(off_p, off_p + n_total + 1, target_edge);
        int32_t r_idx = static_cast<int32_t>(it - off_p);
        if (r_idx > n_total) r_idx = n_total;
        if (r_idx < cr_p[c - 1]) r_idx = cr_p[c - 1];
        cr_p[c] = r_idx;
    }
    cr_p[eff_cores] = n_total;
    return std::make_tuple(src_map_t, csr_offsets, csr_gather_ids, core_ranges);
}

PYBIND11_MODULE(_causal_wam_ascendc, m) {
    m.def("fused_relu2_fwd", &fused_relu2_fwd_op, "Ascend C++ Fused ReLU^2 Forward (BF16)");
    m.def("fused_relu2_bwd", &fused_relu2_bwd_op, "Ascend C++ Fused ReLU^2 Backward (BF16)");
    m.def("fused_dual_gather_kv", &fused_dual_gather_kv_op, "Ascend C++ Fused Dual-Source KV Gather (BF16)");
    m.def("fused_csr_reduce_kv", &fused_csr_reduce_kv_op, "Ascend C++ Fused CSR KV Gradient Reduce (BF16->FP32->BF16)");
    m.def("fused_rope_fwd", &fused_rope_fwd_op, "Ascend C++ Fused RoPE Forward (BF16)");
    m.def("fused_rope_bwd", &fused_rope_bwd_op, "Ascend C++ Fused RoPE Backward (BF16)");
    m.def("fused_channel_rmsnorm_silu", &fused_channel_rmsnorm_silu_op, "Ascend C++ Fused Channel RMSNorm + SiLU for Wan VAE");
    m.def("fused_qk_rmsnorm_rope_fwd", &fused_qk_rmsnorm_rope_fwd_op, "Ascend C++ Fused QK RMSNorm + RoPE Forward (BF16)");
    m.def("fused_qk_rmsnorm_rope_bwd", &fused_qk_rmsnorm_rope_bwd_op, "Ascend C++ Fused QK RMSNorm + RoPE Backward (BF16)");
    m.def("build_csr_from_kv_indexes_cpp", &build_csr_from_kv_indexes_cpp, "Build edge-balanced CSR inverted index for domain-order KV");
    m.def("build_attention_plan_cpp", &build_attention_plan_cpp, "Native C++ CausalLayout attention planner + CSR builder");
}
