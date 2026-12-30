"""Runtime monkey-patches for Causal-WAM-Veomni (0-line modification to upstream repo).

Supports:
  - feat/frame-wise-sampling-triple-expert (JOINT_ACTION, SKIP_ACTION, SHARED_ACTION)
  - 9 Ascend C++ kernels + C++ CSR inverted-index builder + Frozen-UND zero-recomputation
    + Wan VAE fused ChannelRMSNorm+SiLU, HW spatial pad, skip-final-cache, and Batched encode_pack.
  - Controlled dynamically at runtime by CAUSAL_WAM_ASCENDC=0/1 and COSMOS3_VAE_BATCH_SIZE=8.
"""

from __future__ import annotations

from collections import defaultdict
import os
import sys
import types

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _torch_checkpoint

from .ops import (
    build_csr_from_kv_indexes_cpp,
    can_use_fused_qk_rmsnorm_rope,
    can_use_fused_rope,
    fused_add_rmsnorm,
    fused_channel_rmsnorm_silu,
    fused_generation_attention_single_kv,
    fused_k_rmsnorm_rope,
    fused_qk_rmsnorm_rope,
    fused_relu2,
    fused_rope_qk,
    fused_rope_single,
    is_ascendc_enabled,
)

MOD_ATTENTION = "veomni.models.diffusers.causal_cosmos3.cosmos3_core.attention"
MOD_LAYERS = "veomni.models.diffusers.causal_cosmos3.cosmos3_core.layers"
MOD_TRANSFORMER = "veomni.models.diffusers.causal_cosmos3.cosmos3_transformer.modeling_cosmos3_transformer"
MOD_VAE = "veomni.models.diffusers.causal_cosmos3.cosmos3_core.vae"


def _is_text_identity(layout) -> bool:
    seen = set()
    prev = None
    for s, m in zip(layout.sample_ids, layout.modalities):
        if m == 0:
            if s != prev:
                if s in seen:
                    return False
                seen.add(s)
                prev = s
    return True


def _patch_attention(mod) -> None:
    if getattr(mod, "_causal_wam_ascendc_patched", False):
        return
    mod._causal_wam_ascendc_patched = True

    orig_prepare = mod.prepare_attention
    orig_und_attn = mod.understanding_attention
    orig_gen_attn = mod.generation_attention

    def _patched_prepare_attention(layout, device, *args, **kwargs):
        plan = orig_prepare(layout, device, *args, **kwargs)
        dev = torch.device(device)
        if plan.backend == "npu_tnd" and is_ascendc_enabled() and dev.type == "npu":
            object.__setattr__(plan, "_ascendc_text_is_identity", _is_text_identity(layout))
            if getattr(plan, "domain_order_kv", False):
                n_text = len(plan.modality_indexes[0])
                n_video = len(plan.modality_indexes[1])
                n_gen_all = len(plan.gen_indexes)
                stream_plans = (
                    ("gen", getattr(plan, "gen_plan", None), n_text + n_gen_all),
                    ("action", getattr(plan, "action_plan", None), n_text + n_gen_all),
                    ("video_only", getattr(plan, "video_only_plan", None), n_text + n_video),
                )
                for _, gplan, n_kv_total in stream_plans:
                    if gplan is None or not gplan.chunks:
                        continue
                    for chunk in gplan.chunks:
                        keys_list = chunk.kv_indexes.detach().to("cpu", dtype=torch.int32).tolist()
                        src_map_cpu, off_cpu, gid_cpu, cr_cpu = build_csr_from_kv_indexes_cpp(
                            keys_list, n_kv_total, 48
                        )
                        object.__setattr__(chunk, "kv_src_map", src_map_cpu.to(dev, non_blocking=True))
                        object.__setattr__(chunk, "csr_offsets", off_cpu.to(dev, non_blocking=True))
                        object.__setattr__(chunk, "csr_gather_ids", gid_cpu.to(dev, non_blocking=True))
                        object.__setattr__(chunk, "csr_core_ranges", cr_cpu.to(dev, non_blocking=True))
        return plan

    def _patched_understanding_attention(query, key, value, plan):
        if (
            query.shape[0]
            and plan.backend == "npu_tnd"
            and is_ascendc_enabled()
            and getattr(plan, "_ascendc_text_is_identity", False)
            and query.device.type == "npu"
        ):
            import torch_npu

            return torch_npu.npu_fusion_attention(
                query.contiguous(),
                key.contiguous(),
                value.contiguous(),
                head_num=query.shape[1],
                input_layout="TND",
                atten_mask=mod._compressed_causal_mask(query.device),
                scale=query.shape[-1] ** -0.5,
                keep_prob=1.0,
                sparse_mode=2,
                actual_seq_qlen=plan.text_ends,
                actual_seq_kvlen=plan.text_ends,
            )[0]
        return orig_und_attn(query, key, value, plan)

    def _patched_generation_attention(query, key, value, plan):
        if (
            query.shape[0]
            and plan.backend == "npu_tnd"
            and is_ascendc_enabled()
            and query.device.type == "npu"
            and key.dtype == torch.bfloat16
            and value.dtype == torch.bfloat16
            and plan.chunks
            and getattr(plan.chunks[0], "kv_src_map", None) is not None
        ):
            return fused_generation_attention_single_kv(query, key, value, plan.chunks)
        return orig_gen_attn(query, key, value, plan)

    mod.prepare_attention = _patched_prepare_attention
    mod.understanding_attention = _patched_understanding_attention
    mod.generation_attention = _patched_generation_attention

    # Re-bind references in modules that imported these functions by value.
    if MOD_LAYERS in sys.modules:
        sys.modules[MOD_LAYERS].understanding_attention = _patched_understanding_attention
        sys.modules[MOD_LAYERS].generation_attention = _patched_generation_attention
    if MOD_TRANSFORMER in sys.modules:
        sys.modules[MOD_TRANSFORMER].prepare_attention = _patched_prepare_attention


def _patch_layers(mod) -> None:
    if getattr(mod, "_causal_wam_ascendc_patched", False):
        return
    mod._causal_wam_ascendc_patched = True

    if MOD_ATTENTION in sys.modules:
        attn_mod = sys.modules[MOD_ATTENTION]
        _patch_attention(attn_mod)
        mod.understanding_attention = attn_mod.understanding_attention
        mod.generation_attention = attn_mod.generation_attention

    RMSNorm = mod.RMSNorm
    MLP = mod.MLP
    Cosmos3Attention = mod.Cosmos3Attention
    Cosmos3DecoderLayer = mod.Cosmos3DecoderLayer
    ExpertMode = getattr(mod, "ExpertMode", None)

    # 1. MLP.forward -> fused_relu2
    def _mlp_forward(self, x):
        up = self.up_proj(x)
        return self.down_proj(fused_relu2(up) if self.gate_proj is None else F.silu(self.gate_proj(x)) * up)

    MLP.forward = _mlp_forward

    # 2. Cosmos3Attention -> fused QK/K RMSNorm+RoPE + Frozen-UND split helpers
    orig_apply_rope = Cosmos3Attention.apply_rope

    def _apply_rope(self, query, key, cos, sin):
        if can_use_fused_rope(query, cos, sin) and can_use_fused_rope(key, cos, sin):
            return fused_rope_qk(query, key, cos, sin)
        return orig_apply_rope(self, query, key, cos, sin)

    def _qk_norm_and_rope(self, raw_q, raw_k, norm_q, norm_k, cos, sin):
        if (
            isinstance(norm_q, RMSNorm)
            and isinstance(norm_k, RMSNorm)
            and can_use_fused_qk_rmsnorm_rope(raw_q, norm_q.weight, cos, sin)
            and can_use_fused_qk_rmsnorm_rope(raw_k, norm_k.weight, cos, sin)
        ):
            return fused_qk_rmsnorm_rope(raw_q, raw_k, norm_q.weight, norm_k.weight, cos, sin, norm_q.eps)
        q = norm_q(raw_q)
        k = norm_k(raw_k)
        return self.apply_rope(q, k, cos, sin)

    def _compute_cross_ku(self, raw_ku, ku_rotated, cu, su):
        if self.k_norm_und_for_gen is None:
            return ku_rotated
        if can_use_fused_qk_rmsnorm_rope(raw_ku, self.k_norm_und_for_gen.weight, cu, su):
            return fused_k_rmsnorm_rope(raw_ku, self.k_norm_und_for_gen.weight, cu, su, self.k_norm_und_for_gen.eps)
        cross_ku = self.k_norm_und_for_gen(raw_ku)
        if can_use_fused_rope(cross_ku, cu, su):
            return fused_rope_single(cross_ku, cu, su)
        _, cross_ku = self.apply_rope(cross_ku, cross_ku, cu, su)
        return cross_ku

    def _project_text(self, und, tables):
        cu, su = tables
        raw_qu = self.to_q(und).view(-1, self.num_heads, self.head_dim)
        raw_ku = self.to_k(und).view(-1, self.num_kv_heads, self.head_dim)
        vu = self.to_v(und).view(-1, self.num_kv_heads, self.head_dim)
        qu, ku = self._qk_norm_and_rope(raw_qu, raw_ku, self.norm_q, self.norm_k, cu, su)
        cross_ku = self._compute_cross_ku(raw_ku, ku, cu, su)
        return qu, ku, vu, cross_ku

    def _project_generation(self, gen, tables):
        cg, sg = tables
        raw_qg = self.add_q_proj(gen).view(-1, self.num_heads, self.head_dim)
        raw_kg = self.add_k_proj(gen).view(-1, self.num_kv_heads, self.head_dim)
        vg = self.add_v_proj(gen).view(-1, self.num_kv_heads, self.head_dim)
        qg, kg = self._qk_norm_and_rope(raw_qg, raw_kg, self.norm_added_q, self.norm_added_k, cg, sg)
        return qg, kg, vg

    def _project_action(self, act, tables):
        raw_qa = self.action_q_proj(act).view(-1, self.action_num_heads, self.head_dim)
        raw_ka = self.action_k_proj(act).view(-1, self.num_kv_heads, self.head_dim)
        va = self.action_v_proj(act).view(-1, self.num_kv_heads, self.head_dim)
        if len(act):
            qa, ka = self._qk_norm_and_rope(raw_qa, raw_ka, self.norm_action_q, self.norm_action_k, *tables)
        else:
            qa = self.norm_action_q(raw_qa)
            ka = self.norm_action_k(raw_ka)
        return qa, ka, va

    def _forward_und_only(self, und, tables, plan):
        cu, su = tables[0]
        raw_qu = self.to_q(und).view(-1, self.num_heads, self.head_dim)
        raw_ku = self.to_k(und).view(-1, self.num_kv_heads, self.head_dim)
        vu = self.to_v(und).view(-1, self.num_kv_heads, self.head_dim)
        qu, ku = self._qk_norm_and_rope(raw_qu, raw_ku, self.norm_q, self.norm_k, cu, su)
        ou = mod.understanding_attention(qu, ku, vu, plan)
        return self.to_out(ou.flatten(1)), raw_ku, ku, vu

    def _forward_gen_action_only(self, gen, act, raw_ku, ku_rotated, vu, tables, plan):
        ui = plan.modality_indexes[0]
        is_joint = ExpertMode is not None and getattr(self, "expert_mode", None) is ExpertMode.JOINT_ACTION
        is_skip = ExpertMode is not None and getattr(self, "expert_mode", None) is ExpertMode.SKIP_ACTION
        is_shared = ExpertMode is None or getattr(self, "expert_mode", None) is ExpertMode.SHARED_ACTION
        gi = plan.gen_indexes if is_shared else plan.modality_indexes[1]

        cu, su = tables[0]
        cross_ku = self._compute_cross_ku(raw_ku, ku_rotated, cu, su)
        qg, kg, vg = self.project_generation(gen, tables[1])

        action_out = None
        if is_joint:
            qa, ka, va = self.project_action(act, tables[2])

        if plan.domain_order_kv:
            if is_joint and len(act):
                k, v = torch.cat((cross_ku, kg, ka)), torch.cat((vu, vg, va))
            else:
                k, v = torch.cat((cross_ku, kg)), torch.cat((vu, vg))
        else:
            n = len(ui) + len(plan.gen_indexes)
            k = kg.new_zeros(n, self.num_kv_heads, self.head_dim).index_copy(0, ui, cross_ku).index_copy(0, gi, kg)
            v = vg.new_zeros(n, self.num_kv_heads, self.head_dim).index_copy(0, ui, vu).index_copy(0, gi, vg)
            if is_joint and len(act):
                k = k.index_copy(0, plan.action_state_indexes, ka)
                v = v.index_copy(0, plan.action_state_indexes, va)

        if is_joint:
            og = mod.generation_attention(qg, k, v, plan.gen_plan)
            oa = mod.generation_attention(qa, k, v, plan.action_plan)
            action_out = self.to_action_out(oa.flatten(1))
        elif is_skip:
            og = mod.generation_attention(qg, k, v, plan.video_only_plan)
        else:
            og = mod.generation_attention(qg, k, v, plan.gen_plan)
        return self.to_add_out(og.flatten(1)), action_out

    def _attn_forward(self, und, gen, tables, plan, act=None):
        und_out, raw_ku, ku, vu = self.forward_und_only(und, tables, plan)
        gen_out, action_out = self.forward_gen_action_only(gen, act, raw_ku, ku, vu, tables, plan)
        return und_out, gen_out, action_out

    Cosmos3Attention.apply_rope = _apply_rope
    Cosmos3Attention._qk_norm_and_rope = _qk_norm_and_rope
    Cosmos3Attention._compute_cross_ku = _compute_cross_ku
    Cosmos3Attention.project_text = _project_text
    Cosmos3Attention.project_generation = _project_generation
    Cosmos3Attention.project_action = _project_action
    Cosmos3Attention.forward_und_only = _forward_und_only
    Cosmos3Attention.forward_gen_action_only = _forward_gen_action_only
    Cosmos3Attention.forward = _attn_forward

    # 3. Cosmos3DecoderLayer -> fused_add_rmsnorm + Frozen-UND zero-recomputation
    def _can_skip_und_recompute(self) -> bool:
        und_modules = (
            self.input_layernorm,
            self.post_attention_layernorm,
            self.mlp,
            self.self_attn.to_q,
            self.self_attn.to_k,
            self.self_attn.to_v,
            self.self_attn.to_out,
            self.self_attn.norm_q,
            self.self_attn.norm_k,
        )
        for m in und_modules:
            for p in m.parameters():
                if p.requires_grad:
                    return False
        return True

    def _forward_und_branch(self, und, tables, plan):
        und_out, raw_ku, ku, vu = self.self_attn.forward_und_only(self.input_layernorm(und), tables, plan)
        norm_und, und = fused_add_rmsnorm(und, und_out, self.post_attention_layernorm)
        und = und + self.mlp(norm_und)
        return und, raw_ku, ku, vu

    def _forward_gen_action_branch(self, gen, act, raw_ku, ku_rotated, vu, tables, plan):
        is_joint = ExpertMode is not None and getattr(self, "expert_mode", None) is ExpertMode.JOINT_ACTION
        gen_norm = self.input_layernorm_moe_gen(gen)
        act_norm = self.input_layernorm_moe_action(act) if is_joint else None
        gen_out, act_out = self.self_attn.forward_gen_action_only(
            gen_norm, act_norm, raw_ku, ku_rotated, vu, tables, plan
        )
        norm_gen, gen = fused_add_rmsnorm(gen, gen_out, self.post_attention_layernorm_moe_gen)
        gen = gen + self.mlp_moe_gen(norm_gen)
        if is_joint:
            norm_act, act = fused_add_rmsnorm(act, act_out, self.post_attention_layernorm_moe_action)
            act = act + self.mlp_moe_action(norm_act)
        return gen, act

    def _layer_forward(self, und, gen, tables, plan, act=None, use_gen_checkpoint: bool = False):
        is_joint = ExpertMode is not None and getattr(self, "expert_mode", None) is ExpertMode.JOINT_ACTION
        if use_gen_checkpoint:
            with torch.no_grad():
                und_next, raw_ku, ku, vu = self._forward_und_branch(und, tables, plan)
            gen_next, act_next = _torch_checkpoint(
                self._forward_gen_action_branch, gen, act, raw_ku, ku, vu, tables, plan, use_reentrant=False
            )
            return und_next, gen_next, act_next
        und_norm = self.input_layernorm(und)
        gen_norm = self.input_layernorm_moe_gen(gen)
        act_norm = self.input_layernorm_moe_action(act) if is_joint else None
        und_out, gen_out, act_out = self.self_attn(und_norm, gen_norm, tables, plan, act=act_norm)

        norm_und, und = fused_add_rmsnorm(und, und_out, self.post_attention_layernorm)
        norm_gen, gen = fused_add_rmsnorm(gen, gen_out, self.post_attention_layernorm_moe_gen)
        und = und + self.mlp(norm_und)
        gen = gen + self.mlp_moe_gen(norm_gen)
        if is_joint:
            norm_act, act = fused_add_rmsnorm(act, act_out, self.post_attention_layernorm_moe_action)
            act = act + self.mlp_moe_action(norm_act)
        return und, gen, act

    Cosmos3DecoderLayer.can_skip_und_recompute = _can_skip_und_recompute
    Cosmos3DecoderLayer._forward_und_branch = _forward_und_branch
    Cosmos3DecoderLayer._forward_gen_action_branch = _forward_gen_action_branch
    Cosmos3DecoderLayer.forward = _layer_forward


def _patch_transformer(mod) -> None:
    if getattr(mod, "_causal_wam_ascendc_patched", False):
        return
    mod._causal_wam_ascendc_patched = True

    if MOD_ATTENTION in sys.modules:
        _patch_attention(sys.modules[MOD_ATTENTION])
        mod.prepare_attention = sys.modules[MOD_ATTENTION].prepare_attention
    if MOD_LAYERS in sys.modules:
        _patch_layers(sys.modules[MOD_LAYERS])

    orig_checkpoint = mod.checkpoint
    Cosmos3DecoderLayer = mod.Cosmos3DecoderLayer

    def _smart_checkpoint(fn, *args, **kwargs):
        if (
            is_ascendc_enabled()
            and isinstance(fn, Cosmos3DecoderLayer)
            and len(args) >= 5
            and isinstance(args[0], torch.Tensor)
            and not args[0].requires_grad
            and fn.can_skip_und_recompute()
        ):
            und, gen, tables, plan, act = args[:5]
            return fn(und, gen, tables, plan, act, use_gen_checkpoint=True)
        return orig_checkpoint(fn, *args, **kwargs)

    mod.checkpoint = _smart_checkpoint


def _patch_vae(mod) -> None:
    if getattr(mod, "_causal_wam_ascendc_patched", False):
        return
    mod._causal_wam_ascendc_patched = True

    Cosmos3VideoVAE = mod.Cosmos3VideoVAE
    orig_init = Cosmos3VideoVAE.__init__
    orig_encode_pack = Cosmos3VideoVAE.encode_pack

    def _patch_vae_encoder_ops(self):
        from diffusers.models.autoencoders.autoencoder_kl_wan import (
            CACHE_T,
            WanCausalConv3d,
            WanRMS_norm,
            WanResidualBlock,
        )

        def _can_fuse(norm, x):
            return (
                is_ascendc_enabled()
                and isinstance(norm, WanRMS_norm)
                and norm.channel_first
                and isinstance(norm.bias, (int, float))
                and norm.bias == 0.0
                and x.device.type == "npu"
                and x.dtype == torch.bfloat16
                and x.ndim >= 3
                and (x.numel() // (x.shape[0] * x.shape[1])) % 16 == 0
            )

        for m in self.vae.encoder.modules():
            if isinstance(m, WanRMS_norm) and m.channel_first and isinstance(m.bias, (int, float)) and m.bias == 0.0:
                m._gamma_scaled_f32 = (m.gamma.detach().reshape(-1).float() * float(m.scale)).contiguous()
                orig_norm_fwd = m.forward

                def _fused_norm_fwd(self_norm, x, _orig=orig_norm_fwd):
                    if _can_fuse(self_norm, x):
                        return fused_channel_rmsnorm_silu(x, self_norm._gamma_scaled_f32, False)
                    return _orig(x)

                m.forward = types.MethodType(_fused_norm_fwd, m)

        for m in self.vae.encoder.modules():
            if isinstance(m, WanResidualBlock) and isinstance(m.nonlinearity, nn.SiLU):
                def _fused_resblock_fwd(self_blk, x, feat_cache=None, feat_idx=[0]):
                    h = self_blk.conv_shortcut(x)
                    if _can_fuse(self_blk.norm1, x):
                        x = fused_channel_rmsnorm_silu(x, self_blk.norm1._gamma_scaled_f32, True)
                    else:
                        x = self_blk.nonlinearity(self_blk.norm1(x))
                    skip_write = getattr(self.vae, "_skip_cache_write", False)
                    if feat_cache is not None:
                        idx = feat_idx[0]
                        if not skip_write:
                            cache_x = x[:, :, -CACHE_T:, :, :].clone()
                            if cache_x.shape[2] < 2 and feat_cache[idx] is not None:
                                cache_x = torch.cat(
                                    [feat_cache[idx][:, :, -1, :, :].unsqueeze(2).to(cache_x.device), cache_x], dim=2
                                )
                        x = self_blk.conv1(x, feat_cache[idx])
                        if not skip_write:
                            feat_cache[idx] = cache_x
                        feat_idx[0] += 1
                    else:
                        x = self_blk.conv1(x)
                    if _can_fuse(self_blk.norm2, x):
                        x = fused_channel_rmsnorm_silu(x, self_blk.norm2._gamma_scaled_f32, True)
                    else:
                        x = self_blk.nonlinearity(self_blk.norm2(x))
                    x = self_blk.dropout(x)
                    if feat_cache is not None:
                        idx = feat_idx[0]
                        if not skip_write:
                            cache_x = x[:, :, -CACHE_T:, :, :].clone()
                            if cache_x.shape[2] < 2 and feat_cache[idx] is not None:
                                cache_x = torch.cat(
                                    [feat_cache[idx][:, :, -1, :, :].unsqueeze(2).to(cache_x.device), cache_x], dim=2
                                )
                        x = self_blk.conv2(x, feat_cache[idx])
                        if not skip_write:
                            feat_cache[idx] = cache_x
                        feat_idx[0] += 1
                    else:
                        x = self_blk.conv2(x)
                    return x + h

                m.forward = types.MethodType(_fused_resblock_fwd, m)

        for m in self.vae.encoder.modules():
            if isinstance(m, WanCausalConv3d):
                w_l, w_r, h_t, h_b, t_f, t_b = m._padding
                if w_l == w_r and h_t == h_b and t_b == 0 and (h_t > 0 or w_l > 0):
                    m._hw_spatial_pad = (0, h_t, w_l)
                    m._t_pad = t_f

                    def _fast_conv3d_fwd(self_c, x, cache_x=None):
                        t_pad = self_c._t_pad
                        if cache_x is not None and t_pad > 0:
                            cache_x = cache_x.to(x.device)
                            x = torch.cat([cache_x, x], dim=2)
                            t_pad -= cache_x.shape[2]
                        if t_pad > 0:
                            x = F.pad(x, (0, 0, 0, 0, t_pad, 0))
                        return F.conv3d(
                            x,
                            self_c.weight,
                            self_c.bias,
                            self_c.stride,
                            self_c._hw_spatial_pad,
                            self_c.dilation,
                            self_c.groups,
                        )

                    m.forward = types.MethodType(_fast_conv3d_fwd, m)

    def _patched_init(self, weights_path, *, device, dtype=torch.bfloat16):
        orig_init(self, weights_path, device=device, dtype=dtype)
        if is_ascendc_enabled() and torch.device(device).type == "npu":
            self._patch_vae_encoder_ops()

    def _patched_encode_pixels(self, pixels):
        frames, height, width = pixels.shape[2:]
        chunk_frames = mod._encode_chunk_frames(height, width)
        if self.vae.config.patch_size is not None:
            pixels = mod.patchify(pixels, patch_size=self.vae.config.patch_size)
        latents = []
        start = 0
        try:
            while start < frames:
                end = 1 if start == 0 else min(start + chunk_frames, frames)
                self.vae._skip_cache_write = end >= frames
                features = self.vae.encoder(
                    pixels[:, :, start:end].contiguous(), feat_cache=self.vae._enc_feat_map, feat_idx=[0]
                )
                mean = self.vae.quant_conv(features).chunk(2, dim=1)[0]
                latents.append((mean - self.latent_mean) * self.latent_inv_std)
                del features, mean
                start = end
        finally:
            self.vae._skip_cache_write = False
        return torch.cat(latents, dim=2)

    @torch.no_grad()
    def _forward_batch(self, videos):
        if len(videos) == 1:
            return [self(videos[0])]
        _, frames, height, width = videos[0].shape
        temporal, spatial = self.vae.config.scale_factor_temporal, self.vae.config.scale_factor_spatial
        if frames < 1 or (frames - 1) % temporal or height % spatial or width % spatial:
            raise ValueError("Video must have 1+k*temporal frames and VAE-aligned spatial dimensions")
        self.vae.eval()
        dev = self.latent_mean.device
        if all(v.device.type == "cpu" for v in videos):
            pixels = torch.stack(videos, dim=0).to(device=dev, non_blocking=True).to(dtype=torch.float32)
        else:
            pixels = torch.stack([v.to(device=dev, dtype=torch.float32, non_blocking=True) for v in videos], dim=0)
        pixels = pixels.div_(127.5).sub_(1.0).to(self.vae.dtype)
        with torch.autocast(device_type=pixels.device.type, enabled=False):
            with self._independent_cache():
                latents = self._encode_pixels(pixels)
        latents = latents.float()
        return [latents[i] for i in range(len(videos))]

    def _patched_encode_pack(self, samples):
        vae_bs = int(os.environ.get("COSMOS3_VAE_BATCH_SIZE", "8"))
        if not is_ascendc_enabled() or vae_bs <= 1 or len(samples) <= 1 or self.latent_mean.device.type != "npu":
            return orig_encode_pack(self, samples)
        groups = defaultdict(list)
        for idx, sample in enumerate(samples):
            v = sample["video"]
            if v.dtype != torch.uint8 or v.ndim != 4 or v.shape[0] != 3:
                raise ValueError("Expected an already resized uint8 video [3,T,H,W]")
            groups[tuple(v.shape)].append(idx)
        latents_by_idx = [None] * len(samples)
        for _, idxs in groups.items():
            for start in range(0, len(idxs), vae_bs):
                batch_idxs = idxs[start : start + vae_bs]
                batch_latents = self._forward_batch([samples[i]["video"] for i in batch_idxs])
                for i, lat in zip(batch_idxs, batch_latents):
                    latents_by_idx[i] = lat
        return [
            {**{key: value for key, value in sample.items() if key != "video"}, "video_latents": latents_by_idx[i]}
            for i, sample in enumerate(samples)
        ]

    Cosmos3VideoVAE._patch_vae_encoder_ops = _patch_vae_encoder_ops
    Cosmos3VideoVAE.__init__ = _patched_init
    Cosmos3VideoVAE._encode_pixels = _patched_encode_pixels
    Cosmos3VideoVAE._forward_batch = _forward_batch
    Cosmos3VideoVAE.encode_pack = _patched_encode_pack


_PATCHERS = {
    MOD_ATTENTION: _patch_attention,
    MOD_LAYERS: _patch_layers,
    MOD_TRANSFORMER: _patch_transformer,
    MOD_VAE: _patch_vae,
}


def patch_module(fullname: str, module) -> None:
    patcher = _PATCHERS.get(fullname)
    if patcher is not None:
        patcher(module)


def patch_veomni() -> None:
    """Eagerly register the autoload hook and patch any already-imported Veomni Cosmos3 modules."""
    from .autoload import install_import_hook

    install_import_hook()
    for fullname in _PATCHERS:
        if fullname in sys.modules:
            patch_module(fullname, sys.modules[fullname])
