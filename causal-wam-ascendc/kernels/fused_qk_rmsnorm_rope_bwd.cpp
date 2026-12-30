#include "kernel_operator.h"

using namespace AscendC;

constexpr int32_t QKNRB_BUF_NUM = 2;
constexpr uint32_t QKNRB_TOK_TILE = 3;

class KernelFusedQKRmsNormRopeBwd {
public:
    __aicore__ inline KernelFusedQKRmsNormRopeBwd() {}
    __aicore__ inline void Init(
        GM_ADDR dq_out, GM_ADDR dk_out, GM_ADDR q_in, GM_ADDR k_in,
        GM_ADDR rstd_q, GM_ADDR rstd_k, GM_ADDR wq, GM_ADDR wk,
        GM_ADDR cos_t, GM_ADDR sin_t,
        GM_ADDR dq_in, GM_ADDR dk_in, GM_ADDR dwq_part, GM_ADDR dwk_part,
        uint32_t num_tokens, uint32_t hq, uint32_t hk, uint32_t head_dim) {
        uint32_t blk_num = GetBlockNum();
        uint32_t blk_idx = GetBlockIdx();
        this->blk_idx = blk_idx;
        uint32_t base = num_tokens / blk_num;
        uint32_t rem = num_tokens % blk_num;
        this->start_tok = blk_idx * base + (blk_idx < rem ? blk_idx : rem);
        this->my_toks = base + (blk_idx < rem ? 1 : 0);
        this->hq = hq;
        this->hk = hk;
        this->head_dim = head_dim;
        this->half_dim = head_dim / 2;
        this->inv_d = 1.0f / static_cast<float>(static_cast<int32_t>(head_dim));
        uint32_t max_h = (hq > hk) ? hq : hk;

        if (hq > 0) {
            dqOutGm.SetGlobalBuffer((__gm__ bfloat16_t *)dq_out, static_cast<uint64_t>(num_tokens) * hq * head_dim);
            qInGm.SetGlobalBuffer((__gm__ bfloat16_t *)q_in, static_cast<uint64_t>(num_tokens) * hq * head_dim);
            dqInGm.SetGlobalBuffer((__gm__ bfloat16_t *)dq_in, static_cast<uint64_t>(num_tokens) * hq * head_dim);
            rstdQGm.SetGlobalBuffer((__gm__ float *)rstd_q, static_cast<uint64_t>(num_tokens) * hq);
            wqGm.SetGlobalBuffer((__gm__ bfloat16_t *)wq, head_dim);
            dwqPartGm.SetGlobalBuffer((__gm__ float *)dwq_part, static_cast<uint64_t>(blk_num) * head_dim);
            pipe.InitBuffer(bufWQF32, head_dim * sizeof(float));
            pipe.InitBuffer(bufDWQ, head_dim * sizeof(float));
        }
        if (hk > 0) {
            dkOutGm.SetGlobalBuffer((__gm__ bfloat16_t *)dk_out, static_cast<uint64_t>(num_tokens) * hk * head_dim);
            kInGm.SetGlobalBuffer((__gm__ bfloat16_t *)k_in, static_cast<uint64_t>(num_tokens) * hk * head_dim);
            dkInGm.SetGlobalBuffer((__gm__ bfloat16_t *)dk_in, static_cast<uint64_t>(num_tokens) * hk * head_dim);
            rstdKGm.SetGlobalBuffer((__gm__ float *)rstd_k, static_cast<uint64_t>(num_tokens) * hk);
            wkGm.SetGlobalBuffer((__gm__ bfloat16_t *)wk, head_dim);
            dwkPartGm.SetGlobalBuffer((__gm__ float *)dwk_part, static_cast<uint64_t>(blk_num) * head_dim);
            pipe.InitBuffer(bufWKF32, head_dim * sizeof(float));
            pipe.InitBuffer(bufDWK, head_dim * sizeof(float));
        }
        cosGm.SetGlobalBuffer((__gm__ bfloat16_t *)cos_t, static_cast<uint64_t>(num_tokens) * head_dim);
        sinGm.SetGlobalBuffer((__gm__ bfloat16_t *)sin_t, static_cast<uint64_t>(num_tokens) * head_dim);

        // Total UB for QKNRB_TOK_TILE=3, max_h=16, D=128:
        // inQueueX(24KB) + outQueueDX(24KB) + bufDYF32(24KB) + bufXF32(24KB) + bufT1(24KB) + bufT2(24KB) + misc(~8KB) = 152KB < 192KB!
        pipe.InitBuffer(inQueueX, QKNRB_BUF_NUM, QKNRB_TOK_TILE * max_h * head_dim * sizeof(bfloat16_t));
        pipe.InitBuffer(inQueueRstd, QKNRB_BUF_NUM, QKNRB_TOK_TILE * max_h * sizeof(float));
        pipe.InitBuffer(outQueueDX, QKNRB_BUF_NUM, QKNRB_TOK_TILE * max_h * head_dim * sizeof(bfloat16_t));
        pipe.InitBuffer(outQueueDW, 1, head_dim * sizeof(float));

        pipe.InitBuffer(bufCosF32, QKNRB_TOK_TILE * head_dim * sizeof(float));
        pipe.InitBuffer(bufSinF32, QKNRB_TOK_TILE * head_dim * sizeof(float));
        pipe.InitBuffer(bufDYF32, QKNRB_TOK_TILE * max_h * head_dim * sizeof(float));
        pipe.InitBuffer(bufXF32, QKNRB_TOK_TILE * max_h * head_dim * sizeof(float));
        pipe.InitBuffer(bufT1, QKNRB_TOK_TILE * max_h * head_dim * sizeof(float));
        pipe.InitBuffer(bufT2, QKNRB_TOK_TILE * max_h * head_dim * sizeof(float));
        pipe.InitBuffer(bufRed, QKNRB_TOK_TILE * max_h * sizeof(float));
        pipe.InitBuffer(bufBcastRstd, QKNRB_TOK_TILE * max_h * 8 * sizeof(float));
        pipe.InitBuffer(bufBcastDot, QKNRB_TOK_TILE * max_h * 8 * sizeof(float));
    }

    __aicore__ inline void InvRopeAndNormBwd(
        LocalTensor<float> &dyF32, LocalTensor<float> &xF32,
        LocalTensor<float> &rstdLocal, LocalTensor<float> &wF32, LocalTensor<float> &dwAcc,
        LocalTensor<float> &cosF32, LocalTensor<float> &sinF32,
        LocalTensor<float> &t1, LocalTensor<float> &t2, LocalTensor<float> &red,
        LocalTensor<float> &bcastRstd, LocalTensor<float> &bcastDot,
        uint32_t cur_toks, uint32_t num_heads) {
        uint32_t D = this->head_dim;
        uint32_t H = this->half_dim;
        uint32_t total_heads = cur_toks * num_heads;
        uint32_t total_elems = total_heads * D;
        uint8_t head_stride = static_cast<uint8_t>(D / 8);
        uint8_t rep_all = static_cast<uint8_t>(total_heads);
        uint8_t rep_tok = static_cast<uint8_t>(num_heads);
        BinaryRepeatParams same_half(1, 1, 1, head_stride, head_stride, head_stride);
        BinaryRepeatParams bcast_w(1, 1, 1, head_stride, head_stride, 0);
        BinaryRepeatParams bcast_row(1, 1, 0, head_stride, head_stride, 1);

        // 1. Inverse RoPE per token (pure vector, zero scalar sync)
        for (uint32_t t = 0; t < cur_toks; ++t) {
            uint32_t cs_off = t * D;
            uint32_t x_off = t * num_heads * D;
            Mul(t1[0], dyF32[x_off],     cosF32[cs_off],     H, rep_tok, bcast_w);
            Mul(t2[0], dyF32[x_off + H], sinF32[cs_off + H], H, rep_tok, bcast_w);
            Mul(t1[H], dyF32[x_off + H], cosF32[cs_off + H], H, rep_tok, bcast_w);
            Mul(t2[H], dyF32[x_off],     sinF32[cs_off],     H, rep_tok, bcast_w);
            Add(dyF32[x_off],     t1[0], t2[0], H, rep_tok, same_half);
            Sub(dyF32[x_off + H], t1[H], t2[H], H, rep_tok, same_half);
        }

        // 2. x_hat = x * rstd for ALL tokens * heads in one shot via Brcb!
        Brcb(bcastRstd, rstdLocal, static_cast<uint8_t>(total_heads / 8), BrcbRepeatParams(1, 8));
        Mul(xF32[0], xF32[0], bcastRstd, H, rep_all, bcast_row);
        Mul(xF32[H], xF32[H], bcastRstd, H, rep_all, bcast_row);

        // 3. Accumulate dw: t1 = dz * x_hat, then tree-reduce all rows into dwAcc
        Mul(t1, dyF32, xF32, total_elems);
        uint32_t tok_elems = num_heads * D;
        for (uint32_t t = 1; t < cur_toks; ++t) {
            Add(t1[0], t1[0], t1[t * tok_elems], tok_elems);
        }
        for (uint32_t stride = num_heads >> 1; stride >= 1; stride >>= 1) {
            Add(t1[0], t1[0], t1[stride * D], stride * D);
        }
        Add(dwAcc, dwAcc, t1[0], D);

        // 4. u = dz * w across ALL tokens * heads
        Mul(dyF32[0], dyF32[0], wF32[0], H, rep_all, bcast_w);
        Mul(dyF32[H], dyF32[H], wF32[H], H, rep_all, bcast_w);

        // 5. dot = mean(u * x_hat) per head across ALL tokens * heads
        Mul(t1, dyF32, xF32, total_elems);
        Add(t2[0], t1[0], t1[H], H, rep_all, same_half);
        WholeReduceSum(red, t2, H, rep_all, 1, 1, head_stride);
        Muls(red, red, this->inv_d, total_heads);

        // 6. dx = rstd * (u - x_hat * dot) across ALL tokens * heads via Brcb!
        Brcb(bcastDot, red, static_cast<uint8_t>(total_heads / 8), BrcbRepeatParams(1, 8));
        Mul(t1[0], xF32[0], bcastDot, H, rep_all, bcast_row);
        Mul(t1[H], xF32[H], bcastDot, H, rep_all, bcast_row);
        Sub(dyF32, dyF32, t1, total_elems);
        Mul(dyF32[0], dyF32[0], bcastRstd, H, rep_all, bcast_row);
        Mul(dyF32[H], dyF32[H], bcastRstd, H, rep_all, bcast_row);
    }

    __aicore__ inline void Process() {
        LocalTensor<float> wqF32, wkF32, dwqAcc, dwkAcc;
        if (this->hq > 0) {
            LocalTensor<bfloat16_t> wIn = inQueueX.AllocTensor<bfloat16_t>();
            DataCopy(wIn, wqGm, this->head_dim);
            inQueueX.EnQue(wIn);
            wIn = inQueueX.DeQue<bfloat16_t>();
            wqF32 = bufWQF32.Get<float>();
            Cast(wqF32, wIn, RoundMode::CAST_NONE, this->head_dim);
            inQueueX.FreeTensor(wIn);
            dwqAcc = bufDWQ.Get<float>();
            Duplicate(dwqAcc, 0.0f, this->head_dim);
        }
        if (this->hk > 0) {
            LocalTensor<bfloat16_t> wIn = inQueueX.AllocTensor<bfloat16_t>();
            DataCopy(wIn, wkGm, this->head_dim);
            inQueueX.EnQue(wIn);
            wIn = inQueueX.DeQue<bfloat16_t>();
            wkF32 = bufWKF32.Get<float>();
            Cast(wkF32, wIn, RoundMode::CAST_NONE, this->head_dim);
            inQueueX.FreeTensor(wIn);
            dwkAcc = bufDWK.Get<float>();
            Duplicate(dwkAcc, 0.0f, this->head_dim);
        }

        LocalTensor<float> cosF32 = bufCosF32.Get<float>();
        LocalTensor<float> sinF32 = bufSinF32.Get<float>();
        LocalTensor<float> dyF32 = bufDYF32.Get<float>();
        LocalTensor<float> xF32 = bufXF32.Get<float>();
        LocalTensor<float> t1 = bufT1.Get<float>();
        LocalTensor<float> t2 = bufT2.Get<float>();
        LocalTensor<float> red = bufRed.Get<float>();
        LocalTensor<float> bcastRstd = bufBcastRstd.Get<float>();
        LocalTensor<float> bcastDot = bufBcastDot.Get<float>();

        uint32_t done = 0;
        while (done < this->my_toks) {
            uint32_t cur = (this->my_toks - done > QKNRB_TOK_TILE) ? QKNRB_TOK_TILE : (this->my_toks - done);
            uint64_t tok_off = this->start_tok + done;
            uint32_t cs_cnt = cur * this->head_dim;

            LocalTensor<bfloat16_t> cIn = inQueueX.AllocTensor<bfloat16_t>();
            DataCopy(cIn, cosGm[tok_off * this->head_dim], cs_cnt);
            inQueueX.EnQue(cIn);
            LocalTensor<bfloat16_t> sIn = inQueueX.AllocTensor<bfloat16_t>();
            DataCopy(sIn, sinGm[tok_off * this->head_dim], cs_cnt);
            inQueueX.EnQue(sIn);

            cIn = inQueueX.DeQue<bfloat16_t>();
            Cast(cosF32, cIn, RoundMode::CAST_NONE, cs_cnt);
            inQueueX.FreeTensor(cIn);

            if (this->hq > 0) {
                LocalTensor<bfloat16_t> dqIn = inQueueX.AllocTensor<bfloat16_t>();
                DataCopy(dqIn, dqOutGm[tok_off * this->hq * this->head_dim], cur * this->hq * this->head_dim);
                inQueueX.EnQue(dqIn);
                LocalTensor<float> rIn = inQueueRstd.AllocTensor<float>();
                DataCopy(rIn, rstdQGm[tok_off * this->hq], cur * this->hq);
                inQueueRstd.EnQue(rIn);
            }

            sIn = inQueueX.DeQue<bfloat16_t>();
            Cast(sinF32, sIn, RoundMode::CAST_NONE, cs_cnt);
            inQueueX.FreeTensor(sIn);

            if (this->hq > 0) {
                uint32_t q_cnt = cur * this->hq * this->head_dim;
                LocalTensor<bfloat16_t> qIn = inQueueX.AllocTensor<bfloat16_t>();
                DataCopy(qIn, qInGm[tok_off * this->hq * this->head_dim], q_cnt);
                inQueueX.EnQue(qIn);

                LocalTensor<bfloat16_t> dqIn = inQueueX.DeQue<bfloat16_t>();
                Cast(dyF32, dqIn, RoundMode::CAST_NONE, q_cnt);
                inQueueX.FreeTensor(dqIn);

                if (this->hk > 0) {
                    LocalTensor<bfloat16_t> dkIn = inQueueX.AllocTensor<bfloat16_t>();
                    DataCopy(dkIn, dkOutGm[tok_off * this->hk * this->head_dim], cur * this->hk * this->head_dim);
                    inQueueX.EnQue(dkIn);
                    LocalTensor<float> rK = inQueueRstd.AllocTensor<float>();
                    DataCopy(rK, rstdKGm[tok_off * this->hk], cur * this->hk);
                    inQueueRstd.EnQue(rK);
                }

                qIn = inQueueX.DeQue<bfloat16_t>();
                Cast(xF32, qIn, RoundMode::CAST_NONE, q_cnt);
                inQueueX.FreeTensor(qIn);

                LocalTensor<float> rIn = inQueueRstd.DeQue<float>();
                InvRopeAndNormBwd(dyF32, xF32, rIn, wqF32, dwqAcc, cosF32, sinF32, t1, t2, red, bcastRstd, bcastDot, cur, this->hq);
                inQueueRstd.FreeTensor(rIn);

                LocalTensor<bfloat16_t> dqOut = outQueueDX.AllocTensor<bfloat16_t>();
                Cast(dqOut, dyF32, RoundMode::CAST_RINT, q_cnt);
                outQueueDX.EnQue(dqOut);
                dqOut = outQueueDX.DeQue<bfloat16_t>();
                DataCopy(dqInGm[tok_off * this->hq * this->head_dim], dqOut, q_cnt);
                outQueueDX.FreeTensor(dqOut);
            } else if (this->hk > 0) {
                LocalTensor<bfloat16_t> dkIn = inQueueX.AllocTensor<bfloat16_t>();
                DataCopy(dkIn, dkOutGm[tok_off * this->hk * this->head_dim], cur * this->hk * this->head_dim);
                inQueueX.EnQue(dkIn);
                LocalTensor<float> rK = inQueueRstd.AllocTensor<float>();
                DataCopy(rK, rstdKGm[tok_off * this->hk], cur * this->hk);
                inQueueRstd.EnQue(rK);
            }

            if (this->hk > 0) {
                uint32_t k_cnt = cur * this->hk * this->head_dim;
                LocalTensor<bfloat16_t> kIn = inQueueX.AllocTensor<bfloat16_t>();
                DataCopy(kIn, kInGm[tok_off * this->hk * this->head_dim], k_cnt);
                inQueueX.EnQue(kIn);

                LocalTensor<bfloat16_t> dkIn = inQueueX.DeQue<bfloat16_t>();
                Cast(dyF32, dkIn, RoundMode::CAST_NONE, k_cnt);
                inQueueX.FreeTensor(dkIn);

                kIn = inQueueX.DeQue<bfloat16_t>();
                Cast(xF32, kIn, RoundMode::CAST_NONE, k_cnt);
                inQueueX.FreeTensor(kIn);

                LocalTensor<float> rIn = inQueueRstd.DeQue<float>();
                InvRopeAndNormBwd(dyF32, xF32, rIn, wkF32, dwkAcc, cosF32, sinF32, t1, t2, red, bcastRstd, bcastDot, cur, this->hk);
                inQueueRstd.FreeTensor(rIn);

                LocalTensor<bfloat16_t> dkOut = outQueueDX.AllocTensor<bfloat16_t>();
                Cast(dkOut, dyF32, RoundMode::CAST_RINT, k_cnt);
                outQueueDX.EnQue(dkOut);
                dkOut = outQueueDX.DeQue<bfloat16_t>();
                DataCopy(dkInGm[tok_off * this->hk * this->head_dim], dkOut, k_cnt);
                outQueueDX.FreeTensor(dkOut);
            }
            done += cur;
        }

        if (this->hq > 0) {
            LocalTensor<float> dwOut = outQueueDW.AllocTensor<float>();
            Adds(dwOut, dwqAcc, 0.0f, this->head_dim);
            outQueueDW.EnQue(dwOut);
            dwOut = outQueueDW.DeQue<float>();
            DataCopy(dwqPartGm[this->blk_idx * this->head_dim], dwOut, this->head_dim);
            outQueueDW.FreeTensor(dwOut);
        }
        if (this->hk > 0) {
            LocalTensor<float> dwOut = outQueueDW.AllocTensor<float>();
            Adds(dwOut, dwkAcc, 0.0f, this->head_dim);
            outQueueDW.EnQue(dwOut);
            dwOut = outQueueDW.DeQue<float>();
            DataCopy(dwkPartGm[this->blk_idx * this->head_dim], dwOut, this->head_dim);
            outQueueDW.FreeTensor(dwOut);
        }
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, QKNRB_BUF_NUM> inQueueX, inQueueRstd;
    TQue<QuePosition::VECOUT, QKNRB_BUF_NUM> outQueueDX;
    TQue<QuePosition::VECOUT, 1> outQueueDW;
    TBuf<TPosition::VECCALC> bufWQF32, bufWKF32, bufDWQ, bufDWK, bufCosF32, bufSinF32, bufDYF32, bufXF32, bufT1, bufT2, bufRed, bufBcastRstd, bufBcastDot;
    GlobalTensor<bfloat16_t> dqOutGm, qInGm, dqInGm, dkOutGm, kInGm, dkInGm, wqGm, wkGm, cosGm, sinGm;
    GlobalTensor<float> rstdQGm, rstdKGm, dwqPartGm, dwkPartGm;
    uint32_t blk_idx, start_tok, my_toks, hq, hk, head_dim, half_dim;
    float inv_d;
};

extern "C" __global__ __aicore__ void fused_qk_rmsnorm_rope_bwd(
    GM_ADDR dq_out, GM_ADDR dk_out, GM_ADDR q_in, GM_ADDR k_in,
    GM_ADDR rstd_q, GM_ADDR rstd_k, GM_ADDR wq, GM_ADDR wk,
    GM_ADDR cos_t, GM_ADDR sin_t,
    GM_ADDR dq_in, GM_ADDR dk_in, GM_ADDR dwq_part, GM_ADDR dwk_part,
    uint32_t num_tokens, uint32_t hq, uint32_t hk, uint32_t head_dim) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    KernelFusedQKRmsNormRopeBwd op;
    op.Init(dq_out, dk_out, q_in, k_in, rstd_q, rstd_k, wq, wk, cos_t, sin_t, dq_in, dk_in, dwq_part, dwk_part, num_tokens, hq, hk, head_dim);
    op.Process();
}
