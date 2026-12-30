#include "kernel_operator.h"

using namespace AscendC;

constexpr int32_t QKNR_BUF_NUM = 2;
constexpr uint32_t QKNR_TOK_TILE = 4;

class KernelFusedQKRmsNormRopeFwd {
public:
    __aicore__ inline KernelFusedQKRmsNormRopeFwd() {}
    __aicore__ inline void Init(
        GM_ADDR q, GM_ADDR k, GM_ADDR wq, GM_ADDR wk, GM_ADDR cos_t, GM_ADDR sin_t,
        GM_ADDR out_q, GM_ADDR out_k, GM_ADDR rstd_q, GM_ADDR rstd_k,
        uint32_t num_tokens, uint32_t hq, uint32_t hk, uint32_t head_dim, float eps) {
        uint32_t blk_num = GetBlockNum();
        uint32_t blk_idx = GetBlockIdx();
        uint32_t base = num_tokens / blk_num;
        uint32_t rem = num_tokens % blk_num;
        this->start_tok = blk_idx * base + (blk_idx < rem ? blk_idx : rem);
        this->my_toks = base + (blk_idx < rem ? 1 : 0);
        this->hq = hq;
        this->hk = hk;
        this->head_dim = head_dim;
        this->half_dim = head_dim / 2;
        this->eps = eps;
        this->inv_d = 1.0f / static_cast<float>(static_cast<int32_t>(head_dim));
        uint32_t max_h = (hq > hk) ? hq : hk;

        if (hq > 0) {
            qGm.SetGlobalBuffer((__gm__ bfloat16_t *)q, static_cast<uint64_t>(num_tokens) * hq * head_dim);
            outQGm.SetGlobalBuffer((__gm__ bfloat16_t *)out_q, static_cast<uint64_t>(num_tokens) * hq * head_dim);
            wqGm.SetGlobalBuffer((__gm__ bfloat16_t *)wq, head_dim);
            rstdQGm.SetGlobalBuffer((__gm__ float *)rstd_q, static_cast<uint64_t>(num_tokens) * hq);
            pipe.InitBuffer(bufWQF32, head_dim * sizeof(float));
        }
        if (hk > 0) {
            kGm.SetGlobalBuffer((__gm__ bfloat16_t *)k, static_cast<uint64_t>(num_tokens) * hk * head_dim);
            outKGm.SetGlobalBuffer((__gm__ bfloat16_t *)out_k, static_cast<uint64_t>(num_tokens) * hk * head_dim);
            wkGm.SetGlobalBuffer((__gm__ bfloat16_t *)wk, head_dim);
            rstdKGm.SetGlobalBuffer((__gm__ float *)rstd_k, static_cast<uint64_t>(num_tokens) * hk);
            pipe.InitBuffer(bufWKF32, head_dim * sizeof(float));
        }
        cosGm.SetGlobalBuffer((__gm__ bfloat16_t *)cos_t, static_cast<uint64_t>(num_tokens) * head_dim);
        sinGm.SetGlobalBuffer((__gm__ bfloat16_t *)sin_t, static_cast<uint64_t>(num_tokens) * head_dim);

        pipe.InitBuffer(inQueueX, QKNR_BUF_NUM, QKNR_TOK_TILE * max_h * head_dim * sizeof(bfloat16_t));
        pipe.InitBuffer(outQueueY, QKNR_BUF_NUM, QKNR_TOK_TILE * max_h * head_dim * sizeof(bfloat16_t));
        pipe.InitBuffer(outQueueRstd, QKNR_BUF_NUM, QKNR_TOK_TILE * max_h * sizeof(float));

        pipe.InitBuffer(bufXF32, QKNR_TOK_TILE * max_h * head_dim * sizeof(float));
        pipe.InitBuffer(bufCosF32, QKNR_TOK_TILE * head_dim * sizeof(float));
        pipe.InitBuffer(bufSinF32, QKNR_TOK_TILE * head_dim * sizeof(float));
        pipe.InitBuffer(bufT1, QKNR_TOK_TILE * max_h * head_dim * sizeof(float));
        pipe.InitBuffer(bufT2, QKNR_TOK_TILE * max_h * head_dim * sizeof(float));
        pipe.InitBuffer(bufRed, QKNR_TOK_TILE * max_h * 8 * sizeof(float));
    }

    __aicore__ inline void NormAndRotate(
        LocalTensor<float> &xF32, LocalTensor<float> &wF32,
        LocalTensor<float> &cosF32, LocalTensor<float> &sinF32,
        LocalTensor<float> &rstdLocal,
        LocalTensor<float> &t1, LocalTensor<float> &t2, LocalTensor<float> &bcast,
        uint32_t cur_toks, uint32_t num_heads) {
        uint32_t D = this->head_dim;
        uint32_t H = this->half_dim;
        uint32_t total_heads = cur_toks * num_heads;
        uint32_t total_elems = total_heads * D;
        uint8_t head_stride = static_cast<uint8_t>(D / 8); // 16 for D=128
        uint8_t rep_all = static_cast<uint8_t>(total_heads);
        uint8_t rep_tok = static_cast<uint8_t>(num_heads);
        BinaryRepeatParams same_half(1, 1, 1, head_stride, head_stride, head_stride);
        BinaryRepeatParams bcast_w(1, 1, 1, head_stride, head_stride, 0);
        BinaryRepeatParams bcast_row(1, 1, 0, head_stride, head_stride, 1);

        // 1. x^2 and per-head RMS across ALL tokens * heads in one shot
        Mul(t1, xF32, xF32, total_elems);
        Add(t2[0], t1[0], t1[H], H, rep_all, same_half);
        WholeReduceSum(rstdLocal, t2, H, rep_all, 1, 1, head_stride);
        Muls(rstdLocal, rstdLocal, this->inv_d, total_heads);
        Adds(rstdLocal, rstdLocal, this->eps, total_heads);
        Rsqrt(rstdLocal, rstdLocal, total_heads);

        // 2. Broadcast each head rstd to 1 block (8 floats) via hardware Brcb, then scale ALL heads in 2 vector ops!
        Brcb(bcast, rstdLocal, static_cast<uint8_t>(total_heads / 8), BrcbRepeatParams(1, 8));
        Mul(xF32[0], xF32[0], bcast, H, rep_all, bcast_row);
        Mul(xF32[H], xF32[H], bcast, H, rep_all, bcast_row);

        // 3. Multiply by RMSNorm weight w across ALL tokens * heads in 2 vector ops!
        Mul(xF32[0], xF32[0], wF32[0], H, rep_all, bcast_w);
        Mul(xF32[H], xF32[H], wF32[H], H, rep_all, bcast_w);

        // 4. RoPE rotation (cos/sin per token broadcast across all num_heads)
        for (uint32_t t = 0; t < cur_toks; ++t) {
            uint32_t cs_off = t * D;
            uint32_t x_off = t * num_heads * D;
            Mul(t1[0], xF32[x_off],     cosF32[cs_off],     H, rep_tok, bcast_w);
            Mul(t2[0], xF32[x_off + H], sinF32[cs_off],     H, rep_tok, bcast_w);
            Mul(t1[H], xF32[x_off + H], cosF32[cs_off + H], H, rep_tok, bcast_w);
            Mul(t2[H], xF32[x_off],     sinF32[cs_off + H], H, rep_tok, bcast_w);
            Sub(xF32[x_off],     t1[0], t2[0], H, rep_tok, same_half);
            Add(xF32[x_off + H], t1[H], t2[H], H, rep_tok, same_half);
        }
    }

    __aicore__ inline void Process() {
        if (this->my_toks == 0) return;
        LocalTensor<float> wqF32, wkF32;
        if (this->hq > 0) {
            LocalTensor<bfloat16_t> wIn = inQueueX.AllocTensor<bfloat16_t>();
            DataCopy(wIn, wqGm, this->head_dim);
            inQueueX.EnQue(wIn);
            wIn = inQueueX.DeQue<bfloat16_t>();
            wqF32 = bufWQF32.Get<float>();
            Cast(wqF32, wIn, RoundMode::CAST_NONE, this->head_dim);
            inQueueX.FreeTensor(wIn);
        }
        if (this->hk > 0) {
            LocalTensor<bfloat16_t> wIn = inQueueX.AllocTensor<bfloat16_t>();
            DataCopy(wIn, wkGm, this->head_dim);
            inQueueX.EnQue(wIn);
            wIn = inQueueX.DeQue<bfloat16_t>();
            wkF32 = bufWKF32.Get<float>();
            Cast(wkF32, wIn, RoundMode::CAST_NONE, this->head_dim);
            inQueueX.FreeTensor(wIn);
        }

        LocalTensor<float> xF32 = bufXF32.Get<float>();
        LocalTensor<float> cosF32 = bufCosF32.Get<float>();
        LocalTensor<float> sinF32 = bufSinF32.Get<float>();
        LocalTensor<float> t1 = bufT1.Get<float>();
        LocalTensor<float> t2 = bufT2.Get<float>();
        LocalTensor<float> bcast = bufRed.Get<float>();

        uint32_t done = 0;
        while (done < this->my_toks) {
            uint32_t cur = (this->my_toks - done > QKNR_TOK_TILE) ? QKNR_TOK_TILE : (this->my_toks - done);
            uint64_t tok_off = this->start_tok + done;
            uint32_t cs_cnt = cur * this->head_dim;

            // Pipeline cos & sin through double-buffered inQueueX
            LocalTensor<bfloat16_t> cIn = inQueueX.AllocTensor<bfloat16_t>();
            DataCopy(cIn, cosGm[tok_off * this->head_dim], cs_cnt);
            inQueueX.EnQue(cIn);
            LocalTensor<bfloat16_t> sIn = inQueueX.AllocTensor<bfloat16_t>();
            DataCopy(sIn, sinGm[tok_off * this->head_dim], cs_cnt);
            inQueueX.EnQue(sIn);

            cIn = inQueueX.DeQue<bfloat16_t>();
            Cast(cosF32, cIn, RoundMode::CAST_NONE, cs_cnt);
            inQueueX.FreeTensor(cIn);

            // Prefetch Q while casting sin!
            if (this->hq > 0) {
                LocalTensor<bfloat16_t> qIn = inQueueX.AllocTensor<bfloat16_t>();
                DataCopy(qIn, qGm[tok_off * this->hq * this->head_dim], cur * this->hq * this->head_dim);
                inQueueX.EnQue(qIn);
            }

            sIn = inQueueX.DeQue<bfloat16_t>();
            Cast(sinF32, sIn, RoundMode::CAST_NONE, cs_cnt);
            inQueueX.FreeTensor(sIn);

            if (this->hq > 0) {
                uint32_t q_cnt = cur * this->hq * this->head_dim;
                LocalTensor<bfloat16_t> qIn = inQueueX.DeQue<bfloat16_t>();
                Cast(xF32, qIn, RoundMode::CAST_NONE, q_cnt);
                inQueueX.FreeTensor(qIn);

                // Prefetch K while computing Q!
                if (this->hk > 0) {
                    LocalTensor<bfloat16_t> kIn = inQueueX.AllocTensor<bfloat16_t>();
                    DataCopy(kIn, kGm[tok_off * this->hk * this->head_dim], cur * this->hk * this->head_dim);
                    inQueueX.EnQue(kIn);
                }

                LocalTensor<float> rstdOut = outQueueRstd.AllocTensor<float>();
                NormAndRotate(xF32, wqF32, cosF32, sinF32, rstdOut, t1, t2, bcast, cur, this->hq);
                outQueueRstd.EnQue(rstdOut);
                LocalTensor<bfloat16_t> qOut = outQueueY.AllocTensor<bfloat16_t>();
                Cast(qOut, xF32, RoundMode::CAST_RINT, q_cnt);
                outQueueY.EnQue(qOut);

                rstdOut = outQueueRstd.DeQue<float>();
                DataCopy(rstdQGm[tok_off * this->hq], rstdOut, cur * this->hq);
                outQueueRstd.FreeTensor(rstdOut);

                qOut = outQueueY.DeQue<bfloat16_t>();
                DataCopy(outQGm[tok_off * this->hq * this->head_dim], qOut, q_cnt);
                outQueueY.FreeTensor(qOut);
            } else if (this->hk > 0) {
                LocalTensor<bfloat16_t> kIn = inQueueX.AllocTensor<bfloat16_t>();
                DataCopy(kIn, kGm[tok_off * this->hk * this->head_dim], cur * this->hk * this->head_dim);
                inQueueX.EnQue(kIn);
            }

            if (this->hk > 0) {
                uint32_t k_cnt = cur * this->hk * this->head_dim;
                LocalTensor<bfloat16_t> kIn = inQueueX.DeQue<bfloat16_t>();
                Cast(xF32, kIn, RoundMode::CAST_NONE, k_cnt);
                inQueueX.FreeTensor(kIn);

                LocalTensor<float> rstdOut = outQueueRstd.AllocTensor<float>();
                NormAndRotate(xF32, wkF32, cosF32, sinF32, rstdOut, t1, t2, bcast, cur, this->hk);
                outQueueRstd.EnQue(rstdOut);
                LocalTensor<bfloat16_t> kOut = outQueueY.AllocTensor<bfloat16_t>();
                Cast(kOut, xF32, RoundMode::CAST_RINT, k_cnt);
                outQueueY.EnQue(kOut);

                rstdOut = outQueueRstd.DeQue<float>();
                DataCopy(rstdKGm[tok_off * this->hk], rstdOut, cur * this->hk);
                outQueueRstd.FreeTensor(rstdOut);

                kOut = outQueueY.DeQue<bfloat16_t>();
                DataCopy(outKGm[tok_off * this->hk * this->head_dim], kOut, k_cnt);
                outQueueY.FreeTensor(kOut);
            }
            done += cur;
        }
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, QKNR_BUF_NUM> inQueueX;
    TQue<QuePosition::VECOUT, QKNR_BUF_NUM> outQueueY, outQueueRstd;
    TBuf<TPosition::VECCALC> bufXF32, bufWQF32, bufWKF32, bufCosF32, bufSinF32, bufT1, bufT2, bufRed;
    GlobalTensor<bfloat16_t> qGm, kGm, wqGm, wkGm, cosGm, sinGm, outQGm, outKGm;
    GlobalTensor<float> rstdQGm, rstdKGm;
    uint32_t start_tok, my_toks, hq, hk, head_dim, half_dim;
    float eps, inv_d;
};

extern "C" __global__ __aicore__ void fused_qk_rmsnorm_rope_fwd(
    GM_ADDR q, GM_ADDR k, GM_ADDR wq, GM_ADDR wk, GM_ADDR cos_t, GM_ADDR sin_t,
    GM_ADDR out_q, GM_ADDR out_k, GM_ADDR rstd_q, GM_ADDR rstd_k,
    uint32_t num_tokens, uint32_t hq, uint32_t hk, uint32_t head_dim, float eps) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    KernelFusedQKRmsNormRopeFwd op;
    op.Init(q, k, wq, wk, cos_t, sin_t, out_q, out_k, rstd_q, rstd_k, num_tokens, hq, hk, head_dim, eps);
    op.Process();
}
