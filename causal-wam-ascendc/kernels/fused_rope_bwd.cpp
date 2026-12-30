#include "kernel_operator.h"

using namespace AscendC;

constexpr int32_t ROPEB_BUF_NUM = 2;
constexpr uint32_t ROPEB_TOK_TILE = 4;

class KernelFusedRopeBwd {
public:
    __aicore__ inline KernelFusedRopeBwd() {}
    __aicore__ inline void Init(GM_ADDR dq_out, GM_ADDR dk_out, GM_ADDR cos_t, GM_ADDR sin_t,
                                GM_ADDR dq_in, GM_ADDR dk_in,
                                uint32_t num_tokens, uint32_t hq, uint32_t hk, uint32_t head_dim) {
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
        uint32_t max_h = (hq > hk) ? hq : hk;

        if (hq > 0) {
            dqOutGm.SetGlobalBuffer((__gm__ bfloat16_t *)dq_out, static_cast<uint64_t>(num_tokens) * hq * head_dim);
            dqInGm.SetGlobalBuffer((__gm__ bfloat16_t *)dq_in, static_cast<uint64_t>(num_tokens) * hq * head_dim);
            pipe.InitBuffer(inQueueQ, ROPEB_BUF_NUM, ROPEB_TOK_TILE * hq * head_dim * sizeof(bfloat16_t));
            pipe.InitBuffer(outQueueQ, ROPEB_BUF_NUM, ROPEB_TOK_TILE * hq * head_dim * sizeof(bfloat16_t));
            pipe.InitBuffer(bufQF32, ROPEB_TOK_TILE * hq * head_dim * sizeof(float));
        }
        if (hk > 0) {
            dkOutGm.SetGlobalBuffer((__gm__ bfloat16_t *)dk_out, static_cast<uint64_t>(num_tokens) * hk * head_dim);
            dkInGm.SetGlobalBuffer((__gm__ bfloat16_t *)dk_in, static_cast<uint64_t>(num_tokens) * hk * head_dim);
            pipe.InitBuffer(inQueueK, ROPEB_BUF_NUM, ROPEB_TOK_TILE * hk * head_dim * sizeof(bfloat16_t));
            pipe.InitBuffer(outQueueK, ROPEB_BUF_NUM, ROPEB_TOK_TILE * hk * head_dim * sizeof(bfloat16_t));
            pipe.InitBuffer(bufKF32, ROPEB_TOK_TILE * hk * head_dim * sizeof(float));
        }
        cosGm.SetGlobalBuffer((__gm__ bfloat16_t *)cos_t, static_cast<uint64_t>(num_tokens) * head_dim);
        sinGm.SetGlobalBuffer((__gm__ bfloat16_t *)sin_t, static_cast<uint64_t>(num_tokens) * head_dim);
        pipe.InitBuffer(inQueueCos, ROPEB_BUF_NUM, ROPEB_TOK_TILE * head_dim * sizeof(bfloat16_t));
        pipe.InitBuffer(inQueueSin, ROPEB_BUF_NUM, ROPEB_TOK_TILE * head_dim * sizeof(bfloat16_t));
        pipe.InitBuffer(bufCosF32, ROPEB_TOK_TILE * head_dim * sizeof(float));
        pipe.InitBuffer(bufSinF32, ROPEB_TOK_TILE * head_dim * sizeof(float));
        pipe.InitBuffer(bufT1, max_h * head_dim * sizeof(float));
        pipe.InitBuffer(bufT2, max_h * head_dim * sizeof(float));
    }

    __aicore__ inline void InvRotateBuffer(LocalTensor<float> &dyF32, LocalTensor<float> &cosF32, LocalTensor<float> &sinF32,
                                           LocalTensor<float> &t1, LocalTensor<float> &t2,
                                           uint32_t cur_toks, uint32_t num_heads) {
        uint32_t D = this->head_dim;
        uint32_t H = this->half_dim;
        uint8_t head_stride = static_cast<uint8_t>(D / 8);
        BinaryRepeatParams bcast_params(1, 1, 1, head_stride, head_stride, 0);
        BinaryRepeatParams same_params(1, 1, 1, head_stride, head_stride, head_stride);
        uint8_t rep = static_cast<uint8_t>(num_heads);
        for (uint32_t t = 0; t < cur_toks; ++t) {
            uint32_t cs_off = t * D;
            uint32_t x_off = t * num_heads * D;
            // dx1 = dy1 * c1 + dy2 * s2
            // dx2 = dy2 * c2 - dy1 * s1
            Mul(t1[0], dyF32[x_off],     cosF32[cs_off],     H, rep, bcast_params);
            Mul(t2[0], dyF32[x_off + H], sinF32[cs_off + H], H, rep, bcast_params);
            Mul(t1[H], dyF32[x_off + H], cosF32[cs_off + H], H, rep, bcast_params);
            Mul(t2[H], dyF32[x_off],     sinF32[cs_off],     H, rep, bcast_params);
            Add(dyF32[x_off],     t1[0], t2[0], H, rep, same_params);
            Sub(dyF32[x_off + H], t1[H], t2[H], H, rep, same_params);
        }
    }

    __aicore__ inline void Process() {
        LocalTensor<float> cosF32 = bufCosF32.Get<float>();
        LocalTensor<float> sinF32 = bufSinF32.Get<float>();
        LocalTensor<float> t1 = bufT1.Get<float>();
        LocalTensor<float> t2 = bufT2.Get<float>();

        uint32_t done = 0;
        while (done < this->my_toks) {
            uint32_t cur = (this->my_toks - done > ROPEB_TOK_TILE) ? ROPEB_TOK_TILE : (this->my_toks - done);
            uint64_t tok_off = this->start_tok + done;

            {
                LocalTensor<bfloat16_t> cIn = inQueueCos.AllocTensor<bfloat16_t>();
                LocalTensor<bfloat16_t> sIn = inQueueSin.AllocTensor<bfloat16_t>();
                DataCopy(cIn, cosGm[tok_off * this->head_dim], cur * this->head_dim);
                DataCopy(sIn, sinGm[tok_off * this->head_dim], cur * this->head_dim);
                inQueueCos.EnQue(cIn);
                inQueueSin.EnQue(sIn);
            }
            if (this->hq > 0) {
                LocalTensor<bfloat16_t> qIn = inQueueQ.AllocTensor<bfloat16_t>();
                DataCopy(qIn, dqOutGm[tok_off * this->hq * this->head_dim], cur * this->hq * this->head_dim);
                inQueueQ.EnQue(qIn);
            }
            if (this->hk > 0) {
                LocalTensor<bfloat16_t> kIn = inQueueK.AllocTensor<bfloat16_t>();
                DataCopy(kIn, dkOutGm[tok_off * this->hk * this->head_dim], cur * this->hk * this->head_dim);
                inQueueK.EnQue(kIn);
            }

            {
                LocalTensor<bfloat16_t> cIn = inQueueCos.DeQue<bfloat16_t>();
                LocalTensor<bfloat16_t> sIn = inQueueSin.DeQue<bfloat16_t>();
                Cast(cosF32, cIn, RoundMode::CAST_NONE, cur * this->head_dim);
                Cast(sinF32, sIn, RoundMode::CAST_NONE, cur * this->head_dim);
                inQueueCos.FreeTensor(cIn);
                inQueueSin.FreeTensor(sIn);
            }

            if (this->hq > 0) {
                uint32_t q_cnt = cur * this->hq * this->head_dim;
                LocalTensor<bfloat16_t> qIn = inQueueQ.DeQue<bfloat16_t>();
                LocalTensor<float> qF32 = bufQF32.Get<float>();
                Cast(qF32, qIn, RoundMode::CAST_NONE, q_cnt);
                inQueueQ.FreeTensor(qIn);
                InvRotateBuffer(qF32, cosF32, sinF32, t1, t2, cur, this->hq);
                LocalTensor<bfloat16_t> qOut = outQueueQ.AllocTensor<bfloat16_t>();
                Cast(qOut, qF32, RoundMode::CAST_RINT, q_cnt);
                outQueueQ.EnQue(qOut);
                qOut = outQueueQ.DeQue<bfloat16_t>();
                DataCopy(dqInGm[tok_off * this->hq * this->head_dim], qOut, q_cnt);
                outQueueQ.FreeTensor(qOut);
            }
            if (this->hk > 0) {
                uint32_t k_cnt = cur * this->hk * this->head_dim;
                LocalTensor<bfloat16_t> kIn = inQueueK.DeQue<bfloat16_t>();
                LocalTensor<float> kF32 = bufKF32.Get<float>();
                Cast(kF32, kIn, RoundMode::CAST_NONE, k_cnt);
                inQueueK.FreeTensor(kIn);
                InvRotateBuffer(kF32, cosF32, sinF32, t1, t2, cur, this->hk);
                LocalTensor<bfloat16_t> kOut = outQueueK.AllocTensor<bfloat16_t>();
                Cast(kOut, kF32, RoundMode::CAST_RINT, k_cnt);
                outQueueK.EnQue(kOut);
                kOut = outQueueK.DeQue<bfloat16_t>();
                DataCopy(dkInGm[tok_off * this->hk * this->head_dim], kOut, k_cnt);
                outQueueK.FreeTensor(kOut);
            }
            done += cur;
        }
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, ROPEB_BUF_NUM> inQueueQ, inQueueK, inQueueCos, inQueueSin;
    TQue<QuePosition::VECOUT, ROPEB_BUF_NUM> outQueueQ, outQueueK;
    TBuf<TPosition::VECCALC> bufQF32, bufKF32, bufCosF32, bufSinF32, bufT1, bufT2;
    GlobalTensor<bfloat16_t> dqOutGm, dkOutGm, cosGm, sinGm, dqInGm, dkInGm;
    uint32_t start_tok, my_toks, hq, hk, head_dim, half_dim;
};

extern "C" __global__ __aicore__ void fused_rope_bwd(
    GM_ADDR dq_out, GM_ADDR dk_out, GM_ADDR cos_t, GM_ADDR sin_t,
    GM_ADDR dq_in, GM_ADDR dk_in,
    uint32_t num_tokens, uint32_t hq, uint32_t hk, uint32_t head_dim) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    KernelFusedRopeBwd op;
    op.Init(dq_out, dk_out, cos_t, sin_t, dq_in, dk_in, num_tokens, hq, hk, head_dim);
    op.Process();
}
