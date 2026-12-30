#include "kernel_operator.h"

using namespace AscendC;

constexpr int32_t CH_BUF_NUM = 2;
constexpr uint32_t CH_S_TILE = 2048; // 4 KB per BF16 channel burst -> full HBM burst efficiency!

class KernelFusedChannelRmsNormSilu {
public:
    __aicore__ inline KernelFusedChannelRmsNormSilu() {}
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR gamma_scaled, GM_ADDR y,
                                uint32_t B, uint32_t C, uint32_t S, uint32_t apply_silu) {
        this->B = B;
        this->C = C;
        this->S = S;
        this->apply_silu = apply_silu;
        this->s_tile = (S < CH_S_TILE) ? S : CH_S_TILE;

        uint32_t num_s_tiles = (S + this->s_tile - 1) / this->s_tile;
        this->num_s_tiles = num_s_tiles;
        uint32_t total_tiles = B * num_s_tiles;

        uint32_t blk_num = GetBlockNum();
        uint32_t blk_idx = GetBlockIdx();
        uint32_t base = total_tiles / blk_num;
        uint32_t rem = total_tiles % blk_num;
        this->start_tile = blk_idx * base + (blk_idx < rem ? blk_idx : rem);
        this->my_tiles = base + (blk_idx < rem ? 1 : 0);

        uint64_t total_elems = static_cast<uint64_t>(B) * C * S;
        xGm.SetGlobalBuffer((__gm__ bfloat16_t *)x, total_elems);
        yGm.SetGlobalBuffer((__gm__ bfloat16_t *)y, total_elems);
        gammaGm.SetGlobalBuffer((__gm__ float *)gamma_scaled, C);

        pipe.InitBuffer(inQueueX, CH_BUF_NUM, this->s_tile * sizeof(bfloat16_t));
        pipe.InitBuffer(outQueueY, CH_BUF_NUM, this->s_tile * sizeof(bfloat16_t));
        uint32_t gamma_aligned = ((C + 7) / 8) * 8;
        pipe.InitBuffer(inQueueGamma, 1, gamma_aligned * sizeof(float));

        pipe.InitBuffer(bufSumSq, this->s_tile * sizeof(float));
        pipe.InitBuffer(bufInvNorm, this->s_tile * sizeof(float));
        pipe.InitBuffer(bufOnes, this->s_tile * sizeof(float));
        pipe.InitBuffer(bufTmp, this->s_tile * sizeof(float));
        pipe.InitBuffer(bufNeg, this->s_tile * sizeof(float));
    }

    __aicore__ inline void Process() {
        if (this->my_tiles == 0) return;

        uint32_t gamma_aligned = ((this->C + 7) / 8) * 8;
        LocalTensor<float> gammaIn = inQueueGamma.AllocTensor<float>();
        DataCopy(gammaIn, gammaGm, gamma_aligned);
        inQueueGamma.EnQue(gammaIn);
        LocalTensor<float> gammaLocal = inQueueGamma.DeQue<float>();

        LocalTensor<float> sumSq = bufSumSq.Get<float>();
        LocalTensor<float> invNorm = bufInvNorm.Get<float>();
        LocalTensor<float> ones = bufOnes.Get<float>();
        LocalTensor<float> tmp = bufTmp.Get<float>();
        LocalTensor<float> neg = bufNeg.Get<float>();
        Duplicate(ones, 1.0f, this->s_tile);

        for (uint32_t ti = 0; ti < this->my_tiles; ++ti) {
            uint32_t tile_id = this->start_tile + ti;
            uint32_t b = tile_id / this->num_s_tiles;
            uint32_t st = tile_id % this->num_s_tiles;
            uint32_t s_off = st * this->s_tile;
            uint32_t cur_s = (this->S - s_off > this->s_tile) ? this->s_tile : (this->S - s_off);
            uint64_t b_base = static_cast<uint64_t>(b) * this->C * this->S + s_off;

            // Pass 1: streaming double-buffered L2 accumulation across C with 4KB bursts
            Duplicate(sumSq, 0.0f, cur_s);
            for (uint32_t c = 0; c < this->C; ++c) {
                LocalTensor<bfloat16_t> xIn = inQueueX.AllocTensor<bfloat16_t>();
                DataCopy(xIn, xGm[b_base + static_cast<uint64_t>(c) * this->S], cur_s);
                inQueueX.EnQue(xIn);

                xIn = inQueueX.DeQue<bfloat16_t>();
                Cast(tmp, xIn, RoundMode::CAST_NONE, cur_s);
                inQueueX.FreeTensor(xIn);
                Mul(tmp, tmp, tmp, cur_s);
                Add(sumSq, sumSq, tmp, cur_s);
            }
            Sqrt(invNorm, sumSq, cur_s);
            Maxs(invNorm, invNorm, 1e-12f, cur_s);
            Div(invNorm, ones, invNorm, cur_s);

            // Pass 2: streaming double-buffered norm * gamma_scaled (+ SiLU) -> store
            for (uint32_t c = 0; c < this->C; ++c) {
                uint64_t gm_off = b_base + static_cast<uint64_t>(c) * this->S;
                LocalTensor<bfloat16_t> xIn = inQueueX.AllocTensor<bfloat16_t>();
                DataCopy(xIn, xGm[gm_off], cur_s);
                inQueueX.EnQue(xIn);

                xIn = inQueueX.DeQue<bfloat16_t>();
                LocalTensor<bfloat16_t> yOut = outQueueY.AllocTensor<bfloat16_t>();
                float g = gammaLocal.GetValue(c);
                Cast(tmp, xIn, RoundMode::CAST_NONE, cur_s);
                inQueueX.FreeTensor(xIn);
                Mul(tmp, tmp, invNorm, cur_s);
                Muls(tmp, tmp, g, cur_s);
                if (this->apply_silu) {
                    Muls(neg, tmp, -1.0f, cur_s);
                    Exp(neg, neg, cur_s);
                    Adds(neg, neg, 1.0f, cur_s);
                    Div(tmp, tmp, neg, cur_s);
                }
                Cast(yOut, tmp, RoundMode::CAST_RINT, cur_s);
                outQueueY.EnQue(yOut);

                yOut = outQueueY.DeQue<bfloat16_t>();
                DataCopy(yGm[gm_off], yOut, cur_s);
                outQueueY.FreeTensor(yOut);
            }
        }
        inQueueGamma.FreeTensor(gammaLocal);
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, CH_BUF_NUM> inQueueX;
    TQue<QuePosition::VECIN, 1> inQueueGamma;
    TQue<QuePosition::VECOUT, CH_BUF_NUM> outQueueY;
    TBuf<TPosition::VECCALC> bufSumSq, bufInvNorm, bufOnes, bufTmp, bufNeg;
    GlobalTensor<bfloat16_t> xGm, yGm;
    GlobalTensor<float> gammaGm;
    uint32_t B, C, S, apply_silu, s_tile, num_s_tiles, start_tile, my_tiles;
};

extern "C" __global__ __aicore__ void fused_channel_rmsnorm_silu(
    GM_ADDR x, GM_ADDR gamma_scaled, GM_ADDR y,
    uint32_t B, uint32_t C, uint32_t S, uint32_t apply_silu) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    KernelFusedChannelRmsNormSilu op;
    op.Init(x, gamma_scaled, y, B, C, S, apply_silu);
    op.Process();
}
