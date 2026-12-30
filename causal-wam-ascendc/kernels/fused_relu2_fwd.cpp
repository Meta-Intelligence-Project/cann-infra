#include \"kernel_operator.h\"

using namespace AscendC;

constexpr int32_t RELU2_FWD_BUF_NUM = 2;
constexpr uint32_t RELU2_FWD_TILE = 8192;

class KernelFusedRelu2Fwd {
public:
    __aicore__ inline KernelFusedRelu2Fwd() {}
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, uint64_t total_elems) {
        uint64_t blk_num = GetBlockNum();
        uint64_t blk_idx = GetBlockIdx();
        uint64_t total_blocks16 = total_elems / 16;
        uint64_t base_blocks = total_blocks16 / blk_num;
        uint64_t rem_blocks = total_blocks16 % blk_num;
        uint64_t start_block = blk_idx * base_blocks + (blk_idx < rem_blocks ? blk_idx : rem_blocks);
        uint64_t my_blocks = base_blocks + (blk_idx < rem_blocks ? 1 : 0);

        this->my_elems = my_blocks * 16;
        uint64_t offset = start_block * 16;
        xGm.SetGlobalBuffer((__gm__ bfloat16_t *)x + offset, this->my_elems);
        yGm.SetGlobalBuffer((__gm__ bfloat16_t *)y + offset, this->my_elems);

        pipe.InitBuffer(inQueueX, RELU2_FWD_BUF_NUM, RELU2_FWD_TILE * sizeof(bfloat16_t));
        pipe.InitBuffer(outQueueY, RELU2_FWD_BUF_NUM, RELU2_FWD_TILE * sizeof(bfloat16_t));
        pipe.InitBuffer(bufF32, RELU2_FWD_TILE * sizeof(float));
    }

    __aicore__ inline void Process() {
        uint64_t processed = 0;
        LocalTensor<float> workF32 = bufF32.Get<float>();
        while (processed < this->my_elems) {
            uint32_t cur = (this->my_elems - processed > RELU2_FWD_TILE)
                               ? RELU2_FWD_TILE
                               : static_cast<uint32_t>(this->my_elems - processed);
            {
                LocalTensor<bfloat16_t> xLocal = inQueueX.AllocTensor<bfloat16_t>();
                DataCopy(xLocal, xGm[processed], cur);
                inQueueX.EnQue(xLocal);
            }
            {
                LocalTensor<bfloat16_t> xLocal = inQueueX.DeQue<bfloat16_t>();
                LocalTensor<bfloat16_t> yLocal = outQueueY.AllocTensor<bfloat16_t>();
                Cast(workF32, xLocal, RoundMode::CAST_NONE, cur);
                inQueueX.FreeTensor(xLocal);
                Maxs(workF32, workF32, 0.0f, cur);
                Mul(workF32, workF32, workF32, cur);
                Cast(yLocal, workF32, RoundMode::CAST_RINT, cur);
                outQueueY.EnQue(yLocal);
            }
            {
                LocalTensor<bfloat16_t> yLocal = outQueueY.DeQue<bfloat16_t>();
                DataCopy(yGm[processed], yLocal, cur);
                outQueueY.FreeTensor(yLocal);
            }
            processed += cur;
        }
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, RELU2_FWD_BUF_NUM> inQueueX;
    TQue<QuePosition::VECOUT, RELU2_FWD_BUF_NUM> outQueueY;
    TBuf<TPosition::VECCALC> bufF32;
    GlobalTensor<bfloat16_t> xGm, yGm;
    uint64_t my_elems;
};

extern \"C\" __global__ __aicore__ void fused_relu2_fwd(GM_ADDR x, GM_ADDR y, uint64_t total_elems) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    KernelFusedRelu2Fwd op;
    op.Init(x, y, total_elems);
    op.Process();
}
