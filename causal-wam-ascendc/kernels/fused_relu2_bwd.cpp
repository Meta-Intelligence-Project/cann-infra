#include \"kernel_operator.h\"

using namespace AscendC;

constexpr int32_t RELU2_BWD_BUF_NUM = 2;
constexpr uint32_t RELU2_BWD_TILE = 4096;

class KernelFusedRelu2Bwd {
public:
    __aicore__ inline KernelFusedRelu2Bwd() {}
    __aicore__ inline void Init(GM_ADDR dy, GM_ADDR x, GM_ADDR dx, uint64_t total_elems) {
        uint64_t blk_num = GetBlockNum();
        uint64_t blk_idx = GetBlockIdx();
        uint64_t total_blocks16 = total_elems / 16;
        uint64_t base_blocks = total_blocks16 / blk_num;
        uint64_t rem_blocks = total_blocks16 % blk_num;
        uint64_t start_block = blk_idx * base_blocks + (blk_idx < rem_blocks ? blk_idx : rem_blocks);
        uint64_t my_blocks = base_blocks + (blk_idx < rem_blocks ? 1 : 0);

        this->my_elems = my_blocks * 16;
        uint64_t offset = start_block * 16;
        dyGm.SetGlobalBuffer((__gm__ bfloat16_t *)dy + offset, this->my_elems);
        xGm.SetGlobalBuffer((__gm__ bfloat16_t *)x + offset, this->my_elems);
        dxGm.SetGlobalBuffer((__gm__ bfloat16_t *)dx + offset, this->my_elems);

        pipe.InitBuffer(inQueueDY, RELU2_BWD_BUF_NUM, RELU2_BWD_TILE * sizeof(bfloat16_t));
        pipe.InitBuffer(inQueueX, RELU2_BWD_BUF_NUM, RELU2_BWD_TILE * sizeof(bfloat16_t));
        pipe.InitBuffer(outQueueDX, RELU2_BWD_BUF_NUM, RELU2_BWD_TILE * sizeof(bfloat16_t));
        pipe.InitBuffer(bufXF32, RELU2_BWD_TILE * sizeof(float));
        pipe.InitBuffer(bufDYF32, RELU2_BWD_TILE * sizeof(float));
    }

    __aicore__ inline void Process() {
        uint64_t processed = 0;
        LocalTensor<float> xF32 = bufXF32.Get<float>();
        LocalTensor<float> dyF32 = bufDYF32.Get<float>();
        while (processed < this->my_elems) {
            uint32_t cur = (this->my_elems - processed > RELU2_BWD_TILE)
                               ? RELU2_BWD_TILE
                               : static_cast<uint32_t>(this->my_elems - processed);
            {
                LocalTensor<bfloat16_t> dyLocal = inQueueDY.AllocTensor<bfloat16_t>();
                LocalTensor<bfloat16_t> xLocal = inQueueX.AllocTensor<bfloat16_t>();
                DataCopy(dyLocal, dyGm[processed], cur);
                DataCopy(xLocal, xGm[processed], cur);
                inQueueDY.EnQue(dyLocal);
                inQueueX.EnQue(xLocal);
            }
            {
                LocalTensor<bfloat16_t> dyLocal = inQueueDY.DeQue<bfloat16_t>();
                LocalTensor<bfloat16_t> xLocal = inQueueX.DeQue<bfloat16_t>();
                LocalTensor<bfloat16_t> dxLocal = outQueueDX.AllocTensor<bfloat16_t>();
                Cast(xF32, xLocal, RoundMode::CAST_NONE, cur);
                Cast(dyF32, dyLocal, RoundMode::CAST_NONE, cur);
                inQueueX.FreeTensor(xLocal);
                inQueueDY.FreeTensor(dyLocal);
                Maxs(xF32, xF32, 0.0f, cur);
                Muls(xF32, xF32, 2.0f, cur);
                Mul(xF32, xF32, dyF32, cur);
                Cast(dxLocal, xF32, RoundMode::CAST_RINT, cur);
                outQueueDX.EnQue(dxLocal);
            }
            {
                LocalTensor<bfloat16_t> dxLocal = outQueueDX.DeQue<bfloat16_t>();
                DataCopy(dxGm[processed], dxLocal, cur);
                outQueueDX.FreeTensor(dxLocal);
            }
            processed += cur;
        }
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, RELU2_BWD_BUF_NUM> inQueueDY, inQueueX;
    TQue<QuePosition::VECOUT, RELU2_BWD_BUF_NUM> outQueueDX;
    TBuf<TPosition::VECCALC> bufXF32, bufDYF32;
    GlobalTensor<bfloat16_t> dyGm, xGm, dxGm;
    uint64_t my_elems;
};

extern \"C\" __global__ __aicore__ void fused_relu2_bwd(GM_ADDR dy, GM_ADDR x, GM_ADDR dx, uint64_t total_elems) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    KernelFusedRelu2Bwd op;
    op.Init(dy, x, dx, total_elems);
    op.Process();
}
