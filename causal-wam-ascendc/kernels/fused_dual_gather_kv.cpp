#include \"kernel_operator.h\"

using namespace AscendC;

constexpr int32_t GATHER_BUF_NUM = 2;
constexpr uint32_t GATHER_ROWS_TILE = 8;
constexpr uint32_t GATHER_IDX_TILE = 128;

class KernelFusedDualGatherKV {
public:
    __aicore__ inline KernelFusedDualGatherKV() {}
    __aicore__ inline void Init(GM_ADDR ku, GM_ADDR kg, GM_ADDR vu, GM_ADDR vg,
                                GM_ADDR src_map, GM_ADDR out_k, GM_ADDR out_v,
                                uint32_t n_u, uint32_t n_g, uint32_t n_kv, uint32_t row_elems) {
        uint32_t blk_num = GetBlockNum();
        uint32_t blk_idx = GetBlockIdx();
        uint32_t base = n_kv / blk_num;
        uint32_t rem = n_kv % blk_num;
        this->start_row = blk_idx * base + (blk_idx < rem ? blk_idx : rem);
        this->my_rows = base + (blk_idx < rem ? 1 : 0);
        this->row_elems = row_elems;

        kuGm.SetGlobalBuffer((__gm__ bfloat16_t *)ku, static_cast<uint64_t>(n_u) * row_elems);
        kgGm.SetGlobalBuffer((__gm__ bfloat16_t *)kg, static_cast<uint64_t>(n_g) * row_elems);
        vuGm.SetGlobalBuffer((__gm__ bfloat16_t *)vu, static_cast<uint64_t>(n_u) * row_elems);
        vgGm.SetGlobalBuffer((__gm__ bfloat16_t *)vg, static_cast<uint64_t>(n_g) * row_elems);
        srcMapGm.SetGlobalBuffer((__gm__ int32_t *)src_map, n_kv);
        outKGm.SetGlobalBuffer((__gm__ bfloat16_t *)out_k, static_cast<uint64_t>(n_kv) * row_elems);
        outVGm.SetGlobalBuffer((__gm__ bfloat16_t *)out_v, static_cast<uint64_t>(n_kv) * row_elems);

        // row_elems <= 2048 -> GATHER_ROWS_TILE * row_elems * 2B <= 32KB per queue slot
        pipe.InitBuffer(queueK, GATHER_BUF_NUM, GATHER_ROWS_TILE * row_elems * sizeof(bfloat16_t));
        pipe.InitBuffer(queueV, GATHER_BUF_NUM, GATHER_ROWS_TILE * row_elems * sizeof(bfloat16_t));
    }

    __aicore__ inline void Process() {
        uint32_t done = 0;
        while (done < this->my_rows) {
            uint32_t cur = (this->my_rows - done > GATHER_ROWS_TILE) ? GATHER_ROWS_TILE : (this->my_rows - done);
            uint32_t row_base = this->start_row + done;

            LocalTensor<bfloat16_t> kLocal = queueK.AllocTensor<bfloat16_t>();
            LocalTensor<bfloat16_t> vLocal = queueV.AllocTensor<bfloat16_t>();

            for (uint32_t r = 0; r < cur; ++r) {
                int32_t code = srcMapGm.GetValue(row_base + r);
                uint64_t dst_off = static_cast<uint64_t>(r) * this->row_elems;
                if (code < 0) {
                    uint64_t src_off = static_cast<uint64_t>(-code - 1) * this->row_elems;
                    DataCopy(kLocal[dst_off], kuGm[src_off], this->row_elems);
                    DataCopy(vLocal[dst_off], vuGm[src_off], this->row_elems);
                } else {
                    uint64_t src_off = static_cast<uint64_t>(code) * this->row_elems;
                    DataCopy(kLocal[dst_off], kgGm[src_off], this->row_elems);
                    DataCopy(vLocal[dst_off], vgGm[src_off], this->row_elems);
                }
            }
            queueK.EnQue(kLocal);
            queueV.EnQue(vLocal);

            LocalTensor<bfloat16_t> kOut = queueK.DeQue<bfloat16_t>();
            LocalTensor<bfloat16_t> vOut = queueV.DeQue<bfloat16_t>();
            uint64_t gm_out_off = static_cast<uint64_t>(row_base) * this->row_elems;
            DataCopy(outKGm[gm_out_off], kOut, cur * this->row_elems);
            DataCopy(outVGm[gm_out_off], vOut, cur * this->row_elems);
            queueK.FreeTensor(kOut);
            queueV.FreeTensor(vOut);

            done += cur;
        }
    }

private:
    TPipe pipe;
    TQueBind<QuePosition::VECIN, QuePosition::VECOUT, GATHER_BUF_NUM> queueK, queueV;
    GlobalTensor<bfloat16_t> kuGm, kgGm, vuGm, vgGm, outKGm, outVGm;
    GlobalTensor<int32_t> srcMapGm;
    uint32_t start_row, my_rows, row_elems;
};

extern \"C\" __global__ __aicore__ void fused_dual_gather_kv(
    GM_ADDR ku, GM_ADDR kg, GM_ADDR vu, GM_ADDR vg,
    GM_ADDR src_map, GM_ADDR out_k, GM_ADDR out_v,
    uint32_t n_u, uint32_t n_g, uint32_t n_kv, uint32_t row_elems) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    KernelFusedDualGatherKV op;
    op.Init(ku, kg, vu, vg, src_map, out_k, out_v, n_u, n_g, n_kv, row_elems);
    op.Process();
}
