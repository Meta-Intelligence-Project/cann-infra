#include \"kernel_operator.h\"

using namespace AscendC;

constexpr int32_t CSR_BUF_NUM = 2;

class KernelFusedCSRReduceKV {
public:
    __aicore__ inline KernelFusedCSRReduceKV() {}
    __aicore__ inline void Init(GM_ADDR grad_k, GM_ADDR grad_v,
                                GM_ADDR offsets, GM_ADDR gather_ids, GM_ADDR core_ranges,
                                GM_ADDR out_dku, GM_ADDR out_dkg, GM_ADDR out_dvu, GM_ADDR out_dvg,
                                uint32_t n_u, uint32_t n_g, uint32_t n_kv, uint32_t row_elems) {
        uint32_t blk_idx = GetBlockIdx();
        uint32_t blk_num = GetBlockNum();
        this->n_u = n_u;
        this->n_g = n_g;
        this->row_elems = row_elems;

        coreRangesGm.SetGlobalBuffer((__gm__ int32_t *)core_ranges, blk_num + 1);
        this->start_row = static_cast<uint32_t>(coreRangesGm.GetValue(blk_idx));
        this->end_row = static_cast<uint32_t>(coreRangesGm.GetValue(blk_idx + 1));

        gradKGm.SetGlobalBuffer((__gm__ bfloat16_t *)grad_k, static_cast<uint64_t>(n_kv) * row_elems);
        gradVGm.SetGlobalBuffer((__gm__ bfloat16_t *)grad_v, static_cast<uint64_t>(n_kv) * row_elems);
        offsetsGm.SetGlobalBuffer((__gm__ int32_t *)offsets, n_u + n_g + 1);
        gatherIdsGm.SetGlobalBuffer((__gm__ int32_t *)gather_ids, n_kv);
        outDKuGm.SetGlobalBuffer((__gm__ bfloat16_t *)out_dku, static_cast<uint64_t>(n_u) * row_elems);
        outDKgGm.SetGlobalBuffer((__gm__ bfloat16_t *)out_dkg, static_cast<uint64_t>(n_g) * row_elems);
        outDVuGm.SetGlobalBuffer((__gm__ bfloat16_t *)out_dvu, static_cast<uint64_t>(n_u) * row_elems);
        outDVgGm.SetGlobalBuffer((__gm__ bfloat16_t *)out_dvg, static_cast<uint64_t>(n_g) * row_elems);

        pipe.InitBuffer(inQueueK, CSR_BUF_NUM, row_elems * sizeof(bfloat16_t));
        pipe.InitBuffer(inQueueV, CSR_BUF_NUM, row_elems * sizeof(bfloat16_t));
        pipe.InitBuffer(outQueueK, CSR_BUF_NUM, row_elems * sizeof(bfloat16_t));
        pipe.InitBuffer(outQueueV, CSR_BUF_NUM, row_elems * sizeof(bfloat16_t));
        pipe.InitBuffer(bufAccK, row_elems * sizeof(float));
        pipe.InitBuffer(bufAccV, row_elems * sizeof(float));
        pipe.InitBuffer(bufTmpK, row_elems * sizeof(float));
        pipe.InitBuffer(bufTmpV, row_elems * sizeof(float));
    }

    __aicore__ inline void Process() {
        LocalTensor<float> accK = bufAccK.Get<float>();
        LocalTensor<float> accV = bufAccV.Get<float>();
        LocalTensor<float> tmpK = bufTmpK.Get<float>();
        LocalTensor<float> tmpV = bufTmpV.Get<float>();

        for (uint32_t row = this->start_row; row < this->end_row; ++row) {
            int32_t p_start = offsetsGm.GetValue(row);
            int32_t p_end = offsetsGm.GetValue(row + 1);

            if (p_start == p_end) {
                Duplicate(accK, 0.0f, this->row_elems);
                Duplicate(accV, 0.0f, this->row_elems);
            } else {
                // First edge directly initializes accK/accV without Duplicate + Add
                {
                    int32_t src_idx = gatherIdsGm.GetValue(p_start);
                    uint64_t src_off = static_cast<uint64_t>(src_idx) * this->row_elems;
                    LocalTensor<bfloat16_t> kIn = inQueueK.AllocTensor<bfloat16_t>();
                    LocalTensor<bfloat16_t> vIn = inQueueV.AllocTensor<bfloat16_t>();
                    DataCopy(kIn, gradKGm[src_off], this->row_elems);
                    DataCopy(vIn, gradVGm[src_off], this->row_elems);
                    inQueueK.EnQue(kIn);
                    inQueueV.EnQue(vIn);
                    kIn = inQueueK.DeQue<bfloat16_t>();
                    vIn = inQueueV.DeQue<bfloat16_t>();
                    Cast(accK, kIn, RoundMode::CAST_NONE, this->row_elems);
                    Cast(accV, vIn, RoundMode::CAST_NONE, this->row_elems);
                    inQueueK.FreeTensor(kIn);
                    inQueueV.FreeTensor(vIn);
                }
                for (int32_t p = p_start + 1; p < p_end; ++p) {
                    int32_t src_idx = gatherIdsGm.GetValue(p);
                    uint64_t src_off = static_cast<uint64_t>(src_idx) * this->row_elems;
                    LocalTensor<bfloat16_t> kIn = inQueueK.AllocTensor<bfloat16_t>();
                    LocalTensor<bfloat16_t> vIn = inQueueV.AllocTensor<bfloat16_t>();
                    DataCopy(kIn, gradKGm[src_off], this->row_elems);
                    DataCopy(vIn, gradVGm[src_off], this->row_elems);
                    inQueueK.EnQue(kIn);
                    inQueueV.EnQue(vIn);
                    kIn = inQueueK.DeQue<bfloat16_t>();
                    vIn = inQueueV.DeQue<bfloat16_t>();
                    Cast(tmpK, kIn, RoundMode::CAST_NONE, this->row_elems);
                    Cast(tmpV, vIn, RoundMode::CAST_NONE, this->row_elems);
                    inQueueK.FreeTensor(kIn);
                    inQueueV.FreeTensor(vIn);
                    Add(accK, accK, tmpK, this->row_elems);
                    Add(accV, accV, tmpV, this->row_elems);
                }
            }

            LocalTensor<bfloat16_t> kOut = outQueueK.AllocTensor<bfloat16_t>();
            LocalTensor<bfloat16_t> vOut = outQueueV.AllocTensor<bfloat16_t>();
            Cast(kOut, accK, RoundMode::CAST_RINT, this->row_elems);
            Cast(vOut, accV, RoundMode::CAST_RINT, this->row_elems);
            outQueueK.EnQue(kOut);
            outQueueV.EnQue(vOut);

            kOut = outQueueK.DeQue<bfloat16_t>();
            vOut = outQueueV.DeQue<bfloat16_t>();
            if (row < this->n_u) {
                uint64_t dst_off = static_cast<uint64_t>(row) * this->row_elems;
                DataCopy(outDKuGm[dst_off], kOut, this->row_elems);
                DataCopy(outDVuGm[dst_off], vOut, this->row_elems);
            } else {
                uint64_t dst_off = static_cast<uint64_t>(row - this->n_u) * this->row_elems;
                DataCopy(outDKgGm[dst_off], kOut, this->row_elems);
                DataCopy(outDVgGm[dst_off], vOut, this->row_elems);
            }
            outQueueK.FreeTensor(kOut);
            outQueueV.FreeTensor(vOut);
        }
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, CSR_BUF_NUM> inQueueK, inQueueV;
    TQue<QuePosition::VECOUT, CSR_BUF_NUM> outQueueK, outQueueV;
    TBuf<TPosition::VECCALC> bufAccK, bufAccV, bufTmpK, bufTmpV;
    GlobalTensor<bfloat16_t> gradKGm, gradVGm, outDKuGm, outDKgGm, outDVuGm, outDVgGm;
    GlobalTensor<int32_t> offsetsGm, gatherIdsGm, coreRangesGm;
    uint32_t n_u, n_g, row_elems, start_row, end_row;
};

extern \"C\" __global__ __aicore__ void fused_csr_reduce_kv(
    GM_ADDR grad_k, GM_ADDR grad_v,
    GM_ADDR offsets, GM_ADDR gather_ids, GM_ADDR core_ranges,
    GM_ADDR out_dku, GM_ADDR out_dkg, GM_ADDR out_dvu, GM_ADDR out_dvg,
    uint32_t n_u, uint32_t n_g, uint32_t n_kv, uint32_t row_elems) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    KernelFusedCSRReduceKV op;
    op.Init(grad_k, grad_v, offsets, gather_ids, core_ranges, out_dku, out_dkg, out_dvu, out_dvg, n_u, n_g, n_kv, row_elems);
    op.Process();
}
