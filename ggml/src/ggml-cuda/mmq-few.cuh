#pragma once

#include "mm.cuh"

// ids != nullptr: MUL_MAT_ID. dst is the MUL_MAT or MUL_MAT_ID node, it holds the src1 precision requested by the graph.
bool ggml_cuda_should_use_mmq_few(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, const ggml_tensor * dst, int cc);

// fusion: only the scalar weight scale of an NVFP4 or F8_E4M3 src0 (x_scale) and the requested src1 precision of the MUL_MAT, applied in the write-back.
void ggml_cuda_mul_mat_q_few(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion = nullptr);

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
bool ggml_cuda_h100_mx_gate(ggml_backend_cuda_context & ctx, ggml_tensor * up, ggml_tensor * gate, ggml_tensor * glu);
bool ggml_cuda_h100_pair(ggml_backend_cuda_context & ctx, ggml_tensor * a, ggml_tensor * b);
#endif
