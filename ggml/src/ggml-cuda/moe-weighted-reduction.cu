#include "moe-weighted-reduction.cuh"
#include "convert.cuh"

// T: type of the experts and of dst (float or nv_bfloat16), the sum is F32
template <typename T>
static __global__ void moe_weighted_reduction(const T *     __restrict__ experts,
                                              const float * __restrict__ expert_scale,
                                              const float * __restrict__ weights,
                                              T *           __restrict__ dst,
                                              const int64_t n_embd,
                                              const int     n_expert_used) {
    const int64_t token = blockIdx.x;
    const int64_t col   = (int64_t) blockIdx.y * blockDim.x + threadIdx.x;
    if (col >= n_embd) {
        return;
    }

    const uint64_t first_row   = (uint64_t) token * n_expert_used;
    const float    first_scale = expert_scale != nullptr ? expert_scale[first_row] : 1.0f;
    float          sum         = (ggml_cuda_cast<float>(experts[first_row * n_embd + col]) * first_scale) * weights[first_row];

    for (int expert = 1; expert < n_expert_used; ++expert) {
        const uint64_t row   = first_row + expert;
        const float   scale = expert_scale != nullptr ? expert_scale[row] : 1.0f;
        sum += (ggml_cuda_cast<float>(experts[row * n_embd + col]) * scale) * weights[row];
    }
    dst[token * n_embd + col] = ggml_cuda_cast<T>(sum);
}

template <typename T>
static void launch_moe_weighted_reduction(const T *     experts,
                                          const float * expert_scale,
                                          const float * weights,
                                          T *           dst,
                                          int64_t       n_embd,
                                          int64_t       n_tokens,
                                          int           n_expert_used,
                                          cudaStream_t  stream) {
    constexpr int threads = 256;
    const dim3 blocks(n_tokens, (n_embd + threads - 1) / threads, 1);
    moe_weighted_reduction<T>
        <<<blocks, threads, 0, stream>>>(experts, expert_scale, weights, dst, n_embd, n_expert_used);
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
// Match the six separate FP32 router products followed by five adds.
// Keep product rounding explicit even with -use_fast_math. Whether the
// output aliases an input can otherwise change rounding between graphs.
static __global__ void h100_weighted_six(const float * __restrict__ experts, const float * __restrict__ weights,
                                          float * __restrict__ dst) {
    const int t = blockIdx.x;
    const int c = blockIdx.y * 256 + threadIdx.x;
    float prod[6];
#pragma unroll
    for (int j = 0; j < 6; ++j) {
        const int row = t * 6 + j;
        prod[j] = __fmul_rn(experts[row * 5120 + c], weights[row]);
    }
    float v = prod[0];
#pragma unroll
    for (int j = 1; j < 6; ++j) {
        v = __fadd_rn(v, prod[j]);
    }
    dst[t * 5120 + c] = v;
}
#endif

void ggml_cuda_op_moe_weighted_reduction(ggml_backend_cuda_context & ctx,
                                         const ggml_tensor *         experts,
                                         const ggml_tensor *         expert_scale,
                                         const ggml_tensor *         weights,
                                         ggml_tensor *               dst) {
    GGML_ASSERT(experts->type == GGML_TYPE_F32 || experts->type == GGML_TYPE_BF16);
    GGML_ASSERT(weights->type == GGML_TYPE_F32);
    GGML_ASSERT(expert_scale == nullptr || expert_scale->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == experts->type);
    GGML_ASSERT(ggml_is_contiguous(experts));
    GGML_ASSERT(ggml_is_contiguous(weights));
    GGML_ASSERT(expert_scale == nullptr || ggml_is_contiguous(expert_scale));
    GGML_ASSERT(ggml_is_contiguous(dst));

    const int64_t n_embd        = experts->ne[0];
    const int64_t n_expert_used = experts->ne[1];
    const int64_t n_tokens      = experts->ne[2] * experts->ne[3];
    cudaStream_t  stream        = ctx.stream();

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    static const bool separate = [] {
        const char * v = getenv("H100_WEIGHTED");
        return v && atoi(v) == 1;
    }();
    if (separate && n_expert_used == 6 && n_embd == 5120 && n_tokens > 32 && n_tokens <= 65535 &&
            experts->type == GGML_TYPE_F32 && !expert_scale &&
            ggml_cuda_info().devices[ctx.device].cc == GGML_CUDA_CC_HOPPER) {
        h100_weighted_six<<<dim3(n_tokens, 20), 256, 0, stream>>>(
            (const float *) experts->data, (const float *) weights->data, (float *) dst->data);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
#endif

    const float * expert_scale_d = expert_scale ? (const float *) expert_scale->data : nullptr;
    if (experts->type == GGML_TYPE_BF16) {
        launch_moe_weighted_reduction((const nv_bfloat16 *) experts->data, expert_scale_d, (const float *) weights->data,
                                      (nv_bfloat16 *) dst->data, n_embd, n_tokens, (int) n_expert_used, stream);
    } else {
        launch_moe_weighted_reduction((const float *) experts->data, expert_scale_d, (const float *) weights->data,
                                      (float *) dst->data, n_embd, n_tokens, (int) n_expert_used, stream);
    }
    CUDA_CHECK(cudaGetLastError());
}
