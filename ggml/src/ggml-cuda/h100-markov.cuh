#pragma once
#include <atomic>

// A warp performs the four partial dot products of a 128-thread MMVF block,
// retaining both levels of its float reduction. The first xor pass in the last
// reduction adds lanes 16,8,4 (zero padding), then 2 and finally 1.
template <int nwarps>
static __global__ void h100_markov(const nv_bfloat162 * x, const float2 * y, const float * bias, float * dst) {
    const int r = blockIdx.x * nwarps + threadIdx.y, lane = threadIdx.x;
    float     sums[4] = {};
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const int          col  = i * 32 + lane;
        const float2       tmpy = y[col];
        const nv_bfloat162 tmpx = x[r * 128 + col];
        ggml_cuda_mad(sums[i], tmpx.x, tmpy.x);
        ggml_cuda_mad(sums[i], tmpx.y, tmpy.y);
    }
#pragma unroll
    for (int i = 0; i < 4; i++) {
        sums[i] = warp_reduce_sum<32, true>(sums[i]);
    }
    if (lane == 0) {
        const float s = __fadd_rn(__fadd_rn(sums[0], sums[2]), __fadd_rn(sums[1], sums[3]));
        dst[r]        = bias ? s + bias[r] : s;
    }
}

static bool ggml_cuda_h100_markov(ggml_backend_cuda_context &           ctx,
                                  const ggml_tensor *                   x,
                                  const ggml_tensor *                   y,
                                  const ggml_tensor *                   ids,
                                  ggml_tensor *                         out,
                                  const ggml_cuda_mm_fusion_args_host & f) {
    static const int mode = [] {
        const char * v = getenv("H100_DRAFT_HEAD");
        return v ? atoi(v) : 0;
    }();
    constexpr int rows = 129280;
    if (!mode || ids || !f.x_bias || f.gate || f.gate_bias || f.x_scale || f.gate_scale || x->type != GGML_TYPE_BF16 ||
        y->type != GGML_TYPE_F32 || out->type != GGML_TYPE_F32 || f.x_bias->type != GGML_TYPE_F32 || x->ne[0] != 256 ||
        x->ne[1] != rows || !ggml_is_matrix(x) || ggml_nelements(y) != 256 || ggml_nelements(out) != rows ||
        ggml_nelements(f.x_bias) != rows || !ggml_is_contiguous(x) || !ggml_is_contiguous(y) ||
        !ggml_is_contiguous(out) || !ggml_is_contiguous(f.x_bias) || ((uintptr_t) x->data & 3) ||
        ((uintptr_t) y->data & 7) || ggml_cuda_info().devices[ctx.device].cc != GGML_CUDA_CC_HOPPER) {
        return false;
    }
    cudaStream_t            stream  = ctx.stream();
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    if (mode == 2) {
        CUDA_CHECK(cudaStreamIsCapturing(stream, &capture));
    }
    static std::atomic<int>     checked{ 0 };
    const bool                  check = mode == 2 && capture == cudaStreamCaptureStatusNone && checked++ < 100;
    ggml_cuda_pool_alloc<float> tmp(ctx.pool());
    float *                     dst = (float *) out->data;
    if (check) {
        tmp.alloc(rows);
        dst = tmp.get();
    }
    constexpr int nwarps = 4;
    h100_markov<nwarps><<<rows / nwarps, dim3(32, nwarps), 0, stream>>>(
        (const nv_bfloat162 *) x->data, (const float2 *) y->data, (const float *) f.x_bias->data, dst);
    if (check) {
        ggml_cuda_mul_mat_vec_f(ctx, x, y, ids, out, &f);
        std::vector<float> a(rows), b(rows);
        CUDA_CHECK(cudaMemcpyAsync(a.data(), out->data, rows * 4, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(b.data(), dst, rows * 4, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        GGML_ASSERT(memcmp(a.data(), b.data(), rows * 4) == 0);
        GGML_LOG_INFO("H100MARKOV identical: %d rows\n", rows);
    }
    return true;
}
