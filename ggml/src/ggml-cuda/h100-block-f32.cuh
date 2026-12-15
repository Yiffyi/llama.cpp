#pragma once

// The short block takes the FP32 matrix-vector path. A single 24-row
// projection has too few blocks to fill an H100. Give each input its
// own block per row. For the larger router reuse each weight three times.
// Keep the same pair loads, FMA sequence and two-level sum as MMVF.
template <int K, int M, int J>
static __global__ void h100_block_f32(const float2 * __restrict__ x,
                                      const float2 * __restrict__ y,
                                      float * __restrict__ dst) {
    constexpr int stride = K / 2;
    const int     row    = blockIdx.x;
    const int     warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    float         sum[J] = {};
    ggml_cuda_pdl_sync();
#pragma unroll 4
    for (int k = threadIdx.x; k < stride; k += 256) {
        const float2 a = x[row * stride + k];
#pragma unroll
        for (int j = 0; j < J; ++j) {
            const float2 b = y[(blockIdx.y * J + j) * stride + k];
            ggml_cuda_mad(sum[j], a.x, b.x);
            ggml_cuda_mad(sum[j], a.y, b.y);
        }
    }
    ggml_cuda_pdl_lc();
    __shared__ float partial[J][8];
#pragma unroll
    for (int j = 0; j < J; ++j) {
        const float s = warp_reduce_sum<32, true>(sum[j]);
        if (lane == 0) {
            partial[j][warp] = s;
        }
    }
    __syncthreads();
    if (warp < J) {
        const float v = lane < 8 ? partial[warp][lane] : 0.0f;
        const float s = warp_reduce_sum<32, false>(v);
        if (lane == 0) {
            dst[(blockIdx.y * J + warp) * M + row] = s;
        }
    }
}
