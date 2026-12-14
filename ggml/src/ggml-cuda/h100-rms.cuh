#pragma once

// A 20480-element DSV4.1 hyper-connection row normally takes the
// unvectorized two-pass RMS path. Hold the same 20 scalars per thread in
// registers. Retain the 1024 lane ownership and reduction of rms_norm_f32.
static __global__ void __launch_bounds__(1024) h100_flat_norm(const float * x, float * dst, float eps) {
    ggml_cuda_pdl_lc();
    ggml_cuda_pdl_sync();
    const int        i = blockIdx.x * 20480 + threadIdx.x;
    __shared__ float partial[32];
    float            values[20];
    float            sum = 0.0f;
#pragma unroll
    for (int j = 0; j < 20; ++j) {
        values[j] = x[i + 1024 * j];
    }
#pragma unroll
    for (int j = 0; j < 20; ++j) {
        sum += values[j] * values[j];
    }
    sum               = block_reduce<block_reduce_method::SUM, 1024>(sum, partial);
    const float scale = rsqrtf(sum / 20480.0f + eps);
#pragma unroll
    for (int j = 0; j < 20; ++j) {
        dst[i + 1024 * j] = scale * values[j];
    }
}
