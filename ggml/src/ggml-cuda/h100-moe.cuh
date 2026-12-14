#pragma once

// In an MXFP4 block the scale precedes 16 bytes of nibbles. Use three
// aligned words per half-block. The starting word is the one containing
// the byte *before* the data, so that an aligned final 8-byte group never
// reads beyond its row. Rows start and end on 4-byte boundaries.
static __device__ __forceinline__ float2 h100_dot_parts(const block_mxfp4 * block, const block_q8_1 * y, int p) {
    const uintptr_t  off   = (uintptr_t) block + 8 * p;
    const uint32_t * w     = (const uint32_t *) (off & ~uintptr_t(3));
    const int        shift = 8 * ((off & 3) + 1);
    const int2       a     = get_int_from_table_16(__funnelshift_rc(w[0], w[1], shift), kvalues_mxfp4);
    const int2       b     = get_int_from_table_16(__funnelshift_rc(w[1], w[2], shift), kvalues_mxfp4);
    const int *      q     = ((const int *) y->qs) + 2 * p;
    const float      d     = ggml_cuda_e8m0_to_fp32(block->e) * 0.5f * __low2float(y->ds);
    int              v     = ggml_cuda_dp4a(a.x, q[0], 0);
    v                      = ggml_cuda_dp4a(a.y, q[4], v);
    v                      = ggml_cuda_dp4a(b.x, q[1], v);
    v                      = ggml_cuda_dp4a(b.y, q[5], v);
    return make_float2(d, float(v));
}

static __device__ __forceinline__ float h100_dot_mx(const block_mxfp4 * block, const block_q8_1 * y, int p) {
    const float2 parts = h100_dot_parts(block, y, p);
    return parts.x * parts.y;
}

// Keep lane ownership, DP4A products and reduction order of mul_mat_vec_q_moe.
template <int rows, int k_size, bool gate, int experts = 6>
static __global__ void h100_mx_moe(const block_mxfp4 * __restrict__ x,
                                   const block_mxfp4 * __restrict__ g,
                                   const block_q8_1 * __restrict__ y,
                                   const int * __restrict__ ids,
                                   float * __restrict__ dst,
                                   int   m,
                                   int   y_step,
                                   int   id_stride,
                                   float limit) {
    const int     t           = threadIdx.y;
    const int     chan        = blockIdx.y;
    const int     expert      = ids[t * id_stride + chan];
    const int     row         = rows * blockIdx.x;
    const int     p           = threadIdx.x & 1;
    constexpr int step        = k_size / 32;
    const int     base        = (expert * m + row) * step;
    float         accum[rows] = {};
    float         vgate[rows] = {};
    y += (gate ? t : t * experts + chan) * y_step;
    dst += (t * experts + chan) * m + row;
    if (expert < 0) {
        if (threadIdx.x < rows) {
            dst[threadIdx.x] = 0.0f;
        }
        return;
    }
#pragma unroll 2
    for (int k = threadIdx.x / 2; k < step; k += 16) {
#pragma unroll
        for (int j = 0; j < rows; ++j) {
            const int b = base + j * step + k;
            accum[j] += h100_dot_mx(x + b, y + k, p);
            if constexpr (gate) {
                vgate[j] += h100_dot_mx(g + b, y + k, p);
            }
        }
    }
#pragma unroll
    for (int j = 0; j < rows; ++j) {
        float sum = j == 0 ? warp_reduce_sum<32, true>(accum[j]) : warp_reduce_sum<32>(accum[j]);
        if constexpr (gate) {
            const float gv = j == 0 ? warp_reduce_sum<32, true>(vgate[j]) : warp_reduce_sum<32>(vgate[j]);
            sum            = ggml_cuda_op_swiglu_clamp_single(gv, sum, limit);
        }
        if (threadIdx.x == j) {
            dst[j] = sum;
        }
    }
}

// A 640-column expert has twenty blocks per row. Instead of a second
// iteration with just eight active lanes, cover the four residual blocks
// of four rows in one warp. Move both operands before the last FMA so
// the lane sums and final reduction match the 2-row reference kernel.
static __global__ void h100_mx_down640(const block_mxfp4 * __restrict__ x,
                                       const block_q8_1 * __restrict__ y,
                                       const int * __restrict__ ids,
                                       float * __restrict__ dst,
                                       int id_stride,
                                       int y_stride) {
    const int pair   = blockIdx.y;
    const int t      = pair / 6;
    const int chan   = pair % 6;
    const int expert = ids[t * id_stride + chan];
    const int lane   = threadIdx.x;
    const int row    = (blockIdx.x * 4 + threadIdx.y) * 4;
    dst += pair * 5120 + row;
    if (expert < 0) {
        if (lane < 4) {
            dst[lane] = 0.f;
        }
        return;
    }
    x += (expert * 5120 + row) * 20;
    y += pair * y_stride;
    const int    p = lane & 1, first = lane / 2, rem = 16 + (first & 3), other = lane / 8;
    float        acc[4];
    const float2 tail = h100_dot_parts(x + other * 20 + rem, y + rem, p);
#pragma unroll
    for (int j = 0; j < 4; j++) {
        float       a = h100_dot_mx(x + j * 20 + first, y + first, p);
        const float v = __shfl_sync(0xffffffff, tail.y, j * 8 + (lane & 7));
        const float d = __shfl_sync(0xffffffff, tail.x, j * 8 + (lane & 7));
        if (lane < 8) {
            a += d * v;
        }
        acc[j] = a;
    }
#pragma unroll
    for (int j = 0; j < 4; j++) {
        const float sum = warp_reduce_sum<32>(acc[j]);
        if (lane == j) {
            dst[j] = sum;
        }
    }
}
