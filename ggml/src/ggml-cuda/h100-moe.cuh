#pragma once
#include "h100-fp4.cuh"

// In an MXFP4 block the scale precedes 16 bytes of nibbles. Use three
// aligned words per half-block. The starting word is the one containing
// the byte *before* the data, so that an aligned final 8-byte group never
// reads beyond its row. The containing tensor spans whole words.
static __device__ __forceinline__ void h100_unpack_weight(const block_mxfp4 * block,
                                                          int                 p,
                                                          float &             d,
                                                          int2 &              a,
                                                          int2 &              b) {
    const uintptr_t  off   = (uintptr_t) block + 8 * p;
    const uint32_t * w     = (const uint32_t *) (off & ~uintptr_t(3));
    const int        shift = 8 * ((off & 3) + 1);
    a                      = h100_fp4_decode8<true>(__funnelshift_rc(w[0], w[1], shift));
    b                      = h100_fp4_decode8<true>(__funnelshift_rc(w[1], w[2], shift));
    d                      = h100_fp4_scale(block->e);
}

// Match the nibble order in registers, leaving the generic Q8_1 scratch
// layout unchanged. A single activation serves both gate and up weights.
// For the down projection the same four words feed all eight output rows.
static __device__ __forceinline__ int4 h100_mx_activation(const int * q) {
    return make_int4(__byte_perm(q[0], q[4], 0x5140), __byte_perm(q[1], q[5], 0x5140), __byte_perm(q[0], q[4], 0x7362),
                     __byte_perm(q[1], q[5], 0x7362));
}

static __device__ __forceinline__ float h100_grouped_part(int2 a, int2 b, int4 q) {
    int v = ggml_cuda_dp4a(a.x, q.x, 0);
    v     = ggml_cuda_dp4a(a.y, q.z, v);
    v     = ggml_cuda_dp4a(b.x, q.y, v);
    v     = ggml_cuda_dp4a(b.y, q.w, v);
    return float(v);
}

static __device__ __forceinline__ float2 h100_dot_parts(const block_mxfp4 * block, const block_q8_1 * y, int p) {
    float d;
    int2  a, b;
    h100_unpack_weight(block, p, d, a, b);
    const int * q = ((const int *) y->qs) + 2 * p;
    return make_float2(d * __low2float(y->ds), h100_grouped_part(a, b, h100_mx_activation(q)));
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
template <int experts = 6>
static __global__ void h100_mx_down640(const block_mxfp4 * __restrict__ x,
                                       const block_q8_1 * __restrict__ y,
                                       const int * __restrict__ ids,
                                       float * __restrict__ dst,
                                       int id_stride,
                                       int y_stride) {
    const int pair   = blockIdx.y;
    const int t      = pair / experts;
    const int chan   = pair % experts;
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

template <int experts = 6>
static __global__ void h100_mx_down576(const block_mxfp4 * __restrict__ x,
                                       const block_q8_1 * __restrict__ y,
                                       const int * __restrict__ ids,
                                       float * __restrict__ dst,
                                       int id_stride,
                                       int y_stride) {
    const int pair   = blockIdx.y;
    const int t      = pair / experts;
    const int chan   = pair % experts;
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
    x += (expert * 5120 + row) * 18;
    y += pair * y_stride;
    const int    p = lane & 1, first = lane / 2, rem = 16 + (first & 1), other = (lane / 4) & 3;
    float        acc[4];
    const float2 tail = h100_dot_parts(x + other * 18 + rem, y + rem, p);
#pragma unroll
    for (int j = 0; j < 4; j++) {
        float       a = h100_dot_mx(x + j * 18 + first, y + first, p);
        const float v = __shfl_sync(0xffffffff, tail.y, j * 4 + (lane & 3));
        const float d = __shfl_sync(0xffffffff, tail.x, j * 4 + (lane & 3));
        if (lane < 4) {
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

// Each of the N target positions selected six experts. A warp visits one
// (position, expert) assignment. Ballots find all the other uses of that
// expert, in original position order, without reordering output columns.
template <int N>
static __device__ __forceinline__ unsigned h100_mx_group(const int * ids, int stride, int slot, int expert) {
    static_assert(N == 3 || N == 6, "only the short and full verification blocks");
    const int          lane   = threadIdx.x;
    const int          r      = lane < 18 ? lane : 0;
    const int          k      = (r / 6) * stride + r % 6;
    constexpr uint32_t active = (1u << 18) - 1;
    const unsigned     low    = __ballot_sync(0xffffffffu, ids[k] == expert) & active;
    unsigned long long mask   = low;
    if constexpr (N == 6) {
        const unsigned high = __ballot_sync(0xffffffffu, ids[k + 3 * stride] == expert) & active;
        mask |= (unsigned long long) high << 18;
    }
    const int prev = __popcll(mask & ((1ull << slot) - 1));
    if (prev % 3) {
        return 0;
    }
    // Only the first warp of each triple computes its results. Encode
    // up to three one-based output indices, reserving zero for padding.
    const unsigned long long rest = mask & (~0ull << (slot + 1));
    return (slot + 1) | (__ffsll(rest) << 8) | (__ffsll(rest & (rest - 1)) << 16);
}

template <int J>
static __device__ __forceinline__ void h100_mx_group_rows(const block_mxfp4 * __restrict__ x,
                                                          const block_mxfp4 * __restrict__ g,
                                                          const block_q8_1 * __restrict__ y,
                                                          const unsigned rows,
                                                          float * __restrict__ dst,
                                                          int   m,
                                                          int   y_step,
                                                          float limit) {
    float              up[J] = {}, gate[J] = {};
    const int          p = threadIdx.x & 1;
    const block_q8_1 * act[J];
    int                out[J];
#pragma unroll
    for (int i = 0; i < J; ++i) {
        out[i] = int((rows >> (8 * i)) & 255) - 1;
        act[i] = y + (out[i] / 6) * y_step;
    }
    // Each warp reads and unpacks a pair of weight rows just once.
    // Keep the DP4A and FP32 reduction order of the single-column kernel.
#pragma unroll 2
    for (int k = threadIdx.x / 2; k < 160; k += 16) {
        float d[2];
        int2  a[2], b[2];
        h100_unpack_weight(x + k, p, d[0], a[0], b[0]);
        h100_unpack_weight(g + k, p, d[1], a[1], b[1]);
#pragma unroll
        for (int j = 0; j < J; ++j) {
            const int * q = ((const int *) (act[j] + k)->qs) + p * 2;
            const int4  v = h100_mx_activation(q);
            const float f = __low2float((act[j] + k)->ds);
            up[j] += (d[0] * f) * h100_grouped_part(a[0], b[0], v);
            gate[j] += (d[1] * f) * h100_grouped_part(a[1], b[1], v);
        }
    }
#pragma unroll
    for (int i = 0; i < J; ++i) {
        const float u   = warp_reduce_sum<32, true>(up[i]);
        const float v   = warp_reduce_sum<32, true>(gate[i]);
        const float val = ggml_cuda_op_swiglu_clamp_single(v, u, limit);
        if (threadIdx.x == 0) {
            dst[out[i] * m] = val;
        }
    }
}

template <int N>
static __global__ void h100_mx_group_gate(const block_mxfp4 * __restrict__ x,
                                          const block_mxfp4 * __restrict__ g,
                                          const block_q8_1 * __restrict__ y,
                                          const int * __restrict__ ids,
                                          float * __restrict__ dst,
                                          int   m,
                                          int   y_step,
                                          int   id_stride,
                                          float limit) {
    const int slot   = blockIdx.y;
    const int expert = ids[(slot / 6) * id_stride + slot % 6];
    const int row    = blockIdx.x * 4 + threadIdx.y;
    if (expert < 0) {
        if (threadIdx.x == 0) {
            dst[slot * m + row] = 0.0f;
        }
        return;
    }
    const unsigned rows = h100_mx_group<N>(ids, id_stride, slot, expert);
    const int      off  = (expert * m + row) * 160;
    if (rows >= 65536) {
        h100_mx_group_rows<3>(x + off, g + off, y, rows, dst + row, m, y_step, limit);
    } else if (rows >= 256) {
        h100_mx_group_rows<2>(x + off, g + off, y, rows, dst + row, m, y_step, limit);
    } else if (rows) {
        h100_mx_group_rows<1>(x + off, g + off, y, rows, dst + row, m, y_step, limit);
    }
}

// A 576-wide down projection contains sixteen full warp lanes of
// half-block pairs plus a two-block tail. Eight rows give each lane
// exactly one tail half-block. Reuse each unpacked row for up to three
// positions that routed to the same expert.
template <int J>
static __device__ __forceinline__ void h100_mx_group_down_rows(const block_mxfp4 * __restrict__ x,
                                                               const block_q8_1 * __restrict__ y,
                                                               unsigned rows,
                                                               float * __restrict__ dst,
                                                               int y_step) {
    const int          lane  = threadIdx.x;
    const int          p     = lane & 1;
    const int          first = lane / 2;
    const block_q8_1 * act[J];
    int                out[J];
    float              acc[J][8];
    float2             tail[J];
    const int          other = lane / 4, k = 16 + (first & 1);
    float              d;
    int2               a, b;
    h100_unpack_weight(x + other * 18 + k, p, d, a, b);
#pragma unroll
    for (int i = 0; i < J; ++i) {
        out[i]        = int((rows >> (8 * i)) & 255) - 1;
        act[i]        = y + out[i] * y_step;
        const int * q = ((const int *) (act[i] + k)->qs) + p * 2;
        tail[i]       = make_float2(d * __low2float((act[i] + k)->ds), h100_grouped_part(a, b, h100_mx_activation(q)));
    }
#pragma unroll
    for (int j = 0; j < 8; j++) {
        h100_unpack_weight(x + j * 18 + first, p, d, a, b);
#pragma unroll
        for (int i = 0; i < J; ++i) {
            const int * q   = ((const int *) (act[i] + first)->qs) + p * 2;
            float       v   = (d * __low2float((act[i] + first)->ds)) * h100_grouped_part(a, b, h100_mx_activation(q));
            const int   src = j * 4 + (lane & 3);
            const float td  = __shfl_sync(0xffffffff, tail[i].x, src);
            const float tv  = __shfl_sync(0xffffffff, tail[i].y, src);
            if (lane < 4) {
                v += td * tv;
            }
            acc[i][j] = v;
        }
    }
    // Keep one copy of each partial sum instead of replicating it in
    // both halves of the warp. The other half reduces a different row.
    // The XOR distances 16, 8, 4, 2, 1 and FP32 order stay unchanged.
#pragma unroll
    for (int i = 0; i < J; i++) {
#pragma unroll
        for (int jump = 16; jump >= 4; jump /= 2) {
#pragma unroll
            for (int z = 0; z < jump / 4; z++) {
                const bool  side = lane & jump;
                const float u = acc[i][z], v = acc[i][z + jump / 4];
                const float local = side ? v : u, remote = side ? u : v;
                acc[i][z] = local + __shfl_xor_sync(0xffffffff, remote, jump);
            }
        }
        const float v = warp_reduce_sum<4>(acc[i][0]);
        if (lane % 4 == 0) {
            dst[out[i] * 5120 + lane / 4] = v;
        }
    }
}

template <int N>
static __global__ void h100_mx_group_down(const block_mxfp4 * __restrict__ x,
                                          const block_q8_1 * __restrict__ y,
                                          const int * __restrict__ ids,
                                          float * __restrict__ dst,
                                          int y_step,
                                          int id_stride) {
    const int slot   = blockIdx.y;
    const int expert = ids[(slot / 6) * id_stride + slot % 6];
    const int row    = (blockIdx.x * 4 + threadIdx.y) * 8;
    if (expert < 0) {
        if (threadIdx.x < 8) {
            dst[slot * 5120 + row + threadIdx.x] = 0.0f;
        }
        return;
    }
    const unsigned rows = h100_mx_group<N>(ids, id_stride, slot, expert);
    const int      off  = (expert * 5120 + row) * 18;
    if (rows >= 65536) {
        h100_mx_group_down_rows<3>(x + off, y, rows, dst + row, y_step);
    } else if (rows >= 256) {
        h100_mx_group_down_rows<2>(x + off, y, rows, dst + row, y_step);
    } else if (rows) {
        h100_mx_group_down_rows<1>(x + off, y, rows, dst + row, y_step);
    }
}
