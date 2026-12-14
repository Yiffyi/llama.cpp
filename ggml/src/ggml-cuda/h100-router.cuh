#pragma once

// 384-way FP32 router in DSV4.1. Distribute the eight K slices of the
// original 8-warp MMF over separate SMs. Keep the same TF32 instructions,
// K-stride, and order of the eight partial sums. Each warp stages 2 tiles at
// a time. The circular buffer holds up to six cp.async groups in flight.
// Unused columns duplicate the first input and are never written to dst.
static __global__ void h100_router_mma(const float * __restrict__ x,
                                       const float * __restrict__ y,
                                       float * __restrict__ tmp,
                                       const int tokens,
                                       const int stride_x,
                                       const int stride_y) {
#ifdef AMPERE_MMA_AVAILABLE
    constexpr int      DEPTH = 2;
    constexpr int      COUNT = 6;
    const int          group = threadIdx.x / 4;
    const int          lane  = threadIdx.x % 4;
    const int          row   = 16 * blockIdx.x + group;
    const int          part  = blockIdx.y;
    const int          r0    = threadIdx.x / 8;
    const int          k0    = 4 * (threadIdx.x % 8);
    __shared__ float   buff[COUNT * DEPTH * 24 * 36];
    tile<16, 8, float> d;
#    pragma unroll
    for (int group_id = 0; group_id < 20 / DEPTH + COUNT - 1; group_id++) {
        if (group_id < 20 / DEPTH) {
#    pragma unroll
            for (int p = 0; p < DEPTH; p++) {
                const int base = (group_id * DEPTH + p) * 256 + 32 * part + k0;
#    pragma unroll
                for (int r = 0; r < 6; r++) {
                    const int     t   = r0 + 4 * (r - 4);
                    const float * src = r < 4 ? x + (16 * blockIdx.x + r0 + 4 * r) * stride_x + base :
                                                y + (t < tokens ? t : 0) * stride_y + base;
                    float *       dst = buff + (((group_id % COUNT) * DEPTH + p) * 24 + r0 + 4 * r) * 36 + k0;
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"((int) __cvta_generic_to_shared(dst)),
                                 "l"(src)
                                 : "memory");
                }
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
        if (group_id < COUNT - 1) {
            continue;
        }
        asm volatile("cp.async.wait_group %0;" ::"n"(COUNT - 1) : "memory");
        __syncwarp();
        float * base_buff = buff + ((group_id - COUNT + 1) % COUNT) * DEPTH * 24 * 36;
#    pragma unroll
        for (int p = 0; p < DEPTH; p++) {
#    pragma unroll
            for (int k = 0; k < 32; k += 8) {
                tile<16, 8, float> a;
                tile<8, 8, float>  b;
                load_ldmatrix(a, base_buff + p * 24 * 36 + k, 36);
                load_ldmatrix(b, base_buff + (p * 24 + 16) * 36 + k, 36);
                mma(d, a, b);
            }
        }
        __syncwarp();
    }
#    pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int col                                   = 2 * lane + j % 2;
        tmp[(part * 8 + col) * 384 + row + (j / 2) * 8] = d.x[j];
    }
#endif
}

static __global__ void h100_router_reduce(const float * tmp, float * dst, const int stride_dst) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    const int col = blockIdx.y;
    float     s   = 0.0f;
#pragma unroll
    for (int part = 0; part < 8; ++part) {
        s += tmp[(part * 8 + col) * 384 + row];
    }
    dst[col * stride_dst + row] = s;
}
