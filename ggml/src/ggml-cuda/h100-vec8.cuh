#pragma once

// Six-token verification. Assign one warp the same two disjoint lane
// accumulators as the two warps in mul_mat_vec_q, avoiding shared memory.
// Do not reorder the two partial sums, even for the shorter projection.
template <int k, int rows, int cols = 6>
static __global__ void h100_vec8(const block_q8_0 * __restrict__ x,
                                 const block_q8_1 * __restrict__ y,
                                 float * __restrict__ dst,
                                 int m,
                                 int sy) {
    ggml_cuda_pdl_sync();
    const int     row  = (blockIdx.x * blockDim.y + threadIdx.y) * rows;
    const int     lane = threadIdx.x;
    constexpr int nk   = k / 32;
    x += row * nk;
    float acc[2][rows][cols] = {};
#pragma unroll
    for (int b = 0; b < (nk + 7) / 8; b++) {
        const int i = b * 8 + lane / 4;
        if (i >= nk) {
            continue;
        }
        const int iq = (lane & 3) * 2;
        int2      s[rows];
        float     scale[rows];
#pragma unroll
        for (int r = 0; r < rows; r++) {
            const auto * block = x + r * nk + i;
            scale[r]           = __half2float(block->d);
            if constexpr (k == 1280) {
                // Use naturally aligned word reads. In the aligned case
                // there is no third word at the end of the final block.
                auto *    w  = (const uint32_t *) (uintptr_t(block->qs) & ~uintptr_t(3)) + iq;
                const int sh = (uintptr_t(block->qs) & 2) ? 16 : 0;
                s[r]         = make_int2(__funnelshift_r(w[0], w[1], sh), __funnelshift_r(w[1], sh ? w[2] : 0, sh));
            } else {
                s[r] = make_int2(get_int_b2(block->qs, iq), get_int_b2(block->qs, iq + 1));
            }
        }
#pragma unroll
        for (int t = 0; t < cols; t++) {
            auto *      act = y + t * sy + i;
            const int * z   = (const int *) act->qs + iq;
            const float f   = __low2float(act->ds);
#pragma unroll
            for (int r = 0; r < rows; r++) {
                int d = ggml_cuda_dp4a(s[r].x, z[0], 0);
                d     = ggml_cuda_dp4a(s[r].y, z[1], d);
                acc[b & 1][r][t] += (scale[r] * f) * float(d);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < cols; t++) {
#pragma unroll
        for (int r = 0; r < rows; r++) {
            const float sum   = acc[0][r][t] + acc[1][r][t];
            const float value = warp_reduce_sum<32, true>(sum);
            if (lane == 0) {
                dst[row + r + t * m] = value;
            }
        }
    }
}
