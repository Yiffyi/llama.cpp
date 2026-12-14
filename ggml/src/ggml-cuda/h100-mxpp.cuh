#pragma once
#include "cp-async.cuh"
#include "mma.cuh"
#include "vecdotq.cuh"

#include <atomic>
#include <vector>

// 64 expert rows per CTA, 16 per warp, 8 columns per integer MMA.
// Each stage covers four MXFP4 blocks per row. Stage the original
// interleaved exponent and nibble bytes without a global repack. The
// weight and matching Q8_1 activation stay in shared memory, and all
// 32-element dot products accumulate in the same order as generic MMQ.
template <int J>
static __global__ void h100_mxpp(const block_mxfp4 * __restrict__ x,
                                 const block_q8_1_mmq * __restrict__ y,
                                 const int * __restrict__ ids,
                                 const ggml_cuda_mm_id_tile_spec * __restrict__ tiles,
                                 float * __restrict__ dst,
                                 int m,
                                 int k,
                                 int stride_y,
                                 int stride_dst) {
#if defined(CP_ASYNC_AVAILABLE)
    constexpr int W = 4, S = 2;
    using namespace ggml_cuda_mma;
    using A                 = tile<16, 8, int>;
    using B                 = tile<8, 8, int>;
    using C                 = tile<16, 8, int>;
    constexpr int         r = W * 16, chunk = 4, elem = 17, xs = r * elem, ys = 36 * J, sz = xs + ys;
    extern __shared__ int st_mxpp[];
    const int             ix = blockIdx.x % (m / r), iy = blockIdx.x / (m / r), tx = threadIdx.x, tw = threadIdx.y,
                          tid = tx + tw * 32;
    ggml_cuda_pdl_sync();
    const auto ts    = tiles[iy];
    const int  width = ts.col_high - ts.col_low;
    if (width <= 0 || ts.expert < 0) {
        return;
    }
    const int row = ix * r;
    x += (ts.expert * m + row) * (k / 32);
    y += ts.col_low;
    ids += ts.col_low;
    const int loops = k / 128;
    // The rounded tail of the last activation tile is allocated and
    // padded by the MMQ caller. Only columns in [col_low,col_high)
    // can access ids or write results.
    auto stage = [&](int i) {
        if (i < loops) {
            int *          buf  = st_mxpp + sz * (i % S);
            const uint32_t addr = ggml_cuda_cvta_generic_to_shared(buf);
            const int *    q    = (const int *) (x + i * chunk);
            const int *    act  = (const int *) (y + i * stride_y);
#    pragma unroll
            for (int j = 0; j < xs; j += W * 32) {
                const int v = tid + j;
                if (v < xs) {
                    const int   rr = v / elem, c = v % elem;
                    const int * src = q + rr * (k / 128 * 17) + c;
                    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(addr + 4 * v), "l"(src));
                }
            }
#    pragma unroll
            for (int j = 0; j < ys / 4; j += W * 32) {
                const int v = tid + j;
                if (v < ys / 4) {
                    cp_async_cg_16<0>(addr + 4 * xs + 16 * v, act + 4 * v);
                }
            }
        }
        cp_async_commit_group();
    };
    float sum[J / 8][4] = {};
#    pragma unroll
    for (int i = 0; i < S - 1; i++) {
        stage(i);
    }
    for (int i = 0; i < loops; i++) {
        stage(i + S - 1);
        cp_async_wait_group<S - 1>();
        __syncthreads();
        int * buf = st_mxpp + sz * (i % S);
        int * yy  = buf + xs;
        A     aa[4];
        float d[4][2];
#    pragma unroll
        for (int b = 0; b < 4; b++) {
#    pragma unroll
            for (int l = 0; l < 2; l++) {
                const int * w      = buf + (tw * 16 + l * 8 + tx / 4) * 17 + 4 * b;
                // Four consecutive 17-byte blocks start at byte offsets
                // 0..3 in the first word. At offset 3 the first
                // four bytes of packed nibbles occupy the next word.
                d[b][l]            = ggml_cuda_e8m0_to_fp32(uint8_t((uint32_t) *w >> (b * 8))) * .5f;
                const unsigned raw = __funnelshift_rc(w[tx % 4], w[(tx % 4) + 1], 8 * (b + 1));
                const auto     val = get_int_from_table_16(raw, kvalues_mxfp4);
                aa[b].x[l]         = val.x;
                aa[b].x[l + 2]     = val.y;
            }
        }
#    pragma unroll
        for (int j = 0; j < J / 8; j++) {
#    pragma unroll
            for (int b = 0; b < 4; b++) {
                B bb;
                load_generic(bb, yy + 36 * j * 8 + 4 + b * 8, 36);
                C cc;
                mma(cc, aa[b], bb);
#    pragma unroll
                for (int l = 0; l < 4; l++) {
                    float f = ((const float *) yy)[36 * (j * 8 + C::get_j(l)) + b];
                    sum[j][l] += cc.x[l] * d[b][l / 2] * f;
                }
            }
        }
        __syncthreads();
    }
    cp_async_wait_all();
#    pragma unroll
    for (int j = 0; j < J / 8; j++) {
#    pragma unroll
        for (int l = 0; l < 4; l++) {
            int c = j * 8 + C::get_j(l);
            if (c < width) {
                dst[ids[c] * stride_dst + row + 16 * tw + C::get_i(l)] = sum[j][l];
            }
        }
    }
#endif
}
