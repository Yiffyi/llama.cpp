#pragma once
#include "cp-async.cuh"
#include "h100-fp4.cuh"
#include "mma.cuh"
#include "unary.cuh"
#include "vecdotq.cuh"

#include <atomic>
#include <vector>

// 32 or 64 expert rows per CTA, 16 per warp, 8 columns per integer MMA.
// Each stage covers four MXFP4 blocks per row. Stage the original
// interleaved exponent and nibble bytes without a global repack. The
// weight and matching Q8_1 activation stay in shared memory, and all
// 32-element dot products accumulate in the same order as generic MMQ.
template <int J, bool paired, bool wide, bool tail = false, bool trim = false>
static __global__ void h100_mxpp(const block_mxfp4 * __restrict__ x,
                                 const block_q8_1_mmq * __restrict__ y,
                                 const int * __restrict__ ids,
                                 const ggml_cuda_mm_id_tile_spec * __restrict__ tiles,
                                 float * __restrict__ dst,
                                 int m,
                                 int k,
                                 int stride_y,
                                 int stride_dst,
                                 const block_mxfp4 * __restrict__ gate,
                                 float limit) {
#if defined(CP_ASYNC_AVAILABLE)
    constexpr int W = (wide && !tail && J == 32) ? 2 : 4, S = 2;
    using namespace ggml_cuda_mma;
    using A         = tile<16, 8, int>;
    using B         = tile<8, 8, int>;
    using C         = tile<16, 8, int>;
    constexpr int r = W * 16, rows = paired ? r / 2 : r, chunk = 4, elem = tail ? 24 : (wide ? 20 : 17), xs = r * elem,
                  ys = 36 * J, sz = xs + ys;
    extern __shared__ int st_mxpp[];
    const int ix = blockIdx.x % (m / rows), iy = blockIdx.x / (m / rows), tx = threadIdx.x, tw = threadIdx.y,
              tid = tx + tw * 32;
    // For the 576-wide down projection and the 80-column gate,
    // constant strides simplify the shared-memory copies. The dispatcher
    // checks both the shape and the destination layout.
    if constexpr (J > 32 && (tail || J == 80)) {
        m = stride_dst = paired ? 576 : 5120;
        k              = paired ? 5120 : 576;
    }
    ggml_cuda_pdl_sync();
    const auto ts     = tiles[iy];
    const int  width  = ts.col_high - ts.col_low;
    // The last tile of each expert can be partially filled.
    // Preserve complete MMA fragments but skip the unused groups of eight.
    const int  active = trim ? ((width + 7) & ~7) : J;
    if (width <= 0 || ts.expert < 0) {
        return;
    }
    const int row = ix * rows;
    if constexpr (paired) {
        gate += (ts.expert * m + row) * (k / 32);
    }
    x += (ts.expert * m + row) * (k / 32);
    y += ts.col_low;
    ids += ts.col_low;
    const int loops = tail ? 5 : k / 128;
    // The rounded tail of the last activation tile is allocated and
    // padded by the MMQ caller. Only columns in [col_low,col_high)
    // can access ids or write results.
    auto      stage = [&](int i) {
        if (i < loops) {
            int *          buf  = st_mxpp + sz * (i % S);
            const uint32_t addr = ggml_cuda_cvta_generic_to_shared(buf);
            const int *    q    = (const int *) (x + i * chunk);
            const int *    g    = paired ? (const int *) (gate + i * chunk) : q;
            const int *    act  = (const int *) (y + i * stride_y);
#    pragma unroll
            for (int j = 0; j < (wide ? xs / 4 : xs); j += W * 32) {
                const int     v    = tid + j;
                constexpr int step = tail ? 6 : (wide ? 5 : 17);
                if (v < step * r) {
                    const int   rr = v / step, c = v % step;
                    const int * src = (paired && rr >= rows ? g : q) + (rr % rows) * (k / 128 * 17);
                    if constexpr (tail) {
                        // 18 blocks per row. The last iteration only uses
                        // the first 34 bytes. End a row on its containing
                        // 16-byte sector, including the allocation boundary.
                        const int * base = (const int *) (uintptr_t(x + rr * 18 + i * 4) & ~uintptr_t(15));
                        const bool  need = i < 4 ? c < 5 + (((rr * 2 + i * 4) & 15) > 12) : c < 3;
                        cp_async_cg_16<0>(addr + 16 * v, base + (need ? 4 * c : 0));
                    } else if constexpr (wide) {
                        // Five aligned copies span a 68-byte run. Each tile
                        // starts and ends on a 16-byte boundary, so even
                        // its last row cannot read past the allocation.
                        const int * base = (const int *) (uintptr_t(src) & ~uintptr_t(15));
                        cp_async_cg_16<0>(addr + 16 * v, base + 4 * c);
                    } else {
                        asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(addr + 4 * v), "l"(src + c));
                    }
                }
            }
#    pragma unroll
            for (int j = 0; j < ys / 4; j += W * 32) {
                const int v = tid + j;
                if (v < 9 * active) {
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
#    pragma unroll 1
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
                if (tail && b >= 2 && i == 4) {
                    continue;
                }
                const int   rr     = tw * 16 + l * 8 + tx / 4;
                const int   off    = tail ? ((rr * 2 + i * 4) & 15) + b : b;
                const int   shift  = tail ? off >> 2 : (wide ? (i + rr * loops) & 3 : 0);
                const int * w      = buf + rr * elem + 4 * b + shift;
                // Four consecutive 17-byte blocks start at byte offsets
                // 0..3 in the first word. At offset 3 the first
                // four bytes of packed nibbles occupy the next word.
                d[b][l]            = h100_fp4_scale(uint8_t((uint32_t) *w >> ((off & 3) * 8)));
                const unsigned raw = __funnelshift_rc(w[tx % 4], w[(tx % 4) + 1], 8 * ((off & 3) + 1));
                const auto     val = h100_fp4_decode8<true>(raw);
                aa[b].x[l]         = val.x;
                aa[b].x[l + 2]     = val.y;
            }
        }
#    pragma unroll
        for (int j = 0; j < J / 8; j++) {
            if (j * 8 >= active) {
                continue;
            }
#    pragma unroll
            for (int b = 0; b < 4; b++) {
                if (tail && b >= 2 && i == 4) {
                    continue;
                }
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
    float * gate_sum = (float *) st_mxpp;
    if constexpr (paired) {
        // Exchange the gate accumulators with the corresponding up
        // warps. Their lanes have the same (row, column) mapping.
        static_assert(J / 8 * 4 * r <= S * sz, "gate accumulators must fit in staging memory");
        if (tw >= W / 2) {
#    pragma unroll
            for (int j = 0; j < J / 8; j++) {
#    pragma unroll
                for (int l = 0; l < 4; l++) {
                    gate_sum[(j * 4 + l) * r + tid - r] = sum[j][l];
                }
            }
        }
        __syncthreads();
        if (tw >= W / 2) {
            return;
        }
    }
#    pragma unroll
    for (int j = 0; j < J / 8; j++) {
#    pragma unroll
        for (int l = 0; l < 4; l++) {
            int c = j * 8 + C::get_j(l);
            if (c < width) {
                const float up = sum[j][l];
                dst[ids[c] * stride_dst + row + 16 * tw + C::get_i(l)] =
                    paired ? ggml_cuda_op_swiglu_clamp_single(gate_sum[(j * 4 + l) * r + tid], up, limit) : up;
            }
        }
    }
#endif
}

// Use wider tiles only after the original MMQ grid passed the full-K
// check. This changes neither the order of a dot product nor its K split.
static int h100_mxpp_width(int n) {
    static const int width = [] {
        const char * v = getenv("H100_MX_J");
        const char * w = getenv("H100_MX_WIDE");
        const char * t = getenv("H100_MX_TRIM");
        return v && w && atoi(w) && t && atoi(t) == 1 ? atoi(v) : 32;
    }();
    if (width == 80 && n >= 3072) {
        return 80;
    }
    return n >= 1024 && (width == 48 || width == 80) ? 48 : 32;
}

template <int J, bool paired>
static void h100_mxpp_wider(const block_mxfp4 *               x,
                            const block_q8_1_mmq *            y,
                            const int *                       ids,
                            const ggml_cuda_mm_id_tile_spec * tiles,
                            float *                           dst,
                            int                               m,
                            int                               k,
                            int                               stride_y,
                            int                               stride_dst,
                            int                               ntj,
                            cudaStream_t                      stream,
                            const block_mxfp4 *               gate,
                            float                             limit) {
    constexpr int    warps = 4;
    constexpr int    rows  = paired ? 32 : 64;
    constexpr int    pitch = paired ? 20 : 24;
    constexpr size_t smem  = 2 * (warps * 16 * pitch + J * 36) * sizeof(int);
    static_assert(smem <= 48 * 1024);
    h100_mxpp<J, paired, true, !paired, true><<<ntj *(m / rows), dim3(32, warps), smem, stream>>>(
        x, y, ids, tiles, dst, m, k, stride_y, stride_dst, gate, limit);
}

template <bool paired>
static void h100_mxpp_launch(const block_mxfp4 *               x,
                             const block_q8_1_mmq *            y,
                             const int *                       ids,
                             const ggml_cuda_mm_id_tile_spec * tiles,
                             float *                           dst,
                             int                               m,
                             int                               k,
                             int                               stride_y,
                             int                               stride_dst,
                             int                               ntj,
                             int                               width,
                             cudaStream_t                      stream,
                             const block_mxfp4 *               gate  = nullptr,
                             float                             limit = 0) {
    static const bool wide = [] {
        const char * v = getenv("H100_MX_WIDE");
        return v && atoi(v);
    }();
    static const bool trim = [] {
        const char * v = getenv("H100_MX_TRIM");
        return v && atoi(v) == 1;
    }();
    if (width != 32) {
        GGML_ASSERT(m == stride_dst && (paired ? (k == 5120 && m == 576) : (k == 576 && m == 5120)) &&
                    !((uintptr_t(x) | uintptr_t(gate)) & 15));
        switch (width) {
            case 48:
                h100_mxpp_wider<48, paired>(x, y, ids, tiles, dst, m, k, stride_y, stride_dst, ntj, stream, gate,
                                            limit);
                break;
            case 80:
                h100_mxpp_wider<80, paired>(x, y, ids, tiles, dst, m, k, stride_y, stride_dst, ntj, stream, gate,
                                            limit);
                break;
            default:
                GGML_ABORT("unexpected MXFP4 tile width");
        }
    } else if (k == 576) {
        GGML_ASSERT(!paired && !(uintptr_t(x) & 15) && m == 5120);
        constexpr size_t smem = 2 * (64 * 24 + 32 * 36) * sizeof(int);
        if (trim) {
            h100_mxpp<32, false, true, true, true><<<ntj *(m / 64), dim3(32, 4), smem, stream>>>(
                x, y, ids, tiles, dst, m, k, stride_y, stride_dst, gate, limit);
        } else {
            h100_mxpp<32, false, true, true><<<ntj *(m / 64), dim3(32, 4), smem, stream>>>(
                x, y, ids, tiles, dst, m, k, stride_y, stride_dst, gate, limit);
        }
    } else if (wide && !((uintptr_t(x) | uintptr_t(gate)) & 15)) {
        constexpr size_t smem = 2 * (32 * 20 + 32 * 36) * sizeof(int);
        if (trim) {
            h100_mxpp<32, paired, true, false, true><<<ntj *(m / (paired ? 16 : 32)), dim3(32, 2), smem, stream>>>(
                x, y, ids, tiles, dst, m, k, stride_y, stride_dst, gate, limit);
        } else {
            h100_mxpp<32, paired, true><<<ntj *(m / (paired ? 16 : 32)), dim3(32, 2), smem, stream>>>(
                x, y, ids, tiles, dst, m, k, stride_y, stride_dst, gate, limit);
        }
    } else {
        constexpr size_t smem = 2 * (64 * 17 + 32 * 36) * sizeof(int);
        h100_mxpp<32, paired, false><<<ntj *(m / (paired ? 32 : 64)), dim3(32, 4), smem, stream>>>(
            x, y, ids, tiles, dst, m, k, stride_y, stride_dst, gate, limit);
    }
    CUDA_CHECK(cudaGetLastError());
}
