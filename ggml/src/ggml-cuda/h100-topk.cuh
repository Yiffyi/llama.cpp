#pragma once

#include <algorithm>
#include <atomic>
#include <vector>

// One block per query. Each warp owns a contiguous run of keys. Keep
// them in registers through four histogram passes. The final gather
// visits columns in ascending order, including equal cutoff scores.
template <int N, int W>
static __global__ void __launch_bounds__(W * 32) h100_topk_row(const float * __restrict__ src,
                                                               int32_t * __restrict__ dst,
                                                               int k) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int R = N / (32 * W);
    static_assert(N % (32 * W) == 0 && W >= 8 && W <= 32, "full tiles");
    const int           row = blockIdx.x;
    const int           tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int           base = warp * R * 32 + lane;
    __shared__ int      hist[256], sums[W], ties[W], rank;
    __shared__ unsigned cutoff;
    unsigned            keys[R];
    if (tid == 0) {
        rank   = k;
        cutoff = 0;
    }
#    pragma unroll
    for (int i = 0; i < R; ++i) {
        keys[i] = top_k_float_to_ordered(src[size_t(row) * N + base + 32 * i]);
    }
    __syncthreads();
#    pragma unroll 1
    for (int shift = 24; shift >= 0; shift -= 8) {
        const unsigned prefix = cutoff;
        const unsigned mask   = shift == 24 ? 0u : 0xffffffffu << (shift + 8);
        const int      need   = rank;
        if (tid < 256) {
            hist[tid] = 0;
        }
        __syncthreads();
#    pragma unroll
        for (int i = 0; i < R; ++i) {
            const unsigned v      = keys[i];
            const unsigned digit  = (v >> shift) & 255u;
            const bool     active = (v & mask) == prefix;
            if (active) {
                atomicAdd(&hist[digit], 1);
            }
        }
        __syncthreads();
        int count      = tid < 256 ? hist[255 - tid] : 0;
        int prefix_sum = count;
#    pragma unroll
        for (int i = 1; i < 32; i *= 2) {
            const int v = __shfl_up_sync(0xffffffffu, prefix_sum, i);
            if (lane >= i) {
                prefix_sum += v;
            }
        }
        if (lane == 31) {
            sums[warp] = prefix_sum;
        }
        __syncthreads();
        const int higher = __reduce_add_sync(0xffffffffu, lane < warp ? sums[lane] : 0) + prefix_sum - count;
        if (higher < need && higher + count >= need) {
            cutoff = prefix | (unsigned(255 - tid) << shift);
            rank   = need - higher;
        }
        __syncthreads();
    }
    const unsigned selected = cutoff;
    int            hi = 0, eq = 0;
#    pragma unroll
    for (int i = 0; i < R; i++) {
        hi += keys[i] > selected;
        eq += keys[i] == selected;
    }
    hi = __reduce_add_sync(0xffffffffu, hi);
    eq = __reduce_add_sync(0xffffffffu, eq);
    if (lane == 0) {
        sums[warp] = hi;
        ties[warp] = eq;
    }
    __syncthreads();
    const int      high  = __reduce_add_sync(0xffffffffu, lane < warp ? sums[lane] : 0);
    const int      equal = __reduce_add_sync(0xffffffffu, lane < warp ? ties[lane] : 0);
    int            space = rank - equal;
    int            pos   = high + min(equal, rank);
    const unsigned left  = (1u << lane) - 1;
#    pragma unroll
    for (int i = 0; i < R; ++i) {
        const unsigned same = __ballot_sync(0xffffffffu, keys[i] == selected);
        const bool     take = keys[i] > selected || (keys[i] == selected && __popc(left & same) < space);
        const unsigned win  = __ballot_sync(0xffffffffu, take);
        if (take) {
            dst[row * k + pos + __popc(left & win)] = base + i * 32;
        }
        pos += __popc(win);
        space -= __popc(same);
    }
#endif
}

// Match the descending kth-bin search of top_k_radix_select. The
// exclusive offset of each bin is a prefix over higher bins, first
// within a warp and then over the eight warp totals. The gather keeps
// the existing column-order tie break.
static __global__ void h100_radix_select(const int * __restrict__ hist,
                                         top_k_radix_state * __restrict__ states,
                                         int blocks,
                                         int shift) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int group = 256;
    const int     row   = blockIdx.x;
    const int     tid   = threadIdx.x;
    const int     lane  = tid & 31;
    const int     warp  = tid >> 5;
    const int     bin   = 255 - tid;
    const auto *  p     = hist + (row * blocks) * group + bin;
    int           count = 0;
#    pragma unroll 8
    for (int i = 0; i < blocks; i++) {
        count += p[i * group];
    }
    auto           s = states[row];
    __shared__ int sums[8];
    int            scan = count;
#    pragma unroll
    for (int i = 1; i < 32; i *= 2) {
        int x = __shfl_up_sync(0xffffffff, scan, i);
        if (lane >= i) {
            scan += x;
        }
    }
    if (lane == 31) {
        sums[warp] = scan;
    }
    __syncthreads();
    const int high   = __reduce_add_sync(0xffffffff, lane < warp ? sums[lane] : 0);
    const int before = high + scan - count;
    if (before < s.rank && before + count >= s.rank) {
        s.rank -= before;
        s.prefix |= uint32_t(bin) << shift;
        s.prefix_mask |= uint32_t(255) << shift;
        states[row] = s;
    }
#endif
}

// Match only shapes for which the caller already selected radix top-k.
// A few rows benefit from one CTA only while its register tile stays
// small. With many queries we can also span larger tiles.
static bool h100_topk_row_launch(const float * src, int * dst, int cols, int rows, int k, cudaStream_t stream) {
    switch (cols) {
        case 2048:
            h100_topk_row<2048, 16><<<rows, 512, 0, stream>>>(src, dst, k);
            return true;
        case 4096:
            h100_topk_row<4096, 16><<<rows, 512, 0, stream>>>(src, dst, k);
            return true;
        case 8192:
            h100_topk_row<8192, 16><<<rows, 512, 0, stream>>>(src, dst, k);
            return true;
        case 16384:
            h100_topk_row<16384, 16><<<rows, 512, 0, stream>>>(src, dst, k);
            return true;
        case 32768:
            h100_topk_row<32768, 32><<<rows, 1024, 0, stream>>>(src, dst, k);
            return true;
        case 49152:
            h100_topk_row<49152, 32><<<rows, 1024, 0, stream>>>(src, dst, k);
            return true;
        case 65536:
            if (rows >= 128) {
                h100_topk_row<65536, 16><<<rows, 512, 0, stream>>>(src, dst, k);
                return true;
            }
            break;
    }
    return false;
}
