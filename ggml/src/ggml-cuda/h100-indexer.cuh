#pragma once

#include <type_traits>

// Two queries reuse a tile of strided F16 index keys. Each warp computes
// 32 heads x 32 keys. Use the same 16-head accumulation order as the regular
// CUDA indexer. The staging area doubles as scratch for the warp transpose.
template <bool precast, bool candidates = false, bool bounded = false, bool compact = false, bool skip_masked = false>
static __global__ void __launch_bounds__(candidates ? 128 : 256, 3) h100_indexer(
    const void * __restrict__ q,
    const char * __restrict__ k,
    const float * __restrict__ w,
    const std::conditional_t<bounded, int32_t, half> * __restrict__ m,
    float * __restrict__ dst,
    int nt,
    int nk,
    int sk,
    int sq,
    int sw,
    int sm,
    const int32_t * __restrict__ ids = nullptr) {
#if defined(TURING_MMA_AVAILABLE)
    using namespace ggml_cuda_mma;
    constexpr int stride  = 64;
    constexpr int s       = 36;
    constexpr int TILE    = 128;
    constexpr int threads = candidates ? 128 : 256;
    constexpr int T       = threads / TILE;
    constexpr int R       = TILE / 32;
    constexpr int KROWS = TILE, QROWS = T * 32;
    const int     tbase = blockIdx.y * T, kbase = blockIdx.x * TILE;
    const int     lane = threadIdx.x, warp = threadIdx.y;
    const int     tid = warp * 32 + lane;
    const int     t   = tbase + warp / R;
    const int     r0  = (warp % R) * 32;
    // For the second stage score only the 2048 blocks of eight keys that
    // survived the first stage. A compact output requires sorted block
    // IDs so the following top-k keeps the original tie order.
    const int     xk  = kbase + r0 + lane;
    const int     ki  = candidates ? ids[t * 2048 + xk / 8] * 8 + xk % 8 : xk;

    const int     slot = compact ? xk : ki;
    const bool valid    = t < nt;
    const auto get_mask = [&]() {
        if constexpr (bounded) {
            return ki < m[t] ? 0.0f : -INFINITY;
        } else {
            return __half2float(m[t * sm + ki]);
        }
    };
    float mask = 0.0f;
    if constexpr (precast || skip_masked) {
        mask = valid ? get_mask() : -INFINITY;
        if (__syncthreads_and(mask == -INFINITY)) {
            if (valid) {
                dst[t * nk + slot] = -INFINITY;
            }
            return;
        }
    }

    __shared__ uint4 data[(QROWS + KROWS) * 16];
    half2 * const    qsm = reinterpret_cast<half2 *>(data);
    half2 * const    ksm = qsm + QROWS * stride;

#    pragma unroll
    for (int i = 0; i < KROWS * 16 / threads; ++i) {
        const int     id  = tid + i * threads;
        const int     row = id / 16, col = id % 16;
        const int     kr = candidates ? ids[tbase * 2048 + (kbase + row) / 8] * 8 + row % 8 : kbase + row;
        const uint4 * in = reinterpret_cast<const uint4 *>(k + kr * sk);
        *reinterpret_cast<uint4 *>(swizzle<stride>(ksm, id * 4, row)) = in[col];
    }

#    pragma unroll
    for (int i = 0; i < QROWS * 16 / threads; ++i) {
        const int id  = tid + i * threads;
        const int row = id / 16, col = id % 16;
        const int tx = min(tbase + row / 32, nt - 1);
        if constexpr (precast) {
            const uint4 * p = reinterpret_cast<const uint4 *>((const half *) q + tx * sq + (row % 32) * 128 + col * 8);
            *reinterpret_cast<uint4 *>(swizzle<stride>(qsm, id * 4, row)) = *p;
        } else {
            const float4 * src =
                reinterpret_cast<const float4 *>(static_cast<const float *>(q) + tx * sq + (row % 32) * 128 + col * 8);
            const float4 a = src[0], b = src[1];
            const half2  v[4] = { __floats2half2_rn(a.x, a.y), __floats2half2_rn(a.z, a.w), __floats2half2_rn(b.x, b.y),
                                  __floats2half2_rn(b.z, b.w) };
            ggml_cuda_memcpy_1<16>(swizzle<stride>(qsm, id * 4, row), v);
        }
    }
    __syncthreads();

    tile<16, 16, float> acc[2][2];
#    pragma unroll
    for (int x = 0; x < 8; ++x) {
        tile<16, 8, half2> qa[2], kb[2];
#    pragma unroll
        for (int j = 0; j < 2; ++j) {
            load_ldmatrix_swizzled<stride>(qa[j], qsm, ((warp / R) * 32 + j * 16) * stride + x * 8);
            load_ldmatrix_swizzled<stride>(kb[j], ksm, (r0 + j * 16) * stride + x * 8);
        }
#    pragma unroll
        for (int a = 0; a < 2; ++a) {
#    pragma unroll
            for (int b = 0; b < 2; ++b) {
                mma(acc[a][b], kb[b], qa[a]);
            }
        }
    }
    __syncthreads();
    if (t >= nt) {
        return;
    }
    float * tile_buf = reinterpret_cast<float *>(data) + warp * 32 * s;
#    pragma unroll
    for (int a = 0; a < 2; ++a) {
#    pragma unroll
        for (int b = 0; b < 2; ++b) {
#    pragma unroll
            for (int i = 0; i < 8; i++) {
                const int head           = a * 16 + acc[a][b].get_j(i);
                const int key            = b * 16 + acc[a][b].get_i(i);
                tile_buf[head * s + key] = acc[a][b].x[i];
            }
        }
    }
    __syncwarp();
    float score = 0.0f;
#    pragma unroll
    for (int j = 0; j < 2; ++j) {
        float v = 0.0f;
#    pragma unroll
        for (int l = 0; l < 16; ++l) {
            const int   h = j * 16 + l;
            const float a = tile_buf[h * s + lane];
            v += (a > 0.0f ? a : 0.0f) * w[t * sw + h];
        }
        score += v;
    }
    if constexpr (!precast && !skip_masked) {
        mask = get_mask();
    }
    dst[t * nk + slot] = score + mask;
#else
    GGML_UNUSED_VARS(q, k, w, m, dst, nt, nk, sk, sq, sw, sm, ids);
    NO_DEVICE_CODE;
#endif
}

static __global__ void h100_indexer_init(float4 * dst, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
    }
}
