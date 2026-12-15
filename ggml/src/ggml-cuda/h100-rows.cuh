#pragma once

#include <atomic>
#include <type_traits>
#include <vector>

// The whole table fits a single top-k. Generate ascending row IDs on
// each rank, without a floating point range or a host-side cast.
static __global__ void h100_dsv41_all(int32_t * out) {
    out[blockIdx.x * 512 + threadIdx.x] = threadIdx.x;
}

static bool h100_all_supported(const ggml_tensor * op) {
    return op->type == GGML_TYPE_I32 && op->ne[0] == 512 && op->ne[2] == 1 && op->ne[3] == 1 && ggml_is_contiguous(op);
}

static void h100_all_forward(ggml_backend_cuda_context & ctx, ggml_tensor * op) {
    h100_dsv41_all<<<op->ne[1], 512, 0, ctx.stream()>>>((int32_t *) op->data);
}

// One block per query; compact the raw window and the already sorted top-k
// list in key order. The last padding lane carries the valid length, which
// is also a valid row index. It is always masked before attention.
template <bool bounds>
static __global__ void h100_dsv41_rows(const uint16_t * raw,
                                       const uint16_t * comp,
                                       const int32_t *  sel,
                                       int32_t *        dst,
                                       int              nr,
                                       int              nc,
                                       int              raw_stride,
                                       int              comp_stride) {
    const int      t    = blockIdx.x;
    const unsigned i    = threadIdx.x;
    const int      warp = i / 32, lane = i % 32;
    __shared__ int offset[9];
    dst += t * 768;
    sel += t * 512;
    raw += t * raw_stride;
    int end = nc;
    if constexpr (bounds) {
        end = reinterpret_cast<const int32_t *>(comp)[t];
    } else {
        comp += t * comp_stride;
    }
    for (int k = i; k < 768; k += 256) {
        dst[k] = 0;
    }
    if (i == 0) {
        offset[8] = 0;
    }
    __syncthreads();
    for (int start = 0; start < nr + 512; start += 256) {
        const int      pos      = start + i;
        const int      idx      = (pos >= nr && pos < nr + 512) ? sel[pos - nr] : -1;
        const bool     visible  = pos < nr ? raw[pos] != 0xfc00 :
                                             (idx >= 0 && idx < end && (bounds || comp[idx] != 0xfc00) &&
                                              (pos == nr || sel[pos - nr - 1] != idx));
        const unsigned bits     = __ballot_sync(0xffffffff, visible);
        const int      n_before = __popc(bits & ((1u << lane) - 1));
        if (lane == 0) {
            offset[warp] = __popc(bits);
        }
        __syncthreads();
        if (i < 8) {
            const int n      = offset[i];
            int       prefix = n;
#pragma unroll
            for (int j = 1; j < 8; j *= 2) {
                const int v = __shfl_up_sync(255, prefix, j, 8);
                if (i >= j) {
                    prefix += v;
                }
            }
            prefix += offset[8];
            __syncwarp(255);
            if (i == 7) {
                offset[8] = prefix;
            }
            offset[i] = prefix - n;
        }
        __syncthreads();
        if (visible) {
            const int dest = offset[warp] + n_before;
            if (dest < 640) {
                dst[dest] = pos < nr ? pos : nr + idx;
            } else {
                __trap();
            }
        }
        __syncthreads();
    }
    if (i == 0) {
        dst[767] = offset[8];
    }
}

template <bool bounds>
static __global__ void h100_dsv41_rows_mask(const uint16_t * raw,
                                            const uint16_t * comp,
                                            const int32_t *  rows,
                                            uint16_t *       mask,
                                            int              nr,
                                            int              raw_stride,
                                            int              comp_stride) {
    const int t       = blockIdx.y;
    const int i       = blockIdx.x * blockDim.x + threadIdx.x;
    const int pos     = rows[t * 768 + i];
    mask[t * 768 + i] = i >= rows[t * 768 + 767] ? 0xfc00 :
                        pos < nr                 ? raw[t * raw_stride + pos] :
                        bounds                   ? 0 :
                                                   comp[t * comp_stride + pos - nr];
}

// Convert the strided combined [key, index] cache and the raw window to
// one shared F16 backing array without an intermediate contiguous copy.
static __global__ void h100_dsv41_pack(const char * raw,
                                       const char * comp,
                                       uint4 *      dst,
                                       int          nr,
                                       int          raw_stride,
                                       int          comp_stride) {
    const int    r            = blockIdx.x;
    const char * src          = r < nr ? raw + r * raw_stride : comp + (r - nr) * comp_stride;
    dst[64 * r + threadIdx.x] = reinterpret_cast<const uint4 *>(src)[threadIdx.x];
}

// A short verification reads only the keys present in its row lists.
// The masked padding indices are also in range.
static __global__ void h100_dsv41_select(const char *    raw,
                                         const char *    comp,
                                         const int32_t * ids,
                                         uint4 *         dst,
                                         int             nr,
                                         int             raw_stride,
                                         int             comp_stride) {
    const int    r                     = ids[blockIdx.x];
    const char * src                   = r < nr ? raw + r * raw_stride : comp + (r - nr) * comp_stride;
    dst[64 * blockIdx.x + threadIdx.x] = reinterpret_cast<const uint4 *>(src)[threadIdx.x];
}

static bool h100_rows_supported(const ggml_tensor * op) {
    const auto * r = op->src[0], *c = op->src[1], *s = op->src[2];
    const bool   bounds = c && c->type == GGML_TYPE_I32 && c->ne[0] == 1 && ggml_is_contiguous(c);
    const auto * ref    = op->src[3];
    return r && c && s && r->type == GGML_TYPE_F16 && (bounds || c->type == GGML_TYPE_F16) &&
           s->type == GGML_TYPE_I32 &&
           (!ref || (ref->type == op->type && ggml_are_same_shape(ref, op) && ggml_is_contiguous(ref))) &&
           ggml_is_contiguous(s) && ggml_is_contiguous(op) && r->ne[1] == s->ne[1] && c->ne[1] == s->ne[1] &&
           (bounds || r->ne[0] + c->ne[0] > 640) && op->ne[0] == 768 &&
           ((op->type == GGML_TYPE_I32 && s->ne[0] == 512 && op->ne[1] == s->ne[1]) ||
            (op->type == GGML_TYPE_F16 && s->ne[0] == 768 && op->ne[3] == s->ne[1]));
}

static void h100_rows_forward(ggml_backend_cuda_context & ctx, ggml_tensor * op) {
    const auto *r = op->src[0], *c = op->src[1], *s = op->src[2];
    const auto *raw = (const uint16_t *) r->data, *comp = (const uint16_t *) c->data;
    const auto  launch = [&](auto mode) {
        constexpr bool compact = decltype(mode)::value;
        if (op->type == GGML_TYPE_I32) {
            h100_dsv41_rows<compact><<<s->ne[1], 256, 0, ctx.stream()>>>(raw, comp, (const int32_t *) s->data,
                                                                         (int32_t *) op->data, r->ne[0], c->ne[0],
                                                                         r->nb[1] / 2, c->nb[1] / 2);
        } else {
            h100_dsv41_rows_mask<compact><<<dim3(3, s->ne[1]), 256, 0, ctx.stream()>>>(
                raw, comp, (const int32_t *) s->data, (uint16_t *) op->data, r->ne[0], r->nb[1] / 2, c->nb[1] / 2);
        }
    };
    if (c->type == GGML_TYPE_I32) {
        launch(std::true_type{});
    } else {
        launch(std::false_type{});
    }
    if (op->src[3]) {
        cudaStreamCaptureStatus capture;
        CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &capture));
        static std::atomic<int> checked{ 0 };
        if (capture == cudaStreamCaptureStatusNone && checked++ < 480) {
            std::vector<char> a(ggml_nbytes(op)), b(a.size());
            CUDA_CHECK(cudaMemcpyAsync(a.data(), op->data, a.size(), cudaMemcpyDeviceToHost, ctx.stream()));
            CUDA_CHECK(cudaMemcpyAsync(b.data(), op->src[3]->data, b.size(), cudaMemcpyDeviceToHost, ctx.stream()));
            CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
            GGML_ASSERT(a == b);
            GGML_LOG_INFO("H100BOUNDS identical: n=%d bytes=%zu\n", int(s->ne[1]), a.size());
        }
    }
}

static bool h100_pack_supported(const ggml_tensor * op) {
    const auto * r = op->src[0], *c = op->src[1];
    const auto * ids = op->src[2];
    if (ids) {
        if (op->ne[2] != 768 || ids->type != GGML_TYPE_I32 || ids->ne[0] != 768 || ids->ne[1] != op->ne[3] ||
            !ggml_is_contiguous(ids) || op->ne[3] > 32) {
            return false;
        }
    } else if (op->ne[3] != 1) {
        return false;
    }
    return r && c && r->type == GGML_TYPE_F16 && c->type == GGML_TYPE_F16 && op->type == GGML_TYPE_F16 &&
           r->ne[0] == 512 && c->ne[0] >= 512 && op->ne[0] == 512 && r->ne[1] == 1 && c->ne[1] == 1 && op->ne[1] == 1 &&
           r->ne[3] == 1 && c->ne[3] == 1 && op->ne[2] <= r->ne[2] + c->ne[2] && r->nb[2] % 16 == 0 &&
           c->nb[2] % 16 == 0 && ggml_is_contiguous(op);
}

static void h100_pack_forward(ggml_backend_cuda_context & ctx, ggml_tensor * op) {
    const auto *r = op->src[0], *c = op->src[1];
    if (const auto * ids = op->src[2]) {
        h100_dsv41_select<<<op->ne[2] * op->ne[3], 64, 0, ctx.stream()>>>(
            (const char *) r->data, (const char *) c->data, (const int32_t *) ids->data, (uint4 *) op->data, r->ne[2],
            r->nb[2], c->nb[2]);
        return;
    }
    h100_dsv41_pack<<<op->ne[2], 64, 0, ctx.stream()>>>((const char *) r->data, (const char *) c->data,
                                                        (uint4 *) op->data, r->ne[2], r->nb[2], c->nb[2]);
}
