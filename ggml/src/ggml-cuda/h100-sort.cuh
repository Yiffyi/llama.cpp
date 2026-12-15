#pragma once

#include <atomic>
#include <cfloat>
#include <vector>

// One CTA sorts 512 row IDs or 2048 candidate block IDs. Intra-warp
// exchanges use XOR shuffles. Alternate two shared arrays so a warp
// cannot overwrite values still being read from the preceding pass.
// Equal IDs select the same row, so no tie-breaking permutation is needed.
template <int K> static __global__ void h100_sort_ids(const int32_t * input, int32_t * out) {
    constexpr int      n = K / 4;
    __shared__ int     tile[2][K];
    const unsigned int lane  = threadIdx.x;
    const int          begin = blockIdx.x * K;
    constexpr int      j     = K / n;
    int                v[j];
#pragma unroll
    for (int r = 0; r < j; r++) {
        v[r] = input[begin + n * r + lane];
    }
    int bank = 0;
#pragma unroll
    for (int size = 2; size <= K; size *= 2) {
#pragma unroll
        for (int d = size / 2; d > 0; d /= 2) {
            int swap[j];
            if (d < 32) {
#pragma unroll
                for (int r = 0; r < j; r++) {
                    swap[r] = __shfl_xor_sync(0xffffffffu, v[r], d);
                }
            } else if (d < n) {
#pragma unroll
                for (int r = 0; r < j; r++) {
                    tile[bank][lane + n * r] = v[r];
                }
                __syncthreads();
#pragma unroll
                for (int r = 0; r < j; r++) {
                    swap[r] = tile[bank][(lane ^ d) + n * r];
                }
                bank = 1 - bank;
            } else {
#pragma unroll
                for (int r = 0; r < j; r++) {
                    swap[r] = v[r ^ (d / n)];
                }
            }
#pragma unroll
            for (int r = 0; r < j; r++) {
                const int  x    = lane + n * r;
                const bool high = bool(x & d) != bool(x & size);
                v[r]            = high ? max(v[r], swap[r]) : min(v[r], swap[r]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < j; r++) {
        out[begin + n * r + lane] = v[r];
    }
}

static bool h100_sort_supported(const ggml_tensor * op) {
    const auto * x         = op->src[0];
    const auto * reference = op->src[1];
    return x && x->type == GGML_TYPE_I32 && (x->ne[0] == 512 || x->ne[0] == 2048) && ggml_is_matrix(x) &&
           ggml_is_contiguous(x) && op->type == GGML_TYPE_I32 && ggml_are_same_shape(x, op) && ggml_is_contiguous(op) &&
           (!reference ||
            (reference->type == GGML_TYPE_I32 && ggml_are_same_shape(reference, op) && ggml_is_contiguous(reference)));
}

static void h100_sort_forward(ggml_backend_cuda_context & ctx, ggml_tensor * op) {
    cudaStream_t stream = ctx.stream();
    if (op->ne[0] == 2048) {
        h100_sort_ids<2048><<<op->ne[1], 512, 0, stream>>>((const int32_t *) op->src[0]->data, (int32_t *) op->data);
    } else {
        h100_sort_ids<512><<<op->ne[1], 128, 0, stream>>>((const int32_t *) op->src[0]->data, (int32_t *) op->data);
    }
    if (op->src[1]) {
        // The diagnostic graph feeds us the original argsort and gather.
        cudaStreamCaptureStatus status;
        CUDA_CHECK(cudaStreamIsCapturing(stream, &status));
        static std::atomic<int> checked{ 0 };
        if (status == cudaStreamCaptureStatusNone && checked++ < 480) {
            std::vector<int32_t> out(ggml_nelements(op)), reference(out.size());
            CUDA_CHECK(cudaMemcpyAsync(out.data(), op->data, ggml_nbytes(op), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(
                cudaMemcpyAsync(reference.data(), op->src[1]->data, ggml_nbytes(op), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            GGML_ASSERT(out == reference);
            GGML_LOG_INFO("H100SORT identical: n=%d ids=%zu\n", (int) op->ne[1], out.size());
        }
    }
}

// Convert each selected offset in a list of 2048 eight-key blocks back
// to its absolute compressed KV row. The block IDs are sorted before
// scoring so ties in the narrow score buffer have the original order.
static __global__ void h100_map_ids(const int32_t * local, const int32_t * blocks, int32_t * dst) {
    const int i = blockIdx.x * 512 + threadIdx.x;
    const int k = local[i];
    dst[i]      = 8 * blocks[blockIdx.x * 2048 + k / 8] + k % 8;
}

static bool h100_map_supported(const ggml_tensor * op) {
    const auto *local = op->src[0], *blocks = op->src[1], *ref = op->src[2];
    return op->type == GGML_TYPE_I32 && op->ne[0] == 512 && op->ne[1] <= 65535 && ggml_is_matrix(op) &&
           ggml_is_contiguous(op) && local && local->type == GGML_TYPE_I32 && ggml_are_same_shape(local, op) &&
           ggml_is_contiguous(local) && blocks && blocks->type == GGML_TYPE_I32 && blocks->ne[0] == 2048 &&
           blocks->ne[1] == op->ne[1] && ggml_is_matrix(blocks) && ggml_is_contiguous(blocks) &&
           (!ref || (ref->type == GGML_TYPE_I32 && ggml_are_same_shape(ref, op) && ggml_is_contiguous(ref)));
}

static __global__ void h100_map_check(const int32_t * a, const int32_t * b) {
    const int i = 512 * blockIdx.x + threadIdx.x;
    if (a[i] != b[i]) {
        __trap();
    }
}

static void h100_map_forward(ggml_backend_cuda_context & ctx, ggml_tensor * op) {
    const int rows = op->ne[1];
    auto *    out  = static_cast<int32_t *>(op->data);
    h100_map_ids<<<rows, 512, 0, ctx.stream()>>>(static_cast<const int32_t *>(op->src[0]->data),
                                                 static_cast<const int32_t *>(op->src[1]->data), out);
    if (op->src[2]) {
        ggml_cuda_pool_alloc<int32_t> a(ctx.pool(), rows * 512), b(ctx.pool(), rows * 512);
        h100_sort_ids<512><<<rows, 128, 0, ctx.stream()>>>(out, a.get());
        h100_sort_ids<512><<<rows, 128, 0, ctx.stream()>>>(static_cast<const int32_t *>(op->src[2]->data), b.get());
        h100_map_check<<<rows, 512, 0, ctx.stream()>>>(a.get(), b.get());
        static std::atomic<int> logged[2]{};
        if (logged[rows > 32]++ < 16) {
            GGML_LOG_INFO("H100MAP comparing 512 IDs per query, rows=%d\n", rows);
        }
    }
}

// Pool eight adjacent key scores and mark the most recent visible
// block. Match the reference pool's finite initial maximum even when
// all eight columns are masked.
static __global__ void h100_pool8(const float4 * __restrict__ scores,
                                  const int32_t * __restrict__ visible,
                                  float * __restrict__ dst,
                                  int width,
                                  const float * __restrict__ ref) {
    const int row = blockIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= width) {
        return;
    }
    const int    i   = row * width + col;
    const int    end = visible[row];
    const float4 a = scores[2 * i], b = scores[2 * i + 1];
    float        v = -FLT_MAX;
    v              = fmaxf(v, a.x);
    v              = fmaxf(v, a.y);
    v              = fmaxf(v, a.z);
    v              = fmaxf(v, a.w);
    v              = fmaxf(v, b.x);
    v              = fmaxf(v, b.y);
    v              = fmaxf(v, b.z);
    v              = fmaxf(v, b.w);
    v += end > 0 && col == (end - 1) / 8 ? 1e30f : 0.f;
    dst[i] = v;
    if (ref && __float_as_uint(ref[i]) != __float_as_uint(v)) {
        __trap();
    }
}

static bool h100_pool_supported(const ggml_tensor * op) {
    const auto *x = op->src[0], *vis = op->src[1], *ref = op->src[2];
    return x && vis && x->type == GGML_TYPE_F32 && vis->type == GGML_TYPE_I32 && ggml_is_contiguous(x) &&
           ggml_is_contiguous(vis) && op->type == GGML_TYPE_F32 && ggml_is_contiguous(op) &&
           ggml_nelements(x) <= INT32_MAX && x->ne[0] == op->ne[0] * 8 && ggml_nrows(x) == ggml_nrows(op) &&
           ggml_nelements(vis) == ggml_nrows(op) && ggml_nrows(op) <= 65535 &&
           (!ref || (ref->type == GGML_TYPE_F32 && ggml_are_same_shape(ref, op) && ggml_is_contiguous(ref)));
}

static void h100_pool_forward(ggml_backend_cuda_context & ctx, ggml_tensor * op) {
    const int    rows = ggml_nrows(op), cols = op->ne[0];
    const auto * x = static_cast<const float4 *>(op->src[0]->data);
    GGML_ASSERT((uintptr_t(x) & 15) == 0);
    const auto * ref = op->src[2] ? static_cast<const float *>(op->src[2]->data) : nullptr;
    h100_pool8<<<dim3((cols + 255) / 256, rows), 256, 0, ctx.stream()>>>(
        x, static_cast<const int32_t *>(op->src[1]->data), static_cast<float *>(op->data), cols, ref);
}
