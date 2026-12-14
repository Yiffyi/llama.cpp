#pragma once
#include <atomic>

// CUDA host buffers allocated by cudaMallocHost are addressable by each
// SM90 GPU with unified addressing. Each grid reads its own destinations.
// The scheduler synchronizes every rank before reusing the staging buffer.
struct h100_input_rows {
    char *   dst[64];
    uint32_t start[64];
    uint32_t bytes[64];
};

static __global__ void h100_input_copy(const h100_input_rows tab, const char * __restrict__ base) {
    const unsigned j   = blockIdx.y;
    const unsigned off = (threadIdx.x + blockIdx.x * blockDim.x) * 16;
    const unsigned len = tab.bytes[j];
    if (off >= len) {
        return;
    }
    const char * in  = base + tab.start[j] + off;
    char *       out = tab.dst[j] + off;
    if (off + 16 <= len) {
        *(int4 *) out = *(const int4 *) in;
    } else {
        for (unsigned k = 0; k < len - off; ++k) {
            out[k] = in[k];
        }
    }
}

static bool ggml_backend_cuda_input_pack(ggml_backend_t *      ranks,
                                         int                   n,
                                         ggml_tensor * const * src,
                                         ggml_tensor * const * dst,
                                         void *                staging,
                                         size_t                capacity) {
    static const int mode = [] {
        const char * v = getenv("H100_INPUT_PACK");
        return v ? atoi(v) : 0;
    }();
    if (!mode || n < 4 || n > 64 || !staging || (uintptr_t(staging) & 15)) {
        return false;
    }
    h100_input_rows rows[4] = {};
    auto *          base    = (char *) staging;
    size_t          bytes   = 0;
    size_t          largest = 0;
    for (int i = 0; i < n; ++i) {
        const size_t nb = ggml_nbytes(src[i]);
        if (!nb || nb > 256 * 1024 || bytes + nb > capacity || !src[i]->data) {
            return false;
        }
        rows[0].start[i] = bytes;
        rows[0].bytes[i] = nb;
        largest          = std::max(largest, nb);
        bytes += GGML_PAD(nb, 16);
    }
    for (int j = 0; j < 4; ++j) {
        auto * ctx = (ggml_backend_cuda_context *) ranks[j]->context;
        if (ggml_cuda_info().devices[ctx->device].cc != GGML_CUDA_CC_HOPPER) {
            return false;
        }
        for (int i = 0; i < n; ++i) {
            const auto * t = dst[j * n + i];
            if (!t || !t->buffer || !t->data || (uintptr_t(t->data) & 15) || !ggml_is_contiguous(t) ||
                ggml_nbytes(t) != rows[0].bytes[i] ||
                ggml_backend_buffer_get_type(t->buffer) != ggml_backend_cuda_buffer_type(ctx->device)) {
                return false;
            }
            const auto p = uintptr_t(t->data);
            for (int k = 0; k < i; ++k) {
                const auto q = uintptr_t(rows[j].dst[k]);
                if (p < q + rows[0].bytes[k] && q < p + rows[0].bytes[i]) {
                    return false;
                }
            }
            rows[j].dst[i]   = (char *) t->data;
            rows[j].start[i] = rows[0].start[i];
            rows[j].bytes[i] = rows[0].bytes[i];
        }
    }
    for (int i = 0; i < n; ++i) {
        memcpy(base + rows[0].start[i], src[i]->data, rows[0].bytes[i]);
    }
    static std::atomic<int> checks{ 0 };
    const bool              check = mode == 2 && checks++ < 32;
    for (int j = 0; j < 4; ++j) {
        auto * ctx = (ggml_backend_cuda_context *) ranks[j]->context;
        ggml_cuda_set_device(ctx->device);
        h100_input_copy<<<dim3((largest + 4095) / 4096, n), 256, 0, ctx->stream()>>>(rows[j], base);
        CUDA_CHECK(cudaGetLastError());
        if (check) {
            std::vector<char> test(largest);
            for (int i = 0; i < n; ++i) {
                const auto nb = rows[j].bytes[i];
                CUDA_CHECK(cudaMemcpyAsync(test.data(), rows[j].dst[i], nb, cudaMemcpyDeviceToHost, ctx->stream()));
                CUDA_CHECK(cudaStreamSynchronize(ctx->stream()));
                GGML_ASSERT(memcmp(test.data(), src[i]->data, nb) == 0);
            }
        }
    }
    if (check) {
        GGML_LOG_INFO("H100INPUT identical: n=%d padded=%zu ranks=4\n", n, bytes);
    }
    return true;
}

// Store each feature in its original batch row. Most microbatches form
// one consecutive run. Keep arbitrary reordering valid for interleaved
// sessions, including unaligned prompt tails.
static void ggml_backend_cuda_write_features(ggml_backend_t      backend,
                                             const ggml_tensor * src,
                                             ggml_tensor *       dst,
                                             const int32_t *     rows,
                                             size_t              n,
                                             size_t              offset) {
    auto * ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_cuda_set_device(ctx->device);
    const size_t width = ggml_nbytes(src) / n;
    GGML_ASSERT(src->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 && width * n == ggml_nbytes(src) &&
                offset + width <= dst->nb[1] && ggml_is_contiguous(dst) &&
                ggml_backend_buffer_get_type(dst->buffer) == ggml_backend_cuda_buffer_type(ctx->device));
    for (size_t i = 0; i < n;) {
        if (rows[i] == -1) {
            ++i;
            continue;
        }
        size_t end = i + 1;
        while (end < n && int64_t(rows[end]) == int64_t(rows[end - 1]) + 1) {
            ++end;
        }
        GGML_ASSERT(rows[i] >= 0 && rows[end - 1] < dst->ne[1]);
        CUDA_CHECK(cudaMemcpy2DAsync((char *) dst->data + dst->nb[1] * rows[i] + offset, dst->nb[1],
                                     (const char *) src->data + width * i, width, width, end - i,
                                     cudaMemcpyDeviceToDevice, ctx->stream()));
        i = end;
    }
}
