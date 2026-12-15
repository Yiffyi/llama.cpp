#pragma once

#include <atomic>
#include <vector>

// One 128-thread block sorts the 512 row IDs of a query. Intra-warp
// exchanges use XOR shuffles. Alternate two shared arrays so a warp
// cannot overwrite values still being read from the preceding pass.
// Equal IDs select the same row, so no tie-breaking permutation is needed.
static __global__ void h100_sort_512(const int32_t * input, int32_t * out) {
    constexpr int      n = 128;
    __shared__ int     tile[2][512];
    const unsigned int lane  = threadIdx.x;
    const int          begin = blockIdx.x * 512;
    constexpr int      j     = 512 / n;
    int                v[j];
#pragma unroll
    for (int r = 0; r < j; r++) {
        v[r] = input[begin + n * r + lane];
    }
    int bank = 0;
#pragma unroll
    for (int size = 2; size <= 512; size *= 2) {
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
    return x && x->type == GGML_TYPE_I32 && x->ne[0] == 512 && ggml_is_matrix(x) && ggml_is_contiguous(x) &&
           op->type == GGML_TYPE_I32 && ggml_are_same_shape(x, op) && ggml_is_contiguous(op) &&
           (!reference ||
            (reference->type == GGML_TYPE_I32 && ggml_are_same_shape(reference, op) && ggml_is_contiguous(reference)));
}

static void h100_sort_forward(ggml_backend_cuda_context & ctx, ggml_tensor * op) {
    cudaStream_t stream = ctx.stream();
    h100_sort_512<<<op->ne[1], 128, 0, stream>>>((const int32_t *) op->src[0]->data, (int32_t *) op->data);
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
