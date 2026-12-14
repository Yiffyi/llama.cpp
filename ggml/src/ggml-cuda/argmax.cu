#include "argmax.cuh"
#include "common.cuh"
#include "sum.cuh"

#include <algorithm>
#include <atomic>
#include <cstdint>

// The DSpark chain executes several dependent argmax operations on the full
// vocabulary. Split the scan over 16 groups of 1024 lanes. Merge the chunks
// for each lane in their original order before the unchanged XOR reduction.
// This preserves the original tie breaking, including all -inf and NaN input.
struct alignas(8) h100_candidate {
    float   value;
    int32_t column;
};

static __global__ void h100_argmax_partial(const float * x, h100_candidate * out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    x += blockIdx.y * 129280;
    const int start = (i / 1024) * 8192 + i % 1024;
    float     best  = -INFINITY;
    int       arg   = -1;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int pos = start + 1024 * j;
        if (pos < 129280) {
            const float v = x[pos];
            if (v > best || (arg < 0 && v == best)) {
                best = v;
                arg  = pos;
            }
        }
    }
    out[blockIdx.y * 16384 + i] = { best, arg };
}

template <bool partial = false>
static __global__ void argmax_f32(const float * __restrict__ x,
                                  int32_t * __restrict__ dst,
                                  const int64_t ncols,
                                  const h100_candidate * __restrict__ temp = nullptr) {
    const int64_t row = blockIdx.x;

    float         maxval = -INFINITY;
    int           argmax = -1;
    const float * rowx   = x + row * ncols;

    if constexpr (partial) {
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            h100_candidate v = temp[row * 16384 + j * 1024 + threadIdx.x];
            if (v.value > maxval || (argmax < 0 && v.value == maxval)) {
                maxval = v.value;
                argmax = v.column;
            }
        }
    } else {
        for (int32_t col = threadIdx.x; col < ncols; col += blockDim.x) {
            const float val = rowx[col];
            if (val > maxval || (argmax < 0 && val == maxval)) {
                maxval = val;
                argmax = col;
            }
        }
    }

#pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        const float val = ggml_cuda_shfl_xor(maxval, offset, WARP_SIZE);
        const int   col = ggml_cuda_shfl_xor(argmax, offset, WARP_SIZE);
        if (val > maxval) {
            maxval = val;
            argmax = col;
        }
    }

    const int n_warps = blockDim.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    const int warp_id = threadIdx.x / WARP_SIZE;
    if (n_warps > 1) {
        constexpr int    max_warps = 1024 / WARP_SIZE;
        __shared__ float shared_maxval[max_warps];
        __shared__ int   shared_argmax[max_warps];
        if (lane_id == 0) {
            shared_maxval[warp_id] = maxval;
            shared_argmax[warp_id] = argmax;
        }

        __syncthreads();

        if (warp_id == 0) {
            if (lane_id < n_warps) {
                maxval = shared_maxval[lane_id];
                argmax = shared_argmax[lane_id];
            }
#pragma unroll
            for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
                const float val = ggml_cuda_shfl_xor(maxval, offset, WARP_SIZE);
                const int   col = ggml_cuda_shfl_xor(argmax, offset, WARP_SIZE);
                if (val > maxval) {
                    maxval = val;
                    argmax = col;
                }
            }
        }
    }

    if (warp_id == 0 && lane_id == 0) {
        dst[row] = argmax;
    }
}

void ggml_cuda_argmax(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_I32);

    GGML_ASSERT(ggml_is_contiguous(src0));

    const int64_t ne00  = src0->ne[0];
    const int64_t nrows = ggml_nrows(src0);

    const float * src0_d = (const float *) src0->data;
    int32_t *     dst_d  = (int32_t *) dst->data;

    cudaStream_t stream = ctx.stream();

    const int64_t num_blocks  = nrows;
    const int64_t num_threads = std::min<int64_t>(1024, (ne00 + WARP_SIZE - 1) / WARP_SIZE * WARP_SIZE);
    const dim3    blocks_dim(num_threads, 1, 1);
    const dim3    blocks_num(num_blocks, 1, 1);

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    static const int mode = [] {
        const char * v = getenv("H100_DRAFT_HEAD");
        return v ? atoi(v) : 0;
    }();
    if (mode && ne00 == 129280 && nrows > 0 && nrows <= 8 &&
        ggml_cuda_info().devices[ctx.device].cc == GGML_CUDA_CC_HOPPER) {
        ggml_cuda_pool_alloc<h100_candidate> tmp(ctx.pool(), nrows * 16384);
        h100_argmax_partial<<<dim3(64, nrows), 256, 0, stream>>>(src0_d, tmp.get());
        argmax_f32<true><<<blocks_num, blocks_dim, 0, stream>>>(src0_d, dst_d, ne00, tmp.get());
        cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
        if (mode == 2) {
            CUDA_CHECK(cudaStreamIsCapturing(stream, &capture));
        }
        static std::atomic<int> checked{ 0 };
        if (mode == 2 && capture == cudaStreamCaptureStatusNone && checked++ < 128) {
            ggml_cuda_pool_alloc<int32_t> ref(ctx.pool(), nrows);
            argmax_f32<false><<<blocks_num, blocks_dim, 0, stream>>>(src0_d, ref.get(), ne00);
            int32_t a[8], b[8];
            CUDA_CHECK(cudaMemcpyAsync(a, ref.get(), nrows * 4, cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaMemcpyAsync(b, dst_d, nrows * 4, cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            GGML_ASSERT(memcmp(a, b, nrows * 4) == 0);
            GGML_LOG_INFO("H100ARGMAX identical: %lld rows\n", (long long) nrows);
        }
        return;
    }
#endif
    argmax_f32<false><<<blocks_num, blocks_dim, 0, stream>>>(src0_d, dst_d, ne00);
}
