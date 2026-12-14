#pragma once
#include "h100-verify.cuh"
#include "mma.cuh"

#include <atomic>

// The cuBLAS TF32 path for [24, 20480] x [6, 20480] on SM90 splits K
// into 80 consecutive 256-element ranges. Compute two overlapping 16-row
// tiles, discard the duplicate rows, and reduce in the same order.
static __global__ void h100_mix_projection(const float * x, const float * y, float * tmp, int tokens) {
#if defined(AMPERE_MMA_AVAILABLE) && __CUDA_ARCH__ >= 900
    using namespace ggml_cuda_mma;
    constexpr int      DEPTH = 1, COUNT = 6, stride_x = 20480, stride_y = 20480;
    const int          group = threadIdx.x / 4;
    const int          lane  = threadIdx.x % 4;
    const int          row   = 8 * blockIdx.x + group;
    const int          part  = blockIdx.y;
    const int          r0    = threadIdx.x / 8;
    const int          k0    = 4 * (threadIdx.x % 8);
    __shared__ float   buff[COUNT * DEPTH * 24 * 36];
    tile<16, 8, float> d;
#    pragma unroll
    for (int group_id = 0; group_id < 8 / DEPTH + COUNT - 1; group_id++) {
        if (group_id < 8 / DEPTH) {
#    pragma unroll
            for (int p = 0; p < DEPTH; p++) {
                const int base = (group_id * DEPTH + p) * 32 + 256 * part + k0;
#    pragma unroll
                for (int r = 0; r < 6; r++) {
                    const int     t   = r0 + 4 * (r - 4);
                    const float * src = r < 4 ? x + (8 * blockIdx.x + r0 + 4 * r) * stride_x + base :
                                                y + (t < tokens ? t : 0) * stride_y + base;
                    float *       dst = buff + (((group_id % COUNT) * DEPTH + p) * 24 + r0 + 4 * r) * 36 + k0;
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"((int) __cvta_generic_to_shared(dst)),
                                 "l"(src)
                                 : "memory");
                }
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
        if (group_id < COUNT - 1) {
            continue;
        }
        asm volatile("cp.async.wait_group %0;" ::"n"(COUNT - 1) : "memory");
        __syncwarp();
        float * base_buff = buff + ((group_id - COUNT + 1) % COUNT) * DEPTH * 24 * 36;
#    pragma unroll
        for (int p = 0; p < DEPTH; p++) {
#    pragma unroll
            for (int k = 0; k < 32; k += 8) {
                tile<16, 8, float> a;
                tile<8, 8, float>  b;
                load_ldmatrix(a, base_buff + p * 24 * 36 + k, 36);
                load_ldmatrix(b, base_buff + (p * 24 + 16) * 36 + k, 36);
#    pragma unroll
                for (int i = 0; i < 4; i++) {
                    uint32_t v;
                    asm("cvt.rn.tf32.f32 %0, %1;" : "=r"(v) : "f"(a.x[i]));
                    a.x[i] = __uint_as_float(v);
                }
#    pragma unroll
                for (int i = 0; i < 2; i++) {
                    uint32_t v;
                    asm("cvt.rn.tf32.f32 %0, %1;" : "=r"(v) : "f"(b.x[i]));
                    b.x[i] = __uint_as_float(v);
                }
                mma(d, a, b);
            }
        }
        __syncwarp();
    }
#    pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int col = 2 * lane + j % 2;
        if (!blockIdx.x || j >= 2) {
            tmp[(part * 8 + col) * 24 + row + (j / 2) * 8] = d.x[j];
        }
    }
#endif
}

static __global__ void h100_mix_reduce(const float * partial, float * dst) {
    const int idx = 24 * blockIdx.x + threadIdx.x;
    if (threadIdx.x >= 24) {
        return;
    }
    float s = 0.0f;
#pragma unroll
    for (int i = 0; i < 80; i++) {
        s += partial[8 * 24 * i + idx];
    }
    dst[idx] = s;
}

static bool ggml_cuda_h100_mix_projection(ggml_backend_cuda_context & ctx,
                                          const ggml_tensor *         x,
                                          const ggml_tensor *         y,
                                          ggml_tensor *               dst) {
    static const int mode = [] {
        const char * v = getenv("H100_MIX");
        return v && !getenv("NVIDIA_TF32_OVERRIDE") ? atoi(v) : 0;
    }();
    if (!mode || ggml_cuda_highest_compiled_arch(GGML_CUDA_CC_HOPPER) < GGML_CUDA_CC_HOPPER ||
        x->type != GGML_TYPE_F32 || y->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || x->ne[0] != 20480 ||
        x->ne[1] != 24 || y->ne[0] != 20480 || !h100_verify_width(y->ne[1]) || dst->ne[0] != 24 ||
        dst->ne[1] != y->ne[1] || !ggml_is_matrix(x) || !ggml_is_matrix(y) || !ggml_is_matrix(dst) ||
        !ggml_is_contiguous(x) || !ggml_is_contiguous(y) || !ggml_is_contiguous(dst) ||
        ((uintptr_t(x->data) | uintptr_t(y->data)) & 15) || ggml_get_src_scale(dst, 0) || ggml_get_src_scale(dst, 1) ||
        ggml_cuda_info().devices[ggml_cuda_get_device()].cc != GGML_CUDA_CC_HOPPER) {
        return false;
    }
    cudaStream_t            stream  = ctx.stream();
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    if (mode == 2) {
        CUDA_CHECK(cudaStreamIsCapturing(stream, &capture));
    }
    static std::atomic<int>     checked{ 0 };
    const bool                  check = mode == 2 && capture == cudaStreamCaptureStatusNone && checked++ < 640;
    ggml_cuda_pool_alloc<float> tmp(ctx.pool(), 80 * 8 * 24);
    const auto *                a = (const float *) x->data;
    const auto *                b = (const float *) y->data;
    auto *                      d = (float *) dst->data;
    h100_mix_projection<<<dim3(2, 80), 32, 0, stream>>>(a, b, tmp.get(), y->ne[1]);
    h100_mix_reduce<<<y->ne[1], 32, 0, stream>>>(tmp.get(), d);
    if (check) {
        const float alpha = 1.0f, beta = 0.0f;
        float       out[144], ref[144];
        CUDA_CHECK(cudaMemcpyAsync(out, d, ggml_nbytes(dst), cudaMemcpyDeviceToHost, stream));
        CUBLAS_CHECK(cublasSgemm(ctx.cublas_handle(), CUBLAS_OP_T, CUBLAS_OP_N, 24, (int) y->ne[1], 20480, &alpha, a,
                                 20480, b, 20480, &beta, d, 24));
        CUDA_CHECK(cudaMemcpyAsync(ref, d, ggml_nbytes(dst), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        GGML_ASSERT(memcmp(out, ref, ggml_nbytes(dst)) == 0);
        GGML_LOG_INFO("H100 MIX identical: %d values\n", int(24 * y->ne[1]));
    }
    return true;
}
