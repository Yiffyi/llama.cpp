#pragma once
#include "fusion.cuh"

#include <atomic>

// One CTA computes the three current HC branches, while all remaining
// CTAs collapse the *previous* pre weights against the current residual.
// There is no intra-kernel producer/consumer relationship.
static __global__ void h100_hc_step(const float * mixes,
                                    const float * scale,
                                    const float * base,
                                    float *       post,
                                    float *       comb,
                                    float *       pre,
                                    int           nt,
                                    float         eps,
                                    int           iters,
                                    float         post_s,
                                    float         post_b,
                                    float         pre_s,
                                    float         pre_b,
                                    const float * residual,
                                    const float * prev,
                                    float *       collapsed,
                                    float         factor) {
    if (blockIdx.x == 0) {
        const int group = threadIdx.x / 32;
        const int idx   = threadIdx.x % 32;
        if (group == 0 && idx < nt) {
            dsv4_hc_comb_row(mixes, scale, base, comb, idx, 1, 24, 1, 1, 1, 4, 16, eps, iters);
        } else if ((group == 1 || group == 2) && idx < 4 * nt) {
            const int   t  = idx / 4;
            const int   ic = (group - 1) * 4 + idx % 4;
            const float v  = mixes[t * 24 + ic] * scale[group - 1] + base[ic];
            if (group == 1) {
                pre[idx] = pre_s / (1.0f + expf(-v)) + pre_b;
            } else {
                post[idx] = post_s / (1.0f + expf(-v)) + post_b;
            }
        }
        return;
    }
    const int r   = (blockIdx.x - 1) * blockDim.x + threadIdx.x;
    const int t   = r / 5120;
    float     sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; i++) {
        sum += residual[r + 5120 * (3 * t + i)] * prev[t * 4 + i];
    }
    collapsed[r] = factor * sum;
}

bool ggml_cuda_h100_hc(ggml_backend_cuda_context & ctx,
                       const ggml_cuda_hc_args &   post,
                       ggml_tensor *               comb,
                       const ggml_cuda_hc_args &   pre,
                       ggml_tensor *               collapse) {
    if (ggml_cuda_info().devices[ctx.device].cc != GGML_CUDA_CC_HOPPER) {
        return false;
    }
    const auto * mixes = comb->src[0];
    const auto * scale = comb->src[1];
    const auto * base  = comb->src[2];
    const int    nt    = mixes->ne[1];
    auto         fp32  = [](const ggml_tensor * t) {
        return t->type == GGML_TYPE_F32 && ggml_is_contiguous(t);
    };
    if (nt < 1 || nt > 8 || !fp32(mixes) || !fp32(scale) || !fp32(base) || !fp32(comb) || mixes->ne[0] != 24 ||
        scale->ne[0] < 3 || base->ne[0] != 24 || ggml_nelements(comb) != 16 * nt) {
        return false;
    }
    auto * x       = (const float *) mixes->data;
    auto * s       = (const float *) scale->data;
    auto * b       = (const float *) base->data;
    auto   matches = [&](const ggml_cuda_hc_args & a, int n) {
        return a.x->data == x + 4 * n && a.x->ne[0] == 4 && a.x->ne[1] == nt && a.x->nb[1] == 24 * sizeof(float) &&
               a.scale->data == s + n && a.base->data == b + 4 * n && fp32(a.dst);
    };
    if (!matches(pre, 0) || !matches(post, 1)) {
        return false;
    }
    const ggml_tensor * residual = collapse ? collapse->src[0] : nullptr;
    const ggml_tensor * prev     = collapse ? collapse->src[1] : nullptr;
    if (collapse && (!fp32(residual) || !fp32(prev) || !fp32(collapse) || residual->ne[0] != 5120 ||
                     residual->ne[1] != 4 || residual->ne[2] != nt || ggml_nelements(prev) != 4 * nt ||
                     ggml_nelements(collapse) != 5120 * nt || ggml_get_op_params_i32(collapse, 1) != 0)) {
        return false;
    }
    const ggml_tensor * outputs[] = { post.dst, comb, pre.dst, collapse };
    const ggml_tensor * inputs[]  = { mixes, scale, base, residual, prev };
    for (int i = 0; i < (collapse ? 4 : 3); i++) {
        for (const auto * in : inputs) {
            if (in && ggml_cuda_tensors_overlap(in, outputs[i])) {
                return false;
            }
        }
        for (int j = 0; j < i; j++) {
            if (ggml_cuda_tensors_overlap(outputs[i], outputs[j])) {
                return false;
            }
        }
    }
    static const int mode = [] {
        const char * v = getenv("H100_HC");
        return v ? atoi(v) : 0;
    }();
    cudaStream_t            stream  = ctx.stream();
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    if (mode == 2) {
        CUDA_CHECK(cudaStreamIsCapturing(stream, &capture));
    }
    static std::atomic<int>     checked{ 0 };
    const bool                  check  = mode == 2 && capture == cudaStreamCaptureStatusNone && checked++ < 640;
    float *                     out[4] = {};
    ggml_cuda_pool_alloc<float> tmp(ctx.pool());
    if (check) {
        tmp.alloc(nt * (24 + (collapse ? 5120 : 0)));
        out[0] = tmp.get();
        out[1] = tmp.get() + 4 * nt;
        out[2] = tmp.get() + 20 * nt;
        if (collapse) {
            out[3] = tmp.get() + 24 * nt;
        }
    } else {
        for (int i = 0; i < (collapse ? 4 : 3); i++) {
            out[i] = (float *) outputs[i]->data;
        }
    }
    h100_hc_step<<<1 + (collapse ? nt * 20 : 0), 256, 0, stream>>>(
        x, s, b, out[0], out[1], out[2], nt, ggml_get_op_params_f32(comb, 0), ggml_get_op_params_i32(comb, 1),
        ggml_get_op_params_f32(post.dst, 0), ggml_get_op_params_f32(post.dst, 1), ggml_get_op_params_f32(pre.dst, 0),
        ggml_get_op_params_f32(pre.dst, 1), residual ? (const float *) residual->data : nullptr,
        prev ? (const float *) prev->data : nullptr, out[3], collapse ? ggml_get_op_params_f32(collapse, 0) : 0.0f);
    if (check) {
        ggml_cuda_op_dsv4_hc_weights(ctx, post.x, post.scale, post.base, post.dst);
        ggml_cuda_op_dsv4_hc_comb(ctx, comb);
        ggml_cuda_op_dsv4_hc_weights(ctx, pre.x, pre.scale, pre.base, pre.dst);
        if (collapse) {
            ggml_cuda_op_dsv4_hc_pre(ctx, collapse);
        }
        size_t total = 0;
        for (int i = 0; i < (collapse ? 4 : 3); i++) {
            size_t             ne = ggml_nelements(outputs[i]);
            std::vector<float> a(ne), b(ne);
            CUDA_CHECK(cudaMemcpyAsync(a.data(), outputs[i]->data, ne * 4, cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaMemcpyAsync(b.data(), out[i], ne * 4, cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            if (memcmp(a.data(), b.data(), ne * 4) != 0) {
                GGML_ABORT("HC output %d differs", i);
            }
            total += ne;
        }
        GGML_LOG_INFO("H100HC identical: %zu values\n", total);
    }
    return true;
}
