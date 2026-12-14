#pragma once
#include "fusion.cuh"
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

// Each post mix uses all four residual channels. Form the four output
// channels together with a single load of each input. The inner loop
// has the same FMA order as the general kernel.
template <int V>
static __global__ void h100_post(const float * __restrict__ x,
                                 const float * residual,
                                 const float * __restrict__ post,
                                 const float * __restrict__ comb,
                                 float * dst,
                                 int     sx,
                                 int     sp,
                                 int     sc) {
    ggml_cuda_pdl_lc();
    const int t = blockIdx.y;
    const int i = (blockIdx.x * blockDim.x + threadIdx.x) * V;
    if (i >= 5120) {
        return;
    }
    ggml_cuda_pdl_sync();
    float xv[V], rv[4][V];
    ggml_cuda_memcpy_1<V * 4>(xv, x + t * sx + i);
#    pragma unroll
    for (int j = 0; j < 4; ++j) {
        ggml_cuda_memcpy_1<V * 4>(rv[j], residual + (4 * t + j) * 5120 + i);
    }
#    pragma unroll
    for (int c = 0; c < 4; ++c) {
        float z[V];
#    pragma unroll
        for (int m = 0; m < V; ++m) {
            z[m] = __fmul_rn(xv[m], post[t * sp + c]);
#    pragma unroll
            for (int j = 0; j < 4; ++j) {
                z[m] = __fmaf_rn(rv[j][m], comb[t * sc + 4 * j + c], z[m]);
            }
        }
        ggml_cuda_memcpy_1<V * 4>(dst + (4 * t + c) * 5120 + i, z);
    }
}

#endif

static bool ggml_cuda_h100_post(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    static const int mode = [] {
        const char * opt = getenv("H100_POST");
        return opt ? atoi(opt) : 0;
    }();
    if (mode == 0 || ggml_cuda_info().devices[ctx.device].cc != GGML_CUDA_CC_HOPPER) {
        return false;
    }
    auto *        x = dst->src[0], *r = dst->src[1], *p = dst->src[2], *c = dst->src[3];
    const int64_t nt = dst->ne[2];
    if (!c || nt > 65535 || dst->ne[0] != 5120 || dst->ne[1] != 4 || dst->ne[3] != 1 || !ggml_is_contiguous(dst) ||
        dst->type != GGML_TYPE_F32 || x->type != dst->type || r->type != dst->type || p->type != dst->type ||
        c->type != dst->type || !ggml_are_same_shape(r, dst) || !ggml_is_contiguous(r) || x->ne[0] != 5120 ||
        x->ne[1] != nt || x->nb[0] != 4 || x->nb[1] % 8 || p->ne[0] != 4 || p->ne[1] != nt || p->nb[0] != 4 ||
        c->ne[0] != 4 || c->ne[1] != 4 || c->ne[2] != nt || c->nb[0] != 4 || c->nb[1] != 16 ||
        (uintptr_t(x->data) | uintptr_t(r->data) | uintptr_t(dst->data)) % 8 || p->nb[1] * nt > INT32_MAX ||
        x->nb[1] * nt > INT32_MAX || c->nb[2] * nt > INT32_MAX) {
        return false;
    }

    for (const auto * in : { x, r, p, c }) {
        if (ggml_cuda_tensors_overlap(dst, in)) {
            return false;
        }
    }
    const float *                        xv = (const float *) x->data, *rv = (const float *) r->data;
    const float *                        pv = (const float *) p->data, *cv = (const float *) c->data;
    float *                              out = (float *) dst->data;
    const int                            sx = x->nb[1] / 4, sp = p->nb[1] / 4, sc = c->nb[2] / 4;
    const ggml_cuda_kernel_launch_params params(dim3(10, nt), dim3(256), 0, ctx.stream());
    ggml_cuda_kernel_launch(h100_post<2>, params, xv, rv, pv, cv, out, sx, sp, sc);
    return true;
#else
    GGML_UNUSED_VARS(ctx, dst);
    return false;
#endif
}
