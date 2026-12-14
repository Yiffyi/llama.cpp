#pragma once
#include "fattn-common.cuh"
#include "fattn.cuh"
#include "h100-verify.cuh"
#include "internal-ops.cuh"

#include <atomic>

// Four warps score one compact K/V tile. A warp keeps the same 16 keys
// in both products. The low and high halves of K remain in shared memory.
static __global__ __launch_bounds__(128, 2) void h100_fa_tile(const float2 * __restrict__ q,
                                                              const char * __restrict__ raw,
                                                              const char * __restrict__ comp,
                                                              int nr,
                                                              int raw_stride,
                                                              int comp_stride,
                                                              const half * __restrict__ mask,
                                                              const int * __restrict__ rows,
                                                              float2 * __restrict__ partials,
                                                              float2 * __restrict__ sums,
                                                              float scale) {
#if defined(TURING_MMA_AVAILABLE)
    using namespace ggml_cuda_mma;
    using A              = tile<16, 8, half2>;
    using B              = tile<8, 8, half2>;
    using C              = tile<16, 8, float>;
    using O              = tile<16, 4, half2>;
    constexpr int stride = 260;
    const int     lane   = threadIdx.x;
    const int     w      = threadIdx.y;
    const int     tid    = w * 32 + lane;
    const int     bid    = blockIdx.x;
    const int     group  = bid / 10;
    const int     seq    = group / 2;
    const int     first  = 64 * (bid % 10);
    const int     pos    = seq * 768 + first + 16 * w;
    q += group * 2048;
    mask += pos;
    partials += bid * 2048;
    sums += bid * 8;
    extern __shared__ __align__(16) char buf[];
    auto *                               ks = reinterpret_cast<half2 *>(buf) + w * 16 * stride;
    auto *                               qs = reinterpret_cast<half2 *>(buf) + 64 * stride;
    auto *                               mm = reinterpret_cast<float2 *>(qs + 8 * stride);
    // The last 128 padded columns never contribute. For entirely empty
    // compact tiles the output of the corresponding split is zero.
    if (first >= rows[seq * 768 + 767]) {
        if (tid < 8) {
            sums[tid] = make_float2(-FLT_MAX / 2.f, 0.f);
        }
#    pragma unroll
        for (int j = tid; j < 2048; j += 128) {
            partials[j] = make_float2(0.f, 0.f);
        }
        return;
    }
    float add[2];
#    pragma unroll
    for (int j = 0; j < 2; ++j) {
        add[j] = __half2float(mask[lane / 4 + j * 8]);
    }
#    pragma unroll
    for (int b = 1; b >= 0; --b) {
#    pragma unroll
        for (int i = 0; i < 16; i++) {
            const int    row = rows[pos + i];
            const char * vec = row < nr ? raw + int64_t(row) * raw_stride : comp + int64_t(row - nr) * comp_stride;
            auto *       src = (const half2 *) vec + b * 128 + 4 * lane;
            auto *       dst = ks + i * stride + b * 128 + 4 * lane;
            cp_async_cg_16<0>(ggml_cuda_cvta_generic_to_shared(dst), src);
        }
        cp_async_commit_group();
    }
    const half2 mult = make_half2(scale, scale);
#    pragma unroll
    for (int j = 0; j < 16; j++) {
        const auto p                    = q[tid + 128 * j];
        qs[tid + 128 * j + (j / 2) * 4] = mult * make_half2(p.x, p.y);
    }
    C scores{};
#    pragma unroll
    for (int b = 1; b >= 0; b--) {
        if (b) {
            cp_async_wait_group<1>();
        } else {
            cp_async_wait_group<0>();
        }
        if (b) {
            __syncthreads();
        } else {
            __syncwarp();
        }
#    pragma unroll
        for (int j = 0; j < 16; j++) {
            A k;
            B v;
            load_ldmatrix(k, ks + b * 128 + 8 * j, stride);
            load_ldmatrix(v, qs + b * 128 + 8 * j, stride);
            mma(scores, k, v);
        }
    }

#    pragma unroll
    for (int c = 0; c < 2; ++c) {
        const float v0 = scores.x[c] + add[0], v1 = scores.x[c + 2] + add[1];
        float       m = fmaxf(-FLT_MAX / 2.f, fmaxf(v0 + FATTN_KQ_MAX_OFFSET, v1 + FATTN_KQ_MAX_OFFSET));
#    pragma unroll
        for (int d = 16; d >= 4; d /= 2) {
            m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, d));
        }
        const float x = expf(v0 - m), y = expf(v1 - m);
        scores.x[c]     = x;
        scores.x[c + 2] = y;
        float s         = x + y;
#    pragma unroll
        for (int d = 16; d >= 4; d /= 2) {
            s += __shfl_xor_sync(0xffffffff, s, d);
        }
        if (lane < 4) {
            mm[w * 8 + lane * 2 + c] = make_float2(m, s);
        }
    }
    const auto weight = get_transposed(get_half2(scores));
    B          out[32];
#    pragma unroll
    for (int j = 0; j < 32; ++j) {
        A a;
        load_ldmatrix_trans(a, ks + 8 * j, stride);
        O c{};
        mma(c, a, weight);
        out[j] = get_transposed(c);
    }
    __syncthreads();
    if (w == 0) {
        const float2 p = mm[lane];
        float        m = p.x;
#    pragma unroll
        for (int d = 16; d >= 8; d /= 2) {
            m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, d));
        }
        const float a = expf(p.x - m);
        float       s = a * p.y;
#    pragma unroll
        for (int d = 16; d >= 8; d /= 2) {
            s += __shfl_xor_sync(0xffffffff, s, d);
        }
        mm[lane].x = a;
        if (lane < 8) {
            sums[lane] = make_float2(m, s);
        }
    }
    auto * o = reinterpret_cast<half2 *>(buf);
#    pragma unroll
    for (int j = 0; j < 32; ++j) {
#    pragma unroll
        for (int l = 0; l < 2; ++l) {
            o[(w * 8 + B::get_i(l)) * stride + j * 8 + B::get_j(l)] = out[j].x[l];
        }
    }
    __syncthreads();
#    pragma unroll
    for (int i = 0; i < 16; i++) {
        int   j = tid + i * 128, col = j / 256, offset = j % 256;
        float a = 0, b = 0;
#    pragma unroll
        for (int r = 0; r < 4; r++) {
            float2 v = __half22float2(o[(col + 8 * r) * stride + offset]);
            float  f = mm[col + r * 8].x;
            a += v.x * f;
            b += v.y * f;
        }
        partials[j] = make_float2(a, b);
    }
#endif
}

template <bool with_sinks>
static __global__ void h100_fa_finish(float * __restrict__ dst,
                                      const float * __restrict__ partials,
                                      const float2 * __restrict__ sums,
                                      const float * __restrict__ sinks) {
    const int head = blockIdx.x;
    const int c = head % 8, group = head / 8;
    float     s = with_sinks ? 1.f : 0.f;
    float     m = with_sinks ? sinks[head % 16] : -FLT_MAX / 2.f;
    float     x = 0;
#pragma unroll
    for (int j = 9; j >= 0; --j) {
        const auto  p = sums[(group * 10 + j) * 8 + c];
        const float v = partials[((group * 10 + j) * 8 + c) * 512 + threadIdx.x];
        const float n = fmaxf(m, p.x);
        const float a = (m - n) >= SOFTMAX_FTZ_THRESHOLD ? expf(m - n) : 0.f;
        const float b = (p.x - n) >= SOFTMAX_FTZ_THRESHOLD ? expf(p.x - n) : 0.f;
        // Match the FP32 uniform fixup. When unrolled, nvcc can
        // contract the other product in the denominator instead.
        x             = __fmaf_rn(a, x, __fmul_rn(b, v));
        s             = __fmaf_rn(a, s, __fmul_rn(b, p.y));
        m             = n;
    }
    dst[head * 512 + threadIdx.x] = fattn_normalize(x, s);
}

// Match the compact per-query gather followed by the two aliases and
// SDPA. Reads come from the original raw and compressed cache tensors.
// Keep the 64-key split, four warp groups, FP16 rounding and final
// descending reduction order of the 144-block Stream-K grid.
static int h100_try_fa(ggml_backend_cuda_context & ctx, ggml_cgraph * g, int i) {
    static const int mode = []() {
        const char * s = getenv("H100_FA64");
        return s ? atoi(s) : 0;
    }();
    if (!mode || i + 3 >= g->n_nodes || ctx.curr_stream_no != 0 ||
        ggml_cuda_info().devices[ctx.device].cc != GGML_CUDA_CC_HOPPER ||
        ggml_cuda_info().devices[ctx.device].nsm != 132 || ggml_cuda_internal_async_open(ctx)) {
        return 0;
    }
    ggml_tensor ** t           = g->nodes + i;
    // The first consumer of a selection also builds its mask. Later
    // layers reuse that mask. It stays as a separate, ordered launch.
    const bool     builds_mask = t[3]->op == GGML_OP_CUSTOM;
    const int      last        = builds_mask ? 4 : 3;
    if (i + last >= g->n_nodes) {
        return 0;
    }
    auto *        pack = t[0], *dst = t[last];
    const int64_t tokens = pack->ne[3];
    const char *  name   = ggml_internal_op_id(pack);
    if (!name || strcmp(name, "ggml_internal_dsv41_pack") != 0 || !h100_verify_width(tokens) ||
        t[1]->op != GGML_OP_PERMUTE || t[2]->op != GGML_OP_PERMUTE || dst->op != GGML_OP_FLASH_ATTN_EXT ||
        !(dst->flags & GGML_TENSOR_FLAG_COMPUTE) || t[1]->src[0] != pack || t[2]->src[0] != pack ||
        dst->src[1] != t[1] || dst->src[2] != t[2] || dst->src[5] || ggml_flash_attn_ext_bias_is_indexed(dst)) {
        return 0;
    }
    const auto *q = dst->src[0], *r = pack->src[0], *c = pack->src[1], *rows = pack->src[2], *mask = dst->src[3],
               *sinks = dst->src[4];
    const char * id   = mask ? ggml_internal_op_id(mask) : nullptr;
    const char * rid  = rows ? ggml_internal_op_id(rows) : nullptr;
    if (!r || !c || !rows || !rows->src[0] || !rows->src[1] || !mask || !id || !rid ||
        strcmp(id, "ggml_internal_dsv41_rows") != 0 || strcmp(rid, "ggml_internal_dsv41_rows") != 0 ||
        mask->src[2] != rows || r->type != GGML_TYPE_F16 || c->type != GGML_TYPE_F16 || r->ne[0] != 512 ||
        c->ne[0] < 512 || r->ne[1] != 1 || c->ne[1] != 1 || r->ne[3] != 1 || c->ne[3] != 1 || r->nb[0] != 2 ||
        c->nb[0] != 2 || ((uintptr_t(r->data) | uintptr_t(c->data) | r->nb[2] | c->nb[2]) & 15) || r->nb[2] > INT_MAX ||
        c->nb[2] > INT_MAX || r->ne[2] != rows->src[0]->ne[0] || c->ne[2] < rows->src[1]->ne[0] ||
        rows->type != GGML_TYPE_I32 || rows->ne[0] != 768 || rows->ne[1] != tokens || !ggml_is_matrix(rows) ||
        !ggml_is_contiguous(rows) || mask->type != GGML_TYPE_F16 || mask->ne[0] != 768 || mask->ne[1] != 1 ||
        mask->ne[2] != 1 || mask->ne[3] != tokens || !ggml_is_contiguous(mask) || q->type != GGML_TYPE_F32 ||
        q->ne[0] != 512 || q->ne[1] != 1 || q->ne[2] != 16 || q->ne[3] != tokens || q->nb[0] != 4 ||
        q->nb[2] != 512 * 4 || q->nb[3] != 8192 * 4 || dst->type != GGML_TYPE_F32 ||
        ggml_nelements(dst) != 512 * 16 * tokens || !ggml_is_contiguous(dst) ||
        (sinks && (sinks->type != GGML_TYPE_F32 || ggml_nelements(sinks) != 16 || !ggml_is_contiguous(sinks))) ||
        ggml_get_op_params_f32(dst, 1) != 0.f || ggml_get_op_params_f32(dst, 2) != 0.f) {
        return 0;
    }
    for (const auto * kv : { t[1], t[2] }) {
        if (kv->type != GGML_TYPE_F16 || kv->data != pack->data || kv->ne[0] != 512 || kv->ne[1] != 768 ||
            kv->ne[2] != 1 || kv->ne[3] != tokens || kv->nb[0] != 2 || kv->nb[1] != 1024 || kv->nb[3] != 768 * 1024) {
            return 0;
        }
    }
    const int     nodes[] = { i, i + 1, i + 2, i + last };
    const ggml_op ops[]   = { GGML_OP_CUSTOM, GGML_OP_PERMUTE, GGML_OP_PERMUTE, GGML_OP_FLASH_ATTN_EXT };
    if (!ggml_can_fuse_subgraph_ext(g, nodes, 4, ops, nodes + 3, 1)) {
        return 0;
    }
    for (const auto * x : { q, r, c, mask, rows, sinks }) {
        if (x && ggml_cuda_tensors_overlap(x, dst)) {
            return 0;
        }
    }
    if (builds_mask) {
        if (mask != t[3] || !(t[3]->flags & GGML_TENSOR_FLAG_COMPUTE) || !ggml_cuda_internal_op_supported(mask) ||
            ggml_cuda_tensors_overlap(mask, r) || ggml_cuda_tensors_overlap(mask, c) ||
            ggml_cuda_tensors_overlap(mask, rows)) {
            return 0;
        }
        GGML_ASSERT(ggml_cuda_op_internal(ctx, t[3]));
    }
    cudaStream_t       stream = ctx.stream();
    std::vector<float> ref;
    if (mode == 2) {
        cudaStreamCaptureStatus captured;
        CUDA_CHECK(cudaStreamIsCapturing(stream, &captured));
        static std::atomic<int> checked[4]{};
        const int64_t           used   = rows->src[1]->ne[0];
        const int               bucket = (used > 512) + (used > 8192) + (used > 32768);
        if (captured == cudaStreamCaptureStatusNone && checked[bucket]++ < 960) {
            GGML_ASSERT(ggml_cuda_op_internal(ctx, pack));
            ggml_cuda_flash_attn_ext(ctx, dst);
            ref.resize(ggml_nelements(dst));
            CUDA_CHECK(cudaMemcpyAsync(ref.data(), dst->data, ggml_nbytes(dst), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
        }
    }
    constexpr int smem  = (64 + 8) * 260 * sizeof(half2) + 32 * sizeof(float2);
    const int     tiles = tokens * 2 * 10;
    CUDA_SET_SHARED_MEMORY_LIMIT(h100_fa_tile, smem);
    ggml_cuda_pool_alloc<float2> scratch(ctx.pool(), tiles * (2048 + 8));
    auto *                       sums     = scratch.get();
    auto *                       partials = sums + tiles * 8;
    h100_fa_tile<<<tiles, dim3(32, 4), smem, stream>>>(
        (const float2 *) q->data, (const char *) r->data, (const char *) c->data, r->ne[2], r->nb[2], c->nb[2],
        (const half *) mask->data, (const int *) rows->data, partials, sums, ggml_get_op_params_f32(dst, 0));
    if (sinks) {
        h100_fa_finish<true><<<tokens * 16, 512, 0, stream>>>((float *) dst->data, (const float *) partials, sums,
                                                              (const float *) sinks->data);
    } else {
        h100_fa_finish<false>
            <<<tokens * 16, 512, 0, stream>>>((float *) dst->data, (const float *) partials, sums, nullptr);
    }
    CUDA_CHECK(cudaGetLastError());
    if (!ref.empty()) {
        std::vector<float> out(ref.size());
        CUDA_CHECK(cudaMemcpyAsync(out.data(), dst->data, ggml_nbytes(dst), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        if (memcmp(out.data(), ref.data(), ggml_nbytes(dst))) {
            int   bad  = 0;
            float diff = 0;
            for (size_t k = 0; k < ref.size(); k++) {
                if (ref[k] != out[k]) {
                    if (!bad) {
                        GGML_LOG_ERROR("H100FA64 first=%zu ref=%g got=%g\n", k, ref[k], out[k]);
                    }
                    bad++;
                }
                diff = std::max(diff, std::abs(out[k] - ref[k]));
            }
            GGML_LOG_ERROR("H100FA64 mismatch values=%d abs=%g\n", bad, diff);
            GGML_ASSERT(false);
        }
        GGML_LOG_INFO("H100FA64 identical: n=%zu rows=%lld used=%lld\n", out.size(), (long long) r->ne[2],
                      (long long) rows->src[1]->ne[0]);
    }
    return last;
}
