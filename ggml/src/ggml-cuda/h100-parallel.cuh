#pragma once
#include "h100-verify.cuh"

#include <atomic>

// The current residual is collapsed with the PRE vector from the
// preceding layer. The mix projection for the next layer can run in
// parallel when its outputs are not consumed inside this subgraph.
struct h100_parallel_mix {
    ggml_cuda_pool_alloc<float> tmp;
    cudaEvent_t                 start = nullptr;
    cudaEvent_t                 done  = nullptr;
    bool                        check = false;

    ~h100_parallel_mix() {
        if (start) {
            CUDA_CHECK(cudaEventDestroy(start));
            CUDA_CHECK(cudaEventDestroy(done));
        }
    }

    bool begin(ggml_backend_cuda_context & ctx, ggml_cgraph * g) {
        static const int mode = [] {
            const char * v = getenv("H100_PAR_MIX");
            return v ? atoi(v) : 0;
        }();
        if (!mode || g->n_nodes < 25 || ctx.curr_stream_no != 0 || ggml_cuda_fusion_disabled() ||
            ggml_cuda_internal_async_open(ctx) || ggml_cuda_info().devices[ctx.device].cc != GGML_CUDA_CC_HOPPER) {
            return false;
        }
        auto ** t = g->nodes;
        if (t[0]->op != GGML_OP_DSV4_HC_POST || t[1]->op != GGML_OP_RESHAPE || t[1]->src[0] != t[0] ||
            t[19]->op != GGML_OP_DSV4_HC_PRE || t[19]->src[0] != t[0] || !ggml_is_contiguous(t[0]) ||
            t[0]->type != GGML_TYPE_F32 || !ggml_is_3d(t[0]) || t[0]->ne[0] != 5120 || t[0]->ne[1] != 4 ||
            !h100_verify_width(t[0]->ne[2]) || t[2]->op != GGML_OP_RMS_NORM || t[2]->src[0] != t[1] ||
            t[3]->op != GGML_OP_MUL_MAT || t[3]->src[1] != t[2] || t[4]->op != GGML_OP_VIEW ||
            t[11]->op != GGML_OP_DSV4_HC_COMB || t[11]->src[0] != t[3] || t[12]->op != GGML_OP_VIEW ||
            t[2]->type != GGML_TYPE_F32 || t[2]->ne[0] != 20480 || t[2]->ne[1] != t[0]->ne[2] ||
            t[3]->type != GGML_TYPE_F32 || t[3]->ne[0] != 24 || t[3]->ne[1] != t[0]->ne[2] ||
            t[3]->src[0]->type != GGML_TYPE_F32 || !ggml_is_matrix(t[2]) || !ggml_is_matrix(t[3]) ||
            !ggml_is_contiguous(t[2]) || !ggml_is_contiguous(t[3]) || !ggml_node_has_n_uses(g, 2, 1) ||
            !ggml_node_has_n_uses(g, 3, 3) || t[3]->src[0]->ne[0] != 20480 || t[3]->src[0]->ne[1] != 24 ||
            !ggml_is_matrix(t[3]->src[0]) || !ggml_is_contiguous(t[3]->src[0])) {
            return false;
        }
        for (int j = 2; j <= 18; ++j) {
            if (!ggml_cuda_is_view_or_noop(t[j]) && !(t[j]->flags & GGML_TENSOR_FLAG_COMPUTE)) {
                return false;
            }
            if (j != 10 && j != 11 && j != 18 && (t[j]->flags & GGML_TENSOR_FLAG_OUTPUT)) {
                return false;
            }
        }
        for (int j : { 5, 7, 13, 15 }) {
            if (t[j]->op != GGML_OP_VIEW) {
                return false;
            }
        }
        ggml_cuda_hc_args post, pre;
        if (ggml_cuda_match_hc_weights(g, 6, post) != 4 || ggml_cuda_match_hc_weights(g, 14, pre) != 4 ||
            post.x != t[4] || pre.x != t[12] || post.x->view_src != t[3] || pre.x->view_src != t[3] ||
            post.x->view_offs != 16 || pre.x->view_offs != 0) {
            return false;
        }
        for (int i = 19; i < g->n_nodes; ++i) {
            const auto * op = t[i];
            if (ggml_cuda_is_view_or_noop(op)) {
                continue;
            }
            // No later node may overwrite the residual or depend upon
            // the side stream until the two streams rejoin.
            if (ggml_cuda_tensors_overlap(op, t[0]) || ggml_cuda_tensors_overlap(op, t[3]->src[0]) ||
                ggml_cuda_tensors_overlap(op, t[11]->src[1]) || ggml_cuda_tensors_overlap(op, t[11]->src[2])) {
                return false;
            }
            for (const auto * r : { t[10], t[11], t[18] }) {
                if (ggml_cuda_tensors_overlap(op, r)) {
                    return false;
                }
                for (auto * s : op->src) {
                    if (s && (s == t[2] || s->view_src == t[2] || s == t[3] || s->view_src == t[3] ||
                              ggml_cuda_tensors_overlap(s, r))) {
                        return false;
                    }
                }
            }
        }
        static std::atomic<int> checked{ 0 };
        if (mode == 2) {
            cudaStreamCaptureStatus status;
            CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &status));
            check = status == cudaStreamCaptureStatusNone && checked++ < 240;
        }
        auto *      buf  = tmp.alloc(ctx.pool(), 6 * 20480 + 512);
        ggml_tensor norm = *t[2], proj = *t[3], ca = *t[11], p = *t[4], q = *t[12];
        ggml_tensor post_out = *post.dst, pre_out = *pre.dst;
        norm.data   = buf;
        proj.src[1] = &norm;
        proj.data   = buf + 6 * 20480;
        ca.src[0]   = &proj;
        p.data      = (float *) proj.data + 4;
        q.data      = proj.data;
        post.x      = &p;
        pre.x       = &q;
        if (check) {
            post.dst      = &post_out;
            pre.dst       = &pre_out;
            post_out.data = buf + 6 * 20480 + 160;
            ca.data       = buf + 6 * 20480 + 192;
            pre_out.data  = buf + 6 * 20480 + 288;
        }
        CUDA_CHECK(cudaEventCreateWithFlags(&start, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&done, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventRecord(start, ctx.stream()));
        ctx.curr_stream_no = GGML_CUDA_MAX_STREAMS - 2;
        CUDA_CHECK(cudaStreamWaitEvent(ctx.stream(), start, 0));
        GGML_ASSERT(ggml_cuda_compute_forward(ctx, &norm));
        GGML_ASSERT(ggml_cuda_compute_forward(ctx, &proj));
        const bool success = ggml_cuda_h100_hc(ctx, post, &ca, pre, nullptr);
        CUDA_CHECK(cudaEventRecord(done, ctx.stream()));
        ctx.curr_stream_no = 0;
        if (!success) {
            check = false;
            CUDA_CHECK(cudaStreamWaitEvent(ctx.stream(), done, 0));
        }
        return success && !check;
    }

    void finish(ggml_backend_cuda_context & ctx, ggml_cgraph * g) {
        if (!done) {
            return;
        }
        CUDA_CHECK(cudaStreamWaitEvent(ctx.stream(), done, 0));
        if (check) {
            int        n       = 0;
            const auto confirm = [&](int i, int off) {
                ggml_tensor *      orig = g->nodes[i];
                std::vector<float> ref(ggml_nelements(orig)), out(ref.size());
                CUDA_CHECK(
                    cudaMemcpyAsync(ref.data(), orig->data, ggml_nbytes(orig), cudaMemcpyDeviceToHost, ctx.stream()));
                CUDA_CHECK(cudaMemcpyAsync(out.data(), tmp.get() + 6 * 20480 + off, ggml_nbytes(orig),
                                           cudaMemcpyDeviceToHost, ctx.stream()));
                CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
                GGML_ASSERT(memcmp(ref.data(), out.data(), ggml_nbytes(orig)) == 0);
                n += (int) ref.size();
            };
            confirm(10, 160);
            confirm(11, 192);
            confirm(18, 288);
            GGML_LOG_INFO("H100PAR identical: values=%d\n", n);
        }
    }
};
