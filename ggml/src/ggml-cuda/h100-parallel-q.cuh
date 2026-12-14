#pragma once
#include "h100-verify.cuh"

#include <atomic>

// The two short attention projections have the same input. Run Q on a
// separate stream and join it before the first dependent operation.
// A fork must not cross a capture chunk or an existing stream region.
struct h100_parallel_q {
    cudaEvent_t ready = nullptr;
    cudaEvent_t done  = nullptr;
    int         stop  = -1;
    int         join  = -1;

    ~h100_parallel_q() {
        if (ready) {
            CUDA_CHECK(cudaEventDestroy(ready));
            CUDA_CHECK(cudaEventDestroy(done));
        }
    }

    static bool conflicts(const ggml_tensor * a, const ggml_tensor * b) {
        if (ggml_cuda_tensors_overlap(a, b)) {
            return true;
        }
        for (const auto * r : a->src) {
            if (r && ggml_cuda_tensors_overlap(r, b)) {
                return true;
            }
        }
        for (const auto * r : b->src) {
            if (r && ggml_cuda_tensors_overlap(r, a)) {
                return true;
            }
        }
        return false;
    }

    void update(ggml_backend_cuda_context & ctx, ggml_cgraph * g, int i) {
        if (ready) {
            if (stop >= 0 && i >= stop) {
                CUDA_CHECK(cudaEventRecord(done, ctx.stream()));
                ctx.curr_stream_no = 0;
                stop               = -1;
            }
            if (join >= 0 && i >= join) {
                CUDA_CHECK(cudaStreamWaitEvent(ctx.stream(), done, 0));
                join = -1;
            }
            return;
        }
        static const int mode = [] {
            const char * v = getenv("H100_PAR_Q");
            return v ? atoi(v) : 0;
        }();
        if (!mode || i + 14 >= g->n_nodes || ctx.curr_stream_no != 0) {
            return;
        }
        auto **           t     = g->nodes + i;
        constexpr ggml_op ops[] = { GGML_OP_MUL_MAT, GGML_OP_RMS_NORM, GGML_OP_MUL,     GGML_OP_MUL_MAT,
                                    GGML_OP_RESHAPE, GGML_OP_ROPE,     GGML_OP_MUL_MAT, GGML_OP_RMS_NORM,
                                    GGML_OP_MUL,     GGML_OP_RESHAPE,  GGML_OP_ROPE,    GGML_OP_VIEW,
                                    GGML_OP_SET_ROWS };
        for (int k = 0; k < 13; k++) {
            if (t[k]->op != ops[k] || (!ggml_cuda_is_view_or_noop(t[k]) && !(t[k]->flags & GGML_TENSOR_FLAG_COMPUTE))) {
                return;
            }
        }
        if (t[0]->ne[0] != 1280 || !h100_verify_width(t[0]->ne[1]) || t[0]->src[1] != t[6]->src[1] ||
            t[3]->ne[0] != 8192 || t[6]->ne[0] != 512 || t[0]->src[0]->type != GGML_TYPE_Q8_0 ||
            t[3]->src[0]->type != GGML_TYPE_Q8_0 || t[6]->src[0]->type != GGML_TYPE_Q8_0 ||
            ggml_cuda_internal_async_open(ctx) || ggml_cuda_info().devices[ctx.device].cc != GGML_CUDA_CC_HOPPER) {
            return;
        }
        if (t[1]->src[0] != t[0] || t[2]->src[0] != t[1] || t[3]->src[1] != t[2] || t[4]->src[0] != t[3] ||
            t[5]->src[0] != t[4] || t[7]->src[0] != t[6] || t[8]->src[0] != t[7] || t[9]->src[0] != t[8] ||
            t[10]->src[0] != t[9]) {
            return;
        }
        int j = i + 6;
        for (; j < g->n_nodes; j++) {
            auto * op = g->nodes[j];
            if (ggml_cuda_is_view_or_noop(op)) {
                continue;
            }
            // Limit overlap to the fixed KV projection and the independent
            // custom packing ops. No other fusion can straddle the join.
            if (j >= i + 13 && op->op != GGML_OP_CUSTOM) {
                break;
            }
            // The compact gather can fuse with its FA consumer.
            const char * id        = op->op == GGML_OP_CUSTOM ? ggml_internal_op_id(op) : nullptr;
            bool         must_join = id && strcmp(id, "ggml_internal_dsv41_pack") == 0;
            for (int k = 0; k < 6; k++) {
                if (k != 4 && conflicts(t[k], op)) {
                    must_join = true;
                    break;
                }
            }
            if (must_join) {
                break;
            }
        }
        if (j < i + 13 || j >= g->n_nodes) {
            return;
        }
        stop = i + 6;
        join = j;
        if (mode == 2) {
            static std::atomic<int> checks{ 0 };
            if (checks++ < 240) {
                GGML_LOG_INFO("H100PARQ start=%d stop=%d join=%d\n", i, stop, join);
            }
        }
        CUDA_CHECK(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&done, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventRecord(ready, ctx.stream()));
        ctx.curr_stream_no = GGML_CUDA_MAX_STREAMS - 1;
        CUDA_CHECK(cudaStreamWaitEvent(ctx.stream(), ready, 0));
    }
};
