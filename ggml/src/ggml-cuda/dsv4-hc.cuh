#pragma once
#include "common.cuh"
#include "ggml.h"

void ggml_cuda_op_dsv4_hc_comb(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_op_dsv4_hc_pre(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
// gate_scale_in/gate_scale_out: the SCALE nodes of a fused [SCALE ->] SIGMOID -> SCALE chain feeding src[2]
void ggml_cuda_op_dsv4_hc_post(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * gate_scale_in = nullptr, const ggml_tensor * gate_scale_out = nullptr);
// fused MUL(x, scale_in) -> ADD(base) -> SIGMOID -> SCALE, dst is the SCALE node
void ggml_cuda_op_dsv4_hc_weights(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * scale_in,
        const ggml_tensor * base, ggml_tensor * dst);

struct ggml_cuda_hc_args {
    const ggml_tensor * x;
    const ggml_tensor * scale;
    const ggml_tensor * base;
    ggml_tensor * dst;
};

int ggml_cuda_match_hc_weights(ggml_cgraph * cgraph, int i, ggml_cuda_hc_args & out);

bool ggml_cuda_h100_hc(ggml_backend_cuda_context & ctx, const ggml_cuda_hc_args & post, ggml_tensor * comb,
        const ggml_cuda_hc_args & pre, ggml_tensor * collapse);
