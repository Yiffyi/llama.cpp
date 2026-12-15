#pragma once

#include "ggml-backend.h"

// Internal helpers shared by the scheduler and the meta backend.
bool ggml_backend_meta_can_async_input(const ggml_tensor * tensor);
bool ggml_backend_meta_pack_input(ggml_backend_t backend, int n, ggml_tensor * const * src, ggml_tensor * const * dst);

// Two verification or injection widths per sequence and at most one
// additional graph per sequence. The normal scheduler uses slot zero.
static constexpr int ggml_meta_aux_graphs = 6;
GGML_API void ggml_backend_meta_swap_inject(ggml_backend_t backend, int slot);

// Obtain a local backend able to write a compact batch of target features.
// The caller orders producer and consumer streams with backend events.
GGML_API ggml_backend_t ggml_backend_meta_feature_writer(ggml_backend_t backend, size_t rank = 3);
GGML_API void ggml_backend_meta_write_features(ggml_backend_t backend, ggml_backend_t writer,
        const ggml_tensor * src, ggml_tensor * dst, const int32_t * rows, size_t n, size_t offset, bool check);
