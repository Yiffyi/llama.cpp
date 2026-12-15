#include "common.cuh"

void ggml_cuda_lightning_indexer(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool ggml_cuda_lightning_indexer_supported(int device, const ggml_tensor * dst);

bool ggml_cuda_h100_candidates_supported(const ggml_tensor * op);
void ggml_cuda_h100_candidates(ggml_backend_cuda_context & ctx, ggml_tensor * op);

bool ggml_cuda_h100_bounds_supported(const ggml_tensor * op);
void ggml_cuda_h100_bounds(ggml_backend_cuda_context & ctx, ggml_tensor * op);
