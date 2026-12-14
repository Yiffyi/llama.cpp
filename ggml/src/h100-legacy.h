#pragma once

// Private in-memory tag only. The early DeepSeek V4.1 loader used on-disk
// id 43 for MXFP8, now assigned to unscaled E4M3 in GGUF. Never change 43.
#define GGML_TYPE_HUIHUI_MXFP8 ((enum ggml_type) 142)
