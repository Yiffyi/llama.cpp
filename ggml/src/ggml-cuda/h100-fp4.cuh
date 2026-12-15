#pragma once

// MXFP4 dots use doubled E2M1 integers. Form half of the E8M0 scale
// directly in FP32, preserving the zero code (2^-127) and the NaN
// encoding of CUDA's E8M0-to-BF16 conversion. Keep the multiplication
// so the selected subnormal policy applies to both small exponents.
static __device__ __forceinline__ float h100_fp4_scale(uint8_t code) {
    const unsigned e = code;
#if CUDART_VERSION >= 12080
    const unsigned bits = e == 0xffu ? 0x7fff0000u : e << 23;
#else
    const unsigned bits = e << 23;
#endif
    return __uint_as_float(e == 0 ? 0x00400000u : bits) * 0.5f;
}

// PRMT in generic mode uses each selector's high bit to sign-extend its
// source byte. All eight magnitudes of doubled E2M1 are below 128, so
// this gives a zero byte for every negative input, including negative zero.
// Do not use __byte_perm here. It clears the selector sign bits.
static __device__ __forceinline__ uint32_t h100_fp4_positive(uint32_t selectors) {
    uint32_t values;
    asm("prmt.b32 %0, 0x03020100, 0x0c080604, %1;" : "=r"(values) : "r"(selectors));
    return values;
}

// A separate sign-flipped lookup gives the magnitudes of the negatives.
// Bias all four bytes by 128 to keep packed addition and subtraction
// independent. Every biased result is in [116, 140], with no carry or
// borrow between bytes. Remove the bias by flipping bit 7 of each byte.
static __device__ __forceinline__ uint32_t h100_fp4_decode4(uint32_t selectors) {
    const uint32_t positive = h100_fp4_positive(selectors);
    const uint32_t negative = h100_fp4_positive(selectors ^ 0x8888u);
    return (0x80808080u + positive - negative) ^ 0x80808080u;
}

template <bool interleaved = false> static __device__ __forceinline__ int2 h100_fp4_decode8(uint32_t nibbles) {
    const uint32_t a = h100_fp4_decode4(nibbles);
    const uint32_t b = h100_fp4_decode4(nibbles >> 16);
    if constexpr (interleaved) {
        return make_int2(a, b);
    }
    // Low nibbles correspond to the first 16 values in the MXFP4 block.
    return make_int2(__byte_perm(a, b, 0x6420), __byte_perm(a, b, 0x7531));
}

// Quantize a flat expert batch with the activation bytes in nibble order.
// Pass the expert count for a broadcast input and zero for an ordinary gather.
void ggml_cuda_h100_mxpp_quant(const void *    x,
                               ggml_type       type,
                               const int32_t * ids,
                               void *          dst,
                               int             k,
                               int64_t         stride,
                               int             padded,
                               int             rows,
                               int             slots,
                               cudaStream_t    stream);
