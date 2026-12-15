// Standalone CUDA test for the SM90 MXFP4 unpacker.
// Launch one thread per 32-bit input and compare both output layouts.

#include "common.cuh"
#include "h100-fp4.cuh"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>

static void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}

static __device__ __constant__ int8_t doubled_e2m1[16] = { 0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12 };

static __global__ void check_fp4(unsigned * failed) {
    const uint32_t bits   = blockIdx.x * blockDim.x + threadIdx.x;
    const int2     split  = h100_fp4_decode8(bits);
    const int2     paired = h100_fp4_decode8<true>(bits);

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int8_t expected = doubled_e2m1[(bits >> (4 * i)) & 15];
        const int8_t a        = int8_t(uint32_t((i & 1) ? split.y : split.x) >> (8 * (i / 2)));
        const int8_t b        = int8_t(uint32_t(i > 3 ? paired.y : paired.x) >> (8 * (i % 4)));
        if (a != expected || b != expected) {
            if (atomicCAS(failed, 0u, 1u) == 0) {
                printf("word %08x, index %d, expected %d, split %d, paired %d\n", bits, i, int(expected), int(a),
                       int(b));
            }
            return;
        }
    }
}

static __global__ void check_scale(unsigned * failed) {
    const uint8_t  code     = threadIdx.x;
    const unsigned expected = __float_as_uint(ggml_cuda_e8m0_to_fp32(code) * 0.5f);
    const unsigned actual   = __float_as_uint(h100_fp4_scale(code));
    if (expected != actual && atomicCAS(failed, 0u, 1u) == 0) {
        printf("exponent %u, expected %08x, got %08x\n", unsigned(code), expected, actual);
    }
}

int main() {
    unsigned * device = nullptr;
    unsigned   failed = 0;
    check(cudaMalloc(&device, sizeof(failed)));
    check(cudaMemset(device, 0, sizeof(failed)));
    check_scale<<<1, 256>>>(device);
    check(cudaGetLastError());
    check_fp4<<<1 << 24, 256>>>(device);
    check(cudaGetLastError());
    check(cudaMemcpy(&failed, device, sizeof(failed), cudaMemcpyDeviceToHost));
    check(cudaFree(device));
    if (failed) {
        return EXIT_FAILURE;
    }
    std::puts("All 256 scales and 4294967296 input words matched both layouts.");
    return EXIT_SUCCESS;
}
