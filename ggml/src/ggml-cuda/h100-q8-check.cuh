#pragma once

#include <atomic>
#include <vector>

// Verification is optional and only on the first ordinary (uncaptured)
// launches. Keep the reference output during the check. In production the
// specialized kernel writes directly to dst without allocation or a sync.
template <typename Fast, typename Ref>
static inline void h100_q8_dispatch(int          mode,
                                    const char * label,
                                    int          k,
                                    int          m,
                                    float *      dst,
                                    cudaStream_t stream,
                                    Fast         fast,
                                    Ref          ref,
                                    int          cols = 6) {
    if (mode == 2) {
        static std::atomic<int> checked{ 0 };
        cudaStreamCaptureStatus capture;
        CUDA_CHECK(cudaStreamIsCapturing(stream, &capture));
        if (capture == cudaStreamCaptureStatusNone && checked++ < 640) {
            const int ne = cols * m;
            float *   result;
            CUDA_CHECK(cudaMalloc(&result, ne * sizeof(float)));
            fast(result);
            ref(dst);
            std::vector<float> a(ne), b(ne);
            CUDA_CHECK(cudaMemcpyAsync(a.data(), dst, ne * sizeof(float), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaMemcpyAsync(b.data(), result, ne * sizeof(float), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            CUDA_CHECK(cudaFree(result));
            GGML_ASSERT(memcmp(a.data(), b.data(), ne * sizeof(float)) == 0);
            GGML_LOG_INFO("%s identical: k=%d m=%d values=%d\n", label, k, m, ne);
            return;
        }
    }
    fast(dst);
}
