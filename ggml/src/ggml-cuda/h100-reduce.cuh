#pragma once
#include <cuda_runtime.h>
#include <stdint.h>
constexpr int h100_vectors = 16384;
constexpr int h100_blocks  = 32;

struct alignas(128) h100_mailbox {
    // index by sequence parity, sender and vector
    float4   payload[2][4][h100_vectors];
    unsigned flags[2][h100_blocks][32];
};

struct h100_boxes {
    h100_mailbox * dev[4];
};

static __device__ __forceinline__ void h100_signal(unsigned * p, unsigned v) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" : : "l"(p), "r"(v) : "memory");
}

static __device__ __forceinline__ unsigned h100_poll(unsigned * p) {
    unsigned v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

static __device__ __forceinline__ float4 h100_add4(float4 a, float4 b) {
    return make_float4(__fadd_rn(a.x, b.x), __fadd_rn(a.y, b.y), __fadd_rn(a.z, b.z), __fadd_rn(a.w, b.w));
}

// Double buffering protects consumers until the next rendezvous on every device.
// The same number of CTAs and thread count are used on every invocation.
template <int threads>
static __global__ void h100_ar_kernel(h100_boxes     b,
                                      int            rank,
                                      float4 *       values,
                                      const uchar4 * order,
                                      int            n,
                                      unsigned       epoch) {
    const int      buf    = epoch & 1;
    const int      offset = blockIdx.x * threads + threadIdx.x;
    h100_mailbox * me     = b.dev[rank];
    for (int i = offset; i < n; i += gridDim.x * threads) {
        const float4 v = values[i];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            b.dev[j]->payload[buf][rank][i] = v;
        }
    }
    __syncthreads();
    if (threadIdx.x < 4 && threadIdx.x != rank) {
        const int peer = threadIdx.x;
        h100_signal(&b.dev[peer]->flags[buf][blockIdx.x][rank], epoch);
        // Prevent spinning forever in case a peer GPU fails.
        const long long begin = clock64();
        unsigned        loops = 0;
        while (h100_poll(&me->flags[buf][blockIdx.x][peer]) != epoch) {
            if ((++loops & 8191) == 0 && clock64() - begin > 10000000000LL) {
                __trap();
            }
        }
    }
    __syncthreads();
    for (int i = offset; i < n; i += gridDim.x * threads) {
        const uchar4 perm = order[i];
        const float4 a    = me->payload[buf][perm.x][i];
        const float4 c    = me->payload[buf][perm.y][i];
        const float4 d    = me->payload[buf][perm.z][i];
        const float4 e    = me->payload[buf][perm.w][i];
        values[i]         = h100_add4(h100_add4(h100_add4(a, c), d), e);
    }
}

// Identify NCCL ring summation order using cancellation patterns. One signature per 4 floats.
static inline float4 h100_order_input(int rank) {
    const float big = 0x1p60f;
    const float one = float(1 << rank);
    return make_float4(rank == 0 ? big :
                       rank == 1 ? -big :
                                   one,
                       rank == 0 ? big :
                       rank == 2 ? -big :
                                   one,
                       rank == 1 ? big :
                       rank == 3 ? -big :
                                   one,
                       rank == 2 ? big :
                       rank == 3 ? -big :
                                   one);
}

static inline bool h100_load_order(float4 test, uchar4 & out) {
    const float ref[12][4] = {
        { 12, 8,  0, 0 },
        { 12, 0,  4, 0 },
        { 8,  10, 0, 0 },
        { 0,  10, 0, 2 },
        { 4,  0,  4, 0 },
        { 0,  2,  0, 2 },
        { 8,  8,  0, 0 },
        { 0,  0,  1, 1 },
        { 4,  0,  5, 0 },
        { 0,  0,  5, 1 },
        { 0,  2,  0, 3 },
        { 0,  0,  1, 3 }
    };
    const unsigned char perm[12][4] = {
        { 0, 1, 2, 3 },
        { 0, 1, 3, 2 },
        { 0, 2, 1, 3 },
        { 0, 2, 3, 1 },
        { 0, 3, 1, 2 },
        { 0, 3, 2, 1 },
        { 1, 2, 0, 3 },
        { 1, 2, 3, 0 },
        { 1, 3, 0, 2 },
        { 1, 3, 2, 0 },
        { 2, 3, 0, 1 },
        { 2, 3, 1, 0 }
    };
    for (int i = 0; i < 12; ++i) {
        if (test.x == ref[i][0] && test.y == ref[i][1] && test.z == ref[i][2] && test.w == ref[i][3]) {
            out = make_uchar4(perm[i][0], perm[i][1], perm[i][2], perm[i][3]);
            return true;
        }
    }
    return false;
}

// The H100 communicator is local to a single, serially dispatched ggml meta
// backend. NCCL stays active for long inputs and uses of other datatypes.
struct h100_reduce_state {
    static constexpr int        width  = 5120;
    static constexpr int        ncases = 8;
    static constexpr int        max_ne = ncases * width;
    h100_boxes                  boxes{};
    ggml_backend_cuda_context * ctx[4]{};
    ncclComm_t                  comms[4]{};
    uchar4 *                    order[4]{};
    float4 *                    temp[4]{};
    bool                        valid[ncases + 1]{};
    unsigned                    seq       = 0;
    int                         remaining = 0;

    ~h100_reduce_state() {
        for (int d = 0; d < 4; ++d) {
            if (ctx[d] && boxes.dev[d]) {
                ggml_cuda_set_device(ctx[d]->device);
                CUDA_CHECK(cudaStreamSynchronize(ctx[d]->stream()));
            }
        }
        for (int d = 0; d < 4; ++d) {
            if (ctx[d] && boxes.dev[d]) {
                ggml_cuda_set_device(ctx[d]->device);
                CUDA_CHECK(cudaFree(boxes.dev[d]));
                CUDA_CHECK(cudaFree(order[d]));
                CUDA_CHECK(cudaFree(temp[d]));
            }
        }
    }

    void reference(int ne) {
        NCCL_CHECK(ncclGroupStart());
        for (int d = 0; d < 4; ++d) {
            NCCL_CHECK(ncclAllReduce(temp[d], temp[d], ne, ncclFloat, ncclSum, comms[d], ctx[d]->stream()));
        }
        NCCL_CHECK(ncclGroupEnd());
    }

    bool init(const std::vector<ggml_backend_t> & backends, const std::vector<ncclComm_t> & nccl_comms, int mode) {
        if (backends.size() != 4) {
            return false;
        }
        for (int d = 0; d < 4; ++d) {
            ctx[d]        = (ggml_backend_cuda_context *) backends[d]->context;
            comms[d]      = nccl_comms[d];
            const int dev = ctx[d]->device;
            if (ggml_cuda_info().devices[dev].cc != GGML_CUDA_CC_HOPPER) {
                return false;
            }
            for (int peer = 0; peer < d; ++peer) {
                const int other = ctx[peer]->device;
                int       p2p = 0, rev = 0, atomic = 0, rev_atomic = 0;
                CUDA_CHECK(cudaDeviceCanAccessPeer(&p2p, dev, other));
                CUDA_CHECK(cudaDeviceCanAccessPeer(&rev, other, dev));
                CUDA_CHECK(cudaDeviceGetP2PAttribute(&atomic, cudaDevP2PAttrNativeAtomicSupported, dev, other));
                CUDA_CHECK(cudaDeviceGetP2PAttribute(&rev_atomic, cudaDevP2PAttrNativeAtomicSupported, other, dev));
                if (!p2p || !rev || !atomic || !rev_atomic) {
                    return false;
                }
            }
        }
        for (int d = 0; d < 4; ++d) {
            ggml_cuda_set_device(ctx[d]->device);
            CUDA_CHECK(cudaMalloc(&boxes.dev[d], sizeof(h100_mailbox)));
            CUDA_CHECK(cudaMalloc(&order[d], max_ne * ncases));
            CUDA_CHECK(cudaMalloc(&temp[d], max_ne * sizeof(float)));
            CUDA_CHECK(cudaMemsetAsync(boxes.dev[d], 0, sizeof(h100_mailbox), ctx[d]->stream()));
        }
        // A changed ring/topology can change FP32 associativity. Learn the
        // actual reduction order for each vector; use NCCL for unknown layouts.
        for (int n = 1; n <= ncases; ++n) {
            const int    ne    = width * n;
            const size_t bytes = ne * sizeof(float);
            for (int d = 0; d < 4; ++d) {
                ggml_cuda_set_device(ctx[d]->device);
                std::vector<float4> pattern(ne / 4, h100_order_input(d));
                CUDA_CHECK(cudaMemcpyAsync(temp[d], pattern.data(), bytes, cudaMemcpyHostToDevice, ctx[d]->stream()));
                CUDA_CHECK(cudaStreamSynchronize(ctx[d]->stream()));
            }
            reference(ne);
            std::vector<float4> out(ne / 4);
            std::vector<uchar4> perm(ne / 4);
            ggml_cuda_set_device(ctx[0]->device);
            CUDA_CHECK(cudaMemcpyAsync(out.data(), temp[0], bytes, cudaMemcpyDeviceToHost, ctx[0]->stream()));
            CUDA_CHECK(cudaStreamSynchronize(ctx[0]->stream()));
            valid[n] = true;
            for (int i = 0; i < ne / 4; ++i) {
                if (!h100_load_order(out[i], perm[i])) {
                    valid[n] = false;
                    break;
                }
            }
            if (valid[n]) {
                for (int d = 0; d < 4; ++d) {
                    ggml_cuda_set_device(ctx[d]->device);
                    CUDA_CHECK(cudaMemcpyAsync(order[d] + (n - 1) * max_ne / 4, perm.data(), ne, cudaMemcpyHostToDevice,
                                               ctx[d]->stream()));
                    CUDA_CHECK(cudaStreamSynchronize(ctx[d]->stream()));
                }
            }
        }
        remaining = mode > 1 ? mode : 0;
        GGML_LOG_INFO("H100: 4-way peer FP32 reduction, %d/%d shapes match NCCL order\n",
                      (int) std::count(valid + 1, valid + ncases + 1, true), ncases);
        return valid[6];
    }

    bool reduce(ggml_tensor ** tensors, int64_t ne) {
        if (ne <= 0 || ne > max_ne || ne % width || !valid[ne / width]) {
            return false;
        }
        const int n = ne / width;
        for (int d = 0; d < 4; ++d) {
            if (!(tensors[d]->flags & GGML_TENSOR_FLAG_COMPUTE) || ((uintptr_t) tensors[d]->data) % 16 != 0) {
                return false;
            }
        }
        const size_t            bytes   = ne * sizeof(float);
        cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
        CUDA_CHECK(cudaStreamIsCapturing(ctx[0]->stream(), &capture));
        if (capture != cudaStreamCaptureStatusNone) {
            return false;
        }
        if (remaining > 0) {
            for (int d = 0; d < 4; ++d) {
                ggml_cuda_set_device(ctx[d]->device);
                CUDA_CHECK(
                    cudaMemcpyAsync(temp[d], tensors[d]->data, bytes, cudaMemcpyDeviceToDevice, ctx[d]->stream()));
            }
            reference(ne);
        }
        ++seq;
        for (int d = 0; d < 4; ++d) {
            ggml_cuda_set_device(ctx[d]->device);
            h100_ar_kernel<256><<<h100_blocks, 256, 0, ctx[d]->stream()>>>(
                boxes, d, (float4 *) tensors[d]->data, order[d] + (n - 1) * max_ne / 4, ne / 4, seq);
            CUDA_CHECK(cudaGetLastError());
        }
        if (remaining > 0) {
            std::vector<float> ref(ne), got(ne);
            for (int d = 0; d < 4; ++d) {
                ggml_cuda_set_device(ctx[d]->device);
                CUDA_CHECK(cudaMemcpyAsync(ref.data(), temp[d], bytes, cudaMemcpyDeviceToHost, ctx[d]->stream()));
                CUDA_CHECK(
                    cudaMemcpyAsync(got.data(), tensors[d]->data, bytes, cudaMemcpyDeviceToHost, ctx[d]->stream()));
                CUDA_CHECK(cudaStreamSynchronize(ctx[d]->stream()));
                GGML_ASSERT(memcmp(ref.data(), got.data(), bytes) == 0);
            }
            GGML_LOG_INFO("H100ALLREDUCE identical: n=%d values=%d\n", n, (int) (4 * ne));
            --remaining;
        }
        return true;
    }
};
