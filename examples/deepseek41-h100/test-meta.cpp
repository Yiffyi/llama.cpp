// Exercise tensor-parallel graph rebuilds, replay, and ordered reductions
// without model files. Each device holds a scaled identity matrix.
// Two successive projections and their reduction exactly reconstruct the input.
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml-impl.h"
#include "ggml.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <vector>

constexpr int width  = 128;
constexpr int count  = 4;
constexpr int hidden = count * width;

static ggml_backend_meta_split_state split(const ggml_tensor * t, void *) {
    if (std::strcmp(t->name, "expand") == 0) {
        return {
            GGML_BACKEND_SPLIT_AXIS_1, { width, width, width, width },
             { 1 },
             1
        };
    }
    if (std::strcmp(t->name, "reduce") == 0) {
        return {
            GGML_BACKEND_SPLIT_AXIS_0, { width, width, width, width },
             { 1 },
             1
        };
    }
    return { GGML_BACKEND_SPLIT_AXIS_MIRRORED, {}, { 1 }, 1 };
}

int main(int argc, char ** argv) {
    if (argc > 2 || (argc == 2 && std::strcmp(argv[1], "CPU") != 0)) {
        std::fprintf(stderr, "Usage: test-meta [CPU]\n");
        return 2;
    }
    ggml_backend_load_all();
    std::array<ggml_backend_dev_t, count> dev{};
    for (int i = 0; i < count; i++) {
        char name[16];
        std::snprintf(name, sizeof(name), "CUDA%d", i);
        dev[i] = ggml_backend_dev_by_name(argc == 2 ? argv[1] : name);
        if (!dev[i]) {
            std::fprintf(stderr, "Supply four CUDA devices or use the CPU argument.\n");
            return 2;
        }
    }
    auto             md = ggml_backend_meta_device(dev.data(), dev.size(), split, nullptr);
    ggml_backend_ptr backend(ggml_backend_dev_init(md, nullptr));
    GGML_ASSERT(backend);
    auto             buft = ggml_backend_dev_buffer_type(md);
    ggml_context_ptr weights(ggml_init({ 1 << 20, nullptr, true }));
    auto             up   = ggml_set_name(ggml_new_tensor_2d(weights.get(), GGML_TYPE_F32, width, hidden), "expand");
    auto             down = ggml_set_name(ggml_new_tensor_2d(weights.get(), GGML_TYPE_F32, hidden, width), "reduce");
    ggml_backend_buffer_ptr data(ggml_backend_alloc_ctx_tensors_from_buft(weights.get(), buft));
    GGML_ASSERT(data);
    ggml_backend_buffer_set_usage(data.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    std::vector<float> left(width * hidden, 0), right(left.size(), 0);
    constexpr float    scales[count] = { 1, 2, 3, 2 };
    for (int j = 0; j < hidden; j++) {
        left[j * width + j % width]     = scales[j / width];
        right[(j % width) * hidden + j] = 0.125f;
    }
    ggml_backend_tensor_set(up, left.data(), 0, ggml_nbytes(up));
    ggml_backend_tensor_set(down, right.data(), 0, ggml_nbytes(down));
    ggml_gallocr_ptr alloc(ggml_gallocr_new(buft));
    int              passes = 0;
    for (int n : { 6, 3, 4, 17, 31, 512, 130, 9, 3, 6, 1 }) {
        ggml_context_ptr ctx(ggml_init({ 2 << 20, nullptr, true }));
        auto             g = ggml_new_graph(ctx.get());
        auto             x = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, width, n);
        ggml_set_input(x);
        ggml_set_name(x, "input");
        auto y = x;
        for (int layer = 0; layer < 4; layer++) {
            y = ggml_mul_mat(ctx.get(), up, y);
            y = ggml_mul_mat(ctx.get(), down, y);
            y = ggml_scale(ctx.get(), y, -1.0f);
        }
        ggml_set_output(y);
        ggml_build_forward_expand(g, y);
        GGML_ASSERT(ggml_gallocr_alloc_graph(alloc.get(), g));
        g->uid = 100 + passes;
        std::vector<float> in(n * width), out(in.size());
        for (int rep = 0; rep < 5; rep++) {
            for (int j = 0; j < n * width; j++) {
                in[j] = (j * 19 + rep * 3 + passes * 5) % 119 - 59;
            }
            ggml_backend_tensor_set(x, in.data(), 0, in.size() * sizeof(float));
            GGML_ASSERT(ggml_backend_graph_compute(backend.get(), g) == GGML_STATUS_SUCCESS);
            ggml_backend_tensor_get(y, out.data(), 0, out.size() * sizeof(float));
            for (size_t j = 0; j < in.size(); j++) {
                if (in[j] != out[j]) {
                    std::fprintf(stderr, "Mismatch at pass %d, n=%d, i=%zu, expected %f, got %f\n", passes, n, j, in[j],
                                 out[j]);
                    return 1;
                }
            }
            passes++;
        }
    }
    std::printf("%d exact tensor-parallel passes.\n", passes);
    return 0;
}
