#pragma once
#include <cstdint>
#include <cstdlib>

// Keep the ordinary dispatch for small requests outside this profile.
// The narrow path can select different reductions, as with a batch size
// change, so enable it explicitly even on Hopper.
static inline bool h100_narrow_mmq() {
    static const bool enabled = [] {
        const char * v = std::getenv("H100_MMQ4");
        return v && std::atoi(v) == 1;
    }();
    return enabled;
}

static inline bool h100_verify_width(int64_t n) {
    return n == 6 || (n >= 2 && n < 6 && h100_narrow_mmq());
}
