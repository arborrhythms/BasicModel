#include <metal_stdlib>
using namespace metal;

// Each lane owns a start. Preserve the source byte order of the eager
// product, including zero padding beyond the right edge of the input.
kernel void form_starts(device float *starts, device const float *amounts,
                        device const long *forms, constant int &length,
                        uint3 p [[thread_position_in_grid]], uint3 size [[threads_per_grid]]) {
    float value = 1.f;
    for (int j = 0; j < length; ++j) {
        long b = forms[p.y * length + j];
        if (b >= 0) {
            if (b >= 256 || p.x + j >= size.x) { value = 0.f; break; }
            value *= amounts[(p.z * size.x + p.x + j) * 256 + b];
        }
    }
    starts[(p.z * size.y + p.y) * size.x + p.x] = value;
}

// Read starts newest first, exactly as the eager shifted additions do.
// No scatter atomics and no [batch, length, forms, positions] temporary.
kernel void form_extent(device float *cover, device const float *starts,
                        device const long *forms, constant int &length,
                        uint3 p [[thread_position_in_grid]], uint3 size [[threads_per_grid]]) {
    uint i = (p.z * size.y + p.y) * size.x + p.x;
    float value = starts[i];
    for (uint j = 1; j < uint(length) && j <= p.x; ++j)
        if (forms[p.y * length + j] >= 0) value += starts[i - j];
    cover[i] = value;
}
