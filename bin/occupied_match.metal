#include <metal_stdlib>
using namespace metal;

// One bank shared by all streams. Do not fetch any coordinates for an
// idle slot or a named observation. Anonymous comparisons stop as soon
// as the accumulated squared distance rules out an exact match.
kernel void occupied_match(device float *distances, device const float *keys,
                           device const float *values, device const bool *occupied,
                           device const long *names, device const long *bank,
                           device const long *orders, device const long *source_orders,
                           constant int &width, uint2 p [[thread_position_in_grid]],
                           uint2 size [[threads_per_grid]]) {
    uint i = p.y * size.x + p.x;
    float distance = INFINITY;
    if (occupied[p.y]) {
        long name = names[p.y];
        if (name != -1) {
            if (bank[p.x] == name) distance = 0.f;
        } else if (source_orders[p.y] >= 0 && source_orders[p.y] == orders[p.x]) {
            float total = 0.f;
            for (int j = 0; j < width; ++j) {
                float delta = values[p.y * width + j] - keys[p.x * width + j];
                total += delta * delta;
                if (total > 1.01e-10f) break;
            }
            if (sqrt(total) <= 1.e-5f) distance = total;
        }
    }
    distances[i] = distance;
}
