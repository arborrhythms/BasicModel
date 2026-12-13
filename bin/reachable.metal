// One work item per stream. Each node enters the queue at most once,
// including when the same child is held by several parents.
#include <metal_stdlib>
using namespace metal;
kernel void reachable(device uchar* seen, device int* queue,
                      device const long* edges, device const uchar* starts,
                      constant int& n, uint b [[thread_position_in_grid]]) {
    int base = int(b) * n;
    int end = 0;
    for (int j = 0; j < n; ++j) {
        seen[base + j] = starts[base + j];
        if (starts[base + j]) queue[base + end++] = j;
    }
    for (int head = 0; head < end; ++head) {
        int parent = base + queue[base + head];
        for (int k = 0; k < 2; ++k) {
            long child = edges[2 * parent + k];
            if (child >= 0 && child < n && !seen[base + child]) {
                seen[base + child] = 1;
                queue[base + end++] = int(child);
            }
        }
    }
}
