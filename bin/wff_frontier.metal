// The same per-lane schedule runs as a CPU kernel or one Metal threadgroup.
// Only thread zero builds the dependency order. Each feature then owns
// its two evidence lanes for the entire traversal, including both ports.
#ifdef __METAL_VERSION__
#include <metal_stdlib>
using namespace metal;
#define GLOBAL device
#define SHARED threadgroup
inline float narrow_bf(float x) {
    uint bits = as_type<uint>(x);
    return as_type<float>((bits + 0x7fffu + ((bits >> 16) & 1u)) & 0xffff0000u);
}
kernel void wff_tail(
#else
#include <stdint.h>
#include <stdbool.h>
#define GLOBAL
#define SHARED
#include <string.h>
static float narrow_bf(float x) {
    uint32_t bits;
    memcpy(&bits, &x, sizeof bits);
    bits = (bits + 0x7fffu + ((bits >> 16) & 1u)) & 0xffff0000u;
    memcpy(&x, &bits, sizeof x);
    return x;
}
void wff_tail(
#endif
    GLOBAL float *values, GLOBAL bool *ready, GLOBAL int *steps,
    GLOBAL const int *links, GLOBAL const bool *valid, GLOBAL const bool *wanted,
    GLOBAL const bool *negate, GLOBAL const bool *identity, GLOBAL const float *code,
    GLOBAL const float *weights, GLOBAL const int *target,
    GLOBAL const int *left_route, GLOBAL const int *right_route,
    GLOBAL const float *mass, GLOBAL const int *quant,
#ifdef __METAL_VERSION__
    constant int &nodes, constant int &width, constant int &bf16, constant int &assignments,
    uint lane [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const int stride = 128;
#else
    int nodes, int width, int bf16, int assignments, int batch) {
    const int tid = 0, stride = 1;
    for (int lane = 0; lane < batch; ++lane) {
#endif
    // MLX_FRONTIER_BEGIN
    SHARED int order[256];
    SHARED int count;
    int base = lane * nodes;
    if (tid == 0) {
        int root = target[lane], depth = 0;
        count = 0;
        while (root >= 0 && root < nodes && !ready[base + root] && depth < nodes) {
            int first = count;
            for (int i = base; i < base + nodes; ++i) {
                if (ready[i] || !valid[i] || !wanted[i]) continue;
                int a = links[2*i], b = links[2*i + 1];
                if (a < 0 || a >= nodes || b < -1 || b >= nodes) continue;
                if (ready[base + a] && (b < 0 || ready[base + b])) order[count++] = i;
            }
            if (count == first) {
                depth = nodes; // malformed or cyclic
                break;
            }
            for (int i = first; i < count; ++i) ready[order[i]] = true;
            ++depth;
        }
        steps[lane] = depth;
    }
#ifdef __METAL_VERSION__
    threadgroup_barrier(mem_flags::mem_threadgroup);
#endif
    for (int j = tid; j < width && count; j += stride) {
        for (int k = 0; k < count; ++k) {
            int i = order[k], a = links[2*i], b = links[2*i + 1];
            int out = 2 * (i * width + j);
            int left = 2 * ((base + a) * width + j);
            float key = code[i * width + j];
            key = key < 0 ? 0 : (key > 1 ? 1 : key);
            float w[4];
            for (int t = 0; t < 4; ++t) {
                float lo = weights[t * width + j], hi = weights[(4+t) * width + j];
                w[t] = key < .5f ? lo + key * (hi-lo) : hi - (1-key) * (hi-lo);
            }
            if (assignments) {
                // Route both children under the same assignment. Only
                // marginalize at the declared scope's elimination point.
                for (int p = 0; p < 2; ++p) {
                    float lanes[16];
                    for (int h = 0; h < assignments; ++h) {
                        int slot = i * assignments + h;
                        int l = left_route[slot], r = right_route[slot];
                        l = l >= 0 && l < assignments ? l : 0;
                        r = r >= 0 && r < assignments ? r : 0;
                        int ix = 2 * (((base+a)*assignments+l)*width+j);
                        float x = values[ix+p], v;
                        if (identity[i]) v = x;
                        else if (b < 0) v = negate[i] ? values[ix+1-p] : x*w[3];
                        else {
                            float y = values[2 * (((base+b)*assignments+r)*width+j)+p];
                            float product = bf16 ? narrow_bf(x*y) : x*y;
                            v = w[0]*x + w[1]*y + w[2]*product;
                        }
                        lanes[h] = bf16 ? narrow_bf(v) : v;
                    }
                    for (int h = 0; h < assignments; ++h) {
                        int slot = i*assignments+h;
                        float sum = 0, low = 1, high = 0;
                        for (int z = 0; z < assignments; ++z) {
                            float m = mass[slot*assignments+z];
                            if (m > 0) {
                                sum += m*lanes[z];
                                if (lanes[z] < low) low = lanes[z];
                                if (lanes[z] > high) high = lanes[z];
                            }
                        }
                        float v = quant[i] == 1 ? (p ? low : high) :
                                  quant[i] == 2 ? (p ? high : low) : sum;
                        values[2*(slot*width+j)+p] = bf16 ? narrow_bf(v) : v;
                    }
                }
                continue;
            }
            for (int p = 0; p < 2; ++p) {
                float x = values[left+p];
                if (identity[i]) values[out+p] = x;
                else if (b < 0) values[out+p] = negate[i] ? values[left+1-p] : x*w[3];
                else {
                    float y = values[2 * ((base+b)*width+j)+p];
                    // Pi multiplies the two input lanes before Sigma widens.
                    float product = bf16 ? narrow_bf(x*y) : x*y;
                    values[out+p] = w[0]*x + w[1]*y + w[2]*product;
                }
                if (bf16) values[out+p] = narrow_bf(values[out+p]);
            }
        }
    }
    // MLX_FRONTIER_END
#ifndef __METAL_VERSION__
    }
#endif
}
