"""Integer-only bounded parse traversal for the compact phrase writer."""
from functools import cache

import torch


@torch.library.custom_op('basicmodel::phrase_walk', mutates_args=())
def walk(edges: torch.Tensor, root: torch.Tensor, refs: torch.Tensor, width: int) -> torch.Tensor:
    """Emit node address, argument role and arity, followed by pending depth."""
    from CompactSTM import take
    n = width
    stack = root[:, None].expand(-1, n+1)
    size = (root >= 0).long()
    idx = torch.arange(n+1, device=root.device)[None]
    role_stack = torch.zeros_like(stack)
    rows = []
    for step in range(n):
        valid = size > 0
        top = (size-1).clamp_min(0)
        node = take(stack, top).clamp_min(0)
        role = take(role_stack, top)
        link = take(refs, node) if step else torch.zeros_like(root)
        child = take(edges, node)
        children = (child >= 0) & (valid & (link == 0))[:, None]
        arity = children.long().sum(-1)
        left = (idx == (top+children[:, 1].long())[:, None]) & children[:, :1]
        right = idx == top[:, None]
        stack = torch.where(left, child[:, :1], torch.where(right, child[:, 1:], stack))
        role_stack = torch.where(left, 2*step+1, torch.where(right, 2*step+2, role_stack))
        size = top + arity
        rows.append(torch.stack((torch.where(valid, node, -1), torch.where(valid, role, 0), arity), 1))
    rows.append(size[:, None].expand(-1, 3))
    return torch.stack(rows, 1).int()


@walk.register_fake
def _shape(edges, root, refs, width):
    return root.new_empty(len(root), width+1, 3, dtype=torch.int32)


@cache
def _kernel(mx):
    # One independent stack per stream. No vocabulary or floating-point
    # inputs. Only the presence of a generation link influences traversal.
    return mx.fast.metal_kernel(
        name='compact_phrase_walk', input_names=['edges', 'roots', 'linked'],
        output_names=['rows'], source="""
        const int lane = thread_position_in_grid.x;
        int stack[N+1], roles[N+1];
        stack[0] = roots[lane];
        roles[0] = 0;
        int depth = stack[0] >= 0 ? 1 : 0;
        int dst = lane * (N+1)*3;
        for (int i = 0; i < N; ++i) {
            int node = -1, role = 0, count = 0;
            if (depth) {
                --depth;
                node = stack[depth];
                role = roles[depth];
                if (node >= C) {
                    node = -1;
                    depth = N+1;
                    rows[dst] = -1;
                    rows[dst+1] = rows[dst+2] = 0;
                    for (int j = i+1; j < N; ++j) {
                        dst += 3;
                        rows[dst] = -1;
                        rows[dst+1] = rows[dst+2] = 0;
                    }
                    dst += 3;
                    break;
                }
                int at = lane*C + node;
                if (!i || !linked[at]) {
                    for (int side = 1; side >= 0; --side) {
                        int next = edges[2*at+side];
                        if (next >= 0) {
                            stack[depth] = next;
                            roles[depth++] = 2*i+1+side;
                            ++count;
                        }
                    }
                }
            }
            rows[dst++] = node;
            rows[dst++] = role;
            rows[dst++] = count;
        }
        rows[dst] = rows[dst+1] = rows[dst+2] = depth;
        """)


def mlx_walk(mx, edges, root, refs, width):
    b, c, _ = edges.shape
    return _kernel(mx)(inputs=[edges.astype(mx.int32), root.astype(mx.int32), refs != 0],
                       template=[('N', width), ('C', c)], grid=(b, 1, 1),
                       threadgroup=(min(b, 32), 1, 1), output_shapes=[(b, width+1, 3)],
                       output_dtypes=[mx.int32])[0]
