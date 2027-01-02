"""Isolated CPU storage probe. Launch once per V so RSS peaks are independent."""
import json
import resource
import sys

import torch

from CompactSTM import Forest


def peak():
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss if sys.platform == 'darwin' else rss * 1024


def measure(v, batch=48, dim=64):
    before = peak()
    live = torch.zeros(batch, v, 2, dtype=torch.bfloat16)
    forest = Forest.empty(live, dim)
    graph = live.numel() * live.element_size()
    phrases = sum(t.numel()*t.element_size() for t in forest)
    return dict(V=v, graph=graph, forest=phrases, total=graph+phrases,
                paired_fields=8*graph, initial_rss=before, peak_rss=peak())


if __name__ == '__main__':
    print(json.dumps(measure(int(sys.argv[1]))))
