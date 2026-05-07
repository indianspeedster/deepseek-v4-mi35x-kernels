"""Benchmark aiter.greedy_sample / random_sample / mixed_sample (ROCm-native sampling)."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch
import aiter
from common.utils import info_banner, benchmark, fmt_stats, DSV4_SHAPES


def main():
    info_banner("aiter sampling bench")
    V = DSV4_SHAPES["vocab_size"]
    for bs in [1, 16, 64, 256, 1024]:
        logits = torch.randn(bs, V, device="cuda", dtype=torch.float32)
        out = torch.empty(bs, device="cuda", dtype=torch.int32)
        st = benchmark(lambda: aiter.greedy_sample(out, logits), label=f"greedy bs={bs:>4} V={V}")
        print(fmt_stats(st))


if __name__ == "__main__":
    main()
