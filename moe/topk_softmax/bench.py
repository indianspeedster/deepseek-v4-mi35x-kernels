"""Benchmark aiter.topk_softmax."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch
import aiter
from common.utils import info_banner, benchmark, fmt_stats, DSV4_SHAPES


def main():
    info_banner("topk_softmax bench")
    E = DSV4_SHAPES["num_experts"]
    K = DSV4_SHAPES["num_experts_per_tok"]
    for M in [16, 256, 4096, 16384]:
        gating = torch.randn(M, E, device="cuda", dtype=torch.float32)
        w = torch.empty(M, K, device="cuda", dtype=torch.float32)
        idx = torch.empty(M, K, device="cuda", dtype=torch.int32)
        te = torch.empty(M, K, device="cuda", dtype=torch.int32)
        st = benchmark(lambda: aiter.topk_softmax(w, idx, te, gating, True),
                       label=f"M={M:>5} E={E} K={K}")
        print(fmt_stats(st))


if __name__ == "__main__":
    main()
