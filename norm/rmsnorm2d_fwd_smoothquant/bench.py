"""Benchmark aiter.rmsnorm2d_fwd_with_smoothquant."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch
import aiter
from common.utils import info_banner, benchmark, fmt_stats, DSV4_SHAPES


def main():
    info_banner("rmsnorm2d_fwd_with_smoothquant bench")
    H = DSV4_SHAPES["hidden_size"]
    for M in [1, 16, 256, 4096, 16384]:
        x = torch.randn(M, H, device="cuda", dtype=torch.bfloat16)
        w = torch.randn(H, device="cuda", dtype=torch.bfloat16)
        xscale = torch.ones(H, device="cuda", dtype=torch.float32)
        yscale = torch.empty(M, 1, device="cuda", dtype=torch.float32)
        out = torch.empty(M, H, device="cuda", dtype=torch.int8)
        s = benchmark(
            lambda: aiter.rmsnorm2d_fwd_with_smoothquant(out, x, xscale, yscale, w, 1e-6),
            label=f"M={M:>5}",
        )
        print(fmt_stats(s))


if __name__ == "__main__":
    main()
