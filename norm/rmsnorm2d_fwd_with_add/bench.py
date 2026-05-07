"""Benchmark aiter.rmsnorm2d_fwd_with_add."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch
import aiter
from common.utils import info_banner, benchmark, fmt_stats, DSV4_SHAPES


def main():
    info_banner("rmsnorm2d_fwd_with_add bench")
    H = DSV4_SHAPES["hidden_size"]
    for M in [1, 16, 256, 4096, 16384]:
        x = torch.randn(M, H, device="cuda", dtype=torch.bfloat16)
        res_in = torch.randn(M, H, device="cuda", dtype=torch.bfloat16)
        w = torch.randn(H, device="cuda", dtype=torch.bfloat16)
        out = torch.empty_like(x)
        res_out = torch.empty_like(x)
        s = benchmark(
            lambda: aiter.rmsnorm2d_fwd_with_add(out, x, res_in, res_out, w, 1e-6),
            label=f"M={M:>5}",
        )
        print(fmt_stats(s))


if __name__ == "__main__":
    main()
