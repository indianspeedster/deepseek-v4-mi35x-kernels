"""Benchmark aiter.silu_and_mul at DSv4 FFN/MoE shapes."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch
import aiter
from common.utils import info_banner, benchmark, fmt_stats, DSV4_SHAPES


def main():
    info_banner("silu_and_mul bench")
    for N, label in [
        (DSV4_SHAPES["moe_intermediate_size"], "moe_inter"),
        (DSV4_SHAPES["intermediate_size"], "ffn_inter"),
    ]:
        for M in [16, 256, 4096, 16384]:
            x = torch.randn(M, 2 * N, device="cuda", dtype=torch.bfloat16)
            out = torch.empty(M, N, device="cuda", dtype=torch.bfloat16)
            s = benchmark(lambda: aiter.silu_and_mul(out, x), label=f"{label} M={M:>5} N={N}")
            print(fmt_stats(s))


if __name__ == "__main__":
    main()
