"""Benchmark aiter gemm_a16w16 (BF16 GEMM)."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch
import aiter
from common.utils import info_banner, benchmark, fmt_stats, DSV4_SHAPES


def main():
    info_banner("gemm_a16w16 bench")
    H = DSV4_SHAPES["hidden_size"]
    I = DSV4_SHAPES["intermediate_size"]
    shapes = [
        ("ffn_gate_up", H, 2 * I),
        ("ffn_down",    I, H),
    ]
    for label, K, N in shapes:
        for M in [16, 256, 4096]:
            A = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
            B = torch.randn(N, K, device="cuda", dtype=torch.bfloat16)
            out = torch.empty(M, N, device="cuda", dtype=torch.bfloat16)
            try:
                st = benchmark(lambda: aiter.gemm_a16w16(A, B, out, splitK=1),
                               label=f"{label} M={M:>5} N={N} K={K}")
                print(fmt_stats(st))
            except Exception as e:
                print(f"  {label} M={M}: ERROR {e}")


if __name__ == "__main__":
    main()
