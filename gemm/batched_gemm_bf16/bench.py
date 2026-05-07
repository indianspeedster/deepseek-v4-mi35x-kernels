"""Benchmark aiter batched_gemm_bf16."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch
import aiter
from common.utils import info_banner, benchmark, fmt_stats, DSV4_SHAPES


def main():
    info_banner("batched_gemm_bf16 bench")
    for B, M, K, N in [(8, 64, 4096, 1024), (4, 256, DSV4_SHAPES["hidden_size"], 1024)]:
        A = torch.randn(B, M, K, device="cuda", dtype=torch.bfloat16)
        Bw = torch.randn(B, N, K, device="cuda", dtype=torch.bfloat16)
        out = torch.empty(B, M, N, device="cuda", dtype=torch.bfloat16)
        st = benchmark(lambda: aiter.batched_gemm_bf16(A, Bw, out),
                       label=f"B={B} M={M} N={N} K={K}")
        print(fmt_stats(st))


if __name__ == "__main__":
    main()
