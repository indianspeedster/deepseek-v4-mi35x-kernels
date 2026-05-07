"""Benchmark aiter static per-tensor fp8 quant."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch
import aiter
from common.utils import info_banner, benchmark, fmt_stats, DSV4_SHAPES


FP8_MAX = torch.finfo(torch.float8_e4m3fn).max


def main():
    info_banner("static_per_tensor_quant fp8 bench")
    H = DSV4_SHAPES["hidden_size"]
    for M in [1, 16, 256, 4096, 16384]:
        x = torch.randn(M, H, device="cuda", dtype=torch.bfloat16)
        scale = torch.tensor([1.0 / FP8_MAX], device="cuda", dtype=torch.float32)
        s = benchmark(
            lambda: aiter.per_tensor_quant(x, scale=scale, quant_dtype=torch.float8_e4m3fn),
            label=f"M={M:>5}",
        )
        print(fmt_stats(s))


if __name__ == "__main__":
    main()
