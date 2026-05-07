"""Benchmark per_token_group_quant_fp8."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch
from common.utils import info_banner, benchmark, fmt_stats, DSV4_SHAPES
from sglang.srt.layers.quantization.fp8_kernel import per_token_group_quant_fp8


def main():
    info_banner("per_token_group_quant_fp8 bench")
    K = DSV4_SHAPES["hidden_size"]
    group = 128
    for M in [1, 16, 256, 4096, 16384]:
        x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
        s = benchmark(lambda: per_token_group_quant_fp8(x, group), label=f"M={M:>5} K={K} g={group}")
        print(fmt_stats(s))


if __name__ == "__main__":
    main()
