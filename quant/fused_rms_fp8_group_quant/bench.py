"""Benchmark fused_rms_fp8_group_quant (gfx95)."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch
from common.utils import info_banner, benchmark, fmt_stats, is_gfx95, DSV4_SHAPES
from aiter.ops.triton.fused_fp8_quant import fused_rms_fp8_group_quant


def main():
    info_banner("fused_rms_fp8_group_quant bench")
    if not is_gfx95():
        print("SKIP: requires gfx950"); sys.exit(77)
    H = DSV4_SHAPES["hidden_size"]
    for M in [1, 16, 256, 4096, 16384]:
        x = torch.randn(M, H, device="cuda", dtype=torch.bfloat16)
        w = torch.randn(H, device="cuda", dtype=torch.bfloat16)
        s = benchmark(lambda: fused_rms_fp8_group_quant(x, w, 1e-6, group_size=128), label=f"M={M:>5}")
        print(fmt_stats(s))


if __name__ == "__main__":
    main()
