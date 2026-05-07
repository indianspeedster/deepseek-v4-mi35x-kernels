"""Benchmark aiter.gemm_a4w4 (MXFP4 W4A4) at DSv4 MoE shapes (gfx950 only)."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch
import aiter
from aiter import dtypes
from aiter.ops.shuffle import shuffle_weight
from common.utils import info_banner, benchmark, fmt_stats, is_gfx95, DSV4_SHAPES


def main():
    info_banner("gemm_a4w4 bench")
    if not is_gfx95():
        print("SKIP: gfx950 only"); sys.exit(77)
    torch.cuda.set_device(0)
    quant_func = aiter.get_triton_quant(aiter.QuantType.per_1x32)
    H = DSV4_SHAPES["hidden_size"]
    moe_inter = DSV4_SHAPES["moe_intermediate_size"]
    shapes = [
        ("moe_gate_up", H, 2 * moe_inter),
        ("moe_down",    moe_inter, H),
    ]
    for label, K, N in shapes:
        for M in [16, 256, 4096]:
            x = torch.randn((M, K), device="cuda", dtype=dtypes.bf16)
            w = torch.randn((N, K), device="cuda", dtype=dtypes.bf16)
            xq, x_scales = quant_func(x, shuffle=True)
            wq, w_scales = quant_func(w, shuffle=True)
            wshuffle = shuffle_weight(wq, layout=(16, 16))
            try:
                st = benchmark(
                    lambda: aiter.gemm_a4w4(xq, wshuffle, x_scales, w_scales, bpreshuffle=True),
                    label=f"{label} M={M:>5} N={N} K={K}",
                )
                print(fmt_stats(st))
            except Exception as e:
                print(f"  {label} M={M}: ERROR {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
