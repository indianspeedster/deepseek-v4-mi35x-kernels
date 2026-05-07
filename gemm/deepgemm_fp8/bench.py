"""Benchmark aiter.deepgemm. gfx942 only."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import random
import torch
import aiter
from aiter.jit.utils.chip_info import get_gfx
from aiter.ops.shuffle import shuffle_weight
from common.utils import info_banner, benchmark, fmt_stats


def main():
    info_banner("deepgemm bench")
    if get_gfx() != "gfx942":
        print(f"SKIP: deepgemm has no {get_gfx()} kernel yet."); sys.exit(77)
    torch.cuda.set_device(0)
    quant_dtype = aiter.dtypes.fp8
    torch_quant = aiter.get_torch_quant(quant_dtype)
    for num_groups, expect_m, k, n in [(4, 64, 1024, 1024), (8, 128, 4096, 4096), (8, 256, 7168, 2048)]:
        max_m = 256 if expect_m < 128 else 2 * expect_m
        x = torch.randn((num_groups, max_m, k), device="cuda", dtype=torch.bfloat16)
        weight = torch.randn((num_groups, n, k), device="cuda", dtype=torch.bfloat16)
        out = torch.zeros((num_groups, max_m, n), device="cuda", dtype=torch.bfloat16)
        x, x_scale = torch_quant(x, quant_dtype=quant_dtype)
        weight, w_scale = torch_quant(weight, quant_dtype=quant_dtype)
        masked_m = torch.tensor([int(expect_m * random.uniform(0.7, 1.3)) for _ in range(num_groups)],
                                 device="cuda", dtype=torch.int)
        weightshuffle = shuffle_weight(weight, layout=(16, 16))
        st = benchmark(
            lambda: aiter.deepgemm(x, weightshuffle, out, masked_m, x_scale, w_scale),
            label=f"groups={num_groups} m={expect_m} n={n} k={k}",
        )
        print(fmt_stats(st))


if __name__ == "__main__":
    main()
