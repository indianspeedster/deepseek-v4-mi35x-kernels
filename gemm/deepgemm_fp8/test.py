"""Smoke for aiter.deepgemm — gfx942-only in upstream AITER.

The upstream test (aiter/op_tests/test_deepgemm.py:46) explicitly returns early
unless `get_gfx() == "gfx942"`, so the kernel has no gfx950 path yet. We import
+ print signature, then skip on gfx950.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import inspect
import aiter
from aiter.jit.utils.chip_info import get_gfx
from common.utils import info_banner


def main():
    info_banner("deepgemm")
    print(f"  signature: {inspect.signature(aiter.deepgemm)}")
    if get_gfx() != "gfx942":
        print(f"SKIP: deepgemm has no {get_gfx()} kernel yet (upstream gates on gfx942 only).")
        sys.exit(77)
    # gfx942 path — exercise the kernel
    import torch, random
    from aiter.ops.shuffle import shuffle_weight
    torch.cuda.set_device(0)
    torch.manual_seed(0)

    num_groups, expect_m, k, n = 4, 64, 1024, 1024
    quant_dtype = aiter.dtypes.fp8
    max_m = 256 if expect_m < 128 else 2 * expect_m
    x = torch.randn((num_groups, max_m, k), device="cuda", dtype=torch.bfloat16)
    weight = torch.randn((num_groups, n, k), device="cuda", dtype=torch.bfloat16)
    out = torch.zeros((num_groups, max_m, n), device="cuda", dtype=torch.bfloat16)

    torch_quant = aiter.get_torch_quant(quant_dtype)
    x, x_scale = torch_quant(x, quant_dtype=quant_dtype)
    weight, w_scale = torch_quant(weight, quant_dtype=quant_dtype)

    masked_m = torch.empty((num_groups,), device="cuda", dtype=torch.int)
    for j in range(num_groups):
        masked_m[j] = int(expect_m * random.uniform(0.7, 1.3))
    weightshuffle = shuffle_weight(weight, layout=(16, 16))

    aiter.deepgemm(x, weightshuffle, out, masked_m, x_scale, w_scale)
    torch.cuda.synchronize()
    print(f"  num_groups={num_groups} expect_m={expect_m} k={k} n={n}  out absmean={out.float().abs().mean().item():.3e}")
    assert torch.isfinite(out.float()).all()
    print("OK")


if __name__ == "__main__":
    main()
