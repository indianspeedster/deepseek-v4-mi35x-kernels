"""Bench skeleton for aiter custom all-reduce. Requires multi-GPU launch."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch
import aiter
from common.utils import info_banner, benchmark, fmt_stats


def main():
    info_banner("custom_all_reduce bench")
    if not torch.distributed.is_initialized():
        print("SKIP: needs torchrun --nproc_per_node=8 for meaningful timing.")
        sys.exit(77)
    for n in [1024, 16384, 262144, 2 * 1024 * 1024]:
        x = torch.randn(n, device="cuda", dtype=torch.bfloat16)
        st = benchmark(lambda: aiter.all_reduce_asm(x), label=f"n={n}")
        print(fmt_stats(st))


if __name__ == "__main__":
    main()
