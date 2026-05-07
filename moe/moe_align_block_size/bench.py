"""Benchmark aiter.moe_align_block_size — pre-emptively skipped on gfx950 (HIP bug)."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch
import aiter
from common.utils import info_banner, benchmark, fmt_stats, DSV4_SHAPES, is_gfx95


def main():
    info_banner("moe_align_block_size bench")
    if is_gfx95():
        print("SKIP: gfx950 shmem-attribute HIP bug aborts the kernel; see test.py.")
        sys.exit(77)
    E = DSV4_SHAPES["num_experts"]
    K = DSV4_SHAPES["num_experts_per_tok"]
    block_size = 32
    for M in [16, 256, 4096, 16384]:
        topk_ids = torch.randint(0, E, (M, K), device="cuda", dtype=torch.int32)
        max_pad = M * K + E * block_size
        s_ids = torch.empty(max_pad, device="cuda", dtype=torch.int32)
        e_ids = torch.empty(max_pad // block_size, device="cuda", dtype=torch.int32)
        tn = torch.empty(E, device="cuda", dtype=torch.int32)
        npost = torch.empty(1, device="cuda", dtype=torch.int32)
        st = benchmark(lambda: aiter.moe_align_block_size(topk_ids, E, block_size, s_ids, e_ids, tn, npost),
                       label=f"M={M:>5} E={E} K={K}")
        print(fmt_stats(st))


if __name__ == "__main__":
    main()
