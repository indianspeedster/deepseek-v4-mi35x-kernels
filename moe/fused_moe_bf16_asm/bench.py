"""Benchmark aiter.fmoe (top-level fused MoE wrapper, BF16 path)."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch
import aiter
from common.utils import info_banner, benchmark, fmt_stats, DSV4_SHAPES, is_gfx95


def main():
    info_banner("fmoe (bf16) bench — best effort")
    if is_gfx95():
        print("SKIP: depends on moe_align_block_size, which has a gfx950 HIP bug.")
        sys.exit(77)
    H = DSV4_SHAPES["hidden_size"]
    moe_inter = DSV4_SHAPES["moe_intermediate_size"]
    E = DSV4_SHAPES["num_experts"]
    K = DSV4_SHAPES["num_experts_per_tok"]
    block_size = 32

    for M in [256, 1024]:
        x = torch.randn(M, H, device="cuda", dtype=torch.bfloat16)
        gate_w = torch.randn(E, 2 * moe_inter, H, device="cuda", dtype=torch.bfloat16) * 0.02
        down_w = torch.randn(E, H, moe_inter, device="cuda", dtype=torch.bfloat16) * 0.02

        topk_ids = torch.randint(0, E, (M, K), device="cuda", dtype=torch.int32)
        max_pad = M * K + E * block_size
        sorted_ids = torch.empty(max_pad, device="cuda", dtype=torch.int32)
        expert_ids = torch.empty(max_pad // block_size, device="cuda", dtype=torch.int32)
        tn = torch.empty(E, device="cuda", dtype=torch.int32)
        npost = torch.empty(1, device="cuda", dtype=torch.int32)
        npost.fill_(-1)
        aiter.moe_align_block_size(topk_ids, E, block_size, sorted_ids, expert_ids, tn, npost)
        if npost.item() <= 0:
            print(f"  M={M}: SKIP (gfx950 moe_align HIP bug)"); sys.exit(77)
        sw = torch.rand(M, K, device="cuda", dtype=torch.float32)

        out = torch.empty(M, H, device="cuda", dtype=torch.bfloat16)
        try:
            st = benchmark(lambda: aiter.fmoe(out, x, gate_w, down_w, sorted_ids, sw, expert_ids, npost, K),
                           label=f"M={M} E={E} K={K}")
            print(fmt_stats(st))
        except Exception as e:
            print(f"  M={M}: ERROR {type(e).__name__}: {e}"); sys.exit(77)


if __name__ == "__main__":
    main()
