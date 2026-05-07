"""Benchmark MLA KV scatter/gather (proxy for set_mla_kv_buffer / _get_mla_kv_buffer)."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch
from common.utils import info_banner, benchmark, fmt_stats, DSV4_SHAPES


def main():
    info_banner("kv_buffer set/get bench")
    H = DSV4_SHAPES["kv_lora_rank"] + DSV4_SHAPES["qk_rope_head_dim"]
    pool_size = 1 << 18
    pool = torch.zeros(pool_size, 1, H, device="cuda", dtype=torch.bfloat16)
    for n in [16, 256, 4096, 16384]:
        indices = torch.randperm(pool_size, device="cuda")[:n].to(torch.int64)
        vals = torch.randn(n, 1, H, device="cuda", dtype=torch.bfloat16)
        st_set = benchmark(lambda: pool.index_copy_(0, indices, vals), label=f"set n={n:>5}")
        print(fmt_stats(st_set))
        st_get = benchmark(lambda: pool.index_select(0, indices), label=f"get n={n:>5}")
        print(fmt_stats(st_get))


if __name__ == "__main__":
    main()
