"""Benchmark per-tensor fp8 quant at MLA KV (lora+rope) widths."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch
import aiter
from common.utils import info_banner, benchmark, fmt_stats, DSV4_SHAPES


def main():
    info_banner("per_tensor_quant_mla_fp8 bench")
    H = DSV4_SHAPES["kv_lora_rank"] + DSV4_SHAPES["qk_rope_head_dim"]
    for M in [16, 256, 4096, 16384, 65536]:
        x = torch.randn(M, H, device="cuda", dtype=torch.bfloat16)
        s = benchmark(
            lambda: aiter.per_tensor_quant(x, quant_dtype=torch.float8_e4m3fn),
            label=f"M={M:>6} H={H}",
        )
        print(fmt_stats(s))


if __name__ == "__main__":
    main()
