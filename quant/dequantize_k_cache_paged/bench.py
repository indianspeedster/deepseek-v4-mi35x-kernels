"""Benchmark fp8 KV-cache quant (proxy for dequant_k_cache_paged)."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch
import aiter
from common.utils import info_banner, benchmark, fmt_stats, DSV4_SHAPES


def main():
    info_banner("dequantize_k_cache_paged bench (quant proxy)")
    H = DSV4_SHAPES["kv_lora_rank"] + DSV4_SHAPES["qk_rope_head_dim"]
    for tokens in [4096, 16384, 65536, 262144]:
        x = torch.randn(tokens, H, device="cuda", dtype=torch.bfloat16)
        st = benchmark(lambda: aiter.per_tensor_quant(x, quant_dtype=torch.float8_e4m3fn), label=f"tokens={tokens}")
        print(fmt_stats(st))


if __name__ == "__main__":
    main()
