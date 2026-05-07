"""Self-consistency: round-trip aiter per_tensor_quant fp8 ↔ dequant. Stand-in for NSA dequant_k_cache."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch
import aiter
from common.utils import info_banner, DSV4_SHAPES


def main():
    info_banner("dequantize_k_cache (round-trip)")
    torch.manual_seed(0)
    pages, page_size, H = 256, 64, DSV4_SHAPES["kv_lora_rank"] + DSV4_SHAPES["qk_rope_head_dim"]
    x = torch.randn(pages * page_size, H, device="cuda", dtype=torch.bfloat16) * 2.0

    q, s = aiter.per_tensor_quant(x, quant_dtype=torch.float8_e4m3fn)
    deq = q.float() * s
    err = (deq - x.float()).abs().max().item()
    print(f"  pages={pages} page_size={page_size} H={H}  max round-trip err={err:.3e}")
    assert err < 1.0
    print("OK")


if __name__ == "__main__":
    main()
