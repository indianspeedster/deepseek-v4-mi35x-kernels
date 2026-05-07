"""Sanity: aiter.greedy_sample (ROCm-native). sgl_kernel's top_k/top_p are CUDA-only.

DSv4 on ROCm uses aiter sampling kernels (greedy/random/mixed) — top-k/top-p path
is implemented at a higher level via top_k_renorm_prob + multinomial / mixed_sample.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch
import aiter
from common.utils import info_banner, DSV4_SHAPES


def main():
    info_banner("greedy_sample (aiter)")
    torch.manual_seed(0)
    bs = 64
    V = DSV4_SHAPES["vocab_size"]
    logits = torch.randn(bs, V, device="cuda", dtype=torch.float32)
    out = torch.empty(bs, device="cuda", dtype=torch.int32)
    aiter.greedy_sample(out, logits)

    ref = logits.argmax(dim=-1).to(torch.int32)
    diff = (out != ref).sum().item()
    print(f"  bs={bs} V={V}  greedy mismatch: {diff}/{bs}")
    assert diff == 0
    print("OK")


if __name__ == "__main__":
    main()
