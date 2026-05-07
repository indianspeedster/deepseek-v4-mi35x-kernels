"""Sanity: aiter.random_sample (token sampling from logits w/ temperature)."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch
import aiter
from common.utils import info_banner, DSV4_SHAPES


def main():
    info_banner("random_sample (aiter)")
    torch.manual_seed(0)
    bs = 64
    V = DSV4_SHAPES["vocab_size"]
    logits = torch.randn(bs, V, device="cuda", dtype=torch.float32)
    temps = torch.full((bs,), 1.0, device="cuda", dtype=torch.float32)
    out = torch.empty(bs, device="cuda", dtype=torch.int32)

    aiter.random_sample(out, logits, temps)
    assert out.shape == (bs,)
    assert (out >= 0).all() and (out < V).all()
    print(f"  bs={bs} V={V}  unique tokens: {len(out.unique())}")
    print("OK")


if __name__ == "__main__":
    main()
