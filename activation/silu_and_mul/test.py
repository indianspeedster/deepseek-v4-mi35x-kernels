"""Accuracy: aiter.silu_and_mul vs torch reference. Used for SwiGLU FFN gate."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch
import torch.nn.functional as F
import aiter
from common.utils import info_banner, assert_close, DSV4_SHAPES


def main():
    info_banner("silu_and_mul")
    torch.manual_seed(0)
    M, N = 4096, DSV4_SHAPES["moe_intermediate_size"]
    x = torch.randn(M, 2 * N, device="cuda", dtype=torch.bfloat16)
    out = torch.empty(M, N, device="cuda", dtype=torch.bfloat16)

    aiter.silu_and_mul(out, x)

    a, b = x.chunk(2, dim=-1)
    ref = F.silu(a.float()) * b.float()
    assert_close(out, ref.to(torch.bfloat16), rtol=2e-2, atol=2e-2, name="silu_and_mul")
    print("OK")


if __name__ == "__main__":
    main()
