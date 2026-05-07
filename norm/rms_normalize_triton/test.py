"""Accuracy: aiter.rmsnorm2d_fwd vs torch RMSNorm reference."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch
import aiter
from common.utils import info_banner, assert_close, DSV4_SHAPES


def torch_rmsnorm(x, w, eps):
    var = x.float().pow(2).mean(dim=-1, keepdim=True)
    return (x.float() * torch.rsqrt(var + eps)).to(x.dtype) * w


def main():
    info_banner("rmsnorm2d_fwd")
    torch.manual_seed(0)
    M, H, eps = 4096, DSV4_SHAPES["hidden_size"], 1e-6
    x = torch.randn(M, H, device="cuda", dtype=torch.bfloat16) * 0.5
    w = torch.randn(H, device="cuda", dtype=torch.bfloat16) * 0.1 + 1.0

    y = aiter.rmsnorm2d_fwd(x, w, eps)
    ref = torch_rmsnorm(x, w, eps)
    assert_close(y, ref, rtol=2e-2, atol=2e-2, name="rmsnorm2d_fwd")
    print("OK")


if __name__ == "__main__":
    main()
