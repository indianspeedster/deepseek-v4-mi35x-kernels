"""Accuracy: aiter.rmsnorm2d_fwd_with_add (fused residual+rmsnorm) vs torch ref."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch
import aiter
from common.utils import info_banner, assert_close, DSV4_SHAPES


def torch_ref(x, residual_in, w, eps):
    res_out = (x.float() + residual_in.float()).to(x.dtype)
    var = res_out.float().pow(2).mean(dim=-1, keepdim=True)
    out = (res_out.float() * torch.rsqrt(var + eps)).to(x.dtype) * w
    return out, res_out


def main():
    info_banner("rmsnorm2d_fwd_with_add")
    torch.manual_seed(0)
    M, H, eps = 4096, DSV4_SHAPES["hidden_size"], 1e-6
    x = torch.randn(M, H, device="cuda", dtype=torch.bfloat16) * 0.5
    res_in = torch.randn(M, H, device="cuda", dtype=torch.bfloat16) * 0.5
    w = torch.randn(H, device="cuda", dtype=torch.bfloat16) * 0.1 + 1.0

    out = torch.empty_like(x)
    res_out = torch.empty_like(x)
    aiter.rmsnorm2d_fwd_with_add(out, x, res_in, res_out, w, eps)

    ref_out, ref_res = torch_ref(x, res_in, w, eps)
    assert_close(out, ref_out, rtol=2e-2, atol=2e-2, name="out")
    assert_close(res_out, ref_res, rtol=2e-3, atol=2e-3, name="residual_out")
    print("OK")


if __name__ == "__main__":
    main()
