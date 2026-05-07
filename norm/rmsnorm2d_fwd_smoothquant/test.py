"""Accuracy: aiter.rmsnorm2d_fwd_with_smoothquant (rmsnorm + smoothquant int8/fp8)."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch
import aiter
from common.utils import info_banner, assert_close, DSV4_SHAPES


def torch_rmsnorm(x, w, eps):
    var = x.float().pow(2).mean(dim=-1, keepdim=True)
    return x.float() * torch.rsqrt(var + eps) * w.float()


def main():
    info_banner("rmsnorm2d_fwd_with_smoothquant")
    torch.manual_seed(0)
    M, H, eps = 4096, DSV4_SHAPES["hidden_size"], 1e-6
    x = torch.randn(M, H, device="cuda", dtype=torch.bfloat16) * 0.5
    w = torch.randn(H, device="cuda", dtype=torch.bfloat16) * 0.1 + 1.0
    xscale = torch.ones(H, device="cuda", dtype=torch.float32)
    yscale = torch.empty(M, 1, device="cuda", dtype=torch.float32)
    out = torch.empty(M, H, device="cuda", dtype=torch.int8)

    aiter.rmsnorm2d_fwd_with_smoothquant(out, x, xscale, yscale, w, eps)

    # Reference: rmsnorm * xscale, then per-row dynamic int8 with absmax/127
    ref_smooth = torch_rmsnorm(x, w, eps) * xscale
    ref_yscale = ref_smooth.abs().amax(dim=-1, keepdim=True) / 127.0
    ref_int8 = torch.round(ref_smooth / ref_yscale).clamp(-128, 127).to(torch.int8)

    # Allow some skew due to fused vs eager order
    diff = (out.float() - ref_int8.float()).abs()
    bad_frac = (diff > 1).float().mean().item()
    print(f"  int8 mismatch fraction (>1): {bad_frac:.4f}")
    assert bad_frac < 0.01, f"too many off-by-more-than-1 mismatches: {bad_frac}"
    assert_close(yscale, ref_yscale, rtol=5e-2, atol=5e-3, name="yscale")
    print("OK")


if __name__ == "__main__":
    main()
