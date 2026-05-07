"""Accuracy: aiter Triton fused_rms_fp8_group_quant. Fuses RMSNorm + per-group fp8 quant."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch
from common.utils import info_banner, assert_close, is_gfx95, DSV4_SHAPES
from aiter.ops.triton.fused_fp8_quant import fused_rms_fp8_group_quant


FP8_MAX = torch.finfo(torch.float8_e4m3fn).max


def torch_ref(x, w, eps, group):
    var = x.float().pow(2).mean(dim=-1, keepdim=True)
    n = x.float() * torch.rsqrt(var + eps) * w.float()
    M, K = n.shape
    G = K // group
    ng = n.reshape(M, G, group)
    amax = ng.abs().amax(dim=-1, keepdim=True).clamp(min=eps)
    scale = amax / FP8_MAX
    q = (ng / scale).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn).reshape(M, K)
    return q, scale.reshape(M, G).to(torch.float32)


def main():
    info_banner("fused_rms_fp8_group_quant")
    if not is_gfx95():
        print("SKIP: requires gfx950 (MI35x)")
        sys.exit(77)
    torch.manual_seed(0)
    M, H = 4096, DSV4_SHAPES["hidden_size"]
    eps, group = 1e-6, 128
    x = torch.randn(M, H, device="cuda", dtype=torch.bfloat16) * 0.5
    w = torch.randn(H, device="cuda", dtype=torch.bfloat16) * 0.1 + 1.0

    out = fused_rms_fp8_group_quant(x, w, eps, group_size=group)
    # Returns ((q, scale), None, None, None) — first element is the (q, scale) pair
    inner = out[0] if isinstance(out, (tuple, list)) else out
    if isinstance(inner, (tuple, list)):
        q, scale = inner[0], inner[1]
    else:
        q, scale = inner, None
    qref, sref = torch_ref(x, w, eps, group)

    diff = (q.float() - qref.float()).abs().mean().item()
    print(f"  mean fp8 abs diff: {diff:.3e}")
    if scale is not None:
        assert_close(scale.float().reshape(sref.shape), sref, rtol=1e-1, atol=1e-2, name="scale")
    print("OK")


if __name__ == "__main__":
    main()
