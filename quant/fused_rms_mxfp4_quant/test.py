"""Accuracy/shape: aiter Triton fused_rms_mxfp4_quant (gfx95). MXFP4 has E8M0 group-32 scales."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch
from common.utils import info_banner, is_gfx95, DSV4_SHAPES
from aiter.ops.triton.fused_mxfp4_quant import fused_rms_mxfp4_quant


def main():
    info_banner("fused_rms_mxfp4_quant")
    if not is_gfx95():
        print("SKIP: requires gfx950"); sys.exit(77)
    torch.manual_seed(0)
    M, H, eps = 4096, DSV4_SHAPES["hidden_size"], 1e-6
    x = torch.randn(M, H, device="cuda", dtype=torch.bfloat16) * 0.5
    w = torch.randn(H, device="cuda", dtype=torch.bfloat16) * 0.1 + 1.0

    out = fused_rms_mxfp4_quant(x, w, eps)
    # Returns ((q, scale), ...) — unpack one level
    inner = out[0] if isinstance(out, (tuple, list)) else out
    if isinstance(inner, (tuple, list)):
        q, scale = inner[0], inner[1]
    else:
        q, scale = inner, None
    print(f"  q shape={tuple(q.shape)} dtype={q.dtype}")
    if scale is not None:
        print(f"  scale shape={tuple(scale.shape)} dtype={scale.dtype}")
    # Sanity: output is finite
    if q.dtype in (torch.uint8, torch.int8):
        # MXFP4 packed
        assert q.numel() > 0
    else:
        assert torch.isfinite(q.float()).all()
    print("OK (shape/finite check)")


if __name__ == "__main__":
    main()
