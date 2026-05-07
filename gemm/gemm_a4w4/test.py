"""Accuracy: aiter.gemm_a4w4 (MXFP4 W4A4) vs torch reference using fp4_utils.

Recipe:
  - aiter.get_triton_quant(QuantType.per_1x32) packs bf16 → mxfp4 + e8m0 scales
  - shuffle_weight(w, layout=(16,16)) preshuffles weight for the asm kernel
  - run kernel with bpreshuffle=True
  - reference uses fp4_utils.mxfp4_to_f32 + fp4_utils.e8m0_to_f32 on UN-shuffled packed
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch
import aiter
from aiter import dtypes
from aiter.ops.shuffle import shuffle_weight
from aiter.utility import fp4_utils
from common.utils import info_banner, is_gfx95


SCALE_GROUP_SIZE = 32


def main():
    info_banner("gemm_a4w4")
    if not is_gfx95():
        print("SKIP: gemm_a4w4 unsupported on gfx942"); sys.exit(77)
    torch.cuda.set_device(0)
    torch.manual_seed(0)

    M, N, K = 256, 1024, 4096
    dtype = dtypes.bf16
    quant_func = aiter.get_triton_quant(aiter.QuantType.per_1x32)

    x = torch.randn((M, K), device="cuda", dtype=dtype)
    w = torch.randn((N, K), device="cuda", dtype=dtype)

    # Un-shuffled packed (for reference)
    xq_ref, x_scales_ref = quant_func(x, shuffle=False)
    wq_ref, w_scales_ref = quant_func(w, shuffle=False)
    # Shuffled packed (for kernel)
    xq_k, x_scales_k = quant_func(x, shuffle=True)
    wq_k, w_scales_k = quant_func(w, shuffle=True)
    wshuffle = shuffle_weight(wq_k, layout=(16, 16))

    out = aiter.gemm_a4w4(xq_k, wshuffle, x_scales_k, w_scales_k, bpreshuffle=True)

    # Reference
    x_f32 = fp4_utils.mxfp4_to_f32(xq_ref)
    w_f32 = fp4_utils.mxfp4_to_f32(wq_ref)
    xs = x_scales_ref.view(torch.uint8)[:M].repeat_interleave(SCALE_GROUP_SIZE, dim=1)
    ws = w_scales_ref.view(torch.uint8)[:N].repeat_interleave(SCALE_GROUP_SIZE, dim=1)
    ref = ((x_f32 * fp4_utils.e8m0_to_f32(xs)) @
           (w_f32 * fp4_utils.e8m0_to_f32(ws)).T).to(dtype)[:M, :N]

    err = (out.float() - ref.float()).abs().max().item()
    rel = err / max(ref.float().abs().max().item(), 1e-9)
    print(f"  M={M} N={N} K={K}  max_abs={err:.3e}  rel={rel:.3e}")
    assert rel < 5e-2, f"rel diverged: {rel}"
    print("OK")


if __name__ == "__main__":
    main()
