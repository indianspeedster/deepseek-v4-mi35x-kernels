"""Accuracy: aiter Triton batched_gemm_afp4wfp4_pre_quant.

The kernel takes BF16 x (no pre-quant), packed mxfp4 w, e8m0 w_scales, and
internally quantizes x to MXFP4 before the GEMM. Reference uses bf16 x against
dequantized w, so error reflects MXFP4 quant of the activation (~10% rel error).
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch
from aiter.ops.triton.batched_gemm_afp4wfp4_pre_quant import batched_gemm_afp4wfp4_pre_quant
from aiter.utility import fp4_utils
from common.utils import info_banner, is_gfx95


SCALE_GROUP_SIZE = 32


def main():
    info_banner("batched_gemm_afp4wfp4_pre_quant")
    if not is_gfx95():
        print("SKIP: gfx950 only"); sys.exit(77)
    torch.cuda.set_device(0)
    torch.manual_seed(5)

    B, M, N, K = 2, 256, 1024, 4096
    x = torch.randn(B, M, K, device="cuda", dtype=torch.bfloat16)
    # Pack mxfp4 weights (N,K/2 uint8, with each byte holding two e2m1 values)
    w_low = torch.randint(0, 16, (B, N, K // 2), dtype=torch.uint8, device="cuda")
    w_high = torch.randint(0, 16, (B, N, K // 2), dtype=torch.uint8, device="cuda")
    w = w_low | (w_high << 4)
    # E8M0 scales [B, N, K/SCALE_GROUP_SIZE], stored as transposed-then-back
    w_scales = torch.randint(124, 128, (B, K // SCALE_GROUP_SIZE, N), dtype=torch.uint8,
                              device="cuda").transpose(1, 2).contiguous()

    out = batched_gemm_afp4wfp4_pre_quant(x, w, w_scales, dtype=torch.bfloat16)

    # Reference: dequant w, BF16 GEMM
    w_f32 = fp4_utils.mxfp4_to_f32(w.reshape(-1, K // 2)).reshape(B, N, K)
    w_scales_full = w_scales.repeat_interleave(SCALE_GROUP_SIZE, dim=-1)
    w_dequant = w_f32 * fp4_utils.e8m0_to_f32(w_scales_full)
    ref = torch.einsum("bmk,bnk->bmn", x.float(), w_dequant).to(torch.bfloat16)

    err = (out.float() - ref.float()).abs().max().item()
    rel = err / max(ref.float().abs().max().item(), 1e-9)
    print(f"  B={B} M={M} N={N} K={K}  max_abs={err:.3e}  rel={rel:.3e}")
    # MXFP4 activation quant: expect ~12% rel error
    assert rel < 0.2, f"rel diverged: {rel}"
    print("OK")


if __name__ == "__main__":
    main()
