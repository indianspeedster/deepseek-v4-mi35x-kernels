"""Accuracy: aiter dynamic_per_tensor_quant fp8 (analogue of MLA per-tensor scale path)."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch
import aiter
from common.utils import info_banner, assert_close, DSV4_SHAPES


FP8_MAX = torch.finfo(torch.float8_e4m3fn).max


def main():
    info_banner("dynamic_per_tensor_quant fp8 (MLA-like)")
    torch.manual_seed(0)
    M, H = 4096, DSV4_SHAPES["kv_lora_rank"] + DSV4_SHAPES["qk_rope_head_dim"]
    x = torch.randn(M, H, device="cuda", dtype=torch.bfloat16) * 4.0

    q, s = aiter.per_tensor_quant(x, quant_dtype=torch.float8_e4m3fn)
    ref_scale = x.abs().max().float() / FP8_MAX
    print(f"  kernel_scale={s.item():.6f}  ref_scale={ref_scale.item():.6f}")
    # Tolerate small numerical differences in scale derivation
    assert abs(s.item() - ref_scale.item()) / max(ref_scale.item(), 1e-9) < 0.05

    deq = q.float() * s
    err = (deq - x.float()).abs().max().item()
    rel_err = err / x.float().abs().max().item()
    print(f"  dequant max abs err: {err:.3e}  rel_err: {rel_err:.3e}")
    # FP8 e4m3 has ~3-4 mantissa bits, so worst-case rel error ~6%
    assert rel_err < 0.1, f"rel_err {rel_err:.3e} > 0.1"
    print("OK")


if __name__ == "__main__":
    main()
