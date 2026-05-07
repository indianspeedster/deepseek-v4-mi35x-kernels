"""Accuracy: aiter static_per_tensor_quant fp8 (offline scale)."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch
import aiter
from common.utils import info_banner, assert_close, DSV4_SHAPES


FP8_MAX = torch.finfo(torch.float8_e4m3fn).max


def main():
    info_banner("static_per_tensor_quant fp8")
    torch.manual_seed(0)
    M, H = 4096, DSV4_SHAPES["hidden_size"]
    x = torch.randn(M, H, device="cuda", dtype=torch.bfloat16) * 4.0
    fixed_scale = torch.tensor([x.abs().max().item() / FP8_MAX], device="cuda", dtype=torch.float32)

    q, s = aiter.per_tensor_quant(x, scale=fixed_scale, quant_dtype=torch.float8_e4m3fn)

    ref = (x.float() / fixed_scale).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    deq_q = q.float() * fixed_scale
    deq_ref = ref.float() * fixed_scale
    assert_close(deq_q, deq_ref, rtol=5e-2, atol=5e-2, name="dequantized")
    print("OK")


if __name__ == "__main__":
    main()
