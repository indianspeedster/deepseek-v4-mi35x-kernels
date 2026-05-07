"""Accuracy: sglang per_token_group_quant_fp8 (Triton). Splits row into K/group_size groups, scales each."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch
from common.utils import info_banner, assert_close, DSV4_SHAPES
from sglang.srt.layers.quantization.fp8_kernel import per_token_group_quant_fp8


FP8_MAX = torch.finfo(torch.float8_e4m3fn).max


def torch_ref(x, group_size, eps=1e-10):
    M, K = x.shape
    G = K // group_size
    xg = x.float().reshape(M, G, group_size)
    amax = xg.abs().amax(dim=-1, keepdim=True).clamp(min=eps)
    scale = amax / FP8_MAX
    qg = (xg / scale).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    q = qg.reshape(M, K)
    s = scale.reshape(M, G).to(torch.float32)
    return q, s


def main():
    info_banner("per_token_group_quant_fp8")
    torch.manual_seed(0)
    M, K, group = 4096, DSV4_SHAPES["hidden_size"], 128
    x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16) * 4.0

    q, s = per_token_group_quant_fp8(x, group)
    qref, sref = torch_ref(x, group)

    # FP8 scales differ in numerical handling between kernels (e.g. eps clamp);
    # compare via dequantized output instead
    deq_kern = q.float() * s.repeat_interleave(group, dim=-1)
    deq_ref  = qref.float() * sref.repeat_interleave(group, dim=-1)
    diff = (deq_kern - deq_ref).abs().max().item()
    rel_diff = diff / x.float().abs().max().item()
    print(f"  dequant max diff: {diff:.3e}  rel: {rel_diff:.3e}")
    # FP8 e4m3 group quant: ~6% rel error worst case
    assert rel_diff < 0.1, f"rel dequant diverged: {rel_diff:.3e}"
    print("OK")


if __name__ == "__main__":
    main()
