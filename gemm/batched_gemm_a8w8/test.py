"""Accuracy: aiter batched_gemm_a8w8 (INT8 W8A8) vs torch reference."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch
import aiter
from common.utils import info_banner, assert_close, DSV4_SHAPES


def main():
    info_banner("batched_gemm_a8w8 (int8)")
    torch.manual_seed(0)
    B, M, K, N = 4, 256, DSV4_SHAPES["hidden_size"], 1024
    a_bf = torch.randn(B, M, K, device="cuda", dtype=torch.bfloat16) * 0.1
    b_bf = torch.randn(B, N, K, device="cuda", dtype=torch.bfloat16) * 0.1

    x_max = a_bf.abs().float().amax(dim=2, keepdim=True)
    x_scale = (x_max / 127).contiguous()  # [B, M, 1]
    a_q = (a_bf.float() / x_scale).round().clamp(-128, 127).to(torch.int8)

    w_max = b_bf.abs().float().amax(dim=2, keepdim=True).transpose(-1, -2).contiguous()  # [B, 1, N]
    w_scale = w_max / 127
    w_q = (b_bf.float() / w_scale.transpose(-1, -2)).round().clamp(-128, 127).to(torch.int8)
    out = torch.empty(B, M, N, device="cuda", dtype=torch.bfloat16)

    aiter.batched_gemm_a8w8(a_q, w_q, x_scale, w_scale, out)
    raw = (a_q.float() @ w_q.float().transpose(-1, -2))
    ref = (raw * (x_scale @ w_scale)).to(torch.bfloat16)
    assert_close(out, ref, rtol=5e-2, atol=5e-2, name="batched_a8w8_int8")
    print("OK")


if __name__ == "__main__":
    main()
