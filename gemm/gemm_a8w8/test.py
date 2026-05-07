"""Accuracy: aiter gemm_a8w8 (FP8 W8A8) vs torch reference. Per-row scales."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch
import aiter
from common.utils import info_banner, assert_close, DSV4_SHAPES


FP8_MAX = torch.finfo(torch.float8_e4m3fn).max


def main():
    info_banner("gemm_a8w8")
    torch.manual_seed(0)
    M, N, K = 256, 1024, DSV4_SHAPES["hidden_size"]
    a_bf = torch.randn(M, K, device="cuda", dtype=torch.bfloat16) * 0.5
    b_bf = torch.randn(N, K, device="cuda", dtype=torch.bfloat16) * 0.05

    # Per-row x_scale [M,1] and per-row w_scale [1,N] (so scale = x_scale @ w_scale broadcasts to [M,N])
    x_max = a_bf.abs().float().amax(dim=1, keepdim=True)
    x_scale = (x_max / FP8_MAX).contiguous()  # [M, 1]
    a_q = (a_bf.float() / x_scale).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)

    w_max = b_bf.abs().float().amax(dim=1, keepdim=True).T.contiguous()  # [1, N]
    w_scale = w_max / FP8_MAX
    w_q = (b_bf.float() / w_scale.T).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)

    y = aiter.gemm_a8w8(a_q, w_q, x_scale, w_scale, dtype=torch.bfloat16)

    # Reference
    raw = a_q.float() @ w_q.float().T  # [M, N]
    ref = (raw * (x_scale @ w_scale)).to(torch.bfloat16)
    assert_close(y, ref, rtol=1e-1, atol=1e-1, name="a8w8")
    print("OK")


if __name__ == "__main__":
    main()
