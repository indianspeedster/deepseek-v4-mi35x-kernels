"""Accuracy: aiter batched_gemm_bf16 vs torch matmul."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch
import aiter
from common.utils import info_banner, assert_close, DSV4_SHAPES


def main():
    info_banner("batched_gemm_bf16")
    torch.manual_seed(0)
    B, M, K, N = 4, 256, DSV4_SHAPES["hidden_size"], 1024
    A = torch.randn(B, M, K, device="cuda", dtype=torch.bfloat16) * 0.05
    Bw = torch.randn(B, N, K, device="cuda", dtype=torch.bfloat16) * 0.05
    out = torch.empty(B, M, N, device="cuda", dtype=torch.bfloat16)

    aiter.batched_gemm_bf16(A, Bw, out)
    ref = torch.matmul(A.float(), Bw.float().transpose(-1, -2))
    assert_close(out, ref.to(torch.bfloat16), rtol=2e-2, atol=2e-2, name="batched_bf16")
    print("OK")


if __name__ == "__main__":
    main()
