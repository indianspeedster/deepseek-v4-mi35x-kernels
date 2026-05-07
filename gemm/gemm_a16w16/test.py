"""Accuracy: aiter gemm_a16w16 (BF16 GEMM) vs torch matmul."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch
import aiter
from common.utils import info_banner, assert_close, DSV4_SHAPES


def main():
    info_banner("gemm_a16w16")
    torch.manual_seed(0)
    M, K, N = 256, DSV4_SHAPES["hidden_size"], DSV4_SHAPES["intermediate_size"]
    A = torch.randn(M, K, device="cuda", dtype=torch.bfloat16) * 0.1
    B = torch.randn(N, K, device="cuda", dtype=torch.bfloat16) * 0.1
    out = torch.empty(M, N, device="cuda", dtype=torch.bfloat16)

    aiter.gemm_a16w16(A, B, out, splitK=1)
    ref = A.float() @ B.float().T
    assert_close(out, ref.to(torch.bfloat16), rtol=2e-2, atol=2e-2, name="a16w16")
    print("OK")


if __name__ == "__main__":
    main()
