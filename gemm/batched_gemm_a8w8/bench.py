"""Benchmark aiter batched_gemm_a8w8 (INT8)."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch
import aiter
from common.utils import info_banner, benchmark, fmt_stats, DSV4_SHAPES


def main():
    info_banner("batched_gemm_a8w8 (int8) bench")
    for B, M, K, N in [(8, 64, 4096, 1024), (4, 256, DSV4_SHAPES["hidden_size"], 1024)]:
        a = torch.randn(B, M, K, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(B, N, K, device="cuda", dtype=torch.bfloat16)
        x_scale = (a.abs().float().amax(dim=2, keepdim=True) / 127).contiguous()
        a_q = (a.float() / x_scale).round().clamp(-128, 127).to(torch.int8)
        w_scale = (b.abs().float().amax(dim=2, keepdim=True).transpose(-1, -2).contiguous() / 127)
        w_q = (b.float() / w_scale.transpose(-1, -2)).round().clamp(-128, 127).to(torch.int8)
        out = torch.empty(B, M, N, device="cuda", dtype=torch.bfloat16)
        st = benchmark(lambda: aiter.batched_gemm_a8w8(a_q, w_q, x_scale, w_scale, out),
                       label=f"B={B} M={M} N={N} K={K}")
        print(fmt_stats(st))


if __name__ == "__main__":
    main()
