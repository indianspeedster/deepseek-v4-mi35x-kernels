"""Benchmark aiter gemm_a8w8 (FP8 W8A8) at DSv4 projection shapes."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch
import aiter
from common.utils import info_banner, benchmark, fmt_stats, DSV4_SHAPES


FP8_MAX = torch.finfo(torch.float8_e4m3fn).max
H = DSV4_SHAPES["hidden_size"]
I = DSV4_SHAPES["intermediate_size"]


def gen_quant_pair(M, N, K):
    a = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(N, K, device="cuda", dtype=torch.bfloat16)
    x_scale = (a.abs().float().amax(dim=1, keepdim=True) / FP8_MAX).contiguous()
    a_q = (a.float() / x_scale).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    w_scale = (b.abs().float().amax(dim=1, keepdim=True).T.contiguous() / FP8_MAX)
    w_q = (b.float() / w_scale.T).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    return a_q, w_q, x_scale, w_scale


def main():
    info_banner("gemm_a8w8 bench")
    shapes = [
        ("ffn_gate_up", H, 2 * I),
        ("ffn_down",    I, H),
        ("moe_gate_up", H, 2 * DSV4_SHAPES["moe_intermediate_size"]),
        ("moe_down",    DSV4_SHAPES["moe_intermediate_size"], H),
    ]
    for label, K_, N_ in shapes:
        for M in [16, 256, 4096]:
            a_q, w_q, x_s, w_s = gen_quant_pair(M, N_, K_)
            st = benchmark(lambda: aiter.gemm_a8w8(a_q, w_q, x_s, w_s, dtype=torch.bfloat16),
                           label=f"{label} M={M:>5} N={N_} K={K_}")
            print(fmt_stats(st))


if __name__ == "__main__":
    main()
