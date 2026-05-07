"""Benchmark sglang Triton apply_rotary_emb_triton."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch
from common.utils import info_banner, benchmark, fmt_stats, DSV4_SHAPES
from sglang.srt.layers.deepseek_v4_rope import apply_rotary_emb_triton


def main():
    info_banner("apply_rotary_emb_triton bench")
    nh = DSV4_SHAPES["num_attention_heads"]
    D = DSV4_SHAPES["qk_rope_head_dim"]
    for bs in [1, 16, 1024, 4096, 16384]:
        x = torch.randn(bs, nh, D, device="cuda", dtype=torch.bfloat16)
        theta = DSV4_SHAPES["rope_theta"]
        freqs = 1.0 / (theta ** (torch.arange(0, D, 2, device="cuda").float() / D))
        t = torch.arange(bs, device="cuda").float()
        freqs_cis = torch.polar(torch.ones_like(torch.outer(t, freqs)), torch.outer(t, freqs))
        s = benchmark(lambda: apply_rotary_emb_triton(x, freqs_cis), label=f"bs={bs:>5} nh={nh} D={D}")
        print(fmt_stats(s))


if __name__ == "__main__":
    main()
