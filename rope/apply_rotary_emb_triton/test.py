"""Accuracy: sglang's Triton apply_rotary_emb_triton (used in DSv4 MLA RoPE)."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch
from common.utils import info_banner, assert_close, DSV4_SHAPES

from sglang.srt.layers.deepseek_v4_rope import apply_rotary_emb_triton


def torch_apply_rotary_3d(x, cos, sin):
    """x: [bs, nh, D]. cos/sin: [bs, D/2]. Apply rotation per (real,imag) pair along D."""
    bs, nh, D = x.shape
    x_pair = x.float().reshape(bs, nh, D // 2, 2)
    x_re = x_pair[..., 0]   # [bs, nh, D/2]
    x_im = x_pair[..., 1]
    c = cos.unsqueeze(1)    # [bs, 1, D/2]
    s = sin.unsqueeze(1)    # [bs, 1, D/2]
    out_re = x_re * c - x_im * s
    out_im = x_re * s + x_im * c
    out = torch.stack([out_re, out_im], dim=-1).reshape(bs, nh, D)
    return out.to(x.dtype)


def main():
    info_banner("apply_rotary_emb_triton")
    torch.manual_seed(0)
    bs = 256
    nh = 16
    D = DSV4_SHAPES["qk_rope_head_dim"]
    x = torch.randn(bs, nh, D, device="cuda", dtype=torch.bfloat16)
    theta_base = DSV4_SHAPES["rope_theta"]
    freqs = 1.0 / (theta_base ** (torch.arange(0, D, 2, device="cuda").float() / D))
    t = torch.arange(bs, device="cuda").float()
    angles = torch.outer(t, freqs)  # [bs, D/2]
    freqs_cis = torch.polar(torch.ones_like(angles), angles)  # complex [bs, D/2]
    cos = freqs_cis.real
    sin = freqs_cis.imag

    y = apply_rotary_emb_triton(x.clone(), freqs_cis)
    ref = torch_apply_rotary_3d(x, cos, sin)

    assert_close(y, ref, rtol=2e-2, atol=2e-2, name="rope")
    print("OK")


if __name__ == "__main__":
    main()
