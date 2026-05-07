"""Smoke: aiter Triton decode_attention_fwd_grouped_rope shape/finite check."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch
from common.utils import info_banner, DSV4_SHAPES
from aiter.ops.triton.mla_decode_rope import decode_attention_fwd_grouped_rope


def main():
    info_banner("decode_attention_fwd_grouped_rope")
    torch.manual_seed(0)
    bs = 2
    nhead = 16
    kv_lora = DSV4_SHAPES["kv_lora_rank"]
    rope_d = DSV4_SHAPES["qk_rope_head_dim"]
    qk_head = kv_lora + rope_d
    ctx = 256

    q = torch.randn(bs, nhead, qk_head, device="cuda", dtype=torch.bfloat16)
    k_buffer = torch.randn(bs * ctx, 1, qk_head, device="cuda", dtype=torch.bfloat16)
    v_buffer = k_buffer[..., :kv_lora]
    o = torch.empty(bs, nhead, kv_lora, device="cuda", dtype=torch.bfloat16)
    kv_indptr = torch.tensor([0, ctx, 2 * ctx], dtype=torch.int32, device="cuda")
    kv_indices = torch.arange(2 * ctx, dtype=torch.int32, device="cuda")
    k_pe_tokens = torch.randn(bs, rope_d, device="cuda", dtype=torch.bfloat16)
    cos_sin = torch.randn(ctx + 16, rope_d, device="cuda", dtype=torch.bfloat16)
    positions = torch.tensor([ctx - 1, ctx - 1], dtype=torch.int64, device="cuda")
    num_kv_splits = 8
    attn_logits = torch.empty(bs, nhead, num_kv_splits, kv_lora + 1, device="cuda", dtype=torch.float32)

    sm_scale = 1.0 / (qk_head ** 0.5)
    try:
        decode_attention_fwd_grouped_rope(
            q, k_buffer, v_buffer, o, kv_indptr, kv_indices, k_pe_tokens,
            kv_lora, rope_d, cos_sin, positions, attn_logits,
            num_kv_splits=num_kv_splits, sm_scale=sm_scale, use_rope=True,
        )
        assert torch.isfinite(o.float()).all()
        print(f"  out shape={tuple(o.shape)} finite=ok")
        print("OK (shape/finite)")
    except Exception as e:
        print(f"  ERR: {type(e).__name__}: {e}")
        raise


if __name__ == "__main__":
    main()
