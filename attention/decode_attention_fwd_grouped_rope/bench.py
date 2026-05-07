"""Benchmark aiter Triton decode_attention_fwd_grouped_rope."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch
from common.utils import info_banner, benchmark, fmt_stats, DSV4_SHAPES
from aiter.ops.triton.mla_decode_rope import decode_attention_fwd_grouped_rope


def main():
    info_banner("decode_attention_fwd_grouped_rope bench")
    nhead = DSV4_SHAPES["num_attention_heads"]
    kv_lora = DSV4_SHAPES["kv_lora_rank"]
    rope_d = DSV4_SHAPES["qk_rope_head_dim"]
    qk_head = kv_lora + rope_d

    for bs, ctx in [(1, 1024), (8, 4096), (32, 4096)]:
        q = torch.randn(bs, nhead, qk_head, device="cuda", dtype=torch.bfloat16)
        k_buffer = torch.randn(bs * ctx, 1, qk_head, device="cuda", dtype=torch.bfloat16)
        v_buffer = k_buffer[..., :kv_lora]
        o = torch.empty(bs, nhead, kv_lora, device="cuda", dtype=torch.bfloat16)
        kv_indptr = torch.zeros(bs + 1, dtype=torch.int32, device="cuda")
        kv_indptr[1:] = torch.full((bs,), ctx, dtype=torch.int32, device="cuda").cumsum(0)
        kv_indices = torch.arange(bs * ctx, dtype=torch.int32, device="cuda")
        k_pe_tokens = torch.randn(bs, rope_d, device="cuda", dtype=torch.bfloat16)
        cos_sin = torch.randn(ctx + 16, rope_d, device="cuda", dtype=torch.bfloat16)
        positions = torch.full((bs,), ctx - 1, dtype=torch.int64, device="cuda")
        nks = 8
        attn_logits = torch.empty(bs, nhead, nks, kv_lora + 1, device="cuda", dtype=torch.float32)
        sm_scale = 1.0 / (qk_head ** 0.5)
        try:
            st = benchmark(
                lambda: decode_attention_fwd_grouped_rope(
                    q, k_buffer, v_buffer, o, kv_indptr, kv_indices, k_pe_tokens,
                    kv_lora, rope_d, cos_sin, positions, attn_logits,
                    num_kv_splits=nks, sm_scale=sm_scale, use_rope=True),
                label=f"bs={bs} ctx={ctx} nh={nhead}",
            )
            print(fmt_stats(st))
        except Exception as e:
            print(f"  bs={bs} ctx={ctx}: ERROR {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
