"""Benchmark aiter.mla.mla_decode_fwd at DSv4 shapes (page_size=1, contiguous KV)."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch
import aiter
import aiter.mla as mla
from common.utils import info_banner, benchmark, fmt_stats, DSV4_SHAPES


def main():
    info_banner("mla_decode_fwd bench")
    nhead = DSV4_SHAPES["num_attention_heads"]
    kv_lora = DSV4_SHAPES["kv_lora_rank"]
    rope_d = DSV4_SHAPES["qk_rope_head_dim"]
    qk_head = kv_lora + rope_d
    page_size = 1

    for bs, ctx in [(1, 1024), (8, 4096), (32, 4096), (128, 8192)]:
        num_page = bs * ctx
        qo_indptr = torch.zeros(bs + 1, dtype=torch.int32, device="cuda")
        kv_indptr = torch.zeros(bs + 1, dtype=torch.int32, device="cuda")
        qo_indptr[1:] = torch.ones(bs, dtype=torch.int32, device="cuda").cumsum(0)
        kv_indptr[1:] = torch.full((bs,), ctx, dtype=torch.int32, device="cuda").cumsum(0)
        kv_indices = torch.arange(num_page, dtype=torch.int32, device="cuda")
        kv_last_page_lens = torch.ones(bs, dtype=torch.int32, device="cuda")

        total_q = qo_indptr[-1].item()
        q = torch.randn(total_q, nhead, qk_head, device="cuda", dtype=torch.bfloat16)
        kv_buffer = torch.randn(num_page, 1, qk_head, device="cuda", dtype=torch.bfloat16)
        out = torch.empty(total_q, nhead, kv_lora, device="cuda", dtype=torch.bfloat16)
        sm_scale = 1.0 / (qk_head ** 0.5)

        st = benchmark(
            lambda: mla.mla_decode_fwd(q, kv_buffer.view(num_page, page_size, 1, qk_head),
                                        out, qo_indptr, kv_indptr, kv_indices, kv_last_page_lens,
                                        max_seqlen_q=1, sm_scale=sm_scale),
            label=f"bs={bs:>3} ctx={ctx:>5} nh={nhead}",
        )
        print(fmt_stats(st))


if __name__ == "__main__":
    main()
