"""Accuracy: aiter.mla.mla_decode_fwd (absorbed MLA decode) vs torch reference.

Uses page_size=1 (one token per page), so kv_indices map directly onto KV rows
and the kernel/reference layouts match exactly.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch
import aiter
import aiter.mla as mla
from common.utils import info_banner, DSV4_SHAPES


def torch_mla_decode_ref(q, kv_buffer, qo_indptr, kv_indptr, kv_indices,
                          sm_scale, kv_lora_rank):
    bs = qo_indptr.shape[0] - 1
    kvc = torch.index_select(kv_buffer.squeeze(1), 0, kv_indices.long())
    outs = []
    for b in range(bs):
        qs = q[qo_indptr[b]:qo_indptr[b+1]]
        kvb = kvc[kv_indptr[b]:kv_indptr[b+1]]
        v = kvb[..., :kv_lora_rank]
        attn = (qs.float() @ kvb.float().T) * sm_scale
        s_q, nh, s_k = attn.shape
        m = torch.ones(s_q, s_k, dtype=torch.bool, device=q.device).tril(diagonal=s_k - s_q)
        bias = torch.zeros(s_q, s_k, device=q.device).masked_fill_(~m, float("-inf"))
        attn = attn + bias.unsqueeze(1)
        p = torch.softmax(attn, dim=-1)
        outs.append(torch.einsum("qhk,kd->qhd", p, v.float()))
    return torch.cat(outs, dim=0).to(q.dtype)


def main():
    info_banner("mla_decode_fwd")
    torch.manual_seed(0)
    bs = 4
    decode_qlen = 1
    ctx = 256
    nhead = 16
    kv_lora = DSV4_SHAPES["kv_lora_rank"]
    rope_d = DSV4_SHAPES["qk_rope_head_dim"]
    qk_head = kv_lora + rope_d
    page_size = 1
    num_page = bs * ctx

    qo_indptr = torch.zeros(bs + 1, dtype=torch.int32, device="cuda")
    kv_indptr = torch.zeros(bs + 1, dtype=torch.int32, device="cuda")
    qo_indptr[1:] = torch.full((bs,), decode_qlen, dtype=torch.int32, device="cuda").cumsum(0)
    kv_indptr[1:] = torch.full((bs,), ctx, dtype=torch.int32, device="cuda").cumsum(0)
    kv_indices = torch.arange(num_page, dtype=torch.int32, device="cuda")
    kv_last_page_lens = torch.ones(bs, dtype=torch.int32, device="cuda")

    total_q = qo_indptr[-1].item()
    q = torch.randn(total_q, nhead, qk_head, device="cuda", dtype=torch.bfloat16)
    kv_buffer = torch.randn(num_page * page_size, 1, qk_head, device="cuda", dtype=torch.bfloat16)
    out = torch.empty(total_q, nhead, kv_lora, device="cuda", dtype=torch.bfloat16)
    sm_scale = 1.0 / (qk_head ** 0.5)

    mla.mla_decode_fwd(q, kv_buffer.view(num_page, page_size, 1, qk_head), out,
                        qo_indptr, kv_indptr, kv_indices, kv_last_page_lens,
                        max_seqlen_q=decode_qlen, sm_scale=sm_scale)

    ref = torch_mla_decode_ref(q, kv_buffer, qo_indptr, kv_indptr, kv_indices, sm_scale, kv_lora)
    rmse = ((out.float() - ref.float()) ** 2).mean().sqrt().item()
    cos = 1 - 2 * (out.float() * ref.float()).sum().item() / max(
        ((out.float() ** 2).sum() + (ref.float() ** 2).sum()).item(), 1e-9)
    print(f"  bs={bs} ctx={ctx} nh={nhead} kv_lora={kv_lora} rope={rope_d}")
    print(f"  RMSE={rmse:.3e}  cos_diff={cos:.3e}")
    assert cos < 1e-4, f"cos_diff too large: {cos}"
    print("OK")


if __name__ == "__main__":
    main()
