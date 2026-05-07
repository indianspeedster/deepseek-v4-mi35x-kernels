"""Accuracy: aiter.topk_softmax vs torch reference. Used for MoE expert routing."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch
import aiter
from common.utils import info_banner, assert_close, DSV4_SHAPES


def torch_ref(gating, k, renorm):
    p = torch.softmax(gating.float(), dim=-1)
    w, idx = torch.topk(p, k, dim=-1)
    if renorm:
        w = w / w.sum(dim=-1, keepdim=True)
    return w, idx


def main():
    info_banner("topk_softmax")
    torch.manual_seed(0)
    M = 4096
    E = DSV4_SHAPES["num_experts"]
    K = DSV4_SHAPES["num_experts_per_tok"]

    gating = torch.randn(M, E, device="cuda", dtype=torch.float32)
    w = torch.empty(M, K, device="cuda", dtype=torch.float32)
    idx = torch.empty(M, K, device="cuda", dtype=torch.int32)
    tok_exp = torch.empty(M, K, device="cuda", dtype=torch.int32)

    aiter.topk_softmax(w, idx, tok_exp, gating, True)
    w_ref, idx_ref = torch_ref(gating, K, True)

    # Indices may be in different order if logits are tied; sort both.
    w_s, w_si = torch.sort(w, dim=-1, descending=True)
    wr_s, wri = torch.sort(w_ref, dim=-1, descending=True)
    assert_close(w_s, wr_s, rtol=2e-3, atol=2e-3, name="weights (sorted)")

    idx_set = torch.sort(idx, dim=-1)[0]
    idxr_set = torch.sort(idx_ref.int(), dim=-1)[0]
    diff = (idx_set != idxr_set).float().mean().item()
    print(f"  index set mismatch frac: {diff:.4f}")
    assert diff < 0.01
    print("OK")


if __name__ == "__main__":
    main()
