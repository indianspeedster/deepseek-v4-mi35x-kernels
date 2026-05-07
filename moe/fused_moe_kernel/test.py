"""Accuracy: sglang Triton fused_moe (full MoE block) vs torch reference.

Uses sglang.srt.layers.moe.fused_moe_triton.fused_experts which orchestrates
the underlying fused_moe_kernel Triton kernel. Requires server-args + DSv4
submode env to be set.
"""
import os
os.environ.setdefault("SGLANG_DSV4_2604_SUBMODE", "")

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch
import torch.nn.functional as F
from common.utils import info_banner, DSV4_SHAPES


class _MockServerArgs:
    enable_deterministic_inference = False
    moe_runner_backend = "triton"
    enable_dp_attention = False
    enable_dp_lm_head = False
    sm_group_num = 0
    moe_a2a_backend = None
    quantization = None
    weight_loader = None


def _init_globals():
    import sglang.srt.server_args as sa
    sa._global_server_args = _MockServerArgs()


def main():
    info_banner("fused_moe (sglang triton)")
    _init_globals()
    from sglang.srt.layers.moe.fused_moe_triton.fused_moe import fused_experts
    from sglang.srt.layers.moe.topk import StandardTopKOutput
    from sglang.srt.layers.moe.moe_runner import MoeRunnerConfig

    torch.manual_seed(0)
    M, H, moe_inter, E, K = 8, 256, 512, 8, 2
    x = torch.randn(M, H, device="cuda", dtype=torch.bfloat16) * 0.1
    w1 = torch.randn(E, 2 * moe_inter, H, device="cuda", dtype=torch.bfloat16) * 0.05
    w2 = torch.randn(E, H, moe_inter, device="cuda", dtype=torch.bfloat16) * 0.05

    gating = torch.randn(M, E, device="cuda", dtype=torch.float32)
    probs = torch.softmax(gating, dim=-1)
    w, idx = torch.topk(probs, K, dim=-1)
    w = w / w.sum(dim=-1, keepdim=True)
    topk_out = StandardTopKOutput(
        topk_weights=w.to(torch.float32),
        topk_ids=idx.to(torch.int32),
        router_logits=gating,
    )
    cfg = MoeRunnerConfig(num_experts=E, num_local_experts=E, hidden_size=H,
                          intermediate_size_per_partition=moe_inter, top_k=K,
                          activation="silu", is_gated=True, inplace=False)
    out = fused_experts(x, w1, w2, topk_out, cfg)

    # torch reference
    ref = torch.zeros_like(x, dtype=torch.float32)
    for m in range(M):
        for k in range(K):
            e = idx[m, k].item()
            gate_up = x[m].float() @ w1[e].float().T
            gate, up = gate_up.chunk(2, dim=-1)
            inter = F.silu(gate) * up
            ref[m] += w[m, k].item() * (inter @ w2[e].float().T)

    err = (out.float() - ref).abs().max().item()
    rel = err / ref.abs().max().item()
    print(f"  M={M} E={E} K={K}  max_abs={err:.3e}  rel={rel:.3e}")
    assert rel < 5e-2
    print("OK")


if __name__ == "__main__":
    main()
