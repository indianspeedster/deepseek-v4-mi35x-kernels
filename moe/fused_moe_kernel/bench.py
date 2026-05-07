"""Benchmark sglang Triton fused_moe (fused_experts + fused_moe_kernel) at DSv4 MoE shapes."""
import os
os.environ.setdefault("SGLANG_DSV4_2604_SUBMODE", "")

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch
from common.utils import info_banner, benchmark, fmt_stats, DSV4_SHAPES


class _MockServerArgs:
    enable_deterministic_inference = False
    moe_runner_backend = "triton"
    enable_dp_attention = False
    enable_dp_lm_head = False
    sm_group_num = 0
    moe_a2a_backend = None
    quantization = None
    weight_loader = None


def main():
    info_banner("fused_moe bench")
    import sglang.srt.server_args as sa
    sa._global_server_args = _MockServerArgs()
    from sglang.srt.layers.moe.fused_moe_triton.fused_moe import fused_experts
    from sglang.srt.layers.moe.topk import StandardTopKOutput
    from sglang.srt.layers.moe.moe_runner import MoeRunnerConfig

    # Use 1/4 of DSv4's expert count to fit in available GPU memory after the test run
    H = DSV4_SHAPES["hidden_size"]
    moe_inter = DSV4_SHAPES["moe_intermediate_size"]
    E = min(32, DSV4_SHAPES["num_experts"])
    K = DSV4_SHAPES["num_experts_per_tok"]

    # Allocate weights once (15GB at full E=256); iterate over M
    w1 = torch.randn(E, 2 * moe_inter, H, device="cuda", dtype=torch.bfloat16) * 0.02
    w2 = torch.randn(E, H, moe_inter, device="cuda", dtype=torch.bfloat16) * 0.02
    for M in [16, 256, 4096]:
        x = torch.randn(M, H, device="cuda", dtype=torch.bfloat16)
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
        try:
            st = benchmark(lambda: fused_experts(x, w1, w2, topk_out, cfg),
                           label=f"M={M:>5} E={E} K={K} H={H}")
            print(fmt_stats(st))
        except Exception as e:
            print(f"  M={M}: ERROR {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
