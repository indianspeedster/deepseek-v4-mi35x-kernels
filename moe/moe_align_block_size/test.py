"""Smoke + accuracy: aiter.moe_align_block_size.

KNOWN BUG: on gfx950 the upstream kernel hits
    VLLM_DevFuncAttribute_SET_MaxDynamicSharedMemorySize ... HIP error (invalid argument)
at csrc/kernels/moe_align_block_size_kernels.cu:156. The C++ code aborts the
process before any Python error path runs, so we skip *before* invocation on
gfx950. The kernel works on gfx942 (MI300x).
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch
import aiter
from common.utils import info_banner, DSV4_SHAPES, is_gfx95


def main():
    info_banner("moe_align_block_size")
    if is_gfx95():
        print("SKIP: known upstream gfx950 shmem-attribute HIP bug "
              "(moe_align_block_size_kernels.cu:156). Re-enable when AITER releases a fix.")
        sys.exit(77)

    torch.manual_seed(0)
    M, E, K = 4096, DSV4_SHAPES["num_experts"], DSV4_SHAPES["num_experts_per_tok"]
    block_size = 32
    topk_ids = torch.randint(0, E, (M, K), device="cuda", dtype=torch.int32)
    max_pad = M * K + E * block_size
    sorted_ids = torch.empty(max_pad, device="cuda", dtype=torch.int32)
    expert_ids = torch.empty(max_pad // block_size, device="cuda", dtype=torch.int32)
    token_nums = torch.empty(E, device="cuda", dtype=torch.int32)
    num_post = torch.empty(1, device="cuda", dtype=torch.int32)

    aiter.moe_align_block_size(topk_ids, E, block_size, sorted_ids, expert_ids, token_nums, num_post)

    npost = num_post.item()
    assert npost % block_size == 0
    assert token_nums.sum().item() == M * K
    print(f"  M={M} E={E} K={K}  npad={npost}")
    print("OK")


if __name__ == "__main__":
    main()
