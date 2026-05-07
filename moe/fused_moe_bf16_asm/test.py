"""Smoke test for aiter fused_moe_bf16_asm (ASM-level fused MoE)."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch
from common.utils import info_banner


def main():
    info_banner("fused_moe_bf16_asm")
    try:
        import aiter.fused_moe_bf16_asm as m
    except Exception as e:
        print(f"  import failed: {e}"); sys.exit(77)
    syms = [x for x in dir(m) if not x.startswith("_")]
    print(f"  symbols: {syms[:20]}")
    print("OK (import-only — invocation requires sorted-token layout from moe_align_block_size)")


if __name__ == "__main__":
    main()
