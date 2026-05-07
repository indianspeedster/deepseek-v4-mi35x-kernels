"""Smoke: aiter fused_moe_dp_shared_expert. Active when shared experts are folded into DP MoE."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from common.utils import info_banner


def main():
    info_banner("fused_moe_dp_shared_expert")
    try:
        import aiter.fused_moe_dp_shared_expert as m
    except Exception as e:
        print(f"  import failed: {e}"); sys.exit(77)
    syms = [x for x in dir(m) if not x.startswith("_")]
    print(f"  symbols: {syms[:20]}")
    print("OK (import-only — exercise via DP MoE forward)")


if __name__ == "__main__":
    main()
