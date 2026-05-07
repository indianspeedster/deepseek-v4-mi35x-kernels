"""Skeleton bench for fused_moe_dp_shared_expert (needs full DP setup)."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from common.utils import info_banner


def main():
    info_banner("fused_moe_dp_shared_expert bench")
    print("SKIP: requires distributed (DP) setup; benchmark via SGLang DSv4 server.")
    sys.exit(77)


if __name__ == "__main__":
    main()
