"""Bench skeleton for extend_attention_fwd (needs paged-cache fixture)."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from common.utils import info_banner


def main():
    info_banner("extend_attention_fwd bench")
    print("SKIP: requires paged KV setup; bench from inside sglang server with chunked-prefill workload.")
    sys.exit(77)


if __name__ == "__main__":
    main()
