"""Bench skeleton for paged_attention_ragged.

The kernel needs careful workspace sizing (max_num_partitions × per-token-state
× nh_q × 4 bytes minimum), and the right value depends on (bs, max_seq, nh, qk_head).
The DSv4 paths size this in sglang/aiter_backend.py via init_forward_metadata.
Without that wiring synthetic shapes can fault, so we skip here.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from common.utils import info_banner


def main():
    info_banner("paged_attention_ragged bench")
    print("SKIP: requires workspace sizing from sglang AiterIndicesUpdater; "
          "bench via SGLang DSv4 server.")
    sys.exit(77)


if __name__ == "__main__":
    main()
