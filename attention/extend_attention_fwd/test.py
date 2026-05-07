"""Smoke: sglang Triton extend_attention_fwd (MHA chunked-prefill kernel)."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch
from common.utils import info_banner


def main():
    info_banner("extend_attention_fwd")
    try:
        from sglang.srt.layers.attention.triton_ops.extend_attention import extend_attention_fwd
    except Exception as e:
        print(f"  import failed: {e}"); sys.exit(77)
    import inspect
    print(f"  signature: {inspect.signature(extend_attention_fwd)}")
    print("OK (import-only — full driver requires page allocator + RadixAttention setup)")


if __name__ == "__main__":
    main()
