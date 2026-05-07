"""Smoke: aiter custom all-reduce APIs are importable. Real all-reduce needs >1 GPU + init."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch
import aiter
from common.utils import info_banner


def main():
    info_banner("custom_all_reduce")
    print(f"  aiter.all_reduce: {aiter.all_reduce}")
    print(f"  aiter.all_reduce_asm: {aiter.all_reduce_asm}")
    if torch.distributed.is_initialized():
        x = torch.randn(1024, device="cuda", dtype=torch.bfloat16)
        ref = x.clone()
        torch.distributed.all_reduce(ref)
        out = aiter.all_reduce_asm(x)
        err = (out.float() - ref.float()).abs().max().item()
        print(f"  all_reduce_asm vs torch.distributed.all_reduce  max_abs={err:.3e}")
        assert err < 1e-3
    else:
        print("SKIP: torch.distributed not initialized — single-GPU smoke only")
        sys.exit(77)
    print("OK")


if __name__ == "__main__":
    main()
