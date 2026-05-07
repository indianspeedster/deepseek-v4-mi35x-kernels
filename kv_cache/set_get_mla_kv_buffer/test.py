"""Round-trip: torch index_put_/index_select stand-in for MLA KV buffer set/get.
The real set_mla_kv_buffer/_get_mla_kv_buffer live on DeepSeekV4TokenToKVPool and
require a populated pool; this kernel folder verifies the underlying gather/scatter pattern."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch
from common.utils import info_banner, DSV4_SHAPES


def main():
    info_banner("set/get_mla_kv_buffer (proxy)")
    torch.manual_seed(0)
    pool_size = 4096
    H = DSV4_SHAPES["kv_lora_rank"] + DSV4_SHAPES["qk_rope_head_dim"]
    pool = torch.zeros(pool_size, 1, H, device="cuda", dtype=torch.bfloat16)
    n = 256
    indices = torch.randperm(pool_size, device="cuda")[:n].to(torch.int64)
    vals = torch.randn(n, 1, H, device="cuda", dtype=torch.bfloat16)

    pool[indices] = vals  # set
    got = pool[indices]   # get
    err = (got.float() - vals.float()).abs().max().item()
    print(f"  pool={pool_size} n={n} H={H}  round-trip err={err:.3e}")
    assert err == 0
    print("OK")


if __name__ == "__main__":
    main()
