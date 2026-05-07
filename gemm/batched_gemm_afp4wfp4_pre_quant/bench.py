"""Benchmark batched_gemm_afp4wfp4_pre_quant (Triton, gfx950)."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch
from aiter.ops.triton.batched_gemm_afp4wfp4_pre_quant import batched_gemm_afp4wfp4_pre_quant
from common.utils import info_banner, benchmark, fmt_stats, is_gfx95


SCALE_GROUP_SIZE = 32


def main():
    info_banner("batched_gemm_afp4wfp4_pre_quant bench")
    if not is_gfx95():
        print("SKIP: gfx950 only"); sys.exit(77)
    torch.cuda.set_device(0)

    # M < 256 hits an autotune/codegen bug on this gfx950 build
    # ("Write access to a read-only page" after a few iterations).
    # Stick to M >= 256 where the kernel is stable.
    for B, M, N, K in [(2, 256, 1024, 4096), (4, 256, 1024, 4096), (2, 512, 2048, 4096)]:
        x = torch.randn(B, M, K, device="cuda", dtype=torch.bfloat16)
        w_low = torch.randint(0, 16, (B, N, K // 2), dtype=torch.uint8, device="cuda")
        w_high = torch.randint(0, 16, (B, N, K // 2), dtype=torch.uint8, device="cuda")
        w = w_low | (w_high << 4)
        w_scales = torch.randint(124, 128, (B, K // SCALE_GROUP_SIZE, N), dtype=torch.uint8,
                                  device="cuda").transpose(1, 2).contiguous()
        st = benchmark(
            lambda: batched_gemm_afp4wfp4_pre_quant(x, w, w_scales, dtype=torch.bfloat16),
            label=f"B={B} M={M:>4} N={N} K={K}",
        )
        print(fmt_stats(st))


if __name__ == "__main__":
    main()
