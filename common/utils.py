"""Shared utilities for DSv4 AMD kernel benches and tests."""
import time
import torch


DSV4_SHAPES = {
    "hidden_size": 7168,
    "intermediate_size": 18432,
    "num_attention_heads": 128,
    "kv_lora_rank": 512,
    "qk_rope_head_dim": 64,
    "qk_nope_head_dim": 128,
    "v_head_dim": 128,
    "num_experts": 256,
    "num_experts_per_tok": 8,
    "moe_intermediate_size": 2048,
    "vocab_size": 129280,
    "max_position_embeddings": 163840,
    "rope_theta": 10000.0,
    "block_size_n": 128,
    "block_size_k": 128,
}


def is_hip() -> bool:
    return torch.version.hip is not None


def device_capability() -> tuple[int, int]:
    return torch.cuda.get_device_capability()


def is_gfx95() -> bool:
    return is_hip() and device_capability() >= (9, 5)


def is_gfx94() -> bool:
    return is_hip() and (9, 4) <= device_capability() < (9, 5)


def gpu_sync():
    torch.cuda.synchronize()


def benchmark(fn, warmup: int = 25, iters: int = 100, label: str = "") -> dict:
    """Time fn() with cuda/hip events. Returns ms stats."""
    for _ in range(warmup):
        fn()
    gpu_sync()

    start_evt = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    end_evt = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        start_evt[i].record()
        fn()
        end_evt[i].record()
    gpu_sync()

    times_ms = [s.elapsed_time(e) for s, e in zip(start_evt, end_evt)]
    times_ms.sort()
    n = len(times_ms)
    stats = {
        "label": label,
        "iters": iters,
        "min_ms": times_ms[0],
        "p50_ms": times_ms[n // 2],
        "p90_ms": times_ms[int(n * 0.9)],
        "mean_ms": sum(times_ms) / n,
        "max_ms": times_ms[-1],
    }
    return stats


def fmt_stats(stats: dict) -> str:
    return (
        f"[{stats['label']}] "
        f"min={stats['min_ms']:.4f}ms  "
        f"p50={stats['p50_ms']:.4f}ms  "
        f"p90={stats['p90_ms']:.4f}ms  "
        f"mean={stats['mean_ms']:.4f}ms"
    )


def assert_close(a: torch.Tensor, b: torch.Tensor, rtol: float = 1e-2, atol: float = 1e-2, name: str = ""):
    a32 = a.detach().to(torch.float32)
    b32 = b.detach().to(torch.float32)
    diff = (a32 - b32).abs()
    max_abs = diff.max().item()
    max_rel = (diff / b32.abs().clamp_min(1e-6)).max().item()
    ok = torch.allclose(a32, b32, rtol=rtol, atol=atol)
    tag = "PASS" if ok else "FAIL"
    print(f"  [{tag}] {name}  max_abs={max_abs:.3e}  max_rel={max_rel:.3e}  rtol={rtol}  atol={atol}")
    if not ok:
        raise AssertionError(f"{name}: not close (max_abs={max_abs:.3e}, max_rel={max_rel:.3e})")


def info_banner(name: str):
    cap = device_capability()
    arch = "gfx950" if cap >= (9, 5) else ("gfx942" if cap >= (9, 4) else f"unknown {cap}")
    print(f"=== {name}  device={torch.cuda.get_device_name(0)}  arch={arch}  hip={is_hip()} ===")
