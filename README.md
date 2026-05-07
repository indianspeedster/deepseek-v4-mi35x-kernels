# DSv4 AMD Kernel Suite

Per-kernel benchmarks and accuracy tests for the AMD/ROCm kernels invoked along the DeepSeek V4 inference path on MI35x (gfx950) / MI300x (gfx942).

Built against `rocm/sgl-dev:deepseek-v4-mi35x` (SGLang + AITER + Triton).

Latest run on a fresh MI35x: **PASS=56, FAIL=0, SKIP=10** (all SKIPs are external constraints — see [Why some kernels skip](#why-some-kernels-skip)).

## Quick start

```bash
# 1. Pull the SGLang DSv4 image (has AITER + Triton + sgl_kernel preinstalled)
docker pull rocm/sgl-dev:deepseek-v4-mi35x

# 2. Clone this repo on the host
git clone https://github.com/indianspeedster/deepseek-v4-mi35x-kernels.git
cd deepseek-v4-mi35x-kernels

# 3. Start the container with all GPUs and the repo bind-mounted
docker run -dit --name dsv4 \
    --device=/dev/kfd --device=/dev/dri --group-add video \
    --ipc=host --cap-add=SYS_PTRACE --security-opt seccomp=unconfined \
    -v "$(pwd)":/workspace/dsv4-kernels \
    rocm/sgl-dev:deepseek-v4-mi35x

# 4. Run the whole suite
docker exec dsv4 bash -c "cd /workspace/dsv4-kernels && bash run_all.sh"

# 5. Or a single kernel
docker exec dsv4 bash -c "cd /workspace/dsv4-kernels && python -m attention.mla_decode_fwd.test"
docker exec dsv4 bash -c "cd /workspace/dsv4-kernels && python -m attention.mla_decode_fwd.bench"
```

`run_all.sh` exits 0 even with failures; the final line reports `PASS=N FAIL=M SKIP=K`. Per-kernel exit code 77 = skip.

## Layout

```
common/utils.py             timing, tolerance, banner helpers + DSv4 shape constants
<category>/<kernel>/test.py  accuracy check vs torch reference
<category>/<kernel>/bench.py standalone benchmark (warmup + percentile timing)
run_all.sh                   runs every test then bench
```

Categories: `attention`, `moe`, `gemm`, `quant`, `norm`, `rope`, `activation`, `comm`, `sampling`, `kv_cache`.

## Kernels covered

| Category | Kernel | Source | Accuracy strategy |
|---|---|---|---|
| attention | `mla_decode_fwd` | aiter.mla | torch ref via index_select on flat KV (page_size=1) |
| attention | `mla_prefill_fwd` | aiter.mla | causal torch ref |
| attention | `decode_attention_fwd_grouped_rope` | aiter.ops.triton.mla_decode_rope | shape/finite |
| attention | `extend_attention_fwd` | sglang triton_ops | import smoke (full driver needs RadixAttention) |
| attention | `paged_attention_ragged` | aiter | finite + non-zero |
| moe | `topk_softmax` | aiter | torch softmax + topk ref |
| moe | `moe_align_block_size` | aiter | sentinel-checked output (skipped on gfx950 due to upstream HIP bug) |
| moe | `fused_moe_kernel` | sglang fused_experts | full torch MoE ref |
| moe | `fused_moe_bf16_asm` | aiter | import smoke |
| moe | `fused_moe_dp_shared_expert` | aiter | import smoke |
| gemm | `gemm_a8w8` | aiter (FP8 W8A8) | per-row scaled torch ref |
| gemm | `gemm_a4w4` | aiter (MXFP4) | bit-exact via fp4_utils ref |
| gemm | `gemm_a16w16` | aiter (BF16) | torch matmul |
| gemm | `batched_gemm_a8w8` | aiter (INT8) | torch ref |
| gemm | `batched_gemm_bf16` | aiter | torch ref |
| gemm | `batched_gemm_afp4wfp4_pre_quant` | aiter Triton (gfx950) | torch ref against dequantized w |
| gemm | `deepgemm_fp8` | aiter | gfx942-only (fully wired, auto-skips on gfx950) |
| quant | `fused_rms_fp8_group_quant` | aiter Triton (gfx950) | torch RMSNorm + group fp8 |
| quant | `fused_rms_mxfp4_quant` | aiter Triton (gfx950) | shape/finite |
| quant | `per_token_group_quant_fp8` | sglang fp8_kernel | dequant relative error |
| quant | `per_tensor_quant_mla_fp8` | aiter | scale + dequant ref |
| quant | `static_quant_fp8` | aiter | torch ref with fixed scale |
| quant | `dequantize_k_cache_paged` | aiter | round-trip |
| norm | `rms_normalize_triton` | aiter (rmsnorm2d_fwd) | torch RMSNorm |
| norm | `rmsnorm2d_fwd_with_add` | aiter | residual + rmsnorm ref |
| norm | `rmsnorm2d_fwd_smoothquant` | aiter | rmsnorm + per-row int8 |
| norm | `rmsnorm2d_fwd_dynamicquant` | aiter | rmsnorm + dynamic int8 |
| rope | `apply_rotary_emb_triton` | sglang deepseek_v4_rope | complex-rotation ref |
| activation | `silu_and_mul` | aiter | F.silu * gate |
| comm | `custom_all_reduce` | aiter | torch.distributed compare (multi-GPU only) |
| sampling | `top_k_top_p_sampling` | aiter.greedy_sample | argmax ref (top-k/top-p in sgl_kernel is CUDA-only) |
| sampling | `top_p_sampling_from_probs` | aiter.random_sample | range/dtype check |
| kv_cache | `set_get_mla_kv_buffer` | torch index_copy_/index_select | round-trip |

## DSv4 shapes

Defined in `common/utils.py:DSV4_SHAPES`:

| Param | Value |
|---|---|
| hidden_size | 7168 |
| intermediate_size | 18432 |
| moe_intermediate_size | 2048 |
| num_experts | 256 |
| num_experts_per_tok | 8 |
| num_attention_heads | 128 |
| kv_lora_rank | 512 |
| qk_nope_head_dim | 128 |
| qk_rope_head_dim | 64 |
| v_head_dim | 128 |
| vocab_size | 129280 |

Override at the top of any bench script.

## Why some kernels skip

10 of the 66 entry points skip on a single-GPU MI35x. None are due to missing wiring on our side:

**gfx950 upstream bugs** (3): `moe_align_block_size` test/bench and the dependent `fused_moe_bf16_asm.bench` — `aiter/csrc/kernels/moe_align_block_size_kernels.cu:156` aborts with `VLLM_DevFuncAttribute_SET_MaxDynamicSharedMemorySize ... HIP error (invalid argument)`. Re-enable when AITER ships a fix.

**Wrong arch** (2): `deepgemm_fp8` test/bench — upstream `aiter/op_tests/test_deepgemm.py:46` gates execution to gfx942. Files are fully wired (shuffle, masked_m, fp8 quant) and run as soon as you put this on an MI300x.

**Multi-GPU only** (3): `custom_all_reduce` test/bench, `fused_moe_dp_shared_expert.bench`. Launch with `torchrun --nproc_per_node=8 -m comm.custom_all_reduce.bench`.

**Need a live SGLang server** (2): `paged_attention_ragged.bench` (needs `AiterIndicesUpdater` workspace sizing) and `extend_attention_fwd.bench` (needs RadixAttention page allocator). The corresponding tests do still run.

## Running a kernel manually

Each kernel folder is a self-contained Python module. From inside the container:

```bash
cd /workspace/dsv4-kernels
python -m gemm.gemm_a8w8.test
python -m gemm.gemm_a8w8.bench
```

Output for tests: `[PASS]`/`[FAIL]` lines + final `OK` (exit 0) or AssertionError (exit 1) or `SKIP:` (exit 77).

Output for benches: `[label] min=...ms p50=...ms p90=...ms mean=...ms` per shape.

## Notes

- All benches use realistic DSv4 shapes by default; the GEMM benches additionally walk through the ffn_gate_up / ffn_down / moe_gate_up / moe_down projections.
- gfx950-only kernels (FP8 group-quant, MXFP4) auto-skip cleanly on gfx942 via `common/utils.is_gfx95()`.
- CUDA-only kernels in the SGLang/aiter codebase (cutlass MoE, JIT topk, fused_rope, dsv3_fused_a_gemm) are intentionally **not** included here — they aren't usable on MI35x.
