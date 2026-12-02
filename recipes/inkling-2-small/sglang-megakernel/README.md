# Inkling-2-Small on 4× DGX Spark — SGLang SM121 Megakernel

Everything in [`../sglang-tool-fix`](../sglang-tool-fix/) (1.41M-token NVFP4 KV cache, pre-sharded weights, packed block scales, RoCE live-row collectives, trained confidence head, tool-call fixes, and gated transient system-prompt reinforcement), plus a custom **7-part Blackwell `sm_121a` CUDA megakernel suite** compiled with **0 register spill bytes across all 36 kernels** (`../sglang/kernels/megakernel/`, prebuilt as `spark_megakernel_sm121.so` inside `aidendle94/sparkrun-sglang-inkling2-gb10:experimental-1.11`).

## What the SM121 megakernels fuse

All kernels use native Blackwell `sm_121a` Tensor Core MMA (`mma_nvfp4_m16n8k64`, `mma_mxfp8_m16n8k32`, `mma_bf16_m16n8k16`), 2-stage XOR-swizzled `cp.async.cg` + `ldmatrix.x4` pipelines, deterministic zero-atomic reductions, and 100% CUDA-graph-capturable fixed grids (cleanly falling back to stock for prefill `M > 64`):

| Part | Target | What it replaces / eliminates |
|---|---|---|
| `nvfp4` | 40 NVFP4 MoE layers | Persistent cooperative SM121 FP4 MoE with overlapped 64-thread CSF block-scale prefetch and deterministic zero-atomic `float4` top-k combine |
| `mxfp8` | 8 MXFP8 MoE layers | Single-phase full-layer SM121 MXFP8 MoE (8 launches → 1 launch, bit-exact `0.00e+00`) |
| `router` | 48 MoE gates | Cooperative top-k routing (`mega_router_topk_v3`, exact expert IDs and weights) |
| `roce_ar` | 48 MoE all-reduces | Fuses `b12x` RoCEnante live-row one-shot FP32 all-reduce directly inside `nvfp4` and `mxfp8` epilogues (Block-0-only peer-flag polling, fixed rank order `0..3`, eliminates 48 RoCE launches + 48 staging copies) |
| `glue` | 48 decoder layers | Cooperative split-D `mega_post_attn_glue` (`attn_sconv + attn_res + mlp_norm`) and `mega_post_moe_glue` (`routed_sconv_epilogue + attn_res(1|3) + attn_norm(1|3)`), eliminating 208 launches/step and 112 FP32 round-trips |
| `markov_i8` *(or `markov`)* | DSPARK 7-step Markov head | Hoists static `rnn_proj` (`-85 MB/step` DRAM) + fused `mega_markov_rnn_step` (BF16/FP32 recurrence) + SM121 BF16 MMA `mega_markov_fold_logits` (`markov_i8` quantizes only `_fold_weight` to per-row INT8 for another `-90 MB/step`, `cos=0.999997`; `markov` keeps `_fold_weight` in BF16, `cos=0.999999`) |
| `draft_kv` | 5-layer draft KV write | Batched `mega_draft_kv_mix_norm` (reads `targets` once instead of 5×) + `dense_i8` `by_source` `kv_proj_ctx` + fused `k_norm_ctx` + NeoX `k_rope` (no `dummy_q`) + bit-exact block-16 NVFP4 SWA/Full scatter |

> **Why `markov_i8` does not accumulate errors:** The Markov head runs only in the speculative draft model; every proposed token is verified by the full 48-layer target model (preserving exact greedy output and exact sampled distribution), and the Markov RNN state is re-initialized on every verify step. Inside the 7-step draft loop, `rnn_proj`, `markov_w1`, and `rnn_state` stay in BF16/FP32 — only the final residual projection `_fold_weight` uses INT8 (`relL2 = 0.23%`, ~4× tighter than the stock `DENSE_I8` `base_logits` it adds onto). Switch `markov_i8` → `markov` at any time for pure BF16 on `_fold_weight` with no rebuild.

## Measured results

Measured on a four-node DGX Spark (GB10) RoCE fleet (2026-12-02, TP4/EP4, `PRESHARDED=1`, `KV_NVFP4=target,draft`, `CHUNK=8192`):

### Live 4-node fleet (`bench/step_time.py`, 8 prompts × 400 tokens, greedy)

| Configuration | 1-stream median | Equal-accept delta vs stock | 4-stream batch (peak) | 8-stream median / batch |
|---|---:|---:|---:|---:|
| Stock (`spot-off`, `sglang-nvfp4-kv`) | `58.16 ms/step` (`57.23 tok/s`) | baseline | *(106 tok/s in `streams.py`)* | *(130 tok/s in `streams.py`)* |
| Megakernel w/o `roce_ar` | `56.00 ms/step` (`64.45 tok/s`) | `-4.00 ms/step` (`-6.9%`, se `0.60`) | `117.0 tok/s` | `180.49 ms/step` / `139.9 tok/s` |
| **This recipe (full 7-part suite)** | **`55.10 ms/step` (`64.75 tok/s`)** | **`-4.34 ms/step` (`-7.5%`, se `0.50`)** | **`123.0 tok/s`** (`112.2` in `streams.py`) | **`178.23 ms/step` / `142.2 tok/s`** (`143.7` in `streams.py`) |

- **Determinism & RDMA integrity (`bench/concurrency_check.py`):** `ALL OK` — `300/300` bit-identical greedy output on all 18 solo, prefill-interleaved, and post-churn checks + 16 concurrent checks + 62,889-token churn; `0` RoCE errors (`ranks differ=0`).
- **Telemetry:** 100% hit rate and 0 fallbacks across all 7 megakernels for `bs=1..8` inside CUDA graphs.

### Isolated GB10 silicon microbenchmarks (`bench/megakernel_p2_test.py`, eager warmup=20 / iters=100)

| Megakernel | BS=1 (T=8) | BS=2 (T=16) | BS=4 (T=32) | BS=8 (T=64) |
|---|---:|---:|---:|---:|
| Per-layer glue (`glue`, 48L) | `4.38 → 2.27 ms` (**1.93×**) | `4.33 → 2.59 ms` (**1.67×**) | `4.33 → 3.69 ms` (**1.17×**) | `4.33 → 3.76 ms` (**1.15×**) |
| Markov head (`markov`, BF16) | `1.30 → 0.81 ms` (**1.60×**) | `1.41 → 0.88 ms` (**1.60×**) | `1.43 → 0.93 ms` (**1.53×**) | `1.49 → 1.01 ms` (**1.48×**) |
| Markov head (`markov_i8`, INT8) | `1.30 → 0.26 ms` (**4.91×**) | `1.41 → 0.34 ms` (**4.10×**) | `1.43 → 0.36 ms` (**3.97×**) | `1.49 → 0.39 ms` (**3.79×**) |
| Batched 5L Draft KV (`draft_kv`) | `510.9 → 20.2 µs` (**25.3×**) | `506.2 → 20.1 µs` (**25.2×**) | `507.7 → 21.2 µs` (**23.9×**) | `506.9 → 28.4 µs` (**17.9×**) |

## Run it

```bash
git clone https://github.com/aidendle94/sparkrun-recipes
cd sparkrun-recipes/recipes/inkling-2-small/sglang-megakernel
./quickstart.sh 192.0.2.11 192.0.2.12 192.0.2.13 192.0.2.14   # your four fabric addresses, this node first
```

`quickstart.sh` pulls `aidendle94/sparkrun-sglang-inkling2-gb10:experimental-1.11`, extracts the prebuilt `spark_csf_gemm_sm120.so` and `spark_megakernel_sm121.so` modules into `../sglang/patches/`, downloads each node's 93 GB pre-sharded weights, launches the fleet, and verifies NVFP4 KV cache + megakernel arming on all four ranks.

Day-to-day controls:

```bash
./quickstart.sh --status                # serving, KV cache, megakernel, and system-reinforce status
./quickstart.sh --stop                  # stop the fleet and its watchdog
launch/relaunch.sh                      # start or restart with this recipe
MEGAKERNEL=nvfp4,mxfp8,router,roce_ar,glue,markov,draft_kv launch/relaunch.sh   # pure BF16 Markov fold weights
MEGAKERNEL= launch/relaunch.sh          # disable SM121 megakernels (keep NVFP4 KV + system-reinforce)
SYSTEM_REINFORCE= launch/relaunch.sh    # disable transient system-prompt reinforcement
KV_NVFP4= launch/relaunch.sh            # switch back to the 8-bit (FP8) KV cache
```

### Rebuild `spark_megakernel_sm121.so` from source (optional)

```bash
cd ../sglang
docker run --rm --runtime runc -e CUDA_VISIBLE_DEVICES= -e NVIDIA_VISIBLE_DEVICES=void \
  --memory 2g --cpus 4 --network none -v "$PWD:/w" \
  aidendle94/sparkrun-sglang-inkling2-gb10:experimental-1.11 \
  python3 /w/kernels/megakernel/build_megakernel.py --out /w/patches/spark_megakernel_sm121.so
```
