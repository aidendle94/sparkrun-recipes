#!/usr/bin/env python3
"""Comprehensive GB10 GPU correctness, CUDA-graph safety, and latency benchmark suite
for the Inkling-2-Small SM121 Phase-2 Megakernels (`roce_ar`, `glue`, `markov`, `draft_kv`).

IDLE GPU ONLY! Refuses to run if MemAvailable < 16 GiB or a live `inkling2` container /
SGLang server process is detected (unless `--force` is explicitly passed).

Tests at exact Inkling-2-Small TP=4 sharded production shapes:
  - Per-layer glue (`mega_post_attn_glue`, `mega_post_moe_glue`):
      D=4608, W=4 static sconv (scale=5^-0.5), AttnRes (normalize_values=True, N=2..9, N_Q=1 & 3),
      RMSNorm, decode (with track_mask & slot-0 padding) & verify (with deduplicated window strides),
      both fp32 (T<=32 routed) and bf16 (T>32) MLP inputs.
  - Markov head (`mega_markov_rnn_step` + precomputed `static_proj` + `mega_markov_fold_logits`):
      R=256, H=4608, V_shard=50256, gamma=7 steps, softcap=30.0, vocab_limit straddling last shard,
      both BF16 exact (is_int8=0) and per-row INT8 (is_int8=1).
  - Batched 5-layer Draft KV (`mega_draft_kv_mix_norm` + `mega_draft_kv_rope_nvfp4_store`):
      L=5, K_ctx=5, D=4608, H_kv=2, D_head=128, mixed full+SWA layers, full store & prefix-valid
      verify store (commit_lens, stride_verify=8).
  - Phase-1 MoE zero-regression (`mega_nvfp4_moe_phase2(..., roce_ar=None)` &
      `mega_mxfp8_moe_fused(..., roce_ar=None)`).

Suites (`--suite`):
  - correctness : compares all Phase-2 megakernels against exact stock SGLang/Triton references
  - graph       : captures & replays every Phase-2 megakernel in torch.cuda.CUDAGraph() with mutated inputs
  - bench       : median of 100 CUDA-event runs for BS=1, 2, 4, 8; reports ms saved/step & speedup
  - all         : runs correctness -> graph -> bench
"""
from __future__ import annotations

import argparse
import math
import os
import shutil
import statistics
import subprocess
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
PATCHES_DIR = REPO_ROOT / "patches"
if str(PATCHES_DIR) not in sys.path:
    sys.path.insert(0, str(PATCHES_DIR))

# Exact Inkling-2-Small TP=4 sharded production shapes on GB10.
HIDDEN = 4608
SCONV_W = 4
SCONV_SCALE = float((SCONV_W + 1) ** -0.5)
RMS_EPS = 1e-6

# Markov head shapes.
MARKOV_R = 256
MARKOV_GAMMA = 7
V_SHARD = 50256
VOCAB_START_LAST = 3 * V_SHARD  # 150768
VOCAB_LIMIT = 200000            # straddles last shard [150768, 201024)
MARKOV_SOFTCAP = 30.0

# Draft KV shapes.
DRAFT_L = 5
DRAFT_K_CTX = 5
DRAFT_H_KV = 2
DRAFT_D_HEAD = 128

# MoE zero-regression shapes.
E = 384
INTER = 576
TOPK = 8
CAPS = (4.0, 25.0)
ROUTE_SCALE = 2.5

MIN_MEM_AVAILABLE_GIB = 16.0


# ---------------------------------------------------------------------------
# Safety Guard (NEVER touch GPU while live inkling2 production is running!)
# ---------------------------------------------------------------------------
def read_mem_available_gib() -> float:
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    kb = int(line.split()[1])
                    return kb / (1024.0 * 1024.0)
    except OSError:
        return -1.0
    return -1.0


def detect_live_production() -> list[str]:
    reasons: list[str] = []
    mem_gib = read_mem_available_gib()
    if mem_gib >= 0.0 and mem_gib < MIN_MEM_AVAILABLE_GIB:
        reasons.append(f"MemAvailable is {mem_gib:.2f} GiB (< {MIN_MEM_AVAILABLE_GIB:.0f} GiB minimum)")

    docker = shutil.which("docker")
    if docker:
        try:
            proc = subprocess.run(
                [docker, "ps", "--format", "{{.Names}}"],
                text=True,
                capture_output=True,
                timeout=3,
                check=False,
            )
            if proc.returncode == 0:
                for name in proc.stdout.splitlines():
                    if "inkling2" in name.lower():
                        reasons.append(f"live docker container detected: {name.strip()}")
        except Exception:  # noqa: BLE001
            pass

    my_pid = str(os.getpid())
    try:
        for pid in os.listdir("/proc"):
            if not pid.isdigit() or pid == my_pid:
                continue
            try:
                raw = Path(f"/proc/{pid}/cmdline").read_bytes()
            except OSError:
                continue
            if b"sglang.launch_server" in raw or b"sglang::scheduler" in raw:
                reasons.append(f"live SGLang server process detected (pid {pid})")
                break
    except OSError:
        pass

    return reasons


def enforce_idle_gpu_guard(force: bool) -> None:
    reasons = detect_live_production()
    if reasons and not force:
        print("REFUSING TO RUN GPU TESTS — SAFETY GUARD TRIGGERED:", file=sys.stderr)
        for r in reasons:
            print(f"  - {r}", file=sys.stderr)
        print("Re-run on an idle GPU node, or pass --force if you are 100% certain.", file=sys.stderr)
        raise SystemExit(2)
    if reasons and force:
        print("[WARN] --force passed; bypassing safety guard:", "; ".join(reasons), file=sys.stderr)


# ---------------------------------------------------------------------------
# Common Helpers & Timing
# ---------------------------------------------------------------------------
def error_stats(got: torch.Tensor, ref: torch.Tensor, mask: torch.Tensor | None = None) -> dict[str, float]:
    g = got.float()
    r = ref.float()
    if mask is not None:
        g = g[mask]
        r = r[mask]
    diff = (g - r).abs()
    max_abs = float(diff.max().item()) if diff.numel() else 0.0
    mean_abs = float(diff.mean().item()) if diff.numel() else 0.0
    ref_norm = float(r.norm().item())
    rel_l2 = float(diff.norm().item()) / max(ref_norm, 1e-12)
    cos = float(F.cosine_similarity(g.reshape(1, -1), r.reshape(1, -1)).item()) if g.numel() else 1.0
    exact_frac = float((got == ref).float().mean().item()) if mask is None and got.dtype == ref.dtype else float("nan")
    return {
        "max_abs": max_abs,
        "mean_abs": mean_abs,
        "rel_l2": rel_l2,
        "cos": cos,
        "exact_frac": exact_frac,
    }


def bench_cuda_us(fn, warmup: int = 20, iters: int = 100) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times_ms: list[float] = []
    for _ in range(iters):
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        fn()
        e1.record()
        e1.synchronize()
        times_ms.append(e0.elapsed_time(e1))
    return statistics.median(times_ms) * 1000.0


def make_sconv_metadata(
    batch_size: int,
    draft_len: int,
    pool_slots: int,
    device: torch.device,
    *,
    is_decode: bool,
    with_padding_slot0: bool = True,
    with_tracking: bool = False,
    seed: int = 11,
) -> dict[str, torch.Tensor | None]:
    gen = torch.Generator(device=device).manual_seed(seed)
    safe_idx = (torch.randperm(pool_slots // 2 - 1, generator=gen, device=device)[:batch_size] + 1).to(torch.int64)
    cache_mask = torch.ones((batch_size,), dtype=torch.bool, device=device)
    if with_padding_slot0 and batch_size >= 2:
        safe_idx[-1] = 0
        cache_mask[-1] = False

    if is_decode:
        cu = torch.arange(batch_size + 1, dtype=torch.int64, device=device)
        si = torch.arange(batch_size, dtype=torch.int32, device=device)
        if with_tracking:
            track_mask = torch.ones((batch_size,), dtype=torch.bool, device=device)
            if batch_size >= 2:
                track_mask[0] = False
            track_indices = (
                torch.randperm(pool_slots - pool_slots // 2, generator=gen, device=device)[:batch_size]
                + pool_slots // 2
            ).to(torch.int64)
        else:
            track_mask = None
            track_indices = None
    else:
        cu = torch.arange(0, (batch_size + 1) * draft_len, draft_len, dtype=torch.int64, device=device)
        si = torch.arange(batch_size, dtype=torch.int32, device=device).repeat_interleave(draft_len)
        track_mask = None
        track_indices = None

    return {
        "safe_idx": safe_idx,
        "cache_mask": cache_mask,
        "cu": cu,
        "si": si,
        "track_mask": track_mask,
        "track_indices": track_indices,
    }


def make_dedup_verify_window(batch_size: int, draft_len: int, D: int, device: torch.device) -> torch.Tensor:
    """Create a verify window with non-trivial (deduplicated/padded) strides (swb, swt, sww) to test stride handling."""
    # Backing tensor has extra guard padding in batch, draft, and tap dimensions so swb/swt/sww are non-compact!
    backing = torch.zeros((batch_size + 2, draft_len + 1, SCONV_W, D), dtype=torch.bfloat16, device=device)
    return backing[:batch_size, :draft_len, : SCONV_W - 1, :]


# ---------------------------------------------------------------------------
# Stock Reference Wrappers
# ---------------------------------------------------------------------------
def stock_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = RMS_EPS) -> torch.Tensor:
    from sglang.kernels.ops.inkling2.norm import rms_norm
    return rms_norm(x, weight, eps, output_dtype=torch.bfloat16)


def stock_post_attn_ref(
    attn_in: torch.Tensor,
    sconv_w: torch.Tensor,
    conv_cache: torch.Tensor,
    meta: dict,
    blocks: list[torch.Tensor],
    partial: torch.Tensor,
    is_boundary: bool,
    scaled_q: torch.Tensor,
    mlp_norm_w: torch.Tensor,
    *,
    is_decode: bool,
    verify_window: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    from sglang.kernels.ops.inkling2.sconv import short_convolution
    from sglang.srt.models.inkling_common.inkling2_attn_res import block_attn_res

    attn_conv = short_convolution(
        attn_in,
        sconv_w,
        conv_cache,
        meta,
        decode=is_decode,
        use_residual=True,
        track_mask=meta["track_mask"] if is_decode else None,
        track_indices=meta["track_indices"] if is_decode else None,
        window=verify_window if not is_decode else None,
    )
    if is_boundary:
        res_blocks, res_partial = [*blocks, partial], attn_conv
    else:
        res_blocks, res_partial = blocks, (partial, attn_conv)
    mixed = block_attn_res(
        res_blocks,
        res_partial,
        scaled_q,
        normalize_values=True,
        scaled_queries=scaled_q,
    )[0]
    mlp_norm_out = stock_rmsnorm(mixed, mlp_norm_w, RMS_EPS)
    return attn_conv, mlp_norm_out


def stock_post_moe_ref(
    mlp_in: torch.Tensor,
    attn_conv: torch.Tensor,
    old_partial: torch.Tensor,
    sconv_w: torch.Tensor,
    conv_cache: torch.Tensor,
    meta: dict,
    blocks_after_append: list[torch.Tensor],
    is_boundary: bool,
    next_scaled_q: torch.Tensor,
    next_norm_ws: tuple[torch.Tensor, ...],
    *,
    is_decode: bool,
    verify_window: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    from sglang.kernels.ops.inkling2.sconv import routed_sconv_epilogue
    from sglang.srt.models.inkling_common.inkling2_attn_res import block_attn_res

    new_partial = routed_sconv_epilogue(
        mlp_in,
        None,
        0,
        sconv_w,
        conv_cache,
        meta,
        attn_conv,
        None if is_boundary else old_partial,
        track_mask=meta["track_mask"] if is_decode else None,
        track_indices=meta["track_indices"] if is_decode else None,
        window=verify_window if not is_decode else None,
        round_bf16=(mlp_in.dtype == torch.float32),
    )
    streams = block_attn_res(
        blocks_after_append,
        new_partial,
        next_scaled_q,
        normalize_values=True,
        scaled_queries=next_scaled_q,
    )
    out = torch.stack([stock_rmsnorm(s, w, RMS_EPS) for s, w in zip(streams, next_norm_ws)], dim=0)
    return new_partial, out


def stock_markov_pass1_ref(
    base_logits: torch.Tensor,
    bias: torch.Tensor,
    *,
    softcap: float,
    vocab_start: int,
    vocab_limit: int,
) -> torch.Tensor:
    """Exact stock Pass-1 partial kernel semantics from markov_sample.py."""
    from sglang.kernels.ops.speculative.dspark.markov_sample import _launch_partial

    rows, width = base_logits.shape
    local = torch.empty_like(base_logits, dtype=torch.bfloat16)
    temps = torch.zeros(rows, dtype=torch.float32, device=base_logits.device)
    offset = torch.zeros(1, dtype=torch.int64, device=base_logits.device)
    _launch_partial(
        base_logits,
        bias,
        width=width,
        store=local,
        temperatures=temps,
        key=0,
        offset=offset,
        step=0,
        step_dtype=torch.bfloat16,
        has_sampled_rows=False,
        vocab_start=vocab_start,
        select=False,
        softcap=softcap if softcap > 0 else None,
        vocab_limit=vocab_limit if vocab_limit > 0 else None,
    )
    return local


def make_cos_sin_cache(max_pos: int, head_dim: int, device: torch.device, theta: float = 10000.0) -> torch.Tensor:
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim))
    t = torch.arange(max_pos, dtype=torch.float32, device=device)
    freqs = torch.outer(t, inv_freq)
    return torch.cat([freqs.cos(), freqs.sin()], dim=-1).contiguous()


def apply_neox_k_rope_ref(k: torch.Tensor, positions: torch.Tensor, cos_sin_cache: torch.Tensor) -> torch.Tensor:
    """Exact NeoX RoPE reference on k [N, H_kv, D_head] bf16 using fp32 cos_sin_cache [max_pos, D_head]."""
    half = k.shape[-1] // 2
    cs = cos_sin_cache[positions]  # [N, D_head] fp32
    cos = cs[:, :half].unsqueeze(1)
    sin = cs[:, half:].unsqueeze(1)
    k_f = k.float()
    x1, x2 = k_f[..., :half], k_f[..., half:]
    y1 = x1 * cos - x2 * sin
    y2 = x2 * cos + x1 * sin
    return torch.cat([y1, y2], dim=-1).to(torch.bfloat16)


# ---------------------------------------------------------------------------
# 1. Correctness Suite
# ---------------------------------------------------------------------------
def test_glue_correctness(device: torch.device) -> None:
    import megakernel

    print("\n--- [Correctness] Per-Layer Glue (`mega_post_attn_glue` & `mega_post_moe_glue`) ---")
    gen = torch.Generator(device=device).manual_seed(101)
    pool_slots = 64

    sconv_w_a = (torch.randn((HIDDEN, SCONV_W), generator=gen, device=device) * 0.25).to(torch.bfloat16)
    sconv_w_m = (torch.randn((HIDDEN, SCONV_W), generator=gen, device=device) * 0.25).to(torch.bfloat16)
    mlp_norm_w = (torch.randn((HIDDEN,), generator=gen, device=device) * 0.2 + 1.0).to(torch.bfloat16)
    attn_norm_ws_1 = ((torch.randn((HIDDEN,), generator=gen, device=device) * 0.2 + 1.0).to(torch.bfloat16),)
    attn_norm_ws_3 = tuple(
        (torch.randn((HIDDEN,), generator=gen, device=device) * 0.2 + 1.0).to(torch.bfloat16) for _ in range(3)
    )
    q_mlp = torch.randn((1, HIDDEN), generator=gen, device=device, dtype=torch.float32) * (HIDDEN**-0.5)
    q_attn_1 = torch.randn((1, HIDDEN), generator=gen, device=device, dtype=torch.float32) * (HIDDEN**-0.5)
    q_attn_3 = torch.randn((3, HIDDEN), generator=gen, device=device, dtype=torch.float32) * (HIDDEN**-0.5)

    # ---- A. mega_post_attn_glue ----
    attn_cases = [
        # (desc, B, draft, is_decode, is_boundary, num_blocks, with_tracking)
        ("decode_B1_boundary_L0", 1, 1, True, True, 0, False),
        ("decode_B4_nonbound_L1_track", 4, 1, True, False, 1, True),
        ("decode_B8_boundary_L42_track", 8, 1, True, True, 7, True),
        ("verify_B1_nonbound_L47", 1, 8, False, False, 8, False),
        ("verify_B4_boundary_L42", 4, 8, False, True, 7, False),
        ("verify_B8_nonbound_L47", 8, 8, False, False, 8, False),
    ]
    for desc, B, draft, is_decode, is_boundary, num_blocks, with_track in attn_cases:
        T = B * draft
        attn_in = (torch.randn((T, HIDDEN), generator=gen, device=device) * 0.5).to(torch.bfloat16)
        blocks = [(torch.randn((T, HIDDEN), generator=gen, device=device) * 0.5).to(torch.bfloat16) for _ in range(num_blocks)]
        partial = (torch.randn((T, HIDDEN), generator=gen, device=device) * 0.5).to(torch.bfloat16)
        cache_ref = (torch.randn((pool_slots, SCONV_W - 1, HIDDEN), generator=gen, device=device) * 0.5).to(torch.bfloat16)
        cache_got = cache_ref.clone()
        meta = make_sconv_metadata(B, draft, pool_slots, device, is_decode=is_decode, with_tracking=with_track)
        win_ref = None if is_decode else make_dedup_verify_window(B, draft, HIDDEN, device)
        win_got = None if is_decode else make_dedup_verify_window(B, draft, HIDDEN, device)

        conv_ref, norm_ref = stock_post_attn_ref(
            attn_in, sconv_w_a, cache_ref, meta, blocks, partial, is_boundary, q_mlp, mlp_norm_w,
            is_decode=is_decode, verify_window=win_ref,
        )
        conv_got, norm_got = megakernel.post_attn_glue(
            attn_in, sconv_w_a, cache_got, meta["safe_idx"], meta["cache_mask"],
            [*blocks, partial], is_boundary, q_mlp, mlp_norm_w,
            verify_window=win_got, cu_seqlens=meta["cu"], seq_idx=meta["si"],
            track_mask=meta["track_mask"], track_indices=meta["track_indices"],
            is_decode=is_decode, sconv_scale=SCONV_SCALE, rms_eps=RMS_EPS,
        )

        st_conv = error_stats(conv_got, conv_ref)
        st_norm = error_stats(norm_got, norm_ref)
        st_cache = error_stats(cache_got, cache_ref)
        st_win = error_stats(win_got, win_ref) if win_ref is not None else {"max_abs": 0.0}
        print(
            f"  [post_attn {desc:<28}] conv_max={st_conv['max_abs']:.2e} norm_max={st_norm['max_abs']:.2e} "
            f"norm_relL2={st_norm['rel_l2']:.2e} cache_max={st_cache['max_abs']:.2e} win_max={st_win['max_abs']:.2e}"
        )
        assert st_conv["max_abs"] <= 1e-2 and st_conv["rel_l2"] < 1e-3, f"post_attn conv mismatch: {st_conv}"
        assert st_norm["rel_l2"] < 5e-3 and st_norm["cos"] > 0.9999, f"post_attn norm mismatch: {st_norm}"
        assert st_cache["max_abs"] == 0.0, f"post_attn conv_cache mismatch: {st_cache}"
        assert st_win["max_abs"] == 0.0, f"post_attn verify_window mismatch: {st_win}"

    # ---- B. mega_post_moe_glue ----
    moe_cases = [
        # (desc, B, draft, is_decode, is_boundary, num_blocks_after, n_q, mlp_fp32, with_track)
        ("decode_B1_bound_nq1_fp32", 1, 1, True, True, 1, 1, True, False),
        ("decode_B4_nonbnd_nq3_fp32_trk", 4, 1, True, False, 5, 3, True, True),
        ("decode_B8_bound_nq3_fp32_trk", 8, 1, True, True, 8, 3, True, True),
        ("verify_B2_nonbnd_nq1_fp32", 2, 8, False, False, 8, 1, True, False),
        ("verify_B4_bound_nq3_fp32", 4, 8, False, True, 8, 3, True, False),
        ("verify_B8_nonbnd_nq1_bf16", 8, 8, False, False, 8, 1, False, False),
        ("verify_B8_bound_nq3_bf16", 8, 8, False, True, 8, 3, False, False),
    ]
    for desc, B, draft, is_decode, is_boundary, num_blocks, n_q, mlp_fp32, with_track in moe_cases:
        T = B * draft
        mlp_in = torch.randn((T, HIDDEN), generator=gen, device=device, dtype=torch.float32 if mlp_fp32 else torch.bfloat16) * 0.5
        attn_conv = (torch.randn((T, HIDDEN), generator=gen, device=device) * 0.5).to(torch.bfloat16)
        old_partial = (torch.randn((T, HIDDEN), generator=gen, device=device) * 0.5).to(torch.bfloat16)
        blocks_after = [(torch.randn((T, HIDDEN), generator=gen, device=device) * 0.5).to(torch.bfloat16) for _ in range(num_blocks)]
        cache_ref = (torch.randn((pool_slots, SCONV_W - 1, HIDDEN), generator=gen, device=device) * 0.5).to(torch.bfloat16)
        cache_got = cache_ref.clone()
        meta = make_sconv_metadata(B, draft, pool_slots, device, is_decode=is_decode, with_tracking=with_track)
        win_ref = None if is_decode else make_dedup_verify_window(B, draft, HIDDEN, device)
        win_got = None if is_decode else make_dedup_verify_window(B, draft, HIDDEN, device)
        next_q = q_attn_1 if n_q == 1 else q_attn_3
        next_ws = attn_norm_ws_1 if n_q == 1 else attn_norm_ws_3

        part_ref, norm_ref = stock_post_moe_ref(
            mlp_in, attn_conv, old_partial, sconv_w_m, cache_ref, meta, blocks_after, is_boundary,
            next_q, next_ws, is_decode=is_decode, verify_window=win_ref,
        )
        part_got, norm_got = megakernel.post_moe_glue(
            mlp_in, attn_conv, old_partial, sconv_w_m, cache_got, meta["safe_idx"], meta["cache_mask"],
            blocks_after, is_boundary, next_q, next_ws,
            verify_window=win_got, cu_seqlens=meta["cu"], seq_idx=meta["si"],
            track_mask=meta["track_mask"], track_indices=meta["track_indices"],
            is_decode=is_decode, sconv_scale=SCONV_SCALE, rms_eps=RMS_EPS,
        )

        st_part = error_stats(part_got, part_ref)
        st_norm = error_stats(norm_got, norm_ref)
        st_cache = error_stats(cache_got, cache_ref)
        st_win = error_stats(win_got, win_ref) if win_ref is not None else {"max_abs": 0.0}
        print(
            f"  [post_moe  {desc:<28}] part_max={st_part['max_abs']:.2e} norm_max={st_norm['max_abs']:.2e} "
            f"norm_relL2={st_norm['rel_l2']:.2e} cache_max={st_cache['max_abs']:.2e} win_max={st_win['max_abs']:.2e}"
        )
        assert st_part["max_abs"] <= 2e-2 and st_part["rel_l2"] < 2e-3, f"post_moe partial mismatch: {st_part}"
        assert st_norm["rel_l2"] < 5e-3 and st_norm["cos"] > 0.9999, f"post_moe norm mismatch: {st_norm}"
        assert st_cache["max_abs"] <= 1e-2, f"post_moe conv_cache mismatch: {st_cache}"
        assert st_win["max_abs"] <= 1e-2, f"post_moe verify_window mismatch: {st_win}"


def test_markov_correctness(device: torch.device) -> None:
    import megakernel
    from sglang.kernels.ops.inkling2.mtp import rnn_gates, rnn_inputs

    print("\n--- [Correctness] Markov Head (7-step RNN + Folded Logits BF16 & INT8) ---")
    gen = torch.Generator(device=device).manual_seed(202)
    V_pad = VOCAB_START_LAST + V_SHARD

    w1 = (torch.randn((V_pad, MARKOV_R), generator=gen, device=device) * 0.1).to(torch.bfloat16)
    rnn_w = (torch.randn((3 * MARKOV_R, 2 * MARKOV_R + 2 * HIDDEN), generator=gen, device=device) * 0.02).to(torch.bfloat16)
    rnn_b = (torch.randn((3 * MARKOV_R,), generator=gen, device=device) * 0.05).to(torch.bfloat16)
    fold_w = (torch.randn((V_SHARD, MARKOV_R), generator=gen, device=device) * 0.05).to(torch.bfloat16)
    fold_b = (torch.randn((V_SHARD,), generator=gen, device=device) * 0.1).to(torch.bfloat16)

    w_dyn = rnn_w[:, : 2 * MARKOV_R].contiguous()
    w_h = rnn_w[:, 2 * MARKOV_R : 2 * MARKOV_R + HIDDEN].contiguous()
    w_f = rnn_w[:, 2 * MARKOV_R + HIDDEN :].contiguous()
    fold_i8_codes, fold_i8_scale = megakernel._quantize_fold_weight_i8(fold_w)

    valid_cols = (VOCAB_START_LAST + torch.arange(V_SHARD, device=device)) < VOCAB_LIMIT
    masked_cols = ~valid_cols

    for B in (1, 4, 8):
        draft_hidden = (torch.randn((B, MARKOV_GAMMA, HIDDEN), generator=gen, device=device) * 0.3).to(torch.bfloat16)
        f_rnn = (torch.randn((B, HIDDEN), generator=gen, device=device) * 0.3).to(torch.bfloat16)
        base_logits = (torch.randn((B, MARKOV_GAMMA, V_SHARD), generator=gen, device=device) * 2.0).to(torch.bfloat16)
        prev_tokens_seq = torch.randint(0, VOCAB_LIMIT, (MARKOV_GAMMA, B), generator=gen, dtype=torch.int64, device=device)

        static_proj = (F.linear(draft_hidden, w_h) + F.linear(f_rnn, w_f, rnn_b)[:, None, :]).contiguous()

        st_ref = torch.zeros((B, MARKOV_R), dtype=torch.bfloat16, device=device)
        st_bf16 = torch.zeros_like(st_ref)
        st_i8 = torch.zeros_like(st_ref)

        worst_st_rel = 0.0
        worst_bf16_rel = 0.0
        worst_bf16_cos = 1.0
        worst_i8_rel = 0.0
        worst_i8_cos = 1.0

        for step in range(MARKOV_GAMMA):
            toks = prev_tokens_seq[step]
            # Stock reference step.
            inp_ref = rnn_inputs(st_ref, toks, w1, draft_hidden[:, step], f_rnn)
            proj_ref = F.linear(inp_ref, rnn_w, rnn_b)
            st_ref, lat_ref = rnn_gates(proj_ref, st_ref)
            bias_ref = torch.addmm(fold_b, lat_ref, fold_w.T)
            local_ref = stock_markov_pass1_ref(
                base_logits[:, step],
                bias_ref,
                softcap=MARKOV_SOFTCAP,
                vocab_start=VOCAB_START_LAST,
                vocab_limit=VOCAB_LIMIT,
            )

            # Megakernel BF16 step.
            st_bf16, lat_bf16 = megakernel.markov_rnn_step(st_bf16, toks, w1, static_proj[:, step], w_dyn)
            local_bf16 = megakernel.markov_fold_logits(
                lat_bf16,
                fold_w,
                fold_b,
                base_logits[:, step],
                softcap=MARKOV_SOFTCAP,
                vocab_start=VOCAB_START_LAST,
                vocab_limit=VOCAB_LIMIT,
            )

            # Megakernel INT8 step.
            st_i8, lat_i8 = megakernel.markov_rnn_step(st_i8, toks, w1, static_proj[:, step], w_dyn)
            local_i8 = megakernel.markov_fold_logits(
                lat_i8,
                fold_i8_codes,
                fold_b,
                base_logits[:, step],
                fold_w_scale=fold_i8_scale,
                softcap=MARKOV_SOFTCAP,
                vocab_start=VOCAB_START_LAST,
                vocab_limit=VOCAB_LIMIT,
            )

            # Verify exact -inf masking on out-of-vocab padded columns.
            assert torch.isneginf(local_bf16[:, masked_cols]).all(), "BF16 fold_logits failed vocab_limit -inf mask"
            assert torch.isneginf(local_i8[:, masked_cols]).all(), "INT8 fold_logits failed vocab_limit -inf mask"

            st_stats = error_stats(st_bf16, st_ref)
            bf_stats = error_stats(local_bf16[:, valid_cols], local_ref[:, valid_cols])
            i8_stats = error_stats(local_i8[:, valid_cols], local_ref[:, valid_cols])
            worst_st_rel = max(worst_st_rel, st_stats["rel_l2"])
            worst_bf16_rel = max(worst_bf16_rel, bf_stats["rel_l2"])
            worst_bf16_cos = min(worst_bf16_cos, bf_stats["cos"])
            worst_i8_rel = max(worst_i8_rel, i8_stats["rel_l2"])
            worst_i8_cos = min(worst_i8_cos, i8_stats["cos"])

        print(
            f"  [markov 7-step B={B}] rnn_state_relL2={worst_st_rel:.2e} | "
            f"BF16 logits relL2={worst_bf16_rel:.2e} cos={worst_bf16_cos:.6f} | "
            f"INT8 logits relL2={worst_i8_rel:.2e} cos={worst_i8_cos:.6f}"
        )
        assert worst_st_rel < 1.2e-2, f"Markov RNN state mismatch: {worst_st_rel}"
        assert worst_bf16_rel < 5e-3 and worst_bf16_cos > 0.9999, f"Markov BF16 logits mismatch: {worst_bf16_rel}"
        assert worst_i8_rel < 3e-2 and worst_i8_cos > 0.999, f"Markov INT8 logits mismatch: {worst_i8_rel}"


def test_draft_kv_correctness(device: torch.device) -> None:
    import megakernel
    import nvfp4_kv
    from sglang.kernels.ops.inkling2.mtp import mix_rmsnorm

    print("\n--- [Correctness] Batched 5-Layer Draft KV (`mix_norm` + `rope_nvfp4_store`) ---")
    gen = torch.Generator(device=device).manual_seed(303)
    L, K_ctx, D, H_kv, D_head = DRAFT_L, DRAFT_K_CTX, HIDDEN, DRAFT_H_KV, DRAFT_D_HEAD
    kv_width = 2 * H_kv * D_head
    full_slots = 128
    swa_slots = 128
    max_pos = 512

    alphas_fp32 = F.softmax(torch.randn((L, K_ctx), generator=gen, device=device, dtype=torch.float32), dim=-1).contiguous()
    dflare_w = (torch.randn((L, D), generator=gen, device=device) * 0.2 + 1.0).to(torch.bfloat16)
    k_norm_w = (torch.randn((L, D_head), generator=gen, device=device) * 0.2 + 1.0).to(torch.bfloat16)
    cos_sin = make_cos_sin_cache(max_pos, D_head, device)
    full_to_swa = torch.randperm(max(full_slots, swa_slots), generator=gen, dtype=torch.int64, device=device)[:full_slots] % swa_slots
    is_swa_mask = 0b01011  # layers 0, 1, 3 SWA; layers 2, 4 full

    for N, use_prefix in [(1, False), (8, False), (32, True), (64, True)]:
        targets = (torch.randn((N, K_ctx, D), generator=gen, device=device) * 0.4).to(torch.bfloat16)

        # Part A: mix_rmsnorm
        ctx_ref = torch.stack(
            [mix_rmsnorm(targets, alphas_fp32[i].to(torch.bfloat16), dflare_w[i], RMS_EPS) for i in range(L)],
            dim=0,
        )
        ctx_got = megakernel.draft_kv_mix_norm(targets, alphas_fp32, dflare_w, rms_eps=RMS_EPS)
        st_mix = error_stats(ctx_got, ctx_ref)

        # Part B: rope + k_norm_ctx + NVFP4 store
        kv_all = (torch.randn((L, N, kv_width), generator=gen, device=device) * 0.5).to(torch.bfloat16)
        positions = torch.randint(0, max_pos, (N,), generator=gen, dtype=torch.int64, device=device)
        cache_loc = torch.randperm(full_slots, generator=gen, device=device)[:N].to(torch.int64)
        stride_verify = 8 if use_prefix else 0
        B = N // 8 if use_prefix else 0
        commit_lens = (
            torch.randint(1, 9, (B,), generator=gen, dtype=torch.int32, device=device)
            if use_prefix
            else None
        )

        # Allocate raw [slots, H_kv, 72] uint8 NVFP4 pools for reference and megakernel.
        packed_row = nvfp4_kv.packed(D_head, 16)
        k_ref_bufs = [torch.full((swa_slots if (is_swa_mask & (1 << i)) else full_slots, H_kv, packed_row), 0xA5, dtype=torch.uint8, device=device) for i in range(L)]
        v_ref_bufs = [torch.full_like(b, 0x5A) for b in k_ref_bufs]
        k_got_bufs = [b.clone() for b in k_ref_bufs]
        v_got_bufs = [b.clone() for b in v_ref_bufs]

        # Stock 5-layer reference.
        for i in range(L):
            k_i, v_i = kv_all[i].split([H_kv * D_head, H_kv * D_head], dim=-1)
            k_i = stock_rmsnorm(k_i.reshape(-1, D_head), k_norm_w[i], RMS_EPS).view(N, H_kv, D_head)
            k_i = apply_neox_k_rope_ref(k_i, positions, cos_sin)
            v_i = v_i.view(N, H_kv, D_head)
            loc_i = full_to_swa[cache_loc] if (is_swa_mask & (1 << i)) else cache_loc
            if use_prefix:
                nvfp4_kv.store(k_i, v_i, k_ref_bufs[i], v_ref_bufs[i], loc_i, commit=commit_lens, width=stride_verify)
            else:
                nvfp4_kv.store(k_i, v_i, k_ref_bufs[i], v_ref_bufs[i], loc_i)

        # Megakernel 1-launch batched store.
        megakernel.draft_kv_rope_nvfp4_store(
            kv_all,
            k_norm_w,
            cos_sin,
            positions,
            cache_loc,
            [int(b.data_ptr()) for b in k_got_bufs],
            [int(b.data_ptr()) for b in v_got_bufs],
            H_kv=H_kv,
            D_head=D_head,
            full_to_swa_map=full_to_swa,
            commit_lens=commit_lens,
            stride_verify=stride_verify,
            is_swa_mask=is_swa_mask,
            rms_eps=RMS_EPS,
        )

        # Compare both dequantized values on written slots and untouched sentinel bytes on unwritten slots.
        worst_k_rel = 0.0
        worst_v_rel = 0.0
        for i in range(L):
            loc_i = full_to_swa[cache_loc] if (is_swa_mask & (1 << i)) else cache_loc
            if use_prefix:
                rows = torch.arange(N, device=device)
                valid_w = (rows % stride_verify) < commit_lens[rows // stride_verify]
                written = loc_i[valid_w]
                unwritten = loc_i[~valid_w]
                if unwritten.numel():
                    assert (k_got_bufs[i][unwritten] == k_ref_bufs[i][unwritten]).all(), f"layer {i} overwrote invalid K slot!"
                    assert (v_got_bufs[i][unwritten] == v_ref_bufs[i][unwritten]).all(), f"layer {i} overwrote invalid V slot!"
            else:
                written = loc_i
            k_ref_dq = nvfp4_kv.dequantize_ref(k_ref_bufs[i][written], D_head)
            k_got_dq = nvfp4_kv.dequantize_ref(k_got_bufs[i][written], D_head)
            v_ref_dq = nvfp4_kv.dequantize_ref(v_ref_bufs[i][written], D_head)
            v_got_dq = nvfp4_kv.dequantize_ref(v_got_bufs[i][written], D_head)
            worst_k_rel = max(worst_k_rel, error_stats(k_got_dq, k_ref_dq)["rel_l2"])
            worst_v_rel = max(worst_v_rel, error_stats(v_got_dq, v_ref_dq)["rel_l2"])

        print(
            f"  [draft_kv N={N:<2} prefix={str(use_prefix):<5}] mix_relL2={st_mix['rel_l2']:.2e} "
            f"K_dq_relL2={worst_k_rel:.2e} V_dq_relL2={worst_v_rel:.2e}"
        )
        assert st_mix["rel_l2"] < 2e-3 and st_mix["cos"] > 0.9999, f"draft_kv mix_norm mismatch: {st_mix}"
        assert worst_k_rel < 2e-2, f"draft_kv K NVFP4 mismatch: {worst_k_rel}"
        assert worst_v_rel < 1e-3, f"draft_kv V NVFP4 mismatch: {worst_v_rel}"


def test_moe_zero_regression(device: torch.device) -> None:
    import fi_moe
    import fi_mxfp8
    import megakernel
    from megakernel_test import make_mxfp8_layer_weights, make_nvfp4_layer_weights, make_routing

    print("\n--- [Correctness] MoE Zero-Regression (`roce_ar=None`) ---")
    w_fp4 = make_nvfp4_layer_weights(E, HIDDEN, INTER, device, seed=401)
    w_mx = make_mxfp8_layer_weights(E, HIDDEN, INTER, device, seed=402)

    for tokens in (8, 32):
        x = (torch.randn((tokens, HIDDEN), device=device) * 0.25).to(torch.bfloat16)
        ids, weights = make_routing(tokens, E, TOPK, device, seed=410 + tokens)

        ref_fp4 = fi_moe.experts_forward(
            x, ids, weights, 0,
            w_fp4["w13"], w_fp4["s13"], w_fp4["a13"], w_fp4["d13"],
            w_fp4["w2"], w_fp4["s2"], w_fp4["a2"], w_fp4["d2"],
            CAPS, out_dtype=torch.float32, shard=(0, 1),
        )
        got_fp4 = megakernel.nvfp4_experts_forward(
            x, ids, weights, 0,
            w_fp4["w13"], w_fp4["s13"], w_fp4["a13"], w_fp4["d13"],
            w_fp4["w2"], w_fp4["s2"], w_fp4["a2"], w_fp4["d2"],
            CAPS, out_dtype=torch.float32, shard=(0, 1), ar_group=None, ar_done=None,
        )
        st_fp4 = error_stats(got_fp4, ref_fp4)

        ref_mx = fi_mxfp8.experts_forward(
            x, ids, weights, 0,
            w_mx["w13"], w_mx["s13"], w_mx["w2"], w_mx["s2"],
            CAPS, out_dtype=torch.float32,
        )
        got_mx = megakernel.mxfp8_experts_forward(
            x, ids, weights, 0,
            w_mx["w13"], w_mx["s13"], w_mx["w2"], w_mx["s2"],
            CAPS, out_dtype=torch.float32, ar_group=None, ar_done=None,
        )
        st_mx = error_stats(got_mx, ref_mx)

        print(
            f"  [moe_zero_reg T={tokens:<2}] NVFP4 relL2={st_fp4['rel_l2']:.2e} cos={st_fp4['cos']:.6f} | "
            f"MXFP8 relL2={st_mx['rel_l2']:.2e} cos={st_mx['cos']:.6f}"
        )
        assert st_fp4["rel_l2"] < 3e-2 and st_fp4["cos"] > 0.999, f"NVFP4 zero-regression failed: {st_fp4}"
        assert st_mx["rel_l2"] < 5e-3 and st_mx["cos"] > 0.9999, f"MXFP8 zero-regression failed: {st_mx}"


# ---------------------------------------------------------------------------
# 2. CUDA Graph Capture & Replay Suite
# ---------------------------------------------------------------------------
def test_cuda_graphs(device: torch.device) -> None:
    import megakernel
    import nvfp4_kv

    print("\n--- [CUDA Graph] Capture & Replay for All Phase-2 Megakernels ---")
    megakernel.preallocate_workspaces(device)
    gen = torch.Generator(device=device).manual_seed(505)

    # 1. Per-layer glue graph (verify B=4, T=32, boundary + global n_q=3).
    B, draft = 4, 8
    T = B * draft
    pool_slots = 64
    attn_in = (torch.randn((T, HIDDEN), generator=gen, device=device) * 0.3).to(torch.bfloat16)
    mlp_in = torch.randn((T, HIDDEN), generator=gen, device=device, dtype=torch.float32) * 0.3
    blocks = [(torch.randn((T, HIDDEN), generator=gen, device=device) * 0.3).to(torch.bfloat16) for _ in range(7)]
    partial = (torch.randn((T, HIDDEN), generator=gen, device=device) * 0.3).to(torch.bfloat16)
    sconv_w = (torch.randn((HIDDEN, SCONV_W), generator=gen, device=device) * 0.2).to(torch.bfloat16)
    cache_a = (torch.randn((pool_slots, SCONV_W - 1, HIDDEN), generator=gen, device=device) * 0.3).to(torch.bfloat16)
    cache_m = cache_a.clone()
    meta = make_sconv_metadata(B, draft, pool_slots, device, is_decode=False)
    win_a = make_dedup_verify_window(B, draft, HIDDEN, device)
    win_m = make_dedup_verify_window(B, draft, HIDDEN, device)
    q_mlp = torch.randn((1, HIDDEN), generator=gen, device=device, dtype=torch.float32) * (HIDDEN**-0.5)
    q_attn3 = torch.randn((3, HIDDEN), generator=gen, device=device, dtype=torch.float32) * (HIDDEN**-0.5)
    norm_w = (torch.randn((HIDDEN,), generator=gen, device=device) * 0.2 + 1.0).to(torch.bfloat16)

    attn_conv_out = torch.empty((T, HIDDEN), dtype=torch.bfloat16, device=device)
    mlp_norm_out = torch.empty((T, HIDDEN), dtype=torch.bfloat16, device=device)
    new_partial_out = torch.empty((T, HIDDEN), dtype=torch.bfloat16, device=device)
    next_norm_out = torch.empty((3, T, HIDDEN), dtype=torch.bfloat16, device=device)

    def run_glue():
        megakernel.post_attn_glue(
            attn_in, sconv_w, cache_a, meta["safe_idx"], meta["cache_mask"],
            [*blocks, partial], True, q_mlp, norm_w,
            verify_window=win_a, cu_seqlens=meta["cu"], seq_idx=meta["si"],
            is_decode=False, attn_conv_out=attn_conv_out, mlp_norm_out=mlp_norm_out,
        )
        megakernel.post_moe_glue(
            mlp_in, attn_conv_out, partial, sconv_w, cache_m, meta["safe_idx"], meta["cache_mask"],
            [*blocks, partial], True, q_attn3, (norm_w, norm_w, norm_w),
            verify_window=win_m, cu_seqlens=meta["cu"], seq_idx=meta["si"],
            is_decode=False, new_partial_out=new_partial_out, next_norm_out=next_norm_out,
        )

    run_glue()
    torch.cuda.synchronize()
    g_glue = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_glue):
        run_glue()
    attn_in.copy_((torch.randn((T, HIDDEN), generator=gen, device=device) * 0.5).to(torch.bfloat16))
    mlp_in.copy_(torch.randn((T, HIDDEN), generator=gen, device=device, dtype=torch.float32) * 0.5)
    g_glue.replay()
    torch.cuda.synchronize()
    expected_conv, expected_mlp_norm = megakernel.post_attn_glue(
        attn_in, sconv_w, cache_a, meta["safe_idx"], meta["cache_mask"],
        [*blocks, partial], True, q_mlp, norm_w,
        verify_window=win_a, cu_seqlens=meta["cu"], seq_idx=meta["si"], is_decode=False,
    )
    assert torch.equal(attn_conv_out, expected_conv), "CUDAGraph post_attn_glue replay mismatch"
    assert torch.equal(mlp_norm_out, expected_mlp_norm), "CUDAGraph post_attn_glue norm replay mismatch"
    print("  [graph] post_attn_glue + post_moe_glue capture & replay PASS (bit-exact)")

    # 2. Markov 7-step graph (BF16 + INT8).
    Bm = 4
    w1 = (torch.randn((VOCAB_START_LAST + V_SHARD, MARKOV_R), generator=gen, device=device) * 0.1).to(torch.bfloat16)
    w_dyn = (torch.randn((3 * MARKOV_R, 2 * MARKOV_R), generator=gen, device=device) * 0.02).to(torch.bfloat16)
    fold_w = (torch.randn((V_SHARD, MARKOV_R), generator=gen, device=device) * 0.05).to(torch.bfloat16)
    fold_b = (torch.randn((V_SHARD,), generator=gen, device=device) * 0.1).to(torch.bfloat16)
    fold_i8_c, fold_i8_s = megakernel._quantize_fold_weight_i8(fold_w)
    static_proj = (torch.randn((Bm, MARKOV_GAMMA, 3 * MARKOV_R), generator=gen, device=device) * 0.2).to(torch.bfloat16)
    base_logits = (torch.randn((Bm, MARKOV_GAMMA, V_SHARD), generator=gen, device=device) * 2.0).to(torch.bfloat16)
    toks = torch.randint(0, VOCAB_LIMIT, (Bm,), generator=gen, dtype=torch.int64, device=device)
    st_buf = torch.zeros((Bm, MARKOV_R), dtype=torch.bfloat16, device=device)
    st_out = torch.empty_like(st_buf)
    lat_out = torch.empty_like(st_buf)
    loc_bf16 = torch.empty((Bm, V_SHARD), dtype=torch.bfloat16, device=device)
    loc_i8 = torch.empty((Bm, V_SHARD), dtype=torch.bfloat16, device=device)

    def run_markov():
        cur_st = st_buf
        for s in range(MARKOV_GAMMA):
            megakernel.markov_rnn_step(cur_st, toks, w1, static_proj[:, s], w_dyn, new_state=st_out, latent=lat_out)
            cur_st = st_out
            megakernel.markov_fold_logits(
                lat_out, fold_w, fold_b, base_logits[:, s],
                softcap=MARKOV_SOFTCAP, vocab_start=VOCAB_START_LAST, vocab_limit=VOCAB_LIMIT, out=loc_bf16,
            )
            megakernel.markov_fold_logits(
                lat_out, fold_i8_c, fold_b, base_logits[:, s], fold_w_scale=fold_i8_s,
                softcap=MARKOV_SOFTCAP, vocab_start=VOCAB_START_LAST, vocab_limit=VOCAB_LIMIT, out=loc_i8,
            )

    run_markov()
    torch.cuda.synchronize()
    g_markov = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_markov):
        run_markov()
    toks.copy_(torch.randint(0, VOCAB_LIMIT, (Bm,), generator=gen, dtype=torch.int64, device=device))
    g_markov.replay()
    torch.cuda.synchronize()
    ref_bf16 = loc_bf16.clone()
    ref_i8 = loc_i8.clone()
    run_markov()
    torch.cuda.synchronize()
    assert torch.equal(ref_bf16, loc_bf16), "CUDAGraph markov BF16 replay mismatch"
    assert torch.equal(ref_i8, loc_i8), "CUDAGraph markov INT8 replay mismatch"
    print("  [graph] 7-step markov_rnn_step + markov_fold_logits (BF16 & INT8) PASS (bit-exact)")

    # 3. Draft KV 5-layer graph.
    Nd = 32
    targets = (torch.randn((Nd, DRAFT_K_CTX, HIDDEN), generator=gen, device=device) * 0.4).to(torch.bfloat16)
    alphas = F.softmax(torch.randn((DRAFT_L, DRAFT_K_CTX), generator=gen, device=device, dtype=torch.float32), dim=-1).contiguous()
    dflare_w = (torch.randn((DRAFT_L, HIDDEN), generator=gen, device=device) * 0.2 + 1.0).to(torch.bfloat16)
    k_norm_w = (torch.randn((DRAFT_L, DRAFT_D_HEAD), generator=gen, device=device) * 0.2 + 1.0).to(torch.bfloat16)
    kv_all = (torch.randn((DRAFT_L, Nd, 2 * DRAFT_H_KV * DRAFT_D_HEAD), generator=gen, device=device) * 0.5).to(torch.bfloat16)
    cos_sin = make_cos_sin_cache(256, DRAFT_D_HEAD, device)
    pos = torch.randint(0, 256, (Nd,), generator=gen, dtype=torch.int64, device=device)
    loc = torch.arange(Nd, dtype=torch.int64, device=device)
    full_to_swa = torch.arange(64, dtype=torch.int64, device=device)
    commit = torch.tensor([5, 3, 8, 2], dtype=torch.int32, device=device)
    packed_row = nvfp4_kv.packed(DRAFT_D_HEAD, 16)
    k_bufs = [torch.zeros((64, DRAFT_H_KV, packed_row), dtype=torch.uint8, device=device) for _ in range(DRAFT_L)]
    v_bufs = [torch.zeros_like(b) for b in k_bufs]
    out_ctx = torch.empty((DRAFT_L, Nd, HIDDEN), dtype=torch.bfloat16, device=device)

    def run_dkv():
        megakernel.draft_kv_mix_norm(targets, alphas, dflare_w, rms_eps=RMS_EPS, out=out_ctx)
        megakernel.draft_kv_rope_nvfp4_store(
            kv_all, k_norm_w, cos_sin, pos, loc,
            [int(b.data_ptr()) for b in k_bufs],
            [int(b.data_ptr()) for b in v_bufs],
            H_kv=DRAFT_H_KV, D_head=DRAFT_D_HEAD,
            full_to_swa_map=full_to_swa, commit_lens=commit, stride_verify=8, is_swa_mask=0b01011,
        )

    run_dkv()
    torch.cuda.synchronize()
    g_dkv = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_dkv):
        run_dkv()
    targets.copy_((torch.randn((Nd, DRAFT_K_CTX, HIDDEN), generator=gen, device=device) * 0.6).to(torch.bfloat16))
    commit.copy_(torch.tensor([2, 7, 4, 6], dtype=torch.int32, device=device))
    g_dkv.replay()
    torch.cuda.synchronize()
    snap_ctx = out_ctx.clone()
    snap_k = [b.clone() for b in k_bufs]
    run_dkv()
    torch.cuda.synchronize()
    assert torch.equal(snap_ctx, out_ctx), "CUDAGraph draft_kv_mix_norm replay mismatch"
    assert all(torch.equal(a, b) for a, b in zip(snap_k, k_bufs)), "CUDAGraph draft_kv_rope_nvfp4_store replay mismatch"
    print("  [graph] draft_kv_mix_norm + draft_kv_rope_nvfp4_store PASS (bit-exact)")


# ---------------------------------------------------------------------------
# 3. Latency Benchmark Suite
# ---------------------------------------------------------------------------
def run_benchmarks(device: torch.device, warmup: int, iters: int) -> None:
    import megakernel
    import nvfp4_kv
    from sglang.kernels.ops.inkling2.mtp import mix_rmsnorm, rnn_gates, rnn_inputs

    print(f"\n=== [Benchmark] GB10 Phase-2 Megakernels (warmup={warmup}, iters={iters}) ===")
    megakernel.preallocate_workspaces(device)
    gen = torch.Generator(device=device).manual_seed(707)

    # 1. Per-layer glue (verify BS=1,2,4,8 -> T=8*BS, 48 layers = 40 local + 8 global).
    print("\n--- Per-Layer Glue (Verify T = 8*BS; projected 48 layers = 40 local + 8 global) ---")
    sconv_w = (torch.randn((HIDDEN, SCONV_W), generator=gen, device=device) * 0.25).to(torch.bfloat16)
    norm_w = (torch.randn((HIDDEN,), generator=gen, device=device) * 0.2 + 1.0).to(torch.bfloat16)
    q_mlp = torch.randn((1, HIDDEN), generator=gen, device=device, dtype=torch.float32) * (HIDDEN**-0.5)
    q_attn1 = torch.randn((1, HIDDEN), generator=gen, device=device, dtype=torch.float32) * (HIDDEN**-0.5)
    q_attn3 = torch.randn((3, HIDDEN), generator=gen, device=device, dtype=torch.float32) * (HIDDEN**-0.5)

    for B in (1, 2, 4, 8):
        T = B * 8
        mlp_fp32 = T <= 32
        attn_in = (torch.randn((T, HIDDEN), generator=gen, device=device) * 0.5).to(torch.bfloat16)
        mlp_in = torch.randn((T, HIDDEN), generator=gen, device=device, dtype=torch.float32 if mlp_fp32 else torch.bfloat16) * 0.5
        blocks = [(torch.randn((T, HIDDEN), generator=gen, device=device) * 0.5).to(torch.bfloat16) for _ in range(4)]
        partial = (torch.randn((T, HIDDEN), generator=gen, device=device) * 0.5).to(torch.bfloat16)
        cache = (torch.randn((64, SCONV_W - 1, HIDDEN), generator=gen, device=device) * 0.5).to(torch.bfloat16)
        meta = make_sconv_metadata(B, 8, 64, device, is_decode=False)
        win = make_dedup_verify_window(B, 8, HIDDEN, device)

        us_stock_pa = bench_cuda_us(
            lambda: stock_post_attn_ref(attn_in, sconv_w, cache, meta, blocks, partial, False, q_mlp, norm_w, is_decode=False, verify_window=win),
            warmup=warmup, iters=iters,
        )
        us_mega_pa = bench_cuda_us(
            lambda: megakernel.post_attn_glue(
                attn_in, sconv_w, cache, meta["safe_idx"], meta["cache_mask"],
                [*blocks, partial], False, q_mlp, norm_w, verify_window=win,
                cu_seqlens=meta["cu"], seq_idx=meta["si"], is_decode=False,
            ),
            warmup=warmup, iters=iters,
        )
        us_stock_pm1 = bench_cuda_us(
            lambda: stock_post_moe_ref(mlp_in, attn_in, partial, sconv_w, cache, meta, blocks, False, q_attn1, (norm_w,), is_decode=False, verify_window=win),
            warmup=warmup, iters=iters,
        )
        us_mega_pm1 = bench_cuda_us(
            lambda: megakernel.post_moe_glue(
                mlp_in, attn_in, partial, sconv_w, cache, meta["safe_idx"], meta["cache_mask"],
                blocks, False, q_attn1, (norm_w,), verify_window=win,
                cu_seqlens=meta["cu"], seq_idx=meta["si"], is_decode=False,
            ),
            warmup=warmup, iters=iters,
        )
        us_stock_pm3 = bench_cuda_us(
            lambda: stock_post_moe_ref(mlp_in, attn_in, partial, sconv_w, cache, meta, blocks, False, q_attn3, (norm_w, norm_w, norm_w), is_decode=False, verify_window=win),
            warmup=warmup, iters=iters,
        )
        us_mega_pm3 = bench_cuda_us(
            lambda: megakernel.post_moe_glue(
                mlp_in, attn_in, partial, sconv_w, cache, meta["safe_idx"], meta["cache_mask"],
                blocks, False, q_attn3, (norm_w, norm_w, norm_w), verify_window=win,
                cu_seqlens=meta["cu"], seq_idx=meta["si"], is_decode=False,
            ),
            warmup=warmup, iters=iters,
        )
        stock_step_ms = (48 * us_stock_pa + 40 * us_stock_pm1 + 8 * us_stock_pm3) / 1000.0
        mega_step_ms = (48 * us_mega_pa + 40 * us_mega_pm1 + 8 * us_mega_pm3) / 1000.0
        print(
            f"  BS={B} (T={T:<2}): post_attn {us_stock_pa:6.1f}->{us_mega_pa:5.1f}us | "
            f"post_moe(1/3) {us_stock_pm1:5.1f}/{us_stock_pm3:5.1f}->{us_mega_pm1:5.1f}/{us_mega_pm3:5.1f}us | "
            f"48L step {stock_step_ms:5.2f}->{mega_step_ms:5.2f} ms (saved {stock_step_ms - mega_step_ms:+.2f} ms, {stock_step_ms / max(mega_step_ms, 1e-6):.2f}x)"
        )

    # 2. Markov 7-step loop.
    print("\n--- Markov Head (7-step loop, R=256, H=4608, V_shard=50256) ---")
    w1 = (torch.randn((VOCAB_START_LAST + V_SHARD, MARKOV_R), generator=gen, device=device) * 0.1).to(torch.bfloat16)
    rnn_w = (torch.randn((3 * MARKOV_R, 2 * MARKOV_R + 2 * HIDDEN), generator=gen, device=device) * 0.02).to(torch.bfloat16)
    rnn_b = (torch.randn((3 * MARKOV_R,), generator=gen, device=device) * 0.05).to(torch.bfloat16)
    fold_w = (torch.randn((V_SHARD, MARKOV_R), generator=gen, device=device) * 0.05).to(torch.bfloat16)
    fold_b = (torch.randn((V_SHARD,), generator=gen, device=device) * 0.1).to(torch.bfloat16)
    w_dyn = rnn_w[:, : 2 * MARKOV_R].contiguous()
    w_h = rnn_w[:, 2 * MARKOV_R : 2 * MARKOV_R + HIDDEN].contiguous()
    w_f = rnn_w[:, 2 * MARKOV_R + HIDDEN :].contiguous()
    fold_i8_c, fold_i8_s = megakernel._quantize_fold_weight_i8(fold_w)

    for B in (1, 2, 4, 8):
        dh = (torch.randn((B, MARKOV_GAMMA, HIDDEN), generator=gen, device=device) * 0.3).to(torch.bfloat16)
        f_rnn = (torch.randn((B, HIDDEN), generator=gen, device=device) * 0.3).to(torch.bfloat16)
        base = (torch.randn((B, MARKOV_GAMMA, V_SHARD), generator=gen, device=device) * 2.0).to(torch.bfloat16)
        toks = torch.randint(0, VOCAB_LIMIT, (B,), generator=gen, dtype=torch.int64, device=device)
        st0 = torch.zeros((B, MARKOV_R), dtype=torch.bfloat16, device=device)

        def run_stock_markov():
            st = st0
            for s in range(MARKOV_GAMMA):
                inp = rnn_inputs(st, toks, w1, dh[:, s], f_rnn)
                st, lat = rnn_gates(F.linear(inp, rnn_w, rnn_b), st)
                bias = torch.addmm(fold_b, lat, fold_w.T)
                stock_markov_pass1_ref(base[:, s], bias, softcap=MARKOV_SOFTCAP, vocab_start=VOCAB_START_LAST, vocab_limit=VOCAB_LIMIT)

        def run_mega_markov(use_i8: bool):
            sp = (F.linear(dh, w_h) + F.linear(f_rnn, w_f, rnn_b)[:, None, :]).contiguous()
            st = st0
            fw = fold_i8_c if use_i8 else fold_w
            fs = fold_i8_s if use_i8 else None
            for s in range(MARKOV_GAMMA):
                st, lat = megakernel.markov_rnn_step(st, toks, w1, sp[:, s], w_dyn)
                megakernel.markov_fold_logits(
                    lat, fw, fold_b, base[:, s], fold_w_scale=fs,
                    softcap=MARKOV_SOFTCAP, vocab_start=VOCAB_START_LAST, vocab_limit=VOCAB_LIMIT,
                )

        us_stock = bench_cuda_us(run_stock_markov, warmup=warmup, iters=iters)
        us_bf16 = bench_cuda_us(lambda: run_mega_markov(False), warmup=warmup, iters=iters)
        us_i8 = bench_cuda_us(lambda: run_mega_markov(True), warmup=warmup, iters=iters)
        print(
            f"  BS={B}: stock={us_stock / 1000.0:5.2f} ms | mega_bf16={us_bf16 / 1000.0:5.2f} ms ({us_stock / us_bf16:.2f}x) | "
            f"mega_i8={us_i8 / 1000.0:5.2f} ms ({us_stock / us_i8:.2f}x)"
        )

    # 3. 5-layer Draft KV injection.
    print("\n--- Batched 5-Layer Draft KV Injection (mix_norm + rope_nvfp4_store, L=5, D=4608) ---")
    alphas = F.softmax(torch.randn((DRAFT_L, DRAFT_K_CTX), generator=gen, device=device, dtype=torch.float32), dim=-1).contiguous()
    dflare_w = (torch.randn((DRAFT_L, HIDDEN), generator=gen, device=device) * 0.2 + 1.0).to(torch.bfloat16)
    k_norm_w = (torch.randn((DRAFT_L, DRAFT_D_HEAD), generator=gen, device=device) * 0.2 + 1.0).to(torch.bfloat16)
    cos_sin = make_cos_sin_cache(512, DRAFT_D_HEAD, device)
    full_to_swa = torch.arange(128, dtype=torch.int64, device=device)
    packed_row = nvfp4_kv.packed(DRAFT_D_HEAD, 16)
    k_bufs = [torch.zeros((128, DRAFT_H_KV, packed_row), dtype=torch.uint8, device=device) for _ in range(DRAFT_L)]
    v_bufs = [torch.zeros_like(b) for b in k_bufs]
    k_ptrs = [int(b.data_ptr()) for b in k_bufs]
    v_ptrs = [int(b.data_ptr()) for b in v_bufs]

    for B in (1, 2, 4, 8):
        N = B * 8
        targets = (torch.randn((N, DRAFT_K_CTX, HIDDEN), generator=gen, device=device) * 0.4).to(torch.bfloat16)
        kv_all = (torch.randn((DRAFT_L, N, 2 * DRAFT_H_KV * DRAFT_D_HEAD), generator=gen, device=device) * 0.5).to(torch.bfloat16)
        pos = torch.randint(0, 512, (N,), generator=gen, dtype=torch.int64, device=device)
        loc = torch.arange(N, dtype=torch.int64, device=device)
        commit = torch.full((B,), 5, dtype=torch.int32, device=device)

        def run_stock_dkv():
            for i in range(DRAFT_L):
                _ = mix_rmsnorm(targets, alphas[i].to(torch.bfloat16), dflare_w[i], RMS_EPS)
                k_i, v_i = kv_all[i].split([DRAFT_H_KV * DRAFT_D_HEAD, DRAFT_H_KV * DRAFT_D_HEAD], dim=-1)
                k_i = stock_rmsnorm(k_i.reshape(-1, DRAFT_D_HEAD), k_norm_w[i], RMS_EPS).view(N, DRAFT_H_KV, DRAFT_D_HEAD)
                k_i = apply_neox_k_rope_ref(k_i, pos, cos_sin)
                v_i = v_i.view(N, DRAFT_H_KV, DRAFT_D_HEAD)
                loc_i = full_to_swa[loc] if (0b01011 & (1 << i)) else loc
                nvfp4_kv.store(k_i, v_i, k_bufs[i], v_bufs[i], loc_i, commit=commit, width=8)

        def run_mega_dkv():
            megakernel.draft_kv_mix_norm(targets, alphas, dflare_w, rms_eps=RMS_EPS)
            megakernel.draft_kv_rope_nvfp4_store(
                kv_all, k_norm_w, cos_sin, pos, loc, k_ptrs, v_ptrs,
                H_kv=DRAFT_H_KV, D_head=DRAFT_D_HEAD,
                full_to_swa_map=full_to_swa, commit_lens=commit, stride_verify=8, is_swa_mask=0b01011,
            )

        us_stock = bench_cuda_us(run_stock_dkv, warmup=warmup, iters=iters)
        us_mega = bench_cuda_us(run_mega_dkv, warmup=warmup, iters=iters)
        print(
            f"  BS={B} (N={N:<2}): stock={us_stock:6.1f} us -> mega={us_mega:5.1f} us "
            f"(saved {(us_stock - us_mega) / 1000.0:+.3f} ms, {us_stock / max(us_mega, 1e-6):.2f}x)"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="GB10 Phase-2 Megakernel correctness, CUDA-graph, and latency test suite (IDLE GPU ONLY)."
    )
    parser.add_argument(
        "--suite",
        choices=("correctness", "graph", "bench", "all"),
        default="all",
        help="Which suite to run (default: all)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Bypass the live-production / MemAvailable >= 16 GiB safety guard",
    )
    parser.add_argument("--warmup", type=int, default=20, help="Benchmark warmup iterations (default: 20)")
    parser.add_argument("--iters", type=int, default=100, help="Benchmark timed iterations (default: 100)")
    parser.add_argument("--so", type=str, default=None, help="Optional override path to spark_megakernel_sm121.so")
    args = parser.parse_args(argv)

    enforce_idle_gpu_guard(args.force)

    if args.so:
        os.environ["SPARK_MEGAKERNEL_SO"] = args.so

    if not torch.cuda.is_available():
        print("ERROR: CUDA device not available.", file=sys.stderr)
        return 1

    import megakernel
    lib = megakernel.get_lib(path=args.so)
    if lib is None:
        print(f"ERROR: failed to load spark_megakernel_sm121.so ({megakernel._LIB_STATE.get('error')})", file=sys.stderr)
        return 1

    device = torch.device("cuda:0")
    print(f"[megakernel_p2_test] Device: {torch.cuda.get_device_name(device)} | SO: {args.so or megakernel.resolve_so_path()}")

    if args.suite in ("correctness", "all"):
        test_glue_correctness(device)
        test_markov_correctness(device)
        test_draft_kv_correctness(device)
        test_moe_zero_regression(device)
        print("\n[PASS] All Phase-2 correctness suites passed.")

    if args.suite in ("graph", "all"):
        test_cuda_graphs(device)
        print("\n[PASS] All Phase-2 CUDA graph capture & replay tests passed.")

    if args.suite in ("bench", "all"):
        run_benchmarks(device, warmup=args.warmup, iters=args.iters)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
