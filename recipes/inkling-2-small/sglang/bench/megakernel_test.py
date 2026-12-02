#!/usr/bin/env python3
"""Comprehensive GB10 GPU correctness, CUDA-graph safety, and latency benchmark suite
for the Inkling-2-Small SM121 Megakernel Suite.

IDLE GPU ONLY! Refuses to run if MemAvailable < 16 GiB or a live `inkling2` container /
SGLang server process is detected (unless `--force` is explicitly passed).

Tests at exact Inkling-2-Small TP=4 sharded production shapes:
  - NVFP4 MoE (layers 0..39):  E=384, inter=576, hidden=4608, top_k=8, CAPS=(4.0, 25.0)
  - MXFP8 MoE (layers 40..47): E=384, inter=576, hidden=4608, top_k=8, CAPS=(4.0, 25.0)
  - P12 Dense:                 qkvr (3792x4608, 3-source), wo (4608x1536), lm_head (50256x4608, fp32+softcap)
  - Router:                    E=384, hidden=4608, top_k=8, bias + logsigmoid renorm + dead-row masking

Suites (`--suite`):
  - correctness : compares all megakernels against exact stock fi_moe / fi_mxfp8 / dense_p12 / Inkling2Gate
  - graph       : captures & replays every megakernel in torch.cuda.CUDAGraph(), mutating live_table between replays
  - bench       : median of 100 CUDA-event runs for BS=1 (K=1,3,5,8), BS=2, BS=4, BS=8; reports ms saved/step & GB/s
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
from types import SimpleNamespace

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
PATCHES_DIR = REPO_ROOT / "patches"
if str(PATCHES_DIR) not in sys.path:
    sys.path.insert(0, str(PATCHES_DIR))

# Exact Inkling-2-Small TP=4 sharded shapes on GB10.
E = 384
INTER = 576      # 2304 // 4
HIDDEN = 4608
TOPK = 8
CAPS = (4.0, 25.0)
QKVR_N, QKVR_K = 3792, 4608
QKVR_RANGES = [(0, 1536, 0), (1536, 2688, 1), (2688, 3792, 2)]
WO_N, WO_K = 4608, 1536
LM_HEAD_N, LM_HEAD_K = 50256, 4608
LM_SOFTCAP = 30.0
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

    # Check running docker containers if docker CLI is reachable.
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

    # Also check /proc for active sglang server processes.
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
# Helper Utilities
# ---------------------------------------------------------------------------
def make_live_table(tokens: int, k_per_req: int, stride: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Build roce_live table and boolean mask for `tokens` rows (bs = tokens // stride, K live per request)."""
    import roce_live

    rows = torch.arange(tokens, device=device)
    live = (rows % stride) < k_per_req
    table = torch.zeros(2 + tokens, dtype=torch.int32, device=device)
    roce_live.fill(table, live)
    return table, live


def set_roce_live_table(table: torch.Tensor | None, tokens: int) -> None:
    """Temporarily bind a roce_live table into `roce_live._ctx` for megakernel dispatch."""
    import roce_live

    roce_live._ctx["table"] = table
    roce_live._ctx["rows"] = tokens if table is not None else 0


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
    return {"max_abs": max_abs, "mean_abs": mean_abs, "rel_l2": rel_l2, "cos": cos}


def make_nvfp4_layer_weights(num_local: int, hidden: int, inter: int, device: torch.device, seed: int = 101):
    """Create realistic NVFP4 weights, 128x4 plain scales, CSF-packed scales, amax, and denom tensors."""
    import fi_moe
    import scale_pack
    if scale_pack.gemm_module() is not None:
        scale_pack._GEMM["ok"] = True

    gen = torch.Generator(device=device).manual_seed(seed)
    w13 = torch.randint(0, 256, (num_local, 2 * inter, hidden // 2), generator=gen, dtype=torch.uint8, device=device)
    w2 = torch.randint(0, 256, (num_local, hidden, inter // 2), generator=gen, dtype=torch.uint8, device=device)
    # Realistic narrow e4m3 scales (exponent range around 0.25..4.0 -> uint8 48..88) with occasional wider groups.
    s13_raw = torch.randint(48, 64, (num_local, 2 * inter, hidden // 16), generator=gen, dtype=torch.uint8, device=device)
    s2_raw = torch.randint(48, 64, (num_local, hidden, inter // 16), generator=gen, dtype=torch.uint8, device=device)
    s13_raw[:, ::64, ::16] = 88
    s2_raw[:, ::64, ::8] = 88

    s13 = fi_moe.swizzle_scales_128x4(s13_raw)
    s2 = fi_moe.swizzle_scales_128x4(s2_raw)
    p13 = scale_pack.pack(s13)
    p2 = scale_pack.pack(s2)
    scale_pack.scratch(p13)
    scale_pack.scratch(p2)

    a13 = torch.empty(num_local, dtype=torch.float32, device=device).uniform_(0.5, 2.0, generator=gen)
    a2 = torch.empty(num_local, dtype=torch.float32, device=device).uniform_(0.5, 2.0, generator=gen)
    d13 = torch.tensor([1.0], dtype=torch.float32, device=device)
    d2 = torch.tensor([1.0], dtype=torch.float32, device=device)
    return {
        "w13": w13, "s13": s13, "p13": p13, "a13": a13, "d13": d13,
        "w2": w2, "s2": s2, "p2": p2, "a2": a2, "d2": d2,
    }


def make_mxfp8_layer_weights(num_local: int, hidden: int, inter: int, device: torch.device, seed: int = 202):
    """Create realistic MXFP8 e4m3 weights and K-major packed UE8M0 scales."""
    import fi_mxfp8

    gen = torch.Generator(device=device).manual_seed(seed)
    w13 = (torch.randn((num_local, 2 * inter, hidden), generator=gen, device=device) * 0.5).to(torch.float8_e4m3fn)
    w2 = (torch.randn((num_local, hidden, inter), generator=gen, device=device) * 0.5).to(torch.float8_e4m3fn)
    # Realistic UE8M0 exponents around 2^-5 .. 2^-2 -> biased exponent 122..125.
    e13 = torch.randint(121, 126, (num_local, 2 * inter, hidden // 32), generator=gen, dtype=torch.uint8, device=device)
    e2 = torch.randint(121, 126, (num_local, hidden, inter // 32), generator=gen, dtype=torch.uint8, device=device)
    s13 = fi_mxfp8.pack_scales(e13)
    s2 = fi_mxfp8.pack_scales(e2)
    return {"w13": w13, "s13": s13, "w2": w2, "s2": s2}


def make_routing(tokens: int, num_experts: int, top_k: int, device: torch.device, seed: int = 303):
    gen = torch.Generator(device=device).manual_seed(seed)
    scores = torch.randn((tokens, num_experts), generator=gen, device=device)
    _, ids = torch.topk(scores, top_k, dim=-1)
    ids = ids.to(torch.int32).contiguous()
    weights = F.softmax(torch.randn((tokens, top_k), generator=gen, device=device), dim=-1).to(torch.float32) * ROUTE_SCALE
    return ids, weights


def make_stock_gate(num_experts: int, hidden: int, device: torch.device, with_bias: bool = True, seed: int = 404):
    from sglang.srt.models.inkling_common.inkling2_moe import Inkling2Gate

    cfg = SimpleNamespace(
        num_experts_per_tok=TOPK,
        route_scale=ROUTE_SCALE,
        n_routed_experts=num_experts,
        hidden_size=hidden,
        use_gate_bias=with_bias,
    )
    gate = Inkling2Gate(cfg).to(device=device)
    gen = torch.Generator(device=device).manual_seed(seed)
    with torch.no_grad():
        gate.weight.data = (torch.randn((num_experts, hidden), generator=gen, device=device) * 0.05).to(torch.bfloat16)
        if with_bias and gate.bias is not None:
            gate.bias.data = torch.randn((num_experts,), generator=gen, device=device, dtype=torch.float32) * 0.1
    return gate


# ---------------------------------------------------------------------------
# 1. Correctness Suite
# ---------------------------------------------------------------------------
def test_nvfp4_correctness(device: torch.device) -> None:
    import fi_moe
    import megakernel

    print("\n--- [Correctness] NVFP4 MoE Megakernel (E=384, inter=576, hidden=4608) ---")
    w = make_nvfp4_layer_weights(E, HIDDEN, INTER, device)

    for tokens in (8, 16, 32, 64):
        x = (torch.randn((tokens, HIDDEN), device=device) * 0.25).to(torch.bfloat16)
        ids, weights = make_routing(tokens, E, TOPK, device, seed=1000 + tokens)

        # (a) Plain 128x4 scales vs stock fi_moe
        ref_plain = fi_moe.experts_forward(
            x, ids, weights, 0, w["w13"], w["s13"], w["a13"], w["d13"],
            w["w2"], w["s2"], w["a2"], w["d2"], CAPS, out_dtype=torch.float32,
            shard=(0, 1),
        )
        got_plain = megakernel.nvfp4_experts_forward(
            x, ids, weights, 0, w["w13"], w["s13"], w["a13"], w["d13"],
            w["w2"], w["s2"], w["a2"], w["d2"], CAPS, out_dtype=torch.float32,
            shard=(0, 1),
        )
        st_plain = error_stats(got_plain, ref_plain)
        print(f"  M={tokens:2d} plain : rel_l2={st_plain['rel_l2']:.5f} cos={st_plain['cos']:.6f} max_abs={st_plain['max_abs']:.5f}")
        assert st_plain["cos"] > 0.999 and st_plain["rel_l2"] < 0.05, f"NVFP4 plain mismatch: {st_plain}"

        # (b) CSF-packed scales vs stock fi_moe (and exact equality with mega plain!)
        got_csf = megakernel.nvfp4_experts_forward(
            x, ids, weights, 0, w["w13"], None, w["a13"], w["d13"],
            w["w2"], None, w["a2"], w["d2"], CAPS, out_dtype=torch.float32, pack=(w["p13"], w["p2"]),
        )
        csf_rel = ((got_csf - got_plain).float().norm() / got_plain.float().norm().clamp_min(1e-12)).item()
        print(f"  M={tokens:2d} csf_vs_plain: rel_l2={csf_rel:.2e}")
        assert csf_rel < 1e-5, f"CSF-packed mega_nvfp4_moe diverged from plain: rel_l2={csf_rel}" 

    # (c) With live_table (BS=2, M=16, K=3 live per 8-row request)
    tokens = 16
    x = (torch.randn((tokens, HIDDEN), device=device) * 0.25).to(torch.bfloat16)
    ids, weights = make_routing(tokens, E, TOPK, device, seed=1234)
    table, live_mask = make_live_table(tokens, k_per_req=3, stride=8, device=device)
    ref_full = fi_moe.experts_forward(
        x, ids, weights, 0, w["w13"], w["s13"], w["a13"], w["d13"],
        w["w2"], w["s2"], w["a2"], w["d2"], CAPS, out_dtype=torch.float32,
            shard=(0, 1),
        )
    try:
        set_roce_live_table(table, tokens)
        got_live = megakernel.nvfp4_experts_forward(
            x, ids, weights, 0, w["w13"], None, w["a13"], w["d13"],
            w["w2"], None, w["a2"], w["d2"], CAPS, out_dtype=torch.float32, pack=(w["p13"], w["p2"]),
        )
    finally:
        set_roce_live_table(None, 0)
    assert torch.isfinite(got_live).all(), "Dead rows must stay finite"
    st_live = error_stats(got_live, ref_full, mask=live_mask)
    print(f"  M=16 live(K=3): rel_l2={st_live['rel_l2']:.5f} cos={st_live['cos']:.6f} max_abs={st_live['max_abs']:.5f}")
    assert st_live["cos"] > 0.999 and st_live["rel_l2"] < 0.05, f"NVFP4 live_table mismatch: {st_live}"

    # (d) With amax_exchange (simulated world=4, rank=1 with synthetic peer amax values)
    world, rank = 4, 1
    peer_amax = torch.rand((world, tokens * TOPK), device=device, dtype=torch.float32) * 3.0

    def sim_exchange(parts: torch.Tensor) -> torch.Tensor:
        out_p = peer_amax.clone()
        out_p[rank].copy_(parts[rank])
        return out_p

    ref_ex = fi_moe.experts_forward(
        x, ids, weights, 0, w["w13"], w["s13"], w["a13"], w["d13"],
        w["w2"], w["s2"], w["a2"], w["d2"], CAPS, out_dtype=torch.float32,
        shard=(rank, world), exchange=sim_exchange,
    )
    got_ex = megakernel.nvfp4_experts_forward(
        x, ids, weights, 0, w["w13"], None, w["a13"], w["d13"],
        w["w2"], None, w["a2"], w["d2"], CAPS, out_dtype=torch.float32,
        shard=(rank, world), exchange=sim_exchange, pack=(w["p13"], w["p2"]),
    )
    st_ex = error_stats(got_ex, ref_ex)
    print(f"  M=16 amax_exch: rel_l2={st_ex['rel_l2']:.5f} cos={st_ex['cos']:.6f} max_abs={st_ex['max_abs']:.5f}")
    assert st_ex["cos"] > 0.999 and st_ex["rel_l2"] < 0.05, f"NVFP4 amax_exchange mismatch: {st_ex}"
    print("[PASS] NVFP4 MoE correctness")


def test_mxfp8_correctness(device: torch.device) -> None:
    import fi_mxfp8
    import megakernel

    print("\n--- [Correctness] MXFP8 MoE Megakernel (E=384, inter=576, hidden=4608) ---")
    w = make_mxfp8_layer_weights(E, HIDDEN, INTER, device)

    for tokens in (8, 16, 32, 64):
        x = (torch.randn((tokens, HIDDEN), device=device) * 0.25).to(torch.bfloat16)
        ids, weights = make_routing(tokens, E, TOPK, device, seed=2000 + tokens)

        ref = fi_mxfp8.experts_forward(
            x, ids, weights, 0, w["w13"], w["s13"], w["w2"], w["s2"], CAPS, out_dtype=torch.float32
        )
        got = megakernel.mxfp8_experts_forward(
            x, ids, weights, 0, w["w13"], w["s13"], w["w2"], w["s2"], CAPS, out_dtype=torch.float32
        )
        st = error_stats(got, ref)
        print(f"  M={tokens:2d} full  : rel_l2={st['rel_l2']:.5f} cos={st['cos']:.6f} max_abs={st['max_abs']:.5f}")
        assert st["cos"] > 0.9995 and st["rel_l2"] < 0.03, f"MXFP8 mismatch: {st}"

    # Live table check
    tokens = 16
    x = (torch.randn((tokens, HIDDEN), device=device) * 0.25).to(torch.bfloat16)
    ids, weights = make_routing(tokens, E, TOPK, device, seed=2234)
    table, live_mask = make_live_table(tokens, k_per_req=3, stride=8, device=device)
    ref_full = fi_mxfp8.experts_forward(
        x, ids, weights, 0, w["w13"], w["s13"], w["w2"], w["s2"], CAPS, out_dtype=torch.float32
    )
    try:
        set_roce_live_table(table, tokens)
        got_live = megakernel.mxfp8_experts_forward(
            x, ids, weights, 0, w["w13"], w["s13"], w["w2"], w["s2"], CAPS, out_dtype=torch.float32
        )
    finally:
        set_roce_live_table(None, 0)
    assert torch.isfinite(got_live).all()
    st_live = error_stats(got_live, ref_full, mask=live_mask)
    print(f"  M=16 live(K=3): rel_l2={st_live['rel_l2']:.5f} cos={st_live['cos']:.6f} max_abs={st_live['max_abs']:.5f}")
    assert st_live["cos"] > 0.9995 and st_live["rel_l2"] < 0.03, f"MXFP8 live_table mismatch: {st_live}"
    print("[PASS] MXFP8 MoE correctness")


def test_p12_correctness(device: torch.device) -> None:
    import dense_p12
    import megakernel

    print("\n--- [Correctness] P12 Dense Linear Megakernel (wo, qkvr 3-source, lm_head fp32+softcap) ---")
    # 1. Single-source BF16 (wo: 4608 x 1536)
    W_wo = (torch.randn((WO_N, WO_K), device=device) * 0.05).to(torch.bfloat16)
    W_wo[0, 13] = torch.tensor(1e-12, dtype=torch.bfloat16)  # force exception
    q_wo = dense_p12.pack(W_wo)
    megakernel.prepare_p12(q_wo)

    for tokens in (8, 16, 32, 64):
        x = (torch.randn((tokens, WO_K), device=device) * 0.5).to(torch.bfloat16)
        ref = dense_p12.linear_p12(x, q_wo)
        got = megakernel.linear_p12(x, q_wo)
        st = error_stats(got, ref)
        print(f"  wo   M={tokens:2d} bf16     : rel_l2={st['rel_l2']:.6f} max_abs={st['max_abs']:.5f}")
        assert st["rel_l2"] < 1e-2, f"P12 wo mismatch: {st}"

    # 2. 3-source by_source BF16 (qkvr: 3792 x 4608) + live_table
    W_qkvr = (torch.randn((QKVR_N, QKVR_K), device=device) * 0.05).to(torch.bfloat16)
    q_qkvr = dense_p12.pack(W_qkvr)
    q_qkvr.set_sources(QKVR_RANGES)
    megakernel.prepare_p12(q_qkvr, ranges=QKVR_RANGES)

    for tokens in (8, 32, 64):
        x_3 = (torch.randn((3 * tokens, QKVR_K), device=device) * 0.5).to(torch.bfloat16)
        ref = dense_p12.linear_p12(x_3, q_qkvr, by_source=True, rows=tokens)
        got = megakernel.linear_p12(x_3, q_qkvr, by_source=True, rows=tokens)
        st = error_stats(got, ref)
        print(f"  qkvr M={tokens:2d} 3-src    : rel_l2={st['rel_l2']:.6f} max_abs={st['max_abs']:.5f}")
        assert st["rel_l2"] < 1e-2, f"P12 qkvr mismatch: {st}"

    # Live-row skipping on 3-source qkvr
    tokens = 16
    x_3 = (torch.randn((3 * tokens, QKVR_K), device=device) * 0.5).to(torch.bfloat16)
    table, live_mask = make_live_table(tokens, k_per_req=3, stride=8, device=device)
    ref = dense_p12.linear_p12(x_3, q_qkvr, by_source=True, rows=tokens)
    try:
        set_roce_live_table(table, tokens)
        got_live = megakernel.linear_p12(x_3, q_qkvr, by_source=True, rows=tokens)
    finally:
        set_roce_live_table(None, 0)
    st_live = error_stats(got_live, ref, mask=live_mask)
    print(f"  qkvr M=16 live(K=3): rel_l2={st_live['rel_l2']:.6f} max_abs={st_live['max_abs']:.5f}")
    assert st_live["rel_l2"] < 1e-2, f"P12 qkvr live_table mismatch: {st_live}"

    # 3. FP32 + softcap (lm_head: 50256 x 4608)
    W_lm = (torch.randn((LM_HEAD_N, LM_HEAD_K), device=device) * 0.05).to(torch.bfloat16)
    q_lm = dense_p12.pack(W_lm)
    megakernel.prepare_p12(q_lm)

    for tokens in (8, 32):
        x = (torch.randn((tokens, LM_HEAD_K), device=device) * 0.5).to(torch.bfloat16)
        ref_raw = dense_p12.linear_p12(x, q_lm, out_dtype=torch.float32)
        ref = LM_SOFTCAP * torch.tanh(ref_raw / LM_SOFTCAP)
        got = megakernel.linear_p12(x, q_lm, out_dtype=torch.float32, softcap=LM_SOFTCAP)
        st = error_stats(got, ref)
        print(f"  lm_h M={tokens:2d} fp32+cap : rel_l2={st['rel_l2']:.6f} max_abs={st['max_abs']:.5f}")
        assert st["rel_l2"] < 1e-3 and st["max_abs"] < 5e-3, f"P12 lm_head mismatch: {st}"

    print("[PASS] P12 dense linear correctness")


def test_router_correctness(device: torch.device) -> None:
    import megakernel
    import spark_gate

    print("\n--- [Correctness] Fused Router Top-8 Megakernel (E=384, hidden=4608) ---")
    for with_bias in (True, False):
        gate = make_stock_gate(E, HIDDEN, device, with_bias=with_bias, seed=500 + int(with_bias))
        for tokens in (8, 16, 32, 64):
            x = (torch.randn((tokens, HIDDEN), device=device) * 0.5).to(torch.bfloat16)
            ref_w, ref_ids = gate.forward(x)
            got_w, got_ids = megakernel.router_forward(gate, x)
            id_match = float((got_ids == ref_ids).float().mean().item())
            st_w = error_stats(got_w, ref_w)
            print(
                f"  bias={str(with_bias):<5s} M={tokens:2d}: "
                f"ids_exact={id_match * 100:.2f}% w_max_abs={st_w['max_abs']:.6f} w_rel_l2={st_w['rel_l2']:.6f}"
            )
            assert id_match == 1.0, f"Router ids mismatch (bias={with_bias}, M={tokens}): {(got_ids != ref_ids).sum().item()} diffs"
            assert st_w["max_abs"] < 1e-4, f"Router weights mismatch: {st_w}"

    # With live_table + spark_gate anchor_src dead-row masking
    gate = make_stock_gate(E, HIDDEN, device, with_bias=True, seed=555)
    tokens = 16
    x = (torch.randn((tokens, HIDDEN), device=device) * 0.5).to(torch.bfloat16)
    table, live_mask = make_live_table(tokens, k_per_req=3, stride=8, device=device)
    rows = torch.arange(tokens, device=device)
    anchor = rows - (rows % 8)
    src = torch.where(live_mask, rows, anchor)

    ref_w, ref_ids = gate.forward(x)
    expected_ids = ref_ids.index_select(0, src)
    try:
        set_roce_live_table(table, tokens)
        spark_gate._s["src"] = src
        got_w, got_ids = megakernel.router_forward(gate, x)
    finally:
        set_roce_live_table(None, 0)
        spark_gate._s["src"] = None

    assert torch.equal(got_ids, expected_ids), "Router dead-row anchor masking mismatch"
    st_live = error_stats(got_w, ref_w, mask=live_mask)
    print(f"  live(K=3)+anchor : ids_exact=100.00% live_w_max_abs={st_live['max_abs']:.6f}")
    assert st_live["max_abs"] < 1e-4
    print("[PASS] Fused router top-8 correctness")


# ---------------------------------------------------------------------------
# 2. CUDA Graph Capture & Dynamic live_table Mutation Replay Suite
# ---------------------------------------------------------------------------
def test_cuda_graphs(device: torch.device, parts: set[str]) -> None:
    import dense_p12
    import megakernel
    import roce_live
    import spark_gate

    print("\n--- [CUDA Graph Safety] Capture + In-Place live_table Mutation Replay ---")
    tokens = 16  # BS=2, stride=8
    megakernel.preallocate_workspaces(device, num_local=E, hidden=HIDDEN, inter=INTER, num_experts=E, world=4)
    table, _ = make_live_table(tokens, k_per_req=8, stride=8, device=device)
    rows_idx = torch.arange(tokens, device=device)
    anchor_idx = rows_idx - (rows_idx % 8)

    def _mutate_live(k_per_req: int) -> torch.Tensor:
        live = (rows_idx % 8) < k_per_req
        roce_live.fill(table, live)
        return live

    if "nvfp4" in parts:
        w = make_nvfp4_layer_weights(E, HIDDEN, INTER, device, seed=601)
        x = (torch.randn((tokens, HIDDEN), device=device) * 0.25).to(torch.bfloat16)
        ids, weights = make_routing(tokens, E, TOPK, device, seed=602)
        set_roce_live_table(table, tokens)
        try:
            # Eager warmup
            _ = megakernel.nvfp4_experts_forward(
                x, ids, weights, 0, w["w13"], None, w["a13"], w["d13"],
                w["w2"], None, w["a2"], w["d2"], CAPS, pack=(w["p13"], w["p2"]),
            )
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                y_graph = megakernel.nvfp4_experts_forward(
                    x, ids, weights, 0, w["w13"], None, w["a13"], w["d13"],
                    w["w2"], None, w["a2"], w["d2"], CAPS, pack=(w["p13"], w["p2"]),
                )
            for k_val in (8, 3, 1):
                live = _mutate_live(k_val)
                x.normal_(0, 0.25)
                g.replay()
                y_eager = megakernel.nvfp4_experts_forward(
                    x, ids, weights, 0, w["w13"], None, w["a13"], w["d13"],
                    w["w2"], None, w["a2"], w["d2"], CAPS, pack=(w["p13"], w["p2"]),
                )
                torch.cuda.synchronize()
                assert ((y_graph[live] - y_eager[live]).float().norm() / y_eager[live].float().norm().clamp_min(1e-12)).item() < 1e-5, f"NVFP4 graph replay mismatch at K={k_val}"
            print("  [PASS] mega_nvfp4_moe CUDA graph capture & dynamic live_table (K=8,3,1)")
        finally:
            set_roce_live_table(None, 0)

    if "mxfp8" in parts:
        w = make_mxfp8_layer_weights(E, HIDDEN, INTER, device, seed=611)
        x = (torch.randn((tokens, HIDDEN), device=device) * 0.25).to(torch.bfloat16)
        ids, weights = make_routing(tokens, E, TOPK, device, seed=612)
        set_roce_live_table(table, tokens)
        try:
            _ = megakernel.mxfp8_experts_forward(x, ids, weights, 0, w["w13"], w["s13"], w["w2"], w["s2"], CAPS)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                y_graph = megakernel.mxfp8_experts_forward(x, ids, weights, 0, w["w13"], w["s13"], w["w2"], w["s2"], CAPS)
            for k_val in (8, 3, 1):
                live = _mutate_live(k_val)
                x.normal_(0, 0.25)
                g.replay()
                y_eager = megakernel.mxfp8_experts_forward(x, ids, weights, 0, w["w13"], w["s13"], w["w2"], w["s2"], CAPS)
                torch.cuda.synchronize()
                assert ((y_graph[live] - y_eager[live]).float().norm() / y_eager[live].float().norm().clamp_min(1e-12)).item() < 1e-5, f"MXFP8 graph replay mismatch at K={k_val}"
            print("  [PASS] mega_mxfp8_moe CUDA graph capture & dynamic live_table (K=8,3,1)")
        finally:
            set_roce_live_table(None, 0)

    if "p12" in parts:
        W_qkvr = (torch.randn((QKVR_N, QKVR_K), device=device) * 0.05).to(torch.bfloat16)
        q_qkvr = dense_p12.pack(W_qkvr)
        q_qkvr.set_sources(QKVR_RANGES)
        megakernel.prepare_p12(q_qkvr, ranges=QKVR_RANGES)
        x_3 = (torch.randn((3 * tokens, QKVR_K), device=device) * 0.5).to(torch.bfloat16)
        set_roce_live_table(table, tokens)
        try:
            _ = megakernel.linear_p12(x_3, q_qkvr, by_source=True, rows=tokens)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                y_graph = megakernel.linear_p12(x_3, q_qkvr, by_source=True, rows=tokens)
            for k_val in (8, 3, 1):
                live = _mutate_live(k_val)
                x_3.normal_(0, 0.5)
                g.replay()
                y_eager = megakernel.linear_p12(x_3, q_qkvr, by_source=True, rows=tokens)
                torch.cuda.synchronize()
                assert torch.equal(y_graph[live], y_eager[live]), f"P12 qkvr graph replay mismatch at K={k_val}"
            print("  [PASS] mega_p12_linear (3-src) CUDA graph capture & dynamic live_table (K=8,3,1)")
        finally:
            set_roce_live_table(None, 0)

    if "router" in parts:
        gate = make_stock_gate(E, HIDDEN, device, with_bias=True, seed=631)
        x = (torch.randn((tokens, HIDDEN), device=device) * 0.5).to(torch.bfloat16)
        src_buf = rows_idx.clone()
        set_roce_live_table(table, tokens)
        spark_gate._s["src"] = src_buf
        try:
            _ = megakernel.router_forward(gate, x)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                w_graph, ids_graph = megakernel.router_forward(gate, x)
            for k_val in (8, 3, 1):
                live = _mutate_live(k_val)
                src_buf.copy_(torch.where(live, rows_idx, anchor_idx))
                x.normal_(0, 0.5)
                g.replay()
                w_eager, ids_eager = megakernel.router_forward(gate, x)
                torch.cuda.synchronize()
                assert torch.equal(ids_graph, ids_eager), f"Router graph ids mismatch at K={k_val}"
                assert torch.equal(w_graph[live], w_eager[live]), f"Router graph weights mismatch at K={k_val}"
            print("  [PASS] mega_router_topk CUDA graph capture & dynamic live_table+anchor (K=8,3,1)")
        finally:
            set_roce_live_table(None, 0)
            spark_gate._s["src"] = None


# ---------------------------------------------------------------------------
# 3. Latency & Effective Bandwidth Microbenchmark Suite
# ---------------------------------------------------------------------------
def bench_median_ms(fn, *, warmup: int = 15, iters: int = 100, flush_l2: torch.Tensor | None = None) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times: list[float] = []
    for _ in range(iters):
        if flush_l2 is not None:
            flush_l2.zero_()
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        fn()
        e1.record()
        torch.cuda.synchronize()
        times.append(e0.elapsed_time(e1))
    return statistics.median(times)


def run_benchmarks(device: torch.device, parts: set[str], iters: int, flush_cache: bool) -> None:
    import dense_p12
    import fi_moe
    import fi_mxfp8
    import megakernel
    import spark_gate

    print(f"\n=== [Benchmark] GB10 Decode Latency (median of {iters} runs, flush_l2={flush_cache}) ===")
    flush_buf = torch.empty(32 * 1024 * 1024, dtype=torch.int8, device=device) if flush_cache else None

    # Scenarios: (label, tokens, k_per_req) — BS=1 (K=1,3,5,8), BS=2, BS=4, BS=8
    scenarios = [
        ("BS=1 K=1", 8, 1),
        ("BS=1 K=3", 8, 3),
        ("BS=1 K=5", 8, 5),
        ("BS=1 K=8", 8, 8),
        ("BS=2 K=8", 16, 8),
        ("BS=4 K=8", 32, 8),
        ("BS=8 K=8", 64, 8),
    ]
    step_savings_ms: dict[str, float] = {label: 0.0 for label, _, _ in scenarios}

    # --- NVFP4 MoE (40 layers) ---
    if "nvfp4" in parts:
        w = make_nvfp4_layer_weights(E, HIDDEN, INTER, device, seed=701)
        print("\n[1] NVFP4 MoE (40 layers; E=384, inter=576, hidden=4608, CSF scales)")
        print(f"  {'Scenario':<10} {'LiveE':>5} {'Stock(ms)':>10} {'Mega(ms)':>10} {'Speedup':>8} {'Save/L':>8} {'Save40L':>9} {'Eff GB/s':>9}")
        for label, tokens, k_val in scenarios:
            x = (torch.randn((tokens, HIDDEN), device=device) * 0.25).to(torch.bfloat16)
            ids, weights = make_routing(tokens, E, TOPK, device, seed=700 + tokens * 10 + k_val)
            table, live_mask = make_live_table(tokens, k_per_req=k_val, stride=8, device=device)
            # Mimic spark_gate dead-row anchor masking for stock baseline too!
            rows = torch.arange(tokens, device=device)
            src = torch.where(live_mask, rows, rows - (rows % 8))
            masked_ids = ids.index_select(0, src)
            unique_e = int(torch.unique(masked_ids[live_mask]).numel())
            # Active weight + CSF scale bytes per active expert (~56% of plain scales).
            bytes_per_e = (2 * INTER * (HIDDEN // 2) + HIDDEN * (INTER // 2)) + int(
                0.56 * (2 * INTER * (HIDDEN // 16) + HIDDEN * (INTER // 16))
            )
            active_bytes = unique_e * bytes_per_e

            half_shift = fi_moe.half_shift(INTER)
            half_prod = (torch.full((E,), 2.0 ** -half_shift, dtype=torch.float32, device=device), half_shift)
            noop_exchange = lambda parts: parts  # noqa: E731 (isolates GPU compute, excludes RoCE wire)
            t_stock = bench_median_ms(
                lambda: fi_moe.experts_forward(
                    x, masked_ids, weights, 0, w["w13"], w["s13"], w["a13"], w["d13"],
                    w["w2"], w["s2"], w["a2"], w["d2"], CAPS, pack=(w["p13"], w["p2"]),
                    shard=(0, 4), exchange=noop_exchange, half=half_prod,
                ),
                iters=iters, flush_l2=flush_buf,
            )
            set_roce_live_table(table if k_val < 8 else None, tokens)
            try:
                t_mega = bench_median_ms(
                    lambda: megakernel.nvfp4_experts_forward(
                        x, masked_ids, weights, 0, w["w13"], None, w["a13"], w["d13"],
                        w["w2"], None, w["a2"], w["d2"], CAPS, pack=(w["p13"], w["p2"]),
                        shard=(0, 4), exchange=noop_exchange, half=half_prod,
                    ),
                    iters=iters, flush_l2=flush_buf,
                )
            finally:
                set_roce_live_table(None, 0)
            save_l = t_stock - t_mega
            save_40 = 40.0 * save_l
            step_savings_ms[label] += save_40
            gbps = (active_bytes / 1e9) / (t_mega / 1e3)
            print(
                f"  {label:<10} {unique_e:>5d} {t_stock:>10.3f} {t_mega:>10.3f} "
                f"{t_stock / t_mega:>7.2f}x {save_l:>+8.3f} {save_40:>+8.2f}ms {gbps:>8.1f}"
            )
        del w
        torch.cuda.empty_cache()

    # --- MXFP8 MoE (8 layers) ---
    if "mxfp8" in parts:
        w = make_mxfp8_layer_weights(E, HIDDEN, INTER, device, seed=711)
        print("\n[2] MXFP8 MoE (8 layers; E=384, inter=576, hidden=4608)")
        print(f"  {'Scenario':<10} {'LiveE':>5} {'Stock(ms)':>10} {'Mega(ms)':>10} {'Speedup':>8} {'Save/L':>8} {'Save8L':>9} {'Eff GB/s':>9}")
        for label, tokens, k_val in scenarios:
            x = (torch.randn((tokens, HIDDEN), device=device) * 0.25).to(torch.bfloat16)
            ids, weights = make_routing(tokens, E, TOPK, device, seed=710 + tokens * 10 + k_val)
            table, live_mask = make_live_table(tokens, k_per_req=k_val, stride=8, device=device)
            rows = torch.arange(tokens, device=device)
            src = torch.where(live_mask, rows, rows - (rows % 8))
            masked_ids = ids.index_select(0, src)
            unique_e = int(torch.unique(masked_ids[live_mask]).numel())
            bytes_per_e = (2 * INTER * HIDDEN + HIDDEN * INTER) + (2 * INTER * (HIDDEN // 32) + HIDDEN * (INTER // 32))
            active_bytes = unique_e * bytes_per_e

            t_stock = bench_median_ms(
                lambda: fi_mxfp8.experts_forward(x, masked_ids, weights, 0, w["w13"], w["s13"], w["w2"], w["s2"], CAPS),
                iters=iters, flush_l2=flush_buf,
            )
            set_roce_live_table(table if k_val < 8 else None, tokens)
            try:
                t_mega = bench_median_ms(
                    lambda: megakernel.mxfp8_experts_forward(x, masked_ids, weights, 0, w["w13"], w["s13"], w["w2"], w["s2"], CAPS),
                    iters=iters, flush_l2=flush_buf,
                )
            finally:
                set_roce_live_table(None, 0)
            save_l = t_stock - t_mega
            save_8 = 8.0 * save_l
            step_savings_ms[label] += save_8
            gbps = (active_bytes / 1e9) / (t_mega / 1e3)
            print(
                f"  {label:<10} {unique_e:>5d} {t_stock:>10.3f} {t_mega:>10.3f} "
                f"{t_stock / t_mega:>7.2f}x {save_l:>+8.3f} {save_8:>+8.2f}ms {gbps:>8.1f}"
            )
        del w
        torch.cuda.empty_cache()

    # --- P12 Dense (48 layers qkvr + 48 layers wo + 1 lm_head) ---
    if "p12" in parts:
        W_qkvr = (torch.randn((QKVR_N, QKVR_K), device=device) * 0.05).to(torch.bfloat16)
        q_qkvr = dense_p12.pack(W_qkvr)
        q_qkvr.set_sources(QKVR_RANGES)
        megakernel.prepare_p12(q_qkvr, ranges=QKVR_RANGES)

        W_wo = (torch.randn((WO_N, WO_K), device=device) * 0.05).to(torch.bfloat16)
        q_wo = dense_p12.pack(W_wo)
        megakernel.prepare_p12(q_wo)

        W_lm = (torch.randn((LM_HEAD_N, LM_HEAD_K), device=device) * 0.05).to(torch.bfloat16)
        q_lm = dense_p12.pack(W_lm)
        megakernel.prepare_p12(q_lm)

        for name, q, mult, by_src, fp32_cap in (
            ("qkvr (3-src, 48L)", q_qkvr, 48, True, False),
            ("wo   (1-src, 48L)", q_wo, 48, False, False),
            ("lm_head (fp32+cap, 1L)", q_lm, 1, False, True),
        ):
            print(f"\n[3] P12 Dense: {name} [{q.a.shape[0]}x{q.a.shape[1]}]")
            print(f"  {'Scenario':<10} {'Stock(ms)':>10} {'Mega(ms)':>10} {'Speedup':>8} {'Save/L':>8} {'SaveStep':>9} {'Eff GB/s':>9}")
            weight_bytes = q.a.numel() + q.e.numel() + q.base.numel() * 4
            for label, tokens, k_val in scenarios:
                x = (torch.randn(((3 if by_src else 1) * tokens, q.a.shape[1]), device=device) * 0.5).to(torch.bfloat16)
                table, _ = make_live_table(tokens, k_per_req=k_val, stride=8, device=device)
                if fp32_cap:
                    def stock_fn():
                        y = dense_p12.linear_p12(x, q, out_dtype=torch.float32)
                        return LM_SOFTCAP * torch.tanh(y / LM_SOFTCAP)
                    mega_fn = lambda: megakernel.linear_p12(x, q, out_dtype=torch.float32, softcap=LM_SOFTCAP)
                elif by_src:
                    stock_fn = lambda: dense_p12.linear_p12(x, q, by_source=True, rows=tokens)
                    mega_fn = lambda: megakernel.linear_p12(x, q, by_source=True, rows=tokens)
                else:
                    stock_fn = lambda: dense_p12.linear_p12(x, q)
                    mega_fn = lambda: megakernel.linear_p12(x, q)

                t_stock = bench_median_ms(stock_fn, iters=iters, flush_l2=flush_buf)
                set_roce_live_table(table if k_val < 8 else None, tokens)
                try:
                    t_mega = bench_median_ms(mega_fn, iters=iters, flush_l2=flush_buf)
                finally:
                    set_roce_live_table(None, 0)
                save_l = t_stock - t_mega
                save_step = mult * save_l
                step_savings_ms[label] += save_step
                gbps = (weight_bytes / 1e9) / (t_mega / 1e3)
                print(
                    f"  {label:<10} {t_stock:>10.3f} {t_mega:>10.3f} "
                    f"{t_stock / t_mega:>7.2f}x {save_l:>+8.3f} {save_step:>+8.2f}ms {gbps:>8.1f}"
                )
        del W_qkvr, W_wo, W_lm, q_qkvr, q_wo, q_lm
        torch.cuda.empty_cache()

    # --- Router (48 layers) ---
    if "router" in parts:
        gate = make_stock_gate(E, HIDDEN, device, with_bias=True, seed=721)
        weight_bytes = E * HIDDEN * 2 + E * 4
        print("\n[4] Router Top-8 (48 layers; E=384, hidden=4608)")
        print(f"  {'Scenario':<10} {'Stock(ms)':>10} {'Mega(ms)':>10} {'Speedup':>8} {'Save/L':>8} {'Save48L':>9} {'Eff GB/s':>9}")
        for label, tokens, k_val in scenarios:
            x = (torch.randn((tokens, HIDDEN), device=device) * 0.5).to(torch.bfloat16)
            table, live_mask = make_live_table(tokens, k_per_req=k_val, stride=8, device=device)
            rows = torch.arange(tokens, device=device)
            src = torch.where(live_mask, rows, rows - (rows % 8))

            def stock_fn():
                w_out, ids_out = gate.forward(x)
                if k_val < 8:
                    ids_out = ids_out.index_select(0, src)
                return w_out, ids_out

            t_stock = bench_median_ms(stock_fn, iters=iters, flush_l2=flush_buf)
            set_roce_live_table(table if k_val < 8 else None, tokens)
            spark_gate._s["src"] = src if k_val < 8 else None
            try:
                t_mega = bench_median_ms(lambda: megakernel.router_forward(gate, x), iters=iters, flush_l2=flush_buf)
            finally:
                set_roce_live_table(None, 0)
                spark_gate._s["src"] = None
            save_l = t_stock - t_mega
            save_48 = 48.0 * save_l
            step_savings_ms[label] += save_48
            gbps = (weight_bytes / 1e9) / (t_mega / 1e3)
            print(
                f"  {label:<10} {t_stock:>10.3f} {t_mega:>10.3f} "
                f"{t_stock / t_mega:>7.2f}x {save_l:>+8.3f} {save_48:>+8.2f}ms {gbps:>8.1f}"
            )

    print("\n=== Projected 48-Layer Decode Step Latency Savings ===")
    for label, _, _ in scenarios:
        print(f"  {label:<10}: {step_savings_ms[label]:>+8.2f} ms / decode step")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="GB10 GPU correctness, CUDA-graph, and benchmark suite for SM121 Megakernel Suite."
    )
    parser.add_argument(
        "--suite",
        choices=("all", "correctness", "graph", "bench"),
        default="all",
        help="Which test suite to run (default: all)",
    )
    parser.add_argument(
        "--only",
        default="nvfp4,mxfp8,p12,router",
        help="Comma-separated subset of kernels to test (default: nvfp4,mxfp8,p12,router)",
    )
    parser.add_argument(
        "--iters",
        type=int,
        default=100,
        help="Number of timed iterations per benchmark point (default: 100)",
    )
    parser.add_argument(
        "--flush-l2",
        action="store_true",
        help="Flush 32 MB buffer before each benchmark iteration for cold-DRAM measurements",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Bypass the idle-GPU / MemAvailable >= 16 GiB safety guard (USE WITH EXTREME CARE)",
    )
    args = parser.parse_args(argv)

    enforce_idle_gpu_guard(force=args.force)

    if not torch.cuda.is_available():
        print("ERROR: CUDA is not available. Run this script on an idle GB10 GPU.", file=sys.stderr)
        return 1

    import megakernel

    if megakernel.get_lib() is None:
        print(
            f"ERROR: megakernel shared library could not be loaded ({megakernel.resolve_so_path()}). "
            "Build it first with kernels/megakernel/build_megakernel.py.",
            file=sys.stderr,
        )
        return 1

    parts = {p.strip().lower() for p in args.only.split(",") if p.strip()}
    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(device)
    print(f"Device: {props.name} (SM {props.major}.{props.minor}, {props.multi_processor_count} SMs)")
    print(f"Suite: {args.suite} | Parts: {sorted(parts)} | Library: {megakernel.resolve_so_path()}")

    if args.suite in ("all", "correctness"):
        if "nvfp4" in parts:
            test_nvfp4_correctness(device)
        if "mxfp8" in parts:
            test_mxfp8_correctness(device)
        if "p12" in parts:
            test_p12_correctness(device)
        if "router" in parts:
            test_router_correctness(device)

    if args.suite in ("all", "graph"):
        test_cuda_graphs(device, parts)

    if args.suite in ("all", "bench"):
        run_benchmarks(device, parts, iters=args.iters, flush_cache=args.flush_l2)

    print("\n=== ALL REQUESTED MEGAKERNEL GPU TESTS PASSED ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
