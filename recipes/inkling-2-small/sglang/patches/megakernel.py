"""SM121 (GB10) Megakernel Suite integration for Inkling-2-Small (SPARK_MEGAKERNEL, off by default).

Env vars:
  SPARK_MEGAKERNEL:
    - unset / "" / "0"   : completely disabled (default OFF)
    - "1" or "all"       : enable verified core set {"nvfp4", "mxfp8", "router", "roce_ar", "glue", "markov", "draft_kv"}
    - comma-separated    : subset of {"nvfp4", "mxfp8", "p12", "router", "roce_ar", "glue", "markov", "markov_i8", "draft_kv"}
                           (e.g. "all,markov_i8" enables core set + INT8 Markov fold weights)
  SPARK_MEGAKERNEL_SO:
    - path to compiled `spark_megakernel_sm121.so`
      (defaults to sibling `spark_megakernel_sm121.so` next to this module, else `/patches/spark_megakernel_sm121.so`).

All megakernel entry points are 100% CUDA-graph capturable:
  - Zero host syncs
  - Fixed grids
  - Reusable preallocated per-device workspaces (`_WORKSPACES`), sized for MAX_DECODE_TOKENS=64 on first use
  - Cached device metadata (`source_ranges`, `count` int32, Markov slices/INT8 fold, stacked Draft KV weights)
    populated outside graph capture
  - Seamless fallback to stock FlashInfer / Triton implementations for prefill (`tokens > 64`) or unsupported shapes.

MIT License, Copyright (c) 2026 Aiden Le.
"""
from __future__ import annotations

import ctypes
import logging
import os
import sys
from ctypes import POINTER, c_float, c_int, c_int32, c_int64, c_size_t, c_uint32, c_void_p

import torch
import torch.nn.functional as F

_log = logging.getLogger("spark_megakernel")

ALL_PARTS = frozenset({
    "nvfp4",
    "mxfp8",
    "p12",
    "router",
    "roce_ar",
    "glue",
    "markov",
    "markov_i8",
    "draft_kv",
})
CORE_PARTS = frozenset({
    "nvfp4",
    "mxfp8",
    "router",
    "roce_ar",
    "glue",
    "markov",
    "draft_kv",
})
MAX_DECODE_TOKENS = 64
MAX_TOP_K = 8
MAX_GLUE_SOURCES = 9
MAX_GLUE_NQ = 3
MAX_DRAFT_KV_LAYERS = 8
STATIC_SCONV_W = 4
STATIC_SCONV_SCALE = float((STATIC_SCONV_W + 1) ** -0.5)


def parse_parts(raw: str | None) -> frozenset[str]:
    """Parse SPARK_MEGAKERNEL env value into a frozenset of enabled component names."""
    if not raw:
        return frozenset()
    text = raw.strip().lower()
    if not text or text in ("0", "false", "off", "no", "none"):
        return frozenset()
    if text in ("1", "all", "true", "on", "yes"):
        return CORE_PARTS
    chosen: set[str] = set()
    unknown: list[str] = []
    for item in text.split(","):
        tok = item.strip()
        if not tok:
            continue
        if tok in ("1", "all"):
            chosen.update(CORE_PARTS)
        elif tok in ALL_PARTS:
            chosen.add(tok)
        else:
            unknown.append(tok)
    if unknown:
        _log.warning("[megakernel] ignoring unknown SPARK_MEGAKERNEL parts: %s", ", ".join(unknown))
    return frozenset(chosen)


PARTS: frozenset[str] = parse_parts(os.environ.get("SPARK_MEGAKERNEL"))
ON: bool = bool(PARTS)


def enabled(part: str | None = None) -> bool:
    """True when megakernels (or a specific part) are enabled by SPARK_MEGAKERNEL."""
    return ON if part is None else (part in PARTS)


# ---------------------------------------------------------------------------
# Exact C ABI Structures & Signatures matching kernels/megakernel/megakernel_api.h
# ---------------------------------------------------------------------------
class MegaRoceArParams(ctypes.Structure):
    _fields_ = [
        ("recv_base", c_int64),
        ("flag_base", c_int64),
        ("send_base", c_int64),
        ("ctrl_base", c_int64),
        ("slot_bytes", c_int64),
        ("epoch_ptr", c_int64),
        ("poison_ptr", c_int64),
        ("live_table", c_void_p),
        ("spin_limit", c_uint32),
        ("world_size", c_int32),
        ("rank", c_int32),
        ("rail_count", c_int32),
        ("slots", c_int32),
        ("flag_stride", c_int32),
    ]


class MegaSrcPtrs9(ctypes.Structure):
    _fields_ = [("ptrs", c_void_p * 9)]


class MegaNormPtrs3(ctypes.Structure):
    _fields_ = [("ptrs", c_void_p * 3)]


class MegaKvPtrs8(ctypes.Structure):
    _fields_ = [("ptrs", c_void_p * 8)]


# Exact C ABI signatures matching all 15 extern "C" symbols in kernels/megakernel/megakernel_api.h.
SIGNATURES: dict[str, tuple[list[type], type]] = {
    "mega_nvfp4_moe_workspace_bytes": (
        [c_int, c_int, c_int, c_int, c_int],
        c_size_t,
    ),
    "mega_mxfp8_moe_workspace_bytes": (
        [c_int, c_int, c_int, c_int, c_int],
        c_size_t,
    ),
    "mega_router_workspace_bytes": (
        [c_int, c_int],
        c_size_t,
    ),
    "mega_layer_glue_workspace_bytes": (
        [c_int, c_int, c_int],
        c_size_t,
    ),
    "mega_nvfp4_moe_phase1": (
        [
            c_void_p,  # x_bf16
            c_void_p,  # ids
            c_void_p,  # weights
            c_void_p,  # live_table
            c_void_p,  # w13_weight
            c_void_p,  # w13_plain_sf
            c_void_p,  # w13_bases
            c_void_p,  # w13_codes
            c_void_p,  # w13_raw
            c_void_p,  # w13_amax
            c_void_p,  # w13_denom
            c_void_p,  # parts
            c_void_p,  # workspace
            c_int,     # tokens
            c_int,     # top_k
            c_int,     # start
            c_int,     # num_local
            c_int,     # hidden
            c_int,     # inter
            c_int,     # w13_k4_total
            c_int,     # w13_groups
            c_int,     # w13_n_pad
            c_float,   # gate_cap
            c_float,   # up_cap
            c_int,     # rank
            c_int,     # world
            c_void_p,  # stream
        ],
        c_int,
    ),
    "mega_nvfp4_moe_phase2": (
        [
            c_void_p,                   # parts
            c_void_p,                   # w2_weight
            c_void_p,                   # w2_plain_sf
            c_void_p,                   # w2_bases
            c_void_p,                   # w2_codes
            c_void_p,                   # w2_raw
            c_void_p,                   # w2_amax
            c_void_p,                   # w2_denom
            c_void_p,                   # y_fp32
            c_void_p,                   # workspace
            c_int,                      # tokens
            c_int,                      # top_k
            c_int,                      # num_local
            c_int,                      # hidden
            c_int,                      # inter
            c_int,                      # w2_k4_total
            c_int,                      # w2_groups
            c_int,                      # w2_n_pad
            c_int,                      # world
            POINTER(MegaRoceArParams),  # roce_ar
            c_void_p,                   # stream
        ],
        c_int,
    ),
    "mega_mxfp8_moe_fused": (
        [
            c_void_p,                   # x_bf16
            c_void_p,                   # ids
            c_void_p,                   # weights
            c_void_p,                   # live_table
            c_void_p,                   # w13_weight
            c_void_p,                   # s13_kmajor
            c_void_p,                   # w2_weight
            c_void_p,                   # s2_kmajor
            c_void_p,                   # y_fp32
            c_void_p,                   # workspace
            c_int,                      # tokens
            c_int,                      # top_k
            c_int,                      # start
            c_int,                      # num_local
            c_int,                      # hidden
            c_int,                      # inter
            c_float,                    # gate_cap
            c_float,                    # up_cap
            POINTER(MegaRoceArParams),  # roce_ar
            c_void_p,                   # stream
        ],
        c_int,
    ),
    "mega_p12_linear": (
        [
            c_void_p,  # x_bf16
            c_void_p,  # a
            c_void_p,  # e
            c_void_p,  # base
            c_void_p,  # ecol
            c_void_p,  # eval
            c_void_p,  # count
            c_void_p,  # live_table
            c_void_p,  # row_src_map
            c_void_p,  # source_ranges
            c_int,     # num_ranges
            c_void_p,  # out
            c_int,     # rows
            c_int,     # N
            c_int,     # K
            c_int,     # stride_x
            c_int,     # stride_xs
            c_int,     # max_slots
            c_int,     # out_fp32
            c_float,   # softcap
            c_void_p,  # stream
        ],
        c_int,
    ),
    "mega_router_topk": (
        [
            c_void_p,  # x_bf16
            c_void_p,  # w_bf16
            c_void_p,  # bias
            c_void_p,  # live_table
            c_void_p,  # anchor_src
            c_void_p,  # out_ids
            c_void_p,  # out_weights
            c_void_p,  # workspace
            c_int,     # tokens
            c_int,     # num_experts
            c_int,     # hidden
            c_float,   # route_scale
            c_void_p,  # stream
        ],
        c_int,
    ),
    "mega_post_attn_glue": (
        [
            c_void_p,      # attn_in_bf16
            c_void_p,      # sconv_w_bf16
            c_void_p,      # conv_cache_bf16
            c_void_p,      # verify_window_bf16
            c_void_p,      # safe_idx
            c_void_p,      # cache_mask
            c_void_p,      # cu_seqlens
            c_void_p,      # seq_idx
            c_void_p,      # track_mask
            c_void_p,      # track_indices
            MegaSrcPtrs9,  # src_ptrs
            c_int,         # num_sources
            c_int,         # is_boundary
            c_void_p,      # attn_res_q_fp32
            c_void_p,      # mlp_norm_w_bf16
            c_void_p,      # attn_conv_out_bf16
            c_void_p,      # mlp_norm_out_bf16
            c_void_p,      # workspace
            c_int,         # tokens
            c_int,         # batch_size
            c_int,         # D
            c_int64,       # swb
            c_int64,       # swt
            c_int64,       # sww
            c_int,         # is_decode
            c_int,         # write_window
            c_float,       # sconv_scale
            c_float,       # rms_eps
            c_void_p,      # stream
        ],
        c_int,
    ),
    "mega_post_moe_glue": (
        [
            c_void_p,       # mlp_in
            c_int,          # mlp_is_fp32
            c_void_p,       # attn_conv_bf16
            c_void_p,       # old_partial_bf16
            c_void_p,       # sconv_w_bf16
            c_void_p,       # conv_cache_bf16
            c_void_p,       # verify_window_bf16
            c_void_p,       # safe_idx
            c_void_p,       # cache_mask
            c_void_p,       # cu_seqlens
            c_void_p,       # seq_idx
            c_void_p,       # track_mask
            c_void_p,       # track_indices
            MegaSrcPtrs9,   # block_ptrs
            c_int,          # num_blocks
            c_int,          # is_boundary
            c_void_p,       # next_res_q_fp32
            MegaNormPtrs3,  # next_norm_w_bf16
            c_int,          # n_q
            c_void_p,       # new_partial_out_bf16
            c_void_p,       # next_norm_out_bf16
            c_void_p,       # workspace
            c_int,          # tokens
            c_int,          # batch_size
            c_int,          # D
            c_int64,        # swb
            c_int64,        # swt
            c_int64,        # sww
            c_int,          # is_decode
            c_int,          # write_window
            c_float,        # sconv_scale
            c_float,        # rms_eps
            c_void_p,       # stream
        ],
        c_int,
    ),
    "mega_markov_rnn_step": (
        [
            c_void_p,  # state_bf16
            c_void_p,  # prev_tokens
            c_void_p,  # markov_w1_bf16
            c_void_p,  # static_proj_bf16
            c_void_p,  # w_dyn_bf16
            c_void_p,  # new_state_bf16
            c_void_p,  # latent_bf16
            c_int,     # B
            c_int,     # R
            c_int,     # stride_sp
            c_void_p,  # stream
        ],
        c_int,
    ),
    "mega_markov_fold_logits": (
        [
            c_void_p,  # latent_bf16
            c_void_p,  # fold_w
            c_void_p,  # fold_w_scale
            c_void_p,  # fold_bias_bf16
            c_void_p,  # base_logits_bf16
            c_void_p,  # out_local_bf16
            c_int,     # B
            c_int,     # V_shard
            c_int,     # R
            c_int,     # stride_base
            c_int,     # is_int8
            c_float,   # softcap
            c_int,     # vocab_start
            c_int,     # vocab_limit
            c_void_p,  # stream
        ],
        c_int,
    ),
    "mega_draft_kv_mix_norm": (
        [
            c_void_p,  # targets_bf16
            c_void_p,  # alphas_fp32
            c_void_p,  # norm_w_bf16
            c_void_p,  # out_ctx_bf16
            c_int,     # L
            c_int,     # N
            c_int,     # K_ctx
            c_int,     # D
            c_float,   # rms_eps
            c_void_p,  # stream
        ],
        c_int,
    ),
    "mega_draft_kv_rope_nvfp4_store": (
        [
            c_void_p,     # kv_all_bf16
            c_void_p,     # k_norm_w_bf16
            c_void_p,     # cos_sin_cache
            c_void_p,     # positions
            c_void_p,     # cache_loc
            c_void_p,     # full_to_swa_map
            c_void_p,     # commit_lens
            MegaKvPtrs8,  # k_bufs
            MegaKvPtrs8,  # v_bufs
            c_int,        # L
            c_int,        # N
            c_int,        # H_kv
            c_int,        # D
            c_int,        # stride_verify
            c_uint32,     # is_swa_mask
            c_float,      # rms_eps
            c_void_p,     # stream
        ],
        c_int,
    ),
}


def bind_library(lib: ctypes.CDLL) -> ctypes.CDLL:
    """Attach exact ctypes argtypes and restype to all C ABI functions on `lib`."""
    for name, (argtypes, restype) in SIGNATURES.items():
        fn = getattr(lib, name)
        fn.argtypes = argtypes
        fn.restype = restype
    return lib


_LIB_STATE: dict[str, object] = {
    "loaded": False,
    "lib": None,
    "path": None,
    "error": None,
    "warned": False,
}

# Reusable CUDA-graph-safe per-device workspaces.
_WORKSPACES: dict[tuple, torch.Tensor] = {}
_SEEN_TELEM: set[tuple] = set()


def _telem_once(tag: str, status: str, detail: str = "") -> None:
    key = (tag, status, detail)
    if key in _SEEN_TELEM:
        return
    _SEEN_TELEM.add(key)
    _log.warning("[megakernel-telem] %s: %s%s", tag, status, f" ({detail})" if detail else "")

# Cached P12 metadata keyed by (id(q), q.a.data_ptr()) -> {"count": Tensor, "ranges": Tensor | None}.
# (dense_p12.P12 uses __slots__ without __dict__, so we keep a side table AND set _mega_* attrs if supported.)
_P12_CACHE: dict[tuple[int, int], dict[str, torch.Tensor | None]] = {}

# Lazily resolved sibling patch modules (False = unavailable).
_MODS: dict[str, object] = {}


def resolve_so_path() -> str:
    """Resolve the path to `spark_megakernel_sm121.so`."""
    env_path = os.environ.get("SPARK_MEGAKERNEL_SO", "").strip()
    if env_path:
        return env_path
    sibling = os.path.join(os.path.dirname(os.path.abspath(__file__)), "spark_megakernel_sm121.so")
    if os.path.isfile(sibling):
        return sibling
    return "/patches/spark_megakernel_sm121.so"


def get_lib(*, path: str | None = None) -> ctypes.CDLL | None:
    """Lazily load and bind `spark_megakernel_sm121.so`, returning None on failure (logged once)."""
    if path is None and _LIB_STATE["loaded"]:
        return _LIB_STATE["lib"]  # type: ignore[return-value]

    so_path = path or resolve_so_path()
    if not os.path.isfile(so_path):
        err = f"shared library not found at {so_path}"
        if path is None:
            _LIB_STATE.update({"loaded": True, "lib": None, "path": so_path, "error": err})
        if not _LIB_STATE["warned"]:
            _LIB_STATE["warned"] = True
            _log.warning("[megakernel] unavailable (%s); falling back to stock kernels", err)
        return None

    try:
        lib = bind_library(ctypes.CDLL(so_path))
    except (OSError, AttributeError) as exc:
        err = f"failed to load {so_path}: {exc}"
        if path is None:
            _LIB_STATE.update({"loaded": True, "lib": None, "path": so_path, "error": err})
        if not _LIB_STATE["warned"]:
            _LIB_STATE["warned"] = True
            _log.warning("[megakernel] unavailable (%s); falling back to stock kernels", err)
        return None

    if path is None:
        _LIB_STATE.update({"loaded": True, "lib": lib, "path": so_path, "error": None})
    return lib


def _get_optional_module(name: str):
    mod = _MODS.get(name)
    if mod is None:
        try:
            mod = __import__(name)
        except Exception:  # noqa: BLE001
            mod = False
        _MODS[name] = mod
    return None if mod is False else mod


def _current_live_table(x: torch.Tensor) -> torch.Tensor | None:
    """Pull active roce_live table for per-row tensor `x`, or None."""
    rl = _get_optional_module("roce_live")
    if rl is None:
        return None
    table = rl.current(x)
    if table is None or table.dtype != torch.int32 or not table.is_contiguous() or table.device != x.device:
        return None
    return table


def _current_anchor_src(tokens: int, device: torch.device) -> torch.Tensor | None:
    """Pull active spark_gate._s['src'] as a contiguous int32 tensor (zero-alloc via workspace buffer)."""
    sg = _get_optional_module("spark_gate")
    if sg is None:
        return None
    state = getattr(sg, "_s", None)
    if not isinstance(state, dict):
        return None
    src = state.get("src")
    if src is None or not isinstance(src, torch.Tensor):
        return None
    if src.dim() != 1 or src.shape[0] != tokens or src.device != device:
        return None
    if src.dtype == torch.int32 and src.is_contiguous():
        return src
    # spark_gate stores src as int64; cast into preallocated int32 slot without graph-capture allocation.
    key = ("router_anchor", device)
    buf = _WORKSPACES.get(key)
    cap = max(tokens, MAX_DECODE_TOKENS)
    if buf is None or buf.numel() < cap:
        buf = torch.empty(cap, dtype=torch.int32, device=device)
        _WORKSPACES[key] = buf
    view = buf[:tokens]
    view.copy_(src)
    return view


def _get_workspace(kind: str, device: torch.device, needed_bytes: int) -> torch.Tensor:
    """Return a reusable uint8 workspace on `device` with at least `needed_bytes` bytes."""
    needed = max(int(needed_bytes), 256)
    key = (kind, device)
    buf = _WORKSPACES.get(key)
    if buf is None or buf.numel() < needed:
        # Round up to 4 KiB boundary so minor shape changes never trigger reallocation.
        alloc = (needed + 4095) & ~4095
        buf = torch.empty(alloc, dtype=torch.uint8, device=device)
        _WORKSPACES[key] = buf
    return buf


def _get_parts_buffer(device: torch.device, world: int, n_pairs: int) -> torch.Tensor:
    """Return a reusable contiguous FP32 buffer of shape (world, n_pairs) for NVFP4 amax exchange."""
    cap_pairs = max(n_pairs, MAX_DECODE_TOKENS * MAX_TOP_K)
    needed = world * cap_pairs
    key = ("nvfp4_parts", device, world)
    buf = _WORKSPACES.get(key)
    if buf is None or buf.numel() < needed:
        buf = torch.empty(needed, dtype=torch.float32, device=device)
        _WORKSPACES[key] = buf
    return buf[: world * n_pairs].view(world, n_pairs)


def preallocate_workspaces(
    device: torch.device | str,
    *,
    max_tokens: int = MAX_DECODE_TOKENS,
    top_k: int = MAX_TOP_K,
    num_local: int = 384,
    hidden: int = 4608,
    inter: int = 576,
    num_experts: int = 384,
    world: int = 4,
) -> dict[str, int]:
    """Eagerly allocate all megakernel workspaces before CUDA graph capture."""
    lib = get_lib()
    if lib is None:
        return {}
    dev = torch.device(device)
    sizes: dict[str, int] = {}
    b_nvfp4 = int(lib.mega_nvfp4_moe_workspace_bytes(max_tokens, top_k, num_local, hidden, inter))
    _get_workspace("nvfp4", dev, b_nvfp4)
    sizes["nvfp4"] = b_nvfp4
    for w in sorted({1, world}):
        _get_parts_buffer(dev, w, max_tokens * top_k)

    b_mxfp8 = int(lib.mega_mxfp8_moe_workspace_bytes(max_tokens, top_k, num_local, hidden, inter))
    _get_workspace("mxfp8", dev, b_mxfp8)
    sizes["mxfp8"] = b_mxfp8

    b_router = int(lib.mega_router_workspace_bytes(max_tokens, num_experts))
    _get_workspace("router", dev, b_router)
    sizes["router"] = b_router

    b_glue = int(lib.mega_layer_glue_workspace_bytes(max_tokens, MAX_GLUE_NQ, MAX_GLUE_SOURCES))
    _get_workspace("glue", dev, b_glue)
    sizes["glue"] = b_glue

    anchor_key = ("router_anchor", dev)
    if anchor_key not in _WORKSPACES:
        _WORKSPACES[anchor_key] = torch.empty(max_tokens, dtype=torch.int32, device=dev)
    return sizes


def _is_capturing(device: torch.device) -> bool:
    if device.type != "cuda":
        return False
    return bool(torch.cuda.is_current_stream_capturing())


def _extract_source_ranges(by_source: dict[int, torch.Tensor]) -> list[tuple[int, int, int]]:
    """Coalesce dense_p12's block_table triples (first, count, src) into (first_n, end_n, src_idx) ranges."""
    bn = max(by_source.keys())
    flat = by_source[bn].detach().cpu().tolist()
    ranges: list[tuple[int, int, int]] = []
    for i in range(0, len(flat), 3):
        first, cnt, src = int(flat[i]), int(flat[i + 1]), int(flat[i + 2])
        end = first + cnt
        if ranges and ranges[-1][2] == src and ranges[-1][1] == first:
            prev_first, _, prev_src = ranges[-1]
            ranges[-1] = (prev_first, end, prev_src)
        else:
            ranges.append((first, end, src))
    return ranges


def prepare_p12(q, ranges: list[tuple[int, int, int]] | None = None) -> dict[str, torch.Tensor | None]:
    """Pre-cache contiguous int32 `count` and optional `source_ranges` tensors for a dense_p12.P12 weight.

    Must be called outside CUDA graph capture (automatically called on weight pack / set_sources / first eager call).
    """
    key = (id(q), int(q.a.data_ptr()))
    entry = _P12_CACHE.get(key)
    if entry is None:
        entry = {"count": None, "ranges": None}
        _P12_CACHE[key] = entry

    if entry["count"] is None:
        cnt = q.count
        cnt_i32 = cnt if (cnt.dtype == torch.int32 and cnt.is_contiguous()) else cnt.to(torch.int32).contiguous()
        entry["count"] = cnt_i32
        if hasattr(q, "__dict__"):
            q._mega_count = cnt_i32

    if ranges is not None:
        flat_ranges = [int(v) for triple in ranges for v in triple]
        r_t = torch.tensor(flat_ranges, dtype=torch.int32, device=q.a.device).contiguous()
        entry["ranges"] = r_t
        if hasattr(q, "__dict__"):
            q._mega_ranges = r_t
    elif entry["ranges"] is None and getattr(q, "by_source", None) is not None:
        coalesced = _extract_source_ranges(q.by_source)
        flat_ranges = [int(v) for triple in coalesced for v in triple]
        r_t = torch.tensor(flat_ranges, dtype=torch.int32, device=q.a.device).contiguous()
        entry["ranges"] = r_t
        if hasattr(q, "__dict__"):
            q._mega_ranges = r_t

    return entry


# ---------------------------------------------------------------------------
# Phase-2A: Inline b12x RoCE One-Shot All-Reduce Resolution & Launch
# ---------------------------------------------------------------------------
def _resolve_roce_ar(group, y: torch.Tensor, live_table: torch.Tensor | None):
    """Resolve inline RoCE one-shot AR descriptor strictly matching b12x `rt.should_allreduce`.

    Returns `(tp_rt, rt, MegaRoceArParams, used_live, nbytes)` or `None` if ineligible.
    """
    if not enabled("roce_ar") or group is None:
        return None
    tp_rt = getattr(group, "roce", None)
    if tp_rt is None:
        return None
    rt = getattr(tp_rt, "rt", None)
    if rt is None:
        return None
    if getattr(rt, "_closed", True) or getattr(rt, "_proxy", None) is None:
        return None
    if (
        not isinstance(y, torch.Tensor)
        or not y.is_cuda
        or y.dtype != torch.float32
        or not y.is_contiguous()
        or y.device != rt.device
    ):
        return None
    nbytes = int(y.numel()) * int(y.element_size())
    if nbytes <= 0 or nbytes > int(rt.max_size) or (nbytes % 16) != 0:
        return None
    if (int(y.data_ptr()) & 15) != 0:
        return None
    world_size = int(rt.world_size)
    rail_count = int(rt.rail_count)
    if world_size <= 1 or (world_size * rail_count) > 128:
        return None

    ar_live = (
        live_table
        if (getattr(tp_rt, "live_rows", None) is not None and live_table is not None)
        else None
    )
    if ar_live is not None and (
        not ar_live.is_cuda or ar_live.dtype != torch.int32 or not ar_live.is_contiguous() or ar_live.device != y.device
    ):
        ar_live = None

    lay = rt._layout
    params = MegaRoceArParams(
        recv_base=int(rt._recv_base),
        flag_base=int(rt._flag_base),
        send_base=int(rt._send_base),
        ctrl_base=int(rt._ctrl_base),
        slot_bytes=int(rt._slot_bytes),
        epoch_ptr=int(rt._epoch_address),
        poison_ptr=int(rt._poison_address),
        live_table=int(ar_live.data_ptr()) if ar_live is not None else 0,
        spin_limit=int(rt.spin_limit),
        world_size=world_size,
        rank=int(rt.rank),
        rail_count=rail_count,
        slots=int(lay.slots),
        flag_stride=int(lay.flag_stride),
    )
    return tp_rt, rt, params, (ar_live is not None), nbytes


def _launch_with_roce_ar(ar_info, ar_done, device: torch.device, launch_fn, kernel_name: str) -> None:
    """Execute `launch_fn(roce_ar_ptr, stream)` with b12x RoCE stream ordering, locking, and stats."""
    if ar_info is None:
        stream = int(torch.cuda.current_stream(device).cuda_stream)
        err = launch_fn(None, stream)
        if err != 0:
            raise RuntimeError(f"{kernel_name} failed with cudaError_t={err}")
        return

    tp_rt, rt, ar_params, used_live, nbytes = ar_info
    _telem_once("roce_ar", "HIT", f"{kernel_name} used_live={used_live} nbytes={nbytes}")
    with rt._lock:
        rt.check_health()
        with torch.cuda.device(rt.device):
            capturing = torch.cuda.is_current_stream_capturing()
            rt._order_stream(capturing)
            stream = int(torch.cuda.current_stream(device).cuda_stream)
            err = launch_fn(ctypes.byref(ar_params), stream)
            if err != 0:
                raise RuntimeError(f"{kernel_name} failed with cudaError_t={err}")
            rt._mark_stream(capturing)
    if not capturing:
        rt.check_health()
    if not tp_rt._live["ar"]:
        tp_rt._live["ar"] = True
        _log.info("RoCE all-reduce live (megakernel inline): first routed tensor %d B float32", nbytes)
    tp_rt.seen["ar"] += 1
    tp_rt.seen["last"] = ("ar", nbytes)
    if used_live and tp_rt.live_rows is not None:
        tp_rt.live_rows.calls += 1
    if ar_done is not None:
        ar_done[0] = True


# ---------------------------------------------------------------------------
# 1. NVFP4 MoE Megakernel Drop-In (with optional inline RoCE AR)
# ---------------------------------------------------------------------------
def _unpack_nvfp4_scales(s, p):
    """Return (plain_ptr, bases_ptr, codes_ptr, raw_ptr, k4_total, groups, n_pad) or None if invalid."""
    if p is not None:
        if not (p.bases.is_cuda and p.codes.is_cuda and p.raw.is_cuda):
            return None
        if not (p.bases.is_contiguous() and p.codes.is_contiguous() and p.raw.is_contiguous()):
            return None
        if p.shape[2] % 4 != 0:
            return None
        return (
            0,
            int(p.bases.data_ptr()),
            int(p.codes.data_ptr()),
            int(p.raw.data_ptr()),
            int(p.shape[2]) // 4,
            int(p.groups),
            int(p.shape[1]),
        )
    if s is None or not s.is_cuda or not s.is_contiguous() or s.dim() != 3 or s.shape[2] % 4 != 0:
        return None
    return (
        int(s.data_ptr()),
        0,
        0,
        0,
        int(s.shape[2]) // 4,
        0,
        int(s.shape[1]),
    )


def nvfp4_experts_forward(
    x,
    ids,
    weights,
    start,
    w13,
    s13,
    a13,
    d13,
    w2,
    s2,
    a2,
    d2,
    caps,
    gemm=None,
    out_dtype=torch.float32,
    shard=None,
    exchange=None,
    half=None,
    pack=None,
    ar_group=None,
    ar_done=None,
    *,
    _fallback=None,
):
    """Drop-in replacement for `fi_moe.experts_forward` when tokens <= 64 and out_dtype == torch.float32."""

    def fallback():
        if _fallback is not None:
            return _fallback(
                x, ids, weights, start, w13, s13, a13, d13, w2, s2, a2, d2, caps,
                gemm=gemm, out_dtype=out_dtype, shard=shard, exchange=exchange, half=half, pack=pack,
            )
        import fi_moe
        return fi_moe.experts_forward(
            x, ids, weights, start, w13, s13, a13, d13, w2, s2, a2, d2, caps,
            gemm=gemm, out_dtype=out_dtype, shard=shard, exchange=exchange, half=half, pack=pack,
        )

    lib = get_lib()
    if (
        lib is None
        or out_dtype != torch.float32
        # Note: half=(alpha, shift) from SPARK_TP_SHARD_HALF=1 is accepted directly because
        # mega_nvfp4_moe_phase2 accumulates and scales w2 in full FP32 (strictly more accurate than FP16).
        or gemm is not None
        or not isinstance(x, torch.Tensor)
        or not x.is_cuda
        or x.dtype != torch.bfloat16
        or x.dim() != 2
    ):
        return fallback()

    tokens, hidden = x.shape
    if tokens <= 0 or tokens > MAX_DECODE_TOKENS or ids.dim() != 2 or ids.shape[0] != tokens:
        return fallback()
    top_k = ids.shape[1]
    if top_k <= 0 or top_k > MAX_TOP_K or weights.shape != (tokens, top_k):
        return fallback()

    num_local, n13, half_hidden = w13.shape
    inter = n13 // 2
    if (
        half_hidden * 2 != hidden
        or n13 != 2 * inter
        or w2.shape != (num_local, hidden, inter // 2)
        or hidden % 64 != 0
        or inter % 64 != 0
        or not w13.is_contiguous()
        or not w2.is_contiguous()
    ):
        return fallback()

    p13 = pack[0] if pack is not None else None
    p2 = pack[1] if pack is not None else None
    sc13 = _unpack_nvfp4_scales(s13, p13)
    sc2 = _unpack_nvfp4_scales(s2, p2)
    if sc13 is None or sc2 is None:
        return fallback()

    if a13.numel() != num_local or a2.numel() != num_local or d13.numel() != 1 or d2.numel() != 1:
        return fallback()

    device = x.device
    x_c = x if x.is_contiguous() else x.contiguous()
    ids_i32 = ids if (ids.dtype == torch.int32 and ids.is_contiguous()) else ids.to(torch.int32).contiguous()
    w_f32 = weights if (weights.dtype == torch.float32 and weights.is_contiguous()) else weights.to(torch.float32).contiguous()
    a13_c = a13 if (a13.dtype == torch.float32 and a13.is_contiguous()) else a13.to(torch.float32).contiguous()
    d13_c = d13 if (d13.dtype == torch.float32 and d13.is_contiguous()) else d13.to(torch.float32).contiguous()
    a2_c = a2 if (a2.dtype == torch.float32 and a2.is_contiguous()) else a2.to(torch.float32).contiguous()
    d2_c = d2 if (d2.dtype == torch.float32 and d2.is_contiguous()) else d2.to(torch.float32).contiguous()

    live = _current_live_table(x_c)
    live_ptr = int(live.data_ptr()) if live is not None else 0

    if exchange is not None and shard is not None:
        rank, world = int(shard[0]), int(shard[1])
    else:
        rank, world = 0, 1

    ws_bytes = int(
        lib.mega_nvfp4_moe_workspace_bytes(
            max(tokens, MAX_DECODE_TOKENS), max(top_k, MAX_TOP_K), num_local, hidden, inter
        )
    )
    ws = _get_workspace("nvfp4", device, ws_bytes)
    parts = _get_parts_buffer(device, world, tokens * top_k)
    stream = int(torch.cuda.current_stream(device).cuda_stream)

    gate_cap, up_cap = float(caps[0]), float(caps[1])
    w13_plain, w13_bases, w13_codes, w13_raw, w13_k4, w13_groups, w13_n_pad = sc13
    w2_plain, w2_bases, w2_codes, w2_raw, w2_k4, w2_groups, w2_n_pad = sc2

    err = lib.mega_nvfp4_moe_phase1(
        int(x_c.data_ptr()),
        int(ids_i32.data_ptr()),
        int(w_f32.data_ptr()),
        live_ptr,
        int(w13.data_ptr()),
        w13_plain,
        w13_bases,
        w13_codes,
        w13_raw,
        int(a13_c.data_ptr()),
        int(d13_c.data_ptr()),
        int(parts.data_ptr()),
        int(ws.data_ptr()),
        int(tokens),
        int(top_k),
        int(start),
        int(num_local),
        int(hidden),
        int(inter),
        w13_k4,
        w13_groups,
        w13_n_pad,
        gate_cap,
        up_cap,
        rank,
        world,
        stream,
    )
    if err != 0:
        raise RuntimeError(f"mega_nvfp4_moe_phase1 failed with cudaError_t={err}")

    if exchange is not None:
        parts = exchange(parts)
        if not parts.is_contiguous():
            parts = parts.contiguous()

    y = torch.empty((tokens, hidden), dtype=torch.float32, device=device)
    ar_info = _resolve_roce_ar(ar_group, y, live)

    def _launch_p2(roce_ar_ptr, cur_stream: int) -> int:
        return int(
            lib.mega_nvfp4_moe_phase2(
                int(parts.data_ptr()),
                int(w2.data_ptr()),
                w2_plain,
                w2_bases,
                w2_codes,
                w2_raw,
                int(a2_c.data_ptr()),
                int(d2_c.data_ptr()),
                int(y.data_ptr()),
                int(ws.data_ptr()),
                int(tokens),
                int(top_k),
                int(num_local),
                int(hidden),
                int(inter),
                w2_k4,
                w2_groups,
                w2_n_pad,
                world,
                roce_ar_ptr,
                cur_stream,
            )
        )

    _launch_with_roce_ar(ar_info, ar_done, device, _launch_p2, "mega_nvfp4_moe_phase2")
    return y


# ---------------------------------------------------------------------------
# 2. MXFP8 MoE Megakernel Drop-In (with optional inline RoCE AR)
# ---------------------------------------------------------------------------
def mxfp8_experts_forward(
    x,
    ids,
    weights,
    start,
    w13,
    s13,
    w2,
    s2,
    caps,
    out_dtype=torch.float32,
    tiles=None,
    ar_group=None,
    ar_done=None,
    *,
    _fallback=None,
):
    """Drop-in replacement for `fi_mxfp8.experts_forward` when tokens <= 64 and out_dtype == torch.float32."""

    def fallback():
        if _fallback is not None:
            return _fallback(
                x, ids, weights, start, w13, s13, w2, s2, caps, out_dtype=out_dtype, tiles=tiles
            )
        import fi_mxfp8
        return fi_mxfp8.experts_forward(
            x, ids, weights, start, w13, s13, w2, s2, caps, out_dtype=out_dtype, tiles=tiles
        )

    lib = get_lib()
    if (
        lib is None
        or out_dtype != torch.float32
        or not isinstance(x, torch.Tensor)
        or not x.is_cuda
        or x.dtype != torch.bfloat16
        or x.dim() != 2
    ):
        return fallback()

    tokens, hidden = x.shape
    if tokens <= 0 or tokens > MAX_DECODE_TOKENS or ids.dim() != 2 or ids.shape[0] != tokens:
        return fallback()
    top_k = ids.shape[1]
    if top_k <= 0 or top_k > MAX_TOP_K or weights.shape != (tokens, top_k):
        return fallback()

    num_local, n13, w_hidden = w13.shape
    inter = n13 // 2
    if (
        w_hidden != hidden
        or n13 != 2 * inter
        or w2.shape != (num_local, hidden, inter)
        or hidden % 32 != 0
        or inter % 32 != 0
        or not w13.is_contiguous()
        or not w2.is_contiguous()
    ):
        return fallback()

    w13_words = ((hidden // 32) + 3) // 4
    w2_words = ((inter // 32) + 3) // 4
    # s13 / s2 from fi_mxfp8.pack_scales are transposed views of contiguous (num_local, words, N) int32 storage.
    if (
        s13.dtype != torch.int32
        or s2.dtype != torch.int32
        or s13.shape != (num_local, n13, w13_words)
        or s2.shape != (num_local, hidden, w2_words)
        or not s13.transpose(1, 2).is_contiguous()
        or not s2.transpose(1, 2).is_contiguous()
    ):
        return fallback()

    device = x.device
    x_c = x if x.is_contiguous() else x.contiguous()
    ids_i32 = ids if (ids.dtype == torch.int32 and ids.is_contiguous()) else ids.to(torch.int32).contiguous()
    w_f32 = weights if (weights.dtype == torch.float32 and weights.is_contiguous()) else weights.to(torch.float32).contiguous()

    live = _current_live_table(x_c)
    live_ptr = int(live.data_ptr()) if live is not None else 0

    ws_bytes = int(
        lib.mega_mxfp8_moe_workspace_bytes(
            max(tokens, MAX_DECODE_TOKENS), max(top_k, MAX_TOP_K), num_local, hidden, inter
        )
    )
    ws = _get_workspace("mxfp8", device, ws_bytes)
    y = torch.empty((tokens, hidden), dtype=torch.float32, device=device)
    ar_info = _resolve_roce_ar(ar_group, y, live)

    def _launch_mx(roce_ar_ptr, cur_stream: int) -> int:
        return int(
            lib.mega_mxfp8_moe_fused(
                int(x_c.data_ptr()),
                int(ids_i32.data_ptr()),
                int(w_f32.data_ptr()),
                live_ptr,
                int(w13.data_ptr()),
                int(s13.data_ptr()),
                int(w2.data_ptr()),
                int(s2.data_ptr()),
                int(y.data_ptr()),
                int(ws.data_ptr()),
                int(tokens),
                int(top_k),
                int(start),
                int(num_local),
                int(hidden),
                int(inter),
                float(caps[0]),
                float(caps[1]),
                roce_ar_ptr,
                cur_stream,
            )
        )

    _launch_with_roce_ar(ar_info, ar_done, device, _launch_mx, "mega_mxfp8_moe_fused")
    return y


# ---------------------------------------------------------------------------
# 3. P12 Dense Linear Megakernel Drop-In
# ---------------------------------------------------------------------------
def linear_p12(
    x,
    q,
    *,
    out=None,
    out_dtype=None,
    by_source=False,
    rows=None,
    softcap=0.0,
    slots=None,
    tile=None,
    _fallback=None,
):
    """Drop-in replacement for `dense_p12.linear_p12` when m <= 64 (supports fused softcap & live_table)."""
    sc = float(softcap or 0.0)

    def fallback():
        if _fallback is not None:
            res = _fallback(
                x, q, out=out, out_dtype=out_dtype, by_source=by_source, rows=rows, slots=slots, tile=tile
            )
        else:
            import dense_p12
            res = dense_p12.linear_p12(
                x, q, out=out, out_dtype=out_dtype, by_source=by_source, rows=rows, slots=slots, tile=tile
            )
        if sc > 0.0:
            res = sc * torch.tanh(res / sc)
        return res

    lib = get_lib()
    if (
        lib is None
        or slots is not None
        or tile is not None
        or not isinstance(x, torch.Tensor)
        or not x.is_cuda
        or x.dtype != torch.bfloat16
        or x.dim() != 2
        or x.stride(1) != 1
    ):
        return fallback()

    m = int(x.shape[0] if rows is None else rows)
    N, K = int(q.a.shape[0]), int(q.a.shape[1])
    if m <= 0 or m > MAX_DECODE_TOKENS or K <= 0 or K % 256 != 0 or x.shape[1] != K:
        return fallback()
    if by_source and getattr(q, "by_source", None) is None:
        return fallback()

    dtype = out.dtype if out is not None else (out_dtype or x.dtype)
    if dtype not in (torch.bfloat16, torch.float32):
        return fallback()
    if out is not None and (
        not out.is_cuda or not out.is_contiguous() or out.shape != (m, N) or out.dtype != dtype
    ):
        return fallback()

    if not (
        q.a.is_cuda
        and q.a.is_contiguous()
        and q.e.is_contiguous()
        and q.base.is_contiguous()
        and q.ecol.is_contiguous()
        and q.eval.is_contiguous()
    ):
        return fallback()

    key = (id(q), int(q.a.data_ptr()))
    entry = _P12_CACHE.get(key)
    need_prepare = entry is None or entry["count"] is None or (by_source and entry["ranges"] is None)
    if need_prepare:
        if _is_capturing(x.device):
            return fallback()
        entry = prepare_p12(q)

    count_t = entry["count"]
    ranges_t = entry["ranges"] if by_source else None
    if count_t is None or (by_source and ranges_t is None):
        return fallback()

    if out is None:
        out = torch.empty((m, N), dtype=dtype, device=x.device)

    live_probe = x[:m] if by_source else x
    live = _current_live_table(live_probe)
    live_ptr = int(live.data_ptr()) if live is not None else 0

    stride_x = int(x.stride(0))
    stride_xs = m * stride_x
    out_fp32 = 1 if dtype == torch.float32 else 0
    ranges_ptr = int(ranges_t.data_ptr()) if ranges_t is not None else 0
    num_ranges = int(ranges_t.numel() // 3) if ranges_t is not None else 0
    stream = int(torch.cuda.current_stream(x.device).cuda_stream)

    err = lib.mega_p12_linear(
        int(x.data_ptr()),
        int(q.a.data_ptr()),
        int(q.e.data_ptr()),
        int(q.base.data_ptr()),
        int(q.ecol.data_ptr()),
        int(q.eval.data_ptr()),
        int(count_t.data_ptr()),
        live_ptr,
        0,  # row_src_map unused; source_ranges used
        ranges_ptr,
        num_ranges,
        int(out.data_ptr()),
        m,
        N,
        K,
        stride_x,
        stride_xs,
        int(q.slots),
        out_fp32,
        sc,
        stream,
    )
    if err != 0:
        raise RuntimeError(f"mega_p12_linear failed with cudaError_t={err}")
    return out


# ---------------------------------------------------------------------------
# 4. Fused Router Top-K Megakernel Drop-In
# ---------------------------------------------------------------------------
def router_forward(gate_mod, x, *, _fallback=None):
    """Drop-in replacement for `Inkling2Gate.forward` when tokens <= 64, topk == 8, x.dtype == bfloat16."""

    def fallback():
        if _fallback is not None:
            return _fallback(gate_mod, x)
        raise RuntimeError("router_forward fallback requested without _fallback callable")

    lib = get_lib()
    if (
        lib is None
        or getattr(gate_mod, "topk", None) != 8
        or not isinstance(x, torch.Tensor)
        or not x.is_cuda
        or x.dtype != torch.bfloat16
        or x.dim() != 2
    ):
        return fallback()

    tokens, hidden = x.shape
    w = getattr(gate_mod, "weight", None)
    if (
        tokens <= 0
        or tokens > MAX_DECODE_TOKENS
        or not isinstance(w, torch.Tensor)
        or not w.is_cuda
        or w.dtype != torch.bfloat16
        or w.dim() != 2
        or w.shape[1] != hidden
        or not w.is_contiguous()
    ):
        return fallback()

    num_experts = int(w.shape[0])
    bias = getattr(gate_mod, "bias", None)
    if bias is not None:
        if (
            not isinstance(bias, torch.Tensor)
            or not bias.is_cuda
            or bias.dtype != torch.float32
            or bias.dim() != 1
            or bias.shape[0] != num_experts
            or not bias.is_contiguous()
        ):
            return fallback()
        bias_ptr = int(bias.data_ptr())
    else:
        bias_ptr = 0

    device = x.device
    x_c = x if x.is_contiguous() else x.contiguous()
    live = _current_live_table(x_c)
    live_ptr = int(live.data_ptr()) if live is not None else 0

    anchor = _current_anchor_src(tokens, device)
    anchor_ptr = int(anchor.data_ptr()) if anchor is not None else 0

    ws_bytes = int(lib.mega_router_workspace_bytes(max(tokens, MAX_DECODE_TOKENS), num_experts))
    ws = _get_workspace("router", device, ws_bytes)
    out_ids = torch.empty((tokens, 8), dtype=torch.int32, device=device)
    out_weights = torch.empty((tokens, 8), dtype=torch.float32, device=device)
    stream = int(torch.cuda.current_stream(device).cuda_stream)

    err = lib.mega_router_topk(
        int(x_c.data_ptr()),
        int(w.data_ptr()),
        bias_ptr,
        live_ptr,
        anchor_ptr,
        int(out_ids.data_ptr()),
        int(out_weights.data_ptr()),
        int(ws.data_ptr()),
        int(tokens),
        num_experts,
        int(hidden),
        float(gate_mod.route_scale),
        stream,
    )
    if err != 0:
        raise RuntimeError(f"mega_router_topk failed with cudaError_t={err}")
    return out_weights, out_ids


# ---------------------------------------------------------------------------
# Phase-2B: Per-Layer Glue Megakernels (Post-Attn & Post-MoE)
# ---------------------------------------------------------------------------
def _pack_src_ptrs9(tensors: list[torch.Tensor]) -> MegaSrcPtrs9:
    if len(tensors) > MAX_GLUE_SOURCES:
        raise ValueError(f"Expected <= {MAX_GLUE_SOURCES} AttnRes sources, got {len(tensors)}")
    arr = (c_void_p * 9)(*(int(t.data_ptr()) for t in tensors))
    return MegaSrcPtrs9(ptrs=arr)


def _pack_norm_ptrs3(weights: tuple[torch.Tensor, ...] | list[torch.Tensor]) -> MegaNormPtrs3:
    if not (1 <= len(weights) <= MAX_GLUE_NQ):
        raise ValueError(f"Expected 1..{MAX_GLUE_NQ} norm weights, got {len(weights)}")
    arr = (c_void_p * 3)(*(int(w.data_ptr()) for w in weights))
    return MegaNormPtrs3(ptrs=arr)


def post_attn_glue(
    attn_in: torch.Tensor,
    sconv_w: torch.Tensor,
    conv_cache: torch.Tensor,
    safe_idx: torch.Tensor,
    cache_mask: torch.Tensor,
    srcs: list[torch.Tensor],
    is_boundary: bool,
    attn_res_q: torch.Tensor,
    mlp_norm_w: torch.Tensor,
    *,
    verify_window: torch.Tensor | None = None,
    cu_seqlens: torch.Tensor | None = None,
    seq_idx: torch.Tensor | None = None,
    track_mask: torch.Tensor | None = None,
    track_indices: torch.Tensor | None = None,
    is_decode: bool = True,
    sconv_scale: float = STATIC_SCONV_SCALE,
    rms_eps: float = 1e-6,
    attn_conv_out: torch.Tensor | None = None,
    mlp_norm_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run `mega_post_attn_glue`: attn_sconv + attn_res(mlp_input) + mlp_norm in 1 launch."""
    lib = get_lib()
    if lib is None:
        raise RuntimeError("spark_megakernel_sm121.so is not loaded")

    attn_c = attn_in if attn_in.is_contiguous() else attn_in.contiguous()
    w_c = sconv_w if sconv_w.is_contiguous() else sconv_w.contiguous()
    q_c = attn_res_q if (attn_res_q.dtype == torch.float32 and attn_res_q.is_contiguous()) else attn_res_q.to(torch.float32).contiguous()
    nw_c = mlp_norm_w if mlp_norm_w.is_contiguous() else mlp_norm_w.contiguous()
    srcs_c = [t if t.is_contiguous() else t.contiguous() for t in srcs]

    tokens, D = int(attn_c.shape[0]), int(attn_c.shape[1])
    batch_size = int(safe_idx.shape[0])
    num_sources = len(srcs_c) + (1 if is_boundary else 0)
    if not (2 <= num_sources <= MAX_GLUE_SOURCES):
        raise ValueError(f"mega_post_attn_glue requires num_sources in [2..9], got {num_sources}")

    device = attn_c.device
    if attn_conv_out is None:
        attn_conv_out = torch.empty((tokens, D), dtype=torch.bfloat16, device=device)
    if mlp_norm_out is None:
        mlp_norm_out = torch.empty((tokens, D), dtype=torch.bfloat16, device=device)

    ws_bytes = int(lib.mega_layer_glue_workspace_bytes(max(tokens, MAX_DECODE_TOKENS), MAX_GLUE_NQ, MAX_GLUE_SOURCES))
    ws = _get_workspace("glue", device, ws_bytes)

    write_window = 1 if (not is_decode and verify_window is not None) else 0
    swb, swt, sww = (
        (int(verify_window.stride(0)), int(verify_window.stride(1)), int(verify_window.stride(2)))
        if write_window
        else (0, 0, 0)
    )
    has_track = is_decode and track_mask is not None and track_indices is not None
    stream = int(torch.cuda.current_stream(device).cuda_stream)

    err = lib.mega_post_attn_glue(
        int(attn_c.data_ptr()),
        int(w_c.data_ptr()),
        int(conv_cache.data_ptr()),
        int(verify_window.data_ptr()) if write_window else 0,
        int(safe_idx.data_ptr()),
        int(cache_mask.data_ptr()),
        int(cu_seqlens.data_ptr()) if (not is_decode and cu_seqlens is not None) else 0,
        int(seq_idx.data_ptr()) if (not is_decode and seq_idx is not None) else 0,
        int(track_mask.data_ptr()) if has_track else 0,
        int(track_indices.data_ptr()) if has_track else 0,
        _pack_src_ptrs9(srcs_c),
        int(num_sources),
        1 if is_boundary else 0,
        int(q_c.data_ptr()),
        int(nw_c.data_ptr()),
        int(attn_conv_out.data_ptr()),
        int(mlp_norm_out.data_ptr()),
        int(ws.data_ptr()),
        tokens,
        batch_size,
        D,
        swb,
        swt,
        sww,
        1 if is_decode else 0,
        write_window,
        float(sconv_scale),
        float(rms_eps),
        stream,
    )
    if err != 0:
        raise RuntimeError(f"mega_post_attn_glue failed with cudaError_t={err}")
    return attn_conv_out, mlp_norm_out


def post_moe_glue(
    mlp_in: torch.Tensor,
    attn_conv: torch.Tensor,
    old_partial: torch.Tensor | None,
    sconv_w: torch.Tensor,
    conv_cache: torch.Tensor,
    safe_idx: torch.Tensor,
    cache_mask: torch.Tensor,
    blocks: list[torch.Tensor],
    is_boundary: bool,
    next_res_q: torch.Tensor,
    next_norm_ws: tuple[torch.Tensor, ...] | list[torch.Tensor],
    *,
    verify_window: torch.Tensor | None = None,
    cu_seqlens: torch.Tensor | None = None,
    seq_idx: torch.Tensor | None = None,
    track_mask: torch.Tensor | None = None,
    track_indices: torch.Tensor | None = None,
    is_decode: bool = True,
    sconv_scale: float = STATIC_SCONV_SCALE,
    rms_eps: float = 1e-6,
    new_partial_out: torch.Tensor | None = None,
    next_norm_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run `mega_post_moe_glue`: mlp_sconv_epilogue + next attn_res + next attn_norm(1 or 3) in 1 launch."""
    lib = get_lib()
    if lib is None:
        raise RuntimeError("spark_megakernel_sm121.so is not loaded")

    mlp_c = mlp_in if mlp_in.is_contiguous() else mlp_in.contiguous()
    mlp_is_fp32 = 1 if mlp_c.dtype == torch.float32 else 0
    if mlp_c.dtype not in (torch.float32, torch.bfloat16):
        raise TypeError(f"mega_post_moe_glue requires fp32 or bf16 mlp_in, got {mlp_c.dtype}")

    attn_c = attn_conv if attn_conv.is_contiguous() else attn_conv.contiguous()
    old_p_c = None if old_partial is None else (old_partial if old_partial.is_contiguous() else old_partial.contiguous())
    w_c = sconv_w if sconv_w.is_contiguous() else sconv_w.contiguous()
    q_c = next_res_q if (next_res_q.dtype == torch.float32 and next_res_q.is_contiguous()) else next_res_q.to(torch.float32).contiguous()
    nws_c = [w if w.is_contiguous() else w.contiguous() for w in next_norm_ws]
    blocks_c = [t if t.is_contiguous() else t.contiguous() for t in blocks]

    tokens, D = int(attn_c.shape[0]), int(attn_c.shape[1])
    batch_size = int(safe_idx.shape[0])
    num_blocks = len(blocks_c)
    n_q = len(nws_c)
    if not (1 <= num_blocks <= MAX_GLUE_SOURCES - 1):
        raise ValueError(f"mega_post_moe_glue requires num_blocks in [1..8], got {num_blocks}")
    if n_q not in (1, 3):
        raise ValueError(f"mega_post_moe_glue requires n_q in (1, 3), got {n_q}")

    device = attn_c.device
    if new_partial_out is None:
        new_partial_out = torch.empty((tokens, D), dtype=torch.bfloat16, device=device)
    if next_norm_out is None:
        next_norm_out = torch.empty((n_q, tokens, D), dtype=torch.bfloat16, device=device)

    ws_bytes = int(lib.mega_layer_glue_workspace_bytes(max(tokens, MAX_DECODE_TOKENS), MAX_GLUE_NQ, MAX_GLUE_SOURCES))
    ws = _get_workspace("glue", device, ws_bytes)

    write_window = 1 if (not is_decode and verify_window is not None) else 0
    swb, swt, sww = (
        (int(verify_window.stride(0)), int(verify_window.stride(1)), int(verify_window.stride(2)))
        if write_window
        else (0, 0, 0)
    )
    has_track = is_decode and track_mask is not None and track_indices is not None
    stream = int(torch.cuda.current_stream(device).cuda_stream)

    err = lib.mega_post_moe_glue(
        int(mlp_c.data_ptr()),
        mlp_is_fp32,
        int(attn_c.data_ptr()),
        int(old_p_c.data_ptr()) if (not is_boundary and old_p_c is not None) else 0,
        int(w_c.data_ptr()),
        int(conv_cache.data_ptr()),
        int(verify_window.data_ptr()) if write_window else 0,
        int(safe_idx.data_ptr()),
        int(cache_mask.data_ptr()),
        int(cu_seqlens.data_ptr()) if (not is_decode and cu_seqlens is not None) else 0,
        int(seq_idx.data_ptr()) if (not is_decode and seq_idx is not None) else 0,
        int(track_mask.data_ptr()) if has_track else 0,
        int(track_indices.data_ptr()) if has_track else 0,
        _pack_src_ptrs9(blocks_c),
        num_blocks,
        1 if is_boundary else 0,
        int(q_c.data_ptr()),
        _pack_norm_ptrs3(nws_c),
        n_q,
        int(new_partial_out.data_ptr()),
        int(next_norm_out.data_ptr()),
        int(ws.data_ptr()),
        tokens,
        batch_size,
        D,
        swb,
        swt,
        sww,
        1 if is_decode else 0,
        write_window,
        float(sconv_scale),
        float(rms_eps),
        stream,
    )
    if err != 0:
        raise RuntimeError(f"mega_post_moe_glue failed with cudaError_t={err}")
    return new_partial_out, next_norm_out


def _norm_eps(norm_mod) -> float:
    eps = getattr(norm_mod, "eps", None)
    if eps is None:
        eps = getattr(norm_mod, "variance_epsilon", 1e-6)
    return float(eps)


def _check_glue_model_compat(llm) -> bool:
    """Verify an `Inkling2CausalLLM` instance satisfies all static megakernel glue invariants."""
    cached = llm.__dict__.get("_mega_glue_compat")
    if cached is not None:
        return bool(cached)
    ok = True
    try:
        attn_res = llm.attn_res
        layers = llm.layers
        num_layers = len(layers)
        if num_layers <= 0 or not bool(getattr(attn_res, "normalize_values", False)):
            ok = False
        blk = int(attn_res.n_layers_per_attn_res_block)
        max_blocks = (num_layers + blk - 1) // blk
        if max_blocks + 1 > MAX_GLUE_SOURCES:
            ok = False
        if ok:
            for layer in layers:
                for sc in (layer.attn_sconv, layer.mlp_sconv):
                    if (
                        getattr(sc, "is_dynamic", False)
                        or not getattr(sc, "use_residual", True)
                        or tuple(sc.kernel_size) != (STATIC_SCONV_W,)
                        or sc.weight is None
                        or sc.weight.dtype != torch.bfloat16
                    ):
                        ok = False
                        break
                if not ok:
                    break
                norms = [layer.mlp_norm]
                if layer.is_local:
                    norms.append(layer.attn_norm)
                else:
                    norms.extend([layer.q_input_norm, layer.k_input_norm, layer.v_input_norm])
                    if not (_norm_eps(layer.q_input_norm) == _norm_eps(layer.k_input_norm) == _norm_eps(layer.v_input_norm)):
                        ok = False
                        break
                for nm in norms:
                    if (
                        getattr(nm, "pre_weight", None) is not None
                        or nm.weight is None
                        or nm.weight.dtype != torch.bfloat16
                        or (getattr(nm, "output_dtype", None) not in (None, torch.bfloat16))
                    ):
                        ok = False
                        break
                if not ok:
                    break
    except Exception:  # noqa: BLE001
        ok = False
    llm._mega_glue_compat = ok
    _telem_once("glue_compat", "OK" if ok else "FAIL")
    return ok


def _check_sconv_runtime(cache: torch.Tensor, pre: dict, window: torch.Tensor | None, is_decode: bool) -> bool:
    if (
        not isinstance(cache, torch.Tensor)
        or not cache.is_cuda
        or cache.dtype != torch.bfloat16
        or not cache.is_contiguous()
        or cache.dim() != 3
        or cache.shape[1] != STATIC_SCONV_W - 1
    ):
        return False
    safe_idx = pre.get("safe_idx")
    cache_mask = pre.get("cache_mask")
    if (
        safe_idx is None
        or cache_mask is None
        or safe_idx.dtype != torch.int64
        or not safe_idx.is_contiguous()
        or cache_mask.dtype not in (torch.bool, torch.uint8)
        or not cache_mask.is_contiguous()
    ):
        return False
    if not is_decode:
        cu, si = pre.get("cu"), pre.get("si")
        if (
            cu is None
            or si is None
            or cu.dtype != torch.int64
            or not cu.is_contiguous()
            or si.dtype != torch.int32
            or not si.is_contiguous()
        ):
            return False
        if window is not None and (
            not window.is_cuda or window.dtype != torch.bfloat16 or window.stride(-1) != 1
        ):
            return False
    return True


def install_layer_glue(mod) -> bool:
    """Install per-layer glue megakernels (`mega_post_attn_glue` + `mega_post_moe_glue`) onto `Inkling2CausalLLM`."""
    if not enabled("glue"):
        return False
    if get_lib() is None:
        return False
    cls = mod.Inkling2CausalLLM
    if getattr(cls.forward, "_mega_wrapped", False):
        return True

    stock = cls.forward
    verify_routed_max = int(getattr(mod, "VERIFY_ROUTED_EPILOGUE_MAX_TOKENS", 32))

    def forward(self, input_ids, positions, forward_batch, input_embeds=None):
        mode = getattr(forward_batch, "forward_mode", None)
        is_decode = bool(mode is not None and mode.is_decode())
        is_verify = bool(mode is not None and mode.is_target_verify())
        is_prefill = bool(mode is not None and hasattr(mode, "is_extend") and mode.is_extend() and not is_verify)

        # Clean fallback for prefill, multimodal/custom input_embeds, optional steering/spotlight hooks, or >64 tokens.
        if (
            input_embeds is not None
            or is_prefill
            or not (is_decode or is_verify)
            or os.environ.get("SPARK_ACT")
            or os.environ.get("SPARK_ACT_STEER")
            or os.environ.get("SPARK_SPOT")
            or (
                hasattr(mod.Inkling2DecoderLayer.forward, "__wrapped__")
                and getattr(getattr(mod.Inkling2DecoderLayer.forward, "__code__", None), "co_filename", "")
                != "<prefill_glue: Inkling2DecoderLayer.forward>"
            )
            or hasattr(mod.Inkling2AttnResState.attention_input, "__wrapped__")
            or hasattr(mod.Inkling2AttnResState.mlp_input, "__wrapped__")
            or not isinstance(input_ids, torch.Tensor)
            or input_ids.dim() == 0
            or input_ids.shape[0] <= 0
            or input_ids.shape[0] > MAX_DECODE_TOKENS
            or not _check_glue_model_compat(self)
        ):
            if is_decode or is_verify:
                _telem_once(
                    "glue_outer",
                    "FALLBACK",
                    f"embeds={input_embeds is not None} dec={is_decode} ver={is_verify} "
                    f"layer_wrap={hasattr(mod.Inkling2DecoderLayer.forward, '__wrapped__')} "
                    f"attn_res_wrap={hasattr(mod.Inkling2AttnResState.attention_input, '__wrapped__')} "
                    f"toks={input_ids.shape[0] if isinstance(input_ids, torch.Tensor) and input_ids.dim() else -1} "
                    f"compat={_check_glue_model_compat(self)}",
                )
            return stock(self, input_ids, positions, forward_batch, input_embeds=input_embeds)

        if getattr(self.attn_res, "_scaled_queries", None) is None:
            if _is_capturing(input_ids.device):
                return stock(self, input_ids, positions, forward_batch, input_embeds=input_embeds)
            self.attn_res.scale_queries()

        hidden = self.get_input_embeddings()(input_ids)
        if (
            not hidden.is_cuda
            or hidden.dtype != torch.bfloat16
            or hidden.dim() != 2
            or hidden.shape[0] == 0
            or hidden.shape[0] > MAX_DECODE_TOKENS
            or hidden.shape[1] % 16 != 0
        ):
            return stock(self, input_ids, positions, forward_batch, input_embeds=hidden)
        if not hidden.is_contiguous():
            hidden = hidden.contiguous()

        tokens, D = int(hidden.shape[0]), int(hidden.shape[1])
        captures = (
            mod.AuxHiddenStatePacker.for_batch(forward_batch, len(self.layers_to_capture))
            if self.layers_to_capture
            else None
        )
        state = mod.Inkling2AttnResState(self.attn_res, hidden)
        routed = is_decode or (is_verify and tokens <= verify_routed_max)
        num_layers = len(self.layers)
        final_norm_ok = (
            getattr(self.norm, "pre_weight", None) is None
            and self.norm.weight is not None
            and self.norm.weight.dtype == torch.bfloat16
            and getattr(self.norm, "output_dtype", None) in (None, torch.bfloat16)
        )

        attn_input = None
        final_hidden = None

        for i, layer in enumerate(self.layers):
            if captures is not None and i in self.layers_to_capture:
                captures.append(state.partial.to(self.lm_head.weight.dtype))

            # Layer 0 (or after any fallback layer): compute attention input via stock AttnRes + norm.
            if attn_input is None:
                streams = state.attention_input(layer.layer_id)
                if layer.is_local:
                    attn_input = layer.attn_norm(streams[0])
                else:
                    stacked = streams[0].new_empty(
                        (3, *streams[0].shape),
                        dtype=layer.q_input_norm.output_dtype or streams[0].dtype,
                    )
                    attn_input = mod.AttentionSources(
                        layer.q_input_norm(streams[0], out=stacked[0]),
                        layer.k_input_norm(streams[1], out=stacked[1]),
                        layer.v_input_norm(streams[2], out=stacked[2]),
                    )

            attention = layer.attn(attn_input, positions, forward_batch)
            is_boundary = self.attn_res.is_block_boundary(i)

            # ---- Post-Attn Glue: attn_sconv + attn_res(mlp_input) + mlp_norm ----
            meta_a = layer.attn_sconv._conv_state(forward_batch)
            cache_a = layer.attn_sconv._sconv_cache()
            pre_a = meta_a.precomputed
            win_a = layer.attn_sconv._intermediate_window() if is_verify else None

            if _check_sconv_runtime(cache_a, pre_a, win_a, is_decode):
                _telem_once("glue_post_attn", "HIT", f"dec={is_decode} T={tokens}")
                w_a = layer.attn_sconv.weight.squeeze(1)
                srcs = [*state.blocks, state.partial]
                attn_conv, mlp_input = post_attn_glue(
                    attention,
                    w_a,
                    cache_a,
                    pre_a["safe_idx"],
                    pre_a["cache_mask"],
                    srcs,
                    is_boundary,
                    self.attn_res.scaled_query("mlp", i),
                    layer.mlp_norm.weight,
                    verify_window=win_a,
                    cu_seqlens=pre_a.get("cu"),
                    seq_idx=pre_a.get("si"),
                    track_mask=forward_batch.mamba_track_mask if is_decode else None,
                    track_indices=meta_a.track_cache_indices if is_decode else None,
                    is_decode=is_decode,
                    sconv_scale=STATIC_SCONV_SCALE,
                    rms_eps=_norm_eps(layer.mlp_norm),
                )
            else:
                _telem_once(
                    "glue_post_attn",
                    "FALLBACK",
                    f"cache_contig={cache_a.is_contiguous()} shape={tuple(cache_a.shape)} dtype={cache_a.dtype} "
                    f"pre_keys={sorted(pre_a.keys()) if isinstance(pre_a, dict) else type(pre_a).__name__} "
                    f"win={None if win_a is None else (tuple(win_a.shape), win_a.dtype, win_a.stride())}",
                )
                attn_conv = layer.attn_sconv(attention, positions, forward_batch)
                mlp_input = layer.mlp_norm(state.mlp_input(i, attn_conv))

            # ---- MoE MLP ----
            mlp = layer.mlp(mlp_input, forward_batch, combine=not routed)
            mlp_tensor = None
            if isinstance(mlp, mod.RoutedOutput):
                if (
                    mlp.top_k in (0, 1)
                    and isinstance(mlp.rows, torch.Tensor)
                    and mlp.rows.shape == (tokens, D)
                    and mlp.rows.dtype in (torch.float32, torch.bfloat16)
                ):
                    mlp_tensor = mlp.rows
            elif isinstance(mlp, torch.Tensor) and mlp.shape == (tokens, D) and mlp.dtype in (torch.float32, torch.bfloat16):
                mlp_tensor = mlp

            # ---- Post-MoE Glue: mlp_sconv_epilogue(l) + attn_res(l+1) + attn_norm(1 or 3) ----
            meta_m = layer.mlp_sconv._conv_state(forward_batch)
            cache_m = layer.mlp_sconv._sconv_cache()
            pre_m = meta_m.precomputed
            win_m = layer.mlp_sconv._intermediate_window() if is_verify else None
            is_last = i == num_layers - 1

            can_post_moe = (
                mlp_tensor is not None
                and _check_sconv_runtime(cache_m, pre_m, win_m, is_decode)
                and (not is_last or final_norm_ok)
            )
            if can_post_moe:
                _telem_once("glue_post_moe", "HIT", f"dec={is_decode} T={tokens} dtype={mlp_tensor.dtype}")
                old_partial = state.partial
                if is_boundary:
                    state.blocks.append(old_partial)
                if not is_last:
                    nxt = self.layers[i + 1]
                    next_res_q = self.attn_res.scaled_query("attn", i + 1)
                    if nxt.is_local:
                        next_norm_ws = (nxt.attn_norm.weight,)
                        next_eps = _norm_eps(nxt.attn_norm)
                    else:
                        next_norm_ws = (nxt.q_input_norm.weight, nxt.k_input_norm.weight, nxt.v_input_norm.weight)
                        next_eps = _norm_eps(nxt.q_input_norm)
                else:
                    nxt = None
                    next_res_q = self.attn_res.scaled_query("output", 0)
                    next_norm_ws = (self.norm.weight,)
                    next_eps = _norm_eps(self.norm)

                w_m = layer.mlp_sconv.weight.squeeze(1)
                new_partial, next_norm_out = post_moe_glue(
                    mlp_tensor,
                    attn_conv,
                    old_partial,
                    w_m,
                    cache_m,
                    pre_m["safe_idx"],
                    pre_m["cache_mask"],
                    state.blocks,
                    is_boundary,
                    next_res_q,
                    next_norm_ws,
                    verify_window=win_m,
                    cu_seqlens=pre_m.get("cu"),
                    seq_idx=pre_m.get("si"),
                    track_mask=forward_batch.mamba_track_mask if is_decode else None,
                    track_indices=meta_m.track_cache_indices if is_decode else None,
                    is_decode=is_decode,
                    sconv_scale=STATIC_SCONV_SCALE,
                    rms_eps=next_eps,
                )
                state.partial = new_partial
                if nxt is not None:
                    attn_input = (
                        next_norm_out[0]
                        if nxt.is_local
                        else mod.AttentionSources(next_norm_out[0], next_norm_out[1], next_norm_out[2])
                    )
                else:
                    final_hidden = next_norm_out[0]
                    attn_input = None
            else:
                _telem_once(
                    "glue_post_moe",
                    "FALLBACK",
                    f"mlp_type={type(mlp).__name__} mlp_tensor={mlp_tensor is not None} "
                    f"sconv_ok={_check_sconv_runtime(cache_m, pre_m, win_m, is_decode)} last={is_last} fn_ok={final_norm_ok}",
                )
                if isinstance(mlp, torch.Tensor):
                    mlp = mod.RoutedOutput(mlp, None, 0)
                if isinstance(mlp, mod.RoutedOutput):
                    state.finalize_layer_with(
                        i,
                        lambda partial, _m=mlp, _a=attn_conv, _l=layer: _l.mlp_sconv.routed_decode_epilogue(
                            _m, _a, partial, forward_batch
                        ),
                    )
                else:
                    mlp_out = layer.mlp_sconv(mlp, positions, forward_batch)
                    state.finalize_layer(i, attn_conv, mlp_out)
                attn_input = None

        if final_hidden is None:
            final_hidden = self.norm(state.compute_output())
        if captures is not None:
            captures.append(final_hidden.to(self.lm_head.weight.dtype))
            return final_hidden, captures.finalize()
        return final_hidden

    forward.__wrapped__ = stock
    forward._mega_wrapped = True
    cls.forward = forward
    _log.warning("[megakernel] armed layer_glue on Inkling2CausalLLM.forward (%s)", _LIB_STATE["path"])
    return True


# ---------------------------------------------------------------------------
# Phase-2C: DSPARK Markov Head Megakernels (RNN Step + Folded Logits)
# ---------------------------------------------------------------------------
def _quantize_fold_weight_i8(fold_weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-row symmetric INT8 quantization of `_fold_weight` [V_shard, R] -> (codes int8, scale fp32)."""
    rows, cols = int(fold_weight.shape[0]), int(fold_weight.shape[1])
    device = fold_weight.device
    codes = torch.empty((rows, cols), dtype=torch.int8, device=device)
    scale = torch.empty((rows,), dtype=torch.float32, device=device)
    chunk = 4096
    with torch.no_grad():
        for start in range(0, rows, chunk):
            end = min(start + chunk, rows)
            w = fold_weight[start:end].float()
            s = w.abs().amax(dim=1, keepdim=True).clamp_min_(1e-30) / 127.0
            c = (w / s).round_().clamp_(-127.0, 127.0).to(torch.int8)
            codes[start:end] = c
            scale[start:end] = s.squeeze(1)
    return codes.contiguous(), scale.contiguous()


def prepare_markov_head(head, *, force_int8: bool | None = None) -> dict[str, object] | None:
    """Pre-slice `rnn_proj.weight` into (W_dyn, W_h, W_f) and optionally quantize `_fold_weight` to INT8.

    Must be called outside CUDA graph capture (auto-called on `load_weights` / `refresh_fold` / first eager step).
    """
    w = getattr(getattr(head, "rnn_proj", None), "weight", None)
    if w is None or not w.is_cuda or w.dtype != torch.bfloat16 or w.dim() != 2:
        return None
    R = int(head.markov_rank)
    H = int(head.hidden_size)
    if w.shape != (3 * R, 2 * R + 2 * H):
        return None

    use_i8 = enabled("markov_i8") if force_int8 is None else bool(force_int8)
    fw = getattr(head, "_fold_weight", None)
    fw_ptr = int(fw.data_ptr()) if (fw is not None and fw.is_cuda) else 0
    fw_ver = getattr(fw, "_version", 0) if fw is not None else 0
    w_ptr = int(w.data_ptr())
    w_ver = getattr(w, "_version", 0)

    cache = head.__dict__.get("_mega_markov_cache")
    if (
        cache is not None
        and cache.get("w_ptr") == w_ptr
        and cache.get("w_ver") == w_ver
        and cache.get("fw_ptr") == fw_ptr
        and cache.get("fw_ver") == fw_ver
        and (not use_i8 or cache.get("fold_i8_codes") is not None or fw is None)
    ):
        return cache

    with torch.no_grad():
        c0 = 2 * R
        c1 = 2 * R + H
        w_dyn = w[:, :c0].contiguous()
        w_h = w[:, c0:c1].contiguous()
        w_f = w[:, c1:].contiguous()
        i8_codes = None
        i8_scale = None
        if use_i8 and fw is not None and fw.is_cuda and fw.dim() == 2:
            i8_codes, i8_scale = _quantize_fold_weight_i8(fw)

    cache = {
        "w_ptr": w_ptr,
        "w_ver": w_ver,
        "fw_ptr": fw_ptr,
        "fw_ver": fw_ver,
        "W_dyn": w_dyn,
        "W_h": w_h,
        "W_f": w_f,
        "fold_i8_codes": i8_codes,
        "fold_i8_scale": i8_scale,
    }
    head._mega_markov_cache = cache
    return cache


def markov_rnn_step(
    state: torch.Tensor,
    prev_tokens: torch.Tensor,
    markov_w1_weight: torch.Tensor,
    static_proj_step: torch.Tensor,
    w_dyn: torch.Tensor,
    *,
    new_state: torch.Tensor | None = None,
    latent: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run `mega_markov_rnn_step`: fuses rnn_inputs + dynamic rnn_proj + exact BF16 rnn_gates."""
    lib = get_lib()
    if lib is None:
        raise RuntimeError("spark_megakernel_sm121.so is not loaded")

    st_c = state if state.is_contiguous() else state.contiguous()
    tok_c = prev_tokens if (prev_tokens.dtype == torch.int64 and prev_tokens.is_contiguous()) else prev_tokens.to(torch.int64).contiguous()
    w1_c = markov_w1_weight if markov_w1_weight.is_contiguous() else markov_w1_weight.contiguous()
    wd_c = w_dyn if w_dyn.is_contiguous() else w_dyn.contiguous()
    if static_proj_step.stride(1) != 1:
        static_proj_step = static_proj_step.contiguous()

    B, R = int(st_c.shape[0]), int(st_c.shape[1])
    stride_sp = int(static_proj_step.stride(0))
    device = st_c.device
    if new_state is None:
        new_state = torch.empty((B, R), dtype=torch.bfloat16, device=device)
    if latent is None:
        latent = torch.empty((B, R), dtype=torch.bfloat16, device=device)

    stream = int(torch.cuda.current_stream(device).cuda_stream)
    err = lib.mega_markov_rnn_step(
        int(st_c.data_ptr()),
        int(tok_c.data_ptr()),
        int(w1_c.data_ptr()),
        int(static_proj_step.data_ptr()),
        int(wd_c.data_ptr()),
        int(new_state.data_ptr()),
        int(latent.data_ptr()),
        B,
        R,
        stride_sp,
        stream,
    )
    if err != 0:
        raise RuntimeError(f"mega_markov_rnn_step failed with cudaError_t={err}")
    return new_state, latent


def markov_fold_logits(
    latent: torch.Tensor,
    fold_w: torch.Tensor,
    fold_bias: torch.Tensor,
    base_logits_step: torch.Tensor,
    *,
    fold_w_scale: torch.Tensor | None = None,
    softcap: float = 0.0,
    vocab_start: int = 0,
    vocab_limit: int = 0,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run `mega_markov_fold_logits`: fuses fold GEMM + base add + BF16 round + softcap + vocab_limit."""
    lib = get_lib()
    if lib is None:
        raise RuntimeError("spark_megakernel_sm121.so is not loaded")

    lat_c = latent if latent.is_contiguous() else latent.contiguous()
    fw_c = fold_w if fold_w.is_contiguous() else fold_w.contiguous()
    fb_c = fold_bias if fold_bias.is_contiguous() else fold_bias.contiguous()
    if base_logits_step.stride(1) != 1:
        base_logits_step = base_logits_step.contiguous()

    is_int8 = 1 if (fw_c.dtype == torch.int8) else 0
    if is_int8:
        if fold_w_scale is None:
            raise ValueError("fold_w_scale is required when fold_w is int8")
        fs_c = fold_w_scale if (fold_w_scale.dtype == torch.float32 and fold_w_scale.is_contiguous()) else fold_w_scale.to(torch.float32).contiguous()
        fs_ptr = int(fs_c.data_ptr())
    else:
        fs_ptr = 0

    B, R = int(lat_c.shape[0]), int(lat_c.shape[1])
    V_shard = int(fw_c.shape[0])
    stride_base = int(base_logits_step.stride(0))
    device = lat_c.device
    if out is None:
        out = torch.empty((B, V_shard), dtype=torch.bfloat16, device=device)

    stream = int(torch.cuda.current_stream(device).cuda_stream)
    err = lib.mega_markov_fold_logits(
        int(lat_c.data_ptr()),
        int(fw_c.data_ptr()),
        fs_ptr,
        int(fb_c.data_ptr()),
        int(base_logits_step.data_ptr()),
        int(out.data_ptr()),
        B,
        V_shard,
        R,
        stride_base,
        is_int8,
        float(softcap or 0.0),
        int(vocab_start),
        int(vocab_limit),
        stream,
    )
    if err != 0:
        raise RuntimeError(f"mega_markov_fold_logits failed with cudaError_t={err}")
    return out


def mega_draft_markov_block(
    *,
    markov_head,
    base_logits: torch.Tensor,
    anchor_tokens: torch.Tensor,
    draft_hidden: torch.Tensor | None,
    step_temperatures: torch.Tensor,
    noise,
    tp_sync,
    logits_out: torch.Tensor | None = None,
    greedy_draft: bool = False,
    sharded_accept: bool = False,
    _fallback=None,
    _step_logits_width=None,
    _sync_site=None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Drop-in replacement for `dspark_draft.draft_markov_block` using Phase-2 Markov megakernels."""

    def fallback(reason="guard"):
        _telem_once("markov", "FALLBACK", reason)
        if _fallback is None:
            raise RuntimeError("mega_draft_markov_block fallback requested without _fallback")
        return _fallback(
            markov_head=markov_head,
            base_logits=base_logits,
            anchor_tokens=anchor_tokens,
            draft_hidden=draft_hidden,
            step_temperatures=step_temperatures,
            noise=noise,
            tp_sync=tp_sync,
            logits_out=logits_out,
            greedy_draft=greedy_draft,
            sharded_accept=sharded_accept,
        )

    lib = get_lib()
    if (
        lib is None
        or draft_hidden is None
        or not isinstance(base_logits, torch.Tensor)
        or not base_logits.is_cuda
        or base_logits.dtype != torch.bfloat16
        or base_logits.dim() != 3
        or not isinstance(draft_hidden, torch.Tensor)
        or not draft_hidden.is_cuda
        or draft_hidden.dtype != torch.bfloat16
        or draft_hidden.dim() != 3
        or not hasattr(markov_head, "rnn_proj")
        or not hasattr(markov_head, "markov_w1")
        or getattr(markov_head, "_fold_weight", None) is None
        or getattr(markov_head, "_fold_bias", None) is None
    ):
        return fallback(f"entry base={getattr(base_logits, 'dtype', None)} dh={getattr(draft_hidden, 'dtype', None)} fw={getattr(markov_head, '_fold_weight', None) is not None}")

    step_dtype = markov_head.step_logits_dtype(base_logits.dtype)
    bs, gamma, V_shard = int(base_logits.shape[0]), int(base_logits.shape[1]), int(base_logits.shape[2])
    R = int(markov_head.markov_rank)
    H = int(markov_head.hidden_size)
    fw = markov_head._fold_weight
    fb = markov_head._fold_bias
    if (
        step_dtype != torch.bfloat16
        or bs <= 0
        or bs > MAX_DECODE_TOKENS
        or gamma <= 0
        or draft_hidden.shape != (bs, gamma, H)
        or fw.shape != (V_shard, R)
        or fb.shape != (V_shard,)
        or fw.dtype != torch.bfloat16
        or fb.dtype != torch.bfloat16
        or markov_head.markov_w1.weight.dtype != torch.bfloat16
        or markov_head.rnn_proj.weight.dtype != torch.bfloat16
        or (markov_head.rnn_proj.bias is not None and markov_head.rnn_proj.bias.dtype != torch.bfloat16)
    ):
        return fallback(f"dtypes step={step_dtype} fw={fw.dtype} fb={fb.dtype} w1={markov_head.markov_w1.weight.dtype} rnn={markov_head.rnn_proj.weight.dtype} bs={bs}")

    device = base_logits.device
    use_i8 = enabled("markov_i8")
    cache = markov_head.__dict__.get("_mega_markov_cache")
    need_prep = (
        cache is None
        or cache.get("w_ptr") != int(markov_head.rnn_proj.weight.data_ptr())
        or cache.get("fw_ptr") != int(fw.data_ptr())
        or (use_i8 and cache.get("fold_i8_codes") is None)
    )
    if need_prep:
        if _is_capturing(device):
            return fallback("need_prep_during_capture")
        cache = prepare_markov_head(markov_head, force_int8=use_i8)
        if cache is None:
            return fallback()

    import triton
    from sglang.kernels.ops.speculative.dspark.markov_sample import (
        _launch_partial,
        _markov_sample_finish_kernel,
    )

    if not greedy_draft and logits_out is None:
        if _step_logits_width is not None:
            width = _step_logits_width(markov_head, V_shard, sharded_accept)
        else:
            width = V_shard if (markov_head.vocab_shard is None or sharded_accept) else int(markov_head.vocab_size)
        logits_out = torch.empty((bs, gamma, width), dtype=step_dtype, device=device)

    rnn_state, f_rnn = markov_head.init_state(draft_hidden)
    if rnn_state.dtype != torch.bfloat16 or f_rnn.dtype != torch.bfloat16:
        return fallback()

    # Precompute static RNN projection ONCE across all gamma steps (-85 MB/step!).
    w_h = cache["W_h"]
    w_f = cache["W_f"]
    w_dyn = cache["W_dyn"]
    static_proj = (
        F.linear(draft_hidden, w_h)
        + F.linear(f_rnn, w_f, markov_head.rnn_proj.bias)[:, None, :]
    ).contiguous()

    if use_i8 and cache.get("fold_i8_codes") is not None:
        fold_w = cache["fold_i8_codes"]
        fold_scale = cache["fold_i8_scale"]
    else:
        fold_w = fw
        fold_scale = None

    shard = markov_head.vocab_shard
    vocab_start = 0 if shard is None else int(shard.start)
    gather = None if shard is None else shard.gather.gather_stacked
    gather_logits = None if (shard is None or sharded_accept) else shard.gather
    softcap = float(markov_head.step_softcap or 0.0)
    vocab_limit = (
        int(markov_head.step_vocab_limit)
        if markov_head.step_vocab_limit is not None
        else (vocab_start + V_shard)
    )
    w1_weight = markov_head.markov_w1.weight

    prev_tokens = anchor_tokens.long().contiguous()
    draft_tokens: list[torch.Tensor] = []

    _telem_once(
        "markov",
        "HIT",
        f"bs={bs} gamma={gamma} V={V_shard} i8={fold_scale is not None} gather_logits={gather_logits is not None} greedy={greedy_draft}",
    )
    for step in range(gamma):
        # 1. Fused Markov RNN step (1 launch instead of 3).
        rnn_state, latent = markov_rnn_step(
            rnn_state,
            prev_tokens,
            w1_weight,
            static_proj[:, step],
            w_dyn,
        )

        # 2. Fused fold logits + base add + softcap + vocab_limit (1 launch instead of addmm + Pass-1 partial).
        base_step = base_logits[:, step]
        step_logits_out = None if greedy_draft else logits_out[:, step]

        if gather_logits is not None and step_logits_out is not None:
            local = markov_fold_logits(
                latent,
                fold_w,
                fb,
                base_step,
                fold_w_scale=fold_scale,
                softcap=softcap,
                vocab_start=vocab_start,
                vocab_limit=vocab_limit,
            )
            full = gather_logits(local)[:, : step_logits_out.shape[1]]
            gathered = _launch_partial(
                full,
                None,
                width=full.shape[1],
                store=step_logits_out,
                temperatures=step_temperatures,
                key=noise.key,
                offset=noise.offset,
                step=step,
                step_dtype=step_dtype,
                has_sampled_rows=None,
            )
        else:
            direct_out = (
                step_logits_out
                if (
                    step_logits_out is not None
                    and step_logits_out.is_contiguous()
                    and step_logits_out.shape == (bs, V_shard)
                )
                else None
            )
            local = markov_fold_logits(
                latent,
                fold_w,
                fb,
                base_step,
                fold_w_scale=fold_scale,
                softcap=softcap,
                vocab_start=vocab_start,
                vocab_limit=vocab_limit,
                out=direct_out,
            )
            partial = _launch_partial(
                local,
                None,
                width=V_shard,
                store=None if direct_out is not None else step_logits_out,
                temperatures=step_temperatures,
                key=noise.key,
                offset=noise.offset,
                step=step,
                step_dtype=step_dtype,
                has_sampled_rows=None if step_logits_out is not None else False,
                vocab_start=vocab_start,
                softcap=None,
                vocab_limit=None,
            )
            gathered = partial if gather is None else gather(partial)

        parts = gathered.shape[1] // 2
        world = gathered.shape[0] // bs
        prev_tokens = torch.empty(bs, device=device, dtype=torch.int64)
        _markov_sample_finish_kernel[(bs,)](
            gathered,
            prev_tokens,
            bs,
            parts,
            world,
            triton.next_power_of_2(parts * world),
            num_warps=4,
        )
        if _sync_site is not None and tp_sync is not None:
            prev_tokens = tp_sync.sync(_sync_site, prev_tokens)
        draft_tokens.append(prev_tokens)

    if greedy_draft:
        return torch.stack(draft_tokens, dim=1), None
    noise.offset.add_(1)
    return torch.stack(draft_tokens, dim=1), logits_out


def _patch_dspark_draft_module(mod_draft) -> bool:
    if mod_draft is None or not hasattr(mod_draft, "draft_markov_block"):
        return False
    if getattr(mod_draft.draft_markov_block, "_mega_wrapped", False):
        return True

    stock_block = mod_draft.draft_markov_block
    step_width_fn = getattr(mod_draft, "step_logits_width", None)
    sync_site = getattr(getattr(mod_draft, "SpecTpSyncSite", None), "DSPARK_DRAFT", None)

    def wrapped_draft_markov_block(*args, **kwargs):
        if args:
            return stock_block(*args, **kwargs)
        return mega_draft_markov_block(
            **kwargs,
            _fallback=stock_block,
            _step_logits_width=step_width_fn,
            _sync_site=sync_site,
        )

    wrapped_draft_markov_block.__wrapped__ = stock_block
    wrapped_draft_markov_block._mega_wrapped = True
    mod_draft.draft_markov_block = wrapped_draft_markov_block

    # Also update dspark_draft_sampler if already imported (it imports draft_markov_block by value).
    sampler_mod = sys.modules.get("sglang.srt.speculative.dspark_components.dspark_draft_sampler")
    if sampler_mod is not None and hasattr(sampler_mod, "draft_markov_block"):
        sampler_mod.draft_markov_block = wrapped_draft_markov_block
    return True


def install_markov_draft(mod_draft) -> bool:
    """Patch `dspark_draft.draft_markov_block` (and `dspark_draft_sampler` if loaded)."""
    if not (enabled("markov") or enabled("markov_i8")):
        return False
    if get_lib() is None:
        return False
    ok = _patch_dspark_draft_module(mod_draft)
    if ok:
        _log.warning(
            "[megakernel] armed markov_head on dspark_draft.draft_markov_block (int8=%s, %s)",
            enabled("markov_i8"),
            _LIB_STATE["path"],
        )
    return ok


def install_markov_sampler(mod_sampler) -> bool:
    """Ensure `dspark_draft_sampler.draft_markov_block` points to the wrapped megakernel block."""
    if not (enabled("markov") or enabled("markov_i8")):
        return False
    if get_lib() is None:
        return False
    mod_draft = sys.modules.get("sglang.srt.speculative.dspark_components.dspark_draft")
    if mod_draft is not None:
        _patch_dspark_draft_module(mod_draft)
        if hasattr(mod_sampler, "draft_markov_block"):
            mod_sampler.draft_markov_block = mod_draft.draft_markov_block
            return True
    return False


def install_markov(mod_mtp, mod_draft=None) -> bool:
    """Install Markov head megakernels onto `inkling2_mtp` & `dspark_draft`."""
    if not (enabled("markov") or enabled("markov_i8")):
        return False
    if get_lib() is None:
        return False

    head_cls = getattr(mod_mtp, "Inkling2MTPHead", None)
    if head_cls is not None and not getattr(head_cls.refresh_fold, "_mega_wrapped", False):
        stock_refresh = head_cls.refresh_fold

        def refresh_fold(self, weight, multiplier):
            out = stock_refresh(self, weight, multiplier)
            if self.rnn_proj.weight.is_cuda:
                prepare_markov_head(self)
            return out

        refresh_fold.__wrapped__ = stock_refresh
        refresh_fold._mega_wrapped = True
        head_cls.refresh_fold = refresh_fold

    mtp_cls = getattr(mod_mtp, "Inkling2ForConditionalGenerationMTP", None)
    if mtp_cls is not None and not getattr(mtp_cls.load_weights, "_mega_markov_wrapped", False):
        stock_load = mtp_cls.load_weights

        def load_weights(self, weights):
            out = stock_load(self, weights)
            if getattr(self, "markov_head", None) is not None and self.markov_head.rnn_proj.weight.is_cuda:
                prepare_markov_head(self.markov_head)
            return out

        load_weights.__wrapped__ = stock_load
        load_weights._mega_markov_wrapped = True
        mtp_cls.load_weights = load_weights

    if mod_draft is None:
        mod_draft = sys.modules.get("sglang.srt.speculative.dspark_components.dspark_draft")
    if mod_draft is not None:
        _patch_dspark_draft_module(mod_draft)

    _log.warning(
        "[megakernel] armed markov on inkling2_mtp (draft_patched=%s, int8=%s, %s)",
        mod_draft is not None,
        enabled("markov_i8"),
        _LIB_STATE["path"],
    )
    return True


# ---------------------------------------------------------------------------
# Phase-2D: Batched 5-Layer Draft KV Injection Megakernels
# ---------------------------------------------------------------------------
def _pack_kv_ptrs8(ptrs: list[int]) -> MegaKvPtrs8:
    if len(ptrs) > MAX_DRAFT_KV_LAYERS:
        raise ValueError(f"Expected <= {MAX_DRAFT_KV_LAYERS} draft KV layers, got {len(ptrs)}")
    arr = (c_void_p * 8)(*ptrs)
    return MegaKvPtrs8(ptrs=arr)


def draft_kv_mix_norm(
    targets: torch.Tensor,
    alphas_fp32: torch.Tensor,
    norm_w: torch.Tensor,
    *,
    rms_eps: float = 1e-6,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run `mega_draft_kv_mix_norm`: targets [N, K_ctx, D] bf16 -> out_ctx [L, N, D] bf16."""
    lib = get_lib()
    if lib is None:
        raise RuntimeError("spark_megakernel_sm121.so is not loaded")

    t_c = targets if targets.is_contiguous() else targets.contiguous()
    a_c = alphas_fp32 if (alphas_fp32.dtype == torch.float32 and alphas_fp32.is_contiguous()) else alphas_fp32.to(torch.float32).contiguous()
    nw_c = norm_w if norm_w.is_contiguous() else norm_w.contiguous()

    N, K_ctx, D = int(t_c.shape[0]), int(t_c.shape[1]), int(t_c.shape[2])
    L = int(a_c.shape[0])
    device = t_c.device
    if out is None:
        out = torch.empty((L, N, D), dtype=torch.bfloat16, device=device)

    stream = int(torch.cuda.current_stream(device).cuda_stream)
    err = lib.mega_draft_kv_mix_norm(
        int(t_c.data_ptr()),
        int(a_c.data_ptr()),
        int(nw_c.data_ptr()),
        int(out.data_ptr()),
        L,
        N,
        K_ctx,
        D,
        float(rms_eps),
        stream,
    )
    if err != 0:
        raise RuntimeError(f"mega_draft_kv_mix_norm failed with cudaError_t={err}")
    return out


def draft_kv_rope_nvfp4_store(
    kv_all: torch.Tensor,
    k_norm_w: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    cache_loc: torch.Tensor,
    k_buf_ptrs: list[int],
    v_buf_ptrs: list[int],
    *,
    H_kv: int,
    D_head: int,
    full_to_swa_map: torch.Tensor | None = None,
    commit_lens: torch.Tensor | None = None,
    stride_verify: int = 0,
    is_swa_mask: int = 0,
    rms_eps: float = 1e-6,
) -> None:
    """Run `mega_draft_kv_rope_nvfp4_store`: fused k_norm_ctx + NeoX k_rope + NVFP4 encode & scatter."""
    lib = get_lib()
    if lib is None:
        raise RuntimeError("spark_megakernel_sm121.so is not loaded")

    kv_c = kv_all if kv_all.is_contiguous() else kv_all.contiguous()
    knw_c = k_norm_w if k_norm_w.is_contiguous() else k_norm_w.contiguous()
    cs_c = cos_sin_cache if (cos_sin_cache.dtype == torch.float32 and cos_sin_cache.is_contiguous()) else cos_sin_cache.to(torch.float32).contiguous()
    pos_c = positions if (positions.dtype == torch.int64 and positions.is_contiguous()) else positions.to(torch.int64).contiguous()
    loc_c = cache_loc if (cache_loc.dtype == torch.int64 and cache_loc.is_contiguous()) else cache_loc.to(torch.int64).contiguous()

    swa_ptr = 0
    if is_swa_mask != 0:
        if full_to_swa_map is None:
            raise ValueError("full_to_swa_map is required when is_swa_mask != 0")
        swa_c = full_to_swa_map if (full_to_swa_map.dtype == torch.int64 and full_to_swa_map.is_contiguous()) else full_to_swa_map.to(torch.int64).contiguous()
        swa_ptr = int(swa_c.data_ptr())

    commit_ptr = 0
    if commit_lens is not None:
        cm_c = commit_lens if (commit_lens.dtype == torch.int32 and commit_lens.is_contiguous()) else commit_lens.to(torch.int32).contiguous()
        commit_ptr = int(cm_c.data_ptr())

    L, N = int(kv_c.shape[0]), int(kv_c.shape[1])
    device = kv_c.device
    stream = int(torch.cuda.current_stream(device).cuda_stream)

    err = lib.mega_draft_kv_rope_nvfp4_store(
        int(kv_c.data_ptr()),
        int(knw_c.data_ptr()),
        int(cs_c.data_ptr()),
        int(pos_c.data_ptr()),
        int(loc_c.data_ptr()),
        swa_ptr,
        commit_ptr,
        _pack_kv_ptrs8(k_buf_ptrs),
        _pack_kv_ptrs8(v_buf_ptrs),
        L,
        N,
        int(H_kv),
        int(D_head),
        int(stride_verify),
        int(is_swa_mask),
        float(rms_eps),
        stream,
    )
    if err != 0:
        raise RuntimeError(f"mega_draft_kv_rope_nvfp4_store failed with cudaError_t={err}")


def _draft_kv_cache_key(mtp_model) -> tuple:
    fuse = mtp_model._fuse_alpha
    fuse_sig = (int(fuse.data_ptr()), getattr(fuse, "_version", 0)) if fuse is not None else (0, 0)
    i8_sigs = tuple(
        id(layer.self_attn.kv_proj_ctx.__dict__.get("_i8"))
        for layer in mtp_model.layers
    )
    return (fuse_sig, i8_sigs)


def prepare_draft_kv_cache(mtp_model) -> dict[str, object] | None:
    """Lazily stack per-layer Draft KV weights/norms/alphas once outside CUDA graph capture."""
    layers = mtp_model.layers
    L = len(layers)
    if L <= 0 or L > MAX_DRAFT_KV_LAYERS or mtp_model._fuse_alpha is None:
        return None

    key = _draft_kv_cache_key(mtp_model)
    cached = mtp_model.__dict__.get("_mega_draft_kv_cache")
    if cached is not None and cached.get("key") == key:
        return cached

    a0 = layers[0].self_attn
    H_kv = int(a0.num_kv_heads)
    D_head = int(a0.head_dim)
    kv_size = int(a0.kv_size)
    if kv_size != H_kv * D_head:
        return None
    kv_width = 2 * kv_size
    dflare_eps = _norm_eps(layers[0].dflare_norm)
    k_norm_eps = _norm_eps(a0.k_norm_ctx)

    rotary0 = getattr(a0, "rotary_emb", None)
    cs0 = getattr(rotary0, "cos_sin_cache", None)
    if (
        rotary0 is None
        or cs0 is None
        or not cs0.is_cuda
        or not getattr(rotary0, "is_neox_style", False)
        or getattr(rotary0, "rotary_dim", None) != D_head
        or cs0.dim() != 2
        or cs0.shape[1] != D_head
    ):
        return None

    for layer in layers:
        attn = layer.self_attn
        if (
            int(attn.num_kv_heads) != H_kv
            or int(attn.head_dim) != D_head
            or int(attn.kv_size) != kv_size
            or _norm_eps(layer.dflare_norm) != dflare_eps
            or _norm_eps(attn.k_norm_ctx) != k_norm_eps
            or getattr(attn.kv_proj_ctx, "bias", None) is not None
        ):
            return None
        rot = getattr(attn, "rotary_emb", None)
        cs = getattr(rot, "cos_sin_cache", None)
        if rot is None or cs is None or cs.data_ptr() != cs0.data_ptr():
            return None

    with torch.no_grad():
        alphas_fp32 = mtp_model._fuse_alpha[:L].to(torch.float32).contiguous()
        dflare_norm_w = torch.stack(
            [layer.dflare_norm.weight.to(torch.bfloat16) for layer in layers], dim=0
        ).contiguous()
        k_norm_w = torch.stack(
            [layer.self_attn.k_norm_ctx.weight.to(torch.bfloat16) for layer in layers], dim=0
        ).contiguous()
        cos_sin_f32 = cs0 if (cs0.dtype == torch.float32 and cs0.is_contiguous()) else cs0.to(torch.float32).contiguous()

        i8_objs = [layer.self_attn.kv_proj_ctx.__dict__.get("_i8") for layer in layers]
        dense_i8 = _get_optional_module("dense_i8")
        if (
            dense_i8 is not None
            and all(q is not None and hasattr(q, "codes") and hasattr(q, "scale") for q in i8_objs)
            and all(q.codes.shape[0] == kv_width and q.codes.is_cuda for q in i8_objs)
        ):
            codes = torch.cat([q.codes for q in i8_objs], dim=0).contiguous()
            scale = torch.cat([q.scale for q in i8_objs], dim=0).contiguous()
            stacked_q = dense_i8.Int8(codes, scale)
            stacked_q.by_source = dense_i8.block_table(
                [(i * kv_width, (i + 1) * kv_width, i) for i in range(L)], codes.device
            )
            proj_kind = "i8"
            proj_data = stacked_q
        else:
            if any(
                getattr(layer.self_attn.kv_proj_ctx, "weight", None) is None
                or not layer.self_attn.kv_proj_ctx.weight.is_cuda
                or layer.self_attn.kv_proj_ctx.weight.shape[0] != kv_width
                for layer in layers
            ):
                return None
            w_kv_t = torch.stack(
                [layer.self_attn.kv_proj_ctx.weight.to(torch.bfloat16).T for layer in layers],
                dim=0,
            ).contiguous()
            proj_kind = "bf16"
            proj_data = w_kv_t

    cached = {
        "key": key,
        "L": L,
        "H_kv": H_kv,
        "D_head": D_head,
        "kv_width": kv_width,
        "dflare_eps": dflare_eps,
        "k_norm_eps": k_norm_eps,
        "alphas_fp32": alphas_fp32,
        "dflare_norm_w": dflare_norm_w,
        "k_norm_w": k_norm_w,
        "cos_sin_f32": cos_sin_f32,
        "proj_kind": proj_kind,
        "proj_data": proj_data,
    }
    mtp_model._mega_draft_kv_cache = cached
    return cached


def _unit_kv_scale(scale) -> bool:
    return scale is None or (isinstance(scale, (int, float)) and float(scale) == 1.0)


def install_draft_kv(mod_mtp) -> bool:
    """Install batched 5-layer Draft KV megakernels onto `Inkling2ForConditionalGenerationMTP.write_target_hidden_kv`."""
    if not enabled("draft_kv"):
        return False
    if get_lib() is None:
        return False
    cls = mod_mtp.Inkling2ForConditionalGenerationMTP
    if getattr(cls.write_target_hidden_kv, "_mega_wrapped", False):
        return True

    stock = cls.write_target_hidden_kv

    def write_target_hidden_kv(
        self,
        *,
        target_hidden,
        pool,
        positions,
        cache_loc,
        cache_loc_2d=None,
        commit_lens=None,
        target_hidden_is_projected=False,
        swa_loc=None,
    ):
        def fallback(reason="guard"):
            _telem_once("draft_kv", "FALLBACK", reason)
            return stock(
                self,
                target_hidden=target_hidden,
                pool=pool,
                positions=positions,
                cache_loc=cache_loc,
                cache_loc_2d=cache_loc_2d,
                commit_lens=commit_lens,
                target_hidden_is_projected=target_hidden_is_projected,
                swa_loc=swa_loc,
            )

        lib = get_lib()
        nvfp4_kv = _get_optional_module("nvfp4_kv")
        if (
            lib is None
            or nvfp4_kv is None
            or target_hidden_is_projected
            or not isinstance(target_hidden, torch.Tensor)
            or not target_hidden.is_cuda
            or target_hidden.dtype != torch.bfloat16
            or self._fuse_alpha is None
        ):
            return fallback(f"entry nvfp4={nvfp4_kv is not None} alpha={self._fuse_alpha is not None} dt={getattr(target_hidden, 'dtype', None)}")

        N = int(target_hidden.shape[0])
        L = len(self.layers)
        if N <= 0 or N > MAX_DECODE_TOKENS or L <= 0 or L > MAX_DRAFT_KV_LAYERS:
            return fallback()

        # Check all layers use NVFP4 KV pools with block=16 and k_mean=None.
        layers_map = getattr(pool, "layers_mapping", None)
        k_ptrs: list[int] = []
        v_ptrs: list[int] = []
        is_swa_mask = 0
        for i, layer in enumerate(self.layers):
            attn = layer.self_attn
            rad = attn.attn
            if not (_unit_kv_scale(rad.k_scale) and _unit_kv_scale(rad.v_scale)):
                return fallback()
            lid = rad.layer_id
            k_view = pool.get_key_buffer(lid)
            v_view = pool.get_value_buffer(lid)
            if (
                not nvfp4_kv.is_packed(k_view)
                or not nvfp4_kv.is_packed(v_view)
                or nvfp4_kv.block_of(k_view) != 16
                or nvfp4_kv.block_of(v_view) != 16
                or nvfp4_kv.mean_of(k_view) is not None
                or int(k_view.shape[1]) != int(attn.num_kv_heads)
                or int(k_view.shape[2]) != int(attn.head_dim)
            ):
                return fallback(f"kv_view packed={nvfp4_kv.is_packed(k_view)} blk={nvfp4_kv.block_of(k_view) if nvfp4_kv.is_packed(k_view) else -1} shape={tuple(k_view.shape)} mean={nvfp4_kv.mean_of(k_view) is not None}")
            k_ptrs.append(int(k_view.data_ptr()))
            v_ptrs.append(int(v_view.data_ptr()))
            if layers_map is not None and lid in layers_map and layers_map[lid][1]:
                is_swa_mask |= 1 << i

        full_to_swa_map = getattr(pool, "full_to_swa_index_mapping", None) if is_swa_mask != 0 else None
        if is_swa_mask != 0 and (
            full_to_swa_map is None
            or not full_to_swa_map.is_cuda
            or full_to_swa_map.dtype != torch.int64
            or not full_to_swa_map.is_contiguous()
        ):
            return fallback(f"swa_map={None if full_to_swa_map is None else (full_to_swa_map.dtype, full_to_swa_map.is_contiguous())}")

        if cache_loc_2d is not None and commit_lens is not None:
            stride_verify = int(cache_loc_2d.shape[1])
            loc_flat = cache_loc_2d.reshape(-1)
            cm = commit_lens
            if loc_flat.shape[0] != N or cm.shape[0] != cache_loc_2d.shape[0]:
                return fallback()
        else:
            stride_verify = 0
            loc_flat = cache_loc.reshape(-1)
            cm = None
            if loc_flat.shape[0] != N:
                return fallback()

        pos_flat = positions.reshape(-1)
        if pos_flat.shape[0] != N:
            return fallback()

        # Lazily stack per-layer weights outside CUDA graph capture.
        key = _draft_kv_cache_key(self)
        cached = self.__dict__.get("_mega_draft_kv_cache")
        if cached is None or cached.get("key") != key:
            if _is_capturing(target_hidden.device):
                return fallback("need_prep_during_capture")
            cached = prepare_draft_kv_cache(self)
            if cached is None:
                return fallback("prepare_draft_kv_cache_returned_None")

        D = int(self.config.hidden_size)
        K_ctx = int(self.num_context_features)
        targets = target_hidden.view(N, K_ctx, D)

        _telem_once("draft_kv", "HIT", f"N={N} L={L} proj={cached['proj_kind']} swa_mask={bin(is_swa_mask)} stride={stride_verify}")
        # 1. Batched mix_rmsnorm across all L layers (1 launch, reads targets once instead of 5x).
        out_ctx = draft_kv_mix_norm(
            targets,
            cached["alphas_fp32"],
            cached["dflare_norm_w"],
            rms_eps=cached["dflare_eps"],
        )

        # 2. Batched kv_proj_ctx across all L layers (1 launch).
        kv_width = int(cached["kv_width"])
        if cached["proj_kind"] == "i8":
            dense_i8 = _get_optional_module("dense_i8")
            stacked_q = cached["proj_data"]
            kv_flat = dense_i8.linear_i8(
                out_ctx.view(L * N, D),
                stacked_q,
                table=stacked_q.by_source,
                rows=N,
            )
            kv_all = kv_flat.view(N, L, kv_width).transpose(0, 1).contiguous()
        else:
            kv_all = torch.bmm(out_ctx, cached["proj_data"])

        # 3. Fused k_norm_ctx + NeoX k_rope (no dummy_q!) + NVFP4 encode & scatter across all L layers (1 launch).
        draft_kv_rope_nvfp4_store(
            kv_all,
            cached["k_norm_w"],
            cached["cos_sin_f32"],
            pos_flat,
            loc_flat,
            k_ptrs,
            v_ptrs,
            H_kv=int(cached["H_kv"]),
            D_head=int(cached["D_head"]),
            full_to_swa_map=full_to_swa_map,
            commit_lens=cm,
            stride_verify=stride_verify,
            is_swa_mask=is_swa_mask,
            rms_eps=cached["k_norm_eps"],
        )

    write_target_hidden_kv.__wrapped__ = stock
    write_target_hidden_kv._mega_wrapped = True
    cls.write_target_hidden_kv = write_target_hidden_kv
    _log.warning("[megakernel] armed draft_kv on Inkling2ForConditionalGenerationMTP.write_target_hidden_kv (%s)", _LIB_STATE["path"])
    return True


# ---------------------------------------------------------------------------
# 5. SGLang / Patch Module Installers (matching sitecustomize.py conventions)
# ---------------------------------------------------------------------------
def install_fi_moe(mod) -> bool:
    """Install NVFP4 MoE megakernel onto `fi_moe` module."""
    if not enabled("nvfp4"):
        return False
    if get_lib() is None:
        return False
    if getattr(mod.experts_forward, "_mega_wrapped", False):
        mod.experts_forward._mega_fused_ar = enabled("roce_ar")
        return True

    stock = mod.experts_forward

    def experts_forward(*args, **kwargs):
        return nvfp4_experts_forward(*args, _fallback=stock, **kwargs)

    experts_forward.__wrapped__ = stock
    experts_forward._mega_wrapped = True
    experts_forward._mega_fused_ar = enabled("roce_ar")
    mod.experts_forward = experts_forward
    _log.warning(
        "[megakernel] armed nvfp4_moe on fi_moe.experts_forward (roce_ar=%s, %s)",
        enabled("roce_ar"),
        _LIB_STATE["path"],
    )
    return True


def install_fi_mxfp8(mod) -> bool:
    """Install MXFP8 MoE megakernel onto `fi_mxfp8` module."""
    if not enabled("mxfp8"):
        return False
    if get_lib() is None:
        return False
    if getattr(mod.experts_forward, "_mega_wrapped", False):
        mod.experts_forward._mega_fused_ar = enabled("roce_ar")
        return True

    stock = mod.experts_forward

    def experts_forward(*args, **kwargs):
        return mxfp8_experts_forward(*args, _fallback=stock, **kwargs)

    experts_forward.__wrapped__ = stock
    experts_forward._mega_wrapped = True
    experts_forward._mega_fused_ar = enabled("roce_ar")
    mod.experts_forward = experts_forward
    _log.warning(
        "[megakernel] armed mxfp8_moe on fi_mxfp8.experts_forward (roce_ar=%s, %s)",
        enabled("roce_ar"),
        _LIB_STATE["path"],
    )
    return True


def install_dense_p12(mod) -> bool:
    """Install P12 dense linear megakernel onto `dense_p12` module (with load-time metadata pre-caching)."""
    if not enabled("p12"):
        return False
    if get_lib() is None:
        return False
    if getattr(mod.linear_p12, "_mega_wrapped", False):
        return True

    stock_linear = mod.linear_p12

    def wrapped_linear_p12(*args, **kwargs):
        return linear_p12(*args, _fallback=stock_linear, **kwargs)

    wrapped_linear_p12.__wrapped__ = stock_linear
    wrapped_linear_p12._mega_wrapped = True
    mod.linear_p12 = wrapped_linear_p12

    # Eagerly pre-cache count_i32 and source_ranges outside any CUDA graph capture.
    if hasattr(mod, "pack") and not getattr(mod.pack, "_mega_wrapped", False):
        stock_pack = mod.pack

        def wrapped_pack(*args, **kwargs):
            q = stock_pack(*args, **kwargs)
            if q.a.is_cuda:
                prepare_p12(q)
            return q

        wrapped_pack.__wrapped__ = stock_pack
        wrapped_pack._mega_wrapped = True
        mod.pack = wrapped_pack

    if hasattr(mod, "P12") and not getattr(mod.P12.set_sources, "_mega_wrapped", False):
        stock_set_sources = mod.P12.set_sources

        def wrapped_set_sources(self, ranges):
            stock_set_sources(self, ranges)
            if self.a.is_cuda:
                prepare_p12(self, ranges=ranges)

        wrapped_set_sources.__wrapped__ = stock_set_sources
        wrapped_set_sources._mega_wrapped = True
        mod.P12.set_sources = wrapped_set_sources

    def _wrap_lm_head(target_mod):
        cls = getattr(target_mod, "Inkling2LogitsProcessor", None)
        if cls is None or getattr(cls._compute_lm_head, "_mega_wrapped", False):
            return
        stock_head = cls._compute_lm_head
        plain = ("NoneType",) + getattr(mod, "_PLAIN_HEAD_METHODS", ())

        def _compute_lm_head(self, hidden_states, lm_head, embedding_bias=None, *, out=None):
            q = lm_head.__dict__.get("_p12_head")
            if q is None or not getattr(self, "shard_softcap", 0):
                return stock_head(self, hidden_states, lm_head, embedding_bias, out=out)
            method = type(getattr(lm_head, "quant_method", None)).__name__
            why = (
                "a LoRA head"
                if hasattr(lm_head, "set_lora")
                else (f"quantization method {method}" if method not in plain else None)
            )
            if not mod._take("target unembedding", hidden_states, embedding_bias, why):
                return stock_head(self, hidden_states, lm_head, embedding_bias, out=out)
            fp32 = self.use_fp32_lm_head or getattr(self, "use_fp32_lm_head_output", False)
            dtype = torch.float32 if fp32 else hidden_states.dtype
            if out is not None and (out.shape != (hidden_states.shape[0], q.a.shape[0]) or out.dtype != dtype):
                out = None
            return linear_p12(
                hidden_states,
                q,
                out=out,
                out_dtype=dtype,
                softcap=float(self.shard_softcap),
                _fallback=stock_linear,
            )

        _compute_lm_head.__wrapped__ = stock_head
        _compute_lm_head._mega_wrapped = True
        cls._compute_lm_head = _compute_lm_head

    # Fuse lm_head shard_softcap directly into mega_p12_linear when install_target runs (or if already ran).
    if hasattr(mod, "install_target") and not getattr(mod.install_target, "_mega_wrapped", False):
        stock_install_target = mod.install_target

        def wrapped_install_target(target_mod):
            stock_install_target(target_mod)
            _wrap_lm_head(target_mod)

        wrapped_install_target.__wrapped__ = stock_install_target
        wrapped_install_target._mega_wrapped = True
        mod.install_target = wrapped_install_target

    loaded_target = sys.modules.get("sglang.srt.models.inkling2")
    if loaded_target is not None:
        _wrap_lm_head(loaded_target)

    _log.warning("[megakernel] armed p12_linear on dense_p12 (%s)", _LIB_STATE["path"])
    return True


def install_gate(mod) -> bool:
    """Install fused router top-k megakernel onto `inkling2_moe.Inkling2Gate`."""
    if not enabled("router"):
        return False
    if get_lib() is None:
        return False
    cls = mod.Inkling2Gate
    if getattr(cls.forward, "_mega_wrapped", False):
        return True

    stock = cls.forward

    def forward(self, x):
        return router_forward(self, x, _fallback=stock)

    forward.__wrapped__ = stock
    forward._mega_wrapped = True
    cls.forward = forward
    _log.warning("[megakernel] armed router_topk on Inkling2Gate.forward (%s)", _LIB_STATE["path"])
    return True
