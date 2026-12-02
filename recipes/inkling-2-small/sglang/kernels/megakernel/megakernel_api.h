#pragma once
#include <stdint.h>
#include <cuda_runtime.h>

#ifdef __cplusplus
extern "C" {
#endif

// Inkling-2-Small SM121 (GB10) Megakernel Suite C ABI (Phase 1 + Phase 2)
// All functions are 100% CUDA-graph capturable (zero host syncs, fixed grids, preallocated workspaces).
// Returns 0 on success, non-zero cudaError_t on failure.

// ---- Inline b12x RoCEnante One-Shot All-Reduce Descriptor ----
// Wire-exact match to flashinfer/experimental/b12x/comm/roce/_oneshot_cute.py & patches/roce_live.py.
// Passed by pointer (nullptr = disabled, preserve non-AR behavior).
typedef struct {
    int64_t recv_base;
    int64_t flag_base;
    int64_t send_base;
    int64_t ctrl_base;
    int64_t slot_bytes;
    int64_t epoch_ptr;
    int64_t poison_ptr;
    const int32_t* live_table; // nullptr = full-row AR, non-null = roce_live compact AR
    uint32_t spin_limit;
    int32_t world_size;
    int32_t rank;
    int32_t rail_count;
    int32_t slots;             // rt._layout.slots (2)
    int32_t flag_stride;       // rt._layout.flag_stride (128)
} MegaRoceArParams;

// Query required workspace bytes.
size_t mega_nvfp4_moe_workspace_bytes(int max_tokens, int top_k, int num_local, int hidden, int inter);
size_t mega_mxfp8_moe_workspace_bytes(int max_tokens, int top_k, int num_local, int hidden, int inter);
size_t mega_router_workspace_bytes(int max_tokens, int num_experts);
size_t mega_layer_glue_workspace_bytes(int max_tokens, int max_n_q, int max_sources);

// 1. NVFP4 MoE Megakernel — Phase 1
int mega_nvfp4_moe_phase1(
    const void* x_bf16,           // [tokens, hidden] bf16
    const int32_t* ids,           // [tokens, top_k] int32
    const float* weights,         // [tokens, top_k] fp32
    const int32_t* live_table,    // optional [2 + tokens] int32
    const uint8_t* w13_weight,    // [num_local, 2*inter, hidden/2] uint8
    const uint8_t* w13_plain_sf,  // optional plain 128x4 scales
    const uint8_t* w13_bases,     // optional CSF bases [num_local, w13_groups]
    const uint8_t* w13_codes,     // optional CSF codes [num_local, w13_groups, 16]
    const uint8_t* w13_raw,       // optional CSF raw [R, 32]
    const float* w13_amax,        // [num_local] fp32
    const float* w13_denom,       // [1] fp32
    float* parts,                 // [world, tokens * top_k] fp32
    void* workspace,
    int tokens, int top_k, int start, int num_local,
    int hidden, int inter,
    int w13_k4_total, int w13_groups, int w13_n_pad,
    float gate_cap, float up_cap,
    int rank, int world,
    cudaStream_t stream);

// 2. NVFP4 MoE Megakernel — Phase 2 (with optional inline b12x RoCE one-shot all-reduce!)
int mega_nvfp4_moe_phase2(
    const float* parts,           // [world, tokens * top_k] fp32
    const uint8_t* w2_weight,     // [num_local, hidden, inter/2] uint8
    const uint8_t* w2_plain_sf,   // optional plain 128x4 scales
    const uint8_t* w2_bases,      // optional CSF bases
    const uint8_t* w2_codes,      // optional CSF codes
    const uint8_t* w2_raw,        // optional CSF raw
    const float* w2_amax,         // [num_local] fp32
    const float* w2_denom,        // [1] fp32
    float* y_fp32,                // [tokens, hidden] fp32 output
    void* workspace,
    int tokens, int top_k, int num_local,
    int hidden, int inter,
    int w2_k4_total, int w2_groups, int w2_n_pad,
    int world,
    const MegaRoceArParams* roce_ar, // optional: inline RoCE AR right after deterministic combine!
    cudaStream_t stream);

// 3. MXFP8 MoE Megakernel — Single-Phase Full-Layer Persistent Kernel (with optional inline b12x RoCE AR!)
int mega_mxfp8_moe_fused(
    const void* x_bf16,           // [tokens, hidden] bf16
    const int32_t* ids,           // [tokens, top_k] int32
    const float* weights,         // [tokens, top_k] fp32
    const int32_t* live_table,    // optional [2 + tokens] int32
    const uint8_t* w13_weight,    // [num_local, 2*inter, hidden] e4m3fn
    const int32_t* s13_kmajor,    // [num_local, w13_words, 2*inter] int32
    const uint8_t* w2_weight,     // [num_local, hidden, inter] e4m3fn
    const int32_t* s2_kmajor,     // [num_local, w2_words, hidden] int32
    float* y_fp32,                // [tokens, hidden] fp32
    void* workspace,
    int tokens, int top_k, int start, int num_local,
    int hidden, int inter,
    float gate_cap, float up_cap,
    const MegaRoceArParams* roce_ar, // optional: inline RoCE AR right after deterministic combine!
    cudaStream_t stream);

// 4. P12 Dense Linear Megakernel
int mega_p12_linear(
    const void* x_bf16,
    const uint8_t* a,
    const uint8_t* e,
    const int32_t* base,
    const int32_t* ecol,
    const float* eval,
    const int32_t* count,
    const int32_t* live_table,
    const int32_t* row_src_map,
    const int32_t* source_ranges,
    int num_ranges,
    void* out,
    int rows, int N, int K,
    int stride_x, int stride_xs, int max_slots,
    int out_fp32, float softcap,
    cudaStream_t stream);

// 5. Fused Cooperative Router GEMV + Sigmoid/Bias Top-8 + Exact LogSigmoid Renorm + Dead-Row Masking
int mega_router_topk(
    const void* x_bf16,
    const void* w_bf16,
    const float* bias,
    const int32_t* live_table,
    const int32_t* anchor_src,
    int32_t* out_ids,
    float* out_weights,
    void* workspace,
    int tokens, int num_experts, int hidden,
    float route_scale,
    cudaStream_t stream);

// ---- Phase 2: Per-Layer Glue Megakernels (Fusions 1A & 2 — 208 launches/step eliminated!) ----
// Static W=4 depthwise sconv + AttnRes (normalize_values=True, N<=9) + RMSNorm (N_Q=1 or 3).
// Source pointer table `src_ptrs` is passed by value inside a small POD struct (zero device allocs!).
typedef struct {
    const void* ptrs[9]; // BF16 [tokens, D] pointers for blocks[0..N-1] (last slot overridden if fused)
} MegaSrcPtrs9;

typedef struct {
    const void* ptrs[3]; // BF16 [D] norm weights for q = 0..N_Q-1
} MegaNormPtrs3;

// 6. Post-Attn Glue (Fusion 1A): attn_sconv + attn_res(mlp_input) + mlp_norm (3 launches -> 1!)
//    Computes attn_conv_out [T, D] bf16 (written to GMEM for later mlp_sconv epilogue), updates sconv
//    cache (decode) or verify window (verify), runs AttnRes over [blocks..., partial (+ attn_conv)]
//    with 1 query, and writes mlp_norm_out [T, D] bf16.
//    is_boundary: 1 if layer_id % 6 == 0 (no partial_addend; source N-1 = attn_conv),
//                 0 otherwise (source N-1 = fp32(partial) + fp32(attn_conv)).
int mega_post_attn_glue(
    const void* attn_in_bf16,       // [T, D] bf16 (output of attention all-reduce)
    const void* sconv_w_bf16,       // [D, 4] bf16 (static sconv weight)
    void* conv_cache_bf16,          // [pool_slots, 3, D] bf16
    void* verify_window_bf16,       // optional: [B_cap+1, draft, 3, D] strided bf16 (nullptr in decode)
    const int64_t* safe_idx,        // [B] int64
    const uint8_t* cache_mask,      // [B] bool/uint8
    const int64_t* cu_seqlens,      // optional [B+1] int64 (verify only)
    const int32_t* seq_idx,         // optional [T] int32 (verify only)
    const uint8_t* track_mask,      // optional [B] bool/uint8 (decode prefix-cache tracking)
    const int64_t* track_indices,   // optional [B] int64
    MegaSrcPtrs9 src_ptrs,          // [0..num_sources-1]: blocks..., and partial in slot num_sources-1 (when !is_boundary)
    int num_sources,                // N in [2..9] (total sources including last)
    int is_boundary,                // 1 if layer_id % 6 == 0 else 0
    const float* attn_res_q_fp32,   // [1, D] fp32 (already scaled by D^-0.5)
    const void* mlp_norm_w_bf16,    // [D] bf16
    void* attn_conv_out_bf16,       // [T, D] bf16 output (saved for mlp_sconv epilogue)
    void* mlp_norm_out_bf16,        // [T, D] bf16 output (feeds router & MoE)
    void* workspace,
    int tokens, int batch_size, int D,
    int64_t swb, int64_t swt, int64_t sww, // verify window strides (in elements)
    int is_decode, int write_window,
    float sconv_scale, float rms_eps,
    cudaStream_t stream);

// 7. Post-MoE Glue (Fusion 2): routed_sconv_epilogue(l) + attn_res(attn_input, l+1) + attn_norm(1 or 3)
//    Replaces 3 launches (local/final) or 5 launches (global) with 1 single kernel!
//    mlp_is_fp32: 1 if mlp_in is fp32 (T<=32 routed path, TX=float), 0 if bf16 (T>32 path, TX=bf16).
//    n_q: 1 (next layer local or final norm) or 3 (next layer global -> writes contiguous [3, T, D] bf16).
int mega_post_moe_glue(
    const void* mlp_in,             // [T, D] fp32 (if mlp_is_fp32) or bf16
    int mlp_is_fp32,
    const void* attn_conv_bf16,     // [T, D] bf16
    const void* old_partial_bf16,   // [T, D] bf16 (used when !is_boundary)
    const void* sconv_w_bf16,       // [D, 4] bf16
    void* conv_cache_bf16,          // [pool_slots, 3, D] bf16
    void* verify_window_bf16,       // optional verify window
    const int64_t* safe_idx,        // [B] int64
    const uint8_t* cache_mask,      // [B] uint8
    const int64_t* cu_seqlens,      // optional [B+1] int64
    const int32_t* seq_idx,         // optional [T] int32
    const uint8_t* track_mask,      // optional [B] uint8
    const int64_t* track_indices,   // optional [B] int64
    MegaSrcPtrs9 block_ptrs,        // [0..num_blocks-1]: historical blocks (AFTER appending old_partial if is_boundary!)
    int num_blocks,                 // blocks count; total AttnRes sources = num_blocks + 1 (last is new_partial)
    int is_boundary,                // 1 if layer_id % 6 == 0 (EPILOGUE=2: attn + acc), 0 (EPILOGUE=1: old_partial + attn + acc)
    const float* next_res_q_fp32,   // [n_q, D] fp32 (already scaled by D^-0.5)
    MegaNormPtrs3 next_norm_w_bf16, // [0..n_q-1] bf16 [D]
    int n_q,                        // 1 or 3
    void* new_partial_out_bf16,     // [T, D] bf16 output (stored to state.partial)
    void* next_norm_out_bf16,       // [n_q, T, D] bf16 contiguous output
    void* workspace,
    int tokens, int batch_size, int D,
    int64_t swb, int64_t swt, int64_t sww,
    int is_decode, int write_window,
    float sconv_scale, float rms_eps,
    cudaStream_t stream);

// ---- Phase 2: DSPARK Markov Head & Draft KV Megakernels ----

// 8. Fused Markov RNN Step (replaces rnn_inputs + rnn_proj + rnn_gates using precomputed static_proj!)
//    static_proj_step: [B, 3*R] bf16 (precomputed once before 7-step loop from draft_hidden[:, s] + f_rnn + bias).
//    w_dyn_bf16: [3*R, 2*R] bf16 (columns [0:512] of rnn_proj.weight — only 786 KB, L2-resident!).
//    Computes exact BF16-rounded gate/cand/out RNN update -> (new_state [B, R], latent [B, R]).
int mega_markov_rnn_step(
    const void* state_bf16,         // [B, R] bf16
    const int64_t* prev_tokens,     // [B] int64
    const void* markov_w1_bf16,     // [V_pad, R] bf16
    const void* static_proj_bf16,   // [B, 3*R] bf16 (stride = stride_sp along B)
    const void* w_dyn_bf16,         // [3*R, 2*R] bf16 contiguous
    void* new_state_bf16,           // [B, R] bf16
    void* latent_bf16,              // [B, R] bf16
    int B, int R, int stride_sp,
    cudaStream_t stream);

// 9. Fused Markov Folded Logits + Base Add + Softcap + Vocab Limit (replaces addmm + Pass-1 partial kernel!)
//    Supports BOTH exact BF16 fold_w (is_int8=0) AND per-row INT8 fold_w (is_int8=1, cuts 90 MB/step!).
int mega_markov_fold_logits(
    const void* latent_bf16,        // [B, R] bf16
    const void* fold_w,             // [V_shard, R] bf16 (is_int8=0) or int8 (is_int8=1)
    const float* fold_w_scale,      // optional [V_shard] fp32 (when is_int8=1)
    const void* fold_bias_bf16,     // [V_shard] bf16
    const void* base_logits_bf16,   // [B, V_shard] bf16 (stride = stride_base along B)
    void* out_local_bf16,           // [B, V_shard] bf16
    int B, int V_shard, int R,
    int stride_base, int is_int8,
    float softcap, int vocab_start, int vocab_limit,
    cudaStream_t stream);

// 10. Batched 5-Layer Draft KV Injection — Part A: Batched mix_rmsnorm (reads targets ONCE instead of 5x!)
//     targets: [N, K_ctx, D] bf16, alphas: [L, K_ctx] fp32, norm_w: [L, D] bf16 -> out_ctx: [L, N, D] bf16.
int mega_draft_kv_mix_norm(
    const void* targets_bf16,       // [N, K_ctx, D] bf16
    const float* alphas_fp32,       // [L, K_ctx] fp32
    const void* norm_w_bf16,        // [L, D] bf16
    void* out_ctx_bf16,             // [L, N, D] bf16
    int L, int N, int K_ctx, int D, float rms_eps,
    cudaStream_t stream);

// 11. Batched 5-Layer Draft KV Injection — Part B: Fused k_norm_ctx + NeoX k_rope (no dummy_q!) + NVFP4 encode & scatter
//     kv_all: [L, N, 512] bf16 (256 K + 256 V per layer, 2 heads x 128).
//     k_ptrs / v_ptrs: arrays of L device pointers to [slots, 2, 72] uint8 NVFP4 KV pools.
//     is_swa_mask: bitmask of which layers use full_to_swa_map (bit i = 1 -> translate cache_loc via swa_map).
typedef struct {
    void* ptrs[8]; // up to 8 layers (Inkling2 MTP has L=5)
} MegaKvPtrs8;

int mega_draft_kv_rope_nvfp4_store(
    const void* kv_all_bf16,        // [L, N, 2*H_kv*D] bf16 (stride_h = 2*H_kv*D = 512)
    const void* k_norm_w_bf16,      // [L, D] bf16
    const float* cos_sin_cache,     // [max_pos, D] fp32 (first D/2 = cos, second D/2 = sin)
    const int64_t* positions,       // [N] int64
    const int64_t* cache_loc,       // [N] int64 (full pool slots)
    const int64_t* full_to_swa_map, // optional [full_slots] int64 (for SWA layers)
    const int32_t* commit_lens,     // optional [B] int32 (prefix-valid mask: (t % stride) < commit_lens[t / stride])
    MegaKvPtrs8 k_bufs,
    MegaKvPtrs8 v_bufs,
    int L, int N, int H_kv, int D,
    int stride_verify,              // 8 when commit_lens != nullptr, else 0
    uint32_t is_swa_mask,           // bit i set if layer i uses full_to_swa_map
    float rms_eps,
    cudaStream_t stream);

#ifdef __cplusplus
}
#endif
