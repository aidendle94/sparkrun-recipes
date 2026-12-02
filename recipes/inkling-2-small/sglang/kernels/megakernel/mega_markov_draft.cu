// Inkling-2-Small SM121 (GB10) Megakernel Suite — Phase 2: DSPARK Markov Head & Draft KV
//
// Implements 4 C-ABI kernels conforming strictly to megakernel_api.h & common_sm121.cuh:
//   1. mega_markov_rnn_step:
//        Fused Markov RNN step (replaces rnn_inputs + rnn_proj + rnn_gates via precomputed static_proj).
//        Exact BF16-rounded gate/cand/out formulas matching sglang/kernels/ops/inkling2/mtp.py:_rnn_gates.
//   2. mega_markov_fold_logits:
//        Fused Markov folded logits GEMM (BF16 or per-row INT8 fold_w) + fold_bias + base_logits
//        + exact libdevice tanh softcap + vocab_limit masking (replaces addmm + Pass-1 partial kernel).
//        Uses SM121 mma_bf16_m16n8k16 + 2-stage cp.async.cg SMEM pipeline (<= 22.1 KB SMEM).
//   3. mega_draft_kv_mix_norm:
//        Batched 5-layer mix_rmsnorm reading targets [N, K_ctx, D] ONCE instead of 5x.
//   4. mega_draft_kv_rope_nvfp4_store:
//        Batched 5-layer k_norm_ctx + NeoX k_rope (no dummy_q) + exact nvfp4_kv.py fouroversix_mae
//        block-16 NVFP4 encode & SWA/Full scatter (26 launches -> 1 launch).
//
// 100% CUDA-graph capturable (zero host syncs, fixed grids, zero dynamic allocations).

#include "megakernel_api.h"
#include "common_sm121.cuh"

namespace mega {

// ============================================================================
// Internal Device Helpers
// ============================================================================

__device__ __forceinline__ float rbf16(float v) {
    return __bfloat162float(__float2bfloat16_rn(v));
}

// Pack 2 signed int8 values (low byte -> low bf16, high byte -> high bf16) into uint32_t bf16x2.
// Every int8 value in [-128, 127] is represented with 0 rounding error in BF16.
__device__ __forceinline__ uint32_t int8x2_to_bf16x2(uint16_t packed_i8) {
    const int8_t lo = static_cast<int8_t>(packed_i8 & 0xFFu);
    const int8_t hi = static_cast<int8_t>(packed_i8 >> 8);
    const __nv_bfloat162 b2 = __floats2bfloat162_rn(static_cast<float>(lo), static_cast<float>(hi));
    uint32_t out;
    memcpy(&out, &b2, sizeof(out));
    return out;
}

// Dot product of 8 BF16 elements stored in two uint4 vectors, accumulated in FP32.
__device__ __forceinline__ float dot8_bf16_u4(uint4 a, uint4 b) {
    float s = 0.0f;
    __nv_bfloat162 a0, b0, a1, b1, a2, b2, a3, b3;
    memcpy(&a0, &a.x, sizeof(a0));
    memcpy(&b0, &b.x, sizeof(b0));
    float2 af0 = __bfloat1622float2(a0);
    float2 bf0 = __bfloat1622float2(b0);
    s = __fmaf_rn(af0.x, bf0.x, s);
    s = __fmaf_rn(af0.y, bf0.y, s);

    memcpy(&a1, &a.y, sizeof(a1));
    memcpy(&b1, &b.y, sizeof(b1));
    float2 af1 = __bfloat1622float2(a1);
    float2 bf1 = __bfloat1622float2(b1);
    s = __fmaf_rn(af1.x, bf1.x, s);
    s = __fmaf_rn(af1.y, bf1.y, s);

    memcpy(&a2, &a.z, sizeof(a2));
    memcpy(&b2, &b.z, sizeof(b2));
    float2 af2 = __bfloat1622float2(a2);
    float2 bf2 = __bfloat1622float2(b2);
    s = __fmaf_rn(af2.x, bf2.x, s);
    s = __fmaf_rn(af2.y, bf2.y, s);

    memcpy(&a3, &a.w, sizeof(a3));
    memcpy(&b3, &b.w, sizeof(b3));
    float2 af3 = __bfloat1622float2(a3);
    float2 bf3 = __bfloat1622float2(b3);
    s = __fmaf_rn(af3.x, bf3.x, s);
    s = __fmaf_rn(af3.y, bf3.y, s);
    return s;
}

// Exact mtp.py:_rnn_gates BF16-rounded update for a single (b, j) element.
__device__ __forceinline__ void rnn_gate_update_bf16(
    float dot_gate, float dot_cand, float dot_out,
    const __nv_bfloat16* __restrict__ static_proj_row,
    const __nv_bfloat16* __restrict__ state_row,
    __nv_bfloat16* __restrict__ new_state_row,
    __nv_bfloat16* __restrict__ latent_row,
    int j, int R)
{
    const float sp_gate = __bfloat162float(__ldg(static_proj_row + j));
    const float sp_cand = __bfloat162float(__ldg(static_proj_row + R + j));
    const float sp_out  = __bfloat162float(__ldg(static_proj_row + 2 * R + j));

    // Round projected pre-activations to BF16 (matching rnn_proj BF16 output -> _rnn_gates input).
    const float gate_raw = rbf16(__fadd_rn(dot_gate, sp_gate));
    const float cand_raw = rbf16(__fadd_rn(dot_cand, sp_cand));
    const float out_raw  = rbf16(__fadd_rn(dot_out,  sp_out));
    const float s_old    = __bfloat162float(__ldg(state_row + j));

    // Exact mtp.py:_rnn_gates sequence (enable_fp_fusion=False, libdevice exp & tanh).
    const float g       = rbf16(__fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-gate_raw))));
    const float kept    = rbf16(__fmul_rn(g, s_old));
    const float one_m_g = rbf16(__fsub_rn(1.0f, g));
    const float cand    = rbf16(tanhf(cand_raw));
    const float blend   = rbf16(__fmul_rn(one_m_g, cand));

    new_state_row[j] = __float2bfloat16_rn(__fadd_rn(kept, blend));
    latent_row[j]    = __float2bfloat16_rn(tanhf(out_raw));
}

// ============================================================================
// 1. mega_markov_rnn_step
// ============================================================================

// Fast path for R == 256 (Inkling-2 markov_rank = 256).
// Grid: (64, ceil(B/8), 1), Block: 128 threads (4 warps/CTA -> 1 warp per output j in [0..255]).
// SMEM: 8 * 512 * 2 = 8192 bytes (8 KB).
__global__ void __launch_bounds__(128, 4)
mega_markov_rnn_step_r256_kernel(
    const __nv_bfloat16* __restrict__ state_bf16,
    const int64_t* __restrict__ prev_tokens,
    const __nv_bfloat16* __restrict__ markov_w1_bf16,
    const __nv_bfloat16* __restrict__ static_proj_bf16,
    const __nv_bfloat16* __restrict__ w_dyn_bf16,
    __nv_bfloat16* __restrict__ new_state_bf16,
    __nv_bfloat16* __restrict__ latent_bf16,
    int B, int stride_sp)
{
    constexpr int R = 256;
    constexpr int TWO_R = 512;
    constexpr int B_TILE = 8;

    alignas(16) __shared__ __nv_bfloat16 x_dyn[B_TILE][TWO_R];

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    const int b0 = blockIdx.y * B_TILE;
    const int bc = ((B - b0) < B_TILE) ? (B - b0) : B_TILE;
    if (bc <= 0) return;

    const bool state_aligned16 = (reinterpret_cast<uintptr_t>(state_bf16) & 15u) == 0u;
    const bool w1_aligned16    = (reinterpret_cast<uintptr_t>(markov_w1_bf16) & 15u) == 0u;
    const bool wdyn_aligned16  = (reinterpret_cast<uintptr_t>(w_dyn_bf16) & 15u) == 0u;

    // Cooperatively load x_dyn[0..bc-1, 0..511] = [state[b, 0..255], markov_w1[tok, 0..255]].
    // 64 uint4 chunks per request (32 for state + 32 for markov_w1).
    const int total_u4 = bc * 64;
    for (int idx = tid; idx < total_u4; idx += 128) {
        const int bl = idx >> 6;
        const int v  = idx & 63;
        const int b_global = b0 + bl;
        uint4 val;
        if (v < 32) {
            const __nv_bfloat16* src = state_bf16 + static_cast<int64_t>(b_global) * R + (v << 3);
            if (state_aligned16) {
                val = __ldg(reinterpret_cast<const uint4*>(src));
            } else {
                __nv_bfloat16 tmp[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) tmp[i] = __ldg(src + i);
                memcpy(&val, tmp, sizeof(val));
            }
        } else {
            const int64_t tok = __ldg(prev_tokens + b_global);
            const __nv_bfloat16* src = markov_w1_bf16 + tok * R + ((v - 32) << 3);
            if (w1_aligned16) {
                val = __ldg(reinterpret_cast<const uint4*>(src));
            } else {
                __nv_bfloat16 tmp[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) tmp[i] = __ldg(src + i);
                memcpy(&val, tmp, sizeof(val));
            }
        }
        reinterpret_cast<uint4*>(x_dyn[bl])[v] = val;
    }
    __syncthreads();

    const int j = blockIdx.x * 4 + wid;
    if (j >= R) return;

    auto load_wdyn_u4 = [&](int row, int vec_idx) -> uint4 {
        const __nv_bfloat16* src = w_dyn_bf16 + static_cast<int64_t>(row) * TWO_R + (vec_idx << 3);
        if (wdyn_aligned16) {
            return __ldg(reinterpret_cast<const uint4*>(src));
        }
        uint4 out;
        __nv_bfloat16 tmp[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) tmp[i] = __ldg(src + i);
        memcpy(&out, tmp, sizeof(out));
        return out;
    };

    // Lane b (b in 0..bc-1) owns the reduced dot products & RNN gate epilogue for request (b0 + b).
    // Zero local arrays -> 0 bytes stack frame / spill!
    float my_gate = 0.0f;
    float my_cand = 0.0f;
    float my_out  = 0.0f;

    // Row 0: gate (row = j)
    {
        const uint4 w0 = load_wdyn_u4(j, lane);
        const uint4 w1 = load_wdyn_u4(j, 32 + lane);
        for (int bl = 0; bl < bc; ++bl) {
            const uint4* xb = reinterpret_cast<const uint4*>(x_dyn[bl]);
            const float partial = __fadd_rn(dot8_bf16_u4(xb[lane], w0), dot8_bf16_u4(xb[32 + lane], w1));
            const float sum = warp_reduce_sum(partial);
            if (lane == bl) my_gate = sum;
        }
    }

    // Row 1: cand (row = R + j)
    {
        const uint4 w0 = load_wdyn_u4(R + j, lane);
        const uint4 w1 = load_wdyn_u4(R + j, 32 + lane);
        for (int bl = 0; bl < bc; ++bl) {
            const uint4* xb = reinterpret_cast<const uint4*>(x_dyn[bl]);
            const float partial = __fadd_rn(dot8_bf16_u4(xb[lane], w0), dot8_bf16_u4(xb[32 + lane], w1));
            const float sum = warp_reduce_sum(partial);
            if (lane == bl) my_cand = sum;
        }
    }

    // Row 2: out (row = 2*R + j)
    {
        const uint4 w0 = load_wdyn_u4(2 * R + j, lane);
        const uint4 w1 = load_wdyn_u4(2 * R + j, 32 + lane);
        for (int bl = 0; bl < bc; ++bl) {
            const uint4* xb = reinterpret_cast<const uint4*>(x_dyn[bl]);
            const float partial = __fadd_rn(dot8_bf16_u4(xb[lane], w0), dot8_bf16_u4(xb[32 + lane], w1));
            const float sum = warp_reduce_sum(partial);
            if (lane == bl) my_out = sum;
        }
    }

    if (lane < bc) {
        const int b_global = b0 + lane;
        rnn_gate_update_bf16(
            my_gate, my_cand, my_out,
            static_proj_bf16 + static_cast<int64_t>(b_global) * stride_sp,
            state_bf16 + static_cast<int64_t>(b_global) * R,
            new_state_bf16 + static_cast<int64_t>(b_global) * R,
            latent_bf16 + static_cast<int64_t>(b_global) * R,
            j, R);
    }
}

// General fallback for arbitrary R != 256.
// Grid: (ceil(R/4), B, 1), Block: 128 threads (4 warps/CTA).
__global__ void __launch_bounds__(128, 4)
mega_markov_rnn_step_generic_kernel(
    const __nv_bfloat16* __restrict__ state_bf16,
    const int64_t* __restrict__ prev_tokens,
    const __nv_bfloat16* __restrict__ markov_w1_bf16,
    const __nv_bfloat16* __restrict__ static_proj_bf16,
    const __nv_bfloat16* __restrict__ w_dyn_bf16,
    __nv_bfloat16* __restrict__ new_state_bf16,
    __nv_bfloat16* __restrict__ latent_bf16,
    int B, int R, int stride_sp)
{
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int j    = blockIdx.x * 4 + wid;
    const int b    = blockIdx.y;
    if (j >= R || b >= B) return;

    const int64_t tok = __ldg(prev_tokens + b);
    const __nv_bfloat16* s_row  = state_bf16 + static_cast<int64_t>(b) * R;
    const __nv_bfloat16* e_row  = markov_w1_bf16 + tok * R;
    const int64_t two_r = static_cast<int64_t>(2) * R;

    const __nv_bfloat16* wg = w_dyn_bf16 + static_cast<int64_t>(j) * two_r;
    const __nv_bfloat16* wc = w_dyn_bf16 + static_cast<int64_t>(R + j) * two_r;
    const __nv_bfloat16* wo = w_dyn_bf16 + static_cast<int64_t>(2 * R + j) * two_r;

    float ag = 0.0f, ac = 0.0f, ao = 0.0f;
    for (int k = lane; k < R; k += 32) {
        const float xs = __bfloat162float(__ldg(s_row + k));
        const float xe = __bfloat162float(__ldg(e_row + k));
        ag = __fmaf_rn(xs, __bfloat162float(__ldg(wg + k)), ag);
        ag = __fmaf_rn(xe, __bfloat162float(__ldg(wg + R + k)), ag);
        ac = __fmaf_rn(xs, __bfloat162float(__ldg(wc + k)), ac);
        ac = __fmaf_rn(xe, __bfloat162float(__ldg(wc + R + k)), ac);
        ao = __fmaf_rn(xs, __bfloat162float(__ldg(wo + k)), ao);
        ao = __fmaf_rn(xe, __bfloat162float(__ldg(wo + R + k)), ao);
    }
    ag = warp_reduce_sum(ag);
    ac = warp_reduce_sum(ac);
    ao = warp_reduce_sum(ao);

    if (lane == 0) {
        rnn_gate_update_bf16(
            ag, ac, ao,
            static_proj_bf16 + static_cast<int64_t>(b) * stride_sp,
            s_row,
            new_state_bf16 + static_cast<int64_t>(b) * R,
            latent_bf16 + static_cast<int64_t>(b) * R,
            j, R);
    }
}

// ============================================================================
// 2. mega_markov_fold_logits
// ============================================================================

// Shared fused epilogue matching markov_sample.py Pass-1 exactly.
__device__ __forceinline__ void markov_fold_epilogue_elem(
    float acc, float scale, float fbias,
    const __nv_bfloat16* __restrict__ base_logits_bf16,
    __nv_bfloat16* __restrict__ out_local_bf16,
    int b, int row, int V_shard, int stride_base,
    bool apply_scale, float softcap, int vocab_start, int vocab_limit)
{
    if (apply_scale) {
        acc = __fmul_rn(acc, scale);
    }
    const float bias_v = rbf16(__fadd_rn(acc, fbias));
    const float base_v = __bfloat162float(__ldg(base_logits_bf16 + static_cast<int64_t>(b) * stride_base + row));
    float v = rbf16(__fadd_rn(base_v, bias_v));
    if (softcap > 0.0f) {
        v = rbf16(__fmul_rn(tanhf(__fdiv_rn(v, softcap)), softcap));
    }
    if (vocab_limit > 0 && (vocab_start + row) >= vocab_limit) {
        v = -INFINITY;
    }
    out_local_bf16[static_cast<int64_t>(b) * V_shard + row] = __float2bfloat16_rn(v);
}

// BF16 fold_w mode (is_int8 == 0):
// Grid: (ceil(V_shard/64), ceil(B/8), 1), Block: 128 threads (4 warps x 16 rows = 64 vocab rows/CTA).
// SMEM: lat_smem[8][264] (4,224 B) + w_smem[2][64][72] (18,432 B) = 22,656 B (22.1 KB <= 32 KB).
// Uses 2-stage cp.async.cg + ldmatrix_x4_b16 + mma_bf16_m16n8k16.
__global__ void __launch_bounds__(128, 4)
mega_markov_fold_logits_bf16_kernel(
    const __nv_bfloat16* __restrict__ latent_bf16,
    const __nv_bfloat16* __restrict__ fold_w_bf16,
    const __nv_bfloat16* __restrict__ fold_bias_bf16,
    const __nv_bfloat16* __restrict__ base_logits_bf16,
    __nv_bfloat16* __restrict__ out_local_bf16,
    int B, int V_shard, int R, int stride_base,
    float softcap, int vocab_start, int vocab_limit)
{
    constexpr int B_TILE = 8;
    constexpr int LAT_K = 256;
    constexpr int LAT_STRIDE = 264; // 528 B = 132 banks (132 % 32 == 4 -> 0 bank conflicts)
    constexpr int W_STAGE_K = 64;   // 128 B/row = 1 full cache line
    constexpr int W_STRIDE = 72;    // 144 B = 36 banks (36 % 32 == 4 -> 0 bank conflicts on ldmatrix)

    alignas(16) __shared__ __nv_bfloat16 lat_smem[B_TILE][LAT_STRIDE];
    alignas(16) __shared__ __nv_bfloat16 w_smem[2][64][W_STRIDE];

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;

    const int row_base = blockIdx.x * 64;
    const int b0 = blockIdx.y * B_TILE;
    const int bc = ((B - b0) < B_TILE) ? (B - b0) : B_TILE;
    if (bc <= 0 || row_base >= V_shard) return;

    const int g_safe = (g < bc) ? g : 0;

    // cp.async mapping: 128 threads -> 4 iterations of (16 rows x 8 16B-chunks) = 64 rows x 128B.
    const int cp_r0   = tid >> 3;       // 0..15
    const int cp_col8 = (tid & 7) << 3; // 0, 8, ..., 56 bf16

    // ldmatrix_x4_b16 lane mapping for each warp's 16 rows.
    const int mat_row  = lane & 15;
    const int mat_col8 = (lane >> 4) << 3;
    const int w_ld_base = (wid * 16 + mat_row) * W_STRIDE + mat_col8;

    const bool lat_aligned16 =
        ((reinterpret_cast<uintptr_t>(latent_bf16) & 15u) == 0u) && ((R & 7) == 0);
    const bool use_cp_async =
        ((reinterpret_cast<uintptr_t>(fold_w_bf16) & 15u) == 0u) && ((R & 63) == 0);

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    for (int k_outer = 0; k_outer < R; k_outer += LAT_K) {
        const int k_tile = ((R - k_outer) < LAT_K) ? (R - k_outer) : LAT_K;

        // Load latent[b0..b0+bc-1, k_outer..k_outer+k_tile-1] into lat_smem once per 256-K chunk.
        if (lat_aligned16 && k_tile == LAT_K) {
            const int total_u4 = bc * (LAT_K / 8);
            for (int idx = tid; idx < total_u4; idx += 128) {
                const int bl = idx >> 5;
                const int c8 = (idx & 31) << 3;
                *reinterpret_cast<uint4*>(&lat_smem[bl][c8]) = __ldg(
                    reinterpret_cast<const uint4*>(
                        latent_bf16 + static_cast<int64_t>(b0 + bl) * R + k_outer + c8));
            }
        } else {
            const int total_el = bc * LAT_K;
            for (int idx = tid; idx < total_el; idx += 128) {
                const int bl = idx >> 8;
                const int c  = idx & 255;
                lat_smem[bl][c] = (c < k_tile)
                    ? __ldg(latent_bf16 + static_cast<int64_t>(b0 + bl) * R + k_outer + c)
                    : __float2bfloat16_rn(0.0f);
            }
        }

        const int num_stages = (k_tile + W_STAGE_K - 1) / W_STAGE_K;

        if (use_cp_async) {
            auto issue_stage = [&](int st, int buf) {
                const int k0 = k_outer + (st << 6);
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const int r_loc = (u << 4) + cp_r0;
                    const int r_glb = row_base + r_loc;
                    const bool ok = (r_glb < V_shard);
                    const int r_safe = ok ? r_glb : 0;
                    cp_async_cg_16_pred(
                        &w_smem[buf][r_loc][cp_col8],
                        fold_w_bf16 + static_cast<int64_t>(r_safe) * R + k0 + cp_col8,
                        ok);
                }
            };

            issue_stage(0, 0);
            cp_async_commit();

            for (int st = 0; st < num_stages; ++st) {
                const int cur_buf = st & 1;
                if (st + 1 < num_stages) {
                    issue_stage(st + 1, cur_buf ^ 1);
                    cp_async_commit();
                    cp_async_wait<1>();
                } else {
                    cp_async_wait<0>();
                }
                __syncthreads();

                const __nv_bfloat16* w_base = &w_smem[cur_buf][0][0] + w_ld_base;
                const __nv_bfloat16* lat_stage = &lat_smem[g_safe][st << 6];
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    uint32_t a0, a1, a2, a3;
                    ldmatrix_x4_b16(a0, a1, a2, a3, w_base + (ks << 4));
                    const __nv_bfloat16* lp = lat_stage + (ks << 4);
                    const uint32_t b0_w = *reinterpret_cast<const uint32_t*>(lp + (t << 1));
                    const uint32_t b1_w = *reinterpret_cast<const uint32_t*>(lp + 8 + (t << 1));
                    mma_bf16_m16n8k16(d0, d1, d2, d3, a0, a1, a2, a3, b0_w, b1_w, d0, d1, d2, d3);
                }

                if (st + 1 < num_stages || k_outer + LAT_K < R) {
                    __syncthreads();
                }
            }
        } else {
            __syncthreads();
            for (int st = 0; st < num_stages; ++st) {
                const int k0 = k_outer + (st << 6);
                for (int idx = tid; idx < 64 * W_STAGE_K; idx += 128) {
                    const int r_loc = idx >> 6;
                    const int c     = idx & 63;
                    const int r_glb = row_base + r_loc;
                    const int k_glb = k0 + c;
                    w_smem[0][r_loc][c] = (r_glb < V_shard && k_glb < R)
                        ? __ldg(fold_w_bf16 + static_cast<int64_t>(r_glb) * R + k_glb)
                        : __float2bfloat16_rn(0.0f);
                }
                __syncthreads();

                const __nv_bfloat16* w_base = &w_smem[0][0][0] + w_ld_base;
                const __nv_bfloat16* lat_stage = &lat_smem[g_safe][st << 6];
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    uint32_t a0, a1, a2, a3;
                    ldmatrix_x4_b16(a0, a1, a2, a3, w_base + (ks << 4));
                    const __nv_bfloat16* lp = lat_stage + (ks << 4);
                    const uint32_t b0_w = *reinterpret_cast<const uint32_t*>(lp + (t << 1));
                    const uint32_t b1_w = *reinterpret_cast<const uint32_t*>(lp + 8 + (t << 1));
                    mma_bf16_m16n8k16(d0, d1, d2, d3, a0, a1, a2, a3, b0_w, b1_w, d0, d1, d2, d3);
                }

                if (st + 1 < num_stages || k_outer + LAT_K < R) {
                    __syncthreads();
                }
            }
        }
    }

    // Fused epilogue: d0=(row0, 2t), d1=(row0, 2t+1), d2=(row1, 2t), d3=(row1, 2t+1).
    const int row0 = row_base + wid * 16 + g;
    const int row1 = row0 + 8;
    const int b_loc0 = t << 1;
    const int b_loc1 = b_loc0 + 1;

    if (row0 < V_shard) {
        const float fb0 = __bfloat162float(__ldg(fold_bias_bf16 + row0));
        if (b_loc0 < bc) {
            markov_fold_epilogue_elem(
                d0, 1.0f, fb0, base_logits_bf16, out_local_bf16,
                b0 + b_loc0, row0, V_shard, stride_base, false, softcap, vocab_start, vocab_limit);
        }
        if (b_loc1 < bc) {
            markov_fold_epilogue_elem(
                d1, 1.0f, fb0, base_logits_bf16, out_local_bf16,
                b0 + b_loc1, row0, V_shard, stride_base, false, softcap, vocab_start, vocab_limit);
        }
    }
    if (row1 < V_shard) {
        const float fb1 = __bfloat162float(__ldg(fold_bias_bf16 + row1));
        if (b_loc0 < bc) {
            markov_fold_epilogue_elem(
                d2, 1.0f, fb1, base_logits_bf16, out_local_bf16,
                b0 + b_loc0, row1, V_shard, stride_base, false, softcap, vocab_start, vocab_limit);
        }
        if (b_loc1 < bc) {
            markov_fold_epilogue_elem(
                d3, 1.0f, fb1, base_logits_bf16, out_local_bf16,
                b0 + b_loc1, row1, V_shard, stride_base, false, softcap, vocab_start, vocab_limit);
        }
    }
}

// Per-row INT8 fold_w mode (is_int8 == 1):
// Cuts fold_w memory traffic in HALF (25.7 MB -> 12.87 MB per step)!
// Grid: (ceil(V_shard/64), ceil(B/8), 1), Block: 128 threads (4 warps x 16 rows = 64 vocab rows/CTA).
// SMEM: lat_smem[8][264] (4,224 B) + w_i8_smem[2][64][144] (18,432 B) = 22,656 B (22.1 KB <= 32 KB).
// Uses 2-stage cp.async.cg (128 int8s/row = 128 B cache line/row) + exact int8x2->bf16x2 + mma_bf16_m16n8k16.
__global__ void __launch_bounds__(128, 4)
mega_markov_fold_logits_int8_kernel(
    const __nv_bfloat16* __restrict__ latent_bf16,
    const int8_t* __restrict__ fold_w_i8,
    const float* __restrict__ fold_w_scale,
    const __nv_bfloat16* __restrict__ fold_bias_bf16,
    const __nv_bfloat16* __restrict__ base_logits_bf16,
    __nv_bfloat16* __restrict__ out_local_bf16,
    int B, int V_shard, int R, int stride_base,
    float softcap, int vocab_start, int vocab_limit)
{
    constexpr int B_TILE = 8;
    constexpr int LAT_K = 256;
    constexpr int LAT_STRIDE = 264;
    constexpr int W_STAGE_K = 128; // 128 int8s = 128 B/row = 1 full cache line
    constexpr int W_STRIDE = 144;  // 144 B = 36 banks (36 % 32 == 4 -> 0 bank conflicts)

    alignas(16) __shared__ __nv_bfloat16 lat_smem[B_TILE][LAT_STRIDE];
    alignas(16) __shared__ int8_t w_i8_smem[2][64][W_STRIDE];

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;

    const int row_base = blockIdx.x * 64;
    const int b0 = blockIdx.y * B_TILE;
    const int bc = ((B - b0) < B_TILE) ? (B - b0) : B_TILE;
    if (bc <= 0 || row_base >= V_shard) return;

    const int g_safe = (g < bc) ? g : 0;

    // cp.async mapping: 128 threads -> 4 iterations of (16 rows x 8 16B-chunks) = 64 rows x 128B.
    const int cp_r0    = tid >> 3;        // 0..15
    const int cp_col16 = (tid & 7) << 4;  // 0, 16, ..., 112 bytes

    const int w_r_lo = wid * 16 + g;
    const int w_r_hi = w_r_lo + 8;

    const bool lat_aligned16 =
        ((reinterpret_cast<uintptr_t>(latent_bf16) & 15u) == 0u) && ((R & 7) == 0);
    const bool use_cp_async =
        ((reinterpret_cast<uintptr_t>(fold_w_i8) & 15u) == 0u) && ((R & 127) == 0);

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    for (int k_outer = 0; k_outer < R; k_outer += LAT_K) {
        const int k_tile = ((R - k_outer) < LAT_K) ? (R - k_outer) : LAT_K;

        if (lat_aligned16 && k_tile == LAT_K) {
            const int total_u4 = bc * (LAT_K / 8);
            for (int idx = tid; idx < total_u4; idx += 128) {
                const int bl = idx >> 5;
                const int c8 = (idx & 31) << 3;
                *reinterpret_cast<uint4*>(&lat_smem[bl][c8]) = __ldg(
                    reinterpret_cast<const uint4*>(
                        latent_bf16 + static_cast<int64_t>(b0 + bl) * R + k_outer + c8));
            }
        } else {
            const int total_el = bc * LAT_K;
            for (int idx = tid; idx < total_el; idx += 128) {
                const int bl = idx >> 8;
                const int c  = idx & 255;
                lat_smem[bl][c] = (c < k_tile)
                    ? __ldg(latent_bf16 + static_cast<int64_t>(b0 + bl) * R + k_outer + c)
                    : __float2bfloat16_rn(0.0f);
            }
        }

        const int num_stages = (k_tile + W_STAGE_K - 1) / W_STAGE_K;

        auto compute_stage = [&](int buf, int st) {
            const int8_t* row_lo_ptr = &w_i8_smem[buf][w_r_lo][0];
            const int8_t* row_hi_ptr = &w_i8_smem[buf][w_r_hi][0];
            const __nv_bfloat16* lat_stage = &lat_smem[g_safe][st << 7];

            #pragma unroll 2
            for (int ks = 0; ks < 8; ++ks) {
                const int k_off = (ks << 4) + (t << 1);
                const uint16_t p0 = *reinterpret_cast<const uint16_t*>(row_lo_ptr + k_off);
                const uint16_t p1 = *reinterpret_cast<const uint16_t*>(row_hi_ptr + k_off);
                const uint16_t p2 = *reinterpret_cast<const uint16_t*>(row_lo_ptr + k_off + 8);
                const uint16_t p3 = *reinterpret_cast<const uint16_t*>(row_hi_ptr + k_off + 8);

                const uint32_t a0 = int8x2_to_bf16x2(p0);
                const uint32_t a1 = int8x2_to_bf16x2(p1);
                const uint32_t a2 = int8x2_to_bf16x2(p2);
                const uint32_t a3 = int8x2_to_bf16x2(p3);

                const __nv_bfloat16* lp = lat_stage + (ks << 4);
                const uint32_t b0_w = *reinterpret_cast<const uint32_t*>(lp + (t << 1));
                const uint32_t b1_w = *reinterpret_cast<const uint32_t*>(lp + 8 + (t << 1));
                mma_bf16_m16n8k16(d0, d1, d2, d3, a0, a1, a2, a3, b0_w, b1_w, d0, d1, d2, d3);
            }
        };

        if (use_cp_async) {
            auto issue_stage = [&](int st, int buf) {
                const int k0 = k_outer + (st << 7);
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const int r_loc = (u << 4) + cp_r0;
                    const int r_glb = row_base + r_loc;
                    const bool ok = (r_glb < V_shard);
                    const int r_safe = ok ? r_glb : 0;
                    cp_async_cg_16_pred(
                        &w_i8_smem[buf][r_loc][cp_col16],
                        fold_w_i8 + static_cast<int64_t>(r_safe) * R + k0 + cp_col16,
                        ok);
                }
            };

            issue_stage(0, 0);
            cp_async_commit();

            for (int st = 0; st < num_stages; ++st) {
                const int cur_buf = st & 1;
                if (st + 1 < num_stages) {
                    issue_stage(st + 1, cur_buf ^ 1);
                    cp_async_commit();
                    cp_async_wait<1>();
                } else {
                    cp_async_wait<0>();
                }
                __syncthreads();

                compute_stage(cur_buf, st);

                if (st + 1 < num_stages || k_outer + LAT_K < R) {
                    __syncthreads();
                }
            }
        } else {
            __syncthreads();
            for (int st = 0; st < num_stages; ++st) {
                const int k0 = k_outer + (st << 7);
                for (int idx = tid; idx < 64 * W_STAGE_K; idx += 128) {
                    const int r_loc = idx >> 7;
                    const int c     = idx & 127;
                    const int r_glb = row_base + r_loc;
                    const int k_glb = k0 + c;
                    w_i8_smem[0][r_loc][c] = (r_glb < V_shard && k_glb < R)
                        ? __ldg(fold_w_i8 + static_cast<int64_t>(r_glb) * R + k_glb)
                        : static_cast<int8_t>(0);
                }
                __syncthreads();

                compute_stage(0, st);

                if (st + 1 < num_stages || k_outer + LAT_K < R) {
                    __syncthreads();
                }
            }
        }
    }

    const int row0 = row_base + wid * 16 + g;
    const int row1 = row0 + 8;
    const int b_loc0 = t << 1;
    const int b_loc1 = b_loc0 + 1;
    const bool has_scale = (fold_w_scale != nullptr);

    if (row0 < V_shard) {
        const float sc0 = has_scale ? __ldg(fold_w_scale + row0) : 1.0f;
        const float fb0 = __bfloat162float(__ldg(fold_bias_bf16 + row0));
        if (b_loc0 < bc) {
            markov_fold_epilogue_elem(
                d0, sc0, fb0, base_logits_bf16, out_local_bf16,
                b0 + b_loc0, row0, V_shard, stride_base, has_scale, softcap, vocab_start, vocab_limit);
        }
        if (b_loc1 < bc) {
            markov_fold_epilogue_elem(
                d1, sc0, fb0, base_logits_bf16, out_local_bf16,
                b0 + b_loc1, row0, V_shard, stride_base, has_scale, softcap, vocab_start, vocab_limit);
        }
    }
    if (row1 < V_shard) {
        const float sc1 = has_scale ? __ldg(fold_w_scale + row1) : 1.0f;
        const float fb1 = __bfloat162float(__ldg(fold_bias_bf16 + row1));
        if (b_loc0 < bc) {
            markov_fold_epilogue_elem(
                d2, sc1, fb1, base_logits_bf16, out_local_bf16,
                b0 + b_loc0, row1, V_shard, stride_base, has_scale, softcap, vocab_start, vocab_limit);
        }
        if (b_loc1 < bc) {
            markov_fold_epilogue_elem(
                d3, sc1, fb1, base_logits_bf16, out_local_bf16,
                b0 + b_loc1, row1, V_shard, stride_base, has_scale, softcap, vocab_start, vocab_limit);
        }
    }
}

// ============================================================================
// 3. mega_draft_kv_mix_norm
// ============================================================================

// Single-read 5-layer fused mix_rmsnorm (reads targets [N, K_ctx, D] ONCE instead of 5x!).
// Supports L == 5, K_ctx <= 16, D <= 5120, D even (Inkling-2: L=5, K_ctx=8, D=4608).
// Grid: (N, 1, 1), Block: 512 threads (16 warps).
// Each thread holds at most 5 bf16x2 pairs (10 elements) x 5 layers = 50 float registers -> 0 spills!
// SMEM: s_alpha[5][16] (320 B) + s_red[5][16] (320 B) + s_inv[5] (20 B) = 660 B (< 1 KB).
__global__ void __launch_bounds__(512, 1)
mega_draft_kv_mix_norm_l5_kernel(
    const __nv_bfloat16* __restrict__ targets_bf16,
    const float* __restrict__ alphas_fp32,
    const __nv_bfloat16* __restrict__ norm_w_bf16,
    __nv_bfloat16* __restrict__ out_ctx_bf16,
    int N, int K_ctx, int D, float rms_eps)
{
    constexpr int L = 5;
    constexpr int MAX_K = 16;
    constexpr int BLOCK = 512;
    constexpr int MAX_ITERS = 5; // 5 * 512 * 2 = 5120 >= 4608

    __shared__ float s_alpha[L][MAX_K];
    __shared__ float s_red[L][BLOCK / 32];
    __shared__ float s_inv[L];

    const int n    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    if (tid < L * K_ctx) {
        const int l = tid / K_ctx;
        const int k = tid - l * K_ctx;
        s_alpha[l][k] = __ldg(alphas_fp32 + tid);
    }
    __syncthreads();

    const int half_d = D >> 1;
    const __nv_bfloat162* tok_base =
        reinterpret_cast<const __nv_bfloat162*>(targets_bf16 + static_cast<int64_t>(n) * K_ctx * D);

    float reg_lo[L][MAX_ITERS];
    float reg_hi[L][MAX_ITERS];
    float sumsq[L];
    #pragma unroll
    for (int l = 0; l < L; ++l) {
        sumsq[l] = 0.0f;
    }

    // Pass 1: Read targets[n, 0..K_ctx-1, d] ONCE, mix all 5 layers in registers, accumulate sumsq[0..4].
    #pragma unroll
    for (int it = 0; it < MAX_ITERS; ++it) {
        const int p = it * BLOCK + tid;
        float m_lo[L], m_hi[L];
        #pragma unroll
        for (int l = 0; l < L; ++l) {
            m_lo[l] = 0.0f;
            m_hi[l] = 0.0f;
        }
        if (p < half_d) {
            for (int k = 0; k < K_ctx; ++k) {
                const __nv_bfloat162 x2 = __ldg(tok_base + static_cast<int64_t>(k) * half_d + p);
                const float2 xf = __bfloat1622float2(x2);
                #pragma unroll
                for (int l = 0; l < L; ++l) {
                    const float a = s_alpha[l][k];
                    m_lo[l] = __fmaf_rn(xf.x, a, m_lo[l]);
                    m_hi[l] = __fmaf_rn(xf.y, a, m_hi[l]);
                }
            }
            #pragma unroll
            for (int l = 0; l < L; ++l) {
                sumsq[l] = __fmaf_rn(m_lo[l], m_lo[l], sumsq[l]);
                sumsq[l] = __fmaf_rn(m_hi[l], m_hi[l], sumsq[l]);
            }
        }
        #pragma unroll
        for (int l = 0; l < L; ++l) {
            reg_lo[l][it] = m_lo[l];
            reg_hi[l][it] = m_hi[l];
        }
    }

    // Block-reduce sumsq[0..4] across 16 warps.
    #pragma unroll
    for (int l = 0; l < L; ++l) {
        const float ws = warp_reduce_sum(sumsq[l]);
        if (lane == 0) {
            s_red[l][wid] = ws;
        }
    }
    __syncthreads();

    if (wid == 0 && lane < 16) {
        #pragma unroll
        for (int l = 0; l < L; ++l) {
            float v = s_red[l][lane];
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                v += __shfl_xor_sync(0xFFFFu, v, off);
            }
            if (lane == 0) {
                s_inv[l] = rsqrtf(__fdiv_rn(v, static_cast<float>(D)) + rms_eps);
            }
        }
    }
    __syncthreads();

    // Pass 2: Normalize from registers and write out_ctx[0..4, n, d] (ZERO re-read of targets!).
    float inv_l[L];
    #pragma unroll
    for (int l = 0; l < L; ++l) {
        inv_l[l] = s_inv[l];
    }

    #pragma unroll
    for (int l = 0; l < L; ++l) {
        const __nv_bfloat162* w_ptr =
            reinterpret_cast<const __nv_bfloat162*>(norm_w_bf16 + static_cast<int64_t>(l) * D);
        __nv_bfloat162* o_ptr = reinterpret_cast<__nv_bfloat162*>(
            out_ctx_bf16 + (static_cast<int64_t>(l) * N + n) * D);
        const float inv = inv_l[l];

        #pragma unroll
        for (int it = 0; it < MAX_ITERS; ++it) {
            const int p = it * BLOCK + tid;
            if (p < half_d) {
                const float2 wf = __bfloat1622float2(__ldg(w_ptr + p));
                const float y0 = reg_lo[l][it] * inv * wf.x;
                const float y1 = reg_hi[l][it] * inv * wf.y;
                o_ptr[p] = __floats2bfloat162_rn(y0, y1);
            }
        }
    }
}

// General fallback for arbitrary (L, K_ctx, D) or unaligned pointers.
// Grid: (N, L, 1), Block: 256 threads.
__global__ void __launch_bounds__(256, 2)
mega_draft_kv_mix_norm_generic_kernel(
    const __nv_bfloat16* __restrict__ targets_bf16,
    const float* __restrict__ alphas_fp32,
    const __nv_bfloat16* __restrict__ norm_w_bf16,
    __nv_bfloat16* __restrict__ out_ctx_bf16,
    int L, int N, int K_ctx, int D, float rms_eps)
{
    __shared__ float s_red[8];
    __shared__ float s_inv;

    const int n    = blockIdx.x;
    const int l    = blockIdx.y;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    if (n >= N || l >= L) return;

    const __nv_bfloat16* tok_base = targets_bf16 + static_cast<int64_t>(n) * K_ctx * D;
    const float* a_row = alphas_fp32 + static_cast<int64_t>(l) * K_ctx;

    float sq = 0.0f;
    for (int d = tid; d < D; d += 256) {
        float m = 0.0f;
        for (int k = 0; k < K_ctx; ++k) {
            const float x = __bfloat162float(__ldg(tok_base + static_cast<int64_t>(k) * D + d));
            m = __fmaf_rn(x, __ldg(a_row + k), m);
        }
        sq = __fmaf_rn(m, m, sq);
    }

    sq = warp_reduce_sum(sq);
    if (lane == 0) s_red[wid] = sq;
    __syncthreads();

    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_red[w];
        s_inv = rsqrtf(__fdiv_rn(tot, static_cast<float>(D)) + rms_eps);
    }
    __syncthreads();

    const float inv = s_inv;
    const __nv_bfloat16* w_row = norm_w_bf16 + static_cast<int64_t>(l) * D;
    __nv_bfloat16* o_row = out_ctx_bf16 + (static_cast<int64_t>(l) * N + n) * D;

    for (int d = tid; d < D; d += 256) {
        float m = 0.0f;
        for (int k = 0; k < K_ctx; ++k) {
            const float x = __bfloat162float(__ldg(tok_base + static_cast<int64_t>(k) * D + d));
            m = __fmaf_rn(x, __ldg(a_row + k), m);
        }
        const float w = __bfloat162float(__ldg(w_row + d));
        o_row[d] = __float2bfloat16_rn(m * inv * w);
    }
}

// ============================================================================
// 4. mega_draft_kv_rope_nvfp4_store
// ============================================================================

// Exact nvfp4_kv.py fouroversix_mae block-16 encode & store across HEAD_DIM threads (1 thread/dim).
// Every 16 consecutive lanes (half-warp) quantize 1 block of 16 values:
//   - s6 = e4m3_rne(amax / 6.0), s4 = e4m3_rne(amax / 4.0) (NO outer amax/1536 scale!)
//   - c6 = e2m1_rne(x / f6), c4 = e2m1_rne(x / f4) via exact SM121 cvt.rn.satfinite.e2m1x2.f32
//   - pick s4 iff sum|x - e2m1(c4)*f4| < sum|x - e2m1(c6)*f6|
//   - write HEAD_DIM/2 packed nibble bytes to dst[0..HEAD_DIM/2-1]
//   - write HEAD_DIM/16 E4M3 scale bytes to dst[HEAD_DIM/2..HEAD_DIM/2+HEAD_DIM/16-1]
template <int HEAD_DIM>
__device__ __forceinline__ void nvfp4_kv_encode_store_row(
    float val, uint8_t* __restrict__ dst, int d)
{
    // 1. Block-16 amax via 4 half-warp shuffles (0 SMEM, 0 __syncthreads).
    float amax = fabsf(val);
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }

    // 2. Exact E4M3 RNE candidate scales: amax/6 (low byte) & amax/4 (high byte) in 1 SM121 insn.
    const uint16_t s64 = ptx_f32x2_to_e4m3x2(__fdiv_rn(amax, 6.0f), __fdiv_rn(amax, 4.0f));
    const uint8_t s6 = static_cast<uint8_t>(s64 & 0xFFu);
    const uint8_t s4 = static_cast<uint8_t>(s64 >> 8);
    const __half2 f64 = ptx_e4m3x2_to_f16x2(s64);
    const float f6 = __low2float(f64);
    const float f4 = __high2float(f64);

    // 3. Exact div_rn + E2M1 RNE codes & roundtrip dequantized values in 2 SM121 insns.
    const float y6 = (f6 > 0.0f && val != 0.0f) ? __fdiv_rn(val, f6) : 0.0f;
    const float y4 = (f4 > 0.0f && val != 0.0f) ? __fdiv_rn(val, f4) : 0.0f;
    float r6, r4;
    const uint8_t c64 = ptx_cvt_e2m1x2_roundtrip(y6, y4, r6, r4);

    // 4. Block-16 MAE comparison across half-warp.
    float e6 = fabsf(__fsub_rn(val, __fmul_rn(r6, f6)));
    float e4 = fabsf(__fsub_rn(val, __fmul_rn(r4, f4)));
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        e6 += __shfl_xor_sync(0xFFFFFFFFu, e6, off);
        e4 += __shfl_xor_sync(0xFFFFFFFFu, e4, off);
    }

    const bool choose4 = (e4 < e6);
    const uint32_t my_code = choose4
        ? static_cast<uint32_t>((c64 >> 4) & 0xFu)
        : static_cast<uint32_t>(c64 & 0xFu);
    const uint8_t my_scale = choose4 ? s4 : s6;

    // 5. Pack 8 consecutive nibbles (8 lanes) into a uint32_t (4 bytes) via 3 shuffles.
    const uint32_t hi_nib = __shfl_down_sync(0xFFFFFFFFu, my_code, 1);
    const uint32_t b1 = (my_code & 0xFu) | ((hi_nib & 0xFu) << 4);
    const uint32_t b2 = b1 | (__shfl_down_sync(0xFFFFFFFFu, b1, 2) << 8);
    const uint32_t b4 = b2 | (__shfl_down_sync(0xFFFFFFFFu, b2, 4) << 16);

    if ((d & 7) == 0) {
        if ((reinterpret_cast<uintptr_t>(dst) & 3u) == 0u) {
            reinterpret_cast<uint32_t*>(dst)[d >> 3] = b4;
        } else {
            const int byte_off = d >> 1;
            dst[byte_off + 0] = static_cast<uint8_t>(b4 & 0xFFu);
            dst[byte_off + 1] = static_cast<uint8_t>((b4 >> 8) & 0xFFu);
            dst[byte_off + 2] = static_cast<uint8_t>((b4 >> 16) & 0xFFu);
            dst[byte_off + 3] = static_cast<uint8_t>((b4 >> 24) & 0xFFu);
        }
    }
    if ((d & 15) == 0) {
        dst[(HEAD_DIM >> 1) + (d >> 4)] = my_scale;
    }
}

// Constant-indexed pointer select from MegaKvPtrs8 (avoids local stack frame for dynamic array indexing).
__device__ __forceinline__ void* select_kv_ptr8(const MegaKvPtrs8& p, int idx) {
    switch (idx) {
        case 0:  return p.ptrs[0];
        case 1:  return p.ptrs[1];
        case 2:  return p.ptrs[2];
        case 3:  return p.ptrs[3];
        case 4:  return p.ptrs[4];
        case 5:  return p.ptrs[5];
        case 6:  return p.ptrs[6];
        default: return p.ptrs[7];
    }
}

// Grid: (N, L, 1), Block: HEAD_DIM threads (128 for Inkling-2 draft).
// SMEM: 528 B (HEAD_DIM=128).
template <int HEAD_DIM>
__global__ void __launch_bounds__(HEAD_DIM, 4)
mega_draft_kv_rope_nvfp4_store_kernel(
    const __nv_bfloat16* __restrict__ kv_all_bf16,
    const __nv_bfloat16* __restrict__ k_norm_w_bf16,
    const float* __restrict__ cos_sin_cache,
    const int64_t* __restrict__ positions,
    const int64_t* __restrict__ cache_loc,
    const int64_t* __restrict__ full_to_swa_map,
    const int32_t* __restrict__ commit_lens,
    MegaKvPtrs8 k_bufs,
    MegaKvPtrs8 v_bufs,
    int L, int N, int H_kv,
    int stride_verify,
    uint32_t is_swa_mask,
    float rms_eps)
{
    constexpr int HALF_D = HEAD_DIM >> 1;
    constexpr int NUM_WARPS = HEAD_DIM >> 5;
    constexpr int PACKED_BYTES = (HEAD_DIM >> 1) + (HEAD_DIM >> 4); // 72 for D=128

    __shared__ float s_red[NUM_WARPS];
    __shared__ float s_k[HEAD_DIM];

    const int n = blockIdx.x;
    const int l = blockIdx.y;
    const int d = threadIdx.x;
    if (n >= N || l >= L) return;

    // 1. Optional prefix-valid check for speculative verify commit.
    if (commit_lens != nullptr && stride_verify > 0) {
        const int b = n / stride_verify;
        const int pos_in_blk = n - b * stride_verify;
        if (pos_in_blk >= __ldg(commit_lens + b)) return;
    }

    // 2. Target slot lookup + optional Full -> SWA translation.
    int64_t slot = __ldg(cache_loc + n);
    if (slot < 0) return;
    if ((((is_swa_mask >> l) & 1u) != 0u) && full_to_swa_map != nullptr) {
        slot = __ldg(full_to_swa_map + slot);
        if (slot < 0) return;
    }

    const int wid  = d >> 5;
    const int lane = d & 31;

    // Load per-layer k_norm weight & per-token NeoX cos/sin ONCE for all H_kv heads.
    const float k_w = __bfloat162float(__ldg(k_norm_w_bf16 + static_cast<int64_t>(l) * HEAD_DIM + d));
    const int64_t pos = __ldg(positions + n);
    const int half_idx = d & (HALF_D - 1);
    const float cos_v = __ldg(cos_sin_cache + pos * HEAD_DIM + half_idx);
    const float sin_v = __ldg(cos_sin_cache + pos * HEAD_DIM + HALF_D + half_idx);

    const int64_t kv_row_base = (static_cast<int64_t>(l) * N + n) * (2 * H_kv * HEAD_DIM);
    const int64_t slot_byte_off = slot * (static_cast<int64_t>(H_kv) * PACKED_BYTES);
    uint8_t* const k_dst_base = reinterpret_cast<uint8_t*>(select_kv_ptr8(k_bufs, l)) + slot_byte_off;
    uint8_t* const v_dst_base = reinterpret_cast<uint8_t*>(select_kv_ptr8(v_bufs, l)) + slot_byte_off;

    const float inv_d = 1.0f / static_cast<float>(HEAD_DIM);

    for (int h = 0; h < H_kv; ++h) {
        // ---- K: RMSNorm -> BF16 -> NeoX RoPE -> BF16 -> NVFP4 block-16 encode & scatter ----
        const float k_in = __bfloat162float(
            __ldg(kv_all_bf16 + kv_row_base + static_cast<int64_t>(h) * HEAD_DIM + d));

        const float wsum = warp_reduce_sum(k_in * k_in);
        if (lane == 0) s_red[wid] = wsum;
        __syncthreads();

        float total_sq = 0.0f;
        #pragma unroll
        for (int w = 0; w < NUM_WARPS; ++w) {
            total_sq += s_red[w];
        }
        const float inv_rms = rsqrtf(total_sq * inv_d + rms_eps);
        const float k_norm = rbf16(k_in * inv_rms * k_w);

        s_k[d] = k_norm;
        __syncthreads();

        const float k_pair = s_k[d ^ HALF_D];
        const float k_rot_f = (d < HALF_D)
            ? (k_norm * cos_v - k_pair * sin_v)
            : (k_norm * cos_v + k_pair * sin_v);
        const float k_rot = rbf16(k_rot_f);

        nvfp4_kv_encode_store_row<HEAD_DIM>(k_rot, k_dst_base + static_cast<int64_t>(h) * PACKED_BYTES, d);

        // ---- V: Direct NVFP4 block-16 encode & scatter ----
        const float v_in = __bfloat162float(
            __ldg(kv_all_bf16 + kv_row_base + static_cast<int64_t>(H_kv + h) * HEAD_DIM + d));
        nvfp4_kv_encode_store_row<HEAD_DIM>(v_in, v_dst_base + static_cast<int64_t>(h) * PACKED_BYTES, d);

        if (h + 1 < H_kv) {
            __syncthreads();
        }
    }
}

} // namespace mega

// ============================================================================
// Extern "C" ABI Entry Points
// ============================================================================

extern "C" {

int mega_markov_rnn_step(
    const void* state_bf16,
    const int64_t* prev_tokens,
    const void* markov_w1_bf16,
    const void* static_proj_bf16,
    const void* w_dyn_bf16,
    void* new_state_bf16,
    void* latent_bf16,
    int B, int R, int stride_sp,
    cudaStream_t stream)
{
    if (B <= 0 || R <= 0) return 0;

    if (R == 256) {
        dim3 grid(64, (B + 7) / 8, 1);
        dim3 block(128, 1, 1);
        mega::mega_markov_rnn_step_r256_kernel<<<grid, block, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(state_bf16),
            prev_tokens,
            reinterpret_cast<const __nv_bfloat16*>(markov_w1_bf16),
            reinterpret_cast<const __nv_bfloat16*>(static_proj_bf16),
            reinterpret_cast<const __nv_bfloat16*>(w_dyn_bf16),
            reinterpret_cast<__nv_bfloat16*>(new_state_bf16),
            reinterpret_cast<__nv_bfloat16*>(latent_bf16),
            B, stride_sp);
    } else {
        dim3 grid((R + 3) / 4, B, 1);
        dim3 block(128, 1, 1);
        mega::mega_markov_rnn_step_generic_kernel<<<grid, block, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(state_bf16),
            prev_tokens,
            reinterpret_cast<const __nv_bfloat16*>(markov_w1_bf16),
            reinterpret_cast<const __nv_bfloat16*>(static_proj_bf16),
            reinterpret_cast<const __nv_bfloat16*>(w_dyn_bf16),
            reinterpret_cast<__nv_bfloat16*>(new_state_bf16),
            reinterpret_cast<__nv_bfloat16*>(latent_bf16),
            B, R, stride_sp);
    }
    return static_cast<int>(cudaGetLastError());
}

int mega_markov_fold_logits(
    const void* latent_bf16,
    const void* fold_w,
    const float* fold_w_scale,
    const void* fold_bias_bf16,
    const void* base_logits_bf16,
    void* out_local_bf16,
    int B, int V_shard, int R,
    int stride_base, int is_int8,
    float softcap, int vocab_start, int vocab_limit,
    cudaStream_t stream)
{
    if (B <= 0 || V_shard <= 0 || R <= 0) return 0;

    dim3 grid((V_shard + 63) / 64, (B + 7) / 8, 1);
    dim3 block(128, 1, 1);

    if (is_int8) {
        mega::mega_markov_fold_logits_int8_kernel<<<grid, block, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(latent_bf16),
            reinterpret_cast<const int8_t*>(fold_w),
            fold_w_scale,
            reinterpret_cast<const __nv_bfloat16*>(fold_bias_bf16),
            reinterpret_cast<const __nv_bfloat16*>(base_logits_bf16),
            reinterpret_cast<__nv_bfloat16*>(out_local_bf16),
            B, V_shard, R, stride_base, softcap, vocab_start, vocab_limit);
    } else {
        mega::mega_markov_fold_logits_bf16_kernel<<<grid, block, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(latent_bf16),
            reinterpret_cast<const __nv_bfloat16*>(fold_w),
            reinterpret_cast<const __nv_bfloat16*>(fold_bias_bf16),
            reinterpret_cast<const __nv_bfloat16*>(base_logits_bf16),
            reinterpret_cast<__nv_bfloat16*>(out_local_bf16),
            B, V_shard, R, stride_base, softcap, vocab_start, vocab_limit);
    }
    return static_cast<int>(cudaGetLastError());
}

int mega_draft_kv_mix_norm(
    const void* targets_bf16,
    const float* alphas_fp32,
    const void* norm_w_bf16,
    void* out_ctx_bf16,
    int L, int N, int K_ctx, int D, float rms_eps,
    cudaStream_t stream)
{
    if (L <= 0 || N <= 0 || K_ctx <= 0 || D <= 0) return 0;

    const bool aligned4 =
        ((reinterpret_cast<uintptr_t>(targets_bf16) & 3u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(norm_w_bf16) & 3u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(out_ctx_bf16) & 3u) == 0u);

    if (L == 5 && K_ctx <= 16 && D <= 5120 && ((D & 1) == 0) && aligned4) {
        dim3 grid(N, 1, 1);
        dim3 block(512, 1, 1);
        mega::mega_draft_kv_mix_norm_l5_kernel<<<grid, block, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(targets_bf16),
            alphas_fp32,
            reinterpret_cast<const __nv_bfloat16*>(norm_w_bf16),
            reinterpret_cast<__nv_bfloat16*>(out_ctx_bf16),
            N, K_ctx, D, rms_eps);
    } else {
        dim3 grid(N, L, 1);
        dim3 block(256, 1, 1);
        mega::mega_draft_kv_mix_norm_generic_kernel<<<grid, block, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(targets_bf16),
            alphas_fp32,
            reinterpret_cast<const __nv_bfloat16*>(norm_w_bf16),
            reinterpret_cast<__nv_bfloat16*>(out_ctx_bf16),
            L, N, K_ctx, D, rms_eps);
    }
    return static_cast<int>(cudaGetLastError());
}

int mega_draft_kv_rope_nvfp4_store(
    const void* kv_all_bf16,
    const void* k_norm_w_bf16,
    const float* cos_sin_cache,
    const int64_t* positions,
    const int64_t* cache_loc,
    const int64_t* full_to_swa_map,
    const int32_t* commit_lens,
    MegaKvPtrs8 k_bufs,
    MegaKvPtrs8 v_bufs,
    int L, int N, int H_kv, int D,
    int stride_verify,
    uint32_t is_swa_mask,
    float rms_eps,
    cudaStream_t stream)
{
    if (L <= 0 || N <= 0 || H_kv <= 0 || D <= 0) return 0;
    if (L > 8) return static_cast<int>(cudaErrorInvalidValue);

    dim3 grid(N, L, 1);
    if (D == 128) {
        dim3 block(128, 1, 1);
        mega::mega_draft_kv_rope_nvfp4_store_kernel<128><<<grid, block, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(kv_all_bf16),
            reinterpret_cast<const __nv_bfloat16*>(k_norm_w_bf16),
            cos_sin_cache,
            positions,
            cache_loc,
            full_to_swa_map,
            commit_lens,
            k_bufs,
            v_bufs,
            L, N, H_kv,
            stride_verify,
            is_swa_mask,
            rms_eps);
    } else if (D == 64) {
        dim3 block(64, 1, 1);
        mega::mega_draft_kv_rope_nvfp4_store_kernel<64><<<grid, block, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(kv_all_bf16),
            reinterpret_cast<const __nv_bfloat16*>(k_norm_w_bf16),
            cos_sin_cache,
            positions,
            cache_loc,
            full_to_swa_map,
            commit_lens,
            k_bufs,
            v_bufs,
            L, N, H_kv,
            stride_verify,
            is_swa_mask,
            rms_eps);
    } else {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    return static_cast<int>(cudaGetLastError());
}

} // extern "C"
