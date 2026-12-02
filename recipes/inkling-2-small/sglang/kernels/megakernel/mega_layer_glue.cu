// Inkling-2-Small SM121 (GB10) Per-Layer Glue Megakernels (Fusions 1A & 2)
//
// Fusion 1A (mega_post_attn_glue):
//   static W=4 attn_sconv + AttnRes(mlp_input, N_Q=1, normalize_values=True) + RMSNorm(mlp_norm)
//   Replaces 3 kernel launches with 1.
//
// Fusion 2 (mega_post_moe_glue):
//   static W=4 routed_sconv_epilogue (TX={float, bf16}) + AttnRes(attn_input, N_Q=1 or 3,
//   normalize_values=True) + RMSNorm(1 or 3)
//   Replaces 3 launches (local/final) or 5 launches (global) with 1.
//
// SM-Saturating Cooperative Split-D Architecture for GB10 (48 SMs, D=4608, T<=64):
//   - T <= 24 (splits = min(48 / T, max(1, D / 64)) >= 2):
//       Launches `tokens * splits <= 48` cooperative CTAs (192 threads = 6 warps/CTA,
//       100% warp-uniform for D=4608 at T=1,2,4,6,8,12,16,24) across all 48 GB10 SMs.
//       Pass 1: sconv + cache/window update + partial (sumsq, dot) -> L2 workspace + regs.
//       grid.sync()
//       Pass 2: reduce stats -> exact rstd/softmax -> accumulate o_q in regs -> partial norm_sumsq.
//       grid.sync()
//       Pass 3: reduce norm_sumsq -> fused RMSNorm straight from regs -> contiguous BF16 output.
//   - T >= 25 (splits == 1):
//       Regular non-cooperative launch of `tokens` CTAs (ZERO grid.sync() overhead!).
//
// 100% CUDAGraph safe (zero host syncs, zero dynamic allocs, fixed grids).

#include "megakernel_api.h"
#include "common_sm121.cuh"

namespace mega {

namespace {

constexpr int GLUE_THREADS = 192; // 6 warps; 4608 / (192 * 4) = 6 exact!
constexpr int GLUE_WARPS = GLUE_THREADS / 32;
constexpr int GLUE_MAX_SOURCES = 10; // supports up to 9 historical blocks + 1 new partial
constexpr int GLUE_SMEM_LAST_D = 4608;

__host__ __device__ __forceinline__ size_t glue_align_up_256(size_t n) {
    return (n + 255u) & ~static_cast<size_t>(255u);
}

__device__ __forceinline__ float glue_round_bf16(float v) {
    return __bfloat162float(__float2bfloat16_rn(v));
}

__device__ __forceinline__ uint2 load_bf16x4(const __nv_bfloat16* p) {
    return *reinterpret_cast<const uint2*>(p);
}

__device__ __forceinline__ void store_bf16x4(__nv_bfloat16* p, uint2 v) {
    *reinterpret_cast<uint2*>(p) = v;
}

__device__ __forceinline__ void bf16x4_to_f32x4(uint2 raw, float (&out)[4]) {
    __nv_bfloat162 lo = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
    __nv_bfloat162 hi = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
    float2 f01 = __bfloat1622float2(lo);
    float2 f23 = __bfloat1622float2(hi);
    out[0] = f01.x;
    out[1] = f01.y;
    out[2] = f23.x;
    out[3] = f23.y;
}

__device__ __forceinline__ uint2 f32x4_to_bf16x4(const float (&in)[4]) {
    __nv_bfloat162 lo = __float22bfloat162_rn(make_float2(in[0], in[1]));
    __nv_bfloat162 hi = __float22bfloat162_rn(make_float2(in[2], in[3]));
    uint2 raw;
    raw.x = *reinterpret_cast<const uint32_t*>(&lo);
    raw.y = *reinterpret_cast<const uint32_t*>(&hi);
    return raw;
}

__device__ __forceinline__ void load_f32x4(const float* p, float (&out)[4]) {
    if ((reinterpret_cast<uintptr_t>(p) & 15u) == 0u) {
        float4 v = *reinterpret_cast<const float4*>(p);
        out[0] = v.x;
        out[1] = v.y;
        out[2] = v.z;
        out[3] = v.w;
    } else {
        #pragma unroll
        for (int i = 0; i < 4; ++i) out[i] = p[i];
    }
}

__device__ __forceinline__ void load_mlp_vec4(
    const void* mlp_in, int mlp_is_fp32, int64_t idx, uint2& raw_bf16, float (&f)[4])
{
    if (mlp_is_fp32) {
        float tmp[4];
        load_f32x4(reinterpret_cast<const float*>(mlp_in) + idx, tmp);
        raw_bf16 = f32x4_to_bf16x4(tmp);
        bf16x4_to_f32x4(raw_bf16, f);
    } else {
        raw_bf16 = load_bf16x4(reinterpret_cast<const __nv_bfloat16*>(mlp_in) + idx);
        bf16x4_to_f32x4(raw_bf16, f);
    }
}

__device__ __forceinline__ void load_mlp_scalar(
    const void* mlp_in, int mlp_is_fp32, int64_t idx, __nv_bfloat16& raw_bf16, float& f)
{
    if (mlp_is_fp32) {
        raw_bf16 = __float2bfloat16_rn(reinterpret_cast<const float*>(mlp_in)[idx]);
        f = __bfloat162float(raw_bf16);
    } else {
        raw_bf16 = reinterpret_cast<const __nv_bfloat16*>(mlp_in)[idx];
        f = __bfloat162float(raw_bf16);
    }
}

// Load 4 columns x 4 taps of static [D, 4] bf16 sconv weights.
// wt[tap][v] = weight for column (col + v), tap in 0..3.
__device__ __forceinline__ void load_sconv_w4(
    const __nv_bfloat16* w, int col, float (&wt)[4][4])
{
    const __nv_bfloat16* wp = w + static_cast<int64_t>(col) * 4;
    if ((reinterpret_cast<uintptr_t>(wp) & 15u) == 0u) {
        uint4 a = *reinterpret_cast<const uint4*>(wp);
        uint4 b = *reinterpret_cast<const uint4*>(wp + 8);
        float c0[4], c1[4], c2[4], c3[4];
        bf16x4_to_f32x4(make_uint2(a.x, a.y), c0);
        bf16x4_to_f32x4(make_uint2(a.z, a.w), c1);
        bf16x4_to_f32x4(make_uint2(b.x, b.y), c2);
        bf16x4_to_f32x4(make_uint2(b.z, b.w), c3);
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            wt[t][0] = c0[t];
            wt[t][1] = c1[t];
            wt[t][2] = c2[t];
            wt[t][3] = c3[t];
        }
    } else {
        #pragma unroll
        for (int v = 0; v < 4; ++v) {
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                wt[t][v] = __bfloat162float(wp[v * 4 + t]);
            }
        }
    }
}

__device__ __forceinline__ void store_verify_window_vec4(
    __nv_bfloat16* win, int64_t offset, uint2 raw)
{
    __nv_bfloat16* dst = win + offset;
    if ((reinterpret_cast<uintptr_t>(dst) & 7u) == 0u) {
        store_bf16x4(dst, raw);
    } else {
        __nv_bfloat16 tmp[4];
        *reinterpret_cast<uint2*>(tmp) = raw;
        #pragma unroll
        for (int v = 0; v < 4; ++v) dst[v] = tmp[v];
    }
}

// Compute split column range [d_start, d_end) aligned to 4 elements.
__device__ __forceinline__ void compute_split_range(
    int D, int splits, int split_idx, int& d_start, int& d_end)
{
    if (splits == 1) {
        d_start = 0;
        d_end = D;
        return;
    }
    int n_vec4 = (D + 3) >> 2;
    int base = n_vec4 / splits;
    int rem = n_vec4 - base * splits;
    int v4_start = split_idx * base + (split_idx < rem ? split_idx : rem);
    int v4_end = v4_start + base + (split_idx < rem ? 1 : 0);
    d_start = v4_start << 2;
    int end_raw = v4_end << 2;
    d_end = (end_raw < D) ? end_raw : D;
}

// Compute sconv for 4 contiguous columns [col..col+3] in Fusion 1A (Post-Attn).
// Writes attn_conv_out_bf16, updates decode cache or verify window, returns last_src[0..3] in fp32.
__device__ __forceinline__ void sconv_post_attn_vec4(
    const __nv_bfloat16* attn_in,
    const __nv_bfloat16* sconv_w,
    __nv_bfloat16* slot_cache,
    __nv_bfloat16* track_dest,
    __nv_bfloat16* verify_win,
    __nv_bfloat16* attn_conv_out,
    const __nv_bfloat16* partial_src,
    int row, int seq, int bos, int col, int D,
    int64_t sc1, int64_t swb, int64_t swt, int64_t sww,
    bool is_decode, bool write_window, bool in_pool, bool has_cache,
    bool is_boundary, float sconv_scale,
    float (&last_f)[4])
{
    uint2 lc1 = make_uint2(0u, 0u);
    uint2 lc2 = make_uint2(0u, 0u);
    uint2 lc3 = make_uint2(0u, 0u);
    const bool read_cache = write_window ? in_pool : has_cache;
    if (read_cache) {
        if (row - 3 < bos) lc3 = load_bf16x4(slot_cache + static_cast<int64_t>(row - bos) * sc1 + col);
        if (row - 2 < bos) lc2 = load_bf16x4(slot_cache + static_cast<int64_t>(row - bos + 1) * sc1 + col);
        if (row - 1 < bos) lc1 = load_bf16x4(slot_cache + static_cast<int64_t>(row - bos + 2) * sc1 + col);
    }

    float wt[4][4];
    load_sconv_w4(sconv_w, col, wt);

    const uint2 cur_raw = load_bf16x4(attn_in + static_cast<int64_t>(row) * D + col);
    float cur_f[4];
    bf16x4_to_f32x4(cur_raw, cur_f);

    const bool do_win = write_window && in_pool && (verify_win != nullptr);
    const int64_t win_base = do_win
        ? (static_cast<int64_t>(seq) * swb + static_cast<int64_t>(row - bos) * swt + col)
        : 0;

    float acc[4];

    // tap = 0, lag = 3
    {
        float vf[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (!is_decode && (row - 3 >= bos)) {
            uint2 vr = load_bf16x4(attn_in + static_cast<int64_t>(row - 3) * D + col);
            bf16x4_to_f32x4(vr, vf);
        } else if (has_cache) {
            bf16x4_to_f32x4(lc3, vf);
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) acc[i] = __fmaf_rn(vf[i], wt[0][i], 0.0f);
    }

    // tap = 1, lag = 2
    {
        uint2 vr = lc2;
        float vf[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (!is_decode && (row - 2 >= bos)) {
            vr = load_bf16x4(attn_in + static_cast<int64_t>(row - 2) * D + col);
            bf16x4_to_f32x4(vr, vf);
        } else if (has_cache) {
            bf16x4_to_f32x4(lc2, vf);
        }
        if (do_win) store_verify_window_vec4(verify_win, win_base, vr);
        #pragma unroll
        for (int i = 0; i < 4; ++i) acc[i] = __fmaf_rn(vf[i], wt[1][i], acc[i]);
    }

    // tap = 2, lag = 1
    {
        uint2 vr = lc1;
        float vf[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (!is_decode && (row - 1 >= bos)) {
            vr = load_bf16x4(attn_in + static_cast<int64_t>(row - 1) * D + col);
            bf16x4_to_f32x4(vr, vf);
        } else if (has_cache) {
            bf16x4_to_f32x4(lc1, vf);
        }
        if (do_win) store_verify_window_vec4(verify_win, win_base + sww, vr);
        #pragma unroll
        for (int i = 0; i < 4; ++i) acc[i] = __fmaf_rn(vf[i], wt[2][i], acc[i]);
    }

    // tap = 3, lag = 0
    if (do_win) store_verify_window_vec4(verify_win, win_base + 2 * sww, cur_raw);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        acc[i] = __fmaf_rn(cur_f[i], wt[3][i], acc[i]);
        acc[i] = __fmul_rn(__fadd_rn(acc[i], cur_f[i]), sconv_scale);
    }

    // Decode cache shift
    if (is_decode && has_cache) {
        store_bf16x4(slot_cache + col, lc2);
        store_bf16x4(slot_cache + sc1 + col, lc1);
        store_bf16x4(slot_cache + 2 * sc1 + col, cur_raw);
        if (track_dest != nullptr) {
            store_bf16x4(track_dest + col, lc2);
            store_bf16x4(track_dest + sc1 + col, lc1);
            store_bf16x4(track_dest + 2 * sc1 + col, cur_raw);
        }
    }

    const uint2 conv_raw = f32x4_to_bf16x4(acc);
    store_bf16x4(attn_conv_out + static_cast<int64_t>(row) * D + col, conv_raw);
    float conv_f[4];
    bf16x4_to_f32x4(conv_raw, conv_f);

    if (!is_boundary) {
        uint2 p_raw = load_bf16x4(partial_src + static_cast<int64_t>(row) * D + col);
        float p_f[4];
        bf16x4_to_f32x4(p_raw, p_f);
        #pragma unroll
        for (int i = 0; i < 4; ++i) last_f[i] = __fadd_rn(p_f[i], conv_f[i]);
    } else {
        #pragma unroll
        for (int i = 0; i < 4; ++i) last_f[i] = conv_f[i];
    }
}

// Scalar tail helper for Fusion 1A (only executed when D % 4 != 0).
__device__ __forceinline__ float sconv_post_attn_scalar(
    const __nv_bfloat16* attn_in,
    const __nv_bfloat16* sconv_w,
    __nv_bfloat16* slot_cache,
    __nv_bfloat16* track_dest,
    __nv_bfloat16* verify_win,
    __nv_bfloat16* attn_conv_out,
    const __nv_bfloat16* partial_src,
    int row, int seq, int bos, int c, int D,
    int64_t sc1, int64_t swb, int64_t swt, int64_t sww,
    bool is_decode, bool write_window, bool in_pool, bool has_cache,
    bool is_boundary, float sconv_scale)
{
    __nv_bfloat16 lc1 = __float2bfloat16_rn(0.0f);
    __nv_bfloat16 lc2 = __float2bfloat16_rn(0.0f);
    __nv_bfloat16 lc3 = __float2bfloat16_rn(0.0f);
    const bool read_cache = write_window ? in_pool : has_cache;
    if (read_cache) {
        if (row - 3 < bos) lc3 = slot_cache[static_cast<int64_t>(row - bos) * sc1 + c];
        if (row - 2 < bos) lc2 = slot_cache[static_cast<int64_t>(row - bos + 1) * sc1 + c];
        if (row - 1 < bos) lc1 = slot_cache[static_cast<int64_t>(row - bos + 2) * sc1 + c];
    }
    const __nv_bfloat16* wp = sconv_w + static_cast<int64_t>(c) * 4;
    const __nv_bfloat16 cur_r = attn_in[static_cast<int64_t>(row) * D + c];
    const float cur_f = __bfloat162float(cur_r);

    const bool do_win = write_window && in_pool && (verify_win != nullptr);
    const int64_t win_base = do_win
        ? (static_cast<int64_t>(seq) * swb + static_cast<int64_t>(row - bos) * swt + c)
        : 0;

    float v3 = (!is_decode && (row - 3 >= bos))
        ? __bfloat162float(attn_in[static_cast<int64_t>(row - 3) * D + c])
        : (has_cache ? __bfloat162float(lc3) : 0.0f);
    float acc = __fmaf_rn(v3, __bfloat162float(wp[0]), 0.0f);

    __nv_bfloat16 vr2 = lc2;
    float v2 = 0.0f;
    if (!is_decode && (row - 2 >= bos)) {
        vr2 = attn_in[static_cast<int64_t>(row - 2) * D + c];
        v2 = __bfloat162float(vr2);
    } else if (has_cache) {
        v2 = __bfloat162float(lc2);
    }
    if (do_win) verify_win[win_base] = vr2;
    acc = __fmaf_rn(v2, __bfloat162float(wp[1]), acc);

    __nv_bfloat16 vr1 = lc1;
    float v1 = 0.0f;
    if (!is_decode && (row - 1 >= bos)) {
        vr1 = attn_in[static_cast<int64_t>(row - 1) * D + c];
        v1 = __bfloat162float(vr1);
    } else if (has_cache) {
        v1 = __bfloat162float(lc1);
    }
    if (do_win) verify_win[win_base + sww] = vr1;
    acc = __fmaf_rn(v1, __bfloat162float(wp[2]), acc);

    if (do_win) verify_win[win_base + 2 * sww] = cur_r;
    acc = __fmaf_rn(cur_f, __bfloat162float(wp[3]), acc);
    acc = __fmul_rn(__fadd_rn(acc, cur_f), sconv_scale);

    if (is_decode && has_cache) {
        slot_cache[c] = lc2;
        slot_cache[sc1 + c] = lc1;
        slot_cache[2 * sc1 + c] = cur_r;
        if (track_dest != nullptr) {
            track_dest[c] = lc2;
            track_dest[sc1 + c] = lc1;
            track_dest[2 * sc1 + c] = cur_r;
        }
    }

    __nv_bfloat16 conv_r = __float2bfloat16_rn(acc);
    attn_conv_out[static_cast<int64_t>(row) * D + c] = conv_r;
    float conv_f = __bfloat162float(conv_r);
    if (!is_boundary) {
        return __fadd_rn(__bfloat162float(partial_src[static_cast<int64_t>(row) * D + c]), conv_f);
    }
    return conv_f;
}

// Compute sconv epilogue for 4 contiguous columns [col..col+3] in Fusion 2 (Post-MoE).
// Writes new_partial_out_bf16, updates decode cache or verify window, returns new_partial in raw bf16 & fp32.
__device__ __forceinline__ void sconv_post_moe_vec4(
    const void* mlp_in, int mlp_is_fp32,
    const __nv_bfloat16* attn_conv,
    const __nv_bfloat16* old_partial,
    const __nv_bfloat16* sconv_w,
    __nv_bfloat16* slot_cache,
    __nv_bfloat16* track_dest,
    __nv_bfloat16* verify_win,
    __nv_bfloat16* new_partial_out,
    int row, int seq, int bos, int col, int D,
    int64_t sc1, int64_t swb, int64_t swt, int64_t sww,
    bool is_decode, bool write_window, bool in_pool, bool has_cache,
    bool is_boundary, float sconv_scale,
    uint2& new_p_raw, float (&last_f)[4])
{
    uint2 lc1 = make_uint2(0u, 0u);
    uint2 lc2 = make_uint2(0u, 0u);
    uint2 lc3 = make_uint2(0u, 0u);
    const bool read_cache = write_window ? in_pool : has_cache;
    if (read_cache) {
        if (row - 3 < bos) lc3 = load_bf16x4(slot_cache + static_cast<int64_t>(row - bos) * sc1 + col);
        if (row - 2 < bos) lc2 = load_bf16x4(slot_cache + static_cast<int64_t>(row - bos + 1) * sc1 + col);
        if (row - 1 < bos) lc1 = load_bf16x4(slot_cache + static_cast<int64_t>(row - bos + 2) * sc1 + col);
    }

    float wt[4][4];
    load_sconv_w4(sconv_w, col, wt);

    uint2 cur_raw;
    float cur_f[4];
    load_mlp_vec4(mlp_in, mlp_is_fp32, static_cast<int64_t>(row) * D + col, cur_raw, cur_f);

    const bool do_win = write_window && in_pool && (verify_win != nullptr);
    const int64_t win_base = do_win
        ? (static_cast<int64_t>(seq) * swb + static_cast<int64_t>(row - bos) * swt + col)
        : 0;

    float acc[4];

    // tap = 0, lag = 3
    {
        float vf[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (!is_decode && (row - 3 >= bos)) {
            uint2 dummy_raw;
            load_mlp_vec4(mlp_in, mlp_is_fp32, static_cast<int64_t>(row - 3) * D + col, dummy_raw, vf);
        } else if (has_cache) {
            bf16x4_to_f32x4(lc3, vf);
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) acc[i] = __fmaf_rn(vf[i], wt[0][i], 0.0f);
    }

    // tap = 1, lag = 2
    {
        uint2 vr = lc2;
        float vf[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (!is_decode && (row - 2 >= bos)) {
            load_mlp_vec4(mlp_in, mlp_is_fp32, static_cast<int64_t>(row - 2) * D + col, vr, vf);
        } else if (has_cache) {
            bf16x4_to_f32x4(lc2, vf);
        }
        if (do_win) store_verify_window_vec4(verify_win, win_base, vr);
        #pragma unroll
        for (int i = 0; i < 4; ++i) acc[i] = __fmaf_rn(vf[i], wt[1][i], acc[i]);
    }

    // tap = 2, lag = 1
    {
        uint2 vr = lc1;
        float vf[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (!is_decode && (row - 1 >= bos)) {
            load_mlp_vec4(mlp_in, mlp_is_fp32, static_cast<int64_t>(row - 1) * D + col, vr, vf);
        } else if (has_cache) {
            bf16x4_to_f32x4(lc1, vf);
        }
        if (do_win) store_verify_window_vec4(verify_win, win_base + sww, vr);
        #pragma unroll
        for (int i = 0; i < 4; ++i) acc[i] = __fmaf_rn(vf[i], wt[2][i], acc[i]);
    }

    // tap = 3, lag = 0
    if (do_win) store_verify_window_vec4(verify_win, win_base + 2 * sww, cur_raw);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        acc[i] = __fmaf_rn(cur_f[i], wt[3][i], acc[i]);
        acc[i] = __fmul_rn(__fadd_rn(acc[i], cur_f[i]), sconv_scale);
    }

    // Decode cache shift
    if (is_decode && has_cache) {
        store_bf16x4(slot_cache + col, lc2);
        store_bf16x4(slot_cache + sc1 + col, lc1);
        store_bf16x4(slot_cache + 2 * sc1 + col, cur_raw);
        if (track_dest != nullptr) {
            store_bf16x4(track_dest + col, lc2);
            store_bf16x4(track_dest + sc1 + col, lc1);
            store_bf16x4(track_dest + 2 * sc1 + col, cur_raw);
        }
    }

    const int64_t row_off = static_cast<int64_t>(row) * D + col;
    uint2 ac_raw = load_bf16x4(attn_conv + row_off);
    float ac_f[4];
    bf16x4_to_f32x4(ac_raw, ac_f);

    float total[4];
    if (!is_boundary) {
        uint2 op_raw = load_bf16x4(old_partial + row_off);
        float op_f[4];
        bf16x4_to_f32x4(op_raw, op_f);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float cv = mlp_is_fp32 ? acc[i] : glue_round_bf16(acc[i]);
            total[i] = __fadd_rn(__fadd_rn(__fadd_rn(0.0f, op_f[i]), ac_f[i]), cv);
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float cv = mlp_is_fp32 ? acc[i] : glue_round_bf16(acc[i]);
            total[i] = __fadd_rn(ac_f[i], cv);
        }
    }

    new_p_raw = f32x4_to_bf16x4(total);
    store_bf16x4(new_partial_out + row_off, new_p_raw);
    bf16x4_to_f32x4(new_p_raw, last_f);
}

// Scalar tail helper for Fusion 2 (only executed when D % 4 != 0).
__device__ __forceinline__ __nv_bfloat16 sconv_post_moe_scalar(
    const void* mlp_in, int mlp_is_fp32,
    const __nv_bfloat16* attn_conv,
    const __nv_bfloat16* old_partial,
    const __nv_bfloat16* sconv_w,
    __nv_bfloat16* slot_cache,
    __nv_bfloat16* track_dest,
    __nv_bfloat16* verify_win,
    __nv_bfloat16* new_partial_out,
    int row, int seq, int bos, int c, int D,
    int64_t sc1, int64_t swb, int64_t swt, int64_t sww,
    bool is_decode, bool write_window, bool in_pool, bool has_cache,
    bool is_boundary, float sconv_scale)
{
    __nv_bfloat16 lc1 = __float2bfloat16_rn(0.0f);
    __nv_bfloat16 lc2 = __float2bfloat16_rn(0.0f);
    __nv_bfloat16 lc3 = __float2bfloat16_rn(0.0f);
    const bool read_cache = write_window ? in_pool : has_cache;
    if (read_cache) {
        if (row - 3 < bos) lc3 = slot_cache[static_cast<int64_t>(row - bos) * sc1 + c];
        if (row - 2 < bos) lc2 = slot_cache[static_cast<int64_t>(row - bos + 1) * sc1 + c];
        if (row - 1 < bos) lc1 = slot_cache[static_cast<int64_t>(row - bos + 2) * sc1 + c];
    }
    const __nv_bfloat16* wp = sconv_w + static_cast<int64_t>(c) * 4;

    __nv_bfloat16 cur_r;
    float cur_f;
    load_mlp_scalar(mlp_in, mlp_is_fp32, static_cast<int64_t>(row) * D + c, cur_r, cur_f);

    const bool do_win = write_window && in_pool && (verify_win != nullptr);
    const int64_t win_base = do_win
        ? (static_cast<int64_t>(seq) * swb + static_cast<int64_t>(row - bos) * swt + c)
        : 0;

    float v3 = 0.0f;
    if (!is_decode && (row - 3 >= bos)) {
        __nv_bfloat16 dr;
        load_mlp_scalar(mlp_in, mlp_is_fp32, static_cast<int64_t>(row - 3) * D + c, dr, v3);
    } else if (has_cache) {
        v3 = __bfloat162float(lc3);
    }
    float acc = __fmaf_rn(v3, __bfloat162float(wp[0]), 0.0f);

    __nv_bfloat16 vr2 = lc2;
    float v2 = 0.0f;
    if (!is_decode && (row - 2 >= bos)) {
        load_mlp_scalar(mlp_in, mlp_is_fp32, static_cast<int64_t>(row - 2) * D + c, vr2, v2);
    } else if (has_cache) {
        v2 = __bfloat162float(lc2);
    }
    if (do_win) verify_win[win_base] = vr2;
    acc = __fmaf_rn(v2, __bfloat162float(wp[1]), acc);

    __nv_bfloat16 vr1 = lc1;
    float v1 = 0.0f;
    if (!is_decode && (row - 1 >= bos)) {
        load_mlp_scalar(mlp_in, mlp_is_fp32, static_cast<int64_t>(row - 1) * D + c, vr1, v1);
    } else if (has_cache) {
        v1 = __bfloat162float(lc1);
    }
    if (do_win) verify_win[win_base + sww] = vr1;
    acc = __fmaf_rn(v1, __bfloat162float(wp[2]), acc);

    if (do_win) verify_win[win_base + 2 * sww] = cur_r;
    acc = __fmaf_rn(cur_f, __bfloat162float(wp[3]), acc);
    acc = __fmul_rn(__fadd_rn(acc, cur_f), sconv_scale);

    if (is_decode && has_cache) {
        slot_cache[c] = lc2;
        slot_cache[sc1 + c] = lc1;
        slot_cache[2 * sc1 + c] = cur_r;
        if (track_dest != nullptr) {
            track_dest[c] = lc2;
            track_dest[sc1 + c] = lc1;
            track_dest[2 * sc1 + c] = cur_r;
        }
    }

    const int64_t row_off = static_cast<int64_t>(row) * D + c;
    float ac_f = __bfloat162float(attn_conv[row_off]);
    float cv = mlp_is_fp32 ? acc : glue_round_bf16(acc);
    float total = !is_boundary
        ? __fadd_rn(__fadd_rn(__fadd_rn(0.0f, __bfloat162float(old_partial[row_off])), ac_f), cv)
        : __fadd_rn(ac_f, cv);
    __nv_bfloat16 new_p = __float2bfloat16_rn(total);
    new_partial_out[row_off] = new_p;
    return new_p;
}

// ============================================================================
// Fusion 1A: Post-Attn Glue Kernel Parameters & Implementation
// ============================================================================
struct PostAttnParams {
    const __nv_bfloat16* attn_in;
    const __nv_bfloat16* sconv_w;
    __nv_bfloat16* conv_cache;
    __nv_bfloat16* verify_window;
    const int64_t* safe_idx;
    const uint8_t* cache_mask;
    const int64_t* cu_seqlens;
    const int32_t* seq_idx;
    const uint8_t* track_mask;
    const int64_t* track_indices;
    MegaSrcPtrs9 src_ptrs;
    const float* attn_res_q;
    const __nv_bfloat16* mlp_norm_w;
    __nv_bfloat16* attn_conv_out;
    __nv_bfloat16* mlp_norm_out;
    float* ws_stats;
    float* ws_nsq;
    int64_t swb, swt, sww;
    int tokens, D, splits;
    int num_sources;
    int is_boundary;
    int is_decode;
    int write_window;
    float sconv_scale;
    float rms_eps;
};

// Fast register/SMEM-resident Fusion 1A kernel (MAX_VEC4 in {1, 3, 6}).
// - COOP=true,  MAX_VEC4=1: T=1..8  (<=768 cols/CTA, last_src & o in regs, ~0.8 KB SMEM)
// - COOP=true,  MAX_VEC4=3: T=9..24 (<=2304 cols/CTA, last_src & o in regs, ~0.8 KB SMEM)
// - COOP=false, MAX_VEC4=6: T>=25   (<=4608 cols/CTA, last_src in SMEM 18 KB, o in regs)
template <bool COOP, int MAX_VEC4>
__global__ void __launch_bounds__(GLUE_THREADS, 2)
mega_post_attn_glue_kernel(PostAttnParams p) {
    constexpr bool LAST_IN_SMEM = (!COOP && MAX_VEC4 == 6);
    constexpr int REG_LAST_ITERS = LAST_IN_SMEM ? 1 : MAX_VEC4;

    __shared__ float s_red[GLUE_MAX_SOURCES][2][GLUE_WARPS];
    __shared__ float s_stat[GLUE_MAX_SOURCES][2]; // [n][0]=rstd, [n][1]=dot
    __shared__ float s_p[GLUE_MAX_SOURCES];       // p[n] = e[n] * rstd[n]
    __shared__ float s_inv;
    __shared__ float s_nsq[GLUE_WARPS];
    __shared__ float s_nrstd;
    __shared__ float s_last[LAST_IN_SMEM ? GLUE_SMEM_LAST_D : 1];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const int bid = blockIdx.x;
    const int tok = COOP ? (bid / p.splits) : bid;
    const int split_idx = COOP ? (bid - tok * p.splits) : 0;

    int d_start, d_end;
    compute_split_range(p.D, COOP ? p.splits : 1, split_idx, d_start, d_end);

    const int seq = p.is_decode ? tok : p.seq_idx[tok];
    const int bos = p.is_decode ? tok : static_cast<int>(p.cu_seqlens[seq]);
    const int64_t slot = p.safe_idx[seq];
    const bool in_pool = (p.cache_mask[seq] != 0);
    const bool has_cache = in_pool && (slot > 0);
    const int64_t sc1 = static_cast<int64_t>(p.D);
    const int64_t sc0 = static_cast<int64_t>(3) * sc1;
    __nv_bfloat16* slot_cache = p.conv_cache + slot * sc0;
    __nv_bfloat16* track_dest =
        (p.is_decode && has_cache && p.track_mask != nullptr && p.track_mask[seq] != 0)
            ? (p.conv_cache + p.track_indices[seq] * sc0)
            : nullptr;

    const int N = p.num_sources;
    const __nv_bfloat16* partial_src =
        (!p.is_boundary) ? reinterpret_cast<const __nv_bfloat16*>(p.src_ptrs.ptrs[N - 1]) : nullptr;

    float reg_last[REG_LAST_ITERS][4];
    float reg_q[4];
    if constexpr (MAX_VEC4 == 1) {
        const int col0 = d_start + tid * 4;
        if (col0 + 4 <= d_end) {
            load_f32x4(p.attn_res_q + col0, reg_q);
        } else if (col0 < d_end) {
            #pragma unroll
            for (int v = 0; v < 4; ++v) {
                reg_q[v] = (col0 + v < d_end) ? p.attn_res_q[col0 + v] : 0.0f;
            }
        }
    }

    // ---- PASS 1: sconv (source N-1) + partial (sumsq, dot) for all sources 0..N-1 ----
    {
        float r_sq = 0.0f;
        float r_dot = 0.0f;
        #pragma unroll
        for (int it = 0; it < MAX_VEC4; ++it) {
            const int col = d_start + (it * GLUE_THREADS + tid) * 4;
            if (col + 4 <= d_end) {
                float lf[4];
                sconv_post_attn_vec4(
                    p.attn_in, p.sconv_w, slot_cache, track_dest, p.verify_window,
                    p.attn_conv_out, partial_src,
                    tok, seq, bos, col, p.D, sc1, p.swb, p.swt, p.sww,
                    p.is_decode != 0, p.write_window != 0, in_pool, has_cache,
                    p.is_boundary != 0, p.sconv_scale, lf);
                float qf[4];
                if constexpr (MAX_VEC4 == 1) {
                    #pragma unroll
                    for (int v = 0; v < 4; ++v) qf[v] = reg_q[v];
                } else {
                    load_f32x4(p.attn_res_q + col, qf);
                }
                #pragma unroll
                for (int v = 0; v < 4; ++v) {
                    if constexpr (LAST_IN_SMEM) {
                        s_last[col + v] = lf[v];
                    } else {
                        reg_last[it][v] = lf[v];
                    }
                    r_sq = __fmaf_rn(lf[v], lf[v], r_sq);
                    r_dot = __fmaf_rn(lf[v], qf[v], r_dot);
                }
            } else if (col < d_end) {
                #pragma unroll
                for (int v = 0; v < 4; ++v) {
                    if (col + v < d_end) {
                        float lf = sconv_post_attn_scalar(
                            p.attn_in, p.sconv_w, slot_cache, track_dest, p.verify_window,
                            p.attn_conv_out, partial_src,
                            tok, seq, bos, col + v, p.D, sc1, p.swb, p.swt, p.sww,
                            p.is_decode != 0, p.write_window != 0, in_pool, has_cache,
                            p.is_boundary != 0, p.sconv_scale);
                        float qf = (MAX_VEC4 == 1) ? reg_q[v] : p.attn_res_q[col + v];
                        if constexpr (LAST_IN_SMEM) {
                            s_last[col + v] = lf;
                        } else {
                            reg_last[it][v] = lf;
                        }
                        r_sq = __fmaf_rn(lf, lf, r_sq);
                        r_dot = __fmaf_rn(lf, qf, r_dot);
                    }
                }
            }
        }
        r_sq = warp_reduce_sum(r_sq);
        r_dot = warp_reduce_sum(r_dot);
        if (lane == 0) {
            s_red[N - 1][0][warp] = r_sq;
            s_red[N - 1][1][warp] = r_dot;
        }
    }

    // Historical sources n = 0 .. N-2
    for (int n = 0; n < N - 1; ++n) {
        const __nv_bfloat16* x_row =
            reinterpret_cast<const __nv_bfloat16*>(p.src_ptrs.ptrs[n]) + static_cast<int64_t>(tok) * p.D;
        float r_sq = 0.0f;
        float r_dot = 0.0f;
        #pragma unroll
        for (int it = 0; it < MAX_VEC4; ++it) {
            const int col = d_start + (it * GLUE_THREADS + tid) * 4;
            if (col + 4 <= d_end) {
                float xf[4], qf[4];
                bf16x4_to_f32x4(load_bf16x4(x_row + col), xf);
                if constexpr (MAX_VEC4 == 1) {
                    #pragma unroll
                    for (int v = 0; v < 4; ++v) qf[v] = reg_q[v];
                } else {
                    load_f32x4(p.attn_res_q + col, qf);
                }
                #pragma unroll
                for (int v = 0; v < 4; ++v) {
                    r_sq = __fmaf_rn(xf[v], xf[v], r_sq);
                    r_dot = __fmaf_rn(xf[v], qf[v], r_dot);
                }
            } else if (col < d_end) {
                #pragma unroll
                for (int v = 0; v < 4; ++v) {
                    if (col + v < d_end) {
                        float xf = __bfloat162float(x_row[col + v]);
                        float qf = (MAX_VEC4 == 1) ? reg_q[v] : p.attn_res_q[col + v];
                        r_sq = __fmaf_rn(xf, xf, r_sq);
                        r_dot = __fmaf_rn(xf, qf, r_dot);
                    }
                }
            }
        }
        r_sq = warp_reduce_sum(r_sq);
        r_dot = warp_reduce_sum(r_dot);
        if (lane == 0) {
            s_red[n][0][warp] = r_sq;
            s_red[n][1][warp] = r_dot;
        }
    }

    __syncthreads();

    const float inv_D = __fdiv_rn(1.0f, static_cast<float>(p.D));

    if constexpr (COOP) {
        if (tid < N * 2) {
            int n = tid >> 1;
            int slot_s = tid & 1;
            float acc = 0.0f;
            #pragma unroll
            for (int w = 0; w < GLUE_WARPS; ++w) acc = __fadd_rn(acc, s_red[n][slot_s][w]);
            p.ws_stats[(static_cast<int64_t>(tok) * p.splits + split_idx) * (N * 2) + tid] = acc;
        }
        cooperative_groups::this_grid().sync();

        if (tid < N * 2) {
            int n = tid >> 1;
            int slot_s = tid & 1;
            float acc = 0.0f;
            const int64_t base = static_cast<int64_t>(tok) * p.splits * (N * 2) + tid;
            for (int s = 0; s < p.splits; ++s) {
                acc = __fadd_rn(acc, p.ws_stats[base + static_cast<int64_t>(s) * (N * 2)]);
            }
            if (slot_s == 0) {
                acc = rsqrtf(__fmaf_rn(acc, inv_D, p.rms_eps));
            }
            s_stat[n][slot_s] = acc;
        }
    } else {
        if (tid < N * 2) {
            int n = tid >> 1;
            int slot_s = tid & 1;
            float acc = 0.0f;
            #pragma unroll
            for (int w = 0; w < GLUE_WARPS; ++w) acc = __fadd_rn(acc, s_red[n][slot_s][w]);
            if (slot_s == 0) {
                acc = rsqrtf(__fmaf_rn(acc, inv_D, p.rms_eps));
            }
            s_stat[n][slot_s] = acc;
        }
    }

    __syncthreads();

    // Softmax for q = 0
    if (tid == 0) {
        float max_l = -INFINITY;
        for (int n = 0; n < N; ++n) {
            float logit = __fmul_rn(s_stat[n][1], s_stat[n][0]);
            max_l = fmaxf(max_l, logit);
        }
        float sum_e = 0.0f;
        for (int n = 0; n < N; ++n) {
            float e = __expf(__fmaf_rn(s_stat[n][1], s_stat[n][0], -max_l));
            s_p[n] = __fmul_rn(e, s_stat[n][0]); // normalize_values = True
            sum_e = __fadd_rn(sum_e, e);
        }
        s_inv = __fdiv_rn(1.0f, sum_e);
    }

    __syncthreads();

    // ---- PASS 2: Weighted combine in registers + partial RMSNorm sumsq ----
    float o[MAX_VEC4][4];
    #pragma unroll
    for (int it = 0; it < MAX_VEC4; ++it) {
        #pragma unroll
        for (int v = 0; v < 4; ++v) o[it][v] = 0.0f;
    }

    for (int n = 0; n < N - 1; ++n) {
        const float pn = s_p[n];
        const __nv_bfloat16* x_row =
            reinterpret_cast<const __nv_bfloat16*>(p.src_ptrs.ptrs[n]) + static_cast<int64_t>(tok) * p.D;
        #pragma unroll
        for (int it = 0; it < MAX_VEC4; ++it) {
            const int col = d_start + (it * GLUE_THREADS + tid) * 4;
            if (col + 4 <= d_end) {
                float xf[4];
                bf16x4_to_f32x4(load_bf16x4(x_row + col), xf);
                #pragma unroll
                for (int v = 0; v < 4; ++v) o[it][v] = __fmaf_rn(pn, xf[v], o[it][v]);
            } else if (col < d_end) {
                #pragma unroll
                for (int v = 0; v < 4; ++v) {
                    if (col + v < d_end) {
                        o[it][v] = __fmaf_rn(pn, __bfloat162float(x_row[col + v]), o[it][v]);
                    }
                }
            }
        }
    }

    // Source N-1 (last_src from regs or SMEM) + scale by s_inv + norm sumsq
    {
        const float p_last = s_p[N - 1];
        const float inv_q = s_inv;
        float r_nsq = 0.0f;
        #pragma unroll
        for (int it = 0; it < MAX_VEC4; ++it) {
            const int col = d_start + (it * GLUE_THREADS + tid) * 4;
            if (col + 4 <= d_end) {
                #pragma unroll
                for (int v = 0; v < 4; ++v) {
                    float lf = LAST_IN_SMEM ? s_last[col + v] : reg_last[LAST_IN_SMEM ? 0 : it][v];
                    float val = __fmul_rn(__fmaf_rn(p_last, lf, o[it][v]), inv_q);
                    o[it][v] = val;
                    r_nsq = __fmaf_rn(val, val, r_nsq);
                }
            } else if (col < d_end) {
                #pragma unroll
                for (int v = 0; v < 4; ++v) {
                    if (col + v < d_end) {
                        float lf = LAST_IN_SMEM ? s_last[col + v] : reg_last[LAST_IN_SMEM ? 0 : it][v];
                        float val = __fmul_rn(__fmaf_rn(p_last, lf, o[it][v]), inv_q);
                        o[it][v] = val;
                        r_nsq = __fmaf_rn(val, val, r_nsq);
                    }
                }
            }
        }
        r_nsq = warp_reduce_sum(r_nsq);
        if (lane == 0) s_nsq[warp] = r_nsq;
    }

    __syncthreads();

    if constexpr (COOP) {
        if (tid == 0) {
            float acc = 0.0f;
            #pragma unroll
            for (int w = 0; w < GLUE_WARPS; ++w) acc = __fadd_rn(acc, s_nsq[w]);
            p.ws_nsq[static_cast<int64_t>(tok) * p.splits + split_idx] = acc;
        }
        cooperative_groups::this_grid().sync();
        if (tid == 0) {
            float total_sq = 0.0f;
            const int64_t base = static_cast<int64_t>(tok) * p.splits;
            for (int s = 0; s < p.splits; ++s) {
                total_sq = __fadd_rn(total_sq, p.ws_nsq[base + s]);
            }
            s_nrstd = rsqrtf(__fadd_rn(__fdiv_rn(total_sq, static_cast<float>(p.D)), p.rms_eps));
        }
    } else {
        if (tid == 0) {
            float total_sq = 0.0f;
            #pragma unroll
            for (int w = 0; w < GLUE_WARPS; ++w) total_sq = __fadd_rn(total_sq, s_nsq[w]);
            s_nrstd = rsqrtf(__fadd_rn(__fdiv_rn(total_sq, static_cast<float>(p.D)), p.rms_eps));
        }
    }

    __syncthreads();

    // ---- PASS 3: RMSNorm epilogue straight from registers -> BF16 GMEM ----
    {
        const float nrstd = s_nrstd;
        __nv_bfloat16* out_row = p.mlp_norm_out + static_cast<int64_t>(tok) * p.D;
        #pragma unroll
        for (int it = 0; it < MAX_VEC4; ++it) {
            const int col = d_start + (it * GLUE_THREADS + tid) * 4;
            if (col + 4 <= d_end) {
                float wf[4];
                bf16x4_to_f32x4(load_bf16x4(p.mlp_norm_w + col), wf);
                float yf[4];
                #pragma unroll
                for (int v = 0; v < 4; ++v) {
                    yf[v] = __fmul_rn(__fmul_rn(o[it][v], nrstd), wf[v]);
                }
                store_bf16x4(out_row + col, f32x4_to_bf16x4(yf));
            } else if (col < d_end) {
                #pragma unroll
                for (int v = 0; v < 4; ++v) {
                    if (col + v < d_end) {
                        float wf = __bfloat162float(p.mlp_norm_w[col + v]);
                        out_row[col + v] = __float2bfloat16_rn(__fmul_rn(__fmul_rn(o[it][v], nrstd), wf));
                    }
                }
            }
        }
    }
}

// Generic streaming fallback for Fusion 1A when D > 4608 (arbitrary D, 0 spill, <2 KB SMEM).
template <bool COOP>
__global__ void __launch_bounds__(GLUE_THREADS, 2)
mega_post_attn_glue_generic_kernel(PostAttnParams p) {
    __shared__ float s_red[GLUE_MAX_SOURCES][2][GLUE_WARPS];
    __shared__ float s_stat[GLUE_MAX_SOURCES][2];
    __shared__ float s_p[GLUE_MAX_SOURCES];
    __shared__ float s_inv;
    __shared__ float s_nsq[GLUE_WARPS];
    __shared__ float s_nrstd;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int bid = blockIdx.x;
    const int tok = COOP ? (bid / p.splits) : bid;
    const int split_idx = COOP ? (bid - tok * p.splits) : 0;

    int d_start, d_end;
    compute_split_range(p.D, COOP ? p.splits : 1, split_idx, d_start, d_end);

    const int seq = p.is_decode ? tok : p.seq_idx[tok];
    const int bos = p.is_decode ? tok : static_cast<int>(p.cu_seqlens[seq]);
    const int64_t slot = p.safe_idx[seq];
    const bool in_pool = (p.cache_mask[seq] != 0);
    const bool has_cache = in_pool && (slot > 0);
    const int64_t sc1 = static_cast<int64_t>(p.D);
    const int64_t sc0 = static_cast<int64_t>(3) * sc1;
    __nv_bfloat16* slot_cache = p.conv_cache + slot * sc0;
    __nv_bfloat16* track_dest =
        (p.is_decode && has_cache && p.track_mask != nullptr && p.track_mask[seq] != 0)
            ? (p.conv_cache + p.track_indices[seq] * sc0)
            : nullptr;

    const int N = p.num_sources;
    const __nv_bfloat16* partial_src =
        (!p.is_boundary) ? reinterpret_cast<const __nv_bfloat16*>(p.src_ptrs.ptrs[N - 1]) : nullptr;

    const bool vec_aligned = ((p.D & 3) == 0);

    // Pass 1: source N-1
    {
        float r_sq = 0.0f, r_dot = 0.0f;
        for (int col = d_start + tid * 4; col < d_end; col += GLUE_THREADS * 4) {
            if (vec_aligned && col + 4 <= d_end) {
                float lf[4], qf[4];
                sconv_post_attn_vec4(
                    p.attn_in, p.sconv_w, slot_cache, track_dest, p.verify_window,
                    p.attn_conv_out, partial_src,
                    tok, seq, bos, col, p.D, sc1, p.swb, p.swt, p.sww,
                    p.is_decode != 0, p.write_window != 0, in_pool, has_cache,
                    p.is_boundary != 0, p.sconv_scale, lf);
                load_f32x4(p.attn_res_q + col, qf);
                #pragma unroll
                for (int v = 0; v < 4; ++v) {
                    r_sq = __fmaf_rn(lf[v], lf[v], r_sq);
                    r_dot = __fmaf_rn(lf[v], qf[v], r_dot);
                }
            } else {
                for (int c = col; c < d_end; ++c) {
                    float lf = sconv_post_attn_scalar(
                        p.attn_in, p.sconv_w, slot_cache, track_dest, p.verify_window,
                        p.attn_conv_out, partial_src,
                        tok, seq, bos, c, p.D, sc1, p.swb, p.swt, p.sww,
                        p.is_decode != 0, p.write_window != 0, in_pool, has_cache,
                        p.is_boundary != 0, p.sconv_scale);
                    float qf = p.attn_res_q[c];
                    r_sq = __fmaf_rn(lf, lf, r_sq);
                    r_dot = __fmaf_rn(lf, qf, r_dot);
                }
            }
        }
        r_sq = warp_reduce_sum(r_sq);
        r_dot = warp_reduce_sum(r_dot);
        if (lane == 0) {
            s_red[N - 1][0][warp] = r_sq;
            s_red[N - 1][1][warp] = r_dot;
        }
    }

    // Pass 1: sources 0..N-2
    for (int n = 0; n < N - 1; ++n) {
        const __nv_bfloat16* x_row =
            reinterpret_cast<const __nv_bfloat16*>(p.src_ptrs.ptrs[n]) + static_cast<int64_t>(tok) * p.D;
        float r_sq = 0.0f, r_dot = 0.0f;
        for (int col = d_start + tid * 4; col < d_end; col += GLUE_THREADS * 4) {
            if (vec_aligned && col + 4 <= d_end) {
                float xf[4], qf[4];
                bf16x4_to_f32x4(load_bf16x4(x_row + col), xf);
                load_f32x4(p.attn_res_q + col, qf);
                #pragma unroll
                for (int v = 0; v < 4; ++v) {
                    r_sq = __fmaf_rn(xf[v], xf[v], r_sq);
                    r_dot = __fmaf_rn(xf[v], qf[v], r_dot);
                }
            } else {
                for (int c = col; c < d_end; ++c) {
                    float xf = __bfloat162float(x_row[c]);
                    float qf = p.attn_res_q[c];
                    r_sq = __fmaf_rn(xf, xf, r_sq);
                    r_dot = __fmaf_rn(xf, qf, r_dot);
                }
            }
        }
        r_sq = warp_reduce_sum(r_sq);
        r_dot = warp_reduce_sum(r_dot);
        if (lane == 0) {
            s_red[n][0][warp] = r_sq;
            s_red[n][1][warp] = r_dot;
        }
    }

    __syncthreads();
    const float inv_D = __fdiv_rn(1.0f, static_cast<float>(p.D));

    if constexpr (COOP) {
        if (tid < N * 2) {
            int n = tid >> 1, slot_s = tid & 1;
            float acc = 0.0f;
            #pragma unroll
            for (int w = 0; w < GLUE_WARPS; ++w) acc = __fadd_rn(acc, s_red[n][slot_s][w]);
            p.ws_stats[(static_cast<int64_t>(tok) * p.splits + split_idx) * (N * 2) + tid] = acc;
        }
        cooperative_groups::this_grid().sync();
        if (tid < N * 2) {
            int n = tid >> 1, slot_s = tid & 1;
            float acc = 0.0f;
            const int64_t base = static_cast<int64_t>(tok) * p.splits * (N * 2) + tid;
            for (int s = 0; s < p.splits; ++s) {
                acc = __fadd_rn(acc, p.ws_stats[base + static_cast<int64_t>(s) * (N * 2)]);
            }
            if (slot_s == 0) acc = rsqrtf(__fmaf_rn(acc, inv_D, p.rms_eps));
            s_stat[n][slot_s] = acc;
        }
    } else {
        if (tid < N * 2) {
            int n = tid >> 1, slot_s = tid & 1;
            float acc = 0.0f;
            #pragma unroll
            for (int w = 0; w < GLUE_WARPS; ++w) acc = __fadd_rn(acc, s_red[n][slot_s][w]);
            if (slot_s == 0) acc = rsqrtf(__fmaf_rn(acc, inv_D, p.rms_eps));
            s_stat[n][slot_s] = acc;
        }
    }

    __syncthreads();

    if (tid == 0) {
        float max_l = -INFINITY;
        for (int n = 0; n < N; ++n) max_l = fmaxf(max_l, __fmul_rn(s_stat[n][1], s_stat[n][0]));
        float sum_e = 0.0f;
        for (int n = 0; n < N; ++n) {
            float e = __expf(__fmaf_rn(s_stat[n][1], s_stat[n][0], -max_l));
            s_p[n] = __fmul_rn(e, s_stat[n][0]);
            sum_e = __fadd_rn(sum_e, e);
        }
        s_inv = __fdiv_rn(1.0f, sum_e);
    }
    __syncthreads();

    const __nv_bfloat16* ac_row = p.attn_conv_out + static_cast<int64_t>(tok) * p.D;
    const __nv_bfloat16* p_row = (!p.is_boundary) ? (partial_src + static_cast<int64_t>(tok) * p.D) : nullptr;
    const float inv_q = s_inv;

    // Pass 2: streaming combine -> norm_sumsq
    {
        float r_nsq = 0.0f;
        for (int col = d_start + tid * 4; col < d_end; col += GLUE_THREADS * 4) {
            if (vec_aligned && col + 4 <= d_end) {
                float ov[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                for (int n = 0; n < N - 1; ++n) {
                    const float pn = s_p[n];
                    const __nv_bfloat16* x_row =
                        reinterpret_cast<const __nv_bfloat16*>(p.src_ptrs.ptrs[n]) + static_cast<int64_t>(tok) * p.D;
                    float xf[4];
                    bf16x4_to_f32x4(load_bf16x4(x_row + col), xf);
                    #pragma unroll
                    for (int v = 0; v < 4; ++v) ov[v] = __fmaf_rn(pn, xf[v], ov[v]);
                }
                float lf[4];
                bf16x4_to_f32x4(load_bf16x4(ac_row + col), lf);
                if (!p.is_boundary) {
                    float pf[4];
                    bf16x4_to_f32x4(load_bf16x4(p_row + col), pf);
                    #pragma unroll
                    for (int v = 0; v < 4; ++v) lf[v] = __fadd_rn(pf[v], lf[v]);
                }
                const float pl = s_p[N - 1];
                #pragma unroll
                for (int v = 0; v < 4; ++v) {
                    float val = __fmul_rn(__fmaf_rn(pl, lf[v], ov[v]), inv_q);
                    r_nsq = __fmaf_rn(val, val, r_nsq);
                }
            } else {
                for (int c = col; c < d_end; ++c) {
                    float ov = 0.0f;
                    for (int n = 0; n < N - 1; ++n) {
                        const __nv_bfloat16* x_row =
                            reinterpret_cast<const __nv_bfloat16*>(p.src_ptrs.ptrs[n]) + static_cast<int64_t>(tok) * p.D;
                        ov = __fmaf_rn(s_p[n], __bfloat162float(x_row[c]), ov);
                    }
                    float lf = __bfloat162float(ac_row[c]);
                    if (!p.is_boundary) lf = __fadd_rn(__bfloat162float(p_row[c]), lf);
                    float val = __fmul_rn(__fmaf_rn(s_p[N - 1], lf, ov), inv_q);
                    r_nsq = __fmaf_rn(val, val, r_nsq);
                }
            }
        }
        r_nsq = warp_reduce_sum(r_nsq);
        if (lane == 0) s_nsq[warp] = r_nsq;
    }

    __syncthreads();
    if constexpr (COOP) {
        if (tid == 0) {
            float acc = 0.0f;
            #pragma unroll
            for (int w = 0; w < GLUE_WARPS; ++w) acc = __fadd_rn(acc, s_nsq[w]);
            p.ws_nsq[static_cast<int64_t>(tok) * p.splits + split_idx] = acc;
        }
        cooperative_groups::this_grid().sync();
        if (tid == 0) {
            float total_sq = 0.0f;
            const int64_t base = static_cast<int64_t>(tok) * p.splits;
            for (int s = 0; s < p.splits; ++s) total_sq = __fadd_rn(total_sq, p.ws_nsq[base + s]);
            s_nrstd = rsqrtf(__fadd_rn(__fdiv_rn(total_sq, static_cast<float>(p.D)), p.rms_eps));
        }
    } else {
        if (tid == 0) {
            float total_sq = 0.0f;
            #pragma unroll
            for (int w = 0; w < GLUE_WARPS; ++w) total_sq = __fadd_rn(total_sq, s_nsq[w]);
            s_nrstd = rsqrtf(__fadd_rn(__fdiv_rn(total_sq, static_cast<float>(p.D)), p.rms_eps));
        }
    }
    __syncthreads();

    // Pass 3: streaming combine + RMSNorm -> BF16
    {
        const float nrstd = s_nrstd;
        __nv_bfloat16* out_row = p.mlp_norm_out + static_cast<int64_t>(tok) * p.D;
        for (int col = d_start + tid * 4; col < d_end; col += GLUE_THREADS * 4) {
            if (vec_aligned && col + 4 <= d_end) {
                float ov[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                for (int n = 0; n < N - 1; ++n) {
                    const float pn = s_p[n];
                    const __nv_bfloat16* x_row =
                        reinterpret_cast<const __nv_bfloat16*>(p.src_ptrs.ptrs[n]) + static_cast<int64_t>(tok) * p.D;
                    float xf[4];
                    bf16x4_to_f32x4(load_bf16x4(x_row + col), xf);
                    #pragma unroll
                    for (int v = 0; v < 4; ++v) ov[v] = __fmaf_rn(pn, xf[v], ov[v]);
                }
                float lf[4], wf[4], yf[4];
                bf16x4_to_f32x4(load_bf16x4(ac_row + col), lf);
                if (!p.is_boundary) {
                    float pf[4];
                    bf16x4_to_f32x4(load_bf16x4(p_row + col), pf);
                    #pragma unroll
                    for (int v = 0; v < 4; ++v) lf[v] = __fadd_rn(pf[v], lf[v]);
                }
                bf16x4_to_f32x4(load_bf16x4(p.mlp_norm_w + col), wf);
                const float pl = s_p[N - 1];
                #pragma unroll
                for (int v = 0; v < 4; ++v) {
                    float val = __fmul_rn(__fmaf_rn(pl, lf[v], ov[v]), inv_q);
                    yf[v] = __fmul_rn(__fmul_rn(val, nrstd), wf[v]);
                }
                store_bf16x4(out_row + col, f32x4_to_bf16x4(yf));
            } else {
                for (int c = col; c < d_end; ++c) {
                    float ov = 0.0f;
                    for (int n = 0; n < N - 1; ++n) {
                        const __nv_bfloat16* x_row =
                            reinterpret_cast<const __nv_bfloat16*>(p.src_ptrs.ptrs[n]) + static_cast<int64_t>(tok) * p.D;
                        ov = __fmaf_rn(s_p[n], __bfloat162float(x_row[c]), ov);
                    }
                    float lf = __bfloat162float(ac_row[c]);
                    if (!p.is_boundary) lf = __fadd_rn(__bfloat162float(p_row[c]), lf);
                    float val = __fmul_rn(__fmaf_rn(s_p[N - 1], lf, ov), inv_q);
                    float wf = __bfloat162float(p.mlp_norm_w[c]);
                    out_row[c] = __float2bfloat16_rn(__fmul_rn(__fmul_rn(val, nrstd), wf));
                }
            }
        }
    }
}

// ============================================================================
// Fusion 2: Post-MoE Glue Kernel Parameters & Implementation
// ============================================================================
struct PostMoeParams {
    const void* mlp_in;
    int mlp_is_fp32;
    const __nv_bfloat16* attn_conv;
    const __nv_bfloat16* old_partial;
    const __nv_bfloat16* sconv_w;
    __nv_bfloat16* conv_cache;
    __nv_bfloat16* verify_window;
    const int64_t* safe_idx;
    const uint8_t* cache_mask;
    const int64_t* cu_seqlens;
    const int32_t* seq_idx;
    const uint8_t* track_mask;
    const int64_t* track_indices;
    MegaSrcPtrs9 block_ptrs;
    const float* next_res_q;
    MegaNormPtrs3 next_norm_w;
    __nv_bfloat16* new_partial_out;
    __nv_bfloat16* next_norm_out;
    float* ws_stats;
    float* ws_nsq;
    int64_t swb, swt, sww;
    int tokens, D, splits;
    int num_blocks; // total sources N = num_blocks + 1
    int is_boundary;
    int is_decode;
    int write_window;
    float sconv_scale;
    float rms_eps;
};

// Fast register/SMEM-resident Fusion 2 kernel (N_Q in {1, 3}, MAX_VEC4 in {1, 3, 6}).
// - COOP=true,  MAX_VEC4=1: T=1..8  (<=768 cols/CTA, last_src & o in regs, ~1.3 KB SMEM)
// - COOP=true,  MAX_VEC4=3: T=9..24 (<=2304 cols/CTA, last_src & o in regs, ~1.3 KB SMEM)
// - COOP=false, MAX_VEC4=6: T>=25   (<=4608 cols/CTA, last_src in SMEM 9 KB bf16, o in regs)
template <bool COOP, int N_Q, int MAX_VEC4>
__global__ void __launch_bounds__(GLUE_THREADS, 2)
mega_post_moe_glue_kernel(PostMoeParams p) {
    constexpr bool LAST_IN_SMEM = (!COOP && MAX_VEC4 == 6);
    constexpr int REG_LAST_ITERS = LAST_IN_SMEM ? 1 : MAX_VEC4;
    constexpr int STAT_COLS = N_Q + 1;

    __shared__ float s_red[GLUE_MAX_SOURCES][STAT_COLS][GLUE_WARPS];
    __shared__ float s_stat[GLUE_MAX_SOURCES][STAT_COLS]; // [n][0]=rstd, [n][1..N_Q]=dot_q
    __shared__ float s_p[GLUE_MAX_SOURCES][N_Q];
    __shared__ float s_inv[N_Q];
    __shared__ float s_nsq[N_Q][GLUE_WARPS];
    __shared__ float s_nrstd[N_Q];
    __shared__ __nv_bfloat16 s_last_bf16[LAST_IN_SMEM ? GLUE_SMEM_LAST_D : 1];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const int bid = blockIdx.x;
    const int tok = COOP ? (bid / p.splits) : bid;
    const int split_idx = COOP ? (bid - tok * p.splits) : 0;

    int d_start, d_end;
    compute_split_range(p.D, COOP ? p.splits : 1, split_idx, d_start, d_end);

    const int seq = p.is_decode ? tok : p.seq_idx[tok];
    const int bos = p.is_decode ? tok : static_cast<int>(p.cu_seqlens[seq]);
    const int64_t slot = p.safe_idx[seq];
    const bool in_pool = (p.cache_mask[seq] != 0);
    const bool has_cache = in_pool && (slot > 0);
    const int64_t sc1 = static_cast<int64_t>(p.D);
    const int64_t sc0 = static_cast<int64_t>(3) * sc1;
    __nv_bfloat16* slot_cache = p.conv_cache + slot * sc0;
    __nv_bfloat16* track_dest =
        (p.is_decode && has_cache && p.track_mask != nullptr && p.track_mask[seq] != 0)
            ? (p.conv_cache + p.track_indices[seq] * sc0)
            : nullptr;

    const int N_blocks = p.num_blocks;
    const int N = N_blocks + 1;

    uint2 reg_last_raw[REG_LAST_ITERS];
    float reg_q[N_Q][4];
    if constexpr (MAX_VEC4 == 1) {
        const int col0 = d_start + tid * 4;
        if (col0 + 4 <= d_end) {
            #pragma unroll
            for (int q = 0; q < N_Q; ++q) {
                load_f32x4(p.next_res_q + static_cast<int64_t>(q) * p.D + col0, reg_q[q]);
            }
        } else if (col0 < d_end) {
            #pragma unroll
            for (int q = 0; q < N_Q; ++q) {
                #pragma unroll
                for (int v = 0; v < 4; ++v) {
                    reg_q[q][v] = (col0 + v < d_end)
                        ? p.next_res_q[static_cast<int64_t>(q) * p.D + col0 + v]
                        : 0.0f;
                }
            }
        }
    }

    // ---- PASS 1: routed_sconv_epilogue (source N-1) + partial (sumsq, dot_q) ----
    {
        float r_sq = 0.0f;
        float r_dot[N_Q];
        #pragma unroll
        for (int q = 0; q < N_Q; ++q) r_dot[q] = 0.0f;

        #pragma unroll
        for (int it = 0; it < MAX_VEC4; ++it) {
            const int col = d_start + (it * GLUE_THREADS + tid) * 4;
            if (col + 4 <= d_end) {
                uint2 np_raw;
                float lf[4];
                sconv_post_moe_vec4(
                    p.mlp_in, p.mlp_is_fp32, p.attn_conv, p.old_partial,
                    p.sconv_w, slot_cache, track_dest, p.verify_window, p.new_partial_out,
                    tok, seq, bos, col, p.D, sc1, p.swb, p.swt, p.sww,
                    p.is_decode != 0, p.write_window != 0, in_pool, has_cache,
                    p.is_boundary != 0, p.sconv_scale, np_raw, lf);
                if constexpr (LAST_IN_SMEM) {
                    store_bf16x4(s_last_bf16 + col, np_raw);
                } else {
                    reg_last_raw[it] = np_raw;
                }
                #pragma unroll
                for (int v = 0; v < 4; ++v) r_sq = __fmaf_rn(lf[v], lf[v], r_sq);
                #pragma unroll
                for (int q = 0; q < N_Q; ++q) {
                    float qf[4];
                    if constexpr (MAX_VEC4 == 1) {
                        #pragma unroll
                        for (int v = 0; v < 4; ++v) qf[v] = reg_q[q][v];
                    } else {
                        load_f32x4(p.next_res_q + static_cast<int64_t>(q) * p.D + col, qf);
                    }
                    #pragma unroll
                    for (int v = 0; v < 4; ++v) r_dot[q] = __fmaf_rn(lf[v], qf[v], r_dot[q]);
                }
            } else if (col < d_end) {
                __nv_bfloat16 tail_raw[4];
                #pragma unroll
                for (int v = 0; v < 4; ++v) tail_raw[v] = __float2bfloat16_rn(0.0f);
                #pragma unroll
                for (int v = 0; v < 4; ++v) {
                    if (col + v < d_end) {
                        __nv_bfloat16 np = sconv_post_moe_scalar(
                            p.mlp_in, p.mlp_is_fp32, p.attn_conv, p.old_partial,
                            p.sconv_w, slot_cache, track_dest, p.verify_window, p.new_partial_out,
                            tok, seq, bos, col + v, p.D, sc1, p.swb, p.swt, p.sww,
                            p.is_decode != 0, p.write_window != 0, in_pool, has_cache,
                            p.is_boundary != 0, p.sconv_scale);
                        if constexpr (LAST_IN_SMEM) {
                            s_last_bf16[col + v] = np;
                        } else {
                            tail_raw[v] = np;
                        }
                        float lf = __bfloat162float(np);
                        r_sq = __fmaf_rn(lf, lf, r_sq);
                        #pragma unroll
                        for (int q = 0; q < N_Q; ++q) {
                            float qf = (MAX_VEC4 == 1)
                                ? reg_q[q][v]
                                : p.next_res_q[static_cast<int64_t>(q) * p.D + col + v];
                            r_dot[q] = __fmaf_rn(lf, qf, r_dot[q]);
                        }
                    }
                }
                if constexpr (!LAST_IN_SMEM) {
                    reg_last_raw[it] = *reinterpret_cast<const uint2*>(tail_raw);
                }
            }
        }

        r_sq = warp_reduce_sum(r_sq);
        if (lane == 0) s_red[N_blocks][0][warp] = r_sq;
        #pragma unroll
        for (int q = 0; q < N_Q; ++q) {
            float wd = warp_reduce_sum(r_dot[q]);
            if (lane == 0) s_red[N_blocks][q + 1][warp] = wd;
        }
    }

    // Historical blocks n = 0 .. N_blocks - 1
    for (int n = 0; n < N_blocks; ++n) {
        const __nv_bfloat16* x_row =
            reinterpret_cast<const __nv_bfloat16*>(p.block_ptrs.ptrs[n]) + static_cast<int64_t>(tok) * p.D;
        float r_sq = 0.0f;
        float r_dot[N_Q];
        #pragma unroll
        for (int q = 0; q < N_Q; ++q) r_dot[q] = 0.0f;

        #pragma unroll
        for (int it = 0; it < MAX_VEC4; ++it) {
            const int col = d_start + (it * GLUE_THREADS + tid) * 4;
            if (col + 4 <= d_end) {
                float xf[4];
                bf16x4_to_f32x4(load_bf16x4(x_row + col), xf);
                #pragma unroll
                for (int v = 0; v < 4; ++v) r_sq = __fmaf_rn(xf[v], xf[v], r_sq);
                #pragma unroll
                for (int q = 0; q < N_Q; ++q) {
                    float qf[4];
                    if constexpr (MAX_VEC4 == 1) {
                        #pragma unroll
                        for (int v = 0; v < 4; ++v) qf[v] = reg_q[q][v];
                    } else {
                        load_f32x4(p.next_res_q + static_cast<int64_t>(q) * p.D + col, qf);
                    }
                    #pragma unroll
                    for (int v = 0; v < 4; ++v) r_dot[q] = __fmaf_rn(xf[v], qf[v], r_dot[q]);
                }
            } else if (col < d_end) {
                #pragma unroll
                for (int v = 0; v < 4; ++v) {
                    if (col + v < d_end) {
                        float xf = __bfloat162float(x_row[col + v]);
                        r_sq = __fmaf_rn(xf, xf, r_sq);
                        #pragma unroll
                        for (int q = 0; q < N_Q; ++q) {
                            float qf = (MAX_VEC4 == 1)
                                ? reg_q[q][v]
                                : p.next_res_q[static_cast<int64_t>(q) * p.D + col + v];
                            r_dot[q] = __fmaf_rn(xf, qf, r_dot[q]);
                        }
                    }
                }
            }
        }

        r_sq = warp_reduce_sum(r_sq);
        if (lane == 0) s_red[n][0][warp] = r_sq;
        #pragma unroll
        for (int q = 0; q < N_Q; ++q) {
            float wd = warp_reduce_sum(r_dot[q]);
            if (lane == 0) s_red[n][q + 1][warp] = wd;
        }
    }

    __syncthreads();

    const int n_stats = N * STAT_COLS;
    const float inv_D = __fdiv_rn(1.0f, static_cast<float>(p.D));

    if constexpr (COOP) {
        if (tid < n_stats) {
            int n = tid / STAT_COLS;
            int slot_s = tid - n * STAT_COLS;
            float acc = 0.0f;
            #pragma unroll
            for (int w = 0; w < GLUE_WARPS; ++w) acc = __fadd_rn(acc, s_red[n][slot_s][w]);
            p.ws_stats[(static_cast<int64_t>(tok) * p.splits + split_idx) * n_stats + tid] = acc;
        }
        cooperative_groups::this_grid().sync();

        if (tid < n_stats) {
            int n = tid / STAT_COLS;
            int slot_s = tid - n * STAT_COLS;
            float acc = 0.0f;
            const int64_t base = static_cast<int64_t>(tok) * p.splits * n_stats + tid;
            for (int s = 0; s < p.splits; ++s) {
                acc = __fadd_rn(acc, p.ws_stats[base + static_cast<int64_t>(s) * n_stats]);
            }
            if (slot_s == 0) acc = rsqrtf(__fmaf_rn(acc, inv_D, p.rms_eps));
            s_stat[n][slot_s] = acc;
        }
    } else {
        if (tid < n_stats) {
            int n = tid / STAT_COLS;
            int slot_s = tid - n * STAT_COLS;
            float acc = 0.0f;
            #pragma unroll
            for (int w = 0; w < GLUE_WARPS; ++w) acc = __fadd_rn(acc, s_red[n][slot_s][w]);
            if (slot_s == 0) acc = rsqrtf(__fmaf_rn(acc, inv_D, p.rms_eps));
            s_stat[n][slot_s] = acc;
        }
    }

    __syncthreads();

    // Softmax per query q = 0..N_Q-1
    if (tid < N_Q) {
        const int q = tid;
        float max_l = -INFINITY;
        for (int n = 0; n < N; ++n) {
            float logit = __fmul_rn(s_stat[n][q + 1], s_stat[n][0]);
            max_l = fmaxf(max_l, logit);
        }
        float sum_e = 0.0f;
        for (int n = 0; n < N; ++n) {
            float e = __expf(__fmaf_rn(s_stat[n][q + 1], s_stat[n][0], -max_l));
            s_p[n][q] = __fmul_rn(e, s_stat[n][0]); // normalize_values = True
            sum_e = __fadd_rn(sum_e, e);
        }
        s_inv[q] = __fdiv_rn(1.0f, sum_e);
    }

    __syncthreads();

    // ---- PASS 2: Weighted combine in registers + partial RMSNorm sumsq ----
    float o[N_Q][MAX_VEC4][4];
    #pragma unroll
    for (int q = 0; q < N_Q; ++q) {
        #pragma unroll
        for (int it = 0; it < MAX_VEC4; ++it) {
            #pragma unroll
            for (int v = 0; v < 4; ++v) o[q][it][v] = 0.0f;
        }
    }

    for (int n = 0; n < N_blocks; ++n) {
        float pn[N_Q];
        #pragma unroll
        for (int q = 0; q < N_Q; ++q) pn[q] = s_p[n][q];
        const __nv_bfloat16* x_row =
            reinterpret_cast<const __nv_bfloat16*>(p.block_ptrs.ptrs[n]) + static_cast<int64_t>(tok) * p.D;
        #pragma unroll
        for (int it = 0; it < MAX_VEC4; ++it) {
            const int col = d_start + (it * GLUE_THREADS + tid) * 4;
            if (col + 4 <= d_end) {
                float xf[4];
                bf16x4_to_f32x4(load_bf16x4(x_row + col), xf);
                #pragma unroll
                for (int q = 0; q < N_Q; ++q) {
                    #pragma unroll
                    for (int v = 0; v < 4; ++v) o[q][it][v] = __fmaf_rn(pn[q], xf[v], o[q][it][v]);
                }
            } else if (col < d_end) {
                #pragma unroll
                for (int v = 0; v < 4; ++v) {
                    if (col + v < d_end) {
                        float xf = __bfloat162float(x_row[col + v]);
                        #pragma unroll
                        for (int q = 0; q < N_Q; ++q) o[q][it][v] = __fmaf_rn(pn[q], xf, o[q][it][v]);
                    }
                }
            }
        }
    }

    // Add last source (new_partial from regs or SMEM) + scale by s_inv[q] + accumulate norm sumsq
    {
        float pl[N_Q];
        float inv_q[N_Q];
        float r_nsq[N_Q];
        #pragma unroll
        for (int q = 0; q < N_Q; ++q) {
            pl[q] = s_p[N_blocks][q];
            inv_q[q] = s_inv[q];
            r_nsq[q] = 0.0f;
        }

        #pragma unroll
        for (int it = 0; it < MAX_VEC4; ++it) {
            const int col = d_start + (it * GLUE_THREADS + tid) * 4;
            if (col + 4 <= d_end) {
                float lf[4];
                if constexpr (LAST_IN_SMEM) {
                    bf16x4_to_f32x4(load_bf16x4(s_last_bf16 + col), lf);
                } else {
                    bf16x4_to_f32x4(reg_last_raw[it], lf);
                }
                #pragma unroll
                for (int q = 0; q < N_Q; ++q) {
                    #pragma unroll
                    for (int v = 0; v < 4; ++v) {
                        float val = __fmul_rn(__fmaf_rn(pl[q], lf[v], o[q][it][v]), inv_q[q]);
                        o[q][it][v] = val;
                        r_nsq[q] = __fmaf_rn(val, val, r_nsq[q]);
                    }
                }
            } else if (col < d_end) {
                float lf[4];
                if constexpr (!LAST_IN_SMEM) {
                    bf16x4_to_f32x4(reg_last_raw[it], lf);
                }
                #pragma unroll
                for (int v = 0; v < 4; ++v) {
                    if (col + v < d_end) {
                        float lv = LAST_IN_SMEM ? __bfloat162float(s_last_bf16[col + v]) : lf[v];
                        #pragma unroll
                        for (int q = 0; q < N_Q; ++q) {
                            float val = __fmul_rn(__fmaf_rn(pl[q], lv, o[q][it][v]), inv_q[q]);
                            o[q][it][v] = val;
                            r_nsq[q] = __fmaf_rn(val, val, r_nsq[q]);
                        }
                    }
                }
            }
        }

        #pragma unroll
        for (int q = 0; q < N_Q; ++q) {
            float ws = warp_reduce_sum(r_nsq[q]);
            if (lane == 0) s_nsq[q][warp] = ws;
        }
    }

    __syncthreads();

    if constexpr (COOP) {
        if (tid < N_Q) {
            float acc = 0.0f;
            #pragma unroll
            for (int w = 0; w < GLUE_WARPS; ++w) acc = __fadd_rn(acc, s_nsq[tid][w]);
            p.ws_nsq[(static_cast<int64_t>(tok) * p.splits + split_idx) * N_Q + tid] = acc;
        }
        cooperative_groups::this_grid().sync();
        if (tid < N_Q) {
            float total_sq = 0.0f;
            const int64_t base = static_cast<int64_t>(tok) * p.splits * N_Q + tid;
            for (int s = 0; s < p.splits; ++s) {
                total_sq = __fadd_rn(total_sq, p.ws_nsq[base + static_cast<int64_t>(s) * N_Q]);
            }
            s_nrstd[tid] = rsqrtf(__fadd_rn(__fdiv_rn(total_sq, static_cast<float>(p.D)), p.rms_eps));
        }
    } else {
        if (tid < N_Q) {
            float total_sq = 0.0f;
            #pragma unroll
            for (int w = 0; w < GLUE_WARPS; ++w) total_sq = __fadd_rn(total_sq, s_nsq[tid][w]);
            s_nrstd[tid] = rsqrtf(__fadd_rn(__fdiv_rn(total_sq, static_cast<float>(p.D)), p.rms_eps));
        }
    }

    __syncthreads();

    // ---- PASS 3: RMSNorm epilogue straight from registers -> contiguous [N_Q, T, D] BF16 ----
    #pragma unroll
    for (int q = 0; q < N_Q; ++q) {
        const __nv_bfloat16* nw = reinterpret_cast<const __nv_bfloat16*>(p.next_norm_w.ptrs[q]);
        __nv_bfloat16* out_row =
            p.next_norm_out + (static_cast<int64_t>(q) * p.tokens + tok) * p.D;
        const float nrstd_q = s_nrstd[q];
        #pragma unroll
        for (int it = 0; it < MAX_VEC4; ++it) {
            const int col = d_start + (it * GLUE_THREADS + tid) * 4;
            if (col + 4 <= d_end) {
                float wf[4], yf[4];
                bf16x4_to_f32x4(load_bf16x4(nw + col), wf);
                #pragma unroll
                for (int v = 0; v < 4; ++v) {
                    yf[v] = __fmul_rn(__fmul_rn(o[q][it][v], nrstd_q), wf[v]);
                }
                store_bf16x4(out_row + col, f32x4_to_bf16x4(yf));
            } else if (col < d_end) {
                #pragma unroll
                for (int v = 0; v < 4; ++v) {
                    if (col + v < d_end) {
                        float wf = __bfloat162float(nw[col + v]);
                        out_row[col + v] =
                            __float2bfloat16_rn(__fmul_rn(__fmul_rn(o[q][it][v], nrstd_q), wf));
                    }
                }
            }
        }
    }
}

// Generic streaming fallback for Fusion 2 when D > 4608 (arbitrary D, 0 spill, <2 KB SMEM).
template <bool COOP, int N_Q>
__global__ void __launch_bounds__(GLUE_THREADS, 2)
mega_post_moe_glue_generic_kernel(PostMoeParams p) {
    constexpr int STAT_COLS = N_Q + 1;
    __shared__ float s_red[GLUE_MAX_SOURCES][STAT_COLS][GLUE_WARPS];
    __shared__ float s_stat[GLUE_MAX_SOURCES][STAT_COLS];
    __shared__ float s_p[GLUE_MAX_SOURCES][N_Q];
    __shared__ float s_inv[N_Q];
    __shared__ float s_nsq[N_Q][GLUE_WARPS];
    __shared__ float s_nrstd[N_Q];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int bid = blockIdx.x;
    const int tok = COOP ? (bid / p.splits) : bid;
    const int split_idx = COOP ? (bid - tok * p.splits) : 0;

    int d_start, d_end;
    compute_split_range(p.D, COOP ? p.splits : 1, split_idx, d_start, d_end);

    const int seq = p.is_decode ? tok : p.seq_idx[tok];
    const int bos = p.is_decode ? tok : static_cast<int>(p.cu_seqlens[seq]);
    const int64_t slot = p.safe_idx[seq];
    const bool in_pool = (p.cache_mask[seq] != 0);
    const bool has_cache = in_pool && (slot > 0);
    const int64_t sc1 = static_cast<int64_t>(p.D);
    const int64_t sc0 = static_cast<int64_t>(3) * sc1;
    __nv_bfloat16* slot_cache = p.conv_cache + slot * sc0;
    __nv_bfloat16* track_dest =
        (p.is_decode && has_cache && p.track_mask != nullptr && p.track_mask[seq] != 0)
            ? (p.conv_cache + p.track_indices[seq] * sc0)
            : nullptr;

    const int N_blocks = p.num_blocks;
    const int N = N_blocks + 1;
    const bool vec_aligned = ((p.D & 3) == 0);

    // Pass 1: source N_blocks (new_partial)
    {
        float r_sq = 0.0f;
        float r_dot[N_Q];
        #pragma unroll
        for (int q = 0; q < N_Q; ++q) r_dot[q] = 0.0f;

        for (int col = d_start + tid * 4; col < d_end; col += GLUE_THREADS * 4) {
            if (vec_aligned && col + 4 <= d_end) {
                uint2 np_raw;
                float lf[4];
                sconv_post_moe_vec4(
                    p.mlp_in, p.mlp_is_fp32, p.attn_conv, p.old_partial,
                    p.sconv_w, slot_cache, track_dest, p.verify_window, p.new_partial_out,
                    tok, seq, bos, col, p.D, sc1, p.swb, p.swt, p.sww,
                    p.is_decode != 0, p.write_window != 0, in_pool, has_cache,
                    p.is_boundary != 0, p.sconv_scale, np_raw, lf);
                #pragma unroll
                for (int v = 0; v < 4; ++v) r_sq = __fmaf_rn(lf[v], lf[v], r_sq);
                #pragma unroll
                for (int q = 0; q < N_Q; ++q) {
                    float qf[4];
                    load_f32x4(p.next_res_q + static_cast<int64_t>(q) * p.D + col, qf);
                    #pragma unroll
                    for (int v = 0; v < 4; ++v) r_dot[q] = __fmaf_rn(lf[v], qf[v], r_dot[q]);
                }
            } else {
                for (int c = col; c < d_end; ++c) {
                    __nv_bfloat16 np = sconv_post_moe_scalar(
                        p.mlp_in, p.mlp_is_fp32, p.attn_conv, p.old_partial,
                        p.sconv_w, slot_cache, track_dest, p.verify_window, p.new_partial_out,
                        tok, seq, bos, c, p.D, sc1, p.swb, p.swt, p.sww,
                        p.is_decode != 0, p.write_window != 0, in_pool, has_cache,
                        p.is_boundary != 0, p.sconv_scale);
                    float lf = __bfloat162float(np);
                    r_sq = __fmaf_rn(lf, lf, r_sq);
                    #pragma unroll
                    for (int q = 0; q < N_Q; ++q) {
                        r_dot[q] = __fmaf_rn(lf, p.next_res_q[static_cast<int64_t>(q) * p.D + c], r_dot[q]);
                    }
                }
            }
        }
        r_sq = warp_reduce_sum(r_sq);
        if (lane == 0) s_red[N_blocks][0][warp] = r_sq;
        #pragma unroll
        for (int q = 0; q < N_Q; ++q) {
            float wd = warp_reduce_sum(r_dot[q]);
            if (lane == 0) s_red[N_blocks][q + 1][warp] = wd;
        }
    }

    // Pass 1: historical blocks 0..N_blocks-1
    for (int n = 0; n < N_blocks; ++n) {
        const __nv_bfloat16* x_row =
            reinterpret_cast<const __nv_bfloat16*>(p.block_ptrs.ptrs[n]) + static_cast<int64_t>(tok) * p.D;
        float r_sq = 0.0f;
        float r_dot[N_Q];
        #pragma unroll
        for (int q = 0; q < N_Q; ++q) r_dot[q] = 0.0f;

        for (int col = d_start + tid * 4; col < d_end; col += GLUE_THREADS * 4) {
            if (vec_aligned && col + 4 <= d_end) {
                float xf[4];
                bf16x4_to_f32x4(load_bf16x4(x_row + col), xf);
                #pragma unroll
                for (int v = 0; v < 4; ++v) r_sq = __fmaf_rn(xf[v], xf[v], r_sq);
                #pragma unroll
                for (int q = 0; q < N_Q; ++q) {
                    float qf[4];
                    load_f32x4(p.next_res_q + static_cast<int64_t>(q) * p.D + col, qf);
                    #pragma unroll
                    for (int v = 0; v < 4; ++v) r_dot[q] = __fmaf_rn(xf[v], qf[v], r_dot[q]);
                }
            } else {
                for (int c = col; c < d_end; ++c) {
                    float xf = __bfloat162float(x_row[c]);
                    r_sq = __fmaf_rn(xf, xf, r_sq);
                    #pragma unroll
                    for (int q = 0; q < N_Q; ++q) {
                        r_dot[q] = __fmaf_rn(xf, p.next_res_q[static_cast<int64_t>(q) * p.D + c], r_dot[q]);
                    }
                }
            }
        }
        r_sq = warp_reduce_sum(r_sq);
        if (lane == 0) s_red[n][0][warp] = r_sq;
        #pragma unroll
        for (int q = 0; q < N_Q; ++q) {
            float wd = warp_reduce_sum(r_dot[q]);
            if (lane == 0) s_red[n][q + 1][warp] = wd;
        }
    }

    __syncthreads();
    const int n_stats = N * STAT_COLS;
    const float inv_D = __fdiv_rn(1.0f, static_cast<float>(p.D));

    if constexpr (COOP) {
        if (tid < n_stats) {
            int n = tid / STAT_COLS, slot_s = tid - n * STAT_COLS;
            float acc = 0.0f;
            #pragma unroll
            for (int w = 0; w < GLUE_WARPS; ++w) acc = __fadd_rn(acc, s_red[n][slot_s][w]);
            p.ws_stats[(static_cast<int64_t>(tok) * p.splits + split_idx) * n_stats + tid] = acc;
        }
        cooperative_groups::this_grid().sync();
        if (tid < n_stats) {
            int n = tid / STAT_COLS, slot_s = tid - n * STAT_COLS;
            float acc = 0.0f;
            const int64_t base = static_cast<int64_t>(tok) * p.splits * n_stats + tid;
            for (int s = 0; s < p.splits; ++s) acc = __fadd_rn(acc, p.ws_stats[base + static_cast<int64_t>(s) * n_stats]);
            if (slot_s == 0) acc = rsqrtf(__fmaf_rn(acc, inv_D, p.rms_eps));
            s_stat[n][slot_s] = acc;
        }
    } else {
        if (tid < n_stats) {
            int n = tid / STAT_COLS, slot_s = tid - n * STAT_COLS;
            float acc = 0.0f;
            #pragma unroll
            for (int w = 0; w < GLUE_WARPS; ++w) acc = __fadd_rn(acc, s_red[n][slot_s][w]);
            if (slot_s == 0) acc = rsqrtf(__fmaf_rn(acc, inv_D, p.rms_eps));
            s_stat[n][slot_s] = acc;
        }
    }

    __syncthreads();

    if (tid < N_Q) {
        const int q = tid;
        float max_l = -INFINITY;
        for (int n = 0; n < N; ++n) max_l = fmaxf(max_l, __fmul_rn(s_stat[n][q + 1], s_stat[n][0]));
        float sum_e = 0.0f;
        for (int n = 0; n < N; ++n) {
            float e = __expf(__fmaf_rn(s_stat[n][q + 1], s_stat[n][0], -max_l));
            s_p[n][q] = __fmul_rn(e, s_stat[n][0]);
            sum_e = __fadd_rn(sum_e, e);
        }
        s_inv[q] = __fdiv_rn(1.0f, sum_e);
    }
    __syncthreads();

    const __nv_bfloat16* np_row = p.new_partial_out + static_cast<int64_t>(tok) * p.D;

    // Pass 2: streaming combine -> norm_sumsq
    {
        float r_nsq[N_Q];
        #pragma unroll
        for (int q = 0; q < N_Q; ++q) r_nsq[q] = 0.0f;

        for (int col = d_start + tid * 4; col < d_end; col += GLUE_THREADS * 4) {
            if (vec_aligned && col + 4 <= d_end) {
                float ov[N_Q][4];
                #pragma unroll
                for (int q = 0; q < N_Q; ++q) {
                    #pragma unroll
                    for (int v = 0; v < 4; ++v) ov[q][v] = 0.0f;
                }
                for (int n = 0; n < N_blocks; ++n) {
                    const __nv_bfloat16* x_row =
                        reinterpret_cast<const __nv_bfloat16*>(p.block_ptrs.ptrs[n]) + static_cast<int64_t>(tok) * p.D;
                    float xf[4];
                    bf16x4_to_f32x4(load_bf16x4(x_row + col), xf);
                    #pragma unroll
                    for (int q = 0; q < N_Q; ++q) {
                        const float pn = s_p[n][q];
                        #pragma unroll
                        for (int v = 0; v < 4; ++v) ov[q][v] = __fmaf_rn(pn, xf[v], ov[q][v]);
                    }
                }
                float lf[4];
                bf16x4_to_f32x4(load_bf16x4(np_row + col), lf);
                #pragma unroll
                for (int q = 0; q < N_Q; ++q) {
                    const float pl = s_p[N_blocks][q];
                    const float iq = s_inv[q];
                    #pragma unroll
                    for (int v = 0; v < 4; ++v) {
                        float val = __fmul_rn(__fmaf_rn(pl, lf[v], ov[q][v]), iq);
                        r_nsq[q] = __fmaf_rn(val, val, r_nsq[q]);
                    }
                }
            } else {
                for (int c = col; c < d_end; ++c) {
                    float ov[N_Q];
                    #pragma unroll
                    for (int q = 0; q < N_Q; ++q) ov[q] = 0.0f;
                    for (int n = 0; n < N_blocks; ++n) {
                        const __nv_bfloat16* x_row =
                            reinterpret_cast<const __nv_bfloat16*>(p.block_ptrs.ptrs[n]) + static_cast<int64_t>(tok) * p.D;
                        float xf = __bfloat162float(x_row[c]);
                        #pragma unroll
                        for (int q = 0; q < N_Q; ++q) ov[q] = __fmaf_rn(s_p[n][q], xf, ov[q]);
                    }
                    float lf = __bfloat162float(np_row[c]);
                    #pragma unroll
                    for (int q = 0; q < N_Q; ++q) {
                        float val = __fmul_rn(__fmaf_rn(s_p[N_blocks][q], lf, ov[q]), s_inv[q]);
                        r_nsq[q] = __fmaf_rn(val, val, r_nsq[q]);
                    }
                }
            }
        }
        #pragma unroll
        for (int q = 0; q < N_Q; ++q) {
            float ws = warp_reduce_sum(r_nsq[q]);
            if (lane == 0) s_nsq[q][warp] = ws;
        }
    }

    __syncthreads();
    if constexpr (COOP) {
        if (tid < N_Q) {
            float acc = 0.0f;
            #pragma unroll
            for (int w = 0; w < GLUE_WARPS; ++w) acc = __fadd_rn(acc, s_nsq[tid][w]);
            p.ws_nsq[(static_cast<int64_t>(tok) * p.splits + split_idx) * N_Q + tid] = acc;
        }
        cooperative_groups::this_grid().sync();
        if (tid < N_Q) {
            float total_sq = 0.0f;
            const int64_t base = static_cast<int64_t>(tok) * p.splits * N_Q + tid;
            for (int s = 0; s < p.splits; ++s) total_sq = __fadd_rn(total_sq, p.ws_nsq[base + static_cast<int64_t>(s) * N_Q]);
            s_nrstd[tid] = rsqrtf(__fadd_rn(__fdiv_rn(total_sq, static_cast<float>(p.D)), p.rms_eps));
        }
    } else {
        if (tid < N_Q) {
            float total_sq = 0.0f;
            #pragma unroll
            for (int w = 0; w < GLUE_WARPS; ++w) total_sq = __fadd_rn(total_sq, s_nsq[tid][w]);
            s_nrstd[tid] = rsqrtf(__fadd_rn(__fdiv_rn(total_sq, static_cast<float>(p.D)), p.rms_eps));
        }
    }
    __syncthreads();

    // Pass 3: streaming combine + RMSNorm -> [N_Q, T, D] BF16
    for (int col = d_start + tid * 4; col < d_end; col += GLUE_THREADS * 4) {
        if (vec_aligned && col + 4 <= d_end) {
            float ov[N_Q][4];
            #pragma unroll
            for (int q = 0; q < N_Q; ++q) {
                #pragma unroll
                for (int v = 0; v < 4; ++v) ov[q][v] = 0.0f;
            }
            for (int n = 0; n < N_blocks; ++n) {
                const __nv_bfloat16* x_row =
                    reinterpret_cast<const __nv_bfloat16*>(p.block_ptrs.ptrs[n]) + static_cast<int64_t>(tok) * p.D;
                float xf[4];
                bf16x4_to_f32x4(load_bf16x4(x_row + col), xf);
                #pragma unroll
                for (int q = 0; q < N_Q; ++q) {
                    const float pn = s_p[n][q];
                    #pragma unroll
                    for (int v = 0; v < 4; ++v) ov[q][v] = __fmaf_rn(pn, xf[v], ov[q][v]);
                }
            }
            float lf[4];
            bf16x4_to_f32x4(load_bf16x4(np_row + col), lf);
            #pragma unroll
            for (int q = 0; q < N_Q; ++q) {
                const __nv_bfloat16* nw = reinterpret_cast<const __nv_bfloat16*>(p.next_norm_w.ptrs[q]);
                __nv_bfloat16* out_row =
                    p.next_norm_out + (static_cast<int64_t>(q) * p.tokens + tok) * p.D;
                float wf[4], yf[4];
                bf16x4_to_f32x4(load_bf16x4(nw + col), wf);
                const float pl = s_p[N_blocks][q];
                const float iq = s_inv[q];
                const float nr = s_nrstd[q];
                #pragma unroll
                for (int v = 0; v < 4; ++v) {
                    float val = __fmul_rn(__fmaf_rn(pl, lf[v], ov[q][v]), iq);
                    yf[v] = __fmul_rn(__fmul_rn(val, nr), wf[v]);
                }
                store_bf16x4(out_row + col, f32x4_to_bf16x4(yf));
            }
        } else {
            for (int c = col; c < d_end; ++c) {
                float ov[N_Q];
                #pragma unroll
                for (int q = 0; q < N_Q; ++q) ov[q] = 0.0f;
                for (int n = 0; n < N_blocks; ++n) {
                    const __nv_bfloat16* x_row =
                        reinterpret_cast<const __nv_bfloat16*>(p.block_ptrs.ptrs[n]) + static_cast<int64_t>(tok) * p.D;
                    float xf = __bfloat162float(x_row[c]);
                    #pragma unroll
                    for (int q = 0; q < N_Q; ++q) ov[q] = __fmaf_rn(s_p[n][q], xf, ov[q]);
                }
                float lf = __bfloat162float(np_row[c]);
                #pragma unroll
                for (int q = 0; q < N_Q; ++q) {
                    const __nv_bfloat16* nw = reinterpret_cast<const __nv_bfloat16*>(p.next_norm_w.ptrs[q]);
                    __nv_bfloat16* out_row =
                        p.next_norm_out + (static_cast<int64_t>(q) * p.tokens + tok) * p.D;
                    float val = __fmul_rn(__fmaf_rn(s_p[N_blocks][q], lf, ov[q]), s_inv[q]);
                    float wf = __bfloat162float(nw[c]);
                    out_row[c] = __float2bfloat16_rn(__fmul_rn(__fmul_rn(val, s_nrstd[q]), wf));
                }
            }
        }
    }
}

__host__ inline int choose_splits(int tokens, int D) {
    if (tokens <= 0 || tokens >= GB10_NUM_SMS) return 1;
    int s = GB10_NUM_SMS / tokens;
    if (s <= 1) return 1;
    int max_by_d = D / 64;
    if (max_by_d < 1) max_by_d = 1;
    if (s > max_by_d) s = max_by_d;
    return s;
}

} // namespace

} // namespace mega

extern "C" {

size_t mega_layer_glue_workspace_bytes(int max_tokens, int max_n_q, int max_sources) {
    const int eff_tok = (max_tokens > 1) ? max_tokens : 1;
    const int eff_ctas = (eff_tok > mega::GB10_NUM_SMS) ? eff_tok : mega::GB10_NUM_SMS;
    const int eff_nq = (max_n_q > 1) ? max_n_q : 1;
    const int eff_src = (max_sources > 1) ? max_sources : 1;

    const size_t stats_bytes = mega::glue_align_up_256(
        static_cast<size_t>(eff_ctas) *
        static_cast<size_t>(eff_src) *
        static_cast<size_t>(1 + eff_nq) *
        sizeof(float));
    const size_t nsq_bytes = mega::glue_align_up_256(
        static_cast<size_t>(eff_ctas) *
        static_cast<size_t>(eff_nq) *
        sizeof(float));
    return stats_bytes + nsq_bytes;
}

int mega_post_attn_glue(
    const void* attn_in_bf16,
    const void* sconv_w_bf16,
    void* conv_cache_bf16,
    void* verify_window_bf16,
    const int64_t* safe_idx,
    const uint8_t* cache_mask,
    const int64_t* cu_seqlens,
    const int32_t* seq_idx,
    const uint8_t* track_mask,
    const int64_t* track_indices,
    MegaSrcPtrs9 src_ptrs,
    int num_sources,
    int is_boundary,
    const float* attn_res_q_fp32,
    const void* mlp_norm_w_bf16,
    void* attn_conv_out_bf16,
    void* mlp_norm_out_bf16,
    void* workspace,
    int tokens, int batch_size, int D,
    int64_t swb, int64_t swt, int64_t sww,
    int is_decode, int write_window,
    float sconv_scale, float rms_eps,
    cudaStream_t stream)
{
    if (tokens <= 0 || D <= 0) {
        return 0;
    }
    if (num_sources < 1 || num_sources > 9) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (!is_decode && (batch_size <= 0 || cu_seqlens == nullptr || seq_idx == nullptr)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }

    const int splits = mega::choose_splits(tokens, D);
    const int grid_ctas = tokens * splits;
    if (splits > 1 && workspace == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }

    float* ws_stats = nullptr;
    float* ws_nsq = nullptr;
    if (splits > 1) {
        const size_t stats_bytes = mega::glue_align_up_256(
            static_cast<size_t>(grid_ctas) *
            static_cast<size_t>(num_sources) *
            static_cast<size_t>(2) *
            sizeof(float));
        auto* ws_u8 = reinterpret_cast<uint8_t*>(workspace);
        ws_stats = reinterpret_cast<float*>(ws_u8);
        ws_nsq = reinterpret_cast<float*>(ws_u8 + stats_bytes);
    }

    mega::PostAttnParams params{};
    params.attn_in = reinterpret_cast<const __nv_bfloat16*>(attn_in_bf16);
    params.sconv_w = reinterpret_cast<const __nv_bfloat16*>(sconv_w_bf16);
    params.conv_cache = reinterpret_cast<__nv_bfloat16*>(conv_cache_bf16);
    params.verify_window = reinterpret_cast<__nv_bfloat16*>(verify_window_bf16);
    params.safe_idx = safe_idx;
    params.cache_mask = cache_mask;
    params.cu_seqlens = cu_seqlens;
    params.seq_idx = seq_idx;
    params.track_mask = track_mask;
    params.track_indices = track_indices;
    params.src_ptrs = src_ptrs;
    params.attn_res_q = attn_res_q_fp32;
    params.mlp_norm_w = reinterpret_cast<const __nv_bfloat16*>(mlp_norm_w_bf16);
    params.attn_conv_out = reinterpret_cast<__nv_bfloat16*>(attn_conv_out_bf16);
    params.mlp_norm_out = reinterpret_cast<__nv_bfloat16*>(mlp_norm_out_bf16);
    params.ws_stats = ws_stats;
    params.ws_nsq = ws_nsq;
    params.swb = swb;
    params.swt = swt;
    params.sww = sww;
    params.tokens = tokens;
    params.D = D;
    params.splits = splits;
    params.num_sources = num_sources;
    params.is_boundary = is_boundary;
    params.is_decode = is_decode;
    params.write_window = write_window;
    params.sconv_scale = sconv_scale;
    params.rms_eps = rms_eps;

    const dim3 grid(static_cast<unsigned int>(grid_ctas), 1, 1);
    const dim3 block(mega::GLUE_THREADS, 1, 1);
    const int n_vec4 = (D + 3) >> 2;
    const int max_v4_per_cta = (n_vec4 + splits - 1) / splits;
    const int need_iters = (max_v4_per_cta + mega::GLUE_THREADS - 1) / mega::GLUE_THREADS;

    const bool vec_aligned = ((D & 3) == 0);
    if (splits > 1) {
        void* args[] = { reinterpret_cast<void*>(&params) };
        cudaError_t err;
        if (vec_aligned && need_iters <= 1) {
            err = cudaLaunchCooperativeKernel(
                reinterpret_cast<const void*>(mega::mega_post_attn_glue_kernel<true, 1>),
                grid, block, args, 0, stream);
        } else if (vec_aligned && need_iters <= 3) {
            err = cudaLaunchCooperativeKernel(
                reinterpret_cast<const void*>(mega::mega_post_attn_glue_kernel<true, 3>),
                grid, block, args, 0, stream);
        } else {
            err = cudaLaunchCooperativeKernel(
                reinterpret_cast<const void*>(mega::mega_post_attn_glue_generic_kernel<true>),
                grid, block, args, 0, stream);
        }
        return static_cast<int>(err);
    } else {
        if (vec_aligned && D <= mega::GLUE_SMEM_LAST_D && need_iters <= 6) {
            mega::mega_post_attn_glue_kernel<false, 6><<<grid, block, 0, stream>>>(params);
        } else {
            mega::mega_post_attn_glue_generic_kernel<false><<<grid, block, 0, stream>>>(params);
        }
        return static_cast<int>(cudaGetLastError());
    }
}

int mega_post_moe_glue(
    const void* mlp_in,
    int mlp_is_fp32,
    const void* attn_conv_bf16,
    const void* old_partial_bf16,
    const void* sconv_w_bf16,
    void* conv_cache_bf16,
    void* verify_window_bf16,
    const int64_t* safe_idx,
    const uint8_t* cache_mask,
    const int64_t* cu_seqlens,
    const int32_t* seq_idx,
    const uint8_t* track_mask,
    const int64_t* track_indices,
    MegaSrcPtrs9 block_ptrs,
    int num_blocks,
    int is_boundary,
    const float* next_res_q_fp32,
    MegaNormPtrs3 next_norm_w_bf16,
    int n_q,
    void* new_partial_out_bf16,
    void* next_norm_out_bf16,
    void* workspace,
    int tokens, int batch_size, int D,
    int64_t swb, int64_t swt, int64_t sww,
    int is_decode, int write_window,
    float sconv_scale, float rms_eps,
    cudaStream_t stream)
{
    if (tokens <= 0 || D <= 0) {
        return 0;
    }
    if (num_blocks < 0 || num_blocks > 9 || (n_q != 1 && n_q != 3)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (!is_decode && (batch_size <= 0 || cu_seqlens == nullptr || seq_idx == nullptr)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }

    const int num_sources = num_blocks + 1;
    const int splits = mega::choose_splits(tokens, D);
    const int grid_ctas = tokens * splits;
    if (splits > 1 && workspace == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }

    float* ws_stats = nullptr;
    float* ws_nsq = nullptr;
    if (splits > 1) {
        const size_t stats_bytes = mega::glue_align_up_256(
            static_cast<size_t>(grid_ctas) *
            static_cast<size_t>(num_sources) *
            static_cast<size_t>(1 + n_q) *
            sizeof(float));
        auto* ws_u8 = reinterpret_cast<uint8_t*>(workspace);
        ws_stats = reinterpret_cast<float*>(ws_u8);
        ws_nsq = reinterpret_cast<float*>(ws_u8 + stats_bytes);
    }

    mega::PostMoeParams params{};
    params.mlp_in = mlp_in;
    params.mlp_is_fp32 = mlp_is_fp32;
    params.attn_conv = reinterpret_cast<const __nv_bfloat16*>(attn_conv_bf16);
    params.old_partial = reinterpret_cast<const __nv_bfloat16*>(old_partial_bf16);
    params.sconv_w = reinterpret_cast<const __nv_bfloat16*>(sconv_w_bf16);
    params.conv_cache = reinterpret_cast<__nv_bfloat16*>(conv_cache_bf16);
    params.verify_window = reinterpret_cast<__nv_bfloat16*>(verify_window_bf16);
    params.safe_idx = safe_idx;
    params.cache_mask = cache_mask;
    params.cu_seqlens = cu_seqlens;
    params.seq_idx = seq_idx;
    params.track_mask = track_mask;
    params.track_indices = track_indices;
    params.block_ptrs = block_ptrs;
    params.next_res_q = next_res_q_fp32;
    params.next_norm_w = next_norm_w_bf16;
    params.new_partial_out = reinterpret_cast<__nv_bfloat16*>(new_partial_out_bf16);
    params.next_norm_out = reinterpret_cast<__nv_bfloat16*>(next_norm_out_bf16);
    params.ws_stats = ws_stats;
    params.ws_nsq = ws_nsq;
    params.swb = swb;
    params.swt = swt;
    params.sww = sww;
    params.tokens = tokens;
    params.D = D;
    params.splits = splits;
    params.num_blocks = num_blocks;
    params.is_boundary = is_boundary;
    params.is_decode = is_decode;
    params.write_window = write_window;
    params.sconv_scale = sconv_scale;
    params.rms_eps = rms_eps;

    const dim3 grid(static_cast<unsigned int>(grid_ctas), 1, 1);
    const dim3 block(mega::GLUE_THREADS, 1, 1);
    const int n_vec4 = (D + 3) >> 2;
    const int max_v4_per_cta = (n_vec4 + splits - 1) / splits;
    const int need_iters = (max_v4_per_cta + mega::GLUE_THREADS - 1) / mega::GLUE_THREADS;

    const bool vec_aligned = ((D & 3) == 0);
    if (splits > 1) {
        void* args[] = { reinterpret_cast<void*>(&params) };
        cudaError_t err;
        if (n_q == 1) {
            if (vec_aligned && need_iters <= 1) {
                err = cudaLaunchCooperativeKernel(
                    reinterpret_cast<const void*>(mega::mega_post_moe_glue_kernel<true, 1, 1>),
                    grid, block, args, 0, stream);
            } else if (vec_aligned && need_iters <= 3) {
                err = cudaLaunchCooperativeKernel(
                    reinterpret_cast<const void*>(mega::mega_post_moe_glue_kernel<true, 1, 3>),
                    grid, block, args, 0, stream);
            } else {
                err = cudaLaunchCooperativeKernel(
                    reinterpret_cast<const void*>(mega::mega_post_moe_glue_generic_kernel<true, 1>),
                    grid, block, args, 0, stream);
            }
        } else {
            if (vec_aligned && need_iters <= 1) {
                err = cudaLaunchCooperativeKernel(
                    reinterpret_cast<const void*>(mega::mega_post_moe_glue_kernel<true, 3, 1>),
                    grid, block, args, 0, stream);
            } else if (vec_aligned && need_iters <= 3) {
                err = cudaLaunchCooperativeKernel(
                    reinterpret_cast<const void*>(mega::mega_post_moe_glue_kernel<true, 3, 3>),
                    grid, block, args, 0, stream);
            } else {
                err = cudaLaunchCooperativeKernel(
                    reinterpret_cast<const void*>(mega::mega_post_moe_glue_generic_kernel<true, 3>),
                    grid, block, args, 0, stream);
            }
        }
        return static_cast<int>(err);
    } else {
        if (n_q == 1) {
            if (vec_aligned && D <= mega::GLUE_SMEM_LAST_D && need_iters <= 6) {
                mega::mega_post_moe_glue_kernel<false, 1, 6><<<grid, block, 0, stream>>>(params);
            } else {
                mega::mega_post_moe_glue_generic_kernel<false, 1><<<grid, block, 0, stream>>>(params);
            }
        } else {
            if (vec_aligned && D <= mega::GLUE_SMEM_LAST_D && need_iters <= 6) {
                mega::mega_post_moe_glue_kernel<false, 3, 6><<<grid, block, 0, stream>>>(params);
            } else {
                mega::mega_post_moe_glue_generic_kernel<false, 3><<<grid, block, 0, stream>>>(params);
            }
        }
        return static_cast<int>(cudaGetLastError());
    }
}

} // extern "C"
