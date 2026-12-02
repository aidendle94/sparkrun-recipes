#include "megakernel_api.h"
#include "common_sm121.cuh"
#include <stddef.h>
#include <stdint.h>

namespace {

constexpr int CTA_THREADS     = 128; // 4 warps/CTA -> 4 CTAs/SM = 192 cooperative CTAs on GB10
constexpr int M_CHUNK         = 8;   // mma_mxfp8_m16n8k32 N=8 tokens
constexpr int N2_ROWS_PER_CTA = 64;  // 4 warps * 16 rows/warp

__host__ __device__ __forceinline__ size_t align128(size_t n) {
    return (n + 127u) & ~static_cast<size_t>(127u);
}

struct Mxfp8Workspace {
    int32_t* hdr;         // [4]: work_tile1, work_tile2, U (active experts), P (active pairs)
    int32_t* exp_counts;  // [num_local]
    int32_t* exp_cursor;  // [num_local]
    int32_t* active_exp;  // [num_local]
    int32_t* exp_offset;  // [num_local + 1]
    int32_t* pair_tok;    // [max_pairs]
    int32_t* pair_src;    // [max_pairs]
    float*   pair_gamma;  // [max_pairs]
    uint8_t* pair_valid;  // [max_pairs]: 1 if (live tok && routed to local expert), else 0
    uint8_t* a1_fp8;      // [max_tokens * hidden]
    uint8_t* a1_exp;      // [max_tokens * (hidden / 32)]
    uint8_t* a2_fp8;      // [max_pairs * inter]
    uint8_t* a2_exp;      // [max_pairs * (inter / 32)]
    float*   slot_out;    // [max_pairs * hidden]: per-slot BF16-rounded w2 outputs for deterministic combine
    size_t   total_bytes;
};

__host__ __device__ __forceinline__ Mxfp8Workspace compute_workspace(
    void* base, int tokens, int top_k, int num_local, int hidden, int inter)
{
    uint8_t* ptr = static_cast<uint8_t*>(base);
    size_t off = 0;

    auto alloc = [&](size_t bytes) -> uint8_t* {
        uint8_t* p = ptr + off;
        off += align128(bytes);
        return p;
    };

    size_t n_tok   = static_cast<size_t>(tokens > 0 ? tokens : 0);
    size_t n_pairs = n_tok * static_cast<size_t>(top_k > 0 ? top_k : 0);
    size_t n_exp   = static_cast<size_t>(num_local > 0 ? num_local : 0);
    size_t n_hid   = static_cast<size_t>(hidden > 0 ? hidden : 0);
    size_t n_int   = static_cast<size_t>(inter > 0 ? inter : 0);
    size_t blk1    = (n_hid + 31u) >> 5;
    size_t blk2    = (n_int + 31u) >> 5;

    Mxfp8Workspace ws;
    ws.hdr        = reinterpret_cast<int32_t*>(alloc(4u * sizeof(int32_t)));
    ws.exp_counts = reinterpret_cast<int32_t*>(alloc(n_exp * sizeof(int32_t)));
    ws.exp_cursor = reinterpret_cast<int32_t*>(alloc(n_exp * sizeof(int32_t)));
    ws.active_exp = reinterpret_cast<int32_t*>(alloc(n_exp * sizeof(int32_t)));
    ws.exp_offset = reinterpret_cast<int32_t*>(alloc((n_exp + 1u) * sizeof(int32_t)));
    ws.pair_tok   = reinterpret_cast<int32_t*>(alloc(n_pairs * sizeof(int32_t)));
    ws.pair_src   = reinterpret_cast<int32_t*>(alloc(n_pairs * sizeof(int32_t)));
    ws.pair_gamma = reinterpret_cast<float*>(alloc(n_pairs * sizeof(float)));
    ws.pair_valid = alloc(n_pairs * sizeof(uint8_t));
    ws.a1_fp8     = alloc(n_tok * n_hid * sizeof(uint8_t));
    ws.a1_exp     = alloc(n_tok * blk1 * sizeof(uint8_t));
    ws.a2_fp8     = alloc(n_pairs * n_int * sizeof(uint8_t));
    ws.a2_exp     = alloc(n_pairs * blk2 * sizeof(uint8_t));
    ws.slot_out   = reinterpret_cast<float*>(alloc(n_pairs * n_hid * sizeof(float)));
    ws.total_bytes = off;
    return ws;
}

// Warp-cooperative 32-element MXFP8 block quantization (1 element per lane).
// Bit-for-bit identical to mega::mxfp8_quantize_block32 and moe.py _mxfp8_block.
__device__ __forceinline__ void warp_mxfp8_quantize32(
    float val, uint8_t& out_q, uint8_t& out_exp)
{
    const bool any_nan = (__any_sync(0xFFFFFFFFu, isnan(val)) != 0);
    const float amax = mega::warp_reduce_max(fabsf(val));
    const float raw_scale = amax * (1.0f / 448.0f);
    const float min_scale = __int_as_float(0x00400000); // 2^-127
    int exp_i = ((__float_as_int(raw_scale) + 0x007FFFFF) & 0x7F800000) >> 23;
    if (any_nan || isnan(raw_scale)) {
        exp_i = 255;
    } else if (raw_scale <= min_scale) {
        exp_i = 0;
    } else if (exp_i > 254) {
        exp_i = 254;
    }
    out_exp = static_cast<uint8_t>(exp_i);

    float inv;
    if (exp_i == 255) {
        inv = 0.0f;
    } else if (exp_i == 0) {
        inv = 1.7014118346046923e38f; // 2^127
    } else {
        const float scale = __int_as_float(exp_i << 23);
        inv = __frcp_rn(scale);
    }
    const float clamped = fminf(fmaxf(val * inv, -448.0f), 448.0f);
    out_q = mega::ptx_f32_to_e4m3(clamped);
}

// Total static SMEM: 19,584 B (~19.1 KB <= 23 KB) -> 4 CTAs/SM = 76.5 KB <= 100 KB/SM on SM121!
struct SharedMem {
    // 2-stage double-buffered 128-B/row XOR-swizzled weights (shared across Stage 2 & Stage 3):
    // swiz_col16 = col16 ^ (row & 7) -> 0 bank conflicts on both cp.async.cg and ldmatrix_x4_b16!
    alignas(16) uint8_t w_smem[2][64][128]; // 16,384 B

    // 2-stage double-buffered 128-B/tok XOR-swizzled activations (shared across Stage 2 & Stage 3):
    // swiz_col16 = col16 ^ (tok & 7) -> 0 bank conflicts on both cp.async.cg and MMA b0/b1 reads!
    alignas(16) uint8_t a_fp8[2][M_CHUNK][128]; // 2,048 B
    uint8_t a_exp[2][M_CHUNK][4];               //    64 B

    union {
        struct {
            float h[M_CHUNK][32];  // 1,024 B (Stage 2 inline SwiGLU -> block-32 MXFP8 requant)
            float gamma[M_CHUNK];  //    32 B
        } s2;
        struct {
            int32_t src[M_CHUNK];  //    32 B (Stage 3 pair_src indices for deterministic slot_out write)
        } s3;
    };
    int32_t tile_id; // 4 B
};

template <bool HAS_ROCE_AR>
__global__ __launch_bounds__(CTA_THREADS, 8)
void mega_mxfp8_moe_fused_kernel(
    const uint16_t* __restrict__ x_bf16,
    const int32_t* __restrict__ ids,
    const float* __restrict__ weights,
    const int32_t* __restrict__ live_table,
    const uint8_t* __restrict__ w13_weight,
    const int32_t* __restrict__ s13_kmajor,
    const uint8_t* __restrict__ w2_weight,
    const int32_t* __restrict__ s2_kmajor,
    float* __restrict__ y_fp32,
    void* __restrict__ workspace,
    int tokens, int top_k, int start, int num_local,
    int hidden, int inter,
    float gate_cap, float up_cap,
    MegaRoceArParams ar)
{
    __shared__ SharedMem smem;

    cooperative_groups::grid_group grid = cooperative_groups::this_grid();
    const int cta      = static_cast<int>(blockIdx.x);
    const int num_ctas = static_cast<int>(gridDim.x);
    const int tid      = static_cast<int>(threadIdx.x);
    const int warp     = tid >> 5;  // 0..3
    const int lane     = tid & 31;  // 0..31
    const int g        = lane >> 2; // 0..7
    const int t        = lane & 3;  // 0..3
    const int gtid     = cta * CTA_THREADS + tid;
    const int gstr     = num_ctas * CTA_THREADS;

    const int blocks1   = hidden >> 5;
    const int blocks2   = inter >> 5;
    const int w13_words = (blocks1 + 3) >> 2;
    const int w2_words  = (blocks2 + 3) >> 2;

    // Precomputed thread coordinates for 128-B/row cp.async producer & ldmatrix consumer:
    const int w_col16 = tid & 7;                  // 0..7 (8 consecutive threads = 128B cache line)
    const int w_r0    = tid >> 3;                 // 0..15 (4 iterations cover all 64 rows)
    const int w_swiz  = (w_col16 ^ (w_r0 & 7)) << 4;
    const int mat_row = (warp << 4) + (lane & 15);// warp*16 .. warp*16+15 for ldmatrix_x4_b16
    const int mat_r7  = mat_row & 7;
    const int mat_c16 = lane >> 4;                // 0 (bytes 0..15) or 1 (bytes 16..31)

    const int a_tok   = tid >> 3;                 // 0..7 for tid < 64
    const int a_col16 = tid & 7;                  // 0..7
    const int a_swiz  = (a_col16 ^ (a_tok & 7)) << 4;
    const int e_idx   = tid - 64;                 // 0..31 for 64 <= tid < 96
    const int e_tok   = e_idx >> 2;               // 0..7
    const int e_sub   = e_idx & 3;                // 0..3

    Mxfp8Workspace ws = compute_workspace(workspace, tokens, top_k, num_local, hidden, inter);

    // =========================================================================
    // STAGE 1: Live-Row Compaction (CTA 0) + Live-x MXFP8 Quant (All CTAs)
    // =========================================================================

    // 1a. CTA 0 zeroes counters/exp_counts, writes pair_valid, and builds compact active tables.
    if (cta == 0) {
        if (tid < 4) {
            ws.hdr[tid] = 0;
        }
        for (int e = tid; e < num_local; e += CTA_THREADS) {
            ws.exp_counts[e] = 0;
        }
        __syncthreads();

        const int total_slots = tokens * top_k;
        for (int src = tid; src < total_slots; src += CTA_THREADS) {
            const int tok = src / top_k;
            uint8_t valid = 0u;
            if (mega::row_is_live(live_table, tok)) {
                const int local_e = __ldg(ids + src) - start;
                if (local_e >= 0 && local_e < num_local) {
                    atomicAdd(&ws.exp_counts[local_e], 1);
                    valid = 1u;
                }
            }
            ws.pair_valid[src] = valid;
        }
        __syncthreads();

        if (tid == 0) {
            int u = 0;
            int running = 0;
            for (int e = 0; e < num_local; ++e) {
                const int cnt = ws.exp_counts[e];
                if (cnt > 0) {
                    ws.active_exp[u] = e;
                    ws.exp_offset[u] = running;
                    ws.exp_cursor[e] = running;
                    running += cnt;
                    ++u;
                }
            }
            ws.exp_offset[u] = running;
            ws.hdr[2] = u;
            ws.hdr[3] = running;
        }
        __syncthreads();

        for (int src = tid; src < total_slots; src += CTA_THREADS) {
            const int tok = src / top_k;
            if (mega::row_is_live(live_table, tok)) {
                const int local_e = __ldg(ids + src) - start;
                if (local_e >= 0 && local_e < num_local) {
                    const int pos = atomicAdd(&ws.exp_cursor[local_e], 1);
                    ws.pair_tok[pos]   = tok;
                    ws.pair_src[pos]   = src;
                    ws.pair_gamma[pos] = __ldg(weights + src);
                }
            }
        }
    }

    // 1b. Warp-cooperative block-32 MXFP8 quant of live x rows across all CTAs.
    // Remap CTAs 1..num_ctas-1 to warps 0.. so quantization overlaps 100% with CTA 0 compaction!
    {
        const int64_t total_blocks1 = static_cast<int64_t>(tokens) * blocks1;
        const int q_cta    = (cta == 0) ? (num_ctas - 1) : (cta - 1);
        const int q_warp   = (q_cta << 2) + warp;
        const int q_stride = num_ctas << 2;

        for (int64_t tb = q_warp; tb < total_blocks1; tb += q_stride) {
            const int tok = static_cast<int>(tb / blocks1);
            if (!mega::row_is_live(live_table, tok)) continue;
            const int b = static_cast<int>(tb - static_cast<int64_t>(tok) * blocks1);
            const int64_t elem_off = static_cast<int64_t>(tok) * hidden + (b << 5) + lane;
            const float val = __bfloat162float(__ushort_as_bfloat16(__ldg(x_bf16 + elem_off)));

            uint8_t q_byte, out_exp;
            warp_mxfp8_quantize32(val, q_byte, out_exp);
            ws.a1_fp8[elem_off] = q_byte;
            if (lane == 0) {
                ws.a1_exp[static_cast<int64_t>(tok) * blocks1 + b] = out_exp;
            }
        }
    }

    grid.sync();

    const int U = ws.hdr[2];
    if (U > 0) {

    // =========================================================================
    // STAGE 2: Persistent Work-Stealing w13 2-Stage cp.async.cg + ldmatrix_x4 +
    //          Hardware MXFP8 Tensor Core GEMM + Inline SwiGLU + SMEM Requant
    // =========================================================================
    {
        const int total_tiles1    = U * blocks2;
        const int n13             = inter << 1;
        const int num_stages1     = w13_words; // ceil(hidden / 128): 36 exact full stages for hidden=4608
        const int64_t w13_step16  = static_cast<int64_t>(16) * hidden;

        if (tid == 0) {
            smem.tile_id = atomicAdd(&ws.hdr[0], 1);
        }
        __syncthreads();

        while (true) {
            const int tile_id = smem.tile_id;
            if (tile_id >= total_tiles1) break;

            const int u       = tile_id / blocks2;
            const int blk_c   = tile_id - u * blocks2;
            const int c_base  = blk_c << 5; // 32 (gate, up) pairs = 64 rows of w13
            const int e       = ws.active_exp[u];
            const int p_start = ws.exp_offset[u];
            const int p_end   = ws.exp_offset[u + 1];

            const int row_base_cta  = c_base << 1;
            const int sfa_row       = row_base_cta + (warp << 4) + g + ((lane & 1) << 3);
            const uint8_t* w13_ptr0 = w13_weight
                + (static_cast<int64_t>(e) * n13 + row_base_cta + w_r0) * hidden
                + (w_col16 << 4);
            const int32_t* s13_exp_base = s13_kmajor
                + static_cast<int64_t>(e) * w13_words * n13 + sfa_row;

            for (int p0 = p_start; p0 < p_end; p0 += M_CHUNK) {
                const int mc = (p_end - p0 < M_CHUNK) ? (p_end - p0) : M_CHUNK;

                if (tid < mc) {
                    smem.s2.gamma[tid] = __ldg(ws.pair_gamma + p0 + tid);
                }

                // Precompute per-thread activation pointers for the entire K pipeline.
                const int my_a_tok = (tid < 64 && a_tok < mc) ? __ldg(ws.pair_tok + p0 + a_tok) : 0;
                const uint8_t* my_a_ptr = ws.a1_fp8 + static_cast<int64_t>(my_a_tok) * hidden + (a_col16 << 4);
                const int my_e_tok = (tid >= 64 && tid < 96 && e_tok < mc) ? __ldg(ws.pair_tok + p0 + e_tok) : 0;
                const uint8_t* my_e_ptr = ws.a1_exp + static_cast<int64_t>(my_e_tok) * blocks1;

                auto issue_stage1 = [&](int s, int buf) {
                    const int k_byte = s << 7;
                    const bool full_k = (k_byte + 128 <= hidden);
                    const uint8_t* wp = w13_ptr0 + k_byte;
                    if (full_k) {
                        #pragma unroll
                        for (int it = 0; it < 4; ++it) {
                            mega::cp_async_cg_16(&smem.w_smem[buf][w_r0 + (it << 4)][w_swiz], wp);
                            wp += w13_step16;
                        }
                    } else {
                        const bool w_pred = (k_byte + (w_col16 << 4) < hidden);
                        #pragma unroll
                        for (int it = 0; it < 4; ++it) {
                            mega::cp_async_cg_16_pred(&smem.w_smem[buf][w_r0 + (it << 4)][w_swiz], wp, w_pred);
                            wp += w13_step16;
                        }
                    }

                    if (tid < 64) {
                        const bool a_pred = (a_tok < mc) && (k_byte + (a_col16 << 4) < hidden);
                        mega::cp_async_cg_16_pred(&smem.a_fp8[buf][a_tok][a_swiz], my_a_ptr + k_byte, a_pred);
                    } else if (tid < 96) {
                        const int kb = (s << 2) + e_sub;
                        smem.a_exp[buf][e_tok][e_sub] =
                            (e_tok < mc && kb < blocks1) ? __ldg(my_e_ptr + kb) : 0u;
                    }
                    mega::cp_async_commit();
                };

                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

                // Prologue: launch stage 0 into buf 0.
                issue_stage1(0, 0);

                #pragma unroll 1
                for (int s = 0; s < num_stages1; ++s) {
                    const int cur = s & 1;
                    const int nxt = cur ^ 1;

                    // Prefetch stage s+1 into nxt BEFORE waiting on stage s!
                    if (s + 1 < num_stages1) {
                        issue_stage1(s + 1, nxt);
                    }
                    // Load all 4 UE8M0 weight scales for stage s in parallel with cp.async wait!
                    const uint32_t sfa_word = static_cast<uint32_t>(
                        __ldg(s13_exp_base + static_cast<int64_t>(s) * n13));

                    if (s + 1 < num_stages1) {
                        mega::cp_async_wait<1>();
                    } else {
                        mega::cp_async_wait<0>();
                    }
                    __syncthreads();

                    // Consume 4 MXFP8 K-blocks via zero-conflict ldmatrix_x4_b16 -> mma_mxfp8_m16n8k32!
                    #pragma unroll
                    for (int sub = 0; sub < 4; ++sub) {
                        if ((s << 2) + sub < blocks1) {
                            const int w_swiz_c = ((sub << 1) + mat_c16) ^ mat_r7;
                            uint32_t a0, a1, a2, a3;
                            mega::ldmatrix_x4_b16(a0, a1, a2, a3, &smem.w_smem[cur][mat_row][w_swiz_c << 4]);

                            const int b_swiz0 = (sub << 1) ^ g;
                            const int b_swiz1 = ((sub << 1) + 1) ^ g;
                            const uint32_t b0 = reinterpret_cast<const uint32_t*>(&smem.a_fp8[cur][g][b_swiz0 << 4])[t];
                            const uint32_t b1 = reinterpret_cast<const uint32_t*>(&smem.a_fp8[cur][g][b_swiz1 << 4])[t];
                            const uint32_t sfa = (sfa_word >> (sub << 3)) & 0xFFu;
                            const uint32_t sfb = static_cast<uint32_t>(smem.a_exp[cur][g][sub]);

                            mega::mma_mxfp8_m16n8k32(
                                d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, d0, d1, d2, d3, sfa, sfb);
                        }
                    }

                    __syncthreads();
                }

                // Inline warp-shuffle gate/up pairing -> BF16 round -> capped SwiGLU -> BF16 round -> SMEM!
                {
                    const float u0 = __shfl_xor_sync(0xFFFFFFFFu, d0, 4);
                    const float u1 = __shfl_xor_sync(0xFFFFFFFFu, d1, 4);
                    const float u2 = __shfl_xor_sync(0xFFFFFFFFu, d2, 4);
                    const float u3 = __shfl_xor_sync(0xFFFFFFFFu, d3, 4);

                    if ((lane & 4) == 0) {
                        const int c_top = (warp << 3) + (g >> 1);
                        const int c_bot = c_top + 4;
                        const int tok0  = t << 1;
                        const int tok1  = tok0 + 1;

                        if (tok0 < mc) {
                            const float gam0 = smem.s2.gamma[tok0];
                            float h_top = mega::ptx_capped_swiglu(
                                __bfloat162float(__float2bfloat16(d0)),
                                __bfloat162float(__float2bfloat16(u0)),
                                gam0, gate_cap, up_cap);
                            smem.s2.h[tok0][c_top] = __bfloat162float(__float2bfloat16(h_top));

                            float h_bot = mega::ptx_capped_swiglu(
                                __bfloat162float(__float2bfloat16(d2)),
                                __bfloat162float(__float2bfloat16(u2)),
                                gam0, gate_cap, up_cap);
                            smem.s2.h[tok0][c_bot] = __bfloat162float(__float2bfloat16(h_bot));
                        }
                        if (tok1 < mc) {
                            const float gam1 = smem.s2.gamma[tok1];
                            float h_top = mega::ptx_capped_swiglu(
                                __bfloat162float(__float2bfloat16(d1)),
                                __bfloat162float(__float2bfloat16(u1)),
                                gam1, gate_cap, up_cap);
                            smem.s2.h[tok1][c_top] = __bfloat162float(__float2bfloat16(h_top));

                            float h_bot = mega::ptx_capped_swiglu(
                                __bfloat162float(__float2bfloat16(d3)),
                                __bfloat162float(__float2bfloat16(u3)),
                                gam1, gate_cap, up_cap);
                            smem.s2.h[tok1][c_bot] = __bfloat162float(__float2bfloat16(h_bot));
                        }
                    }
                }

                __syncthreads();

                // Warp-cooperative block-32 MXFP8 requantization directly from SMEM -> a2_fp8, a2_exp!
                for (int tok_loc = warp; tok_loc < mc; tok_loc += 4) {
                    const float val = smem.s2.h[tok_loc][lane];
                    uint8_t q_byte, out_exp;
                    warp_mxfp8_quantize32(val, q_byte, out_exp);
                    const int64_t p = p0 + tok_loc;
                    ws.a2_fp8[p * inter + c_base + lane] = q_byte;
                    if (lane == 0) {
                        ws.a2_exp[p * blocks2 + blk_c] = out_exp;
                    }
                }

                __syncthreads();
            }

            if (tid == 0) {
                smem.tile_id = atomicAdd(&ws.hdr[0], 1);
            }
            __syncthreads();
        }
    }

    grid.sync();

    // =========================================================================
    // STAGE 3: Persistent Work-Stealing w2 2-Stage cp.async.cg + ldmatrix_x4 +
    //          Hardware MXFP8 Tensor Core GEMM + BF16-Rounded FP32 Combine
    // =========================================================================
    {
        const int n2_tiles       = (hidden + N2_ROWS_PER_CTA - 1) / N2_ROWS_PER_CTA;
        const int total_tiles2   = U * n2_tiles;
        const int num_stages2    = w2_words; // ceil(inter / 128): 5 stages for inter=576 (4 full + 1 half)
        const int64_t w2_step16  = static_cast<int64_t>(16) * inter;

        if (tid == 0) {
            smem.tile_id = atomicAdd(&ws.hdr[1], 1);
        }
        __syncthreads();

        while (true) {
            const int tile_id = smem.tile_id;
            if (tile_id >= total_tiles2) break;

            const int u       = tile_id / n2_tiles;
            const int r_tile  = tile_id - u * n2_tiles;
            const int r_base  = r_tile * N2_ROWS_PER_CTA;
            const int e       = ws.active_exp[u];
            const int p_start = ws.exp_offset[u];
            const int p_end   = ws.exp_offset[u + 1];

            const int row_base_warp = r_base + (warp << 4);
            const int r_top         = row_base_warp + g;
            const int r_bot         = r_top + 8;
            const int sfa_row       = row_base_warp + g + ((lane & 1) << 3);
            const int sfa_safe      = (sfa_row < hidden) ? sfa_row : (hidden - 1);
            const bool full_rows    = (r_base + N2_ROWS_PER_CTA <= hidden);

            const uint8_t* w2_exp_base = w2_weight + static_cast<int64_t>(e) * hidden * inter;
            const uint8_t* w2_ptr0     = w2_exp_base
                + static_cast<int64_t>(full_rows ? (r_base + w_r0) : 0) * inter
                + (w_col16 << 4);
            const int32_t* s2_exp_base = s2_kmajor
                + static_cast<int64_t>(e) * w2_words * hidden + sfa_safe;

            for (int p0 = p_start; p0 < p_end; p0 += M_CHUNK) {
                const int mc = (p_end - p0 < M_CHUNK) ? (p_end - p0) : M_CHUNK;

                if (tid < mc) {
                    smem.s3.src[tid] = __ldg(ws.pair_src + p0 + tid);
                }

                // Precompute per-thread a2 pointers for the entire K pipeline.
                const int64_t my_a_p = (tid < 64 && a_tok < mc) ? (p0 + a_tok) : 0;
                const uint8_t* my_a_ptr = ws.a2_fp8 + my_a_p * inter + (a_col16 << 4);
                const int64_t my_e_p = (tid >= 64 && tid < 96 && e_tok < mc) ? (p0 + e_tok) : 0;
                const uint8_t* my_e_ptr = ws.a2_exp + my_e_p * blocks2;

                auto issue_stage2 = [&](int s, int buf) {
                    const int k_byte = s << 7;
                    const bool full_k = (k_byte + 128 <= inter);
                    if (full_rows && full_k) {
                        const uint8_t* wp = w2_ptr0 + k_byte;
                        #pragma unroll
                        for (int it = 0; it < 4; ++it) {
                            mega::cp_async_cg_16(&smem.w_smem[buf][w_r0 + (it << 4)][w_swiz], wp);
                            wp += w2_step16;
                        }
                    } else {
                        const bool k_ok = (k_byte + (w_col16 << 4) < inter);
                        #pragma unroll
                        for (int it = 0; it < 4; ++it) {
                            const int r_loc  = w_r0 + (it << 4);
                            const int r_glob = r_base + r_loc;
                            const bool pred  = (r_glob < hidden) && k_ok;
                            const int r_safe = (r_glob < hidden) ? r_glob : (hidden - 1);
                            const uint8_t* wp = w2_exp_base + static_cast<int64_t>(r_safe) * inter + k_byte + (w_col16 << 4);
                            mega::cp_async_cg_16_pred(&smem.w_smem[buf][r_loc][w_swiz], wp, pred);
                        }
                    }

                    if (tid < 64) {
                        const bool a_pred = (a_tok < mc) && (k_byte + (a_col16 << 4) < inter);
                        mega::cp_async_cg_16_pred(&smem.a_fp8[buf][a_tok][a_swiz], my_a_ptr + k_byte, a_pred);
                    } else if (tid < 96) {
                        const int kb = (s << 2) + e_sub;
                        smem.a_exp[buf][e_tok][e_sub] =
                            (e_tok < mc && kb < blocks2) ? __ldg(my_e_ptr + kb) : 0u;
                    }
                    mega::cp_async_commit();
                };

                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

                // Prologue: launch stage 0 into buf 0.
                issue_stage2(0, 0);

                #pragma unroll 1
                for (int s = 0; s < num_stages2; ++s) {
                    const int cur = s & 1;
                    const int nxt = cur ^ 1;

                    if (s + 1 < num_stages2) {
                        issue_stage2(s + 1, nxt);
                    }
                    const uint32_t sfa_word = static_cast<uint32_t>(
                        __ldg(s2_exp_base + static_cast<int64_t>(s) * hidden));

                    if (s + 1 < num_stages2) {
                        mega::cp_async_wait<1>();
                    } else {
                        mega::cp_async_wait<0>();
                    }
                    __syncthreads();

                    #pragma unroll
                    for (int sub = 0; sub < 4; ++sub) {
                        if ((s << 2) + sub < blocks2) {
                            const int w_swiz_c = ((sub << 1) + mat_c16) ^ mat_r7;
                            uint32_t a0, a1, a2, a3;
                            mega::ldmatrix_x4_b16(a0, a1, a2, a3, &smem.w_smem[cur][mat_row][w_swiz_c << 4]);

                            const int b_swiz0 = (sub << 1) ^ g;
                            const int b_swiz1 = ((sub << 1) + 1) ^ g;
                            const uint32_t b0 = reinterpret_cast<const uint32_t*>(&smem.a_fp8[cur][g][b_swiz0 << 4])[t];
                            const uint32_t b1 = reinterpret_cast<const uint32_t*>(&smem.a_fp8[cur][g][b_swiz1 << 4])[t];
                            const uint32_t sfa = (sfa_word >> (sub << 3)) & 0xFFu;
                            const uint32_t sfb = static_cast<uint32_t>(smem.a_exp[cur][g][sub]);

                            mega::mma_mxfp8_m16n8k32(
                                d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, d0, d1, d2, d3, sfa, sfb);
                        }
                    }

                    __syncthreads();
                }

                // Plain non-atomic BF16-rounded stores to ws.slot_out[pair_src * hidden + r] (100% deterministic!)
                {
                    const int tok0 = t << 1;
                    const int tok1 = tok0 + 1;
                    if (r_top < hidden) {
                        if (tok0 < mc) {
                            ws.slot_out[static_cast<int64_t>(smem.s3.src[tok0]) * hidden + r_top] =
                                __bfloat162float(__float2bfloat16(d0));
                        }
                        if (tok1 < mc) {
                            ws.slot_out[static_cast<int64_t>(smem.s3.src[tok1]) * hidden + r_top] =
                                __bfloat162float(__float2bfloat16(d1));
                        }
                    }
                    if (r_bot < hidden) {
                        if (tok0 < mc) {
                            ws.slot_out[static_cast<int64_t>(smem.s3.src[tok0]) * hidden + r_bot] =
                                __bfloat162float(__float2bfloat16(d2));
                        }
                        if (tok1 < mc) {
                            ws.slot_out[static_cast<int64_t>(smem.s3.src[tok1]) * hidden + r_bot] =
                                __bfloat162float(__float2bfloat16(d3));
                        }
                    }
                }

                __syncthreads();
            }

            if (tid == 0) {
                smem.tile_id = atomicAdd(&ws.hdr[1], 1);
            }
            __syncthreads();
        }
    }

    grid.sync();
    } // end if (U > 0)

    // =========================================================================
    // STAGE 4: Deterministic Top-K Order FP32 Combine into y_fp32 (Bit-Exact!)
    //          + optional inline b12x RoCE one-shot all-reduce epilogue
    // =========================================================================
    {
        if constexpr (HAS_ROCE_AR) {
            const uint32_t ar_poisoned  = mega::roce_ld_relaxed_gpu_u32(ar.poison_ptr);
            const uint32_t ar_epoch     = mega::roce_ld_relaxed_gpu_u32(ar.epoch_ptr);
            const uint32_t ar_seq       = ar_epoch + 1u;
            const int64_t  ar_slot      = static_cast<int64_t>(ar_seq & 1u);
            const int64_t  ar_send_slot = ar.send_base + ar_slot * ar.slot_bytes;
            const int64_t  ar_entries   = reinterpret_cast<int64_t>(ar.live_table) + 8;

            const int hidden4 = hidden >> 2;
            const int64_t total4 = static_cast<int64_t>(tokens) * hidden4;
            float4* y4 = reinterpret_cast<float4*>(y_fp32);
            #pragma unroll 1
            for (int64_t idx = gtid; idx < total4; idx += gstr) {
                const int tok = static_cast<int>(idx / hidden4);
                const int c4  = static_cast<int>(idx - static_cast<int64_t>(tok) * hidden4);
                float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (U > 0) {
                    const int src_base = tok * top_k;
                    for (int k = 0; k < top_k; ++k) {
                        const int src = src_base + k;
                        if (__ldg(ws.pair_valid + src)) {
                            const float4 v = __ldg(
                                reinterpret_cast<const float4*>(ws.slot_out + static_cast<int64_t>(src) * hidden) + c4);
                            sum.x += v.x;
                            sum.y += v.y;
                            sum.z += v.z;
                            sum.w += v.w;
                        }
                    }
                }
                y4[idx] = sum;
                if (ar_poisoned == 0u) {
                    if (ar.live_table == nullptr) {
                        mega::roce_st_global_v4_u32(
                            ar_send_slot + idx * 16,
                            __float_as_uint(sum.x), __float_as_uint(sum.y),
                            __float_as_uint(sum.z), __float_as_uint(sum.w));
                    } else {
                        const uint32_t entry = mega::roce_ld_relaxed_gpu_u32(
                            ar_entries + static_cast<int64_t>(tok) * 4);
                        if (entry != 0u) {
                            const int64_t compact_idx =
                                static_cast<int64_t>(entry - 1u) * hidden4 + c4;
                            mega::roce_st_global_v4_u32(
                                ar_send_slot + compact_idx * 16,
                                __float_as_uint(sum.x), __float_as_uint(sum.y),
                                __float_as_uint(sum.z), __float_as_uint(sum.w));
                        }
                    }
                }
            }

            mega::mega_roce_ar_finish_fp32(
                ar, y_fp32, tokens, hidden, ar_poisoned, ar_seq, ar_slot, grid);
        } else {
            (void)ar;
            const int64_t total_elems = static_cast<int64_t>(tokens) * hidden;
            if ((reinterpret_cast<uintptr_t>(y_fp32) & 15u) == 0u && (hidden & 3) == 0) {
                const int h4 = hidden >> 2;
                const int64_t total4 = static_cast<int64_t>(tokens) * h4;
                float4* y4 = reinterpret_cast<float4*>(y_fp32);
                for (int64_t idx4 = gtid; idx4 < total4; idx4 += gstr) {
                    const int tok = static_cast<int>(idx4 / h4);
                    const int r4  = static_cast<int>(idx4 - static_cast<int64_t>(tok) * h4);
                    float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    if (U > 0) {
                        const int src_base = tok * top_k;
                        for (int k = 0; k < top_k; ++k) {
                            const int src = src_base + k;
                            if (__ldg(ws.pair_valid + src)) {
                                const float4 v = __ldg(
                                    reinterpret_cast<const float4*>(ws.slot_out + static_cast<int64_t>(src) * hidden) + r4);
                                sum.x += v.x;
                                sum.y += v.y;
                                sum.z += v.z;
                                sum.w += v.w;
                            }
                        }
                    }
                    y4[idx4] = sum;
                }
            } else {
                for (int64_t idx = gtid; idx < total_elems; idx += gstr) {
                    const int tok = static_cast<int>(idx / hidden);
                    const int r   = static_cast<int>(idx - static_cast<int64_t>(tok) * hidden);
                    float sum = 0.0f;
                    if (U > 0) {
                        const int src_base = tok * top_k;
                        for (int k = 0; k < top_k; ++k) {
                            const int src = src_base + k;
                            if (__ldg(ws.pair_valid + src)) {
                                sum += __ldg(ws.slot_out + static_cast<int64_t>(src) * hidden + r);
                            }
                        }
                    }
                    y_fp32[idx] = sum;
                }
            }
        }
    }
}

} // namespace

extern "C" {

size_t mega_mxfp8_moe_workspace_bytes(int max_tokens, int top_k, int num_local, int hidden, int inter) {
    Mxfp8Workspace ws = compute_workspace(nullptr, max_tokens, top_k, num_local, hidden, inter);
    return ws.total_bytes;
}

int mega_mxfp8_moe_fused(
    const void* x_bf16,
    const int32_t* ids,
    const float* weights,
    const int32_t* live_table,
    const uint8_t* w13_weight,
    const int32_t* s13_kmajor,
    const uint8_t* w2_weight,
    const int32_t* s2_kmajor,
    float* y_fp32,
    void* workspace,
    int tokens, int top_k, int start, int num_local,
    int hidden, int inter,
    float gate_cap, float up_cap,
    const MegaRoceArParams* roce_ar,
    cudaStream_t stream)
{
    if (tokens <= 0 || hidden <= 0 || inter <= 0 || top_k <= 0) {
        return static_cast<int>(cudaSuccess);
    }

    auto query_coop_grid_size = [](const void* kernel_fn) -> int {
        int max_blocks_per_sm = 0;
        cudaError_t occ_err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &max_blocks_per_sm, kernel_fn, CTA_THREADS, 0);
        if (occ_err != cudaSuccess || max_blocks_per_sm < 1) {
            max_blocks_per_sm = 1;
        }
        if (max_blocks_per_sm > 4) {
            max_blocks_per_sm = 4;
        }
        return mega::GB10_NUM_SMS * max_blocks_per_sm;
    };

    MegaRoceArParams ar_val{};
    const bool has_ar = (roce_ar != nullptr);
    if (has_ar) {
        ar_val = *roce_ar;
    }

    const uint16_t* x_ptr = static_cast<const uint16_t*>(x_bf16);
    void* args[] = {
        &x_ptr,
        &ids,
        &weights,
        &live_table,
        &w13_weight,
        &s13_kmajor,
        &w2_weight,
        &s2_kmajor,
        &y_fp32,
        &workspace,
        &tokens,
        &top_k,
        &start,
        &num_local,
        &hidden,
        &inter,
        &gate_cap,
        &up_cap,
        &ar_val
    };

    dim3 block(CTA_THREADS);
    if (has_ar) {
        static int cached_grid_ctas_ar = 0;
        if (cached_grid_ctas_ar == 0) {
            cached_grid_ctas_ar = query_coop_grid_size(
                reinterpret_cast<const void*>(mega_mxfp8_moe_fused_kernel<true>));
        }
        dim3 grid(static_cast<unsigned int>(cached_grid_ctas_ar));
        cudaError_t err = cudaLaunchCooperativeKernel(
            reinterpret_cast<const void*>(mega_mxfp8_moe_fused_kernel<true>),
            grid, block, args, 0, stream);
        return static_cast<int>(err);
    } else {
        static int cached_grid_ctas = 0;
        if (cached_grid_ctas == 0) {
            cached_grid_ctas = query_coop_grid_size(
                reinterpret_cast<const void*>(mega_mxfp8_moe_fused_kernel<false>));
        }
        dim3 grid(static_cast<unsigned int>(cached_grid_ctas));
        cudaError_t err = cudaLaunchCooperativeKernel(
            reinterpret_cast<const void*>(mega_mxfp8_moe_fused_kernel<false>),
            grid, block, args, 0, stream);
        return static_cast<int>(err);
    }
}

} // extern "C"
