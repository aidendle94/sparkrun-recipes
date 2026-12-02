// Inkling-2-Small SM121 (GB10) Megakernel Suite — V3:
//   - mega_p12_linear (V2): Live-Row-Aware Sector-Coalesced P12 Dense GEMM via mma_bf16_m16n8k16 + Optional Softcap
//   - mega_router_topk (V3): Persistent 96-CTA (2 CTAs/SM) 16-Way Split-K Cooperative Router GEMM via
//                            cp.async.cg 2-Stage 128-B/Row SMEM + ldmatrix_x4_b16 + mma_bf16_m16n8k16
//                            + Exact Top-8 LogSigmoid Renorm + Dead-Row Masking
//
// 100% CUDA-graph capturable (zero host syncs, fixed grids, preallocated workspace).

#include "megakernel_api.h"
#include "common_sm121.cuh"

namespace mega {

// ============================================================================
// Internal Helpers
// ============================================================================

static inline size_t align_up_256(size_t n) {
    return (n + 255u) & ~static_cast<size_t>(255u);
}

// Exact P12 BF16 bit reconstruction -> uint16_t bits (matching patches/dense_p12.py bit-for-bit).
__device__ __forceinline__ uint32_t unpack_p12_bf16_u16(
    uint32_t a_byte, uint32_t e_nib, uint32_t base_r)
{
    const uint32_t bits = ((a_byte & 0x80u) << 8)
                        | (a_byte & 0x7Fu)
                        | (base_r + (e_nib << 7));
    return ((a_byte == 0x80u) && (e_nib == 0u)) ? 0u : (bits & 0xFFFFu);
}

// Unpack 2 P12 weights (k = 2*t, 2*t+1) from Half 0 (high nibbles of e) -> packed bf16x2 uint32_t.
__device__ __forceinline__ uint32_t unpack_p12_bf16x2_hi(
    uint32_t a_pair, uint32_t e_pair, uint32_t base_r)
{
    const uint32_t lo = unpack_p12_bf16_u16(a_pair & 0xFFu,        (e_pair >>  4) & 0xFu, base_r);
    const uint32_t hi = unpack_p12_bf16_u16((a_pair >> 8) & 0xFFu, (e_pair >> 12) & 0xFu, base_r);
    return lo | (hi << 16);
}

// Unpack 2 P12 weights (k = 2*t, 2*t+1) from Half 1 (low nibbles of e) -> packed bf16x2 uint32_t.
__device__ __forceinline__ uint32_t unpack_p12_bf16x2_lo(
    uint32_t a_pair, uint32_t e_pair, uint32_t base_r)
{
    const uint32_t lo = unpack_p12_bf16_u16(a_pair & 0xFFu,        (e_pair >>  0) & 0xFu, base_r);
    const uint32_t hi = unpack_p12_bf16_u16((a_pair >> 8) & 0xFFu, (e_pair >>  8) & 0xFu, base_r);
    return lo | (hi << 16);
}

// Given a 64-byte quad load (4 threads t=0..3 each holding 16 consecutive bytes in `v`),
// extract the two 16-bit pairs needed by thread `t` for K=16 MMA step `ks` (0..3):
//   lo_pair = bytes {ks*16 + 2*t,     ks*16 + 2*t + 1}
//   hi_pair = bytes {ks*16 + 8 + 2*t, ks*16 + 8 + 2*t + 1}
__device__ __forceinline__ void quad_extract_16b_step(
    uint4 v, int lane, int ks,
    uint32_t& lo_pair, uint32_t& hi_pair)
{
    const int t = lane & 3;
    const int src_lane = (lane & ~3) + ks;
    const uint32_t sx = __shfl_sync(0xFFFFFFFFu, v.x, src_lane);
    const uint32_t sy = __shfl_sync(0xFFFFFFFFu, v.y, src_lane);
    const uint32_t sz = __shfl_sync(0xFFFFFFFFu, v.z, src_lane);
    const uint32_t sw = __shfl_sync(0xFFFFFFFFu, v.w, src_lane);
    const uint32_t lo32 = (t < 2) ? sx : sy;
    const uint32_t hi32 = (t < 2) ? sz : sw;
    const uint32_t shift = (t & 1) << 4;
    lo_pair = (lo32 >> shift) & 0xFFFFu;
    hi_pair = (hi32 >> shift) & 0xFFFFu;
}

// Warp-level max reduction on uint64_t (ARM64-safe explicit unsigned long long cast).
__device__ __forceinline__ uint64_t warp_reduce_max_u64(uint64_t v) {
    unsigned long long uv = static_cast<unsigned long long>(v);
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        unsigned long long other = __shfl_xor_sync(0xFFFFFFFFu, uv, offset);
        if (other > uv) uv = other;
    }
    return static_cast<uint64_t>(uv);
}

// Exact IEEE-754 float -> order-preserving uint32 key (matching sglang/kernels/ops/moe/gate_topk.py).
__device__ __forceinline__ uint32_t fpval_to_key(float v) {
    const uint32_t u = __float_as_uint(v);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

// Resolve input source index for output row `r`.
__device__ __forceinline__ int resolve_row_src(
    int r, int N,
    const int32_t* __restrict__ row_src_map,
    const int32_t* __restrict__ source_ranges,
    int num_ranges)
{
    if (r >= N) return 0;
    if (row_src_map != nullptr) {
        return __ldg(row_src_map + r);
    }
    if (num_ranges > 0 && source_ranges != nullptr) {
        for (int i = 0; i < num_ranges; ++i) {
            const int first_n = __ldg(source_ranges + i * 3 + 0);
            const int end_n   = __ldg(source_ranges + i * 3 + 1);
            if (r >= first_n && r < end_n) {
                return __ldg(source_ranges + i * 3 + 2);
            }
        }
    }
    return 0;
}

// Compact live row indices in [row_base, row_base + batch_rows) (batch_rows <= 64) into smem_live_rows.
// Must be called by warp 0 (wid == 0); returns number of live rows written (valid on lane 0).
__device__ __forceinline__ int compact_live_batch64_warp0(
    const int32_t* __restrict__ live_table,
    int row_base,
    int batch_rows,
    int lane,
    int32_t* smem_live_rows,
    bool& any_dead_out)
{
    if (live_table == nullptr) {
        if (lane < batch_rows) {
            smem_live_rows[lane] = row_base + lane;
        }
        if (lane + 32 < batch_rows) {
            smem_live_rows[lane + 32] = row_base + lane + 32;
        }
        any_dead_out = false;
        return batch_rows;
    }

    const bool live0 = (lane < batch_rows) && row_is_live(live_table, row_base + lane);
    const uint32_t mask0 = __ballot_sync(0xFFFFFFFFu, live0);
    const int n0 = __popc(mask0);
    if (live0) {
        const uint32_t before = mask0 & ((1u << lane) - 1u);
        smem_live_rows[__popc(before)] = row_base + lane;
    }

    const bool live1 = (lane + 32 < batch_rows) && row_is_live(live_table, row_base + lane + 32);
    const uint32_t mask1 = __ballot_sync(0xFFFFFFFFu, live1);
    const int n1 = __popc(mask1);
    if (live1) {
        const uint32_t before = mask1 & ((1u << lane) - 1u);
        smem_live_rows[n0 + __popc(before)] = row_base + lane + 32;
    }

    const int total = n0 + n1;
    any_dead_out = (total < batch_rows);
    return total;
}

// Load packed bf16x2 (k0, k0+1) from global memory safely (handles arbitrary stride alignment).
__device__ __forceinline__ uint32_t load_bf16x2_gmem(
    const __nv_bfloat16* __restrict__ p, bool aligned4)
{
    if (aligned4) {
        return __ldg(reinterpret_cast<const uint32_t*>(p));
    }
    const uint32_t lo = static_cast<uint32_t>(__bfloat16_as_ushort(__ldg(p + 0)));
    const uint32_t hi = static_cast<uint32_t>(__bfloat16_as_ushort(__ldg(p + 1)));
    return lo | (hi << 16);
}

// ============================================================================
// 1. P12 Dense Linear Megakernel V2 (Blackwell BF16 Tensor Core MMA)
// ============================================================================

template <int N_TILES, int MIN_BLOCKS>
__global__ void __launch_bounds__(128, MIN_BLOCKS)
mega_p12_linear_v2_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const uint8_t* __restrict__ a,
    const uint8_t* __restrict__ e,
    const int32_t* __restrict__ base,
    const int32_t* __restrict__ ecol,
    const float* __restrict__ eval,
    const int32_t* __restrict__ count,
    const int32_t* __restrict__ live_table,
    const int32_t* __restrict__ row_src_map,
    const int32_t* __restrict__ source_ranges,
    int num_ranges,
    void* __restrict__ out,
    int rows, int N, int K,
    int stride_x, int stride_xs, int max_slots,
    int out_fp32, float softcap)
{
    constexpr int M_CHUNK = N_TILES * 8;
    constexpr int STAGES  = (N_TILES <= 4) ? 2 : 1;
    // Padded row stride: 264 bf16 = 528 bytes = 132 banks (132 % 32 == 4) -> ZERO bank conflicts!
    constexpr int SMEM_X_STRIDE = 264;

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;   // 0..3 (4 warps = 64 output rows/CTA)
    const int lane = tid & 31;   // 0..31
    const int g    = lane >> 2;  // 0..7
    const int t    = lane & 3;   // 0..3

    const int r_cta  = blockIdx.x * 64;
    const int r_warp = r_cta + (wid << 4);
    const int r0     = r_warp + g;
    const int r1     = r_warp + g + 8;
    const bool valid0 = (r0 < N);
    const bool valid1 = (r1 < N);

    __shared__ alignas(16) __nv_bfloat16 smem_x[STAGES][M_CHUNK * SMEM_X_STRIDE];
    __shared__ int32_t smem_live_rows[64];
    __shared__ int32_t smem_row_src[64];
    __shared__ int32_t smem_live_count;
    __shared__ int32_t smem_any_dead;
    __shared__ int32_t smem_single_src;

    // Resolve source id for all 64 output rows of this CTA once.
    if (tid < 64) {
        smem_row_src[tid] = resolve_row_src(r_cta + tid, N, row_src_map, source_ranges, num_ranges);
    }
    __syncthreads();

    if (tid == 0) {
        const int s0 = smem_row_src[0];
        int single = 1;
        for (int i = 1; i < 64; ++i) {
            if (r_cta + i < N && smem_row_src[i] != s0) {
                single = 0;
                break;
            }
        }
        smem_single_src = single;
    }
    __syncthreads();

    const bool single_src = (smem_single_src != 0);
    const int cta_src = smem_row_src[0];
    const int src0 = valid0 ? smem_row_src[(wid << 4) + g]     : cta_src;
    const int src1 = valid1 ? smem_row_src[(wid << 4) + g + 8] : src0;

    // Determine distinct source range within this 16-row warp (used only on rare boundary CTAs).
    int warp_min_src = valid0 ? src0 : (valid1 ? src1 : 0x7FFFFFFF);
    int warp_max_src = valid0 ? src0 : (valid1 ? src1 : -1);
    if (valid1) {
        if (src1 < warp_min_src) warp_min_src = src1;
        if (src1 > warp_max_src) warp_max_src = src1;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const int o_min = __shfl_xor_sync(0xFFFFFFFFu, warp_min_src, off);
        const int o_max = __shfl_xor_sync(0xFFFFFFFFu, warp_max_src, off);
        if (o_min < warp_min_src) warp_min_src = o_min;
        if (o_max > warp_max_src) warp_max_src = o_max;
    }

    const __nv_bfloat16* x_cta_src = x_bf16 + static_cast<int64_t>(cta_src) * stride_xs;

    const bool x_aligned16 =
        ((reinterpret_cast<uintptr_t>(x_bf16) & 15u) == 0u) &&
        ((stride_x & 7) == 0) &&
        ((stride_xs & 7) == 0);
    const bool x_aligned4 =
        ((reinterpret_cast<uintptr_t>(x_bf16) & 3u) == 0u) &&
        ((stride_x & 1) == 0) &&
        ((stride_xs & 1) == 0);

    // Precompute per-row weight pointers and P12 base exponent.
    const uint8_t* a_row0 = valid0 ? (a + static_cast<int64_t>(r0) * K) : nullptr;
    const uint8_t* a_row1 = valid1 ? (a + static_cast<int64_t>(r1) * K) : nullptr;
    const uint8_t* e_row0 = valid0 ? (e + static_cast<int64_t>(r0) * (K >> 1)) : nullptr;
    const uint8_t* e_row1 = valid1 ? (e + static_cast<int64_t>(r1) * (K >> 1)) : nullptr;
    const uint32_t base_r0 = valid0 ? static_cast<uint32_t>(__ldg(base + r0)) : 0u;
    const uint32_t base_r1 = valid1 ? static_cast<uint32_t>(__ldg(base + r1)) : 0u;

    const int num_tiles = K >> 8; // K / 256

    // Outer batch loop of 64 rows (runs ONCE for all decode/verify M <= 64).
    for (int row_base = 0; row_base < rows; row_base += 64) {
        const int batch_rows = ((rows - row_base) < 64) ? (rows - row_base) : 64;

        if (wid == 0) {
            bool any_dead = false;
            const int n_live = compact_live_batch64_warp0(
                live_table, row_base, batch_rows, lane, smem_live_rows, any_dead);
            if (lane == 0) {
                smem_live_count = n_live;
                smem_any_dead   = any_dead ? 1 : 0;
            }
        }
        __syncthreads();

        const int m_live = smem_live_count;

        // Cleanly zero dead output rows (coalesced across the 64 output columns of this CTA).
        if (smem_any_dead) {
            const int out_col = r_cta + (tid & 63);
            if (out_col < N) {
                const int half_start = (tid >> 6) << 5; // 0 or 32
                const int half_end   = (half_start + 32 < batch_rows) ? (half_start + 32) : batch_rows;
                for (int i = half_start; i < half_end; ++i) {
                    if (!row_is_live(live_table, row_base + i)) {
                        const int64_t out_idx = static_cast<int64_t>(row_base + i) * N + out_col;
                        if (out_fp32) {
                            reinterpret_cast<float*>(out)[out_idx] = 0.0f;
                        } else {
                            reinterpret_cast<__nv_bfloat16*>(out)[out_idx] = __ushort_as_bfloat16(0u);
                        }
                    }
                }
            }
        }

        // Process live rows in chunks of M_CHUNK = N_TILES * 8 (1 pass for all M <= 64!).
        for (int m0 = 0; m0 < m_live; m0 += M_CHUNK) {
            const int mc = ((m_live - m0) < M_CHUNK) ? (m_live - m0) : M_CHUNK;
            const int nt_active = (mc + 7) >> 3;

            float d[N_TILES][4];
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                d[nt][0] = 0.0f;
                d[nt][1] = 0.0f;
                d[nt][2] = 0.0f;
                d[nt][3] = 0.0f;
            }

            if (single_src) {
                // Fast path (95%+ of CTAs): cache BK=256 tile of X in bank-conflict-free SMEM.
                for (int tile_k = 0; tile_k < num_tiles; ++tile_k) {
                    const int buf = (STAGES == 2) ? (tile_k & 1) : 0;
                    const int k_tile = tile_k << 8;

                    // 4 warps cooperatively load mc rows x 256 bf16 (32 lanes x 8 bf16 = 256 bf16/row).
                    for (int r_off = wid; r_off < mc; r_off += 4) {
                        const int tok = smem_live_rows[m0 + r_off];
                        const __nv_bfloat16* src_p =
                            x_cta_src + static_cast<int64_t>(tok) * stride_x + k_tile + (lane << 3);
                        __nv_bfloat16* dst_p = &smem_x[buf][r_off * SMEM_X_STRIDE + (lane << 3)];
                        if (x_aligned16) {
                            *reinterpret_cast<uint4*>(dst_p) =
                                __ldg(reinterpret_cast<const uint4*>(src_p));
                        } else {
                            #pragma unroll
                            for (int i = 0; i < 8; ++i) {
                                dst_p[i] = __ldg(src_p + i);
                            }
                        }
                    }
                    __syncthreads();

                    // Process BK=256 tile in two 64-byte e-chunks (s64 = 0, 64).
                    // Each 64-byte load of `e` feeds BOTH Half 0 (hi nibbles) and Half 1 (lo nibbles)!
                    #pragma unroll 1
                    for (int s64 = 0; s64 < 128; s64 += 64) {
                        const uint4 ev0 = valid0
                            ? __ldg(reinterpret_cast<const uint4*>(e_row0 + (tile_k << 7) + s64) + t)
                            : make_uint4(0u, 0u, 0u, 0u);
                        const uint4 ev1 = valid1
                            ? __ldg(reinterpret_cast<const uint4*>(e_row1 + (tile_k << 7) + s64) + t)
                            : make_uint4(0u, 0u, 0u, 0u);

                        #pragma unroll 1
                        for (int h = 0; h < 2; ++h) {
                            const int h_off = h << 7; // 0 or 128
                            const uint4 av0 = valid0
                                ? __ldg(reinterpret_cast<const uint4*>(a_row0 + k_tile + h_off + s64) + t)
                                : make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
                            const uint4 av1 = valid1
                                ? __ldg(reinterpret_cast<const uint4*>(a_row1 + k_tile + h_off + s64) + t)
                                : make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);

                            #pragma unroll 1
                            for (int ks = 0; ks < 4; ++ks) {
                                uint32_t e0_lo, e0_hi, e1_lo, e1_hi;
                                uint32_t a0_lo, a0_hi, a1_lo, a1_hi;
                                quad_extract_16b_step(ev0, lane, ks, e0_lo, e0_hi);
                                quad_extract_16b_step(ev1, lane, ks, e1_lo, e1_hi);
                                quad_extract_16b_step(av0, lane, ks, a0_lo, a0_hi);
                                quad_extract_16b_step(av1, lane, ks, a1_lo, a1_hi);

                                const uint32_t a0 = (h == 0)
                                    ? unpack_p12_bf16x2_hi(a0_lo, e0_lo, base_r0)
                                    : unpack_p12_bf16x2_lo(a0_lo, e0_lo, base_r0);
                                const uint32_t a2 = (h == 0)
                                    ? unpack_p12_bf16x2_hi(a0_hi, e0_hi, base_r0)
                                    : unpack_p12_bf16x2_lo(a0_hi, e0_hi, base_r0);
                                const uint32_t a1 = (h == 0)
                                    ? unpack_p12_bf16x2_hi(a1_lo, e1_lo, base_r1)
                                    : unpack_p12_bf16x2_lo(a1_lo, e1_lo, base_r1);
                                const uint32_t a3 = (h == 0)
                                    ? unpack_p12_bf16x2_hi(a1_hi, e1_hi, base_r1)
                                    : unpack_p12_bf16x2_lo(a1_hi, e1_hi, base_r1);

                                const int k_step = h_off + s64 + (ks << 4);
                                #pragma unroll
                                for (int nt = 0; nt < N_TILES; ++nt) {
                                    if (nt < nt_active) {
                                        const int m_row = (nt << 3) + g;
                                        const int sm_row = (m_row < mc) ? m_row : 0;
                                        const __nv_bfloat16* xp = &smem_x[buf][sm_row * SMEM_X_STRIDE + k_step];
                                        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(xp + (t << 1));
                                        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(xp + 8 + (t << 1));
                                        mma_bf16_m16n8k16(
                                            d[nt][0], d[nt][1], d[nt][2], d[nt][3],
                                            a0, a1, a2, a3, b0, b1,
                                            d[nt][0], d[nt][1], d[nt][2], d[nt][3]);
                                    }
                                }
                            }
                        }
                    }

                    if constexpr (STAGES == 1) {
                        __syncthreads();
                    }
                }

                if constexpr (STAGES == 2) {
                    if (m0 + M_CHUNK < m_live || row_base + 64 < rows) {
                        __syncthreads();
                    }
                }
            } else if (r_warp < N) {
                // Mixed-source boundary CTA (at most a few CTAs per by_source call):
                // Still uses hardware mma_bf16_m16n8k16, reading X directly from L2 per distinct source.
                for (int s = warp_min_src; s <= warp_max_src; ++s) {
                    const bool m0_s = valid0 && (src0 == s);
                    const bool m1_s = valid1 && (src1 == s);
                    if (__all_sync(0xFFFFFFFFu, !m0_s && !m1_s)) {
                        continue;
                    }
                    const __nv_bfloat16* x_s = x_bf16 + static_cast<int64_t>(s) * stride_xs;

                    for (int tile_k = 0; tile_k < num_tiles; ++tile_k) {
                        const int k_tile = tile_k << 8;

                        #pragma unroll 1
                        for (int s64 = 0; s64 < 128; s64 += 64) {
                            const uint4 ev0 = m0_s
                                ? __ldg(reinterpret_cast<const uint4*>(e_row0 + (tile_k << 7) + s64) + t)
                                : make_uint4(0u, 0u, 0u, 0u);
                            const uint4 ev1 = m1_s
                                ? __ldg(reinterpret_cast<const uint4*>(e_row1 + (tile_k << 7) + s64) + t)
                                : make_uint4(0u, 0u, 0u, 0u);

                            #pragma unroll 1
                            for (int h = 0; h < 2; ++h) {
                                const int h_off = h << 7;
                                const uint4 av0 = m0_s
                                    ? __ldg(reinterpret_cast<const uint4*>(a_row0 + k_tile + h_off + s64) + t)
                                    : make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
                                const uint4 av1 = m1_s
                                    ? __ldg(reinterpret_cast<const uint4*>(a_row1 + k_tile + h_off + s64) + t)
                                    : make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);

                                #pragma unroll 1
                                for (int ks = 0; ks < 4; ++ks) {
                                    uint32_t e0_lo, e0_hi, e1_lo, e1_hi;
                                    uint32_t a0_lo, a0_hi, a1_lo, a1_hi;
                                    quad_extract_16b_step(ev0, lane, ks, e0_lo, e0_hi);
                                    quad_extract_16b_step(ev1, lane, ks, e1_lo, e1_hi);
                                    quad_extract_16b_step(av0, lane, ks, a0_lo, a0_hi);
                                    quad_extract_16b_step(av1, lane, ks, a1_lo, a1_hi);

                                    const uint32_t a0 = m0_s ? ((h == 0)
                                        ? unpack_p12_bf16x2_hi(a0_lo, e0_lo, base_r0)
                                        : unpack_p12_bf16x2_lo(a0_lo, e0_lo, base_r0)) : 0u;
                                    const uint32_t a2 = m0_s ? ((h == 0)
                                        ? unpack_p12_bf16x2_hi(a0_hi, e0_hi, base_r0)
                                        : unpack_p12_bf16x2_lo(a0_hi, e0_hi, base_r0)) : 0u;
                                    const uint32_t a1 = m1_s ? ((h == 0)
                                        ? unpack_p12_bf16x2_hi(a1_lo, e1_lo, base_r1)
                                        : unpack_p12_bf16x2_lo(a1_lo, e1_lo, base_r1)) : 0u;
                                    const uint32_t a3 = m1_s ? ((h == 0)
                                        ? unpack_p12_bf16x2_hi(a1_hi, e1_hi, base_r1)
                                        : unpack_p12_bf16x2_lo(a1_hi, e1_hi, base_r1)) : 0u;

                                    const int k_abs = k_tile + h_off + s64 + (ks << 4);
                                    #pragma unroll
                                    for (int nt = 0; nt < N_TILES; ++nt) {
                                        if (nt < nt_active) {
                                            const int m_row = (nt << 3) + g;
                                            const int tok = smem_live_rows[m0 + ((m_row < mc) ? m_row : 0)];
                                            const __nv_bfloat16* xp =
                                                x_s + static_cast<int64_t>(tok) * stride_x + k_abs;
                                            const uint32_t b0 = load_bf16x2_gmem(xp + (t << 1), x_aligned4);
                                            const uint32_t b1 = load_bf16x2_gmem(xp + 8 + (t << 1), x_aligned4);
                                            mma_bf16_m16n8k16(
                                                d[nt][0], d[nt][1], d[nt][2], d[nt][3],
                                                a0, a1, a2, a3, b0, b1,
                                                d[nt][0], d[nt][1], d[nt][2], d[nt][3]);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // Early-exit exact exceptions (loop strictly 0..count[r]-1; loaded here to save hot-loop regs).
            if (max_slots > 0 && ecol != nullptr && eval != nullptr) {
                if (valid0) {
                    int count_r0 = (count != nullptr) ? __ldg(count + r0) : max_slots;
                    if (count_r0 > max_slots) count_r0 = max_slots;
                    if (count_r0 > 0) {
                        const int32_t* ecol_r0 = ecol + static_cast<int64_t>(r0) * max_slots;
                        const float*   eval_r0 = eval + static_cast<int64_t>(r0) * max_slots;
                        const __nv_bfloat16* x_r0 = x_bf16 + static_cast<int64_t>(src0) * stride_xs;
                        for (int s = 0; s < count_r0; ++s) {
                            const int col = __ldg(ecol_r0 + s);
                            const float ev = __ldg(eval_r0 + s);
                            #pragma unroll
                            for (int nt = 0; nt < N_TILES; ++nt) {
                                const int m_idx0 = (nt << 3) + (t << 1);
                                if (m_idx0 < mc) {
                                    const int tok0 = smem_live_rows[m0 + m_idx0];
                                    const float xv0 = __bfloat162float(
                                        __ldg(x_r0 + static_cast<int64_t>(tok0) * stride_x + col));
                                    d[nt][0] = __fmaf_rn(xv0, ev, d[nt][0]);
                                }
                                if (m_idx0 + 1 < mc) {
                                    const int tok1 = smem_live_rows[m0 + m_idx0 + 1];
                                    const float xv1 = __bfloat162float(
                                        __ldg(x_r0 + static_cast<int64_t>(tok1) * stride_x + col));
                                    d[nt][1] = __fmaf_rn(xv1, ev, d[nt][1]);
                                }
                            }
                        }
                    }
                }

                if (valid1) {
                    int count_r1 = (count != nullptr) ? __ldg(count + r1) : max_slots;
                    if (count_r1 > max_slots) count_r1 = max_slots;
                    if (count_r1 > 0) {
                        const int32_t* ecol_r1 = ecol + static_cast<int64_t>(r1) * max_slots;
                        const float*   eval_r1 = eval + static_cast<int64_t>(r1) * max_slots;
                        const __nv_bfloat16* x_r1 = x_bf16 + static_cast<int64_t>(src1) * stride_xs;
                        for (int s = 0; s < count_r1; ++s) {
                            const int col = __ldg(ecol_r1 + s);
                            const float ev = __ldg(eval_r1 + s);
                            #pragma unroll
                            for (int nt = 0; nt < N_TILES; ++nt) {
                                const int m_idx0 = (nt << 3) + (t << 1);
                                if (m_idx0 < mc) {
                                    const int tok0 = smem_live_rows[m0 + m_idx0];
                                    const float xv0 = __bfloat162float(
                                        __ldg(x_r1 + static_cast<int64_t>(tok0) * stride_x + col));
                                    d[nt][2] = __fmaf_rn(xv0, ev, d[nt][2]);
                                }
                                if (m_idx0 + 1 < mc) {
                                    const int tok1 = smem_live_rows[m0 + m_idx0 + 1];
                                    const float xv1 = __bfloat162float(
                                        __ldg(x_r1 + static_cast<int64_t>(tok1) * stride_x + col));
                                    d[nt][3] = __fmaf_rn(xv1, ev, d[nt][3]);
                                }
                            }
                        }
                    }
                }
            }

            // Epilogue: optional softcap + store BF16 or FP32.
            auto store_elem = [&](int tok, int col_r, float val) {
                if (softcap > 0.0f) {
                    val = softcap * ptx_tanh_approx(__fdiv_rn(val, softcap));
                }
                const int64_t out_idx = static_cast<int64_t>(tok) * N + col_r;
                if (out_fp32) {
                    reinterpret_cast<float*>(out)[out_idx] = val;
                } else {
                    reinterpret_cast<__nv_bfloat16*>(out)[out_idx] = __float2bfloat16_rn(val);
                }
            };

            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                const int m_idx0 = (nt << 3) + (t << 1);
                if (m_idx0 < mc) {
                    const int tok0 = smem_live_rows[m0 + m_idx0];
                    if (valid0) store_elem(tok0, r0, d[nt][0]);
                    if (valid1) store_elem(tok0, r1, d[nt][2]);
                }
                if (m_idx0 + 1 < mc) {
                    const int tok1 = smem_live_rows[m0 + m_idx0 + 1];
                    if (valid0) store_elem(tok1, r0, d[nt][1]);
                    if (valid1) store_elem(tok1, r1, d[nt][3]);
                }
            }
        }

        if (row_base + 64 < rows) {
            __syncthreads();
        }
    }
}

// ============================================================================
// 2. Cooperative Persistent Router GEMM V3 (96 CTAs = 2 CTAs/SM, 4-Way CTA
//    Split-K x 4 Warps = 16-Way Split-K via cp.async.cg 2-Stage 128-B/Row SMEM
//    + ldmatrix_x4_b16 + mma_bf16_m16n8k16 + Exact Top-8 LogSigmoid Renorm)
// ============================================================================

template <int N_TILES, int MIN_BLOCKS>
__global__ void __launch_bounds__(128, MIN_BLOCKS)
mega_router_topk_v3_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const __nv_bfloat16* __restrict__ w_bf16,
    const float* __restrict__ bias,
    const int32_t* __restrict__ live_table,
    const int32_t* __restrict__ anchor_src,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_weights,
    float* __restrict__ ws_partials,
    int32_t* __restrict__ ws_live_rows,
    int32_t* __restrict__ ws_live_count,
    int tokens, int num_experts, int hidden,
    float route_scale)
{
    namespace cg = cooperative_groups;
    cg::grid_group grid = cg::this_grid();

    constexpr int M_CHUNK = N_TILES * 8;
    // K_STAGE = 64 bf16 (128 contiguous bytes/row); padded to 72 bf16 (144 B = 36 banks, 36 % 32 == 4)
    // -> 16-byte aligned for cp.async.cg AND ZERO bank conflicts on ldmatrix_x4_b16 and b0/b1 loads!
    constexpr int SMEM_STRIDE = 72;

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;   // 0..3 (4 warps/CTA = 4 K=16 slices per 64-bf16 stage)
    const int lane = tid & 31;   // 0..31
    const int g    = lane >> 2;  // 0..7
    const int t    = lane & 3;   // 0..3

    // Union Stage-1 double-buffered W+X SMEM, Stage-1 4-warp reduction buffer, and Stage-2 top-8 SMEM.
    // Total SMEM: 7.0 KB (N=1), 9.3 KB (N=2), 13.8 KB (N=4), 22.8 KB (N=8) -> all <= 24 KB (2+ CTAs/SM!).
    union StageSmem {
        struct {
            alignas(16) __nv_bfloat16 w_buf[2][16 * SMEM_STRIDE];
            alignas(16) __nv_bfloat16 x_buf[2][M_CHUNK * SMEM_STRIDE];
        } s1;
        float red_buf[4][16 * M_CHUNK];
        struct {
            float    logits[512];
            uint64_t warp_max[4];
            uint64_t top_keys[8];
        } s2;
    };
    __shared__ StageSmem smem;
    __shared__ int32_t smem_live_rows[64];
    __shared__ int32_t smem_live_count;

    const bool x_aligned16 =
        ((reinterpret_cast<uintptr_t>(x_bf16) & 15u) == 0u) && ((hidden & 7) == 0);
    const bool w_aligned16 =
        ((reinterpret_cast<uintptr_t>(w_bf16) & 15u) == 0u) && ((hidden & 7) == 0);

    // 4 CTA K-splits per 16-expert tile -> for 384 experts, 24 * 4 = 96 CTAs (2 CTAs/SM on GB10)!
    const int num_e_tiles = (num_experts + 15) >> 4;
    const int total_tasks = num_e_tiles << 2;
    const int k_chunk     = (((hidden + 3) >> 2) + 63) & ~63;
    const int64_t split_stride = static_cast<int64_t>(tokens) * num_experts;

    // Precompute cp.async thread mapping: 128 threads = 16 rows x 8 16B chunks (128B/row).
    const int cp_row = tid >> 3;       // 0..15
    const int cp_col = (tid & 7) << 3; // 0, 8, 16, 24, 32, 40, 48, 56 bf16

    // Precompute ldmatrix_x4_b16 lane mapping for warp's 16x16 bf16 slice (k_sub = wid * 16).
    const int mat_row   = lane & 15;
    const int mat_col8  = (lane >> 4) << 3; // 0 or 8 bf16 (0 or 16 bytes)
    const int k_sub_off = wid << 4;         // 0, 16, 32, 48 bf16
    const int w_ld_off  = mat_row * SMEM_STRIDE + k_sub_off + mat_col8;

    // ------------------------------------------------------------------------
    // Stage 1: 96-CTA 16-Way Split-K cp.async.cg + ldmatrix_x4_b16 + MMA GEMM
    //          -> ws_partials[4, tokens, num_experts] (ZERO atomics!)
    // ------------------------------------------------------------------------
    int running_live = 0;

    for (int tok_base = 0; tok_base < tokens; tok_base += 64) {
        const int batch_toks = ((tokens - tok_base) < 64) ? (tokens - tok_base) : 64;

        if (wid == 0) {
            bool dummy_dead = false;
            const int n_live = compact_live_batch64_warp0(
                live_table, tok_base, batch_toks, lane, smem_live_rows, dummy_dead);
            if (lane == 0) {
                smem_live_count = n_live;
            }
        }
        __syncthreads();

        const int m_live = smem_live_count;

        if (blockIdx.x == 0 && tid < m_live) {
            ws_live_rows[running_live + tid] = smem_live_rows[tid];
        }
        running_live += m_live;

        for (int task = blockIdx.x; task < total_tasks; task += gridDim.x) {
            const int e_tile = task >> 2;
            const int ks     = task & 3;
            const int e_base = e_tile << 4;

            const int k_cta_start = (ks * k_chunk < hidden) ? (ks * k_chunk) : hidden;
            const int k_cta_end   = (k_cta_start + k_chunk < hidden) ? (k_cta_start + k_chunk) : hidden;
            const int num_stages  = (k_cta_end - k_cta_start + 63) >> 6;

            const int e_cp   = e_base + cp_row;
            const bool e_ok  = (e_cp < num_experts);
            const int e_safe = e_ok ? e_cp : 0;
            const __nv_bfloat16* w_cp_row = w_bf16 + static_cast<int64_t>(e_safe) * hidden;

            for (int m0 = 0; m0 < m_live; m0 += M_CHUNK) {
                const int mc = ((m_live - m0) < M_CHUNK) ? (m_live - m0) : M_CHUNK;
                const int nt_active = (mc + 7) >> 3;

                float d[N_TILES][4];
                #pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt) {
                    d[nt][0] = 0.0f;
                    d[nt][1] = 0.0f;
                    d[nt][2] = 0.0f;
                    d[nt][3] = 0.0f;
                }

                auto issue_stage = [&](int st, int buf) {
                    const int k0 = k_cta_start + (st << 6);
                    const int k_elem = k0 + cp_col;
                    const bool full_stage = (k0 + 64 <= k_cta_end);

                    // 1. Load 16 expert rows x 128 B into w_buf[buf]: 1 cp_async_cg_16 per thread!
                    __nv_bfloat16* w_dst = &smem.s1.w_buf[buf][cp_row * SMEM_STRIDE + cp_col];
                    if (w_aligned16 && full_stage) {
                        cp_async_cg_16_pred(w_dst, w_cp_row + k_elem, e_ok);
                    } else {
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            w_dst[i] = (e_ok && (k_elem + i < k_cta_end))
                                     ? __ldg(w_cp_row + k_elem + i)
                                     : __ushort_as_bfloat16(0u);
                        }
                    }

                    // 2. Load mc live activation rows x 128 B into x_buf[buf].
                    for (int r_off = cp_row; r_off < mc; r_off += 16) {
                        const int tok = smem_live_rows[m0 + r_off];
                        const __nv_bfloat16* x_src =
                            x_bf16 + static_cast<int64_t>(tok) * hidden + k_elem;
                        __nv_bfloat16* x_dst = &smem.s1.x_buf[buf][r_off * SMEM_STRIDE + cp_col];
                        if (x_aligned16 && full_stage) {
                            cp_async_cg_16(x_dst, x_src);
                        } else {
                            #pragma unroll
                            for (int i = 0; i < 8; ++i) {
                                x_dst[i] = (k_elem + i < k_cta_end)
                                         ? __ldg(x_src + i)
                                         : __ushort_as_bfloat16(0u);
                            }
                        }
                    }
                };

                if (num_stages > 0) {
                    // Prologue: kick off stage 0 async DMA into buf 0.
                    issue_stage(0, 0);
                    cp_async_commit();

                    #pragma unroll 1
                    for (int st = 0; st < num_stages; ++st) {
                        const int cur_buf  = st & 1;
                        const int next_buf = cur_buf ^ 1;

                        if (st + 1 < num_stages) {
                            issue_stage(st + 1, next_buf);
                            cp_async_commit();
                            cp_async_wait<1>();
                        } else {
                            cp_async_wait<0>();
                        }
                        __syncthreads();

                        // Load A[16, 16] directly from bank-conflict-free SMEM via ldmatrix_x4_b16 (0 shuffles!).
                        uint32_t a0, a1, a2, a3;
                        ldmatrix_x4_b16(a0, a1, a2, a3, &smem.s1.w_buf[cur_buf][w_ld_off]);

                        #pragma unroll
                        for (int nt = 0; nt < N_TILES; ++nt) {
                            if (nt < nt_active) {
                                const int m_row = (nt << 3) + g;
                                const int sm_row = (m_row < mc) ? m_row : 0;
                                const __nv_bfloat16* xp =
                                    &smem.s1.x_buf[cur_buf][sm_row * SMEM_STRIDE + k_sub_off];
                                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(xp + (t << 1));
                                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(xp + 8 + (t << 1));
                                mma_bf16_m16n8k16(
                                    d[nt][0], d[nt][1], d[nt][2], d[nt][3],
                                    a0, a1, a2, a3, b0, b1,
                                    d[nt][0], d[nt][1], d[nt][2], d[nt][3]);
                            }
                        }
                        __syncthreads();
                    }
                }

                // Store each warp's partial D[16, mc] into unioned smem.red_buf[wid].
                #pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt) {
                    const int m_idx0 = (nt << 3) + (t << 1);
                    if (m_idx0 < mc) {
                        smem.red_buf[wid][g * M_CHUNK + m_idx0]       = d[nt][0];
                        smem.red_buf[wid][(g + 8) * M_CHUNK + m_idx0] = d[nt][2];
                    }
                    if (m_idx0 + 1 < mc) {
                        smem.red_buf[wid][g * M_CHUNK + m_idx0 + 1]       = d[nt][1];
                        smem.red_buf[wid][(g + 8) * M_CHUNK + m_idx0 + 1] = d[nt][3];
                    }
                }
                __syncthreads();

                // Coalesced 4-warp reduction + store to ws_partials[ks, tok, e] (ZERO atomics!).
                const int total_out = mc << 4; // mc * 16
                float* ws_split = ws_partials + static_cast<int64_t>(ks) * split_stride;
                for (int elem = tid; elem < total_out; elem += 128) {
                    const int e_off = elem & 15;
                    const int m_idx = elem >> 4;
                    const int e = e_base + e_off;
                    if (e < num_experts) {
                        const int off = e_off * M_CHUNK + m_idx;
                        const float s01 = __fadd_rn(smem.red_buf[0][off], smem.red_buf[1][off]);
                        const float s23 = __fadd_rn(smem.red_buf[2][off], smem.red_buf[3][off]);
                        const int tok = smem_live_rows[m0 + m_idx];
                        ws_split[static_cast<int64_t>(tok) * num_experts + e] = __fadd_rn(s01, s23);
                    }
                }
                __syncthreads();
            }
        }

        if (tok_base + 64 < tokens) {
            __syncthreads();
        }
    }

    if (blockIdx.x == 0 && tid == 0) {
        ws_live_count[0] = running_live;
    }

    // Grid-wide barrier: all ws_partials[0..3] and ws_live_rows are now globally visible.
    grid.sync();

    // ------------------------------------------------------------------------
    // Stage 2: Sum 4 K-Splits + Exact Top-8 Selection (Sigmoid + Bias + Tie-Break)
    //          + Exact _logsigmoid_renorm8 (matching route.py bit-for-bit)
    // ------------------------------------------------------------------------
    const int total_live = ws_live_count[0];

    for (int idx = blockIdx.x; idx < total_live; idx += gridDim.x) {
        const int tok = ws_live_rows[idx];
        const int64_t tok_off = static_cast<int64_t>(tok) * num_experts;
        const float* p0 = ws_partials + 0 * split_stride + tok_off;
        const float* p1 = ws_partials + 1 * split_stride + tok_off;
        const float* p2 = ws_partials + 2 * split_stride + tok_off;
        const float* p3 = ws_partials + 3 * split_stride + tok_off;

        if (num_experts <= 512) {
            // Fast 4-register path for num_experts <= 512 (covers Inkling-2 num_experts = 384).
            uint64_t k0 = 0ULL, k1 = 0ULL, k2 = 0ULL, k3 = 0ULL;

            auto load_and_key = [&](int e_idx) -> uint64_t {
                if (e_idx >= num_experts) return 0ULL;
                const float lg = __fadd_rn(__fadd_rn(p0[e_idx], p1[e_idx]),
                                           __fadd_rn(p2[e_idx], p3[e_idx]));
                smem.s2.logits[e_idx] = lg;
                float sel = __fdiv_rn(1.0f, 1.0f + expf(-lg));
                if (bias != nullptr) sel += __ldg(bias + e_idx);
                return (static_cast<uint64_t>(fpval_to_key(sel)) << 16)
                     | static_cast<uint64_t>(0xFFFFu - static_cast<uint32_t>(e_idx));
            };

            k0 = load_and_key(tid);
            k1 = load_and_key(tid + 128);
            k2 = load_and_key(tid + 256);
            k3 = load_and_key(tid + 384);

            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                uint64_t best01 = (k0 >= k1) ? k0 : k1;
                uint64_t best23 = (k2 >= k3) ? k2 : k3;
                uint64_t best = (best01 >= best23) ? best01 : best23;
                best = warp_reduce_max_u64(best);
                if (lane == 0) {
                    smem.s2.warp_max[wid] = best;
                }
                __syncthreads();

                if (wid == 0) {
                    unsigned long long wv = (lane < 4)
                        ? static_cast<unsigned long long>(smem.s2.warp_max[lane])
                        : 0ULL;
                    #pragma unroll
                    for (int off = 2; off > 0; off >>= 1) {
                        const unsigned long long o = __shfl_xor_sync(0xFFFFFFFFu, wv, off);
                        if (o > wv) wv = o;
                    }
                    if (lane == 0) {
                        smem.s2.top_keys[r] = static_cast<uint64_t>(wv);
                    }
                }
                __syncthreads();

                const uint64_t winner = smem.s2.top_keys[r];
                if (k0 == winner) k0 = 0ULL;
                if (k1 == winner) k1 = 0ULL;
                if (k2 == winner) k2 = 0ULL;
                if (k3 == winner) k3 = 0ULL;
            }
        } else {
            // General fallback for num_experts > 512 (up to 65535), O(1) SMEM.
            uint64_t upper_bound = ~0ULL;
            for (int r = 0; r < 8; ++r) {
                uint64_t best = 0ULL;
                for (int e = tid; e < num_experts; e += 128) {
                    const float lg = __fadd_rn(__fadd_rn(p0[e], p1[e]),
                                               __fadd_rn(p2[e], p3[e]));
                    float sel = __fdiv_rn(1.0f, 1.0f + expf(-lg));
                    if (bias != nullptr) sel += __ldg(bias + e);
                    const uint64_t key = (static_cast<uint64_t>(fpval_to_key(sel)) << 16)
                                       | static_cast<uint64_t>(0xFFFFu - static_cast<uint32_t>(e));
                    if ((r == 0 || key < upper_bound) && key > best) {
                        best = key;
                    }
                }
                best = warp_reduce_max_u64(best);
                if (lane == 0) {
                    smem.s2.warp_max[wid] = best;
                }
                __syncthreads();

                if (wid == 0) {
                    unsigned long long wv = (lane < 4)
                        ? static_cast<unsigned long long>(smem.s2.warp_max[lane])
                        : 0ULL;
                    #pragma unroll
                    for (int off = 2; off > 0; off >>= 1) {
                        const unsigned long long o = __shfl_xor_sync(0xFFFFFFFFu, wv, off);
                        if (o > wv) wv = o;
                    }
                    if (lane == 0) {
                        smem.s2.top_keys[r] = static_cast<uint64_t>(wv);
                    }
                }
                __syncthreads();
                upper_bound = smem.s2.top_keys[r];
            }
        }

        // Exact _logsigmoid_renorm8 in parallel across lanes 0..7 of warp 0!
        // Exact sum order: ((0+2)+(1+3))+((4+6)+(5+7)), matching route.py bit-for-bit.
        if (wid == 0 && lane < 8) {
            const uint64_t k = smem.s2.top_keys[lane];
            const int id = static_cast<int>(0xFFFFu - static_cast<uint32_t>(k & 0xFFFFu));
            out_ids[static_cast<int64_t>(tok) * 8 + lane] = id;

            const float lg = (num_experts <= 512)
                           ? smem.s2.logits[id]
                           : __fadd_rn(__fadd_rn(p0[id], p1[id]), __fadd_rn(p2[id], p3[id]));
            const float lp = __fsub_rn(fminf(lg, 0.0f), log1pf(expf(-fabsf(lg))));

            float max_lp = lp;
            max_lp = fmaxf(max_lp, __shfl_xor_sync(0xFFu, max_lp, 4));
            max_lp = fmaxf(max_lp, __shfl_xor_sync(0xFFu, max_lp, 2));
            max_lp = fmaxf(max_lp, __shfl_xor_sync(0xFFu, max_lp, 1));

            const float sh = expf(__fsub_rn(lp, max_lp));
            // Butterfly order: xor 2 -> (0+2), (1+3), (4+6), (5+7)
            //                  xor 1 -> ((0+2)+(1+3)), ((4+6)+(5+7))
            //                  xor 4 -> ((0+2)+(1+3))+((4+6)+(5+7))
            const float s2 = __fadd_rn(sh, __shfl_xor_sync(0xFFu, sh, 2));
            const float s4 = __fadd_rn(s2, __shfl_xor_sync(0xFFu, s2, 1));
            float total = __fadd_rn(s4, __shfl_xor_sync(0xFFu, s4, 4));
            total = __shfl_sync(0xFFu, total, 0);

            const float denom = __fadd_rn(max_lp, logf(total));
            const float w = __fmul_rn(expf(__fsub_rn(lp, denom)), route_scale);
            out_weights[static_cast<int64_t>(tok) * 8 + lane] = w;
        }
        __syncthreads();
    }

    // ------------------------------------------------------------------------
    // Stage 3: Dead-Row Anchor Copying / Zeroing (only if live/anchor active)
    // ------------------------------------------------------------------------
    if (live_table != nullptr || anchor_src != nullptr) {
        grid.sync();

        const int gtid    = blockIdx.x * blockDim.x + tid;
        const int gstride = gridDim.x * blockDim.x;
        const int total_slots = tokens * 8;

        for (int slot = gtid; slot < total_slots; slot += gstride) {
            const int tok = slot >> 3;
            const int j   = slot & 7;
            const bool dead = (live_table != nullptr)
                            ? !row_is_live(live_table, tok)
                            : (__ldg(anchor_src + tok) != tok);
            if (dead) {
                if (anchor_src != nullptr) {
                    const int src = __ldg(anchor_src + tok);
                    out_ids[slot] = out_ids[static_cast<int64_t>(src) * 8 + j];
                } else {
                    out_ids[slot] = 0;
                }
                out_weights[slot] = 0.0f;
            }
        }
    }
}

} // namespace mega

// ============================================================================
// Extern "C" ABI Entry Points
// ============================================================================

extern "C" {

size_t mega_router_workspace_bytes(int max_tokens, int num_experts) {
    if (max_tokens <= 0 || num_experts <= 0) {
        return 256;
    }
    const size_t partials_bytes = mega::align_up_256(
        static_cast<size_t>(4) * static_cast<size_t>(max_tokens) * static_cast<size_t>(num_experts) * sizeof(float));
    const size_t live_rows_bytes = mega::align_up_256(
        static_cast<size_t>(max_tokens) * sizeof(int32_t));
    const size_t live_count_bytes = 256;
    return partials_bytes + live_rows_bytes + live_count_bytes;
}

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
    cudaStream_t stream)
{
    if (rows <= 0 || N <= 0 || K <= 0) {
        return 0;
    }
    if ((K & 255) != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }

    const dim3 grid((N + 63) / 64, 1, 1);
    const dim3 block(128, 1, 1);
    const auto* x_ptr = reinterpret_cast<const __nv_bfloat16*>(x_bf16);

    if (rows <= 8) {
        mega::mega_p12_linear_v2_kernel<1, 6><<<grid, block, 0, stream>>>(
            x_ptr, a, e, base, ecol, eval, count, live_table,
            row_src_map, source_ranges, num_ranges, out,
            rows, N, K, stride_x, stride_xs, max_slots, out_fp32, softcap);
    } else if (rows <= 16) {
        mega::mega_p12_linear_v2_kernel<2, 4><<<grid, block, 0, stream>>>(
            x_ptr, a, e, base, ecol, eval, count, live_table,
            row_src_map, source_ranges, num_ranges, out,
            rows, N, K, stride_x, stride_xs, max_slots, out_fp32, softcap);
    } else if (rows <= 32) {
        mega::mega_p12_linear_v2_kernel<4, 2><<<grid, block, 0, stream>>>(
            x_ptr, a, e, base, ecol, eval, count, live_table,
            row_src_map, source_ranges, num_ranges, out,
            rows, N, K, stride_x, stride_xs, max_slots, out_fp32, softcap);
    } else {
        mega::mega_p12_linear_v2_kernel<8, 2><<<grid, block, 0, stream>>>(
            x_ptr, a, e, base, ecol, eval, count, live_table,
            row_src_map, source_ranges, num_ranges, out,
            rows, N, K, stride_x, stride_xs, max_slots, out_fp32, softcap);
    }

    return static_cast<int>(cudaGetLastError());
}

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
    cudaStream_t stream)
{
    if (tokens <= 0 || num_experts <= 0 || hidden <= 0) {
        return 0;
    }
    if (num_experts < 8 || num_experts > 65535 || workspace == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }

    auto* ws_bytes = reinterpret_cast<uint8_t*>(workspace);
    const size_t partials_bytes = mega::align_up_256(
        static_cast<size_t>(4) * static_cast<size_t>(tokens) * static_cast<size_t>(num_experts) * sizeof(float));
    const size_t live_rows_bytes = mega::align_up_256(
        static_cast<size_t>(tokens) * sizeof(int32_t));

    float*   ws_partials   = reinterpret_cast<float*>(ws_bytes);
    int32_t* ws_live_rows  = reinterpret_cast<int32_t*>(ws_bytes + partials_bytes);
    int32_t* ws_live_count = reinterpret_cast<int32_t*>(ws_bytes + partials_bytes + live_rows_bytes);

    const auto* x_ptr = reinterpret_cast<const __nv_bfloat16*>(x_bf16);
    const auto* w_ptr = reinterpret_cast<const __nv_bfloat16*>(w_bf16);

    // 96 persistent cooperative CTAs = 2 CTAs/SM on GB10 (48 SMs)!
    const dim3 grid(mega::GB10_NUM_SMS * 2, 1, 1);
    const dim3 block(128, 1, 1);

    void* args[] = {
        const_cast<void*>(reinterpret_cast<const void*>(&x_ptr)),
        const_cast<void*>(reinterpret_cast<const void*>(&w_ptr)),
        const_cast<void*>(reinterpret_cast<const void*>(&bias)),
        const_cast<void*>(reinterpret_cast<const void*>(&live_table)),
        const_cast<void*>(reinterpret_cast<const void*>(&anchor_src)),
        reinterpret_cast<void*>(&out_ids),
        reinterpret_cast<void*>(&out_weights),
        reinterpret_cast<void*>(&ws_partials),
        reinterpret_cast<void*>(&ws_live_rows),
        reinterpret_cast<void*>(&ws_live_count),
        reinterpret_cast<void*>(&tokens),
        reinterpret_cast<void*>(&num_experts),
        reinterpret_cast<void*>(&hidden),
        reinterpret_cast<void*>(&route_scale)
    };

    cudaError_t err;
    if (tokens <= 8) {
        err = cudaLaunchCooperativeKernel(
            reinterpret_cast<const void*>(mega::mega_router_topk_v3_kernel<1, 6>),
            grid, block, args, 0, stream);
    } else if (tokens <= 16) {
        err = cudaLaunchCooperativeKernel(
            reinterpret_cast<const void*>(mega::mega_router_topk_v3_kernel<2, 6>),
            grid, block, args, 0, stream);
    } else if (tokens <= 32) {
        err = cudaLaunchCooperativeKernel(
            reinterpret_cast<const void*>(mega::mega_router_topk_v3_kernel<4, 5>),
            grid, block, args, 0, stream);
    } else {
        err = cudaLaunchCooperativeKernel(
            reinterpret_cast<const void*>(mega::mega_router_topk_v3_kernel<8, 3>),
            grid, block, args, 0, stream);
    }

    return static_cast<int>(err);
}

} // extern "C"
