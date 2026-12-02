// Inkling-2-Small SM121 (GB10) Persistent Cooperative NVFP4 MoE Megakernel (V3.3 - Bit-Deterministic)
// Implements:
//   - mega_nvfp4_moe_workspace_bytes
//   - mega_nvfp4_moe_phase1
//   - mega_nvfp4_moe_phase2
// Uses:
//   - 64 rows/CTA (4 warps x 16 rows) for BOTH Phase 1 (w13) and Phase 2 (w2)
//   - 2-stage double-buffered 128-B/row cp.async.cg.shared.global DMA into XOR-swizzled SMEM
//   - Overlapped 64-thread CSF/plain scale prefetch into bank-conflict-free sf_smem[2][4][64]
//     (1 decode/CSF-group committed while weight DMA is in flight; 0 global loads in MMA loop!)
//   - ldmatrix.sync.aligned.x4.m8n8.shared.b16 + Blackwell NVFP4 Tensor Cores (mma_nvfp4_m16n8k64)
//   - Zero-SMEM register-shuffle SwiGLU epilogue (Phase 1)
//   - Zero-atomic deterministic Stage 2c top-k combine (exact k=0..top_k-1 FP32 sum via L2 slot_out)
//   - 128 threads/CTA, 64 regs, 0 spills, ~20.6 KB SMEM -> 4 CTAs/SM = 192 cooperative CTAs
// 100% CUDA-graph capturable (zero host syncs, zero dynamic allocations, cached fixed grid).

#include "megakernel_api.h"
#include "common_sm121.cuh"

namespace mega {
namespace {

constexpr int MOE_THREADS       = 128;              // 4 warps/CTA
constexpr int MOE_WARPS         = MOE_THREADS / 32; // 4
constexpr int MOE_M_CHUNK       = 8;                // N=8 in m16n8k64
constexpr int MOE_LAUNCH_BPSM   = 8;                // Bounds regs <= 64 (0 spills)
constexpr int MOE_COOP_BPSM     = 4;                // 4 CTAs/SM -> 192 persistent CTAs on GB10 (82.6 KB <= 100 KB)

// 2-stage double-buffered 128-B/row SMEM geometry (4 k4 chunks = 256 FP4 elements per stage).
constexpr int W_ROWS_PER_CTA     = 64;                      // 4 warps x 16 rows
constexpr int W_STAGE_BYTES      = 128;                     // 4 k4 chunks = 8 x 16B
constexpr int W_STAGE_SIZE       = W_ROWS_PER_CTA * W_STAGE_BYTES; // 8,192 B per stage (16,384 B total)

// Bank-conflict-free activation SMEM per stage (128B values + 16B scales per token):
// 144 B = 36 u32s (4 mod 32 banks) -> 32 warp lanes hit 32 distinct SMEM banks (0 conflicts) & 16B aligned.
// 16 B  = 4 u32s -> g=0..7 hit banks 0,4,8,12,16,20,24,28 (0 conflicts) & 16B aligned for cp.async.cg.
constexpr int A_STAGE_VAL_STRIDE = 144;
constexpr int A_STAGE_SF_STRIDE  = 16;

struct Nvfp4MoeWorkspace {
    int32_t* active_exp;
    int32_t* exp_offset;
    int32_t* active_count;
    int32_t* live_pair_count;
    int32_t* work_tile;
    int32_t* pair_src;
    int32_t* pair_tok;
    float*   pair_gamma;
    int32_t* exp_counts;
    uint8_t* a1_val;
    uint8_t* a1_sf;
    float*   x_amax;
    __nv_bfloat16* h_bf16;
    uint8_t* a2_val;
    uint8_t* a2_sf;
    float*   h_amax;
    uint8_t* pair_valid;
    float*   slot_out;
};

__host__ inline size_t align_up_256(size_t n) {
    return (n + 255ull) & ~255ull;
}

__host__ inline size_t build_nvfp4_moe_workspace(
    void* base,
    int max_tokens,
    int top_k,
    int num_local,
    int hidden,
    int inter,
    Nvfp4MoeWorkspace& ws)
{
    size_t tok = (max_tokens > 0) ? static_cast<size_t>(max_tokens) : 0ull;
    size_t k   = (top_k > 0)      ? static_cast<size_t>(top_k)      : 0ull;
    size_t nl  = (num_local > 0)  ? static_cast<size_t>(num_local)  : 0ull;
    size_t h   = (hidden > 0)     ? static_cast<size_t>(hidden)     : 0ull;
    size_t in  = (inter > 0)      ? static_cast<size_t>(inter)      : 0ull;
    size_t max_pairs = tok * k;

    uint8_t* ptr = static_cast<uint8_t*>(base);
    size_t off = 0ull;

    auto carve = [&](size_t bytes) -> uint8_t* {
        off = align_up_256(off);
        uint8_t* out = ptr + off;
        off += bytes;
        return out;
    };

    ws.active_exp      = reinterpret_cast<int32_t*>(carve(nl * sizeof(int32_t)));
    ws.exp_offset      = reinterpret_cast<int32_t*>(carve((nl + 1ull) * sizeof(int32_t)));
    ws.active_count    = reinterpret_cast<int32_t*>(carve(sizeof(int32_t)));
    ws.live_pair_count = reinterpret_cast<int32_t*>(carve(sizeof(int32_t)));
    ws.work_tile       = reinterpret_cast<int32_t*>(carve(sizeof(int32_t)));
    ws.pair_src        = reinterpret_cast<int32_t*>(carve(max_pairs * sizeof(int32_t)));
    ws.pair_tok        = reinterpret_cast<int32_t*>(carve(max_pairs * sizeof(int32_t)));
    ws.pair_gamma      = reinterpret_cast<float*>(carve(max_pairs * sizeof(float)));
    ws.exp_counts      = reinterpret_cast<int32_t*>(carve(nl * sizeof(int32_t)));
    ws.a1_val          = carve(tok * (h >> 1));
    ws.a1_sf           = carve(tok * (h >> 4));
    ws.x_amax          = reinterpret_cast<float*>(carve(tok * sizeof(float)));
    ws.h_bf16          = reinterpret_cast<__nv_bfloat16*>(carve(max_pairs * in * sizeof(__nv_bfloat16)));
    ws.a2_val          = carve(max_pairs * (in >> 1));
    ws.a2_sf           = carve(max_pairs * (in >> 4));
    ws.h_amax          = reinterpret_cast<float*>(carve(max_pairs * sizeof(float)));
    ws.pair_valid      = carve(max_pairs * sizeof(uint8_t));
    ws.slot_out        = reinterpret_cast<float*>(carve(max_pairs * h * sizeof(float)));

    return align_up_256(off);
}

// Configure 100 KB SMEM carveout and query/cap cooperative grid size once (cached by caller).
__host__ inline int query_coop_grid_size(const void* kernel_fn, int target_bpsm) {
    (void)cudaFuncSetAttribute(
        kernel_fn,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        cudaSharedmemCarveoutMaxShared);

    int max_bpsm = 0;
    cudaError_t err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &max_bpsm, kernel_fn, MOE_THREADS, 0);
    if (err != cudaSuccess || max_bpsm <= 0) {
        max_bpsm = 1;
    }
    int bpsm = (max_bpsm < target_bpsm) ? max_bpsm : target_bpsm;
    int num_sms = GB10_NUM_SMS;
    int dev = 0;
    if (cudaGetDevice(&dev) == cudaSuccess) {
        int sm_count = 0;
        if (cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess &&
            sm_count > 0) {
            num_sms = sm_count;
        }
    }
    return num_sms * bpsm;
}

// Pack 8 uint8 bytes into uint2 (little-endian) without local memory traffic.
__device__ __forceinline__ uint2 pack_u8x8_to_u2(const uint8_t b[8]) {
    uint32_t lo = static_cast<uint32_t>(b[0])
                | (static_cast<uint32_t>(b[1]) << 8)
                | (static_cast<uint32_t>(b[2]) << 16)
                | (static_cast<uint32_t>(b[3]) << 24);
    uint32_t hi = static_cast<uint32_t>(b[4])
                | (static_cast<uint32_t>(b[5]) << 8)
                | (static_cast<uint32_t>(b[6]) << 16)
                | (static_cast<uint32_t>(b[7]) << 24);
    return make_uint2(lo, hi);
}

// Quantize a single 16-element BF16 block and write packed 8 bytes + 1 scale byte.
__device__ __forceinline__ void quantize_bf16_block16(
    const __nv_bfloat16* __restrict__ src_bf16,
    float row_amax,
    uint8_t* __restrict__ dst_val8,
    uint8_t* __restrict__ dst_sf1)
{
    float vals[16];
    const __nv_bfloat162* src2 = reinterpret_cast<const __nv_bfloat162*>(src_bf16);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float2 fv = __bfloat1622float2(__ldg(src2 + i));
        vals[2 * i]     = fv.x;
        vals[2 * i + 1] = fv.y;
    }
    uint8_t out_bytes[8];
    uint8_t out_sf;
    nvfp4_quantize_block16(vals, row_amax, out_bytes, out_sf);
    *reinterpret_cast<uint2*>(dst_val8) = pack_u8x8_to_u2(out_bytes);
    *dst_sf1 = out_sf;
}

// Decode 4 packed 4-bit offsets from a uint16_t against an 8-bit CSF base into 4 e4m3 bytes (uint32_t).
__device__ __forceinline__ uint32_t decode_csf_4(uint32_t base, uint32_t c16) {
    return (base + (c16 & 0xFu))
         | ((base + ((c16 >> 4) & 0xFu)) << 8)
         | ((base + ((c16 >> 8) & 0xFu)) << 16)
         | ((base + ((c16 >> 12) & 0xFu)) << 24);
}

// Overlapped 64-thread CSF / 128-thread plain 128x4 scale prefetch into sf_smem[4][64] (0 bank conflicts).
// Executed AFTER cp_async_commit() while the 8 KB weight DMA is already in flight!
// For a 64-row tile (tile_row_base multiple of 64): tile = tile_row_base >> 7, m4_base = 0 or 2.
// 64 CSF groups (sub=0..3 x p=0..15) cover all 64 rows x 4 k4 chunks with ZERO redundant decodes!
__device__ __forceinline__ void prefetch_sf_stage_64(
    uint32_t dst_sf[4][W_ROWS_PER_CTA],
    int expert,
    int tile_row_base,
    int n_rows,
    int s,
    int k4_total,
    int groups,
    int n_pad,
    const uint8_t* __restrict__ plain_sf,
    const uint8_t* __restrict__ bases,
    const uint8_t* __restrict__ codes,
    const uint8_t* __restrict__ raw,
    int tid)
{
    const int tile    = tile_row_base >> 7;
    const int m4_base = (tile_row_base & 127) >> 5; // 0 or 2

    if (bases != nullptr) {
        if (tid < 64) {
            const int sub = tid >> 4; // 0..3
            const int p   = tid & 15; // 0..15 (m32_pair)
            const int k4  = (s << 2) + sub;
            const int r00 = (p << 1);       // local row 0..30 (even)
            const int r01 = r00 | 1;        // local row 1..31 (odd)
            const int r10 = 32 + r00;       // local row 32..62 (even)
            const int r11 = 32 + r01;       // local row 33..63 (odd)

            uint32_t v00 = 0u, v01 = 0u, v10 = 0u, v11 = 0u;
            if (k4 < k4_total) {
                const int64_t g = static_cast<int64_t>(expert) * groups
                                + static_cast<int64_t>(tile * k4_total + k4) * 16
                                + p;
                const uint8_t base_b = __ldg(bases + g);
                const uint8_t* code_ptr = codes + (g << 4);
                const int pos_even = m4_base << 2; // 0 (m4=0,1) or 8 (m4=2,3)

                if (base_b == 0xFFu) {
                    const uint32_t raw_idx = __ldg(reinterpret_cast<const uint32_t*>(code_ptr));
                    const uint8_t* rp = raw + static_cast<int64_t>(raw_idx) * 32;
                    const uint2 re = __ldg(reinterpret_cast<const uint2*>(rp + pos_even));
                    const uint2 ro = __ldg(reinterpret_cast<const uint2*>(rp + 16 + pos_even));
                    v00 = re.x;
                    v10 = re.y;
                    v01 = ro.x;
                    v11 = ro.y;
                } else {
                    const uint32_t base = static_cast<uint32_t>(base_b);
                    const uint32_t ce = __ldg(reinterpret_cast<const uint32_t*>(code_ptr + (pos_even >> 1)));
                    const uint32_t co = __ldg(reinterpret_cast<const uint32_t*>(code_ptr + 8 + (pos_even >> 1)));
                    v00 = decode_csf_4(base, ce & 0xFFFFu);
                    v10 = decode_csf_4(base, ce >> 16);
                    v01 = decode_csf_4(base, co & 0xFFFFu);
                    v11 = decode_csf_4(base, co >> 16);
                }
            }

            if (tile_row_base + W_ROWS_PER_CTA <= n_rows) {
                dst_sf[sub][r00] = v00;
                dst_sf[sub][r01] = v01;
                dst_sf[sub][r10] = v10;
                dst_sf[sub][r11] = v11;
            } else {
                dst_sf[sub][r00] = (tile_row_base + r00 < n_rows) ? v00 : 0u;
                dst_sf[sub][r01] = (tile_row_base + r01 < n_rows) ? v01 : 0u;
                dst_sf[sub][r10] = (tile_row_base + r10 < n_rows) ? v10 : 0u;
                dst_sf[sub][r11] = (tile_row_base + r11 < n_rows) ? v11 : 0u;
            }
        }
    } else {
        const int64_t expert_stride = static_cast<int64_t>(n_pad) * (k4_total * 4);
        const int64_t exp_base = static_cast<int64_t>(expert) * expert_stride;
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int idx       = (it << 7) + tid; // 0..255
            const int sub       = idx >> 6;        // 0..3
            const int local_row = idx & 63;        // 0..63
            const int k4        = (s << 2) + sub;
            uint32_t v = 0u;
            if ((k4 < k4_total) && (tile_row_base + local_row < n_rows)) {
                const int m4  = m4_base + (local_row >> 5);
                const int m32 = local_row & 31;
                const int64_t off = exp_base
                                  + static_cast<int64_t>(tile * k4_total + k4) * 512
                                  + (m32 << 4) + (m4 << 2);
                v = __ldg(reinterpret_cast<const uint32_t*>(plain_sf + off));
            }
            dst_sf[sub][local_row] = v;
        }
    }
}

// Issue 64-row x 128-byte weight DMA for stage `s` into XOR-swizzled SMEM buffer `dst_w`.
// Fast zero-predicate path used for 100% of w13 stages and 89% of w2 bytes on Inkling-2-Small.
__device__ __forceinline__ void issue_weight_stage_128b(
    uint8_t* dst_w,
    const uint8_t* __restrict__ w_tile_base,
    int tile_row_base,
    int n_rows,
    int row_bytes,
    int s,
    bool cp16_ok,
    int tid)
{
    const int k_byte_base = s << 7; // s * 128
    if (cp16_ok && (tile_row_base + W_ROWS_PER_CTA <= n_rows) && (k_byte_base + W_STAGE_BYTES <= row_bytes)) {
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int idx    = (it << 7) + tid;
            const int r      = idx >> 3;
            const int col16  = idx & 7;
            const int swiz_c = col16 ^ (r & 7);
            const uint8_t* g = w_tile_base + static_cast<int64_t>(r) * row_bytes + k_byte_base + (col16 << 4);
            cp_async_cg_16(dst_w + ((r << 7) | (swiz_c << 4)), g);
        }
    } else if (cp16_ok) {
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int idx    = (it << 7) + tid;
            const int r      = idx >> 3;
            const int col16  = idx & 7;
            const int swiz_c = col16 ^ (r & 7);
            const int col_b  = k_byte_base + (col16 << 4);
            const bool pred  = (tile_row_base + r < n_rows) && (col_b < row_bytes);
            const uint8_t* g = pred
                ? (w_tile_base + static_cast<int64_t>(r) * row_bytes + col_b)
                : w_tile_base;
            cp_async_cg_16_pred(dst_w + ((r << 7) | (swiz_c << 4)), g, pred);
        }
    } else {
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int idx    = (it << 7) + tid;
            const int r      = idx >> 3;
            const int col16  = idx & 7;
            const int swiz_c = col16 ^ (r & 7);
            const int col_b  = k_byte_base + (col16 << 4);
            const bool r_ok  = (tile_row_base + r < n_rows);
            const uint8_t* row_p = w_tile_base + static_cast<int64_t>(r) * row_bytes;
            uint2 lo = (r_ok && (col_b < row_bytes))
                ? __ldg(reinterpret_cast<const uint2*>(row_p + col_b)) : make_uint2(0u, 0u);
            uint2 hi = (r_ok && (col_b + 8 < row_bytes))
                ? __ldg(reinterpret_cast<const uint2*>(row_p + col_b + 8)) : make_uint2(0u, 0u);
            *reinterpret_cast<uint4*>(dst_w + ((r << 7) | (swiz_c << 4))) =
                make_uint4(lo.x, lo.y, hi.x, hi.y);
        }
    }
}

// Exact Phase 1 SwiGLU epilogue matching fi_moe.py _scaled_swiglu_slot bit-for-bit.
__device__ __forceinline__ float eval_phase1_epilogue(
    float gate_raw,
    float up_raw,
    float scale,
    float gamma,
    float gate_cap,
    float up_cap)
{
    float g = __bfloat162float(__float2bfloat16(gate_raw * scale));
    float u = __bfloat162float(__float2bfloat16(up_raw * scale));
    float h = __bfloat162float(__float2bfloat16(
        ptx_capped_swiglu(g, u, gamma, gate_cap, up_cap)));
    return h;
}

// ============================================================================
// Phase 1 Persistent Cooperative Kernel (V3.2: 64 rows/CTA + Overlapped CSF Prefetch)
// ============================================================================
__global__ void __launch_bounds__(MOE_THREADS, MOE_LAUNCH_BPSM)
mega_nvfp4_moe_phase1_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const int32_t* __restrict__ ids,
    const float* __restrict__ weights,
    const int32_t* __restrict__ live_table,
    const uint8_t* __restrict__ w13_weight,
    const uint8_t* __restrict__ w13_plain_sf,
    const uint8_t* __restrict__ w13_bases,
    const uint8_t* __restrict__ w13_codes,
    const uint8_t* __restrict__ w13_raw,
    const float* __restrict__ w13_amax,
    const float* __restrict__ w13_denom,
    float* __restrict__ parts,
    Nvfp4MoeWorkspace ws,
    int tokens,
    int top_k,
    int start,
    int num_local,
    int hidden,
    int inter,
    int w13_k4_total,
    int w13_groups,
    int w13_n_pad,
    float gate_cap,
    float up_cap,
    int rank,
    int world)
{
    __shared__ alignas(16) uint8_t  w_smem[2][W_STAGE_SIZE];                     // 16,384 B
    __shared__ alignas(16) uint8_t  a1_val_smem[2][MOE_M_CHUNK * A_STAGE_VAL_STRIDE]; // 2,304 B
    __shared__ alignas(16) uint8_t  a1_sf_smem[2][MOE_M_CHUNK * A_STAGE_SF_STRIDE];   //   256 B
    __shared__ alignas(16) uint32_t sf_smem[2][4][W_ROWS_PER_CTA];               //  2,048 B
    __shared__ int   smem_tile_id;
    __shared__ float smem_red[MOE_WARPS];
    __shared__ int   smem_tok[MOE_M_CHUNK];
    __shared__ int   smem_src[MOE_M_CHUNK];
    __shared__ float smem_gamma[MOE_M_CHUNK];
    __shared__ float smem_x_amax[MOE_M_CHUNK];

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int total_pairs = tokens * top_k;

    // ------------------------------------------------------------------------
    // Stage 1a: Zero parts + Compact active experts/pairs + Quantize live x
    // ------------------------------------------------------------------------
    {
        const int64_t parts_len = static_cast<int64_t>(world) * total_pairs;
        const int64_t gtid = static_cast<int64_t>(blockIdx.x) * blockDim.x + tid;
        const int64_t gstride = static_cast<int64_t>(gridDim.x) * blockDim.x;
        for (int64_t i = gtid; i < parts_len; i += gstride) {
            parts[i] = 0.0f;
        }

        if (blockIdx.x == 0) {
            if (tid == 0) {
                ws.work_tile[0] = 0;
            }
            for (int e = tid; e < num_local; e += MOE_THREADS) {
                ws.exp_counts[e] = 0;
            }
            __syncthreads();

            for (int src = tid; src < total_pairs; src += MOE_THREADS) {
                int tok = src / top_k;
                uint8_t valid = 0u;
                if (row_is_live(live_table, tok)) {
                    int e = __ldg(ids + src) - start;
                    if (static_cast<unsigned>(e) < static_cast<unsigned>(num_local)) {
                        atomicAdd(ws.exp_counts + e, 1);
                        valid = 1u;
                    }
                }
                ws.pair_valid[src] = valid;
            }
            __syncthreads();

            if (wid == 0) {
                int u_running = 0;
                int p_running = 0;
                for (int e_base = 0; e_base < num_local; e_base += 32) {
                    int e = e_base + lane;
                    int cnt = (e < num_local) ? ws.exp_counts[e] : 0;
                    unsigned mask = __ballot_sync(0xFFFFFFFFu, cnt > 0);
                    int u_off = u_running + __popc(mask & ((1u << lane) - 1u));

                    int p_scan = cnt;
                    #pragma unroll
                    for (int offset = 1; offset < 32; offset <<= 1) {
                        int n = __shfl_up_sync(0xFFFFFFFFu, p_scan, offset);
                        if (lane >= offset) p_scan += n;
                    }
                    int p_off = p_running + p_scan - cnt;

                    if (cnt > 0) {
                        ws.active_exp[u_off] = e;
                        ws.exp_offset[u_off] = p_off;
                        ws.exp_counts[e] = p_off;
                    }
                    u_running += __popc(mask);
                    p_running += __shfl_sync(0xFFFFFFFFu, p_scan, 31);
                }
                if (lane == 0) {
                    ws.exp_offset[u_running] = p_running;
                    ws.active_count[0] = u_running;
                    ws.live_pair_count[0] = p_running;
                }
            }
            __syncthreads();

            for (int src = tid; src < total_pairs; src += MOE_THREADS) {
                int tok = src / top_k;
                if (row_is_live(live_table, tok)) {
                    int e = __ldg(ids + src) - start;
                    if (static_cast<unsigned>(e) < static_cast<unsigned>(num_local)) {
                        int p = atomicAdd(ws.exp_counts + e, 1);
                        ws.pair_src[p] = src;
                        ws.pair_tok[p] = tok;
                        ws.pair_gamma[p] = __ldg(weights + src);
                    }
                }
            }
            __syncthreads();
        }

        const int hidden_half = hidden >> 1;
        const int n_blocks16  = hidden >> 4;
        for (int tok = blockIdx.x; tok < tokens; tok += gridDim.x) {
            if (!row_is_live(live_table, tok)) continue;

            const __nv_bfloat16* x_row = x_bf16 + static_cast<int64_t>(tok) * hidden;
            const __nv_bfloat162* x_row2 = reinterpret_cast<const __nv_bfloat162*>(x_row);

            float local_max = 0.0f;
            for (int k2 = tid; k2 < hidden_half; k2 += MOE_THREADS) {
                float2 fv = __bfloat1622float2(__ldg(x_row2 + k2));
                local_max = fmaxf(local_max, fmaxf(fabsf(fv.x), fabsf(fv.y)));
            }
            float wmax = warp_reduce_max(local_max);
            if (lane == 0) smem_red[wid] = wmax;
            __syncthreads();

            if (wid == 0) {
                float bmax = (lane < MOE_WARPS) ? smem_red[lane] : 0.0f;
                bmax = warp_reduce_max(bmax);
                if (lane == 0) {
                    smem_red[0] = bmax;
                    ws.x_amax[tok] = bmax;
                }
            }
            __syncthreads();

            const float row_amax = smem_red[0];
            uint8_t* a1_val_row = ws.a1_val + static_cast<int64_t>(tok) * hidden_half;
            uint8_t* a1_sf_row  = ws.a1_sf  + static_cast<int64_t>(tok) * n_blocks16;

            for (int b = tid; b < n_blocks16; b += MOE_THREADS) {
                quantize_bf16_block16(
                    x_row + (b << 4),
                    row_amax,
                    a1_val_row + (b << 3),
                    a1_sf_row + b);
            }
            __syncthreads();
        }
    }

    cooperative_groups::this_grid().sync();

    // ------------------------------------------------------------------------
    // Stage 1b: 64 rows/CTA + 2-Stage cp.async.cg + Overlapped CSF Prefetch
    // ------------------------------------------------------------------------
    {
        const int U = ws.active_count[0];
        const int two_inter = inter << 1;
        const int n_tiles = (two_inter + W_ROWS_PER_CTA - 1) >> 6;
        const int total_tiles = U * n_tiles;
        if (total_tiles <= 0 || w13_k4_total <= 0) return;

        const float inv_denom = __frcp_rn(1536.0f * __ldg(w13_denom));
        const int row_bytes   = hidden >> 1;
        const int n_blocks16  = hidden >> 4;
        const int n_stages    = (w13_k4_total + 3) >> 2;
        const bool w_cp16_ok  = ((row_bytes & 15) == 0) &&
                                ((reinterpret_cast<uintptr_t>(w13_weight) & 15u) == 0u);
        const bool a_cp16_ok  = ((row_bytes & 15) == 0);
        const bool sf_cp16_ok = ((n_blocks16 & 15) == 0);
        const int64_t w13_exp_stride = static_cast<int64_t>(two_inter) * row_bytes;
        const int64_t parts_rank_off = static_cast<int64_t>(rank) * total_pairs;

        const int g            = lane >> 2;
        const int t            = lane & 3;
        const int mat_row      = (wid << 4) + (lane & 15);
        const int ld_col_hi    = lane >> 4;
        const int sf_local_row = (wid << 4) + g + ((lane & 1) << 3);

        auto issue_stage_p1 = [&](int s, int buf, int e, const uint8_t* w_tile_base,
                                  int tile_row_base, int mc) {
            issue_weight_stage_128b(
                w_smem[buf], w_tile_base, tile_row_base, two_inter, row_bytes, s, w_cp16_ok, tid);

            const int k_byte_base = s << 7;
            if (tid < (mc << 3)) {
                const int m_idx  = tid >> 3;
                const int col16  = tid & 7;
                const int tok    = smem_tok[m_idx];
                const int col_b  = k_byte_base + (col16 << 4);
                uint8_t* dst     = a1_val_smem[buf] + m_idx * A_STAGE_VAL_STRIDE + (col16 << 4);
                const uint8_t* tok_p = ws.a1_val + static_cast<int64_t>(tok) * row_bytes;
                if (a_cp16_ok && (k_byte_base + W_STAGE_BYTES <= row_bytes)) {
                    cp_async_cg_16(dst, tok_p + col_b);
                } else if (a_cp16_ok) {
                    const bool pred = (col_b < row_bytes);
                    cp_async_cg_16_pred(dst, pred ? (tok_p + col_b) : tok_p, pred);
                } else {
                    uint2 lo = (col_b < row_bytes)
                        ? *reinterpret_cast<const uint2*>(tok_p + col_b) : make_uint2(0u, 0u);
                    uint2 hi = (col_b + 8 < row_bytes)
                        ? *reinterpret_cast<const uint2*>(tok_p + col_b + 8) : make_uint2(0u, 0u);
                    *reinterpret_cast<uint4*>(dst) = make_uint4(lo.x, lo.y, hi.x, hi.y);
                }
            }

            const int sf_base = s << 4;
            if (sf_cp16_ok && (sf_base + 16 <= n_blocks16)) {
                if (tid < mc) {
                    const int tok = smem_tok[tid];
                    cp_async_cg_16(
                        a1_sf_smem[buf] + tid * A_STAGE_SF_STRIDE,
                        ws.a1_sf + static_cast<int64_t>(tok) * n_blocks16 + sf_base);
                }
            } else if (tid < (mc << 2)) {
                const int m_idx = tid >> 2;
                const int sub   = tid & 3;
                const int kb0   = sf_base + (sub << 2);
                const int tok   = smem_tok[m_idx];
                const uint8_t* sf_p = ws.a1_sf + static_cast<int64_t>(tok) * n_blocks16;
                uint32_t sf4 = 0u;
                if (((n_blocks16 & 3) == 0) && (kb0 + 4 <= n_blocks16)) {
                    sf4 = *reinterpret_cast<const uint32_t*>(sf_p + kb0);
                } else {
                    #pragma unroll
                    for (int bi = 0; bi < 4; ++bi) {
                        uint8_t b = (kb0 + bi < n_blocks16) ? sf_p[kb0 + bi] : 0u;
                        sf4 |= (static_cast<uint32_t>(b) << (bi << 3));
                    }
                }
                reinterpret_cast<uint32_t*>(a1_sf_smem[buf] + m_idx * A_STAGE_SF_STRIDE)[sub] = sf4;
            }

            // Commit weight + activation DMA immediately, then overlap 64-thread CSF decode!
            cp_async_commit();
            prefetch_sf_stage_64(
                sf_smem[buf], e, tile_row_base, two_inter, s,
                w13_k4_total, w13_groups, w13_n_pad,
                w13_plain_sf, w13_bases, w13_codes, w13_raw, tid);
        };

        while (true) {
            if (tid == 0) {
                smem_tile_id = atomicAdd(ws.work_tile, 1);
            }
            __syncthreads();
            const int tile_id = smem_tile_id;
            if (tile_id >= total_tiles) break;

            const int ai            = tile_id / n_tiles;
            const int tile_row_base = (tile_id - ai * n_tiles) << 6;
            const int e             = ws.active_exp[ai];
            const int p_start       = ws.exp_offset[ai];
            const int p_end         = ws.exp_offset[ai + 1];
            if (p_start >= p_end) {
                __syncthreads();
                continue;
            }

            const float w13_amax_e = __ldg(w13_amax + e);
            const int row_base     = tile_row_base + (wid << 4);
            const bool warp_active = (row_base < two_inter);
            const uint8_t* w_tile_base = w13_weight
                + static_cast<int64_t>(e) * w13_exp_stride
                + static_cast<int64_t>(tile_row_base) * row_bytes;

            for (int p0 = p_start; p0 < p_end; p0 += MOE_M_CHUNK) {
                int mc = p_end - p0;
                if (mc > MOE_M_CHUNK) mc = MOE_M_CHUNK;

                if (tid < mc) {
                    int p = p0 + tid;
                    int tok = ws.pair_tok[p];
                    smem_tok[tid]    = tok;
                    smem_src[tid]    = ws.pair_src[p];
                    smem_gamma[tid]  = ws.pair_gamma[p];
                    smem_x_amax[tid] = ws.x_amax[tok];
                }
                __syncthreads();

                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                const bool valid_b = (g < mc);

                // Prologue: kick off stage 0 DMA + overlapped CSF decode into buf 0
                issue_stage_p1(0, 0, e, w_tile_base, tile_row_base, mc);

                for (int s = 0; s < n_stages; ++s) {
                    const int cur_buf = s & 1;
                    if (s + 1 < n_stages) {
                        issue_stage_p1(s + 1, cur_buf ^ 1, e, w_tile_base, tile_row_base, mc);
                        cp_async_wait<1>();
                    } else {
                        cp_async_wait<0>();
                    }
                    __syncthreads();

                    if (warp_active) {
                        int sub_cnt = w13_k4_total - (s << 2);
                        if (sub_cnt > 4) sub_cnt = 4;

                        const uint8_t* w_buf     = w_smem[cur_buf];
                        const uint8_t* b_val_row = a1_val_smem[cur_buf] + g * A_STAGE_VAL_STRIDE;
                        const uint8_t* b_sf_row  = a1_sf_smem[cur_buf]  + g * A_STAGE_SF_STRIDE;

                        // ZERO global loads, ZERO CSF branches inside the MMA loop!
                        #pragma unroll
                        for (int sub = 0; sub < 4; ++sub) {
                            if (sub >= sub_cnt) break;
                            const int col16  = (sub << 1) + ld_col_hi;
                            const int swiz_c = col16 ^ (mat_row & 7);

                            uint32_t a0, a1, a2, a3;
                            ldmatrix_x4_b16(a0, a1, a2, a3,
                                w_buf + ((mat_row << 7) | (swiz_c << 4)));

                            const uint32_t sfa = sf_smem[cur_buf][sub][sf_local_row];

                            uint32_t b0 = 0u, b1 = 0u, sfb = 0u;
                            if (valid_b) {
                                const uint32_t* bp = reinterpret_cast<const uint32_t*>(
                                    b_val_row + (sub << 5));
                                b0  = bp[t];
                                b1  = bp[t + 4];
                                sfb = *reinterpret_cast<const uint32_t*>(
                                    b_sf_row + (sub << 2));
                            }

                            mma_nvfp4_m16n8k64(
                                d0, d1, d2, d3,
                                a0, a1, a2, a3,
                                b0, b1,
                                d0, d1, d2, d3,
                                sfa, sfb);
                        }
                    }

                    if (s + 2 < n_stages) {
                        __syncthreads();
                    }
                }

                // Zero-SMEM Register-Shuffle SwiGLU Epilogue + Warp-Reduced Atomic Amax
                if (warp_active) {
                    const float u0 = __shfl_xor_sync(0xFFFFFFFFu, d0, 4);
                    const float u1 = __shfl_xor_sync(0xFFFFFFFFu, d1, 4);
                    const float u2 = __shfl_xor_sync(0xFFFFFFFFu, d2, 4);
                    const float u3 = __shfl_xor_sync(0xFFFFFFFFu, d3, 4);

                    const int tok0 = t << 1;
                    const int tok1 = tok0 | 1;
                    float max_t0 = 0.0f;
                    float max_t1 = 0.0f;

                    if ((lane & 4) == 0) {
                        const int c0 = (row_base + g) >> 1;
                        const int c1 = c0 + 4;
                        if (tok0 < mc) {
                            const float scale0 = (smem_x_amax[tok0] * w13_amax_e) * inv_denom;
                            const float gamma0 = smem_gamma[tok0];
                            const int64_t h_off0 = static_cast<int64_t>(p0 + tok0) * inter;
                            if (c0 < inter) {
                                float h = eval_phase1_epilogue(d0, u0, scale0, gamma0, gate_cap, up_cap);
                                ws.h_bf16[h_off0 + c0] = __float2bfloat16(h);
                                max_t0 = fmaxf(max_t0, fabsf(h));
                            }
                            if (c1 < inter) {
                                float h = eval_phase1_epilogue(d2, u2, scale0, gamma0, gate_cap, up_cap);
                                ws.h_bf16[h_off0 + c1] = __float2bfloat16(h);
                                max_t0 = fmaxf(max_t0, fabsf(h));
                            }
                        }
                        if (tok1 < mc) {
                            const float scale1 = (smem_x_amax[tok1] * w13_amax_e) * inv_denom;
                            const float gamma1 = smem_gamma[tok1];
                            const int64_t h_off1 = static_cast<int64_t>(p0 + tok1) * inter;
                            if (c0 < inter) {
                                float h = eval_phase1_epilogue(d1, u1, scale1, gamma1, gate_cap, up_cap);
                                ws.h_bf16[h_off1 + c0] = __float2bfloat16(h);
                                max_t1 = fmaxf(max_t1, fabsf(h));
                            }
                            if (c1 < inter) {
                                float h = eval_phase1_epilogue(d3, u3, scale1, gamma1, gate_cap, up_cap);
                                ws.h_bf16[h_off1 + c1] = __float2bfloat16(h);
                                max_t1 = fmaxf(max_t1, fabsf(h));
                            }
                        }
                    }

                    max_t0 = fmaxf(max_t0, __shfl_xor_sync(0xFFFFFFFFu, max_t0, 8));
                    max_t0 = fmaxf(max_t0, __shfl_xor_sync(0xFFFFFFFFu, max_t0, 16));
                    max_t1 = fmaxf(max_t1, __shfl_xor_sync(0xFFFFFFFFu, max_t1, 8));
                    max_t1 = fmaxf(max_t1, __shfl_xor_sync(0xFFFFFFFFu, max_t1, 16));

                    if (g == 0) {
                        if (tok0 < mc && max_t0 > 0.0f) {
                            atomic_max_pos_f32(parts + parts_rank_off + smem_src[tok0], max_t0);
                        }
                        if (tok1 < mc && max_t1 > 0.0f) {
                            atomic_max_pos_f32(parts + parts_rank_off + smem_src[tok1], max_t1);
                        }
                    }
                }
                __syncthreads();
            }
        }
    }
}

// ============================================================================
// Phase 2 Persistent Cooperative Kernel (V3.3: Bit-Deterministic Zero-Atomic Combine)
// ============================================================================
template <bool HAS_ROCE_AR>
__global__ void __launch_bounds__(MOE_THREADS, MOE_LAUNCH_BPSM)
mega_nvfp4_moe_phase2_kernel(
    const float* __restrict__ parts,
    const uint8_t* __restrict__ w2_weight,
    const uint8_t* __restrict__ w2_plain_sf,
    const uint8_t* __restrict__ w2_bases,
    const uint8_t* __restrict__ w2_codes,
    const uint8_t* __restrict__ w2_raw,
    const float* __restrict__ w2_amax,
    const float* __restrict__ w2_denom,
    float* __restrict__ y_fp32,
    Nvfp4MoeWorkspace ws,
    int tokens,
    int top_k,
    int hidden,
    int inter,
    int w2_k4_total,
    int w2_groups,
    int w2_n_pad,
    int world,
    MegaRoceArParams ar)
{
    __shared__ alignas(16) uint8_t  w_smem[2][W_STAGE_SIZE];                     // 16,384 B
    __shared__ alignas(16) uint8_t  a2_val_smem[2][MOE_M_CHUNK * A_STAGE_VAL_STRIDE]; // 2,304 B
    __shared__ alignas(16) uint8_t  a2_sf_smem[2][MOE_M_CHUNK * A_STAGE_SF_STRIDE];   //   256 B
    __shared__ alignas(16) uint32_t sf_smem[2][4][W_ROWS_PER_CTA];               //  2,048 B
    __shared__ int   smem_tile_id;
    __shared__ float smem_amax;
    __shared__ int   smem_src[MOE_M_CHUNK];
    __shared__ float smem_h_amax[MOE_M_CHUNK];

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int total_pairs = tokens * top_k;

    // ------------------------------------------------------------------------
    // Stage 2a: Reset work_tile + Cross-rank amax max + NVFP4 quant of h_bf16
    //           (y_fp32 is written directly by Stage 2c — no zeroing pass needed)
    // ------------------------------------------------------------------------
    {
        if (blockIdx.x == 0 && tid == 0) {
            ws.work_tile[0] = 0;
        }

        const int live_pairs = __ldg(ws.live_pair_count);
        const int inter_half = inter >> 1;
        const int n_blocks16 = inter >> 4;

        for (int p = blockIdx.x; p < live_pairs; p += gridDim.x) {
            if (tid == 0) {
                const int src = __ldg(ws.pair_src + p);
                float amax = 0.0f;
                for (int r = 0; r < world; ++r) {
                    amax = fmaxf(amax, __ldg(parts + static_cast<int64_t>(r) * total_pairs + src));
                }
                smem_amax = amax;
                ws.h_amax[p] = amax;
            }
            __syncthreads();

            const float row_amax = smem_amax;
            const __nv_bfloat16* h_row = ws.h_bf16 + static_cast<int64_t>(p) * inter;
            uint8_t* a2_val_row = ws.a2_val + static_cast<int64_t>(p) * inter_half;
            uint8_t* a2_sf_row  = ws.a2_sf  + static_cast<int64_t>(p) * n_blocks16;

            for (int b = tid; b < n_blocks16; b += MOE_THREADS) {
                quantize_bf16_block16(
                    h_row + (b << 4),
                    row_amax,
                    a2_val_row + (b << 3),
                    a2_sf_row + b);
            }
            __syncthreads();
        }
    }

    cooperative_groups::this_grid().sync();

    // ------------------------------------------------------------------------
    // Stage 2b: 64 rows/CTA + 2-Stage cp.async.cg + Overlapped CSF Prefetch
    //           Writes non-atomically into L2-resident ws.slot_out[src, r]
    // ------------------------------------------------------------------------
    {
        const int U = __ldg(ws.active_count);
        const int n2_tiles = (hidden + W_ROWS_PER_CTA - 1) >> 6;
        const int total_tiles = U * n2_tiles;

        if (total_tiles > 0 && w2_k4_total > 0) {
            const float inv_denom = __frcp_rn(1536.0f * __ldg(w2_denom));
            const int row_bytes   = inter >> 1;
            const int n_blocks16  = inter >> 4;
            const int n_stages    = (w2_k4_total + 3) >> 2; // 3 stages for inter=576 (k4=9)
            const bool w_cp16_ok  = ((row_bytes & 15) == 0) &&
                                    ((reinterpret_cast<uintptr_t>(w2_weight) & 15u) == 0u);
            const bool a_cp16_ok  = ((row_bytes & 15) == 0);
            const int64_t w2_exp_stride = static_cast<int64_t>(hidden) * row_bytes;

            const int g            = lane >> 2;
            const int t            = lane & 3;
            const int mat_row      = (wid << 4) + (lane & 15);
            const int ld_col_hi    = lane >> 4;
            const int sf_local_row = (wid << 4) + g + ((lane & 1) << 3);

            auto issue_stage_p2 = [&](int s, int buf, int e, const uint8_t* w_tile_base,
                                      int tile_row_base, int p0, int mc) {
                issue_weight_stage_128b(
                    w_smem[buf], w_tile_base, tile_row_base, hidden, row_bytes, s, w_cp16_ok, tid);

                const int k_byte_base = s << 7;
                if (tid < (mc << 3)) {
                    const int m_idx = tid >> 3;
                    const int col16 = tid & 7;
                    const int col_b = k_byte_base + (col16 << 4);
                    uint8_t* dst    = a2_val_smem[buf] + m_idx * A_STAGE_VAL_STRIDE + (col16 << 4);
                    const uint8_t* pair_p = ws.a2_val + static_cast<int64_t>(p0 + m_idx) * row_bytes;
                    if (a_cp16_ok && (k_byte_base + W_STAGE_BYTES <= row_bytes)) {
                        cp_async_cg_16(dst, pair_p + col_b);
                    } else if (a_cp16_ok) {
                        const bool pred = (col_b < row_bytes);
                        cp_async_cg_16_pred(dst, pred ? (pair_p + col_b) : pair_p, pred);
                    } else {
                        uint2 lo = (col_b < row_bytes)
                            ? *reinterpret_cast<const uint2*>(pair_p + col_b) : make_uint2(0u, 0u);
                        uint2 hi = (col_b + 8 < row_bytes)
                            ? *reinterpret_cast<const uint2*>(pair_p + col_b + 8) : make_uint2(0u, 0u);
                        *reinterpret_cast<uint4*>(dst) = make_uint4(lo.x, lo.y, hi.x, hi.y);
                    }
                }

                if (tid < (mc << 2)) {
                    const int m_idx = tid >> 2;
                    const int sub   = tid & 3;
                    const int kb0   = (s << 4) + (sub << 2);
                    const uint8_t* sf_p = ws.a2_sf + static_cast<int64_t>(p0 + m_idx) * n_blocks16;
                    uint32_t sf4 = 0u;
                    if (((n_blocks16 & 3) == 0) && (kb0 + 4 <= n_blocks16)) {
                        sf4 = *reinterpret_cast<const uint32_t*>(sf_p + kb0);
                    } else {
                        #pragma unroll
                        for (int bi = 0; bi < 4; ++bi) {
                            uint8_t b = (kb0 + bi < n_blocks16) ? sf_p[kb0 + bi] : 0u;
                            sf4 |= (static_cast<uint32_t>(b) << (bi << 3));
                        }
                    }
                    reinterpret_cast<uint32_t*>(a2_sf_smem[buf] + m_idx * A_STAGE_SF_STRIDE)[sub] = sf4;
                }

                // Commit weight + activation DMA immediately, then overlap 64-thread CSF decode!
                cp_async_commit();
                prefetch_sf_stage_64(
                    sf_smem[buf], e, tile_row_base, hidden, s,
                    w2_k4_total, w2_groups, w2_n_pad,
                    w2_plain_sf, w2_bases, w2_codes, w2_raw, tid);
            };

            while (true) {
                if (tid == 0) {
                    smem_tile_id = atomicAdd(ws.work_tile, 1);
                }
                __syncthreads();
                const int tile_id = smem_tile_id;
                if (tile_id >= total_tiles) break;

                const int ai            = tile_id / n2_tiles;
                const int tile_row_base = (tile_id - ai * n2_tiles) << 6;
                const int e             = __ldg(ws.active_exp + ai);
                const int p_start       = __ldg(ws.exp_offset + ai);
                const int p_end         = __ldg(ws.exp_offset + ai + 1);
                if (p_start >= p_end) {
                    __syncthreads();
                    continue;
                }

                const float w2_amax_e  = __ldg(w2_amax + e);
                const int row_base     = tile_row_base + (wid << 4);
                const bool warp_active = (row_base < hidden);
                const int r0           = row_base + g;
                const int r1           = r0 + 8;
                const bool valid_r0    = (r0 < hidden);
                const bool valid_r1    = (r1 < hidden);
                const uint8_t* w_tile_base = w2_weight
                    + static_cast<int64_t>(e) * w2_exp_stride
                    + static_cast<int64_t>(tile_row_base) * row_bytes;

                for (int p0 = p_start; p0 < p_end; p0 += MOE_M_CHUNK) {
                    int mc = p_end - p0;
                    if (mc > MOE_M_CHUNK) mc = MOE_M_CHUNK;

                    if (tid < mc) {
                        int p = p0 + tid;
                        smem_src[tid]    = __ldg(ws.pair_src + p);
                        smem_h_amax[tid] = ws.h_amax[p];
                    }

                    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                    const bool valid_b = (g < mc);

                    // Prologue: kick off stage 0 DMA + overlapped CSF decode into buf 0
                    issue_stage_p2(0, 0, e, w_tile_base, tile_row_base, p0, mc);

                    for (int s = 0; s < n_stages; ++s) {
                        const int cur_buf = s & 1;
                        if (s + 1 < n_stages) {
                            issue_stage_p2(s + 1, cur_buf ^ 1, e, w_tile_base, tile_row_base, p0, mc);
                            cp_async_wait<1>();
                        } else {
                            cp_async_wait<0>();
                        }
                        __syncthreads();

                        if (warp_active) {
                            int sub_cnt = w2_k4_total - (s << 2);
                            if (sub_cnt > 4) sub_cnt = 4;

                            const uint8_t* w_buf     = w_smem[cur_buf];
                            const uint8_t* b_val_row = a2_val_smem[cur_buf] + g * A_STAGE_VAL_STRIDE;
                            const uint8_t* b_sf_row  = a2_sf_smem[cur_buf]  + g * A_STAGE_SF_STRIDE;

                            // ZERO global loads, ZERO CSF branches inside the MMA loop!
                            #pragma unroll
                            for (int sub = 0; sub < 4; ++sub) {
                                if (sub >= sub_cnt) break;
                                const int col16  = (sub << 1) + ld_col_hi;
                                const int swiz_c = col16 ^ (mat_row & 7);

                                uint32_t a0, a1, a2, a3;
                                ldmatrix_x4_b16(a0, a1, a2, a3,
                                    w_buf + ((mat_row << 7) | (swiz_c << 4)));

                                const uint32_t sfa = sf_smem[cur_buf][sub][sf_local_row];

                                uint32_t b0 = 0u, b1 = 0u, sfb = 0u;
                                if (valid_b) {
                                    const uint32_t* bp = reinterpret_cast<const uint32_t*>(
                                        b_val_row + (sub << 5));
                                    b0  = bp[t];
                                    b1  = bp[t + 4];
                                    sfb = *reinterpret_cast<const uint32_t*>(
                                        b_sf_row + (sub << 2));
                                }

                                mma_nvfp4_m16n8k64(
                                    d0, d1, d2, d3,
                                    a0, a1, a2, a3,
                                    b0, b1,
                                    d0, d1, d2, d3,
                                    sfa, sfb);
                            }
                        }

                        if (s + 2 < n_stages) {
                            __syncthreads();
                        }
                    }

                    // Plain non-atomic unconditional store into L2-resident ws.slot_out[src, r]
                    if (warp_active) {
                        const int tok0 = t << 1;
                        const int tok1 = tok0 | 1;
                        if (tok0 < mc) {
                            const float scale0 = (smem_h_amax[tok0] * w2_amax_e) * inv_denom;
                            const int64_t slot_off0 = static_cast<int64_t>(smem_src[tok0]) * hidden;
                            if (valid_r0) ws.slot_out[slot_off0 + r0] = d0 * scale0;
                            if (valid_r1) ws.slot_out[slot_off0 + r1] = d2 * scale0;
                        }
                        if (tok1 < mc) {
                            const float scale1 = (smem_h_amax[tok1] * w2_amax_e) * inv_denom;
                            const int64_t slot_off1 = static_cast<int64_t>(smem_src[tok1]) * hidden;
                            if (valid_r0) ws.slot_out[slot_off1 + r0] = d1 * scale1;
                            if (valid_r1) ws.slot_out[slot_off1 + r1] = d3 * scale1;
                        }
                    }
                    __syncthreads();
                }
            }
        }
    }

    cooperative_groups::this_grid().sync();

    // ------------------------------------------------------------------------
    // Stage 2c: Bit-Deterministic Top-K Combine (exact k = 0 .. top_k - 1 order)
    //           + optional inline b12x RoCE one-shot all-reduce epilogue
    // ------------------------------------------------------------------------
    {
        const int64_t gtid    = static_cast<int64_t>(blockIdx.x) * blockDim.x + tid;
        const int64_t gstride = static_cast<int64_t>(gridDim.x) * blockDim.x;

        if constexpr (HAS_ROCE_AR) {
            const uint32_t ar_poisoned  = mega::roce_ld_relaxed_gpu_u32(ar.poison_ptr);
            const uint32_t ar_epoch     = mega::roce_ld_relaxed_gpu_u32(ar.epoch_ptr);
            const uint32_t ar_seq       = ar_epoch + 1u;
            const int64_t  ar_slot      = static_cast<int64_t>(ar_seq & 1u);
            const int64_t  ar_send_slot = ar.send_base + ar_slot * ar.slot_bytes;
            const int64_t  ar_entries   = reinterpret_cast<int64_t>(ar.live_table) + 8;

            const int hidden4 = hidden >> 2;
            const int64_t total_vecs = static_cast<int64_t>(tokens) * hidden4;
            float4* y4 = reinterpret_cast<float4*>(y_fp32);
            #pragma unroll 1
            for (int64_t idx = gtid; idx < total_vecs; idx += gstride) {
                const int tok = static_cast<int>(idx / hidden4);
                const int c4  = static_cast<int>(idx - static_cast<int64_t>(tok) * hidden4);
                const int src_base = tok * top_k;
                float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                for (int k = 0; k < top_k; ++k) {
                    const int src = src_base + k;
                    if (__ldg(ws.pair_valid + src)) {
                        const float4 v = reinterpret_cast<const float4*>(
                            ws.slot_out + static_cast<int64_t>(src) * hidden)[c4];
                        s0 += v.x;
                        s1 += v.y;
                        s2 += v.z;
                        s3 += v.w;
                    }
                }
                const float4 sum = make_float4(s0, s1, s2, s3);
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

            cooperative_groups::grid_group grid = cooperative_groups::this_grid();
            mega::mega_roce_ar_finish_fp32(
                ar, y_fp32, tokens, hidden, ar_poisoned, ar_seq, ar_slot, grid);
        } else {
            (void)ar;
            const bool vec4_ok = ((reinterpret_cast<uintptr_t>(y_fp32) & 15u) == 0u) && ((hidden & 3) == 0);
            if (vec4_ok) {
                const int hidden4 = hidden >> 2;
                const int64_t total_vecs = static_cast<int64_t>(tokens) * hidden4;
                float4* y4 = reinterpret_cast<float4*>(y_fp32);
                for (int64_t idx = gtid; idx < total_vecs; idx += gstride) {
                    const int tok = static_cast<int>(idx / hidden4);
                    const int c4  = static_cast<int>(idx - static_cast<int64_t>(tok) * hidden4);
                    const int src_base = tok * top_k;
                    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                    for (int k = 0; k < top_k; ++k) {
                        const int src = src_base + k;
                        if (__ldg(ws.pair_valid + src)) {
                            const float4 v = reinterpret_cast<const float4*>(
                                ws.slot_out + static_cast<int64_t>(src) * hidden)[c4];
                            s0 += v.x;
                            s1 += v.y;
                            s2 += v.z;
                            s3 += v.w;
                        }
                    }
                    y4[idx] = make_float4(s0, s1, s2, s3);
                }
            } else {
                const int64_t total_elems = static_cast<int64_t>(tokens) * hidden;
                for (int64_t idx = gtid; idx < total_elems; idx += gstride) {
                    const int tok = static_cast<int>(idx / hidden);
                    const int r   = static_cast<int>(idx - static_cast<int64_t>(tok) * hidden);
                    const int src_base = tok * top_k;
                    float sum = 0.0f;
                    for (int k = 0; k < top_k; ++k) {
                        const int src = src_base + k;
                        if (__ldg(ws.pair_valid + src)) {
                            sum += ws.slot_out[static_cast<int64_t>(src) * hidden + r];
                        }
                    }
                    y_fp32[idx] = sum;
                }
            }
        }
    }
}

} // namespace
} // namespace mega

extern "C" {

size_t mega_nvfp4_moe_workspace_bytes(
    int max_tokens, int top_k, int num_local, int hidden, int inter)
{
    mega::Nvfp4MoeWorkspace ws;
    return mega::build_nvfp4_moe_workspace(
        nullptr, max_tokens, top_k, num_local, hidden, inter, ws);
}

int mega_nvfp4_moe_phase1(
    const void* x_bf16,
    const int32_t* ids,
    const float* weights,
    const int32_t* live_table,
    const uint8_t* w13_weight,
    const uint8_t* w13_plain_sf,
    const uint8_t* w13_bases,
    const uint8_t* w13_codes,
    const uint8_t* w13_raw,
    const float* w13_amax,
    const float* w13_denom,
    float* parts,
    void* workspace,
    int tokens, int top_k, int start, int num_local,
    int hidden, int inter,
    int w13_k4_total, int w13_groups, int w13_n_pad,
    float gate_cap, float up_cap,
    int rank, int world,
    cudaStream_t stream)
{
    if (tokens <= 0 || top_k <= 0) {
        return static_cast<int>(cudaSuccess);
    }

    mega::Nvfp4MoeWorkspace ws;
    mega::build_nvfp4_moe_workspace(workspace, tokens, top_k, num_local, hidden, inter, ws);

    static int cached_grid_p1 = 0;
    if (cached_grid_p1 == 0) {
        cached_grid_p1 = mega::query_coop_grid_size(
            reinterpret_cast<const void*>(mega::mega_nvfp4_moe_phase1_kernel),
            mega::MOE_COOP_BPSM);
    }

    const __nv_bfloat16* x_ptr = static_cast<const __nv_bfloat16*>(x_bf16);
    void* kernel_args[] = {
        &x_ptr, &ids, &weights, &live_table,
        &w13_weight, &w13_plain_sf, &w13_bases, &w13_codes, &w13_raw,
        &w13_amax, &w13_denom, &parts, &ws,
        &tokens, &top_k, &start, &num_local,
        &hidden, &inter,
        &w13_k4_total, &w13_groups, &w13_n_pad,
        &gate_cap, &up_cap,
        &rank, &world
    };

    dim3 grid(static_cast<unsigned>(cached_grid_p1));
    dim3 block(mega::MOE_THREADS);
    cudaError_t err = cudaLaunchCooperativeKernel(
        reinterpret_cast<void*>(mega::mega_nvfp4_moe_phase1_kernel),
        grid, block, kernel_args, 0, stream);
    return static_cast<int>(err);
}

int mega_nvfp4_moe_phase2(
    const float* parts,
    const uint8_t* w2_weight,
    const uint8_t* w2_plain_sf,
    const uint8_t* w2_bases,
    const uint8_t* w2_codes,
    const uint8_t* w2_raw,
    const float* w2_amax,
    const float* w2_denom,
    float* y_fp32,
    void* workspace,
    int tokens, int top_k, int num_local,
    int hidden, int inter,
    int w2_k4_total, int w2_groups, int w2_n_pad,
    int world,
    const MegaRoceArParams* roce_ar,
    cudaStream_t stream)
{
    if (tokens <= 0 || hidden <= 0) {
        return static_cast<int>(cudaSuccess);
    }

    mega::Nvfp4MoeWorkspace ws;
    mega::build_nvfp4_moe_workspace(workspace, tokens, top_k, num_local, hidden, inter, ws);

    MegaRoceArParams ar_val{};
    const bool has_ar = (roce_ar != nullptr);
    if (has_ar) {
        ar_val = *roce_ar;
    }

    void* kernel_args[] = {
        &parts,
        &w2_weight, &w2_plain_sf, &w2_bases, &w2_codes, &w2_raw,
        &w2_amax, &w2_denom, &y_fp32, &ws,
        &tokens, &top_k,
        &hidden, &inter,
        &w2_k4_total, &w2_groups, &w2_n_pad,
        &world,
        &ar_val
    };

    dim3 block(mega::MOE_THREADS);
    if (has_ar) {
        static int cached_grid_p2_ar = 0;
        if (cached_grid_p2_ar == 0) {
            cached_grid_p2_ar = mega::query_coop_grid_size(
                reinterpret_cast<const void*>(mega::mega_nvfp4_moe_phase2_kernel<true>),
                mega::MOE_COOP_BPSM);
        }
        dim3 grid(static_cast<unsigned>(cached_grid_p2_ar));
        cudaError_t err = cudaLaunchCooperativeKernel(
            reinterpret_cast<const void*>(mega::mega_nvfp4_moe_phase2_kernel<true>),
            grid, block, kernel_args, 0, stream);
        return static_cast<int>(err);
    } else {
        static int cached_grid_p2 = 0;
        if (cached_grid_p2 == 0) {
            cached_grid_p2 = mega::query_coop_grid_size(
                reinterpret_cast<const void*>(mega::mega_nvfp4_moe_phase2_kernel<false>),
                mega::MOE_COOP_BPSM);
        }
        dim3 grid(static_cast<unsigned>(cached_grid_p2));
        cudaError_t err = cudaLaunchCooperativeKernel(
            reinterpret_cast<const void*>(mega::mega_nvfp4_moe_phase2_kernel<false>),
            grid, block, kernel_args, 0, stream);
        return static_cast<int>(err);
    }
}

} // extern "C"
