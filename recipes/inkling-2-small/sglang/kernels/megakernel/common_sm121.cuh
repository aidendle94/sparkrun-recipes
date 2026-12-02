#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cooperative_groups.h>
#include <stdint.h>
#include <math.h>
#include <float.h>

namespace mega {

constexpr int GB10_NUM_SMS = 48;
constexpr int MAX_DECODE_TOKENS = 64;
constexpr int MAX_TOP_K = 8;
constexpr int MAX_PAIRS = MAX_DECODE_TOKENS * MAX_TOP_K; // 512
constexpr int MAX_EXPERTS = 384;

// ---- SM121 Inline PTX Conversions (matching sglang/kernels/ops/inkling2/{nvfp4,moe}.py) ----

// Convert two floats (low -> low nibble, high -> high nibble) into packed e2m1x2 byte AND roundtripped f16x2.
__device__ __forceinline__ uint8_t ptx_cvt_e2m1x2_roundtrip(float low, float high, float& r_low, float& r_high) {
    uint32_t packed_u32;
    uint32_t halves_u32;
    asm volatile(
        "{\n"
        "  .reg .b8 b;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 b, %3, %2;\n"
        "  cvt.u32.u8 %0, b;\n"
        "  cvt.rn.f16x2.e2m1x2 %1, b;\n"
        "}\n"
        : "=r"(packed_u32), "=r"(halves_u32)
        : "f"(low), "f"(high));
    __half2 h2 = *reinterpret_cast<__half2*>(&halves_u32);
    r_low = __low2float(h2);
    r_high = __high2float(h2);
    return static_cast<uint8_t>(packed_u32);
}

// Convert packed e2m1x2 byte -> __half2 {low_nibble, high_nibble} in 1 SM121 instruction.
__device__ __forceinline__ __half2 ptx_e2m1x2_to_f16x2(uint8_t b) {
    uint32_t halves_u32;
    uint32_t b32 = static_cast<uint32_t>(b);
    asm volatile(
        "{\n"
        "  .reg .b8 b8;\n"
        "  cvt.u8.u32 b8, %1;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, b8;\n"
        "}\n"
        : "=r"(halves_u32)
        : "r"(b32));
    return *reinterpret_cast<__half2*>(&halves_u32);
}

// Convert two packed e4m3fn bytes (in low 16 bits of u16) -> __half2 in 1 SM121 instruction.
__device__ __forceinline__ __half2 ptx_e4m3x2_to_f16x2(uint16_t packed2) {
    uint32_t halves_u32;
    asm volatile(
        "cvt.rn.f16x2.e4m3x2 %0, %1;\n"
        : "=r"(halves_u32)
        : "h"(packed2));
    return *reinterpret_cast<__half2*>(&halves_u32);
}

// Convert two floats (low -> low byte, high -> high byte) -> packed e4m3x2 uint16_t.
__device__ __forceinline__ uint16_t ptx_f32x2_to_e4m3x2(float low, float high) {
    uint16_t out;
    asm volatile(
        "cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n"
        : "=h"(out)
        : "f"(low), "f"(high));
    return out;
}

// Single float -> e4m3fn byte (round-to-nearest-even, satfinite).
__device__ __forceinline__ uint8_t ptx_f32_to_e4m3(float x) {
    uint16_t packed = ptx_f32x2_to_e4m3x2(x, 0.0f);
    return static_cast<uint8_t>(packed & 0xFFu);
}

// Single e4m3fn byte -> float.
__device__ __forceinline__ float ptx_e4m3_to_f32(uint8_t b) {
    __half2 h2 = ptx_e4m3x2_to_f16x2(static_cast<uint16_t>(b));
    return __low2float(h2);
}

// Unpack 4 packed e4m3fn bytes (in uint32_t) -> 4 floats using 2 hardware instructions.
__device__ __forceinline__ void ptx_e4m3x4_to_f32x4(uint32_t w, float& s0, float& s1, float& s2, float& s3) {
    __half2 lo = ptx_e4m3x2_to_f16x2(static_cast<uint16_t>(w & 0xFFFFu));
    __half2 hi = ptx_e4m3x2_to_f16x2(static_cast<uint16_t>(w >> 16));
    s0 = __low2float(lo);
    s1 = __high2float(lo);
    s2 = __low2float(hi);
    s3 = __high2float(hi);
}

// Exact UE8M0 exponent byte -> float (matching sglang/kernels/ops/inkling2/moe.py _mxfp8_block).
__device__ __forceinline__ float ue8m0_to_f32(uint8_t exp) {
    if (exp == 0) return __int_as_float(0x00400000); // 2^-127
    if (exp == 255) return NAN;
    return __int_as_float(static_cast<int>(exp) << 23);
}

// Exact _capped_swiglu matching sglang/kernels/ops/inkling2/moe.py bit-for-bit.
__device__ __forceinline__ float ptx_capped_swiglu(float gate, float up, float gamma, float gate_cap, float up_cap) {
    float sigmoid;
    asm volatile(
        "{\n"
        "  .reg .f32 t;\n"
        "  mul.rn.f32 t, %1, 0fBFB8AA3B;\n"
        "  ex2.approx.ftz.f32 t, t;\n"
        "  add.rn.f32 t, t, 0f3F800000;\n"
        "  rcp.approx.ftz.f32 %0, t;\n"
        "}\n"
        : "=f"(sigmoid)
        : "f"(gate));
    if (gate_cap > 0.0f) {
        float t;
        float scaled = __fdiv_rn(gate, gate_cap);
        asm volatile("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(scaled));
        gate = gate_cap * t;
    }
    if (up_cap > 0.0f) {
        float t;
        float scaled = __fdiv_rn(up, up_cap);
        asm volatile("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(scaled));
        up = up_cap * t;
    }
    return ((gate * sigmoid) * up) * gamma;
}

// Fast approximate tanh for softcap.
__device__ __forceinline__ float ptx_tanh_approx(float x) {
    float t;
    asm volatile("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(x));
    return t;
}

// ---- Exact 16-element NVFP4 4-over-6 MAE Block Quantization (matching nvfp4.py _quantize_values) ----
// Input: 16 float values x[0..15] and row amax.
// Output: 8 packed uint8 bytes out_bytes[0..7] and 1 e4m3fn scale byte out_scale.
__device__ __forceinline__ void nvfp4_quantize_block16(
    const float x[16], float amax, uint8_t out_bytes[8], uint8_t& out_scale)
{
    float encoder_scale = fminf(__fdiv_rn(1536.0f, amax), FLT_MAX);
    float decoder_scale = __fdiv_rn(1.0f, encoder_scale);
    float outer_scale = amax * (1.0f / 1536.0f);

    float bmax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) bmax = fmaxf(bmax, fabsf(x[i]));

    float s6_raw = fminf(bmax * (encoder_scale * (1.0f / 6.0f)), 448.0f);
    float s4_raw = fminf(bmax * (encoder_scale * 0.25f), 448.0f);
    uint8_t s6_b = ptx_f32_to_e4m3(s6_raw);
    uint8_t s4_b = ptx_f32_to_e4m3(s4_raw);
    float scale6 = ptx_e4m3_to_f32(s6_b);
    float scale4 = ptx_e4m3_to_f32(s4_b);

    float inv6 = fminf(__fdiv_rn(1.0f, scale6 * decoder_scale), FLT_MAX);
    float inv4 = fminf(__fdiv_rn(1.0f, scale4 * decoder_scale), FLT_MAX);

    uint8_t p6[8], p4[8];
    float err6 = 0.0f, err4 = 0.0f;
    float factor6 = scale6 * outer_scale;
    float factor4 = scale4 * outer_scale;

    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float x0 = x[2 * j];
        float x1 = x[2 * j + 1];
        float r6_0, r6_1, r4_0, r4_1;
        p6[j] = ptx_cvt_e2m1x2_roundtrip(x0 * inv6, x1 * inv6, r6_0, r6_1);
        p4[j] = ptx_cvt_e2m1x2_roundtrip(x0 * inv4, x1 * inv4, r4_0, r4_1);
        err6 += fabsf(r6_0 * factor6 - x0) + fabsf(r6_1 * factor6 - x1);
        err4 += fabsf(r4_0 * factor4 - x0) + fabsf(r4_1 * factor4 - x1);
    }

    bool choose4 = (err4 < err6);
    out_scale = choose4 ? s4_b : s6_b;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        out_bytes[j] = choose4 ? p4[j] : p6[j];
    }
}

// ---- Exact 32-element MXFP8 Block Quantization (matching moe.py _mxfp8_block) ----
__device__ __forceinline__ void mxfp8_quantize_block32(
    const float x[32], uint8_t out_fp8[32], uint8_t& out_exp)
{
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(x[i]));
    float raw_scale = amax * (1.0f / 448.0f);
    const float min_scale = __int_as_float(0x00400000); // 2^-127
    int exp_i = ((__float_as_int(raw_scale) + 0x007FFFFF) & 0x7F800000) >> 23;
    if (isnan(raw_scale)) {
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
        float scale = __int_as_float(exp_i << 23);
        inv = __frcp_rn(scale);
    }

    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        float v0 = fminf(fmaxf(x[2 * j] * inv, -448.0f), 448.0f);
        float v1 = fminf(fmaxf(x[2 * j + 1] * inv, -448.0f), 448.0f);
        uint16_t packed = ptx_f32x2_to_e4m3x2(v0, v1);
        out_fp8[2 * j]     = static_cast<uint8_t>(packed & 0xFFu);
        out_fp8[2 * j + 1] = static_cast<uint8_t>(packed >> 8);
    }
}

// ---- Exact CSF / Plain 128x4 Scale Decoder for 4 Consecutive K-Blocks (64 Weights) ----
// Matches fi_moe.py swizzle_scales_128x4 + scale_pack.py bit-for-bit.
// Returns 4 e4m3fn scale bytes packed into a uint32_t (byte 0 = k4*4+0 .. byte 3 = k4*4+3).
__device__ __forceinline__ uint32_t load_4scales_128x4(
    int expert, int row, int k4,
    int k4_total, int groups, int n_pad,
    const uint8_t* __restrict__ plain_sf,
    const uint8_t* __restrict__ bases,
    const uint8_t* __restrict__ codes,
    const uint8_t* __restrict__ raw)
{
    int tile = row >> 7;
    int m4   = (row & 127) >> 5;
    int m32  = row & 31;

    if (bases != nullptr) {
        int64_t g = static_cast<int64_t>(expert) * groups
                  + static_cast<int64_t>(tile * k4_total + k4) * 16
                  + (m32 >> 1);
        uint8_t base = __ldg(bases + g);
        int pos = ((m32 & 1) << 4) | (m4 << 2); // multiple of 4: 0,4,8,12,16,20,24,28
        const uint8_t* code_ptr = codes + g * 16;
        if (base == 0xFFu) {
            uint32_t raw_idx = *reinterpret_cast<const uint32_t*>(code_ptr);
            return *reinterpret_cast<const uint32_t*>(raw + static_cast<int64_t>(raw_idx) * 32 + pos);
        }
        uint16_t c2 = *reinterpret_cast<const uint16_t*>(code_ptr + (pos >> 1));
        uint32_t s0 = static_cast<uint32_t>(base + (c2 & 0xFu));
        uint32_t s1 = static_cast<uint32_t>(base + ((c2 >> 4) & 0xFu));
        uint32_t s2 = static_cast<uint32_t>(base + ((c2 >> 8) & 0xFu));
        uint32_t s3 = static_cast<uint32_t>(base + ((c2 >> 12) & 0xFu));
        return s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    } else {
        int64_t expert_stride = static_cast<int64_t>(n_pad) * (k4_total * 4);
        int64_t off = static_cast<int64_t>(expert) * expert_stride
                    + static_cast<int64_t>(tile * k4_total + k4) * 512
                    + m32 * 16 + m4 * 4;
        return *reinterpret_cast<const uint32_t*>(plain_sf + off);
    }
}

// Decode BOTH gate (row = 2*c) AND up (row = 2*c+1) 4-scale packets from the SAME CSF group!
// Because m32(2*c) = 2*(c&15) and m32(2*c+1) = 2*(c&15)+1, both share identical (tile, m4, m32>>1, group, base)!
__device__ __forceinline__ void load_4scales_gate_up_128x4(
    int expert, int c, int k4,
    int k4_total, int groups, int n_pad,
    const uint8_t* __restrict__ plain_sf,
    const uint8_t* __restrict__ bases,
    const uint8_t* __restrict__ codes,
    const uint8_t* __restrict__ raw,
    uint32_t& gate_sf4, uint32_t& up_sf4)
{
    int row_g = c << 1;
    int tile = row_g >> 7;
    int m4   = (row_g & 127) >> 5;
    int m32_pair = (row_g & 31) >> 1; // 0..15

    if (bases != nullptr) {
        int64_t g = static_cast<int64_t>(expert) * groups
                  + static_cast<int64_t>(tile * k4_total + k4) * 16
                  + m32_pair;
        uint8_t base = __ldg(bases + g);
        int pos_g = (m4 << 2);       // 0, 4, 8, 12
        int pos_u = 16 | (m4 << 2);  // 16, 20, 24, 28
        const uint8_t* code_ptr = codes + g * 16;
        if (base == 0xFFu) {
            uint32_t raw_idx = *reinterpret_cast<const uint32_t*>(code_ptr);
            const uint8_t* rp = raw + static_cast<int64_t>(raw_idx) * 32;
            gate_sf4 = *reinterpret_cast<const uint32_t*>(rp + pos_g);
            up_sf4   = *reinterpret_cast<const uint32_t*>(rp + pos_u);
            return;
        }
        uint16_t cg = *reinterpret_cast<const uint16_t*>(code_ptr + (pos_g >> 1));
        uint16_t cu = *reinterpret_cast<const uint16_t*>(code_ptr + (pos_u >> 1));
        gate_sf4 = static_cast<uint32_t>(base + (cg & 0xFu))
                 | (static_cast<uint32_t>(base + ((cg >> 4) & 0xFu)) << 8)
                 | (static_cast<uint32_t>(base + ((cg >> 8) & 0xFu)) << 16)
                 | (static_cast<uint32_t>(base + ((cg >> 12) & 0xFu)) << 24);
        up_sf4   = static_cast<uint32_t>(base + (cu & 0xFu))
                 | (static_cast<uint32_t>(base + ((cu >> 4) & 0xFu)) << 8)
                 | (static_cast<uint32_t>(base + ((cu >> 8) & 0xFu)) << 16)
                 | (static_cast<uint32_t>(base + ((cu >> 12) & 0xFu)) << 24);
    } else {
        int64_t expert_stride = static_cast<int64_t>(n_pad) * (k4_total * 4);
        int64_t base_off = static_cast<int64_t>(expert) * expert_stride
                         + static_cast<int64_t>(tile * k4_total + k4) * 512
                         + (m32_pair * 2) * 16 + m4 * 4;
        gate_sf4 = *reinterpret_cast<const uint32_t*>(plain_sf + base_off);
        up_sf4   = *reinterpret_cast<const uint32_t*>(plain_sf + base_off + 16);
    }
}

// ---- Exact 16-element NVFP4 block dot product in half2 (0 rounding error: max partial 288 < 512) ----
// Inputs: 8 bytes (uint2) of packed e2m1x2 activations and 8 bytes (uint2) of packed e2m1x2 weights.
__device__ __forceinline__ float dot16_e2m1(uint2 a8, uint2 w8) {
    __half2 acc = __floats2half2_rn(0.0f, 0.0f);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint8_t ab = static_cast<uint8_t>((a8.x >> (i * 8)) & 0xFFu);
        uint8_t wb = static_cast<uint8_t>((w8.x >> (i * 8)) & 0xFFu);
        acc = __hfma2(ptx_e2m1x2_to_f16x2(ab), ptx_e2m1x2_to_f16x2(wb), acc);
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint8_t ab = static_cast<uint8_t>((a8.y >> (i * 8)) & 0xFFu);
        uint8_t wb = static_cast<uint8_t>((w8.y >> (i * 8)) & 0xFFu);
        acc = __hfma2(ptx_e2m1x2_to_f16x2(ab), ptx_e2m1x2_to_f16x2(wb), acc);
    }
    return __low2float(acc) + __high2float(acc);
}

// ---- Warp & Atomic Utilities ----
__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, offset));
    }
    return v;
}

// Atomic max for non-negative finite floats (IEEE 754 order-preserving on positive ints).
__device__ __forceinline__ void atomic_max_pos_f32(float* addr, float val) {
    int ival = __float_as_int(val);
    atomicMax(reinterpret_cast<int*>(addr), ival);
}

// Check if row r is live according to roce_live table (nullptr -> all rows live).
__device__ __forceinline__ bool row_is_live(const int32_t* __restrict__ live_table, int r) {
    if (live_table == nullptr) return true;
    return __ldg(live_table + 2 + r) != 0;
}

} // namespace mega

// ---- Silicon-Verified SM121 Hardware Tensor Core MMA Primitives (max_err=0.000000 on GB10) ----
namespace mega {

// NVFP4 block-scaled m16n8k64: A[16, 64] e2m1 (row), B[8, 64] e2m1 (row -> col), D[16, 8] fp32.
// Scale factors: sfa holds 4 packed ue4m3 bytes for row (lane>>2) + (lane&1)*8;
//                sfb holds 4 packed ue4m3 bytes for token (lane>>2).
__device__ __forceinline__ void mma_nvfp4_m16n8k64(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3,
    uint32_t sfa, uint32_t sfb)
{
    uint16_t z = 0;
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, "
        "{%14}, {%15, %16}, {%17}, {%18, %19};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3),
          "r"(sfa), "h"(z), "h"(z),
          "r"(sfb), "h"(z), "h"(z));
}

// MXFP8 block-scaled m16n8k32: A[16, 32] e4m3 (row), B[8, 32] e4m3 (row -> col), D[16, 8] fp32.
// Scale factors: low byte of sfa = ue8m0 exponent for row (lane>>2) + (lane&1)*8;
//                low byte of sfb = ue8m0 exponent for token (lane>>2).
__device__ __forceinline__ void mma_mxfp8_m16n8k32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3,
    uint32_t sfa, uint32_t sfb)
{
    uint16_t z = 0;
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, "
        "{%14}, {%15, %16}, {%17}, {%18, %19};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3),
          "r"(sfa), "h"(z), "h"(z),
          "r"(sfb), "h"(z), "h"(z));
}

// BF16 m16n8k16: A[16, 16] bf16 (row), B[8, 16] bf16 (row -> col), D[16, 8] fp32.
__device__ __forceinline__ void mma_bf16_m16n8k16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

// Coalesced 64-byte (4 threads x uint4) load + 4-lane quad transpose:
// Given a 64-byte-aligned row pointer `p`, threads t = (lane & 3) in a 4-thread quad load `uint4` at p + t*16
// (64 contiguous bytes in 1 LDG.E.128), then transpose so every thread t receives:
//   q0 = word[t] of bytes 0..15,  q1 = word[t] of bytes 16..31,
//   q2 = word[t] of bytes 32..47, q3 = word[t] of bytes 48..63.
// Directly produces MMA operands (a0, a2) for two consecutive K-tiles!
__device__ __forceinline__ void load_64b_quad_transpose(
    const void* __restrict__ row_ptr, int lane,
    uint32_t& q0, uint32_t& q1, uint32_t& q2, uint32_t& q3)
{
    int t = lane & 3;
    int quad_base = lane & ~3;
    uint4 v = __ldg(reinterpret_cast<const uint4*>(row_ptr) + t);
    // Shuffle each lane of the quad directly:
    // lane (quad_base + 0) has bytes 0..15 in {v.x, v.y, v.z, v.w} -> thread t wants word t of that lane!
    uint32_t b0_x = __shfl_sync(0xFFFFFFFFu, v.x, quad_base + 0);
    uint32_t b0_y = __shfl_sync(0xFFFFFFFFu, v.y, quad_base + 0);
    uint32_t b0_z = __shfl_sync(0xFFFFFFFFu, v.z, quad_base + 0);
    uint32_t b0_w = __shfl_sync(0xFFFFFFFFu, v.w, quad_base + 0);
    q0 = (t == 0) ? b0_x : ((t == 1) ? b0_y : ((t == 2) ? b0_z : b0_w));

    uint32_t b1_x = __shfl_sync(0xFFFFFFFFu, v.x, quad_base + 1);
    uint32_t b1_y = __shfl_sync(0xFFFFFFFFu, v.y, quad_base + 1);
    uint32_t b1_z = __shfl_sync(0xFFFFFFFFu, v.z, quad_base + 1);
    uint32_t b1_w = __shfl_sync(0xFFFFFFFFu, v.w, quad_base + 1);
    q1 = (t == 0) ? b1_x : ((t == 1) ? b1_y : ((t == 2) ? b1_z : b1_w));

    uint32_t b2_x = __shfl_sync(0xFFFFFFFFu, v.x, quad_base + 2);
    uint32_t b2_y = __shfl_sync(0xFFFFFFFFu, v.y, quad_base + 2);
    uint32_t b2_z = __shfl_sync(0xFFFFFFFFu, v.z, quad_base + 2);
    uint32_t b2_w = __shfl_sync(0xFFFFFFFFu, v.w, quad_base + 2);
    q2 = (t == 0) ? b2_x : ((t == 1) ? b2_y : ((t == 2) ? b2_z : b2_w));

    uint32_t b3_x = __shfl_sync(0xFFFFFFFFu, v.x, quad_base + 3);
    uint32_t b3_y = __shfl_sync(0xFFFFFFFFu, v.y, quad_base + 3);
    uint32_t b3_z = __shfl_sync(0xFFFFFFFFu, v.z, quad_base + 3);
    uint32_t b3_w = __shfl_sync(0xFFFFFFFFu, v.w, quad_base + 3);
    q3 = (t == 0) ? b3_x : ((t == 1) ? b3_y : ((t == 2) ? b3_z : b3_w));
}

} // namespace mega

// ---- Silicon-Verified SM121 Async Global->Shared DMA & ldmatrix Helpers ----
namespace mega {

__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* gmem_ptr) {
    uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(gmem_ptr) : "memory");
}

__device__ __forceinline__ void cp_async_cg_16_pred(void* smem_ptr, const void* gmem_ptr, bool pred) {
    uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    int src_size = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(gmem_ptr), "r"(src_size) : "memory");
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

// Load 16 rows x 32 bytes directly from SMEM into {a0, a1, a2, a3} matching mma_nvfp4_m16n8k64 & mma_mxfp8_m16n8k32.
// Caller passes each lane`s 16-byte-aligned SMEM row pointer:
//   lanes  0..7 : row (lane),      bytes  0..15
//   lanes  8..15: row (lane-8)+8,  bytes  0..15
//   lanes 16..23: row (lane-16),   bytes 16..31
//   lanes 24..31: row (lane-24)+8, bytes 16..31
// Equivalently: mat_row = lane & 15, mat_col16 = lane >> 4.
__device__ __forceinline__ void ldmatrix_x4_b16(
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, const void* smem_ptr)
{
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
        : "r"(addr));
}

} // namespace mega

// ---- Verified b12x RoCEnante Sys-Scope PTX Intrinsics & Cooperative AR Epilogue ----
#include "megakernel_api.h"

namespace mega {

__device__ __forceinline__ void roce_fence_sc_sys() {
    asm volatile("fence.sc.sys;" ::: "memory");
}

__device__ __forceinline__ void roce_fence_sc_gpu() {
    asm volatile("fence.sc.gpu;" ::: "memory");
}

__device__ __forceinline__ uint32_t roce_ld_relaxed_gpu_u32(int64_t addr) {
    uint32_t v;
    asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(addr) : "memory");
    return v;
}

__device__ __forceinline__ uint32_t roce_ld_relaxed_sys_u32(int64_t addr) {
    uint32_t v;
    asm volatile("ld.relaxed.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(addr) : "memory");
    return v;
}

__device__ __forceinline__ uint4 roce_ld_relaxed_sys_v4_u32(int64_t addr) {
    uint4 v;
    asm volatile("ld.relaxed.sys.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(addr) : "memory");
    return v;
}

__device__ __forceinline__ uint4 roce_ld_global_v4_u32(int64_t addr) {
    uint4 v;
    asm volatile("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(addr) : "memory");
    return v;
}

__device__ __forceinline__ void roce_st_global_v4_u32(int64_t addr, uint32_t x, uint32_t y, uint32_t z, uint32_t w) {
    asm volatile("st.global.v4.u32 [%0], {%1, %2, %3, %4};"
                 :: "l"(addr), "r"(x), "r"(y), "r"(z), "r"(w) : "memory");
}

__device__ __forceinline__ void roce_st_relaxed_sys_u32(int64_t addr, uint32_t val) {
    asm volatile("st.relaxed.sys.global.u32 [%0], %1;" :: "l"(addr), "r"(val) : "memory");
}

__device__ __forceinline__ void roce_st_release_gpu_u32(int64_t addr, uint32_t val) {
    asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(addr), "r"(val) : "memory");
}

__device__ __forceinline__ uint32_t roce_spin_until_eq_acquire_sys(int64_t addr, uint32_t expected, uint32_t limit) {
    uint32_t timed_out;
    asm volatile(
        "{\n"
        "  .reg .pred pending, expired;\n"
        "  .reg .b32 seen, polls;\n"
        "  mov.u32 polls, 0;\n"
        "  mov.u32 %0, 0;\n"
        "roce_wait_%=:\n"
        "  ld.acquire.sys.global.u32 seen, [%1];\n"
        "  setp.ne.u32 pending, seen, %2;\n"
        "  @!pending bra roce_done_%=;\n"
        "  add.u32 polls, polls, 1;\n"
        "  setp.ge.u32 expired, polls, %3;\n"
        "  @!expired bra roce_wait_%=;\n"
        "  mov.u32 %0, 1;\n"
        "roce_done_%=:\n"
        "}\n"
        : "=r"(timed_out)
        : "l"(addr), "r"(expected), "r"(limit)
        : "memory");
    return timed_out;
}

// Inline cooperative FP32 RoCE one-shot all-reduce tail.
// Assumes caller has ALREADY written local partial sums into y_fp32 AND staged live packs into send_slot!
// Executes: per-CTA fence.sc.sys -> grid.sync -> Block 0 doorbell -> Block 0 peer-flag spin -> grid.sync
//           -> all-CTA fixed-rank-order FP32 reduction into y_fp32 -> grid.sync -> Block 0 epoch publish.
__device__ __forceinline__ void mega_roce_ar_finish_fp32(
    const MegaRoceArParams& ar,
    float* __restrict__ y_fp32,
    int tokens, int hidden,
    uint32_t poisoned, uint32_t seq, int64_t slot,
    cooperative_groups::grid_group& grid)
{
    const int tid = threadIdx.x;
    const int64_t gtid = static_cast<int64_t>(blockIdx.x) * blockDim.x + tid;
    const int64_t gstride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const int64_t hidden4 = static_cast<int64_t>(hidden) >> 2;
    const int64_t total_vecs = static_cast<int64_t>(tokens) * hidden4;

    // 1. Every CTA flushes its send_slot stores to system scope before Block 0 rings doorbell.
    __syncthreads();
    if (poisoned == 0u && tid == 0) {
        roce_fence_sc_sys();
    }
    grid.sync();

    // 2. Block 0 Thread 0 rings proxy doorbell with live byte count.
    if (poisoned == 0u && blockIdx.x == 0 && tid == 0) {
        uint32_t live_rows = (ar.live_table != nullptr)
            ? roce_ld_relaxed_gpu_u32(reinterpret_cast<int64_t>(ar.live_table))
            : static_cast<uint32_t>(tokens);
        uint32_t live_bytes = live_rows * static_cast<uint32_t>(hidden * sizeof(float));
        roce_st_relaxed_sys_u32(ar.ctrl_base + 4, live_bytes);
        roce_st_relaxed_sys_u32(ar.ctrl_base + 16 + slot * 4, live_bytes);
        roce_fence_sc_sys();
        roce_st_relaxed_sys_u32(ar.ctrl_base, seq);
    }

    // 3. ONLY Block 0 polls the (world_size * rail_count) peer arrival flags (zero C2C flood!).
    if (poisoned == 0u && blockIdx.x == 0 && tid < ar.world_size * ar.rail_count) {
        int peer = tid / ar.rail_count;
        int rail = tid - peer * ar.rail_count;
        if (peer != ar.rank) {
            int64_t flag_addr = ar.flag_base
                + ((static_cast<int64_t>(peer) * ar.slots + slot) * ar.rail_count + rail) * ar.flag_stride;
            uint32_t timed_out = roce_spin_until_eq_acquire_sys(flag_addr, seq, ar.spin_limit);
            if (timed_out != 0u) {
                roce_st_relaxed_sys_u32(ar.ctrl_base + 12, static_cast<uint32_t>(peer));
                roce_st_relaxed_sys_u32(ar.ctrl_base + 24, static_cast<uint32_t>(rail));
                roce_st_relaxed_sys_u32(ar.ctrl_base + 8, seq);
                roce_st_release_gpu_u32(ar.poison_ptr, seq);
            }
        }
    }
    grid.sync();

    // 4. All CTAs reduce live rows in fixed rank order 0..world_size-1 (bit-identical to roce_live!).
    if (poisoned == 0u && roce_ld_relaxed_gpu_u32(ar.poison_ptr) == 0u) {
        const int64_t y_base = reinterpret_cast<int64_t>(y_fp32);
        const int64_t entries_addr = reinterpret_cast<int64_t>(ar.live_table) + 8;
        for (int64_t idx = gtid; idx < total_vecs; idx += gstride) {
            int64_t compact_off;
            if (ar.live_table != nullptr) {
                int tok = static_cast<int>(idx / hidden4);
                uint32_t entry = roce_ld_relaxed_gpu_u32(entries_addr + static_cast<int64_t>(tok) * 4);
                if (entry == 0u) continue; // dead row keeps own local partial sum already in y_fp32
                int64_t c4 = idx - static_cast<int64_t>(tok) * hidden4;
                compact_off = (static_cast<int64_t>(entry - 1u) * hidden4 + c4) * 16;
            } else {
                compact_off = idx * 16;
            }
            int64_t y_off = idx * 16;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            for (int src = 0; src < ar.world_size; ++src) {
                uint4 w;
                if (src == ar.rank) {
                    w = roce_ld_global_v4_u32(y_base + y_off);
                } else {
                    int64_t peer_slot = ar.recv_base
                        + (static_cast<int64_t>(src) * ar.slots + slot) * ar.slot_bytes;
                    w = roce_ld_relaxed_sys_v4_u32(peer_slot + compact_off);
                }
                float f0 = __uint_as_float(w.x), f1 = __uint_as_float(w.y);
                float f2 = __uint_as_float(w.z), f3 = __uint_as_float(w.w);
                if (src == 0) { a0 = f0; a1 = f1; a2 = f2; a3 = f3; }
                else          { a0 += f0; a1 += f1; a2 += f2; a3 += f3; }
            }
            roce_st_global_v4_u32(
                y_base + y_off,
                __float_as_uint(a0), __float_as_uint(a1),
                __float_as_uint(a2), __float_as_uint(a3));
        }
    }

    // 5. Tail sync & epoch publish by Block 0 Thread 0.
    __syncthreads();
    roce_fence_sc_gpu();
    grid.sync();
    if (poisoned == 0u && blockIdx.x == 0 && tid == 0) {
        roce_fence_sc_gpu();
        if (roce_ld_relaxed_sys_u32(ar.ctrl_base + 8) == 0u) {
            roce_st_release_gpu_u32(ar.epoch_ptr, seq);
        }
    }
}

} // namespace mega
