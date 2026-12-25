// SPDX-License-Identifier: MIT
// ncx_hip_gdp_wmma.cuh - Native RDNA3/3.5 (gfx11) Wave32 BF16 WMMA Chunked WY GDP Prefill (C=16, M=48 HH-3).
// Included by ncx_gdp_prefill.cuh (inside ncx::gdppp, HIP only). Opt-in via NCX_GDP_SCAN=4.
//
// Two-kernel coalesced design matching ncx's strided d_fused[T, FUSED_STRIDE=18528] layout:
//   - k_gdp_wmma_wy_prep_c16: 1 WG per (16-tok chunk, head), 128T, 32,000 B LDS, WMMA Gram [K; Q] * K^T,
//     3x3 block inverse of the 48x48 unit-LT system (FP32 diagonal 16x16 inverses + WMMA off-diagonals),
//     WMMA W and U_t, 100% coalesced uint4 stores into GdpWmmaChunk (36,368 B).
//   - k_gdp_wmma_wy_scan_c16: dim3(H, 4) = 96 WGs (16 dv rows/WG), 256T (8 waves), 30,976 B LDS, keeps
//     FP32 ssm_state in 8 VGPRs/thread across all chunks, Split-K Phase A + next-chunk uint4 prefetch.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>

#if defined(__HIP_DEVICE_COMPILE__) && (defined(__GFX11__) || defined(__gfx1100__) || defined(__gfx1101__) || \
    defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || \
    defined(__gfx1152__) || defined(__gfx1153__))
#define NCX_HIP_GFX11_WMMA_DEVICE 1
using wmma_bf16x16 = __bf16 __attribute__((ext_vector_type(16)));
using wmma_f32x8   = float  __attribute__((ext_vector_type(8)));

__device__ __forceinline__ wmma_bf16x16 wmma_load_bf16x16_lds(const uint16_t* p) {
    const uint4 a = *reinterpret_cast<const uint4*>(p);
    const uint4 b = *reinterpret_cast<const uint4*>(p + 8);
    const uint32_t w[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    return __builtin_bit_cast(wmma_bf16x16, w);
}

__device__ __forceinline__ wmma_bf16x16 wmma_load_bf16x16_gmem(const uint16_t* p) {
    const uint4 a = __ldg(reinterpret_cast<const uint4*>(p));
    const uint4 b = __ldg(reinterpret_cast<const uint4*>(p + 8));
    const uint32_t w[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    return __builtin_bit_cast(wmma_bf16x16, w);
}
#endif

__device__ __forceinline__ uint16_t wmma_f32_to_bf16_bits(float x) {
    uint32_t i = __float_as_uint(x);
    return ((i & 0x7FFFFFFFu) > 0x7F800000u)
        ? static_cast<uint16_t>((i >> 16) | 64u)
        : static_cast<uint16_t>((i + ((i >> 16) & 1u) + 0x7FFFu) >> 16);
}

__device__ __forceinline__ float wmma_bf16_bits_to_f32(uint16_t raw) {
    return __uint_as_float(static_cast<uint32_t>(raw) << 16);
}

__device__ __forceinline__ float2 wmma_bf162_to_f32x2(uint32_t pair_bits) {
    return make_float2(
        __uint_as_float((pair_bits & 0xFFFFu) << 16),
        __uint_as_float(pair_bits & 0xFFFF0000u));
}

__device__ __forceinline__ uint32_t wmma_f32x2_to_bf162_bits(float a, float b) {
    return static_cast<uint32_t>(wmma_f32_to_bf16_bits(a)) |
           (static_cast<uint32_t>(wmma_f32_to_bf16_bits(b)) << 16);
}

struct alignas(16) GdpWmmaChunk {
    uint16_t WQ[64][128];         // 16,384 B: rows 0..47 = W, rows 48..63 = Q_dec (4 uint4/T for 256T)
    uint16_t K_dec_t[3][128][16]; // 12,288 B: [kb][dk][kk] (512 B contiguous per WMMA 16x16 tile)
    uint16_t U_t[4][48][16];      //  6,144 B: [dv_blk][r][dv_loc] (1,536 B contiguous per scan WG)
    uint16_t R_out[16][48];       //  1,536 B: causal G[t][j/3] * (Q_hat[t] . K_hat[j])
    float    g_total;             //      4 B: prod_{t=0..tc-1} g_t
    uint32_t pad[3];              //     12 B
}; // 36,368 B (16 B aligned)
static_assert(sizeof(GdpWmmaChunk) == 36368 && (sizeof(GdpWmmaChunk) % 16) == 0,
              "GdpWmmaChunk size/alignment mismatch");

__global__ void __launch_bounds__(128, 2) k_gdp_wmma_wy_prep_c16(
    const __nv_bfloat16* __restrict__ fused,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    GdpWmmaChunk* __restrict__ chunks,
    int t_base, int T, int n_chunks, int H, float decay_lower_bound) {
#if defined(NCX_HIP_GFX11_WMMA_DEVICE)
    const int c       = blockIdx.x;
    const int h       = blockIdx.y;
    const int t0      = t_base + c * 16;
    const int tid     = threadIdx.x;   // 0..127
    const int wid     = tid >> 5;      // 0..3
    const int lane    = tid & 31;
    const int lane_lo = lane & 15;
    const int lane_hi = lane >> 4;

    GdpWmmaChunk& dst = chunks[(size_t)h * (size_t)n_chunks + (size_t)c];

    __shared__ union {
        struct {
            __align__(16) uint16_t K[48][136]; // 13,056 B
            __align__(16) uint16_t Q[16][136]; //  4,352 B
        } kq;
        __align__(16) uint16_t Kt[128][56];    // 14,336 B (transposed -G_from_start * K)
        __align__(16) uint16_t Vt[64][56];     //  7,168 B
    } u_kq;                                    // 17,408 B
    __shared__ union {
        __align__(16) uint16_t R[16][48];      //  1,536 B (Step 2 only, flushed before Step 3)
        __align__(16) uint16_t Tbf[48][56];    //  5,376 B (Step 3..5)
    } u_tbf;                                   //  5,376 B
    __shared__ union {
        struct {
            union {
                float                  D[3][16][17];   // 3,264 B (FP32 diagonal 16x16 blocks)
                __align__(16) uint16_t P_t[3][16][16]; // 1,536 B (BF16 off-diag intermediates)
            } dp;
            __align__(16) uint16_t A_off[3][16][16];   // 1,536 B (0=A10, 1=A20, 2=A21)
            __align__(16) uint16_t I_blk[3][16][16];   // 1,536 B (I0, I1, I2 row-major)
            __align__(16) uint16_t It_blk[3][16][16];  // 1,536 B (I0^T, I1^T, I2^T col-major)
        } inv;                                         // 7,872 B
        __align__(16) uint16_t w_tile[16][128];        // 4,096 B
        __align__(16) uint16_t u_tile[4][16][16];      // 2,048 B
    } u_work;                                          // 7,872 B
    __shared__ float s_g[16][17];                      // 1,088 B
    __shared__ float s_graw[16];                       //    64 B
    __shared__ float s_beta[48];                       //   192 B
    // Total LDS = 32,000 B (31.25 KiB <= 32 KiB -> 2 WGs/CU)

    const float neg_exp_a = -expf(A_log[h]);
    const float dt_b      = dt_bias[h];

    // Step 1: Load & L2-normalize K (48x128), Q (16x128), g[0..15], beta[0..47] from strided d_fused
    for (int i = wid; i < 48; i += 4) {
        const int tl = i / 3;
        const int u  = i - tl * 3;
        const int t  = t0 + tl;
        float4 kv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (t < T) {
            const __nv_bfloat16* row = fused + (size_t)t * FUSED_STRIDE;
            const float4 raw_k = ld_bf16x4(row + K_OFF + (h * 3 + u) * 128 + lane * 4);
            const float kinv = rsqrtf(wsum32(raw_k.x * raw_k.x + raw_k.y * raw_k.y +
                                             raw_k.z * raw_k.z + raw_k.w * raw_k.w) + 1e-6f);
            kv = make_float4(raw_k.x * kinv, raw_k.y * kinv, raw_k.z * kinv, raw_k.w * kinv);
            if (lane == 0) {
                s_beta[i] = sigmoid_f(bf2f_u(row[B_OFF + h * 3 + u]));
                if (u == 0) {
                    const float d_in = bf2f_u(row[D_OFF + h]) + dt_b;
                    s_graw[tl] = expf(fmaxf(neg_exp_a * softplus_f(d_in), decay_lower_bound));
                }
            }
        } else if (lane == 0) {
            s_beta[i] = 0.0f;
            if (u == 0) s_graw[tl] = 1.0f;
        }
        *reinterpret_cast<uint2*>(&u_kq.kq.K[i][lane * 4]) = make_uint2(
            wmma_f32x2_to_bf162_bits(kv.x, kv.y),
            wmma_f32x2_to_bf162_bits(kv.z, kv.w));
    }
    const float q_scale = rsqrtf(128.0f);
    for (int t_loc = wid; t_loc < 16; t_loc += 4) {
        const int t = t0 + t_loc;
        float4 qv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (t < T) {
            const __nv_bfloat16* row = fused + (size_t)t * FUSED_STRIDE;
            const float4 raw_q = ld_bf16x4(row + Q_OFF + h * 128 + lane * 4);
            const float qinv = rsqrtf(wsum32(raw_q.x * raw_q.x + raw_q.y * raw_q.y +
                                             raw_q.z * raw_q.z + raw_q.w * raw_q.w) + 1e-6f) * q_scale;
            qv = make_float4(raw_q.x * qinv, raw_q.y * qinv, raw_q.z * qinv, raw_q.w * qinv);
        }
        *reinterpret_cast<uint2*>(&u_kq.kq.Q[t_loc][lane * 4]) = make_uint2(
            wmma_f32x2_to_bf162_bits(qv.x, qv.y),
            wmma_f32x2_to_bf162_bits(qv.z, qv.w));
    }
    __syncthreads();

    if (tid < 16) {
        float f = 1.0f;
        for (int j = tid; j >= 0; --j) {
            s_g[tid][j + 1] = f;
            f *= s_graw[j];
        }
        s_g[tid][0] = f;
    }
    __syncthreads();

    if (tid == 0) dst.g_total = s_g[15][0];

    // Write Q_dec = G_from_start * Q_hat into dst.WQ[48..63][0..127] via coalesced uint4 stores
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int q_idx = j * 128 + tid;
        const int t_loc = q_idx >> 4;
        const int col   = (q_idx & 15) * 8;
        const float gs  = s_g[t_loc][0];
        const uint4 qp  = *reinterpret_cast<const uint4*>(&u_kq.kq.Q[t_loc][col]);
        const float2 q0 = wmma_bf162_to_f32x2(qp.x);
        const float2 q1 = wmma_bf162_to_f32x2(qp.y);
        const float2 q2 = wmma_bf162_to_f32x2(qp.z);
        const float2 q3 = wmma_bf162_to_f32x2(qp.w);
        *reinterpret_cast<uint4*>(&dst.WQ[48 + t_loc][col]) = make_uint4(
            wmma_f32x2_to_bf162_bits(q0.x * gs, q0.y * gs),
            wmma_f32x2_to_bf162_bits(q1.x * gs, q1.y * gs),
            wmma_f32x2_to_bf162_bits(q2.x * gs, q2.y * gs),
            wmma_f32x2_to_bf162_bits(q3.x * gs, q3.y * gs));
    }

    // Step 2: WMMA Gram [K; Q] * K^T -> 3 FP32 diag blocks D[3][16][17], 3 BF16 off-diag A_off[3][16][16], R[16][48]
    {
        wmma_f32x8 c0 = {0, 0, 0, 0, 0, 0, 0, 0};
        wmma_f32x8 c1 = {0, 0, 0, 0, 0, 0, 0, 0};
        wmma_f32x8 c2 = {0, 0, 0, 0, 0, 0, 0, 0};
        const uint16_t* a_row = (wid < 3) ? &u_kq.kq.K[wid * 16 + lane_lo][0] : &u_kq.kq.Q[lane_lo][0];
        #pragma unroll
        for (int ks = 0; ks < 128; ks += 16) {
            const wmma_bf16x16 a  = wmma_load_bf16x16_lds(a_row + ks);
            const wmma_bf16x16 b0 = wmma_load_bf16x16_lds(&u_kq.kq.K[lane_lo][ks]);
            const wmma_bf16x16 b1 = wmma_load_bf16x16_lds(&u_kq.kq.K[16 + lane_lo][ks]);
            const wmma_bf16x16 b2 = wmma_load_bf16x16_lds(&u_kq.kq.K[32 + lane_lo][ks]);
            c0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b0, c0);
            c1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b1, c1);
            c2 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b2, c2);
        }
        if (wid == 0) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int rl = 2 * i + lane_hi;
                u_work.inv.dp.D[0][rl][lane_lo] = (lane_lo == rl) ? 1.0f
                    : ((lane_lo < rl) ? (s_beta[rl] * c0[i] * s_g[rl / 3][lane_lo / 3 + 1]) : 0.0f);
            }
        } else if (wid == 1) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int rl  = 2 * i + lane_hi;
                const int row = 16 + rl;
                const int tr  = row / 3;
                const float br = s_beta[row];
                u_work.inv.A_off[0][rl][lane_lo] = wmma_f32_to_bf16_bits(br * c0[i] * s_g[tr][lane_lo / 3 + 1]);
                u_work.inv.dp.D[1][rl][lane_lo]  = (lane_lo == rl) ? 1.0f
                    : ((lane_lo < rl) ? (br * c1[i] * s_g[tr][(16 + lane_lo) / 3 + 1]) : 0.0f);
            }
        } else if (wid == 2) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int rl  = 2 * i + lane_hi;
                const int row = 32 + rl;
                const int tr  = row / 3;
                const float br = s_beta[row];
                u_work.inv.A_off[1][rl][lane_lo] = wmma_f32_to_bf16_bits(br * c0[i] * s_g[tr][lane_lo / 3 + 1]);
                u_work.inv.A_off[2][rl][lane_lo] = wmma_f32_to_bf16_bits(br * c1[i] * s_g[tr][(16 + lane_lo) / 3 + 1]);
                u_work.inv.dp.D[2][rl][lane_lo]  = (lane_lo == rl) ? 1.0f
                    : ((lane_lo < rl) ? (br * c2[i] * s_g[tr][(32 + lane_lo) / 3 + 1]) : 0.0f);
            }
        } else {
            const int col0 = lane_lo;
            const int col1 = 16 + lane_lo;
            const int col2 = 32 + lane_lo;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int tl = 2 * i + lane_hi;
                u_tbf.R[tl][col0] = ((col0 / 3) <= tl) ? wmma_f32_to_bf16_bits(s_g[tl][col0 / 3 + 1] * c0[i]) : 0u;
                u_tbf.R[tl][col1] = ((col1 / 3) <= tl) ? wmma_f32_to_bf16_bits(s_g[tl][col1 / 3 + 1] * c1[i]) : 0u;
                u_tbf.R[tl][col2] = ((col2 / 3) <= tl) ? wmma_f32_to_bf16_bits(s_g[tl][col2 / 3 + 1] * c2[i]) : 0u;
            }
        }
    }
    __syncthreads();

    // Flush u_tbf.R[16][48] -> dst.R_out[16][48] (coalesced uint4 stores), freeing u_tbf for Tbf
    if (tid < 96) {
        const int rr = tid / 6;
        const int cc = (tid % 6) * 8;
        *reinterpret_cast<uint4*>(&dst.R_out[rr][cc]) = *reinterpret_cast<const uint4*>(&u_tbf.R[rr][cc]);
    }

    // Transpose K[48][128] once: emit coalesced dst.K_dec_t[3][128][16] + build LDS u_kq.Kt[128][56] for Step 4
    {
        uint32_t k_neg[24];
        #pragma unroll
        for (int kb = 0; kb < 3; ++kb) {
            uint32_t k_dec[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int k0 = kb * 16 + j * 2;
                const int k1 = k0 + 1;
                const float f0 = wmma_bf16_bits_to_f32(u_kq.kq.K[k0][tid]);
                const float f1 = wmma_bf16_bits_to_f32(u_kq.kq.K[k1][tid]);
                k_dec[j]          = wmma_f32x2_to_bf162_bits(f0 * s_g[15][k0 / 3 + 1], f1 * s_g[15][k1 / 3 + 1]);
                k_neg[kb * 8 + j] = wmma_f32x2_to_bf162_bits(f0 * (-s_g[k0 / 3][0]),   f1 * (-s_g[k1 / 3][0]));
            }
            *reinterpret_cast<uint4*>(&dst.K_dec_t[kb][tid][0]) = make_uint4(k_dec[0], k_dec[1], k_dec[2], k_dec[3]);
            *reinterpret_cast<uint4*>(&dst.K_dec_t[kb][tid][8]) = make_uint4(k_dec[4], k_dec[5], k_dec[6], k_dec[7]);
        }
        __syncthreads();
        #pragma unroll
        for (int kb = 0; kb < 3; ++kb) {
            *reinterpret_cast<uint4*>(&u_kq.Kt[tid][kb * 16])     = make_uint4(k_neg[kb * 8 + 0], k_neg[kb * 8 + 1], k_neg[kb * 8 + 2], k_neg[kb * 8 + 3]);
            *reinterpret_cast<uint4*>(&u_kq.Kt[tid][kb * 16 + 8]) = make_uint4(k_neg[kb * 8 + 4], k_neg[kb * 8 + 5], k_neg[kb * 8 + 6], k_neg[kb * 8 + 7]);
        }
    }
    __syncthreads();

    // Step 3: 3x3 Block Inverse of 48x48 unit-LT matrix (3 barriers total):
    //   3a) wid 0..2 invert diagonal 16x16 blocks D0, D1, D2 in FP32 registers;
    //       wid 3 zeroes the 3 strictly-upper 16x16 blocks of Tbf in parallel.
    if (wid < 3) {
        if (lane < 16) {
            float inv[16];
            #pragma unroll
            for (int r = 0; r < 16; ++r) inv[r] = (r == lane) ? 1.0f : 0.0f;
            for (int r = 1; r < 16; ++r) {
                if (lane < r) {
                    float sum = 0.0f;
                    for (int kk = 0; kk < r; ++kk) {
                        sum = fmaf(u_work.inv.dp.D[wid][r][kk], inv[kk], sum);
                    }
                    inv[r] = -sum;
                }
            }
            const int base = wid * 16;
            const float bc = s_beta[base + lane];
            #pragma unroll
            for (int r = 0; r < 16; ++r) {
                const uint16_t b_raw = wmma_f32_to_bf16_bits(inv[r]);
                u_work.inv.I_blk[wid][r][lane]   = b_raw;
                u_work.inv.It_blk[wid][lane][r]  = b_raw;
                u_tbf.Tbf[base + r][base + lane] = wmma_f32_to_bf16_bits(inv[r] * bc);
            }
        }
    } else {
        const int r0 = lane >> 1;
        const int c0 = (lane & 1) * 8;
        *reinterpret_cast<uint4*>(&u_tbf.Tbf[r0][16 + c0])      = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&u_tbf.Tbf[r0][32 + c0])      = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&u_tbf.Tbf[16 + r0][32 + c0]) = make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();

    //   3b) WMMA off-diagonal blocks: L10 = -I1*A10*I0, L21 = -I2*A21*I1, L20 = -I2*(A20*I0 + A21*L10)
    wmma_f32x8 p20 = {0, 0, 0, 0, 0, 0, 0, 0};
    if (wid == 0) {
        wmma_f32x8 p10 = {0, 0, 0, 0, 0, 0, 0, 0};
        p10 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
            wmma_load_bf16x16_lds(&u_work.inv.A_off[0][lane_lo][0]),
            wmma_load_bf16x16_lds(&u_work.inv.It_blk[0][lane_lo][0]), p10);
        #pragma unroll
        for (int i = 0; i < 8; ++i) u_work.inv.dp.P_t[0][lane_lo][2 * i + lane_hi] = wmma_f32_to_bf16_bits(p10[i]);
    } else if (wid == 1) {
        wmma_f32x8 p21 = {0, 0, 0, 0, 0, 0, 0, 0};
        p21 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
            wmma_load_bf16x16_lds(&u_work.inv.A_off[2][lane_lo][0]),
            wmma_load_bf16x16_lds(&u_work.inv.It_blk[1][lane_lo][0]), p21);
        #pragma unroll
        for (int i = 0; i < 8; ++i) u_work.inv.dp.P_t[1][lane_lo][2 * i + lane_hi] = wmma_f32_to_bf16_bits(p21[i]);
    } else if (wid == 2) {
        p20 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
            wmma_load_bf16x16_lds(&u_work.inv.A_off[1][lane_lo][0]),
            wmma_load_bf16x16_lds(&u_work.inv.It_blk[0][lane_lo][0]), p20);
    }
    __syncthreads();

    if (wid == 0) {
        wmma_f32x8 l10 = {0, 0, 0, 0, 0, 0, 0, 0};
        l10 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
            wmma_load_bf16x16_lds(&u_work.inv.I_blk[1][lane_lo][0]),
            wmma_load_bf16x16_lds(&u_work.inv.dp.P_t[0][lane_lo][0]), l10);
        const float bc = -s_beta[lane_lo];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int rl = 2 * i + lane_hi;
            u_work.inv.dp.P_t[2][lane_lo][rl] = wmma_f32_to_bf16_bits(-l10[i]);
            u_tbf.Tbf[16 + rl][lane_lo]       = wmma_f32_to_bf16_bits(l10[i] * bc);
        }
    } else if (wid == 1) {
        wmma_f32x8 l21 = {0, 0, 0, 0, 0, 0, 0, 0};
        l21 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
            wmma_load_bf16x16_lds(&u_work.inv.I_blk[2][lane_lo][0]),
            wmma_load_bf16x16_lds(&u_work.inv.dp.P_t[1][lane_lo][0]), l21);
        const float bc = -s_beta[16 + lane_lo];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            u_tbf.Tbf[32 + 2 * i + lane_hi][16 + lane_lo] = wmma_f32_to_bf16_bits(l21[i] * bc);
        }
    }
    __syncthreads();

    if (wid == 2) {
        p20 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
            wmma_load_bf16x16_lds(&u_work.inv.A_off[2][lane_lo][0]),
            wmma_load_bf16x16_lds(&u_work.inv.dp.P_t[2][lane_lo][0]), p20);
        #pragma unroll
        for (int i = 0; i < 8; ++i) u_work.inv.dp.P_t[0][lane_lo][2 * i + lane_hi] = wmma_f32_to_bf16_bits(p20[i]);
        __syncwarp();
        wmma_f32x8 l20 = {0, 0, 0, 0, 0, 0, 0, 0};
        l20 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
            wmma_load_bf16x16_lds(&u_work.inv.I_blk[2][lane_lo][0]),
            wmma_load_bf16x16_lds(&u_work.inv.dp.P_t[0][lane_lo][0]), l20);
        const float bc = -s_beta[lane_lo];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            u_tbf.Tbf[32 + 2 * i + lane_hi][lane_lo] = wmma_f32_to_bf16_bits(l20[i] * bc);
        }
    }
    __syncthreads();

    // Step 4: WMMA W = T_beta * (-G_from_start * K) -> coalesced uint4 stores into dst.WQ[0..47][0..127]
    {
        const int n0 = wid * 32;
        for (int mb = 0; mb < 3; ++mb) {
            const int m0 = mb * 16;
            wmma_f32x8 w0 = {0, 0, 0, 0, 0, 0, 0, 0};
            wmma_f32x8 w1 = {0, 0, 0, 0, 0, 0, 0, 0};
            #pragma unroll
            for (int kb = 0; kb < 3; ++kb) {
                const int k0 = kb * 16;
                const wmma_bf16x16 a  = wmma_load_bf16x16_lds(&u_tbf.Tbf[m0 + lane_lo][k0]);
                const wmma_bf16x16 b0 = wmma_load_bf16x16_lds(&u_kq.Kt[n0 + lane_lo][k0]);
                const wmma_bf16x16 b1 = wmma_load_bf16x16_lds(&u_kq.Kt[n0 + 16 + lane_lo][k0]);
                w0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b0, w0);
                w1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b1, w1);
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int r_loc = 2 * i + lane_hi;
                u_work.w_tile[r_loc][n0 + lane_lo]      = wmma_f32_to_bf16_bits(w0[i]);
                u_work.w_tile[r_loc][n0 + 16 + lane_lo] = wmma_f32_to_bf16_bits(w1[i]);
            }
            __syncthreads();
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int idx   = j * 128 + tid;
                const int r_loc = idx >> 4;
                const int col   = (idx & 15) * 8;
                *reinterpret_cast<uint4*>(&dst.WQ[m0 + r_loc][col]) =
                    *reinterpret_cast<const uint4*>(&u_work.w_tile[r_loc][col]);
            }
            __syncthreads();
        }
    }

    // Step 5: Vectorized uint4 load of V[48][64] from strided d_fused transposed into u_kq.Vt[64][56], then WMMA U_t[4][48][16]
    {
        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            const int q_idx = j * 128 + tid; // 0..383
            const int i     = q_idx >> 3;    // 0..47
            const int dv0   = (q_idx & 7) * 8;
            const int tl    = i / 3;
            const int u     = i - tl * 3;
            const int t     = t0 + tl;
            uint4 vp = make_uint4(0u, 0u, 0u, 0u);
            if (t < T) {
                const __nv_bfloat16* row = fused + (size_t)t * FUSED_STRIDE;
                vp = __ldg(reinterpret_cast<const uint4*>(row + V_OFF + (h * 3 + u) * 64 + dv0));
            }
            u_kq.Vt[dv0 + 0][i] = static_cast<uint16_t>(vp.x & 0xFFFFu);
            u_kq.Vt[dv0 + 1][i] = static_cast<uint16_t>(vp.x >> 16);
            u_kq.Vt[dv0 + 2][i] = static_cast<uint16_t>(vp.y & 0xFFFFu);
            u_kq.Vt[dv0 + 3][i] = static_cast<uint16_t>(vp.y >> 16);
            u_kq.Vt[dv0 + 4][i] = static_cast<uint16_t>(vp.z & 0xFFFFu);
            u_kq.Vt[dv0 + 5][i] = static_cast<uint16_t>(vp.z >> 16);
            u_kq.Vt[dv0 + 6][i] = static_cast<uint16_t>(vp.w & 0xFFFFu);
            u_kq.Vt[dv0 + 7][i] = static_cast<uint16_t>(vp.w >> 16);
        }
    }
    __syncthreads();

    {
        const int dv0 = wid * 16;
        for (int mb = 0; mb < 3; ++mb) {
            const int m0 = mb * 16;
            wmma_f32x8 u0 = {0, 0, 0, 0, 0, 0, 0, 0};
            #pragma unroll
            for (int kb = 0; kb < 3; ++kb) {
                const int k0 = kb * 16;
                const wmma_bf16x16 a = wmma_load_bf16x16_lds(&u_tbf.Tbf[m0 + lane_lo][k0]);
                const wmma_bf16x16 b = wmma_load_bf16x16_lds(&u_kq.Vt[dv0 + lane_lo][k0]);
                u0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, u0);
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int r_loc = 2 * i + lane_hi;
                u_work.u_tile[wid][r_loc][lane_lo] = wmma_f32_to_bf16_bits(u0[i]);
            }
            __syncthreads();
            const int dvb = tid >> 5;
            const int rem = tid & 31;
            const int rl  = rem >> 1;
            const int cl  = (rem & 1) * 8;
            *reinterpret_cast<uint4*>(&dst.U_t[dvb][m0 + rl][cl]) =
                *reinterpret_cast<const uint4*>(&u_work.u_tile[dvb][rl][cl]);
            __syncthreads();
        }
    }
#else
    (void)fused; (void)A_log; (void)dt_bias; (void)chunks;
    (void)t_base; (void)T; (void)n_chunks; (void)H; (void)decay_lower_bound;
#endif
}

__global__ void __launch_bounds__(256, 2) k_gdp_wmma_wy_scan_c16(
    const GdpWmmaChunk* __restrict__ chunks,
    float* __restrict__ ssm_state,
    __nv_bfloat16* __restrict__ out,
    int t_base, int T, int n_chunks, int H) {
#if defined(NCX_HIP_GFX11_WMMA_DEVICE)
    if (n_chunks <= 0) return;
    const int h       = blockIdx.x;
    const int dv_blk  = blockIdx.y;
    const int dv0     = dv_blk * 16;
    const int tid     = threadIdx.x;   // 0..255
    const int wid     = tid >> 5;      // 0..7 -> dk = wid*16 + 0..15
    const int wid_m   = wid & 3;       // 0..2 = W tiles, 3 = Q_dec
    const int wid_k   = wid >> 2;      // 0 = ks 0..63, 1 = ks 64..127
    const int lane    = tid & 31;
    const int lane_lo = lane & 15;
    const int lane_hi = lane >> 4;

    __shared__ __align__(16) uint16_t s_Sbf[16][136];    //  4,352 B
    __shared__ __align__(16) uint16_t s_WQ[64][136];     // 17,408 B
    __shared__ __align__(16) uint16_t s_Ueff_t[16][56];  //  1,792 B
    __shared__ __align__(16) uint16_t s_R_out[16][56];   //  1,792 B
    __shared__ __align__(16) uint16_t s_U_loc[48][16];   //  1,536 B
    __shared__ float                  s_part[4][16][16]; //  4,096 B -> Total 30,976 B (<32 KiB)

    float* st_head = ssm_state + (size_t)h * 64 * 128;
    wmma_f32x8 s0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int dv = dv0 + 2 * i + lane_hi;
        s0[i] = st_head[(size_t)dv * 128 + wid * 16 + lane_lo];
    }

    const GdpWmmaChunk* h_chunks = chunks + (size_t)h * (size_t)n_chunks;

    // Prologue: coalesced uint4 prefetch of chunk 0's WQ (16 KiB), U_t[dv_blk] (1.5 KiB), R_out (1.5 KiB)
    uint4 pf_wq[4];
    uint4 pf_ur = make_uint4(0u, 0u, 0u, 0u);
    {
        const GdpWmmaChunk& c0 = h_chunks[0];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int q_idx = j * 256 + tid;
            pf_wq[j] = __ldg(reinterpret_cast<const uint4*>(&c0.WQ[q_idx >> 4][(q_idx & 15) * 8]));
        }
        if (tid < 96) {
            pf_ur = __ldg(reinterpret_cast<const uint4*>(&c0.U_t[dv_blk][tid >> 1][(tid & 1) * 8]));
        } else if (tid < 192) {
            const int rt = tid - 96;
            pf_ur = __ldg(reinterpret_cast<const uint4*>(&c0.R_out[rt / 6][(rt % 6) * 8]));
        }
    }

    for (int c = 0; c < n_chunks; ++c) {
        const GdpWmmaChunk& ch = h_chunks[c];
        // Materialize s_Sbf + prefetched WQ, U_loc, R_out into LDS
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            s_Sbf[2 * i + lane_hi][wid * 16 + lane_lo] = wmma_f32_to_bf16_bits(s0[i]);
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int q_idx = j * 256 + tid;
            *reinterpret_cast<uint4*>(&s_WQ[q_idx >> 4][(q_idx & 15) * 8]) = pf_wq[j];
        }
        if (tid < 96) {
            *reinterpret_cast<uint4*>(&s_U_loc[tid >> 1][(tid & 1) * 8]) = pf_ur;
        } else if (tid < 192) {
            const int rt = tid - 96;
            *reinterpret_cast<uint4*>(&s_R_out[rt / 6][(rt % 6) * 8]) = pf_ur;
        }
        __syncthreads();

        // Phase A: Split-K WMMA (4 WMMAs/wave, 100% from LDS)
        wmma_f32x8 acc = {0, 0, 0, 0, 0, 0, 0, 0};
        const int k_start = wid_k * 64;
        #pragma unroll
        for (int ks = 0; ks < 64; ks += 16) {
            const wmma_bf16x16 a = wmma_load_bf16x16_lds(&s_WQ[wid_m * 16 + lane_lo][k_start + ks]);
            const wmma_bf16x16 b = wmma_load_bf16x16_lds(&s_Sbf[lane_lo][k_start + ks]);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, acc);
        }
        if (wid_k == 1) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                s_part[wid_m][2 * i + lane_hi][lane_lo] = acc[i];
            }
        }
        // Issue coalesced global prefetch for next chunk c+1 so it overlaps with Phase B
        if (c + 1 < n_chunks) {
            const GdpWmmaChunk& cn = h_chunks[c + 1];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int q_idx = j * 256 + tid;
                pf_wq[j] = __ldg(reinterpret_cast<const uint4*>(&cn.WQ[q_idx >> 4][(q_idx & 15) * 8]));
            }
            if (tid < 96) {
                pf_ur = __ldg(reinterpret_cast<const uint4*>(&cn.U_t[dv_blk][tid >> 1][(tid & 1) * 8]));
            } else if (tid < 192) {
                const int rt = tid - 96;
                pf_ur = __ldg(reinterpret_cast<const uint4*>(&cn.R_out[rt / 6][(rt % 6) * 8]));
            }
        }
        __syncthreads();

        // Combine Split-K partials on wid_k == 0 -> s_Ueff_t (wid_m < 3) or Y_state in acc (wid_m == 3)
        if (wid_k == 0) {
            if (wid_m < 3) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int r_loc = 2 * i + lane_hi;
                    const int r     = wid_m * 16 + r_loc;
                    const float tot = acc[i] + s_part[wid_m][r_loc][lane_lo]
                                    + wmma_bf16_bits_to_f32(s_U_loc[r][lane_lo]);
                    s_Ueff_t[lane_lo][r] = wmma_f32_to_bf16_bits(tot);
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    acc[i] += s_part[3][2 * i + lane_hi][lane_lo];
                }
            }
        }
        __syncthreads();

        // Phase B: wid == 3 completes Y = Y_state + R_out * U_eff -> out; all 8 waves update FP32 s0 (3 WMMAs/wave)
        if (wid == 3) {
            #pragma unroll
            for (int kb = 0; kb < 3; ++kb) {
                const wmma_bf16x16 ra = wmma_load_bf16x16_lds(&s_R_out[lane_lo][kb * 16]);
                const wmma_bf16x16 ub = wmma_load_bf16x16_lds(&s_Ueff_t[lane_lo][kb * 16]);
                acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(ra, ub, acc);
            }
            const int t0 = t_base + c * 16;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int t = t0 + 2 * i + lane_hi;
                if (t < T) {
                    out[((size_t)t * H + h) * 64 + dv0 + lane_lo] = f2bf_u(acc[i]);
                }
            }
        }

        const float gt = ch.g_total;
        #pragma unroll
        for (int i = 0; i < 8; ++i) s0[i] *= gt;
        #pragma unroll
        for (int kb = 0; kb < 3; ++kb) {
            const wmma_bf16x16 ut = wmma_load_bf16x16_lds(&s_Ueff_t[lane_lo][kb * 16]);
            const wmma_bf16x16 k0 = wmma_load_bf16x16_gmem(&ch.K_dec_t[kb][wid * 16 + lane_lo][0]);
            s0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(ut, k0, s0);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int dv = dv0 + 2 * i + lane_hi;
        st_head[(size_t)dv * 128 + wid * 16 + lane_lo] = s0[i];
    }
#else
    (void)chunks; (void)ssm_state; (void)out;
    (void)t_base; (void)T; (void)n_chunks; (void)H;
#endif
}

static void*  g_hip_gdp_wy_ws[16]       = {};
static size_t g_hip_gdp_wy_ws_bytes[16] = {};

static bool launch_gdp_wmma_wy_hip(
    const __nv_bfloat16* d_fused, const float* A_log, const float* dt_bias,
    float* ssm, __nv_bfloat16* d_o,
    void* wy_ws, size_t wy_ws_bytes,
    int dev, int T, int H, float decay_lower_bound, cudaStream_t st) {
    if (T <= 0 || H <= 0) return false;
    const size_t per_ch_all_h = (size_t)H * sizeof(GdpWmmaChunk);
    static const int max_slice_chunks = []() {
        const char* s = std::getenv("NCX_GDP_WMMA_SUBT");
        if (!s || !s[0]) return 32; // 32 chunks = 512 tokens (~27.9 MiB for H=24, fits in 96 MiB L3)
        const int tok = std::atoi(s);
        return std::clamp((tok + 15) / 16, 2, 128);
    }();

    void* ws_ptr = nullptr;
    size_t ws_cap = 0;
    if (wy_ws && wy_ws_bytes >= 2u * per_ch_all_h) {
        ws_ptr = wy_ws;
        ws_cap = wy_ws_bytes;
    } else {
        const int d = dev & 15;
        const size_t want_bytes = (size_t)max_slice_chunks * per_ch_all_h;
        if (!g_hip_gdp_wy_ws[d] || g_hip_gdp_wy_ws_bytes[d] < want_bytes) {
            // Never call cudaMalloc/cudaFree during HIP graph stream capture (#11047).
            cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
            if (cudaStreamIsCapturing(st, &cap_st) == cudaSuccess && cap_st != cudaStreamCaptureStatusNone) {
                return false;
            }
            if (g_hip_gdp_wy_ws[d]) {
                (void)cudaFree(g_hip_gdp_wy_ws[d]);
                g_hip_gdp_wy_ws[d] = nullptr;
                g_hip_gdp_wy_ws_bytes[d] = 0;
            }
            if (cudaMalloc(&g_hip_gdp_wy_ws[d], want_bytes) != cudaSuccess) {
                g_hip_gdp_wy_ws[d] = nullptr;
                g_hip_gdp_wy_ws_bytes[d] = 0;
                return false;
            }
            g_hip_gdp_wy_ws_bytes[d] = want_bytes;
        }
        ws_ptr = g_hip_gdp_wy_ws[d];
        ws_cap = g_hip_gdp_wy_ws_bytes[d];
    }

    const int max_sub_ch = std::min(max_slice_chunks, (int)(ws_cap / per_ch_all_h));
    if (max_sub_ch < 1) return false;
    GdpWmmaChunk* chunks = static_cast<GdpWmmaChunk*>(ws_ptr);
    const int n_chunks = (T + 15) / 16;
    for (int ch0 = 0; ch0 < n_chunks; ch0 += max_sub_ch) {
        const int sc = std::min(max_sub_ch, n_chunks - ch0);
        const int t_base = ch0 * 16;
        k_gdp_wmma_wy_prep_c16<<<dim3(sc, H), 128, 0, st>>>(
            d_fused, A_log, dt_bias, chunks, t_base, T, sc, H, decay_lower_bound);
        k_gdp_wmma_wy_scan_c16<<<dim3(H, 4), 256, 0, st>>>(
            chunks, ssm, d_o, t_base, T, sc, H);
    }
    return true;
}
