// src/kernels/cuda/moe_sh9_q4.cuh - Clean-room MIT 9th-route Q8_0 shared expert folded into q4_lite MoE (N=2048, FF=512, T<=8).
//
// MIT License
// Copyright (c) 2026 Strata contributors
//
// Folds the layer's Q8_0 shared expert (ffn_gate_shexp, ffn_up_shexp, ffn_down_shexp; 40/40 layers on Qwen4-35B-A3B
// UD-Q4_K_XL) into the routed MoE's two PDL launches at blockIdx.y == 0 (Wave 1, zero tail straggler):
//   - Eliminates 4 low-occupancy shared-expert kernel launches (gate 32 CTAs, up 32 CTAs, swiglu_q8_1 16 CTAs,
//     down 128 CTAs) + 1 redundant native_quantize_q8_1 + 2 sh_cs_ cross-stream event syncs per layer (= 200 launches
//     + 80 stream forks/joins per verify step).
//   - Uses __launch_bounds__(512, 2) with early return on blockIdx.y == 0 so Split<8> and Split<TG>/<TD> live ranges
//     are 100% disjoint -> REG <= 64, STACK: 0, full 2 CTAs/SM (340 CTAs = 32 warps/SM) identical to base!
//   - Routed experts (blockIdx.y = 1..ng) execute identical Split<TG>/Split<TD> arithmetic (0-ULP bitwise exact to
//     native_gu_fused_kernel<TG, 512> + native_down_lds_kernel<TD, 512>).
//   - Shared expert (blockIdx.y == 0) reproduces native_small_mmvq_kernel<Q80Block, 8> / native_mmvq_multi_kernel
//     (exact 4-warp FP32 tree + non-FMA partial adds), native_swiglu_quantize_q8_1_kernel (__fdividef + div.full.f32
//     Q8_1), and down (2-half non-FMA __fadd_rn): 0-ULP bitwise identical (memcmp == 0) to shared_expert_multi!
#pragma once

#if defined(STRATA_Q4_OPT) && STRATA_EXP_LAYOUTS && !defined(__HIPCC__)

namespace {

// Match native_mmvq.cu (--use_fast_math) div.full.f32 without changing iq_kernels.cu's IEEE division for routed experts.
__device__ __forceinline__ float sh9_fast_div(float a, float b) {
#if defined(__CUDA_ARCH__)
    float r;
    asm("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
#else
    return a / b;
#endif
}

__device__ __forceinline__ int8_t sh9_q8_1_quant_fast(float xi, float d, float amax) {
    if (amax == 0.0f) return 0;
    const float q = roundf(sh9_fast_div(xi, d));
    return (int8_t) (q > 127.0f ? 127.0f : q < -127.0f ? -127.0f : q);
}

// Launch 1: GU + SwiGLU + Q8_1 with 9th-route Q8_0 shared expert at blockIdx.y == 0.
// Split-out parameters (no unused sh_down/sh_out) keep live register pressure <= 64 with STACK: 0!
template<int TG>
__global__ void __launch_bounds__(512, 2) native_gu_fused_sh9_kernel(const unsigned long long* grp_ptr_,
                                                                     const int32_t* grp_start_,
                                                                     const int32_t* n_groups_,
                                                                     const int32_t* ent_tok_,
                                                                     const block_q8_1* xq_,
                                                                     NativeExpertLayout L,
                                                                     block_q8_1* hq_,
                                                                     const uint8_t* sh_gate_,
                                                                     const uint8_t* sh_up_,
                                                                     block_q8_1* sh_hq_,
                                                                     int sh_ntok) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 750)
    pdl_wait();
    pdl_trigger();   // REVIEW-NV S4: wait before trigger
    const block_q8_1* STRATA_PDL_RESTRICT xq = xq_;

    constexpr int NT = 512;
    constexpr int kWarps = NT / 32;   // 16
    constexpr int xb = 64;            // 2048 / 32
    constexpr int hb = 16;            //  512 / 32
    __shared__ float res[LDS_NT][64];
    extern __shared__ int sx_raw[];
    const block_q8_1* sx = reinterpret_cast<const block_q8_1*>(sx_raw);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;

    if (blockIdx.y == 0) {
        // 9th-route Q8_0 shared expert (Wave 1 at t=0, early return so Split<8> & Split<TG> live ranges stay disjoint!)
        using F8 = Fmt<8>;
        constexpr int nb8 = 2048 / F8::qk;                       // 64
        constexpr size_t row_bytes8 = nb8 * sizeof(block_q8_0);  // 2176 B
        const uint8_t* STRATA_PDL_RESTRICT w_gate = sh_gate_;
        const uint8_t* STRATA_PDL_RESTRICT w_up = sh_up_;
        block_q8_1* __restrict__ sh_hq = sh_hq_;
        const int r0 = (int) blockIdx.x * 32;
        const int kbx_base = lane >> 2;   // 0..7
        const int iqs = 2 * (lane & 3);   // 0, 2, 4, 6
        for (int c0 = 0; c0 < sh_ntok; c0 += LDS_NT) {
            const int cn = min(LDS_NT, sh_ntok - c0);
            __syncthreads();
            {
                const int* src = reinterpret_cast<const int*>(xq + (size_t) c0 * xb);
                const int total_ints = cn * xb * 9;
                for (int i = tid; i < total_ints; i += NT) sx_raw[i] = src[i];
            }
            __syncthreads();
            for (int p = 0; p < 2; ++p) {
                const int i0 = p * (2 * kWarps) + warp;
                const int i1 = i0 + kWarps;
                const uint8_t* w0 = (i0 < 32 ? w_gate : w_up) + (size_t) (r0 + (i0 & 31)) * row_bytes8;
                const uint8_t* w1 = (i1 < 32 ? w_gate : w_up) + (size_t) (r0 + (i1 & 31)) * row_bytes8;
                auto pass = [&](auto ntc) {
                    constexpr int NTC = decltype(ntc)::value;
                    float s0[NTC], s1[NTC];
#pragma unroll
                    for (int j = 0; j < NTC; ++j) { s0[j] = 0.0f; s1[j] = 0.0f; }
                    // Exact 4-warp tree of native_small_mmvq_kernel<Q80Block, 8, false> / native_mmvq_multi_kernel:
                    // warp w computes t = (0 + dot(8*w + g)) + dot(8*w + g + 32), then warp 0 sums t0+t1+t2+t3 via FADD.
                    // Sequential w0 then w1 keeps live registers minimal (REG <= 64, STACK: 0 -> full 2 CTAs/SM).
                    for (int w = 0; w < 4; ++w) {
                        const int kbx0 = 8 * w + kbx_base;
                        const int kbx1 = kbx0 + 32;
                        {
                            float t[NTC];
                            const auto rw0a = Split<8>::template load<false>(w0, kbx0, iqs, nullptr);
#pragma unroll
                            for (int j = 0; j < NTC; ++j)
                                t[j] = __fadd_rn(0.0f, Split<8>::apply(rw0a, sx + (size_t) j * xb + kbx0, iqs));
                            const auto rw0b = Split<8>::template load<false>(w0, kbx1, iqs, nullptr);
#pragma unroll
                            for (int j = 0; j < NTC; ++j) {
                                t[j] += Split<8>::apply(rw0b, sx + (size_t) j * xb + kbx1, iqs);
                                s0[j] = (w == 0) ? t[j] : __fadd_rn(s0[j], t[j]);
                            }
                        }
                        {
                            float t[NTC];
                            const auto rw1a = Split<8>::template load<false>(w1, kbx0, iqs, nullptr);
#pragma unroll
                            for (int j = 0; j < NTC; ++j)
                                t[j] = __fadd_rn(0.0f, Split<8>::apply(rw1a, sx + (size_t) j * xb + kbx0, iqs));
                            const auto rw1b = Split<8>::template load<false>(w1, kbx1, iqs, nullptr);
#pragma unroll
                            for (int j = 0; j < NTC; ++j) {
                                t[j] += Split<8>::apply(rw1b, sx + (size_t) j * xb + kbx1, iqs);
                                s1[j] = (w == 0) ? t[j] : __fadd_rn(s1[j], t[j]);
                            }
                        }
                    }
#pragma unroll
                    for (int j = 0; j < NTC; ++j) {
                        const float a = warp_sum(s0[j]);
                        const float b = warp_sum(s1[j]);
                        if (lane == 0) { res[j][i0] = a; res[j][i1] = b; }
                    }
                };
                if constexpr (ROUTED_NT == 8) {
                    switch (cn) {
                        case 1: pass(std::integral_constant<int, 1>{}); break;
                        case 2: pass(std::integral_constant<int, 2>{}); break;
                        case 3: pass(std::integral_constant<int, 3>{}); break;
                        case 4: pass(std::integral_constant<int, 4>{}); break;
                        case 5: pass(std::integral_constant<int, 5>{}); break;
                        case 6: pass(std::integral_constant<int, 6>{}); break;
                        case 7: pass(std::integral_constant<int, 7>{}); break;
                        default: pass(std::integral_constant<int, 8>{}); break;
                    }
                } else {
                    switch (cn) {
                        case 1: pass(std::integral_constant<int, 1>{}); break;
                        case 2: pass(std::integral_constant<int, 2>{}); break;
                        case 3: pass(std::integral_constant<int, 3>{}); break;
                        default: pass(std::integral_constant<int, 4>{}); break;
                    }
                }
            }
            __syncthreads();
            if (warp < cn) {
                // Exact native_swiglu_quantize_q8_1_kernel (--use_fast_math) arithmetic: 0-ULP bitwise identical.
                const float gg = res[warp][lane];
                const float uu = res[warp][32 + lane];
                const float xi = __fmul_rn(__fdividef(gg, __fadd_rn(1.0f, __expf(-gg))), uu);
                float amax = fabsf(xi), sum = xi;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
                    sum += __shfl_xor_sync(0xffffffffu, sum, o);
                }
                const float d = q8_1_finite(sh9_fast_div(amax, 127.0f));
                const int8_t q = sh9_q8_1_quant_fast(xi, d, amax);
                block_q8_1* y = sh_hq + (size_t) (c0 + warp) * hb + blockIdx.x;
                y->qs[lane] = q;
                if (lane == 0) y->ds = q8_1_ds(d, sum);
            }
        }
        return;
    }

    // Routed experts: blockIdx.y == 1..ng (100% identical arithmetic to native_gu_fused_kernel<TG, 512>)
    const unsigned long long* STRATA_PDL_RESTRICT grp_ptr = grp_ptr_;
    const int32_t* STRATA_PDL_RESTRICT grp_start = grp_start_;
    const int32_t* STRATA_PDL_RESTRICT n_groups = n_groups_;
    const int32_t* STRATA_PDL_RESTRICT ent_tok = ent_tok_;
    block_q8_1* __restrict__ hq = hq_;
    const int g = (int) blockIdx.y - 1;
    if (g >= *n_groups) return;
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    if (e0 >= e1) return;
    using F = Fmt<TG>;
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
    const int nb = 2048 / F::qk;
    const int n_items = nb * F::ipb;
    const int r0 = (int) blockIdx.x * 32;
    auto wrow = [&](int i) -> const uint8_t* {
        return blob + (i < 32 ? (size_t) 0 : L.up_off) + (size_t) (r0 + (i & 31)) * L.gu_row;
    };
    for (int c0 = e0; c0 < e1; c0 += ROUTED_NT) {
        const int cn = min(ROUTED_NT, e1 - c0);
        __syncthreads();
        for (int j = 0; j < cn; ++j) {
            const int* src = reinterpret_cast<const int*>(xq + (size_t) ent_tok[c0 + j] * xb);
            for (int i = tid; i < xb * 9; i += NT) sx_raw[j * xb * 9 + i] = src[i];
        }
        __syncthreads();
        for (int p = 0; p < 2; ++p) {
            const int i0 = p * (2 * kWarps) + warp;
            const int i1 = i0 + kWarps;
            const uint8_t* w0 = wrow(i0);
            const uint8_t* w1 = wrow(i1);
            auto pass = [&](auto ntc) {
                constexpr int NTC = decltype(ntc)::value;
                float s0[NTC], s1[NTC];
#pragma unroll
                for (int j = 0; j < NTC; ++j) { s0[j] = 0.0f; s1[j] = 0.0f; }
                for (int k = lane; k < n_items; k += 32) {
                    const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
                    {
                        const auto rw0 = Split<TG>::template load<false>(w0, kbx, iqs, nullptr);
#pragma unroll
                        for (int j = 0; j < NTC; ++j) {
                            const block_q8_1* xk = sx + (size_t) j * xb + kbx * (F::qk / 32);
                            s0[j] += Split<TG>::apply(rw0, xk, iqs);
                        }
                    }
                    {
                        const auto rw1 = Split<TG>::template load<false>(w1, kbx, iqs, nullptr);
#pragma unroll
                        for (int j = 0; j < NTC; ++j) {
                            const block_q8_1* xk = sx + (size_t) j * xb + kbx * (F::qk / 32);
                            s1[j] += Split<TG>::apply(rw1, xk, iqs);
                        }
                    }
                }
#pragma unroll
                for (int j = 0; j < NTC; ++j) {
                    const float a = warp_sum(s0[j]);
                    const float b = warp_sum(s1[j]);
                    if (lane == 0) { res[j][i0] = a; res[j][i1] = b; }
                }
            };
            if constexpr (ROUTED_NT == 8) {
                switch (cn) {
                    case 1: pass(std::integral_constant<int, 1>{}); break;
                    case 2: pass(std::integral_constant<int, 2>{}); break;
                    case 3: pass(std::integral_constant<int, 3>{}); break;
                    case 4: pass(std::integral_constant<int, 4>{}); break;
                    case 5: pass(std::integral_constant<int, 5>{}); break;
                    case 6: pass(std::integral_constant<int, 6>{}); break;
                    case 7: pass(std::integral_constant<int, 7>{}); break;
                    default: pass(std::integral_constant<int, 8>{}); break;
                }
            } else {
                switch (cn) {
                    case 1: pass(std::integral_constant<int, 1>{}); break;
                    case 2: pass(std::integral_constant<int, 2>{}); break;
                    case 3: pass(std::integral_constant<int, 3>{}); break;
                    default: pass(std::integral_constant<int, 4>{}); break;
                }
            }
        }
        __syncthreads();
        if (warp < cn) {
            const float gg = res[warp][lane];
            const float uu = res[warp][32 + lane];
            const float xi = __fmul_rn(gg / (1.0f + __expf(-gg)), uu);
            float amax = fabsf(xi), sum = xi;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
                sum += __shfl_xor_sync(0xffffffffu, sum, o);
            }
            const float d = q8_1_finite(amax / 127.0f);
            const int8_t q = q8_1_quant(xi, d, amax);
            block_q8_1* y = hq + (size_t) (c0 + warp) * hb + blockIdx.x;
            y->qs[lane] = q;
            if (lane == 0) y->ds = q8_1_ds(d, sum);
        }
    }
#endif
}

// Launch 2: Down projection with 9th-route Q8_0 shared expert at blockIdx.y == 0.
template<int TD>
__global__ void __launch_bounds__(512, 2) native_down_lds_sh9_kernel(const unsigned long long* grp_ptr_,
                                                                     const int32_t* grp_start_,
                                                                     const int32_t* n_groups_,
                                                                     const int32_t* ent_dst_,
                                                                     const block_q8_1* hq_,
                                                                     NativeExpertLayout L,
                                                                     float* out_,
                                                                     const uint8_t* sh_down_,
                                                                     const block_q8_1* sh_hq_,
                                                                     float* sh_out_,
                                                                     int sh_ntok) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 750)
    pdl_wait();
    pdl_trigger();   // REVIEW-NV S4: wait before trigger
    const unsigned long long* STRATA_PDL_RESTRICT grp_ptr = grp_ptr_;
    const int32_t* STRATA_PDL_RESTRICT grp_start = grp_start_;
    const int32_t* STRATA_PDL_RESTRICT n_groups = n_groups_;
    const int32_t* STRATA_PDL_RESTRICT ent_dst = ent_dst_;
    const block_q8_1* STRATA_PDL_RESTRICT hq = hq_;
    float* __restrict__ out = out_;

    constexpr int NT = 512;
    constexpr int kWarps = NT / 32;   // 16
    constexpr int hb = 16;            // 512 / 32
    extern __shared__ int sh_raw[];
    const block_q8_1* s_hq = reinterpret_cast<const block_q8_1*>(sh_raw);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;

    if (blockIdx.y == 0) {
        using F8 = Fmt<8>;
        constexpr int nb8 = 512 / F8::qk;                        // 16
        constexpr size_t row_bytes8 = nb8 * sizeof(block_q8_0);  // 544 B
        const uint8_t* STRATA_PDL_RESTRICT w_down = sh_down_;
        const block_q8_1* STRATA_PDL_RESTRICT sh_hq = sh_hq_;
        float* __restrict__ sh_out = sh_out_;
        const int kbx0 = lane >> 2;       // 0..7  (warp 0 in native_small_mmvq_kernel)
        const int kbx1 = kbx0 + 8;        // 8..15 (warp 1 in native_small_mmvq_kernel)
        const int iqs = 2 * (lane & 3);   // 0, 2, 4, 6
        for (int c0 = 0; c0 < sh_ntok; c0 += LDS_NT) {
            const int cn = min(LDS_NT, sh_ntok - c0);
            __syncthreads();
            {
                const int* src = reinterpret_cast<const int*>(sh_hq + (size_t) c0 * hb);
                const int total_ints = cn * hb * 9;
                for (int i = tid; i < total_ints; i += NT) sh_raw[i] = src[i];
            }
            __syncthreads();
            for (int p = 0; p < 2; ++p) {
                const int r0 = blockIdx.x * 64 + p * (2 * kWarps) + warp;
                const int r1 = r0 + kWarps;
                const uint8_t* w0 = w_down + (size_t) r0 * row_bytes8;
                const uint8_t* w1 = w_down + (size_t) r1 * row_bytes8;
                auto pass = [&](auto ntc) {
                    constexpr int NTC = decltype(ntc)::value;
                    float s0[NTC], s1[NTC];
                    // Exact 2-warp tree of native_small_mmvq_kernel<Q80Block, 8, true> / native_mmvq_multi_kernel:
                    // warp 0 computes dot(g), warp 1 computes dot(g+8), warp 0 combines via non-FMA __fadd_rn!
                    {
                        const auto rw0 = Split<8>::template load<false>(w0, kbx0, iqs, nullptr);
                        const auto rw1 = Split<8>::template load<false>(w1, kbx0, iqs, nullptr);
#pragma unroll
                        for (int j = 0; j < NTC; ++j) {
                            const block_q8_1* xk = s_hq + (size_t) j * hb + kbx0;
                            s0[j] = __fadd_rn(0.0f, Split<8>::apply(rw0, xk, iqs));
                            s1[j] = __fadd_rn(0.0f, Split<8>::apply(rw1, xk, iqs));
                        }
                    }
                    {
                        const auto rw0 = Split<8>::template load<false>(w0, kbx1, iqs, nullptr);
                        const auto rw1 = Split<8>::template load<false>(w1, kbx1, iqs, nullptr);
#pragma unroll
                        for (int j = 0; j < NTC; ++j) {
                            const block_q8_1* xk = s_hq + (size_t) j * hb + kbx1;
                            const float p0 = __fadd_rn(0.0f, Split<8>::apply(rw0, xk, iqs));
                            const float p1 = __fadd_rn(0.0f, Split<8>::apply(rw1, xk, iqs));
                            s0[j] = __fadd_rn(s0[j], p0);
                            s1[j] = __fadd_rn(s1[j], p1);
                        }
                    }
#pragma unroll
                    for (int j = 0; j < NTC; ++j) {
                        const float a = warp_sum(s0[j]);
                        const float b = warp_sum(s1[j]);
                        if (lane == 0) {
                            sh_out[(size_t) (c0 + j) * 2048 + r0] = a;
                            sh_out[(size_t) (c0 + j) * 2048 + r1] = b;
                        }
                    }
                };
                if constexpr (ROUTED_NT == 8) {
                    switch (cn) {
                        case 1: pass(std::integral_constant<int, 1>{}); break;
                        case 2: pass(std::integral_constant<int, 2>{}); break;
                        case 3: pass(std::integral_constant<int, 3>{}); break;
                        case 4: pass(std::integral_constant<int, 4>{}); break;
                        case 5: pass(std::integral_constant<int, 5>{}); break;
                        case 6: pass(std::integral_constant<int, 6>{}); break;
                        case 7: pass(std::integral_constant<int, 7>{}); break;
                        default: pass(std::integral_constant<int, 8>{}); break;
                    }
                } else {
                    switch (cn) {
                        case 1: pass(std::integral_constant<int, 1>{}); break;
                        case 2: pass(std::integral_constant<int, 2>{}); break;
                        case 3: pass(std::integral_constant<int, 3>{}); break;
                        default: pass(std::integral_constant<int, 4>{}); break;
                    }
                }
            }
        }
        return;
    }

    // Routed experts: blockIdx.y == 1..ng (100% identical arithmetic to native_down_lds_kernel<TD, 512>)
    const int g = (int) blockIdx.y - 1;
    if (g >= *n_groups) return;
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    if (e0 >= e1) return;
    using F = Fmt<TD>;
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
    const int nb = 512 / F::qk;
    const int n_items = nb * F::ipb;
    for (int c0 = e0; c0 < e1; c0 += ROUTED_NT) {
        const int cn = min(ROUTED_NT, e1 - c0);
        __syncthreads();
        {
            const int* src = reinterpret_cast<const int*>(hq + (size_t) c0 * hb);
            const int total_ints = cn * hb * 9;
            for (int i = tid; i < total_ints; i += NT) sh_raw[i] = src[i];
        }
        __syncthreads();
        for (int p = 0; p < 2; ++p) {
            const int r0 = blockIdx.x * 64 + p * (2 * kWarps) + warp;
            const int r1 = r0 + kWarps;
            const uint8_t* w0 = blob + L.down_off + (size_t) r0 * L.d_row;
            const uint8_t* w1 = blob + L.down_off + (size_t) r1 * L.d_row;
            auto pass = [&](auto ntc) {
                constexpr int NTC = decltype(ntc)::value;
                float s0[NTC], s1[NTC];
#pragma unroll
                for (int j = 0; j < NTC; ++j) { s0[j] = 0.0f; s1[j] = 0.0f; }
                for (int k = lane; k < n_items; k += 32) {
                    const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
                    const auto rw0 = Split<TD>::template load<false>(w0, kbx, iqs, nullptr);
                    const auto rw1 = Split<TD>::template load<false>(w1, kbx, iqs, nullptr);
#pragma unroll
                    for (int j = 0; j < NTC; ++j) {
                        const block_q8_1* xk = s_hq + (size_t) j * hb + kbx * (F::qk / 32);
                        s0[j] += Split<TD>::apply(rw0, xk, iqs);
                        s1[j] += Split<TD>::apply(rw1, xk, iqs);
                    }
                }
#pragma unroll
                for (int j = 0; j < NTC; ++j) {
                    const float a = warp_sum(s0[j]);
                    const float b = warp_sum(s1[j]);
                    if (lane == 0) {
                        const size_t dst = (size_t) ent_dst[c0 + j] * 2048;
                        out[dst + r0] = a;
                        out[dst + r1] = b;
                    }
                }
            };
            if constexpr (ROUTED_NT == 8) {
                switch (cn) {
                    case 1: pass(std::integral_constant<int, 1>{}); break;
                    case 2: pass(std::integral_constant<int, 2>{}); break;
                    case 3: pass(std::integral_constant<int, 3>{}); break;
                    case 4: pass(std::integral_constant<int, 4>{}); break;
                    case 5: pass(std::integral_constant<int, 5>{}); break;
                    case 6: pass(std::integral_constant<int, 6>{}); break;
                    case 7: pass(std::integral_constant<int, 7>{}); break;
                    default: pass(std::integral_constant<int, 8>{}); break;
                }
            } else {
                switch (cn) {
                    case 1: pass(std::integral_constant<int, 1>{}); break;
                    case 2: pass(std::integral_constant<int, 2>{}); break;
                    case 3: pass(std::integral_constant<int, 3>{}); break;
                    default: pass(std::integral_constant<int, 4>{}); break;
                }
            }
        }
    }
#endif
}

inline bool moe_sh9_type_ok(int ty) {
    return ty == 12 || ty == 13
#ifdef STRATA_Q6K_EXPERTS
        || ty == 14
#endif
        || ty == 8;
}

inline bool moe_sh9_kqp_type_ok(int ty) {
    return moe_sh9_type_ok(ty) || ty == 10 || ty == 11 || ty == 42;
}

inline bool moe_sh9_iq_type_ok(int ty) {
    return ty == 18 || ty == 21 || ty == 22 || ty == 23;
}

template<int TY, int NT>
__device__ __forceinline__ void sh9_stage_iq_grid(uint32_t* sgrid, int tid) {
    if constexpr (TY == 18) {
        if (tid < 256) sgrid[tid] = iq3xxs_grid[tid];
        stage_iq3xxs_masks(sgrid, tid, NT);
    } else if constexpr (TY == 21) {
        for (int i = tid; i < 512; i += NT) sgrid[i] = iq3s_grid[i];
        if (tid < 256) {
            sgrid[512 + tid] = (uint32_t) nib_mask((uint32_t) tid);
            sgrid[768 + tid] = (uint32_t) nib_mask((uint32_t) tid >> 4);
        }
    } else if constexpr (TY == 22) {
        stage_iq2_split<1024>(sgrid, iq2s_grid, tid, NT);
    } else {
        (void) sgrid;
        (void) tid;
    }
}

// Opt-in IQ3_S(21) / IQ3_XXS(18) / IQ2_S(22) / IQ4_XS(23) NT=512 GU kernel (STRATA_IQ3_SH9=1).
// WITH_SH9=true folds the Q8_0 shared expert into blockIdx.y == 0 (0-ULP memcmp == 0 vs shared_expert_multi).
// WITH_SH9=false accelerates routed-only layers (0-ULP memcmp == 0 vs native_gu_fused_kernel<TG, 256>).
// Uses __launch_bounds__(512) and disjoint rw0/rw1 scopes -> STACK:0 LOCAL:0 on sm_86 and sm_120.
template<int TG, bool WITH_SH9>
__global__ void __launch_bounds__(512) native_gu_fused_iq_sh9_kernel(const unsigned long long* grp_ptr_,
                                                                     const int32_t* grp_start_,
                                                                     const int32_t* n_groups_,
                                                                     const int32_t* ent_tok_,
                                                                     const block_q8_1* xq_,
                                                                     NativeExpertLayout L,
                                                                     block_q8_1* hq_,
                                                                     const uint8_t* sh_gate_,
                                                                     const uint8_t* sh_up_,
                                                                     block_q8_1* sh_hq_,
                                                                     int sh_ntok) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 750)
    pdl_wait();
    pdl_trigger();   // REVIEW-NV S4: wait before trigger
    const block_q8_1* STRATA_PDL_RESTRICT xq = xq_;

    constexpr int NT = 512;
    constexpr int kWarps = NT / 32;   // 16
    constexpr int xb = 64;            // 2048 / 32
    constexpr int hb = 16;            //  512 / 32
    constexpr bool kStageSplit = (TG == 18 || TG == 21 || TG == 22);
    constexpr int kGridN = (TG == 22) ? 2048 : (TG == 21) ? 1024 : (TG == 18) ? 512 : 1;
    __shared__ uint32_t sgrid[kGridN];
    __shared__ float res[LDS_NT][64];
    extern __shared__ int sx_raw[];
    const block_q8_1* sx = reinterpret_cast<const block_q8_1*>(sx_raw);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;

    if constexpr (WITH_SH9) {
        if (blockIdx.y == 0) {
            using F8 = Fmt<8>;
            constexpr int nb8 = 2048 / F8::qk;                       // 64
            constexpr size_t row_bytes8 = nb8 * sizeof(block_q8_0);  // 2176 B
            const uint8_t* STRATA_PDL_RESTRICT w_gate = sh_gate_;
            const uint8_t* STRATA_PDL_RESTRICT w_up = sh_up_;
            block_q8_1* __restrict__ sh_hq = sh_hq_;
            const int r0 = (int) blockIdx.x * 32;
            const int kbx_base = lane >> 2;   // 0..7
            const int iqs = 2 * (lane & 3);   // 0, 2, 4, 6
            for (int c0 = 0; c0 < sh_ntok; c0 += LDS_NT) {
                const int cn = min(LDS_NT, sh_ntok - c0);
                __syncthreads();
                {
                    const int* src = reinterpret_cast<const int*>(xq + (size_t) c0 * xb);
                    const int total_ints = cn * xb * 9;
                    for (int i = tid; i < total_ints; i += NT) sx_raw[i] = src[i];
                }
                __syncthreads();
                for (int p = 0; p < 2; ++p) {
                    const int i0 = p * (2 * kWarps) + warp;
                    const int i1 = i0 + kWarps;
                    const uint8_t* w0 = (i0 < 32 ? w_gate : w_up) + (size_t) (r0 + (i0 & 31)) * row_bytes8;
                    const uint8_t* w1 = (i1 < 32 ? w_gate : w_up) + (size_t) (r0 + (i1 & 31)) * row_bytes8;
                    auto pass = [&](auto ntc) {
                        constexpr int NTC = decltype(ntc)::value;
                        float s0[NTC], s1[NTC];
#pragma unroll
                        for (int j = 0; j < NTC; ++j) { s0[j] = 0.0f; s1[j] = 0.0f; }
                        for (int w = 0; w < 4; ++w) {
                            const int kbx0 = 8 * w + kbx_base;
                            const int kbx1 = kbx0 + 32;
                            {
                                float t[NTC];
                                const auto rw0a = Split<8>::template load<false>(w0, kbx0, iqs, nullptr);
#pragma unroll
                                for (int j = 0; j < NTC; ++j)
                                    t[j] = __fadd_rn(0.0f, Split<8>::apply(rw0a, sx + (size_t) j * xb + kbx0, iqs));
                                const auto rw0b = Split<8>::template load<false>(w0, kbx1, iqs, nullptr);
#pragma unroll
                                for (int j = 0; j < NTC; ++j) {
                                    t[j] += Split<8>::apply(rw0b, sx + (size_t) j * xb + kbx1, iqs);
                                    s0[j] = (w == 0) ? t[j] : __fadd_rn(s0[j], t[j]);
                                }
                            }
                            {
                                float t[NTC];
                                const auto rw1a = Split<8>::template load<false>(w1, kbx0, iqs, nullptr);
#pragma unroll
                                for (int j = 0; j < NTC; ++j)
                                    t[j] = __fadd_rn(0.0f, Split<8>::apply(rw1a, sx + (size_t) j * xb + kbx0, iqs));
                                const auto rw1b = Split<8>::template load<false>(w1, kbx1, iqs, nullptr);
#pragma unroll
                                for (int j = 0; j < NTC; ++j) {
                                    t[j] += Split<8>::apply(rw1b, sx + (size_t) j * xb + kbx1, iqs);
                                    s1[j] = (w == 0) ? t[j] : __fadd_rn(s1[j], t[j]);
                                }
                            }
                        }
#pragma unroll
                        for (int j = 0; j < NTC; ++j) {
                            const float a = warp_sum(s0[j]);
                            const float b = warp_sum(s1[j]);
                            if (lane == 0) { res[j][i0] = a; res[j][i1] = b; }
                        }
                    };
                    switch (cn) {
                        case 1: pass(std::integral_constant<int, 1>{}); break;
                        case 2: pass(std::integral_constant<int, 2>{}); break;
                        case 3: pass(std::integral_constant<int, 3>{}); break;
                        default: pass(std::integral_constant<int, 4>{}); break;
                    }
                }
                __syncthreads();
                if (warp < cn) {
                    const float gg = res[warp][lane];
                    const float uu = res[warp][32 + lane];
                    const float xi = __fmul_rn(__fdividef(gg, __fadd_rn(1.0f, __expf(-gg))), uu);
                    float amax = fabsf(xi), sum = xi;
#pragma unroll
                    for (int o = 16; o > 0; o >>= 1) {
                        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
                        sum += __shfl_xor_sync(0xffffffffu, sum, o);
                    }
                    const float d = q8_1_finite(sh9_fast_div(amax, 127.0f));
                    const int8_t q = sh9_q8_1_quant_fast(xi, d, amax);
                    block_q8_1* y = sh_hq + (size_t) (c0 + warp) * hb + blockIdx.x;
                    y->qs[lane] = q;
                    if (lane == 0) y->ds = q8_1_ds(d, sum);
                }
            }
            return;
        }
    } else {
        (void) sh_gate_;
        (void) sh_up_;
        (void) sh_hq_;
        (void) sh_ntok;
    }

    const unsigned long long* STRATA_PDL_RESTRICT grp_ptr = grp_ptr_;
    const int32_t* STRATA_PDL_RESTRICT grp_start = grp_start_;
    const int32_t* STRATA_PDL_RESTRICT n_groups = n_groups_;
    const int32_t* STRATA_PDL_RESTRICT ent_tok = ent_tok_;
    block_q8_1* __restrict__ hq = hq_;
    const int g = WITH_SH9 ? ((int) blockIdx.y - 1) : (int) blockIdx.y;
    if (g >= *n_groups) return;
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    if (e0 >= e1) return;

    sh9_stage_iq_grid<TG, NT>(sgrid, tid);
    const uint32_t* sg_ptr = kStageSplit ? (const uint32_t*) sgrid : nullptr;

    using F = Fmt<TG>;
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
    constexpr int nb = 2048 / F::qk;       // 8
    constexpr int n_items = nb * F::ipb;   // 64
    const int r0 = (int) blockIdx.x * 32;
    auto wrow = [&](int i) -> const uint8_t* {
        return blob + (i < 32 ? (size_t) 0 : L.up_off) + (size_t) (r0 + (i & 31)) * L.gu_row;
    };
    for (int c0 = e0; c0 < e1; c0 += LDS_NT) {
        const int cn = min(LDS_NT, e1 - c0);
        __syncthreads();
        for (int j = 0; j < cn; ++j) {
            const int* src = reinterpret_cast<const int*>(xq + (size_t) ent_tok[c0 + j] * xb);
            for (int i = tid; i < xb * 9; i += NT) sx_raw[j * xb * 9 + i] = src[i];
        }
        __syncthreads();
        for (int p = 0; p < 2; ++p) {
            const int i0 = p * (2 * kWarps) + warp;
            const int i1 = i0 + kWarps;
            const uint8_t* w0 = wrow(i0);
            const uint8_t* w1 = wrow(i1);
            auto pass = [&](auto ntc) {
                constexpr int NTC = decltype(ntc)::value;
                float s0[NTC], s1[NTC];
#pragma unroll
                for (int j = 0; j < NTC; ++j) { s0[j] = 0.0f; s1[j] = 0.0f; }
                for (int k = lane; k < n_items; k += 32) {
                    const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
                    {
                        const auto rw0 = Split<TG>::template load<kStageSplit>(w0, kbx, iqs, sg_ptr);
#pragma unroll
                        for (int j = 0; j < NTC; ++j) {
                            const block_q8_1* xk = sx + (size_t) j * xb + kbx * (F::qk / 32);
                            s0[j] += Split<TG>::apply(rw0, xk, iqs);
                        }
                    }
                    {
                        const auto rw1 = Split<TG>::template load<kStageSplit>(w1, kbx, iqs, sg_ptr);
#pragma unroll
                        for (int j = 0; j < NTC; ++j) {
                            const block_q8_1* xk = sx + (size_t) j * xb + kbx * (F::qk / 32);
                            s1[j] += Split<TG>::apply(rw1, xk, iqs);
                        }
                    }
                }
#pragma unroll
                for (int j = 0; j < NTC; ++j) {
                    const float a = warp_sum(s0[j]);
                    const float b = warp_sum(s1[j]);
                    if (lane == 0) { res[j][i0] = a; res[j][i1] = b; }
                }
            };
            switch (cn) {
                case 1: pass(std::integral_constant<int, 1>{}); break;
                case 2: pass(std::integral_constant<int, 2>{}); break;
                case 3: pass(std::integral_constant<int, 3>{}); break;
                default: pass(std::integral_constant<int, 4>{}); break;
            }
        }
        __syncthreads();
        if (warp < cn) {
            const float gg = res[warp][lane];
            const float uu = res[warp][32 + lane];
            const float xi = __fmul_rn(gg / (1.0f + __expf(-gg)), uu);
            float amax = fabsf(xi), sum = xi;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
                sum += __shfl_xor_sync(0xffffffffu, sum, o);
            }
            const float d = q8_1_finite(amax / 127.0f);
            const int8_t q = q8_1_quant(xi, d, amax);
            block_q8_1* y = hq + (size_t) (c0 + warp) * hb + blockIdx.x;
            y->qs[lane] = q;
            if (lane == 0) y->ds = q8_1_ds(d, sum);
        }
    }
#else
    (void) grp_ptr_; (void) grp_start_; (void) n_groups_; (void) ent_tok_; (void) xq_;
    (void) L; (void) hq_; (void) sh_gate_; (void) sh_up_; (void) sh_hq_; (void) sh_ntok;
#endif
}

// Opt-in IQ3_S(21) / IQ3_XXS(18) / IQ2_S(22) / IQ4_XS(23) NT=512 8-lane sub-warp Down kernel (STRATA_IQ3_SH9=1).
// 64 rows/CTA in 1 pass (64 sub-warps x 8 lanes = 512 threads, 100% active lanes on n_items=16).
// Uses __fadd_rn across k=slane and k=slane+8 to prevent FMA contraction, matching native_down_lds_kernel's
// use_sub16 (o=8 shuffle FADD) to 0-ULP memcmp == 0!
template<int TD, bool WITH_SH9>
__global__ void __launch_bounds__(512) native_down_lds_iq_sh9_kernel(const unsigned long long* grp_ptr_,
                                                                     const int32_t* grp_start_,
                                                                     const int32_t* n_groups_,
                                                                     const int32_t* ent_dst_,
                                                                     const block_q8_1* hq_,
                                                                     NativeExpertLayout L,
                                                                     float* out_,
                                                                     const uint8_t* sh_down_,
                                                                     const block_q8_1* sh_hq_,
                                                                     float* sh_out_,
                                                                     int sh_ntok) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 750)
    pdl_wait();
    pdl_trigger();   // REVIEW-NV S4: wait before trigger
    const unsigned long long* STRATA_PDL_RESTRICT grp_ptr = grp_ptr_;
    const int32_t* STRATA_PDL_RESTRICT grp_start = grp_start_;
    const int32_t* STRATA_PDL_RESTRICT n_groups = n_groups_;
    const int32_t* STRATA_PDL_RESTRICT ent_dst = ent_dst_;
    const block_q8_1* STRATA_PDL_RESTRICT hq = hq_;
    float* __restrict__ out = out_;

    constexpr int NT = 512;
    constexpr int kWarps = NT / 32;   // 16
    constexpr int hb = 16;            // 512 / 32
    constexpr bool kStageSplit = (TD == 18 || TD == 21 || TD == 22);
    constexpr int kGridN = (TD == 22) ? 2048 : (TD == 21) ? 1024 : (TD == 18) ? 512 : 1;
    __shared__ uint32_t sgrid[kGridN];
    extern __shared__ int sh_raw[];
    const block_q8_1* s_hq = reinterpret_cast<const block_q8_1*>(sh_raw);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;

    if constexpr (WITH_SH9) {
        if (blockIdx.y == 0) {
            using F8 = Fmt<8>;
            constexpr int nb8 = 512 / F8::qk;                        // 16
            constexpr size_t row_bytes8 = nb8 * sizeof(block_q8_0);  // 544 B
            const uint8_t* STRATA_PDL_RESTRICT w_down = sh_down_;
            const block_q8_1* STRATA_PDL_RESTRICT sh_hq = sh_hq_;
            float* __restrict__ sh_out = sh_out_;
            const int kbx0 = lane >> 2;       // 0..7
            const int kbx1 = kbx0 + 8;        // 8..15
            const int iqs = 2 * (lane & 3);   // 0, 2, 4, 6
            for (int c0 = 0; c0 < sh_ntok; c0 += LDS_NT) {
                const int cn = min(LDS_NT, sh_ntok - c0);
                __syncthreads();
                {
                    const int* src = reinterpret_cast<const int*>(sh_hq + (size_t) c0 * hb);
                    const int total_ints = cn * hb * 9;
                    for (int i = tid; i < total_ints; i += NT) sh_raw[i] = src[i];
                }
                __syncthreads();
                for (int p = 0; p < 2; ++p) {
                    const int r0 = blockIdx.x * 64 + p * (2 * kWarps) + warp;
                    const int r1 = r0 + kWarps;
                    const uint8_t* w0 = w_down + (size_t) r0 * row_bytes8;
                    const uint8_t* w1 = w_down + (size_t) r1 * row_bytes8;
                    auto pass = [&](auto ntc) {
                        constexpr int NTC = decltype(ntc)::value;
                        float s0[NTC], s1[NTC];
                        {
                            const auto rw0 = Split<8>::template load<false>(w0, kbx0, iqs, nullptr);
                            const auto rw1 = Split<8>::template load<false>(w1, kbx0, iqs, nullptr);
#pragma unroll
                            for (int j = 0; j < NTC; ++j) {
                                const block_q8_1* xk = s_hq + (size_t) j * hb + kbx0;
                                s0[j] = __fadd_rn(0.0f, Split<8>::apply(rw0, xk, iqs));
                                s1[j] = __fadd_rn(0.0f, Split<8>::apply(rw1, xk, iqs));
                            }
                        }
                        {
                            const auto rw0 = Split<8>::template load<false>(w0, kbx1, iqs, nullptr);
                            const auto rw1 = Split<8>::template load<false>(w1, kbx1, iqs, nullptr);
#pragma unroll
                            for (int j = 0; j < NTC; ++j) {
                                const block_q8_1* xk = s_hq + (size_t) j * hb + kbx1;
                                const float p0 = __fadd_rn(0.0f, Split<8>::apply(rw0, xk, iqs));
                                const float p1 = __fadd_rn(0.0f, Split<8>::apply(rw1, xk, iqs));
                                s0[j] = __fadd_rn(s0[j], p0);
                                s1[j] = __fadd_rn(s1[j], p1);
                            }
                        }
#pragma unroll
                        for (int j = 0; j < NTC; ++j) {
                            const float a = warp_sum(s0[j]);
                            const float b = warp_sum(s1[j]);
                            if (lane == 0) {
                                sh_out[(size_t) (c0 + j) * 2048 + r0] = a;
                                sh_out[(size_t) (c0 + j) * 2048 + r1] = b;
                            }
                        }
                    };
                    switch (cn) {
                        case 1: pass(std::integral_constant<int, 1>{}); break;
                        case 2: pass(std::integral_constant<int, 2>{}); break;
                        case 3: pass(std::integral_constant<int, 3>{}); break;
                        default: pass(std::integral_constant<int, 4>{}); break;
                    }
                }
            }
            return;
        }
    } else {
        (void) sh_down_;
        (void) sh_hq_;
        (void) sh_out_;
        (void) sh_ntok;
    }

    const int g = WITH_SH9 ? ((int) blockIdx.y - 1) : (int) blockIdx.y;
    if (g >= *n_groups) return;
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    if (e0 >= e1) return;

    sh9_stage_iq_grid<TD, NT>(sgrid, tid);
    const uint32_t* sg_ptr = kStageSplit ? (const uint32_t*) sgrid : nullptr;

    using F = Fmt<TD>;
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
    constexpr int nb = 512 / F::qk;        // 2
    constexpr int n_items = nb * F::ipb;   // 16
    const int sub_row = tid >> 3;          // 0..63
    const int slane = tid & 7;             // 0..7
    const int r = (int) blockIdx.x * 64 + sub_row;
    const uint8_t* w = blob + L.down_off + (size_t) r * L.d_row;

    for (int c0 = e0; c0 < e1; c0 += LDS_NT) {
        const int cn = min(LDS_NT, e1 - c0);
        __syncthreads();
        {
            const int* src = reinterpret_cast<const int*>(hq + (size_t) c0 * hb);
            const int total_ints = cn * hb * 9;
            for (int i = tid; i < total_ints; i += NT) sh_raw[i] = src[i];
        }
        __syncthreads();
        auto pass8 = [&](auto ntc) {
            constexpr int NTC = decltype(ntc)::value;
            float s[NTC];
#pragma unroll
            for (int j = 0; j < NTC; ++j) s[j] = 0.0f;
            for (int k = slane; k < n_items; k += 8) {
                const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
                const auto rw = Split<TD>::template load<kStageSplit>(w, kbx, iqs, sg_ptr);
#pragma unroll
                for (int j = 0; j < NTC; ++j) {
                    const block_q8_1* xk = s_hq + (size_t) j * hb + kbx * (F::qk / 32);
                    s[j] = __fadd_rn(s[j], Split<TD>::apply(rw, xk, iqs));
                }
            }
#pragma unroll
            for (int j = 0; j < NTC; ++j) {
                float v = s[j];
#pragma unroll
                for (int o = 4; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
                if (slane == 0) out[(size_t) ent_dst[c0 + j] * 2048 + r] = v;
            }
        };
        switch (cn) {
            case 1: pass8(std::integral_constant<int, 1>{}); break;
            case 2: pass8(std::integral_constant<int, 2>{}); break;
            case 3: pass8(std::integral_constant<int, 3>{}); break;
            default: pass8(std::integral_constant<int, 4>{}); break;
        }
    }
#else
    (void) grp_ptr_; (void) grp_start_; (void) n_groups_; (void) ent_dst_; (void) hq_;
    (void) L; (void) out_; (void) sh_down_; (void) sh_hq_; (void) sh_out_; (void) sh_ntok;
#endif
}

}  // namespace

#elif defined(STRATA_Q4_OPT) && STRATA_EXP_LAYOUTS && defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)

namespace {

inline bool moe_sh9_hip_type_ok(int ty) {
    return ty == 8 || ty == 12 || ty == 13 || ty == 16 || ty == 17 || ty == 18 || ty == 20 || ty == 21 || ty == 22 || ty == 23;
}

// HIP opt-in STRATA_SH9_HIP=1: 9th-route Q8_0 shared expert folded into 256-thread Wave32 MoE GU+SwiGLU+Q8_1 launch.
// blockIdx.y == 0 runs the Q8_0 shared expert over sh_ntok tokens (early return -> disjoint register lifetime);
// blockIdx.y == 1..ng runs routed experts with exact SUB16_64/Split<TG> arithmetic.
template<int TG, int SH_NT = 4, int ROUTED_NT = LDS_NT>
__global__ void __launch_bounds__(256) native_gu_fused_sh9_hip_kernel(const unsigned long long* grp_ptr_,
                                                                      const int32_t* grp_start_,
                                                                      const int32_t* n_groups_,
                                                                      const int32_t* ent_tok_,
                                                                      const block_q8_1* xq_,
                                                                      NativeExpertLayout L,
                                                                      block_q8_1* hq_,
                                                                      const uint8_t* sh_gate_,
                                                                      const uint8_t* sh_up_,
                                                                      const half* sh_gate_d_,
                                                                      const half* sh_up_d_,
                                                                      block_q8_1* sh_hq_,
                                                                      int sh_ntok) {
    constexpr int NT = 256;
    constexpr int kWarps = 8;
    constexpr int xb = 64;   // 2048 / 32
    constexpr int hb = 16;   //  512 / 32
    constexpr bool kStageSplit = (TG == 16 || TG == 17 || TG == 18 || TG == 21 || TG == 22);
    constexpr int kGridN = (TG == 22) ? 2048 : (TG == 17) ? 1024 : (TG == 16 || TG == 21) ? 512 : (TG == 18) ? 256 : 1;
    __shared__ uint32_t sgrid[kGridN];
    __shared__ float res[(SH_NT > ROUTED_NT ? SH_NT : ROUTED_NT) > LDS_NT ? (SH_NT > ROUTED_NT ? SH_NT : ROUTED_NT) : LDS_NT][64];
    extern __shared__ int sx_raw[];
    const block_q8_1* sx = reinterpret_cast<const block_q8_1*>(sx_raw);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int r0 = (int) blockIdx.x * 32;

    if (blockIdx.y == 0) {
        using F8 = Fmt<8>;
        constexpr int nb8 = 2048 / F8::qk;                       // 64
        constexpr size_t row_bytes8 = nb8 * sizeof(block_q8_0);  // 2176 B
        const int kbx_base = lane >> 2;
        const int iqs = 2 * (lane & 3);
        const bool packed = (sh_gate_d_ != nullptr && sh_up_d_ != nullptr);
        for (int c0 = 0; c0 < sh_ntok; c0 += SH_NT) {
            const int cn = min(SH_NT, sh_ntok - c0);
            iq_sync_lds();
            const int* src = reinterpret_cast<const int*>(xq_ + (size_t) c0 * xb);
            for (int i = tid; i < cn * xb * 9; i += NT) sx_raw[i] = src[i];
            iq_sync_lds();
            for (int p = 0; p < 4; ++p) {
                const int i0 = p * 16 + warp;
                const int i1 = i0 + 8;
                const int row0 = r0 + (i0 & 31), row1 = r0 + (i1 & 31);
                if (packed) {
                    const uint8_t* q0p = (i0 < 32 ? sh_gate_ : sh_up_) + (size_t) row0 * 2048;
                    const uint8_t* q1p = (i1 < 32 ? sh_gate_ : sh_up_) + (size_t) row1 * 2048;
                    const half* d0p = (i0 < 32 ? sh_gate_d_ : sh_up_d_) + (size_t) row0 * nb8;
                    const half* d1p = (i1 < 32 ? sh_gate_d_ : sh_up_d_) + (size_t) row1 * nb8;
                    auto pass_p = [&](auto ntc) {
                        constexpr int NTC = decltype(ntc)::value;
                        float s0[NTC], s1[NTC];
#pragma unroll
                        for (int j = 0; j < NTC; ++j) { s0[j] = 0.0f; s1[j] = 0.0f; }
                        for (int w = 0; w < 8; ++w) {
                            const int kbx = 8 * w + kbx_base;
                            const int2 wq0 = *reinterpret_cast<const int2*>(q0p + kbx * 32 + iqs * 4);
                            const int2 wq1 = *reinterpret_cast<const int2*>(q1p + kbx * 32 + iqs * 4);
                            const float dw0 = __half2float(d0p[kbx]);
                            const float dw1 = __half2float(d1p[kbx]);
#pragma unroll
                            for (int j = 0; j < NTC; ++j) {
                                const block_q8_1* xk = sx + (size_t) j * xb + kbx;
                                const int x0 = get_int_b4(xk->qs, iqs);
                                const int x1 = get_int_b4(xk->qs, iqs + 1);
                                const float d8 = __low2float(xk->ds);
                                const int sum0 = ggml_cuda_dp4a(wq0.y, x1, ggml_cuda_dp4a(wq0.x, x0, 0));
                                const int sum1 = ggml_cuda_dp4a(wq1.y, x1, ggml_cuda_dp4a(wq1.x, x0, 0));
                                s0[j] += dw0 * d8 * (float) sum0;
                                s1[j] += dw1 * d8 * (float) sum1;
                            }
                        }
#pragma unroll
                        for (int j = 0; j < NTC; ++j) {
                            const float a = warp_sum(s0[j]), b = warp_sum(s1[j]);
                            if (lane == 0) { res[j][i0] = a; res[j][i1] = b; }
                        }
                    };
                    if constexpr (SH_NT == 8) {
                        switch (cn) {
                            case 1: pass_p(std::integral_constant<int, 1>{}); break;
                            case 2: pass_p(std::integral_constant<int, 2>{}); break;
                            case 3: pass_p(std::integral_constant<int, 3>{}); break;
                            case 4: pass_p(std::integral_constant<int, 4>{}); break;
                            case 5: pass_p(std::integral_constant<int, 5>{}); break;
                            case 6: pass_p(std::integral_constant<int, 6>{}); break;
                            case 7: pass_p(std::integral_constant<int, 7>{}); break;
                            default: pass_p(std::integral_constant<int, 8>{}); break;
                        }
                    } else {
                        switch (cn) {
                            case 1: pass_p(std::integral_constant<int, 1>{}); break;
                            case 2: pass_p(std::integral_constant<int, 2>{}); break;
                            case 3: pass_p(std::integral_constant<int, 3>{}); break;
                            default: pass_p(std::integral_constant<int, 4>{}); break;
                        }
                    }
                } else {
                    const uint8_t* w0 = (i0 < 32 ? sh_gate_ : sh_up_) + (size_t) row0 * row_bytes8;
                    const uint8_t* w1 = (i1 < 32 ? sh_gate_ : sh_up_) + (size_t) row1 * row_bytes8;
                    auto pass = [&](auto ntc) {
                        constexpr int NTC = decltype(ntc)::value;
                        float s0[NTC], s1[NTC];
#pragma unroll
                        for (int j = 0; j < NTC; ++j) { s0[j] = 0.0f; s1[j] = 0.0f; }
                        for (int w = 0; w < 8; ++w) {
                            const int kbx = 8 * w + kbx_base;
                            const auto rw0 = Split<8>::template load<false>(w0, kbx, iqs, nullptr);
                            const auto rw1 = Split<8>::template load<false>(w1, kbx, iqs, nullptr);
#pragma unroll
                            for (int j = 0; j < NTC; ++j) {
                                const block_q8_1* xk = sx + (size_t) j * xb + kbx;
                                s0[j] += Split<8>::apply(rw0, xk, iqs);
                                s1[j] += Split<8>::apply(rw1, xk, iqs);
                            }
                        }
#pragma unroll
                        for (int j = 0; j < NTC; ++j) {
                            const float a = warp_sum(s0[j]), b = warp_sum(s1[j]);
                            if (lane == 0) { res[j][i0] = a; res[j][i1] = b; }
                        }
                    };
                    if constexpr (SH_NT == 8) {
                        switch (cn) {
                            case 1: pass(std::integral_constant<int, 1>{}); break;
                            case 2: pass(std::integral_constant<int, 2>{}); break;
                            case 3: pass(std::integral_constant<int, 3>{}); break;
                            case 4: pass(std::integral_constant<int, 4>{}); break;
                            case 5: pass(std::integral_constant<int, 5>{}); break;
                            case 6: pass(std::integral_constant<int, 6>{}); break;
                            case 7: pass(std::integral_constant<int, 7>{}); break;
                            default: pass(std::integral_constant<int, 8>{}); break;
                        }
                    } else {
                        switch (cn) {
                            case 1: pass(std::integral_constant<int, 1>{}); break;
                            case 2: pass(std::integral_constant<int, 2>{}); break;
                            case 3: pass(std::integral_constant<int, 3>{}); break;
                            default: pass(std::integral_constant<int, 4>{}); break;
                        }
                    }
                }
            }
            iq_sync_lds();
            if (warp < cn) {
                const float gg = res[warp][lane], uu = res[warp][32 + lane];
                const float xi = (gg / (1.0f + __expf(-gg))) * uu;
                const float amax = warp_max(fabsf(xi));
                const float sum = warp_sum(xi);
                const float d = q8_1_finite(amax / 127.0f);
                const int8_t q = q8_1_quant(xi, d, amax);
                block_q8_1* y = sh_hq_ + (size_t) (c0 + warp) * hb + blockIdx.x;
                y->qs[lane] = q;
                if (lane == 0) y->ds = q8_1_ds(d, sum);
            }
        }
        return;
    }

    const int g = (int) blockIdx.y - 1;
    if (g >= *n_groups_) return;
    const int e0 = grp_start_[g], e1 = grp_start_[g + 1];
    if (e0 >= e1) return;
    if constexpr (TG == 16) stage_iq2_split<256>(sgrid, iq2xxs_grid, tid, 256);
    else if constexpr (TG == 17) stage_iq2_split<512>(sgrid, iq2xs_grid, tid, 256);
    else if constexpr (TG == 22) stage_iq2_split<1024>(sgrid, iq2s_grid, tid, 256);
    else if constexpr (TG == 18) sgrid[tid] = iq3xxs_grid[tid];
    else if constexpr (TG == 21) { for (int i = tid; i < 512; i += 256) sgrid[i] = iq3s_grid[i]; }

    using F = Fmt<TG>;
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr_[g]);
    const int nb = 2048 / F::qk;
    const int kitems = nb * F::ipb;
    auto wrow = [&](int i) -> const uint8_t* {
        return blob + (i < 32 ? (size_t) 0 : L.up_off) + (size_t) (r0 + (i & 31)) * L.gu_row;
    };
    for (int c0 = e0; c0 < e1; c0 += ROUTED_NT) {
        const int cn = min(ROUTED_NT, e1 - c0);
        iq_sync_lds();
        for (int j = 0; j < cn; ++j) {
            const int* src = reinterpret_cast<const int*>(xq_ + (size_t) ent_tok_[c0 + j] * xb);
            for (int i = tid; i < xb * 9; i += NT) sx_raw[j * xb * 9 + i] = src[i];
        }
        iq_sync_lds();
        if (kSplit<TG> && (kitems == 64 || kitems == 128)) {
            const int sub = tid >> 4, t16 = tid & 15;
            for (int p = 0; p < 2; ++p) {
                const int i0 = p * 16 + sub, i1 = 32 + i0;
                const uint8_t *w0 = wrow(i0), *w1 = wrow(i1);
                auto pass16 = [&](auto ntc) {
                    constexpr int NTC = decltype(ntc)::value;
                    if constexpr (kSplit<TG>) {
                        int off[NTC];
#pragma unroll
                        for (int j = 0; j < NTC; ++j) off[j] = j * xb;
                        float s0[NTC], s1[NTC];
                        if (kitems == 64) row_dot2_64_sub16<TG, NTC, true, kStageSplit>(w0, w1, sx, off, NTC, t16, s0, s1, sgrid);
                        else row_dot2_sub16<TG, NTC, 128, true, kStageSplit>(w0, w1, sx, off, NTC, t16, s0, s1, sgrid);
                        if (t16 == 0) {
#pragma unroll
                            for (int j = 0; j < NTC; ++j) { res[j][i0] = s0[j]; res[j][i1] = s1[j]; }
                        }
                    }
                };
                if constexpr (ROUTED_NT == 8) {
                    switch (cn) {
                        case 1: pass16(std::integral_constant<int, 1>{}); break;
                        case 2: pass16(std::integral_constant<int, 2>{}); break;
                        case 3: pass16(std::integral_constant<int, 3>{}); break;
                        case 4: pass16(std::integral_constant<int, 4>{}); break;
                        case 5: pass16(std::integral_constant<int, 5>{}); break;
                        case 6: pass16(std::integral_constant<int, 6>{}); break;
                        case 7: pass16(std::integral_constant<int, 7>{}); break;
                        default: pass16(std::integral_constant<int, 8>{}); break;
                    }
                } else {
                    switch (cn) {
                        case 1: pass16(std::integral_constant<int, 1>{}); break;
                        case 2: pass16(std::integral_constant<int, 2>{}); break;
                        case 3: pass16(std::integral_constant<int, 3>{}); break;
                        default: pass16(std::integral_constant<int, 4>{}); break;
                    }
                }
            }
        } else {
            for (int p = 0; p < 4; ++p) {
                const int i0 = p * 16 + warp, i1 = i0 + 8;
                const uint8_t *w0 = wrow(i0), *w1 = wrow(i1);
                auto pass = [&](auto ntc) {
                    constexpr int NTC = decltype(ntc)::value;
                    float s0[NTC], s1[NTC];
#pragma unroll
                    for (int j = 0; j < NTC; ++j) { s0[j] = 0.0f; s1[j] = 0.0f; }
                    for (int k = lane; k < kitems; k += 32) {
                        const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
                        const auto rw0 = Split<TG>::template load<kStageSplit>(w0, kbx, iqs, sgrid);
                        const auto rw1 = Split<TG>::template load<kStageSplit>(w1, kbx, iqs, sgrid);
#pragma unroll
                        for (int j = 0; j < NTC; ++j) {
                            const block_q8_1* xk = sx + (size_t) j * xb + kbx * (F::qk / 32);
                            s0[j] += Split<TG>::apply(rw0, xk, iqs);
                            s1[j] += Split<TG>::apply(rw1, xk, iqs);
                        }
                    }
#pragma unroll
                    for (int j = 0; j < NTC; ++j) {
                        const float a = warp_sum(s0[j]), b = warp_sum(s1[j]);
                        if (lane == 0) { res[j][i0] = a; res[j][i1] = b; }
                    }
                };
                if constexpr (ROUTED_NT == 8) {
                    switch (cn) {
                        case 1: pass(std::integral_constant<int, 1>{}); break;
                        case 2: pass(std::integral_constant<int, 2>{}); break;
                        case 3: pass(std::integral_constant<int, 3>{}); break;
                        case 4: pass(std::integral_constant<int, 4>{}); break;
                        case 5: pass(std::integral_constant<int, 5>{}); break;
                        case 6: pass(std::integral_constant<int, 6>{}); break;
                        case 7: pass(std::integral_constant<int, 7>{}); break;
                        default: pass(std::integral_constant<int, 8>{}); break;
                    }
                } else {
                    switch (cn) {
                        case 1: pass(std::integral_constant<int, 1>{}); break;
                        case 2: pass(std::integral_constant<int, 2>{}); break;
                        case 3: pass(std::integral_constant<int, 3>{}); break;
                        default: pass(std::integral_constant<int, 4>{}); break;
                    }
                }
            }
        }
        iq_sync_lds();
        if (warp < cn) {
            const float gg = res[warp][lane], uu = res[warp][32 + lane];
            const float xi = (gg / (1.0f + __expf(-gg))) * uu;
            const float amax = warp_max(fabsf(xi));
            const float sum = warp_sum(xi);
            const float d = q8_1_finite(amax / 127.0f);
            const int8_t q = q8_1_quant(xi, d, amax);
            block_q8_1* y = hq_ + (size_t) (c0 + warp) * hb + blockIdx.x;
            y->qs[lane] = q;
            if (lane == 0) y->ds = q8_1_ds(d, sum);
        }
    }
}

template<int TD, int SH_NT = 4, int ROUTED_NT = LDS_NT>
__global__ void __launch_bounds__(256) native_down_lds_sh9_hip_kernel(const unsigned long long* grp_ptr_,
                                                                      const int32_t* grp_start_,
                                                                      const int32_t* n_groups_,
                                                                      const int32_t* ent_dst_,
                                                                      const block_q8_1* hq_,
                                                                      NativeExpertLayout L,
                                                                      float* out_,
                                                                      const uint8_t* sh_down_,
                                                                      const half* sh_down_d_,
                                                                      const block_q8_1* sh_hq_,
                                                                      float* sh_out_,
                                                                      int sh_ntok) {
    constexpr int NT = 256;
    constexpr int hb = 16;   // 512 / 32
    constexpr bool kStageSplit = (TD == 16 || TD == 17 || TD == 18 || TD == 21 || TD == 22);
    constexpr int kGridN = (TD == 22) ? 2048 : (TD == 17) ? 1024 : (TD == 16 || TD == 21) ? 512 : (TD == 18) ? 256 : 1;
    __shared__ uint32_t sgrid[kGridN];
    extern __shared__ int sh_raw[];
    const block_q8_1* s_hq = reinterpret_cast<const block_q8_1*>(sh_raw);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;

    if (blockIdx.y == 0) {
        using F8 = Fmt<8>;
        constexpr int nb8 = 512 / F8::qk;                        // 16
        constexpr size_t row_bytes8 = nb8 * sizeof(block_q8_0);  // 544 B
        const int kbx0 = lane >> 2, kbx1 = kbx0 + 8;
        const int iqs = 2 * (lane & 3);
        const bool packed = (sh_down_d_ != nullptr);
        for (int c0 = 0; c0 < sh_ntok; c0 += SH_NT) {
            const int cn = min(SH_NT, sh_ntok - c0);
            iq_sync_lds();
            const int* src = reinterpret_cast<const int*>(sh_hq_ + (size_t) c0 * hb);
            for (int i = tid; i < cn * hb * 9; i += NT) sh_raw[i] = src[i];
            iq_sync_lds();
            for (int p = 0; p < 4; ++p) {
                const int r0 = blockIdx.x * LDS_RB + p * 16 + warp;
                const int r1 = r0 + 8;
                if (packed) {
                    const uint8_t* q0p = sh_down_ + (size_t) r0 * 512;
                    const uint8_t* q1p = sh_down_ + (size_t) r1 * 512;
                    const half* d0p = sh_down_d_ + (size_t) r0 * nb8;
                    const half* d1p = sh_down_d_ + (size_t) r1 * nb8;
                    auto pass_p = [&](auto ntc) {
                        constexpr int NTC = decltype(ntc)::value;
                        float s0[NTC], s1[NTC];
                        const int2 w0a = *reinterpret_cast<const int2*>(q0p + kbx0 * 32 + iqs * 4);
                        const int2 w1a = *reinterpret_cast<const int2*>(q1p + kbx0 * 32 + iqs * 4);
                        const float dw0a = __half2float(d0p[kbx0]);
                        const float dw1a = __half2float(d1p[kbx0]);
#pragma unroll
                        for (int j = 0; j < NTC; ++j) {
                            const block_q8_1* xk = s_hq + (size_t) j * hb + kbx0;
                            const int x0 = get_int_b4(xk->qs, iqs);
                            const int x1 = get_int_b4(xk->qs, iqs + 1);
                            const float d8 = __low2float(xk->ds);
                            s0[j] = dw0a * d8 * (float) ggml_cuda_dp4a(w0a.y, x1, ggml_cuda_dp4a(w0a.x, x0, 0));
                            s1[j] = dw1a * d8 * (float) ggml_cuda_dp4a(w1a.y, x1, ggml_cuda_dp4a(w1a.x, x0, 0));
                        }
                        const int2 w0b = *reinterpret_cast<const int2*>(q0p + kbx1 * 32 + iqs * 4);
                        const int2 w1b = *reinterpret_cast<const int2*>(q1p + kbx1 * 32 + iqs * 4);
                        const float dw0b = __half2float(d0p[kbx1]);
                        const float dw1b = __half2float(d1p[kbx1]);
#pragma unroll
                        for (int j = 0; j < NTC; ++j) {
                            const block_q8_1* xk = s_hq + (size_t) j * hb + kbx1;
                            const int x0 = get_int_b4(xk->qs, iqs);
                            const int x1 = get_int_b4(xk->qs, iqs + 1);
                            const float d8 = __low2float(xk->ds);
                            s0[j] += dw0b * d8 * (float) ggml_cuda_dp4a(w0b.y, x1, ggml_cuda_dp4a(w0b.x, x0, 0));
                            s1[j] += dw1b * d8 * (float) ggml_cuda_dp4a(w1b.y, x1, ggml_cuda_dp4a(w1b.x, x0, 0));
                        }
#pragma unroll
                        for (int j = 0; j < NTC; ++j) {
                            const float a = warp_sum(s0[j]), b = warp_sum(s1[j]);
                            if (lane == 0) {
                                sh_out_[(size_t) (c0 + j) * 2048 + r0] = a;
                                sh_out_[(size_t) (c0 + j) * 2048 + r1] = b;
                            }
                        }
                    };
                    if constexpr (SH_NT == 8) {
                        switch (cn) {
                            case 1: pass_p(std::integral_constant<int, 1>{}); break;
                            case 2: pass_p(std::integral_constant<int, 2>{}); break;
                            case 3: pass_p(std::integral_constant<int, 3>{}); break;
                            case 4: pass_p(std::integral_constant<int, 4>{}); break;
                            case 5: pass_p(std::integral_constant<int, 5>{}); break;
                            case 6: pass_p(std::integral_constant<int, 6>{}); break;
                            case 7: pass_p(std::integral_constant<int, 7>{}); break;
                            default: pass_p(std::integral_constant<int, 8>{}); break;
                        }
                    } else {
                        switch (cn) {
                            case 1: pass_p(std::integral_constant<int, 1>{}); break;
                            case 2: pass_p(std::integral_constant<int, 2>{}); break;
                            case 3: pass_p(std::integral_constant<int, 3>{}); break;
                            default: pass_p(std::integral_constant<int, 4>{}); break;
                        }
                    }
                } else {
                    const uint8_t* w0 = sh_down_ + (size_t) r0 * row_bytes8;
                    const uint8_t* w1 = sh_down_ + (size_t) r1 * row_bytes8;
                    auto pass = [&](auto ntc) {
                        constexpr int NTC = decltype(ntc)::value;
                        float s0[NTC], s1[NTC];
                        const auto rw0a = Split<8>::template load<false>(w0, kbx0, iqs, nullptr);
                        const auto rw1a = Split<8>::template load<false>(w1, kbx0, iqs, nullptr);
#pragma unroll
                        for (int j = 0; j < NTC; ++j) {
                            const block_q8_1* xk = s_hq + (size_t) j * hb + kbx0;
                            s0[j] = Split<8>::apply(rw0a, xk, iqs);
                            s1[j] = Split<8>::apply(rw1a, xk, iqs);
                        }
                        const auto rw0b = Split<8>::template load<false>(w0, kbx1, iqs, nullptr);
                        const auto rw1b = Split<8>::template load<false>(w1, kbx1, iqs, nullptr);
#pragma unroll
                        for (int j = 0; j < NTC; ++j) {
                            const block_q8_1* xk = s_hq + (size_t) j * hb + kbx1;
                            s0[j] += Split<8>::apply(rw0b, xk, iqs);
                            s1[j] += Split<8>::apply(rw1b, xk, iqs);
                        }
#pragma unroll
                        for (int j = 0; j < NTC; ++j) {
                            const float a = warp_sum(s0[j]), b = warp_sum(s1[j]);
                            if (lane == 0) {
                                sh_out_[(size_t) (c0 + j) * 2048 + r0] = a;
                                sh_out_[(size_t) (c0 + j) * 2048 + r1] = b;
                            }
                        }
                    };
                    if constexpr (SH_NT == 8) {
                        switch (cn) {
                            case 1: pass(std::integral_constant<int, 1>{}); break;
                            case 2: pass(std::integral_constant<int, 2>{}); break;
                            case 3: pass(std::integral_constant<int, 3>{}); break;
                            case 4: pass(std::integral_constant<int, 4>{}); break;
                            case 5: pass(std::integral_constant<int, 5>{}); break;
                            case 6: pass(std::integral_constant<int, 6>{}); break;
                            case 7: pass(std::integral_constant<int, 7>{}); break;
                            default: pass(std::integral_constant<int, 8>{}); break;
                        }
                    } else {
                        switch (cn) {
                            case 1: pass(std::integral_constant<int, 1>{}); break;
                            case 2: pass(std::integral_constant<int, 2>{}); break;
                            case 3: pass(std::integral_constant<int, 3>{}); break;
                            default: pass(std::integral_constant<int, 4>{}); break;
                        }
                    }
                }
            }
        }
        return;
    }

    const int g = (int) blockIdx.y - 1;
    if (g >= *n_groups_) return;
    const int e0 = grp_start_[g], e1 = grp_start_[g + 1];
    if (e0 >= e1) return;
    if constexpr (TD == 16) stage_iq2_split<256>(sgrid, iq2xxs_grid, tid, 256);
    else if constexpr (TD == 17) stage_iq2_split<512>(sgrid, iq2xs_grid, tid, 256);
    else if constexpr (TD == 22) stage_iq2_split<1024>(sgrid, iq2s_grid, tid, 256);
    else if constexpr (TD == 18) sgrid[tid] = iq3xxs_grid[tid];
    else if constexpr (TD == 21) { for (int i = tid; i < 512; i += 256) sgrid[i] = iq3s_grid[i]; }

    using F = Fmt<TD>;
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr_[g]);
    const int nb = 512 / F::qk;
    const int n_items = nb * F::ipb;
    constexpr bool kCanSub8 = kSplit<TD> && (TD != 8);
    constexpr bool kCanSub16 = kSplit<TD> && (TD != 20);
    const bool use_sub8 = kCanSub8 && (n_items == 20 || n_items == 24 || (TD == 21 && n_items == 16));
    const bool use_sub16 = kCanSub16 && !use_sub8 && (n_items == 16 || n_items == 32 || n_items == 48 || n_items == 64);

    for (int c0 = e0; c0 < e1; c0 += ROUTED_NT) {
        const int cn = min(ROUTED_NT, e1 - c0);
        iq_sync_lds();
        const int* src = reinterpret_cast<const int*>(hq_ + (size_t) c0 * hb);
        for (int i = tid; i < cn * hb * 9; i += NT) sh_raw[i] = src[i];
        iq_sync_lds();
        if constexpr (kCanSub8) if (use_sub8) {
            const int sub_row = tid >> 3, slane = tid & 7;
            for (int p = 0; p < 2; ++p) {
                const int r = blockIdx.x * LDS_RB + p * 32 + sub_row;
                const uint8_t* w = blob + L.down_off + (size_t) r * L.d_row;
                auto pass8 = [&](auto ntc) {
                    constexpr int NTC = decltype(ntc)::value;
                    float s[NTC];
#pragma unroll
                    for (int j = 0; j < NTC; ++j) s[j] = 0.0f;
                    for (int k = slane; k < n_items; k += 8) {
                        const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
                        const auto rw = Split<TD>::template load<kStageSplit>(w, kbx, iqs, sgrid);
#pragma unroll
                        for (int j = 0; j < NTC; ++j) {
                            const block_q8_1* xk = s_hq + (size_t) j * hb + kbx * (F::qk / 32);
                            s[j] += Split<TD>::apply(rw, xk, iqs);
                        }
                    }
#pragma unroll
                    for (int j = 0; j < NTC; ++j) {
                        const float v = subwarp_sum<8>(s[j]);
                        if (slane == 0) out_[(size_t) ent_dst_[c0 + j] * 2048 + r] = v;
                    }
                };
                if constexpr (ROUTED_NT == 8) {
                    switch (cn) {
                        case 1: pass8(std::integral_constant<int, 1>{}); break;
                        case 2: pass8(std::integral_constant<int, 2>{}); break;
                        case 3: pass8(std::integral_constant<int, 3>{}); break;
                        case 4: pass8(std::integral_constant<int, 4>{}); break;
                        case 5: pass8(std::integral_constant<int, 5>{}); break;
                        case 6: pass8(std::integral_constant<int, 6>{}); break;
                        case 7: pass8(std::integral_constant<int, 7>{}); break;
                        default: pass8(std::integral_constant<int, 8>{}); break;
                    }
                } else {
                    switch (cn) {
                        case 1: pass8(std::integral_constant<int, 1>{}); break;
                        case 2: pass8(std::integral_constant<int, 2>{}); break;
                        case 3: pass8(std::integral_constant<int, 3>{}); break;
                        default: pass8(std::integral_constant<int, 4>{}); break;
                    }
                }
            }
            continue;
        }
        if constexpr (kCanSub16) if (use_sub16) {
            const int sub_row = tid >> 4, t16 = tid & 15;
            for (int p = 0; p < 4; ++p) {
                const int r = blockIdx.x * LDS_RB + p * 16 + sub_row;
                const uint8_t* w = blob + L.down_off + (size_t) r * L.d_row;
                auto pass16 = [&](auto ntc) {
                    constexpr int NTC = decltype(ntc)::value;
                    float s[NTC];
#pragma unroll
                    for (int j = 0; j < NTC; ++j) s[j] = 0.0f;
                    for (int k = t16; k < n_items; k += 16) {
                        const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
                        const auto rw = Split<TD>::template load<kStageSplit>(w, kbx, iqs, sgrid);
#pragma unroll
                        for (int j = 0; j < NTC; ++j) {
                            const block_q8_1* xk = s_hq + (size_t) j * hb + kbx * (F::qk / 32);
                            s[j] += Split<TD>::apply(rw, xk, iqs);
                        }
                    }
#pragma unroll
                    for (int j = 0; j < NTC; ++j) {
                        const float v = subwarp_sum<16>(s[j]);
                        if (t16 == 0) out_[(size_t) ent_dst_[c0 + j] * 2048 + r] = v;
                    }
                };
                if constexpr (ROUTED_NT == 8) {
                    switch (cn) {
                        case 1: pass16(std::integral_constant<int, 1>{}); break;
                        case 2: pass16(std::integral_constant<int, 2>{}); break;
                        case 3: pass16(std::integral_constant<int, 3>{}); break;
                        case 4: pass16(std::integral_constant<int, 4>{}); break;
                        case 5: pass16(std::integral_constant<int, 5>{}); break;
                        case 6: pass16(std::integral_constant<int, 6>{}); break;
                        case 7: pass16(std::integral_constant<int, 7>{}); break;
                        default: pass16(std::integral_constant<int, 8>{}); break;
                    }
                } else {
                    switch (cn) {
                        case 1: pass16(std::integral_constant<int, 1>{}); break;
                        case 2: pass16(std::integral_constant<int, 2>{}); break;
                        case 3: pass16(std::integral_constant<int, 3>{}); break;
                        default: pass16(std::integral_constant<int, 4>{}); break;
                    }
                }
            }
            continue;
        }
        for (int p = 0; p < 4; ++p) {
            const int r0 = blockIdx.x * LDS_RB + p * 16 + warp, r1 = r0 + 8;
            const uint8_t* w0 = blob + L.down_off + (size_t) r0 * L.d_row;
            const uint8_t* w1 = blob + L.down_off + (size_t) r1 * L.d_row;
            auto pass = [&](auto ntc) {
                constexpr int NTC = decltype(ntc)::value;
                float s0[NTC], s1[NTC];
#pragma unroll
                for (int j = 0; j < NTC; ++j) { s0[j] = 0.0f; s1[j] = 0.0f; }
                for (int k = lane; k < n_items; k += 32) {
                    const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
                    const auto rw0 = Split<TD>::template load<kStageSplit>(w0, kbx, iqs, sgrid);
                    const auto rw1 = Split<TD>::template load<kStageSplit>(w1, kbx, iqs, sgrid);
#pragma unroll
                    for (int j = 0; j < NTC; ++j) {
                        const block_q8_1* xk = s_hq + (size_t) j * hb + kbx * (F::qk / 32);
                        s0[j] += Split<TD>::apply(rw0, xk, iqs);
                        s1[j] += Split<TD>::apply(rw1, xk, iqs);
                    }
                }
#pragma unroll
                for (int j = 0; j < NTC; ++j) {
                    const float a = warp_sum(s0[j]), b = warp_sum(s1[j]);
                    if (lane == 0) {
                        const size_t dst = (size_t) ent_dst_[c0 + j] * 2048;
                        out_[dst + r0] = a;
                        out_[dst + r1] = b;
                    }
                }
            };
            if constexpr (ROUTED_NT == 8) {
                switch (cn) {
                    case 1: pass(std::integral_constant<int, 1>{}); break;
                    case 2: pass(std::integral_constant<int, 2>{}); break;
                    case 3: pass(std::integral_constant<int, 3>{}); break;
                    case 4: pass(std::integral_constant<int, 4>{}); break;
                    case 5: pass(std::integral_constant<int, 5>{}); break;
                    case 6: pass(std::integral_constant<int, 6>{}); break;
                    case 7: pass(std::integral_constant<int, 7>{}); break;
                    default: pass(std::integral_constant<int, 8>{}); break;
                }
            } else {
                switch (cn) {
                    case 1: pass(std::integral_constant<int, 1>{}); break;
                    case 2: pass(std::integral_constant<int, 2>{}); break;
                    case 3: pass(std::integral_constant<int, 3>{}); break;
                    default: pass(std::integral_constant<int, 4>{}); break;
                }
            }
        }
    }
}

}  // namespace

#endif
