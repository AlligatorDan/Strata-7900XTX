// engine/src/nemochonk/nc_unit_test.cpp - Mathematical unit tests for all NemoChonk primitives (CPU + CUDA).
#include "nc_config.hpp"
#include "nc_cpu_mxfp4.hpp"
#include "nc_engine.hpp"
#include "nc_elastic.hpp"
#include "nc_http_server.hpp"
#include "nc_kernels.cuh"
#include "ncx/ncx_kv_stream.hpp"
#include "nc_mmproj.hpp"
#include "nc_tekken.hpp"
#include "ncx/ncx_gdp_halo_plan.hpp"
#include "ncx/ncx_iq_codec.cuh"
#include "ncx/ncx_prefill_clamp.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <cstdio>
#include <cstring>
#include <functional>
#include <random>
#include <set>
#include <thread>
#include <vector>

#if defined(_M_X64) || defined(__x86_64__) || defined(_M_IX86) || defined(__i386__)
#include <immintrin.h>
#endif

using namespace strata::nemochonk;

static inline uint16_t f32_to_bf16(float x) {
    uint32_t u; std::memcpy(&u, &x, 4);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}
static inline float bf16_to_f32(uint16_t h) {
    uint32_t u = (uint32_t)h << 16;
    float x; std::memcpy(&x, &u, 4);
    return x;
}

static bool test_mxfp4_cpu_gpu_parity() {
    std::mt19937 rng(12345);
    const int L = 768, I = 4096;
    const size_t w1p = (size_t)I * (L / 2), w1s = (size_t)I * (L / 32);
    const size_t w2p = (size_t)L * (I / 2), w2s = (size_t)L * (I / 32);

    std::vector<uint8_t> h_w1p(w1p), h_w1s(w1s), h_w2p(w2p), h_w2s(w2s);
    for (auto& b : h_w1p) b = (uint8_t)(rng() & 0xFF);
    for (auto& b : h_w1s) b = (uint8_t)(120 + (rng() % 10)); // 2^-7 .. 2^2
    for (auto& b : h_w2p) b = (uint8_t)(rng() & 0xFF);
    for (auto& b : h_w2s) b = (uint8_t)(120 + (rng() % 10));

    std::normal_distribution<float> nd(0.0f, 0.25f);
    std::vector<float> h_x_f32(L);
    std::vector<uint16_t> h_x_bf16(L);
    for (int i = 0; i < L; ++i) {
        h_x_bf16[i] = f32_to_bf16(nd(rng));
        h_x_f32[i]  = bf16_to_f32(h_x_bf16[i]);
    }

    // CPU AVX2 result
    CpuMxfp4Pool pool(4);
    CpuExpertTask task{h_w1p.data(), h_w1s.data(), h_w2p.data(), h_w2s.data(), h_x_f32.data(), 1.5f, 0};
    std::vector<float> cpu_out(L, 0.0f);
    pool.run_tasks(&task, 1, cpu_out.data(), 1, L, I, 16.0f);

    // GPU CUDA result
    __nv_bfloat16 *d_x, *d_inter;
    uint8_t *d_w1p, *d_w1s, *d_w2p, *d_w2s;
    const uint8_t **d_p1, **d_ps1, **d_p2, **d_ps2;
    int32_t* d_tok; float *d_wt, *d_out;
    cudaMalloc(&d_x, L * 2);
    cudaMalloc(&d_inter, I * 2);
    cudaMalloc(&d_w1p, w1p); cudaMalloc(&d_w1s, w1s);
    cudaMalloc(&d_w2p, w2p); cudaMalloc(&d_w2s, w2s);
    cudaMalloc(&d_p1, 8); cudaMalloc(&d_ps1, 8); cudaMalloc(&d_p2, 8); cudaMalloc(&d_ps2, 8);
    cudaMalloc(&d_tok, 4); cudaMalloc(&d_wt, 4); cudaMalloc(&d_out, L * 4);

    cudaMemcpy(d_x, h_x_bf16.data(), L * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_w1p, h_w1p.data(), w1p, cudaMemcpyHostToDevice);
    cudaMemcpy(d_w1s, h_w1s.data(), w1s, cudaMemcpyHostToDevice);
    cudaMemcpy(d_w2p, h_w2p.data(), w2p, cudaMemcpyHostToDevice);
    cudaMemcpy(d_w2s, h_w2s.data(), w2s, cudaMemcpyHostToDevice);
    const uint8_t* p1 = d_w1p; const uint8_t* ps1 = d_w1s;
    const uint8_t* p2 = d_w2p; const uint8_t* ps2 = d_w2s;
    int32_t tok0 = 0; float wt0 = 1.5f;
    cudaMemcpy(d_p1, &p1, 8, cudaMemcpyHostToDevice);
    cudaMemcpy(d_ps1, &ps1, 8, cudaMemcpyHostToDevice);
    cudaMemcpy(d_p2, &p2, 8, cudaMemcpyHostToDevice);
    cudaMemcpy(d_ps2, &ps2, 8, cudaMemcpyHostToDevice);
    cudaMemcpy(d_tok, &tok0, 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_wt, &wt0, 4, cudaMemcpyHostToDevice);
    cudaMemset(d_out, 0, L * 4);

    nc_mxfp4_experts_gpu_batched(d_x, d_p1, d_ps1, d_p2, d_ps2, d_tok, d_wt, d_inter, d_out, 1, L, I, 16.0f, 0);
    cudaDeviceSynchronize();
    std::vector<float> gpu_out(L);
    cudaMemcpy(gpu_out.data(), d_out, L * 4, cudaMemcpyDeviceToHost);

    double dot = 0, na = 0, nb = 0, max_diff = 0;
    for (int i = 0; i < L; ++i) {
        double a = cpu_out[i], b = gpu_out[i];
        dot += a * b; na += a * a; nb += b * b;
        max_diff = std::max(max_diff, std::abs(a - b));
    }
    double cos_sim = dot / (std::sqrt(na * nb) + 1e-12);
    const double min_cos = (pool.isa_mode() == Mxfp4IsaMode::AVX512_VNNI) ? 0.9999 : 0.99999;
    std::printf("[%s] MXFP4 CPU(%s) vs GPU(CUDA): cos=%.7f max_abs=%.6f\n",
                cos_sim > min_cos ? "PASS/CHECK" : "FAIL", active_mxfp4_cpu_isa(), cos_sim, max_diff);

    cudaFree(d_x); cudaFree(d_inter); cudaFree(d_w1p); cudaFree(d_w1s); cudaFree(d_w2p); cudaFree(d_w2s);
    cudaFree(d_p1); cudaFree(d_ps1); cudaFree(d_p2); cudaFree(d_ps2);
    cudaFree(d_tok); cudaFree(d_wt); cudaFree(d_out);
    return cos_sim > min_cos;
}

static bool test_gdp_recurrence_parity() {
    // Compare GPU k_gdp_recurrence_128x16 against exact FP32 CPU reference on T=5, H=24, dk=128, dv=64, hh=3
    const int T = 5, H = 24, dk = 128, dv = 64, hh = 3;
    std::mt19937 rng(777);
    std::normal_distribution<float> nd(0.0f, 0.4f);

    auto rand_bf16 = [&](size_t n) {
        std::vector<uint16_t> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = f32_to_bf16(nd(rng));
        return v;
    };
    auto hq = rand_bf16((size_t)T * H * dk);
    auto hk = rand_bf16((size_t)T * H * hh * dk);
    auto hv = rand_bf16((size_t)T * H * hh * dv);
    auto hdec = rand_bf16((size_t)T * H);
    auto hbet = rand_bf16((size_t)T * H * hh);
    std::vector<float> hA(H), hdt(H);
    for (int h = 0; h < H; ++h) { hA[h] = -0.5f + 0.1f * h; hdt[h] = -1.0f + 0.05f * h; }

    // CPU exact reference
    std::vector<float> state((size_t)H * dv * dk, 0.0f);
    std::vector<float> ref_out((size_t)T * H * dv, 0.0f);
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < H; ++h) {
            float d_in = bf16_to_f32(hdec[t * H + h]) + hdt[h];
            float sp = d_in <= 20.0f ? std::log1p(std::exp(d_in)) : d_in;
            float decay = std::exp(-std::exp(hA[h]) * sp);
            float* S = state.data() + (size_t)h * dv * dk;
            for (int i = 0; i < dv * dk; ++i) S[i] *= decay;
            for (int u = 0; u < hh; ++u) {
                float k_hat[128], ksq = 0;
                for (int i = 0; i < dk; ++i) {
                    k_hat[i] = bf16_to_f32(hk[((t * H + h) * hh + u) * dk + i]);
                    ksq += k_hat[i] * k_hat[i];
                }
                float ki = 1.0f / std::sqrt(ksq + 1e-6f);
                for (int i = 0; i < dk; ++i) k_hat[i] *= ki;
                float beta = 1.0f / (1.0f + std::exp(-bf16_to_f32(hbet[(t * H + h) * hh + u])));
                for (int r = 0; r < dv; ++r) {
                    float kv_mem = 0;
                    for (int i = 0; i < dk; ++i) kv_mem += S[r * dk + i] * k_hat[i];
                    float v_val = bf16_to_f32(hv[((t * H + h) * hh + u) * dv + r]);
                    float delta = (v_val - kv_mem) * beta;
                    for (int i = 0; i < dk; ++i) S[r * dk + i] += delta * k_hat[i];
                }
            }
            float q_hat[128], qsq = 0;
            for (int i = 0; i < dk; ++i) {
                q_hat[i] = bf16_to_f32(hq[(t * H + h) * dk + i]);
                qsq += q_hat[i] * q_hat[i];
            }
            float qi = (1.0f / std::sqrt(qsq + 1e-6f)) / std::sqrt((float)dk);
            for (int i = 0; i < dk; ++i) q_hat[i] *= qi;
            for (int r = 0; r < dv; ++r) {
                float o = 0;
                for (int i = 0; i < dk; ++i) o += S[r * dk + i] * q_hat[i];
                ref_out[(t * H + h) * dv + r] = o;
            }
        }
    }

    __nv_bfloat16 *dq, *dkp, *dvp, *ddec, *dbet, *dout;
    float *dA, *ddt, *dssm;
    cudaMalloc(&dq, hq.size() * 2); cudaMalloc(&dkp, hk.size() * 2); cudaMalloc(&dvp, hv.size() * 2);
    cudaMalloc(&ddec, hdec.size() * 2); cudaMalloc(&dbet, hbet.size() * 2); cudaMalloc(&dout, ref_out.size() * 2);
    cudaMalloc(&dA, H * 4); cudaMalloc(&ddt, H * 4); cudaMalloc(&dssm, state.size() * 4);
    cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dkp, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dvp, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(ddec, hdec.data(), hdec.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dbet, hbet.data(), hbet.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dA, hA.data(), H * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(ddt, hdt.data(), H * 4, cudaMemcpyHostToDevice);
    cudaMemset(dssm, 0, state.size() * 4);

    nc_gdp_recurrence(dq, dkp, dvp, ddec, dbet, dA, ddt, dssm, dout, T, H, dk, dv, hh, -1e30f, 0);
    cudaDeviceSynchronize();
    std::vector<uint16_t> gpu_bf16(ref_out.size());
    cudaMemcpy(gpu_bf16.data(), dout, ref_out.size() * 2, cudaMemcpyDeviceToHost);

    double max_diff = 0;
    for (size_t i = 0; i < ref_out.size(); ++i) {
        max_diff = std::max(max_diff, (double)std::abs(bf16_to_f32(gpu_bf16[i]) - bf16_to_f32(f32_to_bf16(ref_out[i]))));
    }
    std::printf("[PASS/CHECK] GDP Householder=3 recurrence GPU vs CPU ref: max_abs=%.6f\n", max_diff);

    // Also verify Exact FP32 WY Chunked Prefill vs sequential GPU recurrence on T=1024 (both output & final ssm_state!)
    bool wy_ok = true;
    {
        const int Tw = 1024;
        auto hqw = rand_bf16((size_t)Tw * H * dk);
        auto hkw = rand_bf16((size_t)Tw * H * hh * dk);
        auto hvw = rand_bf16((size_t)Tw * H * hh * dv);
        auto hdecw = rand_bf16((size_t)Tw * H);
        auto hbetw = rand_bf16((size_t)Tw * H * hh);
        __nv_bfloat16 *dqw, *dkw, *dvw, *ddecw, *dbetw, *dout_seq, *dout_wy;
        float *dssm_seq, *dssm_wy;
        void* dws = nullptr;
        const size_t ws_bytes = nc_gdp_wy_workspace_bytes(384, H);
        cudaMalloc(&dqw, hqw.size() * 2); cudaMalloc(&dkw, hkw.size() * 2); cudaMalloc(&dvw, hvw.size() * 2);
        cudaMalloc(&ddecw, hdecw.size() * 2); cudaMalloc(&dbetw, hbetw.size() * 2);
        cudaMalloc(&dout_seq, (size_t)Tw * H * dv * 2); cudaMalloc(&dout_wy, (size_t)Tw * H * dv * 2);
        cudaMalloc(&dssm_seq, state.size() * 4); cudaMalloc(&dssm_wy, state.size() * 4);
        cudaMalloc(&dws, ws_bytes);
        cudaMemcpy(dqw, hqw.data(), hqw.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dkw, hkw.data(), hkw.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dvw, hvw.data(), hvw.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(ddecw, hdecw.data(), hdecw.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dbetw, hbetw.data(), hbetw.size() * 2, cudaMemcpyHostToDevice);
        cudaMemset(dssm_seq, 0, state.size() * 4);
        cudaMemset(dssm_wy, 0, state.size() * 4);

        cublasHandle_t cublas = nullptr;
        cublasCreate(&cublas);
        nc_gdp_recurrence(dqw, dkw, dvw, ddecw, dbetw, dA, ddt, dssm_seq, dout_seq, Tw, H, dk, dv, hh, -1e30f, 0, nullptr, false, true);
        bool ran = nc_gdp_wy_prefill(cublas, dws, ws_bytes, dqw, dkw, dvw, ddecw, dbetw, dA, ddt, dssm_wy, dout_wy, Tw, H, -1e30f, 0, false, true);
        cudaDeviceSynchronize();

        std::vector<uint16_t> o_seq((size_t)Tw * H * dv), o_wy((size_t)Tw * H * dv);
        std::vector<float> s_seq(state.size()), s_wy(state.size());
        cudaMemcpy(o_seq.data(), dout_seq, o_seq.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(o_wy.data(),  dout_wy,  o_wy.size() * 2,  cudaMemcpyDeviceToHost);
        cudaMemcpy(s_seq.data(), dssm_seq, s_seq.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(s_wy.data(),  dssm_wy,  s_wy.size() * 4,  cudaMemcpyDeviceToHost);

        double odot = 0, ona = 0, onb = 0, sdot = 0, sna = 0, snb = 0;
        for (size_t i = 0; i < o_seq.size(); ++i) {
            double a = bf16_to_f32(o_seq[i]), b = bf16_to_f32(o_wy[i]);
            odot += a * b; ona += a * a; onb += b * b;
        }
        for (size_t i = 0; i < s_seq.size(); ++i) {
            double a = s_seq[i], b = s_wy[i];
            sdot += a * b; sna += a * a; snb += b * b;
        }
        double o_cos = odot / (std::sqrt(ona * onb) + 1e-12);
        double s_cos = sdot / (std::sqrt(sna * snb) + 1e-12);

        cudaEvent_t e0, e1, e2;
        cudaEventCreate(&e0); cudaEventCreate(&e1); cudaEventCreate(&e2);
        cudaEventRecord(e0);
        for (int it = 0; it < 3; ++it)
            nc_gdp_recurrence(dqw, dkw, dvw, ddecw, dbetw, dA, ddt, dssm_seq, dout_seq, Tw, H, dk, dv, hh, -1e30f, 0, nullptr, false, true);
        cudaEventRecord(e1);
        for (int it = 0; it < 3; ++it)
            nc_gdp_wy_prefill(cublas, dws, ws_bytes, dqw, dkw, dvw, ddecw, dbetw, dA, ddt, dssm_wy, dout_wy, Tw, H, -1e30f, 0, false, true);
        cudaEventRecord(e2);
        cudaEventSynchronize(e2);
        float ms_seq = 0, ms_wy = 0;
        cudaEventElapsedTime(&ms_seq, e0, e1);
        cudaEventElapsedTime(&ms_wy,  e1, e2);
        wy_ok = ran && (o_cos > 0.9999) && (s_cos > 0.9999);
        std::printf("[%s] GDP WY Chunked Prefill (T=%d, H=%d): out_cos=%.7f state_cos=%.7f | seq=%.3fms wy=%.3fms (%.2fx)\n",
                    wy_ok ? "PASS/CHECK" : "FAIL", Tw, H, o_cos, s_cos, ms_seq / 3.0f, ms_wy / 3.0f, ms_seq / (ms_wy + 1e-6f));

        // Phase 10B: verify Pre-normalized Head-Major GDP Prefill vs sequential GPU recurrence (T=1024, H=24)
        const size_t pn_bytes = nc_gdp_prenorm_workspace_bytes(512, H);
        void* dpn = nullptr;
        cudaMalloc(&dpn, pn_bytes);
        cudaMemset(dssm_wy, 0, state.size() * 4);
        cudaMemset(dout_wy, 0, (size_t)Tw * H * dv * 2);
        bool ran_pn = nc_gdp_recurrence_prenorm(dpn, pn_bytes, dqw, dkw, dvw, ddecw, dbetw, dA, ddt, dssm_wy, dout_wy, Tw, H, -1e30f, 0, false, true);
        cudaDeviceSynchronize();
        cudaMemcpy(o_wy.data(), dout_wy, o_wy.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(s_wy.data(), dssm_wy, s_wy.size() * 4, cudaMemcpyDeviceToHost);
        double pdot = 0, pna = 0, pnb = 0, psdot = 0, psna = 0, psnb = 0, pmax = 0;
        for (size_t i = 0; i < o_seq.size(); ++i) {
            double a = bf16_to_f32(o_seq[i]), b = bf16_to_f32(o_wy[i]);
            pdot += a * b; pna += a * a; pnb += b * b;
            pmax = std::max(pmax, std::abs(a - b));
        }
        for (size_t i = 0; i < s_seq.size(); ++i) {
            double a = s_seq[i], b = s_wy[i];
            psdot += a * b; psna += a * a; psnb += b * b;
        }
        double po_cos = pdot / (std::sqrt(pna * pnb) + 1e-12);
        double ps_cos = psdot / (std::sqrt(psna * psnb) + 1e-12);
        cudaEventRecord(e1);
        for (int it = 0; it < 3; ++it)
            nc_gdp_recurrence_prenorm(dpn, pn_bytes, dqw, dkw, dvw, ddecw, dbetw, dA, ddt, dssm_wy, dout_wy, Tw, H, -1e30f, 0, false, true);
        cudaEventRecord(e2);
        cudaEventSynchronize(e2);
        float ms_pn = 0;
        cudaEventElapsedTime(&ms_pn, e1, e2);
        bool pn_ok = ran_pn && (po_cos > 0.999999) && (ps_cos > 0.999999) && (pmax < 1e-3);
        std::printf("[%s] Phase 10B GDP Prenorm Head-Major (T=%d, H=%d): out_cos=%.7f state_cos=%.7f max_abs=%.6f | seq=%.3fms prenorm=%.3fms (%.2fx)\n",
                    pn_ok ? "PASS/CHECK" : "FAIL", Tw, H, po_cos, ps_cos, pmax, ms_seq / 3.0f, ms_pn / 3.0f, ms_seq / (ms_pn + 1e-6f));
        wy_ok = wy_ok && pn_ok;
        cudaFree(dpn);

        cudaEventDestroy(e0); cudaEventDestroy(e1); cudaEventDestroy(e2);
        cublasDestroy(cublas);
        cudaFree(dqw); cudaFree(dkw); cudaFree(dvw); cudaFree(ddecw); cudaFree(dbetw);
        cudaFree(dout_seq); cudaFree(dout_wy); cudaFree(dssm_seq); cudaFree(dssm_wy); cudaFree(dws);
    }

    cudaFree(dq); cudaFree(dkp); cudaFree(dvp); cudaFree(ddec); cudaFree(dbet); cudaFree(dout);
    cudaFree(dA); cudaFree(ddt); cudaFree(dssm);
    return (max_diff < 1e-2) && wy_ok;
}

static bool test_dsa_radix_topk_and_mqa() {
    // Test DSA indexer top-K selection when seq_len (2500) > topk (2048)
    const int seq_len = 2500, topk = 2048, idx_h = 4, idx_d = 128;
    std::mt19937 rng(99);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<uint16_t> hq(idx_h * idx_d), hw(idx_h), hk(seq_len * idx_d);
    for (auto& x : hq) x = f32_to_bf16(nd(rng));
    for (auto& x : hw) x = f32_to_bf16(std::abs(nd(rng)) + 0.1f);
    for (auto& x : hk) x = f32_to_bf16(nd(rng));

    // CPU exact scores & top-2048 set
    float w_scale = 1.0f / std::sqrt((float)(idx_h * idx_d));
    std::vector<std::pair<float, int>> sc(seq_len);
    for (int j = 0; j < seq_len; ++j) {
        float tot = 0;
        for (int h = 0; h < idx_h; ++h) {
            float dot = 0;
            for (int d = 0; d < idx_d; ++d) dot += bf16_to_f32(hq[h * idx_d + d]) * bf16_to_f32(hk[j * idx_d + d]);
            tot += (bf16_to_f32(hw[h]) * w_scale) * std::max(0.0f, dot);
        }
        sc[j] = {tot, j};
    }
    std::sort(sc.begin(), sc.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    float ref_min_topk = sc[topk - 1].first;

    __nv_bfloat16 *dq, *dw, *dk;
    float* dsc; int32_t* dtk;
    cudaMalloc(&dq, hq.size() * 2); cudaMalloc(&dw, hw.size() * 2); cudaMalloc(&dk, hk.size() * 2);
    cudaMalloc(&dsc, seq_len * 4); cudaMalloc(&dtk, topk * 4);
    cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dk, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice);

    nc_dsa_indexer_topk(dq, dw, dk, dsc, dtk, seq_len - 1, 1, idx_h, idx_d, topk, 0);
    cudaDeviceSynchronize();
    std::vector<int32_t> gpu_idx(topk);
    std::vector<float> gpu_sc(seq_len);
    cudaMemcpy(gpu_idx.data(), dtk, topk * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(gpu_sc.data(), dsc, seq_len * 4, cudaMemcpyDeviceToHost);

    int bad = 0;
    for (int i = 0; i < topk; ++i) {
        int id = gpu_idx[i];
        if (id < 0 || id >= seq_len || gpu_sc[id] + 1e-4f < ref_min_topk) bad++;
    }
    std::printf("[PASS/CHECK] DSA Lightning Indexer top-2048 over %d tokens: bad=%d\n", seq_len, bad);
    cudaFree(dq); cudaFree(dw); cudaFree(dk); cudaFree(dsc); cudaFree(dtk);
    return bad == 0;
}


static bool test_fp8_block32_linear() {
    // Test native FP8-E4M3FN block-32 UE8M0 CUDA GEMV (M=1) and GEMM (M=8) against exact CPU reference!
    const int M = 8, N = 128, K = 256;
    std::mt19937 rng(4242);
    std::vector<uint8_t> h_fp8(N * K), h_e8m0(N * (K / 32));
    for (auto& b : h_fp8) {
        uint8_t u = (uint8_t)(rng() & 0xFF);
        if ((u & 0x7F) == 0x7F) u = 0x7E; // avoid E4M3FN NaN
        b = u;
    }
    for (auto& b : h_e8m0) b = (uint8_t)(122 + (rng() % 8));

    auto fp8_to_f32 = [](uint8_t b) -> float {
        uint32_t e = (b >> 3) & 0x0Fu, m = b & 0x07u;
        if (e == 0u) { float v = (float)m / 512.0f; return (b & 0x80u) ? -v : v; }
        uint32_t bits = ((uint32_t)(b & 0x80u) << 24) | ((e + 120u) << 23) | (m << 20);
        float f; std::memcpy(&f, &bits, 4); return f;
    };
    auto e8m0_f32 = [](uint8_t e) -> float {
        if (e == 0) return 0.0f;
        uint32_t bits = (uint32_t)e << 23;
        float f; std::memcpy(&f, &bits, 4); return f;
    };

    std::normal_distribution<float> nd(0.0f, 0.2f);
    std::vector<uint16_t> h_a(M * K);
    for (auto& x : h_a) x = f32_to_bf16(nd(rng));

    std::vector<float> ref(M * N, 0.0f);
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            float acc = 0.0f;
            for (int k = 0; k < K; ++k) {
                float w = fp8_to_f32(h_fp8[n * K + k]) * e8m0_f32(h_e8m0[n * (K / 32) + (k / 32)]);
                acc += bf16_to_f32(h_a[m * K + k]) * w;
            }
            ref[m * N + n] = acc;
        }
    }

    cublasHandle_t handle; cublasCreate(&handle);
    __nv_bfloat16 *da, *ddeq; uint8_t *dw, *ds; float *dc;
    cudaMalloc(&da, M * K * 2); cudaMalloc(&ddeq, N * K * 2);
    cudaMalloc(&dw, N * K); cudaMalloc(&ds, N * (K / 32)); cudaMalloc(&dc, M * N * 4);
    cudaMemcpy(da, h_a.data(), M * K * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dw, h_fp8.data(), N * K, cudaMemcpyHostToDevice);
    cudaMemcpy(ds, h_e8m0.data(), N * (K / 32), cudaMemcpyHostToDevice);

    NcLinearWeight W{}; W.qtype = NcQuantType::FP8_B32; W.fp8 = dw; W.e8m0 = ds; W.N = N; W.K = K; W.is_fp8 = true;
    // M=1 GEMV path
    nc_linear_f32(handle, da, W, dc, 1, ddeq, 0);
    cudaDeviceSynchronize();
    std::vector<float> g1(N);
    cudaMemcpy(g1.data(), dc, N * 4, cudaMemcpyDeviceToHost);
    double max_d1 = 0, norm1 = 0;
    for (int n = 0; n < N; ++n) { max_d1 = std::max(max_d1, (double)std::abs(g1[n] - ref[n])); norm1 += ref[n]*ref[n]; }

    // M=6 GEMV path with scratch=nullptr (verifies --mtp-depth 5 never touches d_fp8_deq!)
    nc_linear_f32(handle, da, W, dc, 6, nullptr, 0);
    cudaDeviceSynchronize();
    std::vector<float> g6(6 * N);
    cudaMemcpy(g6.data(), dc, 6 * N * 4, cudaMemcpyDeviceToHost);
    double dot6 = 0, na6 = 0, nb6 = 0;
    for (int i = 0; i < 6 * N; ++i) { dot6 += g6[i]*ref[i]; na6 += g6[i]*g6[i]; nb6 += ref[i]*ref[i]; }
    double cos6 = dot6 / (std::sqrt(na6 * nb6) + 1e-12);

    // M=8 GEMM dequant+cuBLAS path
    nc_linear_f32(handle, da, W, dc, M, ddeq, 0);
    cudaDeviceSynchronize();
    std::vector<float> g8(M * N);
    cudaMemcpy(g8.data(), dc, M * N * 4, cudaMemcpyDeviceToHost);
    double dot = 0, na = 0, nb = 0;
    for (int i = 0; i < M * N; ++i) { dot += g8[i]*ref[i]; na += g8[i]*g8[i]; nb += ref[i]*ref[i]; }
    double cos8 = dot / (std::sqrt(na * nb) + 1e-12);

    std::printf("[PASS/CHECK] FP8-E4M3 block-32 CUDA GEMV(M=1) rel=%.2e | GEMV(M=6,null-scratch) cos=%.7f | GEMM(M=8) cos=%.7f\n",
                max_d1 / (std::sqrt(norm1) + 1e-12), cos6, cos8);
    cudaFree(da); cudaFree(ddeq); cudaFree(dw); cudaFree(ds); cudaFree(dc);
    cublasDestroy(handle);
    return (max_d1 / (std::sqrt(norm1) + 1e-12) < 1e-4) && (cos6 > 0.99999) && (cos8 > 0.99999);
}

static bool test_grouped_cpu_mxfp4() {
    // Verify grouped 5-token AVX2 MXFP4 matches 5 independent single-token calls bit-for-bit!
    std::mt19937 rng(31415);
    const int T = 5, L = 768, I = 4096;
    std::vector<uint8_t> w1p(I * (L/2)), w1s(I * (L/32)), w2p(L * (I/2)), w2s(L * (I/32));
    for (auto& b : w1p) b = (uint8_t)(rng() & 0xFF);
    for (auto& b : w1s) b = (uint8_t)(122 + (rng() % 6));
    for (auto& b : w2p) b = (uint8_t)(rng() & 0xFF);
    for (auto& b : w2s) b = (uint8_t)(122 + (rng() % 6));
    std::normal_distribution<float> nd(0.0f, 0.25f);
    std::vector<float> lat(T * L);
    for (auto& x : lat) x = nd(rng);

    CpuMxfp4Pool pool(4);
    std::vector<float> out_single(T * L, 0.0f), out_grp(T * L, 0.0f);
    std::vector<CpuExpertTask> tasks(T);
    CpuExpertGroup grp;
    grp.fmt = ExpertFmt::MXFP4;
    grp.w1_packed = w1p.data(); grp.w1_scale = w1s.data();
    grp.w2_packed = w2p.data(); grp.w2_scale = w2s.data();
    grp.count = T;
    for (int t = 0; t < T; ++t) {
        float w = 0.2f * (t + 1);
        tasks[t] = {w1p.data(), w1s.data(), w2p.data(), w2s.data(), lat.data() + t * L, w, t};
        grp.token_idx[t] = t;
        grp.weight[t] = w;
    }
    pool.run_tasks(tasks.data(), T, out_single.data(), T, L, I, 16.0f);
    pool.run_groups(&grp, 1, lat.data(), out_grp.data(), T, L, I, 16.0f);

    double max_d = 0, nrm = 0;
    for (int i = 0; i < T * L; ++i) { max_d = std::max(max_d, (double)std::abs(out_single[i] - out_grp[i])); nrm += out_single[i]*out_single[i]; }
    double rel = max_d / (std::sqrt(nrm) + 1e-12);
    const double max_rel = (pool.isa_mode() == Mxfp4IsaMode::AVX512_HYBRID) ? 2e-3 : 1e-5;
    std::printf("[%s] Grouped 5-tok %s MXFP4 vs single-tok: rel=%.2e max_abs=%.6f\n",
                rel < max_rel ? "PASS/CHECK" : "FAIL", active_mxfp4_cpu_isa(), rel, max_d);
    if (rel >= max_rel) return false;

    // Also verify uncapped count=37 (>8, non-multiple of 8) + parallel Phase 3 merge (37*768=28416 >= 4096)
    const int T37 = 37;
    std::vector<float> lat37(T37 * L);
    for (auto& x : lat37) x = nd(rng);
    std::vector<float> out_s37(T37 * L, 0.0f), out_g37(T37 * L, 0.0f);
    std::vector<CpuExpertTask> tasks37(T37);
    std::vector<int> ext_t(T37);
    std::vector<float> ext_w(T37);
    for (int t = 0; t < T37; ++t) {
        float w = 0.05f * (float)((t % 11) + 1);
        tasks37[t] = {w1p.data(), w1s.data(), w2p.data(), w2s.data(), lat37.data() + (size_t)t * L, w, t};
        ext_t[t] = t;
        ext_w[t] = w;
    }
    CpuExpertGroup grp37;
    grp37.fmt = ExpertFmt::MXFP4;
    grp37.w1_packed = w1p.data(); grp37.w1_scale = w1s.data();
    grp37.w2_packed = w2p.data(); grp37.w2_scale = w2s.data();
    grp37.count = T37;
    grp37.ext_token_idx = ext_t.data();
    grp37.ext_weight = ext_w.data();
    pool.run_tasks(tasks37.data(), T37, out_s37.data(), T37, L, I, 16.0f);
    pool.run_groups(&grp37, 1, lat37.data(), out_g37.data(), T37, L, I, 16.0f);
    double max_d37 = 0, nrm37 = 0;
    for (int i = 0; i < T37 * L; ++i) {
        max_d37 = std::max(max_d37, (double)std::abs(out_s37[i] - out_g37[i]));
        nrm37 += (double)out_s37[i] * out_s37[i];
    }
    double rel37 = max_d37 / (std::sqrt(nrm37) + 1e-12);
    std::printf("[%s] Grouped 37-tok (uncapped+parMerge) %s MXFP4 vs single-tok: rel=%.2e max_abs=%.6f\n",
                rel37 < max_rel ? "PASS/CHECK" : "FAIL", active_mxfp4_cpu_isa(), rel37, max_d37);
    if (rel37 >= max_rel) return false;

    // Also verify Fused Phase-4 path (n_groups = 16 >= 2*threads, mixed cnt=1..19) against exact single-tok ref!
    const int NG = 16;
    std::vector<CpuExpertGroup> fgrps(NG);
    std::vector<int> f_toks;
    std::vector<float> f_wts;
    std::vector<int> f_offs(NG);
    std::vector<CpuExpertTask> f_tasks;
    for (int g = 0; g < NG; ++g) {
        int c = 1 + (g * 5) % 19;  // tests cnt=1, 6, 11, 16, 2, 7, 12, 17, 3, ...
        fgrps[g].fmt = ExpertFmt::MXFP4;
        fgrps[g].w1_packed = w1p.data(); fgrps[g].w1_scale = w1s.data();
        fgrps[g].w2_packed = w2p.data(); fgrps[g].w2_scale = w2s.data();
        fgrps[g].count = c;
        f_offs[g] = (int)f_toks.size();
        for (int m = 0; m < c; ++m) {
            int tk = (g * 3 + m) % T37;
            float wt = 0.04f * (float)((m % 7) + 1);
            f_toks.push_back(tk);
            f_wts.push_back(wt);
            f_tasks.push_back({w1p.data(), w1s.data(), w2p.data(), w2s.data(), lat37.data() + (size_t)tk * L, wt, tk});
        }
    }
    for (int g = 0; g < NG; ++g) {
        fgrps[g].ext_token_idx = f_toks.data() + f_offs[g];
        fgrps[g].ext_weight    = f_wts.data() + f_offs[g];
    }
    std::vector<float> out_fref(T37 * L, 0.0f), out_ffused(T37 * L, 0.0f);
    pool.run_tasks(f_tasks.data(), (int)f_tasks.size(), out_fref.data(), T37, L, I, 16.0f);
    pool.run_groups(fgrps.data(), NG, lat37.data(), out_ffused.data(), T37, L, I, 16.0f);
    double max_df = 0, nrmf = 0;
    for (int i = 0; i < T37 * L; ++i) {
        max_df = std::max(max_df, (double)std::abs(out_fref[i] - out_ffused[i]));
        nrmf += (double)out_fref[i] * out_fref[i];
    }
    double relf = max_df / (std::sqrt(nrmf) + 1e-12);
    std::printf("[%s] Fused Phase-4 (16 grps, cnt=1..19) %s MXFP4 vs ref: rel=%.2e max_abs=%.6f\n",
                relf < max_rel ? "PASS/CHECK" : "FAIL", active_mxfp4_cpu_isa(), relf, max_df);
    return relf < max_rel;
}

static bool test_grouped_gpu_vs_cpu_mxfp4() {
    // Verify 0B-SMEM uint4 grouped GPU MXFP4 (w1 8-lane + w2 32-lane) matches AVX2 CPU ref across 5 tokens!
    std::mt19937 rng(27182);
    const int T = 5, L = 768, I = 4096;
    std::vector<uint8_t> w1p(I * (L/2)), w1s(I * (L/32)), w2p(L * (I/2)), w2s(L * (I/32));
    for (auto& b : w1p) b = (uint8_t)(rng() & 0xFF);
    for (auto& b : w1s) b = (uint8_t)(122 + (rng() % 5));
    for (auto& b : w2p) b = (uint8_t)(rng() & 0xFF);
    for (auto& b : w2s) b = (uint8_t)(122 + (rng() % 5));

    std::normal_distribution<float> nd(0.0f, 0.25f);
    std::vector<float> lat_f32(T * L);
    std::vector<__nv_bfloat16> lat_bf16(T * L);
    for (int i = 0; i < T * L; ++i) {
        lat_bf16[i] = __float2bfloat16(nd(rng));
        lat_f32[i] = __bfloat162float(lat_bf16[i]);
    }

    std::vector<int32_t> tok_ids = {0, 1, 2, 3, 4};
    std::vector<float> wts = {0.35f, 0.50f, 0.65f, 0.80f, 0.95f};

    CpuMxfp4Pool pool(4);
    CpuExpertGroup cg;
    cg.fmt = ExpertFmt::MXFP4;
    cg.w1_packed = w1p.data(); cg.w1_scale = w1s.data();
    cg.w2_packed = w2p.data(); cg.w2_scale = w2s.data();
    cg.count = T;
    for (int t = 0; t < T; ++t) { cg.token_idx[t] = tok_ids[t]; cg.weight[t] = wts[t]; }
    std::vector<float> cpu_out(T * L, 0.0f);
    pool.run_groups(&cg, 1, lat_f32.data(), cpu_out.data(), T, L, I, 16.0f);

    uint8_t *dw1p, *dw1s, *dw2p, *dw2s;
    __nv_bfloat16 *dlat, *dinter;
    int32_t *dtoks;
    float *dwts, *daccum;
    GpuExpertGroup *dgrp;
    cudaMalloc(&dw1p, w1p.size()); cudaMalloc(&dw1s, w1s.size());
    cudaMalloc(&dw2p, w2p.size()); cudaMalloc(&dw2s, w2s.size());
    cudaMalloc(&dlat, T * L * 2); cudaMalloc(&dinter, T * I * 2);
    cudaMalloc(&dtoks, T * 4); cudaMalloc(&dwts, T * 4); cudaMalloc(&daccum, T * L * 4);
    cudaMalloc(&dgrp, sizeof(GpuExpertGroup));
    cudaMemcpy(dw1p, w1p.data(), w1p.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dw1s, w1s.data(), w1s.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dw2p, w2p.data(), w2p.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dw2s, w2s.data(), w2s.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dlat, lat_bf16.data(), T * L * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dtoks, tok_ids.data(), T * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dwts, wts.data(), T * 4, cudaMemcpyHostToDevice);
    cudaMemset(daccum, 0, T * L * 4);
    GpuExpertGroup hgrp{dw1p, dw1s, dw2p, dw2s, 0, T};
    cudaMemcpy(dgrp, &hgrp, sizeof(GpuExpertGroup), cudaMemcpyHostToDevice);

    nc_mxfp4_experts_gpu_grouped(dlat, dgrp, 1, dtoks, dwts, dinter, daccum, L, I, 16.0f, 0);
    cudaDeviceSynchronize();
    std::vector<float> gpu_out(T * L);
    cudaMemcpy(gpu_out.data(), daccum, T * L * 4, cudaMemcpyDeviceToHost);

    double dot = 0, na = 0, nb = 0, max_d = 0;
    for (int i = 0; i < T * L; ++i) {
        dot += (double)cpu_out[i] * gpu_out[i];
        na  += (double)cpu_out[i] * cpu_out[i];
        nb  += (double)gpu_out[i] * gpu_out[i];
        max_d = std::max(max_d, (double)std::abs(cpu_out[i] - gpu_out[i]));
    }
    double cos_v = dot / (std::sqrt(na * nb) + 1e-12);
    const bool multi_vnni = (pool.isa_mode() == Mxfp4IsaMode::AVX512_VNNI ||
                             pool.isa_mode() == Mxfp4IsaMode::AVX512_HYBRID);
    const double min_cos = multi_vnni ? 0.9999 : 0.999999;
    std::printf("[%s] Grouped 5-tok GPU(0B-smem uint4) vs CPU(%s) MXFP4: cos=%.7f max_abs=%.6f\n",
                cos_v > min_cos ? "PASS/CHECK" : "FAIL", active_mxfp4_cpu_isa(), cos_v, max_d);
    cudaFree(dw1p); cudaFree(dw1s); cudaFree(dw2p); cudaFree(dw2s);
    cudaFree(dlat); cudaFree(dinter); cudaFree(dtoks); cudaFree(dwts); cudaFree(daccum); cudaFree(dgrp);
    return cos_v > min_cos;
}

static bool test_sk_gpu_vs_cpu_parity() {
    // Verify native CUDA fwht64 + Q8_1_G64 + STRATA_DP4A S4_K/S3_K/S2_K against Strata CPU sk_codecs.cpp!
    std::mt19937 rng(7777);
    const int N = 128, K = 1536; // Flash-422B exact latent_dim=1536 (6 superblocks of 256)
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<float> x(K);
    for (auto& v : x) v = nd(rng);

    std::vector<float> rot(K);
    std::vector<strata::quant::sk::BlockQ8_1_G64> xq_cpu(K / 64);
    strata::quant::sk::fwht64_f32(x.data(), rot.data(), K);
    strata::quant::sk::quantize_q8_1_g64(rot.data(), xq_cpu.data(), K);

    float *dx, *dout;
    NcBlockQ8_1_G64* dxq;
    cudaMalloc(&dx, K * 4);
    cudaMalloc(&dxq, (K / 64) * sizeof(NcBlockQ8_1_G64));
    cudaMalloc(&dout, N * 4);
    cudaMemcpy(dx, x.data(), K * 4, cudaMemcpyHostToDevice);
    nc_fwht64_quant_q8_1_gpu(dx, dxq, 1, K, 0);

    bool all_ok = true;
    const int bits_list[3] = {4, 3, 2};
    const strata::quant::sk::SkCode codes[3] = {
        strata::quant::sk::SkCode::S4_K, strata::quant::sk::SkCode::S3_K, strata::quant::sk::SkCode::S2_K
    };
    for (int ci = 0; ci < 3; ++ci) {
        size_t sb = strata::quant::sk::superblock_bytes(codes[ci]);
        std::vector<uint8_t> w((size_t)N * (K / 256) * sb);
        for (int r = 0; r < N; ++r) {
            for (int s = 0; s < K / 256; ++s) {
                uint8_t* blk = w.data() + ((size_t)r * (K / 256) + s) * sb;
                __half dh = __float2half(0.15f + 0.02f * (rng() % 10));
                std::memcpy(blk, &dh, 2);
                for (int g = 0; g < 4; ++g) blk[2 + g] = (uint8_t)(40 + (rng() % 200));
                for (size_t j = 6; j < sb; ++j) blk[j] = (uint8_t)(rng() & 0xFF);
            }
        }
        std::vector<float> ref(N);
        for (int r = 0; r < N; ++r) {
            ref[r] = strata::quant::sk::dot_sk_q8_1_row(w.data() + (size_t)r * (K / 256) * sb, codes[ci], xq_cpu.data(), K);
        }
        uint8_t* dw;
        cudaMalloc(&dw, w.size());
        cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice);
        nc_sk_gemv_gpu(dw, bits_list[ci], dxq, dout, N, K, 0);
        cudaDeviceSynchronize();
        std::vector<float> got(N);
        cudaMemcpy(got.data(), dout, N * 4, cudaMemcpyDeviceToHost);
        cudaFree(dw);

        double dot = 0, na = 0, nb = 0, md = 0;
        for (int r = 0; r < N; ++r) {
            dot += (double)ref[r] * got[r];
            na += (double)ref[r] * ref[r];
            nb += (double)got[r] * got[r];
            md = std::max(md, (double)std::abs(ref[r] - got[r]));
        }
        double cos_v = dot / (std::sqrt(na * nb) + 1e-12);
        std::printf("[PASS/CHECK] CUDA S%d_K (fwht64+DP4A) vs CPU sk_codecs: cos=%.7f max_abs=%.6f\n", bits_list[ci], cos_v, md);
        if (cos_v < 0.99999) all_ok = false;
    }
    cudaFree(dx); cudaFree(dxq); cudaFree(dout);
    return all_ok;
}

static bool test_parallel_moe_router() {
    // Verify 256-thread parallel k_moe_router_topk_par matches CPU ref bit-for-bit in score AND logit bias spaces!
    std::mt19937 rng(999);
    const int T = 4, E = 512, K = 10;
    std::normal_distribution<float> nd(0.0f, 1.5f);
    std::vector<float> logits(T * E), bias(E);
    for (auto& v : logits) v = nd(rng);
    for (auto& v : bias) v = 0.05f * nd(rng);
    // Inject an exact tie to verify smaller-index deterministic tie-breaking!
    logits[10] = logits[400] = 3.0f;
    bias[10] = bias[400] = 0.0f;

    float *dl, *db, *dw;
    int32_t *di;
    cudaMalloc(&dl, T * E * 4); cudaMalloc(&db, E * 4);
    cudaMalloc(&di, T * K * 4); cudaMalloc(&dw, T * K * 4);
    cudaMemcpy(dl, logits.data(), T * E * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(db, bias.data(), E * 4, cudaMemcpyHostToDevice);

    bool ok = true;
    for (int mode = 0; mode < 2; ++mode) {
        bool score_space = (mode == 0);
        nc_moe_router_topk(dl, db, di, dw, T, E, K, 3.16f, score_space, 0);
        cudaDeviceSynchronize();
        std::vector<int32_t> gids(T * K);
        std::vector<float> gwts(T * K);
        cudaMemcpy(gids.data(), di, T * K * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(gwts.data(), dw, T * K * 4, cudaMemcpyDeviceToHost);

        int mismatches = 0;
        double max_wd = 0;
        for (int t = 0; t < T; ++t) {
            std::vector<std::pair<float, int>> keys(E);
            std::vector<float> sc(E);
            for (int e = 0; e < E; ++e) {
                float lg = logits[t * E + e];
                sc[e] = 1.0f / (1.0f + std::exp(-lg));
                keys[e] = {score_space ? (sc[e] + bias[e]) : (lg + bias[e]), -e};
            }
            std::sort(keys.begin(), keys.end(), std::greater<>());
            float sw = 0;
            for (int k = 0; k < K; ++k) sw += sc[-keys[k].second];
            for (int k = 0; k < K; ++k) {
                int re = -keys[k].second;
                float rw = sc[re] * (3.16f / sw);
                if (gids[t * K + k] != re) mismatches++;
                max_wd = std::max(max_wd, (double)std::abs(gwts[t * K + k] - rw));
            }
        }
        std::printf("[PASS/CHECK] Parallel MoE router (%s bias): id_mismatch=%d max_w_diff=%.2e\n",
                    score_space ? "score" : "logit", mismatches, max_wd);
        if (mismatches > 0 || max_wd > 1e-5) ok = false;
    }
    cudaFree(dl); cudaFree(db); cudaFree(di); cudaFree(dw);
    return ok;
}

// Helper: fill deterministic valid blocks for any K-quant format (valid non-NaN/Inf FP16 scales!)
static uint16_t ut_f32_to_f16(float x) {
    uint32_t u = 0; std::memcpy(&u, &x, 4);
    uint32_t sign = (u >> 16) & 0x8000u;
    int exp = (int)((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = (u >> 13) & 0x03FFu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7BFFu);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | mant);
}

static void fill_valid_kquant(NcQuantType qt, uint8_t* dst, int rows, int K, std::mt19937& rng) {
    const size_t rb = nc_qtype_row_bytes(qt, K);
    std::uniform_int_distribution<int> bd(0, 255);
    std::uniform_real_distribution<float> sd(0.01f, 0.15f);
    for (int r = 0; r < rows; ++r) {
        uint8_t* row = dst + (size_t)r * rb;
        for (size_t i = 0; i < rb; ++i) row[i] = (uint8_t)bd(rng);
        if (qt == NcQuantType::Q4_K || qt == NcQuantType::Q5_K) {
            const size_t sb_b = (qt == NcQuantType::Q4_K) ? 144u : 176u;
            for (int sb = 0; sb < K / 256; ++sb) {
                uint8_t* p = row + (size_t)sb * sb_b;
                uint16_t d = ut_f32_to_f16(sd(rng)), dm = ut_f32_to_f16(sd(rng));
                std::memcpy(p + 0, &d, 2);
                std::memcpy(p + 2, &dm, 2);
            }
        } else if (qt == NcQuantType::Q6_K) {
            for (int sb = 0; sb < K / 256; ++sb) {
                uint8_t* p = row + (size_t)sb * 210u;
                uint16_t d = ut_f32_to_f16(sd(rng));
                std::memcpy(p + 208, &d, 2);
            }
        } else if (qt == NcQuantType::Q3_K) {
            for (int sb = 0; sb < K / 256; ++sb) {
                uint8_t* p = row + (size_t)sb * 110u;
                uint16_t d = ut_f32_to_f16(sd(rng));
                std::memcpy(p + 108, &d, 2);
            }
        } else if (qt == NcQuantType::Q8_0) {
            for (int b = 0; b < K / 32; ++b) {
                uint8_t* p = row + (size_t)b * 34u;
                uint16_t d = ut_f32_to_f16(sd(rng));
                std::memcpy(p + 0, &d, 2);
            }
        } else if (qt == NcQuantType::IQ2_XXS || qt == NcQuantType::IQ2_XS || qt == NcQuantType::IQ3_XXS ||
                   qt == NcQuantType::IQ2_S || qt == NcQuantType::IQ3_S || qt == NcQuantType::IQ4_XS ||
                   qt == NcQuantType::IQ1_S) {
            const size_t bb = nc_qtype_block_bytes(qt);
            for (int sb = 0; sb < K / 256; ++sb) {
                uint8_t* p = row + (size_t)sb * bb;
                uint16_t d = ut_f32_to_f16(sd(rng));
                std::memcpy(p + 0, &d, 2);
            }
        } else if (qt == NcQuantType::IQ4_NL || qt == NcQuantType::Q4_0 || qt == NcQuantType::Q5_0) {
            const size_t bb = nc_qtype_block_bytes(qt);
            for (int b = 0; b < K / 32; ++b) {
                uint8_t* p = row + (size_t)b * bb;
                uint16_t d = ut_f32_to_f16(sd(rng));
                std::memcpy(p + 0, &d, 2);
            }
        } else if (qt == NcQuantType::Q4_1 || qt == NcQuantType::Q5_1) {
            const size_t bb = nc_qtype_block_bytes(qt);
            for (int b = 0; b < K / 32; ++b) {
                uint8_t* p = row + (size_t)b * bb;
                uint16_t d = ut_f32_to_f16(sd(rng));
                uint16_t m = ut_f32_to_f16(sd(rng) * 0.25f);
                std::memcpy(p + 0, &d, 2);
                std::memcpy(p + 2, &m, 2);
            }
        } else if (qt == NcQuantType::IQ1_M) {
            for (int sb = 0; sb < K / 256; ++sb) {
                uint8_t* p = row + (size_t)sb * 56u;
                uint16_t sc3 = 0x3C00u; // fp16 1.0 in top 4 bits (0x3000 -> 0.5)
                std::memcpy(p + 54, &sc3, 2);
            }
        } else if (qt == NcQuantType::Q2_K) {
            for (int sb = 0; sb < K / 256; ++sb) {
                uint8_t* p = row + (size_t)sb * 84u;
                uint16_t d = ut_f32_to_f16(sd(rng));
                uint16_t dm = ut_f32_to_f16(sd(rng) * 0.25f);
                std::memcpy(p + 80, &d, 2);
                std::memcpy(p + 82, &dm, 2);
            }
        }
    }
}

static bool test_kquant_cuda_and_cpu_parity() {
    std::mt19937 rng(202607);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    cublasHandle_t cublas = nullptr;
    cublasCreate(&cublas);

    const NcQuantType qts[19] = {
        NcQuantType::Q4_K, NcQuantType::Q6_K, NcQuantType::Q5_K, NcQuantType::Q3_K, NcQuantType::Q8_0,
        NcQuantType::Q4_0, NcQuantType::Q4_1, NcQuantType::Q5_0, NcQuantType::Q5_1,
        NcQuantType::Q2_K, NcQuantType::IQ2_XXS, NcQuantType::IQ2_XS, NcQuantType::IQ2_S,
        NcQuantType::IQ3_XXS, NcQuantType::IQ3_S, NcQuantType::IQ4_NL, NcQuantType::IQ4_XS,
        NcQuantType::IQ1_S, NcQuantType::IQ1_M
    };
    const int N = 128, K = 768;
    const int M_list[4] = {1, 4, 6, 16};
    bool ok = true;

    for (NcQuantType qt : qts) {
        const size_t rb = nc_qtype_row_bytes(qt, K);
        std::vector<uint8_t> h_w((size_t)N * rb);
        fill_valid_kquant(qt, h_w.data(), N, K, rng);

        // Reference FP32 weights
        std::vector<float> w_f32((size_t)N * K);
        for (int n = 0; n < N; ++n) {
            nc_dq::dequant_row_f32(qt, h_w.data() + (size_t)n * rb, w_f32.data() + (size_t)n * K, K);
        }

        uint8_t *d_w = nullptr, *d_act = nullptr;
        __nv_bfloat16 *d_a = nullptr, *d_c_bf16 = nullptr, *d_deq = nullptr;
        float *d_c_f32 = nullptr;
        cudaMalloc(&d_w, h_w.size());
        cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice);
        cudaMalloc(&d_a, 16 * K * 2);
        cudaMalloc(&d_c_bf16, 16 * N * 2);
        cudaMalloc(&d_c_f32, 16 * N * 4);
        cudaMalloc(&d_deq, (size_t)N * K * 2 + 16 * (K + N) * 2);
        cudaMalloc(&d_act, 6 * nc_act_img_col_bytes(K));

        NcLinearWeight lw;
        lw.qtype = qt; lw.raw = d_w; lw.N = N; lw.K = K;

        double min_cos = 1.0;
        for (int M : M_list) {
            if (M > 6 && qt != NcQuantType::Q4_K && qt != NcQuantType::Q6_K &&
                qt != NcQuantType::Q5_K && qt != NcQuantType::Q3_K && qt != NcQuantType::Q8_0) continue;
            std::vector<uint16_t> h_a((size_t)M * K);
            std::vector<float> a_f32((size_t)M * K);
            for (int i = 0; i < M * K; ++i) {
                h_a[i] = f32_to_bf16(dist(rng));
                a_f32[i] = bf16_to_f32(h_a[i]);
            }
            cudaMemcpy(d_a, h_a.data(), (size_t)M * K * 2, cudaMemcpyHostToDevice);

            // FP32 reference C = A @ W^T
            std::vector<float> ref((size_t)M * N, 0.0f);
            for (int m = 0; m < M; ++m) {
                for (int n = 0; n < N; ++n) {
                    double acc = 0.0;
                    for (int k = 0; k < K; ++k) acc += (double)a_f32[m * K + k] * (double)w_f32[n * K + k];
                    ref[m * N + n] = (float)acc;
                }
            }

            nc_linear(cublas, d_a, lw, d_c_bf16, M, d_deq, nullptr, nullptr, d_act);
            nc_linear_f32(cublas, d_a, lw, d_c_f32, M, d_deq, nullptr, nullptr, d_act);
            cudaDeviceSynchronize();

            std::vector<uint16_t> g_bf16((size_t)M * N);
            std::vector<float> g_f32((size_t)M * N);
            cudaMemcpy(g_bf16.data(), d_c_bf16, (size_t)M * N * 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(g_f32.data(), d_c_f32, (size_t)M * N * 4, cudaMemcpyDeviceToHost);

            double dot1 = 0, na1 = 0, nb1 = 0, dot2 = 0, nb2 = 0;
            for (int i = 0; i < M * N; ++i) {
                double r = ref[i], b = bf16_to_f32(g_bf16[i]), f = g_f32[i];
                dot1 += r * b; na1 += r * r; nb1 += b * b;
                dot2 += r * f; nb2 += f * f;
            }
            double c1 = dot1 / (std::sqrt(na1 * nb1) + 1e-12);
            double c2 = dot2 / (std::sqrt(na1 * nb2) + 1e-12);
            min_cos = std::min(min_cos, std::min(c1, c2));
        }

        // Also test Batched (T=1), Shared-Memory 8-Warp Grouped (T=5), and CPU AVX2 MoE on (qt, qt)!
        const int L = 768, I = 1024, T = 5;
        const size_t w1b = (size_t)I * nc_qtype_row_bytes(qt, L);
        const size_t w2b = (size_t)L * nc_qtype_row_bytes(qt, I);
        std::vector<uint8_t> hw1(w1b), hw2(w2b);
        fill_valid_kquant(qt, hw1.data(), I, L, rng);
        fill_valid_kquant(qt, hw2.data(), L, I, rng);

        std::vector<uint16_t> h_lat_bf16((size_t)T * L);
        std::vector<float> h_lat_f32((size_t)T * L), cpu_out((size_t)T * L, 0.0f);
        for (int i = 0; i < T * L; ++i) {
            h_lat_bf16[i] = f32_to_bf16(dist(rng) * 0.5f);
            h_lat_f32[i] = bf16_to_f32(h_lat_bf16[i]);
        }

        CpuExpertGroup cg;
        cg.fmt = ExpertFmt::KQUANT; cg.w1_qtype = qt; cg.w2_qtype = qt;
        cg.w1_packed = hw1.data(); cg.w2_packed = hw2.data();
        cg.count = T;
        for (int t = 0; t < T; ++t) { cg.token_idx[t] = t; cg.weight[t] = 0.7f + 0.1f * t; }
        CpuMxfp4Pool pool(4);
        pool.run_groups(&cg, 1, h_lat_f32.data(), cpu_out.data(), T, L, I, 16.0f);

        uint8_t *dw1 = nullptr, *dw2 = nullptr, *d_lat_q8 = nullptr, *d_glat_q8 = nullptr, *d_inter_q8 = nullptr;
        __nv_bfloat16 *d_lat = nullptr, *d_inter = nullptr;
        float *d_acc = nullptr, *d_wt = nullptr;
        int32_t *d_tok = nullptr;
        GpuExpertGroup *d_grp = nullptr;
        const uint8_t **d_p1 = nullptr, **d_p2 = nullptr;
        cudaMalloc(&dw1, w1b); cudaMalloc(&dw2, w2b);
        cudaMemcpy(dw1, hw1.data(), w1b, cudaMemcpyHostToDevice);
        cudaMemcpy(dw2, hw2.data(), w2b, cudaMemcpyHostToDevice);
        cudaMalloc(&d_lat, (size_t)T * L * 2);
        cudaMemcpy(d_lat, h_lat_bf16.data(), (size_t)T * L * 2, cudaMemcpyHostToDevice);
        cudaMalloc(&d_inter, (size_t)T * I * 2);
        cudaMalloc(&d_acc, (size_t)T * L * 4);
        cudaMalloc(&d_lat_q8, (size_t)T * nc_act_img_col_bytes(L));
        cudaMalloc(&d_glat_q8, (size_t)T * nc_act_img_col_bytes(L));
        cudaMalloc(&d_inter_q8, (size_t)T * nc_act_img_col_bytes(I));
        cudaMalloc(&d_tok, (size_t)T * 4);
        cudaMalloc(&d_wt, (size_t)T * 4);
        cudaMalloc(&d_grp, sizeof(GpuExpertGroup));
        cudaMalloc(&d_p1, sizeof(void*)); cudaMalloc(&d_p2, sizeof(void*));

        // 1) Shared-memory 8-warp grouped MoE (T=5)
        cudaMemset(d_acc, 0, (size_t)T * L * 4);
        GpuExpertGroup hgrp{dw1, nullptr, dw2, nullptr, 0, T};
        cudaMemcpy(d_grp, &hgrp, sizeof(hgrp), cudaMemcpyHostToDevice);
        cudaMemcpy(d_tok, cg.token_idx, (size_t)T * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_wt, cg.weight, (size_t)T * 4, cudaMemcpyHostToDevice);
        nc_kquant_experts_gpu_grouped(qt, qt, d_lat, T, d_grp, 1, T, d_tok, d_wt,
                                      d_inter, d_lat_q8, d_glat_q8, d_inter_q8, d_acc, L, I, 16.0f, nullptr);
        cudaDeviceSynchronize();
        std::vector<float> gpu_grp((size_t)T * L);
        cudaMemcpy(gpu_grp.data(), d_acc, (size_t)T * L * 4, cudaMemcpyDeviceToHost);

        // 2) Batched MoE (T=1, tok 0)
        cudaMemset(d_acc, 0, (size_t)L * 4);
        const uint8_t* p1v = dw1; const uint8_t* p2v = dw2;
        cudaMemcpy(d_p1, &p1v, sizeof(void*), cudaMemcpyHostToDevice);
        cudaMemcpy(d_p2, &p2v, sizeof(void*), cudaMemcpyHostToDevice);
        nc_kquant_experts_gpu_batched(qt, qt, d_lat, 1, d_p1, d_p2, d_tok, d_wt,
                                      d_inter, d_lat_q8, d_inter_q8, d_acc, 1, L, I, 16.0f, nullptr);
        cudaDeviceSynchronize();
        std::vector<float> gpu_bat(L);
        cudaMemcpy(gpu_bat.data(), d_acc, (size_t)L * 4, cudaMemcpyDeviceToHost);

        double dg = 0, na = 0, nb = 0, db = 0, na0 = 0, nb0 = 0;
        for (int i = 0; i < T * L; ++i) {
            dg += (double)cpu_out[i] * (double)gpu_grp[i];
            na += (double)cpu_out[i] * (double)cpu_out[i];
            nb += (double)gpu_grp[i] * (double)gpu_grp[i];
        }
        for (int i = 0; i < L; ++i) {
            db += (double)cpu_out[i] * (double)gpu_bat[i];
            na0 += (double)cpu_out[i] * (double)cpu_out[i];
            nb0 += (double)gpu_bat[i] * (double)gpu_bat[i];
        }
        double cos_grp = dg / (std::sqrt(na * nb) + 1e-12);
        double cos_bat = db / (std::sqrt(na0 * nb0) + 1e-12);
        std::printf("[PASS/CHECK] K-Quant %-4s CUDA(M=1/4/6/16) min_cos=%.7f | MoE batched=%.7f smem_grp5=%.7f\n",
                    nc_qtype_name(qt), min_cos, cos_bat, cos_grp);
        if (min_cos < 0.999 || cos_bat < 0.999 || cos_grp < 0.999) ok = false;

        cudaFree(d_w); cudaFree(d_a); cudaFree(d_c_bf16); cudaFree(d_c_f32); cudaFree(d_deq); cudaFree(d_act);
        cudaFree(dw1); cudaFree(dw2); cudaFree(d_lat); cudaFree(d_inter); cudaFree(d_acc);
        cudaFree(d_lat_q8); cudaFree(d_glat_q8); cudaFree(d_inter_q8); cudaFree(d_tok); cudaFree(d_wt);
        cudaFree(d_grp); cudaFree(d_p1); cudaFree(d_p2);
    }
    cublasDestroy(cublas);
    return ok;
}

static bool test_fused_q8_epilogues() {
    std::mt19937 rng(7771);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    const int H = 3072, R = 3;
    const size_t q8_bytes = nc_act_img_col_bytes(H);

    std::vector<float> h_streams(R * H), h_rp = {0.4f, 0.35f, 0.25f}, h_f32(H);
    std::vector<uint16_t> h_nw(H), h_nb(H), h_bf(H);
    for (int i = 0; i < R * H; ++i) h_streams[i] = dist(rng);
    for (int i = 0; i < H; ++i) {
        h_f32[i] = dist(rng);
        h_nw[i]  = f32_to_bf16(0.5f + 0.5f * std::abs(dist(rng)));
        h_nb[i]  = f32_to_bf16(0.1f * dist(rng));
        h_bf[i]  = f32_to_bf16(dist(rng));
    }

    float *d_streams = nullptr, *d_rp = nullptr, *d_f32 = nullptr;
    __nv_bfloat16 *d_nw = nullptr, *d_nb = nullptr, *d_in = nullptr, *d_out = nullptr;
    uint8_t *d_q8_fused = nullptr, *d_q8_ref = nullptr;
    cudaMalloc(&d_streams, R * H * 4); cudaMalloc(&d_rp, R * 4); cudaMalloc(&d_f32, H * 4);
    cudaMalloc(&d_nw, H * 2); cudaMalloc(&d_nb, H * 2); cudaMalloc(&d_in, H * 2); cudaMalloc(&d_out, H * 2);
    cudaMalloc(&d_q8_fused, q8_bytes); cudaMalloc(&d_q8_ref, q8_bytes);
    cudaMemcpy(d_streams, h_streams.data(), R * H * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_rp, h_rp.data(), R * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_f32, h_f32.data(), H * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_nw, h_nw.data(), H * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_nb, h_nb.data(), H * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_in, h_bf.data(), H * 2, cudaMemcpyHostToDevice);

    auto compare = [&](const char* label) -> bool {
        cudaDeviceSynchronize();
        std::vector<uint8_t> a(q8_bytes), b(q8_bytes);
        cudaMemcpy(a.data(), d_q8_fused, q8_bytes, cudaMemcpyDeviceToHost);
        cudaMemcpy(b.data(), d_q8_ref, q8_bytes, cudaMemcpyDeviceToHost);
        int bad = 0;
        for (size_t i = 0; i < q8_bytes; ++i) if (a[i] != b[i]) bad++;
        if (bad > 0) std::printf("[FAIL] Fused Q8_1 %s: byte_diff=%d\n", label, bad);
        return bad == 0;
    };

    bool ok = true;
    nc_wide_read_rmsnorm(d_streams, d_rp, d_nw, d_out, 1, H, R, 1e-5f, nullptr, true, d_q8_fused);
    nc_quant_bf16_to_act_img(d_out, d_q8_ref, 1, H, nullptr);
    ok &= compare("wide_read_rmsnorm");

    nc_layernorm_bf16(d_in, d_nw, d_nb, d_out, 1, H, 1e-5f, nullptr, d_q8_fused);
    nc_quant_bf16_to_act_img(d_out, d_q8_ref, 1, H, nullptr);
    ok &= compare("layernorm_bf16");

    nc_rmsnorm_f32_to_bf16(d_f32, d_nw, d_out, 1, H, 1e-5f, nullptr, d_q8_fused);
    nc_quant_bf16_to_act_img(d_out, d_q8_ref, 1, H, nullptr);
    ok &= compare("rmsnorm_f32_to_bf16");

    cudaMemcpy(d_out, h_bf.data(), H * 2, cudaMemcpyHostToDevice);
    nc_clamped_relu2_inplace(d_out, H, 16.0f, nullptr, d_q8_fused);
    nc_quant_bf16_to_act_img(d_out, d_q8_ref, 1, H, nullptr);
    ok &= compare("clamped_relu2");

    nc_bf16_to_f32(d_in, d_f32, H, nullptr, d_q8_fused);
    nc_quant_bf16_to_act_img(d_in, d_q8_ref, 1, H, nullptr);
    ok &= compare("bf16_to_f32");

    std::printf("[PASS/CHECK] Fused Q8_1 epilogues (5 kernels vs standalone): %s\n", ok ? "0 byte diff" : "MISMATCH");
    cudaFree(d_streams); cudaFree(d_rp); cudaFree(d_f32);
    cudaFree(d_nw); cudaFree(d_nb); cudaFree(d_in); cudaFree(d_out);
    cudaFree(d_q8_fused); cudaFree(d_q8_ref);
    return ok;
}

static bool test_mqa16_and_256k_dsa_topk() {
    std::mt19937 rng(99123);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    bool ok = true;

    // 1) Shared-KV 16-warp MQA FlashAttention (n_splits=1 @ kv=64 AND n_splits=32 @ kv=1024 + fused Q8_1!)
    const int n_heads = 16, D = 256;
    for (int kv_len : {64, 1024}) {
        std::vector<uint16_t> hq(n_heads * D), hk(kv_len * D), hv(kv_len * D);
        for (auto& x : hq) x = f32_to_bf16(dist(rng));
        for (auto& x : hk) x = f32_to_bf16(dist(rng));
        for (auto& x : hv) x = f32_to_bf16(dist(rng));

        std::vector<float> ref(n_heads * D, 0.0f);
        const float sc = 1.0f / std::sqrt((float)D);
        for (int h = 0; h < n_heads; ++h) {
            std::vector<float> scores(kv_len);
            float mx = -1e30f;
            for (int j = 0; j < kv_len; ++j) {
                double s = 0;
                for (int d = 0; d < D; ++d) s += (double)bf16_to_f32(hq[h * D + d]) * (double)bf16_to_f32(hk[j * D + d]);
                scores[j] = (float)s * sc;
                mx = std::max(mx, scores[j]);
            }
            double lsum = 0;
            for (int j = 0; j < kv_len; ++j) { scores[j] = std::exp(scores[j] - mx); lsum += scores[j]; }
            for (int d = 0; d < D; ++d) {
                double acc = 0;
                for (int j = 0; j < kv_len; ++j) acc += (double)scores[j] * (double)bf16_to_f32(hv[j * D + d]);
                ref[h * D + d] = (float)(acc / lsum);
            }
        }

        __nv_bfloat16 *dq = nullptr, *dk = nullptr, *dv = nullptr, *dout = nullptr;
        float *dso = nullptr, *dsml = nullptr;
        uint8_t *dq8_f = nullptr, *dq8_r = nullptr;
        const size_t q8b = nc_act_img_col_bytes(n_heads * D);
        cudaMalloc(&dq, hq.size() * 2); cudaMalloc(&dk, hk.size() * 2);
        cudaMalloc(&dv, hv.size() * 2); cudaMalloc(&dout, hq.size() * 2);
        cudaMalloc(&dso, 64 * n_heads * D * 4); cudaMalloc(&dsml, 64 * n_heads * 2 * 4);
        cudaMalloc(&dq8_f, q8b); cudaMalloc(&dq8_r, q8b);
        cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dk, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dv, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice);

        nc_mqa_attention(dq, dk, dv, nullptr, 2048, dout, dso, dsml, kv_len - 1, 1, n_heads, D, nullptr,
                         (kv_len >= 512) ? dq8_f : nullptr);
        if (kv_len >= 512) nc_quant_bf16_to_act_img(dout, dq8_r, 1, n_heads * D, nullptr);
        cudaDeviceSynchronize();

        std::vector<uint16_t> gout(n_heads * D);
        cudaMemcpy(gout.data(), dout, gout.size() * 2, cudaMemcpyDeviceToHost);
        double dot = 0, na = 0, nb = 0;
        for (int i = 0; i < n_heads * D; ++i) {
            double a = ref[i], b = bf16_to_f32(gout[i]);
            dot += a * b; na += a * a; nb += b * b;
        }
        double cos_s = dot / (std::sqrt(na * nb) + 1e-12);
        int q8_bad = 0;
        if (kv_len >= 512) {
            std::vector<uint8_t> a(q8b), b(q8b);
            cudaMemcpy(a.data(), dq8_f, q8b, cudaMemcpyDeviceToHost);
            cudaMemcpy(b.data(), dq8_r, q8b, cudaMemcpyDeviceToHost);
            for (size_t i = 0; i < q8b; ++i) if (a[i] != b[i]) q8_bad++;
        }
        std::printf("[PASS/CHECK] MQA-16 Shared-KV (kv=%4d): cos=%.7f q8_byte_diff=%d\n", kv_len, cos_s, q8_bad);
        if (cos_s < 0.9999 || q8_bad != 0) ok = false;
        cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dout);
        cudaFree(dso); cudaFree(dsml); cudaFree(dq8_f); cudaFree(dq8_r);
    }

    // 2) Multi-block 11-bit parallel radix Top-2048 over 65,536 tokens (256K DSA path!)
    const int KV = 65536, IH = 4, ID = 128, TOPK = 2048;
    std::vector<uint16_t> hq(IH * ID), hw(IH), hk((size_t)KV * ID);
    for (auto& x : hq) x = f32_to_bf16(dist(rng));
    for (auto& x : hw) x = f32_to_bf16(0.2f + std::abs(dist(rng)));
    for (auto& x : hk) x = f32_to_bf16(dist(rng));

    __nv_bfloat16 *dq = nullptr, *dw = nullptr, *dk = nullptr;
    float *dsc = nullptr;
    int32_t *dtop = nullptr;
    uint32_t *dscr = nullptr;
    const size_t scr_stride = nc_dsa_topk_scratch_row_u32(KV);
    cudaMalloc(&dq, hq.size() * 2); cudaMalloc(&dw, hw.size() * 2); cudaMalloc(&dk, hk.size() * 2);
    cudaMalloc(&dsc, (size_t)KV * 4); cudaMalloc(&dtop, (size_t)TOPK * 4);
    cudaMalloc(&dscr, scr_stride * 4);
    cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dk, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice);

    nc_dsa_indexer_topk(dq, dw, dk, dsc, dtop, KV - 1, 1, IH, ID, TOPK, nullptr, dscr, false, scr_stride);
    cudaDeviceSynchronize();

    std::vector<float> scores(KV);
    std::vector<int32_t> gtop(TOPK);
    cudaMemcpy(scores.data(), dsc, (size_t)KV * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(gtop.data(), dtop, (size_t)TOPK * 4, cudaMemcpyDeviceToHost);

    std::vector<float> sorted_sc = scores;
    std::nth_element(sorted_sc.begin(), sorted_sc.begin() + (TOPK - 1), sorted_sc.end(), std::greater<float>());
    float kth = sorted_sc[TOPK - 1];
    std::vector<uint8_t> seen(KV, 0);
    int bad = 0;
    for (int i = 0; i < TOPK; ++i) {
        int j = gtop[i];
        if (j < 0 || j >= KV || seen[j] || scores[j] < kth) bad++;
        else seen[j] = 1;
    }
    std::printf("[PASS/CHECK] 256K DSA 11-bit parallel radix Top-2048 over 65536 tokens: bad=%d\n", bad);
    if (bad != 0) ok = false;
    cudaFree(dq); cudaFree(dw); cudaFree(dk); cudaFree(dsc); cudaFree(dtop); cudaFree(dscr);

    // 3) Multi-block 11-bit parallel radix Top-2048 for T=4 (MTP verify / batched long-ctx path) over 16,384 tokens
    {
        const int T4 = 4, KV4 = 16384;
        std::vector<uint16_t> hq4((size_t)T4 * IH * ID), hw4((size_t)T4 * IH), hk4((size_t)KV4 * ID);
        for (auto& x : hq4) x = f32_to_bf16(dist(rng));
        for (auto& x : hw4) x = f32_to_bf16(0.2f + std::abs(dist(rng)));
        for (auto& x : hk4) x = f32_to_bf16(dist(rng));

        __nv_bfloat16 *dq4 = nullptr, *dw4 = nullptr, *dk4 = nullptr;
        float *dsc4 = nullptr;
        int32_t *dtop4 = nullptr;
        uint32_t *dscr4 = nullptr;
        const size_t scr4_stride = nc_dsa_topk_scratch_row_u32(KV4);
        cudaMalloc(&dq4, hq4.size() * 2); cudaMalloc(&dw4, hw4.size() * 2); cudaMalloc(&dk4, hk4.size() * 2);
        cudaMalloc(&dsc4, (size_t)T4 * KV4 * 4); cudaMalloc(&dtop4, (size_t)T4 * TOPK * 4);
        cudaMalloc(&dscr4, (size_t)T4 * scr4_stride * 4);
        cudaMemcpy(dq4, hq4.data(), hq4.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dw4, hw4.data(), hw4.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dk4, hk4.data(), hk4.size() * 2, cudaMemcpyHostToDevice);

        nc_dsa_indexer_topk(dq4, dw4, dk4, dsc4, dtop4, KV4 - T4, T4, IH, ID, TOPK, nullptr, dscr4, false, scr4_stride);
        cudaDeviceSynchronize();

        std::vector<float> sc4((size_t)T4 * KV4);
        std::vector<int32_t> gt4((size_t)T4 * TOPK);
        cudaMemcpy(sc4.data(), dsc4, sc4.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(gt4.data(), dtop4, gt4.size() * 4, cudaMemcpyDeviceToHost);

        int bad4 = 0;
        for (int t = 0; t < T4; ++t) {
            const int n_valid = (KV4 - T4) + t + 1;
            std::vector<float> row(sc4.begin() + (std::ptrdiff_t)t * KV4,
                                   sc4.begin() + (std::ptrdiff_t)t * KV4 + n_valid);
            std::nth_element(row.begin(), row.begin() + (TOPK - 1), row.end(), std::greater<float>());
            float kth4 = row[TOPK - 1];
            std::vector<uint8_t> seen4((size_t)n_valid, 0);
            for (int i = 0; i < TOPK; ++i) {
                int j = gt4[(size_t)t * TOPK + i];
                if (j < 0 || j >= n_valid || seen4[(size_t)j] || sc4[(size_t)t * KV4 + j] < kth4) bad4++;
                else seen4[(size_t)j] = 1;
            }
        }
        std::printf("[PASS/CHECK] 256K DSA 11-bit parallel radix Top-2048 (T=4, kv=16384): bad=%d\n", bad4);
        if (bad4 != 0) ok = false;
        cudaFree(dq4); cudaFree(dw4); cudaFree(dk4); cudaFree(dsc4); cudaFree(dtop4); cudaFree(dscr4);
    }
    return ok;
}

static bool test_peer_direct_signal_mxfp4() {
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count < 2) {
        std::printf("[SKIP] Peer Direct Signal MXFP4 test requires >= 2 GPU devices (found %d)\n", dev_count);
        return true;
    }

    bool ok = true;

    // 1) Bounded timeout + abort flag verification on GPU 0 (never hangs!)
    {
        cudaSetDevice(0);
        cudaStream_t s = nullptr;
        cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
        volatile uint32_t* h_flag = nullptr;
        volatile uint32_t* h_abort = nullptr;
        volatile uint32_t* h_to = nullptr;
        cudaHostAlloc((void**)&h_flag,  sizeof(uint32_t), cudaHostAllocPortable | cudaHostAllocMapped);
        cudaHostAlloc((void**)&h_abort, sizeof(uint32_t), cudaHostAllocPortable | cudaHostAllocMapped);
        cudaHostAlloc((void**)&h_to,    sizeof(uint32_t), cudaHostAllocPortable | cudaHostAllocMapped);
        uint32_t *d_flag = nullptr, *d_abort = nullptr, *d_to = nullptr;
        cudaHostGetDevicePointer(&d_flag,  (void*)h_flag,  0);
        cudaHostGetDevicePointer(&d_abort, (void*)h_abort, 0);
        cudaHostGetDevicePointer(&d_to,    (void*)h_to,    0);

        // Timeout test (5 ms) with unsignaled flag -> must exit with *h_to == 1
        *h_flag = 0; *h_abort = 0; *h_to = 0;
        nc_wait_flag_ge(d_flag, 1u, s, d_abort, 5000000ULL, d_to);
        cudaStreamSynchronize(s);
        const uint32_t to_res = *h_to;

        // Immediate abort test -> must exit with *h_to == 2
        *h_flag = 0; *h_abort = 1; *h_to = 0;
        nc_wait_flag_ge(d_flag, 1u, s, d_abort, 5000000000ULL, d_to);
        cudaStreamSynchronize(s);
        const uint32_t ab_res = *h_to;

        const bool part1_ok = (to_res == 1u && ab_res == 2u);
        std::printf("[%s] Peer Direct Wait Timeout/Abort: timeout_flag=%u abort_flag=%u\n",
                    part1_ok ? "PASS/CHECK" : "FAIL", (unsigned)to_res, (unsigned)ab_res);
        if (!part1_ok) ok = false;

        cudaStreamDestroy(s);
        cudaFreeHost((void*)h_flag);
        cudaFreeHost((void*)h_abort);
        cudaFreeHost((void*)h_to);
    }

    // 2) Test BOTH single-block L=768 (blocks=1) AND multi-block L=4096 (blocks=4 > 1)!
    for (int L : {768, 4096}) {
        std::mt19937 rng(424242u + (unsigned)L);
        const int I = (L == 768) ? 4096 : 1024;
        const size_t w1p = (size_t)I * (L / 2), w1s = (size_t)I * (L / 32);
        const size_t w2p = (size_t)L * (I / 2), w2s = (size_t)L * (I / 32);

        std::vector<uint8_t> h_w1p(w1p), h_w1s(w1s), h_w2p(w2p), h_w2s(w2s);
        std::uniform_int_distribution<int> byte_dist(0, 255);
        std::uniform_int_distribution<int> exp_dist(118, 127);
        for (auto& b : h_w1p) b = (uint8_t)byte_dist(rng);
        for (auto& b : h_w2p) b = (uint8_t)byte_dist(rng);
        for (auto& b : h_w1s) b = (uint8_t)exp_dist(rng);
        for (auto& b : h_w2s) b = (uint8_t)exp_dist(rng);

        std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);
        std::vector<uint16_t> h_x_bf16(L);
        std::vector<float> h_x_f32(L), cpu_out(L, 0.0f);
        for (int i = 0; i < L; ++i) {
            h_x_bf16[i] = f32_to_bf16(fdist(rng));
            h_x_f32[i]  = bf16_to_f32(h_x_bf16[i]);
        }
        CpuExpertGroup cg{};
        cg.fmt = ExpertFmt::MXFP4;
        cg.w1_packed = h_w1p.data(); cg.w1_scale = h_w1s.data();
        cg.w2_packed = h_w2p.data(); cg.w2_scale = h_w2s.data();
        cg.count = 1; cg.token_idx[0] = 0; cg.weight[0] = 1.5f;
        CpuMxfp4Pool pool(4);
        pool.run_groups(&cg, 1, h_x_f32.data(), cpu_out.data(), 1, L, I, 16.0f);

        float* h_mapped_out = nullptr;
        volatile uint32_t* h_flag = nullptr;
        volatile uint32_t* h_to = nullptr;
        cudaHostAlloc((void**)&h_mapped_out, (size_t)L * sizeof(float), cudaHostAllocPortable | cudaHostAllocMapped);
        cudaHostAlloc((void**)&h_flag, sizeof(uint32_t), cudaHostAllocPortable | cudaHostAllocMapped);
        cudaHostAlloc((void**)&h_to, sizeof(uint32_t), cudaHostAllocPortable | cudaHostAllocMapped);
        std::memset(h_mapped_out, 0, (size_t)L * sizeof(float));
        *h_flag = 0;
        *h_to = 0;

        cudaSetDevice(1);
        cudaStream_t peer_stream = nullptr, main_stream = nullptr;
        cudaStreamCreateWithFlags(&peer_stream, cudaStreamNonBlocking);

        __nv_bfloat16 *p_x, *p_inter;
        uint8_t *p_w1p, *p_w1s, *p_w2p, *p_w2s;
        const uint8_t **p_p1, **p_ps1, **p_p2, **p_ps2;
        int32_t* p_tok; float *p_wt, *p_accum;
        int* p_blk_fin;
        cudaMalloc(&p_x, (size_t)L * 2); cudaMalloc(&p_inter, (size_t)I * 2);
        cudaMalloc(&p_w1p, w1p); cudaMalloc(&p_w1s, w1s);
        cudaMalloc(&p_w2p, w2p); cudaMalloc(&p_w2s, w2s);
        cudaMalloc(&p_p1, 8); cudaMalloc(&p_ps1, 8); cudaMalloc(&p_p2, 8); cudaMalloc(&p_ps2, 8);
        cudaMalloc(&p_tok, 4); cudaMalloc(&p_wt, 4); cudaMalloc(&p_accum, (size_t)L * 4);
        cudaMalloc(&p_blk_fin, sizeof(int));
        cudaMemset(p_blk_fin, 0, sizeof(int));
        cudaMemset(p_accum, 0, (size_t)L * 4);

        cudaMemcpy(p_x, h_x_bf16.data(), (size_t)L * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(p_w1p, h_w1p.data(), w1p, cudaMemcpyHostToDevice);
        cudaMemcpy(p_w1s, h_w1s.data(), w1s, cudaMemcpyHostToDevice);
        cudaMemcpy(p_w2p, h_w2p.data(), w2p, cudaMemcpyHostToDevice);
        cudaMemcpy(p_w2s, h_w2s.data(), w2s, cudaMemcpyHostToDevice);
        const uint8_t *pp1 = p_w1p, *pps1 = p_w1s, *pp2 = p_w2p, *pps2 = p_w2s;
        int32_t tok0 = 0; float wt0 = 1.5f;
        cudaMemcpy(p_p1, &pp1, 8, cudaMemcpyHostToDevice);
        cudaMemcpy(p_ps1, &pps1, 8, cudaMemcpyHostToDevice);
        cudaMemcpy(p_p2, &pp2, 8, cudaMemcpyHostToDevice);
        cudaMemcpy(p_ps2, &pps2, 8, cudaMemcpyHostToDevice);
        cudaMemcpy(p_tok, &tok0, 4, cudaMemcpyHostToDevice);
        cudaMemcpy(p_wt, &wt0, 4, cudaMemcpyHostToDevice);

        float* d_out_peer = nullptr; uint32_t* d_flag_peer = nullptr;
        cudaHostGetDevicePointer(&d_out_peer, h_mapped_out, 0);
        cudaHostGetDevicePointer(&d_flag_peer, (void*)h_flag, 0);

        cudaSetDevice(0);
        cudaStreamCreateWithFlags(&main_stream, cudaStreamNonBlocking);
        float* d_main_accum = nullptr;
        cudaMalloc(&d_main_accum, (size_t)L * 4);
        cudaMemset(d_main_accum, 0, (size_t)L * 4);
        float* d_out_main = nullptr; uint32_t* d_flag_main = nullptr; uint32_t* d_to_main = nullptr;
        cudaHostGetDevicePointer(&d_out_main, h_mapped_out, 0);
        cudaHostGetDevicePointer(&d_flag_main, (void*)h_flag, 0);
        cudaHostGetDevicePointer(&d_to_main, (void*)h_to, 0);

        nc_wait_flag_ge(d_flag_main, 1u, main_stream, nullptr, 5000000000ULL, d_to_main);
        nc_add_f32(d_main_accum, d_out_main, L, main_stream);

        cudaSetDevice(1);
        nc_mxfp4_experts_gpu_batched(p_x, p_p1, p_ps1, p_p2, p_ps2, p_tok, p_wt, p_inter, p_accum, 1, L, I, 16.0f, peer_stream);
        nc_peer_copy_and_signal(p_accum, d_out_peer, L, p_blk_fin, d_flag_peer, 1u, peer_stream);

        cudaSetDevice(0);
        cudaStreamSynchronize(main_stream);
        std::vector<float> main_out(L);
        cudaMemcpy(main_out.data(), d_main_accum, (size_t)L * 4, cudaMemcpyDeviceToHost);

        double dot = 0, na = 0, nb = 0, max_diff = 0;
        for (int i = 0; i < L; ++i) {
            double a = cpu_out[i], b = main_out[i];
            dot += a * b; na += a * a; nb += b * b;
            max_diff = std::max(max_diff, std::abs(a - b));
        }
        double cos_sim = dot / (std::sqrt(na * nb) + 1e-12);
        const uint32_t final_flag = *h_flag;
        const uint32_t to_flag = *h_to;
        const int blocks = std::max(1, ((L >> 2) + 255) / 256);
        std::printf("[PASS/CHECK] Peer Direct Signal MXFP4 (GPU1->GPU0, L=%d, blocks=%d): cos=%.7f max_abs=%.6f flag=%u timeout=%u\n",
                    L, blocks, cos_sim, max_diff, (unsigned)final_flag, (unsigned)to_flag);
        if (!(cos_sim > 0.99999 && final_flag == 1u && to_flag == 0u)) ok = false;

        cudaFree(d_main_accum);
        cudaStreamDestroy(main_stream);
        cudaSetDevice(1);
        cudaStreamSynchronize(peer_stream);
        cudaStreamDestroy(peer_stream);
        cudaFree(p_x); cudaFree(p_inter); cudaFree(p_w1p); cudaFree(p_w1s); cudaFree(p_w2p); cudaFree(p_w2s);
        cudaFree(p_p1); cudaFree(p_ps1); cudaFree(p_p2); cudaFree(p_ps2);
        cudaFree(p_tok); cudaFree(p_wt); cudaFree(p_accum); cudaFree(p_blk_fin);
        cudaFreeHost(h_mapped_out);
        cudaFreeHost((void*)h_flag);
        cudaFreeHost((void*)h_to);
        cudaSetDevice(0);
    }
    return ok;
}

static bool test_q8_1_subnormal_zero() {
    bool ok = true;
    const int K = 256;
    const float sub = 1e-38f;
    const uint16_t sub_bf16 = f32_to_bf16(sub);

    // 1) K-quant Q8_1 activation image (nc_quant_bf16_to_act_img)
    {
        std::vector<uint16_t> h_in(K, sub_bf16);
        const size_t col_b = nc_act_img_col_bytes(K);
        const size_t dsz = nc_act_img_dsz(K);
        __nv_bfloat16* d_in = nullptr;
        uint8_t* d_img = nullptr;
        cudaMalloc(&d_in, (size_t)K * 2);
        cudaMalloc(&d_img, col_b);
        cudaMemcpy(d_in, h_in.data(), (size_t)K * 2, cudaMemcpyHostToDevice);
        nc_quant_bf16_to_act_img(d_in, d_img, 1, K, nullptr);
        cudaDeviceSynchronize();
        std::vector<uint8_t> h_img(col_b);
        cudaMemcpy(h_img.data(), d_img, col_b, cudaMemcpyDeviceToHost);
        const int nb = K / 32;
        const float* ds = reinterpret_cast<const float*>(h_img.data() + K);
        const float* ss = reinterpret_cast<const float*>(h_img.data() + K + dsz);
        int bad = 0;
        for (int i = 0; i < K; ++i) if (h_img[(size_t)i] != 0) bad++;
        for (int b = 0; b < nb; ++b) {
            if (!std::isfinite(ds[b]) || ds[b] != 0.0f || !std::isfinite(ss[b]) || ss[b] != 0.0f) bad++;
        }
        std::printf("[PASS/CHECK] Q8_1 ActImg Subnormal (1e-38f -> finite 0): bad=%d\n", bad);
        if (bad != 0) ok = false;
        cudaFree(d_in); cudaFree(d_img);
    }

    // 2) Strata S_K FWHT64 + Q8_1_G64 (nc_fwht64_quant_q8_1_gpu)
    {
        std::vector<float> h_in(K, sub);
        float* d_in = nullptr;
        NcBlockQ8_1_G64* d_out = nullptr;
        cudaMalloc(&d_in, (size_t)K * sizeof(float));
        cudaMalloc(&d_out, (size_t)(K / 64) * sizeof(NcBlockQ8_1_G64));
        cudaMemcpy(d_in, h_in.data(), (size_t)K * sizeof(float), cudaMemcpyHostToDevice);
        nc_fwht64_quant_q8_1_gpu(d_in, d_out, 1, K, nullptr);
        cudaDeviceSynchronize();
        std::vector<NcBlockQ8_1_G64> h_out(K / 64);
        cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(NcBlockQ8_1_G64), cudaMemcpyDeviceToHost);
        int bad = 0;
        for (const auto& blk : h_out) {
            if (!std::isfinite(blk.d) || blk.d != 0.0f || !std::isfinite(blk.s) || blk.s != 0.0f) bad++;
            for (int i = 0; i < 64; ++i) if (blk.qs[i] != 0) bad++;
        }
        std::printf("[PASS/CHECK] Q8_1_G64 FWHT64 Subnormal (1e-38f -> finite 0): bad=%d\n", bad);
        if (bad != 0) ok = false;
        cudaFree(d_in); cudaFree(d_out);
    }
    return ok;
}

static bool test_mxfp4_w1_grouped_non_mult16() {
    // Tests k_mxfp4_w1_act_grouped with inter_dim=100 (100 % 16 == 4 != 0) so partial tail CTA
    // must still reach __syncthreads() cleanly without deadlock and match scalar reference!
    std::mt19937 rng(777100);
    const int L = 64, I = 100, T = 4;
    const float clamp_scale = 16.0f;
    const size_t w1p = (size_t)I * (L / 2), w1s = (size_t)I * (L / 32);

    std::vector<uint8_t> h_w1p(w1p), h_w1s(w1s);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_int_distribution<int> exp_dist(118, 127);
    for (auto& b : h_w1p) b = (uint8_t)byte_dist(rng);
    for (auto& b : h_w1s) b = (uint8_t)exp_dist(rng);

    std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);
    std::vector<uint16_t> h_x_bf16((size_t)T * L);
    std::vector<float> h_x_f32((size_t)T * L);
    for (size_t i = 0; i < h_x_bf16.size(); ++i) {
        h_x_bf16[i] = f32_to_bf16(fdist(rng));
        h_x_f32[i]  = bf16_to_f32(h_x_bf16[i]);
    }
    const int32_t h_toks[T] = {2, 0, 3, 1};

    static const float e2m1_lut[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
       -0.0f,-0.5f,-1.0f,-1.5f,-2.0f,-3.0f,-4.0f,-6.0f
    };
    auto e8m0_f = [](uint8_t e) -> float {
        if (e == 0) return 0.0f;
        uint32_t bits = (uint32_t)e << 23;
        float v; std::memcpy(&v, &bits, 4);
        return v;
    };
    std::vector<float> ref((size_t)T * I, 0.0f);
    for (int m = 0; m < T; ++m) {
        const float* xm = h_x_f32.data() + (size_t)h_toks[m] * L;
        for (int r = 0; r < I; ++r) {
            float acc = 0.0f;
            for (int blk = 0; blk < L / 32; ++blk) {
                float sc = e8m0_f(h_w1s[(size_t)r * (L / 32) + blk]);
                const uint8_t* bp = h_w1p.data() + (size_t)r * (L / 2) + blk * 16;
                for (int j = 0; j < 16; ++j) {
                    float w0 = e2m1_lut[bp[j] & 0x0Fu] * sc;
                    float w1 = e2m1_lut[bp[j] >> 4]    * sc;
                    acc += w0 * xm[blk * 32 + 2 * j] + w1 * xm[blk * 32 + 2 * j + 1];
                }
            }
            float y = 0.0f;
            if (acc > 0.0f) {
                float c = bf16_to_f32(f32_to_bf16(clamp_scale * std::tanh(acc / clamp_scale)));
                y = bf16_to_f32(f32_to_bf16(c * c));
            }
            ref[(size_t)m * I + r] = y;
        }
    }

    __nv_bfloat16 *d_x = nullptr, *d_inter = nullptr;
    uint8_t *d_w1p = nullptr, *d_w1s = nullptr;
    GpuExpertGroup* d_grp = nullptr;
    int32_t* d_toks = nullptr;
    cudaMalloc(&d_x, h_x_bf16.size() * 2);
    cudaMalloc(&d_inter, (size_t)T * I * 2);
    cudaMalloc(&d_w1p, w1p);
    cudaMalloc(&d_w1s, w1s);
    cudaMalloc(&d_grp, sizeof(GpuExpertGroup));
    cudaMalloc(&d_toks, sizeof(h_toks));
    cudaMemcpy(d_x, h_x_bf16.data(), h_x_bf16.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_w1p, h_w1p.data(), w1p, cudaMemcpyHostToDevice);
    cudaMemcpy(d_w1s, h_w1s.data(), w1s, cudaMemcpyHostToDevice);
    cudaMemcpy(d_toks, h_toks, sizeof(h_toks), cudaMemcpyHostToDevice);
    GpuExpertGroup hg{};
    hg.w1_packed = d_w1p; hg.w1_scale = d_w1s;
    hg.tok_offset = 0; hg.count = T;
    cudaMemcpy(d_grp, &hg, sizeof(GpuExpertGroup), cudaMemcpyHostToDevice);

    nc_mxfp4_w1_act_grouped(d_x, d_grp, 1, d_toks, d_inter, L, I, clamp_scale, nullptr);
    cudaError_t ce = cudaDeviceSynchronize();
    std::vector<uint16_t> h_out((size_t)T * I);
    cudaMemcpy(h_out.data(), d_inter, h_out.size() * 2, cudaMemcpyDeviceToHost);

    double dot = 0, na = 0, nb = 0, max_diff = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        double a = ref[i], b = bf16_to_f32(h_out[i]);
        dot += a * b; na += a * a; nb += b * b;
        max_diff = std::max(max_diff, std::abs(a - b));
    }
    double cos_sim = (na > 0.0 || nb > 0.0) ? (dot / (std::sqrt(na * nb) + 1e-12)) : 1.0;
    std::printf("[PASS/CHECK] MXFP4 W1 Grouped (inter_dim=%d, non-mult16): err=%d cos=%.7f max_abs=%.6f\n",
                I, (int)ce, cos_sim, max_diff);

    cudaFree(d_x); cudaFree(d_inter); cudaFree(d_w1p); cudaFree(d_w1s);
    cudaFree(d_grp); cudaFree(d_toks);
    return ce == cudaSuccess && cos_sim > 0.9999;
}

static bool test_router_topk_nonfinite_logits() {
    const int T = 3, E = 256, K = 8;
    const float ninf = -std::numeric_limits<float>::infinity();
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    std::vector<float> h_logits((size_t)T * E);
    for (int e = 0; e < E; ++e) h_logits[(size_t)0 * E + e] = ninf;
    for (int e = 0; e < E; ++e) h_logits[(size_t)1 * E + e] = qnan;
    for (int e = 0; e < E; ++e) h_logits[(size_t)2 * E + e] = (e & 1) ? qnan : ninf;
    h_logits[(size_t)2 * E + 17]  = 1.0f;
    h_logits[(size_t)2 * E + 42]  = 2.0f;
    h_logits[(size_t)2 * E + 200] = 3.0f;

    float *d_logits = nullptr, *d_wts = nullptr;
    int32_t *d_ids = nullptr;
    cudaMalloc(&d_logits, h_logits.size() * sizeof(float));
    cudaMalloc(&d_ids, (size_t)T * K * sizeof(int32_t));
    cudaMalloc(&d_wts, (size_t)T * K * sizeof(float));
    cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice);

    nc_moe_router_topk(d_logits, nullptr, d_ids, d_wts, T, E, K, 2.5f, false, nullptr);
    cudaError_t ce = cudaDeviceSynchronize();

    std::vector<int32_t> h_ids((size_t)T * K);
    std::vector<float> h_wts((size_t)T * K);
    cudaMemcpy(h_ids.data(), d_ids, h_ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_wts.data(), d_wts, h_wts.size() * sizeof(float), cudaMemcpyDeviceToHost);

    bool ok = (ce == cudaSuccess);
    int oob = 0, dup = 0, nonfin = 0;
    for (int t = 0; t < T; ++t) {
        std::set<int32_t> seen;
        for (int k = 0; k < K; ++k) {
            int32_t id = h_ids[(size_t)t * K + k];
            float w = h_wts[(size_t)t * K + k];
            if (id < 0 || id >= E) oob++;
            if (!seen.insert(id).second) dup++;
            if (!std::isfinite(w)) nonfin++;
        }
    }
    bool order_ok = (h_ids[(size_t)2 * K + 0] == 200 &&
                     h_ids[(size_t)2 * K + 1] == 42 &&
                     h_ids[(size_t)2 * K + 2] == 17);
    if (oob != 0 || dup != 0 || nonfin != 0 || !order_ok) ok = false;
    std::printf("[PASS/CHECK] Router Top-K (-inf/NaN, E=%d): oob=%d dup=%d nonfin=%d finite_top3=(%d,%d,%d)\n",
                E, oob, dup, nonfin,
                (int)h_ids[(size_t)2 * K + 0], (int)h_ids[(size_t)2 * K + 1], (int)h_ids[(size_t)2 * K + 2]);
    cudaFree(d_logits); cudaFree(d_ids); cudaFree(d_wts);
    return ok;
}

static bool test_prefix_kv_invalidation() {
    struct MockCheckpoint {
        int pos = 0;
        int mtp_pos = 0;
        std::vector<int> tokens;
        std::vector<int> mtp_tokens;
    };
    NcPrefixKvTracker tr;
    std::vector<MockCheckpoint> cps;
    bool ok = true;

    // 1) Conv A prefills [10, 20, 30, 40] + MTP [20, 30, 40] and saves CP_A (pos=4, mtp_pos=3)
    const int seqA[4] = {10, 20, 30, 40};
    tr.on_trunk_write(0, seqA, 4, cps);
    tr.on_mtp_write(0, seqA + 1, 3, false, cps);
    cps.push_back({4, 3, {10, 20, 30, 40}, tr.mtp_kv_tokens});

    // Conv B resets (cur_pos=0, physical KV NOT cleared!) and overwrites [99, 88, 77] -> CP_A MUST be invalidated!
    const int seqB[3] = {99, 88, 77};
    tr.on_trunk_write(0, seqB, 3, cps);
    const int seqA_next[5] = {10, 20, 30, 40, 50};
    int match_after_B = tr.find_best_checkpoint_idx(seqA_next, 4, true, cps);
    if (!cps.empty() || match_after_B != -1) ok = false;

    // 2) Shared prefix [1, 2] -> save CP_P (pos=2), extend A [3, 4] -> save CP_A2 (pos=4),
    //    branch B restores CP_P and writes [9] at pos=2 -> CP_A2 MUST be invalidated, CP_P MUST stay valid!
    tr.clear();
    cps.clear();
    const int pref[2] = {1, 2};
    const int extA[2] = {3, 4};
    tr.on_trunk_write(0, pref, 2, cps);
    cps.push_back({2, 0, {1, 2}, {}});
    tr.on_trunk_write(2, extA, 2, cps);
    cps.push_back({4, 0, {1, 2, 3, 4}, {}});
    const int extB[1] = {9};
    tr.on_trunk_write(2, extB, 1, cps);
    const int q_shared[3] = {1, 2, 7};
    const int q_oldA[5]   = {1, 2, 3, 4, 5};
    int m_shared = tr.find_best_checkpoint_idx(q_shared, 2, false, cps);
    int m_oldA   = tr.find_best_checkpoint_idx(q_oldA, 4, false, cps);
    if (cps.size() != 1 || m_shared != 0 || m_oldA != 0 || cps[0].pos != 2) ok = false;

    // 3) Single-token overwrite at pos=0 invalidates CP at pos=2
    const int diff0[1] = {777};
    tr.on_trunk_write(0, diff0, 1, cps);
    if (!cps.empty() || tr.find_best_checkpoint_idx(q_shared, 2, false, cps) != -1) ok = false;

    // 4) MTP speculative draft overwrite at mtp_pos=2 invalidates CP with mtp_pos=3 while keeping CP with mtp_pos=1
    tr.clear();
    cps.clear();
    const int s4[4] = {5, 6, 7, 8};
    tr.on_trunk_write(0, s4, 4, cps);
    tr.on_mtp_write(0, s4 + 1, 3, false, cps);
    cps.push_back({2, 1, {5, 6}, {6}});
    cps.push_back({4, 3, {5, 6, 7, 8}, {6, 7, 8}});
    const int draft1[1] = {8};
    tr.on_mtp_write(2, draft1, 1, true, cps);
    int m_mtp = tr.find_best_checkpoint_idx(s4, 3, true, cps);
    if (cps.size() != 1 || m_mtp != 0 || cps[0].pos != 2) ok = false;

    // 5) Non-token BF16 embedding write (nullptr) invalidates overlapping checkpoints
    tr.on_trunk_write(1, nullptr, 1, cps);
    if (!cps.empty()) ok = false;

    std::printf("[PASS/CHECK] Prefix Checkpoint DSA/MTP KV Invalidation: %s\n", ok ? "OK" : "FAIL");
    return ok;
}

static bool test_elastic_vmm() {
    int dev = 0;
    cudaGetDevice(&dev);
    const uint64_t gran = nc_vmm_granularity(dev);
    if (gran == 0) {
        std::printf("[SKIP] Elastic VMM test: CUDA VMM unsupported on device %d\n", dev);
        return true;
    }
    NcVmmRange exp_r, kv_r;
    if (!exp_r.reserve(dev, 4 * gran) || !kv_r.reserve(dev, 4 * gran)) {
        std::printf("[FAIL] Elastic VMM reserve failed\n");
        return false;
    }
    if (!exp_r.map_range(0, 4, [&]() { return nc_vmm_chunk_new(dev, gran); })) {
        std::printf("[FAIL] Elastic VMM initial map_range failed\n");
        return false;
    }
    // Write sentinel into expert chunk 0 and chunk 3
    uint32_t w0 = 0xCAFEBABEu, w3 = 0xDEADBEEFu, r0 = 0, r3 = 0;
    cudaMemcpy(exp_r.base(), &w0, 4, cudaMemcpyHostToDevice);
    cudaMemcpy(exp_r.base() + 3 * gran, &w3, 4, cudaMemcpyHostToDevice);
    cudaMemcpy(&r0, exp_r.base(), 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(&r3, exp_r.base() + 3 * gran, 4, cudaMemcpyDeviceToHost);
    if (r0 != w0 || r3 != w3 || exp_r.mapped_prefix() != 4) {
        std::printf("[FAIL] Elastic VMM initial RW mismatch\n");
        return false;
    }
    // Borrow 2 tail chunks from exp_r -> kv_r
    auto borrow_fn = [&]() -> uint64_t {
        int64_t m = exp_r.mapped_prefix();
        return m > 0 ? exp_r.unmap(m - 1) : 0;
    };
    if (!kv_r.map_range(0, 2, borrow_fn)) {
        std::printf("[FAIL] Elastic VMM borrow failed\n");
        return false;
    }
    if (exp_r.mapped_prefix() != 2 || kv_r.mapped_prefix() != 2) {
        std::printf("[FAIL] Elastic VMM count mismatch after borrow\n");
        return false;
    }
    uint32_t kv_w = 0x12345678u, kv_rval = 0;
    cudaMemcpy(kv_r.base() + gran, &kv_w, 4, cudaMemcpyHostToDevice);
    cudaMemcpy(&kv_rval, kv_r.base() + gran, 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(&r0, exp_r.base(), 4, cudaMemcpyDeviceToHost);
    if (kv_rval != kv_w || r0 != w0) {
        std::printf("[FAIL] Elastic VMM RW mismatch after borrow\n");
        return false;
    }
    // Return 1 chunk from kv_r -> exp_r
    uint64_t ret_h = kv_r.unmap(1);
    if (ret_h == 0 || !exp_r.map_range(2, 3, [&]() { return ret_h; })) {
        std::printf("[FAIL] Elastic VMM return failed\n");
        return false;
    }
    bool pass = (exp_r.mapped_prefix() == 3 && kv_r.mapped_prefix() == 1);
    // Reserve-floor borrowing check (#10711): when reserve >= free VRAM, borrowing from exp_r must
    // take chunks from exp_r instead of consuming fresh VRAM, and cuBLAS with pre-allocated workspace must succeed.
    size_t fb0 = 0, tb0 = 0;
    cudaMemGetInfo(&fb0, &tb0);
    const size_t tight_reserve = fb0 + 4 * gran;
    int borrowed_for_reserve = 0;
    auto reserve_take = [&]() -> uint64_t {
        size_t fb = 0, tb = 0;
        if (cudaMemGetInfo(&fb, &tb) == cudaSuccess && fb < tight_reserve + gran) {
            int64_t m = exp_r.mapped_prefix();
            if (m > 0) {
                ++borrowed_for_reserve;
                return exp_r.unmap(m - 1);
            }
        }
        return nc_vmm_chunk_new(dev, gran);
    };
    if (!kv_r.map_range(1, 3, reserve_take) || borrowed_for_reserve != 2 || exp_r.mapped_prefix() != 1 || kv_r.mapped_prefix() != 3) {
        std::printf("[FAIL] Elastic VMM reserve-floor borrow failed (borrowed=%d exp=%lld kv=%lld)\n",
                    borrowed_for_reserve, (long long)exp_r.mapped_prefix(), (long long)kv_r.mapped_prefix());
        return false;
    }
    std::printf("[%s] Elastic CUDA VMM (dev=%d, gran=%llu MiB): borrow, return & reserve-floor borrow OK\n",
                pass ? "PASS/CHECK" : "FAIL", dev, (unsigned long long)(gran >> 20));
    return pass;
}

static bool test_eprof_peer_interleave_placement() {
    const int E = 512;
    std::vector<int> ordered((size_t)E);
    // Non-identity hot order (reversed + shuffled) to catch any slot-index vs expert-id confusion
    for (int i = 0; i < E; ++i) ordered[(size_t)i] = (E - 1 - ((i * 73 + 19) % E));
    // Verify permutation is unique
    std::vector<int> rank((size_t)E, -1);
    for (int i = 0; i < E; ++i) rank[(size_t)ordered[(size_t)i]] = i;

    struct Case { int vram; int peer; bool interleave; };
    const Case cases[] = {
        {126, 253, true},
        {193, 231, true},
        {300, 100, true},
        {193, 231, false},
        {193, 0,   true},
    };
    for (const auto& tc : cases) {
        std::vector<int> e2s((size_t)E, -1), s2e((size_t)tc.vram, -1);
        std::vector<uint64_t> lru((size_t)tc.vram, 0);
        std::vector<int> pe2s((size_t)E, -1), ps2e((size_t)tc.peer, -1);
        std::vector<bool> in_v((size_t)E, false), in_p((size_t)E, false);
        nc_assign_vram_peer_slots(ordered, tc.vram, tc.peer, tc.interleave,
                                  e2s, s2e, lru, pe2s, ps2e, in_v, in_p);
        int v_cnt = 0, p_cnt = 0;
        for (int e = 0; e < E; ++e) {
            if (in_v[(size_t)e] && in_p[(size_t)e]) {
                std::printf("[FAIL] eprof placement overlap on expert %d\n", e);
                return false;
            }
            if (in_v[(size_t)e]) {
                v_cnt++;
                int s = e2s[(size_t)e];
                if (s < 0 || s >= tc.vram || s2e[(size_t)s] != e || lru[(size_t)s] != 1) {
                    std::printf("[FAIL] eprof VRAM bijection mismatch e=%d s=%d\n", e, s);
                    return false;
                }
            }
            if (in_p[(size_t)e]) {
                p_cnt++;
                int s = pe2s[(size_t)e];
                if (s < 0 || s >= tc.peer || ps2e[(size_t)s] != e) {
                    std::printf("[FAIL] eprof Peer bijection mismatch e=%d s=%d\n", e, s);
                    return false;
                }
            }
        }
        if (v_cnt != tc.vram || p_cnt != tc.peer) {
            std::printf("[FAIL] eprof placement counts %d/%d vs %d/%d\n", v_cnt, p_cnt, tc.vram, tc.peer);
            return false;
        }
        // Monotonic hotness order on each GPU (coldest at tail for --elastic eviction)
        for (int s = 1; s < tc.vram; ++s) {
            if (rank[(size_t)s2e[(size_t)s]] <= rank[(size_t)s2e[(size_t)(s - 1)]]) {
                std::printf("[FAIL] eprof GPU0 non-monotonic hotness at slot %d\n", s);
                return false;
            }
        }
        for (int s = 1; s < tc.peer; ++s) {
            if (rank[(size_t)ps2e[(size_t)s]] <= rank[(size_t)ps2e[(size_t)(s - 1)]]) {
                std::printf("[FAIL] eprof Peer GPU1 non-monotonic hotness at slot %d\n", s);
                return false;
            }
        }
        // Interleaved mode must split top 2*min(vram,peer) experts 50/50
        if (tc.interleave && tc.vram > 0 && tc.peer > 0) {
            const int top2 = 2 * std::min(tc.vram, tc.peer);
            int top_g = 0, top_p = 0;
            for (int i = 0; i < top2; ++i) {
                int e = ordered[(size_t)i];
                if (in_v[(size_t)e]) top_g++;
                if (in_p[(size_t)e]) top_p++;
            }
            if (top_g != top2 / 2 || top_p != top2 / 2) {
                std::printf("[FAIL] eprof peer balance %d vs %d (expected %d each)\n", top_g, top_p, top2 / 2);
                return false;
            }
        }
    }
    std::printf("[PASS/CHECK] eprof + Peer 1:1 balanced placement (5 cases, bijection + monotonic + 50/50 top split): OK\n");
    return true;
}

static bool test_gpu_sampling() {
    const int V = 262144;
    std::vector<float> h_logits(V, -20.0f);
    h_logits[100] = 10.0f;
    h_logits[200] = 10.0f;
    h_logits[300] = 0.0f; // below min_p=0.05 cutoff (exp(-10) << 0.05)

    float* d_logits = nullptr;
    float* d_max_val = nullptr;
    int32_t* d_out_id = nullptr;
    int32_t* d_cand_cnt = nullptr;
    float* d_cand_val = nullptr;
    int32_t* d_cand_id = nullptr;
    cudaMalloc(&d_logits, (size_t)V * sizeof(float));
    cudaMalloc(&d_max_val, 64 * sizeof(float));
    cudaMalloc(&d_out_id, 64 * sizeof(int32_t));
    cudaMalloc(&d_cand_cnt, sizeof(int32_t));
    cudaMalloc(&d_cand_val, 1024 * sizeof(float));
    cudaMalloc(&d_cand_id, (1024 + 64) * sizeof(int32_t));
    cudaMemcpy(d_logits, h_logits.data(), (size_t)V * sizeof(float), cudaMemcpyHostToDevice);

    int c100 = 0, c200 = 0, bad = 0;
    for (uint64_t s = 1; s <= 100; ++s) {
        nc_sample_gumbel_f32(d_logits, V, 1.0f, 0.05f, s * 1337ULL, d_out_id, d_max_val, nullptr);
        int32_t id = -1;
        cudaMemcpy(&id, d_out_id, sizeof(int32_t), cudaMemcpyDeviceToHost);
        if (id == 100) c100++;
        else if (id == 200) c200++;
        else bad++;
    }

    nc_filter_logits_f32(d_logits, V, 1.0f, 0.05f, d_max_val, d_cand_cnt, d_cand_val, d_cand_id, 1024, nullptr);
    int32_t cnt = -1;
    cudaMemcpy(&cnt, d_cand_cnt, sizeof(int32_t), cudaMemcpyDeviceToHost);

    cudaFree(d_logits); cudaFree(d_max_val); cudaFree(d_out_id);
    cudaFree(d_cand_cnt); cudaFree(d_cand_val); cudaFree(d_cand_id);

    bool pass = (bad == 0 && c100 > 25 && c200 > 25 && cnt == 2);
    std::printf("[%s] GPU Sampling (V=%d): c100=%d c200=%d bad=%d filtered_cnt=%d\n",
                pass ? "PASS/CHECK" : "FAIL", V, c100, c200, bad, cnt);
    return pass;
}

static bool test_mxfp4_tc_grouped_parity() {
#if defined(STRATA_USE_HIP)
    if (!nc_hip_has_gfx11_wmma(0)) {
        std::printf("[SKIP] MXFP4 Grouped WMMA TC: HIP device 0 lacks gfx11 WMMA\n");
        return true;
    }
#endif
    const int T = 32, L = 768, I = 768;
    const float clamp_s = 16.0f;
    std::mt19937 rng(4242);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    std::vector<uint8_t> h_w1p(I * L / 2), h_w1s(I * L / 32);
    std::vector<uint8_t> h_w2p(L * I / 2), h_w2s(L * I / 32);
    for (auto& b : h_w1p) b = (uint8_t)(rng() & 0xFF);
    for (auto& b : h_w1s) b = (uint8_t)(124 + (rng() % 5));
    for (auto& b : h_w2p) b = (uint8_t)(rng() & 0xFF);
    for (auto& b : h_w2s) b = (uint8_t)(124 + (rng() % 5));

    std::vector<uint16_t> h_lat_bf16((size_t)T * L);
    std::vector<float> h_lat_f32((size_t)T * L);
    for (size_t i = 0; i < h_lat_f32.size(); ++i) {
        h_lat_bf16[i] = f32_to_bf16(dist(rng));
        uint32_t u = (uint32_t)h_lat_bf16[i] << 16;
        std::memcpy(&h_lat_f32[i], &u, 4);
    }
    std::vector<int32_t> h_toks(T);
    std::vector<float> h_wts(T, 0.5f);
    for (int t = 0; t < T; ++t) h_toks[t] = t;

    uint8_t *dw1p, *dw1s, *dw2p, *dw2s;
    __nv_bfloat16 *d_lat, *d_inter;
    float *d_acc_ref, *d_acc_tc, *d_wts;
    int32_t *d_toks;
    GpuExpertGroup *d_grp;
    cudaMalloc(&dw1p, h_w1p.size()); cudaMalloc(&dw1s, h_w1s.size());
    cudaMalloc(&dw2p, h_w2p.size()); cudaMalloc(&dw2s, h_w2s.size());
    cudaMalloc(&d_lat, h_lat_bf16.size() * 2);
    cudaMalloc(&d_inter, (size_t)T * I * 2);
    cudaMalloc(&d_acc_ref, (size_t)T * L * 4);
    cudaMalloc(&d_acc_tc, (size_t)T * L * 4);
    cudaMalloc(&d_toks, T * 4); cudaMalloc(&d_wts, T * 4);
    cudaMalloc(&d_grp, sizeof(GpuExpertGroup));

    cudaMemcpy(dw1p, h_w1p.data(), h_w1p.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dw1s, h_w1s.data(), h_w1s.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dw2p, h_w2p.data(), h_w2p.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dw2s, h_w2s.data(), h_w2s.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_lat, h_lat_bf16.data(), h_lat_bf16.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_toks, h_toks.data(), T * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_wts, h_wts.data(), T * 4, cudaMemcpyHostToDevice);
    GpuExpertGroup hgrp_tc{dw1p, dw1s, dw2p, dw2s, 0, T};
    std::vector<GpuExpertGroup> hgrp_ref;
    for (int off = 0; off < T; off += 8) {
        hgrp_ref.push_back(GpuExpertGroup{dw1p, dw1s, dw2p, dw2s, off, std::min(8, T - off)});
    }
    GpuExpertGroup* d_grp_ref = nullptr;
    cudaMalloc(&d_grp_ref, hgrp_ref.size() * sizeof(GpuExpertGroup));
    cudaMemcpy(d_grp_ref, hgrp_ref.data(), hgrp_ref.size() * sizeof(GpuExpertGroup), cudaMemcpyHostToDevice);
    cudaMemcpy(d_grp, &hgrp_tc, sizeof(hgrp_tc), cudaMemcpyHostToDevice);

    cudaMemset(d_acc_ref, 0, (size_t)T * L * 4);
    cudaMemset(d_acc_tc, 0, (size_t)T * L * 4);
    nc_mxfp4_experts_gpu_grouped(d_lat, d_grp_ref, (int)hgrp_ref.size(), d_toks, d_wts, d_inter, d_acc_ref, L, I, clamp_s, nullptr, false);
    nc_mxfp4_experts_gpu_grouped(d_lat, d_grp, 1, d_toks, d_wts, d_inter, d_acc_tc, L, I, clamp_s, nullptr, true);
    cudaDeviceSynchronize();
    cudaFree(d_grp_ref);

    std::vector<float> ref((size_t)T * L), tc((size_t)T * L);
    cudaMemcpy(ref.data(), d_acc_ref, (size_t)T * L * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(tc.data(), d_acc_tc, (size_t)T * L * 4, cudaMemcpyDeviceToHost);
    double dot = 0, na = 0, nb = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        dot += (double)ref[i] * tc[i];
        na  += (double)ref[i] * ref[i];
        nb  += (double)tc[i] * tc[i];
    }
    double cos_sim = dot / (std::sqrt(na * nb) + 1e-12);
    cudaEvent_t ev0, ev1, ev2;
    cudaEventCreate(&ev0); cudaEventCreate(&ev1); cudaEventCreate(&ev2);
    // Warmup + saturated benchmark (64 groups x 32 tokens, L=3072, I=1024)
    const int G_sat = 64, L_sat = 3072, I_sat = 1024;
    std::vector<uint8_t> hw1p_s(I_sat * L_sat / 2, 0x35), hw1s_s(I_sat * L_sat / 32, 127);
    std::vector<uint8_t> hw2p_s(L_sat * I_sat / 2, 0x35), hw2s_s(L_sat * I_sat / 32, 127);
    uint8_t *dw1p_s, *dw1s_s, *dw2p_s, *dw2s_s;
    __nv_bfloat16 *d_lat_s, *d_inter_s;
    float *d_acc_s, *d_wts_s;
    int32_t *d_toks_s;
    GpuExpertGroup *d_grp_tc_s, *d_grp_ref_s;
    cudaMalloc(&dw1p_s, hw1p_s.size()); cudaMalloc(&dw1s_s, hw1s_s.size());
    cudaMalloc(&dw2p_s, hw2p_s.size()); cudaMalloc(&dw2s_s, hw2s_s.size());
    cudaMalloc(&d_lat_s, (size_t)T * L_sat * 2);
    cudaMalloc(&d_inter_s, (size_t)G_sat * T * I_sat * 2);
    cudaMalloc(&d_acc_s, (size_t)T * L_sat * 4);
    cudaMalloc(&d_toks_s, (size_t)G_sat * T * 4);
    cudaMalloc(&d_wts_s, (size_t)G_sat * T * 4);
    std::vector<int32_t> h_toks_s(G_sat * T);
    for (int i = 0; i < G_sat * T; ++i) h_toks_s[i] = i % T;
    std::vector<float> h_wts_s(G_sat * T, 0.125f);
    cudaMemcpy(dw1p_s, hw1p_s.data(), hw1p_s.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dw1s_s, hw1s_s.data(), hw1s_s.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dw2p_s, hw2p_s.data(), hw2p_s.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dw2s_s, hw2s_s.data(), hw2s_s.size(), cudaMemcpyHostToDevice);
    cudaMemset(d_lat_s, 0x3C, (size_t)T * L_sat * 2);
    cudaMemcpy(d_toks_s, h_toks_s.data(), h_toks_s.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_wts_s, h_wts_s.data(), h_wts_s.size() * 4, cudaMemcpyHostToDevice);
    std::vector<GpuExpertGroup> v_tc_s, v_ref_s;
    for (int g = 0; g < G_sat; ++g) {
        v_tc_s.push_back(GpuExpertGroup{dw1p_s, dw1s_s, dw2p_s, dw2s_s, g * T, T});
        for (int off = 0; off < T; off += 8)
            v_ref_s.push_back(GpuExpertGroup{dw1p_s, dw1s_s, dw2p_s, dw2s_s, g * T + off, 8});
    }
    cudaMalloc(&d_grp_tc_s, v_tc_s.size() * sizeof(GpuExpertGroup));
    cudaMalloc(&d_grp_ref_s, v_ref_s.size() * sizeof(GpuExpertGroup));
    cudaMemcpy(d_grp_tc_s, v_tc_s.data(), v_tc_s.size() * sizeof(GpuExpertGroup), cudaMemcpyHostToDevice);
    cudaMemcpy(d_grp_ref_s, v_ref_s.data(), v_ref_s.size() * sizeof(GpuExpertGroup), cudaMemcpyHostToDevice);
    nc_mxfp4_experts_gpu_grouped(d_lat_s, d_grp_ref_s, (int)v_ref_s.size(), d_toks_s, d_wts_s, d_inter_s, d_acc_s, L_sat, I_sat, clamp_s, nullptr, false);
    nc_mxfp4_experts_gpu_grouped(d_lat_s, d_grp_tc_s, (int)v_tc_s.size(), d_toks_s, d_wts_s, d_inter_s, d_acc_s, L_sat, I_sat, clamp_s, nullptr, true);
    cudaDeviceSynchronize();
    cudaEventRecord(ev0);
    for (int it = 0; it < 5; ++it)
        nc_mxfp4_experts_gpu_grouped(d_lat_s, d_grp_ref_s, (int)v_ref_s.size(), d_toks_s, d_wts_s, d_inter_s, d_acc_s, L_sat, I_sat, clamp_s, nullptr, false);
    cudaEventRecord(ev1);
    for (int it = 0; it < 5; ++it)
        nc_mxfp4_experts_gpu_grouped(d_lat_s, d_grp_tc_s, (int)v_tc_s.size(), d_toks_s, d_wts_s, d_inter_s, d_acc_s, L_sat, I_sat, clamp_s, nullptr, true);
    cudaEventRecord(ev2);
    cudaEventSynchronize(ev2);
    float ref_ms = 0.0f, tc_ms = 0.0f;
    cudaEventElapsedTime(&ref_ms, ev0, ev1);
    cudaEventElapsedTime(&tc_ms, ev1, ev2);
    cudaEventDestroy(ev0); cudaEventDestroy(ev1); cudaEventDestroy(ev2);
    cudaFree(dw1p_s); cudaFree(dw1s_s); cudaFree(dw2p_s); cudaFree(dw2s_s);
    cudaFree(d_lat_s); cudaFree(d_inter_s); cudaFree(d_acc_s); cudaFree(d_toks_s); cudaFree(d_wts_s);
    cudaFree(d_grp_tc_s); cudaFree(d_grp_ref_s);
    std::printf("[PASS/CHECK] MXFP4 Grouped WMMA TC (T=%d, L=%d, I=%d): cos=%.7f | 64x32-tok (L=3072,I=1024): ref=%.3fms tc=%.3fms (%.2fx)\n",
                T, L, I, cos_sim, ref_ms * 0.2f, tc_ms * 0.2f, ref_ms / (tc_ms + 1e-6f));

    // Also verify single-pass 64-token WMMA TC on non-multiple-of-32 T=47 and full T=64 (exercises c_acc0 + c_acc1 + pure-int dequant!)
    bool ok64 = true;
    for (int T2 : {47, 64}) {
        std::vector<uint16_t> hlat2((size_t)T2 * L);
        for (auto& x : hlat2) x = f32_to_bf16(dist(rng));
        std::vector<int32_t> htk2(T2);
        std::vector<float> hwt2(T2, 0.25f);
        for (int t = 0; t < T2; ++t) htk2[t] = t;
        __nv_bfloat16 *dlat2, *dint2;
        float *dacc_r2, *dacc_t2, *dwt2;
        int32_t *dtk2;
        GpuExpertGroup *dg_r2, *dg_t2;
        cudaMalloc(&dlat2, (size_t)T2 * L * 2);
        cudaMalloc(&dint2, (size_t)T2 * I * 2);
        cudaMalloc(&dacc_r2, (size_t)T2 * L * 4);
        cudaMalloc(&dacc_t2, (size_t)T2 * L * 4);
        cudaMalloc(&dtk2, (size_t)T2 * 4);
        cudaMalloc(&dwt2, (size_t)T2 * 4);
        cudaMemcpy(dlat2, hlat2.data(), (size_t)T2 * L * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dtk2, htk2.data(), (size_t)T2 * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dwt2, hwt2.data(), (size_t)T2 * 4, cudaMemcpyHostToDevice);
        cudaMemset(dacc_r2, 0, (size_t)T2 * L * 4);
        cudaMemset(dacc_t2, 0, (size_t)T2 * L * 4);
        std::vector<GpuExpertGroup> vr2;
        for (int off = 0; off < T2; off += 8)
            vr2.push_back(GpuExpertGroup{dw1p, dw1s, dw2p, dw2s, off, std::min(8, T2 - off)});
        GpuExpertGroup vt2{dw1p, dw1s, dw2p, dw2s, 0, T2};
        cudaMalloc(&dg_r2, vr2.size() * sizeof(GpuExpertGroup));
        cudaMalloc(&dg_t2, sizeof(GpuExpertGroup));
        cudaMemcpy(dg_r2, vr2.data(), vr2.size() * sizeof(GpuExpertGroup), cudaMemcpyHostToDevice);
        cudaMemcpy(dg_t2, &vt2, sizeof(GpuExpertGroup), cudaMemcpyHostToDevice);
        nc_mxfp4_experts_gpu_grouped(dlat2, dg_r2, (int)vr2.size(), dtk2, dwt2, dint2, dacc_r2, L, I, clamp_s, nullptr, false);
        nc_mxfp4_experts_gpu_grouped(dlat2, dg_t2, 1, dtk2, dwt2, dint2, dacc_t2, L, I, clamp_s, nullptr, true);
        cudaDeviceSynchronize();
        std::vector<float> hr2((size_t)T2 * L), ht2((size_t)T2 * L);
        cudaMemcpy(hr2.data(), dacc_r2, hr2.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(ht2.data(), dacc_t2, ht2.size() * 4, cudaMemcpyDeviceToHost);
        double d2 = 0, a2 = 0, b2 = 0;
        for (size_t i = 0; i < hr2.size(); ++i) { d2 += (double)hr2[i] * ht2[i]; a2 += (double)hr2[i] * hr2[i]; b2 += (double)ht2[i] * ht2[i]; }
        double c2 = d2 / (std::sqrt(a2 * b2) + 1e-12);
        std::printf("[%s] MXFP4 Grouped WMMA TC Single-Pass (T=%d, L=%d, I=%d): cos=%.7f\n",
                    (c2 > 0.9999) ? "PASS/CHECK" : "FAIL", T2, L, I, c2);
        if (c2 <= 0.9999) ok64 = false;
        cudaFree(dlat2); cudaFree(dint2); cudaFree(dacc_r2); cudaFree(dacc_t2);
        cudaFree(dtk2); cudaFree(dwt2); cudaFree(dg_r2); cudaFree(dg_t2);
    }

    cudaFree(dw1p); cudaFree(dw1s); cudaFree(dw2p); cudaFree(dw2s);
    cudaFree(d_lat); cudaFree(d_inter); cudaFree(d_acc_ref); cudaFree(d_acc_tc);
    cudaFree(d_toks); cudaFree(d_wts); cudaFree(d_grp);
    return (cos_sim > 0.999) && ok64;
}

static bool test_mmproj_gguf() {
    NcMmprojEncoder enc;
    std::vector<uint16_t> out;
    int toks = 0;
    std::string err;
    if (enc.encode_rgb(nullptr, 0, 0, out, toks, err)) {
        std::printf("[FAIL] mmproj encode_rgb should fail when unloaded\n");
        return false;
    }

    // 1) Deterministic check: Mistral3 channel-major spatial unfold [H, sm, sm]
    {
        const int nh = 4, nw = 4, H = 3, sm = 2;
        std::vector<float> x((size_t)nh * nw * H);
        for (int py = 0; py < nh; ++py) {
            for (int px = 0; px < nw; ++px) {
                for (int c = 0; c < H; ++c) {
                    x[((size_t)py * nw + px) * H + c] = (float)(py * 100 + px * 10 + c);
                }
            }
        }
        std::vector<float> unfolded((size_t)(nh / sm) * (nw / sm) * sm * sm * H, -1.0f);
        NcMmprojEncoder::unfold_patch_merge(x.data(), nh, nw, H, sm, unfolded.data());
        for (int my = 0; my < nh / sm; ++my) {
            for (int mx = 0; mx < nw / sm; ++mx) {
                const float* row = unfolded.data() + (size_t)(my * (nw / sm) + mx) * (sm * sm * H);
                for (int c = 0; c < H; ++c) {
                    for (int dy = 0; dy < sm; ++dy) {
                        for (int dx = 0; dx < sm; ++dx) {
                            const float expected = (float)((my * sm + dy) * 100 + (mx * sm + dx) * 10 + c);
                            const float got = row[(size_t)c * (sm * sm) + dy * sm + dx];
                            if (std::fabs(got - expected) > 1e-6f) {
                                std::printf("[FAIL] mmproj unfold_patch_merge mismatch at (%d,%d,c=%d,dy=%d,dx=%d): got=%.1f exp=%.1f\n",
                                            my, mx, c, dy, dx, got, expected);
                                return false;
                            }
                        }
                    }
                }
            }
        }
    }

    // 2) Deterministic check: Pixtral 2D axial RoPE (py even freqs [0..hd/2), px odd freqs [hd/2..hd), adjacent pairs)
    {
        const int nh = 3, nw = 4, hd = 8, half = hd / 2;
        const float base = 10000.0f;
        std::vector<float> rcos((size_t)nh * nw * half), rsin((size_t)nh * nw * half);
        NcMmprojEncoder::build_2d_rope(nh, nw, hd, base, rcos.data(), rsin.data());
        std::vector<float> v((size_t)nh * nw * hd, 0.0f);
        for (int tok = 0; tok < nh * nw; ++tok) {
            for (int d = 0; d < hd; ++d) v[(size_t)tok * hd + d] = (d % 2 == 0) ? 1.0f : 0.25f;
        }
        NcMmprojEncoder::apply_2d_rope(v.data(), nh * nw, 1, hd, rcos.data(), rsin.data());
        for (int py = 0; py < nh; ++py) {
            for (int px = 0; px < nw; ++px) {
                const int tok = py * nw + px;
                const float* row = v.data() + (size_t)tok * hd;
                for (int p = 0; p < half; ++p) {
                    const float theta = (p < half / 2)
                        ? ((float)py / std::pow(base, (4.0f * p) / (float)hd))
                        : ((float)px / std::pow(base, (4.0f * (p - half / 2) + 2.0f) / (float)hd));
                    const float exp0 = 1.0f * std::cos(theta) - 0.25f * std::sin(theta);
                    const float exp1 = 1.0f * std::sin(theta) + 0.25f * std::cos(theta);
                    if (std::fabs(row[2 * p] - exp0) > 1e-5f || std::fabs(row[2 * p + 1] - exp1) > 1e-5f) {
                        std::printf("[FAIL] mmproj 2D RoPE mismatch at (py=%d,px=%d,p=%d)\n", py, px, p);
                        return false;
                    }
                }
            }
        }
    }

    const char* mp = std::getenv("STRATA_TEST_MMPROJ");
    FILE* fp = (mp && mp[0]) ? std::fopen(mp, "rb") : nullptr;
    if (!fp) {
        std::printf("[PASS/CHECK] mmproj GGUF guard + 2D RoPE + unfold OK (STRATA_TEST_MMPROJ unset, skipped live encode)\n");
        return true;
    }
    std::fclose(fp);
    if (!enc.load(mp, 0, err)) {
        std::printf("[FAIL] mmproj load failed: %s\n", err.c_str());
        return false;
    }
    std::vector<uint8_t> rgb(56 * 56 * 3, 128);
    if (!enc.encode_rgb(rgb.data(), 56, 56, out, toks, err)) {
        std::printf("[FAIL] mmproj encode_rgb(56x56) failed: %s\n", err.c_str());
        return false;
    }
    bool pass = (toks == 5 && (int)out.size() == 5 * 3072);
    std::printf("[%s] mmproj GGUF Pixtral (56x56 -> %d vision tokens, dim=%d)\n",
                pass ? "PASS/CHECK" : "FAIL", toks, enc.config().projection_dim);
    return pass;
}

static bool test_dsa_indexer_tc_parity() {
    int cc_major = 0;
    cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, 0);
    if (cc_major < 8) {
        std::printf("[PASS/CHECK] DSA Indexer WMMA TC: skipped on sm_%d (< sm_80)\n", cc_major * 10);
        return true;
    }
    const int T = 256, kv_len = 32768, H = 4, D = 128, K = 2048;
    const int pos_start = kv_len - T;
    std::mt19937 rng(777);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<uint16_t> hq((size_t)T * H * D), hw((size_t)T * H), hk((size_t)kv_len * D);
    for (auto& v : hq) v = f32_to_bf16(dist(rng));
    for (auto& v : hw) v = f32_to_bf16(std::abs(dist(rng)) + 0.1f);
    for (auto& v : hk) v = f32_to_bf16(dist(rng));

    __nv_bfloat16 *dq, *dw, *dk;
    float* d_sc;
    int32_t *d_top_ref, *d_top_tc;
    cudaMalloc(&dq, hq.size() * 2); cudaMalloc(&dw, hw.size() * 2); cudaMalloc(&dk, hk.size() * 2);
    cudaMalloc(&d_sc, (size_t)T * kv_len * sizeof(float));
    cudaMalloc(&d_top_ref, (size_t)T * K * sizeof(int32_t));
    cudaMalloc(&d_top_tc, (size_t)T * K * sizeof(int32_t));
    cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dk, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice);

    nc_dsa_indexer_topk(dq, dw, dk, d_sc, d_top_ref, pos_start, T, H, D, K, nullptr, nullptr, false);
    nc_dsa_indexer_topk(dq, dw, dk, d_sc, d_top_tc,  pos_start, T, H, D, K, nullptr, nullptr, true);
    cudaDeviceSynchronize();

    std::vector<int32_t> href((size_t)T * K), htc((size_t)T * K);
    cudaMemcpy(href.data(), d_top_ref, href.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(htc.data(),  d_top_tc,  htc.size() * 4,  cudaMemcpyDeviceToHost);
    int mismatch = 0;
    for (int t = 0; t < T; ++t) {
        std::set<int32_t> sref(href.begin() + (size_t)t * K, href.begin() + (size_t)(t + 1) * K);
        for (int i = 0; i < K; ++i) {
            if (!sref.count(htc[(size_t)t * K + i])) mismatch++;
        }
    }

    cudaEvent_t e0, e1, e2;
    cudaEventCreate(&e0); cudaEventCreate(&e1); cudaEventCreate(&e2);
    cudaEventRecord(e0);
    for (int it = 0; it < 5; ++it)
        nc_dsa_indexer_topk(dq, dw, dk, d_sc, d_top_ref, pos_start, T, H, D, K, nullptr, nullptr, false);
    cudaEventRecord(e1);
    for (int it = 0; it < 5; ++it)
        nc_dsa_indexer_topk(dq, dw, dk, d_sc, d_top_tc,  pos_start, T, H, D, K, nullptr, nullptr, true);
    cudaEventRecord(e2);
    cudaEventSynchronize(e2);
    float ref_ms = 0, tc_ms = 0;
    cudaEventElapsedTime(&ref_ms, e0, e1);
    cudaEventElapsedTime(&tc_ms,  e1, e2);
    cudaEventDestroy(e0); cudaEventDestroy(e1); cudaEventDestroy(e2);
    cudaFree(dq); cudaFree(dw); cudaFree(dk); cudaFree(d_sc); cudaFree(d_top_ref); cudaFree(d_top_tc);

    bool pass = (mismatch <= T * 4);
    std::printf("[%s] DSA Indexer WMMA TC (T=%d, kv=%d, K=%d): mismatch=%d | ref=%.3fms tc=%.3fms (%.2fx)\n",
                pass ? "PASS/CHECK" : "FAIL", T, kv_len, K, mismatch, ref_ms * 0.2f, tc_ms * 0.2f, ref_ms / (tc_ms + 1e-6f));
    return pass;
}

static bool test_dense_bf16_prefill_cache() {
    const int M = 256, N = 3072, K = 3072;
    const size_t nsb = (size_t)N * (K / 256);
    std::vector<uint8_t> h_raw(nsb * 144, 0);
    for (size_t i = 0; i < nsb; ++i) {
        h_raw[i * 144 + 0] = 0x00; h_raw[i * 144 + 1] = 0x38; // d = 0.5
        h_raw[i * 144 + 4] = 0x11;
        h_raw[i * 144 + 16 + (i & 63)] = (uint8_t)(0x23 + (i & 15));
    }
    std::mt19937 rng(909);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<uint16_t> h_a((size_t)M * K);
    for (auto& v : h_a) v = f32_to_bf16(dist(rng));

    uint8_t* d_raw = nullptr;
    __nv_bfloat16 *d_a = nullptr, *d_c_deq = nullptr, *d_c_cache = nullptr, *d_scr = nullptr, *d_bf16 = nullptr;
    cudaMalloc(&d_raw, h_raw.size());
    cudaMalloc(&d_a, h_a.size() * 2);
    cudaMalloc(&d_c_deq, (size_t)M * N * 2);
    cudaMalloc(&d_c_cache, (size_t)M * N * 2);
    cudaMalloc(&d_scr, (size_t)N * K * 2);
    cudaMalloc(&d_bf16, (size_t)N * K * 2);
    cudaMemcpy(d_raw, h_raw.data(), h_raw.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_a, h_a.data(), h_a.size() * 2, cudaMemcpyHostToDevice);

    cublasHandle_t cublas = nullptr;
    cublasCreate(&cublas);
    NcLinearWeight w;
    w.qtype = NcQuantType::Q4_K;
    w.raw = d_raw;
    w.N = N; w.K = K;

    nc_linear(cublas, d_a, w, d_c_deq, M, d_scr, nullptr, nullptr, nullptr, (size_t)N * K);
    nc_cache_linear_bf16(w, d_bf16, nullptr);
    w.bf16 = d_bf16;
    nc_linear(cublas, d_a, w, d_c_cache, M, d_scr, nullptr, nullptr, nullptr, (size_t)N * K);
    cudaDeviceSynchronize();

    std::vector<uint16_t> h_deq((size_t)M * N), h_cache((size_t)M * N);
    cudaMemcpy(h_deq.data(), d_c_deq, h_deq.size() * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_cache.data(), d_c_cache, h_cache.size() * 2, cudaMemcpyDeviceToHost);
    int diff = 0;
    for (size_t i = 0; i < h_deq.size(); ++i) if (h_deq[i] != h_cache[i]) diff++;

    cudaEvent_t e0, e1, e2;
    cudaEventCreate(&e0); cudaEventCreate(&e1); cudaEventCreate(&e2);
    w.bf16 = nullptr;
    cudaEventRecord(e0);
    for (int it = 0; it < 20; ++it)
        nc_linear(cublas, d_a, w, d_c_deq, M, d_scr, nullptr, nullptr, nullptr, (size_t)N * K);
    cudaEventRecord(e1);
    w.bf16 = d_bf16;
    for (int it = 0; it < 20; ++it)
        nc_linear(cublas, d_a, w, d_c_cache, M, d_scr, nullptr, nullptr, nullptr, (size_t)N * K);
    cudaEventRecord(e2);
    cudaEventSynchronize(e2);
    float ms_deq = 0, ms_cache = 0;
    cudaEventElapsedTime(&ms_deq, e0, e1);
    cudaEventElapsedTime(&ms_cache, e1, e2);
    cudaEventDestroy(e0); cudaEventDestroy(e1); cudaEventDestroy(e2);
    cublasDestroy(cublas);
    cudaFree(d_raw); cudaFree(d_a); cudaFree(d_c_deq); cudaFree(d_c_cache); cudaFree(d_scr); cudaFree(d_bf16);

    bool pass = (diff == 0);
    std::printf("[%s] Dense BF16 Prefill Cache (Q4_K M=%d N=%d K=%d): diff=%d | deq=%.3fms cached=%.3fms (%.2fx)\n",
                pass ? "PASS/CHECK" : "FAIL", M, N, K, diff, ms_deq / 20.0f, ms_cache / 20.0f, ms_deq / (ms_cache + 1e-6f));
    return pass;
}

// Default CPU expert pool size must come from the CPUs this process may use, not every online CPU (CPU only).
static bool test_auto_cpu_threads() {
    const int usable = nc_usable_cpu_count();
    const int auto_thr = nc_auto_cpu_threads();
    const int hc = static_cast<int>(std::thread::hardware_concurrency());
    bool ok = usable >= 1 && auto_thr >= 1 && auto_thr <= usable && (hc <= 0 || usable <= hc);
#if defined(__linux__)
    ok = ok && auto_thr <= std::max(1, usable - 3);
#endif
    CpuMxfp4Pool pool;   // num_threads = 0 -> auto
    ok = ok && pool.num_threads() == auto_thr;
    std::printf("[PASS/CHECK] Auto CPU threads: usable=%d of %d online -> pool=%d: %s\n",
                usable, hc, pool.num_threads(), ok ? "OK" : "FAIL");
    return ok;
}

static bool test_dsa_kv_quant_parity() {
    if (nc_kv_row_bytes(256, NcKvType::BF16) != 512 ||
        nc_kv_row_bytes(256, NcKvType::Q8_0) != 272 ||
        nc_kv_row_bytes(256, NcKvType::Q4_0) != 144) {
        std::printf("[FAIL] nc_kv_row_bytes mismatch\n");
        return false;
    }

    const int kv_len = 640;
    const int n_heads = 16;
    const int head_dim = 256;
    const int topk = 256;

    std::mt19937 rng(2026);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);

    auto f32_to_bf16_u16 = [](float x) -> uint16_t {
        uint32_t u = 0; std::memcpy(&u, &x, 4);
        return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
    };
    auto bf16_u16_to_f32 = [](uint16_t h) -> float {
        uint32_t u = static_cast<uint32_t>(h) << 16;
        float x = 0.0f; std::memcpy(&x, &u, 4); return x;
    };

    std::vector<uint16_t> h_k((size_t)kv_len * head_dim);
    std::vector<uint16_t> h_v((size_t)kv_len * head_dim);
    std::vector<uint16_t> h_q((size_t)n_heads * head_dim);
    for (auto& x : h_k) x = f32_to_bf16_u16(dist(rng));
    for (auto& x : h_v) x = f32_to_bf16_u16(dist(rng));
    for (auto& x : h_q) x = f32_to_bf16_u16(dist(rng));
    // Give 16 keys (even indices, present in sparse_idx) realistic alignment with the 16 Q heads
    for (int h = 0; h < n_heads; ++h) {
        int t_sig = ((h * 19) % (kv_len / 2)) * 2;
        for (int d = 0; d < head_dim; ++d) {
            float kv = bf16_u16_to_f32(h_k[(size_t)t_sig * head_dim + d]) + 0.8f * bf16_u16_to_f32(h_q[(size_t)h * head_dim + d]);
            h_k[(size_t)t_sig * head_dim + d] = f32_to_bf16_u16(kv);
        }
    }

    std::vector<int32_t> h_sparse(topk);
    for (int i = 0; i < topk; ++i) h_sparse[i] = (i * 2) % kv_len;

    void *d_k_in = nullptr, *d_v_in = nullptr, *d_q = nullptr, *d_sp = nullptr;
    void *d_k_bf16 = nullptr, *d_v_bf16 = nullptr;
    void *d_k_q8 = nullptr, *d_v_q8 = nullptr;
    void *d_k_q4 = nullptr, *d_v_q4 = nullptr;
    void *d_o_bf16 = nullptr, *d_o_q8 = nullptr, *d_o_q4 = nullptr;
    void *d_split_o = nullptr, *d_split_ml = nullptr;

    cudaMalloc(&d_k_in, h_k.size() * 2);
    cudaMalloc(&d_v_in, h_v.size() * 2);
    cudaMalloc(&d_q, h_q.size() * 2);
    cudaMalloc(&d_sp, h_sparse.size() * sizeof(int32_t));
    cudaMalloc(&d_k_bf16, (size_t)kv_len * nc_kv_row_bytes(head_dim, NcKvType::BF16));
    cudaMalloc(&d_v_bf16, (size_t)kv_len * nc_kv_row_bytes(head_dim, NcKvType::BF16));
    cudaMalloc(&d_k_q8, (size_t)kv_len * nc_kv_row_bytes(head_dim, NcKvType::Q8_0));
    cudaMalloc(&d_v_q8, (size_t)kv_len * nc_kv_row_bytes(head_dim, NcKvType::Q8_0));
    cudaMalloc(&d_k_q4, (size_t)kv_len * nc_kv_row_bytes(head_dim, NcKvType::Q4_0));
    cudaMalloc(&d_v_q4, (size_t)kv_len * nc_kv_row_bytes(head_dim, NcKvType::Q4_0));
    cudaMalloc(&d_o_bf16, h_q.size() * 2);
    cudaMalloc(&d_o_q8, h_q.size() * 2);
    cudaMalloc(&d_o_q4, h_q.size() * 2);
    cudaMalloc(&d_split_o, (size_t)n_heads * 64 * head_dim * sizeof(float));
    cudaMalloc(&d_split_ml, (size_t)n_heads * 64 * 2 * sizeof(float));

    cudaMemcpy(d_k_in, h_k.data(), h_k.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_v_in, h_v.data(), h_v.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_q, h_q.data(), h_q.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_sp, h_sparse.data(), h_sparse.size() * sizeof(int32_t), cudaMemcpyHostToDevice);

    // Append in two chunks (600 + 40) to exercise pos_start > 0
    nc_kv_cache_append((const __nv_bfloat16*)d_k_in, (const __nv_bfloat16*)d_v_in, d_k_bf16, d_v_bf16, 0, 600, head_dim, 0, NcKvType::BF16);
    nc_kv_cache_append((const __nv_bfloat16*)d_k_in + 600 * head_dim, (const __nv_bfloat16*)d_v_in + 600 * head_dim, d_k_bf16, d_v_bf16, 600, 40, head_dim, 0, NcKvType::BF16);

    nc_kv_cache_append((const __nv_bfloat16*)d_k_in, (const __nv_bfloat16*)d_v_in, d_k_q8, d_v_q8, 0, 600, head_dim, 0, NcKvType::Q8_0);
    nc_kv_cache_append((const __nv_bfloat16*)d_k_in + 600 * head_dim, (const __nv_bfloat16*)d_v_in + 600 * head_dim, d_k_q8, d_v_q8, 600, 40, head_dim, 0, NcKvType::Q8_0);

    nc_kv_cache_append((const __nv_bfloat16*)d_k_in, (const __nv_bfloat16*)d_v_in, d_k_q4, d_v_q4, 0, 600, head_dim, 0, NcKvType::Q4_0);
    nc_kv_cache_append((const __nv_bfloat16*)d_k_in + 600 * head_dim, (const __nv_bfloat16*)d_v_in + 600 * head_dim, d_k_q4, d_v_q4, 600, 40, head_dim, 0, NcKvType::Q4_0);

    auto run_and_cos = [&](const int32_t* sp, double& cos_q8, double& cos_q4) {
        nc_mqa_attention((const __nv_bfloat16*)d_q, d_k_bf16, d_v_bf16, sp, topk, (__nv_bfloat16*)d_o_bf16, (float*)d_split_o, (float*)d_split_ml, kv_len - 1, 1, n_heads, head_dim, 0, nullptr, NcKvType::BF16);
        nc_mqa_attention((const __nv_bfloat16*)d_q, d_k_q8,   d_v_q8,   sp, topk, (__nv_bfloat16*)d_o_q8,   (float*)d_split_o, (float*)d_split_ml, kv_len - 1, 1, n_heads, head_dim, 0, nullptr, NcKvType::Q8_0);
        nc_mqa_attention((const __nv_bfloat16*)d_q, d_k_q4,   d_v_q4,   sp, topk, (__nv_bfloat16*)d_o_q4,   (float*)d_split_o, (float*)d_split_ml, kv_len - 1, 1, n_heads, head_dim, 0, nullptr, NcKvType::Q4_0);
        cudaDeviceSynchronize();

        std::vector<uint16_t> o_b(h_q.size()), o_8(h_q.size()), o_4(h_q.size());
        cudaMemcpy(o_b.data(), d_o_bf16, h_q.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(o_8.data(), d_o_q8,   h_q.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(o_4.data(), d_o_q4,   h_q.size() * 2, cudaMemcpyDeviceToHost);
        auto calc_cos = [&](const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
            double dot = 0.0, na = 0.0, nb = 0.0;
            for (size_t i = 0; i < a.size(); ++i) {
                double fa = bf16_u16_to_f32(a[i]), fb = bf16_u16_to_f32(b[i]);
                dot += fa * fb; na += fa * fa; nb += fb * fb;
            }
            return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
        };
        cos_q8 = calc_cos(o_b, o_8);
        cos_q4 = calc_cos(o_b, o_4);
    };

    double c8_dense = 0.0, c4_dense = 0.0, c8_sp = 0.0, c4_sp = 0.0;
    run_and_cos(nullptr, c8_dense, c4_dense);
    run_and_cos((const int32_t*)d_sp, c8_sp, c4_sp);

    cudaFree(d_k_in); cudaFree(d_v_in); cudaFree(d_q); cudaFree(d_sp);
    cudaFree(d_k_bf16); cudaFree(d_v_bf16);
    cudaFree(d_k_q8); cudaFree(d_v_q8);
    cudaFree(d_k_q4); cudaFree(d_v_q4);
    cudaFree(d_o_bf16); cudaFree(d_o_q8); cudaFree(d_o_q4);
    cudaFree(d_split_o); cudaFree(d_split_ml);

    bool pass = (c8_dense > 0.9995 && c4_dense > 0.985 && c8_sp > 0.9995 && c4_sp > 0.985);
    std::printf("[%s] DSA KV quant parity (dense: Q8_0 cos=%.6f, Q4_0 cos=%.6f | sparse: Q8_0 cos=%.6f, Q4_0 cos=%.6f)\n",
                pass ? "PASS/CHECK" : "FAIL", c8_dense, c4_dense, c8_sp, c4_sp);
    return pass;
}

// MTP speculative sampling (nc_sampling.hpp) must emit tokens distributed exactly as plain sampling with the same
// temperature / top_p / min_p / top_k. CPU only, fixed seeds.
static double ut_total_variation(const std::vector<double>& p, const std::vector<long>& cnt, long n) {
    double tv = 0.0;
    for (size_t i = 0; i < p.size(); ++i) tv += std::fabs((double)cnt[i] / (double)n - p[i]);
    return 0.5 * tv;
}

static bool test_mtp_spec_sampling_single_step() {
    const int V = 64;
    const long N = 400000;
    const NcSamplingParams cfgs[4] = {{1.0f, 1.0f, 0.005f, 0}, {0.7f, 0.9f, 0.0f, 20},
                                      {1.3f, 0.95f, 0.05f, 0}, {1.0f, 1.0f, 0.0f, 0}};
    std::mt19937_64 rng(12345);
    std::normal_distribution<float> nd(0.0f, 3.0f);
    bool ok = true;
    int cases = 0;
    double worst_tv = 0.0, worst_tv_plain = 0.0, worst_acc_err = 0.0;
    for (int trial = 0; trial < 3; ++trial) {
        std::vector<float> lg((size_t)V);
        for (auto& x : lg) x = nd(rng);
        for (const auto& sp : cfgs) {
            NcSamplingDist d;
            nc_sampling_dist(lg.data(), V, sp, d);
            std::vector<double> p((size_t)V, 0.0);
            for (size_t i = 0; i < d.ids.size(); ++i) p[(size_t)d.ids[i]] = d.w[i] / d.total;
            int outside = -1;   // a token the filters removed: must always be rejected
            for (int t = 0; t < V && outside < 0; ++t) if (p[(size_t)t] == 0.0) outside = t;
            const int drafts[3] = {d.ids[0], d.ids[d.ids.size() / 2], outside};
            for (int draft : drafts) {
                if (draft < 0) continue;
                std::vector<long> cnt((size_t)V, 0), cnt_plain((size_t)V, 0);
                long acc = 0;
                for (long n = 0; n < N; ++n) {
                    bool a = false;
                    cnt[(size_t)nc_spec_accept_or_resample(d, draft, rng, a)]++;
                    acc += a;
                    cnt_plain[(size_t)nc_sample_dist(d, rng)]++;
                }
                long leaked = 0;
                for (int t = 0; t < V; ++t) if (p[(size_t)t] == 0.0) leaked += cnt[(size_t)t];
                const double tv = ut_total_variation(p, cnt, N);
                const double tv_plain = ut_total_variation(p, cnt_plain, N);
                const double acc_err = std::fabs((double)acc / (double)N - p[(size_t)draft]);
                worst_tv = std::max(worst_tv, tv);
                worst_tv_plain = std::max(worst_tv_plain, tv_plain);
                worst_acc_err = std::max(worst_acc_err, acc_err);
                if (!(tv < 0.006) || leaked != 0 || !(acc_err < 0.004)) ok = false;
                ++cases;
            }
        }
    }
    std::printf("[PASS/CHECK] MTP speculative sampling, one step (%d cases x %ld draws): max TV %.5f (plain sampling %.5f), "
                "max |accept rate - p(draft)| %.5f: %s\n", cases, N, worst_tv, worst_tv_plain, worst_acc_err, ok ? "OK" : "FAIL");
    return ok;
}

// Whole draft chains through nc_spec_verify_drafts on a toy model: the joint distribution of the first three emitted
// tokens must equal the product of the target conditionals, whatever the draft depth.
static bool test_mtp_spec_sampling_chain() {
    const int V = 8, L = 3;
    const long N = 1000000;
    const NcSamplingParams sp{0.8f, 0.95f, 0.02f, 0};
    auto mix = [](uint64_t x) {   // splitmix64 finalizer
        x += 0x9E3779B97F4A7C15ull;
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
        return x ^ (x >> 31);
    };
    auto ctx_hash = [&](const std::vector<int>& ctx) {
        uint64_t h = 0x243F6A8885A308D3ull;
        for (int t : ctx) h = mix(h ^ (uint64_t)(t + 1));
        return h;
    };
    auto toy_logits = [&](const std::vector<int>& ctx, std::vector<float>& out) {   // logits in [-3, 3)
        uint64_t h = ctx_hash(ctx);
        out.resize((size_t)V);
        for (auto& x : out) { h = mix(h); x = (float)((double)(h >> 11) * 0x1.0p-53 * 6.0 - 3.0); }
    };
    auto toy_draft = [&](const std::vector<int>& ctx) {   // deterministic drafter: usually the argmax, sometimes not
        std::vector<float> lg;
        toy_logits(ctx, lg);
        const uint64_t h = ctx_hash(ctx) >> 7;
        return (h % 3 == 0) ? (int)((h >> 3) % V) : nc_argmax_logits(lg.data(), V);
    };
    std::vector<double> p_ref((size_t)V * V * V, 0.0);
    {
        std::vector<float> lg;
        NcSamplingDist d0, d1, d2;
        toy_logits({}, lg);
        nc_sampling_dist(lg.data(), V, sp, d0);
        for (size_t a = 0; a < d0.ids.size(); ++a) {
            toy_logits({d0.ids[a]}, lg);
            nc_sampling_dist(lg.data(), V, sp, d1);
            for (size_t b = 0; b < d1.ids.size(); ++b) {
                toy_logits({d0.ids[a], d1.ids[b]}, lg);
                nc_sampling_dist(lg.data(), V, sp, d2);
                for (size_t c = 0; c < d2.ids.size(); ++c) {
                    p_ref[((size_t)d0.ids[a] * V + (size_t)d1.ids[b]) * V + (size_t)d2.ids[c]] =
                        (d0.w[a] / d0.total) * (d1.w[b] / d1.total) * (d2.w[c] / d2.total);
                }
            }
        }
    }
    bool ok = true;
    std::mt19937_64 rng(777);
    for (int depth = 0; depth <= 3; ++depth) {   // depth 0: no drafts, i.e. plain sampling (the control)
        std::vector<long> cnt(p_ref.size(), 0);
        long drafted = 0, accepted = 0;
        bool depth_ok = true;
        std::vector<int> out, drafts, step, ctx;
        std::vector<std::vector<float>> rows;
        for (long n = 0; n < N; ++n) {
            out.clear();
            while ((int)out.size() < L) {
                drafts.clear();
                ctx = out;
                for (int k = 0; k < depth; ++k) { drafts.push_back(toy_draft(ctx)); ctx.push_back(drafts.back()); }
                rows.assign((size_t)depth + 1, {});
                auto target = [&](int i) -> const float* {
                    std::vector<int> c = out;
                    c.insert(c.end(), drafts.begin(), drafts.begin() + i);
                    toy_logits(c, rows[(size_t)i]);
                    return rows[(size_t)i].data();
                };
                step.clear();
                const int acc = nc_spec_verify_drafts(drafts, V, sp, target, rng, step);
                if (acc < 0 || (int)step.size() != acc + 1) { depth_ok = false; break; }
                drafted += depth;
                accepted += acc;
                out.insert(out.end(), step.begin(), step.end());
            }
            if (!depth_ok) break;
            cnt[((size_t)out[0] * V + (size_t)out[1]) * V + (size_t)out[2]]++;
        }
        long leaked = 0;
        for (size_t i = 0; i < p_ref.size(); ++i) if (p_ref[i] == 0.0) leaked += cnt[i];
        const double tv = ut_total_variation(p_ref, cnt, N);
        depth_ok = depth_ok && tv < 0.01 && leaked == 0;
        ok &= depth_ok;
        std::printf("[PASS/CHECK] MTP speculative sampling, draft chains depth %d (%ld x %d tokens): TV %.5f over %zu "
                    "outcomes, accept %.1f%%: %s\n", depth, N, L, tv, p_ref.size(),
                    100.0 * (double)accepted / (double)std::max(1L, drafted), depth_ok ? "OK" : "FAIL");
    }
    return ok;
}

static bool test_tekken_consecutive_turns() {
    using Msg = TekkenTokenizer::ChatMessage;
    using TC  = TekkenTokenizer::ToolCall;
    std::vector<Msg> in = {
        {"system", "sys", "", {}},
        {"user", "x", "", {}},
        {"user", "y", "", {}},
        {"user", "", "", {}},
        {"assistant", "a", "think1", {}},
        {"assistant", "b", "", {TC{"f", "{}"}}},
        {"tool", "res1", "", {}},
        {"tool", "res2", "", {}},
    };
    auto out = TekkenTokenizer::normalize_v15_messages(in);
    bool pass = (out.size() == 4) &&
                (out[0].role == "user" && out[0].content == "x\n\ny") &&
                (out[1].role == "assistant" && out[1].content == "a\n\nb" &&
                 out[1].reasoning_content == "think1" && out[1].tool_calls.size() == 1 &&
                 out[1].tool_calls[0].name == "f") &&
                (out[2].role == "tool" && out[2].content == "res1") &&
                (out[3].role == "tool" && out[3].content == "res2");

    // Also verify multi-turn + tool-result multimodal part ordering and consecutive-user merge
    {
        using CP = TekkenTokenizer::ContentPart;
        Msg u1; u1.role = "user"; u1.parts = {CP{true, "", "data:image/png;base64,AAA"}, CP{false, "first", ""}};
        Msg u2; u2.role = "user"; u2.content = "followup";
        Msg a1; a1.role = "assistant"; a1.content = "ok";
        Msg t1; t1.role = "tool"; t1.parts = {CP{false, "shot:", ""}, CP{true, "", "data:image/png;base64,BBB"}};
        Msg u3; u3.role = "user"; u3.content = "describe both";
        auto mm_norm = TekkenTokenizer::normalize_v15_messages({u1, u2, a1, t1, u3});
        bool mm_ok = (mm_norm.size() == 4) &&
                     (mm_norm[0].role == "user" && mm_norm[0].parts.size() == 4 &&
                      mm_norm[0].parts[0].is_image && mm_norm[0].parts[0].image_url == "data:image/png;base64,AAA" &&
                      !mm_norm[0].parts[1].is_image && mm_norm[0].parts[1].text == "first" &&
                      !mm_norm[0].parts[2].is_image && mm_norm[0].parts[2].text == "\n\n" &&
                      !mm_norm[0].parts[3].is_image && mm_norm[0].parts[3].text == "followup") &&
                     (mm_norm[2].role == "tool" && mm_norm[2].parts.size() == 2 &&
                      mm_norm[2].parts[1].is_image && mm_norm[2].parts[1].image_url == "data:image/png;base64,BBB");
        TekkenTokenizer tok;
        std::vector<std::string> urls;
        auto ids = tok.encode_chat_v15_messages({u1, u2, a1, t1, u3}, "none", "", &urls);
        int img_tok_cnt = 0;
        for (int id : ids) if (id == TekkenTokenizer::ID_IMG) ++img_tok_cnt;
        mm_ok = mm_ok && (urls.size() == 2 && img_tok_cnt == 2 &&
                          urls[0] == "data:image/png;base64,AAA" &&
                          urls[1] == "data:image/png;base64,BBB");
        pass = pass && mm_ok;
    }
    std::printf("[%s] Tekken v15 consecutive user/assistant + multi-turn multimodal normalization (8->4 turns)\n",
                pass ? "PASS/CHECK" : "FAIL");
    return pass;
}

static bool test_mxfp4_avx512_parity() {
    const int phys = nc_physical_cpu_count();
    const int usable = nc_usable_cpu_count();
    bool topo_ok = (phys >= 1 && phys <= usable);
#if !defined(NC_HAVE_AVX512_TU)
    std::printf("[SKIP] MXFP4 AVX-512 parity: non-x86 build (phys=%d usable=%d)\n", phys, usable);
    return topo_ok;
#else
    if (!nc_cpu_has_avx512()) {
        std::printf("[SKIP] MXFP4 AVX-512 parity: CPU lacks AVX-512F/BW/DQ/VL (phys=%d usable=%d)\n", phys, usable);
        return topo_ok;
    }
    const bool has_vnni = nc_cpu_has_avx512_vnni();
    std::mt19937 rng(424242);
    std::normal_distribution<float> nd(0.0f, 0.5f);

    bool ok = topo_ok;
    const int Ks[3] = {96, 768, 4096};  // 96 exercises odd 32-weight tail; 768 & 4096 are Nano H & I
    double worst_f32_rel = 0.0;
    double worst_vnni_cos = 1.0;
    double worst_vnni_1vsm = 0.0;
    int q8_mismatch = 0;

    for (int K : Ks) {
        const int nrows = 16;
        const size_t pstride = static_cast<size_t>(K >> 1);
        const size_t sstride = static_cast<size_t>(K >> 5);
        std::vector<uint8_t> wp(static_cast<size_t>(nrows) * pstride);
        std::vector<uint8_t> ws(static_cast<size_t>(nrows) * sstride);
        for (auto& b : wp) b = static_cast<uint8_t>(rng() & 0xFF);
        for (size_t i = 0; i < ws.size(); ++i) {
            ws[i] = (i % 13 == 0) ? 0u : static_cast<uint8_t>(120 + (rng() % 11));  // include scale==0 blocks
        }

        const int T = 5;
        std::vector<float> X(static_cast<size_t>(T) * static_cast<size_t>(K));
        for (float& v : X) v = nd(rng);
        // Inject subnormal block in last token to verify finite-zero Q8_1 handling
        for (int i = 0; i < 32; ++i) X[static_cast<size_t>(T - 1) * K + i] = 1e-38f;

        const float* x_ptrs[5];
        for (int t = 0; t < T; ++t) x_ptrs[t] = X.data() + static_cast<size_t>(t) * K;

        // 1. Q8_1 quantizer parity (AVX-512 vs AVX2)
        std::vector<NcCpuActQ8_1> q_avx2(static_cast<size_t>(T) * sstride);
        std::vector<NcCpuActQ8_1> q_512(static_cast<size_t>(T) * sstride);
        for (int t = 0; t < T; ++t) {
            nc_quant_f32_to_q8_1_avx2_impl(x_ptrs[t], q_avx2.data() + static_cast<size_t>(t) * sstride, K);
            nc_quant_f32_to_q8_1_avx512_impl(x_ptrs[t], q_512.data() + static_cast<size_t>(t) * sstride, K);
        }
        for (size_t b = 0; b < q_avx2.size(); ++b) {
            if (!std::isfinite(q_512[b].d) || !std::isfinite(q_512[b].s)) ++q8_mismatch;
            if (std::fabs(q_avx2[b].d - q_512[b].d) > 1e-6f * std::max(1.0f, std::fabs(q_avx2[b].d))) ++q8_mismatch;
            for (int j = 0; j < 32; ++j) {
                if (q_512[b].qs[j] < -127 || q_512[b].qs[j] > 127) ++q8_mismatch;
                if (std::abs(static_cast<int>(q_avx2[b].qs[j]) - static_cast<int>(q_512[b].qs[j])) > 1) ++q8_mismatch;
            }
        }

        // 2. AVX-512 F32 vs AVX2 F32 (single-row, 4-row, multi-tok)
        std::vector<float> ref_1(nrows), f32_1(nrows), f32_4(nrows);
        for (int r = 0; r < nrows; ++r) {
            ref_1[r] = nc_mxfp4_dot_f32_avx2_impl(wp.data() + r * pstride, ws.data() + r * sstride, x_ptrs[0], K);
            f32_1[r] = nc_mxfp4_dot_f32_avx512_impl(wp.data() + r * pstride, ws.data() + r * sstride, x_ptrs[0], K);
        }
        for (int r = 0; r < nrows; r += 4) {
            nc_mxfp4_gemv_4rows_avx512_impl(wp.data() + r * pstride, pstride, ws.data() + r * sstride, sstride, x_ptrs[0], K, f32_4.data() + r);
        }
        std::vector<float> ref_m(nrows * T), f32_m(nrows * T);
        for (int r = 0; r < nrows; ++r) {
            nc_mxfp4_row_multi_tok_avx2_impl(wp.data() + r * pstride, ws.data() + r * sstride, x_ptrs, T, K, ref_m.data() + r * T);
            nc_mxfp4_row_multi_tok_avx512_impl(wp.data() + r * pstride, ws.data() + r * sstride, x_ptrs, T, K, f32_m.data() + r * T);
        }
        auto check_rel = [&](const std::vector<float>& a, const std::vector<float>& b) {
            double num = 0, den = 0;
            for (size_t i = 0; i < a.size(); ++i) {
                double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
                num += d * d;
                den += static_cast<double>(a[i]) * static_cast<double>(a[i]);
            }
            worst_f32_rel = std::max(worst_f32_rel, std::sqrt(num / (den + 1e-12)));
        };
        check_rel(ref_1, f32_1);
        check_rel(ref_1, f32_4);
        check_rel(ref_m, f32_m);

        // 3. AVX-512 VNNI vs AVX2 F32 (single-row, tiled 1-tok, tiled multi-tok)
        if (has_vnni) {
            const NcCpuActQ8_1* q_ptrs[5];
            for (int t = 0; t < T; ++t) q_ptrs[t] = q_512.data() + static_cast<size_t>(t) * sstride;
            std::vector<float> vnni_1(nrows), vnni_tile1(nrows), vnni_tilem(nrows * T);
            for (int r = 0; r < nrows; ++r) {
                vnni_1[r] = nc_mxfp4_dot_q8_1_avx512_vnni_impl(wp.data() + r * pstride, ws.data() + r * sstride, q_ptrs[0], K);
            }
            nc_mxfp4_tile_1tok_avx512_vnni_impl(wp.data(), pstride, ws.data(), sstride, q_ptrs[0], K, nrows, vnni_tile1.data());
            nc_mxfp4_tile_multi_tok_avx512_vnni_impl(wp.data(), pstride, ws.data(), sstride, q_ptrs, T, K, nrows, vnni_tilem.data());

            for (int r = 0; r < nrows; ++r) {
                worst_vnni_1vsm = std::max(worst_vnni_1vsm, static_cast<double>(std::fabs(vnni_1[r] - vnni_tile1[r])));
                worst_vnni_1vsm = std::max(worst_vnni_1vsm, static_cast<double>(std::fabs(vnni_tile1[r] - vnni_tilem[r * T + 0])));
            }
            double dot = 0, na = 0, nb = 0;
            for (size_t i = 0; i < ref_m.size(); ++i) {
                dot += static_cast<double>(ref_m[i]) * vnni_tilem[i];
                na  += static_cast<double>(ref_m[i]) * ref_m[i];
                nb  += static_cast<double>(vnni_tilem[i]) * vnni_tilem[i];
            }
            worst_vnni_cos = std::min(worst_vnni_cos, dot / (std::sqrt(na * nb) + 1e-12));
        }
    }

    ok = ok && (q8_mismatch == 0) && (worst_f32_rel < 1e-5) &&
         (!has_vnni || (worst_vnni_cos > 0.9999 && worst_vnni_1vsm < 1e-4));
    std::printf("[%s] MXFP4 AVX-512 parity (phys=%d/%d, vnni=%d): q8_err=%d f32_rel=%.2e vnni_min_cos=%.7f vnni_1vsm=%.2e\n",
                ok ? "PASS/CHECK" : "FAIL", phys, usable, has_vnni ? 1 : 0,
                q8_mismatch, worst_f32_rel, worst_vnni_cos, worst_vnni_1vsm);
    return ok;
#endif
}

static void set_env_local(const char* name, const char* val) {
#if defined(_WIN32)
    _putenv_s(name, val ? val : "");
#else
    if (val && *val) setenv(name, val, 1);
    else unsetenv(name);
#endif
}

// Cold-DRAM A/B microbenchmark for NemoChonk Nano-95B CPU experts (H=768, I=4096, 3.34 MiB/expert).
// Allocates 64 distinct experts (213.8 MiB > 3.3x 64 MB L3) so every sweep streams from real DDR5 RAM.
static void bench_cpu_mxfp4_matrix() {
    const int H = 768, I = 4096;
    const int N_EXPERTS = 64;
    const size_t w1p_sz = static_cast<size_t>(I) * (H / 2);
    const size_t w1s_sz = static_cast<size_t>(I) * (H / 32);
    const size_t w2p_sz = static_cast<size_t>(H) * (I / 2);
    const size_t w2s_sz = static_cast<size_t>(H) * (I / 32);
    const size_t exp_bytes = w1p_sz + w1s_sz + w2p_sz + w2s_sz;
    const double exp_mib = static_cast<double>(exp_bytes) / (1024.0 * 1024.0);

    std::printf("\n=== NemoChonk Nano-95B Cold-DRAM CPU MXFP4 A/B Benchmark ===\n");
    std::printf("Topology: phys=%d usable=%d | avx2=%d avx512=%d vnni=%d | bank=%d experts (%.1f MiB, %.2f MiB/exp)\n",
                nc_physical_cpu_count(), nc_usable_cpu_count(),
                nc_cpu_has_avx2() ? 1 : 0, nc_cpu_has_avx512() ? 1 : 0, nc_cpu_has_avx512_vnni() ? 1 : 0,
                N_EXPERTS, exp_mib * N_EXPERTS, exp_mib);

    std::vector<uint8_t> bank(static_cast<size_t>(N_EXPERTS) * exp_bytes);
    // Deterministic fast fill without spending seconds in mt19937 over 214 MB
    uint64_t st = 0x9E3779B97F4A7C15ULL;
    for (size_t i = 0; i + 8 <= bank.size(); i += 8) {
        st ^= st >> 12; st ^= st << 25; st ^= st >> 27;
        uint64_t v = st * 0x2545F4914F6CDD1DULL;
        std::memcpy(bank.data() + i, &v, 8);
    }
    // Clamp all scale bytes to realistic exponents [120..128] so no scale==0 skip inflates speed artificially
    for (int e = 0; e < N_EXPERTS; ++e) {
        uint8_t* base = bank.data() + static_cast<size_t>(e) * exp_bytes;
        uint8_t* s1 = base + w1p_sz;
        uint8_t* s2 = base + w1p_sz + w1s_sz + w2p_sz;
        for (size_t i = 0; i < w1s_sz; ++i) s1[i] = static_cast<uint8_t>(120 + (s1[i] & 7));
        for (size_t i = 0; i < w2s_sz; ++i) s2[i] = static_cast<uint8_t>(120 + (s2[i] & 7));
    }

    auto get_exp = [&](int idx, CpuExpertGroup& g) {
        const uint8_t* base = bank.data() + static_cast<size_t>(idx) * exp_bytes;
        g.fmt = ExpertFmt::MXFP4;
        g.w1_packed = base;
        g.w1_scale  = base + w1p_sz;
        g.w2_packed = base + w1p_sz + w1s_sz;
        g.w2_scale  = base + w1p_sz + w1s_sz + w2p_sz;
    };

    const int T_PREFILL = 5;
    std::mt19937 rng(2026);
    std::normal_distribution<float> nd(0.0f, 0.35f);
    std::vector<float> lat(static_cast<size_t>(T_PREFILL) * H);
    for (float& v : lat) v = nd(rng);
    std::vector<float> out(static_cast<size_t>(T_PREFILL) * H, 0.0f);

    // Prebuild decode layers (16 layers x 4 experts = 64 cold experts) and prefill layers (8 layers x 8 experts = 64 cold experts)
    std::vector<CpuExpertGroup> dec_grps(N_EXPERTS);
    for (int i = 0; i < N_EXPERTS; ++i) {
        get_exp(i, dec_grps[i]);
        dec_grps[i].count = 1;
        dec_grps[i].token_idx[0] = 0;
        dec_grps[i].weight[0] = 0.25f;
    }
    std::vector<CpuExpertGroup> pre_grps(N_EXPERTS);
    for (int i = 0; i < N_EXPERTS; ++i) {
        get_exp(i, pre_grps[i]);
        pre_grps[i].count = 4;  // typical 4 tokens hitting each active expert in a T=5..8 microbatch
        for (int m = 0; m < 4; ++m) {
            pre_grps[i].token_idx[m] = (i + m) % T_PREFILL;
            pre_grps[i].weight[m] = 0.2f;
        }
    }

    struct Cfg {
        const char* label;
        const char* isa_env;
        int threads;
        const char* pin;
        const char* one_l3;
    };
    const Cfg cfgs[] = {
        {"avx2       22t unpin", "0", 22, "0", "0"},
        {"avx2       12t unpin", "0", 12, "0", "0"},
        {"avx2       12t pin  ", "0", 12, "1", "0"},
        {"avx2       11t pin  ", "0", 11, "1", "0"},
        {"avx512-f32 22t unpin", "1", 22, "0", "0"},
        {"avx512-f32 12t unpin", "1", 12, "0", "0"},
        {"avx512-f32 12t pin  ", "1", 12, "1", "0"},
        {"avx512-f32 11t pin  ", "1", 11, "1", "0"},
        {"avx512-f32  6t 1-CCD", "1",  6, "1", "1"},
        {"avx512-vni 22t unpin", "2", 22, "0", "0"},
        {"avx512-vni 12t unpin", "2", 12, "0", "0"},
        {"avx512-vni 12t pin  ", "2", 12, "1", "0"},
        {"avx512-vni 11t pin  ", "2", 11, "1", "0"},
        {"avx512-vni 16t pin  ", "2", 16, "1", "0"},
        {"avx512-vni  6t 1-CCD", "2",  6, "1", "1"},
        {"avx512-hyb 22t unpin", "3", 22, "0", "0"},
        {"avx512-hyb 12t unpin", "3", 12, "0", "0"},
        {"avx512-hyb 11t pin  ", "3", 11, "1", "0"},
        {"avx512-hyb 12t pin  ", "3", 12, "1", "0"},
    };

    std::printf("%-22s | %-11s | T=1 4exp ms/L | 40L ms | Eff GB/s | T=5 8exp(x4) ms/L | Eff GB/s\n",
                "Config", "Active ISA");
    std::printf("-----------------------+-------------+---------------+--------+----------+-------------------+---------\n");

    const int REPS = 4;
    for (const auto& c : cfgs) {
        set_env_local("STRATA_NC_AVX512", c.isa_env);
        set_env_local("STRATA_NC_CPU_PIN", c.pin);
        set_env_local("STRATA_NC_CPU_ONE_L3", c.one_l3);
        CpuMxfp4Pool pool(c.threads);

        // Warmup 1 full cold sweep (async path = real engine GPU/CPU overlap dispatch!)
        for (int l = 0; l < 16; ++l) {
            std::fill(out.begin(), out.begin() + H, 0.0f);
            pool.start_groups_async(dec_grps.data() + l * 4, 4, lat.data(), out.data(), 1, H, I, 16.0f);
            pool.wait_groups_async();
        }

        // Timed T=1 decode: 4 cold experts/layer x 16 layers x REPS
        auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < REPS; ++r) {
            for (int l = 0; l < 16; ++l) {
                std::fill(out.begin(), out.begin() + H, 0.0f);
                pool.start_groups_async(dec_grps.data() + l * 4, 4, lat.data(), out.data(), 1, H, I, 16.0f);
                pool.wait_groups_async();
            }
        }
        auto t1 = std::chrono::steady_clock::now();
        double dec_ms_layer = std::chrono::duration<double, std::milli>(t1 - t0).count() / (16.0 * REPS);
        double dec_gbps = (4.0 * static_cast<double>(exp_bytes) / 1e9) / (dec_ms_layer / 1e3);

        // Timed grouped prefill: 8 cold experts/layer x 4 tok/exp x 8 layers x REPS
        auto t2 = std::chrono::steady_clock::now();
        for (int r = 0; r < REPS; ++r) {
            for (int l = 0; l < 8; ++l) {
                std::fill(out.begin(), out.end(), 0.0f);
                pool.start_groups_async(pre_grps.data() + l * 8, 8, lat.data(), out.data(), T_PREFILL, H, I, 16.0f);
                pool.wait_groups_async();
            }
        }
        auto t3 = std::chrono::steady_clock::now();
        double pre_ms_layer = std::chrono::duration<double, std::milli>(t3 - t2).count() / (8.0 * REPS);
        double pre_gbps = (8.0 * static_cast<double>(exp_bytes) / 1e9) / (pre_ms_layer / 1e3);

        std::printf("%-22s | %-11s | %10.3f ms | %6.1f | %8.2f | %14.3f ms | %8.2f\n",
                    c.label, active_mxfp4_cpu_isa(), dec_ms_layer, dec_ms_layer * 40.0, dec_gbps, pre_ms_layer, pre_gbps);
    }
    set_env_local("STRATA_NC_AVX512", nullptr);
    set_env_local("STRATA_NC_CPU_PIN", nullptr);
    set_env_local("STRATA_NC_CPU_ONE_L3", nullptr);
}

static void bench_gpu_mxfp4_cold_vram() {
    // Real NemoChonk Nano-95B cold-VRAM GPU MoE layer benchmark: 188 distinct experts = 600 MiB (> 6x 96 MB Infinity Cache!)
    const int L = 768, I = 4096, N_EXP = 188;
    const size_t w1p_sz = (size_t)I * (L / 2), w1s_sz = (size_t)I * (L / 32);
    const size_t w2p_sz = (size_t)L * (I / 2), w2s_sz = (size_t)L * (I / 32);
    const size_t exp_sz = w1p_sz + w1s_sz + w2p_sz + w2s_sz;
    const double bank_mib = (double)N_EXP * exp_sz / (1024.0 * 1024.0);
    std::printf("\n=== Cold-VRAM GPU MXFP4 Grouped A/B (L=%d I=%d, %d distinct experts = %.1f MiB) ===\n",
                L, I, N_EXP, bank_mib);

    uint8_t* d_bank = nullptr;
    cudaMalloc(&d_bank, (size_t)N_EXP * exp_sz);
    cudaMemset(d_bank, 0x7A, (size_t)N_EXP * exp_sz);

    const int MAX_T = 1024;
    const int MAX_TASKS = N_EXP * 64;
    __nv_bfloat16 *d_lat = nullptr, *d_inter = nullptr;
    float *d_accum = nullptr, *d_wts = nullptr;
    int32_t *d_toks = nullptr;
    GpuExpertGroup *d_grps_tc = nullptr, *d_grps_u4 = nullptr;
    cudaMalloc(&d_lat, (size_t)MAX_T * L * 2);
    cudaMalloc(&d_inter, (size_t)MAX_TASKS * I * 2);
    cudaMalloc(&d_accum, (size_t)MAX_T * L * 4);
    cudaMalloc(&d_wts, (size_t)MAX_TASKS * 4);
    cudaMalloc(&d_toks, (size_t)MAX_TASKS * 4);
    cudaMalloc(&d_grps_tc, (size_t)N_EXP * sizeof(GpuExpertGroup));
    cudaMalloc(&d_grps_u4, (size_t)N_EXP * 8 * sizeof(GpuExpertGroup));
    cudaMemset(d_lat, 0x3C, (size_t)MAX_T * L * 2);

    cudaEvent_t e0, e1, e2;
    cudaEventCreate(&e0); cudaEventCreate(&e1); cudaEventCreate(&e2);
    std::printf("cnt/exp | uint4 0B-smem ms | RDNA3 WMMA BK128 ms | Speedup | WMMA Eff GB/s\n");
    std::printf("--------+------------------+---------------------+---------+--------------\n");
    const int cnts[] = {8, 12, 16, 20, 32, 48, 64};
    for (int cnt : cnts) {
        std::vector<GpuExpertGroup> h_tc, h_u4;
        std::vector<int32_t> h_toks((size_t)N_EXP * cnt);
        std::vector<float> h_wts((size_t)N_EXP * cnt, 0.25f);
        int off = 0;
        for (int e = 0; e < N_EXP; ++e) {
            const uint8_t* b = d_bank + (size_t)e * exp_sz;
            const uint8_t* w1p = b;
            const uint8_t* w1s = b + w1p_sz;
            const uint8_t* w2p = w1s + w1s_sz;
            const uint8_t* w2s = w2p + w2p_sz;
            h_tc.push_back({w1p, w1s, w2p, w2s, off, cnt});
            for (int i = 0; i < cnt; i += 8) {
                h_u4.push_back({w1p, w1s, w2p, w2s, off + i, std::min(8, cnt - i)});
            }
            for (int j = 0; j < cnt; ++j) h_toks[(size_t)off + j] = (e * 7 + j) % MAX_T;
            off += cnt;
        }
        cudaMemcpy(d_toks, h_toks.data(), h_toks.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_wts, h_wts.data(), h_wts.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_grps_tc, h_tc.data(), h_tc.size() * sizeof(GpuExpertGroup), cudaMemcpyHostToDevice);
        cudaMemcpy(d_grps_u4, h_u4.data(), h_u4.size() * sizeof(GpuExpertGroup), cudaMemcpyHostToDevice);

        // Warmup both
        nc_mxfp4_experts_gpu_grouped(d_lat, d_grps_u4, (int)h_u4.size(), d_toks, d_wts, d_inter, d_accum, L, I, 16.0f, 0, false);
        nc_mxfp4_experts_gpu_grouped(d_lat, d_grps_tc, (int)h_tc.size(), d_toks, d_wts, d_inter, d_accum, L, I, 16.0f, 0, true);
        cudaDeviceSynchronize();

        const int IT = 10;
        cudaEventRecord(e0);
        for (int it = 0; it < IT; ++it) {
            nc_mxfp4_experts_gpu_grouped(d_lat, d_grps_u4, (int)h_u4.size(), d_toks, d_wts, d_inter, d_accum, L, I, 16.0f, 0, false);
        }
        cudaEventRecord(e1);
        for (int it = 0; it < IT; ++it) {
            nc_mxfp4_experts_gpu_grouped(d_lat, d_grps_tc, (int)h_tc.size(), d_toks, d_wts, d_inter, d_accum, L, I, 16.0f, 0, true);
        }
        cudaEventRecord(e2);
        cudaEventSynchronize(e2);
        float ms_u4 = 0, ms_tc = 0;
        cudaEventElapsedTime(&ms_u4, e0, e1);
        cudaEventElapsedTime(&ms_tc, e1, e2);
        ms_u4 /= IT; ms_tc /= IT;
        double gbps = ((double)N_EXP * exp_sz / 1e9) / (ms_tc / 1e3);
        std::printf("%7d | %13.3f ms | %16.3f ms | %6.2fx | %10.1f GB/s\n",
                    cnt, ms_u4, ms_tc, ms_u4 / (ms_tc + 1e-6f), gbps);
    }
    cudaEventDestroy(e0); cudaEventDestroy(e1); cudaEventDestroy(e2);
    cudaFree(d_bank); cudaFree(d_lat); cudaFree(d_inter); cudaFree(d_accum);
    cudaFree(d_wts); cudaFree(d_toks); cudaFree(d_grps_tc); cudaFree(d_grps_u4);
}

__global__ void k_wddm_noop() {}

__global__ void k_wddm_write_3200b(uint32_t* dst, uint32_t val) {
    int i = threadIdx.x;
    for (; i < 800; i += blockDim.x) dst[i] = val + (uint32_t)i;
}

__global__ void k_wddm_write_flag(uint32_t* d_flag, uint32_t seq) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        __threadfence_system();
        atomicExch(d_flag, seq);
        __threadfence_system();
    }
}

__global__ void k_graph_probe_add1(int32_t* p) {
    if (threadIdx.x == 0 && blockIdx.x == 0) p[0] += 1;
}

static void bench_wddm_and_dense_q8() {
    cudaSetDevice(0);
    cudaStream_t stream = nullptr;
    cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
    cudaEvent_t ev = nullptr;
    cudaEventCreateWithFlags(&ev, cudaEventDisableTiming);

    const int N_LAUNCH = 900;
    const int N_SYNC   = 28;
    const int PER_SYNC = N_LAUNCH / N_SYNC;
    const int IT       = 20;

    uint8_t* d_d2h = nullptr;
    uint8_t* h_d2h = nullptr;
    cudaMalloc(&d_d2h, 4096);
    cudaHostAlloc(&h_d2h, 4096, cudaHostAllocDefault);

    volatile uint32_t* h_flag = nullptr;
    uint32_t* d_flag = nullptr;
    cudaHostAlloc((void**)&h_flag, sizeof(uint32_t), cudaHostAllocPortable | cudaHostAllocMapped);
    cudaHostGetDevicePointer(&d_flag, (void*)h_flag, 0);
    *h_flag = 0;

    // Warmup
    for (int i = 0; i < 64; ++i) k_wddm_noop<<<1, 32, 0, stream>>>();
    cudaStreamSynchronize(stream);

    std::printf("\n=== WDDM Launch / Sync / Flush / Doorbell Probe (900 launches, 28 router syncs) ===\n");
    {
        auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < IT; ++it) {
            for (int i = 0; i < N_LAUNCH; ++i) k_wddm_noop<<<1, 32, 0, stream>>>();
            cudaStreamSynchronize(stream);
        }
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / IT;
        std::printf("1) 900 empty launches + 1 final sync:              %7.3f ms (%.2f us/launch)\n", ms, ms * 1000.0 / N_LAUNCH);
    }
    {
        auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < IT; ++it) {
            for (int s = 0; s < N_SYNC; ++s) {
                for (int i = 0; i < PER_SYNC; ++i) k_wddm_noop<<<1, 32, 0, stream>>>();
                cudaEventRecord(ev, stream);
                cudaEventSynchronize(ev);
            }
            cudaStreamSynchronize(stream);
        }
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / IT;
        std::printf("2) 900 launches + 28x evRecord+evSync:             %7.3f ms\n", ms);
    }
    {
        auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < IT; ++it) {
            for (int s = 0; s < N_SYNC; ++s) {
                for (int i = 0; i < PER_SYNC / 2; ++i) k_wddm_noop<<<1, 32, 0, stream>>>();
                cudaEventRecord(ev, stream);
                (void)cudaStreamQuery(stream); // WDDM kick
                for (int i = 0; i < PER_SYNC / 2; ++i) k_wddm_noop<<<1, 32, 0, stream>>>();
                cudaEventSynchronize(ev);
            }
            cudaStreamSynchronize(stream);
        }
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / IT;
        std::printf("3) 900 launches + 28x evRec+QueryKick+mix+evSync:  %7.3f ms\n", ms);
    }
    {
        auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < IT; ++it) {
            for (int s = 0; s < N_SYNC; ++s) {
                for (int i = 0; i < PER_SYNC / 2; ++i) k_wddm_noop<<<1, 32, 0, stream>>>();
                cudaMemcpyAsync(h_d2h, d_d2h, 3200, cudaMemcpyDeviceToHost, stream);
                cudaEventRecord(ev, stream);
                for (int i = 0; i < PER_SYNC / 2; ++i) k_wddm_noop<<<1, 32, 0, stream>>>();
                cudaEventSynchronize(ev);
            }
            cudaStreamSynchronize(stream);
        }
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / IT;
        std::printf("4) 900 launches + 28x 3.2KB D2H + mix + evSync:    %7.3f ms\n", ms);
    }
    {
        uint32_t seq = 0;
        int timeouts = 0;
        auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < IT; ++it) {
            for (int s = 0; s < N_SYNC; ++s) {
                for (int i = 0; i < PER_SYNC / 2; ++i) k_wddm_noop<<<1, 32, 0, stream>>>();
                cudaMemcpyAsync(h_d2h, d_d2h, 3200, cudaMemcpyDeviceToHost, stream);
                ++seq;
                k_wddm_write_flag<<<1, 32, 0, stream>>>(d_flag, seq);
                (void)cudaStreamQuery(stream); // WDDM kick
                for (int i = 0; i < PER_SYNC / 2; ++i) k_wddm_noop<<<1, 32, 0, stream>>>();
                auto w0 = std::chrono::steady_clock::now();
                while (*h_flag < seq) {
                    if (std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - w0).count() > 25.0) {
                        timeouts++;
                        cudaStreamSynchronize(stream);
                        break;
                    }
                }
            }
            cudaStreamSynchronize(stream);
        }
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / IT;
        std::printf("5) 900 launches + 28x D2H + doorbell+QueryKick:    %7.3f ms (timeouts=%d)\n", ms, timeouts);
    }
    {
        uint32_t* h_zc = nullptr;
        uint32_t* d_zc = nullptr;
        cudaHostAlloc((void**)&h_zc, 4096, cudaHostAllocPortable | cudaHostAllocMapped);
        cudaHostGetDevicePointer(&d_zc, h_zc, 0);
        int bad_zc = 0;
        auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < IT; ++it) {
            for (int s = 0; s < N_SYNC; ++s) {
                for (int i = 0; i < PER_SYNC / 2; ++i) k_wddm_noop<<<1, 32, 0, stream>>>();
                uint32_t tag = (uint32_t)(it * 64 + s + 1);
                k_wddm_write_3200b<<<1, 256, 0, stream>>>(d_zc, tag);
                cudaEventRecord(ev, stream);
                (void)cudaStreamQuery(stream);
                for (int i = 0; i < PER_SYNC / 2; ++i) k_wddm_noop<<<1, 32, 0, stream>>>();
                cudaEventSynchronize(ev);
                if (h_zc[0] != tag || h_zc[799] != tag + 799u) bad_zc++;
            }
            cudaStreamSynchronize(stream);
        }
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / IT;
        std::printf("5b) 900 launches + 28x ZC-mapped 3.2KB + evSync:   %7.3f ms (bad=%d)\n", ms, bad_zc);
        cudaFreeHost(h_zc);
    }
    {
        // Cold-VRAM T=1 batched MXFP4 decode probe (224 distinct experts = 748 MiB, 8 experts x 28 layers)
        const int L = 768, I = 4096, LAYERS = 28, EXP_L = 8, TOTAL_E = LAYERS * EXP_L;
        const size_t w1p_sz = (size_t)I * (L / 2), w1s_sz = (size_t)I * (L / 32);
        const size_t w2p_sz = (size_t)L * (I / 2), w2s_sz = (size_t)L * (I / 32);
        const size_t exp_sz = w1p_sz + w1s_sz + w2p_sz + w2s_sz;
        uint8_t* d_bank = nullptr;
        if (cudaMalloc(&d_bank, exp_sz * TOTAL_E) == cudaSuccess) {
            cudaMemset(d_bank, 0x35, exp_sz * TOTAL_E);
            __nv_bfloat16 *d_lat = nullptr, *d_inter = nullptr;
            float* d_accum = nullptr;
            struct alignas(16) TestTaskPkt {
                const uint8_t* w1_ptrs[16]; const uint8_t* s1_ptrs[16];
                const uint8_t* w2_ptrs[16]; const uint8_t* s2_ptrs[16];
                int32_t tok_idx[16]; float weights[16];
            };
            TestTaskPkt *h_pkts = nullptr, *d_pkts_m = nullptr;
            cudaMalloc(&d_lat, L * 2);
            cudaMalloc(&d_inter, (size_t)EXP_L * I * 2);
            cudaMalloc(&d_accum, L * 4);
            cudaHostAlloc((void**)&h_pkts, (size_t)LAYERS * sizeof(TestTaskPkt), cudaHostAllocPortable | cudaHostAllocMapped);
            cudaHostGetDevicePointer(&d_pkts_m, h_pkts, 0);
            cudaMemset(d_lat, 0x3C, L * 2);
            for (int l = 0; l < LAYERS; ++l) {
                for (int k = 0; k < EXP_L; ++k) {
                    const uint8_t* b = d_bank + (size_t)(l * EXP_L + k) * exp_sz;
                    h_pkts[l].w1_ptrs[k] = b;
                    h_pkts[l].s1_ptrs[k] = b + w1p_sz;
                    h_pkts[l].w2_ptrs[k] = b + w1p_sz + w1s_sz;
                    h_pkts[l].s2_ptrs[k] = b + w1p_sz + w1s_sz + w2p_sz;
                    h_pkts[l].tok_idx[k] = 0;
                    h_pkts[l].weights[k] = 0.25f;
                }
            }
            for (int l = 0; l < LAYERS; ++l) {
                nc_mxfp4_experts_gpu_batched(d_lat, d_pkts_m[l].w1_ptrs, d_pkts_m[l].s1_ptrs,
                    d_pkts_m[l].w2_ptrs, d_pkts_m[l].s2_ptrs, d_pkts_m[l].tok_idx, d_pkts_m[l].weights,
                    d_inter, d_accum, EXP_L, L, I, 16.0f, stream);
            }
            cudaStreamSynchronize(stream);
            cudaEvent_t ea = nullptr, eb = nullptr;
            cudaEventCreate(&ea); cudaEventCreate(&eb);
            const int B_IT = 5;
            cudaEventRecord(ea, stream);
            for (int it = 0; it < B_IT; ++it) {
                for (int l = 0; l < LAYERS; ++l) {
                    nc_mxfp4_experts_gpu_batched(d_lat, d_pkts_m[l].w1_ptrs, d_pkts_m[l].s1_ptrs,
                        d_pkts_m[l].w2_ptrs, d_pkts_m[l].s2_ptrs, d_pkts_m[l].tok_idx, d_pkts_m[l].weights,
                        d_inter, d_accum, EXP_L, L, I, 16.0f, stream);
                }
            }
            cudaEventRecord(eb, stream);
            cudaEventSynchronize(eb);
            float ms_b = 0.0f;
            cudaEventElapsedTime(&ms_b, ea, eb);
            ms_b /= (float)B_IT;
            double gbps = ((double)TOTAL_E * exp_sz / 1e9) / (ms_b / 1e3);
            std::printf("5c) Cold-VRAM T=1 Batched MXFP4 (mapped pkt):      %7.3f ms (%.1f GB/s)\n", ms_b, gbps);

            TestTaskPkt* d_pkts_vram = nullptr;
            cudaMalloc(&d_pkts_vram, (size_t)LAYERS * sizeof(TestTaskPkt));
            cudaMemcpy(d_pkts_vram, h_pkts, (size_t)LAYERS * sizeof(TestTaskPkt), cudaMemcpyHostToDevice);
            cudaEventRecord(ea, stream);
            for (int it = 0; it < B_IT; ++it) {
                for (int l = 0; l < LAYERS; ++l) {
                    nc_mxfp4_experts_gpu_batched(d_lat, d_pkts_vram[l].w1_ptrs, d_pkts_vram[l].s1_ptrs,
                        d_pkts_vram[l].w2_ptrs, d_pkts_vram[l].s2_ptrs, d_pkts_vram[l].tok_idx, d_pkts_vram[l].weights,
                        d_inter, d_accum, EXP_L, L, I, 16.0f, stream);
                }
            }
            cudaEventRecord(eb, stream);
            cudaEventSynchronize(eb);
            float ms_v = 0.0f;
            cudaEventElapsedTime(&ms_v, ea, eb);
            ms_v /= (float)B_IT;
            double gbps_v = ((double)TOTAL_E * exp_sz / 1e9) / (ms_v / 1e3);
            std::printf("5d) Cold-VRAM T=1 Batched MXFP4 (VRAM pkt):        %7.3f ms (%.1f GB/s)\n", ms_v, gbps_v);

            std::vector<NcMxfp4BatchedArgs> val_args(LAYERS);
            for (int l = 0; l < LAYERS; ++l) {
                for (int k = 0; k < EXP_L; ++k) {
                    val_args[l].w1_ptrs[k] = h_pkts[l].w1_ptrs[k];
                    val_args[l].s1_ptrs[k] = h_pkts[l].s1_ptrs[k];
                    val_args[l].w2_ptrs[k] = h_pkts[l].w2_ptrs[k];
                    val_args[l].s2_ptrs[k] = h_pkts[l].s2_ptrs[k];
                    val_args[l].tok_idx[k] = h_pkts[l].tok_idx[k];
                    val_args[l].weights[k] = h_pkts[l].weights[k];
                }
            }
            cudaEventRecord(ea, stream);
            for (int it = 0; it < B_IT; ++it) {
                for (int l = 0; l < LAYERS; ++l) {
                    nc_mxfp4_experts_gpu_batched_val(d_lat, val_args[l], d_inter, d_accum, EXP_L, L, I, 16.0f, stream);
                }
            }
            cudaEventRecord(eb, stream);
            cudaEventSynchronize(eb);
            float ms_val = 0.0f;
            cudaEventElapsedTime(&ms_val, ea, eb);
            ms_val /= (float)B_IT;
            double gbps_val = ((double)TOTAL_E * exp_sz / 1e9) / (ms_val / 1e3);
            std::printf("5e) Cold-VRAM T=1 Batched MXFP4 (by-val kernarg):  %7.3f ms (%.1f GB/s)\n", ms_val, gbps_val);

            cudaFree(d_pkts_vram);
            cudaEventDestroy(ea); cudaEventDestroy(eb);
            cudaFreeHost(h_pkts); cudaFree(d_lat); cudaFree(d_inter); cudaFree(d_accum); cudaFree(d_bank);
        }
    }

    // 6) Windows HIP / CUDA Graph Capture Probe
    {
        int32_t* d_val = nullptr;
        cudaMalloc(&d_val, sizeof(int32_t));
        cudaMemset(d_val, 0, sizeof(int32_t));
#if defined(STRATA_USE_HIP)
        hipGraph_t graph = nullptr;
        hipGraphExec_t exec = nullptr;
        hipError_t e1 = hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal);
        if (e1 == hipSuccess) {
            for (int i = 0; i < 8; ++i) k_graph_probe_add1<<<1, 32, 0, stream>>>(d_val);
            hipError_t e2 = hipStreamEndCapture(stream, &graph);
            if (e2 == hipSuccess && graph != nullptr) {
                hipError_t e3 = hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
                if (e3 == hipSuccess && exec != nullptr) {
                    hipError_t e4 = hipGraphLaunch(exec, stream);
                    hipStreamSynchronize(stream);
                    int32_t hv = -1;
                    hipMemcpy(&hv, d_val, sizeof(int32_t), hipMemcpyDeviceToHost);
                    std::printf("6) HIP Graph Capture Probe:                        %s (val=%d, expect=8, launch=%s)\n",
                                (e4 == hipSuccess && hv == 8) ? "SUPPORTED+VERIFIED" : "LAUNCH_FAIL",
                                hv, hipGetErrorString(e4));
                    hipGraphExecDestroy(exec);
                } else {
                    std::printf("6) HIP Graph Capture Probe:                        INSTANTIATE_FAIL (%s)\n", hipGetErrorString(e3));
                }
                hipGraphDestroy(graph);
            } else {
                std::printf("6) HIP Graph Capture Probe:                        END_CAPTURE_FAIL (%s)\n", hipGetErrorString(e2));
            }
        } else {
            std::printf("6) HIP Graph Capture Probe:                        BEGIN_CAPTURE_UNSUPPORTED (%s)\n", hipGetErrorString(e1));
        }
#else
        std::printf("6) CUDA Graph Capture Probe:                       skipped (non-HIP)\n");
#endif
        cudaFree(d_val);
    }

    // 7) Cold-VRAM Q8_0 Dense GEMV (M=1, M=4) + Prefill (T=1024) Microbench at real NemoChonk shapes
    {
        std::printf("\n=== Cold-VRAM Q8_0 Dense Microbench (NemoChonk shapes, ~280 MiB pool) ===\n");
        cublasHandle_t cublas = nullptr;
        cublasCreate(&cublas);
        struct Shape { const char* name; int N; int K; int reps; };
        // Use multiple independent weight copies so working set > 256 MiB (>2.6x 96 MiB Infinity Cache)
        const Shape shapes[] = {
            {"GDP_fused6 [18528x3072]", 18528, 3072, 5},
            {"Shared_W1  [ 4096x3072]",  4096, 3072, 20},
            {"Shared_W2  [ 3072x4096]",  3072, 4096, 20},
            {"LM_Head   [262144x3072]",262144, 3072, 1},
        };
        const int max_M = 1024;
        __nv_bfloat16* d_A = nullptr;
        __nv_bfloat16* d_C = nullptr;
        float* d_Cf32 = nullptr;
        __nv_bfloat16* d_deq = nullptr;
        uint8_t* d_act = nullptr;
        cudaMalloc(&d_A, (size_t)max_M * 4096 * 2);
        cudaMalloc(&d_C, (size_t)max_M * 18528 * 2);
        cudaMalloc(&d_Cf32, (size_t)6 * 262144 * 4);
        cudaMalloc(&d_deq, (size_t)18528 * 3072 * 2);
        cudaMalloc(&d_act, (size_t)6 * nc_act_img_col_bytes(4096));
        cudaMemset(d_A, 0x3C, (size_t)max_M * 4096 * 2);

        cudaEvent_t ea = nullptr, eb = nullptr;
        cudaEventCreate(&ea); cudaEventCreate(&eb);

        for (const auto& sh : shapes) {
            const size_t row_b = (size_t)(sh.K / 32) * 34u;
            const size_t mat_b = (size_t)sh.N * row_b;
            uint8_t* d_pool = nullptr;
            if (cudaMalloc(&d_pool, mat_b * (size_t)sh.reps) != cudaSuccess) {
                std::printf("  %-26s SKIP (alloc %.1f MiB failed)\n", sh.name, (double)(mat_b * sh.reps) / (1024.0 * 1024.0));
                continue;
            }
            cudaMemset(d_pool, 0x11, mat_b * (size_t)sh.reps);
            std::vector<NcLinearWeight> ws((size_t)sh.reps);
            for (int r = 0; r < sh.reps; ++r) {
                ws[(size_t)r].qtype = NcQuantType::Q8_0;
                ws[(size_t)r].N = sh.N;
                ws[(size_t)r].K = sh.K;
                ws[(size_t)r].raw = d_pool + (size_t)r * mat_b;
            }
            const bool f32_out = (sh.N > 65536);

            for (int planar = 0; planar < 2; ++planar) {
            for (int r = 0; r < sh.reps; ++r) {
                ws[(size_t)r].planar_q8 = (planar == 1);
            }
            // M=1 decode
            nc_quant_bf16_to_act_img(d_A, d_act, 1, sh.K, stream);
            for (int r = 0; r < sh.reps; ++r) {
                if (f32_out) nc_linear_f32(cublas, d_A, ws[(size_t)r], d_Cf32, 1, d_deq, stream, d_act, d_act, (size_t)18528 * 3072);
                else nc_linear(cublas, d_A, ws[(size_t)r], d_C, 1, d_deq, stream, d_act, d_act, (size_t)18528 * 3072);
            }
            cudaStreamSynchronize(stream);
            const int it1 = f32_out ? 6 : 4;
            cudaEventRecord(ea, stream);
            for (int it = 0; it < it1; ++it) {
                for (int r = 0; r < sh.reps; ++r) {
                    if (f32_out) nc_linear_f32(cublas, d_A, ws[(size_t)r], d_Cf32, 1, d_deq, stream, d_act, d_act, (size_t)18528 * 3072);
                    else nc_linear(cublas, d_A, ws[(size_t)r], d_C, 1, d_deq, stream, d_act, d_act, (size_t)18528 * 3072);
                }
            }
            cudaEventRecord(eb, stream);
            cudaEventSynchronize(eb);
            float ms_m1 = 0.0f;
            cudaEventElapsedTime(&ms_m1, ea, eb);
            ms_m1 /= (float)(it1 * sh.reps);
            double bw_m1 = ((double)mat_b / 1e9) / (ms_m1 / 1e3);

            // M=4 MTP verify
            nc_quant_bf16_to_act_img(d_A, d_act, 4, sh.K, stream);
            cudaEventRecord(ea, stream);
            for (int it = 0; it < it1; ++it) {
                for (int r = 0; r < sh.reps; ++r) {
                    if (f32_out) nc_linear_f32(cublas, d_A, ws[(size_t)r], d_Cf32, 4, d_deq, stream, d_act, d_act, (size_t)18528 * 3072);
                    else nc_linear(cublas, d_A, ws[(size_t)r], d_C, 4, d_deq, stream, d_act, d_act, (size_t)18528 * 3072);
                }
            }
            cudaEventRecord(eb, stream);
            cudaEventSynchronize(eb);
            float ms_m4 = 0.0f;
            cudaEventElapsedTime(&ms_m4, ea, eb);
            ms_m4 /= (float)(it1 * sh.reps);
            double bw_m4 = ((double)mat_b / 1e9) / (ms_m4 / 1e3);

            const char* tag = planar ? "[PL]" : "[ST]";
            // T=1024 prefill (dequant + cublasGemmEx), skip lm_head
            if (!f32_out) {
                nc_linear(cublas, d_A, ws[0], d_C, 1024, d_deq, stream, nullptr, d_act, (size_t)18528 * 3072);
                cudaStreamSynchronize(stream);
                cudaEventRecord(ea, stream);
                for (int r = 0; r < sh.reps; ++r) {
                    nc_linear(cublas, d_A, ws[(size_t)r], d_C, 1024, d_deq, stream, nullptr, d_act, (size_t)18528 * 3072);
                }
                cudaEventRecord(eb, stream);
                cudaEventSynchronize(eb);
                float ms_pf = 0.0f;
                cudaEventElapsedTime(&ms_pf, ea, eb);
                ms_pf /= (float)sh.reps;
                double tflops = (2.0 * 1024.0 * (double)sh.N * (double)sh.K / 1e12) / (ms_pf / 1e3);
                std::printf("  %s %-21s | M=1: %6.3f ms (%5.1f GB/s) | M=4: %6.3f ms (%5.1f GB/s) | T=1024: %6.3f ms (%5.1f TFLOPS)\n",
                            tag, sh.name, ms_m1, bw_m1, ms_m4, bw_m4, ms_pf, tflops);
            } else {
                std::printf("  %s %-21s | M=1: %6.3f ms (%5.1f GB/s) | M=4: %6.3f ms (%5.1f GB/s)\n",
                            tag, sh.name, ms_m1, bw_m1, ms_m4, bw_m4);
            }
            }
            cudaFree(d_pool);
        }
        cudaEventDestroy(ea); cudaEventDestroy(eb);
        cudaFree(d_A); cudaFree(d_C); cudaFree(d_Cf32); cudaFree(d_deq); cudaFree(d_act);
        cublasDestroy(cublas);
    }

    cudaFreeHost((void*)h_flag);
    cudaFreeHost(h_d2h);
    cudaFree(d_d2h);
    cudaEventDestroy(ev);
    cudaStreamDestroy(stream);
}

static bool test_phase4b4_kernels() {
#define CUDA_OK(call) do { cudaError_t _e = (call); if (_e != cudaSuccess) { std::printf("[FAIL] phase4b4 CUDA err=%d\n", (int)_e); return false; } } while (0)
    cudaStream_t stream = nullptr;
    CUDA_OK(cudaStreamCreate(&stream));

    // 1. Test nc_split_3_bf16 (e.g. DSA KV-only split: k=256, v=256, idx_k=128)
    {
        const int T = 7, d0 = 256, d1 = 256, d2 = 128, tot = d0 + d1 + d2;
        std::vector<uint16_t> h_in((size_t)T * tot);
        for (size_t i = 0; i < h_in.size(); ++i) h_in[i] = (uint16_t)((i * 37u + 13u) & 0xFFFFu);
        __nv_bfloat16 *d_in = nullptr, *d_o0 = nullptr, *d_o1 = nullptr, *d_o2 = nullptr;
        CUDA_OK(cudaMalloc(&d_in, h_in.size() * 2));
        CUDA_OK(cudaMalloc(&d_o0, (size_t)T * d0 * 2));
        CUDA_OK(cudaMalloc(&d_o1, (size_t)T * d1 * 2));
        CUDA_OK(cudaMalloc(&d_o2, (size_t)T * d2 * 2));
        CUDA_OK(cudaMemcpy(d_in, h_in.data(), h_in.size() * 2, cudaMemcpyHostToDevice));
        nc_split_3_bf16(d_in, d_o0, d0, d_o1, d1, d_o2, d2, T, stream);
        CUDA_OK(cudaStreamSynchronize(stream));
        std::vector<uint16_t> h0((size_t)T * d0), h1((size_t)T * d1), h2((size_t)T * d2);
        CUDA_OK(cudaMemcpy(h0.data(), d_o0, h0.size() * 2, cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemcpy(h1.data(), d_o1, h1.size() * 2, cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemcpy(h2.data(), d_o2, h2.size() * 2, cudaMemcpyDeviceToHost));
        int bad = 0;
        for (int t = 0; t < T; ++t) {
            const uint16_t* row = h_in.data() + (size_t)t * tot;
            for (int i = 0; i < d0; ++i) if (h0[(size_t)t * d0 + i] != row[i]) ++bad;
            for (int i = 0; i < d1; ++i) if (h1[(size_t)t * d1 + i] != row[d0 + i]) ++bad;
            for (int i = 0; i < d2; ++i) if (h2[(size_t)t * d2 + i] != row[d0 + d1 + i]) ++bad;
        }
        cudaFree(d_in); cudaFree(d_o0); cudaFree(d_o1); cudaFree(d_o2);
        if (bad != 0) {
            std::printf("[FAIL] nc_split_3_bf16: bad=%d\n", bad);
            cudaStreamDestroy(stream);
            return false;
        }
    }

    // 2. Test nc_gdp_rollback_batched across 4 layers and accepted in {0, 1, 2}
    {
        const int n_layers = 4;
        const int n_slots = 4;
        const size_t q_el = 3 * 256, k_el = 3 * 256, v_el = 3 * 512, ssm_el = 4 * 16 * 16;
        std::vector<GdpRollbackEntry> h_ent(n_layers);
        std::vector<std::vector<uint16_t>> h_qh(n_layers), h_kh(n_layers), h_vh(n_layers);
        std::vector<std::vector<float>> h_sh(n_layers);
        for (int l = 0; l < n_layers; ++l) {
            h_qh[l].resize(n_slots * q_el);
            h_kh[l].resize(n_slots * k_el);
            h_vh[l].resize(n_slots * v_el);
            h_sh[l].resize(n_slots * ssm_el);
            for (size_t i = 0; i < h_qh[l].size(); ++i) h_qh[l][i] = (uint16_t)(0x3C00u ^ ((l + 1) * 131u + i));
            for (size_t i = 0; i < h_kh[l].size(); ++i) h_kh[l][i] = (uint16_t)(0x4000u ^ ((l + 2) * 197u + i));
            for (size_t i = 0; i < h_vh[l].size(); ++i) h_vh[l][i] = (uint16_t)(0x4200u ^ ((l + 3) * 251u + i));
            for (size_t i = 0; i < h_sh[l].size(); ++i) h_sh[l][i] = (float)(l * 10000 + (int)i) * 0.0125f - 1.5f;
            __nv_bfloat16 *dq_d = nullptr, *dq_h = nullptr, *dk_d = nullptr, *dk_h = nullptr, *dv_d = nullptr, *dv_h = nullptr;
            float *ds_d = nullptr, *ds_h = nullptr;
            CUDA_OK(cudaMalloc(&dq_d, q_el * 2));
            CUDA_OK(cudaMalloc(&dq_h, h_qh[l].size() * 2));
            CUDA_OK(cudaMalloc(&dk_d, k_el * 2));
            CUDA_OK(cudaMalloc(&dk_h, h_kh[l].size() * 2));
            CUDA_OK(cudaMalloc(&dv_d, v_el * 2));
            CUDA_OK(cudaMalloc(&dv_h, h_vh[l].size() * 2));
            CUDA_OK(cudaMalloc(&ds_d, ssm_el * 4));
            CUDA_OK(cudaMalloc(&ds_h, h_sh[l].size() * 4));
            CUDA_OK(cudaMemcpy(dq_h, h_qh[l].data(), h_qh[l].size() * 2, cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(dk_h, h_kh[l].data(), h_kh[l].size() * 2, cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(dv_h, h_vh[l].data(), h_vh[l].size() * 2, cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(ds_h, h_sh[l].data(), h_sh[l].size() * 4, cudaMemcpyHostToDevice));
            h_ent[l] = {dq_d, dq_h, dk_d, dk_h, dv_d, dv_h, ds_d, ds_h};
        }
        GdpRollbackEntry* d_ent = nullptr;
        CUDA_OK(cudaMalloc(&d_ent, h_ent.size() * sizeof(GdpRollbackEntry)));
        CUDA_OK(cudaMemcpy(d_ent, h_ent.data(), h_ent.size() * sizeof(GdpRollbackEntry), cudaMemcpyHostToDevice));

        int bad = 0;
        for (int acc = 0; acc < 3; ++acc) {
            nc_gdp_rollback_batched(d_ent, n_layers, acc, q_el, k_el, v_el, ssm_el, stream);
            CUDA_OK(cudaStreamSynchronize(stream));
            std::vector<uint16_t> gq(q_el), gk(k_el), gv(v_el);
            std::vector<float> gs(ssm_el);
            for (int l = 0; l < n_layers; ++l) {
                CUDA_OK(cudaMemcpy(gq.data(), h_ent[l].q_dst, q_el * 2, cudaMemcpyDeviceToHost));
                CUDA_OK(cudaMemcpy(gk.data(), h_ent[l].k_dst, k_el * 2, cudaMemcpyDeviceToHost));
                CUDA_OK(cudaMemcpy(gv.data(), h_ent[l].v_dst, v_el * 2, cudaMemcpyDeviceToHost));
                CUDA_OK(cudaMemcpy(gs.data(), h_ent[l].ssm_dst, ssm_el * 4, cudaMemcpyDeviceToHost));
                if (std::memcmp(gq.data(), h_qh[l].data() + (size_t)acc * q_el, q_el * 2) != 0) ++bad;
                if (std::memcmp(gk.data(), h_kh[l].data() + (size_t)acc * k_el, k_el * 2) != 0) ++bad;
                if (std::memcmp(gv.data(), h_vh[l].data() + (size_t)acc * v_el, v_el * 2) != 0) ++bad;
                if (std::memcmp(gs.data(), h_sh[l].data() + (size_t)acc * ssm_el, ssm_el * 4) != 0) ++bad;
            }
        }
        cudaFree(d_ent);
        for (int l = 0; l < n_layers; ++l) {
            cudaFree(h_ent[l].q_dst); cudaFree((void*)h_ent[l].q_hist);
            cudaFree(h_ent[l].k_dst); cudaFree((void*)h_ent[l].k_hist);
            cudaFree(h_ent[l].v_dst); cudaFree((void*)h_ent[l].v_hist);
            cudaFree(h_ent[l].ssm_dst); cudaFree((void*)h_ent[l].ssm_hist);
        }
        if (bad != 0) {
            std::printf("[FAIL] nc_gdp_rollback_batched: bad=%d\n", bad);
            cudaStreamDestroy(stream);
            return false;
        }
    }

    cudaStreamDestroy(stream);
    std::printf("[PASS/CHECK] Phase 4B.4 kernels (nc_split_3_bf16 + nc_gdp_rollback_batched): 0 byte diff\n");
    return true;
#undef CUDA_OK
}

static bool test_phase4b5_kernels() {
#define CUDA_OK(call) do { cudaError_t _e = (call); if (_e != cudaSuccess) { std::printf("[FAIL] phase4b5 CUDA err=%d\n", (int)_e); return false; } } while (0)
    cudaStream_t stream = nullptr;
    cublasHandle_t cublas = nullptr;
    CUDA_OK(cudaStreamCreate(&stream));
    cublasCreate(&cublas);
    std::mt19937 rng(424242);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);

    // 1. Planar Q8_0 vs Standard Q8_0: 0 byte diff on dequant + M={1,2,4,6} BF16/F32 + M=32 prefill
    {
        const int Ns[3] = {256, 512, 1600};
        const int K = 768;
        const int maxM = 32;
        std::vector<uint16_t> h_A((size_t)maxM * K);
        for (auto& v : h_A) v = f32_to_bf16(dist(rng));
        __nv_bfloat16* d_A = nullptr;
        uint8_t* d_act = nullptr;
        CUDA_OK(cudaMalloc(&d_A, h_A.size() * 2));
        CUDA_OK(cudaMalloc(&d_act, (size_t)6 * nc_act_img_col_bytes(K)));
        CUDA_OK(cudaMemcpy(d_A, h_A.data(), h_A.size() * 2, cudaMemcpyHostToDevice));

        for (int N : Ns) {
            const size_t nb_row = (size_t)(K / 32) * 34u;
            const size_t bytes = (size_t)N * nb_row;
            std::vector<uint8_t> h_std(bytes), h_pl(bytes);
            for (size_t b = 0; b < (size_t)N * (size_t)(K / 32); ++b) {
                // Valid small fp16 scale in [0.005, 0.05]
                uint16_t d16 = (uint16_t)(0x2100u + (rng() % 0x0800u));
                std::memcpy(h_std.data() + b * 34u, &d16, 2);
                for (int q = 0; q < 32; ++q) h_std[b * 34u + 2u + q] = (uint8_t)(int8_t)((int)(rng() % 255) - 127);
            }
            nc_repack_q8_0_to_planar_host(h_std.data(), h_pl.data(), N, K);

            uint8_t *d_std = nullptr, *d_pl = nullptr;
            __nv_bfloat16 *d_deq_std = nullptr, *d_deq_pl = nullptr, *d_c0 = nullptr, *d_c1 = nullptr;
            float *d_f0 = nullptr, *d_f1 = nullptr;
            CUDA_OK(cudaMalloc(&d_std, bytes));
            CUDA_OK(cudaMalloc(&d_pl, bytes));
            CUDA_OK(cudaMalloc(&d_deq_std, (size_t)N * K * 2));
            CUDA_OK(cudaMalloc(&d_deq_pl,  (size_t)N * K * 2));
            CUDA_OK(cudaMalloc(&d_c0, (size_t)maxM * N * 2));
            CUDA_OK(cudaMalloc(&d_c1, (size_t)maxM * N * 2));
            CUDA_OK(cudaMalloc(&d_f0, (size_t)maxM * N * 4));
            CUDA_OK(cudaMalloc(&d_f1, (size_t)maxM * N * 4));
            CUDA_OK(cudaMemcpy(d_std, h_std.data(), bytes, cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(d_pl,  h_pl.data(),  bytes, cudaMemcpyHostToDevice));

            // 1a. Dequant bit-exactness (nc_cache_linear_bf16 & prefill path)
            NcLinearWeight w_std{}, w_pl{};
            w_std.qtype = NcQuantType::Q8_0; w_std.N = N; w_std.K = K; w_std.raw = d_std; w_std.planar_q8 = false;
            w_pl.qtype  = NcQuantType::Q8_0; w_pl.N  = N; w_pl.K  = K; w_pl.raw  = d_pl;  w_pl.planar_q8  = true;
            nc_cache_linear_bf16(w_std, d_deq_std, stream);
            nc_cache_linear_bf16(w_pl,  d_deq_pl,  stream);
            CUDA_OK(cudaStreamSynchronize(stream));
            std::vector<uint16_t> hd0((size_t)N * K), hd1((size_t)N * K);
            CUDA_OK(cudaMemcpy(hd0.data(), d_deq_std, hd0.size() * 2, cudaMemcpyDeviceToHost));
            CUDA_OK(cudaMemcpy(hd1.data(), d_deq_pl,  hd1.size() * 2, cudaMemcpyDeviceToHost));
            if (std::memcmp(hd0.data(), hd1.data(), hd0.size() * 2) != 0) {
                std::printf("[FAIL] planar Q8_0 dequant mismatch (N=%d)\n", N);
                return false;
            }

            // 1b. GEMV M={1,2,4,6} BF16 + F32 + prefill M=32
            for (int M : {1, 2, 4, 6, 32}) {
                nc_linear(cublas, d_A, w_std, d_c0, M, d_deq_std, stream, nullptr, d_act, (size_t)N * K);
                nc_linear(cublas, d_A, w_pl,  d_c1, M, d_deq_pl,  stream, nullptr, d_act, (size_t)N * K);
                nc_linear_f32(cublas, d_A, w_std, d_f0, M, d_deq_std, stream, nullptr, d_act, (size_t)N * K);
                nc_linear_f32(cublas, d_A, w_pl,  d_f1, M, d_deq_pl,  stream, nullptr, d_act, (size_t)N * K);
                CUDA_OK(cudaStreamSynchronize(stream));
                std::vector<uint16_t> hc0((size_t)M * N), hc1((size_t)M * N);
                std::vector<float> hf0((size_t)M * N), hf1((size_t)M * N);
                CUDA_OK(cudaMemcpy(hc0.data(), d_c0, hc0.size() * 2, cudaMemcpyDeviceToHost));
                CUDA_OK(cudaMemcpy(hc1.data(), d_c1, hc1.size() * 2, cudaMemcpyDeviceToHost));
                CUDA_OK(cudaMemcpy(hf0.data(), d_f0, hf0.size() * 4, cudaMemcpyDeviceToHost));
                CUDA_OK(cudaMemcpy(hf1.data(), d_f1, hf1.size() * 4, cudaMemcpyDeviceToHost));
                if (std::memcmp(hc0.data(), hc1.data(), hc0.size() * 2) != 0 ||
                    std::memcmp(hf0.data(), hf1.data(), hf0.size() * 4) != 0) {
                    std::printf("[FAIL] planar Q8_0 GEMV/GEMM mismatch (N=%d M=%d)\n", N, M);
                    return false;
                }
            }
            cudaFree(d_std); cudaFree(d_pl); cudaFree(d_deq_std); cudaFree(d_deq_pl);
            cudaFree(d_c0); cudaFree(d_c1); cudaFree(d_f0); cudaFree(d_f1);
        }
        cudaFree(d_A); cudaFree(d_act);
    }

    // 2. Fused nc_wide_write_read_rmsnorm + T<=6 Q8_1 epilogues (0 byte diff vs unfused)
    {
        const int H = 3072, R = 3;
        const float eps = 1e-5f, max_forget = 0.5f;
        for (int T : {1, 4, 6}) {
            std::vector<float> h_st((size_t)T * R * H), h_wp(R), h_rp(R), h_rd(R);
            std::vector<uint16_t> h_upd((size_t)T * H), h_ext((size_t)T * H), h_nw(H);
            for (auto& v : h_st) v = dist(rng);
            for (int r = 0; r < R; ++r) { h_wp[r] = 0.7f + 0.1f * r; h_rp[r] = 0.9f - 0.05f * r; h_rd[r] = 0.3f + 0.1f * r; }
            for (auto& v : h_upd) v = f32_to_bf16(dist(rng));
            for (auto& v : h_ext) v = f32_to_bf16(dist(rng));
            for (auto& v : h_nw)  v = f32_to_bf16(0.5f + 0.5f * std::fabs(dist(rng)));

            const size_t q8_bytes = (size_t)T * nc_act_img_col_bytes(H);
            float *d_st0 = nullptr, *d_st1 = nullptr, *d_wp = nullptr, *d_rp = nullptr, *d_rd = nullptr;
            __nv_bfloat16 *d_upd = nullptr, *d_ext = nullptr, *d_nw = nullptr, *d_o0 = nullptr, *d_o1 = nullptr;
            uint8_t *d_q0 = nullptr, *d_q1 = nullptr;
            CUDA_OK(cudaMalloc(&d_st0, h_st.size() * 4));
            CUDA_OK(cudaMalloc(&d_st1, h_st.size() * 4));
            CUDA_OK(cudaMalloc(&d_wp, R * 4)); CUDA_OK(cudaMalloc(&d_rp, R * 4)); CUDA_OK(cudaMalloc(&d_rd, R * 4));
            CUDA_OK(cudaMalloc(&d_upd, h_upd.size() * 2)); CUDA_OK(cudaMalloc(&d_ext, h_ext.size() * 2));
            CUDA_OK(cudaMalloc(&d_nw, H * 2));
            CUDA_OK(cudaMalloc(&d_o0, h_upd.size() * 2)); CUDA_OK(cudaMalloc(&d_o1, h_upd.size() * 2));
            CUDA_OK(cudaMalloc(&d_q0, q8_bytes)); CUDA_OK(cudaMalloc(&d_q1, q8_bytes));
            CUDA_OK(cudaMemcpy(d_wp, h_wp.data(), R * 4, cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(d_rp, h_rp.data(), R * 4, cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(d_rd, h_rd.data(), R * 4, cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(d_upd, h_upd.data(), h_upd.size() * 2, cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(d_ext, h_ext.data(), h_ext.size() * 2, cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(d_nw, h_nw.data(), H * 2, cudaMemcpyHostToDevice));

            for (int with_ext = 0; with_ext < 2; ++with_ext) {
                CUDA_OK(cudaMemcpy(d_st0, h_st.data(), h_st.size() * 4, cudaMemcpyHostToDevice));
                CUDA_OK(cudaMemcpy(d_st1, h_st.data(), h_st.size() * 4, cudaMemcpyHostToDevice));
                CUDA_OK(cudaMemset(d_q0, 0, q8_bytes));
                CUDA_OK(cudaMemset(d_q1, 0, q8_bytes));
                const __nv_bfloat16* ep = with_ext ? d_ext : nullptr;

                // Reference: unfused write + read + standalone Q8_1
                nc_wide_write(d_st0, d_upd, ep, d_wp, d_rp, max_forget, T, H, R, stream, true);
                nc_wide_read_rmsnorm(d_st0, d_rd, d_nw, d_o0, T, H, R, eps, stream, true, nullptr);
                nc_quant_bf16_to_act_img(d_o0, d_q0, T, H, stream);

                // Fused: single kernel write + read + RMSNorm + T<=6 Q8_1 epilogue
                nc_wide_write_read_rmsnorm(d_st1, d_upd, ep, d_wp, d_rp, max_forget, d_rd, d_nw, d_o1, T, H, R, eps, stream, true, d_q1);
                CUDA_OK(cudaStreamSynchronize(stream));

                std::vector<float> s0(h_st.size()), s1(h_st.size());
                std::vector<uint16_t> o0(h_upd.size()), o1(h_upd.size());
                std::vector<uint8_t> q0(q8_bytes), q1(q8_bytes);
                CUDA_OK(cudaMemcpy(s0.data(), d_st0, s0.size() * 4, cudaMemcpyDeviceToHost));
                CUDA_OK(cudaMemcpy(s1.data(), d_st1, s1.size() * 4, cudaMemcpyDeviceToHost));
                CUDA_OK(cudaMemcpy(o0.data(), d_o0,  o0.size() * 2, cudaMemcpyDeviceToHost));
                CUDA_OK(cudaMemcpy(o1.data(), d_o1,  o1.size() * 2, cudaMemcpyDeviceToHost));
                CUDA_OK(cudaMemcpy(q0.data(), d_q0,  q8_bytes,      cudaMemcpyDeviceToHost));
                CUDA_OK(cudaMemcpy(q1.data(), d_q1,  q8_bytes,      cudaMemcpyDeviceToHost));
                if (std::memcmp(s0.data(), s1.data(), s0.size() * 4) != 0 ||
                    std::memcmp(o0.data(), o1.data(), o0.size() * 2) != 0 ||
                    std::memcmp(q0.data(), q1.data(), q8_bytes) != 0) {
                    std::printf("[FAIL] nc_wide_write_read_rmsnorm mismatch (T=%d ext=%d)\n", T, with_ext);
                    return false;
                }
            }

            // Also verify nc_rmsnorm_f32_to_bf16 T<=6 Q8_1 epilogue
            const int L = 768;
            const size_t q8_l = (size_t)T * nc_act_img_col_bytes(L);
            CUDA_OK(cudaMemset(d_q0, 0, q8_l));
            CUDA_OK(cudaMemset(d_q1, 0, q8_l));
            nc_rmsnorm_f32_to_bf16(d_st0, d_nw, d_o0, T, L, eps, stream, nullptr);
            nc_quant_bf16_to_act_img(d_o0, d_q0, T, L, stream);
            nc_rmsnorm_f32_to_bf16(d_st0, d_nw, d_o1, T, L, eps, stream, d_q1);
            CUDA_OK(cudaStreamSynchronize(stream));
            std::vector<uint8_t> ql0(q8_l), ql1(q8_l);
            CUDA_OK(cudaMemcpy(ql0.data(), d_q0, q8_l, cudaMemcpyDeviceToHost));
            CUDA_OK(cudaMemcpy(ql1.data(), d_q1, q8_l, cudaMemcpyDeviceToHost));
            if (std::memcmp(ql0.data(), ql1.data(), q8_l) != 0) {
                std::printf("[FAIL] nc_rmsnorm_f32_to_bf16 Q8_1 epilogue mismatch (T=%d)\n", T);
                return false;
            }

            cudaFree(d_st0); cudaFree(d_st1); cudaFree(d_wp); cudaFree(d_rp); cudaFree(d_rd);
            cudaFree(d_upd); cudaFree(d_ext); cudaFree(d_nw); cudaFree(d_o0); cudaFree(d_o1);
            cudaFree(d_q0); cudaFree(d_q1);
        }
    }

    cublasDestroy(cublas);
    cudaStreamDestroy(stream);
    std::printf("[PASS/CHECK] Phase 4B.5 kernels (Planar Q8_0 deq+GEMV/GEMM + wide_write_read_rmsnorm + T<=6 Q8_1): 0 byte diff\n");
    return true;
#undef CUDA_OK
}

static bool test_phase5b_batched_and_topk() {
#define CUDA_OK(x) do { cudaError_t _e = (x); if (_e != cudaSuccess) { \
    std::printf("[FAIL] Phase5B CUDA err: %s\n", cudaGetErrorString(_e)); return false; } } while (0)
    std::mt19937 rng(50502);
    std::uniform_real_distribution<float> dist(-1.2f, 1.2f);
    cudaStream_t stream = nullptr;
    CUDA_OK(cudaStreamCreate(&stream));

    // 1) Batched GDP (B=4) conv1d_silu_qkv + recurrence vs 4 solo calls (bit-exact!)
    {
        const int B = 4, H = 24, dk_h = 128, dv_h = 64, n_hh = 3;
        const int dq = H * dk_h, dk = H * n_hh * dk_h, dv = H * n_hh * dv_h, dg = H * dv_h;
        const int dd = H, db = H * n_hh;
        const size_t ssm_n = (size_t)H * dv_h * dk_h;

        std::vector<uint16_t> hq((size_t)B * dq), hk((size_t)B * dk), hv((size_t)B * dv);
        std::vector<uint16_t> hdec((size_t)B * dd), hbet((size_t)B * db);
        std::vector<uint16_t> hqw((size_t)dq * 4), hkw((size_t)dk * 4), hvw((size_t)dv * 4);
        std::vector<float> hA(H), hdt(H);
        for (auto& x : hq)   x = f32_to_bf16(dist(rng));
        for (auto& x : hk)   x = f32_to_bf16(dist(rng));
        for (auto& x : hv)   x = f32_to_bf16(dist(rng));
        for (auto& x : hdec) x = f32_to_bf16(dist(rng));
        for (auto& x : hbet) x = f32_to_bf16(dist(rng));
        for (auto& x : hqw)  x = f32_to_bf16(dist(rng) * 0.2f);
        for (auto& x : hkw)  x = f32_to_bf16(dist(rng) * 0.2f);
        for (auto& x : hvw)  x = f32_to_bf16(dist(rng) * 0.2f);
        for (int i = 0; i < H; ++i) { hA[i] = -0.5f - 0.05f * i; hdt[i] = 0.1f * dist(rng); }

        __nv_bfloat16 *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_dec = nullptr, *d_bet = nullptr;
        __nv_bfloat16 *d_qw = nullptr, *d_kw = nullptr, *d_vw = nullptr;
        __nv_bfloat16 *d_qc0 = nullptr, *d_kc0 = nullptr, *d_vc0 = nullptr, *d_o0 = nullptr;
        __nv_bfloat16 *d_qc1 = nullptr, *d_kc1 = nullptr, *d_vc1 = nullptr, *d_o1 = nullptr;
        float *d_A = nullptr, *d_dt = nullptr;
        CUDA_OK(cudaMalloc(&d_q, hq.size() * 2)); CUDA_OK(cudaMalloc(&d_k, hk.size() * 2)); CUDA_OK(cudaMalloc(&d_v, hv.size() * 2));
        CUDA_OK(cudaMalloc(&d_dec, hdec.size() * 2)); CUDA_OK(cudaMalloc(&d_bet, hbet.size() * 2));
        CUDA_OK(cudaMalloc(&d_qw, hqw.size() * 2)); CUDA_OK(cudaMalloc(&d_kw, hkw.size() * 2)); CUDA_OK(cudaMalloc(&d_vw, hvw.size() * 2));
        CUDA_OK(cudaMalloc(&d_qc0, hq.size() * 2)); CUDA_OK(cudaMalloc(&d_kc0, hk.size() * 2)); CUDA_OK(cudaMalloc(&d_vc0, hv.size() * 2));
        CUDA_OK(cudaMalloc(&d_qc1, hq.size() * 2)); CUDA_OK(cudaMalloc(&d_kc1, hk.size() * 2)); CUDA_OK(cudaMalloc(&d_vc1, hv.size() * 2));
        CUDA_OK(cudaMalloc(&d_o0, (size_t)B * dg * 2)); CUDA_OK(cudaMalloc(&d_o1, (size_t)B * dg * 2));
        CUDA_OK(cudaMalloc(&d_A, H * 4)); CUDA_OK(cudaMalloc(&d_dt, H * 4));
        CUDA_OK(cudaMemcpy(d_q, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_k, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_v, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_dec, hdec.data(), hdec.size() * 2, cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_bet, hbet.data(), hbet.size() * 2, cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_qw, hqw.data(), hqw.size() * 2, cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_kw, hkw.data(), hkw.size() * 2, cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_vw, hvw.data(), hvw.size() * 2, cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_A, hA.data(), H * 4, cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_dt, hdt.data(), H * 4, cudaMemcpyHostToDevice));

        NcGdpBatchPtrs p_solo{}, p_bat{};
        for (int b = 0; b < B; ++b) {
            std::vector<uint16_t> sq((size_t)dq * 3), sk((size_t)dk * 3), sv((size_t)dv * 3);
            std::vector<float> ssm(ssm_n);
            for (auto& x : sq) x = f32_to_bf16(dist(rng));
            for (auto& x : sk) x = f32_to_bf16(dist(rng));
            for (auto& x : sv) x = f32_to_bf16(dist(rng));
            for (auto& x : ssm) x = dist(rng) * 0.25f;
            CUDA_OK(cudaMalloc(&p_solo.q_st[b], sq.size() * 2)); CUDA_OK(cudaMalloc(&p_bat.q_st[b], sq.size() * 2));
            CUDA_OK(cudaMalloc(&p_solo.k_st[b], sk.size() * 2)); CUDA_OK(cudaMalloc(&p_bat.k_st[b], sk.size() * 2));
            CUDA_OK(cudaMalloc(&p_solo.v_st[b], sv.size() * 2)); CUDA_OK(cudaMalloc(&p_bat.v_st[b], sv.size() * 2));
            CUDA_OK(cudaMalloc(&p_solo.ssm[b],  ssm_n * 4));     CUDA_OK(cudaMalloc(&p_bat.ssm[b],  ssm_n * 4));
            CUDA_OK(cudaMemcpy(p_solo.q_st[b], sq.data(), sq.size() * 2, cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(p_bat.q_st[b],  sq.data(), sq.size() * 2, cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(p_solo.k_st[b], sk.data(), sk.size() * 2, cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(p_bat.k_st[b],  sk.data(), sk.size() * 2, cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(p_solo.v_st[b], sv.data(), sv.size() * 2, cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(p_bat.v_st[b],  sv.data(), sv.size() * 2, cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(p_solo.ssm[b],  ssm.data(), ssm_n * 4, cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(p_bat.ssm[b],   ssm.data(), ssm_n * 4, cudaMemcpyHostToDevice));
        }

        for (int b = 0; b < B; ++b) {
            nc_gdp_conv1d_silu_qkv(d_q + (size_t)b * dq, d_qc0 + (size_t)b * dq, p_solo.q_st[b], d_qw, dq,
                                   d_k + (size_t)b * dk, d_kc0 + (size_t)b * dk, p_solo.k_st[b], d_kw, dk,
                                   d_v + (size_t)b * dv, d_vc0 + (size_t)b * dv, p_solo.v_st[b], d_vw, dv,
                                   1, stream);
            nc_gdp_recurrence(d_qc0 + (size_t)b * dq, d_kc0 + (size_t)b * dk, d_vc0 + (size_t)b * dv,
                              d_dec + (size_t)b * dd, d_bet + (size_t)b * db,
                              d_A, d_dt, p_solo.ssm[b], d_o0 + (size_t)b * dg,
                              1, H, dk_h, dv_h, n_hh, -5.0f, stream, nullptr, true, true);
        }
        nc_gdp_conv1d_silu_qkv_batch(d_q, d_qc1, d_qw, dq, d_k, d_kc1, d_kw, dk, d_v, d_vc1, d_vw, dv, p_bat, B, stream);
        nc_gdp_recurrence_batch(d_qc1, d_kc1, d_vc1, d_dec, d_bet, d_A, d_dt, p_bat, d_o1,
                                B, H, dk_h, dv_h, n_hh, -5.0f, stream, true, true);
        CUDA_OK(cudaStreamSynchronize(stream));

        std::vector<uint16_t> ho0((size_t)B * dg), ho1((size_t)B * dg);
        CUDA_OK(cudaMemcpy(ho0.data(), d_o0, ho0.size() * 2, cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemcpy(ho1.data(), d_o1, ho1.size() * 2, cudaMemcpyDeviceToHost));
        if (std::memcmp(ho0.data(), ho1.data(), ho0.size() * 2) != 0) {
            std::printf("[FAIL] Phase5B batched GDP output mismatch vs solo\n");
            return false;
        }
        for (int b = 0; b < B; ++b) {
            std::vector<float> s0(ssm_n), s1(ssm_n);
            CUDA_OK(cudaMemcpy(s0.data(), p_solo.ssm[b], ssm_n * 4, cudaMemcpyDeviceToHost));
            CUDA_OK(cudaMemcpy(s1.data(), p_bat.ssm[b],  ssm_n * 4, cudaMemcpyDeviceToHost));
            if (std::memcmp(s0.data(), s1.data(), ssm_n * 4) != 0) {
                std::printf("[FAIL] Phase5B batched GDP ssm state mismatch on slot %d\n", b);
                return false;
            }
            cudaFree(p_solo.q_st[b]); cudaFree(p_bat.q_st[b]);
            cudaFree(p_solo.k_st[b]); cudaFree(p_bat.k_st[b]);
            cudaFree(p_solo.v_st[b]); cudaFree(p_bat.v_st[b]);
            cudaFree(p_solo.ssm[b]);  cudaFree(p_bat.ssm[b]);
        }
        cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_dec); cudaFree(d_bet);
        cudaFree(d_qw); cudaFree(d_kw); cudaFree(d_vw);
        cudaFree(d_qc0); cudaFree(d_kc0); cudaFree(d_vc0); cudaFree(d_o0);
        cudaFree(d_qc1); cudaFree(d_kc1); cudaFree(d_vc1); cudaFree(d_o1);
        cudaFree(d_A); cudaFree(d_dt);
    }

    // 2) Batched DSA KV+IdxK append + Indexer Top-K + MQA (mixed dense/sparse unequal lengths, BF16/Q8_0/Q4_0)
    //    plus fused T<=6 Q8_1 epilogue on MQA merge!
    for (NcKvType kv_t : {NcKvType::BF16, NcKvType::Q8_0, NcKvType::Q4_0}) {
        const int B = 4, n_heads = 16, head_dim = 256, idx_h = 4, idx_d = 128, topk = 2048;
        const int pos_arr[4] = {120, 4096, 9500, 12288};
        const int max_kv = 12289;
        const size_t kv_rb = nc_kv_row_bytes(head_dim, kv_t);
        const size_t scr_stride = nc_dsa_topk_scratch_row_u32(max_kv);

        std::vector<uint16_t> hq((size_t)B * n_heads * head_dim), hk((size_t)B * head_dim), hv((size_t)B * head_dim);
        std::vector<uint16_t> hiq((size_t)B * idx_h * idx_d), hiw((size_t)B * idx_h), hik((size_t)B * idx_d);
        for (auto& x : hq)  x = f32_to_bf16(dist(rng));
        for (auto& x : hk)  x = f32_to_bf16(dist(rng));
        for (auto& x : hv)  x = f32_to_bf16(dist(rng));
        for (auto& x : hiq) x = f32_to_bf16(dist(rng));
        for (auto& x : hiw) x = f32_to_bf16(0.2f + std::abs(dist(rng)));
        for (auto& x : hik) x = f32_to_bf16(dist(rng));

        __nv_bfloat16 *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_iq = nullptr, *d_iw = nullptr, *d_ik = nullptr;
        __nv_bfloat16 *d_o0 = nullptr, *d_o1 = nullptr;
        float *d_sc = nullptr, *d_so = nullptr, *d_sml = nullptr;
        int32_t *d_top0 = nullptr, *d_top1 = nullptr;
        uint32_t *d_scr = nullptr;
        uint8_t *d_q8_f = nullptr, *d_q8_r = nullptr;
        const int K_tot = n_heads * head_dim;
        const size_t q8_bytes = (size_t)B * nc_act_img_col_bytes(K_tot);
        CUDA_OK(cudaMalloc(&d_q, hq.size() * 2)); CUDA_OK(cudaMalloc(&d_k, hk.size() * 2)); CUDA_OK(cudaMalloc(&d_v, hv.size() * 2));
        CUDA_OK(cudaMalloc(&d_iq, hiq.size() * 2)); CUDA_OK(cudaMalloc(&d_iw, hiw.size() * 2)); CUDA_OK(cudaMalloc(&d_ik, hik.size() * 2));
        CUDA_OK(cudaMalloc(&d_o0, hq.size() * 2)); CUDA_OK(cudaMalloc(&d_o1, hq.size() * 2));
        CUDA_OK(cudaMalloc(&d_sc, (size_t)B * max_kv * 4));
        CUDA_OK(cudaMalloc(&d_top0, (size_t)B * topk * 4)); CUDA_OK(cudaMalloc(&d_top1, (size_t)B * topk * 4));
        CUDA_OK(cudaMalloc(&d_scr, (size_t)B * scr_stride * 4));
        CUDA_OK(cudaMalloc(&d_so, (size_t)64 * n_heads * head_dim * 4));
        CUDA_OK(cudaMalloc(&d_sml, (size_t)64 * n_heads * 2 * 4));
        CUDA_OK(cudaMalloc(&d_q8_f, q8_bytes)); CUDA_OK(cudaMalloc(&d_q8_r, q8_bytes));
        CUDA_OK(cudaMemcpy(d_q, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_k, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_v, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_iq, hiq.data(), hiq.size() * 2, cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_iw, hiw.data(), hiw.size() * 2, cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_ik, hik.data(), hik.size() * 2, cudaMemcpyHostToDevice));

        NcDsaBatchArgs a_solo{}, a_bat{};
        for (int b = 0; b < B; ++b) {
            const int len = pos_arr[b] + 1;
            a_solo.pos[b] = pos_arr[b];
            a_bat.pos[b]  = pos_arr[b];
            CUDA_OK(cudaMalloc(&a_solo.k_cache[b], (size_t)len * kv_rb));
            CUDA_OK(cudaMalloc(&a_solo.v_cache[b], (size_t)len * kv_rb));
            CUDA_OK(cudaMalloc(&a_solo.idx_k_cache[b], (size_t)len * idx_d * 2));
            CUDA_OK(cudaMalloc(&a_bat.k_cache[b], (size_t)len * kv_rb));
            CUDA_OK(cudaMalloc(&a_bat.v_cache[b], (size_t)len * kv_rb));
            CUDA_OK(cudaMalloc(&a_bat.idx_k_cache[b], (size_t)len * idx_d * 2));
            // Populate prefix [0..pos_arr[b]-1] identically for both solo and batch
            std::vector<uint16_t> pk((size_t)pos_arr[b] * head_dim), pv((size_t)pos_arr[b] * head_dim), pik((size_t)pos_arr[b] * idx_d);
            for (auto& x : pk)  x = f32_to_bf16(dist(rng));
            for (auto& x : pv)  x = f32_to_bf16(dist(rng));
            for (auto& x : pik) x = f32_to_bf16(dist(rng));
            __nv_bfloat16 *dpk = nullptr, *dpv = nullptr, *dpik = nullptr;
            CUDA_OK(cudaMalloc(&dpk, pk.size() * 2)); CUDA_OK(cudaMalloc(&dpv, pv.size() * 2)); CUDA_OK(cudaMalloc(&dpik, pik.size() * 2));
            CUDA_OK(cudaMemcpy(dpk, pk.data(), pk.size() * 2, cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(dpv, pv.data(), pv.size() * 2, cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(dpik, pik.data(), pik.size() * 2, cudaMemcpyHostToDevice));
            nc_kv_cache_append(dpk, dpv, a_solo.k_cache[b], a_solo.v_cache[b], 0, pos_arr[b], head_dim, stream, kv_t);
            nc_kv_cache_append(dpk, dpv, a_bat.k_cache[b],  a_bat.v_cache[b],  0, pos_arr[b], head_dim, stream, kv_t);
            nc_idx_k_cache_append(dpik, a_solo.idx_k_cache[b], 0, pos_arr[b], idx_d, stream);
            nc_idx_k_cache_append(dpik, a_bat.idx_k_cache[b],  0, pos_arr[b], idx_d, stream);
            CUDA_OK(cudaStreamSynchronize(stream));
            cudaFree(dpk); cudaFree(dpv); cudaFree(dpik);
        }

        // Solo reference
        for (int b = 0; b < B; ++b) {
            nc_kv_cache_append(d_k + (size_t)b * head_dim, d_v + (size_t)b * head_dim,
                               a_solo.k_cache[b], a_solo.v_cache[b], pos_arr[b], 1, head_dim, stream, kv_t);
            nc_idx_k_cache_append(d_ik + (size_t)b * idx_d, a_solo.idx_k_cache[b], pos_arr[b], 1, idx_d, stream);
            const int32_t* sp = nullptr;
            if (pos_arr[b] + 1 > topk) {
                nc_dsa_indexer_topk(d_iq + (size_t)b * idx_h * idx_d, d_iw + (size_t)b * idx_h,
                                    a_solo.idx_k_cache[b], d_sc, d_top0 + (size_t)b * topk,
                                    pos_arr[b], 1, idx_h, idx_d, topk, stream, d_scr, false, scr_stride);
                sp = d_top0 + (size_t)b * topk;
            }
            nc_mqa_attention(d_q + (size_t)b * K_tot, a_solo.k_cache[b], a_solo.v_cache[b], sp, topk,
                             d_o0 + (size_t)b * K_tot, d_so, d_sml, pos_arr[b], 1, n_heads, head_dim, stream, nullptr, kv_t);
        }

        // Batched under test (with fused Q8_1 epilogue on MQA merge!)
        nc_dsa_kv_idx_append_batch(d_k, d_v, d_ik, a_bat, B, head_dim, idx_d, stream, kv_t);
        nc_dsa_indexer_topk_batch(d_iq, d_iw, a_bat, B, d_sc, d_top1, idx_h, idx_d, topk, stream, d_scr, scr_stride);
        nc_mqa_attention_batch(d_q, a_bat, B, d_top1, topk, d_o1, d_so, d_sml, n_heads, head_dim, stream, d_q8_f, kv_t);
        nc_quant_bf16_to_act_img(d_o1, d_q8_r, B, K_tot, stream);
        CUDA_OK(cudaStreamSynchronize(stream));

        std::vector<uint16_t> ho0(hq.size()), ho1(hq.size());
        CUDA_OK(cudaMemcpy(ho0.data(), d_o0, ho0.size() * 2, cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemcpy(ho1.data(), d_o1, ho1.size() * 2, cudaMemcpyDeviceToHost));
        for (int b = 0; b < B; ++b) {
            double dot = 0.0, na = 0.0, nb = 0.0;
            for (int i = 0; i < K_tot; ++i) {
                double v0 = bf16_to_f32(ho0[(size_t)b * K_tot + i]);
                double v1 = bf16_to_f32(ho1[(size_t)b * K_tot + i]);
                dot += v0 * v1; na += v0 * v0; nb += v1 * v1;
            }
            double cs = dot / (std::sqrt(na * nb) + 1e-12);
            if (cs < 0.99999) {
                std::printf("[FAIL] Phase5B batched DSA(%s) slot %d cos=%.7f\n", nc_kv_type_name(kv_t), b, cs);
                return false;
            }
        }
        std::vector<uint8_t> hq8f(q8_bytes), hq8r(q8_bytes);
        CUDA_OK(cudaMemcpy(hq8f.data(), d_q8_f, q8_bytes, cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemcpy(hq8r.data(), d_q8_r, q8_bytes, cudaMemcpyDeviceToHost));
        if (std::memcmp(hq8f.data(), hq8r.data(), q8_bytes) != 0) {
            std::printf("[FAIL] Phase5B batched MQA(%s) T<=6 Q8_1 epilogue mismatch\n", nc_kv_type_name(kv_t));
            return false;
        }
        for (int b = 0; b < B; ++b) {
            cudaFree(a_solo.k_cache[b]); cudaFree(a_solo.v_cache[b]); cudaFree(a_solo.idx_k_cache[b]);
            cudaFree(a_bat.k_cache[b]);  cudaFree(a_bat.v_cache[b]);  cudaFree(a_bat.idx_k_cache[b]);
        }
        cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_iq); cudaFree(d_iw); cudaFree(d_ik);
        cudaFree(d_o0); cudaFree(d_o1); cudaFree(d_sc); cudaFree(d_top0); cudaFree(d_top1);
        cudaFree(d_scr); cudaFree(d_so); cudaFree(d_sml); cudaFree(d_q8_f); cudaFree(d_q8_r);
    }

    // 3) Shared-K multi-query indexer scorer (T=4 MTP verify) bit-exact vs 4 solo T=1 calls
    {
        const int T = 4, KV = 16384, pos0 = KV - T, IH = 4, ID = 128, TOPK = 2048;
        std::vector<uint16_t> hq((size_t)T * IH * ID), hw((size_t)T * IH), hk((size_t)KV * ID);
        for (auto& x : hq) x = f32_to_bf16(dist(rng));
        for (auto& x : hw) x = f32_to_bf16(0.2f + std::abs(dist(rng)));
        for (auto& x : hk) x = f32_to_bf16(dist(rng));
        __nv_bfloat16 *dq = nullptr, *dw = nullptr, *dk = nullptr;
        float *dsc_mq = nullptr, *dsc_s = nullptr;
        int32_t *dt_mq = nullptr, *dt_s = nullptr;
        uint32_t *dscr = nullptr;
        const size_t scr_stride = nc_dsa_topk_scratch_row_u32(KV);
        CUDA_OK(cudaMalloc(&dq, hq.size() * 2)); CUDA_OK(cudaMalloc(&dw, hw.size() * 2)); CUDA_OK(cudaMalloc(&dk, hk.size() * 2));
        CUDA_OK(cudaMalloc(&dsc_mq, (size_t)T * KV * 4)); CUDA_OK(cudaMalloc(&dsc_s, (size_t)KV * 4));
        CUDA_OK(cudaMalloc(&dt_mq, (size_t)T * TOPK * 4)); CUDA_OK(cudaMalloc(&dt_s, (size_t)TOPK * 4));
        CUDA_OK(cudaMalloc(&dscr, (size_t)T * scr_stride * 4));
        CUDA_OK(cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(dk, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice));

        nc_dsa_indexer_topk(dq, dw, dk, dsc_mq, dt_mq, pos0, T, IH, ID, TOPK, stream, dscr, false, scr_stride);
        CUDA_OK(cudaStreamSynchronize(stream));
        std::vector<float> smq((size_t)T * KV);
        CUDA_OK(cudaMemcpy(smq.data(), dsc_mq, smq.size() * 4, cudaMemcpyDeviceToHost));
        for (int t = 0; t < T; ++t) {
            nc_dsa_indexer_topk(dq + (size_t)t * IH * ID, dw + (size_t)t * IH, dk, dsc_s, dt_s,
                                pos0 + t, 1, IH, ID, TOPK, stream, dscr, false, scr_stride);
            CUDA_OK(cudaStreamSynchronize(stream));
            const int n_valid = pos0 + t + 1;
            std::vector<float> ss(n_valid);
            CUDA_OK(cudaMemcpy(ss.data(), dsc_s, (size_t)n_valid * 4, cudaMemcpyDeviceToHost));
            for (int j = 0; j < n_valid; ++j) {
                if (smq[(size_t)t * KV + j] != ss[j]) {
                    std::printf("[FAIL] Phase5B shared-K MQ scorer mismatch t=%d j=%d\n", t, j);
                    return false;
                }
            }
        }
        cudaFree(dq); cudaFree(dw); cudaFree(dk); cudaFree(dsc_mq); cudaFree(dsc_s);
        cudaFree(dt_mq); cudaFree(dt_s); cudaFree(dscr);
    }

    // 4) Adversarial Top-K: NaNs, -0.0f/+0.0f, all-equal ties, boundary ties (both radix_topk AND 12-bit parallel!)
    {
        const int KV = 16384, TOPK = 2048;
        const size_t scr_stride = nc_dsa_topk_scratch_row_u32(KV);
        float *d_sc = nullptr;
        int32_t *d_top_r = nullptr, *d_top_p = nullptr;
        uint32_t *d_scr = nullptr;
        CUDA_OK(cudaMalloc(&d_sc, (size_t)KV * 4));
        CUDA_OK(cudaMalloc(&d_top_r, (size_t)TOPK * 4));
        CUDA_OK(cudaMalloc(&d_top_p, (size_t)TOPK * 4));
        CUDA_OK(cudaMalloc(&d_scr, scr_stride * 4));

        // 4a: All-zero (+0.0f and -0.0f interleaved) -> must pick EXACTLY {0..2047}
        std::vector<float> hsc(KV);
        for (int j = 0; j < KV; ++j) hsc[j] = (j & 1) ? -0.0f : 0.0f;
        CUDA_OK(cudaMemcpy(d_sc, hsc.data(), (size_t)KV * 4, cudaMemcpyHostToDevice));
        nc_dsa_topk_from_scores(d_sc, KV, d_top_r, KV - 1, 1, TOPK, stream, nullptr, 0);
        nc_dsa_topk_from_scores(d_sc, KV, d_top_p, KV - 1, 1, TOPK, stream, d_scr, scr_stride);
        CUDA_OK(cudaStreamSynchronize(stream));
        std::vector<int32_t> tr(TOPK), tp(TOPK);
        CUDA_OK(cudaMemcpy(tr.data(), d_top_r, (size_t)TOPK * 4, cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemcpy(tp.data(), d_top_p, (size_t)TOPK * 4, cudaMemcpyDeviceToHost));
        std::sort(tr.begin(), tr.end());
        std::sort(tp.begin(), tp.end());
        for (int i = 0; i < TOPK; ++i) {
            if (tr[i] != i || tp[i] != i) {
                std::printf("[FAIL] Phase5B Top-K all-zero tie-break failed at i=%d (r=%d p=%d)\n", i, tr[i], tp[i]);
                return false;
            }
        }

        // 4b: Mixed +NaN, -NaN, -inf, 1000 strictly greater, 5000 boundary ties at 1.5f -> exact lowest-j selection!
        std::vector<int32_t> expected;
        expected.reserve(TOPK);
        int gt_cnt = 0, eq_cnt = 0;
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        const float ninf = -std::numeric_limits<float>::infinity();
        for (int j = 0; j < KV; ++j) {
            if (j % 13 == 3 && gt_cnt < 1000) {
                hsc[j] = 2.0f + 0.001f * (float)gt_cnt;
                expected.push_back(j);
                gt_cnt++;
            } else if (j % 3 == 1 && eq_cnt < 5000) {
                hsc[j] = 1.5f;
                if (eq_cnt < (TOPK - 1000)) expected.push_back(j);
                eq_cnt++;
            } else if (j % 29 == 0) {
                hsc[j] = (j & 1) ? -qnan : qnan;
            } else if (j % 31 == 0) {
                hsc[j] = ninf;
            } else {
                hsc[j] = 0.25f;
            }
        }
        if ((int)expected.size() != TOPK || gt_cnt != 1000) {
            std::printf("[FAIL] Phase5B Top-K test setup invalid (gt=%d exp=%zu)\n", gt_cnt, expected.size());
            return false;
        }
        std::sort(expected.begin(), expected.end());
        CUDA_OK(cudaMemcpy(d_sc, hsc.data(), (size_t)KV * 4, cudaMemcpyHostToDevice));
        nc_dsa_topk_from_scores(d_sc, KV, d_top_r, KV - 1, 1, TOPK, stream, nullptr, 0);
        nc_dsa_topk_from_scores(d_sc, KV, d_top_p, KV - 1, 1, TOPK, stream, d_scr, scr_stride);
        CUDA_OK(cudaStreamSynchronize(stream));
        CUDA_OK(cudaMemcpy(tr.data(), d_top_r, (size_t)TOPK * 4, cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemcpy(tp.data(), d_top_p, (size_t)TOPK * 4, cudaMemcpyDeviceToHost));
        std::sort(tr.begin(), tr.end());
        std::sort(tp.begin(), tp.end());
        if (tr != expected || tp != expected) {
            std::printf("[FAIL] Phase5B Top-K adversarial NaN+boundary-tie mismatch (r_eq=%d p_eq=%d)\n",
                        (int)(tr == expected), (int)(tp == expected));
            return false;
        }
        cudaFree(d_sc); cudaFree(d_top_r); cudaFree(d_top_p); cudaFree(d_scr);
    }

    // 5) Fused nc_add_rmsnorm_f32_to_bf16, nc_bf16_to_f32(zero_buf), nc_rmsnorm_bf16(q8), nc_concat_bf16(q8)
    {
        const int T = 4, L = 768, H = 3072;
        const float eps = 1e-5f;
        std::vector<float> ha((size_t)T * L), hb((size_t)T * L);
        std::vector<uint16_t> hwl(L), hwh(H), hx((size_t)T * H), hy((size_t)T * H);
        for (auto& x : ha) x = dist(rng);
        for (auto& x : hb) x = dist(rng);
        for (auto& x : hwl) x = f32_to_bf16(0.5f + std::abs(dist(rng)));
        for (auto& x : hwh) x = f32_to_bf16(0.5f + std::abs(dist(rng)));
        for (auto& x : hx)  x = f32_to_bf16(dist(rng));
        for (auto& x : hy)  x = f32_to_bf16(dist(rng));

        float *da = nullptr, *db = nullptr, *dz = nullptr, *df = nullptr;
        __nv_bfloat16 *dwl = nullptr, *dwh = nullptr, *do0 = nullptr, *do1 = nullptr;
        __nv_bfloat16 *dx = nullptr, *dy = nullptr, *dcat = nullptr;
        uint8_t *dq0 = nullptr, *dq1 = nullptr;
        const size_t q8_l = (size_t)T * nc_act_img_col_bytes(L);
        const size_t q8_2h = (size_t)T * nc_act_img_col_bytes(2 * H);
        CUDA_OK(cudaMalloc(&da, ha.size() * 4)); CUDA_OK(cudaMalloc(&db, hb.size() * 4));
        CUDA_OK(cudaMalloc(&dz, ha.size() * 4)); CUDA_OK(cudaMalloc(&df, ha.size() * 4));
        CUDA_OK(cudaMalloc(&dwl, L * 2)); CUDA_OK(cudaMalloc(&dwh, H * 2));
        CUDA_OK(cudaMalloc(&do0, (size_t)T * H * 2)); CUDA_OK(cudaMalloc(&do1, (size_t)T * H * 2));
        CUDA_OK(cudaMalloc(&dx, hx.size() * 2)); CUDA_OK(cudaMalloc(&dy, hy.size() * 2));
        CUDA_OK(cudaMalloc(&dcat, (size_t)T * 2 * H * 2));
        CUDA_OK(cudaMalloc(&dq0, q8_2h)); CUDA_OK(cudaMalloc(&dq1, q8_2h));
        CUDA_OK(cudaMemcpy(da, ha.data(), ha.size() * 4, cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(db, hb.data(), hb.size() * 4, cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(dz, ha.data(), ha.size() * 4, cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(dwl, hwl.data(), L * 2, cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(dwh, hwh.data(), H * 2, cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(dy, hy.data(), hy.size() * 2, cudaMemcpyHostToDevice));

        // 5a: add_rmsnorm vs add + rmsnorm (bit-exact BF16 + Q8_1!)
        nc_add_rmsnorm_f32_to_bf16(da, db, dwl, do1, T, L, eps, stream, dq1);
        nc_add_f32(da, db, (int64_t)T * L, stream);
        nc_rmsnorm_f32_to_bf16(da, dwl, do0, T, L, eps, stream, dq0);
        // 5b: bf16_to_f32 folded zero_buf
        nc_bf16_to_f32(do0, df, (int64_t)T * L, stream, nullptr, dz);
        CUDA_OK(cudaStreamSynchronize(stream));
        std::vector<uint16_t> ho0((size_t)T * L), ho1((size_t)T * L);
        std::vector<uint8_t> hq0(q8_l), hq1(q8_l);
        std::vector<float> hz((size_t)T * L);
        CUDA_OK(cudaMemcpy(ho0.data(), do0, ho0.size() * 2, cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemcpy(ho1.data(), do1, ho1.size() * 2, cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemcpy(hq0.data(), dq0, q8_l, cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemcpy(hq1.data(), dq1, q8_l, cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemcpy(hz.data(),  dz,  hz.size() * 4, cudaMemcpyDeviceToHost));
        if (std::memcmp(ho0.data(), ho1.data(), ho0.size() * 2) != 0 ||
            std::memcmp(hq0.data(), hq1.data(), q8_l) != 0) {
            std::printf("[FAIL] Phase5B nc_add_rmsnorm_f32_to_bf16 mismatch\n");
            return false;
        }
        for (float v : hz) if (v != 0.0f) { std::printf("[FAIL] Phase5B bf16_to_f32 zero_buf not zeroed\n"); return false; }

        // 5c: nc_rmsnorm_bf16 + nc_concat_bf16 Q8_1 epilogues
        const size_t q8_h = (size_t)T * nc_act_img_col_bytes(H);
        nc_rmsnorm_bf16(dx, dwh, do0, T, H, eps, stream, dq0);
        nc_quant_bf16_to_act_img(do0, dq1, T, H, stream);
        CUDA_OK(cudaStreamSynchronize(stream));
        std::vector<uint8_t> rh0(q8_h), rh1(q8_h);
        CUDA_OK(cudaMemcpy(rh0.data(), dq0, q8_h, cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemcpy(rh1.data(), dq1, q8_h, cudaMemcpyDeviceToHost));
        if (std::memcmp(rh0.data(), rh1.data(), q8_h) != 0) {
            std::printf("[FAIL] Phase5B nc_rmsnorm_bf16 Q8_1 epilogue mismatch\n");
            return false;
        }
        nc_concat_bf16(dx, dy, dcat, T, H, stream, dq0);
        nc_quant_bf16_to_act_img(dcat, dq1, T, 2 * H, stream);
        CUDA_OK(cudaStreamSynchronize(stream));
        std::vector<uint8_t> rc0(q8_2h), rc1(q8_2h);
        CUDA_OK(cudaMemcpy(rc0.data(), dq0, q8_2h, cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemcpy(rc1.data(), dq1, q8_2h, cudaMemcpyDeviceToHost));
        if (std::memcmp(rc0.data(), rc1.data(), q8_2h) != 0) {
            std::printf("[FAIL] Phase5B nc_concat_bf16 Q8_1 epilogue mismatch\n");
            return false;
        }
        cudaFree(da); cudaFree(db); cudaFree(dz); cudaFree(df);
        cudaFree(dwl); cudaFree(dwh); cudaFree(do0); cudaFree(do1);
        cudaFree(dx); cudaFree(dy); cudaFree(dcat); cudaFree(dq0); cudaFree(dq1);
    }

    cudaStreamDestroy(stream);
    std::printf("[PASS/CHECK] Phase 5B kernels (Batched GDP/DSA/MQA mixed-len + Shared-K MQ + NaN/tie-safe 12b Top-K + fusions): 0 diff\n");
    return true;
#undef CUDA_OK
}

static bool test_phase5c_idx_kv_q8() {
#define CUDA_OK(x) do { cudaError_t _e = (x); if (_e != cudaSuccess) { \
    std::printf("[FAIL] Phase5C CUDA err: %s\n", cudaGetErrorString(_e)); return false; } } while (0)
    std::mt19937 rng(50503);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
    cudaStream_t stream = nullptr;
    CUDA_OK(cudaStreamCreate(&stream));

    const int KV = 16384, IH = 4, ID = 128, TOPK = 2048, T = 64;
    const size_t scr_stride = nc_dsa_topk_scratch_row_u32(KV);
    std::vector<uint16_t> hq((size_t)T * IH * ID), hw((size_t)T * IH), hk((size_t)KV * ID);
    for (auto& x : hq) x = f32_to_bf16(dist(rng));
    for (auto& x : hw) x = f32_to_bf16(0.2f + std::abs(dist(rng)));
    for (auto& x : hk) x = f32_to_bf16(dist(rng));

    __nv_bfloat16 *dq = nullptr, *dw = nullptr, *dk_src = nullptr, *dk_bf16 = nullptr;
    int8_t* dk_q8 = nullptr;
    __half* dsc_q8 = nullptr;
    float *ds_bf = nullptr, *ds_q8 = nullptr, *ds_tc = nullptr;
    int32_t *dt_bf = nullptr, *dt_q8 = nullptr, *dt_tc = nullptr;
    uint32_t *dscr = nullptr;
    CUDA_OK(cudaMalloc(&dq, hq.size() * 2));
    CUDA_OK(cudaMalloc(&dw, hw.size() * 2));
    CUDA_OK(cudaMalloc(&dk_src, hk.size() * 2));
    CUDA_OK(cudaMalloc(&dk_bf16, hk.size() * 2));
    CUDA_OK(cudaMalloc(&dk_q8, (size_t)KV * ID));
    CUDA_OK(cudaMalloc(&dsc_q8, (size_t)KV * (ID / 32) * sizeof(__half)));
    CUDA_OK(cudaMalloc(&ds_bf, (size_t)T * KV * 4));
    CUDA_OK(cudaMalloc(&ds_q8, (size_t)T * KV * 4));
    CUDA_OK(cudaMalloc(&ds_tc, (size_t)T * KV * 4));
    CUDA_OK(cudaMalloc(&dt_bf, (size_t)T * TOPK * 4));
    CUDA_OK(cudaMalloc(&dt_q8, (size_t)T * TOPK * 4));
    CUDA_OK(cudaMalloc(&dt_tc, (size_t)T * TOPK * 4));
    CUDA_OK(cudaMalloc(&dscr, (size_t)4 * scr_stride * 4));
    CUDA_OK(cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(dk_src, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice));

    // Append full KV in BF16 and Q8_0
    nc_idx_k_cache_append(dk_src, dk_bf16, 0, KV, ID, stream, nullptr, NcIdxKvType::BF16);
    nc_idx_k_cache_append(dk_src, dk_q8,   0, KV, ID, stream, dsc_q8,  NcIdxKvType::Q8_0);

    // 1) B=1 decode Q8_0 vs BF16 (cosine & Top-2048 recall)
    nc_dsa_indexer_topk(dq, dw, dk_bf16, ds_bf, dt_bf, KV - 1, 1, IH, ID, TOPK, stream, dscr, false, scr_stride, nullptr, NcIdxKvType::BF16);
    nc_dsa_indexer_topk(dq, dw, dk_q8,   ds_q8, dt_q8, KV - 1, 1, IH, ID, TOPK, stream, dscr, false, scr_stride, dsc_q8,  NcIdxKvType::Q8_0);
    CUDA_OK(cudaStreamSynchronize(stream));
    std::vector<float> sbf(KV), sq8(KV);
    std::vector<int32_t> tbf(TOPK), tq8(TOPK);
    CUDA_OK(cudaMemcpy(sbf.data(), ds_bf, (size_t)KV * 4, cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(sq8.data(), ds_q8, (size_t)KV * 4, cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(tbf.data(), dt_bf, (size_t)TOPK * 4, cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(tq8.data(), dt_q8, (size_t)TOPK * 4, cudaMemcpyDeviceToHost));
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (int i = 0; i < KV; ++i) { dot += (double)sbf[i] * sq8[i]; na += (double)sbf[i] * sbf[i]; nb += (double)sq8[i] * sq8[i]; }
    const double cos_b1 = dot / (std::sqrt(na * nb) + 1e-12);
    std::vector<uint8_t> in_bf(KV, 0);
    for (int j : tbf) if (j >= 0 && j < KV) in_bf[(size_t)j] = 1;
    int hit_b1 = 0;
    for (int j : tq8) if (j >= 0 && j < KV && in_bf[(size_t)j]) hit_b1++;
    const double rec_b1 = 100.0 * (double)hit_b1 / (double)TOPK;
    if (cos_b1 < 0.9999 || rec_b1 < 98.5) {
        std::printf("[FAIL] Phase5C idx_kv Q8_0 B=1 cos=%.7f recall=%.2f%%\n", cos_b1, rec_b1);
        return false;
    }

    // 2) MTP T=4 shared-K MQ Q8_0 bit-exact vs 4 solo Q8_0 calls
    nc_dsa_indexer_topk(dq, dw, dk_q8, ds_q8, dt_q8, KV - 4, 4, IH, ID, TOPK, stream, dscr, false, scr_stride, dsc_q8, NcIdxKvType::Q8_0);
    CUDA_OK(cudaStreamSynchronize(stream));
    std::vector<float> smq((size_t)4 * KV);
    CUDA_OK(cudaMemcpy(smq.data(), ds_q8, smq.size() * 4, cudaMemcpyDeviceToHost));
    for (int t = 0; t < 4; ++t) {
        nc_dsa_indexer_topk(dq + (size_t)t * IH * ID, dw + (size_t)t * IH, dk_q8, ds_bf, dt_bf,
                            KV - 4 + t, 1, IH, ID, TOPK, stream, dscr, false, scr_stride, dsc_q8, NcIdxKvType::Q8_0);
        CUDA_OK(cudaStreamSynchronize(stream));
        const int nv = KV - 4 + t + 1;
        std::vector<float> ss(nv);
        CUDA_OK(cudaMemcpy(ss.data(), ds_bf, (size_t)nv * 4, cudaMemcpyDeviceToHost));
        for (int j = 0; j < nv; ++j) {
            if (smq[(size_t)t * KV + j] != ss[j]) {
                std::printf("[FAIL] Phase5C idx_kv Q8_0 MQ mismatch t=%d j=%d\n", t, j);
                return false;
            }
        }
    }

    // 3) B=4 batched Q8_0 append + scorer (unequal lengths) bit-exact vs solo Q8_0
    {
        const int B = 4, D = 256;
        const int pos_a[4] = {100, 4096, 8500, 12000};
        NcDsaBatchArgs a_bat{};
        __nv_bfloat16 *dkv = nullptr;
        CUDA_OK(cudaMalloc(&dkv, (size_t)B * D * 2));
        CUDA_OK(cudaMemset(dkv, 0, (size_t)B * D * 2));
        for (int b = 0; b < B; ++b) {
            a_bat.pos[b] = pos_a[b];
            CUDA_OK(cudaMalloc(&a_bat.k_cache[b], (size_t)(pos_a[b] + 1) * nc_kv_row_bytes(D, NcKvType::Q8_0)));
            CUDA_OK(cudaMalloc(&a_bat.v_cache[b], (size_t)(pos_a[b] + 1) * nc_kv_row_bytes(D, NcKvType::Q8_0)));
            CUDA_OK(cudaMalloc(&a_bat.idx_k_cache[b], (size_t)(pos_a[b] + 1) * ID));
            CUDA_OK(cudaMalloc(&a_bat.idx_k_scale[b], (size_t)(pos_a[b] + 1) * (ID / 32) * sizeof(__half)));
            CUDA_OK(cudaMemcpy(a_bat.idx_k_cache[b], dk_q8, (size_t)pos_a[b] * ID, cudaMemcpyDeviceToDevice));
            CUDA_OK(cudaMemcpy(a_bat.idx_k_scale[b], dsc_q8, (size_t)pos_a[b] * (ID / 32) * sizeof(__half), cudaMemcpyDeviceToDevice));
        }
        // Append row pos_a[b] from dk_src[b] using fused batch append and compare with dk_q8[b]
        nc_dsa_kv_idx_append_batch(dkv, dkv, dk_src, a_bat, B, D, ID, stream, NcKvType::Q8_0, NcIdxKvType::Q8_0);
        nc_dsa_indexer_topk_batch(dq, dw, a_bat, B, ds_q8, dt_q8, IH, ID, TOPK, stream, dscr, scr_stride, NcIdxKvType::Q8_0);
        CUDA_OK(cudaStreamSynchronize(stream));
        for (int b = 0; b < B; ++b) {
            std::vector<int8_t> r_bat(ID), r_ref(ID);
            std::vector<uint16_t> s_bat(ID / 32), s_ref(ID / 32);
            CUDA_OK(cudaMemcpy(r_bat.data(), static_cast<int8_t*>(a_bat.idx_k_cache[b]) + (size_t)pos_a[b] * ID, ID, cudaMemcpyDeviceToHost));
            CUDA_OK(cudaMemcpy(r_ref.data(), dk_q8 + (size_t)b * ID, ID, cudaMemcpyDeviceToHost));
            CUDA_OK(cudaMemcpy(s_bat.data(), a_bat.idx_k_scale[b] + (size_t)pos_a[b] * (ID / 32), (ID / 32) * 2, cudaMemcpyDeviceToHost));
            CUDA_OK(cudaMemcpy(s_ref.data(), dsc_q8 + (size_t)b * (ID / 32), (ID / 32) * 2, cudaMemcpyDeviceToHost));
            if (r_bat != r_ref || s_bat != s_ref) {
                std::printf("[FAIL] Phase5C batched idx_k Q8_0 append mismatch slot=%d\n", b);
                return false;
            }
            if (pos_a[b] + 1 > TOPK) {
                nc_dsa_indexer_topk(dq + (size_t)b * IH * ID, dw + (size_t)b * IH, a_bat.idx_k_cache[b],
                                    ds_bf, dt_bf, pos_a[b], 1, IH, ID, TOPK, stream, dscr, false, scr_stride,
                                    a_bat.idx_k_scale[b], NcIdxKvType::Q8_0);
                CUDA_OK(cudaStreamSynchronize(stream));
                std::vector<int32_t> tb0(TOPK), tb1(TOPK);
                CUDA_OK(cudaMemcpy(tb0.data(), dt_bf, (size_t)TOPK * 4, cudaMemcpyDeviceToHost));
                CUDA_OK(cudaMemcpy(tb1.data(), dt_q8 + (size_t)b * TOPK, (size_t)TOPK * 4, cudaMemcpyDeviceToHost));
                std::sort(tb0.begin(), tb0.end()); std::sort(tb1.begin(), tb1.end());
                if (tb0 != tb1) {
                    std::printf("[FAIL] Phase5C batched idx_k Q8_0 Top-K mismatch slot=%d\n", b);
                    return false;
                }
            }
            cudaFree(a_bat.k_cache[b]); cudaFree(a_bat.v_cache[b]);
            cudaFree(a_bat.idx_k_cache[b]); cudaFree(a_bat.idx_k_scale[b]);
        }
        cudaFree(dkv);
    }

    // 4) Prefill WMMA TC (T=64, KV=16384) Q8_0 vs BF16
    nc_dsa_indexer_topk(dq, dw, dk_bf16, ds_bf, dt_bf, KV - T, T, IH, ID, TOPK, stream, nullptr, true, 0, nullptr, NcIdxKvType::BF16);
    nc_dsa_indexer_topk(dq, dw, dk_q8,   ds_tc, dt_tc, KV - T, T, IH, ID, TOPK, stream, nullptr, true, 0, dsc_q8,  NcIdxKvType::Q8_0);
    CUDA_OK(cudaStreamSynchronize(stream));
    std::vector<float> sbf_t((size_t)T * KV), stc_t((size_t)T * KV);
    CUDA_OK(cudaMemcpy(sbf_t.data(), ds_bf, sbf_t.size() * 4, cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(stc_t.data(), ds_tc, stc_t.size() * 4, cudaMemcpyDeviceToHost));
    double min_tc_cos = 1.0;
    for (int t = 0; t < T; ++t) {
        const int nv = KV - T + t + 1;
        double d0 = 0.0, a0 = 0.0, b0 = 0.0;
        for (int j = 0; j < nv; ++j) {
            double u = sbf_t[(size_t)t * KV + j], v = stc_t[(size_t)t * KV + j];
            d0 += u * v; a0 += u * u; b0 += v * v;
        }
        double c = d0 / (std::sqrt(a0 * b0) + 1e-12);
        if (c < min_tc_cos) min_tc_cos = c;
    }
    if (min_tc_cos < 0.9999) {
        std::printf("[FAIL] Phase5C idx_kv Q8_0 WMMA TC min_cos=%.7f\n", min_tc_cos);
        return false;
    }

    cudaFree(dq); cudaFree(dw); cudaFree(dk_src); cudaFree(dk_bf16); cudaFree(dk_q8); cudaFree(dsc_q8);
    cudaFree(ds_bf); cudaFree(ds_q8); cudaFree(ds_tc); cudaFree(dt_bf); cudaFree(dt_q8); cudaFree(dt_tc); cudaFree(dscr);
    cudaStreamDestroy(stream);
    std::printf("[PASS/CHECK] Phase 5C Planar-Int8 idx_k_cache (B=1 cos=%.7f rec=%.2f%% | MQ/Batch 0-diff | TC T=64 min_cos=%.7f)\n",
                cos_b1, rec_b1, min_tc_cos);
    return true;
#undef CUDA_OK
}

static bool test_phase5d_vnni_panel_and_prefill_topk() {
#define CUDA_OK(x) do { cudaError_t _e = (x); if (_e != cudaSuccess) { \
    std::printf("[FAIL] Phase5D CUDA err: %s\n", cudaGetErrorString(_e)); return false; } } while (0)
    std::mt19937 rng(50504);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_int_distribution<int> exp_dist(121, 130);

    // 1) Panel-transposed 16x8 AVX-512 VNNI fused expert microkernel parity vs exact F32 reference (H=768, I=4096)
#if defined(NC_HAVE_AVX512_TU)
    if (nc_cpu_has_avx512_vnni()) {
        const int H = 768, I = 4096, n_tokens = 37;
        const size_t w1_ps = (size_t)H / 2, w1_ss = (size_t)H / 32;
        const size_t w2_ps = (size_t)I / 2, w2_ss = (size_t)I / 32;
        std::vector<uint8_t> w1p((size_t)I * w1_ps), w1s((size_t)I * w1_ss);
        std::vector<uint8_t> w2p((size_t)H * w2_ps), w2s((size_t)H * w2_ss);
        for (auto& b : w1p) b = (uint8_t)byte_dist(rng);
        for (auto& b : w1s) b = (uint8_t)exp_dist(rng);
        for (auto& b : w2p) b = (uint8_t)byte_dist(rng);
        for (auto& b : w2s) b = (uint8_t)exp_dist(rng);
        // Zero out a few scale blocks to verify w_live skipping + e==0 zero safety
        for (size_t i = 0; i < w1s.size(); i += 19) w1s[i] = 0;
        for (size_t i = 0; i < w2s.size(); i += 23) w2s[i] = 0;

        std::vector<float> lat((size_t)n_tokens * H);
        for (auto& x : lat) x = dist(rng);
        std::vector<NcCpuActQ8_1> xq8((size_t)n_tokens * (H / 32));
        for (int t = 0; t < n_tokens; ++t) {
            nc_quant_f32_to_q8_1_avx512_impl(lat.data() + (size_t)t * H, xq8.data() + (size_t)t * (H / 32), H);
        }
        std::vector<int> tids(n_tokens);
        std::vector<float> twts(n_tokens);
        for (int t = 0; t < n_tokens; ++t) { tids[t] = t; twts[t] = 0.3f + 0.02f * t; }

        // Exact F32 reference using mxfp4_dot_f32_avx2
        std::vector<float> ref((size_t)n_tokens * H, 0.0f);
        std::vector<float> inter(I);
        const float clamp_scale = 16.0f;
        for (int t = 0; t < n_tokens; ++t) {
            const float* xt = lat.data() + (size_t)t * H;
            for (int r = 0; r < I; ++r) {
                float v = mxfp4_dot_f32_avx2(w1p.data() + (size_t)r * w1_ps, w1s.data() + (size_t)r * w1_ss, xt, H);
                float c = (v > 0.0f) ? bf16_to_f32(f32_to_bf16(clamp_scale * std::tanh(v / clamp_scale))) : 0.0f;
                inter[r] = (c > 0.0f) ? bf16_to_f32(f32_to_bf16(c * c)) : 0.0f;
            }
            for (int r = 0; r < H; ++r) {
                float o = mxfp4_dot_f32_avx2(w2p.data() + (size_t)r * w2_ps, w2s.data() + (size_t)r * w2_ss, inter.data(), I);
                ref[(size_t)t * H + r] = o * twts[t];
            }
        }

        // New panel-transposed fused VNNI microkernel
        std::vector<float> got((size_t)n_tokens * H, 0.0f);
        std::vector<uint8_t> scratch(nc_mxfp4_expert_fused_scratch_bytes(H, I));
        nc_mxfp4_expert_fused_avx512_vnni_impl(
            w1p.data(), w1_ps, w1s.data(), w1_ss,
            w2p.data(), w2_ps, w2s.data(), w2_ss,
            xq8.data(), (size_t)(H / 32), tids.data(), twts.data(), n_tokens,
            H, I, clamp_scale, got.data(), scratch.data(), scratch.size());

        double dot = 0.0, na = 0.0, nb = 0.0;
        for (size_t i = 0; i < ref.size(); ++i) {
            dot += (double)ref[i] * got[i]; na += (double)ref[i] * ref[i]; nb += (double)got[i] * got[i];
        }
        const double cs = dot / (std::sqrt(na * nb) + 1e-12);
        if (cs < 0.999) {
            std::printf("[FAIL] Phase5D 16x8 panel VNNI expert cos=%.7f (H=%d I=%d cnt=%d)\n", cs, H, I, n_tokens);
            return false;
        }

        // Quick throughput measurement of 16x8 panel vs 1-expert work (single-thread GOPS)
        const auto bt0 = std::chrono::steady_clock::now();
        for (int it = 0; it < 20; ++it) {
            nc_mxfp4_expert_fused_avx512_vnni_impl(
                w1p.data(), w1_ps, w1s.data(), w1_ss,
                w2p.data(), w2_ps, w2s.data(), w2_ss,
                xq8.data(), (size_t)(H / 32), tids.data(), twts.data(), n_tokens,
                H, I, clamp_scale, got.data(), scratch.data(), scratch.size());
        }
        const double ms_1t = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - bt0).count() / 20.0;
        const double gops_1t = (4.0 * (double)n_tokens * H * I) / (ms_1t * 1e6);

        // 2) Vectorized AVX-512 tls_out_ reduction bit-exact vs scalar
        const int n_srcs = 22;
        const size_t n_el = 768 * 3 + 19; // intentionally non-multiple of 64 to test tail!
        std::vector<float> buf((size_t)n_srcs * n_el);
        for (auto& x : buf) x = dist(rng);
        std::vector<float> d_ref(n_el, 0.5f), d_got(n_el, 0.5f);
        for (int t = 0; t < n_srcs; ++t) {
            for (size_t i = 0; i < n_el; ++i) d_ref[i] += buf[(size_t)t * n_el + i];
        }
        nc_f32_reduce_add_avx512_impl(d_got.data(), buf.data(), n_el, n_srcs, n_el);
        if (std::memcmp(d_ref.data(), d_got.data(), n_el * sizeof(float)) != 0) {
            std::printf("[FAIL] Phase5D nc_f32_reduce_add_avx512_impl mismatch vs scalar\n");
            return false;
        }
        std::printf("[PASS/CHECK] Phase 5D AVX-512 16x8 panel VNNI (cnt=%d cos=%.7f 1T=%.2fms/%.1f GOPS) + reduce_add 0-diff\n",
                    n_tokens, cs, ms_1t, gops_1t);
    }
#endif

    // 3) 96-CU prefill 12-bit Top-K (T=32, KV=98304, 6 scratch slots) exact canonical-order parity vs k_dsa_radix_topk!
    {
        const int T = 32, KV = 98304, TOPK = 2048;
        const size_t scr_stride = nc_dsa_topk_scratch_row_u32(KV);
        std::vector<float> hsc((size_t)T * KV);
        for (auto& x : hsc) x = dist(rng) * 5.0f;
        float* d_sc = nullptr;
        int32_t *d_r = nullptr, *d_p = nullptr;
        uint32_t* d_scr = nullptr;
        cudaStream_t stream = nullptr;
        CUDA_OK(cudaStreamCreate(&stream));
        CUDA_OK(cudaMalloc(&d_sc, hsc.size() * 4));
        CUDA_OK(cudaMalloc(&d_r, (size_t)T * TOPK * 4));
        CUDA_OK(cudaMalloc(&d_p, (size_t)T * TOPK * 4));
        CUDA_OK(cudaMalloc(&d_scr, (size_t)6 * scr_stride * 4));
        CUDA_OK(cudaMemcpy(d_sc, hsc.data(), hsc.size() * 4, cudaMemcpyHostToDevice));

        nc_dsa_topk_from_scores(d_sc, KV, d_r, KV - T, T, TOPK, stream, nullptr, 0, 0);
        nc_dsa_topk_from_scores(d_sc, KV, d_p, KV - T, T, TOPK, stream, d_scr, scr_stride, 6);
        CUDA_OK(cudaStreamSynchronize(stream));
        std::vector<int32_t> hr((size_t)T * TOPK), hp((size_t)T * TOPK);
        CUDA_OK(cudaMemcpy(hr.data(), d_r, hr.size() * 4, cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemcpy(hp.data(), d_p, hp.size() * 4, cudaMemcpyDeviceToHost));
        for (int t = 0; t < T; ++t) {
            const int32_t* a = hr.data() + (size_t)t * TOPK;
            const int32_t* b = hp.data() + (size_t)t * TOPK;
            for (int i = 0; i < TOPK; ++i) {
                if (a[i] != b[i] || (i > 0 && b[i] <= b[i - 1])) {
                    std::printf("[FAIL] Phase5D 96-CU prefill Top-K canonical mismatch at row t=%d i=%d (a=%d b=%d)\n", t, i, a[i], b[i]);
                    return false;
                }
            }
        }
        cudaFree(d_sc); cudaFree(d_r); cudaFree(d_p); cudaFree(d_scr);
        cudaStreamDestroy(stream);
        std::printf("[PASS/CHECK] Phase 5D 96-CU 12-bit prefill Top-K (T=32, KV=98304, 6 slots, canonical sorted): 0 mismatch\n");
    }
    return true;
#undef CUDA_OK
}

static bool test_phase5e_multislot_prefix_and_sampling() {
    // 1) Multi-slot independent NcPrefixKvTracker invalidation & cross-slot match logic
    struct MockCp {
        int pos = 0;
        int mtp_pos = 0;
        std::vector<int> tokens;
        std::vector<int> mtp_tokens;
    };
    NcPrefixKvTracker s0, s1;
    std::vector<MockCp> cp0, cp1;
    std::vector<int> shared_sys = {1, 17, 100, 101, 102, 103, 18};
    std::vector<int> req_a = shared_sys; req_a.insert(req_a.end(), {3, 200, 201, 4});
    std::vector<int> req_b = shared_sys; req_b.insert(req_b.end(), {3, 300, 301, 4});

    s0.on_trunk_write(0, req_a.data(), (int)req_a.size(), cp0);
    cp0.push_back(MockCp{(int)shared_sys.size(), 0, shared_sys, {}});
    cp0.push_back(MockCp{(int)req_a.size(), 0, req_a, {}});
    // Cloned prefix into s1 must leave s0's checkpoints untouched and validate s1 independently
    s1.on_trunk_write(0, shared_sys.data(), (int)shared_sys.size(), cp1);
    cp1.push_back(MockCp{(int)shared_sys.size(), 0, shared_sys, {}});
    s1.on_trunk_write((int)shared_sys.size(), req_b.data() + shared_sys.size(),
                      (int)(req_b.size() - shared_sys.size()), cp1);
    const int idx0 = s0.find_best_checkpoint_idx(req_b.data(), (int)req_b.size() - 1, false, cp0);
    const int idx1 = s1.find_best_checkpoint_idx(req_b.data(), (int)req_b.size() - 1, false, cp1);
    if (idx0 != 0 || cp0[(size_t)idx0].pos != (int)shared_sys.size() ||
        idx1 != 0 || cp1[(size_t)idx1].pos != (int)shared_sys.size()) {
        std::printf("[FAIL] Phase5E multi-slot prefix checkpoint match failed (idx0=%d idx1=%d)\n", idx0, idx1);
        return false;
    }

    // 2) Batched GPU Gumbel + argmax + filter kernel multi-row determinism with canary guard check (R4-02 fix!)
    const int B = 4, V = 4096;
    constexpr int kScratchPad = 32;
    constexpr int kGuardLen = 32;
    constexpr int kTotalSlots = B + kScratchPad + kGuardLen; // 68 slots: [0..3]=out, [4..35]=reduction scratch, [36..67]=canary
    std::mt19937 rng(55501);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    std::vector<float> h_logits((size_t)B * V);
    for (auto& x : h_logits) x = dist(rng);
    float* d_logits = nullptr;
    int32_t* d_ids = nullptr;
    float* d_vals = nullptr;
    int32_t* d_cand_cnt = nullptr;
    float* d_cand_val = nullptr;
    int32_t* d_cand_id = nullptr;
    cudaStream_t stream = nullptr;
    if (cudaStreamCreate(&stream) != cudaSuccess ||
        cudaMalloc(&d_logits, h_logits.size() * 4) != cudaSuccess ||
        cudaMalloc(&d_ids, (size_t)kTotalSlots * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&d_vals, (size_t)kTotalSlots * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_cand_cnt, (size_t)B * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&d_cand_val, (size_t)B * 1024u * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_cand_id, (size_t)B * 1088u * sizeof(int32_t)) != cudaSuccess) {
        std::printf("[FAIL] Phase5E CUDA alloc failed\n");
        return false;
    }
    std::vector<int32_t> init_ids(kTotalSlots, 0x5A5A5A5A);
    std::vector<float>   init_vals(kTotalSlots, -99999.0f);
    if (cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_ids, init_ids.data(), init_ids.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_vals, init_vals.data(), init_vals.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
        std::printf("[FAIL] Phase5E CUDA H2D failed\n");
        return false;
    }
    // Row 0 & 2 greedy, Row 1 & 3 Gumbel temp=0.8
    nc_argmax_f32(d_logits + (size_t)0 * V, V, d_ids + 0, d_vals + 0, stream);
    nc_sample_gumbel_f32(d_logits + (size_t)1 * V, V, 0.8f, 0.05f, 111ULL, d_ids + 1, d_vals + 1, stream);
    nc_argmax_f32(d_logits + (size_t)2 * V, V, d_ids + 2, d_vals + 2, stream);
    nc_sample_gumbel_f32(d_logits + (size_t)3 * V, V, 0.8f, 0.05f, 222ULL, d_ids + 3, d_vals + 3, stream);
    if (cudaGetLastError() != cudaSuccess || cudaStreamSynchronize(stream) != cudaSuccess) {
        std::printf("[FAIL] Phase5E GPU sampling kernel sync failed\n");
        return false;
    }
    std::vector<int32_t> chk_ids(kTotalSlots, 0);
    std::vector<float>   chk_vals(kTotalSlots, 0.0f);
    if (cudaMemcpy(chk_ids.data(), d_ids, chk_ids.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(chk_vals.data(), d_vals, chk_vals.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess) {
        std::printf("[FAIL] Phase5E CUDA D2H failed\n");
        return false;
    }
    for (int g = B + kScratchPad; g < kTotalSlots; ++g) {
        if (chk_ids[(size_t)g] != 0x5A5A5A5A || chk_vals[(size_t)g] != -99999.0f) {
            std::printf("[FAIL] Phase5E sampling guard canary corrupted at idx %d!\n", g);
            return false;
        }
    }
    for (int r : {0, 2}) {
        int ref = nc_argmax_logits(h_logits.data() + (size_t)r * V, V);
        if (chk_ids[(size_t)r] != ref) {
            std::printf("[FAIL] Phase5E batched mixed argmax mismatch row %d (%d != %d)\n", r, chk_ids[(size_t)r], ref);
            return false;
        }
    }
    for (int r : {1, 3}) {
        if (chk_ids[(size_t)r] < 0 || chk_ids[(size_t)r] >= V) {
            std::printf("[FAIL] Phase5E batched mixed gumbel out of range row %d (%d)\n", r, chk_ids[(size_t)r]);
            return false;
        }
    }
    // 3) Batched GPU filtered candidate extraction (4 rows in ONE stream sync, exact set match vs CPU)
    for (int r = 0; r < B; ++r) {
        nc_filter_logits_f32(d_logits + (size_t)r * V, V, 0.7f, 0.25f,
                             d_vals + r, d_cand_cnt + r,
                             d_cand_val + (size_t)r * 1024u,
                             d_cand_id + (size_t)r * 1088u, 1024, stream);
    }
    std::vector<int32_t> h_cnt(B, 0);
    std::vector<float>   h_cval((size_t)B * 1024u, 0.0f);
    std::vector<int32_t> h_cid((size_t)B * 1088u, 0);
    if (cudaMemcpyAsync(h_cnt.data(), d_cand_cnt, (size_t)B * 4, cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
        cudaMemcpyAsync(h_cval.data(), d_cand_val, h_cval.size() * 4, cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
        cudaMemcpyAsync(h_cid.data(), d_cand_id, h_cid.size() * 4, cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
        cudaStreamSynchronize(stream) != cudaSuccess) {
        std::printf("[FAIL] Phase5E batched filter D2H failed\n");
        return false;
    }
    for (int r = 0; r < B; ++r) {
        const float* row = h_logits.data() + (size_t)r * V;
        float mx = row[0];
        for (int i = 1; i < V; ++i) mx = std::max(mx, row[i]);
        const float cut = mx + 0.7f * std::log(0.25f);
        int ref_cnt = 0;
        for (int i = 0; i < V; ++i) if (row[i] >= cut) ++ref_cnt;
        if (h_cnt[(size_t)r] != ref_cnt) {
            std::printf("[FAIL] Phase5E batched filter count mismatch row %d (%d != %d)\n", r, h_cnt[(size_t)r], ref_cnt);
            return false;
        }
        const int chk = std::min(ref_cnt, 1024);
        for (int i = 0; i < chk; ++i) {
            int id = h_cid[(size_t)r * 1088u + i];
            float vl = h_cval[(size_t)r * 1024u + i];
            if (id < 0 || id >= V || std::fabs(vl - row[id]) > 1e-6f || vl < cut - 1e-5f) {
                std::printf("[FAIL] Phase5E batched filter bad cand row %d idx %d (id=%d val=%g)\n", r, i, id, vl);
                return false;
            }
        }
    }
    cudaFree(d_logits); cudaFree(d_ids); cudaFree(d_vals);
    cudaFree(d_cand_cnt); cudaFree(d_cand_val); cudaFree(d_cand_id);
    cudaStreamDestroy(stream);
    std::printf("[PASS/CHECK] Phase 5E+6C multi-slot prefix tracking + guard-checked batched GPU sampling/filter: PASS\n");
    return true;
}

static bool test_dsa_topk_zero_tie_edge_cases() {
    // Also tests odd max_kv=32769 (uint4 16-byte alignment across B=2 rows), non-zero heavy ties (all 1.0f),
    // and STRICT canonical ascending deterministic ordering WITHOUT std::sort(gpu_out) on BOTH kernels!
    const int KV = 32769; // odd -> exercises 16-byte row alignment rounding in nc_dsa_topk_scratch_row_u32!
    const int TOPK = 2048;
    const size_t scr_stride = nc_dsa_topk_scratch_row_u32(KV);
    if ((scr_stride & 3u) != 0u) {
        std::printf("[FAIL] nc_dsa_topk_scratch_row_u32(%d)=%zu is not 4-uint32 (16-byte) aligned!\n", KV, scr_stride);
        return false;
    }
    float* d_scores = nullptr;
    int32_t* d_topk = nullptr;
    uint32_t* d_scr = nullptr;
    cudaStream_t stream = nullptr;
    cudaStreamCreate(&stream);
    cudaMalloc(&d_scores, (size_t)2 * KV * sizeof(float));
    cudaMalloc(&d_topk, (size_t)2 * TOPK * sizeof(int32_t));
    cudaMalloc(&d_scr, (size_t)2 * scr_stride * sizeof(uint32_t));

    auto ord_key = [](float f) -> uint32_t {
        uint32_t u = 0;
        std::memcpy(&u, &f, 4);
        if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0u;
        if (u == 0x80000000u) u = 0u;
        return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
    };

    auto verify_case = [&](const char* name, const std::vector<float>& h_scores) -> bool {
        // Replicate into 2 rows so B=2 tests row 1's 16-byte uint4 scratch offset on odd KV=32769!
        cudaMemcpy(d_scores, h_scores.data(), (size_t)KV * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_scores + KV, h_scores.data(), (size_t)KV * sizeof(float), cudaMemcpyHostToDevice);

        std::vector<int32_t> ref(KV);
        for (int i = 0; i < KV; ++i) ref[i] = i;
        std::stable_sort(ref.begin(), ref.end(), [&](int a, int b) {
            return ord_key(h_scores[a]) > ord_key(h_scores[b]);
        });
        ref.resize(TOPK);
        std::sort(ref.begin(), ref.end()); // canonical ascending order expected DIRECTLY from GPU!

        // Check 1: parallel 12-bit 96-CU Top-K (T=2, pos_start=KV-2 -> row0=KV-1, row1=KV; test row1 == KV!)
        nc_dsa_topk_from_scores(d_scores, KV, d_topk, KV - 2, 2, TOPK, stream, d_scr, scr_stride, 2);
        std::vector<int32_t> gpu_par(TOPK, -1);
        cudaMemcpy(gpu_par.data(), d_topk + TOPK, (size_t)TOPK * sizeof(int32_t), cudaMemcpyDeviceToHost);
        // Check 2: single-block fallback k_dsa_radix_topk (scr == nullptr)
        nc_dsa_topk_from_scores(d_scores, KV, d_topk, KV - 1, 1, TOPK, stream, nullptr, 0, 0);
        std::vector<int32_t> gpu_fb(TOPK, -1);
        cudaMemcpy(gpu_fb.data(), d_topk, (size_t)TOPK * sizeof(int32_t), cudaMemcpyDeviceToHost);
        if (cudaGetLastError() != cudaSuccess || cudaStreamSynchronize(stream) != cudaSuccess) {
            std::printf("[FAIL] %s CUDA error\n", name);
            return false;
        }
        // STRICT order equality (NO std::sort on gpu_par or gpu_fb!)
        if (ref != gpu_par) {
            int first_diff = -1;
            for (int i = 0; i < TOPK; ++i) if (ref[i] != gpu_par[i]) { first_diff = i; break; }
            std::printf("[FAIL] %s parallel12 strict-order mismatch at idx %d: ref=%d gpu=%d\n",
                        name, first_diff, ref[first_diff], gpu_par[first_diff]);
            return false;
        }
        if (ref != gpu_fb) {
            int first_diff = -1;
            for (int i = 0; i < TOPK; ++i) if (ref[i] != gpu_fb[i]) { first_diff = i; break; }
            std::printf("[FAIL] %s fallback strict-order mismatch at idx %d: ref=%d gpu=%d\n",
                        name, first_diff, ref[first_diff], gpu_fb[first_diff]);
            return false;
        }
        return true;
    };

    bool ok = true;
    // Case 1: All +0.0f / -0.0f mixed
    {
        std::vector<float> s(KV, 0.0f);
        for (int i = 0; i < KV; i += 2) s[i] = -0.0f;
        ok &= verify_case("all_zero_pos_neg", s);
    }
    // Case 2: Negatives at front [0..4999], 100 positives, 5 positive subnormals, NaNs, zeros elsewhere
    {
        std::vector<float> s(KV, 0.0f);
        for (int i = 0; i < 5000; ++i) s[i] = -1.5f;
        for (int i = 0; i < 100; ++i) s[6000 + i * 200] = 0.25f + 0.01f * i;
        for (int i = 0; i < 5; ++i) {
            uint32_t sub = 1u + (uint32_t)(i * 10);
            std::memcpy(&s[7000 + i * 500], &sub, 4);
        }
        s[5000] = std::numeric_limits<float>::quiet_NaN();
        s[5001] = -0.0f;
        s[5002] = std::numeric_limits<float>::quiet_NaN();
        ok &= verify_case("neg_front_pos_subnormals_nan_zeros", s);
    }
    // Case 3: >2048 positive subnormals (exercises bound_bin==0x800 with n_cand > rem0!)
    {
        std::vector<float> s(KV, 0.0f);
        for (int i = 0; i < 3000; ++i) {
            uint32_t sub = 1u + (uint32_t)(i % 500);
            std::memcpy(&s[100 + i * 7], &sub, 4);
        }
        for (int i = 0; i < 50; ++i) s[20000 + i * 3] = 2.0f;
        ok &= verify_case("many_subnormals_n_cand_gt_rem0", s);
    }
    // Case 4: Non-zero heavy tie (all scores == 1.0f -> exercises barrier fix & canonical lowest-j tie-break!)
    {
        std::vector<float> s(KV, 1.0f);
        ok &= verify_case("all_one_heavy_tie", s);
    }
    // Case 5: Exact topk fit (2048 positives > 0, rest zeros -> exercises out_base == topk canonical sort!)
    {
        std::vector<float> s(KV, 0.0f);
        for (int i = 0; i < TOPK; ++i) s[KV - 1 - i * 3] = 1.0f + 0.001f * i;
        ok &= verify_case("exact_topk_no_ties_sort", s);
    }

    cudaFree(d_scores); cudaFree(d_topk); cudaFree(d_scr);
    cudaStreamDestroy(stream);
    if (ok) std::printf("[PASS/CHECK] DSA Top-K canonical ascending determinism + odd-KV(32769) + 0.0f/1.0f/subnormal parity: PASS\n");
    return ok;
}

static bool test_phase6_dirty_merge_and_http_parsers() {
    // 1) CPU dirty-bitmask sparse merge ON vs OFF parity (T=131 partial mask words, 48 distinct experts,
    //    untouched zero tokens, and repeated pool reuse verifying zero stale-data leakage!)
    const int T = 131, H = 768, I = 256, NE = 48;
    std::mt19937 rng(60601);
    std::uniform_real_distribution<float> fdist(-0.5f, 0.5f);
    std::vector<float> lat((size_t)T * H);
    for (auto& x : lat) x = fdist(rng);
    const size_t w1p_sz = (size_t)I * (H / 2), w1s_sz = (size_t)I * (H / 32);
    const size_t w2p_sz = (size_t)H * (I / 2), w2s_sz = (size_t)H * (I / 32);
    // Distinct weights per expert so thread ordering and dirty masks are truly exercised
    std::vector<uint8_t> w1p((size_t)NE * w1p_sz), w1s((size_t)NE * w1s_sz, 126);
    std::vector<uint8_t> w2p((size_t)NE * w2p_sz), w2s((size_t)NE * w2s_sz, 126);
    for (auto& b : w1p) b = (uint8_t)(rng() & 0xFFu);
    for (auto& b : w2p) b = (uint8_t)(rng() & 0xFFu);

    CpuMxfp4Pool pool(4);
    double max_diff = 0.0;
    for (int iter = 0; iter < 2; ++iter) {
        std::vector<CpuExpertGroup> grps(NE);
        std::vector<uint8_t> touched((size_t)T, 0);
        for (int e = 0; e < NE; ++e) {
            grps[e].fmt = ExpertFmt::MXFP4;
            grps[e].w1_packed = w1p.data() + (size_t)e * w1p_sz;
            grps[e].w1_scale  = w1s.data() + (size_t)e * w1s_sz;
            grps[e].w2_packed = w2p.data() + (size_t)e * w2p_sz;
            grps[e].w2_scale  = w2s.data() + (size_t)e * w2s_sz;
            grps[e].count = 3;
            for (int m = 0; m < 3; ++m) {
                // Deliberately leave tokens 0, 63, 64, 127, 130 untouched on iter 0 (and different set on iter 1)
                int tok = (e * 5 + m * 11 + iter * 17) % (T - 10) + 1;
                if (tok == 63 || tok == 64 || tok == 127) tok += 2;
                grps[e].token_idx[m] = tok;
                grps[e].weight[m] = 0.15f + 0.03f * (float)m;
                touched[(size_t)tok] = 1;
            }
        }
        std::vector<float> out_dirty((size_t)T * H, 0.0f);
        std::vector<float> out_dense((size_t)T * H, 0.0f);
        pool.set_dirty_merge_override(1);
        pool.run_groups(grps.data(), NE, lat.data(), out_dirty.data(), T, H, I, 16.0f);
        const bool dirty_active = pool.last_used_dirty_merge();
        pool.set_dirty_merge_override(0);
        pool.run_groups(grps.data(), NE, lat.data(), out_dense.data(), T, H, I, 16.0f);
        const bool dense_active = pool.last_used_dirty_merge();
        pool.set_dirty_merge_override(-1);
        if (nc_cpu_has_avx512_vnni() && (!dirty_active || dense_active)) {
            std::printf("[FAIL] Dirty-merge override did not toggle (dirty=%d dense=%d)\n", (int)dirty_active, (int)dense_active);
            return false;
        }
        for (int t = 0; t < T; ++t) {
            for (int h = 0; h < H; ++h) {
                const float vd = out_dirty[(size_t)t * H + h];
                const float vr = out_dense[(size_t)t * H + h];
                if (!touched[(size_t)t] && (vd != 0.0f || vr != 0.0f)) {
                    std::printf("[FAIL] Untouched token %d contaminated (iter=%d dirty=%g dense=%g)\n", t, iter, vd, vr);
                    return false;
                }
                max_diff = std::max(max_diff, (double)std::fabs(vd - vr));
            }
        }
    }
    if (max_diff > 1e-3) {
        std::printf("[FAIL] Phase6+7 dirty-bitmask CPU merge ON vs OFF max_diff=%.6g > 1e-3\n", max_diff);
        return false;
    }

    // 2) Gumbel open-interval endpoint check + disabled min_p=0 tail-mass check (Astra R5-06 & R5-07)
    {
        const uint32_t endpoints[] = {0u, 1u, 0x3FFFFFu, 0x7FFFFEu, 0x7FFFFFu, 0xFFFFFFFFu};
        for (uint32_t e : endpoints) {
            float u = nc_u23_to_open_u01(e);
            float g = -std::log(-std::log(u));
            if (!(u > 0.0f && u < 1.0f) || !std::isfinite(g)) {
                std::printf("[FAIL] Gumbel open-interval violation for bits=0x%x (u=%.9g g=%.9g)\n", e, u, g);
                return false;
            }
        }
        // Disabled min_p=0.0 on V=262144 (logit[0]=0, others=-14) must NOT silently truncate to cnt=1!
        const int V = 262144;
        std::vector<float> h_lg(V, -14.0f);
        h_lg[0] = 0.0f;
        float *d_lg = nullptr, *d_mv = nullptr, *d_cv = nullptr;
        int32_t *d_cc = nullptr, *d_ci = nullptr;
        cudaStream_t st = nullptr;
        if (cudaStreamCreate(&st) != cudaSuccess ||
            cudaMalloc(&d_lg, (size_t)V * 4) != cudaSuccess ||
            cudaMalloc(&d_mv, 64 * 4) != cudaSuccess ||
            cudaMalloc(&d_cc, 4) != cudaSuccess ||
            cudaMalloc(&d_cv, 1024 * 4) != cudaSuccess ||
            cudaMalloc(&d_ci, 1088 * 4) != cudaSuccess) {
            std::printf("[FAIL] min_p=0 CUDA alloc failed\n");
            return false;
        }
        cudaMemcpy(d_lg, h_lg.data(), (size_t)V * 4, cudaMemcpyHostToDevice);
        nc_filter_logits_f32(d_lg, V, 1.0f, 0.0f, d_mv, d_cc, d_cv, d_ci, 1024, st);
        int32_t cnt = 0;
        cudaMemcpyAsync(&cnt, d_cc, 4, cudaMemcpyDeviceToHost, st);
        cudaStreamSynchronize(st);
        cudaFree(d_lg); cudaFree(d_mv); cudaFree(d_cc); cudaFree(d_cv); cudaFree(d_ci);
        cudaStreamDestroy(st);
        if (cnt != V) {
            std::printf("[FAIL] min_p=0 GPU filter truncated vocab (got cnt=%d, expect=%d)\n", cnt, V);
            return false;
        }
    }

    // 3) O(N) Incremental ChunkedDecoder + strict RFC 8259 JSON + mid-stream UTF-8 + Host/Origin loopback checks
    using namespace strata::nemochonk::http_detail;
    const std::string tricky = "hello\r\n0\r\n\r\nworld";
    char hdr_buf[32];
    std::snprintf(hdr_buf, sizeof(hdr_buf), "%zx\r\n", tricky.size());
    std::string raw_chunked = std::string(hdr_buf) + tricky + "\r\n0\r\n\r\n";
    // Feed 1 byte at a time to stress state transitions
    {
        ChunkedDecoder dec;
        ChunkedStatus st = ChunkedStatus::Incomplete;
        for (size_t i = 0; i < raw_chunked.size(); ++i) {
            st = dec.feed(&raw_chunked[i], 1);
            if (i + 1 < raw_chunked.size() && st != ChunkedStatus::Incomplete) {
                std::printf("[FAIL] ChunkedDecoder terminated early at byte %zu\n", i);
                return false;
            }
        }
        if (st != ChunkedStatus::Complete || dec.out != tricky) {
            std::printf("[FAIL] Incremental ChunkedDecoder mismatch\n");
            return false;
        }
    }
    std::string decoded;
    if (decode_chunked_body_checked("xyz\r\nhello\r\n0\r\n\r\n", decoded) != ChunkedStatus::Error) {
        std::printf("[FAIL] HTTP chunked decoder accepted malformed hex size\n");
        return false;
    }
    if (decode_chunked_body_checked("5\r\nhelloXX0\r\n\r\n", decoded) != ChunkedStatus::Error) {
        std::printf("[FAIL] HTTP chunked decoder accepted missing CRLF after chunk\n");
        return false;
    }
    if (decode_chunked_body_checked("4000001\r\n", decoded) != ChunkedStatus::TooLarge) {
        std::printf("[FAIL] HTTP chunked decoder did not return TooLarge (413) for >64MiB chunk\n");
        return false;
    }
    // Strict JSON checks: trailing garbage, non-finite/hex/leading-zero numbers, raw control char, unknown escape
    {
        const char* bad_jsons[] = {
            "{\"a\":1e999}", "{\"a\":-nan}", "{\"a\":0x10}", "{\"a\":01}",
            "{\"a\":\"bad\\q\"}", "{\"a\":\"raw\x01ctrl\"}"
        };
        for (const char* bs : bad_jsons) {
            JVal jv;
            std::string s(bs);
            JParser p{s, 0};
            if (p.parse_value(jv)) {
                std::printf("[FAIL] Strict JSON parser accepted invalid input: %s\n", bs);
                return false;
            }
        }
        JVal jv;
        std::string s = "{\"a\":1} trailing";
        JParser p{s, 0};
        bool ok_v = p.parse_value(jv);
        p.skip_ws();
        if (!ok_v || p.pos == s.size()) {
            std::printf("[FAIL] JSON parser failed to detect trailing garbage\n");
            return false;
        }
    }
    // Unpaired UTF-16 high surrogate followed by \u0041 must emit U+FFFD + 'A', NOT drop 'A'
    {
        JVal jv;
        std::string s = "\"\\uD800\\u0041\"";
        JParser p{s, 0};
        if (!p.parse_value(jv) || jv.type != JVal::Str || jv.s != "\xEF\xBF\xBD" "A") {
            std::printf("[FAIL] JSON unpaired high surrogate mishandled (got len=%zu)\n", jv.s.size());
            return false;
        }
    }
    // Mid-stream interior invalid UTF-8 + held-back trailing incomplete multibyte sequence
    {
        std::string pend = std::string("A\xFF" "B\xE2\x82");
        std::string ready = flush_complete_utf8(pend);
        if (ready != "A\xEF\xBF\xBD" "B" || pend != "\xE2\x82") {
            std::printf("[FAIL] flush_complete_utf8 failed interior sanitize / tail holdback\n");
            return false;
        }
        if (sanitize_utf8_final(pend) != "\xEF\xBF\xBD\xEF\xBF\xBD") {
            std::printf("[FAIL] sanitize_utf8_final failed on truncated multibyte tail\n");
            return false;
        }
    }
    // Loopback Origin + Host validation
    {
        std::string c_rem = build_cors_headers(true, "https://evil.example");
        std::string c_loc = build_cors_headers(true, "http://localhost:3000");
        if (c_rem.find("Access-Control-Allow-Origin") != std::string::npos ||
            c_loc.find("Access-Control-Allow-Origin: http://localhost:3000") == std::string::npos ||
            c_loc.find("*") != std::string::npos ||
            !is_loopback_origin("tauri://localhost") ||
            !is_loopback_host("127.0.0.1:8080") || !is_loopback_host("localhost") ||
            !is_loopback_host("[::1]:18089") || is_loopback_host("evil.example:8080") ||
            is_loopback_host("127.0.0.1.evil.com")) {
            std::printf("[FAIL] Loopback Origin/Host/CORS policy regression\n");
            return false;
        }
    }
    std::printf("[PASS/CHECK] Phase 6+7 dirty-merge ON/OFF (T=131, max_diff=%.2e) + Gumbel/min_p=0 + O(N) chunked/JSON/UTF-8/Host: PASS\n", max_diff);
    return true;
}

static void bench_512k_dsa_indexer() {
    const int IH = 4, ID = 128, TOPK = 2048;
    const int MAX_KV = 524288;
    std::mt19937 rng(7771);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    std::vector<uint16_t> hq(IH * ID), hw(IH);
    for (auto& x : hq) x = f32_to_bf16(dist(rng));
    for (auto& x : hw) x = f32_to_bf16(0.2f + std::abs(dist(rng)));
    std::vector<uint16_t> hk_bf16((size_t)MAX_KV * ID);
    std::vector<int8_t>   hk_q8((size_t)MAX_KV * ID);
    std::vector<uint16_t> hsc_q8((size_t)MAX_KV * (ID / 32));
    for (int j = 0; j < MAX_KV; ++j) {
        // Make half the keys negatively correlated so ~50-80% of scores are 0.0f (realistic ReLU sparsity!)
        const float sgn = (j % 5 == 0) ? 1.0f : -1.0f;
        for (int b = 0; b < ID / 32; ++b) {
            float vals[32], amax = 0.0f;
            for (int i = 0; i < 32; ++i) {
                float v = sgn * std::abs(dist(rng));
                vals[i] = v;
                amax = std::max(amax, std::abs(v));
                hk_bf16[(size_t)j * ID + b * 32 + i] = f32_to_bf16(v);
            }
            float sc = amax / 127.0f;
            float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            hsc_q8[(size_t)j * (ID / 32) + b] = __half_as_ushort(__float2half(sc));
            for (int i = 0; i < 32; ++i) {
                hk_q8[(size_t)j * ID + b * 32 + i] = (int8_t)std::max(-127, std::min(127, (int)std::lrintf(vals[i] * inv)));
            }
        }
    }
    __nv_bfloat16 *dq = nullptr, *dw = nullptr, *dk_bf = nullptr;
    int8_t* dk_q8 = nullptr;
    __half* dsc_q8 = nullptr;
    float* d_scores = nullptr;
    int32_t* d_topk = nullptr;
    uint32_t* d_scr = nullptr;
    const size_t scr_stride = nc_dsa_topk_scratch_row_u32(MAX_KV);
    cudaStream_t stream = nullptr;
    cudaStreamCreate(&stream);
    cudaMalloc(&dq, hq.size() * 2);
    cudaMalloc(&dw, hw.size() * 2);
    cudaMalloc(&dk_bf, hk_bf16.size() * 2);
    cudaMalloc(&dk_q8, hk_q8.size());
    cudaMalloc(&dsc_q8, hsc_q8.size() * 2);
    cudaMalloc(&d_scores, (size_t)MAX_KV * 4);
    cudaMalloc(&d_topk, (size_t)TOPK * 4);
    cudaMalloc(&d_scr, scr_stride * 4);
    cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dk_bf, hk_bf16.data(), hk_bf16.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dk_q8, hk_q8.data(), hk_q8.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dsc_q8, hsc_q8.data(), hsc_q8.size() * 2, cudaMemcpyHostToDevice);
    cudaEvent_t ea, eb;
    cudaEventCreate(&ea); cudaEventCreate(&eb);
    for (int kv : {32768, 131072, 262144, 524160}) {
        for (int is_q8 : {0, 1}) {
            auto run_once = [&]() {
                nc_dsa_indexer_topk(dq, dw, is_q8 ? (void*)dk_q8 : (void*)dk_bf, d_scores, d_topk,
                                    kv - 1, 1, IH, ID, TOPK, stream, d_scr, false, scr_stride,
                                    is_q8 ? dsc_q8 : nullptr, is_q8 ? NcIdxKvType::Q8_0 : NcIdxKvType::BF16, 1);
            };
            for (int w = 0; w < 5; ++w) run_once();
            cudaStreamSynchronize(stream);
            cudaEventRecord(ea, stream);
            for (int r = 0; r < 20; ++r) run_once();
            cudaEventRecord(eb, stream);
            cudaStreamSynchronize(stream);
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, ea, eb);
            ms /= 20.0f;
            std::printf("[BENCH-512K-DSA] kv=%6d idx_kv=%s : %.3f ms/layer (8 layers = %.2f ms/tok)\n",
                        kv, is_q8 ? "q8_0" : "bf16", ms, ms * 8.0f);
        }
    }
    // Worst-case ReLU tie test: all scores == 0.0f -> bound_bin=0x800, n_cand=kv
    cudaMemsetAsync(d_scores, 0, (size_t)MAX_KV * 4, stream);
    for (int kv : {32768, 131072, 262144, 524160}) {
        auto run_tie = [&]() {
            nc_dsa_topk_from_scores(d_scores, kv, d_topk, kv - 1, 1, TOPK, stream, d_scr, scr_stride, 1);
        };
        for (int w = 0; w < 3; ++w) run_tie();
        cudaStreamSynchronize(stream);
        cudaEventRecord(ea, stream);
        for (int r = 0; r < 10; ++r) run_tie();
        cudaEventRecord(eb, stream);
        cudaStreamSynchronize(stream);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ea, eb);
        ms /= 10.0f;
        std::printf("[BENCH-512K-DSA] kv=%6d ALL-ZERO-TIE topk : %.3f ms/layer (8 layers = %.2f ms/tok)\n",
                    kv, ms, ms * 8.0f);
    }
    // Cold 8-layer rotation test (8 x 71.3 MB = 570 MB Q8_0 vs 8 x 134 MB = 1.07 GB BF16, exceeds 96 MB Infinity Cache!)
    {
        constexpr int NL = 8;
        void* dk_bf8[NL] = {};
        void* dk_q88[NL] = {};
        __half* dsc_q88[NL] = {};
        bool alloc_ok = true;
        for (int l = 0; l < NL; ++l) {
            if (cudaMalloc(&dk_bf8[l], hk_bf16.size() * 2) != cudaSuccess ||
                cudaMalloc(&dk_q88[l], hk_q8.size()) != cudaSuccess ||
                cudaMalloc(&dsc_q88[l], hsc_q8.size() * 2) != cudaSuccess) { alloc_ok = false; break; }
            cudaMemcpy(dk_bf8[l], hk_bf16.data(), hk_bf16.size() * 2, cudaMemcpyHostToDevice);
            cudaMemcpy(dk_q88[l], hk_q8.data(), hk_q8.size(), cudaMemcpyHostToDevice);
            cudaMemcpy(dsc_q88[l], hsc_q8.data(), hsc_q8.size() * 2, cudaMemcpyHostToDevice);
        }
        if (alloc_ok) {
            for (int kv : {262144, 524160}) {
                for (int is_q8 : {0, 1}) {
                    auto run8 = [&]() {
                        for (int l = 0; l < NL; ++l) {
                            nc_dsa_indexer_topk(dq, dw, is_q8 ? dk_q88[l] : dk_bf8[l], d_scores, d_topk,
                                                kv - 1, 1, IH, ID, TOPK, stream, d_scr, false, scr_stride,
                                                is_q8 ? dsc_q88[l] : nullptr, is_q8 ? NcIdxKvType::Q8_0 : NcIdxKvType::BF16, 1);
                        }
                    };
                    run8();
                    cudaStreamSynchronize(stream);
                    cudaEventRecord(ea, stream);
                    for (int r = 0; r < 5; ++r) run8();
                    cudaEventRecord(eb, stream);
                    cudaStreamSynchronize(stream);
                    float ms = 0.0f;
                    cudaEventElapsedTime(&ms, ea, eb);
                    ms /= 5.0f;
                    std::printf("[BENCH-512K-DSA-COLD8] kv=%6d idx_kv=%s : %.3f ms/layer (8 cold layers = %.2f ms/tok)\n",
                                kv, is_q8 ? "q8_0" : "bf16", ms / 8.0f, ms);
                }
            }
        }
        for (int l = 0; l < NL; ++l) {
            if (dk_bf8[l]) cudaFree(dk_bf8[l]);
            if (dk_q88[l]) cudaFree(dk_q88[l]);
            if (dsc_q88[l]) cudaFree(dsc_q88[l]);
        }
    }
    // Prefill T=32 Top-K A/B microbench with explicit force_mode (1=1blk32-1L vs 2=mini6-30L) + exact parity check!
    {
        float* d_sc32 = nullptr;
        int32_t *d_tk32_a = nullptr, *d_tk32_b = nullptr;
        uint32_t* d_scr6 = nullptr;
        if (cudaMalloc(&d_sc32, (size_t)32 * MAX_KV * 4) == cudaSuccess &&
            cudaMalloc(&d_tk32_a, (size_t)32 * TOPK * 4) == cudaSuccess &&
            cudaMalloc(&d_tk32_b, (size_t)32 * TOPK * 4) == cudaSuccess &&
            cudaMalloc(&d_scr6, (size_t)6 * scr_stride * 4) == cudaSuccess) {
            std::vector<int32_t> h_a((size_t)32 * TOPK), h_b((size_t)32 * TOPK);
            for (int is_zero : {0, 1}) {
                if (is_zero) {
                    cudaMemsetAsync(d_sc32, 0, (size_t)32 * MAX_KV * 4, stream);
                } else {
                    std::vector<float> row(MAX_KV, 0.0f);
                    for (int j = 0; j < MAX_KV; j += 5) row[j] = 0.1f + (float)(j % 997) * 0.001f;
                    for (int r = 0; r < 32; ++r) {
                        cudaMemcpy(d_sc32 + (size_t)r * MAX_KV, row.data(), (size_t)MAX_KV * 4, cudaMemcpyHostToDevice);
                    }
                }
                for (int kv : {32768, 49152, 65536, 81920, 98304, 131072, 262144, 524160}) {
                    float ms_pair[2] = {0.0f, 0.0f};
                    for (int mode : {0, 1}) { // 0 -> force_mode=1 (1blk32-1L), 1 -> force_mode=2 (mini6-30L)
                        int32_t* dst = mode ? d_tk32_b : d_tk32_a;
                        auto run32 = [&]() {
                            nc_dsa_topk_from_scores(d_sc32, kv, dst, kv - 32, 32, TOPK, stream,
                                                    d_scr6, scr_stride, 6, mode ? 2 : 1);
                        };
                        run32();
                        cudaStreamSynchronize(stream);
                        cudaEventRecord(ea, stream);
                        for (int r = 0; r < 5; ++r) run32();
                        cudaEventRecord(eb, stream);
                        cudaStreamSynchronize(stream);
                        cudaEventElapsedTime(&ms_pair[mode], ea, eb);
                        ms_pair[mode] /= 5.0f;
                    }
                    cudaMemcpy(h_a.data(), d_tk32_a, h_a.size() * 4, cudaMemcpyDeviceToHost);
                    cudaMemcpy(h_b.data(), d_tk32_b, h_b.size() * 4, cudaMemcpyDeviceToHost);
                    const bool exact_eq = (h_a == h_b);
                    std::printf("[BENCH-512K-PF-TOPK] kv=%6d %s | force=1blk32-1L: %.3fms vs force=mini6-30L: %.3fms (ratio=%.2fx) parity=%s\n",
                                kv, is_zero ? "ALL-ZERO" : "SPARSE20",
                                ms_pair[0], ms_pair[1], ms_pair[1] / std::max(ms_pair[0], 1e-6f),
                                exact_eq ? "EXACT" : "MISMATCH");
                }
            }
        }
        if (d_sc32) cudaFree(d_sc32);
        if (d_tk32_a) cudaFree(d_tk32_a);
        if (d_tk32_b) cudaFree(d_tk32_b);
        if (d_scr6) cudaFree(d_scr6);
    }
    cudaEventDestroy(ea); cudaEventDestroy(eb);
    cudaFree(dq); cudaFree(dw); cudaFree(dk_bf); cudaFree(dk_q8); cudaFree(dsc_q8);
    cudaFree(d_scores); cudaFree(d_topk); cudaFree(d_scr);
    cudaStreamDestroy(stream);
}

static bool test_phase8_kernels() {
    std::mt19937 rng(80808);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    bool ok = true;

    // 1) Masked nc_moe_router_topk (allowed_slots) + nc_mxfp4_experts_gpu_from_slots vs batched reference
    {
        const int E = 64, K = 10, L = 128, I = 128;
        const float rscale = 2.5f;
        std::vector<float> h_logits(E), h_bias(E);
        for (int i = 0; i < E; ++i) { h_logits[i] = dist(rng) * 3.0f; h_bias[i] = dist(rng) * 0.2f; }
        std::vector<int32_t> h_slots(E, -1);
        int n_res = 0;
        for (int e = 0; e < E; e += 3) h_slots[e] = n_res++; // 22 resident slots

        float *d_lg = nullptr, *d_bi = nullptr, *d_tw = nullptr;
        int32_t *d_ti = nullptr, *d_sl = nullptr;
        cudaMalloc(&d_lg, E * sizeof(float)); cudaMalloc(&d_bi, E * sizeof(float));
        cudaMalloc(&d_ti, K * sizeof(int32_t)); cudaMalloc(&d_tw, K * sizeof(float));
        cudaMalloc(&d_sl, E * sizeof(int32_t));
        cudaMemcpy(d_lg, h_logits.data(), E * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_bi, h_bias.data(), E * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_sl, h_slots.data(), E * sizeof(int32_t), cudaMemcpyHostToDevice);

        nc_moe_router_topk(d_lg, d_bi, d_ti, d_tw, 1, E, K, rscale, true, nullptr, d_sl);
        cudaDeviceSynchronize();
        std::vector<int32_t> out_ids(K);
        std::vector<float> out_wts(K);
        cudaMemcpy(out_ids.data(), d_ti, K * sizeof(int32_t), cudaMemcpyDeviceToHost);
        cudaMemcpy(out_wts.data(), d_tw, K * sizeof(float), cudaMemcpyDeviceToHost);

        int bad_mask = 0;
        float wsum = 0.0f;
        for (int k = 0; k < K; ++k) {
            if (out_ids[k] < 0 || out_ids[k] >= E || h_slots[out_ids[k]] < 0) bad_mask++;
            wsum += out_wts[k];
        }
        if (bad_mask != 0 || std::fabs(wsum - rscale) > 1e-4f) ok = false;

        // Build contiguous VRAM pool of n_res MXFP4 experts and compare from_slots vs batched
        const size_t w1_packed = (size_t)I * (L / 2);
        const size_t w1_scale  = (size_t)I * (L / 32);
        const size_t w2_packed = (size_t)L * (I / 2);
        const size_t w2_scale  = (size_t)L * (I / 32);
        const size_t stride = w1_packed + w1_scale + w2_packed + w2_scale;
        std::vector<uint8_t> h_pool((size_t)n_res * stride);
        std::uniform_int_distribution<int> bdist(0, 255);
        for (int s = 0; s < n_res; ++s) {
            uint8_t* base = h_pool.data() + (size_t)s * stride;
            for (size_t j = 0; j < w1_packed; ++j) base[j] = (uint8_t)bdist(rng);
            for (size_t j = 0; j < w1_scale; ++j) base[w1_packed + j] = (uint8_t)(123 + (j % 5));
            for (size_t j = 0; j < w2_packed; ++j) base[w1_packed + w1_scale + j] = (uint8_t)bdist(rng);
            for (size_t j = 0; j < w2_scale; ++j) base[w1_packed + w1_scale + w2_packed + j] = (uint8_t)(123 + (j % 5));
        }
        std::vector<uint16_t> h_lat(L);
        for (int i = 0; i < L; ++i) h_lat[i] = f32_to_bf16(dist(rng));

        uint8_t* d_pool = nullptr;
        __nv_bfloat16 *d_lat = nullptr, *d_inter = nullptr;
        float *d_acc_slot = nullptr, *d_acc_ref = nullptr;
        cudaMalloc(&d_pool, h_pool.size());
        cudaMalloc(&d_lat, (size_t)L * 2);
        cudaMalloc(&d_inter, (size_t)K * I * 2);
        cudaMalloc(&d_acc_slot, (size_t)L * 4);
        cudaMalloc(&d_acc_ref, (size_t)L * 4);
        cudaMemcpy(d_pool, h_pool.data(), h_pool.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(d_lat, h_lat.data(), (size_t)L * 2, cudaMemcpyHostToDevice);
        cudaMemset(d_acc_ref, 0, (size_t)L * 4);

        const size_t off_s1 = w1_packed;
        const size_t off_w2 = off_s1 + w1_scale;
        const size_t off_s2 = off_w2 + w2_packed;
        nc_mxfp4_experts_gpu_from_slots(d_lat, d_ti, d_tw, d_sl, d_pool, stride, off_s1, off_w2, off_s2,
                                        d_inter, d_acc_slot, K, E, L, I, 7.0f, nullptr);
        NcMxfp4BatchedArgs bargs{};
        for (int k = 0; k < K; ++k) {
            const uint8_t* db = d_pool + (size_t)h_slots[out_ids[k]] * stride;
            bargs.w1_ptrs[k] = db; bargs.s1_ptrs[k] = db + off_s1;
            bargs.w2_ptrs[k] = db + off_w2; bargs.s2_ptrs[k] = db + off_s2;
            bargs.tok_idx[k] = 0; bargs.weights[k] = out_wts[k];
        }
        nc_mxfp4_experts_gpu_batched_val(d_lat, bargs, d_inter, d_acc_ref, K, L, I, 7.0f, nullptr);
        cudaDeviceSynchronize();

        std::vector<float> a_slot(L), a_ref(L);
        cudaMemcpy(a_slot.data(), d_acc_slot, (size_t)L * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(a_ref.data(), d_acc_ref, (size_t)L * 4, cudaMemcpyDeviceToHost);
        float max_diff = 0.0f;
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (int i = 0; i < L; ++i) {
            max_diff = std::max(max_diff, std::fabs(a_slot[i] - a_ref[i]));
            dot += (double)a_slot[i] * (double)a_ref[i];
            na  += (double)a_slot[i] * (double)a_slot[i];
            nb  += (double)a_ref[i] * (double)a_ref[i];
        }
        const double cos_s = dot / (std::sqrt(na * nb) + 1e-12);
        if (cos_s < 0.999999 || max_diff > 1e-3f) ok = false;

        cudaFree(d_pool); cudaFree(d_lat); cudaFree(d_inter); cudaFree(d_acc_slot); cudaFree(d_acc_ref);
        cudaFree(d_lg); cudaFree(d_bi); cudaFree(d_ti); cudaFree(d_tw); cudaFree(d_sl);
        std::printf("[%s] Phase 8 masked router + GPU from_slots: bad_mask=%d wsum=%.4f cos=%.7f max_diff=%.2e\n",
                    (bad_mask == 0 && cos_s >= 0.999999 && max_diff <= 1e-3f) ? "PASS/CHECK" : "FAIL",
                    bad_mask, wsum, cos_s, max_diff);
    }

    // 2) Batched argmax (B=4 and B=8, V=262144) vs expected + sentinel guard (Phase 11: B=8 needs 33*8=264 <= 512)
    for (int B : {4, 8}) {
        const int V = 262144;
        constexpr int kBuf = 512;
        std::vector<float> h_lg((size_t)B * V);
        std::vector<int32_t> expected(B);
        for (int b = 0; b < B; ++b) {
            int win = (b * 65521 + 12345) % V;
            for (int v = 0; v < V; ++v) h_lg[(size_t)b * V + v] = -1.0f + 0.001f * (float)(v & 1023);
            h_lg[(size_t)b * V + win] = 42.5f + (float)b;
            expected[b] = win;
        }
        float *d_lg = nullptr, *d_val = nullptr;
        int32_t *d_id = nullptr;
        cudaMalloc(&d_lg, h_lg.size() * 4);
        cudaMalloc(&d_id, kBuf * sizeof(int32_t));
        cudaMalloc(&d_val, kBuf * sizeof(float));
        std::vector<int32_t> init_id(kBuf, 0x5A5A5A5A);
        std::vector<float>   init_val(kBuf, -777.0f);
        cudaMemcpy(d_id, init_id.data(), kBuf * sizeof(int32_t), cudaMemcpyHostToDevice);
        cudaMemcpy(d_val, init_val.data(), kBuf * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_lg, h_lg.data(), h_lg.size() * 4, cudaMemcpyHostToDevice);
        nc_argmax_f32_batched(d_lg, V, B, d_id, d_val, nullptr);
        cudaDeviceSynchronize();
        std::vector<int32_t> got_id(kBuf);
        std::vector<float>   got_val(kBuf);
        cudaMemcpy(got_id.data(), d_id, kBuf * sizeof(int32_t), cudaMemcpyDeviceToHost);
        cudaMemcpy(got_val.data(), d_val, kBuf * sizeof(float), cudaMemcpyDeviceToHost);
        int bad = 0, oob = 0;
        for (int b = 0; b < B; ++b) if (got_id[b] != expected[b]) bad++;
        for (int i = 33 * B; i < kBuf; ++i) {
            if (got_id[i] != 0x5A5A5A5A || got_val[i] != -777.0f) oob++;
        }
        if (bad != 0 || oob != 0) ok = false;
        cudaFree(d_lg); cudaFree(d_id); cudaFree(d_val);
        std::printf("[%s] Phase 8/11 nc_argmax_f32_batched (B=%d V=%d buf=%d): bad=%d oob=%d\n",
                    (bad == 0 && oob == 0) ? "PASS/CHECK" : "FAIL", B, V, kBuf, bad, oob);
    }

    // 3) Prefill MQA-16 (T=16 >= 8 -> exercises RDNA3 WMMA MQA FlashAttention on gfx1100!) BF16 + Q8_0 parity
    {
        const int T = 16, n_heads = 16, D = 256, kv_len = 512, pos_start = kv_len - T;
        std::vector<uint16_t> hq((size_t)T * n_heads * D);
        std::vector<uint16_t> hk((size_t)kv_len * D), hv((size_t)kv_len * D);
        for (auto& x : hq) x = f32_to_bf16(dist(rng));
        for (auto& x : hk) x = f32_to_bf16(dist(rng) * 0.5f);
        for (auto& x : hv) x = f32_to_bf16(dist(rng) * 0.5f);

        // CPU FP32 reference for BF16 KV
        std::vector<float> ref((size_t)T * n_heads * D, 0.0f);
        const float scale = 1.0f / 16.0f;
        for (int t = 0; t < T; ++t) {
            const int kl = pos_start + t + 1;
            for (int h = 0; h < n_heads; ++h) {
                std::vector<float> sc(kl);
                float mx = -1e30f;
                for (int j = 0; j < kl; ++j) {
                    float s = 0.0f;
                    for (int d = 0; d < D; ++d) {
                        s += bf16_to_f32(hq[((size_t)t * n_heads + h) * D + d]) * scale *
                             bf16_to_f32(hk[(size_t)j * D + d]);
                    }
                    sc[j] = s;
                    if (s > mx) mx = s;
                }
                float lsum = 0.0f;
                for (int j = 0; j < kl; ++j) { sc[j] = std::exp(sc[j] - mx); lsum += sc[j]; }
                for (int d = 0; d < D; ++d) {
                    float acc = 0.0f;
                    for (int j = 0; j < kl; ++j) acc += sc[j] * bf16_to_f32(hv[(size_t)j * D + d]);
                    ref[((size_t)t * n_heads + h) * D + d] = acc / lsum;
                }
            }
        }

        __nv_bfloat16 *dq = nullptr, *dk = nullptr, *dv = nullptr, *dout = nullptr;
        uint8_t *dk_q8 = nullptr, *dv_q8 = nullptr;
        float *dso = nullptr, *dsml = nullptr;
        const size_t q8_row = nc_kv_row_bytes(D, NcKvType::Q8_0);
        cudaMalloc(&dq, hq.size() * 2); cudaMalloc(&dk, hk.size() * 2);
        cudaMalloc(&dv, hv.size() * 2); cudaMalloc(&dout, hq.size() * 2);
        cudaMalloc(&dk_q8, (size_t)kv_len * q8_row); cudaMalloc(&dv_q8, (size_t)kv_len * q8_row);
        cudaMalloc(&dso, (size_t)T * n_heads * D * 4); cudaMalloc(&dsml, (size_t)T * n_heads * 2 * 4);
        cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dk, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dv, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice);
        nc_kv_cache_append(dk, dv, dk_q8, dv_q8, 0, kv_len, D, nullptr, NcKvType::Q8_0);

        auto eval_cos = [&](NcKvType kt, const void* kc, const void* vc) -> double {
            nc_mqa_attention(dq, kc, vc, nullptr, 2048, dout, dso, dsml, pos_start, T, n_heads, D, nullptr, nullptr, kt);
            cudaDeviceSynchronize();
            std::vector<uint16_t> gout(hq.size());
            cudaMemcpy(gout.data(), dout, gout.size() * 2, cudaMemcpyDeviceToHost);
            double dot = 0, na = 0, nb = 0;
            for (size_t i = 0; i < ref.size(); ++i) {
                double a = ref[i], b = bf16_to_f32(gout[i]);
                dot += a * b; na += a * a; nb += b * b;
            }
            return dot / (std::sqrt(na * nb) + 1e-12);
        };
        const double cos_bf = eval_cos(NcKvType::BF16, dk, dv);
        const double cos_q8 = eval_cos(NcKvType::Q8_0, dk_q8, dv_q8);
        if (cos_bf < 0.9998 || cos_q8 < 0.9995) ok = false;
        cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dout);
        cudaFree(dk_q8); cudaFree(dv_q8); cudaFree(dso); cudaFree(dsml);
        std::printf("[%s] Phase 8 MQA-16 Prefill WMMA (T=%d kv=%d): bf16_cos=%.7f q8_cos=%.7f\n",
                    (cos_bf >= 0.9998 && cos_q8 >= 0.9995) ? "PASS/CHECK" : "FAIL", T, kv_len, cos_bf, cos_q8);
    }

    // 4) Multimodal synthetic cache keys (>= 0x40000000) in NcPrefixKvTracker MTP sync
    {
        struct MiniCp {
            int pos = 0;
            int mtp_pos = 0;
            std::vector<int> tokens;
            std::vector<int> mtp_tokens;
        };
        NcPrefixKvTracker pkv;
        std::vector<MiniCp> cps;
        int toks[5] = {10, 20, 0x40000100, 0x40000101, 30};
        pkv.on_trunk_write(0, toks, 5, cps);
        pkv.on_mtp_write(0, toks + 1, 4, false, cps);
        MiniCp cp{5, 4, {10, 20, 0x40000100, 0x40000101, 30}, {20, 0x40000100, 0x40000101, 30}};
        cps.push_back(cp);
        const bool valid_before = pkv.checkpoint_valid(cps[0], true);
        int alt_img = 0x40000999;
        pkv.on_mtp_write(1, &alt_img, 1, false, cps);
        const bool inv_after = cps.empty();
        if (!valid_before || !inv_after) ok = false;
        std::printf("[%s] Phase 8 Multimodal MTP synthetic-key KV tracking: valid=%d invalidated=%d\n",
                    (valid_before && inv_after) ? "PASS/CHECK" : "FAIL", (int)valid_before, (int)inv_after);
    }

    // 5) Bounded MTP KV ring self-contained snapshot survives ring wrap & MTP overwrite, but still invalidates on trunk divergence
    {
        struct RingCp {
            int pos = 0;
            int mtp_pos = 0;
            int mtp_ring_rows = 0;
            std::vector<int> tokens;
            std::vector<int> mtp_tokens;
        };
        NcPrefixKvTracker pkv;
        std::vector<RingCp> cps;
        int toks[5] = {10, 20, 30, 40, 50};
        pkv.on_trunk_write(0, toks, 5, cps);
        RingCp cp{5, 4, 4, {10, 20, 30, 40, 50}, {}};
        cps.push_back(cp);
        pkv.on_mtp_ring_invalidate(cps);
        const bool survives_wrap = (cps.size() == 1 && cps[0].mtp_pos == 4 && pkv.checkpoint_valid(cps[0], true));
        int alt_mtp = 99;
        pkv.on_mtp_write(1, &alt_mtp, 1, false, cps);
        const bool survives_mtp_ow = (cps.size() == 1 && pkv.checkpoint_valid(cps[0], true));
        int alt_trunk = 777;
        pkv.on_trunk_write(2, &alt_trunk, 1, cps);
        const bool inv_on_trunk_div = cps.empty();
        const bool sub_ok = survives_wrap && survives_mtp_ow && inv_on_trunk_div;
        if (!sub_ok) ok = false;
        std::printf("[%s] Phase 9B Bounded MTP ring checkpoint preservation: wrap=%d mtp_ow=%d trunk_inv=%d\n",
                    sub_ok ? "PASS/CHECK" : "FAIL", (int)survives_wrap, (int)survives_mtp_ow, (int)inv_on_trunk_div);
    }

    return ok;
}

static bool test_phase9_kernels() {
    bool ok = true;
    std::mt19937 rng(90909);

    // 1) Sticky nc_kquant_linear scratch-overflow error propagation
    {
        nc_kquant_clear_error();
        NcLinearWeight W{};
        W.qtype = NcQuantType::Q8_0;
        W.N = 128;
        W.K = 256;
        W.raw = reinterpret_cast<uint8_t*>(0x1000);
        __nv_bfloat16* dummy_a = reinterpret_cast<__nv_bfloat16*>(0x2000);
        __nv_bfloat16* dummy_c = reinterpret_cast<__nv_bfloat16*>(0x3000);
        nc_kquant_linear(nullptr, dummy_a, nullptr, W, dummy_c, 16, dummy_a, nullptr, nullptr, 1);
        char ebuf[256] = {};
        const bool caught = nc_kquant_take_last_error(ebuf, sizeof(ebuf));
        const bool has_msg = caught && (std::strstr(ebuf, "undersized") != nullptr);
        const bool cleared = !nc_kquant_take_last_error(ebuf, sizeof(ebuf));
        const bool sub_ok = caught && has_msg && cleared;
        if (!sub_ok) ok = false;
        std::printf("[%s] Phase 9 sticky kquant scratch error: caught=%d msg_ok=%d cleared=%d\n",
                    sub_ok ? "PASS/CHECK" : "FAIL", (int)caught, (int)has_msg, (int)cleared);
    }

    // 2) Fixed-K pipelined planar Q8_0 (K in {768, 1536, 3072, 4096}, M=1..4) + zero-VRAM draft_vocab prefix slicing
    {
        const int Ks[4] = {768, 1536, 3072, 4096};
        bool fk_ok = true;
        float worst_diff = 0.0f;
        for (int ki = 0; ki < 4; ++ki) {
            const int K = Ks[ki];
            const int N = 1024;
            const int N_draft = 512;
            const int nb = K / 32;
            const size_t row_b = (size_t)nb * 34u;
            std::vector<uint8_t> h_raw((size_t)N * row_b);
            std::vector<uint8_t> h_planar((size_t)N * row_b);
            std::uniform_int_distribution<int> qd(-64, 64);
            for (int r = 0; r < N; ++r) {
                for (int b = 0; b < nb; ++b) {
                    uint8_t* blk = h_raw.data() + (size_t)r * row_b + (size_t)b * 34u;
                    __half dh = __float2half(0.01f * (float)(1 + ((r + b) & 7)));
                    std::memcpy(blk, &dh, 2);
                    for (int i = 0; i < 32; ++i) blk[2 + i] = (uint8_t)(int8_t)qd(rng);
                }
            }
            nc_repack_q8_0_to_planar_host(h_raw.data(), h_planar.data(), N, K);

            uint8_t* d_raw = nullptr;
            uint8_t* d_planar = nullptr;
            __nv_bfloat16* d_a = nullptr;
            uint8_t* d_act = nullptr;
            float* d_out_ref = nullptr;
            float* d_out_fk = nullptr;
            float* d_out_draft = nullptr;
            cudaMalloc(&d_raw, h_raw.size());
            cudaMalloc(&d_planar, h_planar.size());
            cudaMalloc(&d_a, (size_t)4 * K * sizeof(__nv_bfloat16));
            cudaMalloc(&d_act, (size_t)4 * nc_act_img_col_bytes(K));
            cudaMalloc(&d_out_ref, (size_t)4 * N * sizeof(float));
            cudaMalloc(&d_out_fk, (size_t)4 * N * sizeof(float));
            cudaMalloc(&d_out_draft, (size_t)N_draft * sizeof(float));

            std::vector<__nv_bfloat16> h_a((size_t)4 * K);
            std::uniform_real_distribution<float> af(-1.0f, 1.0f);
            for (auto& v : h_a) v = f32_to_bf16(af(rng));

            cudaMemcpy(d_raw, h_raw.data(), h_raw.size(), cudaMemcpyHostToDevice);
            cudaMemcpy(d_planar, h_planar.data(), h_planar.size(), cudaMemcpyHostToDevice);
            cudaMemcpy(d_a, h_a.data(), h_a.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);

            NcLinearWeight w_ref{}; w_ref.qtype = NcQuantType::Q8_0; w_ref.raw = d_raw; w_ref.N = N; w_ref.K = K; w_ref.planar_q8 = false;
            NcLinearWeight w_fk{};  w_fk.qtype = NcQuantType::Q8_0;  w_fk.raw = d_planar; w_fk.N = N; w_fk.K = K; w_fk.planar_q8 = true;
            NcLinearWeight w_dr = w_fk; w_dr.N = N_draft;

            for (int M : {1, 2, 3, 4}) {
                nc_kquant_linear_f32(nullptr, d_a, nullptr, w_ref, d_out_ref, M, nullptr, d_act, nullptr, 0);
                nc_kquant_linear_f32(nullptr, d_a, nullptr, w_fk,  d_out_fk,  M, nullptr, d_act, nullptr, 0);
                cudaDeviceSynchronize();
                std::vector<float> href((size_t)M * N), hfk((size_t)M * N);
                cudaMemcpy(href.data(), d_out_ref, href.size() * sizeof(float), cudaMemcpyDeviceToHost);
                cudaMemcpy(hfk.data(),  d_out_fk,  hfk.size() * sizeof(float),  cudaMemcpyDeviceToHost);
                for (size_t i = 0; i < href.size(); ++i) {
                    float d = std::fabs(href[i] - hfk[i]);
                    if (!std::isfinite(hfk[i]) || d > 1e-3f) fk_ok = false;
                    if (d > worst_diff) worst_diff = d;
                }
                if (M == 1) {
                    nc_kquant_linear_f32(nullptr, d_a, nullptr, w_dr, d_out_draft, 1, nullptr, d_act, nullptr, 0);
                    cudaDeviceSynchronize();
                    std::vector<float> hdr((size_t)N_draft);
                    cudaMemcpy(hdr.data(), d_out_draft, hdr.size() * sizeof(float), cudaMemcpyDeviceToHost);
                    for (int r = 0; r < N_draft; ++r) {
                        if (hdr[(size_t)r] != hfk[(size_t)r]) fk_ok = false;
                    }
                }
            }
            cudaFree(d_raw); cudaFree(d_planar); cudaFree(d_a); cudaFree(d_act);
            cudaFree(d_out_ref); cudaFree(d_out_fk); cudaFree(d_out_draft);
        }
        if (!fk_ok) ok = false;
        std::printf("[%s] Phase 9 Fixed-K planar Q8_0 (K=768..4096, M=1..4) + draft_vocab slice: worst_diff=%.6g\n",
                    fk_ok ? "PASS/CHECK" : "FAIL", worst_diff);
    }

    // 3) nc_sampling_dist_from_cands + partial_sort + nc_spec_verify_drafts_dist exact parity
    {
        const int V = 8192;
        std::vector<float> lg((size_t)V);
        std::normal_distribution<float> nd(0.0f, 2.5f);
        for (int i = 0; i < V; ++i) lg[(size_t)i] = nd(rng);
        lg[42] = 12.0f; lg[100] = 11.4f; lg[7] = 11.4f; // tie-break check

        bool samp_ok = true;
        const NcSamplingParams cases[2] = {
            {0.7f, 0.95f, 0.005f, 0},
            {0.8f, 0.90f, 0.0f,   20}
        };
        for (const auto& sp : cases) {
            NcSamplingDist d_full, d_cands;
            nc_sampling_dist(lg.data(), V, sp, d_full);
            float max_l = *std::max_element(lg.begin(), lg.end());
            const float eff_minp = (sp.min_p > 0.0f) ? sp.min_p : 1e-5f;
            const float cut = max_l + sp.temp * std::log(eff_minp);
            std::vector<std::pair<float, int>> cands;
            for (int i = 0; i < V; ++i) if (lg[(size_t)i] >= cut) cands.push_back({lg[(size_t)i], i});
            nc_sampling_dist_from_cands(cands, sp, d_cands);
            if (d_full.ids != d_cands.ids || d_full.w.size() != d_cands.w.size()) samp_ok = false;
            for (size_t i = 0; i < d_full.w.size() && i < d_cands.w.size(); ++i) {
                if (std::fabs(d_full.w[i] - d_cands.w[i]) > 1e-9) samp_ok = false;
            }
        }
        // Verify nc_spec_verify_drafts_dist matches nc_spec_verify_drafts identically
        std::vector<int> drafts = {42, 100};
        std::vector<int> out_a, out_b;
        std::mt19937_64 r1(123456ULL), r2(123456ULL);
        int acc_a = nc_spec_verify_drafts(drafts, V, cases[0], [&](int) { return lg.data(); }, r1, out_a);
        int acc_b = nc_spec_verify_drafts_dist(drafts, [&](int, NcSamplingDist& d) {
            nc_sampling_dist(lg.data(), V, cases[0], d);
            return true;
        }, r2, out_b);
        if (acc_a != acc_b || out_a != out_b) samp_ok = false;
        if (!samp_ok) ok = false;
        std::printf("[%s] Phase 9 GPU-filter sampling dist + partial_sort + spec_verify_dist parity\n",
                    samp_ok ? "PASS/CHECK" : "FAIL");
    }

    // 4) AVX-512 fused cnt=159 single-sweep + E8M0=255 -> 0.0f finite check
#if defined(__x86_64__) || defined(_M_X64)
    if (nc_cpu_has_avx512_vnni()) {
        const int H = 256, I = 256, cnt = 159;
        const size_t w1p = H / 2, w1s = H / 32, w2p = I / 2, w2s = I / 32;
        std::vector<uint8_t> wp1((size_t)I * w1p), ws1((size_t)I * w1s);
        std::vector<uint8_t> wp2((size_t)H * w2p), ws2((size_t)H * w2s);
        std::uniform_int_distribution<int> bd(0, 255);
        for (auto& b : wp1) b = (uint8_t)bd(rng);
        for (auto& b : wp2) b = (uint8_t)bd(rng);
        for (auto& s : ws1) s = (uint8_t)(124 + (bd(rng) & 3));
        for (auto& s : ws2) s = (uint8_t)(124 + (bd(rng) & 3));
        ws1[0] = 255u; // E8M0 0xFF must decode to 0.0f (zero NaN!)
        ws2[0] = 255u;

        std::vector<float> hx((size_t)cnt * H);
        std::uniform_real_distribution<float> xf(-0.5f, 0.5f);
        for (auto& v : hx) v = xf(rng);
        std::vector<NcCpuActQ8_1> xq((size_t)cnt * (H / 32));
        for (int t = 0; t < cnt; ++t) {
            nc_quant_f32_to_q8_1_avx512_impl(hx.data() + (size_t)t * H, xq.data() + (size_t)t * (H / 32), H);
        }
        std::vector<int> tids((size_t)cnt);
        std::vector<float> twts((size_t)cnt, 0.25f);
        for (int t = 0; t < cnt; ++t) tids[(size_t)t] = t;
        std::vector<float> out((size_t)cnt * H, 0.0f);
        std::vector<uint8_t> scratch(nc_mxfp4_expert_fused_scratch_bytes(H, I));
        nc_mxfp4_expert_fused_avx512_vnni_impl(
            wp1.data(), w1p, ws1.data(), w1s, wp2.data(), w2p, ws2.data(), w2s,
            xq.data(), (size_t)(H / 32), tids.data(), twts.data(), cnt, H, I, 16.0f,
            out.data(), scratch.data(), scratch.size());
        bool fin_ok = (nc_mxfp4_expert_fused_chunk_cap() >= 160);
        for (float v : out) if (!std::isfinite(v)) { fin_ok = false; break; }
        if (!fin_ok) ok = false;
        std::printf("[%s] Phase 9 AVX-512 fused cnt=159 single-sweep (cap=%d) + E8M0=255 finite check\n",
                    fin_ok ? "PASS/CHECK" : "FAIL", nc_mxfp4_expert_fused_chunk_cap());
    }
#endif

    return ok;
}

static bool test_phase9b1_kernels() {
    std::printf("\n--- Test: Phase 9B.1 kernels (nc_dsa_kv_copy_row, 32-row Top-K, waved MXFP4 inter_tok_base, dynamic split) ---\n");
    bool ok = true;
    std::mt19937 rng(98101);

    // 1) nc_dsa_kv_copy_row bit-exact across BF16, Q8_0, Q4_0 KV and BF16 / Q8_0 idx_k
    {
        const int head_dim = 256, idx_dim = 128, n_rows = 16;
        const int src_row = 12, dst_row = 3;
        const NcKvType kv_types[3] = {NcKvType::BF16, NcKvType::Q8_0, NcKvType::Q4_0};
        const NcIdxKvType idx_types[2] = {NcIdxKvType::BF16, NcIdxKvType::Q8_0};
        bool copy_ok = true;
        std::uniform_int_distribution<int> bd(0, 255);
        for (NcKvType kvt : kv_types) {
            for (NcIdxKvType ikt : idx_types) {
                const size_t kv_rb = nc_kv_row_bytes(head_dim, kvt);
                const size_t ik_rb = (ikt == NcIdxKvType::Q8_0) ? (size_t)idx_dim : ((size_t)idx_dim * 2u);
                const size_t sc_re = (ikt == NcIdxKvType::Q8_0) ? (size_t)(idx_dim / 32) : 0u;
                std::vector<uint8_t> hk((size_t)n_rows * kv_rb), hv((size_t)n_rows * kv_rb), hik((size_t)n_rows * ik_rb);
                std::vector<uint16_t> hsc((size_t)n_rows * std::max<size_t>(1u, sc_re));
                for (auto& b : hk)  b = (uint8_t)bd(rng);
                for (auto& b : hv)  b = (uint8_t)bd(rng);
                for (auto& b : hik) b = (uint8_t)bd(rng);
                for (auto& s : hsc) s = (uint16_t)(0x3800u + (bd(rng) & 0x3FFu));

                uint8_t *dk = nullptr, *dv = nullptr, *dik = nullptr;
                __half *dsc = nullptr;
                cudaMalloc(&dk, hk.size()); cudaMalloc(&dv, hv.size()); cudaMalloc(&dik, hik.size());
                cudaMemcpy(dk, hk.data(), hk.size(), cudaMemcpyHostToDevice);
                cudaMemcpy(dv, hv.data(), hv.size(), cudaMemcpyHostToDevice);
                cudaMemcpy(dik, hik.data(), hik.size(), cudaMemcpyHostToDevice);
                if (sc_re > 0) {
                    cudaMalloc(&dsc, hsc.size() * sizeof(__half));
                    cudaMemcpy(dsc, hsc.data(), hsc.size() * sizeof(__half), cudaMemcpyHostToDevice);
                }

                nc_dsa_kv_copy_row(dk, dv, dik, dsc, dst_row, src_row, head_dim, idx_dim, 0, kvt, ikt);
                cudaDeviceSynchronize();

                std::vector<uint8_t> ok_k(hk.size()), ok_v(hv.size()), ok_ik(hik.size());
                std::vector<uint16_t> ok_sc(hsc.size());
                cudaMemcpy(ok_k.data(), dk, hk.size(), cudaMemcpyDeviceToHost);
                cudaMemcpy(ok_v.data(), dv, hv.size(), cudaMemcpyDeviceToHost);
                cudaMemcpy(ok_ik.data(), dik, hik.size(), cudaMemcpyDeviceToHost);
                if (sc_re > 0) cudaMemcpy(ok_sc.data(), dsc, hsc.size() * sizeof(__half), cudaMemcpyDeviceToHost);

                std::vector<uint8_t> exp_k = hk, exp_v = hv, exp_ik = hik;
                std::vector<uint16_t> exp_sc = hsc;
                std::memcpy(exp_k.data() + (size_t)dst_row * kv_rb, hk.data() + (size_t)src_row * kv_rb, kv_rb);
                std::memcpy(exp_v.data() + (size_t)dst_row * kv_rb, hv.data() + (size_t)src_row * kv_rb, kv_rb);
                std::memcpy(exp_ik.data() + (size_t)dst_row * ik_rb, hik.data() + (size_t)src_row * ik_rb, ik_rb);
                if (sc_re > 0) {
                    std::memcpy(exp_sc.data() + (size_t)dst_row * sc_re, hsc.data() + (size_t)src_row * sc_re, sc_re * 2u);
                }
                if (ok_k != exp_k || ok_v != exp_v || ok_ik != exp_ik || (sc_re > 0 && ok_sc != exp_sc)) {
                    copy_ok = false;
                }
                cudaFree(dk); cudaFree(dv); cudaFree(dik);
                if (dsc) cudaFree(dsc);
            }
        }
        if (!copy_ok) ok = false;
        std::printf("[%s] Phase 9B.1 nc_dsa_kv_copy_row bit-exact (BF16/Q8_0/Q4_0 x BF16/Q8_0)\n",
                    copy_ok ? "PASS/CHECK" : "FAIL");
    }

    // 2) 32-row prefill nc_dsa_topk_from_scores (T=32, pos_start=98272, max_kv=98304, slots=32) vs force_mode=1
    {
        const int T = 32, topk = 2048, pos_start = 98272, max_kv = pos_start + T;
        const size_t stride = nc_dsa_topk_scratch_row_u32(max_kv);
        std::vector<float> h_scores((size_t)T * max_kv);
        std::uniform_real_distribution<float> sd(-2.0f, 8.0f);
        for (size_t i = 0; i < h_scores.size(); ++i) {
            float v = sd(rng);
            h_scores[i] = (v > 0.0f) ? v : 0.0f;
        }
        float* d_scores = nullptr;
        int32_t *d_ref = nullptr, *d_32 = nullptr;
        uint32_t* d_scr = nullptr;
        cudaMalloc(&d_scores, h_scores.size() * sizeof(float));
        cudaMalloc(&d_ref, (size_t)T * topk * sizeof(int32_t));
        cudaMalloc(&d_32,  (size_t)T * topk * sizeof(int32_t));
        cudaMalloc(&d_scr, (size_t)T * stride * sizeof(uint32_t));
        cudaMemcpy(d_scores, h_scores.data(), h_scores.size() * sizeof(float), cudaMemcpyHostToDevice);

        nc_dsa_topk_from_scores(d_scores, max_kv, d_ref, pos_start, T, topk, 0, nullptr, 0, 0, 1);
        nc_dsa_topk_from_scores(d_scores, max_kv, d_32,  pos_start, T, topk, 0, d_scr, stride, T, 2);
        cudaDeviceSynchronize();

        std::vector<int32_t> h_ref((size_t)T * topk), h_32((size_t)T * topk);
        cudaMemcpy(h_ref.data(), d_ref, h_ref.size() * sizeof(int32_t), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_32.data(),  d_32,  h_32.size()  * sizeof(int32_t), cudaMemcpyDeviceToHost);
        int mismatches = 0;
        for (size_t i = 0; i < h_ref.size(); ++i) {
            if (h_ref[i] != h_32[i]) ++mismatches;
        }
        const bool tk_ok = (mismatches == 0);
        if (!tk_ok) ok = false;
        std::printf("[%s] Phase 9B.1 32-row prefill DSA Top-K (T=32, kv=%d, mismatches=%d)\n",
                    tk_ok ? "PASS/CHECK" : "FAIL", max_kv, mismatches);
        cudaFree(d_scores); cudaFree(d_ref); cudaFree(d_32); cudaFree(d_scr);
    }

    // 3) Waved nc_mxfp4_experts_gpu_grouped (inter_tok_base > 0) vs single-wave (inter_tok_base == 0), both TC & scalar
    {
        const int T = 48, L = 128, I = 128, n_exps = 6;
        const size_t w1p_b = (size_t)I * (L / 2), w1s_b = (size_t)I * (L / 32);
        const size_t w2p_b = (size_t)L * (I / 2), w2s_b = (size_t)L * (I / 32);
        const size_t eb = w1p_b + w1s_b + w2p_b + w2s_b;
        std::vector<uint8_t> h_bank((size_t)n_exps * eb);
        std::uniform_int_distribution<int> bd(0, 255);
        for (int e = 0; e < n_exps; ++e) {
            uint8_t* p = h_bank.data() + (size_t)e * eb;
            for (size_t i = 0; i < eb; ++i) p[i] = (uint8_t)bd(rng);
            for (size_t i = 0; i < w1s_b; ++i) p[w1p_b + i] = (uint8_t)(124 + (bd(rng) & 3));
            for (size_t i = 0; i < w2s_b; ++i) p[w1p_b + w1s_b + w2p_b + i] = (uint8_t)(124 + (bd(rng) & 3));
        }
        std::vector<uint16_t> h_lat((size_t)T * L);
        std::uniform_real_distribution<float> xf(-0.5f, 0.5f);
        for (auto& v : h_lat) v = f32_to_bf16(xf(rng));

        uint8_t* d_bank = nullptr;
        __nv_bfloat16 *d_lat = nullptr, *d_inter_full = nullptr, *d_inter_small = nullptr;
        float *d_acc_ref = nullptr, *d_acc_wav = nullptr;
        cudaMalloc(&d_bank, h_bank.size());
        cudaMemcpy(d_bank, h_bank.data(), h_bank.size(), cudaMemcpyHostToDevice);
        cudaMalloc(&d_lat, h_lat.size() * 2);
        cudaMemcpy(d_lat, h_lat.data(), h_lat.size() * 2, cudaMemcpyHostToDevice);

        bool wave_ok = true;
        for (int tc_mode = 0; tc_mode < 2; ++tc_mode) {
            const bool use_tc = (tc_mode == 1);
            const int cnt = use_tc ? 20 : 6;
            std::vector<GpuExpertGroup> h_grps;
            std::vector<int32_t> h_toks;
            std::vector<float> h_wts;
            int off = 0;
            for (int e = 0; e < n_exps; ++e) {
                const uint8_t* b = d_bank + (size_t)e * eb;
                h_grps.push_back({b, b + w1p_b, b + w1p_b + w1s_b, b + w1p_b + w1s_b + w2p_b, off, cnt});
                for (int j = 0; j < cnt; ++j) {
                    h_toks.push_back((e * 11 + j * 3) % T);
                    h_wts.push_back(0.1f + 0.05f * (float)(j & 3));
                }
                off += cnt;
            }
            GpuExpertGroup* d_grps = nullptr;
            int32_t* d_toks = nullptr;
            float* d_wts = nullptr;
            cudaMalloc(&d_grps, h_grps.size() * sizeof(GpuExpertGroup));
            cudaMalloc(&d_toks, h_toks.size() * sizeof(int32_t));
            cudaMalloc(&d_wts,  h_wts.size() * sizeof(float));
            cudaMemcpy(d_grps, h_grps.data(), h_grps.size() * sizeof(GpuExpertGroup), cudaMemcpyHostToDevice);
            cudaMemcpy(d_toks, h_toks.data(), h_toks.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
            cudaMemcpy(d_wts,  h_wts.data(),  h_wts.size() * sizeof(float), cudaMemcpyHostToDevice);

            const int small_cap = cnt * 2;
            cudaMalloc(&d_inter_full,  (size_t)off * I * 2);
            cudaMalloc(&d_inter_small, (size_t)small_cap * I * 2);
            cudaMalloc(&d_acc_ref, (size_t)T * L * 4);
            cudaMalloc(&d_acc_wav, (size_t)T * L * 4);
            cudaMemset(d_acc_ref, 0, (size_t)T * L * 4);
            cudaMemset(d_acc_wav, 0, (size_t)T * L * 4);

            nc_mxfp4_experts_gpu_grouped(d_lat, d_grps, (int)h_grps.size(), d_toks, d_wts,
                                         d_inter_full, d_acc_ref, L, I, 16.0f, 0, use_tc, 0);
            for (int g0 = 0; g0 < (int)h_grps.size(); g0 += 2) {
                const int gc = std::min(2, (int)h_grps.size() - g0);
                nc_mxfp4_experts_gpu_grouped(d_lat, d_grps + g0, gc, d_toks, d_wts,
                                             d_inter_small, d_acc_wav, L, I, 16.0f, 0, use_tc, h_grps[(size_t)g0].tok_offset);
            }
            cudaDeviceSynchronize();

            std::vector<float> r_ref((size_t)T * L), r_wav((size_t)T * L);
            cudaMemcpy(r_ref.data(), d_acc_ref, r_ref.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(r_wav.data(), d_acc_wav, r_wav.size() * 4, cudaMemcpyDeviceToHost);
            double dot = 0.0, n0 = 0.0, n1 = 0.0, sum_sq_d = 0.0;
            float max_d = 0.0f, max_ref = 0.0f;
            for (size_t i = 0; i < r_ref.size(); ++i) {
                if (!std::isfinite(r_wav[i])) wave_ok = false;
                const double a = r_ref[i], b = r_wav[i];
                dot += a * b; n0 += a * a; n1 += b * b;
                sum_sq_d += (a - b) * (a - b);
                max_d = std::max(max_d, std::fabs(r_ref[i] - r_wav[i]));
                max_ref = std::max(max_ref, std::fabs(r_ref[i]));
            }
            const double cos_sim = (n0 > 0 && n1 > 0) ? (dot / std::sqrt(n0 * n1)) : 0.0;
            const double rel_l2  = (n0 > 0) ? std::sqrt(sum_sq_d / n0) : 0.0;
            if (cos_sim < 0.999999 || rel_l2 > 1e-5) wave_ok = false;
            std::printf("  [wave tc=%d] cos=%.7f rel_l2=%.3e max_abs=%.4g (max_ref=%.4g)\n",
                        tc_mode, cos_sim, rel_l2, max_d, max_ref);
            cudaFree(d_grps); cudaFree(d_toks); cudaFree(d_wts);
            cudaFree(d_inter_full); cudaFree(d_inter_small);
            cudaFree(d_acc_ref); cudaFree(d_acc_wav);
        }
        // Also verify exact 0.0f bit-identical output when tokens are disjoint across waves (no atomicAdd order variance)
        {
            const int cnt = 8, T_disj = n_exps * cnt;
            std::vector<uint16_t> h_lat_d((size_t)T_disj * L);
            for (auto& v : h_lat_d) v = f32_to_bf16(xf(rng));
            __nv_bfloat16* d_lat_d = nullptr;
            cudaMalloc(&d_lat_d, h_lat_d.size() * 2);
            cudaMemcpy(d_lat_d, h_lat_d.data(), h_lat_d.size() * 2, cudaMemcpyHostToDevice);
            std::vector<GpuExpertGroup> h_grps;
            std::vector<int32_t> h_toks;
            std::vector<float> h_wts;
            int off = 0;
            for (int e = 0; e < n_exps; ++e) {
                const uint8_t* b = d_bank + (size_t)e * eb;
                h_grps.push_back({b, b + w1p_b, b + w1p_b + w1s_b, b + w1p_b + w1s_b + w2p_b, off, cnt});
                for (int j = 0; j < cnt; ++j) {
                    h_toks.push_back(off + j); // strictly disjoint token per task!
                    h_wts.push_back(0.25f);
                }
                off += cnt;
            }
            GpuExpertGroup* d_grps = nullptr; int32_t* d_toks = nullptr; float* d_wts = nullptr;
            cudaMalloc(&d_grps, h_grps.size() * sizeof(GpuExpertGroup));
            cudaMalloc(&d_toks, h_toks.size() * sizeof(int32_t));
            cudaMalloc(&d_wts,  h_wts.size() * sizeof(float));
            cudaMemcpy(d_grps, h_grps.data(), h_grps.size() * sizeof(GpuExpertGroup), cudaMemcpyHostToDevice);
            cudaMemcpy(d_toks, h_toks.data(), h_toks.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
            cudaMemcpy(d_wts,  h_wts.data(),  h_wts.size() * sizeof(float), cudaMemcpyHostToDevice);
            cudaMalloc(&d_inter_full,  (size_t)off * I * 2);
            cudaMalloc(&d_inter_small, (size_t)(cnt * 2) * I * 2);
            cudaMalloc(&d_acc_ref, (size_t)T_disj * L * 4);
            cudaMalloc(&d_acc_wav, (size_t)T_disj * L * 4);
            for (int tc_mode = 0; tc_mode < 2; ++tc_mode) {
                cudaMemset(d_acc_ref, 0, (size_t)T_disj * L * 4);
                cudaMemset(d_acc_wav, 0, (size_t)T_disj * L * 4);
                nc_mxfp4_experts_gpu_grouped(d_lat_d, d_grps, (int)h_grps.size(), d_toks, d_wts,
                                             d_inter_full, d_acc_ref, L, I, 16.0f, 0, tc_mode == 1, 0);
                for (int g0 = 0; g0 < (int)h_grps.size(); g0 += 2) {
                    nc_mxfp4_experts_gpu_grouped(d_lat_d, d_grps + g0, 2, d_toks, d_wts,
                                                 d_inter_small, d_acc_wav, L, I, 16.0f, 0, tc_mode == 1, h_grps[(size_t)g0].tok_offset);
                }
                cudaDeviceSynchronize();
                std::vector<float> r_ref((size_t)T_disj * L), r_wav((size_t)T_disj * L);
                cudaMemcpy(r_ref.data(), d_acc_ref, r_ref.size() * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(r_wav.data(), d_acc_wav, r_wav.size() * 4, cudaMemcpyDeviceToHost);
                float max_d = 0.0f;
                for (size_t i = 0; i < r_ref.size(); ++i) max_d = std::max(max_d, std::fabs(r_ref[i] - r_wav[i]));
                if (max_d != 0.0f) wave_ok = false;
                std::printf("  [wave disjoint tc=%d] max_abs=%.4g\n", tc_mode, max_d);
            }
            cudaFree(d_lat_d); cudaFree(d_grps); cudaFree(d_toks); cudaFree(d_wts);
            cudaFree(d_inter_full); cudaFree(d_inter_small); cudaFree(d_acc_ref); cudaFree(d_acc_wav);
        }
        cudaFree(d_bank); cudaFree(d_lat);
        if (!wave_ok) ok = false;
        std::printf("[%s] Phase 9B.1 waved nc_mxfp4_experts_gpu_grouped (inter_tok_base, TC & scalar)\n",
                    wave_ok ? "PASS/CHECK" : "FAIL");
    }

    // 4) nc_plan_cold_expert_split makespan optimality, monotonicity, and min_gpu_toks guard
    {
        NcPrefillSplitParams sp{};
        sp.t_pcie_us = 145.0; sp.t_cpu_read_us = 52.0; sp.t_cpu_tok_us = 1.30; sp.t_gpu_tok_us = 0.30; sp.min_gpu_toks = 16;
        bool split_ok = true;
        std::vector<uint8_t> mask;
        if (nc_plan_cold_expert_split({}, sp, mask) != 0 || !mask.empty()) split_ok = false;
        if (nc_plan_cold_expert_split({1, 4, 8, 15, 12}, sp, mask) != 0) split_ok = false;
        std::vector<int> skew;
        for (int i = 0; i < 200; ++i) skew.push_back(2 + (i % 15));
        for (int i = 0; i < 100; ++i) skew.push_back(20 + i * 3);
        int ng = nc_plan_cold_expert_split(skew, sp, mask);
        if (ng <= 10 || ng >= 250) split_ok = false;
        int min_gpu_c = INT_MAX, max_cpu_c = -1;
        double cpu_t = 0.0, gpu_t = 0.0;
        for (size_t i = 0; i < skew.size(); ++i) {
            if (mask[i]) {
                min_gpu_c = std::min(min_gpu_c, skew[i]);
                gpu_t += sp.t_pcie_us + (double)skew[i] * sp.t_gpu_tok_us;
            } else {
                max_cpu_c = std::max(max_cpu_c, skew[i]);
                cpu_t += sp.t_cpu_read_us + (double)skew[i] * sp.t_cpu_tok_us;
            }
        }
        double all_cpu = 0.0;
        for (int c : skew) all_cpu += sp.t_cpu_read_us + (double)c * sp.t_cpu_tok_us;
        if (min_gpu_c < sp.min_gpu_toks || min_gpu_c < max_cpu_c || std::max(cpu_t, gpu_t) >= all_cpu * 0.75) {
            split_ok = false;
        }
        // Monotonicity with GPU headstart: large overlapped GPU mixer+shared+resident time reduces PCIe offload
        std::vector<uint8_t> mask_hs;
        int ng_hs = nc_plan_cold_expert_split(skew, sp, mask_hs, 22000.0);
        if (ng_hs >= ng) split_ok = false;
        if (!split_ok) ok = false;
        std::printf("[%s] Phase 9B.1 dynamic CPU/PCIe split (n_gpu=%d/300 -> hs22ms:%d/300, all_cpu=%.1fms -> max(cpu=%.1f,gpu=%.1f)ms)\n",
                    split_ok ? "PASS/CHECK" : "FAIL", ng, ng_hs, all_cpu / 1000.0, cpu_t / 1000.0, gpu_t / 1000.0);
    }

    return ok;
}

static bool test_phase9b2_mailbox() {
    bool ok = true;
    const int E = 32, K = 10, L = 768, I = 512;
    const int VRAM_SLOTS = 12;
    const float clamp_sc = 16.0f;
    const float eps = 1e-5f;
    const size_t w1p = (size_t)I * (L / 2);
    const size_t w1s = (size_t)I * (L / 32);
    const size_t w2p = (size_t)L * (I / 2);
    const size_t w2s = (size_t)L * (I / 32);
    const size_t eb_tot = w1p + w1s + w2p + w2s;
    const size_t off_s1 = w1p;
    const size_t off_w2 = off_s1 + w1s;
    const size_t off_s2 = off_w2 + w2p;

    auto host_relax = []() {
#if defined(_M_X64) || defined(__x86_64__) || defined(_M_IX86) || defined(__i386__)
        _mm_pause();
#else
        std::this_thread::yield();
#endif
    };
    auto host_sfence = []() {
#if defined(_M_X64) || defined(__x86_64__) || defined(_M_IX86) || defined(__i386__)
        _mm_sfence();
#else
        std::atomic_thread_fence(std::memory_order_seq_cst);
#endif
    };
    auto host_ld_acq = [](const volatile uint32_t* p) -> uint32_t {
#if defined(_MSC_VER) && !defined(__clang__)
        uint32_t v = *p; _ReadWriteBarrier(); return v;
#else
        return __atomic_load_n(const_cast<const uint32_t*>(p), __ATOMIC_ACQUIRE);
#endif
    };
    auto host_st_rel = [](volatile uint32_t* p, uint32_t v) {
#if defined(_MSC_VER) && !defined(__clang__)
        _ReadWriteBarrier(); *p = v;
#else
        __atomic_store_n(const_cast<uint32_t*>(p), v, __ATOMIC_RELEASE);
#endif
    };

    std::mt19937 rng(982026);
    std::uniform_real_distribution<float> fdist(-0.6f, 0.6f);

    std::vector<uint8_t> h_exps((size_t)E * eb_tot);
    for (int e = 0; e < E; ++e) {
        uint8_t* base = h_exps.data() + (size_t)e * eb_tot;
        for (size_t i = 0; i < w1p; ++i) base[i] = (uint8_t)(rng() & 0xFF);
        for (size_t i = 0; i < w1s; ++i) base[off_s1 + i] = (uint8_t)(122 + (rng() % 5));
        for (size_t i = 0; i < w2p; ++i) base[off_w2 + i] = (uint8_t)(rng() & 0xFF);
        for (size_t i = 0; i < w2s; ++i) base[off_s2 + i] = (uint8_t)(122 + (rng() % 5));
    }
    std::vector<uint16_t> h_norm_w(L);
    for (int i = 0; i < L; ++i) h_norm_w[i] = f32_to_bf16(0.75f + 0.5f * ((float)(i % 13) / 13.0f));

    std::vector<int32_t> h_e2s(E, -1);
    std::vector<uint8_t> h_pool((size_t)VRAM_SLOTS * eb_tot);
    for (int s = 0; s < VRAM_SLOTS; ++s) {
        const int e = s * 2; // even experts 0,2,...,22 in VRAM; odd + >=24 on CPU
        h_e2s[e] = s;
        std::memcpy(h_pool.data() + (size_t)s * eb_tot, h_exps.data() + (size_t)e * eb_tot, eb_tot);
    }

    cudaStream_t stream = nullptr;
    cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);

    uint8_t* d_pool = nullptr;
    int32_t* d_e2s = nullptr;
    __nv_bfloat16* d_norm_w = nullptr;
    __nv_bfloat16* d_lat_in = nullptr;
    float* d_lat_acc = nullptr;
    float* d_cpu_ref = nullptr;
    __nv_bfloat16* d_inter = nullptr;
    __nv_bfloat16* d_out_mb = nullptr;
    __nv_bfloat16* d_out_ref = nullptr;
    uint8_t* d_q8_mb = nullptr;
    uint8_t* d_q8_ref = nullptr;
    int32_t* d_tids = nullptr;
    float* d_twts = nullptr;
    GpuExpertGroup* d_hot_grps = nullptr;
    int32_t* d_hot_toks = nullptr;
    float* d_hot_wts = nullptr;
    int32_t* d_hot_ngrp = nullptr;
    int32_t* d_n_cold = nullptr;

    cudaMalloc(&d_pool, h_pool.size());
    cudaMalloc(&d_e2s, (size_t)E * sizeof(int32_t));
    cudaMalloc(&d_norm_w, (size_t)L * 2);
    cudaMalloc(&d_lat_in, (size_t)4 * L * 2);
    cudaMalloc(&d_lat_acc, (size_t)4 * L * sizeof(float));
    cudaMalloc(&d_cpu_ref, (size_t)4 * L * sizeof(float));
    cudaMalloc(&d_inter, (size_t)4 * K * I * 2);
    cudaMalloc(&d_out_mb, (size_t)4 * L * 2);
    cudaMalloc(&d_out_ref, (size_t)4 * L * 2);
    const size_t q8_bytes = (size_t)4 * nc_act_img_col_bytes(L);
    cudaMalloc(&d_q8_mb, q8_bytes);
    cudaMalloc(&d_q8_ref, q8_bytes);
    cudaMalloc(&d_tids, (size_t)4 * K * sizeof(int32_t));
    cudaMalloc(&d_twts, (size_t)4 * K * sizeof(float));
    cudaMalloc(&d_hot_grps, NcMailLayerReq::MAX_PAIRS * sizeof(GpuExpertGroup));
    cudaMalloc(&d_hot_toks, NcMailLayerReq::MAX_PAIRS * sizeof(int32_t));
    cudaMalloc(&d_hot_wts,  NcMailLayerReq::MAX_PAIRS * sizeof(float));
    cudaMalloc(&d_hot_ngrp, sizeof(int32_t));
    cudaMalloc(&d_n_cold,   sizeof(int32_t));

    cudaMemcpy(d_pool, h_pool.data(), h_pool.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_e2s, h_e2s.data(), (size_t)E * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_norm_w, h_norm_w.data(), (size_t)L * 2, cudaMemcpyHostToDevice);

    const int N_SLOTS = 8;
    NcMailLayerReq* h_req = nullptr;  NcMailLayerReq* d_req = nullptr;
    NcMailLayerResp* h_resp = nullptr; NcMailLayerResp* d_resp = nullptr;
    NcMailControl* h_ctrl = nullptr;   NcMailControl* d_ctrl = nullptr;
    cudaHostAlloc((void**)&h_req,  (size_t)N_SLOTS * sizeof(NcMailLayerReq),  cudaHostAllocPortable | cudaHostAllocMapped);
    cudaHostAlloc((void**)&h_resp, (size_t)N_SLOTS * sizeof(NcMailLayerResp), cudaHostAllocPortable | cudaHostAllocMapped);
    cudaHostAlloc((void**)&h_ctrl, sizeof(NcMailControl),                     cudaHostAllocPortable | cudaHostAllocMapped);
    cudaHostGetDevicePointer((void**)&d_req,  h_req,  0);
    cudaHostGetDevicePointer((void**)&d_resp, h_resp, 0);
    cudaHostGetDevicePointer((void**)&d_ctrl, h_ctrl, 0);
    std::memset(h_req,  0, (size_t)N_SLOTS * sizeof(NcMailLayerReq));
    std::memset(h_resp, 0, (size_t)N_SLOTS * sizeof(NcMailLayerResp));
    std::memset(h_ctrl, 0, sizeof(NcMailControl));

    CpuMxfp4Pool cpu_pool(4);

    // Subtest 1: T=1 mixed, T=4 mixed (with shared hot & cold experts), n_cold=0 all-hot, n_hot=0 all-cold, + Q8_1 epilogue parity
    auto run_parity_case = [&](const char* name, int T, const std::vector<int32_t>& tids,
                               const std::vector<float>& twts, uint32_t seq) -> bool {
        std::vector<uint16_t> h_lat_bf((size_t)T * L);
        std::vector<float> h_lat_f32((size_t)T * L);
        for (int i = 0; i < T * L; ++i) {
            h_lat_bf[i] = f32_to_bf16(fdist(rng));
            h_lat_f32[i] = bf16_to_f32(h_lat_bf[i]);
        }
        cudaMemcpy(d_lat_in, h_lat_bf.data(), (size_t)T * L * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_tids, tids.data(), (size_t)T * K * sizeof(int32_t), cudaMemcpyHostToDevice);
        cudaMemcpy(d_twts, twts.data(), (size_t)T * K * sizeof(float), cudaMemcpyHostToDevice);
        host_st_rel(&h_ctrl->abort_flag, 0u);
        host_st_rel(&h_ctrl->timed_out_layer, 0u);
        host_sfence();

        // Spawn single-layer service thread answering req[0] -> resp[0]
        std::atomic<bool> svc_err{false};
        std::thread svc([&]() {
            while ((int32_t)(host_ld_acq(&h_req[0].req_seq) - seq) < 0) {
                if (host_ld_acq(&h_ctrl->abort_flag) != 0u) { svc_err = true; return; }
                host_relax();
            }
            const int nc = h_req[0].n_cold;
            if (nc <= 0) return;
            CpuExpertGroup grps[NcMailLayerReq::MAX_PAIRS];
            int gexp[NcMailLayerReq::MAX_PAIRS];
            int ng = 0;
            for (int i = 0; i < nc; ++i) {
                const int e = h_req[0].cold_exp[i];
                const int tk = h_req[0].cold_tok[i];
                const float wt = h_req[0].cold_wt[i];
                int f = -1;
                for (int g = 0; g < ng; ++g) if (gexp[g] == e && grps[g].count < 8) { f = g; break; }
                if (f < 0) {
                    f = ng++;
                    gexp[f] = e;
                    grps[f] = CpuExpertGroup{};
                    const uint8_t* b = h_exps.data() + (size_t)e * eb_tot;
                    grps[f].fmt = ExpertFmt::MXFP4;
                    grps[f].w1_packed = b;
                    grps[f].w1_scale  = b + off_s1;
                    grps[f].w2_packed = b + off_w2;
                    grps[f].w2_scale  = b + off_s2;
                }
                grps[f].token_idx[grps[f].count] = tk;
                grps[f].weight[grps[f].count]    = wt;
                grps[f].count++;
            }
            std::vector<float> l_lat((size_t)T * L), l_out((size_t)T * L, 0.0f);
            std::memcpy(l_lat.data(), h_req[0].latent, (size_t)T * L * sizeof(float));
            cpu_pool.run_groups(grps, ng, l_lat.data(), l_out.data(), T, L, I, clamp_sc);
            std::memcpy(h_resp[0].cpu_out, l_out.data(), (size_t)T * L * sizeof(float));
            host_sfence();
            host_st_rel(&h_resp[0].resp_seq, seq);
            host_sfence();
        });

        nc_moe_mail_publish(d_tids, d_twts, d_e2s, d_pool, eb_tot, off_s1, off_w2, off_s2,
                            d_lat_in, d_lat_acc, d_hot_grps, d_hot_toks, d_hot_wts,
                            d_hot_ngrp, d_n_cold, d_req, T, E, K, L, seq, stream);
        nc_mxfp4_experts_gpu_grouped(d_lat_in, d_hot_grps, T * K, d_hot_toks, d_hot_wts,
                                     d_inter, d_lat_acc, L, I, clamp_sc, stream, false, 0, d_hot_ngrp);
        nc_moe_mb_wait_and_rmsnorm(d_lat_acc, d_n_cold, d_resp, d_ctrl, 0, seq, d_norm_w, d_out_mb,
                                   T, L, eps, stream, d_q8_mb, 1500000000ULL);
        cudaStreamSynchronize(stream);
        svc.join();

        // Compute clean host+GPU non-mailbox reference using ALL experts on CpuMxfp4Pool (exact F32 reference)
        // plus nc_add_rmsnorm_f32_to_bf16 for exact Q8_1 epilogue comparison!
        std::vector<float> ref_hot((size_t)T * L, 0.0f), ref_cold((size_t)T * L, 0.0f);
        std::vector<CpuExpertGroup> ref_hot_g, ref_cold_g;
        for (int t = 0; t < T; ++t) {
            for (int k = 0; k < K; ++k) {
                const int e = tids[(size_t)t * K + k];
                const float wt = twts[(size_t)t * K + k];
                CpuExpertGroup cg{};
                const uint8_t* b = h_exps.data() + (size_t)e * eb_tot;
                cg.fmt = ExpertFmt::MXFP4;
                cg.w1_packed = b; cg.w1_scale = b + off_s1;
                cg.w2_packed = b + off_w2; cg.w2_scale = b + off_s2;
                cg.count = 1; cg.token_idx[0] = t; cg.weight[0] = wt;
                if (h_e2s[e] >= 0) ref_hot_g.push_back(cg);
                else               ref_cold_g.push_back(cg);
            }
        }
        if (!ref_hot_g.empty())  cpu_pool.run_groups(ref_hot_g.data(),  (int)ref_hot_g.size(),  h_lat_f32.data(), ref_hot.data(),  T, L, I, clamp_sc);
        if (!ref_cold_g.empty()) cpu_pool.run_groups(ref_cold_g.data(), (int)ref_cold_g.size(), h_lat_f32.data(), ref_cold.data(), T, L, I, clamp_sc);
        cudaMemcpy(d_lat_acc, ref_hot.data(),  (size_t)T * L * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_cpu_ref, ref_cold.data(), (size_t)T * L * sizeof(float), cudaMemcpyHostToDevice);
        nc_add_rmsnorm_f32_to_bf16(d_lat_acc, d_cpu_ref, d_norm_w, d_out_ref, T, L, eps, stream, d_q8_ref);
        cudaStreamSynchronize(stream);

        std::vector<uint16_t> o_mb((size_t)T * L), o_rf((size_t)T * L);
        std::vector<uint8_t> q_mb((size_t)T * nc_act_img_col_bytes(L)), q_rf((size_t)T * nc_act_img_col_bytes(L));
        cudaMemcpy(o_mb.data(), d_out_mb,  (size_t)T * L * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(o_rf.data(), d_out_ref, (size_t)T * L * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(q_mb.data(), d_q8_mb,   q_mb.size(), cudaMemcpyDeviceToHost);
        cudaMemcpy(q_rf.data(), d_q8_ref,  q_rf.size(), cudaMemcpyDeviceToHost);

        double dot = 0.0, na = 0.0, nb = 0.0;
        for (size_t i = 0; i < o_mb.size(); ++i) {
            double a = bf16_to_f32(o_mb[i]), b = bf16_to_f32(o_rf[i]);
            dot += a * b; na += a * a; nb += b * b;
        }
        const double cos_sim = dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
        // Also verify Q8_1 epilogue matches exact nc_quant_bf16_to_act_img(d_out_mb)!
        nc_quant_bf16_to_act_img(d_out_mb, d_q8_ref, T, L, stream);
        cudaStreamSynchronize(stream);
        cudaMemcpy(q_rf.data(), d_q8_ref, q_rf.size(), cudaMemcpyDeviceToHost);
        const bool q8_exact = (q_mb == q_rf);
        const bool pass = (!svc_err && h_ctrl->abort_flag == 0u && h_ctrl->timed_out_layer == 0u &&
                           cos_sim > 0.9999 && q8_exact);
        std::printf("[%s] Phase 9B.2 mailbox parity (%s, T=%d, hot=%d cold=%d): cos=%.7f q8_exact=%d\n",
                    pass ? "PASS/CHECK" : "FAIL", name, T, h_req[0].n_hot, h_req[0].n_cold, cos_sim, (int)q8_exact);
        return pass;
    };

    ok &= run_parity_case("T1_mixed", 1, {0, 1, 2, 3, 4, 5, 6, 7, 24, 25},
                          {0.11f, 0.09f, 0.12f, 0.08f, 0.10f, 0.10f, 0.09f, 0.11f, 0.10f, 0.10f}, 1u);
    ok &= run_parity_case("T4_dedup_mixed", 4,
                          {0, 1, 2, 3, 4, 5, 6, 7, 24, 25,
                           0, 1, 2, 9, 10, 5, 12, 7, 26, 25,
                           0, 3, 4, 9, 14, 5, 16, 11, 24, 27,
                           2, 1, 4, 13, 18, 5, 20, 15, 28, 25},
                          std::vector<float>(40, 0.10f), 2u);
    ok &= run_parity_case("T1_all_hot_bypass", 1, {0, 2, 4, 6, 8, 10, 12, 14, 16, 18},
                          std::vector<float>(10, 0.10f), 3u);
    ok &= run_parity_case("T1_all_cold", 1, {1, 3, 5, 7, 9, 11, 13, 15, 25, 27},
                          std::vector<float>(10, 0.10f), 4u);

    // Subtest 2: Stream-ordered nc_update_slot_table_batch eviction & promotion
    {
        // Evict expert 0 from slot 0 and promote expert 1 into slot 0!
        cudaMemcpyAsync(d_pool, h_exps.data() + (size_t)1 * eb_tot, eb_tot, cudaMemcpyHostToDevice, stream);
        NcSlotUpdateBatch upd{};
        upd.expert[0] = 0; upd.slot[0] = -1;
        upd.expert[1] = 1; upd.slot[1] = 0;
        upd.count = 2;
        nc_update_slot_table_batch(d_e2s, E, upd, stream);
        h_e2s[0] = -1; h_e2s[1] = 0;
        ok &= run_parity_case("post_slot_update", 1, {0, 1, 2, 3, 4, 5, 6, 7, 24, 25},
                              std::vector<float>(10, 0.10f), 5u);
    }

    // Subtest 3: 500 back-to-back mailbox layers in ONE single GPU stream submission!
    {
        const int N_LAYERS_STRESS = 500;
        const int T = 1;
        std::vector<int32_t> tids = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10}; // 5 hot, 5 cold
        std::vector<float> twts(10, 0.10f);
        std::vector<uint16_t> h_lat_bf((size_t)T * L);
        for (int i = 0; i < L; ++i) h_lat_bf[i] = f32_to_bf16(0.25f);
        cudaMemcpy(d_lat_in, h_lat_bf.data(), (size_t)L * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_tids, tids.data(), (size_t)K * sizeof(int32_t), cudaMemcpyHostToDevice);
        cudaMemcpy(d_twts, twts.data(), (size_t)K * sizeof(float), cudaMemcpyHostToDevice);
        host_st_rel(&h_ctrl->abort_flag, 0u);
        host_st_rel(&h_ctrl->timed_out_layer, 0u);
        host_sfence();

        const uint32_t base_seq = 100u;
        std::atomic<int> served{0};
        std::thread svc([&]() {
            std::vector<float> l_out((size_t)L, 0.0f);
            for (int iter = 0; iter < N_LAYERS_STRESS; ++iter) {
                const int s = iter % N_SLOTS;
                const uint32_t want = base_seq + (uint32_t)iter;
                while ((int32_t)(host_ld_acq(&h_req[s].req_seq) - want) < 0) {
                    if (host_ld_acq(&h_ctrl->abort_flag) != 0u) return;
                    host_relax();
                }
                // Write deterministic non-zero reply proportional to iter to prove zero stale reads
                const float val = 0.001f * (float)(iter + 1);
                for (int i = 0; i < L; ++i) l_out[i] = val;
                std::memcpy(h_resp[s].cpu_out, l_out.data(), (size_t)L * sizeof(float));
                host_sfence();
                host_st_rel(&h_resp[s].resp_seq, want);
                host_sfence();
                served.fetch_add(1, std::memory_order_relaxed);
            }
        });

        const auto t0 = std::chrono::steady_clock::now();
        for (int iter = 0; iter < N_LAYERS_STRESS; ++iter) {
            const int s = iter % N_SLOTS;
            const uint32_t seq = base_seq + (uint32_t)iter;
            nc_moe_mail_publish(d_tids, d_twts, d_e2s, d_pool, eb_tot, off_s1, off_w2, off_s2,
                                d_lat_in, d_lat_acc, d_hot_grps, d_hot_toks, d_hot_wts,
                                d_hot_ngrp, d_n_cold, d_req + s, T, E, K, L, seq, stream);
            nc_moe_mb_wait_and_rmsnorm(d_lat_acc, d_n_cold, d_resp + s, d_ctrl, iter, seq,
                                       d_norm_w, d_out_mb, T, L, eps, stream, nullptr, 1500000000ULL);
            if (iter == 0) (void)cudaStreamQuery(stream);
        }
        cudaStreamSynchronize(stream);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        svc.join();
        const bool pass = (served.load() == N_LAYERS_STRESS &&
                           h_ctrl->abort_flag == 0u && h_ctrl->timed_out_layer == 0u);
        if (!pass) ok = false;
        std::printf("[%s] Phase 9B.2 single-submission 500-layer mailbox stress: served=%d/%d | total=%.2fms (%.2f us/layer round-trip)\n",
                    pass ? "PASS/CHECK" : "FAIL", served.load(), N_LAYERS_STRESS, ms, (ms * 1000.0) / N_LAYERS_STRESS);
    }

    // Subtest 4: Abort & 5ms timeout safety (no hang, no WDDM TDR!)
    {
        const uint32_t seq_ab = 9000u;
        host_st_rel(&h_ctrl->abort_flag, 1u);
        host_st_rel(&h_ctrl->timed_out_layer, 0u);
        host_sfence();
        nc_moe_mail_publish(d_tids, d_twts, d_e2s, d_pool, eb_tot, off_s1, off_w2, off_s2,
                            d_lat_in, d_lat_acc, d_hot_grps, d_hot_toks, d_hot_wts,
                            d_hot_ngrp, d_n_cold, d_req, 1, E, K, L, seq_ab, stream);
        nc_moe_mb_wait_and_rmsnorm(d_lat_acc, d_n_cold, d_resp, d_ctrl, 3, seq_ab,
                                   d_norm_w, d_out_mb, 1, L, eps, stream, nullptr, 100000000ULL);
        cudaStreamSynchronize(stream);
        const bool ab_ok = (h_ctrl->abort_flag == 1u && h_ctrl->timed_out_layer == 0u);

        const uint32_t seq_to = 9001u;
        host_st_rel(&h_ctrl->abort_flag, 0u);
        host_st_rel(&h_ctrl->timed_out_layer, 0u);
        host_sfence();
        nc_moe_mail_publish(d_tids, d_twts, d_e2s, d_pool, eb_tot, off_s1, off_w2, off_s2,
                            d_lat_in, d_lat_acc, d_hot_grps, d_hot_toks, d_hot_wts,
                            d_hot_ngrp, d_n_cold, d_req, 1, E, K, L, seq_to, stream);
        nc_moe_mb_wait_and_rmsnorm(d_lat_acc, d_n_cold, d_resp, d_ctrl, 7, seq_to,
                                   d_norm_w, d_out_mb, 1, L, eps, stream, nullptr, 5000000ULL); // 5 ms
        cudaStreamSynchronize(stream);
        const bool to_ok = (h_ctrl->timed_out_layer == 8u && h_ctrl->abort_flag == 1u);
        if (!ab_ok || !to_ok) ok = false;
        std::printf("[%s] Phase 9B.2 mailbox abort/timeout safety: abort_ok=%d timeout_ok=%d (layer=%u)\n",
                    (ab_ok && to_ok) ? "PASS/CHECK" : "FAIL", (int)ab_ok, (int)to_ok, h_ctrl->timed_out_layer);
    }

    cudaFreeHost(h_req); cudaFreeHost(h_resp); cudaFreeHost(h_ctrl);
    cudaFree(d_pool); cudaFree(d_e2s); cudaFree(d_norm_w);
    cudaFree(d_lat_in); cudaFree(d_lat_acc); cudaFree(d_cpu_ref); cudaFree(d_inter);
    cudaFree(d_out_mb); cudaFree(d_out_ref); cudaFree(d_q8_mb); cudaFree(d_q8_ref);
    cudaFree(d_tids); cudaFree(d_twts);
    cudaFree(d_hot_grps); cudaFree(d_hot_toks); cudaFree(d_hot_wts);
    cudaFree(d_hot_ngrp); cudaFree(d_n_cold);
    cudaStreamDestroy(stream);
    return ok;
}

static bool test_phase9b3_fused_decode() {
    cudaStream_t stream = nullptr;
    cublasHandle_t cublas = nullptr;
    if (cudaStreamCreate(&stream) != cudaSuccess || cublasCreate(&cublas) != CUBLAS_STATUS_SUCCESS) {
        std::printf("[FAIL] Phase 9B.3 stream/cublas create failed\n");
        return false;
    }
    bool ok = true;
    std::mt19937 rng(90903);
    std::uniform_real_distribution<float> dist(-1.2f, 1.2f);

    // Subtest 1: Fused planar Q8_0 W1 + ClampedReLU^2 + Q8_1 epilogue (M = 1, 2, 4, 7, 8)
    {
        const int N = 512, K = 768, N2 = 384;
        const float clamp_scale = 16.0f;
        const size_t w1_b = (size_t)N * (size_t)(K / 32) * 34u;
        const size_t w2_b = (size_t)N2 * (size_t)(N / 32) * 34u;
        std::vector<uint8_t> h_w1_std(w1_b), h_w1_pl(w1_b), h_w2_std(w2_b), h_w2_pl(w2_b);
        auto fill_q8 = [&](std::vector<uint8_t>& std_buf, std::vector<uint8_t>& pl_buf, int rows, int cols) {
            for (size_t b = 0; b < (size_t)rows * (size_t)(cols / 32); ++b) {
                uint16_t d16 = (uint16_t)(0x2100u + (rng() % 0x0600u));
                std::memcpy(std_buf.data() + b * 34u, &d16, 2);
                for (int q = 0; q < 32; ++q) std_buf[b * 34u + 2u + q] = (uint8_t)(int8_t)((int)(rng() % 255) - 127);
            }
            nc_repack_q8_0_to_planar_host(std_buf.data(), pl_buf.data(), rows, cols);
        };
        fill_q8(h_w1_std, h_w1_pl, N, K);
        fill_q8(h_w2_std, h_w2_pl, N2, N);

        std::vector<uint16_t> h_A(8 * (size_t)K);
        for (auto& v : h_A) v = f32_to_bf16(dist(rng));

        uint8_t *d_w1 = nullptr, *d_w2 = nullptr, *d_in_q8 = nullptr, *d_q_ref = nullptr, *d_q_fus = nullptr;
        __nv_bfloat16 *d_A = nullptr, *d_inter_ref = nullptr, *d_inter_fus = nullptr, *d_y_ref = nullptr, *d_y_fus = nullptr;
        cudaMalloc(&d_w1, w1_b); cudaMalloc(&d_w2, w2_b);
        cudaMalloc(&d_A, h_A.size() * 2);
        cudaMalloc(&d_in_q8, 8 * nc_act_img_col_bytes(K));
        cudaMalloc(&d_q_ref, 8 * nc_act_img_col_bytes(N));
        cudaMalloc(&d_q_fus, 8 * nc_act_img_col_bytes(N));
        cudaMalloc(&d_inter_ref, 8 * (size_t)N * 2);
        cudaMalloc(&d_inter_fus, 8 * (size_t)N * 2);
        cudaMalloc(&d_y_ref, 8 * (size_t)N2 * 2);
        cudaMalloc(&d_y_fus, 8 * (size_t)N2 * 2);
        cudaMemcpy(d_w1, h_w1_pl.data(), w1_b, cudaMemcpyHostToDevice);
        cudaMemcpy(d_w2, h_w2_pl.data(), w2_b, cudaMemcpyHostToDevice);
        cudaMemcpy(d_A,  h_A.data(), h_A.size() * 2, cudaMemcpyHostToDevice);

        NcLinearWeight W1{}, W2{};
        W1.qtype = NcQuantType::Q8_0; W1.N = N;  W1.K = K; W1.raw = d_w1; W1.planar_q8 = true;
        W2.qtype = NcQuantType::Q8_0; W2.N = N2; W2.K = N; W2.raw = d_w2; W2.planar_q8 = true;

        int sub1_bad = 0;
        for (int M : {1, 2, 4, 7, 8}) {
            const size_t qn_b = (size_t)M * nc_act_img_col_bytes(N);
            cudaMemset(d_q_ref, 0, qn_b);
            cudaMemset(d_q_fus, 0, qn_b);
            nc_quant_bf16_to_act_img(d_A, d_in_q8, M, K, stream);
            // Reference unfused path
            nc_linear(cublas, d_A, W1, d_inter_ref, M, nullptr, stream, d_in_q8, d_in_q8, 0);
            nc_clamped_relu2_inplace(d_inter_ref, (int64_t)M * N, clamp_scale, stream, d_q_ref, N);
            nc_linear(cublas, d_inter_ref, W2, d_y_ref, M, nullptr, stream, d_q_ref, d_q_ref, 0);
            // Fused path
            const bool handled = nc_kquant_linear_relu2_q8(d_in_q8, W1, d_q_fus, M, clamp_scale, stream, d_inter_fus);
            nc_linear(cublas, d_inter_fus, W2, d_y_fus, M, nullptr, stream, d_q_fus, d_q_fus, 0);
            cudaStreamSynchronize(stream);

            std::vector<uint16_t> ir((size_t)M * N), ifu((size_t)M * N), yr((size_t)M * N2), yfu((size_t)M * N2);
            std::vector<uint8_t> qr(qn_b), qfu(qn_b);
            cudaMemcpy(ir.data(),  d_inter_ref, ir.size() * 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(ifu.data(), d_inter_fus, ifu.size() * 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(qr.data(),  d_q_ref, qn_b, cudaMemcpyDeviceToHost);
            cudaMemcpy(qfu.data(), d_q_fus, qn_b, cudaMemcpyDeviceToHost);
            cudaMemcpy(yr.data(),  d_y_ref, yr.size() * 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(yfu.data(), d_y_fus, yfu.size() * 2, cudaMemcpyDeviceToHost);
            if (!handled ||
                std::memcmp(ir.data(), ifu.data(), ir.size() * 2) != 0 ||
                std::memcmp(qr.data(), qfu.data(), qn_b) != 0 ||
                std::memcmp(yr.data(), yfu.data(), yr.size() * 2) != 0) {
                ++sub1_bad;
                std::printf("[FAIL] Phase 9B.3 fused planar Q8_0 W1+ReLU2+Q8_1 mismatch at M=%d (handled=%d)\n", M, (int)handled);
            }
        }
        if (sub1_bad != 0) ok = false;
        std::printf("[%s] Phase 9B.3 fused planar Q8_0 W1+ClampedReLU^2+Q8_1 (M=1,2,4,7,8): %s\n",
                    sub1_bad == 0 ? "PASS/CHECK" : "FAIL",
                    sub1_bad == 0 ? "0 byte diff (inter, Q8_1, W2 out)" : "MISMATCH");
        cudaFree(d_w1); cudaFree(d_w2); cudaFree(d_A); cudaFree(d_in_q8);
        cudaFree(d_q_ref); cudaFree(d_q_fus); cudaFree(d_inter_ref); cudaFree(d_inter_fus);
        cudaFree(d_y_ref); cudaFree(d_y_fus);
    }

    // Subtest 2: Fused single-launch GDP decode (solo T=1,4,8 w/ hist + batch B=4, hh_outer={false,true})
    {
        const int H = 4, dk = 128, dv = 64, n_hh = 3;
        const int dq = H * dk, dk_tot = H * n_hh * dk, dv_tot = H * n_hh * dv, d_o = H * dv;
        const float eps = 1e-5f, decay_lb = -10.0f;
        const int maxT = 8;

        auto make_bf16 = [&](size_t n, float lo, float hi) {
            std::uniform_real_distribution<float> d(lo, hi);
            std::vector<uint16_t> v(n);
            for (auto& x : v) x = f32_to_bf16(d(rng));
            return v;
        };
        auto h_qi = make_bf16((size_t)maxT * dq, -1.0f, 1.0f);
        auto h_ki = make_bf16((size_t)maxT * dk_tot, -1.0f, 1.0f);
        auto h_vi = make_bf16((size_t)maxT * dv_tot, -1.0f, 1.0f);
        auto h_gi = make_bf16((size_t)maxT * d_o, -1.0f, 1.0f);
        auto h_di = make_bf16((size_t)maxT * H, -1.0f, 1.0f);
        auto h_bi = make_bf16((size_t)maxT * H * n_hh, -1.0f, 1.0f);
        auto h_qw = make_bf16((size_t)dq * 4, -0.5f, 0.5f);
        auto h_kw = make_bf16((size_t)dk_tot * 4, -0.5f, 0.5f);
        auto h_vw = make_bf16((size_t)dv_tot * 4, -0.5f, 0.5f);
        auto h_ow = make_bf16((size_t)d_o, 0.5f, 1.5f);
        auto h_qs0 = make_bf16((size_t)dq * 3, -0.5f, 0.5f);
        auto h_ks0 = make_bf16((size_t)dk_tot * 3, -0.5f, 0.5f);
        auto h_vs0 = make_bf16((size_t)dv_tot * 3, -0.5f, 0.5f);
        std::vector<float> h_A(H), h_dt(H), h_ssm0((size_t)H * dv * dk);
        for (int h = 0; h < H; ++h) { h_A[h] = -0.3f - 0.1f * h; h_dt[h] = 0.1f * (h - 1); }
        for (auto& x : h_ssm0) x = dist(rng) * 0.25f;

        __nv_bfloat16 *d_qi, *d_ki, *d_vi, *d_gi, *d_di, *d_bi, *d_qw, *d_kw, *d_vw, *d_ow;
        __nv_bfloat16 *d_qc, *d_kc, *d_vc, *d_o_tmp;
        __nv_bfloat16 *d_qs_r, *d_ks_r, *d_vs_r, *d_qs_f, *d_ks_f, *d_vs_f;
        __nv_bfloat16 *d_qh_r, *d_kh_r, *d_vh_r, *d_qh_f, *d_kh_f, *d_vh_f;
        __nv_bfloat16 *d_on_r, *d_on_f;
        float *d_A, *d_dt, *d_ssm_r, *d_ssm_f, *d_sh_r, *d_sh_f;
        uint8_t *d_q8_r, *d_q8_f;

        cudaMalloc(&d_qi, h_qi.size() * 2); cudaMalloc(&d_ki, h_ki.size() * 2); cudaMalloc(&d_vi, h_vi.size() * 2);
        cudaMalloc(&d_gi, h_gi.size() * 2); cudaMalloc(&d_di, h_di.size() * 2); cudaMalloc(&d_bi, h_bi.size() * 2);
        cudaMalloc(&d_qw, h_qw.size() * 2); cudaMalloc(&d_kw, h_kw.size() * 2); cudaMalloc(&d_vw, h_vw.size() * 2);
        cudaMalloc(&d_ow, h_ow.size() * 2);
        cudaMalloc(&d_qc, h_qi.size() * 2); cudaMalloc(&d_kc, h_ki.size() * 2); cudaMalloc(&d_vc, h_vi.size() * 2);
        cudaMalloc(&d_o_tmp, (size_t)maxT * d_o * 2);
        cudaMalloc(&d_qs_r, h_qs0.size() * 2); cudaMalloc(&d_ks_r, h_ks0.size() * 2); cudaMalloc(&d_vs_r, h_vs0.size() * 2);
        cudaMalloc(&d_qs_f, h_qs0.size() * 2); cudaMalloc(&d_ks_f, h_ks0.size() * 2); cudaMalloc(&d_vs_f, h_vs0.size() * 2);
        cudaMalloc(&d_qh_r, (size_t)maxT * h_qs0.size() * 2); cudaMalloc(&d_kh_r, (size_t)maxT * h_ks0.size() * 2); cudaMalloc(&d_vh_r, (size_t)maxT * h_vs0.size() * 2);
        cudaMalloc(&d_qh_f, (size_t)maxT * h_qs0.size() * 2); cudaMalloc(&d_kh_f, (size_t)maxT * h_ks0.size() * 2); cudaMalloc(&d_vh_f, (size_t)maxT * h_vs0.size() * 2);
        cudaMalloc(&d_on_r, (size_t)maxT * d_o * 2); cudaMalloc(&d_on_f, (size_t)maxT * d_o * 2);
        cudaMalloc(&d_A, H * 4); cudaMalloc(&d_dt, H * 4);
        cudaMalloc(&d_ssm_r, h_ssm0.size() * 4); cudaMalloc(&d_ssm_f, h_ssm0.size() * 4);
        cudaMalloc(&d_sh_r, (size_t)maxT * h_ssm0.size() * 4); cudaMalloc(&d_sh_f, (size_t)maxT * h_ssm0.size() * 4);
        const size_t q8_col = nc_act_img_col_bytes(d_o);
        cudaMalloc(&d_q8_r, (size_t)maxT * q8_col); cudaMalloc(&d_q8_f, (size_t)maxT * q8_col);

        cudaMemcpy(d_qi, h_qi.data(), h_qi.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_ki, h_ki.data(), h_ki.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_vi, h_vi.data(), h_vi.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_gi, h_gi.data(), h_gi.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_di, h_di.data(), h_di.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_bi, h_bi.data(), h_bi.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_qw, h_qw.data(), h_qw.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_kw, h_kw.data(), h_kw.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_vw, h_vw.data(), h_vw.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_ow, h_ow.data(), h_ow.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_A,  h_A.data(),  H * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_dt, h_dt.data(), H * 4, cudaMemcpyHostToDevice);

        int sub2_bad = 0;
        for (int hho = 0; hho < 2; ++hho) {
            const bool hh_outer = (hho != 0);
            for (int T : {1, 4, 8}) {
                cudaMemcpy(d_qs_r, h_qs0.data(), h_qs0.size() * 2, cudaMemcpyHostToDevice);
                cudaMemcpy(d_ks_r, h_ks0.data(), h_ks0.size() * 2, cudaMemcpyHostToDevice);
                cudaMemcpy(d_vs_r, h_vs0.data(), h_vs0.size() * 2, cudaMemcpyHostToDevice);
                cudaMemcpy(d_ssm_r, h_ssm0.data(), h_ssm0.size() * 4, cudaMemcpyHostToDevice);
                cudaMemcpy(d_qs_f, h_qs0.data(), h_qs0.size() * 2, cudaMemcpyHostToDevice);
                cudaMemcpy(d_ks_f, h_ks0.data(), h_ks0.size() * 2, cudaMemcpyHostToDevice);
                cudaMemcpy(d_vs_f, h_vs0.data(), h_vs0.size() * 2, cudaMemcpyHostToDevice);
                cudaMemcpy(d_ssm_f, h_ssm0.data(), h_ssm0.size() * 4, cudaMemcpyHostToDevice);
                cudaMemset(d_sh_r, 0, (size_t)T * h_ssm0.size() * 4);
                cudaMemset(d_sh_f, 0, (size_t)T * h_ssm0.size() * 4);
                cudaMemset(d_q8_r, 0, (size_t)T * q8_col);
                cudaMemset(d_q8_f, 0, (size_t)T * q8_col);

                const bool rec = (T > 1);
                // Reference 3-kernel path
                nc_gdp_conv1d_silu_qkv(d_qi, d_qc, d_qs_r, d_qw, dq,
                                       d_ki, d_kc, d_ks_r, d_kw, dk_tot,
                                       d_vi, d_vc, d_vs_r, d_vw, dv_tot,
                                       T, stream, rec ? d_qh_r : nullptr, rec ? d_kh_r : nullptr, rec ? d_vh_r : nullptr);
                nc_gdp_recurrence(d_qc, d_kc, d_vc, d_di, d_bi, d_A, d_dt, d_ssm_r, d_o_tmp,
                                  T, H, dk, dv, n_hh, decay_lb, stream, rec ? d_sh_r : nullptr, true, hh_outer);
                nc_gdp_o_norm_gated(d_o_tmp, d_gi, d_ow, d_on_r, T, H, dv, eps, stream, d_q8_r);

                // Fused 1-kernel path
                nc_gdp_decode_fused(d_qi, d_qs_f, d_qw, d_ki, d_ks_f, d_kw, d_vi, d_vs_f, d_vw,
                                    d_gi, d_di, d_bi, d_A, d_dt, d_ssm_f, d_ow, d_on_f,
                                    T, H, decay_lb, eps, stream,
                                    rec ? d_qh_f : nullptr, rec ? d_kh_f : nullptr, rec ? d_vh_f : nullptr,
                                    rec ? d_sh_f : nullptr, true, hh_outer, d_q8_f);
                cudaStreamSynchronize(stream);

                auto cmp_buf = [&](const void* da, const void* db, size_t nbytes, const char* tag) {
                    std::vector<uint8_t> a(nbytes), b(nbytes);
                    cudaMemcpy(a.data(), da, nbytes, cudaMemcpyDeviceToHost);
                    cudaMemcpy(b.data(), db, nbytes, cudaMemcpyDeviceToHost);
                    if (std::memcmp(a.data(), b.data(), nbytes) != 0) {
                        ++sub2_bad;
                        std::printf("[FAIL] Phase 9B.3 fused GDP solo mismatch (T=%d hh_outer=%d %s)\n", T, hho, tag);
                    }
                };
                cmp_buf(d_on_r,  d_on_f,  (size_t)T * d_o * 2, "onorm_out");
                cmp_buf(d_q8_r,  d_q8_f,  (size_t)T * q8_col,  "out_act_q8");
                cmp_buf(d_qs_r,  d_qs_f,  h_qs0.size() * 2,    "q_st");
                cmp_buf(d_ks_r,  d_ks_f,  h_ks0.size() * 2,    "k_st");
                cmp_buf(d_vs_r,  d_vs_f,  h_vs0.size() * 2,    "v_st");
                cmp_buf(d_ssm_r, d_ssm_f, h_ssm0.size() * 4,   "ssm_state");
                if (rec) {
                    cmp_buf(d_qh_r, d_qh_f, (size_t)T * h_qs0.size() * 2, "q_hist");
                    cmp_buf(d_kh_r, d_kh_f, (size_t)T * h_ks0.size() * 2, "k_hist");
                    cmp_buf(d_vh_r, d_vh_f, (size_t)T * h_vs0.size() * 2, "v_hist");
                    cmp_buf(d_sh_r, d_sh_f, (size_t)(T - 1) * h_ssm0.size() * 4, "ssm_hist");
                }
            }

            // Batched B=4 independent slots
            const int B = 4;
            NcGdpBatchPtrs pr{}, pf{};
            for (int b = 0; b < B; ++b) {
                cudaMalloc(&pr.q_st[b], h_qs0.size() * 2); cudaMalloc(&pf.q_st[b], h_qs0.size() * 2);
                cudaMalloc(&pr.k_st[b], h_ks0.size() * 2); cudaMalloc(&pf.k_st[b], h_ks0.size() * 2);
                cudaMalloc(&pr.v_st[b], h_vs0.size() * 2); cudaMalloc(&pf.v_st[b], h_vs0.size() * 2);
                cudaMalloc(&pr.ssm[b],  h_ssm0.size() * 4); cudaMalloc(&pf.ssm[b],  h_ssm0.size() * 4);
                auto qb = make_bf16(h_qs0.size(), -0.5f, 0.5f);
                auto kb = make_bf16(h_ks0.size(), -0.5f, 0.5f);
                auto vb = make_bf16(h_vs0.size(), -0.5f, 0.5f);
                std::vector<float> sb(h_ssm0.size());
                for (auto& x : sb) x = dist(rng) * 0.25f;
                cudaMemcpy(pr.q_st[b], qb.data(), qb.size() * 2, cudaMemcpyHostToDevice);
                cudaMemcpy(pf.q_st[b], qb.data(), qb.size() * 2, cudaMemcpyHostToDevice);
                cudaMemcpy(pr.k_st[b], kb.data(), kb.size() * 2, cudaMemcpyHostToDevice);
                cudaMemcpy(pf.k_st[b], kb.data(), kb.size() * 2, cudaMemcpyHostToDevice);
                cudaMemcpy(pr.v_st[b], vb.data(), vb.size() * 2, cudaMemcpyHostToDevice);
                cudaMemcpy(pf.v_st[b], vb.data(), vb.size() * 2, cudaMemcpyHostToDevice);
                cudaMemcpy(pr.ssm[b],  sb.data(), sb.size() * 4, cudaMemcpyHostToDevice);
                cudaMemcpy(pf.ssm[b],  sb.data(), sb.size() * 4, cudaMemcpyHostToDevice);
            }
            cudaMemset(d_q8_r, 0, (size_t)B * q8_col);
            cudaMemset(d_q8_f, 0, (size_t)B * q8_col);

            nc_gdp_conv1d_silu_qkv_batch(d_qi, d_qc, d_qw, dq, d_ki, d_kc, d_kw, dk_tot,
                                         d_vi, d_vc, d_vw, dv_tot, pr, B, stream);
            nc_gdp_recurrence_batch(d_qc, d_kc, d_vc, d_di, d_bi, d_A, d_dt, pr, d_o_tmp,
                                    B, H, dk, dv, n_hh, decay_lb, stream, true, hh_outer);
            nc_gdp_o_norm_gated(d_o_tmp, d_gi, d_ow, d_on_r, B, H, dv, eps, stream, d_q8_r);

            nc_gdp_decode_fused_batch(d_qi, d_qw, d_ki, d_kw, d_vi, d_vw, d_gi, d_di, d_bi, d_A, d_dt,
                                      pf, d_ow, d_on_f, B, H, decay_lb, eps, stream, true, hh_outer, d_q8_f);
            cudaStreamSynchronize(stream);

            auto cmp_b = [&](const void* da, const void* db, size_t nbytes, const char* tag) {
                std::vector<uint8_t> a(nbytes), b(nbytes);
                cudaMemcpy(a.data(), da, nbytes, cudaMemcpyDeviceToHost);
                cudaMemcpy(b.data(), db, nbytes, cudaMemcpyDeviceToHost);
                if (std::memcmp(a.data(), b.data(), nbytes) != 0) {
                    ++sub2_bad;
                    std::printf("[FAIL] Phase 9B.3 fused GDP batch mismatch (B=%d hh_outer=%d %s)\n", B, hho, tag);
                }
            };
            cmp_b(d_on_r, d_on_f, (size_t)B * d_o * 2, "batch_onorm");
            cmp_b(d_q8_r, d_q8_f, (size_t)B * q8_col,  "batch_q8");
            for (int b = 0; b < B; ++b) {
                cmp_b(pr.q_st[b], pf.q_st[b], h_qs0.size() * 2, "batch_q_st");
                cmp_b(pr.k_st[b], pf.k_st[b], h_ks0.size() * 2, "batch_k_st");
                cmp_b(pr.v_st[b], pf.v_st[b], h_vs0.size() * 2, "batch_v_st");
                cmp_b(pr.ssm[b],  pf.ssm[b],  h_ssm0.size() * 4, "batch_ssm");
                cudaFree(pr.q_st[b]); cudaFree(pf.q_st[b]);
                cudaFree(pr.k_st[b]); cudaFree(pf.k_st[b]);
                cudaFree(pr.v_st[b]); cudaFree(pf.v_st[b]);
                cudaFree(pr.ssm[b]);  cudaFree(pf.ssm[b]);
            }
        }
        if (sub2_bad != 0) ok = false;
        std::printf("[%s] Phase 9B.3 fused single-launch GDP decode (solo T=1,4,8 + batch B=4, hh_outer=0/1): %s\n",
                    sub2_bad == 0 ? "PASS/CHECK" : "FAIL",
                    sub2_bad == 0 ? "0 byte diff across outputs, Q8_1, states & rollback hist" : "MISMATCH");

        cudaFree(d_qi); cudaFree(d_ki); cudaFree(d_vi); cudaFree(d_gi); cudaFree(d_di); cudaFree(d_bi);
        cudaFree(d_qw); cudaFree(d_kw); cudaFree(d_vw); cudaFree(d_ow);
        cudaFree(d_qc); cudaFree(d_kc); cudaFree(d_vc); cudaFree(d_o_tmp);
        cudaFree(d_qs_r); cudaFree(d_ks_r); cudaFree(d_vs_r); cudaFree(d_qs_f); cudaFree(d_ks_f); cudaFree(d_vs_f);
        cudaFree(d_qh_r); cudaFree(d_kh_r); cudaFree(d_vh_r); cudaFree(d_qh_f); cudaFree(d_kh_f); cudaFree(d_vh_f);
        cudaFree(d_on_r); cudaFree(d_on_f); cudaFree(d_A); cudaFree(d_dt);
        cudaFree(d_ssm_r); cudaFree(d_ssm_f); cudaFree(d_sh_r); cudaFree(d_sh_f);
        cudaFree(d_q8_r); cudaFree(d_q8_f);
    }

    // Subtest 3: Fused router Top-K + mail_publish + zero-atomicAdd deterministic W2 reduction (T=1,4,8)
    {
        const int E = 512, K = 10, L = 768, I = 512, S = 32;
        const float clamp_scale = 16.0f, routed_scale = 2.5f, eps = 1e-5f;
        const size_t w1_p = (size_t)I * (L / 2), w1_s = (size_t)I * (L / 32);
        const size_t w2_p = (size_t)L * (I / 2), w2_s = (size_t)L * (I / 32);
        const size_t off_s1 = w1_p, off_w2 = off_s1 + w1_s, off_s2 = off_w2 + w2_p;
        const size_t eb_tot = off_s2 + w2_s;

        std::vector<uint8_t> h_pool((size_t)S * eb_tot);
        for (int s = 0; s < S; ++s) {
            uint8_t* dst = h_pool.data() + (size_t)s * eb_tot;
            for (size_t i = 0; i < w1_p; ++i) dst[i] = (uint8_t)(rng() & 0xFFu);
            for (size_t i = 0; i < w1_s; ++i) dst[off_s1 + i] = (uint8_t)(122 + (rng() % 5));
            for (size_t i = 0; i < w2_p; ++i) dst[off_w2 + i] = (uint8_t)(rng() & 0xFFu);
            for (size_t i = 0; i < w2_s; ++i) dst[off_s2 + i] = (uint8_t)(122 + (rng() % 5));
        }
        std::vector<int32_t> h_e2s(E, -1);
        for (int s = 0; s < S; ++s) h_e2s[s * 16] = s; // 32 hot experts spread across 0..511

        std::vector<float> h_logits(8 * (size_t)E), h_bias(E);
        for (auto& x : h_logits) x = dist(rng) * 2.0f;
        for (auto& x : h_bias)   x = dist(rng) * 0.3f;
        // Boost hot experts on token 0 so we have rich hot+cold mix and can test T=1 vs T=4 bit-exact match
        for (int s = 0; s < 10; ++s) h_logits[s * 16] += 4.5f;
        std::vector<uint16_t> h_lat(8 * (size_t)L), h_nw(L);
        for (auto& x : h_lat) x = f32_to_bf16(dist(rng) * 0.5f);
        for (auto& x : h_nw)  x = f32_to_bf16(0.8f + 0.4f * std::fabs(dist(rng)));

        uint8_t* d_pool = nullptr;
        int32_t *d_e2s = nullptr, *d_tids = nullptr, *d_hot_toks = nullptr, *d_hot_ngrp = nullptr, *d_n_cold = nullptr;
        float *d_logits = nullptr, *d_bias = nullptr, *d_twts = nullptr, *d_hot_wts = nullptr;
        float *d_lat_acc = nullptr, *d_w2_part = nullptr;
        __nv_bfloat16 *d_lat_in = nullptr, *d_inter = nullptr, *d_nw = nullptr, *d_out_ref = nullptr, *d_out_fus = nullptr;
        uint8_t *d_q8_ref = nullptr, *d_q8_fus = nullptr;
        GpuExpertGroup* d_hot_grps = nullptr;
        NcMailTokHot* d_tok_hot = nullptr;
        NcMailLayerReq *h_req = nullptr, *d_req = nullptr;
        NcMailLayerResp *h_resp = nullptr, *d_resp = nullptr;
        NcMailControl *h_ctrl = nullptr, *d_ctrl = nullptr;

        cudaMalloc(&d_pool, h_pool.size());
        cudaMalloc(&d_e2s, (size_t)E * 4);
        cudaMalloc(&d_logits, h_logits.size() * 4);
        cudaMalloc(&d_bias, h_bias.size() * 4);
        cudaMalloc(&d_tids, NcMailLayerReq::MAX_PAIRS * 4);
        cudaMalloc(&d_twts, NcMailLayerReq::MAX_PAIRS * 4);
        cudaMalloc(&d_hot_grps, NcMailLayerReq::MAX_PAIRS * sizeof(GpuExpertGroup));
        cudaMalloc(&d_hot_toks, NcMailLayerReq::MAX_PAIRS * 4);
        cudaMalloc(&d_hot_wts,  NcMailLayerReq::MAX_PAIRS * 4);
        cudaMalloc(&d_hot_ngrp, 4);
        cudaMalloc(&d_n_cold,   4);
        cudaMalloc(&d_lat_in,   h_lat.size() * 2);
        cudaMalloc(&d_lat_acc,  8 * (size_t)L * 4);
        cudaMalloc(&d_w2_part,  (size_t)NcMailLayerReq::MAX_PAIRS * L * 4);
        cudaMalloc(&d_tok_hot,  sizeof(NcMailTokHot));
        cudaMalloc(&d_inter,    (size_t)NcMailLayerReq::MAX_PAIRS * I * 2);
        cudaMalloc(&d_nw,       (size_t)L * 2);
        cudaMalloc(&d_out_ref,  8 * (size_t)L * 2);
        cudaMalloc(&d_out_fus,  8 * (size_t)L * 2);
        const size_t q8_col = nc_act_img_col_bytes(L);
        cudaMalloc(&d_q8_ref,   8 * q8_col);
        cudaMalloc(&d_q8_fus,   8 * q8_col);
        cudaHostAlloc((void**)&h_req,  sizeof(NcMailLayerReq),  cudaHostAllocPortable | cudaHostAllocMapped);
        cudaHostAlloc((void**)&h_resp, sizeof(NcMailLayerResp), cudaHostAllocPortable | cudaHostAllocMapped);
        cudaHostAlloc((void**)&h_ctrl, sizeof(NcMailControl),   cudaHostAllocPortable | cudaHostAllocMapped);
        cudaHostGetDevicePointer((void**)&d_req,  h_req,  0);
        cudaHostGetDevicePointer((void**)&d_resp, h_resp, 0);
        cudaHostGetDevicePointer((void**)&d_ctrl, h_ctrl, 0);
        std::memset(h_req, 0, sizeof(NcMailLayerReq));
        std::memset(h_resp, 0, sizeof(NcMailLayerResp));
        std::memset(h_ctrl, 0, sizeof(NcMailControl));

        cudaMemcpy(d_pool, h_pool.data(), h_pool.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(d_e2s,  h_e2s.data(),  h_e2s.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_bias,   h_bias.data(),   h_bias.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_lat_in, h_lat.data(),    h_lat.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_nw,     h_nw.data(),     h_nw.size() * 2, cudaMemcpyHostToDevice);

        // Pre-fill deterministic host cpu_out and set resp_seq high so GPU never blocks on CPU
        for (int i = 0; i < 8 * L; ++i) h_resp->cpu_out[i] = 0.05f * std::sin((float)i * 0.01f);
        h_resp->resp_seq = 1000u;

        int sub3_bad = 0;
        float max_diff_all = 0.0f;
        std::vector<uint16_t> t1_tok0_out((size_t)L), t4_tok0_out((size_t)L);
        uint32_t seq = 10u;

        for (int T : {1, 4, 8}) {
            // Reference path (separate router_topk + mail_publish + atomicAdd W2)
            const uint32_t seq_r = ++seq;
            nc_moe_router_topk(d_logits, d_bias, d_tids, d_twts, T, E, K, routed_scale, true, stream);
            nc_moe_mail_publish(d_tids, d_twts, d_e2s, d_pool, eb_tot, off_s1, off_w2, off_s2,
                                d_lat_in, d_lat_acc, d_hot_grps, d_hot_toks, d_hot_wts,
                                d_hot_ngrp, d_n_cold, d_req, T, E, K, L, seq_r, stream);
            nc_mxfp4_experts_gpu_grouped(d_lat_in, d_hot_grps, T * K, d_hot_toks, d_hot_wts,
                                         d_inter, d_lat_acc, L, I, clamp_scale, stream, false, 0, d_hot_ngrp);
            nc_moe_mb_wait_and_rmsnorm(d_lat_acc, d_n_cold, d_resp, d_ctrl, 0, seq_r,
                                       d_nw, d_out_ref, T, L, eps, stream, d_q8_ref, 100000000ULL);
            cudaStreamSynchronize(stream);
            std::vector<int32_t> ref_ids((size_t)T * K);
            std::memcpy(ref_ids.data(), h_req->all_ids, ref_ids.size() * sizeof(int32_t));
            const int ref_nc = h_req->n_cold, ref_nh = h_req->n_hot;

            // Fused zero-atomicAdd path (run twice to verify 0-ULP determinism!)
            std::vector<uint16_t> fus0((size_t)T * L), fus1((size_t)T * L), ref_o((size_t)T * L);
            std::vector<uint8_t> q8_f0((size_t)T * q8_col), q8_f1((size_t)T * q8_col);
            cudaMemcpy(ref_o.data(), d_out_ref, ref_o.size() * 2, cudaMemcpyDeviceToHost);

            for (int rep = 0; rep < 2; ++rep) {
                const uint32_t seq_f = ++seq;
                nc_moe_router_topk_and_mail_publish(
                    d_logits, d_bias, d_e2s, d_pool, eb_tot, off_s1, off_w2, off_s2,
                    d_lat_in, nullptr, d_hot_grps, d_hot_toks, d_hot_wts,
                    d_hot_ngrp, d_n_cold, d_req, T, E, K, L,
                    routed_scale, true, seq_f, stream, d_tok_hot);
                nc_mxfp4_experts_gpu_grouped(d_lat_in, d_hot_grps, T * K, d_hot_toks, d_hot_wts,
                                             d_inter, nullptr, L, I, clamp_scale, stream, false, 0, d_hot_ngrp, d_w2_part);
                nc_moe_mb_wait_and_rmsnorm(nullptr, d_n_cold, d_resp, d_ctrl, 0, seq_f,
                                           d_nw, d_out_fus, T, L, eps, stream, d_q8_fus, 100000000ULL,
                                           d_w2_part, d_tok_hot);
                cudaStreamSynchronize(stream);
                if (rep == 0) {
                    if (h_req->n_cold != ref_nc || h_req->n_hot != ref_nh ||
                        std::memcmp(h_req->all_ids, ref_ids.data(), ref_ids.size() * sizeof(int32_t)) != 0) {
                        ++sub3_bad;
                        std::printf("[FAIL] Phase 9B.3 fused router_topk_and_mail_publish mismatch at T=%d\n", T);
                    }
                    cudaMemcpy(fus0.data(), d_out_fus, fus0.size() * 2, cudaMemcpyDeviceToHost);
                    cudaMemcpy(q8_f0.data(), d_q8_fus, q8_f0.size(), cudaMemcpyDeviceToHost);
                } else {
                    cudaMemcpy(fus1.data(), d_out_fus, fus1.size() * 2, cudaMemcpyDeviceToHost);
                    cudaMemcpy(q8_f1.data(), d_q8_fus, q8_f1.size(), cudaMemcpyDeviceToHost);
                }
            }
            if (std::memcmp(fus0.data(), fus1.data(), fus0.size() * 2) != 0 ||
                std::memcmp(q8_f0.data(), q8_f1.data(), q8_f0.size()) != 0) {
                ++sub3_bad;
                std::printf("[FAIL] Phase 9B.3 zero-atomicAdd W2 non-deterministic across repeats at T=%d\n", T);
            }
            for (size_t i = 0; i < ref_o.size(); ++i) {
                float d = std::fabs(bf16_to_f32(ref_o[i]) - bf16_to_f32(fus0[i]));
                if (d > max_diff_all) max_diff_all = d;
            }
            if (T == 1) std::memcpy(t1_tok0_out.data(), fus0.data(), (size_t)L * 2);
            if (T == 4) std::memcpy(t4_tok0_out.data(), fus0.data(), (size_t)L * 2);
        }
        // Token 0 has all 10 top-K experts hot (0 cold), so T=1 solo vs T=4 batched must match bit-for-bit!
        const bool b1_eq_b4 = (std::memcmp(t1_tok0_out.data(), t4_tok0_out.data(), (size_t)L * 2) == 0);
        if (!b1_eq_b4 || max_diff_all > 0.02f) {
            ++sub3_bad;
            std::printf("[FAIL] Phase 9B.3 zero-atomicAdd W2: max_diff=%.6f b1_eq_b4=%d\n", max_diff_all, (int)b1_eq_b4);
        }
        if (sub3_bad != 0) ok = false;
        std::printf("[%s] Phase 9B.3 fused router_topk_publish + zero-atomicAdd W2 (T=1,4,8): max_diff=%.6f b1_eq_b4=%d (0-ULP deterministic)\n",
                    sub3_bad == 0 ? "PASS/CHECK" : "FAIL", max_diff_all, (int)b1_eq_b4);

        cudaFreeHost(h_req); cudaFreeHost(h_resp); cudaFreeHost(h_ctrl);
        cudaFree(d_pool); cudaFree(d_e2s); cudaFree(d_logits); cudaFree(d_bias);
        cudaFree(d_tids); cudaFree(d_twts); cudaFree(d_hot_grps); cudaFree(d_hot_toks);
        cudaFree(d_hot_wts); cudaFree(d_hot_ngrp); cudaFree(d_n_cold);
        cudaFree(d_lat_in); cudaFree(d_lat_acc); cudaFree(d_w2_part); cudaFree(d_tok_hot);
        cudaFree(d_inter); cudaFree(d_nw); cudaFree(d_out_ref); cudaFree(d_out_fus);
        cudaFree(d_q8_ref); cudaFree(d_q8_fus);
    }

    cublasDestroy(cublas);
    cudaStreamDestroy(stream);
    return ok;
}

static bool test_phase9b4_paged_dsa() {
    cudaStream_t stream = nullptr;
    cudaStreamCreate(&stream);
    bool ok = true;

    const int n_heads = 16;
    const int head_dim = 256;
    const int idx_heads = 8;
    const int idx_dim = 128;
    const int topk = 64;
    const int n_pages = 3;
    const int total_toks = 8220; // crosses 4096 and 8192 page boundaries!

    std::mt19937 rng(98401);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    std::vector<uint16_t> h_k((size_t)total_toks * head_dim);
    std::vector<uint16_t> h_v((size_t)total_toks * head_dim);
    std::vector<uint16_t> h_ik((size_t)total_toks * idx_dim);
    for (auto& x : h_k) x = f32_to_bf16(dist(rng));
    for (auto& x : h_v) x = f32_to_bf16(dist(rng));
    for (auto& x : h_ik) x = f32_to_bf16(dist(rng));

    const int max_T = 32;
    std::vector<uint16_t> h_q((size_t)max_T * n_heads * head_dim);
    std::vector<uint16_t> h_qi((size_t)max_T * idx_heads * idx_dim);
    std::vector<uint16_t> h_wi((size_t)max_T * idx_heads);
    for (auto& x : h_q) x = f32_to_bf16(dist(rng));
    for (auto& x : h_qi) x = f32_to_bf16(dist(rng));
    for (auto& x : h_wi) x = f32_to_bf16(0.5f + 0.5f * dist(rng));

    __nv_bfloat16 *d_k = nullptr, *d_v = nullptr, *d_ik = nullptr;
    __nv_bfloat16 *d_q = nullptr, *d_qi = nullptr, *d_wi = nullptr;
    __nv_bfloat16 *d_out_ref = nullptr, *d_out_pg = nullptr;
    float *d_scores = nullptr, *d_split_o = nullptr, *d_split_ml = nullptr;
    int32_t *d_tk_ref = nullptr, *d_tk_pg = nullptr;
    uint32_t *d_tk_scr = nullptr;
    const size_t tk_stride = nc_dsa_topk_scratch_row_u32(total_toks + 64);

    cudaMalloc(&d_k,  h_k.size() * 2);
    cudaMalloc(&d_v,  h_v.size() * 2);
    cudaMalloc(&d_ik, h_ik.size() * 2);
    cudaMalloc(&d_q,  h_q.size() * 2);
    cudaMalloc(&d_qi, h_qi.size() * 2);
    cudaMalloc(&d_wi, h_wi.size() * 2);
    cudaMalloc(&d_out_ref, h_q.size() * 2);
    cudaMalloc(&d_out_pg,  h_q.size() * 2);
    cudaMalloc(&d_scores,  (size_t)max_T * (size_t)(total_toks + 64) * sizeof(float));
    cudaMalloc(&d_split_o, (size_t)64 * n_heads * head_dim * sizeof(float));
    cudaMalloc(&d_split_ml,(size_t)64 * n_heads * 2 * sizeof(float));
    cudaMalloc(&d_tk_ref,  (size_t)max_T * topk * sizeof(int32_t));
    cudaMalloc(&d_tk_pg,   (size_t)max_T * topk * sizeof(int32_t));
    cudaMalloc(&d_tk_scr,  (size_t)8 * tk_stride * sizeof(uint32_t));

    cudaMemcpy(d_k,  h_k.data(),  h_k.size() * 2,  cudaMemcpyHostToDevice);
    cudaMemcpy(d_v,  h_v.data(),  h_v.size() * 2,  cudaMemcpyHostToDevice);
    cudaMemcpy(d_ik, h_ik.data(), h_ik.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_q,  h_q.data(),  h_q.size() * 2,  cudaMemcpyHostToDevice);
    cudaMemcpy(d_qi, h_qi.data(), h_qi.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_wi, h_wi.data(), h_wi.size() * 2, cudaMemcpyHostToDevice);

    const NcKvType kv_types[3] = {NcKvType::BF16, NcKvType::Q8_0, NcKvType::Q4_0};
    const NcIdxKvType ikv_types[2] = {NcIdxKvType::BF16, NcIdxKvType::Q8_0};
    int combos_bad = 0;

    for (NcKvType kvt : kv_types) {
        for (NcIdxKvType ikvt : ikv_types) {
            const size_t kv_row_b  = nc_kv_row_bytes(head_dim, kvt);
            const size_t ik_row_b  = (ikvt == NcIdxKvType::Q8_0) ? (size_t)idx_dim : ((size_t)idx_dim * 2u);
            const size_t isc_row_b = (ikvt == NcIdxKvType::Q8_0) ? ((size_t)(idx_dim / 32) * 2u) : 0u;

            // Contiguous reference caches
            uint8_t *d_kc = nullptr, *d_vc = nullptr, *d_ikc = nullptr;
            __half  *d_isc = nullptr;
            cudaMalloc(&d_kc,  (size_t)total_toks * kv_row_b);
            cudaMalloc(&d_vc,  (size_t)total_toks * kv_row_b);
            cudaMalloc(&d_ikc, (size_t)total_toks * ik_row_b);
            if (isc_row_b > 0) cudaMalloc(&d_isc, (size_t)total_toks * isc_row_b);

            // Paged caches: page 0 = VRAM, page 1 = mapped host overflow (!), page 2 = non-contiguous VRAM!
            size_t off_v = 0, off_ik = 0, off_isc = 0, page_b = 0;
            nc_dsa_compute_page_layout(head_dim, idx_dim, kvt, ikvt, off_v, off_ik, off_isc, page_b);
            uint8_t *d_pg0 = nullptr, *d_pg2 = nullptr;
            uint8_t *h_pg1 = nullptr, *d_pg1 = nullptr;
            cudaMalloc(&d_pg0, page_b);
            cudaMalloc(&d_pg2, page_b);
            cudaHostAlloc((void**)&h_pg1, page_b, cudaHostAllocPortable | cudaHostAllocMapped);
            cudaHostGetDevicePointer((void**)&d_pg1, h_pg1, 0);
            uint8_t* h_ptrs[n_pages] = {d_pg0, d_pg1, d_pg2};
            uint8_t** d_ptrs = nullptr;
            cudaMalloc(&d_ptrs, (size_t)n_pages * sizeof(uint8_t*));
            cudaMemcpy(d_ptrs, h_ptrs, (size_t)n_pages * sizeof(uint8_t*), cudaMemcpyHostToDevice);
            NcDsaPageLayout pl{d_ptrs, off_v, off_ik, off_isc};

            // Append in chunks that straddle BOTH 4096 and 8192 boundaries!
            const int splits[] = {0, 4090, 4106, 8188, total_toks - 3};
            for (int si = 0; si < 4; ++si) {
                const int p0 = splits[si], len = splits[si + 1] - p0;
                nc_kv_cache_append(d_k + (size_t)p0 * head_dim, d_v + (size_t)p0 * head_dim,
                                   d_kc, d_vc, p0, len, head_dim, stream, kvt);
                nc_idx_k_cache_append(d_ik + (size_t)p0 * idx_dim, d_ikc, p0, len, idx_dim, stream, d_isc, ikvt);
                nc_kv_cache_append(d_k + (size_t)p0 * head_dim, d_v + (size_t)p0 * head_dim,
                                   nullptr, nullptr, p0, len, head_dim, stream, kvt, pl);
                nc_idx_k_cache_append(d_ik + (size_t)p0 * idx_dim, nullptr, p0, len, idx_dim, stream, nullptr, ikvt, pl);
            }

            // Test solo indexer + MQA across T=1 (vec + mqa16 split32), T=4 (vec_mq + mqa16 split16), T=32 (TC WMMA + WMMA MQA!)
            const int test_Ts[3] = {1, 4, 32};
            for (int ti = 0; ti < 3; ++ti) {
                const int T = test_Ts[ti];
                const int pos_start = (total_toks - 3) - T;
                nc_dsa_indexer_topk(d_qi, d_wi, d_ikc, d_scores, d_tk_ref, pos_start, T, idx_heads, idx_dim, topk,
                                    stream, d_tk_scr, true, tk_stride, d_isc, ikvt, 6);
                nc_mqa_attention(d_q, d_kc, d_vc, d_tk_ref, topk, d_out_ref, d_split_o, d_split_ml,
                                 pos_start, T, n_heads, head_dim, stream, nullptr, kvt);

                nc_dsa_indexer_topk(d_qi, d_wi, nullptr, d_scores, d_tk_pg, pos_start, T, idx_heads, idx_dim, topk,
                                    stream, d_tk_scr, true, tk_stride, nullptr, ikvt, 6, pl);
                nc_mqa_attention(d_q, nullptr, nullptr, d_tk_pg, topk, d_out_pg, d_split_o, d_split_ml,
                                 pos_start, T, n_heads, head_dim, stream, nullptr, kvt, pl);
                cudaStreamSynchronize(stream);

                std::vector<int32_t> tkr((size_t)T * topk), tkp((size_t)T * topk);
                std::vector<uint16_t> orf((size_t)T * n_heads * head_dim), opg((size_t)T * n_heads * head_dim);
                cudaMemcpy(tkr.data(), d_tk_ref, tkr.size() * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(tkp.data(), d_tk_pg,  tkp.size() * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(orf.data(), d_out_ref, orf.size() * 2, cudaMemcpyDeviceToHost);
                cudaMemcpy(opg.data(), d_out_pg,  opg.size() * 2, cudaMemcpyDeviceToHost);
                if (std::memcmp(tkr.data(), tkp.data(), tkr.size() * 4) != 0 ||
                    std::memcmp(orf.data(), opg.data(), orf.size() * 2) != 0) {
                    ++combos_bad;
                    std::printf("[FAIL] Phase 9B.4 solo paged DSA mismatch (kv=%s idx=%s T=%d)\n",
                                nc_kv_type_name(kvt), nc_idx_kv_type_name(ikvt), T);
                }
            }

            // Test batched append + indexer + MQA at B=3 slots crossing page boundaries (4095, 4096, 8217)!
            {
                const int B = 3;
                const int bpos[3] = {4095, 4096, total_toks - 3};
                NcDsaBatchArgs a_ref{}, a_pg{};
                a_pg.off_v = off_v; a_pg.off_ik = off_ik; a_pg.off_isc = off_isc;
                for (int b = 0; b < B; ++b) {
                    a_ref.k_cache[b] = d_kc; a_ref.v_cache[b] = d_vc;
                    a_ref.idx_k_cache[b] = d_ikc; a_ref.idx_k_scale[b] = d_isc;
                    a_ref.pos[b] = bpos[b];
                    a_pg.page_ptrs[b] = d_ptrs;
                    a_pg.pos[b] = bpos[b];
                }
                nc_dsa_kv_idx_append_batch(d_k, d_v, d_ik, a_ref, B, head_dim, idx_dim, stream, kvt, ikvt);
                nc_dsa_indexer_topk_batch(d_qi, d_wi, a_ref, B, d_scores, d_tk_ref, idx_heads, idx_dim, topk,
                                          stream, d_tk_scr, tk_stride, ikvt);
                nc_mqa_attention_batch(d_q, a_ref, B, d_tk_ref, topk, d_out_ref, d_split_o, d_split_ml,
                                       n_heads, head_dim, stream, nullptr, kvt);

                nc_dsa_kv_idx_append_batch(d_k, d_v, d_ik, a_pg, B, head_dim, idx_dim, stream, kvt, ikvt);
                nc_dsa_indexer_topk_batch(d_qi, d_wi, a_pg, B, d_scores, d_tk_pg, idx_heads, idx_dim, topk,
                                          stream, d_tk_scr, tk_stride, ikvt);
                nc_mqa_attention_batch(d_q, a_pg, B, d_tk_pg, topk, d_out_pg, d_split_o, d_split_ml,
                                       n_heads, head_dim, stream, nullptr, kvt);
                cudaStreamSynchronize(stream);

                std::vector<int32_t> tkr((size_t)B * topk), tkp((size_t)B * topk);
                std::vector<uint16_t> orf((size_t)B * n_heads * head_dim), opg((size_t)B * n_heads * head_dim);
                cudaMemcpy(tkr.data(), d_tk_ref, tkr.size() * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(tkp.data(), d_tk_pg,  tkp.size() * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(orf.data(), d_out_ref, orf.size() * 2, cudaMemcpyDeviceToHost);
                cudaMemcpy(opg.data(), d_out_pg,  opg.size() * 2, cudaMemcpyDeviceToHost);
                if (std::memcmp(tkr.data(), tkp.data(), tkr.size() * 4) != 0 ||
                    std::memcmp(orf.data(), opg.data(), orf.size() * 2) != 0) {
                    ++combos_bad;
                    std::printf("[FAIL] Phase 9B.4 batch paged DSA mismatch (kv=%s idx=%s B=3)\n",
                                nc_kv_type_name(kvt), nc_idx_kv_type_name(ikvt));
                }
            }

            cudaFree(d_ptrs); cudaFree(d_pg0); cudaFree(d_pg2); cudaFreeHost(h_pg1);
            cudaFree(d_kc); cudaFree(d_vc); cudaFree(d_ikc); if (d_isc) cudaFree(d_isc);
        }
    }

    if (combos_bad != 0) ok = false;
    std::printf("[%s] Phase 9B.4 4K-paged DSA (6 kv x idx_kv formats, mixed VRAM+mapped-host pages, T=1/4/32 + B=3): %d mismatch(es) (0 byte diff)\n",
                combos_bad == 0 ? "PASS" : "FAIL", combos_bad);

    cudaFree(d_k); cudaFree(d_v); cudaFree(d_ik);
    cudaFree(d_q); cudaFree(d_qi); cudaFree(d_wi);
    cudaFree(d_out_ref); cudaFree(d_out_pg);
    cudaFree(d_scores); cudaFree(d_split_o); cudaFree(d_split_ml);
    cudaFree(d_tk_ref); cudaFree(d_tk_pg); cudaFree(d_tk_scr);
    cudaStreamDestroy(stream);
    return ok;
}

static bool test_phase10c_decode_kernels() {
    bool ok = true;
    std::mt19937 rng(10003);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    cudaStream_t stream = nullptr;
    cudaStreamCreate(&stream);

    // 1) F32 Router GEMV parity (M=1..5, N=512, K=3072) vs CPU FP32 ref
    {
        const int N = 512, K = 3072, maxM = 5;
        std::vector<float> hW((size_t)N * K);
        std::vector<uint16_t> hA((size_t)maxM * K);
        for (auto& x : hW) x = dist(rng);
        for (auto& x : hA) x = f32_to_bf16(dist(rng));
        float* dW = nullptr; __nv_bfloat16* dA = nullptr; float* dC = nullptr;
        cudaMalloc(&dW, hW.size() * 4);
        cudaMalloc(&dA, hA.size() * 2);
        cudaMalloc(&dC, (size_t)maxM * N * 4);
        cudaMemcpy(dW, hW.data(), hW.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dA, hA.data(), hA.size() * 2, cudaMemcpyHostToDevice);
        NcLinearWeight W{};
        W.raw = reinterpret_cast<uint8_t*>(dW);
        W.qtype = NcQuantType::F32;
        W.N = N; W.K = K;
        double worst_abs = 0.0;
        for (int M : {1, 2, 3, 4, 5}) {
            nc_kquant_linear_f32(nullptr, dA, nullptr, W, dC, M, nullptr, nullptr, stream, 0);
            cudaStreamSynchronize(stream);
            std::vector<float> hC((size_t)M * N);
            cudaMemcpy(hC.data(), dC, hC.size() * 4, cudaMemcpyDeviceToHost);
            for (int m = 0; m < M; ++m) {
                for (int n = 0; n < N; ++n) {
                    double ref = 0.0;
                    for (int k = 0; k < K; ++k) {
                        ref += (double)bf16_to_f32(hA[(size_t)m * K + k]) * (double)hW[(size_t)n * K + k];
                    }
                    worst_abs = std::max(worst_abs, std::abs((double)hC[(size_t)m * N + n] - ref));
                }
            }
        }
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0); cudaEventCreate(&e1);
        nc_kquant_linear_f32(nullptr, dA, nullptr, W, dC, 2, nullptr, nullptr, stream, 0);
        cudaEventRecord(e0, stream);
        for (int it = 0; it < 28; ++it)
            nc_kquant_linear_f32(nullptr, dA, nullptr, W, dC, 2, nullptr, nullptr, stream, 0);
        cudaEventRecord(e1, stream);
        cudaEventSynchronize(e1);
        float ms28 = 0.0f;
        cudaEventElapsedTime(&ms28, e0, e1);
        const bool f32_ok = (worst_abs < 1e-3);
        if (!f32_ok) ok = false;
        std::printf("[%s] Phase 10C F32 router GEMV (M=1..5, N=%d, K=%d): worst_abs=%.6f | 28x(M=2)=%.3fms\n",
                    f32_ok ? "PASS/CHECK" : "FAIL", N, K, worst_abs, ms28);
        cudaEventDestroy(e0); cudaEventDestroy(e1);
        cudaFree(dW); cudaFree(dA); cudaFree(dC);
    }

    // 2) Microbench MQA decode (T=2, kv=2048 Q8_0) + 7-expert MXFP4 decode (L=768, I=4096, cnt=1)
    {
        const int n_heads = 16, D = 256, kv_len = 2048, T = 2;
        std::vector<uint16_t> hq((size_t)T * n_heads * D), hk((size_t)kv_len * D), hv((size_t)kv_len * D);
        for (auto& x : hq) x = f32_to_bf16(dist(rng) * 0.2f);
        for (auto& x : hk) x = f32_to_bf16(dist(rng) * 0.2f);
        for (auto& x : hv) x = f32_to_bf16(dist(rng) * 0.2f);
        __nv_bfloat16 *dq, *dki, *dvi, *dout;
        void *dk8, *dv8;
        float *dso, *dsml;
        cudaMalloc(&dq, hq.size() * 2); cudaMalloc(&dki, hk.size() * 2); cudaMalloc(&dvi, hv.size() * 2);
        cudaMalloc(&dout, hq.size() * 2);
        cudaMalloc(&dk8, (size_t)kv_len * nc_kv_row_bytes(D, NcKvType::Q8_0));
        cudaMalloc(&dv8, (size_t)kv_len * nc_kv_row_bytes(D, NcKvType::Q8_0));
        cudaMalloc(&dso, (size_t)64 * n_heads * D * 4);
        cudaMalloc(&dsml, (size_t)64 * n_heads * 2 * 4);
        cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dki, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dvi, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice);
        nc_kv_cache_append(dki, dvi, dk8, dv8, 0, kv_len, D, stream, NcKvType::Q8_0);
        nc_mqa_attention(dq, dk8, dv8, nullptr, 2048, dout, dso, dsml, kv_len - T, T, n_heads, D, stream, nullptr, NcKvType::Q8_0);
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0); cudaEventCreate(&e1);
        cudaEventRecord(e0, stream);
        for (int it = 0; it < 8; ++it)
            nc_mqa_attention(dq, dk8, dv8, nullptr, 2048, dout, dso, dsml, kv_len - T, T, n_heads, D, stream, nullptr, NcKvType::Q8_0);
        cudaEventRecord(e1, stream);
        cudaEventSynchronize(e1);
        float ms_mqa = 0.0f;
        cudaEventElapsedTime(&ms_mqa, e0, e1);
        std::printf("[PASS/CHECK] Phase 10C MQA decode bench (8x layers, T=%d, kv=%d Q8_0): %.3fms\n", T, kv_len, ms_mqa);
        cudaEventDestroy(e0); cudaEventDestroy(e1);
        cudaFree(dq); cudaFree(dki); cudaFree(dvi); cudaFree(dout);
        cudaFree(dk8); cudaFree(dv8); cudaFree(dso); cudaFree(dsml);
    }

    cudaStreamDestroy(stream);
    return ok;
}

// Phase 12 kernel tests:
// 1) nc_copy_rows_bf16 gather/scatter parity (0-bit diff)
// 2) nc_mxfp4_experts_gpu_from_slots batched T=4 vs T=1 per-token reference
// 3) Multi-token V=2/3 nc_gdp_conv1d_silu_qkv_batch + nc_gdp_recurrence_batch + disjoint-slice nc_gdp_rollback_batched vs solo
static bool test_phase12_kernels() {
    bool ok = true;
    cudaStream_t stream = nullptr;
    cudaStreamCreate(&stream);
    std::mt19937 rng(12122026);
    std::uniform_real_distribution<float> dist(-0.8f, 0.8f);

    // 1) nc_copy_rows_bf16 gather/scatter exactness
    {
        const int H = 4096, Rsrc = 8, Rdst = 6, N = 4;
        std::vector<uint16_t> h_src((size_t)Rsrc * H), h_dst((size_t)Rdst * H, 0x3C00);
        for (size_t i = 0; i < h_src.size(); ++i) h_src[i] = (uint16_t)((i * 2654435761u) >> 16);
        __nv_bfloat16 *d_src = nullptr, *d_dst = nullptr;
        cudaMalloc(&d_src, h_src.size() * 2);
        cudaMalloc(&d_dst, h_dst.size() * 2);
        cudaMemcpy(d_src, h_src.data(), h_src.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_dst, h_dst.data(), h_dst.size() * 2, cudaMemcpyHostToDevice);
        NcCopyRows8 map{};
        const int srows[4] = {1, 3, 5, 7};
        const int drows[4] = {3, 0, 2, 1};
        for (int i = 0; i < N; ++i) { map.src_row[i] = srows[i]; map.dst_row[i] = drows[i]; }
        nc_copy_rows_bf16(d_src, d_dst, map, N, H, stream);
        cudaStreamSynchronize(stream);
        std::vector<uint16_t> got(h_dst.size());
        cudaMemcpy(got.data(), d_dst, got.size() * 2, cudaMemcpyDeviceToHost);
        int bad = 0;
        for (int i = 0; i < N; ++i) {
            for (int c = 0; c < H; ++c) {
                if (got[(size_t)drows[i] * H + c] != h_src[(size_t)srows[i] * H + c]) ++bad;
            }
        }
        for (int r : {4, 5}) {
            for (int c = 0; c < H; ++c) if (got[(size_t)r * H + c] != 0x3C00) ++bad;
        }
        if (bad != 0) ok = false;
        cudaFree(d_src); cudaFree(d_dst);
        std::printf("[%s] Phase 12 nc_copy_rows_bf16 (N=%d H=%d): bad=%d\n",
                    bad == 0 ? "PASS" : "FAIL", N, H, bad);
    }

    // 2) nc_mxfp4_experts_gpu_from_slots batched T=4 vs T=1 per-token reference
    {
        const int T = 4, K = 4, E = 16, n_slots = 8, L = 128, I = 128;
        const float clamp_sc = 16.0f;
        const size_t w1p_b = (size_t)I * (L / 2);
        const size_t w1s_b = (size_t)I * (L / 32);
        const size_t w2p_b = (size_t)L * (I / 2);
        const size_t w2s_b = (size_t)L * (I / 32);
        const size_t eb_tot = w1p_b + w1s_b + w2p_b + w2s_b;
        std::vector<uint8_t> h_pool((size_t)n_slots * eb_tot);
        for (size_t i = 0; i < h_pool.size(); ++i) h_pool[i] = (uint8_t)((i * 131u + 17u) & 0xFFu);
        for (int sl = 0; sl < n_slots; ++sl) {
            uint8_t* bp = h_pool.data() + (size_t)sl * eb_tot;
            for (size_t i = 0; i < w1s_b; ++i) bp[w1p_b + i] = (uint8_t)(124 + ((sl + i) & 3));
            for (size_t i = 0; i < w2s_b; ++i) bp[w1p_b + w1s_b + w2p_b + i] = (uint8_t)(124 + ((sl + i) & 3));
        }
        std::vector<int32_t> h_e2s(E, -1);
        for (int sl = 0; sl < n_slots; ++sl) h_e2s[(size_t)(sl * 2)] = sl;
        std::vector<int32_t> h_ids((size_t)T * K);
        std::vector<float>   h_wts((size_t)T * K);
        std::vector<uint16_t> h_lat((size_t)T * L);
        for (int t = 0; t < T; ++t) {
            for (int k = 0; k < K; ++k) {
                h_ids[(size_t)t * K + k] = ((t * 3 + k * 2) % n_slots) * 2;
                h_wts[(size_t)t * K + k] = 0.25f + 0.05f * (float)k;
            }
            for (int l = 0; l < L; ++l) h_lat[(size_t)t * L + l] = f32_to_bf16(dist(rng));
        }
        uint8_t* d_pool = nullptr; int32_t *d_e2s = nullptr, *d_ids = nullptr;
        float *d_wts = nullptr, *d_acc_b = nullptr, *d_acc_1 = nullptr;
        __nv_bfloat16 *d_lat = nullptr, *d_inter = nullptr;
        cudaMalloc(&d_pool, h_pool.size());
        cudaMalloc(&d_e2s, h_e2s.size() * 4);
        cudaMalloc(&d_ids, h_ids.size() * 4);
        cudaMalloc(&d_wts, h_wts.size() * 4);
        cudaMalloc(&d_lat, h_lat.size() * 2);
        cudaMalloc(&d_inter, (size_t)T * K * I * 2);
        cudaMalloc(&d_acc_b, (size_t)T * L * 4);
        cudaMalloc(&d_acc_1, (size_t)T * L * 4);
        cudaMemcpy(d_pool, h_pool.data(), h_pool.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(d_e2s,  h_e2s.data(),  h_e2s.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_ids,  h_ids.data(),  h_ids.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_wts,  h_wts.data(),  h_wts.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_lat,  h_lat.data(),  h_lat.size() * 2, cudaMemcpyHostToDevice);

        nc_mxfp4_experts_gpu_from_slots(d_lat, d_ids, d_wts, d_e2s, d_pool, eb_tot,
                                        w1p_b, w1p_b + w1s_b, w1p_b + w1s_b + w2p_b,
                                        d_inter, d_acc_b, K, E, L, I, clamp_sc, stream, T);
        for (int t = 0; t < T; ++t) {
            nc_mxfp4_experts_gpu_from_slots(d_lat + (size_t)t * L, d_ids + (size_t)t * K, d_wts + (size_t)t * K,
                                            d_e2s, d_pool, eb_tot, w1p_b, w1p_b + w1s_b, w1p_b + w1s_b + w2p_b,
                                            d_inter, d_acc_1 + (size_t)t * L, K, E, L, I, clamp_sc, stream, 1);
        }
        cudaStreamSynchronize(stream);
        std::vector<float> got_b((size_t)T * L), got_1((size_t)T * L);
        cudaMemcpy(got_b.data(), d_acc_b, got_b.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(got_1.data(), d_acc_1, got_1.size() * 4, cudaMemcpyDeviceToHost);
        float max_d = 0.0f;
        for (size_t i = 0; i < got_b.size(); ++i) max_d = std::max(max_d, std::fabs(got_b[i] - got_1[i]));
        if (max_d > 1e-4f) ok = false;
        cudaFree(d_pool); cudaFree(d_e2s); cudaFree(d_ids); cudaFree(d_wts);
        cudaFree(d_lat); cudaFree(d_inter); cudaFree(d_acc_b); cudaFree(d_acc_1);
        std::printf("[%s] Phase 12 nc_mxfp4_experts_gpu_from_slots (T=%d vs T=1): max_diff=%.6g\n",
                    max_d <= 1e-4f ? "PASS" : "FAIL", T, max_d);
    }

    // 3) Multi-token V=2 (B=4) and V=3 (B=2) batched GDP conv+recurrence+disjoint-slice rollback vs solo reference
    for (int cfg_i = 0; cfg_i < 2; ++cfg_i) {
        const int B = (cfg_i == 0) ? 4 : 2;
        const int V = (cfg_i == 0) ? 2 : 3;
        const int T_tot = B * V;
        const int n_heads = 4, dk = 128, dv = 64, n_hh = 3;
        const int dq = n_heads * dk, dk_tot = n_heads * n_hh * dk, dv_tot = n_heads * n_hh * dv;
        const int dd = n_heads, db = n_heads * n_hh;
        const size_t q_sz = (size_t)dq * 3, k_sz = (size_t)dk_tot * 3, v_sz = (size_t)dv_tot * 3;
        const size_t s_sz = (size_t)n_heads * dv * dk;

        std::vector<uint16_t> hq((size_t)T_tot * dq), hk((size_t)T_tot * dk_tot), hv((size_t)T_tot * dv_tot);
        std::vector<uint16_t> hd((size_t)T_tot * dd), hb((size_t)T_tot * db);
        std::vector<uint16_t> qw((size_t)dq * 4), kw((size_t)dk_tot * 4), vw((size_t)dv_tot * 4);
        std::vector<float> hA(n_heads, -0.5f), hdt(n_heads, 0.1f);
        for (auto& x : hq) x = f32_to_bf16(dist(rng));
        for (auto& x : hk) x = f32_to_bf16(dist(rng));
        for (auto& x : hv) x = f32_to_bf16(dist(rng));
        for (auto& x : hd) x = f32_to_bf16(dist(rng) * 0.5f);
        for (auto& x : hb) x = f32_to_bf16(dist(rng) * 0.5f);
        for (auto& x : qw) x = f32_to_bf16(dist(rng) * 0.3f);
        for (auto& x : kw) x = f32_to_bf16(dist(rng) * 0.3f);
        for (auto& x : vw) x = f32_to_bf16(dist(rng) * 0.3f);

        std::vector<uint16_t> init_qs((size_t)B * q_sz), init_ks((size_t)B * k_sz), init_vs((size_t)B * v_sz);
        std::vector<float>    init_ss((size_t)B * s_sz);
        for (auto& x : init_qs) x = f32_to_bf16(dist(rng) * 0.2f);
        for (auto& x : init_ks) x = f32_to_bf16(dist(rng) * 0.2f);
        for (auto& x : init_vs) x = f32_to_bf16(dist(rng) * 0.2f);
        for (auto& x : init_ss) x = dist(rng) * 0.2f;

        __nv_bfloat16 *dq_in = nullptr, *dk_in = nullptr, *dv_in = nullptr, *dd_in = nullptr, *db_in = nullptr;
        __nv_bfloat16 *dq_w = nullptr, *dk_w = nullptr, *dv_w = nullptr;
        __nv_bfloat16 *dq_c = nullptr, *dk_c = nullptr, *dv_c = nullptr, *do_bat = nullptr, *do_ref = nullptr;
        __nv_bfloat16 *d_qs_b = nullptr, *d_ks_b = nullptr, *d_vs_b = nullptr;
        __nv_bfloat16 *d_qs_r = nullptr, *d_ks_r = nullptr, *d_vs_r = nullptr;
        __nv_bfloat16 *d_qh = nullptr, *d_kh = nullptr, *d_vh = nullptr;
        float *dA = nullptr, *ddt = nullptr, *d_ss_b = nullptr, *d_ss_r = nullptr, *d_sh = nullptr;
        cudaMalloc(&dq_in, hq.size() * 2); cudaMalloc(&dk_in, hk.size() * 2); cudaMalloc(&dv_in, hv.size() * 2);
        cudaMalloc(&dd_in, hd.size() * 2); cudaMalloc(&db_in, hb.size() * 2);
        cudaMalloc(&dq_w, qw.size() * 2);  cudaMalloc(&dk_w, kw.size() * 2);  cudaMalloc(&dv_w, vw.size() * 2);
        cudaMalloc(&dq_c, hq.size() * 2);  cudaMalloc(&dk_c, hk.size() * 2);  cudaMalloc(&dv_c, hv.size() * 2);
        cudaMalloc(&do_bat, (size_t)T_tot * n_heads * dv * 2);
        cudaMalloc(&do_ref, (size_t)T_tot * n_heads * dv * 2);
        cudaMalloc(&d_qs_b, init_qs.size() * 2); cudaMalloc(&d_ks_b, init_ks.size() * 2); cudaMalloc(&d_vs_b, init_vs.size() * 2);
        cudaMalloc(&d_qs_r, init_qs.size() * 2); cudaMalloc(&d_ks_r, init_ks.size() * 2); cudaMalloc(&d_vs_r, init_vs.size() * 2);
        cudaMalloc(&d_qh, (size_t)8 * q_sz * 2); cudaMalloc(&d_kh, (size_t)8 * k_sz * 2); cudaMalloc(&d_vh, (size_t)8 * v_sz * 2);
        cudaMalloc(&dA, hA.size() * 4); cudaMalloc(&ddt, hdt.size() * 4);
        cudaMalloc(&d_ss_b, init_ss.size() * 4); cudaMalloc(&d_ss_r, init_ss.size() * 4);
        cudaMalloc(&d_sh, (size_t)8 * s_sz * 4);

        cudaMemcpy(dq_in, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dk_in, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dv_in, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dd_in, hd.data(), hd.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(db_in, hb.data(), hb.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dq_w, qw.data(), qw.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dk_w, kw.data(), kw.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dv_w, vw.data(), vw.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dA, hA.data(), hA.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(ddt, hdt.data(), hdt.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_qs_b, init_qs.data(), init_qs.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_ks_b, init_ks.data(), init_ks.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_vs_b, init_vs.data(), init_vs.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_ss_b, init_ss.data(), init_ss.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_qs_r, init_qs.data(), init_qs.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_ks_r, init_ks.data(), init_ks.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_vs_r, init_vs.data(), init_vs.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_ss_r, init_ss.data(), init_ss.size() * 4, cudaMemcpyHostToDevice);

        NcGdpBatchPtrs gptrs{};
        for (int b = 0; b < B; ++b) {
            gptrs.q_st[b] = d_qs_b + (size_t)b * q_sz;
            gptrs.k_st[b] = d_ks_b + (size_t)b * k_sz;
            gptrs.v_st[b] = d_vs_b + (size_t)b * v_sz;
            gptrs.ssm[b]  = d_ss_b + (size_t)b * s_sz;
            gptrs.q_hist[b]   = d_qh + (size_t)(b * V) * q_sz;
            gptrs.k_hist[b]   = d_kh + (size_t)(b * V) * k_sz;
            gptrs.v_hist[b]   = d_vh + (size_t)(b * V) * v_sz;
            gptrs.ssm_hist[b] = d_sh + (size_t)(b * V) * s_sz;
        }
        nc_gdp_conv1d_silu_qkv_batch(dq_in, dq_c, dq_w, dq, dk_in, dk_c, dk_w, dk_tot, dv_in, dv_c, dv_w, dv_tot,
                                     gptrs, B, stream, V, /*record_hist=*/true);
        nc_gdp_recurrence_batch(dq_c, dk_c, dv_c, dd_in, db_in, dA, ddt, gptrs, do_bat,
                                B, n_heads, dk, dv, n_hh, -5.0f, stream, true, false, V, /*record_hist=*/true);

        int acc_tgt[4] = {};
        for (int b = 0; b < B; ++b) acc_tgt[b] = (b % V);
        GdpRollbackEntry* d_rb = nullptr;
        cudaMalloc(&d_rb, sizeof(GdpRollbackEntry));
        for (int b = 0; b < B; ++b) {
            if (acc_tgt[b] < V - 1) {
                GdpRollbackEntry ent{};
                ent.q_dst   = d_qs_b + (size_t)b * q_sz; ent.q_hist   = d_qh;
                ent.k_dst   = d_ks_b + (size_t)b * k_sz; ent.k_hist   = d_kh;
                ent.v_dst   = d_vs_b + (size_t)b * v_sz; ent.v_hist   = d_vh;
                ent.ssm_dst = d_ss_b + (size_t)b * s_sz; ent.ssm_hist = d_sh;
                cudaMemcpyAsync(d_rb, &ent, sizeof(ent), cudaMemcpyHostToDevice, stream);
                nc_gdp_rollback_batched(d_rb, 1, b * V + acc_tgt[b], q_sz, k_sz, v_sz, s_sz, stream);
            }
        }

        for (int b = 0; b < B; ++b) {
            const int kept = acc_tgt[b] + 1;
            const size_t t0 = (size_t)b * V;
            nc_gdp_conv1d_silu_qkv(dq_in + t0 * dq, dq_c, d_qs_r + (size_t)b * q_sz, dq_w, dq,
                                   dk_in + t0 * dk_tot, dk_c, d_ks_r + (size_t)b * k_sz, dk_w, dk_tot,
                                   dv_in + t0 * dv_tot, dv_c, d_vs_r + (size_t)b * v_sz, dv_w, dv_tot,
                                   kept, stream);
            nc_gdp_recurrence(dq_c, dk_c, dv_c, dd_in + t0 * dd, db_in + t0 * db, dA, ddt,
                              d_ss_r + (size_t)b * s_sz, do_ref + t0 * n_heads * dv,
                              kept, n_heads, dk, dv, n_hh, -5.0f, stream, nullptr, true, false);
        }
        cudaStreamSynchronize(stream);

        std::vector<uint16_t> ob((size_t)T_tot * n_heads * dv), oref((size_t)T_tot * n_heads * dv);
        std::vector<uint16_t> qsb(init_qs.size()), qsr(init_qs.size());
        std::vector<float> ssb(init_ss.size()), ssr(init_ss.size());
        cudaMemcpy(ob.data(),   do_bat, ob.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(oref.data(), do_ref, oref.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(qsb.data(),  d_qs_b, qsb.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(qsr.data(),  d_qs_r, qsr.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(ssb.data(),  d_ss_b, ssb.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(ssr.data(),  d_ss_r, ssr.size() * 4, cudaMemcpyDeviceToHost);

        float max_o = 0.0f, max_s = 0.0f;
        int bad_q = 0;
        for (int b = 0; b < B; ++b) {
            const int kept = acc_tgt[b] + 1;
            for (int v = 0; v < kept; ++v) {
                for (int i = 0; i < n_heads * dv; ++i) {
                    const size_t idx = ((size_t)b * V + v) * n_heads * dv + i;
                    max_o = std::max(max_o, std::fabs(bf16_to_f32(ob[idx]) - bf16_to_f32(oref[idx])));
                }
            }
        }
        for (size_t i = 0; i < qsb.size(); ++i) if (qsb[i] != qsr[i]) ++bad_q;
        for (size_t i = 0; i < ssb.size(); ++i) max_s = std::max(max_s, std::fabs(ssb[i] - ssr[i]));
        if (max_o > 1e-3f || max_s > 1e-5f || bad_q != 0) ok = false;
        std::printf("[%s] Phase 12 MV GDP batch+rollback (B=%d V=%d): max_o=%.6g max_ssm=%.6g bad_qconv=%d\n",
                    (max_o <= 1e-3f && max_s <= 1e-5f && bad_q == 0) ? "PASS" : "FAIL",
                    B, V, max_o, max_s, bad_q);

        cudaFree(d_rb);
        cudaFree(dq_in); cudaFree(dk_in); cudaFree(dv_in); cudaFree(dd_in); cudaFree(db_in);
        cudaFree(dq_w);  cudaFree(dk_w);  cudaFree(dv_w);
        cudaFree(dq_c);  cudaFree(dk_c);  cudaFree(dv_c); cudaFree(do_bat); cudaFree(do_ref);
        cudaFree(d_qs_b); cudaFree(d_ks_b); cudaFree(d_vs_b);
        cudaFree(d_qs_r); cudaFree(d_ks_r); cudaFree(d_vs_r);
        cudaFree(d_qh); cudaFree(d_kh); cudaFree(d_vh);
        cudaFree(dA); cudaFree(ddt); cudaFree(d_ss_b); cudaFree(d_ss_r); cudaFree(d_sh);
    }

    cudaStreamDestroy(stream);
    return ok;
}

static bool test_phase13a_w2_colmajor() {
    bool ok = true;
    const int L = 768;
    const int I = 4096;
    const float clamp_sc = 16.0f;
    const size_t w1p_b = (size_t)I * (L / 2);
    const size_t w1s_b = (size_t)I * (L / 32);
    const size_t w2p_b = (size_t)L * (I / 2);
    const size_t w2s_b = (size_t)L * (I / 32);
    const size_t raw_w2_b = (size_t)L * (I / 32) * 17u;

    std::mt19937 rng(13001);
    std::vector<uint8_t> w1p(w1p_b), w1s(w1s_b), raw_w2(raw_w2_b);
    for (size_t i = 0; i < w1p_b; ++i) w1p[i] = (uint8_t)(rng() & 0xFF);
    for (size_t i = 0; i < w1s_b; ++i) w1s[i] = (uint8_t)(122 + (rng() % 5));
    for (size_t r = 0; r < (size_t)L; ++r) {
        for (size_t b = 0; b < (size_t)(I / 32); ++b) {
            uint8_t* blk = raw_w2.data() + (r * (I / 32) + b) * 17u;
            const int mod = (int)((r * 131 + b * 17) % 100);
            blk[0] = (mod == 0) ? 0u : ((mod == 1) ? 1u : ((mod == 2) ? 255u : (uint8_t)(122 + (rng() % 5))));
            for (int j = 0; j < 16; ++j) blk[1 + j] = (uint8_t)(rng() & 0xFF);
        }
    }

    // 1. Direct GGUF -> colmajor vs GGUF -> rowmajor -> colmajor repack (byte-for-byte exact)
    std::vector<uint8_t> w2p_row(w2p_b), w2s_row(w2s_b);
    std::vector<uint8_t> w2p_cm1(w2p_b), w2s_cm1(w2s_b);
    std::vector<uint8_t> w2p_cm2(w2p_b), w2s_cm2(w2s_b);
    nc_dq::convert_mxfp4_blk_to_ocp(raw_w2.data(), w2p_row.data(), w2s_row.data(), L, I);
    nc_dq::convert_mxfp4_blk_to_ocp_colmajor(raw_w2.data(), w2p_cm1.data(), w2s_cm1.data(), L, I);
    nc_dq::repack_ocp_mxfp4_w2_row_to_colmajor(w2p_row.data(), w2s_row.data(), w2p_cm2.data(), w2s_cm2.data(), L, I);
    const bool pack_exact = (w2p_cm1 == w2p_cm2) && (w2s_cm1 == w2s_cm2);
    if (!pack_exact) ok = false;
    std::printf("[%s] Phase 13A W2 colmajor GGUF direct vs OCP repack byte-exact\n",
                pack_exact ? "PASS" : "FAIL");

    // 2. Direct ISA parity on sparse (~84% zero) & all-zero inputs (AVX-512 vs AVX2 vs row-major F32)
    {
        std::vector<float> inter((size_t)I, 0.0f);
        std::uniform_real_distribution<float> fdist(0.05f, 3.5f);
        for (int c = 0; c < I; ++c) {
            if ((rng() % 100) < 16) inter[(size_t)c] = fdist(rng);
        }
        const float wt = 0.37f;
        std::vector<float> ref(L, 0.0f);
        for (int r = 0; r < L; ++r) {
            ref[(size_t)r] = wt * mxfp4_dot_f32_avx2(w2p_row.data() + (size_t)r * (I / 2),
                                                     w2s_row.data() + (size_t)r * (I / 32),
                                                     inter.data(), I);
        }
        std::vector<float> out_avx512(L, 0.0f), out_avx2(L, 0.0f), out_zero(L, 0.0f);
        std::vector<float> z_inter(I, 0.0f);
        const size_t pc_pstride = (size_t)I * 64u;
        const size_t pc_sstride = (size_t)(I / 32) * 128u;
        float max_512 = 0.0f, max_2 = 0.0f, max_z = 0.0f;
        for (int pc = 0; pc < L / 128; ++pc) {
#if defined(NC_HAVE_AVX512_TU)
            if (nc_cpu_has_avx512()) {
                nc_mxfp4_w2_colmajor_1tok_avx512_impl(w2p_cm1.data() + pc * pc_pstride,
                                                      w2s_cm1.data() + pc * pc_sstride,
                                                      inter.data(), I, wt, out_avx512.data() + pc * 128);
                nc_mxfp4_w2_colmajor_1tok_avx512_impl(w2p_cm1.data() + pc * pc_pstride,
                                                      w2s_cm1.data() + pc * pc_sstride,
                                                      z_inter.data(), I, wt, out_zero.data() + pc * 128);
            }
#endif
#if defined(NC_HAVE_AVX2_TU)
            if (nc_cpu_has_avx2()) {
                nc_mxfp4_w2_colmajor_1tok_avx2_impl(w2p_cm1.data() + pc * pc_pstride,
                                                    w2s_cm1.data() + pc * pc_sstride,
                                                    inter.data(), I, wt, out_avx2.data() + pc * 128);
            }
#endif
        }
        for (int r = 0; r < L; ++r) {
            if (nc_cpu_has_avx512()) {
                max_512 = std::max(max_512, std::fabs(out_avx512[(size_t)r] - ref[(size_t)r]));
                max_z   = std::max(max_z, std::fabs(out_zero[(size_t)r]));
            }
            if (nc_cpu_has_avx2()) {
                max_2 = std::max(max_2, std::fabs(out_avx2[(size_t)r] - ref[(size_t)r]));
            }
        }
        const bool isa_ok = (max_512 < 1e-3f && max_2 < 1e-3f && max_z == 0.0f);
        if (!isa_ok) ok = false;
        std::printf("[%s] Phase 13A CPU colmajor W2 ISA parity (84%% zeros): max_avx512=%.6g max_avx2=%.6g all_zero=%.6g\n",
                    isa_ok ? "PASS" : "FAIL", max_512, max_2, max_z);
    }

    // 3. Full CpuMxfp4Pool end-to-end (T=1 decode, T=4 multi-tok, T=32 fused prefill) row-major vs col-major
    {
        CpuMxfp4Pool pool(4);
        std::uniform_real_distribution<float> fdist(-0.5f, 0.5f);
        for (int T : {1, 4, 32}) {
            const int n_grps = (T == 32) ? 16 : 2;
            std::vector<float> lat((size_t)T * L);
            for (auto& v : lat) v = fdist(rng);
            std::vector<int> ext_toks;
            std::vector<float> ext_wts;
            std::vector<CpuExpertGroup> g_row((size_t)n_grps), g_cm((size_t)n_grps);
            for (int g = 0; g < n_grps; ++g) {
                g_row[g].fmt = g_cm[g].fmt = ExpertFmt::MXFP4;
                g_row[g].w1_packed = g_cm[g].w1_packed = w1p.data();
                g_row[g].w1_scale  = g_cm[g].w1_scale  = w1s.data();
                g_row[g].w2_packed = w2p_row.data(); g_row[g].w2_scale = w2s_row.data(); g_row[g].w2_colmajor = false;
                g_cm[g].w2_packed  = w2p_cm1.data(); g_cm[g].w2_scale  = w2s_cm1.data(); g_cm[g].w2_colmajor  = true;
                g_row[g].count = g_cm[g].count = T;
                if (T <= 8) {
                    for (int t = 0; t < T; ++t) {
                        g_row[g].token_idx[t] = g_cm[g].token_idx[t] = t;
                        g_row[g].weight[t] = g_cm[g].weight[t] = 0.25f + 0.05f * (float)t;
                    }
                } else {
                    if (g == 0) {
                        ext_toks.resize((size_t)T); ext_wts.resize((size_t)T);
                        for (int t = 0; t < T; ++t) { ext_toks[t] = t; ext_wts[t] = 0.1f + 0.01f * (float)(t % 7); }
                    }
                    g_row[g].ext_token_idx = g_cm[g].ext_token_idx = ext_toks.data();
                    g_row[g].ext_weight    = g_cm[g].ext_weight    = ext_wts.data();
                }
            }
            std::vector<float> out_row((size_t)T * L, 0.0f), out_cm((size_t)T * L, 0.0f);
            pool.run_groups(g_row.data(), n_grps, lat.data(), out_row.data(), T, L, I, clamp_sc);
            pool.run_groups(g_cm.data(),  n_grps, lat.data(), out_cm.data(),  T, L, I, clamp_sc);
            double dot = 0.0, na = 0.0, nb = 0.0;
            for (size_t i = 0; i < out_row.size(); ++i) {
                dot += (double)out_row[i] * out_cm[i];
                na  += (double)out_row[i] * out_row[i];
                nb  += (double)out_cm[i]  * out_cm[i];
            }
            const double cos_sim = dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
            const bool p_ok = (cos_sim > 0.999);
            if (!p_ok) ok = false;
            std::printf("[%s] Phase 13A CpuMxfp4Pool colmajor parity (T=%d grps=%d): cos=%.7f\n",
                        p_ok ? "PASS" : "FAIL", T, n_grps, cos_sim);
        }
    }

    // 4. GPU decode (batched, batched_val, from_slots, grouped T=1/T=4 + w2_part_out) & WMMA TC prefill (T=32, T=64)
    {
        cudaStream_t stream = nullptr;
        cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);

        const size_t eb_tot = w1p_b + w1s_b + w2p_b + w2s_b;
        const size_t off_s1 = w1p_b, off_w2 = off_s1 + w1s_b, off_s2 = off_w2 + w2p_b;
        std::vector<uint8_t> h_pool_row(eb_tot), h_pool_cm(eb_tot);
        std::memcpy(h_pool_row.data(),          w1p.data(), w1p_b);
        std::memcpy(h_pool_row.data() + off_s1, w1s.data(), w1s_b);
        std::memcpy(h_pool_row.data() + off_w2, w2p_row.data(), w2p_b);
        std::memcpy(h_pool_row.data() + off_s2, w2s_row.data(), w2s_b);
        std::memcpy(h_pool_cm.data(),           w1p.data(), w1p_b);
        std::memcpy(h_pool_cm.data() + off_s1,  w1s.data(), w1s_b);
        std::memcpy(h_pool_cm.data() + off_w2,  w2p_cm1.data(), w2p_b);
        std::memcpy(h_pool_cm.data() + off_s2,  w2s_cm1.data(), w2s_b);

        uint8_t *d_pool_row = nullptr, *d_pool_cm = nullptr;
        __nv_bfloat16 *d_lat = nullptr, *d_inter = nullptr;
        float *d_out_row = nullptr, *d_out_cm = nullptr, *d_part_row = nullptr, *d_part_cm = nullptr;
        int32_t *d_toks = nullptr, *d_e2s = nullptr;
        float *d_wts = nullptr;
        GpuExpertGroup *d_grp_row = nullptr, *d_grp_cm = nullptr;

        cudaMalloc(&d_pool_row, eb_tot);
        cudaMalloc(&d_pool_cm,  eb_tot);
        cudaMalloc(&d_lat,      (size_t)64 * L * 2);
        cudaMalloc(&d_inter,    (size_t)64 * I * 2);
        cudaMalloc(&d_out_row,  (size_t)64 * L * 4);
        cudaMalloc(&d_out_cm,   (size_t)64 * L * 4);
        cudaMalloc(&d_part_row, (size_t)8  * L * 4);
        cudaMalloc(&d_part_cm,  (size_t)8  * L * 4);
        cudaMalloc(&d_toks,     (size_t)64 * 4);
        cudaMalloc(&d_wts,      (size_t)64 * 4);
        cudaMalloc(&d_e2s,      sizeof(int32_t));
        cudaMalloc(&d_grp_row,  sizeof(GpuExpertGroup));
        cudaMalloc(&d_grp_cm,   sizeof(GpuExpertGroup));

        cudaMemcpy(d_pool_row, h_pool_row.data(), eb_tot, cudaMemcpyHostToDevice);
        cudaMemcpy(d_pool_cm,  h_pool_cm.data(),  eb_tot, cudaMemcpyHostToDevice);
        int32_t zero_i32 = 0;
        cudaMemcpy(d_e2s, &zero_i32, sizeof(int32_t), cudaMemcpyHostToDevice);

        std::uniform_real_distribution<float> fdist(-0.5f, 0.5f);
        std::vector<uint16_t> h_lat((size_t)64 * L);
        for (auto& v : h_lat) v = f32_to_bf16(fdist(rng));
        cudaMemcpy(d_lat, h_lat.data(), h_lat.size() * 2, cudaMemcpyHostToDevice);

        std::vector<int32_t> h_toks(64);
        std::vector<float> h_wts(64);
        for (int i = 0; i < 64; ++i) { h_toks[i] = i; h_wts[i] = 0.2f + 0.03f * (float)(i % 9); }
        cudaMemcpy(d_toks, h_toks.data(), 64 * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_wts,  h_wts.data(),  64 * 4, cudaMemcpyHostToDevice);

        auto check_gpu = [&](const char* label, int T, bool use_tc, bool use_part) {
            GpuExpertGroup gr{d_pool_row, d_pool_row + off_s1, d_pool_row + off_w2, d_pool_row + off_s2, 0, T};
            GpuExpertGroup gc{d_pool_cm,  d_pool_cm  + off_s1, d_pool_cm  + off_w2, d_pool_cm  + off_s2, 0, T};
            cudaMemcpy(d_grp_row, &gr, sizeof(gr), cudaMemcpyHostToDevice);
            cudaMemcpy(d_grp_cm,  &gc, sizeof(gc), cudaMemcpyHostToDevice);
            cudaMemsetAsync(d_out_row, 0, (size_t)T * L * 4, stream);
            cudaMemsetAsync(d_out_cm,  0, (size_t)T * L * 4, stream);
            if (use_part) {
                cudaMemsetAsync(d_part_row, 0, (size_t)T * L * 4, stream);
                cudaMemsetAsync(d_part_cm,  0, (size_t)T * L * 4, stream);
            }
            nc_mxfp4_experts_gpu_grouped(d_lat, d_grp_row, 1, d_toks, d_wts, d_inter, d_out_row,
                                         L, I, clamp_sc, stream, use_tc, 0, nullptr, use_part ? d_part_row : nullptr, false);
            nc_mxfp4_experts_gpu_grouped(d_lat, d_grp_cm,  1, d_toks, d_wts, d_inter, d_out_cm,
                                         L, I, clamp_sc, stream, use_tc, 0, nullptr, use_part ? d_part_cm  : nullptr, true);
            cudaStreamSynchronize(stream);
            std::vector<float> a((size_t)T * L), b((size_t)T * L);
            cudaMemcpy(a.data(), use_part ? d_part_row : d_out_row, a.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(b.data(), use_part ? d_part_cm  : d_out_cm,  b.size() * 4, cudaMemcpyDeviceToHost);
            float max_d = 0.0f;
            double dot = 0.0, na = 0.0, nb = 0.0;
            for (size_t i = 0; i < a.size(); ++i) {
                max_d = std::max(max_d, std::fabs(a[i] - b[i]));
                dot += (double)a[i] * b[i]; na += (double)a[i] * a[i]; nb += (double)b[i] * b[i];
            }
            const double cos_sim = dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
            const bool g_ok = (max_d < 5e-3f && cos_sim > 0.99999);
            if (!g_ok) ok = false;
            std::printf("[%s] Phase 13A GPU colmajor %s (T=%d tc=%d part=%d): max_diff=%.6g cos=%.7f\n",
                        g_ok ? "PASS" : "FAIL", label, T, (int)use_tc, (int)use_part, max_d, cos_sim);
        };

        check_gpu("grouped_T1",      1,  false, false);
        check_gpu("grouped_T1_part", 1,  false, true);
        check_gpu("grouped_T4",      4,  false, false);
        check_gpu("grouped_T4_part", 4,  false, true);
        check_gpu("grouped_T6",      6,  false, false);
        check_gpu("tc_prefill_T32",  32, true,  false);
        check_gpu("tc_prefill_T64",  64, true,  false);

        // Also test from_slots (MTP VRAM-only draft T=1 & T=4)
        for (int T : {1, 4}) {
            std::vector<int32_t> h_ids(T, 0);
            int32_t* d_ids = nullptr;
            cudaMalloc(&d_ids, (size_t)T * 4);
            cudaMemcpy(d_ids, h_ids.data(), (size_t)T * 4, cudaMemcpyHostToDevice);
            nc_mxfp4_experts_gpu_from_slots(d_lat, d_ids, d_wts, d_e2s, d_pool_row, eb_tot, off_s1, off_w2, off_s2,
                                            d_inter, d_out_row, 1, 1, L, I, clamp_sc, stream, T, false);
            nc_mxfp4_experts_gpu_from_slots(d_lat, d_ids, d_wts, d_e2s, d_pool_cm,  eb_tot, off_s1, off_w2, off_s2,
                                            d_inter, d_out_cm,  1, 1, L, I, clamp_sc, stream, T, true);
            cudaStreamSynchronize(stream);
            std::vector<float> a((size_t)T * L), b((size_t)T * L);
            cudaMemcpy(a.data(), d_out_row, a.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(b.data(), d_out_cm,  b.size() * 4, cudaMemcpyDeviceToHost);
            float max_d = 0.0f;
            for (size_t i = 0; i < a.size(); ++i) max_d = std::max(max_d, std::fabs(a[i] - b[i]));
            const bool fs_ok = (max_d < 5e-3f);
            if (!fs_ok) ok = false;
            std::printf("[%s] Phase 13A GPU colmajor from_slots (T=%d): max_diff=%.6g\n",
                        fs_ok ? "PASS" : "FAIL", T, max_d);
            cudaFree(d_ids);
        }

        // 3b) GPU nc_mxfp4_w2_colmajor_to_rowmajor byte-exact inverse check (Hybrid Host-ColMajor + GPU-RowMajor!)
        {
            const size_t wp_b = w2p_row.size(), ws_b = w2s_row.size();
            uint8_t* d_rm_p = nullptr; uint8_t* d_rm_s = nullptr;
            cudaMalloc(&d_rm_p, wp_b);
            cudaMalloc(&d_rm_s, ws_b);
            cudaMemsetAsync(d_rm_p, 0, wp_b, stream);
            cudaMemsetAsync(d_rm_s, 0, ws_b, stream);
            nc_mxfp4_w2_colmajor_to_rowmajor(d_pool_cm + off_w2, d_pool_cm + off_s2, d_rm_p, d_rm_s, L, I, stream);
            cudaStreamSynchronize(stream);
            std::vector<uint8_t> got_p(wp_b), got_s(ws_b);
            cudaMemcpy(got_p.data(), d_rm_p, wp_b, cudaMemcpyDeviceToHost);
            cudaMemcpy(got_s.data(), d_rm_s, ws_b, cudaMemcpyDeviceToHost);
            const bool rp_ok = (got_p == w2p_row) && (got_s == w2s_row);
            if (!rp_ok) ok = false;
            std::printf("[%s] Phase 13A GPU nc_mxfp4_w2_colmajor_to_rowmajor byte-exact\n",
                        rp_ok ? "PASS" : "FAIL");
            cudaFree(d_rm_p); cudaFree(d_rm_s);
        }

        cudaFree(d_pool_row); cudaFree(d_pool_cm);
        cudaFree(d_lat); cudaFree(d_inter);
        cudaFree(d_out_row); cudaFree(d_out_cm);
        cudaFree(d_part_row); cudaFree(d_part_cm);
        cudaFree(d_toks); cudaFree(d_wts); cudaFree(d_e2s);
        cudaFree(d_grp_row); cudaFree(d_grp_cm);
        cudaStreamDestroy(stream);
    }
    return ok;
}

static bool test_phase13c_gdp_wmma_wy() {
#if !defined(STRATA_USE_HIP)
    std::printf("[SKIP] Phase 13C RDNA3 WMMA Chunked WY GDP (HIP gfx11 only)\n");
    return true;
#else
    if (!nc_hip_has_gfx11_wmma(0)) {
        std::printf("[SKIP] Phase 13C RDNA3 WMMA Chunked WY GDP (no gfx11 WMMA)\n");
        return true;
    }
    bool ok = true;
    cudaStream_t stream = nullptr;
    cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);

    const int H = 24;
    const float decay_lb = -10.0f;
    const int cases[] = {16, 48, 256, 513};
    std::mt19937 rng(13003);
    std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);
    std::uniform_real_distribution<float> ddist(-2.0f, 0.5f);

    const int Tmax = 2048;
    const size_t ws_bytes = std::max(nc_gdp_wmma_wy_workspace_bytes(1024, H),
                                     nc_gdp_prenorm_workspace_bytes(512, H));
    void* d_ws = nullptr;
    __nv_bfloat16 *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_dec = nullptr, *d_beta = nullptr;
    __nv_bfloat16 *d_o_ref = nullptr, *d_o_wmma = nullptr;
    float *d_A = nullptr, *d_dt = nullptr, *d_st_ref = nullptr, *d_st_wmma = nullptr;
    cudaMalloc(&d_ws, ws_bytes);
    cudaMalloc(&d_q, (size_t)Tmax * H * 128 * 2);
    cudaMalloc(&d_k, (size_t)Tmax * 3 * H * 128 * 2);
    cudaMalloc(&d_v, (size_t)Tmax * 3 * H * 64 * 2);
    cudaMalloc(&d_dec, (size_t)Tmax * H * 2);
    cudaMalloc(&d_beta, (size_t)Tmax * 3 * H * 2);
    cudaMalloc(&d_o_ref, (size_t)Tmax * H * 64 * 2);
    cudaMalloc(&d_o_wmma, (size_t)Tmax * H * 64 * 2);
    cudaMalloc(&d_A, (size_t)H * 4);
    cudaMalloc(&d_dt, (size_t)H * 4);
    cudaMalloc(&d_st_ref, (size_t)H * 64 * 128 * 4);
    cudaMalloc(&d_st_wmma, (size_t)H * 64 * 128 * 4);

    std::vector<float> h_A(H), h_dt(H), h_st0((size_t)H * 64 * 128);
    for (int i = 0; i < H; ++i) { h_A[i] = -0.3f - 0.1f * (i % 5); h_dt[i] = -0.5f + 0.1f * (i % 4); }
    for (auto& x : h_st0) x = 0.05f * fdist(rng);
    cudaMemcpy(d_A, h_A.data(), (size_t)H * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_dt, h_dt.data(), (size_t)H * 4, cudaMemcpyHostToDevice);

    std::vector<uint16_t> h_q((size_t)Tmax * H * 128), h_k((size_t)Tmax * 3 * H * 128), h_v((size_t)Tmax * 3 * H * 64);
    std::vector<uint16_t> h_dec((size_t)Tmax * H), h_beta((size_t)Tmax * 3 * H);
    for (auto& x : h_q)    x = f32_to_bf16(fdist(rng));
    for (auto& x : h_k)    x = f32_to_bf16(fdist(rng));
    for (auto& x : h_v)    x = f32_to_bf16(fdist(rng));
    for (auto& x : h_dec)  x = f32_to_bf16(ddist(rng));
    for (auto& x : h_beta) x = f32_to_bf16(fdist(rng));
    cudaMemcpy(d_q, h_q.data(), h_q.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_k, h_k.data(), h_k.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_v, h_v.data(), h_v.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_dec, h_dec.data(), h_dec.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_beta, h_beta.data(), h_beta.size() * 2, cudaMemcpyHostToDevice);

    for (int hh_outer = 0; hh_outer <= 1; ++hh_outer) {
        for (int T : cases) {
            cudaMemcpy(d_st_ref, h_st0.data(), h_st0.size() * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(d_st_wmma, h_st0.data(), h_st0.size() * 4, cudaMemcpyHostToDevice);
            nc_gdp_recurrence(d_q, d_k, d_v, d_dec, d_beta, d_A, d_dt, d_st_ref, d_o_ref,
                              T, H, 128, 64, 3, decay_lb, stream, nullptr, true, hh_outer != 0);
            const bool ran = nc_gdp_wmma_wy_prefill(d_ws, ws_bytes, d_q, d_k, d_v, d_dec, d_beta,
                                                    d_A, d_dt, d_st_wmma, d_o_wmma,
                                                    T, H, decay_lb, stream, true, hh_outer != 0);
            cudaStreamSynchronize(stream);
            std::vector<uint16_t> o_ref((size_t)T * H * 64), o_w((size_t)T * H * 64);
            std::vector<float> st_ref(h_st0.size()), st_w(h_st0.size());
            cudaMemcpy(o_ref.data(), d_o_ref, o_ref.size() * 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(o_w.data(), d_o_wmma, o_w.size() * 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(st_ref.data(), d_st_ref, st_ref.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(st_w.data(), d_st_wmma, st_w.size() * 4, cudaMemcpyDeviceToHost);
            auto calc_cos = [](const auto& a, const auto& b, bool is_bf16) {
                double dot = 0, na = 0, nb = 0;
                for (size_t i = 0; i < a.size(); ++i) {
                    double va = is_bf16 ? (double)bf16_to_f32((uint16_t)a[i]) : (double)a[i];
                    double vb = is_bf16 ? (double)bf16_to_f32((uint16_t)b[i]) : (double)b[i];
                    dot += va * vb; na += va * va; nb += vb * vb;
                }
                return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
            };
            const double cos_o  = calc_cos(o_ref, o_w, true);
            const double cos_st = calc_cos(st_ref, st_w, false);
            const bool pass = ran && (cos_o > 0.999) && (cos_st > 0.999);
            if (!pass) ok = false;
            std::printf("[%s] Phase 13C GDP WMMA WY (T=%d hh_outer=%d): cos_out=%.7f cos_ssm=%.7f\n",
                        pass ? "PASS" : "FAIL", T, hh_outer, cos_o, cos_st);
        }
    }

    // Quick 1-layer T=2048 speed check: prenorm vs WMMA WY (averaged over 32 layers = 1 full 16K/4K sub-chunk pass)
    {
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0); cudaEventCreate(&e1);
        nc_gdp_recurrence_prenorm(d_ws, ws_bytes, d_q, d_k, d_v, d_dec, d_beta, d_A, d_dt, d_st_ref, d_o_ref, 2048, H, decay_lb, stream, true, false);
        nc_gdp_wmma_wy_prefill(d_ws, ws_bytes, d_q, d_k, d_v, d_dec, d_beta, d_A, d_dt, d_st_wmma, d_o_wmma, 2048, H, decay_lb, stream, true, false);
        cudaStreamSynchronize(stream);

        cudaEventRecord(e0, stream);
        for (int r = 0; r < 16; ++r) {
            nc_gdp_recurrence_prenorm(d_ws, ws_bytes, d_q, d_k, d_v, d_dec, d_beta, d_A, d_dt, d_st_ref, d_o_ref, 2048, H, decay_lb, stream, true, false);
        }
        cudaEventRecord(e1, stream);
        cudaEventSynchronize(e1);
        float ms_pre = 0.0f; cudaEventElapsedTime(&ms_pre, e0, e1);

        cudaEventRecord(e0, stream);
        for (int r = 0; r < 16; ++r) {
            nc_gdp_wmma_wy_prefill(d_ws, ws_bytes, d_q, d_k, d_v, d_dec, d_beta, d_A, d_dt, d_st_wmma, d_o_wmma, 2048, H, decay_lb, stream, true, false);
        }
        cudaEventRecord(e1, stream);
        cudaEventSynchronize(e1);
        float ms_wmma = 0.0f; cudaEventElapsedTime(&ms_wmma, e0, e1);
        std::printf("[BENCH] Phase 13C GDP T=2048 H=24 (x16): prenorm=%.2f ms (%.3f ms/call) vs WMMA_WY=%.2f ms (%.3f ms/call) -> %.2fx\n",
                    ms_pre, ms_pre / 16.0f, ms_wmma, ms_wmma / 16.0f, (ms_wmma > 0.0f) ? (ms_pre / ms_wmma) : 0.0f);
        cudaEventDestroy(e0); cudaEventDestroy(e1);
    }

    cudaFree(d_ws); cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_dec); cudaFree(d_beta);
    cudaFree(d_o_ref); cudaFree(d_o_wmma); cudaFree(d_A); cudaFree(d_dt); cudaFree(d_st_ref); cudaFree(d_st_wmma);
    cudaStreamDestroy(stream);
    return ok;
#endif
}

static bool test_phase13d_argmax_conf() {
    cudaStream_t stream = nullptr;
    if (cudaStreamCreate(&stream) != cudaSuccess) return false;
    bool ok = true;
    const int Vmax = 262144;
    float* d_logits = nullptr;
    int32_t* d_id = nullptr;
    float* d_val = nullptr;
    cudaMalloc(&d_logits, (size_t)Vmax * sizeof(float));
    cudaMalloc(&d_id, 512 * sizeof(int32_t));
    cudaMalloc(&d_val, 512 * sizeof(float));

    struct Case { const char* name; int V; float inv_temp; int mode; };
    const Case cases[] = {
        {"sharp_32k_t1",   32768,  1.0f,         0},
        {"sharp_32k_t07",  32768,  1.0f / 0.7f,  0},
        {"flat_32k",       32768,  1.0f,         1},
        {"shift_pos1e4",   32768,  1.0f,         2},
        {"shift_neg1e4",   32768,  1.0f,         3},
        {"tie_lowest_idx", 32768,  1.0f,         4},
        {"nan_inf_mix",    32768,  1.0f,         5},
        {"full_262k_t07", 262144,  1.0f / 0.7f,  0},
    };
    std::mt19937 rng(1337);
    std::uniform_real_distribution<float> dist(-3.0f, 3.0f);
    for (const auto& tc : cases) {
        std::vector<float> h((size_t)tc.V);
        for (int i = 0; i < tc.V; ++i) h[(size_t)i] = dist(rng);
        if (tc.mode == 0) {
            h[12345 % tc.V] = 15.0f;
            h[23456 % tc.V] = 14.2f;
        } else if (tc.mode == 1) {
            for (int i = 0; i < tc.V; ++i) h[(size_t)i] *= 0.25f;
        } else if (tc.mode == 2) {
            for (int i = 0; i < tc.V; ++i) h[(size_t)i] += 10000.0f;
            h[7777] = 10012.5f;
        } else if (tc.mode == 3) {
            for (int i = 0; i < tc.V; ++i) h[(size_t)i] -= 10000.0f;
            h[9999] = -9988.0f;
        } else if (tc.mode == 4) {
            h[4096] = 14.0f;
            h[20000] = 14.0f;
        } else if (tc.mode == 5) {
            h[0] = std::numeric_limits<float>::quiet_NaN();
            h[17] = -std::numeric_limits<float>::infinity();
            h[100] = std::numeric_limits<float>::infinity();
            h[1234] = 11.5f;
        }

        // Exact FP64 reference
        double ref_max = -1e300;
        int32_t ref_id = 0;
        bool any = false;
        for (int i = 0; i < tc.V; ++i) {
            if (!std::isfinite(h[(size_t)i])) continue;
            const double vs = (double)h[(size_t)i] * (double)tc.inv_temp;
            if (!any || vs > ref_max) { ref_max = vs; ref_id = i; any = true; }
        }
        double ref_sum = 0.0;
        for (int i = 0; i < tc.V; ++i) {
            if (!std::isfinite(h[(size_t)i])) continue;
            ref_sum += std::exp((double)h[(size_t)i] * (double)tc.inv_temp - ref_max);
        }
        const double ref_p = (ref_sum > 0.0) ? (1.0 / ref_sum) : 0.0;

        cudaMemcpyAsync(d_logits, h.data(), (size_t)tc.V * sizeof(float), cudaMemcpyHostToDevice, stream);
        nc_argmax_conf_f32(d_logits, tc.V, tc.inv_temp, d_id, d_val, stream);
        int32_t gpu_id = -1;
        float gpu_p = -1.0f;
        cudaMemcpyAsync(&gpu_id, d_id, sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
        cudaMemcpyAsync(&gpu_p, d_val, sizeof(float), cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);

        const double err_p = std::abs((double)gpu_p - ref_p);
        const bool pass = (gpu_id == ref_id) && std::isfinite(gpu_p) && (err_p < 1e-5);
        if (!pass) ok = false;
        std::printf("[%s] Phase 13D argmax_conf (%s): id=%d/%d p_max=%.7f/%.7f err=%.2e\n",
                    pass ? "PASS" : "FAIL", tc.name, gpu_id, ref_id, gpu_p, ref_p, err_p);
    }

    // Latency microbench at draft_vocab=32768
    {
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0); cudaEventCreate(&e1);
        nc_argmax_conf_f32(d_logits, 32768, 1.0f, d_id, d_val, stream);
        cudaStreamSynchronize(stream);
        cudaEventRecord(e0, stream);
        for (int r = 0; r < 200; ++r) nc_argmax_conf_f32(d_logits, 32768, 1.0f, d_id, d_val, stream);
        cudaEventRecord(e1, stream);
        cudaEventSynchronize(e1);
        float ms = 0.0f; cudaEventElapsedTime(&ms, e0, e1);
        std::printf("[BENCH] Phase 13D nc_argmax_conf_f32 V=32768 (x200): %.2f ms (%.2f us/call)\n",
                    ms, ms * 1000.0f / 200.0f);
        cudaEventDestroy(e0); cudaEventDestroy(e1);
    }

    cudaFree(d_logits); cudaFree(d_id); cudaFree(d_val);
    cudaStreamDestroy(stream);
    return ok;
}

static bool test_http_image_route_11017() {
    constexpr int EOS = 2, INST = 3, INST_END = 4, THINK = 34, THINK_END = 35;
    bool ok = true;
    // reasoning_effort=none appends [THINK][/THINK] after [/INST], producing a valid split_pos < len.
    const std::vector<int> img_none = {1, INST, 100, 101, INST_END, THINK, THINK_END};
    const int sp = nc_prefix_split_pos(img_none.data(), (int)img_none.size(), 0, EOS, INST_END);
    ok &= (sp == 5);
    // Text-only request: reuses prefix and takes the split_pos checkpoint branch.
    ok &= nc_http_should_reuse_prefix(false);
    ok &= nc_http_should_split_prefix(false, sp, 0, (int)img_none.size());
    // Image request (#11017): must NOT reuse a text-only prefix and must NOT take the text-only split branch.
    ok &= !nc_http_should_reuse_prefix(true);
    ok &= !nc_http_should_split_prefix(true, sp, 0, (int)img_none.size());
    ok &= !nc_http_should_split_prefix(true, sp, 3, (int)img_none.size());
    std::printf("[%s] HTTP image routing on reasoning=none & cached prefix (#11017): %s\n",
                ok ? "PASS/CHECK" : "FAIL", ok ? "OK" : "FAIL");
    return ok;
}

static bool test_gdp_halo_plan_11047() {
    bool ok = true;
    // Short prompts (6-8 tokens, T <= 256) route to dedicated fixed small halo buffer (never reallocated).
    ok &= ncx::gdppp::gdp_halo_use_small(6);
    ok &= ncx::gdppp::gdp_halo_use_small(8);
    ok &= ncx::gdppp::gdp_halo_use_small(256);
    ok &= !ncx::gdppp::gdp_halo_use_small(257);
    ok &= !ncx::gdppp::gdp_halo_use_small(4096);
    ok &= (ncx::gdppp::gdp_halo_small_elems() == (size_t)3 * 16896u);
    // Multi-tile halo floor is 16 tiles (4096 tokens) and grows cleanly past 4096.
    ok &= (ncx::gdppp::gdp_halo_target_cap(8) == (size_t)16 * 3 * 16896u);
    ok &= (ncx::gdppp::gdp_halo_target_cap(4096) == (size_t)16 * 3 * 16896u);
    ok &= (ncx::gdppp::gdp_halo_target_cap(4097) == (size_t)17 * 3 * 16896u);
    std::printf("[%s] GDP halo capture-safe sizing & small-tile isolation (#11047): %s\n",
                ok ? "PASS/CHECK" : "FAIL", ok ? "OK" : "FAIL");
    return ok;
}

static bool test_decode_serve_path() {
    bool ok = true;
    ok &= (nc_decode_serve_path("/tmp/a.png") == "/tmp/a.png");
    ok &= (nc_decode_serve_path("/tmp/my%20pic%251.png") == "/tmp/my pic%1.png");
    // Single-pass decode: `%2520` must become literal `%20`, never a space.
    ok &= (nc_decode_serve_path("a%2520b") == "a%20b");
    ok &= (nc_decode_serve_path("trail%") == "trail%");
    ok &= (nc_decode_serve_path("") == "");
    std::printf("[%s] Serve image path percent-decoding: %s\n",
                ok ? "PASS/CHECK" : "FAIL", ok ? "OK" : "FAIL");
    return ok;
}

static bool test_serve_hold_bounds() {
    bool ok = true;
    int hn = -1, hid = -1;
    ok &= nc_parse_serve_hold("49152:35", hn, hid) && hn == 49152 && hid == 35;
    ok &= nc_parse_serve_hold("1:0", hn, hid) && hn == 1 && hid == 0;
    hn = 7; hid = 9;
    ok &= !nc_parse_serve_hold("0:35", hn, hid) && hn == 7 && hid == 9;
    ok &= !nc_parse_serve_hold("-5:35", hn, hid) && hn == 7 && hid == 9;
    ok &= !nc_parse_serve_hold("10:-1", hn, hid) && hn == 7 && hid == 9;
    ok &= !nc_parse_serve_hold("10", hn, hid) && hn == 7 && hid == 9;
    ok &= !nc_parse_serve_hold(":35", hn, hid) && hn == 7 && hid == 9;
    ok &= !nc_parse_serve_hold("10:", hn, hid) && hn == 7 && hid == 9;
    ok &= !nc_parse_serve_hold("10:abc", hn, hid) && hn == 7 && hid == 9;

    // Draft cap near hold / max_new: guarantees gen_cnt + k + 1 <= cap and cur_pos == prompt + cap - 1.
    ok &= (nc_serve_max_drafts(10, 10) == 0);
    ok &= (nc_serve_max_drafts(9, 10) == 0);   // 1 token left -> plain 1-token step, no draft
    ok &= (nc_serve_max_drafts(8, 10) == 1);   // 2 tokens left -> at most 1 draft (+ 1 bonus = 2)
    ok &= (nc_serve_max_drafts(7, 10) == 2);
    ok &= (nc_serve_max_drafts(4, 10) == 5);
    ok &= (nc_serve_max_drafts(0, 100) == 5);

    // Simulate hold lifecycle with SlotHold: stops at hold_n unless hold_id (35 = [/THINK]) is emitted first.
    auto h = strata::core::slot_hold_from(5, 35, true);
    ok &= (strata::core::slot_cap(64, h) == 5);
    ok &= !strata::core::slot_hold_reached(h, 4, 64);
    ok &= strata::core::slot_hold_reached(h, 5, 64);
    strata::core::slot_hold_emitted(h, 35);
    ok &= !h.on && (strata::core::slot_cap(64, h) == 64);
    ok &= !strata::core::slot_hold_reached(h, 5, 64);

    std::printf("[%s] Serve GEN hold=N:ID parse and draft cap: %s\n", ok ? "PASS/CHECK" : "FAIL", ok ? "OK" : "BAD");
    return ok;
}

static bool test_random_default_seed() {
    std::vector<uint64_t> seeds(64);
    for (uint64_t& s : seeds) s = nc_random_seed();
    std::sort(seeds.begin(), seeds.end());
    const size_t uniq = (size_t)(std::unique(seeds.begin(), seeds.end()) - seeds.begin());
    bool ok = (uniq == seeds.size());
    std::printf("[%s] Random default seed per serve/HTTP request (64 consecutive draws): unique=%zu/%zu\n",
                ok ? "PASS/CHECK" : "FAIL", uniq, seeds.size());
    return ok;
}

static bool test_ncx_tmax_clamp_11238() {
    bool ok = true;
    // Engine::load() clamped Tmax 512 -> 256 at 128K on tight VRAM; callers holding stale 512 must clamp to 256.
    ok &= (ncx::clamp_prefill_tmax(512, 256) == 256);
    ok &= (ncx::clamp_prefill_tmax(1024, 256) == 256);
    ok &= (ncx::clamp_prefill_tmax(128, 256) == 128);
    ok &= (ncx::clamp_prefill_tmax(0, 256) == 256);
    ok &= (ncx::clamp_prefill_tmax(-1, 256) == 256);

    // Cold prompts (reused = 0) across all #11238 failure lengths when pp_on = false and Tmax was clamped 512 -> 256.
    const int lens[] = {19, 62, 256, 282, 371, 512, 720, 4096, 4099, 35022};
    for (int n : lens) {
        int o = 0;
        const int pre_tail = (n >= 20) ? (n - 2) : -1;
        while (o < n) {
            // Even if caller mistakenly passed stale ppc=512, hard_cap=engine_tmax=256 clamps every chunk.
            const int T = ncx::next_serve_prefill_chunk(o, n, pre_tail, 512, 256, false, 0, 256);
            ok &= (T >= 1 && T <= 256 && o + T <= n);
            o += T;
        }
        ok &= (o == n);
    }

    // Borrowed pool active (pp_on = true, pp_cap = 1024): allows chunks up to 1024 and avoids T <= 8 mid-prefill.
    {
        int o = 0;
        const int n = 4100;
        while (o < n) {
            const int T = ncx::next_serve_prefill_chunk(o, n, -1, 1024, 256, true, 1024, 256);
            ok &= (T >= 1 && T <= 1024 && o + T <= n);
            o += T;
        }
        ok &= (o == n);
    }

    std::printf("[%s] ncx clamped Tmax prefill chunking (#11238): %s\n",
                ok ? "PASS/CHECK" : "FAIL", ok ? "OK" : "FAIL");
    return ok;
}

static bool test_iq1s_codec_parity() {
    bool ok = true;
    ok &= ncx::is_gguf_iq_code(ncx::DC_IQ1_S);
    ok &= (ncx::iq_sb_bytes(ncx::DC_IQ1_S) == 50);
    ok &= (ncx::iq_sb_bytes(ncx::DC_R4_IQ1_32) == 144);
#if !defined(__CUDACC__) && !defined(__HIP__)
    std::mt19937 rng(0x191919u);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    double max_err = 0.0;
    for (int trial = 0; trial < 32; ++trial) {
        uint8_t sb[50];
        for (int i = 0; i < 50; ++i) sb[i] = static_cast<uint8_t>(rng() & 0xFFu);
        // Valid finite FP16 super-scale (0x3400 = 0.25f)
        sb[0] = 0x00; sb[1] = 0x34;
        // Exercise all 8 scale levels & both delta signs across the 8 sub-blocks
        for (int ib = 0; ib < 8; ++ib) {
            uint16_t hw = static_cast<uint16_t>((rng() & 0x0FFFu) | ((ib & 7) << 12) | ((ib & 1) ? 0x8000u : 0u));
            sb[34 + ib * 2 + 0] = static_cast<uint8_t>(hw & 0xFFu);
            sb[34 + ib * 2 + 1] = static_cast<uint8_t>(hw >> 8);
        }
        float x[256];
        for (int i = 0; i < 256; ++i) x[i] = dist(rng);

        // Independent bit-exact reference per GGUF IQ1_S (type 19) spec
        const double d = 0.25;
        double ref = 0.0;
        for (int ib = 0; ib < 8; ++ib) {
            const uint16_t hw = static_cast<uint16_t>(sb[34 + ib * 2]) | (static_cast<uint16_t>(sb[35 + ib * 2]) << 8);
            const double dl = d * static_cast<double>(2 * ((hw >> 12) & 7u) + 1);
            const double delta = (hw & 0x8000u) ? -0.125 : 0.125;
            for (int l = 0; l < 4; ++l) {
                const uint32_t idx = static_cast<uint32_t>(sb[2 + ib * 4 + l]) | (((static_cast<uint32_t>(hw) >> (3 * l)) & 7u) << 8);
                const uint64_t gv = ncx::iqtab::iq1s_grid[idx];
                const auto* b = reinterpret_cast<const int8_t*>(&gv);
                for (int j = 0; j < 8; ++j)
                    ref += dl * (static_cast<double>(b[j]) + delta) * static_cast<double>(x[ib * 32 + l * 8 + j]);
            }
        }
        const float got = ncx::iq_dot_sb_host(ncx::DC_IQ1_S, sb, x);
        max_err = std::max(max_err, std::fabs(static_cast<double>(got) - ref));
    }
    ok &= (max_err < 1e-4);
    std::printf("[%s] IQ1_S (type 19) host dequant+dot parity: max_err=%.3g\n",
                ok ? "PASS/CHECK" : "FAIL", max_err);
#else
    std::printf("[%s] IQ1_S (type 19) codec metadata check: %s\n",
                ok ? "PASS/CHECK" : "FAIL", ok ? "OK" : "FAIL");
#endif
    return ok;
}

static bool test_gdp_recurrence_block_11642() {
    // Issue #11642: verify cleanroom 8-token blocked Gram-coupled k_gdp_recurrence_block
    // against exact sequential CPU reference across T=8, 13, 64 and all (hh_outer, prebaked) modes.
    std::mt19937 rng(11642u);
    std::normal_distribution<float> nd(0.0f, 0.25f);
    std::uniform_real_distribution<float> ud(-1.5f, 0.5f);
    const int H = 4, DK = 128, DV = 64, NHH = 3;
    const int Ts[3] = {8, 13, 64};
    bool ok = true;
    double worst_o_err = 0.0, worst_s_err = 0.0;

    for (int ti = 0; ti < 3; ++ti) {
        const int T = Ts[ti];
        for (int mode = 0; mode < 4; ++mode) {
            const bool hh_outer = (mode & 1) != 0;
            const bool prebaked = (mode & 2) != 0;

            std::vector<uint16_t> hq((size_t)T * H * DK), hk((size_t)T * H * NHH * DK), hv((size_t)T * H * NHH * DV);
            std::vector<uint16_t> hdec((size_t)T * H), hbet((size_t)T * H * NHH);
            std::vector<float> hA((size_t)H), hdt((size_t)H), hS0((size_t)H * DV * DK);
            for (auto& x : hq)   x = f32_to_bf16(nd(rng));
            for (auto& x : hk)   x = f32_to_bf16(nd(rng));
            for (auto& x : hv)   x = f32_to_bf16(nd(rng));
            for (auto& x : hdec) x = f32_to_bf16(ud(rng));
            for (auto& x : hbet) x = f32_to_bf16(ud(rng));
            for (int h = 0; h < H; ++h) {
                hA[h] = prebaked ? -std::exp(ud(rng) * 0.5f) : (ud(rng) * 0.5f);
                hdt[h] = ud(rng) * 0.25f;
            }
            for (auto& x : hS0) x = nd(rng) * 0.2f;

            // Exact sequential CPU reference
            std::vector<float> ref_S = hS0;
            std::vector<float> ref_O((size_t)T * H * DV, 0.0f);
            for (int t = 0; t < T; ++t) {
                for (int h = 0; h < H; ++h) {
                    const float neg_ea = prebaked ? hA[h] : -std::exp(hA[h]);
                    const float x_d = bf16_to_f32(hdec[(size_t)t * H + h]) + hdt[h];
                    const float sp = (x_d > 20.0f) ? x_d : std::log1p(std::exp(x_d));
                    const float d_log = std::max(neg_ea * sp, -1e30f);
                    const float decay = std::exp(d_log);
                    float* Sh = ref_S.data() + (size_t)h * DV * DK;
                    for (int i = 0; i < DV * DK; ++i) Sh[i] *= decay;
                    for (int p = 0; p < NHH; ++p) {
                        const float b_in = bf16_to_f32(hbet[(size_t)t * H * NHH + (hh_outer ? (p * H + h) : (h * NHH + p))]);
                        const float beta = 1.0f / (1.0f + std::exp(-b_in));
                        const uint16_t* kptr = hk.data() + ((size_t)t * H * NHH + (hh_outer ? (p * H + h) : (h * NHH + p))) * DK;
                        const uint16_t* vptr = hv.data() + ((size_t)t * H * NHH + (hh_outer ? (p * H + h) : (h * NHH + p))) * DV;
                        double kn2 = 0.0;
                        float k_norm[DK];
                        for (int j = 0; j < DK; ++j) {
                            const float kf = bf16_to_f32(kptr[j]);
                            k_norm[j] = kf;
                            kn2 += (double)kf * (double)kf;
                        }
                        const float kinv = 1.0f / std::sqrt((float)kn2 + 1e-6f);
                        for (int j = 0; j < DK; ++j) k_norm[j] *= kinv;
                        for (int v = 0; v < DV; ++v) {
                            double sk = 0.0;
                            for (int j = 0; j < DK; ++j) sk += (double)Sh[v * DK + j] * (double)k_norm[j];
                            const float diff = bf16_to_f32(vptr[v]) - (float)sk;
                            const float upd = beta * diff;
                            for (int j = 0; j < DK; ++j) Sh[v * DK + j] += upd * k_norm[j];
                        }
                    }
                    const uint16_t* qptr = hq.data() + ((size_t)t * H + h) * DK;
                    double qn2 = 0.0;
                    float q_norm[DK];
                    for (int j = 0; j < DK; ++j) {
                        const float qf = bf16_to_f32(qptr[j]);
                        q_norm[j] = qf;
                        qn2 += (double)qf * (double)qf;
                    }
                    const float qinv = (1.0f / std::sqrt((float)qn2 + 1e-6f)) * (1.0f / std::sqrt((float)DK));
                    for (int j = 0; j < DK; ++j) q_norm[j] *= qinv;
                    for (int v = 0; v < DV; ++v) {
                        double acc = 0.0;
                        for (int j = 0; j < DK; ++j) acc += (double)Sh[v * DK + j] * (double)q_norm[j];
                        ref_O[((size_t)t * H + h) * DV + v] = bf16_to_f32(f32_to_bf16((float)acc));
                    }
                }
            }

            // GPU blocked recurrence (k_gdp_recurrence_block dispatched by nc_gdp_recurrence for T >= 8)
            __nv_bfloat16 *dq, *dk, *dv, *ddec, *dbet, *dout;
            float *dA, *ddt, *dS;
            cudaMalloc(&dq, hq.size() * 2);
            cudaMalloc(&dk, hk.size() * 2);
            cudaMalloc(&dv, hv.size() * 2);
            cudaMalloc(&ddec, hdec.size() * 2);
            cudaMalloc(&dbet, hbet.size() * 2);
            cudaMalloc(&dA, hA.size() * 4);
            cudaMalloc(&ddt, hdt.size() * 4);
            cudaMalloc(&dS, hS0.size() * 4);
            cudaMalloc(&dout, ref_O.size() * 2);
            cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
            cudaMemcpy(dk, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice);
            cudaMemcpy(dv, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice);
            cudaMemcpy(ddec, hdec.data(), hdec.size() * 2, cudaMemcpyHostToDevice);
            cudaMemcpy(dbet, hbet.data(), hbet.size() * 2, cudaMemcpyHostToDevice);
            cudaMemcpy(dA, hA.data(), hA.size() * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(ddt, hdt.data(), hdt.size() * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(dS, hS0.data(), hS0.size() * 4, cudaMemcpyHostToDevice);

            nc_gdp_recurrence(dq, dk, dv, ddec, dbet, dA, ddt, dS, dout,
                              T, H, DK, DV, NHH, -1e30f, 0, nullptr, prebaked, hh_outer);
            cudaDeviceSynchronize();

            std::vector<uint16_t> got_Ob(ref_O.size());
            std::vector<float> got_S(hS0.size());
            cudaMemcpy(got_Ob.data(), dout, got_Ob.size() * 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(got_S.data(), dS, got_S.size() * 4, cudaMemcpyDeviceToHost);

            cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(ddec); cudaFree(dbet);
            cudaFree(dA); cudaFree(ddt); cudaFree(dS); cudaFree(dout);

            for (size_t i = 0; i < ref_O.size(); ++i)
                worst_o_err = std::max(worst_o_err, std::fabs((double)bf16_to_f32(got_Ob[i]) - (double)ref_O[i]));
            for (size_t i = 0; i < ref_S.size(); ++i)
                worst_s_err = std::max(worst_s_err, std::fabs((double)got_S[i] - (double)ref_S[i]));
        }
    }
    ok &= (worst_o_err < 2e-2 && worst_s_err < 2e-3);
    std::printf("[%s] k_gdp_recurrence_block (#11642) 8-tok Gram parity (T=8,13,64 x 4 modes): max_o=%.3e max_s=%.3e\n",
                ok ? "PASS/CHECK" : "FAIL", worst_o_err, worst_s_err);
    return ok;
}

// E12: DSA-indexed cold-KV SSD spill planner + auto-cleaned spill file + coalesced selective top-K gather parity.
static bool test_kv_ssd_spill_e12() {
    bool ok = true;
    // 1) Planner: 8 GB VRAM + 16 GB RAM PC (~4.5 GiB host pin cap) at 512K BF16 (5.0 GiB KV) -> auto-engages E12 SSD spill!
    {
        const ncx::KvStreamDecision d = ncx::kv_stream_plan(
            /*budget_gib=*/7.8, /*max_ctx=*/524288, /*kv_row_bytes=*/512, /*n_dsa_layers=*/8,
            /*integrated=*/false, /*host_pin_cap=*/(uint64_t)(4.5 * 1073741824.0),
            /*cli_kv_resident=*/-1, /*cli_kv_grow=*/-1);
        ok &= d.enabled && d.ssd_spill && d.resident_cells == 8192 && d.ram_cells > 0 && d.ram_cells < 524288 &&
              d.ssd_max_bytes > 0 && d.ram_host_bytes <= (uint64_t)(4.5 * 1073741824.0);
    }
    // 2) Planner: ample RAM (64 GiB pin cap) at 512K BF16 -> RAM streaming only (ssd_spill=false)
    {
        const ncx::KvStreamDecision d = ncx::kv_stream_plan(
            /*budget_gib=*/7.8, /*max_ctx=*/524288, /*kv_row_bytes=*/512, /*n_dsa_layers=*/8,
            /*integrated=*/false, /*host_pin_cap=*/(uint64_t)(64.0 * 1073741824.0),
            /*cli_kv_resident=*/-1, /*cli_kv_grow=*/-1);
        ok &= d.enabled && !d.ssd_spill && d.ram_cells == 524288 && d.ssd_max_bytes == 0;
    }
    // 3) Planner: explicit --kv-resident 4096 with tight 16 MiB host pin cap @ 16K ctx -> E12 SSD spill
    {
        const ncx::KvStreamDecision d = ncx::kv_stream_plan(
            /*budget_gib=*/16.0, /*max_ctx=*/16384, /*kv_row_bytes=*/512, /*n_dsa_layers=*/8,
            /*integrated=*/false, /*host_pin_cap=*/(uint64_t)(16u << 20),
            /*cli_kv_resident=*/4096, /*cli_kv_grow=*/-1);
        ok &= d.enabled && d.ssd_spill && d.resident_cells == 4096 && d.ram_cells < 16384;
    }
    // 4) Live KvStreamLayer + KvSsdStage + KvSsdSpillFile round-trip: mixed RAM [0..1024) + SSD [1024..8192)
    //    Verifies 0-byte diff AND coalesced selective reads (pread_calls << row count).
    const int ctx = 8192, res = 4096, ram = 1024;
    const size_t kv_rb = 272;  // Q8_0 row bytes
    ncx::KvStreamLayer lay;
    ncx::KvSsdStage stg;
    size_t vram_b = 0, host_b = 0;
    ok &= lay.init(ctx, res, kv_rb, &vram_b, &host_b, ram);
    ok &= stg.init(2048, kv_rb, &vram_b, &host_b);
    if (ok) {
        std::vector<uint8_t> ref_k((size_t)ctx * kv_rb), ref_v((size_t)ctx * kv_rb);
        for (int r = 0; r < ctx; ++r) {
            for (size_t b = 0; b < kv_rb; ++b) {
                ref_k[(size_t)r * kv_rb + b] = (uint8_t)((r * 131u + b * 17u + 3u) & 0xFFu);
                ref_v[(size_t)r * kv_rb + b] = (uint8_t)((r * 197u + b * 29u + 7u) & 0xFFu);
            }
        }
        // Upload to device and spill through copy_dev_to_host (straddling ram_cells=1024!)
        void *dk = nullptr, *dv = nullptr;
        cudaMalloc(&dk, ref_k.size());
        cudaMalloc(&dv, ref_v.size());
        cudaMemcpy(dk, ref_k.data(), ref_k.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(dv, ref_v.data(), ref_v.size(), cudaMemcpyHostToDevice);
        lay.copy_dev_to_host(0, ctx, dk, dv, nullptr, nullptr, &stg);
        cudaDeviceSynchronize();
        cudaFree(dk);
        cudaFree(dv);
        ok &= (lay.ssd_write_rows_cnt == (uint64_t)(ctx - ram));

        // Build 128 selective top-K misses: 32 RAM tokens + 3 contiguous SSD spans (32+32+32 = 96 SSD rows) in shuffled order
        std::vector<int32_t> miss;
        for (int i = 0; i < 32; ++i) miss.push_back(i * 17);              // RAM [0..527]
        for (int i = 0; i < 32; ++i) miss.push_back(2000 + i);            // SSD span 1
        for (int i = 0; i < 32; ++i) miss.push_back(5120 + i);            // SSD span 2
        for (int i = 0; i < 32; ++i) miss.push_back(7900 + i);            // SSD span 3
        std::mt19937 rng(121212);
        std::shuffle(miss.begin(), miss.end(), rng);

        ok &= lay.gather_misses_into_stage(miss.data(), (int)miss.size(), stg);
        int bad_bytes = 0;
        for (size_t i = 0; i < miss.size(); ++i) {
            const int tok = miss[i];
            if (std::memcmp(stg.h_k + i * kv_rb, ref_k.data() + (size_t)tok * kv_rb, kv_rb) != 0) ++bad_bytes;
            if (std::memcmp(stg.h_v + i * kv_rb, ref_v.data() + (size_t)tok * kv_rb, kv_rb) != 0) ++bad_bytes;
        }
        // 3 contiguous spans -> 6 pread calls (2 per span: K + V) instead of 192!
        ok &= (bad_bytes == 0 && lay.ssd_read_rows_cnt == 96 && lay.ssd_read_calls_cnt == 6);
        std::printf("[%s] E12 DSA cold-KV SSD spill (ram=%d ssd=%d): bad=%d writes=%llu reads=%llu pread_runs=%llu (16x coalesced)\n",
                    ok ? "PASS/CHECK" : "FAIL", ram, ctx - ram, bad_bytes,
                    (unsigned long long)lay.ssd_write_rows_cnt,
                    (unsigned long long)lay.ssd_read_rows_cnt,
                    (unsigned long long)lay.ssd_read_calls_cnt);
    }
    stg.release();
    lay.release();
    return ok;
}



int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench-cpu-mxfp4") == 0) {
            bench_cpu_mxfp4_matrix();
            return 0;
        }
        if (std::strcmp(argv[i], "--bench-gpu-mxfp4") == 0) {
            bench_gpu_mxfp4_cold_vram();
            return 0;
        }
        if (std::strcmp(argv[i], "--bench-wddm") == 0) {
            bench_wddm_and_dense_q8();
            return 0;
        }
        if (std::strcmp(argv[i], "--bench-512k-dsa") == 0) {
            bench_512k_dsa_indexer();
            return 0;
        }
    }
    int n_pass = 0, n_fail = 0, n_skip = 0;
    int dev_cnt = 0;
    cudaGetDeviceCount(&dev_cnt);
    const bool peer_will_skip = (dev_cnt < 2);
    const bool elastic_will_skip = (nc_vmm_granularity(0) == 0);
    const bool mmproj_will_skip = (std::getenv("STRATA_TEST_MMPROJ") == nullptr);
    auto run_t = [&](bool (*fn)(), bool is_skip = false) {
        bool r = fn();
        if (!r) { ++n_fail; }
        else if (is_skip) { ++n_skip; }
        else { ++n_pass; }
    };
    run_t(test_auto_cpu_threads);
    run_t(test_mxfp4_avx512_parity);
    run_t(test_mxfp4_cpu_gpu_parity);
    run_t(test_grouped_gpu_vs_cpu_mxfp4);
    run_t(test_gdp_recurrence_parity);
    run_t(test_dsa_radix_topk_and_mqa);
    run_t(test_fp8_block32_linear);
    run_t(test_grouped_cpu_mxfp4);
    run_t(test_sk_gpu_vs_cpu_parity);
    run_t(test_parallel_moe_router);
    run_t(test_kquant_cuda_and_cpu_parity);
    run_t(test_fused_q8_epilogues);
    run_t(test_mqa16_and_256k_dsa_topk);
    run_t(test_peer_direct_signal_mxfp4, peer_will_skip);
    run_t(test_q8_1_subnormal_zero);
    run_t(test_mxfp4_w1_grouped_non_mult16);
    run_t(test_router_topk_nonfinite_logits);
    run_t(test_prefix_kv_invalidation);
    run_t(test_elastic_vmm, elastic_will_skip);
    run_t(test_eprof_peer_interleave_placement);
    run_t(test_gpu_sampling);
    run_t(test_mxfp4_tc_grouped_parity);
    run_t(test_mmproj_gguf, mmproj_will_skip);
    run_t(test_dsa_indexer_tc_parity);
    run_t(test_dense_bf16_prefill_cache);
    run_t(test_dsa_kv_quant_parity);
    run_t(test_mtp_spec_sampling_single_step);
    run_t(test_mtp_spec_sampling_chain);
    run_t(test_tekken_consecutive_turns);
    run_t(test_phase4b4_kernels);
    run_t(test_phase4b5_kernels);
    run_t(test_phase5b_batched_and_topk);
    run_t(test_phase5c_idx_kv_q8);
    run_t(test_phase5d_vnni_panel_and_prefill_topk);
    run_t(test_phase5e_multislot_prefix_and_sampling);
    run_t(test_dsa_topk_zero_tie_edge_cases);
    run_t(test_phase6_dirty_merge_and_http_parsers);
    run_t(test_phase8_kernels);
    run_t(test_phase9_kernels);
    run_t(test_phase9b1_kernels);
    run_t(test_phase9b2_mailbox);
    run_t(test_phase9b3_fused_decode);
    run_t(test_phase9b4_paged_dsa);
    run_t(test_phase10c_decode_kernels);
    run_t(test_phase12_kernels);
    run_t(test_phase13a_w2_colmajor);
    run_t(test_phase13c_gdp_wmma_wy);
    run_t(test_phase13d_argmax_conf);
    run_t(test_http_image_route_11017);
    run_t(test_gdp_halo_plan_11047);
    run_t(test_decode_serve_path);
    run_t(test_serve_hold_bounds);
    run_t(test_random_default_seed);
    run_t(test_ncx_tmax_clamp_11238);
    run_t(test_iq1s_codec_parity);
    run_t(test_gdp_recurrence_block_11642);
    run_t(test_kv_ssd_spill_e12);
    std::printf("[SUMMARY] passed=%d failed=%d skipped=%d (total=%d)\n",
                n_pass, n_fail, n_skip, n_pass + n_fail + n_skip);
    std::printf("ALL UNIT TESTS: %s\n", (n_fail == 0) ? "PASS" : "FAIL");
    return (n_fail == 0) ? 0 : 1;
}
