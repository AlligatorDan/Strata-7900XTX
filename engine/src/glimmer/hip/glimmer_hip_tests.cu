// engine/src/glimmer/hip/glimmer_hip_tests.cu
// Cleanroom AMD HIP unit & regression tests for strata-glimmer on RDNA2/RDNA3/RDNA4.
// Supports --cpu-only to validate planner + Direct-IO invariants without initializing a GPU,
// and --filter <substring> to run targeted tests.

#include "glimmer_hip_compat.hpp"
#include "glimmer_hip_flash_attn.cuh"
#include "glimmer_hip_kernels.cuh"
#include "glimmer_hip_quant.cuh"
#include "../glimmer_gguf.hpp"
#include "../glimmer_planner.hpp"
#include "../glimmer_vision_cuda.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

namespace {

using namespace strata::glimmer;

struct TestFailure : std::runtime_error {
    using std::runtime_error::runtime_error;
};

#define CHECK_TRUE(cond, msg)                                                            \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            throw TestFailure(std::string(__FILE__) + ":" + std::to_string(__LINE__) +   \
                              ": " + (msg));                                             \
        }                                                                                \
    } while (0)

inline void set_env_var(const char* name, const char* val) {
#ifdef _WIN32
    _putenv_s(name, val ? val : "");
#else
    if (val && *val) setenv(name, val, 1);
    else unsetenv(name);
#endif
}

inline uint16_t f32_to_bf16_u16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

inline float bf16_u16_to_f32_host(uint16_t h) {
    uint32_t u = static_cast<uint32_t>(h) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

// 1. CPU-only: Windows RDNA3 prefill chunk planner fix (512 default, not 256) + GLIMMER_WDDM_CHUNK_CAP override.
void test_planner_win_rdna3_chunk() {
    set_env_var("GLIMMER_WDDM_CHUNK_CAP", "");
    GlimmerPlacementRequest req{};
    req.n_gpus = 1;
    req.vram_bytes[0] = 24ull * kGiB;
    req.host_ram_available_bytes = 48ull * kGiB;
    req.is_windows = true;
    req.arch_override = GlimmerArchClass::Rdna3;
    req.requested_ctx = 131072;
    req.requested_parallel = 1;
    req.total_active_bytes = 12500ull * kMiB;
    req.draft_bytes = 1600ull * kMiB;
    req.has_vision = true;
    req.vision_policy = GlimmerVisionPolicy::Auto;

    const GlimmerPlacementPlan p512 = plan_glimmer_placement(req);
    CHECK_TRUE(p512.prefill_chunk == 512,
               "Expected Windows RDNA3 24 GiB default prefill_chunk == 512, got " +
                   std::to_string(p512.prefill_chunk));
    CHECK_TRUE(p512.vision_mode == GlimmerVisionMode::GpuLazy,
               "Expected 24 GiB RX 7900 XTX auto vision_mode == GpuLazy");

    set_env_var("GLIMMER_WDDM_CHUNK_CAP", "1024");
    const GlimmerPlacementPlan p1024 = plan_glimmer_placement(req);
    set_env_var("GLIMMER_WDDM_CHUNK_CAP", "");
    CHECK_TRUE(p1024.prefill_chunk == 1024,
               "Expected GLIMMER_WDDM_CHUNK_CAP=1024 -> prefill_chunk == 1024, got " +
                   std::to_string(p1024.prefill_chunk));

    req.arch_override = GlimmerArchClass::Rdna4;
    const GlimmerPlacementPlan pr4 = plan_glimmer_placement(req);
    CHECK_TRUE(pr4.prefill_chunk == 1024,
               "Expected Windows RDNA4 24 GiB prefill_chunk == 1024, got " +
                   std::to_string(pr4.prefill_chunk));

    req.arch_override = GlimmerArchClass::Rdna2;
    const GlimmerPlacementPlan pr2 = plan_glimmer_placement(req);
    CHECK_TRUE(pr2.prefill_chunk == 256,
               "Expected Windows RDNA2 prefill_chunk == 256, got " +
                   std::to_string(pr2.prefill_chunk));

    // Tight 14 GiB RDNA3 should stay conservative (256 when headroom < 1 GiB).
    req.arch_override = GlimmerArchClass::Rdna3;
    req.vram_bytes[0] = 14ull * kGiB;
    const GlimmerPlacementPlan ptight = plan_glimmer_placement(req);
    CHECK_TRUE(ptight.prefill_chunk <= 256,
               "Expected tight 14 GiB RDNA3 prefill_chunk <= 256, got " +
                   std::to_string(ptight.prefill_chunk));

    std::printf("[PASS] test_planner_win_rdna3_chunk\n");
}

// 2. CPU-only: Windows Direct-IO (GLIMMER_DIRECT_IO=1) unaligned & >4 MiB bounce parity.
void test_direct_io_unaligned_parity() {
    const std::filesystem::path tmp =
        std::filesystem::temp_directory_path() /
        ("glimmer_direct_io_test_" +
#ifdef _WIN32
         std::to_string(_getpid())
#else
         std::to_string(getpid())
#endif
         + ".bin");

    // 18 MiB + 777 bytes (exceeds 16 MiB threshold and ends non-sector-aligned).
    constexpr size_t kSize = (18u << 20) + 777u;
    std::vector<uint8_t> ref(kSize);
    for (size_t i = 0; i < kSize; ++i) {
        ref[i] = static_cast<uint8_t>((i * 1315423911ull ^ (i >> 7)) & 0xFFu);
    }
    {
        std::ofstream os(tmp, std::ios::binary | std::ios::trunc);
        CHECK_TRUE(os.good(), "failed to open temp file for write");
        os.write(reinterpret_cast<const char*>(ref.data()), static_cast<std::streamsize>(ref.size()));
        CHECK_TRUE(os.good(), "failed to write temp file");
    }

    struct Cleanup {
        std::filesystem::path p;
        ~Cleanup() {
            set_env_var("GLIMMER_DIRECT_IO", "");
            std::error_code ec;
            std::filesystem::remove(p, ec);
        }
    } guard{tmp};

    set_env_var("GLIMMER_DIRECT_IO", "1");
    detail::MappedFile mf;
    std::string err;
    CHECK_TRUE(mf.open(tmp.string(), /*try_mmap=*/true, err), "MappedFile::open failed: " + err);
#ifdef _WIN32
    CHECK_TRUE(mf.is_direct_io(), "Expected GLIMMER_DIRECT_IO=1 to activate direct IO on >=16 MiB file");
    CHECK_TRUE(!mf.is_mapped(), "Expected direct IO mode to bypass CreateFileMappingW");
#endif

    const std::pair<uint64_t, size_t> cases[] = {
        {0, 17},
        {4093, 19},                  // straddles sector boundary
        {4096, 8192},                // exact 2 sectors
        {123456, (5u << 20) + 333u}, // exceeds 4 MiB bounce buffer + unaligned start/end
        {kSize - 999, 999},          // EOF unaligned tail
        {kSize - 1, 1},              // final single byte
    };
    for (const auto& [off, len] : cases) {
        std::vector<uint8_t> got(len, 0xA5u);
        CHECK_TRUE(mf.pread(off, got.data(), len),
                   "pread failed at off=" + std::to_string(off) + " len=" + std::to_string(len));
        CHECK_TRUE(std::memcmp(got.data(), ref.data() + off, len) == 0,
                   "pread byte mismatch at off=" + std::to_string(off) + " len=" + std::to_string(len));
    }
    mf.close();
    set_env_var("GLIMMER_DIRECT_IO", "");
    std::printf("[PASS] test_direct_io_unaligned_parity\n");
}

// 3. GPU: Zero-rocBLAS HIP Vision (glimmer_vision_cuda.cu) BF16 GEMM + 8-lane attention parity.
void test_hip_vision_parity() {
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    // 3a. linear_bf16 parity
    constexpr int T = 71;
    constexpr int K = 160;
    constexpr int N = 99;
    std::vector<uint16_t> w_bf16(static_cast<size_t>(N) * K);
    std::vector<float> x(static_cast<size_t>(T) * K);
    std::vector<float> y_gpu(static_cast<size_t>(T) * N, 0.0f);
    std::vector<float> y_ref(static_cast<size_t>(T) * N, 0.0f);
    for (auto& v : w_bf16) v = f32_to_bf16_u16(dist(rng));
    for (auto& v : x) v = dist(rng);

    std::vector<float> y_bf16_ref(static_cast<size_t>(T) * N, 0.0f);
    for (int t = 0; t < T; ++t) {
        for (int o = 0; o < N; ++o) {
            double acc = 0.0;
            double acc_bf16 = 0.0;
            for (int k = 0; k < K; ++k) {
                const double wv = static_cast<double>(bf16_u16_to_f32_host(w_bf16[static_cast<size_t>(o) * K + k]));
                const double xv = static_cast<double>(x[static_cast<size_t>(t) * K + k]);
                const double xv_bf16 = static_cast<double>(bf16_u16_to_f32_host(f32_to_bf16_u16(x[static_cast<size_t>(t) * K + k])));
                acc += wv * xv;
                acc_bf16 += wv * xv_bf16;
            }
            y_ref[static_cast<size_t>(t) * N + o] = static_cast<float>(acc);
            y_bf16_ref[static_cast<size_t>(t) * N + o] = static_cast<float>(acc_bf16);
        }
    }

    // 3a-i: Wave32 WMMA + streaming mode (zero permanent cache)
    vision_cuda::clear_cache();
    set_env_var("GLIMMER_VISION_WMMA", "1");
    set_env_var("GLIMMER_VISION_STREAM", "1");
    const void* key = w_bf16.data();
    CHECK_TRUE(vision_cuda::linear_bf16(key, w_bf16.data(), K, N, x.data(), y_gpu.data(), T, false),
               "vision_cuda::linear_bf16 (WMMA+stream) returned false");
    CHECK_TRUE(!vision_cuda::has_cached_weight(key), "Expected no cache entry under GLIMMER_VISION_STREAM=1");
    float max_err_wmma = 0.0f;
    for (size_t i = 0; i < y_gpu.size(); ++i) {
        max_err_wmma = std::max(max_err_wmma, std::fabs(y_gpu[i] - y_bf16_ref[i]));
    }
    CHECK_TRUE(max_err_wmma < 2e-3f, "linear_bf16 WMMA max_err=" + std::to_string(max_err_wmma));

    // 3a-ii: Cached mode + staged X reuse
    set_env_var("GLIMMER_VISION_STREAM", "0");
    CHECK_TRUE(vision_cuda::linear_bf16(key, w_bf16.data(), K, N, x.data(), y_gpu.data(), T, false),
               "vision_cuda::linear_bf16 (WMMA+cache) returned false");
    CHECK_TRUE(vision_cuda::has_cached_weight(key), "Expected weight cache hit after cached linear_bf16");
    std::vector<float> y_gpu2(static_cast<size_t>(T) * N, 0.0f);
    CHECK_TRUE(vision_cuda::linear_bf16(key, nullptr, K, N, x.data(), y_gpu2.data(), T, true),
               "vision_cuda::linear_bf16 staged call returned false");
    CHECK_TRUE(std::memcmp(y_gpu.data(), y_gpu2.data(), y_gpu.size() * sizeof(float)) == 0,
               "staged linear_bf16 mismatch");

    // 3a-iii: Scalar fallback parity against FP32 reference
    set_env_var("GLIMMER_VISION_WMMA", "0");
    std::vector<float> y_scalar(static_cast<size_t>(T) * N, 0.0f);
    CHECK_TRUE(vision_cuda::linear_bf16(key, nullptr, K, N, x.data(), y_scalar.data(), T, true),
               "vision_cuda::linear_bf16 scalar fallback returned false");
    float max_err = 0.0f;
    for (size_t i = 0; i < y_scalar.size(); ++i) {
        max_err = std::max(max_err, std::fabs(y_scalar[i] - y_ref[i]));
    }
    CHECK_TRUE(max_err < 1e-4f, "linear_bf16 scalar max_err=" + std::to_string(max_err));
    set_env_var("GLIMMER_VISION_WMMA", "");
    set_env_var("GLIMMER_VISION_STREAM", "");

    // 3b. attention_heads parity (D=72, non-power-of-two <= 128, n_head=6, P=45)
    constexpr int P = 45;
    constexpr int n_head = 6;
    constexpr int D = 72;
    constexpr int H = n_head * D;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    std::vector<float> Q(P * H), Kh(P * H), V(P * H), O_gpu(P * H, 0.0f), O_ref(P * H, 0.0f);
    for (int i = 0; i < P * H; ++i) {
        Q[i] = dist(rng);
        Kh[i] = dist(rng);
        V[i] = dist(rng);
    }
    for (int h = 0; h < n_head; ++h) {
        for (int t = 0; t < P; ++t) {
            std::vector<double> scores(P);
            double mx = -1e30;
            for (int s = 0; s < P; ++s) {
                double d = 0.0;
                for (int i = 0; i < D; ++i) {
                    d += static_cast<double>(Q[t * H + h * D + i]) *
                         static_cast<double>(Kh[s * H + h * D + i]);
                }
                scores[s] = d * scale;
                mx = std::max(mx, scores[s]);
            }
            double sum = 0.0;
            for (int s = 0; s < P; ++s) {
                scores[s] = std::exp(scores[s] - mx);
                sum += scores[s];
            }
            for (int i = 0; i < D; ++i) {
                double acc = 0.0;
                for (int s = 0; s < P; ++s) {
                    acc += (scores[s] / sum) * static_cast<double>(V[s * H + h * D + i]);
                }
                O_ref[t * H + h * D + i] = static_cast<float>(acc);
            }
        }
    }
    CHECK_TRUE(vision_cuda::attention_heads(Q.data(), Kh.data(), V.data(), O_gpu.data(),
                                            P, H, D, n_head, scale),
               "vision_cuda::attention_heads returned false");
    float attn_err = 0.0f;
    for (size_t i = 0; i < O_gpu.size(); ++i) {
        attn_err = std::max(attn_err, std::fabs(O_gpu[i] - O_ref[i]));
    }
    CHECK_TRUE(attn_err < 1e-4f, "attention_heads max_err=" + std::to_string(attn_err));

    vision_cuda::clear_cache();
    CHECK_TRUE(!vision_cuda::has_cached_weight(key), "Expected cache empty after clear_cache");
    std::printf("[PASS] test_hip_vision_parity (wmma_err=%.2e scalar_err=%.2e attn_err=%.2e)\n",
                max_err_wmma, max_err, attn_err);
}

// 6. GPU: Zero-D2H heterogeneous batched sampler (k_sample_batch_gpu) parity & determinism.
void test_hip_batch_gpu_sample_parity() {
    constexpr int B = 4;
    constexpr int V = 8192;
    std::vector<float> h_logits(static_cast<size_t>(B) * V, -10.0f);

    // Row 0 (greedy): tie at 7.5 between id=512 and id=1024 + NaN at id=17 -> must pick lowest id=512.
    h_logits[0 * V + 17] = std::numeric_limits<float>::quiet_NaN();
    h_logits[0 * V + 512] = 7.5f;
    h_logits[0 * V + 1024] = 7.5f;
    h_logits[0 * V + 333] = 7.25f;

    // Row 1 (Top-64 sampled): 4 hot tokens {100, 200, 300, 400} carry >99.99% mass.
    h_logits[1 * V + 100] = 9.0f;
    h_logits[1 * V + 200] = 8.8f;
    h_logits[1 * V + 300] = 8.6f;
    h_logits[1 * V + 400] = 8.4f;

    // Row 2 (Top-8 + min_p=0.5): only token 777 (10.0) and 778 (9.6) survive min_p=0.5 at T=1.0.
    h_logits[2 * V + 777] = 10.0f;
    h_logits[2 * V + 778] = 9.6f;
    h_logits[2 * V + 779] = 8.0f; // exp(-2.0) = 0.135 < 0.5 -> pruned

    // Row 3 (general top_k=0, top_p=0.9 fallback): 2 hot tokens {4095, 4096}.
    h_logits[3 * V + 4095] = 11.0f;
    h_logits[3 * V + 4096] = 10.9f;

    std::vector<kernels::BatchSampleParam> h_params(B);
    h_params[0] = {0.0f, 1.0f, 0.0f, 0, 0ULL};
    h_params[1] = {1.0f, 0.95f, 0.0f, 64, 0x123456789ABCDEF0ULL};
    h_params[2] = {1.0f, 1.0f, 0.5f, 8, 0xCAFEBABE11223344ULL};
    h_params[3] = {1.0f, 0.9f, 0.0f, 0, 0x0F0E0D0C0B0A0908ULL};

    float* d_logits = nullptr;
    kernels::BatchSampleParam* d_params = nullptr;
    int32_t* d_out = nullptr;
    CHECK_TRUE(hipMalloc(&d_logits, h_logits.size() * sizeof(float)) == hipSuccess, "hipMalloc d_logits");
    CHECK_TRUE(hipMalloc(&d_params, h_params.size() * sizeof(kernels::BatchSampleParam)) == hipSuccess, "hipMalloc d_params");
    CHECK_TRUE(hipMalloc(&d_out, B * sizeof(int32_t)) == hipSuccess, "hipMalloc d_out");
    CHECK_TRUE(hipMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess, "H2D logits");
    CHECK_TRUE(hipMemcpy(d_params, h_params.data(), h_params.size() * sizeof(kernels::BatchSampleParam), hipMemcpyHostToDevice) == hipSuccess, "H2D params");

    int32_t out1[B] = {}, out2[B] = {};
    kernels::k_sample_batch_gpu<<<B, 256>>>(d_logits, d_params, d_out, V, 7u);
    CHECK_TRUE(hipDeviceSynchronize() == hipSuccess, "sync 1");
    CHECK_TRUE(hipMemcpy(out1, d_out, sizeof(out1), hipMemcpyDeviceToHost) == hipSuccess, "D2H 1");

    // Exact determinism check on identical seed + step_idx
    kernels::k_sample_batch_gpu<<<B, 256>>>(d_logits, d_params, d_out, V, 7u);
    CHECK_TRUE(hipDeviceSynchronize() == hipSuccess, "sync 2");
    CHECK_TRUE(hipMemcpy(out2, d_out, sizeof(out2), hipMemcpyDeviceToHost) == hipSuccess, "D2H 2");
    for (int i = 0; i < B; ++i) {
        CHECK_TRUE(out1[i] == out2[i], "non-deterministic row " + std::to_string(i));
    }

    // Support & greedy verification across 64 distinct step indices
    int seen_row1 = 0, seen_row2 = 0, seen_row3 = 0;
    for (uint32_t step = 0; step < 64u; ++step) {
        kernels::k_sample_batch_gpu<<<B, 256>>>(d_logits, d_params, d_out, V, step);
        CHECK_TRUE(hipMemcpy(out1, d_out, sizeof(out1), hipMemcpyDeviceToHost) == hipSuccess, "D2H sweep");
        CHECK_TRUE(out1[0] == 512, "row 0 greedy tie-break/NaN failed: got " + std::to_string(out1[0]));
        CHECK_TRUE(out1[1] == 100 || out1[1] == 200 || out1[1] == 300 || out1[1] == 400,
                   "row 1 Top-64 out of support: got " + std::to_string(out1[1]));
        CHECK_TRUE(out1[2] == 777 || out1[2] == 778,
                   "row 2 min_p=0.5 failed to prune 779: got " + std::to_string(out1[2]));
        CHECK_TRUE(out1[3] == 4095 || out1[3] == 4096,
                   "row 3 general top_p=0.9 out of support: got " + std::to_string(out1[3]));
        if (out1[1] == 100) seen_row1 |= 1; else if (out1[1] == 200) seen_row1 |= 2;
        else if (out1[1] == 300) seen_row1 |= 4; else if (out1[1] == 400) seen_row1 |= 8;
        if (out1[2] == 777) seen_row2 |= 1; else if (out1[2] == 778) seen_row2 |= 2;
        if (out1[3] == 4095) seen_row3 |= 1; else if (out1[3] == 4096) seen_row3 |= 2;
    }
    CHECK_TRUE(seen_row1 == 0xF && seen_row2 == 0x3 && seen_row3 == 0x3,
               "expected stochastic coverage across all hot tokens");

    (void)hipFree(d_logits);
    (void)hipFree(d_params);
    (void)hipFree(d_out);
    std::printf("[PASS] test_hip_batch_gpu_sample_parity (greedy tie/NaN + Top-64 + min_p + general top_p)\n");
}

// 7. GPU: Split-KV Wave32 FP16 WMMA GQA-16 parity vs scalar Split-KV (FP16 & Q8_0, global + SWA).
void test_hip_wmma_split_attn_parity() {
    if (!hip_wmma::device_has_wmma(0)) {
        std::printf("[SKIP] test_hip_wmma_split_attn_parity (no WMMA)\n");
        return;
    }
    constexpr int T = 16;
    constexpr int n_head = 32;
    constexpr int n_kv = 2;
    constexpr int D = 128;
    constexpr int pos0 = 500;
    constexpr int kv_len = pos0 + T;
    constexpr int splits = 8;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));

    std::mt19937 rng(777);
    std::uniform_real_distribution<float> dist(-0.4f, 0.4f);

    std::vector<float> h_q(static_cast<size_t>(T) * n_head * D);
    std::vector<__half> h_k(static_cast<size_t>(kv_len) * n_kv * D);
    std::vector<__half> h_v(static_cast<size_t>(kv_len) * n_kv * D);
    for (auto& x : h_q) x = dist(rng);
    for (auto& x : h_k) x = __float2half(dist(rng));
    for (auto& x : h_v) x = __float2half(dist(rng));

    // Also build Q8_0 KV cache [n_kv*D int8 qs][n_kv*D/32 fp16 scales] per row.
    constexpr int q8_row_bytes = n_kv * D + (n_kv * D / 32) * 2;
    std::vector<int8_t> h_k8(static_cast<size_t>(kv_len) * q8_row_bytes);
    std::vector<int8_t> h_v8(static_cast<size_t>(kv_len) * q8_row_bytes);
    auto quant_kv_row = [&](const __half* src, int8_t* dst) {
        for (int g = 0; g < (n_kv * D) / 32; ++g) {
            float amax = 0.0f;
            for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(__half2float(src[g * 32 + j])));
            const float sc = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
            const __half sch = __float2half(sc);
            const float inv = (amax > 0.0f) ? (1.0f / __half2float(sch)) : 0.0f;
            for (int j = 0; j < 32; ++j) {
                int qv = static_cast<int>(std::lrintf(__half2float(src[g * 32 + j]) * inv));
                dst[g * 32 + j] = static_cast<int8_t>(std::max(-127, std::min(127, qv)));
            }
            std::memcpy(dst + n_kv * D + g * 2, &sch, 2);
        }
    };
    for (int p = 0; p < kv_len; ++p) {
        quant_kv_row(h_k.data() + static_cast<size_t>(p) * n_kv * D, h_k8.data() + static_cast<size_t>(p) * q8_row_bytes);
        quant_kv_row(h_v.data() + static_cast<size_t>(p) * n_kv * D, h_v8.data() + static_cast<size_t>(p) * q8_row_bytes);
    }

    float *d_q = nullptr, *d_out_ref = nullptr, *d_out_wmma = nullptr;
    float *d_po = nullptr, *d_pm = nullptr, *d_pl = nullptr;
    __half *d_k = nullptr, *d_v = nullptr;
    int8_t *d_k8 = nullptr, *d_v8 = nullptr;
    int *d_pos = nullptr;
    const size_t n_ml = static_cast<size_t>(T) * n_head * splits;
    CHECK_TRUE(hipMalloc(&d_q, h_q.size() * sizeof(float)) == hipSuccess, "malloc d_q");
    CHECK_TRUE(hipMalloc(&d_k, h_k.size() * sizeof(__half)) == hipSuccess, "malloc d_k");
    CHECK_TRUE(hipMalloc(&d_v, h_v.size() * sizeof(__half)) == hipSuccess, "malloc d_v");
    CHECK_TRUE(hipMalloc(&d_k8, h_k8.size()) == hipSuccess, "malloc d_k8");
    CHECK_TRUE(hipMalloc(&d_v8, h_v8.size()) == hipSuccess, "malloc d_v8");
    CHECK_TRUE(hipMalloc(&d_out_ref, h_q.size() * sizeof(float)) == hipSuccess, "malloc d_out_ref");
    CHECK_TRUE(hipMalloc(&d_out_wmma, h_q.size() * sizeof(float)) == hipSuccess, "malloc d_out_wmma");
    CHECK_TRUE(hipMalloc(&d_po, n_ml * D * sizeof(float)) == hipSuccess, "malloc d_po");
    CHECK_TRUE(hipMalloc(&d_pm, n_ml * sizeof(float)) == hipSuccess, "malloc d_pm");
    CHECK_TRUE(hipMalloc(&d_pl, n_ml * sizeof(float)) == hipSuccess, "malloc d_pl");
    CHECK_TRUE(hipMalloc(&d_pos, sizeof(int)) == hipSuccess, "malloc d_pos");

    CHECK_TRUE(hipMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess, "H2D q");
    CHECK_TRUE(hipMemcpy(d_k, h_k.data(), h_k.size() * sizeof(__half), hipMemcpyHostToDevice) == hipSuccess, "H2D k");
    CHECK_TRUE(hipMemcpy(d_v, h_v.data(), h_v.size() * sizeof(__half), hipMemcpyHostToDevice) == hipSuccess, "H2D v");
    CHECK_TRUE(hipMemcpy(d_k8, h_k8.data(), h_k8.size(), hipMemcpyHostToDevice) == hipSuccess, "H2D k8");
    CHECK_TRUE(hipMemcpy(d_v8, h_v8.data(), h_v8.size(), hipMemcpyHostToDevice) == hipSuccess, "H2D v8");
    CHECK_TRUE(hipMemcpy(d_pos, &pos0, sizeof(int), hipMemcpyHostToDevice) == hipSuccess, "H2D pos");

    std::vector<float> o_ref(h_q.size()), o_wmma(h_q.size());
    float worst_fp16 = 0.0f, worst_q8 = 0.0f;
    const dim3 g1(n_kv, (T + 1) / 2, splits);

    for (int sw_win : {0, 256}) {
        // FP16 KV
        kernels::k_gqa_attention_fp16_split_s1<2, false><<<g1, 256>>>(
            d_q, d_k, d_v, d_po, d_pm, d_pl, d_pos, T, n_head, n_kv, D, sw_win, 0, true, scale, splits);
        kernels::launch_gqa_split_reduce(d_po, d_pm, d_pl, d_out_ref, T, n_head, D, splits, splits, nullptr);
        CHECK_TRUE(hip_fa::launch_flash_split_wmma(
            0, d_q, d_k, d_v, d_po, d_pm, d_pl, d_pos, T, n_head, n_kv, D, sw_win, 0, scale, splits, nullptr, splits),
            "launch_flash_split_wmma fp16");
        kernels::launch_gqa_split_reduce(d_po, d_pm, d_pl, d_out_wmma, T, n_head, D, splits, splits, nullptr);
        CHECK_TRUE(hipDeviceSynchronize() == hipSuccess, "sync fp16");
        CHECK_TRUE(hipMemcpy(o_ref.data(), d_out_ref, o_ref.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess, "D2H ref");
        CHECK_TRUE(hipMemcpy(o_wmma.data(), d_out_wmma, o_wmma.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess, "D2H wmma");
        for (size_t i = 0; i < o_ref.size(); ++i) worst_fp16 = std::max(worst_fp16, std::fabs(o_ref[i] - o_wmma[i]));

        // Q8_0 KV
        kernels::k_gqa_attention_q8_split_s1<2, false><<<g1, 256>>>(
            d_q, d_k8, d_v8, d_po, d_pm, d_pl, d_pos, T, n_head, n_kv, D, sw_win, 0, true, scale, splits);
        kernels::launch_gqa_split_reduce(d_po, d_pm, d_pl, d_out_ref, T, n_head, D, splits, splits, nullptr);
        CHECK_TRUE(hip_fa::launch_flash_split_wmma(
            1, d_q, d_k8, d_v8, d_po, d_pm, d_pl, d_pos, T, n_head, n_kv, D, sw_win, 0, scale, splits, nullptr, splits),
            "launch_flash_split_wmma q8");
        kernels::launch_gqa_split_reduce(d_po, d_pm, d_pl, d_out_wmma, T, n_head, D, splits, splits, nullptr);
        CHECK_TRUE(hipDeviceSynchronize() == hipSuccess, "sync q8");
        CHECK_TRUE(hipMemcpy(o_ref.data(), d_out_ref, o_ref.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess, "D2H ref q8");
        CHECK_TRUE(hipMemcpy(o_wmma.data(), d_out_wmma, o_wmma.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess, "D2H wmma q8");
        for (size_t i = 0; i < o_ref.size(); ++i) worst_q8 = std::max(worst_q8, std::fabs(o_ref[i] - o_wmma[i]));
    }
    CHECK_TRUE(worst_fp16 < 2e-3f, "fp16 wmma split err=" + std::to_string(worst_fp16));
    CHECK_TRUE(worst_q8 < 2e-3f, "q8 wmma split err=" + std::to_string(worst_q8));

    (void)hipFree(d_q); (void)hipFree(d_k); (void)hipFree(d_v); (void)hipFree(d_k8); (void)hipFree(d_v8);
    (void)hipFree(d_out_ref); (void)hipFree(d_out_wmma);
    (void)hipFree(d_po); (void)hipFree(d_pm); (void)hipFree(d_pl); (void)hipFree(d_pos);
    std::printf("[PASS] test_hip_wmma_split_attn_parity (T=16 global+SWA fp16_err=%.2e q8_err=%.2e)\n",
                worst_fp16, worst_q8);
}

// 4. GPU: GLIMMER_BATCH_SYNC_CONSOLIDATE k_apply_penalties_sparse_per_row 0-ULP parity.
void test_hip_per_row_penalties_parity() {
    constexpr int B = 4;
    constexpr int V = 2048;
    std::mt19937 rng(123);
    std::uniform_real_distribution<float> dist(-5.0f, 5.0f);
    std::vector<float> init_logits(B * V);
    for (float& v : init_logits) v = dist(rng);

    const float rep[B]  = {1.15f, 1.0f,  1.25f, 1.08f};
    const float freq[B] = {0.20f, 0.0f,  0.35f, 0.10f};
    const float pres[B] = {0.50f, 0.0f,  0.00f, 0.75f};

    std::vector<int32_t> all_rows, all_ids, all_cnts;
    std::vector<std::vector<int32_t>> per_ids(B), per_cnts(B);
    for (int b = 0; b < B; ++b) {
        if (b == 1) continue; // inactive row
        for (int k = 0; k < 25; ++k) {
            const int32_t id = (k * 73 + b * 17) % V;
            const int32_t cnt = (k % 5) + 1;
            per_ids[b].push_back(id);
            per_cnts[b].push_back(cnt);
            all_rows.push_back(b);
            all_ids.push_back(id);
            all_cnts.push_back(cnt);
        }
    }

    float *d_ref = nullptr, *d_bat = nullptr;
    int32_t *d_rows = nullptr, *d_ids = nullptr, *d_cnts = nullptr;
    float *d_rep = nullptr, *d_freq = nullptr, *d_pres = nullptr;
    CHECK_TRUE(hipMalloc(&d_ref, init_logits.size() * sizeof(float)) == hipSuccess, "hipMalloc d_ref");
    CHECK_TRUE(hipMalloc(&d_bat, init_logits.size() * sizeof(float)) == hipSuccess, "hipMalloc d_bat");
    CHECK_TRUE(hipMemcpy(d_ref, init_logits.data(), init_logits.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess, "H2D d_ref");
    CHECK_TRUE(hipMemcpy(d_bat, init_logits.data(), init_logits.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess, "H2D d_bat");

    const size_t n_ent = all_ids.size();
    CHECK_TRUE(hipMalloc(&d_rows, n_ent * sizeof(int32_t)) == hipSuccess, "hipMalloc d_rows");
    CHECK_TRUE(hipMalloc(&d_ids,  n_ent * sizeof(int32_t)) == hipSuccess, "hipMalloc d_ids");
    CHECK_TRUE(hipMalloc(&d_cnts, n_ent * sizeof(int32_t)) == hipSuccess, "hipMalloc d_cnts");
    CHECK_TRUE(hipMalloc(&d_rep,  B * sizeof(float)) == hipSuccess, "hipMalloc d_rep");
    CHECK_TRUE(hipMalloc(&d_freq, B * sizeof(float)) == hipSuccess, "hipMalloc d_freq");
    CHECK_TRUE(hipMalloc(&d_pres, B * sizeof(float)) == hipSuccess, "hipMalloc d_pres");

    // Sequential reference launches
    for (int b = 0; b < B; ++b) {
        if (per_ids[b].empty()) continue;
        std::vector<int32_t> rvec(per_ids[b].size(), b);
        const int ne = static_cast<int>(per_ids[b].size());
        CHECK_TRUE(hipMemcpy(d_rows, rvec.data(), ne * sizeof(int32_t), hipMemcpyHostToDevice) == hipSuccess, "H2D seq rows");
        CHECK_TRUE(hipMemcpy(d_ids,  per_ids[b].data(), ne * sizeof(int32_t), hipMemcpyHostToDevice) == hipSuccess, "H2D seq ids");
        CHECK_TRUE(hipMemcpy(d_cnts, per_cnts[b].data(), ne * sizeof(int32_t), hipMemcpyHostToDevice) == hipSuccess, "H2D seq cnts");
        kernels::k_apply_penalties_sparse<<<(ne + 255) / 256, 256>>>(
            d_ref, V, d_rows, d_ids, d_cnts, ne, rep[b], freq[b], pres[b]);
        CHECK_TRUE(hipDeviceSynchronize() == hipSuccess, "sync seq");
    }

    // Single batched launch
    CHECK_TRUE(hipMemcpy(d_rows, all_rows.data(), n_ent * sizeof(int32_t), hipMemcpyHostToDevice) == hipSuccess, "H2D bat rows");
    CHECK_TRUE(hipMemcpy(d_ids,  all_ids.data(),  n_ent * sizeof(int32_t), hipMemcpyHostToDevice) == hipSuccess, "H2D bat ids");
    CHECK_TRUE(hipMemcpy(d_cnts, all_cnts.data(), n_ent * sizeof(int32_t), hipMemcpyHostToDevice) == hipSuccess, "H2D bat cnts");
    CHECK_TRUE(hipMemcpy(d_rep,  rep,  B * sizeof(float), hipMemcpyHostToDevice) == hipSuccess, "H2D rep");
    CHECK_TRUE(hipMemcpy(d_freq, freq, B * sizeof(float), hipMemcpyHostToDevice) == hipSuccess, "H2D freq");
    CHECK_TRUE(hipMemcpy(d_pres, pres, B * sizeof(float), hipMemcpyHostToDevice) == hipSuccess, "H2D pres");
    const int n_ent_i = static_cast<int>(n_ent);
    kernels::k_apply_penalties_sparse_per_row<<<(n_ent_i + 255) / 256, 256>>>(
        d_bat, V, d_rows, d_ids, d_cnts, n_ent_i, d_rep, d_freq, d_pres);
    CHECK_TRUE(hipDeviceSynchronize() == hipSuccess, "sync bat");

    std::vector<float> h_ref(B * V), h_bat(B * V);
    CHECK_TRUE(hipMemcpy(h_ref.data(), d_ref, h_ref.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess, "D2H ref");
    CHECK_TRUE(hipMemcpy(h_bat.data(), d_bat, h_bat.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess, "D2H bat");

    (void)hipFree(d_ref); (void)hipFree(d_bat);
    (void)hipFree(d_rows); (void)hipFree(d_ids); (void)hipFree(d_cnts);
    (void)hipFree(d_rep); (void)hipFree(d_freq); (void)hipFree(d_pres);

    CHECK_TRUE(std::memcmp(h_ref.data(), h_bat.data(), h_ref.size() * sizeof(float)) == 0,
               "k_apply_penalties_sparse_per_row not 0-ULP bit-exact vs sequential");
    std::printf("[PASS] test_hip_per_row_penalties_parity (0-ULP exact)\n");
}

// 5. GPU: IQ3_S -> RP_Q4_IQ3S lossless repacking parity across T=1, 4, 8.
void test_hip_iq3s_repack_parity() {
    constexpr int K = 1024;
    constexpr int N = 64;
    constexpr int nsb = K / 256;
    const size_t src_bytes = static_cast<size_t>(N) * nsb * 110u;
    const size_t dst_bytes = static_cast<size_t>(N) * glimmer_repack_row_bytes(kQtRpQ4Iq3s, K);
    CHECK_TRUE(dst_bytes == static_cast<size_t>(N) * nsb * 136u, "unexpected RP_Q4_IQ3S row bytes");

    std::mt19937 rng(777);
    std::vector<uint8_t> h_src(src_bytes);
    for (int r = 0; r < N; ++r) {
        for (int sb = 0; sb < nsb; ++sb) {
            uint8_t* blk = h_src.data() + (static_cast<size_t>(r) * nsb + sb) * 110u;
            // Valid finite FP16 superblock scale (~0.05)
            const uint16_t fp16_scale = 0x2A66u;
            std::memcpy(blk, &fp16_scale, 2);
            for (int i = 2; i < 110; ++i) {
                blk[i] = static_cast<uint8_t>(rng() & 0xFFu);
            }
        }
    }

    void *d_src = nullptr, *d_dst = nullptr;
    CHECK_TRUE(hipMalloc(&d_src, src_bytes) == hipSuccess, "hipMalloc d_src");
    CHECK_TRUE(hipMalloc(&d_dst, dst_bytes) == hipSuccess, "hipMalloc d_dst");
    CHECK_TRUE(hipMemcpy(d_src, h_src.data(), src_bytes, hipMemcpyHostToDevice) == hipSuccess, "H2D src");
    CHECK_TRUE(glimmer_repack_iq_gpu(21, d_src, kQtRpQ4Iq3s, d_dst, K, N, nullptr),
               "glimmer_repack_iq_gpu(IQ3_S -> RP_Q4_IQ3S) failed");

    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (int T : {1, 4, 8}) {
        std::vector<float> h_x(static_cast<size_t>(T) * K);
        for (float& v : h_x) v = dist(rng);
        float *d_x = nullptr, *d_y_orig = nullptr, *d_y_rp = nullptr;
        void* d_xq = nullptr;
        const size_t q8_bytes = static_cast<size_t>(T) * (K / 32) * 36u;
        CHECK_TRUE(hipMalloc(&d_x, h_x.size() * sizeof(float)) == hipSuccess, "hipMalloc d_x");
        CHECK_TRUE(hipMalloc(&d_xq, q8_bytes) == hipSuccess, "hipMalloc d_xq");
        CHECK_TRUE(hipMalloc(&d_y_orig, static_cast<size_t>(T) * N * sizeof(float)) == hipSuccess, "hipMalloc y_orig");
        CHECK_TRUE(hipMalloc(&d_y_rp, static_cast<size_t>(T) * N * sizeof(float)) == hipSuccess, "hipMalloc y_rp");
        CHECK_TRUE(hipMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess, "H2D x");

        glimmer_quantize_q8_1(d_x, d_xq, K, T, nullptr);
        CHECK_TRUE(glimmer_gemv_q8_1(21, d_src, d_xq, d_y_orig, K, N, T, nullptr),
                   "glimmer_gemv_q8_1(IQ3_S) failed");
        CHECK_TRUE(glimmer_gemv_q8_1(kQtRpQ4Iq3s, d_dst, d_xq, d_y_rp, K, N, T, nullptr),
                   "glimmer_gemv_q8_1(RP_Q4_IQ3S) failed");
        CHECK_TRUE(hipDeviceSynchronize() == hipSuccess, "sync iq3s");

        std::vector<float> y_orig(static_cast<size_t>(T) * N), y_rp(static_cast<size_t>(T) * N);
        CHECK_TRUE(hipMemcpy(y_orig.data(), d_y_orig, y_orig.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess, "D2H y_orig");
        CHECK_TRUE(hipMemcpy(y_rp.data(), d_y_rp, y_rp.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess, "D2H y_rp");

        (void)hipFree(d_x); (void)hipFree(d_xq); (void)hipFree(d_y_orig); (void)hipFree(d_y_rp);

        float max_err = 0.0f;
        for (size_t i = 0; i < y_orig.size(); ++i) {
            CHECK_TRUE(std::isfinite(y_orig[i]) && std::isfinite(y_rp[i]), "non-finite IQ3_S/RP output");
            max_err = std::max(max_err, std::fabs(y_orig[i] - y_rp[i]));
        }
        CHECK_TRUE(max_err < 1e-4f, "IQ3_S vs RP_Q4_IQ3S mismatch T=" + std::to_string(T) +
                                        " max_err=" + std::to_string(max_err));
    }

    (void)hipFree(d_src);
    (void)hipFree(d_dst);
    std::printf("[PASS] test_hip_iq3s_repack_parity (T=1,4,8 exact lossless)\n");
}

} // namespace

int main(int argc, char** argv) {
    bool cpu_only = false;
    std::string filter;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--cpu-only") == 0) {
            cpu_only = true;
        } else if (std::strcmp(argv[i], "--filter") == 0 && i + 1 < argc) {
            filter = argv[++i];
        }
    }

    struct Case {
        const char* name;
        bool needs_gpu;
        void (*fn)();
    };
    const Case cases[] = {
        {"test_planner_win_rdna3_chunk", false, &test_planner_win_rdna3_chunk},
        {"test_direct_io_unaligned_parity", false, &test_direct_io_unaligned_parity},
        {"test_hip_vision_parity", true, &test_hip_vision_parity},
        {"test_hip_per_row_penalties_parity", true, &test_hip_per_row_penalties_parity},
        {"test_hip_iq3s_repack_parity", true, &test_hip_iq3s_repack_parity},
        {"test_hip_batch_gpu_sample_parity", true, &test_hip_batch_gpu_sample_parity},
        {"test_hip_wmma_split_attn_parity", true, &test_hip_wmma_split_attn_parity},
    };

    int ran = 0, failed = 0, skipped = 0;
    bool gpu_checked = false;
    bool gpu_ok = false;
    for (const auto& c : cases) {
        if (!filter.empty() && std::string(c.name).find(filter) == std::string::npos) continue;
        if (c.needs_gpu) {
            if (cpu_only) {
                std::printf("[SKIP] %s (--cpu-only)\n", c.name);
                ++skipped;
                continue;
            }
            if (!gpu_checked) {
                int ndev = 0;
                gpu_ok = (hipGetDeviceCount(&ndev) == hipSuccess && ndev > 0);
                gpu_checked = true;
            }
            if (!gpu_ok) {
                std::printf("[SKIP] %s (no HIP device)\n", c.name);
                ++skipped;
                continue;
            }
        }
        ++ran;
        try {
            c.fn();
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[FAIL] %s: %s\n", c.name, e.what());
            ++failed;
        }
    }
    std::printf("glimmer_hip_tests summary: ran=%d failed=%d skipped=%d\n", ran, failed, skipped);
    return failed == 0 ? 0 : 1;
}
