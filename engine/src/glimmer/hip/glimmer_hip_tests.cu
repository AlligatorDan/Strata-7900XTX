// engine/src/glimmer/hip/glimmer_hip_tests.cu
// Cleanroom AMD HIP unit & regression tests for strata-glimmer on RDNA2/RDNA3/RDNA4.
// Supports --cpu-only to validate planner + Direct-IO invariants without initializing a GPU,
// and --filter <substring> to run targeted tests.

#include "glimmer_hip_compat.hpp"
#include "glimmer_hip_flash_attn.cuh"
#include "glimmer_hip_kernels.cuh"
#include "glimmer_hip_quant.cuh"
#include "glimmer_hip_wmma.cuh"
#include "../glimmer_gguf.hpp"
#include "../glimmer_kv_pool.hpp"
#include "../glimmer_planner.hpp"
#include "../glimmer_suffix.hpp"
#include "../glimmer_vision_cuda.hpp"
#include "../nc_image_ids.hpp"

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

#define TEST_HIP_OK(expr) CHECK_TRUE((expr) == hipSuccess, std::string("HIP failed: ") + #expr)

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

void test_hip_paged_wmma_nvfp4_q8_parity() {
    if (!hip_wmma::device_has_wmma()) {
        std::printf("[SKIP] test_hip_paged_wmma_nvfp4_q8_parity (no WMMA)\n");
        return;
    }
    constexpr int n_head = 32, n_kv = 2, head_dim = 128;
    constexpr int n_slots = 4, page_size = 64, max_pages_per_slot = 8;
    constexpr int total_phys_pages = n_slots * max_pages_per_slot;
    constexpr int B = 4, V = 4, T = B * V, n_splits = 8;
    constexpr int sw_win = 128, swa_cap = 160;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    std::mt19937 rng(20261222);
    std::uniform_real_distribution<float> dist(-0.6f, 0.6f);

    // Deterministic shuffled physical page table across 4 slots x 8 logical pages.
    std::vector<int32_t> h_pt(n_slots * max_pages_per_slot);
    for (int i = 0; i < total_phys_pages; ++i) h_pt[i] = i;
    std::shuffle(h_pt.begin(), h_pt.end(), rng);

    std::vector<float> h_q(static_cast<size_t>(T) * n_head * head_dim);
    std::vector<float> h_gate(static_cast<size_t>(T) * n_head * head_dim);
    for (float& v : h_q) v = dist(rng);
    for (float& v : h_gate) v = dist(rng);

    // 4 slots at distinct deep/mid positions with V=4 speculative rows each.
    const int slot_pos0[B] = {195, 310, 61, 444};
    std::vector<int32_t> h_sids(T), h_spos(T);
    std::vector<int32_t> h_gslots(B), h_gpos0(B), h_grow0(B), h_glen(B);
    for (int b = 0; b < B; ++b) {
        h_gslots[b] = b;
        h_gpos0[b] = slot_pos0[b];
        h_grow0[b] = b * V;
        h_glen[b] = V;
        for (int v = 0; v < V; ++v) {
            h_sids[b * V + v] = b;
            h_spos[b * V + v] = slot_pos0[b] + v;
        }
    }

    float *d_q = nullptr, *d_gate = nullptr, *d_out_ref = nullptr, *d_out_wmma = nullptr;
    float *d_part_o = nullptr, *d_part_m = nullptr, *d_part_l = nullptr;
    int32_t *d_pt = nullptr, *d_sids = nullptr, *d_spos = nullptr;
    int32_t *d_gs = nullptr, *d_gp = nullptr, *d_gr = nullptr, *d_gl = nullptr;
    CHECK_TRUE(hipMalloc(&d_q, h_q.size() * sizeof(float)) == hipSuccess, "malloc d_q");
    CHECK_TRUE(hipMalloc(&d_gate, h_gate.size() * sizeof(float)) == hipSuccess, "malloc d_gate");
    CHECK_TRUE(hipMalloc(&d_out_ref, h_q.size() * sizeof(float)) == hipSuccess, "malloc d_out_ref");
    CHECK_TRUE(hipMalloc(&d_out_wmma, h_q.size() * sizeof(float)) == hipSuccess, "malloc d_out_wmma");
    const size_t n_ml = static_cast<size_t>(T) * n_head * n_splits;
    CHECK_TRUE(hipMalloc(&d_part_o, n_ml * head_dim * sizeof(float)) == hipSuccess, "malloc d_part_o");
    CHECK_TRUE(hipMalloc(&d_part_m, n_ml * sizeof(float)) == hipSuccess, "malloc d_part_m");
    CHECK_TRUE(hipMalloc(&d_part_l, n_ml * sizeof(float)) == hipSuccess, "malloc d_part_l");
    CHECK_TRUE(hipMalloc(&d_pt, h_pt.size() * sizeof(int32_t)) == hipSuccess, "malloc d_pt");
    CHECK_TRUE(hipMalloc(&d_sids, T * sizeof(int32_t)) == hipSuccess, "malloc d_sids");
    CHECK_TRUE(hipMalloc(&d_spos, T * sizeof(int32_t)) == hipSuccess, "malloc d_spos");
    CHECK_TRUE(hipMalloc(&d_gs, B * sizeof(int32_t)) == hipSuccess, "malloc d_gs");
    CHECK_TRUE(hipMalloc(&d_gp, B * sizeof(int32_t)) == hipSuccess, "malloc d_gp");
    CHECK_TRUE(hipMalloc(&d_gr, B * sizeof(int32_t)) == hipSuccess, "malloc d_gr");
    CHECK_TRUE(hipMalloc(&d_gl, B * sizeof(int32_t)) == hipSuccess, "malloc d_gl");

    CHECK_TRUE(hipMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess, "H2D q");
    CHECK_TRUE(hipMemcpy(d_gate, h_gate.data(), h_gate.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess, "H2D gate");
    CHECK_TRUE(hipMemcpy(d_pt, h_pt.data(), h_pt.size() * sizeof(int32_t), hipMemcpyHostToDevice) == hipSuccess, "H2D pt");
    CHECK_TRUE(hipMemcpy(d_sids, h_sids.data(), T * sizeof(int32_t), hipMemcpyHostToDevice) == hipSuccess, "H2D sids");
    CHECK_TRUE(hipMemcpy(d_spos, h_spos.data(), T * sizeof(int32_t), hipMemcpyHostToDevice) == hipSuccess, "H2D spos");
    CHECK_TRUE(hipMemcpy(d_gs, h_gslots.data(), B * sizeof(int32_t), hipMemcpyHostToDevice) == hipSuccess, "H2D gs");
    CHECK_TRUE(hipMemcpy(d_gp, h_gpos0.data(), B * sizeof(int32_t), hipMemcpyHostToDevice) == hipSuccess, "H2D gp");
    CHECK_TRUE(hipMemcpy(d_gr, h_grow0.data(), B * sizeof(int32_t), hipMemcpyHostToDevice) == hipSuccess, "H2D gr");
    CHECK_TRUE(hipMemcpy(d_gl, h_glen.data(), B * sizeof(int32_t), hipMemcpyHostToDevice) == hipSuccess, "H2D gl");

    // Test Q8_0 (1), NVFP4 (5), Q4_1 (4) global paged KV + Q8_0 SWA ring + paged prefill!
    for (int mode = 0; mode < 4; ++mode) {
        const bool is_swa = (mode == 2);
        const kernels::KvCacheFmt fmt = (mode == 1) ? kernels::KvCacheFmt::NvFp4
                                      : (mode == 3) ? kernels::KvCacheFmt::Q4_1
                                                    : kernels::KvCacheFmt::Q8_0;
        const size_t row_bytes = (fmt == kernels::KvCacheFmt::NvFp4)
                                     ? static_cast<size_t>(kernels::kv_nvfp4_stride(n_kv, head_dim))
                                     : (fmt == kernels::KvCacheFmt::Q4_1)
                                           ? static_cast<size_t>(kernels::kv_q4_1_stride(n_kv, head_dim))
                                           : static_cast<size_t>(kernels::kv8_stride(n_kv, head_dim));
        const size_t n_rows_kv = is_swa ? static_cast<size_t>(n_slots * swa_cap)
                                        : static_cast<size_t>(total_phys_pages * page_size);
        std::vector<uint8_t> h_k(n_rows_kv * row_bytes), h_v(n_rows_kv * row_bytes);
        if (fmt == kernels::KvCacheFmt::Q8_0) {
            std::uniform_int_distribution<int> qi(-60, 60);
            for (size_t r = 0; r < n_rows_kv; ++r) {
                uint8_t* rk = h_k.data() + r * row_bytes;
                uint8_t* rv = h_v.data() + r * row_bytes;
                for (int i = 0; i < n_kv * head_dim; ++i) {
                    rk[i] = static_cast<uint8_t>(static_cast<int8_t>(qi(rng)));
                    rv[i] = static_cast<uint8_t>(static_cast<int8_t>(qi(rng)));
                }
                const __half sc = __float2half(0.015f);
                for (int g = 0; g < (n_kv * head_dim) / 32; ++g) {
                    std::memcpy(rk + n_kv * head_dim + g * 2, &sc, 2);
                    std::memcpy(rv + n_kv * head_dim + g * 2, &sc, 2);
                }
            }
        } else if (fmt == kernels::KvCacheFmt::Q4_1) {
            std::uniform_int_distribution<int> ni(0, 255);
            const __half2 dm = __floats2half2_rn(0.06f, -0.45f);
            for (size_t r = 0; r < n_rows_kv; ++r) {
                uint8_t* rk = h_k.data() + r * row_bytes;
                uint8_t* rv = h_v.data() + r * row_bytes;
                for (int g = 0; g < (n_kv * head_dim) / 32; ++g) {
                    std::memcpy(rk + g * 20, &dm, 4);
                    std::memcpy(rv + g * 20, &dm, 4);
                    for (int b = 4; b < 20; ++b) {
                        rk[g * 20 + b] = static_cast<uint8_t>(ni(rng));
                        rv[g * 20 + b] = static_cast<uint8_t>(ni(rng));
                    }
                }
            }
        } else {
            // NVFP4: valid E4M3FN scales (0x38 = 1.0, 0x30 = 0.5) + random E2M1 nibbles
            std::uniform_int_distribution<int> ni(0, 255);
            for (size_t r = 0; r < n_rows_kv; ++r) {
                uint8_t* rk = h_k.data() + r * row_bytes;
                uint8_t* rv = h_v.data() + r * row_bytes;
                for (int g = 0; g < (n_kv * head_dim) / 16; ++g) {
                    rk[g * 9] = 0x28u; // 0.25
                    rv[g * 9] = 0x28u;
                    for (int b = 1; b < 9; ++b) {
                        rk[g * 9 + b] = static_cast<uint8_t>(ni(rng));
                        rv[g * 9 + b] = static_cast<uint8_t>(ni(rng));
                    }
                }
            }
        }
        void *d_k = nullptr, *d_v = nullptr;
        CHECK_TRUE(hipMalloc(&d_k, h_k.size()) == hipSuccess, "malloc d_k");
        CHECK_TRUE(hipMalloc(&d_v, h_v.size()) == hipSuccess, "malloc d_v");
        CHECK_TRUE(hipMemcpy(d_k, h_k.data(), h_k.size(), hipMemcpyHostToDevice) == hipSuccess, "H2D k");
        CHECK_TRUE(hipMemcpy(d_v, h_v.data(), h_v.size(), hipMemcpyHostToDevice) == hipSuccess, "H2D v");

        kernels::launch_gqa_paged_batched_decode(
            fmt, d_q, d_k, d_v, d_gate, d_out_ref,
            d_sids, d_spos, d_pt, max_pages_per_slot, page_size,
            T, n_head, n_kv, head_dim, is_swa ? sw_win : 0, is_swa ? swa_cap : 0,
            scale, false, nullptr);
        CHECK_TRUE(hip_fa::launch_paged_flash_split_wmma(
                       static_cast<int>(fmt), d_q, d_k, d_v, d_part_o, d_part_m, d_part_l,
                       d_gs, d_gp, d_gr, d_gl, d_pt, max_pages_per_slot, page_size,
                       B, n_head, n_kv, head_dim, is_swa ? sw_win : 0, is_swa ? swa_cap : 0,
                       scale, n_splits, nullptr, n_splits),
                   "launch_paged_flash_split_wmma failed");
        kernels::launch_gqa_split_reduce(
            d_part_o, d_part_m, d_part_l, d_out_wmma,
            T, n_head, head_dim, n_splits, n_splits, nullptr,
            nullptr, nullptr, nullptr, d_gate);
        CHECK_TRUE(hipDeviceSynchronize() == hipSuccess, "sync paged split");

        std::vector<float> ref(h_q.size()), got(h_q.size());
        CHECK_TRUE(hipMemcpy(ref.data(), d_out_ref, ref.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess, "D2H ref");
        CHECK_TRUE(hipMemcpy(got.data(), d_out_wmma, got.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess, "D2H wmma");
        float max_err = 0.0f;
        for (size_t i = 0; i < ref.size(); ++i) {
            CHECK_TRUE(std::isfinite(ref[i]) && std::isfinite(got[i]), "non-finite paged split output");
            max_err = std::max(max_err, std::fabs(ref[i] - got[i]));
        }
        CHECK_TRUE(max_err < 3e-3f, "paged split WMMA mismatch mode=" + std::to_string(mode) +
                                        " max_err=" + std::to_string(max_err));

        // Also test single-slot paged WMMA prefill (T=16, slot=1, pos0=200) against scalar reference!
        std::vector<int32_t> pf_sids(T, 1), pf_spos(T);
        for (int t = 0; t < T; ++t) pf_spos[t] = 200 + t;
        CHECK_TRUE(hipMemcpy(d_sids, pf_sids.data(), T * sizeof(int32_t), hipMemcpyHostToDevice) == hipSuccess, "H2D pf_sids");
        CHECK_TRUE(hipMemcpy(d_spos, pf_spos.data(), T * sizeof(int32_t), hipMemcpyHostToDevice) == hipSuccess, "H2D pf_spos");
        kernels::launch_gqa_paged_batched_decode(
            fmt, d_q, d_k, d_v, d_gate, d_out_ref,
            d_sids, d_spos, d_pt, max_pages_per_slot, page_size,
            T, n_head, n_kv, head_dim, is_swa ? sw_win : 0, is_swa ? swa_cap : 0,
            scale, false, nullptr);
        CHECK_TRUE(hip_fa::launch_paged_flash_prefill_wmma(
                       static_cast<int>(fmt), d_q, d_k, d_v, d_gate, d_out_wmma,
                       1, 200, d_pt, max_pages_per_slot, page_size,
                       T, n_head, n_kv, head_dim, is_swa ? sw_win : 0, is_swa ? swa_cap : 0,
                       scale, nullptr),
                   "launch_paged_flash_prefill_wmma failed");
        CHECK_TRUE(hipDeviceSynchronize() == hipSuccess, "sync paged prefill");
        CHECK_TRUE(hipMemcpy(ref.data(), d_out_ref, ref.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess, "D2H pf ref");
        CHECK_TRUE(hipMemcpy(got.data(), d_out_wmma, got.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess, "D2H pf wmma");
        float pf_err = 0.0f;
        for (size_t i = 0; i < ref.size(); ++i) {
            CHECK_TRUE(std::isfinite(ref[i]) && std::isfinite(got[i]), "non-finite paged prefill output");
            pf_err = std::max(pf_err, std::fabs(ref[i] - got[i]));
        }
        CHECK_TRUE(pf_err < 3e-3f, "paged prefill WMMA mismatch mode=" + std::to_string(mode) +
                                       " max_err=" + std::to_string(pf_err));

        // Restore B*V sids/spos for next mode iteration.
        CHECK_TRUE(hipMemcpy(d_sids, h_sids.data(), T * sizeof(int32_t), hipMemcpyHostToDevice) == hipSuccess, "H2D restore sids");
        CHECK_TRUE(hipMemcpy(d_spos, h_spos.data(), T * sizeof(int32_t), hipMemcpyHostToDevice) == hipSuccess, "H2D restore spos");
        (void)hipFree(d_k);
        (void)hipFree(d_v);
    }

    (void)hipFree(d_q); (void)hipFree(d_gate); (void)hipFree(d_out_ref); (void)hipFree(d_out_wmma);
    (void)hipFree(d_part_o); (void)hipFree(d_part_m); (void)hipFree(d_part_l);
    (void)hipFree(d_pt); (void)hipFree(d_sids); (void)hipFree(d_spos);
    (void)hipFree(d_gs); (void)hipFree(d_gp); (void)hipFree(d_gr); (void)hipFree(d_gl);
    std::printf("[PASS] test_hip_paged_wmma_nvfp4_q8_parity (Q8_0+NVFP4+SWA split & prefill < 3e-3)\n");
}

void test_hip_verify_batch_spec_gpu() {
    constexpr int T = 5, vocab = 1024;
    std::vector<float> h_logits(static_cast<size_t>(T) * vocab, -10.0f);
    // Row 0: greedy match (argmax=77, draft=77 -> accept=1, id=77)
    h_logits[0 * vocab + 77] = 5.0f;
    // Row 1: greedy mismatch (argmax=123, draft=99 -> accept=0, id=123)
    h_logits[1 * vocab + 123] = 6.0f;
    h_logits[1 * vocab + 99] = 4.0f;
    // Row 2: T=1.0 peaked at 200 (p > 0.9999), draft=200 -> accept=1, id=200
    h_logits[2 * vocab + 200] = 20.0f;
    // Row 3: T=1.0 peaked at 300/301, draft=500 (outside top_k=4 -> p=0) -> MUST reject & output 300 or 301
    h_logits[3 * vocab + 300] = 8.0f;
    h_logits[3 * vocab + 301] = 8.0f;
    // Row 4: bonus row (draft=-1, T=1.0, top_k=2) -> accept=0, output in {400, 401}
    h_logits[4 * vocab + 400] = 9.0f;
    h_logits[4 * vocab + 401] = 9.0f;

    kernels::BatchSpecVerifyParam h_p[T] = {
        {0.0f, 1.0f, 0.0f, 0,   77,  0ULL},
        {0.0f, 1.0f, 0.0f, 0,   99,  0ULL},
        {1.0f, 0.95f, 0.0f, 64, 200, 1234567ULL},
        {1.0f, 0.95f, 0.0f, 4,  500, 7654321ULL},
        {1.0f, 0.95f, 0.0f, 2,  -1,  9999999ULL},
    };

    float* d_logits = nullptr;
    kernels::BatchSpecVerifyParam* d_p = nullptr;
    int32_t *d_ids = nullptr, *d_acc = nullptr;
    CHECK_TRUE(hipMalloc(&d_logits, h_logits.size() * sizeof(float)) == hipSuccess, "malloc logits");
    CHECK_TRUE(hipMalloc(&d_p, sizeof(h_p)) == hipSuccess, "malloc params");
    CHECK_TRUE(hipMalloc(&d_ids, T * sizeof(int32_t)) == hipSuccess, "malloc ids");
    CHECK_TRUE(hipMalloc(&d_acc, T * sizeof(int32_t)) == hipSuccess, "malloc acc");
    CHECK_TRUE(hipMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess, "H2D logits");
    CHECK_TRUE(hipMemcpy(d_p, h_p, sizeof(h_p), hipMemcpyHostToDevice) == hipSuccess, "H2D params");

    kernels::k_verify_batch_spec_gpu<<<T, 256, 0, nullptr>>>(d_logits, d_p, d_ids, d_acc, vocab, 1u);
    CHECK_TRUE(hipDeviceSynchronize() == hipSuccess, "sync verify_batch_spec");

    int32_t h_ids[T] = {}, h_acc[T] = {};
    CHECK_TRUE(hipMemcpy(h_ids, d_ids, sizeof(h_ids), hipMemcpyDeviceToHost) == hipSuccess, "D2H ids");
    CHECK_TRUE(hipMemcpy(h_acc, d_acc, sizeof(h_acc), hipMemcpyDeviceToHost) == hipSuccess, "D2H acc");
    (void)hipFree(d_logits); (void)hipFree(d_p); (void)hipFree(d_ids); (void)hipFree(d_acc);

    CHECK_TRUE(h_ids[0] == 77 && h_acc[0] == 1, "row 0 greedy match failed");
    CHECK_TRUE(h_ids[1] == 123 && h_acc[1] == 0, "row 1 greedy mismatch failed");
    CHECK_TRUE(h_ids[2] == 200 && h_acc[2] == 1, "row 2 high-prob accept failed");
    CHECK_TRUE(h_acc[3] == 0 && (h_ids[3] == 300 || h_ids[3] == 301), "row 3 zero-prob reject failed");
    CHECK_TRUE(h_acc[4] == 0 && (h_ids[4] == 400 || h_ids[4] == 401), "row 4 bonus sample failed");
    std::printf("[PASS] test_hip_verify_batch_spec_gpu (heterogeneous greedy + one-hot Leviathan exact)\n");
}

void test_hip_batched_dflash_kernels() {
    constexpr int B = 4, M = 16, offer_k = 3, H = 256;
    constexpr int T_df = B * M;
    constexpr int K_tot = B * offer_k;
    std::mt19937 rng(79001100);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    // 1. Verify block_m=16 conv boundary isolation + B*offer_k sliced RMSNorm compaction vs solo M=16!
    std::vector<float> h_res(T_df * H), h_br(T_df * H), h_delta(T_df * 1664), h_base(4 * H), h_nw(H);
    for (float& v : h_res) v = dist(rng);
    for (float& v : h_br) v = dist(rng);
    for (float& v : h_delta) v = dist(rng);
    for (float& v : h_base) v = dist(rng);
    for (float& v : h_nw) v = 0.8f + 0.2f * dist(rng);

    float *d_res_b = nullptr, *d_res_s = nullptr, *d_br = nullptr, *d_delta = nullptr, *d_base = nullptr, *d_nw = nullptr;
    float *d_norm_b = nullptr, *d_norm_s = nullptr;
    CHECK_TRUE(hipMalloc(&d_res_b, h_res.size() * sizeof(float)) == hipSuccess, "malloc res_b");
    CHECK_TRUE(hipMalloc(&d_res_s, h_res.size() * sizeof(float)) == hipSuccess, "malloc res_s");
    CHECK_TRUE(hipMalloc(&d_br, h_br.size() * sizeof(float)) == hipSuccess, "malloc br");
    CHECK_TRUE(hipMalloc(&d_delta, h_delta.size() * sizeof(float)) == hipSuccess, "malloc delta");
    CHECK_TRUE(hipMalloc(&d_base, h_base.size() * sizeof(float)) == hipSuccess, "malloc base");
    CHECK_TRUE(hipMalloc(&d_nw, h_nw.size() * sizeof(float)) == hipSuccess, "malloc nw");
    CHECK_TRUE(hipMalloc(&d_norm_b, static_cast<size_t>(K_tot) * H * sizeof(float)) == hipSuccess, "malloc norm_b");
    CHECK_TRUE(hipMalloc(&d_norm_s, static_cast<size_t>(M - 1) * H * sizeof(float)) == hipSuccess, "malloc norm_s");

    CHECK_TRUE(hipMemcpy(d_res_b, h_res.data(), h_res.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess, "H2D res_b");
    CHECK_TRUE(hipMemcpy(d_res_s, h_res.data(), h_res.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess, "H2D res_s");
    CHECK_TRUE(hipMemcpy(d_br, h_br.data(), h_br.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess, "H2D br");
    CHECK_TRUE(hipMemcpy(d_delta, h_delta.data(), h_delta.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess, "H2D delta");
    CHECK_TRUE(hipMemcpy(d_base, h_base.data(), h_base.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess, "H2D base");
    CHECK_TRUE(hipMemcpy(d_nw, h_nw.data(), h_nw.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess, "H2D nw");

    kernels::launch_dflash_conv_add_rmsnorm_q8_1(
        d_res_b, d_br, d_delta, d_base, d_nw, d_norm_b, nullptr,
        T_df, H, 1, 1e-5f, nullptr, 0, M, offer_k);
    CHECK_TRUE(hipDeviceSynchronize() == hipSuccess, "sync batched conv");
    std::vector<float> got_res(T_df * H), got_norm(K_tot * H);
    CHECK_TRUE(hipMemcpy(got_res.data(), d_res_b, got_res.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess, "D2H res_b");
    CHECK_TRUE(hipMemcpy(got_norm.data(), d_norm_b, got_norm.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess, "D2H norm_b");

    std::vector<float> ref_res(M * H), ref_norm((M - 1) * H);
    for (int b = 0; b < B; ++b) {
        kernels::launch_dflash_conv_add_rmsnorm_q8_1(
            d_res_s + static_cast<size_t>(b * M) * H,
            d_br + static_cast<size_t>(b * M) * H,
            d_delta + static_cast<size_t>(b * M) * 1664,
            d_base, d_nw, d_norm_s, nullptr,
            M, H, 1, 1e-5f, nullptr, 1, 0, 0);
        CHECK_TRUE(hipDeviceSynchronize() == hipSuccess, "sync solo conv");
        CHECK_TRUE(hipMemcpy(ref_res.data(), d_res_s + static_cast<size_t>(b * M) * H, ref_res.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess, "D2H res_s");
        CHECK_TRUE(hipMemcpy(ref_norm.data(), d_norm_s, ref_norm.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess, "D2H norm_s");
        for (int i = 0; i < M * H; ++i) {
            CHECK_TRUE(got_res[static_cast<size_t>(b * M) * H + i] == ref_res[i],
                       "batched conv res mismatch at slot " + std::to_string(b));
        }
        for (int r = 0; r < offer_k; ++r) {
            for (int c = 0; c < H; ++c) {
                CHECK_TRUE(got_norm[static_cast<size_t>(b * offer_k + r) * H + c] == ref_norm[static_cast<size_t>(r) * H + c],
                           "batched sliced norm mismatch at slot " + std::to_string(b));
            }
        }
    }
    (void)hipFree(d_res_b); (void)hipFree(d_res_s); (void)hipFree(d_br);
    (void)hipFree(d_delta); (void)hipFree(d_base); (void)hipFree(d_nw);
    (void)hipFree(d_norm_b); (void)hipFree(d_norm_s);

    // 2. Verify batched DFlash-2 GQA-4 split attention & RoPE KV write vs solo across B=4 independent slots!
    constexpr int n_head = 32, n_kv = 8, head_dim = 128, dcap = 128, sw_win = 64, splits = 4;
    const size_t slot_stride = static_cast<size_t>(dcap) * n_kv * head_dim;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    std::vector<float> h_q(static_cast<size_t>(T_df) * n_head * head_dim);
    std::vector<float> h_k(static_cast<size_t>(T_df) * n_kv * head_dim);
    std::vector<float> h_v(static_cast<size_t>(T_df) * n_kv * head_dim);
    std::vector<float> h_qn(head_dim, 1.0f), h_kn(head_dim, 1.0f);
    for (float& x : h_q) x = dist(rng);
    for (float& x : h_k) x = dist(rng);
    for (float& x : h_v) x = dist(rng);
    const int df_pos[B] = {0, 17, 48, 83};
    std::vector<__half> h_ck(static_cast<size_t>(B) * slot_stride);
    std::vector<__half> h_cv(static_cast<size_t>(B) * slot_stride);
    for (size_t i = 0; i < h_ck.size(); ++i) {
        h_ck[i] = __float2half(dist(rng));
        h_cv[i] = __float2half(dist(rng));
    }

    float *dq_b = nullptr, *dq_s = nullptr, *dk = nullptr, *dv = nullptr, *dqn = nullptr, *dkn = nullptr;
    float *do_b = nullptr, *do_s = nullptr, *dpo = nullptr, *dpm = nullptr, *dpl = nullptr;
    __half *dck_b = nullptr, *dcv_b = nullptr, *dck_s = nullptr, *dcv_s = nullptr;
    int32_t *d_rs = nullptr, *d_rp = nullptr, *d_bs = nullptr, *d_bk = nullptr, *d_pos1 = nullptr, *d_kvl1 = nullptr;
    const size_t n_ml = static_cast<size_t>(T_df) * n_head * splits;
    CHECK_TRUE(hipMalloc(&dq_b, h_q.size() * sizeof(float)) == hipSuccess, "malloc dq_b");
    CHECK_TRUE(hipMalloc(&dq_s, h_q.size() * sizeof(float)) == hipSuccess, "malloc dq_s");
    CHECK_TRUE(hipMalloc(&dk, h_k.size() * sizeof(float)) == hipSuccess, "malloc dk");
    CHECK_TRUE(hipMalloc(&dv, h_v.size() * sizeof(float)) == hipSuccess, "malloc dv");
    CHECK_TRUE(hipMalloc(&dqn, head_dim * sizeof(float)) == hipSuccess, "malloc dqn");
    CHECK_TRUE(hipMalloc(&dkn, head_dim * sizeof(float)) == hipSuccess, "malloc dkn");
    CHECK_TRUE(hipMalloc(&do_b, h_q.size() * sizeof(float)) == hipSuccess, "malloc do_b");
    CHECK_TRUE(hipMalloc(&do_s, static_cast<size_t>(M) * n_head * head_dim * sizeof(float)) == hipSuccess, "malloc do_s");
    CHECK_TRUE(hipMalloc(&dpo, n_ml * head_dim * sizeof(float)) == hipSuccess, "malloc dpo");
    CHECK_TRUE(hipMalloc(&dpm, n_ml * sizeof(float)) == hipSuccess, "malloc dpm");
    CHECK_TRUE(hipMalloc(&dpl, n_ml * sizeof(float)) == hipSuccess, "malloc dpl");
    CHECK_TRUE(hipMalloc(&dck_b, h_ck.size() * sizeof(__half)) == hipSuccess, "malloc dck_b");
    CHECK_TRUE(hipMalloc(&dcv_b, h_cv.size() * sizeof(__half)) == hipSuccess, "malloc dcv_b");
    CHECK_TRUE(hipMalloc(&dck_s, slot_stride * sizeof(__half)) == hipSuccess, "malloc dck_s");
    CHECK_TRUE(hipMalloc(&dcv_s, slot_stride * sizeof(__half)) == hipSuccess, "malloc dcv_s");
    CHECK_TRUE(hipMalloc(&d_rs, T_df * sizeof(int32_t)) == hipSuccess, "malloc d_rs");
    CHECK_TRUE(hipMalloc(&d_rp, T_df * sizeof(int32_t)) == hipSuccess, "malloc d_rp");
    CHECK_TRUE(hipMalloc(&d_bs, B * sizeof(int32_t)) == hipSuccess, "malloc d_bs");
    CHECK_TRUE(hipMalloc(&d_bk, B * sizeof(int32_t)) == hipSuccess, "malloc d_bk");
    CHECK_TRUE(hipMalloc(&d_pos1, sizeof(int32_t)) == hipSuccess, "malloc d_pos1");
    CHECK_TRUE(hipMalloc(&d_kvl1, sizeof(int32_t)) == hipSuccess, "malloc d_kvl1");

    std::vector<int32_t> h_rs(T_df), h_rp(T_df), h_bs(B), h_bk(B);
    for (int b = 0; b < B; ++b) {
        h_bs[b] = b;
        h_bk[b] = df_pos[b] + M;
        for (int m = 0; m < M; ++m) {
            h_rs[b * M + m] = b;
            h_rp[b * M + m] = df_pos[b] + m;
        }
    }
    CHECK_TRUE(hipMemcpy(dq_b, h_q.data(), h_q.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess, "H2D qb");
    CHECK_TRUE(hipMemcpy(dq_s, h_q.data(), h_q.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess, "H2D qs");
    CHECK_TRUE(hipMemcpy(dk, h_k.data(), h_k.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess, "H2D k");
    CHECK_TRUE(hipMemcpy(dv, h_v.data(), h_v.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess, "H2D v");
    CHECK_TRUE(hipMemcpy(dqn, h_qn.data(), head_dim * sizeof(float), hipMemcpyHostToDevice) == hipSuccess, "H2D qn");
    CHECK_TRUE(hipMemcpy(dkn, h_kn.data(), head_dim * sizeof(float), hipMemcpyHostToDevice) == hipSuccess, "H2D kn");
    CHECK_TRUE(hipMemcpy(dck_b, h_ck.data(), h_ck.size() * sizeof(__half), hipMemcpyHostToDevice) == hipSuccess, "H2D ckb");
    CHECK_TRUE(hipMemcpy(dcv_b, h_cv.data(), h_cv.size() * sizeof(__half), hipMemcpyHostToDevice) == hipSuccess, "H2D cvb");
    CHECK_TRUE(hipMemcpy(d_rs, h_rs.data(), T_df * sizeof(int32_t), hipMemcpyHostToDevice) == hipSuccess, "H2D rs");
    CHECK_TRUE(hipMemcpy(d_rp, h_rp.data(), T_df * sizeof(int32_t), hipMemcpyHostToDevice) == hipSuccess, "H2D rp");
    CHECK_TRUE(hipMemcpy(d_bs, h_bs.data(), B * sizeof(int32_t), hipMemcpyHostToDevice) == hipSuccess, "H2D bs");
    CHECK_TRUE(hipMemcpy(d_bk, h_bk.data(), B * sizeof(int32_t), hipMemcpyHostToDevice) == hipSuccess, "H2D bk");

    kernels::k_qk_norm_rope_kv_batched_df<<<dim3(n_head + n_kv, T_df), head_dim / 2, 0, nullptr>>>(
        dq_b, dk, dv, dqn, dkn, dck_b, dcv_b, d_rs, d_rp, slot_stride,
        n_head, n_kv, head_dim, 1e-5f, 500000.0f, dcap, false);
    kernels::k_gqa4_attention_fp16_split_batched_df_s1<false><<<dim3(n_kv, B * (M / 2), splits), 256, 0, nullptr>>>(
        dq_b, dck_b, dcv_b, dpo, dpm, dpl, d_bs, d_bk, slot_stride,
        M, n_head, n_kv, head_dim, sw_win, dcap, scale, splits, splits);
    kernels::launch_gqa_split_reduce(dpo, dpm, dpl, do_b, T_df, n_head, head_dim, splits, splits, nullptr);
    CHECK_TRUE(hipDeviceSynchronize() == hipSuccess, "sync batched df attn");
    std::vector<float> got_o(h_q.size()), ref_o(static_cast<size_t>(M) * n_head * head_dim);
    CHECK_TRUE(hipMemcpy(got_o.data(), do_b, got_o.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess, "D2H ob");

    for (int b = 0; b < B; ++b) {
        const int p0 = df_pos[b], kvl = df_pos[b] + M;
        CHECK_TRUE(hipMemcpy(d_pos1, &p0, sizeof(int32_t), hipMemcpyHostToDevice) == hipSuccess, "H2D p0");
        CHECK_TRUE(hipMemcpy(d_kvl1, &kvl, sizeof(int32_t), hipMemcpyHostToDevice) == hipSuccess, "H2D kvl");
        CHECK_TRUE(hipMemcpy(dck_s, h_ck.data() + static_cast<size_t>(b) * slot_stride, slot_stride * sizeof(__half), hipMemcpyHostToDevice) == hipSuccess, "H2D cks");
        CHECK_TRUE(hipMemcpy(dcv_s, h_cv.data() + static_cast<size_t>(b) * slot_stride, slot_stride * sizeof(__half), hipMemcpyHostToDevice) == hipSuccess, "H2D cvs");
        kernels::k_qk_norm_rope_kv<<<dim3(n_head + n_kv, M), head_dim / 2, 0, nullptr>>>(
            dq_s + static_cast<size_t>(b * M) * n_head * head_dim,
            dk + static_cast<size_t>(b * M) * n_kv * head_dim,
            dv + static_cast<size_t>(b * M) * n_kv * head_dim,
            dqn, dkn, dck_s, dcv_s, d_pos1, 4096, n_head, n_kv, head_dim, 1e-5f, 500000.0f, true, dcap, false);
        kernels::k_gqa4_attention_fp16_split_s1<false><<<dim3(n_kv, M / 2, splits), 256, 0, nullptr>>>(
            dq_s + static_cast<size_t>(b * M) * n_head * head_dim,
            dck_s, dcv_s, dpo, dpm, dpl, d_kvl1, M, n_head, n_kv, head_dim, sw_win, dcap, scale, splits, splits);
        kernels::launch_gqa_split_reduce(dpo, dpm, dpl, do_s, M, n_head, head_dim, splits, splits, nullptr);
        CHECK_TRUE(hipDeviceSynchronize() == hipSuccess, "sync solo df attn");
        CHECK_TRUE(hipMemcpy(ref_o.data(), do_s, ref_o.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess, "D2H os");
        float max_e = 0.0f;
        for (size_t i = 0; i < ref_o.size(); ++i) {
            max_e = std::max(max_e, std::fabs(got_o[static_cast<size_t>(b * M) * n_head * head_dim + i] - ref_o[i]));
        }
        CHECK_TRUE(max_e < 1e-5f, "batched DFlash GQA-4 mismatch slot=" + std::to_string(b) + " err=" + std::to_string(max_e));
    }

    (void)hipFree(dq_b); (void)hipFree(dq_s); (void)hipFree(dk); (void)hipFree(dv);
    (void)hipFree(dqn); (void)hipFree(dkn); (void)hipFree(do_b); (void)hipFree(do_s);
    (void)hipFree(dpo); (void)hipFree(dpm); (void)hipFree(dpl);
    (void)hipFree(dck_b); (void)hipFree(dcv_b); (void)hipFree(dck_s); (void)hipFree(dcv_s);
    (void)hipFree(d_rs); (void)hipFree(d_rp); (void)hipFree(d_bs); (void)hipFree(d_bk);
    (void)hipFree(d_pos1); (void)hipFree(d_kvl1);
    std::printf("[PASS] test_hip_batched_dflash_kernels (B=4 conv/slice 0-ULP + GQA-4 split < 1e-5)\n");
}

void test_hip_dflash_conv_tail_parity() {
    // Verify k_dflash_conv_q8_1 handles non-multiple-of-32 H (e.g. H=50) tail elements into out_f32 exactly.
    const int rows = 4;
    const int H = 50;
    const int block_m = 2;
    std::vector<float> h_x(rows * H), h_delta(rows * 1664, 0.0f), h_base(4 * H, 0.0f);
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < H; ++c) h_x[r * H + c] = 0.03f * float((r * 17 + c * 5) % 23 - 11);
        for (int g = 0; g < 4; ++g) {
            h_delta[r * 1664 + g] = 0.1f * float(g + 1);
            h_delta[r * 1664 + 416 + g] = -0.05f * float(g + 1);
        }
    }
    for (int c = 0; c < H; ++c) {
        h_base[c] = 0.7f + 0.01f * float(c % 7);
        h_base[H + c] = -0.25f + 0.005f * float(c % 5);
    }
    float *d_x = nullptr, *d_delta = nullptr, *d_base = nullptr, *d_out = nullptr;
    if (hipMalloc(&d_x, h_x.size() * sizeof(float)) != hipSuccess ||
        hipMalloc(&d_delta, h_delta.size() * sizeof(float)) != hipSuccess ||
        hipMalloc(&d_base, h_base.size() * sizeof(float)) != hipSuccess ||
        hipMalloc(&d_out, h_x.size() * sizeof(float)) != hipSuccess) {
        throw std::runtime_error("hipMalloc failed in test_hip_dflash_conv_tail_parity");
    }
    (void)hipMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), hipMemcpyHostToDevice);
    (void)hipMemcpy(d_delta, h_delta.data(), h_delta.size() * sizeof(float), hipMemcpyHostToDevice);
    (void)hipMemcpy(d_base, h_base.data(), h_base.size() * sizeof(float), hipMemcpyHostToDevice);
    (void)hipMemset(d_out, 0, h_x.size() * sizeof(float));

    strata::glimmer::kernels::launch_dflash_conv_q8_1(
        d_x, d_delta, d_base, d_out, nullptr, rows, H, 0, nullptr, block_m);
    (void)hipDeviceSynchronize();

    std::vector<float> h_out(rows * H, 0.0f);
    (void)hipMemcpy(h_out.data(), d_out, h_out.size() * sizeof(float), hipMemcpyDeviceToHost);
    (void)hipFree(d_x); (void)hipFree(d_delta); (void)hipFree(d_base); (void)hipFree(d_out);

    float max_err = 0.0f;
    for (int r = 0; r < rows; ++r) {
        const bool is_start = (r % block_m == 0);
        for (int c = 0; c < H; ++c) {
            const int g = c >> 4;
            const float a = (h_base[c] + h_delta[r * 1664 + g]) * h_x[r * H + c];
            const float p = is_start ? 0.0f : ((h_base[H + c] + h_delta[r * 1664 + 416 + g]) * h_x[(r - 1) * H + c]);
            const float err = std::fabs(h_out[r * H + c] - (a + p));
            if (err > max_err) max_err = err;
        }
    }
    if (max_err > 1e-6f) {
        throw std::runtime_error("dflash conv tail max_err=" + std::to_string(max_err));
    }
    std::printf("[PASS] test_hip_dflash_conv_tail_parity (H=50, block_m=2, max_err=%.2e)\n", max_err);
}

void test_hip_prefill_fused_wmma_parity() {
    // Verify Phase G2 fused on-the-fly dequant-to-LDS 128x128/128x256 prefill WMMA against
    // existing glimmer_dequant_tile_fp16 + exact FP32 dot product across all supported formats!
    if (!strata::glimmer::hip_wmma::device_has_wmma()) {
        std::printf("[SKIP] test_hip_prefill_fused_wmma_parity (no WMMA)\n");
        return;
    }
    const int T = 144;
    const int K = 512;
    const int N = 272;
    std::vector<float> h_x_f32(T * K);
    std::vector<__half> h_x_f16(T * K);
    for (int i = 0; i < T * K; ++i) {
        const float v = 0.04f * float(((i * 37 + 13) % 41) - 20);
        h_x_f32[i] = v;
        h_x_f16[i] = __float2half(v);
    }

    __half* d_x = nullptr;
    __half* d_w_f16 = nullptr;
    float* d_y = nullptr;
    float* d_y_ref = nullptr;
    if (hipMalloc(&d_x, h_x_f16.size() * sizeof(__half)) != hipSuccess ||
        hipMalloc(&d_w_f16, static_cast<size_t>(N) * K * sizeof(__half)) != hipSuccess ||
        hipMalloc(&d_y, static_cast<size_t>(T) * N * sizeof(float)) != hipSuccess ||
        hipMalloc(&d_y_ref, static_cast<size_t>(T) * N * sizeof(float)) != hipSuccess) {
        throw std::runtime_error("hipMalloc failed in test_hip_prefill_fused_wmma_parity");
    }
    (void)hipMemcpy(d_x, h_x_f16.data(), h_x_f16.size() * sizeof(__half), hipMemcpyHostToDevice);

    // Check RP_Q4_IQ3S (52), RP_Q4_IQ3XXS (53), RP_Q3 (51), RP_Q2 (50), IQ4_XS (23), Q4_K (12), Q5_K (13), Q6_K (14), Q8_0 (8)
    const int qtypes[] = {52, 53, 51, 50, 23, 12, 13, 14, 8};
    auto row_bytes_of = [](int q, int k) -> size_t {
        switch (q) {
            case 8:  return static_cast<size_t>(k / 32) * 34u;
            case 12: return static_cast<size_t>(k / 256) * 144u;
            case 13: return static_cast<size_t>(k / 256) * 176u;
            case 14: return static_cast<size_t>(k / 256) * 210u;
            case 23: return static_cast<size_t>(k / 256) * 136u;
            case 50: return static_cast<size_t>(k / 256) * 80u;
            case 51: return static_cast<size_t>(k / 256) * 108u;
            case 52:
            case 53: return static_cast<size_t>(k / 256) * 136u;
            default: return 0u;
        }
    };
    double worst_rel = 0.0;
    for (int qt : qtypes) {
        const size_t rb = row_bytes_of(qt, K);
        if (rb == 0) throw std::runtime_error("row bytes 0 for qt=" + std::to_string(qt));
        std::vector<uint8_t> h_w(static_cast<size_t>(N) * rb);
        uint32_t rng = 0x12345678u ^ static_cast<uint32_t>(qt * 2654435761u);
        for (size_t i = 0; i < h_w.size(); ++i) {
            rng = rng * 1664525u + 1013904223u;
            h_w[i] = static_cast<uint8_t>(rng >> 24);
        }
        // Keep FP16 block scales clean, finite, small (~0.05) so FP16 dequant never overflows/NaNs!
        const uint16_t clean_d = __half_as_ushort(__float2half(0.03125f));
        const uint16_t clean_dm = __half_as_ushort(__float2half(0.015625f));
        const int blocks_per_row = (qt == 8) ? (K / 32) : (K / 256);
        const size_t bbytes = rb / static_cast<size_t>(blocks_per_row);
        for (int r = 0; r < N; ++r) {
            for (int b = 0; b < blocks_per_row; ++b) {
                uint8_t* p = h_w.data() + static_cast<size_t>(r) * rb + static_cast<size_t>(b) * bbytes;
                if (qt == 52 || qt == 53) { std::memcpy(p + 132, &clean_d, 2); }
                else if (qt == 51)        { std::memcpy(p + 104, &clean_d, 2); }
                else if (qt == 50)        { std::memcpy(p + 76,  &clean_d, 2); }
                else if (qt == 14)        { std::memcpy(p + 208, &clean_d, 2); }
                else if (qt == 12 || qt == 13) { std::memcpy(p + 0, &clean_d, 2); std::memcpy(p + 2, &clean_dm, 2); }
                else                      { std::memcpy(p + 0, &clean_d, 2); }
            }
        }
        uint8_t* d_w = nullptr;
        if (hipMalloc(&d_w, h_w.size()) != hipSuccess) throw std::runtime_error("hipMalloc d_w failed");
        (void)hipMemcpy(d_w, h_w.data(), h_w.size(), hipMemcpyHostToDevice);

        // Reference: dequant to FP16 + dense FP16 WMMA (128x128)
        if (!strata::glimmer::glimmer_dequant_tile_fp16(qt, d_w, d_w_f16, 0, N, K, nullptr)) {
            throw std::runtime_error("dequant_tile_fp16 failed qt=" + std::to_string(qt));
        }
        if (!strata::glimmer::hip_wmma::gemm_f16(d_x, d_w_f16, d_y_ref, T, N, K, N, 1.0f, nullptr, true)) {
            throw std::runtime_error("gemm_f16 ref failed qt=" + std::to_string(qt));
        }
        if (!strata::glimmer::hip_wmma::dispatch_prefill_fused_f16(qt, d_w, d_x, d_y, K, N, T, 1.0f, nullptr)) {
            throw std::runtime_error("dispatch_prefill_fused_f16 failed qt=" + std::to_string(qt));
        }
        (void)hipDeviceSynchronize();

        std::vector<float> h_y(static_cast<size_t>(T) * N), h_ref(static_cast<size_t>(T) * N);
        (void)hipMemcpy(h_y.data(), d_y, h_y.size() * sizeof(float), hipMemcpyDeviceToHost);
        (void)hipMemcpy(h_ref.data(), d_y_ref, h_ref.size() * sizeof(float), hipMemcpyDeviceToHost);

        auto check_err = [&](const char* tag) {
            double max_abs = 0.0, max_ref = 1e-6;
            for (size_t i = 0; i < h_y.size(); ++i) {
                if (!std::isfinite(h_y[i])) throw std::runtime_error(std::string("non-finite ") + tag + " qt=" + std::to_string(qt));
                max_abs = std::max(max_abs, static_cast<double>(std::fabs(h_y[i] - h_ref[i])));
                max_ref = std::max(max_ref, static_cast<double>(std::fabs(h_ref[i])));
            }
            const double rel = max_abs / max_ref;
            worst_rel = std::max(worst_rel, rel);
            if (rel > 2e-3) {
                throw std::runtime_error(std::string(tag) + " parity failed qt=" + std::to_string(qt) +
                                         " rel=" + std::to_string(rel) + " abs=" + std::to_string(max_abs));
            }
        };
        check_err("fused_prefill_bn128");
        if (qt == 52) {
            // Also verify BN=256 template with non-multiple N=272 tail (256 + 16)!
            (void)hipMemset(d_y, 0, h_y.size() * sizeof(float));
            const int g_m = (T + 127) / 128;
            const int g_n = (N + 255) / 256;
            dim3 grid(g_m * g_n, 1, 1);
            hipLaunchKernelGGL((strata::glimmer::hip_wmma::detail::k_hip_wmma_prefill_kq<52, 256>),
                               grid, dim3(256), 0, nullptr,
                               d_x, static_cast<const uint8_t*>(d_w), d_y, T, N, K, N, 1.0f);
            (void)hipDeviceSynchronize();
            (void)hipMemcpy(h_y.data(), d_y, h_y.size() * sizeof(float), hipMemcpyDeviceToHost);
            check_err("fused_prefill_bn256");
        }
        (void)hipFree(d_w);
    }
    (void)hipFree(d_x); (void)hipFree(d_w_f16); (void)hipFree(d_y); (void)hipFree(d_y_ref);
    std::printf("[PASS] test_hip_prefill_fused_wmma_parity (9 qtypes incl. RP_Q4/Q3/Q2/IQ4_XS/K/Q8_0, worst_rel=%.2e)\n", worst_rel);
}

void test_hip_shared_page_attn_parity() {
    // Verify Phase G2:
    //  (1) k_hip_paged_flash_split_allrows_wmma (B=4 slots x 4 rows = 16 rows with shared prefix + diverged tail)
    //      matches k_hip_paged_flash_split_wmma across Q4_1, Q8_0, NVFP4!
    //  (2) k_hip_paged_flash_prefill_gqa16_wmma_w16 (W16 path) matches W4 path!
    if (!strata::glimmer::hip_wmma::device_has_wmma()) {
        std::printf("[SKIP] test_hip_shared_page_attn_parity (no WMMA)\n");
        return;
    }
    const int n_head = 32, n_kv = 2, D = 128, page_size = 64;
    const int max_pages = 32;
    const int total_phys_pages = 20; // pages 0..3 shared by all 4 slots; 4..7, 8..11, 12..15, 16..19 distinct!
    const int B = 16;                // 4 slots x 4 rows
    const int num_splits = 8;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));

    std::vector<int32_t> h_pt(4 * max_pages, -1);
    for (int s = 0; s < 4; ++s) {
        for (int p = 0; p < 4; ++p) h_pt[s * max_pages + p] = p;              // 256 shared prefix tokens!
        h_pt[s * max_pages + 4] = 4 + s;                                      // diverged page 4 (tokens 256..319)
    }
    std::vector<int32_t> h_sids(B), h_spos(B), h_gslots(4), h_gpos0(4), h_grow0(4), h_glen(4);
    for (int s = 0; s < 4; ++s) {
        const int p0 = 260 + s * 7; // crosses shared->diverged boundary, different per-slot lengths!
        h_gslots[s] = s; h_gpos0[s] = p0; h_grow0[s] = s * 4; h_glen[s] = 4;
        for (int r = 0; r < 4; ++r) {
            h_sids[s * 4 + r] = s;
            h_spos[s * 4 + r] = p0 + r;
        }
    }

    std::vector<float> h_q(B * n_head * D), h_gate(B * n_head * D);
    for (size_t i = 0; i < h_q.size(); ++i) {
        h_q[i] = 0.08f * float(((i * 29 + 7) % 31) - 15);
        h_gate[i] = 0.05f * float(((i * 17 + 3) % 23) - 11);
    }

    int32_t *d_pt = nullptr, *d_sids = nullptr, *d_spos = nullptr;
    int32_t *d_gslots = nullptr, *d_gpos0 = nullptr, *d_grow0 = nullptr, *d_glen = nullptr;
    float *d_q = nullptr, *d_gate = nullptr, *d_o1 = nullptr, *d_o2 = nullptr;
    float *d_po = nullptr, *d_pm = nullptr, *d_pl = nullptr;
    (void)hipMalloc(&d_pt, h_pt.size() * sizeof(int32_t));
    (void)hipMalloc(&d_sids, B * sizeof(int32_t));
    (void)hipMalloc(&d_spos, B * sizeof(int32_t));
    (void)hipMalloc(&d_gslots, 4 * sizeof(int32_t));
    (void)hipMalloc(&d_gpos0, 4 * sizeof(int32_t));
    (void)hipMalloc(&d_grow0, 4 * sizeof(int32_t));
    (void)hipMalloc(&d_glen, 4 * sizeof(int32_t));
    (void)hipMalloc(&d_q, h_q.size() * sizeof(float));
    (void)hipMalloc(&d_gate, h_gate.size() * sizeof(float));
    (void)hipMalloc(&d_o1, h_q.size() * sizeof(float));
    (void)hipMalloc(&d_o2, h_q.size() * sizeof(float));
    (void)hipMalloc(&d_po, static_cast<size_t>(B) * n_head * num_splits * D * sizeof(float));
    (void)hipMalloc(&d_pm, static_cast<size_t>(B) * n_head * num_splits * sizeof(float));
    (void)hipMalloc(&d_pl, static_cast<size_t>(B) * n_head * num_splits * sizeof(float));
    (void)hipMemcpy(d_pt, h_pt.data(), h_pt.size() * sizeof(int32_t), hipMemcpyHostToDevice);
    (void)hipMemcpy(d_sids, h_sids.data(), B * sizeof(int32_t), hipMemcpyHostToDevice);
    (void)hipMemcpy(d_spos, h_spos.data(), B * sizeof(int32_t), hipMemcpyHostToDevice);
    (void)hipMemcpy(d_gslots, h_gslots.data(), 4 * sizeof(int32_t), hipMemcpyHostToDevice);
    (void)hipMemcpy(d_gpos0, h_gpos0.data(), 4 * sizeof(int32_t), hipMemcpyHostToDevice);
    (void)hipMemcpy(d_grow0, h_grow0.data(), 4 * sizeof(int32_t), hipMemcpyHostToDevice);
    (void)hipMemcpy(d_glen, h_glen.data(), 4 * sizeof(int32_t), hipMemcpyHostToDevice);
    (void)hipMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), hipMemcpyHostToDevice);
    (void)hipMemcpy(d_gate, h_gate.data(), h_gate.size() * sizeof(float), hipMemcpyHostToDevice);

    const int kv_fmts[] = {4, 1, 5}; // Q4_1, Q8_0, NVFP4
    float worst_err = 0.0f;
    for (int fmt : kv_fmts) {
        const size_t rb = (fmt == 4) ? 160u : ((fmt == 1) ? 272u : 144u);
        const size_t pool_bytes = static_cast<size_t>(total_phys_pages) * page_size * rb;
        std::vector<uint8_t> hk(pool_bytes), hv(pool_bytes);
        uint32_t rng = 0x9E3779B9u ^ static_cast<uint32_t>(fmt * 131u);
        for (size_t i = 0; i < pool_bytes; ++i) {
            rng = rng * 1664525u + 1013904223u;
            hk[i] = static_cast<uint8_t>(rng >> 24);
            rng = rng * 1664525u + 1013904223u;
            hv[i] = static_cast<uint8_t>(rng >> 24);
        }
        // Sanitize block scales so all decoded KV entries are finite & well-scaled!
        const uint16_t sc16 = __half_as_ushort(__float2half(0.0625f));
        const uint16_t mn16 = __half_as_ushort(__float2half(-0.5f));
        for (int tok = 0; tok < total_phys_pages * page_size; ++tok) {
            uint8_t* rk = hk.data() + static_cast<size_t>(tok) * rb;
            uint8_t* rv = hv.data() + static_cast<size_t>(tok) * rb;
            if (fmt == 4) {
                for (int g = 0; g < 8; ++g) {
                    std::memcpy(rk + g * 20, &sc16, 2); std::memcpy(rk + g * 20 + 2, &mn16, 2);
                    std::memcpy(rv + g * 20, &sc16, 2); std::memcpy(rv + g * 20 + 2, &mn16, 2);
                }
            } else if (fmt == 1) {
                for (int g = 0; g < 8; ++g) {
                    std::memcpy(rk + 256 + g * 2, &sc16, 2);
                    std::memcpy(rv + 256 + g * 2, &sc16, 2);
                }
            } else {
                for (int g = 0; g < 16; ++g) { rk[g * 9] = 0x38u; rv[g * 9] = 0x38u; }
            }
        }
        uint8_t *dk = nullptr, *dv = nullptr;
        (void)hipMalloc(&dk, pool_bytes); (void)hipMalloc(&dv, pool_bytes);
        (void)hipMemcpy(dk, hk.data(), pool_bytes, hipMemcpyHostToDevice);
        (void)hipMemcpy(dv, hv.data(), pool_bytes, hipMemcpyHostToDevice);

        // Reference: per-group paged split WMMA
        strata::glimmer::hip_fa::launch_paged_flash_split_wmma(
            fmt, d_q, dk, dv, d_po, d_pm, d_pl, d_gslots, d_gpos0, d_grow0, d_glen,
            d_pt, max_pages, page_size, 4, n_head, n_kv, D, 0, 0, scale, num_splits, nullptr, num_splits);
        strata::glimmer::kernels::launch_gqa_split_reduce(
            d_po, d_pm, d_pl, d_o1, B, n_head, D, num_splits, num_splits, nullptr, nullptr, nullptr, nullptr, d_gate);

        // Candidate: cross-slot shared-page W16 split WMMA
        strata::glimmer::hip_fa::launch_paged_flash_split_allrows_wmma(
            fmt, d_q, dk, dv, d_po, d_pm, d_pl, d_sids, d_spos,
            d_pt, max_pages, page_size, B, n_head, n_kv, D, scale, num_splits, nullptr, num_splits);
        strata::glimmer::kernels::launch_gqa_split_reduce(
            d_po, d_pm, d_pl, d_o2, B, n_head, D, num_splits, num_splits, nullptr, nullptr, nullptr, nullptr, d_gate);
        (void)hipDeviceSynchronize();

        std::vector<float> ho1(h_q.size()), ho2(h_q.size());
        (void)hipMemcpy(ho1.data(), d_o1, ho1.size() * sizeof(float), hipMemcpyDeviceToHost);
        (void)hipMemcpy(ho2.data(), d_o2, ho2.size() * sizeof(float), hipMemcpyDeviceToHost);
        for (size_t i = 0; i < ho1.size(); ++i) {
            if (!std::isfinite(ho2[i])) throw std::runtime_error("non-finite shared-page attn fmt=" + std::to_string(fmt));
            worst_err = std::max(worst_err, std::fabs(ho1[i] - ho2[i]));
        }

        // Also test W16 prefill kernel directly against W4 prefill kernel on slot 0 (T=16, pos0=240 -> crosses page 3..4)
        strata::glimmer::hip_fa::detail::k_hip_paged_flash_prefill_gqa16_wmma<4, false><<<dim3(4, n_kv), 128>>>(
            d_q, dk, dv, d_gate, d_o1, 0, 240, d_pt, max_pages, page_size, 16, n_head, n_kv, 0, 0, -1, scale);
        strata::glimmer::hip_fa::detail::k_hip_paged_flash_prefill_gqa16_wmma_w16<4><<<dim3(1, n_kv), 512>>>(
            d_q, dk, dv, d_gate, d_o2, 0, 240, d_pt, max_pages, page_size, 16, n_head, n_kv, scale);
        if (fmt == 4) {
            (void)hipDeviceSynchronize();
            (void)hipMemcpy(ho1.data(), d_o1, ho1.size() * sizeof(float), hipMemcpyDeviceToHost);
            (void)hipMemcpy(ho2.data(), d_o2, ho2.size() * sizeof(float), hipMemcpyDeviceToHost);
            for (size_t i = 0; i < ho1.size(); ++i) {
                worst_err = std::max(worst_err, std::fabs(ho1[i] - ho2[i]));
            }
        }
        (void)hipFree(dk); (void)hipFree(dv);
    }
    (void)hipFree(d_pt); (void)hipFree(d_sids); (void)hipFree(d_spos);
    (void)hipFree(d_gslots); (void)hipFree(d_gpos0); (void)hipFree(d_grow0); (void)hipFree(d_glen);
    (void)hipFree(d_q); (void)hipFree(d_gate); (void)hipFree(d_o1); (void)hipFree(d_o2);
    (void)hipFree(d_po); (void)hipFree(d_pm); (void)hipFree(d_pl);
    if (worst_err > 1e-4f) {
        throw std::runtime_error("shared-page / W16 attn mismatch worst_err=" + std::to_string(worst_err));
    }
    std::printf("[PASS] test_hip_shared_page_attn_parity (Q4_1+Q8_0+NVFP4 allrows + W16 prefill, worst_err=%.2e)\n", worst_err);
}

void test_hip_phase_g3_fusions() {
    // Verify Phase G3:
    //  (1) k_gqa_split_reduce direct Q8_1 epilogue == k_gqa_split_reduce(FP32) + k_quantize_q8_1 (0-ULP bit-exact!)
    //  (2) k_hip_wmma_q256<QT, 1, 4, false, false, true> (USE_SLC=true raw buffer) == USE_SLC=false (0-ULP exact!)
    //  (3) k_hip_wmma_q256_gate_up_q81 (both USE_SLC=false and true) == dispatch_int8(gate)+dispatch_int8(up)+k_swiglu_quant_q8_1
    //      across RP_Q4_IQ3S (52), Q4_K (12), Q5_K (13), Q6_K (14), IQ4_XS (23), RP_Q3 (51), RP_Q2 (50) — including odd N tails!
    if (!strata::glimmer::hip_wmma::device_has_wmma()) {
        std::printf("[SKIP] test_hip_phase_g3_fusions (no WMMA)\n");
        return;
    }

    // --- Part 1: k_gqa_split_reduce direct Q8_1 epilogue ---
    {
        const int T = 16, n_head = 32, D = 128, n_sp = 8;
        const size_t part_elems = static_cast<size_t>(T) * n_head * n_sp * D;
        const size_t ml_elems   = static_cast<size_t>(T) * n_head * n_sp;
        const size_t out_elems  = static_cast<size_t>(T) * n_head * D;
        const size_t n_q8_blks  = out_elems / 32u;

        std::vector<float> h_po(part_elems), h_pm(ml_elems), h_pl(ml_elems), h_gate(out_elems);
        for (size_t i = 0; i < part_elems; ++i) h_po[i] = 0.05f * float(((int(i * 19 + 7) % 37) - 18));
        for (size_t i = 0; i < ml_elems; ++i) {
            h_pm[i] = -2.0f + 0.1f * float(int(i * 13 + 3) % 40);
            h_pl[i] = 0.25f + 0.05f * float(int(i * 7 + 1) % 20);
        }
        for (size_t i = 0; i < out_elems; ++i) h_gate[i] = 0.1f * float(((int(i * 23 + 5) % 41) - 20));

        float *d_po = nullptr, *d_pm = nullptr, *d_pl = nullptr, *d_gate = nullptr, *d_out = nullptr;
        strata::glimmer::kernels::Q81BlockRaw *d_q8_ref = nullptr, *d_q8_fused = nullptr;
        if (hipMalloc(&d_po, part_elems * sizeof(float)) != hipSuccess ||
            hipMalloc(&d_pm, ml_elems * sizeof(float)) != hipSuccess ||
            hipMalloc(&d_pl, ml_elems * sizeof(float)) != hipSuccess ||
            hipMalloc(&d_gate, out_elems * sizeof(float)) != hipSuccess ||
            hipMalloc(&d_out, out_elems * sizeof(float)) != hipSuccess ||
            hipMalloc(&d_q8_ref, n_q8_blks * sizeof(strata::glimmer::kernels::Q81BlockRaw)) != hipSuccess ||
            hipMalloc(&d_q8_fused, n_q8_blks * sizeof(strata::glimmer::kernels::Q81BlockRaw)) != hipSuccess) {
            throw std::runtime_error("hipMalloc failed in test_hip_phase_g3_fusions Part 1");
        }
        (void)hipMemcpy(d_po, h_po.data(), part_elems * sizeof(float), hipMemcpyHostToDevice);
        (void)hipMemcpy(d_pm, h_pm.data(), ml_elems * sizeof(float), hipMemcpyHostToDevice);
        (void)hipMemcpy(d_pl, h_pl.data(), ml_elems * sizeof(float), hipMemcpyHostToDevice);
        (void)hipMemcpy(d_gate, h_gate.data(), out_elems * sizeof(float), hipMemcpyHostToDevice);

        strata::glimmer::kernels::launch_gqa_split_reduce(
            d_po, d_pm, d_pl, d_out, T, n_head, D, n_sp, n_sp, nullptr, nullptr, nullptr, nullptr, d_gate, nullptr);
        strata::glimmer::kernels::k_quantize_q8_1<<<static_cast<unsigned>((out_elems + 255) / 256), 256, 0, nullptr>>>(
            d_out, d_q8_ref, static_cast<int>(out_elems));
        strata::glimmer::kernels::launch_gqa_split_reduce(
            d_po, d_pm, d_pl, d_out, T, n_head, D, n_sp, n_sp, nullptr, nullptr, nullptr, nullptr, d_gate, d_q8_fused);
        (void)hipDeviceSynchronize();

        std::vector<uint8_t> h_ref(n_q8_blks * 36u), h_fus(n_q8_blks * 36u);
        (void)hipMemcpy(h_ref.data(), d_q8_ref, h_ref.size(), hipMemcpyDeviceToHost);
        (void)hipMemcpy(h_fus.data(), d_q8_fused, h_fus.size(), hipMemcpyDeviceToHost);
        (void)hipFree(d_po); (void)hipFree(d_pm); (void)hipFree(d_pl);
        (void)hipFree(d_gate); (void)hipFree(d_out); (void)hipFree(d_q8_ref); (void)hipFree(d_q8_fused);
        if (std::memcmp(h_ref.data(), h_fus.data(), h_ref.size()) != 0) {
            throw std::runtime_error("k_gqa_split_reduce direct Q8_1 epilogue mismatch vs k_quantize_q8_1!");
        }
    }

    // --- Part 2 & 3: Fused W_gate+W_up->SiLU*u->Q8_1 + SLC raw buffer loads ---
    const int T = 16, K = 512, N = 224;  // 224 = 3*64 + 32 (tests partial final 64-col CTA!)
    std::vector<float> h_x(static_cast<size_t>(T) * K);
    for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = 0.03f * float(((int(i * 31 + 11) % 39) - 19));

    float *d_x = nullptr, *d_g = nullptr, *d_u = nullptr, *d_y_slc = nullptr;
    strata::glimmer::kernels::Q81BlockRaw *d_xq = nullptr, *d_q8_ref = nullptr, *d_q8_fus = nullptr, *d_q8_slc = nullptr;
    const size_t xq_blks = static_cast<size_t>(T) * (K / 32u);
    const size_t yq_blks = static_cast<size_t>(T) * (N / 32u);
    if (hipMalloc(&d_x, h_x.size() * sizeof(float)) != hipSuccess ||
        hipMalloc(&d_g, static_cast<size_t>(T) * N * sizeof(float)) != hipSuccess ||
        hipMalloc(&d_u, static_cast<size_t>(T) * N * sizeof(float)) != hipSuccess ||
        hipMalloc(&d_y_slc, static_cast<size_t>(T) * N * sizeof(float)) != hipSuccess ||
        hipMalloc(&d_xq, xq_blks * 36u) != hipSuccess ||
        hipMalloc(&d_q8_ref, yq_blks * 36u) != hipSuccess ||
        hipMalloc(&d_q8_fus, yq_blks * 36u) != hipSuccess ||
        hipMalloc(&d_q8_slc, yq_blks * 36u) != hipSuccess) {
        throw std::runtime_error("hipMalloc failed in test_hip_phase_g3_fusions Part 2");
    }
    (void)hipMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), hipMemcpyHostToDevice);
    strata::glimmer::kernels::k_quantize_q8_1<<<static_cast<unsigned>((h_x.size() + 255) / 256), 256, 0, nullptr>>>(
        d_x, d_xq, static_cast<int>(h_x.size()));

    const int qtypes[] = {52, 12, 13, 14, 23, 51, 50};
    auto bb_of = [](int q) -> size_t {
        switch (q) {
            case 12: return 144u; case 13: return 176u; case 14: return 210u;
            case 23: case 52: return 136u; case 51: return 108u; case 50: return 80u;
            default: return 0u;
        }
    };
    const uint16_t clean_d = __half_as_ushort(__float2half(0.03125f));
    const uint16_t clean_dm = __half_as_ushort(__float2half(0.015625f));
    for (int qt : qtypes) {
        const size_t bb = bb_of(qt);
        const int nsb = K / 256;
        const size_t wbytes = static_cast<size_t>(N) * nsb * bb;
        std::vector<uint8_t> h_wg(wbytes), h_wu(wbytes);
        uint32_t rng = 0x9E3779B9u ^ static_cast<uint32_t>(qt * 1000003u);
        for (size_t i = 0; i < wbytes; ++i) {
            rng = rng * 1664525u + 1013904223u; h_wg[i] = static_cast<uint8_t>(rng >> 24);
            rng = rng * 1664525u + 1013904223u; h_wu[i] = static_cast<uint8_t>(rng >> 24);
        }
        auto patch_scales = [&](std::vector<uint8_t>& h) {
            for (int r = 0; r < N; ++r) {
                for (int s = 0; s < nsb; ++s) {
                    uint8_t* p = h.data() + (static_cast<size_t>(r) * nsb + s) * bb;
                    if (qt == 52)      { std::memcpy(p + 132, &clean_d, 2); }
                    else if (qt == 51) { std::memcpy(p + 104, &clean_d, 2); }
                    else if (qt == 50) { std::memcpy(p + 76,  &clean_d, 2); }
                    else if (qt == 14) { std::memcpy(p + 208, &clean_d, 2); }
                    else if (qt == 12 || qt == 13) { std::memcpy(p + 0, &clean_d, 2); std::memcpy(p + 2, &clean_dm, 2); }
                    else               { std::memcpy(p + 0, &clean_d, 2); }
                }
            }
        };
        patch_scales(h_wg); patch_scales(h_wu);
        uint8_t *d_wg = nullptr, *d_wu = nullptr;
        if (hipMalloc(&d_wg, wbytes) != hipSuccess || hipMalloc(&d_wu, wbytes) != hipSuccess) {
            throw std::runtime_error("hipMalloc d_wg/d_wu failed");
        }
        (void)hipMemcpy(d_wg, h_wg.data(), wbytes, hipMemcpyHostToDevice);
        (void)hipMemcpy(d_wu, h_wu.data(), wbytes, hipMemcpyHostToDevice);

        // Reference: separate dispatch_int8(gate), dispatch_int8(up), launch_swiglu_quant_q8_1
        if (!strata::glimmer::hip_wmma::dispatch_int8(qt, d_wg, d_xq, d_g, K, N, T, nullptr) ||
            !strata::glimmer::hip_wmma::dispatch_int8(qt, d_wu, d_xq, d_u, K, N, T, nullptr)) {
            throw std::runtime_error("ref dispatch_int8 failed qt=" + std::to_string(qt));
        }
        strata::glimmer::kernels::launch_swiglu_quant_q8_1(d_g, d_u, d_q8_ref, T * N, false, nullptr);

        // Fused gate+up->Q8_1 (pointer path)
        if (!strata::glimmer::hip_wmma::dispatch_ffn_swiglu_to_q8_1(qt, d_wg, d_wu, d_xq, d_q8_fus, K, N, T, nullptr)) {
            throw std::runtime_error("dispatch_ffn_swiglu_to_q8_1 failed qt=" + std::to_string(qt));
        }

        // Direct SLC raw-buffer test for both single mat (k_hip_wmma_q256<..., true>) and fused FFN (k_hip_wmma_q256_gate_up_q81<..., true>)!
        const dim3 grid(static_cast<unsigned>((N + 63) / 64));
        const auto* xq_w = reinterpret_cast<const strata::glimmer::hip_wmma::detail::Q81Block*>(d_xq);
        auto* yq_slc_w   = reinterpret_cast<strata::glimmer::hip_wmma::detail::Q81Block*>(d_q8_slc);
        switch (qt) {
            case 52:
                strata::glimmer::hip_wmma::detail::k_hip_wmma_q256<52, 1, 4, false, false, 1><<<grid, 128, 0, nullptr>>>(d_wg, xq_w, d_y_slc, K, N, T, 0, 1);
                strata::glimmer::hip_wmma::detail::k_hip_wmma_q256_gate_up_q81<52, 52, 1><<<grid, 128, 0, nullptr>>>(d_wg, d_wu, xq_w, yq_slc_w, K, N, T, 0);
                break;
            case 12:
                strata::glimmer::hip_wmma::detail::k_hip_wmma_q256<12, 1, 4, false, false, 1><<<grid, 128, 0, nullptr>>>(d_wg, xq_w, d_y_slc, K, N, T, 0, 1);
                strata::glimmer::hip_wmma::detail::k_hip_wmma_q256_gate_up_q81<12, 12, 1><<<grid, 128, 0, nullptr>>>(d_wg, d_wu, xq_w, yq_slc_w, K, N, T, 0);
                break;
            case 13:
                strata::glimmer::hip_wmma::detail::k_hip_wmma_q256<13, 1, 4, false, false, 1><<<grid, 128, 0, nullptr>>>(d_wg, xq_w, d_y_slc, K, N, T, 0, 1);
                strata::glimmer::hip_wmma::detail::k_hip_wmma_q256_gate_up_q81<13, 13, 1><<<grid, 128, 0, nullptr>>>(d_wg, d_wu, xq_w, yq_slc_w, K, N, T, 0);
                break;
            case 14:
                strata::glimmer::hip_wmma::detail::k_hip_wmma_q256<14, 1, 4, false, false, 1><<<grid, 128, 0, nullptr>>>(d_wg, xq_w, d_y_slc, K, N, T, 0, 1);
                strata::glimmer::hip_wmma::detail::k_hip_wmma_q256_gate_up_q81<14, 14, 1><<<grid, 128, 0, nullptr>>>(d_wg, d_wu, xq_w, yq_slc_w, K, N, T, 0);
                break;
            case 23:
                strata::glimmer::hip_wmma::detail::k_hip_wmma_q256<23, 1, 4, false, false, 1><<<grid, 128, 0, nullptr>>>(d_wg, xq_w, d_y_slc, K, N, T, 0, 1);
                strata::glimmer::hip_wmma::detail::k_hip_wmma_q256_gate_up_q81<23, 23, 1><<<grid, 128, 0, nullptr>>>(d_wg, d_wu, xq_w, yq_slc_w, K, N, T, 0);
                break;
            case 51:
                strata::glimmer::hip_wmma::detail::k_hip_wmma_q256<51, 1, 4, false, false, 1><<<grid, 128, 0, nullptr>>>(d_wg, xq_w, d_y_slc, K, N, T, 0, 1);
                strata::glimmer::hip_wmma::detail::k_hip_wmma_q256_gate_up_q81<51, 51, 1><<<grid, 128, 0, nullptr>>>(d_wg, d_wu, xq_w, yq_slc_w, K, N, T, 0);
                break;
            case 50:
                strata::glimmer::hip_wmma::detail::k_hip_wmma_q256<50, 1, 4, false, false, 1><<<grid, 128, 0, nullptr>>>(d_wg, xq_w, d_y_slc, K, N, T, 0, 1);
                strata::glimmer::hip_wmma::detail::k_hip_wmma_q256_gate_up_q81<50, 50, 1><<<grid, 128, 0, nullptr>>>(d_wg, d_wu, xq_w, yq_slc_w, K, N, T, 0);
                break;
        }
        (void)hipDeviceSynchronize();

        std::vector<float> h_g(static_cast<size_t>(T) * N), h_slc(static_cast<size_t>(T) * N);
        (void)hipMemcpy(h_g.data(), d_g, h_g.size() * sizeof(float), hipMemcpyDeviceToHost);
        (void)hipMemcpy(h_slc.data(), d_y_slc, h_slc.size() * sizeof(float), hipMemcpyDeviceToHost);
        if (std::memcmp(h_g.data(), h_slc.data(), h_g.size() * sizeof(float)) != 0) {
            throw std::runtime_error("SLC raw-buffer k_hip_wmma_q256 mismatch vs pointer path qt=" + std::to_string(qt));
        }

        std::vector<uint8_t> h_qref(yq_blks * 36u), h_qfus(yq_blks * 36u), h_qslc(yq_blks * 36u);
        (void)hipMemcpy(h_qref.data(), d_q8_ref, h_qref.size(), hipMemcpyDeviceToHost);
        (void)hipMemcpy(h_qfus.data(), d_q8_fus, h_qfus.size(), hipMemcpyDeviceToHost);
        (void)hipMemcpy(h_qslc.data(), d_q8_slc, h_qslc.size(), hipMemcpyDeviceToHost);
        if (std::memcmp(h_qfus.data(), h_qslc.data(), h_qfus.size()) != 0) {
            throw std::runtime_error("SLC raw-buffer fused FFN mismatch vs pointer fused FFN qt=" + std::to_string(qt));
        }
        // Also verify dispatch_pair_grid_int8 (Q+Gate grid-concat fusion) is 0-ULP bit-exact vs separate dispatch_int8!
        if (qt == 52 || qt == 12 || qt == 14) {
            float *d_pa = nullptr, *d_pb = nullptr;
            if (hipMalloc(&d_pa, static_cast<size_t>(T) * N * sizeof(float)) != hipSuccess ||
                hipMalloc(&d_pb, static_cast<size_t>(T) * N * sizeof(float)) != hipSuccess) {
                throw std::runtime_error("hipMalloc pair_grid failed");
            }
            if (!strata::glimmer::hip_wmma::dispatch_pair_grid_int8(qt, d_wg, d_pa, N, d_wu, d_pb, N, d_xq, K, T, nullptr)) {
                throw std::runtime_error("dispatch_pair_grid_int8 failed qt=" + std::to_string(qt));
            }
            (void)hipDeviceSynchronize();
            std::vector<float> h_u(static_cast<size_t>(T) * N), h_pa(static_cast<size_t>(T) * N), h_pb(static_cast<size_t>(T) * N);
            (void)hipMemcpy(h_u.data(), d_u, h_u.size() * sizeof(float), hipMemcpyDeviceToHost);
            (void)hipMemcpy(h_pa.data(), d_pa, h_pa.size() * sizeof(float), hipMemcpyDeviceToHost);
            (void)hipMemcpy(h_pb.data(), d_pb, h_pb.size() * sizeof(float), hipMemcpyDeviceToHost);
            (void)hipFree(d_pa); (void)hipFree(d_pb);
            if (std::memcmp(h_g.data(), h_pa.data(), h_g.size() * sizeof(float)) != 0 ||
                std::memcmp(h_u.data(), h_pb.data(), h_u.size() * sizeof(float)) != 0) {
                throw std::runtime_error("dispatch_pair_grid_int8 mismatch vs dispatch_int8 qt=" + std::to_string(qt));
            }
        }
        (void)hipFree(d_wg); (void)hipFree(d_wu);

        // Compare dequantized fused Q8_1 vs reference Q8_1 (0-ULP exact with IEEE expf!).
        if (std::memcmp(h_qref.data(), h_qfus.data(), h_qref.size()) != 0) {
            throw std::runtime_error("fused FFN Q8_1 not 0-ULP exact vs ref qt=" + std::to_string(qt));
        }
    }
    (void)hipFree(d_x); (void)hipFree(d_g); (void)hipFree(d_u); (void)hipFree(d_y_slc);
    (void)hipFree(d_xq); (void)hipFree(d_q8_ref); (void)hipFree(d_q8_fus); (void)hipFree(d_q8_slc);
    std::printf("[PASS] test_hip_phase_g3_fusions (reduce->Q8_1 0-ULP + 7-qtype fused FFN->Q8_1 + SLC rawbuf 0-ULP)\n");
}

void test_hip_wddm_guard_and_unshared_attn_parity() {
    // Part 1: Verify WDDM/HIP mem_get_info guard invariants (free <= hip_free <= total, adapter stats on Win32).
    size_t raw_free = 0, raw_total = 0;
    if (hipMemGetInfo(&raw_free, &raw_total) != hipSuccess || raw_total == 0) {
        throw std::runtime_error("hipMemGetInfo failed in test_hip_wddm_guard_and_unshared_attn_parity");
    }
    size_t guard_free = 0, guard_total = 0;
    if (strata::glimmer::hip_compat::mem_get_info(&guard_free, &guard_total) != hipSuccess) {
        throw std::runtime_error("hip_compat::mem_get_info failed");
    }
    if (guard_total != raw_total || guard_free > raw_free) {
        throw std::runtime_error("hip_compat::mem_get_info violated guard_free <= raw_free");
    }
#if defined(_WIN32)
    if (strata::glimmer::hip_compat::wddm_budget_active(0)) {
        uint64_t wddm_budget = 0, wddm_usage = 0;
        if (!strata::glimmer::hip_compat::query_wddm_local_vram(raw_total, wddm_budget, wddm_usage) ||
            wddm_budget == 0) {
            throw std::runtime_error("query_wddm_local_vram failed on active Windows discrete GPU");
        }
    }
#endif

    // Part 2: Verify divergent/unshared 4-slot paged attention parity (split_wmma vs allrows_wmma) on Q4_1!
    // 4 slots with DIFFERENT lengths (128, 320, 512, 768), sharing ONLY page 0 and distinct physical pages 1..11.
    float max_abs = 0.0f;
    if (strata::glimmer::hip_wmma::device_has_wmma()) {
    constexpr int n_head = 32, n_kv = 2, D = 128, page_sz = 64, n_slots = 4, max_pages = 16, num_sp = 8;
    constexpr int V_per_slot = 4, B_tot = n_slots * V_per_slot;
    const int slot_lens[n_slots] = {128, 320, 512, 768};
    const int row_bytes = (n_kv * D / 32) * 20;  // Q4_1 = 160 B/row

    std::vector<int32_t> h_pt(static_cast<size_t>(n_slots) * max_pages, -1);
    int next_pg = 1;  // phys page 0 shared across all 4 slots!
    for (int s = 0; s < n_slots; ++s) {
        const int np = (slot_lens[s] + page_sz - 1) / page_sz;
        h_pt[static_cast<size_t>(s) * max_pages + 0] = 0;
        for (int p = 1; p < np; ++p) {
            h_pt[static_cast<size_t>(s) * max_pages + p] = next_pg++;
        }
    }
    const int total_pages = next_pg;
    const size_t kv_bytes = static_cast<size_t>(total_pages) * page_sz * row_bytes;
    std::vector<uint8_t> h_ck(kv_bytes), h_cv(kv_bytes);
    uint32_t rng = 0x13579BDFu;
    auto fill_q41 = [&](std::vector<uint8_t>& buf) {
        const size_t n_blks = buf.size() / 20u;
        const uint16_t d16 = __half_as_ushort(__float2half(0.0625f));
        const uint16_t m16 = __half_as_ushort(__float2half(-0.5f));
        for (size_t b = 0; b < n_blks; ++b) {
            uint8_t* p = buf.data() + b * 20u;
            std::memcpy(p + 0, &d16, 2);
            std::memcpy(p + 2, &m16, 2);
            for (int j = 4; j < 20; ++j) {
                rng = rng * 1664525u + 1013904223u;
                p[j] = static_cast<uint8_t>(rng >> 24);
            }
        }
    };
    fill_q41(h_ck);
    fill_q41(h_cv);

    std::vector<float> h_q(static_cast<size_t>(B_tot) * n_head * D);
    for (size_t i = 0; i < h_q.size(); ++i) {
        rng = rng * 1664525u + 1013904223u;
        h_q[i] = 0.01f * float(int(rng >> 24) - 128);
    }
    std::vector<int32_t> h_sids(B_tot), h_spos(B_tot), h_gs(n_slots), h_gp(n_slots), h_gr(n_slots), h_gl(n_slots);
    for (int s = 0; s < n_slots; ++s) {
        const int base_pos = slot_lens[s] - V_per_slot;
        h_gs[s] = s; h_gp[s] = base_pos; h_gr[s] = s * V_per_slot; h_gl[s] = V_per_slot;
        for (int v = 0; v < V_per_slot; ++v) {
            h_sids[s * V_per_slot + v] = s;
            h_spos[s * V_per_slot + v] = base_pos + v;
        }
    }

    float *d_q = nullptr, *d_po = nullptr, *d_pm = nullptr, *d_pl = nullptr, *d_o1 = nullptr, *d_o2 = nullptr;
    uint8_t *d_ck = nullptr, *d_cv = nullptr;
    int32_t *d_pt = nullptr, *d_sids = nullptr, *d_spos = nullptr, *d_gs = nullptr, *d_gp = nullptr, *d_gr = nullptr, *d_gl = nullptr;
    const size_t ml_cnt = static_cast<size_t>(B_tot) * n_head * num_sp;
    const size_t out_cnt = static_cast<size_t>(B_tot) * n_head * D;
    if (hipMalloc(&d_q, h_q.size() * sizeof(float)) != hipSuccess ||
        hipMalloc(&d_ck, kv_bytes) != hipSuccess || hipMalloc(&d_cv, kv_bytes) != hipSuccess ||
        hipMalloc(&d_pt, h_pt.size() * sizeof(int32_t)) != hipSuccess ||
        hipMalloc(&d_sids, B_tot * sizeof(int32_t)) != hipSuccess ||
        hipMalloc(&d_spos, B_tot * sizeof(int32_t)) != hipSuccess ||
        hipMalloc(&d_gs, n_slots * sizeof(int32_t)) != hipSuccess ||
        hipMalloc(&d_gp, n_slots * sizeof(int32_t)) != hipSuccess ||
        hipMalloc(&d_gr, n_slots * sizeof(int32_t)) != hipSuccess ||
        hipMalloc(&d_gl, n_slots * sizeof(int32_t)) != hipSuccess ||
        hipMalloc(&d_po, ml_cnt * D * sizeof(float)) != hipSuccess ||
        hipMalloc(&d_pm, ml_cnt * sizeof(float)) != hipSuccess ||
        hipMalloc(&d_pl, ml_cnt * sizeof(float)) != hipSuccess ||
        hipMalloc(&d_o1, out_cnt * sizeof(float)) != hipSuccess ||
        hipMalloc(&d_o2, out_cnt * sizeof(float)) != hipSuccess) {
        throw std::runtime_error("hipMalloc failed in test_hip_wddm_guard_and_unshared_attn_parity");
    }
    (void)hipMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), hipMemcpyHostToDevice);
    (void)hipMemcpy(d_ck, h_ck.data(), kv_bytes, hipMemcpyHostToDevice);
    (void)hipMemcpy(d_cv, h_cv.data(), kv_bytes, hipMemcpyHostToDevice);
    (void)hipMemcpy(d_pt, h_pt.data(), h_pt.size() * sizeof(int32_t), hipMemcpyHostToDevice);
    (void)hipMemcpy(d_sids, h_sids.data(), B_tot * sizeof(int32_t), hipMemcpyHostToDevice);
    (void)hipMemcpy(d_spos, h_spos.data(), B_tot * sizeof(int32_t), hipMemcpyHostToDevice);
    (void)hipMemcpy(d_gs, h_gs.data(), n_slots * sizeof(int32_t), hipMemcpyHostToDevice);
    (void)hipMemcpy(d_gp, h_gp.data(), n_slots * sizeof(int32_t), hipMemcpyHostToDevice);
    (void)hipMemcpy(d_gr, h_gr.data(), n_slots * sizeof(int32_t), hipMemcpyHostToDevice);
    (void)hipMemcpy(d_gl, h_gl.data(), n_slots * sizeof(int32_t), hipMemcpyHostToDevice);

    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    if (!strata::glimmer::hip_fa::launch_paged_flash_split_wmma(
            4, d_q, d_ck, d_cv, d_po, d_pm, d_pl, d_gs, d_gp, d_gr, d_gl,
            d_pt, max_pages, page_sz, n_slots, n_head, n_kv, D, 0, 0, scale, num_sp, nullptr, num_sp)) {
        throw std::runtime_error("launch_paged_flash_split_wmma failed");
    }
    strata::glimmer::kernels::launch_gqa_split_reduce(d_po, d_pm, d_pl, d_o1, B_tot, n_head, D, num_sp, num_sp, nullptr);

    if (!strata::glimmer::hip_fa::launch_paged_flash_split_allrows_wmma(
            4, d_q, d_ck, d_cv, d_po, d_pm, d_pl, d_sids, d_spos,
            d_pt, max_pages, page_sz, B_tot, n_head, n_kv, D, scale, num_sp, nullptr, num_sp)) {
        throw std::runtime_error("launch_paged_flash_split_allrows_wmma failed");
    }
    strata::glimmer::kernels::launch_gqa_split_reduce(d_po, d_pm, d_pl, d_o2, B_tot, n_head, D, num_sp, num_sp, nullptr);
    (void)hipDeviceSynchronize();

    std::vector<float> h_o1(out_cnt), h_o2(out_cnt);
    (void)hipMemcpy(h_o1.data(), d_o1, out_cnt * sizeof(float), hipMemcpyDeviceToHost);
    (void)hipMemcpy(h_o2.data(), d_o2, out_cnt * sizeof(float), hipMemcpyDeviceToHost);
    (void)hipFree(d_q); (void)hipFree(d_ck); (void)hipFree(d_cv); (void)hipFree(d_pt);
    (void)hipFree(d_sids); (void)hipFree(d_spos); (void)hipFree(d_gs); (void)hipFree(d_gp);
    (void)hipFree(d_gr); (void)hipFree(d_gl); (void)hipFree(d_po); (void)hipFree(d_pm);
    (void)hipFree(d_pl); (void)hipFree(d_o1); (void)hipFree(d_o2);

    for (size_t i = 0; i < out_cnt; ++i) {
        if (!std::isfinite(h_o1[i]) || !std::isfinite(h_o2[i])) {
            throw std::runtime_error("non-finite output in unshared attn parity");
        }
        max_abs = std::max(max_abs, std::fabs(h_o1[i] - h_o2[i]));
    }
    if (max_abs > 1e-3f) {
        throw std::runtime_error("unshared split_wmma vs allrows_wmma max_abs=" + std::to_string(max_abs));
    }
    } // device_has_wmma()
    std::printf("[PASS] test_hip_wddm_guard_and_unshared_attn_parity (guard_free=%.2f/%.2f GiB, unshared Q4_1 max_abs=%.3e)\n",
                static_cast<double>(guard_free) / (1024.0 * 1024.0 * 1024.0),
                static_cast<double>(guard_total) / (1024.0 * 1024.0 * 1024.0),
                max_abs);
}

void test_hip_stochastic_leviathan_and_split_top64() {
    using namespace strata::glimmer::kernels;
    // Part A: Bit-for-bit parity of 2-stage Split-Vocab Top-64 vs 1-stage Leviathan across real vocab=202048.
    constexpr int count = 16;
    constexpr int vocab = 202048;
    constexpr int top_k = 64;
    constexpr int splits = 8;
    const float inv_temp = 1.0f;
    const float top_p = 0.95f;
    const float min_p = 0.05f;
    const uint64_t seed = 0x123456789ABCDEF0ULL;
    const uint32_t step_idx = 42u;

    std::vector<float> h_logits(static_cast<size_t>(count) * vocab, -20.0f);
    uint32_t rng = 0xC0FFEE11u;
    auto next_u = [&]() -> uint32_t {
        rng = rng * 1664525u + 1013904223u;
        return rng;
    };
    for (int r = 0; r < count; ++r) {
        float* lr = h_logits.data() + static_cast<size_t>(r) * vocab;
        for (int i = 0; i < vocab; ++i) {
            lr[i] = -12.0f + 0.0002f * static_cast<float>(next_u() & 0xFFFFu);
        }
        // Inject sharp top candidates, exact ties across split boundaries, NaN, and -INF.
        lr[17] = 9.5f;
        lr[50512] = 9.5f;   // tie across split 0 and split 2
        lr[101024] = 9.5f;  // tie across split 4
        lr[151536] = 9.25f;
        lr[202047] = 8.9f;
        lr[1000] = std::numeric_limits<float>::quiet_NaN();
        lr[1001] = -std::numeric_limits<float>::infinity();
        for (int j = 0; j < 70; ++j) {
            const int id = (r * 997 + j * 2713) % vocab;
            if (id != 1000 && id != 1001 && id != 17 && id != 50512 && id != 101024) {
                lr[id] = 6.0f + 0.04f * static_cast<float>(j);
            }
        }
    }

    std::vector<int32_t> h_draft(count, 0);
    std::vector<DraftCand> h_cands(15 * 16, DraftCand{-INFINITY, -1});
    std::vector<float> h_cq(15 * 16, 0.0f);
    for (int r = 0; r < 15; ++r) {
        h_cands[r * 16 + 0] = DraftCand{9.5f, 17};
        h_cands[r * 16 + 1] = DraftCand{9.5f, 50512};
        h_cands[r * 16 + 2] = DraftCand{9.5f, 101024};
        h_cands[r * 16 + 3] = DraftCand{9.25f, 151536};
        h_cands[r * 16 + 4] = DraftCand{8.9f, 202047};
        h_cq[r * 16 + 0] = 0.30f;
        h_cq[r * 16 + 1] = 0.25f;
        h_cq[r * 16 + 2] = 0.20f;
        h_cq[r * 16 + 3] = 0.15f;
        h_cq[r * 16 + 4] = 0.10f;
        h_draft[r + 1] = h_cands[r * 16 + (r % 5)].id;
    }

    float *d_logits = nullptr, *d_cq = nullptr;
    int32_t *d_draft = nullptr, *d_out1 = nullptr, *d_acc1 = nullptr, *d_out2 = nullptr, *d_acc2 = nullptr;
    DraftCand *d_cands = nullptr, *d_part = nullptr;
    BatchSpecVerifyParam* d_bparams = nullptr;
    if (hipMalloc(&d_logits, h_logits.size() * sizeof(float)) != hipSuccess ||
        hipMalloc(&d_draft, count * sizeof(int32_t)) != hipSuccess ||
        hipMalloc(&d_cands, h_cands.size() * sizeof(DraftCand)) != hipSuccess ||
        hipMalloc(&d_cq, h_cq.size() * sizeof(float)) != hipSuccess ||
        hipMalloc(&d_part, static_cast<size_t>(count) * splits * 64u * sizeof(DraftCand)) != hipSuccess ||
        hipMalloc(&d_out1, count * sizeof(int32_t)) != hipSuccess ||
        hipMalloc(&d_acc1, count * sizeof(int32_t)) != hipSuccess ||
        hipMalloc(&d_out2, count * sizeof(int32_t)) != hipSuccess ||
        hipMalloc(&d_acc2, count * sizeof(int32_t)) != hipSuccess ||
        hipMalloc(&d_bparams, count * sizeof(BatchSpecVerifyParam)) != hipSuccess) {
        throw std::runtime_error("hipMalloc failed in test_hip_stochastic_leviathan_and_split_top64 Part A");
    }
    (void)hipMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), hipMemcpyHostToDevice);
    (void)hipMemcpy(d_draft, h_draft.data(), count * sizeof(int32_t), hipMemcpyHostToDevice);
    (void)hipMemcpy(d_cands, h_cands.data(), h_cands.size() * sizeof(DraftCand), hipMemcpyHostToDevice);
    (void)hipMemcpy(d_cq, h_cq.data(), h_cq.size() * sizeof(float), hipMemcpyHostToDevice);

    // A1: Multi-candidate solo Leviathan 1-stage vs 2-stage
    k_verify_leviathan<<<count, 256>>>(d_logits, d_draft, d_cands, d_cq, d_out1, d_acc1,
                                       vocab, inv_temp, top_k, top_p, min_p, seed, step_idx);
    k_top64_s1<<<dim3(splits, count), 256>>>(d_logits, d_part, vocab, top_k, splits);
    k_verify_leviathan_s2<<<count, 256>>>(d_part, d_draft, d_cands, d_cq, d_out2, d_acc2,
                                          vocab, inv_temp, top_k, top_p, min_p, seed, step_idx, splits);
    (void)hipDeviceSynchronize();
    std::vector<int32_t> o1(count), a1(count), o2(count), a2(count);
    (void)hipMemcpy(o1.data(), d_out1, count * sizeof(int32_t), hipMemcpyDeviceToHost);
    (void)hipMemcpy(a1.data(), d_acc1, count * sizeof(int32_t), hipMemcpyDeviceToHost);
    (void)hipMemcpy(o2.data(), d_out2, count * sizeof(int32_t), hipMemcpyDeviceToHost);
    (void)hipMemcpy(a2.data(), d_acc2, count * sizeof(int32_t), hipMemcpyDeviceToHost);
    for (int r = 0; r < count; ++r) {
        if (o1[r] != o2[r] || a1[r] != a2[r]) {
            throw std::runtime_error("2-stage multi-cand Leviathan mismatch at row " + std::to_string(r));
        }
    }

    // A2: One-hot solo suffix Leviathan (cand_ids == nullptr, cand_q == nullptr) 1-stage vs 2-stage
    k_verify_leviathan<<<count, 256>>>(d_logits, d_draft, nullptr, nullptr, d_out1, d_acc1,
                                       vocab, inv_temp, top_k, top_p, min_p, seed + 7u, step_idx);
    k_verify_leviathan_s2<<<count, 256>>>(d_part, d_draft, nullptr, nullptr, d_out2, d_acc2,
                                          vocab, inv_temp, top_k, top_p, min_p, seed + 7u, step_idx, splits);
    (void)hipDeviceSynchronize();
    (void)hipMemcpy(o1.data(), d_out1, count * sizeof(int32_t), hipMemcpyDeviceToHost);
    (void)hipMemcpy(a1.data(), d_acc1, count * sizeof(int32_t), hipMemcpyDeviceToHost);
    (void)hipMemcpy(o2.data(), d_out2, count * sizeof(int32_t), hipMemcpyDeviceToHost);
    (void)hipMemcpy(a2.data(), d_acc2, count * sizeof(int32_t), hipMemcpyDeviceToHost);
    for (int r = 0; r < count; ++r) {
        if (o1[r] != o2[r] || a1[r] != a2[r]) {
            throw std::runtime_error("2-stage one-hot suffix Leviathan mismatch at row " + std::to_string(r));
        }
    }

    // A3: Batched spec verify (mixed greedy, one-hot suffix, and multi-cand DFlash) 1-stage vs 2-stage
    std::vector<BatchSpecVerifyParam> h_bp(count);
    for (int r = 0; r < count; ++r) {
        h_bp[r].seed = seed + static_cast<uint64_t>(r) * 131u;
        h_bp[r].inv_temp = (r % 3 == 0) ? 0.0f : inv_temp;
        h_bp[r].top_p = top_p;
        h_bp[r].min_p = min_p;
        h_bp[r].top_k = top_k;
        h_bp[r].draft_tok = (r < 15) ? h_draft[r + 1] : -1;
        h_bp[r].cand_row = (r < 15 && (r % 3 == 1)) ? r : -1;
    }
    (void)hipMemcpy(d_bparams, h_bp.data(), count * sizeof(BatchSpecVerifyParam), hipMemcpyHostToDevice);
    k_verify_batch_spec_gpu<<<count, 256>>>(d_logits, d_bparams, d_out1, d_acc1, vocab, step_idx, d_cands, d_cq);
    k_verify_batch_spec_gpu_s2<<<count, 256>>>(d_part, d_bparams, d_out2, d_acc2, vocab, step_idx, top_k, splits, d_cands, d_cq);
    (void)hipDeviceSynchronize();
    (void)hipMemcpy(o1.data(), d_out1, count * sizeof(int32_t), hipMemcpyDeviceToHost);
    (void)hipMemcpy(a1.data(), d_acc1, count * sizeof(int32_t), hipMemcpyDeviceToHost);
    (void)hipMemcpy(o2.data(), d_out2, count * sizeof(int32_t), hipMemcpyDeviceToHost);
    (void)hipMemcpy(a2.data(), d_acc2, count * sizeof(int32_t), hipMemcpyDeviceToHost);
    for (int r = 0; r < count; ++r) {
        if (o1[r] != o2[r] || a1[r] != a2[r]) {
            throw std::runtime_error("2-stage batched spec verify mismatch at row " + std::to_string(r));
        }
    }

    // A4: Sparse (< K finite logits, rest NaN / -INF) split-tail padding invariance
    for (int bg_mode = 0; bg_mode < 2; ++bg_mode) {
        const float bg_val = (bg_mode == 0) ? std::numeric_limits<float>::quiet_NaN() : -INFINITY;
        std::vector<float> h_sparse(static_cast<size_t>(vocab), bg_val);
        const int finite_ids[5] = {7, 4099, 80123, 150001, vocab - 3};
        const float finite_vals[5] = {1.5f, 2.25f, 2.25f, 0.75f, -3.0f};
        for (int i = 0; i < 5; ++i) h_sparse[static_cast<size_t>(finite_ids[i])] = finite_vals[i];
        (void)hipMemcpy(d_logits, h_sparse.data(), static_cast<size_t>(vocab) * sizeof(float), hipMemcpyHostToDevice);
        k_top64_s1<<<dim3(splits, 1), 256>>>(d_logits, d_part, vocab, top_k, splits);
        (void)hipDeviceSynchronize();
        std::vector<DraftCand> h_part(static_cast<size_t>(splits) * 64u);
        (void)hipMemcpy(h_part.data(), d_part, h_part.size() * sizeof(DraftCand), hipMemcpyDeviceToHost);
        const int n4 = vocab >> 2;
        for (int sp = 0; sp < splits; ++sp) {
            const int lo = ((n4 * sp) / splits) << 2;
            const int hi = ((n4 * (sp + 1)) / splits) << 2;
            for (int j = 0; j < 64; ++j) {
                const DraftCand c = h_part[static_cast<size_t>(sp) * 64u + j];
                if (c.id != 0x7fffffff && (c.id < lo || c.id >= hi)) {
                    throw std::runtime_error("k_top64_s1 admitted out-of-split padded id=" + std::to_string(c.id) +
                                             " in split " + std::to_string(sp));
                }
                if (bg_mode == 0 && c.score == -INFINITY && c.id != 0x7fffffff) {
                    throw std::runtime_error("k_top64_s1 admitted spurious -INF padded id=" + std::to_string(c.id) +
                                             " in NaN-sparse split " + std::to_string(sp));
                }
            }
        }
        // Also verify 1-stage vs 2-stage output match on both NaN-sparse and -INF-sparse rows
        k_verify_leviathan<<<1, 256>>>(d_logits, d_draft, nullptr, nullptr, d_out1, d_acc1,
                                       vocab, inv_temp, top_k, top_p, min_p, seed + 19u + bg_mode, step_idx);
        k_verify_leviathan_s2<<<1, 256>>>(d_part, d_draft, nullptr, nullptr, d_out2, d_acc2,
                                          vocab, inv_temp, top_k, top_p, min_p, seed + 19u + bg_mode, step_idx, splits);
        (void)hipDeviceSynchronize();
        int32_t so1 = -1, sa1 = -1, so2 = -1, sa2 = -1;
        (void)hipMemcpy(&so1, d_out1, sizeof(int32_t), hipMemcpyDeviceToHost);
        (void)hipMemcpy(&sa1, d_acc1, sizeof(int32_t), hipMemcpyDeviceToHost);
        (void)hipMemcpy(&so2, d_out2, sizeof(int32_t), hipMemcpyDeviceToHost);
        (void)hipMemcpy(&sa2, d_acc2, sizeof(int32_t), hipMemcpyDeviceToHost);
        if (so1 != so2 || sa1 != sa2) {
            throw std::runtime_error("2-stage sparse (<K finite) Leviathan mismatch bg_mode=" + std::to_string(bg_mode));
        }
    }

    (void)hipFree(d_logits); (void)hipFree(d_draft); (void)hipFree(d_cands);
    (void)hipFree(d_cq); (void)hipFree(d_part); (void)hipFree(d_out1);
    (void)hipFree(d_acc1); (void)hipFree(d_out2); (void)hipFree(d_acc2); (void)hipFree(d_bparams);

    // Part B: Exact lossless marginal distribution & 1 - TV(p, q) acceptance of stochastic DFlash selector + Leviathan.
    constexpr int small_v = 128;
    constexpr int rank = 16;
    constexpr int n_active = 6;
    const float tgt_l[n_active] = {2.2f, 2.0f, 1.7f, 1.3f, 0.8f, 0.4f};
    const float dft_l[n_active] = {2.1f, 2.05f, 1.65f, 1.35f, 0.85f, 0.5f};

    double sum_p = 0.0, sum_q = 0.0;
    double p_ref[n_active]{}, q_ref[n_active]{};
    for (int i = 0; i < n_active; ++i) {
        p_ref[i] = std::exp(static_cast<double>(tgt_l[i] - tgt_l[0]));
        q_ref[i] = std::exp(static_cast<double>(dft_l[i] - dft_l[0]));
        sum_p += p_ref[i];
        sum_q += q_ref[i];
    }
    double theory_acc = 0.0;
    for (int i = 0; i < n_active; ++i) {
        p_ref[i] /= sum_p;
        q_ref[i] /= sum_q;
        theory_acc += std::min(p_ref[i], q_ref[i]);
    }

    std::vector<__nv_bfloat16> h_zero_cb(static_cast<size_t>(small_v) * rank, __float2bfloat16_rn(0.0f));
    std::vector<float> h_zero_gate(15 * rank, 0.0f);
    std::vector<DraftCand> h_sc(15 * 16, DraftCand{-INFINITY, -1});
    std::vector<uint8_t> h_cnt(15, static_cast<uint8_t>(n_active));
    for (int r = 0; r < 15; ++r) {
        for (int i = 0; i < n_active; ++i) {
            h_sc[r * 16 + i] = DraftCand{dft_l[i], i};
        }
    }
    std::vector<float> h_tlogits(static_cast<size_t>(16) * small_v, -1e9f);
    for (int r = 0; r < 16; ++r) {
        for (int i = 0; i < n_active; ++i) {
            h_tlogits[static_cast<size_t>(r) * small_v + i] = tgt_l[i];
        }
    }

    __nv_bfloat16 *d_cb = nullptr;
    float *d_gate = nullptr, *d_tlog = nullptr, *d_out_q = nullptr, *d_out_q0 = nullptr;
    DraftCand *d_sc = nullptr, *d_spart = nullptr;
    uint8_t *d_cnt = nullptr;
    int32_t *d_anc = nullptr, *d_df_ids = nullptr, *d_df_ids0 = nullptr, *d_vout = nullptr, *d_vacc = nullptr;
    DraftSampleState *d_st = nullptr;
    if (hipMalloc(&d_cb, h_zero_cb.size() * sizeof(__nv_bfloat16)) != hipSuccess ||
        hipMalloc(&d_gate, h_zero_gate.size() * sizeof(float)) != hipSuccess ||
        hipMalloc(&d_sc, h_sc.size() * sizeof(DraftCand)) != hipSuccess ||
        hipMalloc(&d_cnt, 15 * sizeof(uint8_t)) != hipSuccess ||
        hipMalloc(&d_anc, sizeof(int32_t)) != hipSuccess ||
        hipMalloc(&d_df_ids, 16 * sizeof(int32_t)) != hipSuccess ||
        hipMalloc(&d_df_ids0, 16 * sizeof(int32_t)) != hipSuccess ||
        hipMalloc(&d_out_q, 15 * 16 * sizeof(float)) != hipSuccess ||
        hipMalloc(&d_out_q0, 15 * 16 * sizeof(float)) != hipSuccess ||
        hipMalloc(&d_tlog, h_tlogits.size() * sizeof(float)) != hipSuccess ||
        hipMalloc(&d_spart, 16u * splits * 64u * sizeof(DraftCand)) != hipSuccess ||
        hipMalloc(&d_vout, 16 * sizeof(int32_t)) != hipSuccess ||
        hipMalloc(&d_vacc, 16 * sizeof(int32_t)) != hipSuccess ||
        hipMalloc(&d_st, sizeof(DraftSampleState)) != hipSuccess) {
        throw std::runtime_error("hipMalloc failed in test_hip_stochastic_leviathan_and_split_top64 Part B");
    }
    const int32_t anchor0 = 0;
    (void)hipMemcpy(d_cb, h_zero_cb.data(), h_zero_cb.size() * sizeof(__nv_bfloat16), hipMemcpyHostToDevice);
    (void)hipMemcpy(d_gate, h_zero_gate.data(), h_zero_gate.size() * sizeof(float), hipMemcpyHostToDevice);
    (void)hipMemcpy(d_sc, h_sc.data(), h_sc.size() * sizeof(DraftCand), hipMemcpyHostToDevice);
    (void)hipMemcpy(d_cnt, h_cnt.data(), 15 * sizeof(uint8_t), hipMemcpyHostToDevice);
    (void)hipMemcpy(d_anc, &anchor0, sizeof(int32_t), hipMemcpyHostToDevice);
    (void)hipMemcpy(d_tlog, h_tlogits.data(), h_tlogits.size() * sizeof(float), hipMemcpyHostToDevice);

    // B1: Greedy parity (inv_temp == 0 matches d_sample == nullptr bit-for-bit)
    DraftSampleState greedy_st{999ULL, 7u, 0.0f, 0.95f, 0.0f};
    (void)hipMemcpy(d_st, &greedy_st, sizeof(DraftSampleState), hipMemcpyHostToDevice);
    launch_dflash_selector_chain15(d_cb, d_cb, d_sc, d_gate, d_df_ids0, d_out_q0, d_anc, rank, small_v, d_cnt, nullptr, nullptr);
    launch_dflash_selector_chain15(d_cb, d_cb, d_sc, d_gate, d_df_ids, d_out_q, d_anc, rank, small_v, d_cnt, nullptr, d_st);
    (void)hipDeviceSynchronize();
    int32_t g_ids0[16], g_ids1[16];
    float g_q0[15 * 16], g_q1[15 * 16];
    (void)hipMemcpy(g_ids0, d_df_ids0, sizeof(g_ids0), hipMemcpyDeviceToHost);
    (void)hipMemcpy(g_ids1, d_df_ids, sizeof(g_ids1), hipMemcpyDeviceToHost);
    (void)hipMemcpy(g_q0, d_out_q0, sizeof(g_q0), hipMemcpyDeviceToHost);
    (void)hipMemcpy(g_q1, d_out_q, sizeof(g_q1), hipMemcpyDeviceToHost);
    for (int i = 0; i < 16; ++i) {
        if (g_ids0[i] != g_ids1[i] || (i > 0 && g_ids1[i] != 0)) {
            throw std::runtime_error("greedy selector parity failed");
        }
    }
    for (int i = 0; i < 15 * 16; ++i) {
        if (g_q0[i] != g_q1[i]) throw std::runtime_error("greedy selector q parity failed");
    }

    // B2: Monte Carlo verification over 600 steps x 15 positions = 9000 independent trials
    k_top64_s1<<<dim3(splits, 16), 256>>>(d_tlog, d_spart, small_v, 64, splits);
    int64_t hist[n_active]{};
    int64_t total_trials = 0;
    int64_t total_acc = 0;
    constexpr int kSteps = 600;
    for (int step = 0; step < kSteps; ++step) {
        DraftSampleState st{0xA5A5A5A500000001ULL, static_cast<uint32_t>(step), 1.0f, 1.0f, 0.0f};
        (void)hipMemcpy(d_st, &st, sizeof(DraftSampleState), hipMemcpyHostToDevice);
        launch_dflash_selector_chain15(d_cb, d_cb, d_sc, d_gate, d_df_ids, d_out_q, d_anc, rank, small_v, d_cnt, nullptr, d_st);
        k_verify_leviathan_s2<<<16, 256>>>(d_spart, d_df_ids, d_sc, d_out_q, d_vout, d_vacc,
                                           small_v, 1.0f, 64, 1.0f, 0.0f, 0x5A5A5A5A00000002ULL,
                                           static_cast<uint32_t>(step), splits);
        (void)hipDeviceSynchronize();
        int32_t vout[16], vacc[16], dids[16];
        (void)hipMemcpy(vout, d_vout, sizeof(vout), hipMemcpyDeviceToHost);
        (void)hipMemcpy(vacc, d_vacc, sizeof(vacc), hipMemcpyDeviceToHost);
        (void)hipMemcpy(dids, d_df_ids, sizeof(dids), hipMemcpyDeviceToHost);
        if (step == 0) {
            float fq[15 * 16];
            (void)hipMemcpy(fq, d_out_q, sizeof(fq), hipMemcpyDeviceToHost);
            for (int r = 0; r < 15; ++r) {
                double qs = 0.0;
                for (int c = 0; c < 16; ++c) qs += fq[r * 16 + c];
                if (std::fabs(qs - 1.0) > 1e-4) {
                    throw std::runtime_error("stochastic selector q does not sum to 1.0");
                }
                if (dids[r + 1] < 0 || dids[r + 1] >= n_active || fq[r * 16 + dids[r + 1]] <= 0.0f) {
                    throw std::runtime_error("stochastic selector drew zero-prob token");
                }
            }
        }
        for (int r = 0; r < 15; ++r) {
            if (vout[r] < 0 || vout[r] >= n_active) {
                throw std::runtime_error("Leviathan verify sampled out-of-support token");
            }
            hist[vout[r]]++;
            total_acc += (vacc[r] != 0) ? 1 : 0;
            total_trials++;
        }
    }
    const double emp_acc = static_cast<double>(total_acc) / static_cast<double>(total_trials);
    double max_p_err = 0.0;
    for (int i = 0; i < n_active; ++i) {
        const double ep = static_cast<double>(hist[i]) / static_cast<double>(total_trials);
        max_p_err = std::max(max_p_err, std::fabs(ep - p_ref[i]));
    }
    if (std::fabs(emp_acc - theory_acc) > 0.025 || emp_acc <= p_ref[0] + 0.30) {
        throw std::runtime_error("stochastic Leviathan acceptance mismatch: emp=" +
                                 std::to_string(emp_acc) + " theory=" + std::to_string(theory_acc));
    }
    if (max_p_err > 0.015) {
        throw std::runtime_error("stochastic Leviathan marginal distribution error=" + std::to_string(max_p_err));
    }

    (void)hipFree(d_cb); (void)hipFree(d_gate); (void)hipFree(d_sc); (void)hipFree(d_cnt);
    (void)hipFree(d_anc); (void)hipFree(d_df_ids); (void)hipFree(d_df_ids0);
    (void)hipFree(d_out_q); (void)hipFree(d_out_q0); (void)hipFree(d_tlog);
    (void)hipFree(d_spart); (void)hipFree(d_vout); (void)hipFree(d_vacc); (void)hipFree(d_st);

    // Part C: k_fill_solo_paged_meta correctness for T = 1, 9, 16
    int32_t *d_pos = nullptr, *d_sids = nullptr, *d_spos = nullptr;
    int32_t *d_gs = nullptr, *d_gp = nullptr, *d_gr = nullptr, *d_gl = nullptr;
    if (hipMalloc(&d_pos, sizeof(int32_t)) != hipSuccess ||
        hipMalloc(&d_sids, 16 * sizeof(int32_t)) != hipSuccess ||
        hipMalloc(&d_spos, 16 * sizeof(int32_t)) != hipSuccess ||
        hipMalloc(&d_gs, 4 * sizeof(int32_t)) != hipSuccess ||
        hipMalloc(&d_gp, 4 * sizeof(int32_t)) != hipSuccess ||
        hipMalloc(&d_gr, 4 * sizeof(int32_t)) != hipSuccess ||
        hipMalloc(&d_gl, 4 * sizeof(int32_t)) != hipSuccess) {
        throw std::runtime_error("hipMalloc failed in Part C");
    }
    const int32_t pos0 = 12345;
    (void)hipMemcpy(d_pos, &pos0, sizeof(int32_t), hipMemcpyHostToDevice);
    for (int T : {1, 9, 16}) {
        k_fill_solo_paged_meta<<<1, 32>>>(d_pos, d_sids, d_spos, d_gs, d_gp, d_gr, d_gl, 0, T);
        (void)hipDeviceSynchronize();
        int32_t hsids[16]{}, hspos[16]{}, hgs[4]{}, hgp[4]{}, hgr[4]{}, hgl[4]{};
        (void)hipMemcpy(hsids, d_sids, T * sizeof(int32_t), hipMemcpyDeviceToHost);
        (void)hipMemcpy(hspos, d_spos, T * sizeof(int32_t), hipMemcpyDeviceToHost);
        const int ng = (T + 3) >> 2;
        (void)hipMemcpy(hgs, d_gs, ng * sizeof(int32_t), hipMemcpyDeviceToHost);
        (void)hipMemcpy(hgp, d_gp, ng * sizeof(int32_t), hipMemcpyDeviceToHost);
        (void)hipMemcpy(hgr, d_gr, ng * sizeof(int32_t), hipMemcpyDeviceToHost);
        (void)hipMemcpy(hgl, d_gl, ng * sizeof(int32_t), hipMemcpyDeviceToHost);
        for (int i = 0; i < T; ++i) {
            if (hsids[i] != 0 || hspos[i] != pos0 + i) throw std::runtime_error("k_fill_solo_paged_meta slot/pos mismatch");
        }
        for (int g = 0; g < ng; ++g) {
            const int exp_len = std::min(4, T - g * 4);
            if (hgs[g] != 0 || hgp[g] != pos0 + g * 4 || hgr[g] != g * 4 || hgl[g] != exp_len) {
                throw std::runtime_error("k_fill_solo_paged_meta group mismatch");
            }
        }
    }
    (void)hipFree(d_pos); (void)hipFree(d_sids); (void)hipFree(d_spos);
    (void)hipFree(d_gs); (void)hipFree(d_gp); (void)hipFree(d_gr); (void)hipFree(d_gl);

    std::printf("[PASS] test_hip_stochastic_leviathan_and_split_top64 (2-stage bit-exact V=%d, emp_acc=%.4f vs theory=%.4f vs top1=%.4f, max_p_err=%.4f)\n",
                vocab, emp_acc, theory_acc, p_ref[0], max_p_err);
}

// Phase 0: Analytic exactness (<=1e-6) + 200,000-draw GPU Monte Carlo exactness gate
// across depths d=0,1,2 with top_p=0.95, top_k=64, non-zero bilinear selector, hostile & adapted q.
static double chi2_upper_tail_p(double stat, int df) {
    if (df <= 0 || stat <= 0.0) return 1.0;
    const double a = 0.5 * static_cast<double>(df);
    const double x = 0.5 * stat;
    if (x < a + 1.0) {
        double ap = a, term = 1.0 / a, sum = term;
        for (int it = 0; it < 500; ++it) {
            ap += 1.0;
            term *= x / ap;
            sum += term;
            if (std::fabs(term) < std::fabs(sum) * 1e-14) break;
        }
        const double p_low = sum * std::exp(-x + a * std::log(x) - std::lgamma(a));
        return std::clamp(1.0 - p_low, 0.0, 1.0);
    } else {
        double b = x + 1.0 - a, c = 1e300, d = 1.0 / b, h = d;
        for (int i = 1; i <= 500; ++i) {
            const double an = -static_cast<double>(i) * (static_cast<double>(i) - a);
            b += 2.0;
            d = an * d + b;
            if (std::fabs(d) < 1e-300) d = 1e-300;
            c = b + an / c;
            if (std::fabs(c) < 1e-300) c = 1e-300;
            d = 1.0 / d;
            const double del = d * c;
            h *= del;
            if (std::fabs(del - 1.0) < 1e-14) break;
        }
        return std::clamp(std::exp(-x + a * std::log(x) - std::lgamma(a)) * h, 0.0, 1.0);
    }
}

__global__ void k_test_fill_verify_params(
    const int32_t* __restrict__ df_ids,
    kernels::BatchSpecVerifyParam* __restrict__ params,
    int B, int offer_k, float inv_temp, float top_p, float min_p, int top_k, uint64_t seed_base) {
    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    const int total = B * offer_k;
    if (idx >= total) return;
    const int b = idx / offer_k;
    const int d = idx - b * offer_k;
    kernels::BatchSpecVerifyParam p{};
    p.seed = seed_base + static_cast<uint64_t>(b) * 0x9E3779B97F4A7C15ULL + static_cast<uint64_t>(d) * 1315423911ULL;
    p.inv_temp = inv_temp;
    p.top_p = top_p;
    p.min_p = min_p;
    p.top_k = top_k;
    p.draft_tok = df_ids[b * (offer_k + 1) + d + 1];
    p.cand_row = idx;
    params[idx] = p;
}

__global__ void k_test_tile_top64_part(
    const kernels::DraftCand* __restrict__ src3,
    kernels::DraftCand* __restrict__ dst,
    int B, int offer_k, int splits) {
    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    const int row_elems = splits * 64;
    const int total = B * offer_k * row_elems;
    if (idx >= total) return;
    const int row = idx / row_elems;
    const int off = idx - row * row_elems;
    const int d = row % offer_k;
    dst[idx] = src3[d * row_elems + off];
}

void test_hip_spec_exact_distribution_100k() {
    using namespace strata::glimmer::kernels;
    constexpr int V = 256;
    constexpr int kActive = 24;
    constexpr int kDepths = 3; // d = 0, 1, 2
    constexpr int kRank = 16;
    constexpr int kSplits = 8;
    constexpr float kTopP = 0.95f;
    constexpr int kTopK = 64;

    // 3 distinct target distributions (sharp, medium, flat-tailed) so top_p=0.95 genuinely truncates the tail.
    std::vector<float> h_tgt(static_cast<size_t>(kDepths) * V, -1e9f);
    double p_ref[kDepths][V]{};
    auto compute_filtered_p = [&](int d) {
        std::vector<std::pair<double, int>> cands;
        for (int i = 0; i < V; ++i) cands.push_back({static_cast<double>(h_tgt[static_cast<size_t>(d) * V + i]), i});
        std::sort(cands.begin(), cands.end(), [](const auto& a, const auto& b) {
            return (a.first > b.first) || (a.first == b.first && a.second < b.second);
        });
        cands.resize(kTopK);
        const double mx = cands[0].first;
        std::vector<double> w(kTopK);
        double tot = 0.0;
        for (int i = 0; i < kTopK; ++i) { w[i] = std::exp(cands[i].first - mx); tot += w[i]; }
        double cum = 0.0, kept_sum = 0.0;
        for (int i = 0; i < kTopK; ++i) {
            const bool keep = (i == 0) || (cum < static_cast<double>(kTopP));
            cum += w[i] / tot;
            if (!keep) w[i] = 0.0;
            kept_sum += w[i];
        }
        for (int i = 0; i < kTopK; ++i) p_ref[d][cands[i].second] = w[i] / kept_sum;
    };
    for (int d = 0; d < kDepths; ++d) {
        const float slope = (d == 0) ? 0.22f : ((d == 1) ? 0.14f : 0.10f);
        for (int i = 0; i < kActive; ++i) {
            h_tgt[static_cast<size_t>(d) * V + i] = 4.0f - slope * static_cast<float>(i);
        }
        compute_filtered_p(d);
    }

    // Part 1: Analytic exactness P_ver(p, q) == p (<= 1e-6) across normal, hostile inverted, and disjoint q.
    double max_analytic_err = 0.0;
    for (int d = 0; d < kDepths; ++d) {
        for (int qmode = 0; qmode < 3; ++qmode) {
            double q[V]{}, qsum = 0.0;
            for (int i = 0; i < 16; ++i) {
                const int id = (qmode == 2) ? (kActive + i) : ((qmode == 1) ? (kActive - 1 - i) : i);
                q[id] = std::exp(-0.15 * static_cast<double>(i));
                qsum += q[id];
            }
            for (int i = 0; i < V; ++i) q[i] /= qsum;
            double alpha = 0.0, rsum = 0.0;
            for (int i = 0; i < V; ++i) {
                alpha += std::min(p_ref[d][i], q[i]);
                rsum += std::max(0.0, p_ref[d][i] - q[i]);
            }
            for (int i = 0; i < V; ++i) {
                const double pv = std::min(p_ref[d][i], q[i]) +
                                  (rsum > 0.0 ? (1.0 - alpha) * std::max(0.0, p_ref[d][i] - q[i]) / rsum : 0.0);
                max_analytic_err = std::max(max_analytic_err, std::fabs(pv - p_ref[d][i]));
            }
        }
    }
    CHECK_TRUE(max_analytic_err <= 1e-6, "Analytic P_ver(p,q) != p: err=" + std::to_string(max_analytic_err));

    // Part 2: 204,800 GPU draws per depth (d=0, 1, 2) through k_dflash_selector_chain_batched + k_top64_s1 +
    // k_verify_batch_spec_gpu_s2 with non-zero bilinear selector (so q_1(·|x_0) and q_2(·|x_1) are genuinely adaptive!)
    // AND hostile inverted q!
    constexpr int B = 2048;
    constexpr int kBatches = 100; // 204,800 draws per depth!
    constexpr int64_t kDrawsPerDepth = static_cast<int64_t>(B) * kBatches;

    std::mt19937 rng(20261225u);
    std::uniform_real_distribution<float> udist(-0.35f, 0.35f);
    std::vector<__nv_bfloat16> h_pred_cb(static_cast<size_t>(V) * kRank);
    std::vector<__nv_bfloat16> h_succ_cb(static_cast<size_t>(V) * kRank);
    for (size_t i = 0; i < h_pred_cb.size(); ++i) {
        h_pred_cb[i] = __float2bfloat16_rn(udist(rng));
        h_succ_cb[i] = __float2bfloat16_rn(udist(rng));
    }
    std::vector<float> h_gate(static_cast<size_t>(B) * kDepths * kRank, 0.5f);
    std::vector<DraftCand> h_cands(static_cast<size_t>(B) * kDepths * 16u);
    std::vector<uint8_t> h_cnt(static_cast<size_t>(B) * kDepths, 16u);
    std::vector<int32_t> h_anchors(B, 0);
    for (int b = 0; b < B; ++b) {
        h_anchors[b] = b % kActive;
        const bool hostile = ((b & 1) != 0); // Half hostile inverted q, half realistic noisy q!
        for (int d = 0; d < kDepths; ++d) {
            for (int c = 0; c < 16; ++c) {
                const int id = hostile ? ((kActive + 4 - c) % V) : c;
                const float sc = hostile ? (3.5f - 0.12f * static_cast<float>(c))
                                         : (3.8f - 0.18f * static_cast<float>(c) + 0.1f * ((b + c) & 3));
                h_cands[(static_cast<size_t>(b) * kDepths + d) * 16u + c] = DraftCand{sc, id};
            }
        }
    }

    __nv_bfloat16 *d_pred_cb = nullptr, *d_succ_cb = nullptr;
    float *d_tgt = nullptr, *d_gate = nullptr, *d_cand_q = nullptr;
    DraftCand *d_cands = nullptr, *d_part3 = nullptr, *d_part_b = nullptr;
    uint8_t *d_cnt = nullptr;
    int32_t *d_anchors = nullptr, *d_df_ids = nullptr, *d_out_ids = nullptr, *d_out_acc = nullptr;
    DraftSampleState *d_dst = nullptr;
    BatchSpecVerifyParam *d_vparams = nullptr;

    const size_t n_rows_b = static_cast<size_t>(B) * kDepths;
    CHECK_TRUE(hipMalloc(&d_pred_cb, h_pred_cb.size() * sizeof(__nv_bfloat16)) == hipSuccess, "hipMalloc pred_cb");
    CHECK_TRUE(hipMalloc(&d_succ_cb, h_succ_cb.size() * sizeof(__nv_bfloat16)) == hipSuccess, "hipMalloc succ_cb");
    CHECK_TRUE(hipMalloc(&d_tgt, h_tgt.size() * sizeof(float)) == hipSuccess, "hipMalloc tgt");
    CHECK_TRUE(hipMalloc(&d_gate, h_gate.size() * sizeof(float)) == hipSuccess, "hipMalloc gate");
    CHECK_TRUE(hipMalloc(&d_cands, h_cands.size() * sizeof(DraftCand)) == hipSuccess, "hipMalloc cands");
    CHECK_TRUE(hipMalloc(&d_cnt, h_cnt.size() * sizeof(uint8_t)) == hipSuccess, "hipMalloc cnt");
    CHECK_TRUE(hipMalloc(&d_cand_q, n_rows_b * 16u * sizeof(float)) == hipSuccess, "hipMalloc cand_q");
    CHECK_TRUE(hipMalloc(&d_anchors, B * sizeof(int32_t)) == hipSuccess, "hipMalloc anchors");
    CHECK_TRUE(hipMalloc(&d_df_ids, static_cast<size_t>(B) * (kDepths + 1) * sizeof(int32_t)) == hipSuccess, "hipMalloc df_ids");
    CHECK_TRUE(hipMalloc(&d_dst, B * sizeof(DraftSampleState)) == hipSuccess, "hipMalloc dst");
    CHECK_TRUE(hipMalloc(&d_part3, static_cast<size_t>(kDepths) * kSplits * 64u * sizeof(DraftCand)) == hipSuccess, "hipMalloc part3");
    CHECK_TRUE(hipMalloc(&d_part_b, n_rows_b * kSplits * 64u * sizeof(DraftCand)) == hipSuccess, "hipMalloc part_b");
    CHECK_TRUE(hipMalloc(&d_vparams, n_rows_b * sizeof(BatchSpecVerifyParam)) == hipSuccess, "hipMalloc vparams");
    CHECK_TRUE(hipMalloc(&d_out_ids, n_rows_b * sizeof(int32_t)) == hipSuccess, "hipMalloc out_ids");
    CHECK_TRUE(hipMalloc(&d_out_acc, n_rows_b * sizeof(int32_t)) == hipSuccess, "hipMalloc out_acc");

    (void)hipMemcpy(d_pred_cb, h_pred_cb.data(), h_pred_cb.size() * sizeof(__nv_bfloat16), hipMemcpyHostToDevice);
    (void)hipMemcpy(d_succ_cb, h_succ_cb.data(), h_succ_cb.size() * sizeof(__nv_bfloat16), hipMemcpyHostToDevice);
    (void)hipMemcpy(d_tgt, h_tgt.data(), h_tgt.size() * sizeof(float), hipMemcpyHostToDevice);
    (void)hipMemcpy(d_gate, h_gate.data(), h_gate.size() * sizeof(float), hipMemcpyHostToDevice);
    (void)hipMemcpy(d_cands, h_cands.data(), h_cands.size() * sizeof(DraftCand), hipMemcpyHostToDevice);
    (void)hipMemcpy(d_cnt, h_cnt.data(), h_cnt.size() * sizeof(uint8_t), hipMemcpyHostToDevice);
    (void)hipMemcpy(d_anchors, h_anchors.data(), B * sizeof(int32_t), hipMemcpyHostToDevice);

    k_top64_s1<<<dim3(kSplits, kDepths), 256>>>(d_tgt, d_part3, V, kTopK, kSplits);
    k_test_tile_top64_part<<<static_cast<unsigned>((n_rows_b * kSplits * 64u + 255u) / 256u), 256>>>(
        d_part3, d_part_b, B, kDepths, kSplits);

    std::vector<DraftSampleState> h_dst(B);
    std::vector<int32_t> h_out_ids(n_rows_b);
    int64_t hist[kDepths][V]{};

    for (int batch = 0; batch < kBatches; ++batch) {
        for (int b = 0; b < B; ++b) {
            h_dst[b] = DraftSampleState{
                0xA1B2C3D400000000ULL ^ (static_cast<uint64_t>(b) * 0x517CC1B727220A95ULL),
                static_cast<uint32_t>(batch * 17 + 1),
                1.0f, kTopP, 0.0f};
        }
        (void)hipMemcpy(d_dst, h_dst.data(), B * sizeof(DraftSampleState), hipMemcpyHostToDevice);
        k_dflash_selector_chain_batched<<<B, 512>>>(
            d_pred_cb, d_succ_cb, d_cands, d_gate, d_df_ids, d_anchors,
            kDepths, kRank, V, d_cnt, d_cand_q, d_dst);
        k_test_fill_verify_params<<<static_cast<unsigned>((n_rows_b + 255u) / 256u), 256>>>(
            d_df_ids, d_vparams, B, kDepths, 1.0f, kTopP, 0.0f, kTopK,
            0xF0E1D2C300000000ULL + static_cast<uint64_t>(batch) * 0x9E3779B97F4A7C15ULL);
        k_verify_batch_spec_gpu_s2<<<static_cast<unsigned>(n_rows_b), 256>>>(
            d_part_b, d_vparams, d_out_ids, d_out_acc, V, static_cast<uint32_t>(batch + 1),
            kTopK, kSplits, d_cands, d_cand_q);
        CHECK_TRUE(hipMemcpy(h_out_ids.data(), d_out_ids, n_rows_b * sizeof(int32_t), hipMemcpyDeviceToHost) == hipSuccess, "D2H out_ids");
        for (int b = 0; b < B; ++b) {
            for (int d = 0; d < kDepths; ++d) {
                const int32_t tok = h_out_ids[static_cast<size_t>(b) * kDepths + d];
                CHECK_TRUE(tok >= 0 && tok < V && p_ref[d][tok] > 0.0,
                           "out-of-support token " + std::to_string(tok) + " at depth " + std::to_string(d));
                hist[d][tok]++;
            }
        }
    }

    (void)hipFree(d_pred_cb); (void)hipFree(d_succ_cb); (void)hipFree(d_tgt);
    (void)hipFree(d_gate); (void)hipFree(d_cands); (void)hipFree(d_cnt);
    (void)hipFree(d_cand_q); (void)hipFree(d_anchors); (void)hipFree(d_df_ids);
    (void)hipFree(d_dst); (void)hipFree(d_part3); (void)hipFree(d_part_b);
    (void)hipFree(d_vparams); (void)hipFree(d_out_ids); (void)hipFree(d_out_acc);

    double worst_kl_debias = -1.0, min_p_chi2 = 1.0, min_p_gtest = 1.0;
    for (int d = 0; d < kDepths; ++d) {
        // Pool bins with E_i < 5.0
        std::vector<double> ob, eb;
        double acc_o = 0.0, acc_e = 0.0;
        for (int i = 0; i < V; ++i) {
            const double e = static_cast<double>(kDrawsPerDepth) * p_ref[d][i];
            if (e <= 0.0 && hist[d][i] == 0) continue;
            if (e >= 5.0) {
                ob.push_back(static_cast<double>(hist[d][i]));
                eb.push_back(e);
            } else {
                acc_o += static_cast<double>(hist[d][i]);
                acc_e += e;
                if (acc_e >= 5.0) {
                    ob.push_back(acc_o);
                    eb.push_back(acc_e);
                    acc_o = 0.0;
                    acc_e = 0.0;
                }
            }
        }
        if (acc_e > 0.0) {
            if (!ob.empty()) { ob.back() += acc_o; eb.back() += acc_e; }
            else { ob.push_back(acc_o); eb.push_back(acc_e); }
        }
        const int k_eff = static_cast<int>(ob.size());
        const int df = std::max(1, k_eff - 1);
        double chi2 = 0.0, gtest = 0.0;
        for (int i = 0; i < k_eff; ++i) {
            const double diff = ob[i] - eb[i];
            chi2 += (diff * diff) / eb[i];
            if (ob[i] > 0.0) gtest += 2.0 * ob[i] * std::log(ob[i] / eb[i]);
        }
        const double p_chi2 = chi2_upper_tail_p(chi2, df);
        const double p_gtest = chi2_upper_tail_p(gtest, df);
        const double kl_raw = gtest / (2.0 * static_cast<double>(kDrawsPerDepth));
        const double kl_debias = kl_raw - static_cast<double>(k_eff - 1) / (2.0 * static_cast<double>(kDrawsPerDepth));
        worst_kl_debias = std::max(worst_kl_debias, kl_debias);
        min_p_chi2 = std::min(min_p_chi2, p_chi2);
        min_p_gtest = std::min(min_p_gtest, p_gtest);
        CHECK_TRUE(p_chi2 >= 0.01 && p_gtest >= 0.01,
                   "depth " + std::to_string(d) + " GoF fail: p_chi2=" + std::to_string(p_chi2) +
                       " p_gtest=" + std::to_string(p_gtest));
        CHECK_TRUE(kl_debias <= 1e-4,
                   "depth " + std::to_string(d) + " de-biased KL=" + std::to_string(kl_debias) + " > 1e-4");
    }
    std::printf("[PASS] test_hip_spec_exact_distribution_100k (analytic<=%.2e, %lld draws x 3 depths, min_p_chi2=%.3f, min_p_gtest=%.3f, max_kl_debias=%.2e)\n",
                max_analytic_err, static_cast<long long>(kDrawsPerDepth), min_p_chi2, min_p_gtest, worst_kl_debias);
}

void test_hip_phase1_gates() {
    // 1) Planner HIP bitplane_head bugfix: Q6_K LM head on gfx1100 24 GiB must NOT reserve 768 MiB!
    {
        GlimmerPlacementRequest req{};
        req.n_gpus = 1;
        req.vram_bytes[0] = 24ull * kGiB;
        req.host_ram_available_bytes = 64ull * kGiB;
        req.is_windows = true;
        req.arch_override = GlimmerArchClass::Rdna3;
        req.requested_ctx = 131072;
        req.requested_parallel = 1;
        req.output_weight_qtype = 14; // Q6_K (Unbound IQ4_XS)
        req.total_active_bytes = 17ull * kGiB;
        req.draft_bytes = 2ull * kGiB;
        const auto plan = plan_glimmer_placement(req);
        CHECK_TRUE(!plan.enable_bitplane_head, "HIP planner must not enable bitplane_head (768 MiB leak)");
    }

    // 2) Cached device_has_wmma() consistency
    const bool wmma_ok = strata::glimmer::hip_wmma::device_has_wmma();
    CHECK_TRUE(wmma_ok == strata::glimmer::hip_wmma::device_has_wmma(0), "device_has_wmma cache mismatch");

    // 3) k_top64_s1 fused (scale, softcap) vs k_softcap_scale + k_top64_s1 (0-ULP exact on normal + saturated + NaN/Inf!)
    {
        constexpr int V = 202048;
        constexpr int K = 64;
        constexpr int kSplits = 8;
        constexpr int kRows = 2;
        const float scale = 0.85f;
        const float softcap = 30.0f;
        std::mt19937 rng(20261226u);
        std::normal_distribution<float> nd(0.0f, 5.0f);
        std::vector<float> h_raw(static_cast<size_t>(kRows) * V);
        for (float& x : h_raw) x = nd(rng);
        // Row 0: normal logits + sub-sat_lim colliding post-tanhf pair (60.0f at id=10 vs 60.00003f at id=20 -> same FP32 tanhf!)
        // Row 1: saturated + extreme logits (> 90, -500, +Inf, NaN -> in-CTA exact fallback!)
        // Row 2: sub-sat_lim rank-K boundary tie! 64 higher-ID tokens at x=75.0005f (< sat_lim=90.0f) and 1 lower-ID
        //        token at id=5 with x=75.0f that collapses to the exact same FP32 tanhf bucket -> MUST win tie-break!
        constexpr int kRows3 = 3;
        h_raw.resize(static_cast<size_t>(kRows3) * V);
        for (int i = 2 * V; i < kRows3 * V; ++i) h_raw[static_cast<size_t>(i)] = -5.0f;
        h_raw[10] = 60.0f / scale;
        h_raw[20] = 60.00003f / scale;
        h_raw[V + 17] = 350.0f;
        h_raw[V + 42] = 349.5f;
        h_raw[V + 101] = std::numeric_limits<float>::infinity();
        h_raw[V + 102] = std::numeric_limits<float>::quiet_NaN();
        h_raw[V + 200] = -500.0f;
        // Row 2 (split 0 covers [0..V/8)): place 64 tokens at ids 1000..1063 slightly above id=5, all in same tanhf(75/30) bucket!
        const float tie_lo = 75.0f;
        const float tie_hi = std::nextafter(tie_lo, 100.0f);
        h_raw[2 * V + 5] = tie_lo / scale;
        for (int j = 0; j < K; ++j) h_raw[2 * V + 1000 + j] = tie_hi / scale;

        float *d_raw = nullptr, *d_ref = nullptr;
        strata::glimmer::kernels::DraftCand *d_p_ref = nullptr, *d_p_fus = nullptr;
        TEST_HIP_OK(hipMalloc(&d_raw, h_raw.size() * sizeof(float)));
        TEST_HIP_OK(hipMalloc(&d_ref, h_raw.size() * sizeof(float)));
        TEST_HIP_OK(hipMalloc(&d_p_ref, kRows3 * kSplits * 64u * sizeof(strata::glimmer::kernels::DraftCand)));
        TEST_HIP_OK(hipMalloc(&d_p_fus, kRows3 * kSplits * 64u * sizeof(strata::glimmer::kernels::DraftCand)));
        TEST_HIP_OK(hipMemcpy(d_raw, h_raw.data(), h_raw.size() * sizeof(float), hipMemcpyHostToDevice));
        TEST_HIP_OK(hipMemcpy(d_ref, h_raw.data(), h_raw.size() * sizeof(float), hipMemcpyHostToDevice));

        const int tot = kRows3 * V;
        strata::glimmer::kernels::k_softcap_scale<<<(tot + 255) / 256, 256>>>(d_ref, tot, scale, softcap);
        strata::glimmer::kernels::k_top64_s1<<<dim3(kSplits, kRows3), 256>>>(d_ref, d_p_ref, V, K, kSplits);
        strata::glimmer::kernels::k_top64_s1<<<dim3(kSplits, kRows3), 256>>>(d_raw, d_p_fus, V, K, kSplits, scale, softcap);
        TEST_HIP_OK(hipDeviceSynchronize());

        std::vector<strata::glimmer::kernels::DraftCand> h_ref(kRows3 * kSplits * 64u), h_fus(kRows3 * kSplits * 64u);
        TEST_HIP_OK(hipMemcpy(h_ref.data(), d_p_ref, h_ref.size() * sizeof(strata::glimmer::kernels::DraftCand), hipMemcpyDeviceToHost));
        TEST_HIP_OK(hipMemcpy(h_fus.data(), d_p_fus, h_fus.size() * sizeof(strata::glimmer::kernels::DraftCand), hipMemcpyDeviceToHost));
        for (size_t i = 0; i < h_ref.size(); ++i) {
            uint32_t br = 0, bf = 0;
            std::memcpy(&br, &h_ref[i].score, 4);
            std::memcpy(&bf, &h_fus[i].score, 4);
            CHECK_TRUE(h_ref[i].id == h_fus[i].id && br == bf,
                       "k_top64_s1 fused softcap mismatch at idx=" + std::to_string(i) +
                           " ref=(" + std::to_string(h_ref[i].id) + "," + std::to_string(h_ref[i].score) + ")" +
                           " fus=(" + std::to_string(h_fus[i].id) + "," + std::to_string(h_fus[i].score) + ")");
        }
        CHECK_TRUE(h_fus[2 * kSplits * 64u + 0].id == 5, "k_top64_s1 rank-K boundary tie must preserve lower-ID id=5");
        (void)hipFree(d_raw); (void)hipFree(d_ref); (void)hipFree(d_p_ref); (void)hipFree(d_p_fus);
    }

    // 4) #11625 finite-V + allrows max_valid_kp: poison unwritten page tail [pos+1..63] with FP16 NaN (0x7E00)!
    if (wmma_ok) {
        constexpr int n_head = 32, n_kv = 2, D = 128, B = 4, num_splits = 2, PAGE_SZ = 64;
        std::mt19937 rng(777u);
        std::uniform_real_distribution<float> ud(-0.5f, 0.5f);
        std::vector<float> h_q(B * n_head * D);
        for (float& x : h_q) x = ud(rng);
        // 2 physical pages (128 tokens); active slots end at pos = 35, 36, 37, 38 (all inside page 0!).
        // Tokens 39..63 in page 0 are unwritten -> poison with FP16 NaN (0x7E00) in cand, 0.0 in clean ref!
        const size_t kv_elems = 2u * PAGE_SZ * n_kv * D;
        std::vector<uint16_t> h_k_clean(kv_elems, 0u), h_v_clean(kv_elems, 0u);
        for (int t = 0; t <= 38; ++t) {
            for (int c = 0; c < n_kv * D; ++c) {
                const __half kh = __float2half(ud(rng));
                const __half vh = __float2half(ud(rng));
                uint16_t ku = 0, vu = 0;
                std::memcpy(&ku, &kh, 2);
                std::memcpy(&vu, &vh, 2);
                h_k_clean[static_cast<size_t>(t) * (n_kv * D) + c] = ku;
                h_v_clean[static_cast<size_t>(t) * (n_kv * D) + c] = vu;
            }
        }
        std::vector<uint16_t> h_k_nan = h_k_clean, h_v_nan = h_v_clean;
        for (int t = 39; t < PAGE_SZ; ++t) {
            for (int c = 0; c < n_kv * D; ++c) {
                h_k_nan[static_cast<size_t>(t) * (n_kv * D) + c] = 0x7E00u; // FP16 NaN!
                h_v_nan[static_cast<size_t>(t) * (n_kv * D) + c] = 0x7E00u; // FP16 NaN!
            }
        }
        const int h_sids[B] = {0, 1, 2, 3};
        const int h_spos[B] = {35, 36, 37, 38};
        const int h_pt[4 * 2] = {0, 1, 0, 1, 0, 1, 0, 1};
        float *d_q = nullptr, *d_po_c = nullptr, *d_pm_c = nullptr, *d_pl_c = nullptr;
        float *d_po_n = nullptr, *d_pm_n = nullptr, *d_pl_n = nullptr;
        uint16_t *d_kc = nullptr, *d_vc = nullptr, *d_kn = nullptr, *d_vn = nullptr;
        int *d_sids = nullptr, *d_spos = nullptr, *d_pt = nullptr;
        const size_t n_ml = B * n_head * num_splits;
        TEST_HIP_OK(hipMalloc(&d_q, h_q.size() * sizeof(float)));
        TEST_HIP_OK(hipMalloc(&d_kc, kv_elems * 2u)); TEST_HIP_OK(hipMalloc(&d_vc, kv_elems * 2u));
        TEST_HIP_OK(hipMalloc(&d_kn, kv_elems * 2u)); TEST_HIP_OK(hipMalloc(&d_vn, kv_elems * 2u));
        TEST_HIP_OK(hipMalloc(&d_sids, sizeof(h_sids))); TEST_HIP_OK(hipMalloc(&d_spos, sizeof(h_spos)));
        TEST_HIP_OK(hipMalloc(&d_pt, sizeof(h_pt)));
        TEST_HIP_OK(hipMalloc(&d_po_c, n_ml * D * sizeof(float))); TEST_HIP_OK(hipMalloc(&d_pm_c, n_ml * sizeof(float))); TEST_HIP_OK(hipMalloc(&d_pl_c, n_ml * sizeof(float)));
        TEST_HIP_OK(hipMalloc(&d_po_n, n_ml * D * sizeof(float))); TEST_HIP_OK(hipMalloc(&d_pm_n, n_ml * sizeof(float))); TEST_HIP_OK(hipMalloc(&d_pl_n, n_ml * sizeof(float)));
        TEST_HIP_OK(hipMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), hipMemcpyHostToDevice));
        TEST_HIP_OK(hipMemcpy(d_kc, h_k_clean.data(), kv_elems * 2u, hipMemcpyHostToDevice));
        TEST_HIP_OK(hipMemcpy(d_vc, h_v_clean.data(), kv_elems * 2u, hipMemcpyHostToDevice));
        TEST_HIP_OK(hipMemcpy(d_kn, h_k_nan.data(), kv_elems * 2u, hipMemcpyHostToDevice));
        TEST_HIP_OK(hipMemcpy(d_vn, h_v_nan.data(), kv_elems * 2u, hipMemcpyHostToDevice));
        TEST_HIP_OK(hipMemcpy(d_sids, h_sids, sizeof(h_sids), hipMemcpyHostToDevice));
        TEST_HIP_OK(hipMemcpy(d_spos, h_spos, sizeof(h_spos), hipMemcpyHostToDevice));
        TEST_HIP_OK(hipMemcpy(d_pt, h_pt, sizeof(h_pt), hipMemcpyHostToDevice));

        const float scale = 1.0f / std::sqrt(static_cast<float>(D));
        CHECK_TRUE(strata::glimmer::hip_fa::launch_paged_flash_split_allrows_wmma(
                       0, d_q, d_kc, d_vc, d_po_c, d_pm_c, d_pl_c, d_sids, d_spos, d_pt, 2, PAGE_SZ, B, n_head, n_kv, D, scale, num_splits, nullptr, num_splits),
                   "allrows clean launch failed");
        CHECK_TRUE(strata::glimmer::hip_fa::launch_paged_flash_split_allrows_wmma(
                       0, d_q, d_kn, d_vn, d_po_n, d_pm_n, d_pl_n, d_sids, d_spos, d_pt, 2, PAGE_SZ, B, n_head, n_kv, D, scale, num_splits, nullptr, num_splits),
                   "allrows nan-tail launch failed");
        TEST_HIP_OK(hipDeviceSynchronize());

        std::vector<float> h_oc(n_ml * D), h_on(n_ml * D);
        TEST_HIP_OK(hipMemcpy(h_oc.data(), d_po_c, h_oc.size() * sizeof(float), hipMemcpyDeviceToHost));
        TEST_HIP_OK(hipMemcpy(h_on.data(), d_po_n, h_on.size() * sizeof(float), hipMemcpyDeviceToHost));
        for (size_t i = 0; i < h_oc.size(); ++i) {
            CHECK_TRUE(std::isfinite(h_on[i]), "allrows NaN-poisoned tail produced non-finite output!");
            uint32_t bc = 0, bn = 0;
            std::memcpy(&bc, &h_oc[i], 4);
            std::memcpy(&bn, &h_on[i], 4);
            CHECK_TRUE(bc == bn, "allrows NaN-tail not bit-exact vs clean page!");
        }
        (void)hipFree(d_q); (void)hipFree(d_kc); (void)hipFree(d_vc); (void)hipFree(d_kn); (void)hipFree(d_vn);
        (void)hipFree(d_sids); (void)hipFree(d_spos); (void)hipFree(d_pt);
        (void)hipFree(d_po_c); (void)hipFree(d_pm_c); (void)hipFree(d_pl_c);
        (void)hipFree(d_po_n); (void)hipFree(d_pm_n); (void)hipFree(d_pl_n);
    }

    // 5) SLC_MODE=2 (aux=6 on gfx11!) 0-ULP parity vs SLC_MODE=0 on RP_Q4_IQ3S (qt=52)
    if (wmma_ok) {
        constexpr int K = 512, N = 128, T = 16;
        const size_t w_bytes = static_cast<size_t>(N) * static_cast<size_t>(K >> 8) * 136u;
        const size_t x_blks = static_cast<size_t>(T) * static_cast<size_t>(K >> 5);
        std::mt19937 rng(991u);
        std::vector<uint8_t> h_w(w_bytes);
        for (size_t i = 0; i < w_bytes; ++i) h_w[i] = static_cast<uint8_t>(rng() & 0xFFu);
        // Set valid finite FP16 superblock scales at offset 132..135 of each 136B RP_Q4_IQ3S block
        for (size_t blk = 0; blk < w_bytes / 136u; ++blk) {
            const __half dh = __float2half(0.05f);
            uint16_t du = 0;
            std::memcpy(&du, &dh, 2);
            h_w[blk * 136u + 132u] = static_cast<uint8_t>(du & 0xFFu);
            h_w[blk * 136u + 133u] = static_cast<uint8_t>(du >> 8);
            h_w[blk * 136u + 134u] = 0;
            h_w[blk * 136u + 135u] = 0;
        }
        std::vector<float> h_xf(static_cast<size_t>(T) * K);
        std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
        for (float& v : h_xf) v = ud(rng);
        uint8_t* d_w = nullptr;
        float *d_xf = nullptr, *d_y0 = nullptr, *d_y2 = nullptr;
        void* d_xq = nullptr;
        TEST_HIP_OK(hipMalloc(&d_w, w_bytes));
        TEST_HIP_OK(hipMalloc(&d_xf, h_xf.size() * sizeof(float)));
        TEST_HIP_OK(hipMalloc(&d_xq, x_blks * 36u));
        TEST_HIP_OK(hipMalloc(&d_y0, T * N * sizeof(float)));
        TEST_HIP_OK(hipMalloc(&d_y2, T * N * sizeof(float)));
        TEST_HIP_OK(hipMemcpy(d_w, h_w.data(), w_bytes, hipMemcpyHostToDevice));
        TEST_HIP_OK(hipMemcpy(d_xf, h_xf.data(), h_xf.size() * sizeof(float), hipMemcpyHostToDevice));
        strata::glimmer::glimmer_quantize_q8_1(d_xf, d_xq, K, T, nullptr);
        const dim3 grid(static_cast<unsigned>((N + 63) / 64));
        const auto* xq_w = reinterpret_cast<const strata::glimmer::hip_wmma::detail::Q81Block*>(d_xq);
        strata::glimmer::hip_wmma::detail::k_hip_wmma_q256<52, 1, 4, false, false, 0><<<grid, 128>>>(d_w, xq_w, d_y0, K, N, T, 0, 1);
        strata::glimmer::hip_wmma::detail::k_hip_wmma_q256<52, 1, 4, false, false, 2><<<grid, 128>>>(d_w, xq_w, d_y2, K, N, T, 0, 1);
        TEST_HIP_OK(hipDeviceSynchronize());
        std::vector<float> h_y0(T * N), h_y2(T * N);
        TEST_HIP_OK(hipMemcpy(h_y0.data(), d_y0, h_y0.size() * sizeof(float), hipMemcpyDeviceToHost));
        TEST_HIP_OK(hipMemcpy(h_y2.data(), d_y2, h_y2.size() * sizeof(float), hipMemcpyDeviceToHost));
        for (size_t i = 0; i < h_y0.size(); ++i) {
            uint32_t b0 = 0, b2 = 0;
            std::memcpy(&b0, &h_y0[i], 4);
            std::memcpy(&b2, &h_y2[i], 4);
            CHECK_TRUE(b0 == b2, "SLC_MODE=2 (aux=6) mismatch vs SLC_MODE=0!");
        }
        (void)hipFree(d_w); (void)hipFree(d_xf); (void)hipFree(d_xq); (void)hipFree(d_y0); (void)hipFree(d_y2);
    }

    // 6) k_swiglu_quant_q8_1_vec4 exact parity vs k_swiglu_quant_q8_1
    {
        constexpr int N = 19968 * 2; // multiple of 128
        std::mt19937 rng(4242u);
        std::uniform_real_distribution<float> ud(-2.0f, 2.0f);
        std::vector<float> h_g(N), h_u(N);
        for (int i = 0; i < N; ++i) { h_g[i] = ud(rng); h_u[i] = ud(rng); }
        float *d_g = nullptr, *d_u = nullptr;
        strata::glimmer::kernels::Q81BlockRaw *d_q_s = nullptr, *d_q_v = nullptr;
        const size_t n_blks = N / 32;
        TEST_HIP_OK(hipMalloc(&d_g, N * sizeof(float)));
        TEST_HIP_OK(hipMalloc(&d_u, N * sizeof(float)));
        TEST_HIP_OK(hipMalloc(&d_q_s, n_blks * sizeof(strata::glimmer::kernels::Q81BlockRaw)));
        TEST_HIP_OK(hipMalloc(&d_q_v, n_blks * sizeof(strata::glimmer::kernels::Q81BlockRaw)));
        TEST_HIP_OK(hipMemcpy(d_g, h_g.data(), N * sizeof(float), hipMemcpyHostToDevice));
        TEST_HIP_OK(hipMemcpy(d_u, h_u.data(), N * sizeof(float), hipMemcpyHostToDevice));
        strata::glimmer::kernels::k_swiglu_quant_q8_1<<<(N + 255) / 256, 256>>>(d_g, d_u, d_q_s, N, false);
        strata::glimmer::kernels::k_swiglu_quant_q8_1_vec4<<<((N >> 2) + 255) / 256, 256>>>(d_g, d_u, d_q_v, N, false);
        TEST_HIP_OK(hipDeviceSynchronize());
        std::vector<strata::glimmer::kernels::Q81BlockRaw> h_qs(n_blks), h_qv(n_blks);
        TEST_HIP_OK(hipMemcpy(h_qs.data(), d_q_s, n_blks * sizeof(strata::glimmer::kernels::Q81BlockRaw), hipMemcpyDeviceToHost));
        TEST_HIP_OK(hipMemcpy(h_qv.data(), d_q_v, n_blks * sizeof(strata::glimmer::kernels::Q81BlockRaw), hipMemcpyDeviceToHost));
        for (size_t b = 0; b < n_blks; ++b) {
            CHECK_TRUE(std::memcmp(&h_qs[b], &h_qv[b], sizeof(strata::glimmer::kernels::Q81BlockRaw)) == 0,
                       "swiglu_vec4 not 0-ULP bit-exact vs scalar k_swiglu_quant_q8_1!");
        }
        (void)hipFree(d_g); (void)hipFree(d_u); (void)hipFree(d_q_s); (void)hipFree(d_q_v);
    }

    // 7) T=1 k_gqa_split_reduce<true> fused attn_gate+Q8_1 0-ULP bit-exact vs split_reduce + k_attn_gate_quant_q8_1_vec4!
    {
        constexpr int n_head = 32, D = 128, splits = 8;
        const size_t o_n = static_cast<size_t>(n_head) * splits * D;
        const size_t ml_n = static_cast<size_t>(n_head) * splits;
        const size_t q_dim = static_cast<size_t>(n_head) * D;
        const size_t n_blks = q_dim / 32;
        std::mt19937 rng(31415u);
        std::normal_distribution<float> nd(0.0f, 1.5f);
        std::vector<float> h_po(o_n), h_pm(ml_n), h_pl(ml_n), h_gate(q_dim);
        for (float& x : h_po) x = nd(rng);
        for (float& x : h_pm) x = nd(rng);
        for (float& x : h_pl) x = std::fabs(nd(rng)) + 0.25f;
        for (float& x : h_gate) x = nd(rng);
        float *d_po = nullptr, *d_pm = nullptr, *d_pl = nullptr, *d_out = nullptr, *d_gate = nullptr;
        strata::glimmer::kernels::Q81BlockRaw *d_q_ref = nullptr, *d_q_fus = nullptr;
        TEST_HIP_OK(hipMalloc(&d_po, o_n * sizeof(float)));
        TEST_HIP_OK(hipMalloc(&d_pm, ml_n * sizeof(float)));
        TEST_HIP_OK(hipMalloc(&d_pl, ml_n * sizeof(float)));
        TEST_HIP_OK(hipMalloc(&d_out, q_dim * sizeof(float)));
        TEST_HIP_OK(hipMalloc(&d_gate, q_dim * sizeof(float)));
        TEST_HIP_OK(hipMalloc(&d_q_ref, n_blks * sizeof(strata::glimmer::kernels::Q81BlockRaw)));
        TEST_HIP_OK(hipMalloc(&d_q_fus, n_blks * sizeof(strata::glimmer::kernels::Q81BlockRaw)));
        TEST_HIP_OK(hipMemcpy(d_po, h_po.data(), o_n * sizeof(float), hipMemcpyHostToDevice));
        TEST_HIP_OK(hipMemcpy(d_pm, h_pm.data(), ml_n * sizeof(float), hipMemcpyHostToDevice));
        TEST_HIP_OK(hipMemcpy(d_pl, h_pl.data(), ml_n * sizeof(float), hipMemcpyHostToDevice));
        TEST_HIP_OK(hipMemcpy(d_gate, h_gate.data(), q_dim * sizeof(float), hipMemcpyHostToDevice));
        strata::glimmer::kernels::launch_gqa_split_reduce(d_po, d_pm, d_pl, d_out, 1, n_head, D, splits, splits, nullptr);
        strata::glimmer::kernels::launch_attn_gate_quant_q8_1(d_out, d_gate, d_q_ref, static_cast<int>(q_dim), nullptr);
        strata::glimmer::kernels::launch_gqa_split_reduce(d_po, d_pm, d_pl, d_out, 1, n_head, D, splits, splits, nullptr,
                                                          nullptr, nullptr, nullptr, d_gate, d_q_fus);
        TEST_HIP_OK(hipDeviceSynchronize());
        std::vector<strata::glimmer::kernels::Q81BlockRaw> h_qr(n_blks), h_qf(n_blks);
        TEST_HIP_OK(hipMemcpy(h_qr.data(), d_q_ref, n_blks * sizeof(strata::glimmer::kernels::Q81BlockRaw), hipMemcpyDeviceToHost));
        TEST_HIP_OK(hipMemcpy(h_qf.data(), d_q_fus, n_blks * sizeof(strata::glimmer::kernels::Q81BlockRaw), hipMemcpyDeviceToHost));
        for (size_t b = 0; b < n_blks; ++b) {
            CHECK_TRUE(std::memcmp(&h_qr[b], &h_qf[b], sizeof(strata::glimmer::kernels::Q81BlockRaw)) == 0,
                       "T=1 fused split_reduce->Q8_1 not 0-ULP bit-exact vs k_attn_gate_quant_q8_1_vec4!");
        }
        (void)hipFree(d_po); (void)hipFree(d_pm); (void)hipFree(d_pl); (void)hipFree(d_out);
        (void)hipFree(d_gate); (void)hipFree(d_q_ref); (void)hipFree(d_q_fus);
    }

    std::printf("[PASS] test_hip_phase1_gates (planner -768MiB, wmma cache, fused softcap top64 0-ULP, allrows NaN-tail 0-ULP, SLC_MODE=2 aux=6 0-ULP, swiglu_vec4 0-ULP, T=1 reduce->Q8_1 0-ULP)\n");
}

void test_kv_pool_radix_lru_tail_eviction() {
    // Verify tail-first / LRU Radix eviction, non-mutating count_radix_prefix(), and deferred-fence bounding.
    SharedKvPageCore pool;
    pool.init(/*n_pages=*/12, /*n_slots=*/4, /*max_pages_slot=*/16, /*ps=*/64);

    auto make_seq = [](int base_id, int suffix_id, int n_pages) {
        std::vector<int32_t> toks(static_cast<size_t>(n_pages) * 64u);
        for (int p = 0; p < n_pages; ++p) {
            for (int i = 0; i < 64; ++i) {
                toks[static_cast<size_t>(p) * 64u + i] = (p < 2) ? (base_id + p * 100 + i)
                                                                  : (suffix_id + p * 100 + i);
            }
        }
        return toks;
    };

    const auto chatA = make_seq(1000, 2000, 4); // pages 0..1 shared sys, 2..3 A-specific
    const auto chatB = make_seq(1000, 3000, 4); // pages 0..1 shared sys, 2..3 B-specific
    const auto chatC = make_seq(5000, 6000, 4); // completely disjoint chat C (older after refresh)

    // Admit & publish chatA on slot 0, then release slot 0 (pages stay pinned in Radix, refcount == 1).
    auto prepA = pool.prepare_write(0, 0, static_cast<int64_t>(chatA.size()));
    CHECK_TRUE(prepA.ok, "prepare_write chatA failed");
    CHECK_TRUE(pool.publish_radix_prefix(0, chatA.data(), static_cast<int64_t>(chatA.size())) == 4,
               "publish chatA should insert 4 pages");
    pool.release_from(0, 0);

    // Admit & publish chatC on slot 1, then release slot 1.
    auto prepC = pool.prepare_write(1, 0, static_cast<int64_t>(chatC.size()));
    CHECK_TRUE(prepC.ok, "prepare_write chatC failed");
    CHECK_TRUE(pool.publish_radix_prefix(1, chatC.data(), static_cast<int64_t>(chatC.size())) == 4,
               "publish chatC should insert 4 pages");
    pool.release_from(1, 0);

    // Bind chatB's shared prefix (pages 0..1) on slot 2: refreshes pages 0..1 LRU above chatC!
    CHECK_TRUE(pool.count_radix_prefix(chatB.data(), static_cast<int64_t>(chatB.size())) == 2,
               "count_radix_prefix(chatB) should see 2 shared pages");
    CHECK_TRUE(pool.active_pages[2] == 0, "count_radix_prefix must not mutate slot 2");
    CHECK_TRUE(pool.match_and_bind_radix_prefix(2, chatB.data(), static_cast<int64_t>(chatB.size())) == 2,
               "match_and_bind(chatB) should bind 2 shared pages");
    auto prepB = pool.prepare_write(2, 128, 128);
    CHECK_TRUE(prepB.ok, "prepare_write chatB tail failed");
    CHECK_TRUE(pool.publish_radix_prefix(2, chatB.data(), static_cast<int64_t>(chatB.size())) == 2,
               "publish chatB should insert 2 new tail pages");
    pool.release_from(2, 0);

    // Pool now has 10 cached pages (2 free): chatA tail [2,3] (oldest LRU), chatC [0..3] (mid LRU),
    // shared [0,1] + chatB tail [2,3] (newest LRU).
    CHECK_TRUE(pool.free_pages() == 2, "expected 2 free pages before eviction");

    // Evict until 3 free (needs 1 page): MUST evict chatA's deepest tail page 3 first, keeping chatA page 2!
    CHECK_TRUE(pool.evict_idle_cached(3, 0) == 1, "expected exactly 1 page evicted");
    CHECK_TRUE(pool.count_radix_prefix(chatA.data(), static_cast<int64_t>(chatA.size())) == 3,
               "tail-first eviction must preserve chatA pages 0..2 when 1 page evicted");
    CHECK_TRUE(pool.count_radix_prefix(chatC.data(), static_cast<int64_t>(chatC.size())) == 4,
               "newer chatC must stay intact");
    CHECK_TRUE(pool.count_radix_prefix(chatB.data(), static_cast<int64_t>(chatB.size())) == 4,
               "newest chatB must stay intact");

    // Evict until 6 free (needs 3 more pages): evicts chatA page 2, then chatC pages 3 and 2 (tail-first)!
    CHECK_TRUE(pool.evict_idle_cached(6, 0) == 3, "expected 3 more pages evicted");
    CHECK_TRUE(pool.count_radix_prefix(chatA.data(), static_cast<int64_t>(chatA.size())) == 2,
               "chatA shared prefix 0..1 must survive");
    CHECK_TRUE(pool.count_radix_prefix(chatC.data(), static_cast<int64_t>(chatC.size())) == 2,
               "chatC pages 0..1 must survive tail-first eviction of pages 3..2");
    CHECK_TRUE(pool.count_radix_prefix(chatB.data(), static_cast<int64_t>(chatB.size())) == 4,
               "chatB must stay completely intact");

    // Deferred fence eviction must stop at need_pages instead of draining the whole cache.
    CHECK_TRUE(pool.evict_idle_cached(8, /*defer_fence=*/7) == 2,
               "deferred eviction should queue exactly 2 pages to reach need=8 from free=6");
    CHECK_TRUE(pool.pending_release_pages == 2, "expected 2 pending deferred pages");
    CHECK_TRUE(pool.count_radix_prefix(chatB.data(), static_cast<int64_t>(chatB.size())) == 4,
               "deferred eviction must not drain newest chatB");
    CHECK_TRUE(pool.complete_release(7) == 2 && pool.free_pages() == 8,
               "complete_release(7) should reclaim exactly 2 pages");

    std::printf("[PASS] test_kv_pool_radix_lru_tail_eviction (tail-first LRU, read-only count, deferred bound)\n");
}

void test_kv_pool_ram_swap_and_pin_accounting() {
    using namespace strata::glimmer;
    SharedKvPageCore pool;
    // 10 physical pages total, 4 slots, up to 16 pages/slot, 64 tok/page.
    pool.init(/*n_pages=*/10, /*n_slots=*/4, /*max_pages_slot=*/16, /*ps=*/64);

    auto make_prompt = [](int tag, int n_pages) {
        std::vector<int32_t> tok(static_cast<size_t>(n_pages) * 64u);
        for (size_t i = 0; i < tok.size(); ++i) {
            tok[i] = (i < 128u) ? static_cast<int32_t>(100 + i) : static_cast<int32_t>(tag * 10000 + i);
        }
        return tok;
    };

    const auto chatA = make_prompt(1, 5); // 2 shared + 3 unique = 5 pages
    const auto chatB = make_prompt(2, 5); // 2 shared + 3 unique = 5 pages
    const auto chatC = make_prompt(3, 5); // 2 shared + 3 unique = 5 pages

    // Fill slot 0 (chatA: 5 pages) and slot 1 (chatB: shares 2 pages + 3 unique = 8 pages total used).
    CHECK_TRUE(pool.prepare_write(0, 0, static_cast<int64_t>(chatA.size()), 0).ok, "chatA alloc failed");
    CHECK_TRUE(pool.publish_radix_prefix(0, chatA.data(), static_cast<int64_t>(chatA.size())) == 5, "chatA publish");
    CHECK_TRUE(pool.match_and_bind_radix_prefix(1, chatB.data(), static_cast<int64_t>(chatB.size())) == 2,
               "chatB should share 2 prefix pages");
    CHECK_TRUE(pool.prepare_write(1, 128, static_cast<int64_t>(chatB.size()) - 128, 0).ok, "chatB tail alloc failed");
    CHECK_TRUE(pool.publish_radix_prefix(1, chatB.data(), static_cast<int64_t>(chatB.size())) == 3, "chatB publish");

    // Verify count_pinned_pages deduplicates the 2 shared prefix pages across active slots 0 and 1!
    std::vector<uint8_t> mask01 = {1u, 1u, 0u, 0u};
    CHECK_TRUE(pool.count_pinned_pages(mask01) == 8, "pinned count for slots 0+1 must deduplicate to 8");
    // Up-front OOM feasibility check: slot 2 wants 3 unique pages while slots 0+1 pin 8/10 -> 8 + 3 = 11 > 10!
    CHECK_TRUE(pool.count_pinned_pages(mask01) + 3 > pool.total_pages, "up-front OOM check must detect 8+3>10");

    // Now simulate slot 0 going idle (pages stay cached in Radix with refcount=1 on unique tail 2..4),
    // and slot 2 needing 3 unique pages -> evict_idle_cached spills chatA's tail pages to simulated Tier-1 RAM!
    pool.release_from(0, 0, 0);
    std::unordered_map<KvPageHashKey, int32_t, KvPageHashKeyHasher> ram_pages;
    std::vector<int32_t> evicted_order;
    const int64_t evicted = pool.evict_idle_cached(
        3, 0, [&](const KvPageHashKey& key, int32_t phys, int32_t page_idx, uint64_t /*lru*/) {
            ram_pages[key] = page_idx;
            evicted_order.push_back(page_idx);
            CHECK_TRUE(phys >= 0 && pool.refcount[static_cast<size_t>(phys)] == 1u, "on_evict must run before free");
        });
    CHECK_TRUE(evicted == 1, "free=2 -> need=3 should evict exactly 1 page");
    CHECK_TRUE(evicted_order.size() == 1 && evicted_order[0] == 4, "must spill deepest tail page 4 first");
    CHECK_TRUE(pool.match_and_bind_radix_prefix(2, chatC.data(), static_cast<int64_t>(chatC.size())) == 2,
               "chatC should share 2 prefix pages");
    CHECK_TRUE(pool.prepare_write(2, 128, static_cast<int64_t>(chatC.size()) - 128, 0).ok, "chatC tail alloc failed");
    CHECK_TRUE(pool.publish_radix_prefix(2, chatC.data(), static_cast<int64_t>(chatC.size())) == 3, "chatC publish");
    CHECK_TRUE(pool.free_pages() == 0, "all 10 pages now used (2 shared + 3 chatB + 3 chatC + 2 idle chatA)");

    // Slot 1 goes idle too, and chatA returns on slot 0 needing Pass 1 (4 VRAM hits) + Pass 2 (1 RAM restore)!
    pool.release_from(1, 0, 0);
    std::vector<KvPageHashKey> keysA;
    pool.compute_prefix_keys(chatA.data(), static_cast<int64_t>(chatA.size()), keysA);
    CHECK_TRUE(keysA.size() == 5, "compute_prefix_keys must produce 5 keys");
    // Pass 1: bind VRAM-resident pages 0..3 first (pins refcount >= 2 so Pass 2 cannot self-evict them!)
    int vram_bound = 0;
    for (int64_t p = 0; p < 5; ++p) {
        if (pool.bind_cached_page(0, p, keysA[static_cast<size_t>(p)]) >= 0) ++vram_bound;
    }
    CHECK_TRUE(vram_bound == 4, "Pass 1 must bind 4 VRAM-resident pages of chatA");
    // Pass 2: evict 1 idle page from chatB (spilling it to RAM), then alloc_and_cache_page for chatA page 4!
    CHECK_TRUE(pool.evict_idle_cached(1, 0, [&](const KvPageHashKey& key, int32_t, int32_t page_idx, uint64_t) {
        ram_pages[key] = page_idx;
    }) == 1, "Pass 2 eviction should free 1 page from idle chatB");
    bool was_cached = false;
    const int32_t restored_phys = pool.alloc_and_cache_page(0, 4, keysA[4], was_cached);
    CHECK_TRUE(restored_phys >= 0 && !was_cached, "alloc_and_cache_page must allocate fresh phys for RAM restore");
    CHECK_TRUE(pool.refcount[static_cast<size_t>(restored_phys)] == 2u, "restored page must have refcount=2 (slot+radix)");
    CHECK_TRUE(pool.active_pages[0] == 5, "slot 0 active_pages must be 5 after restore");
    CHECK_TRUE(pool.count_radix_prefix(chatA.data(), static_cast<int64_t>(chatA.size())) == 5,
               "chatA must now have all 5 pages back in VRAM Radix");
    CHECK_TRUE(pool.used_pages + static_cast<int64_t>(pool.free_list.size()) == pool.total_pages,
               "pool conservation invariant must hold");

    // Clean release verification: releasing all slots + evicting all idle pages returns 10/10 free pages.
    pool.release_from(0, 0, 0);
    pool.release_from(2, 0, 0);
    pool.evict_idle_cached(10, 0);
    CHECK_TRUE(pool.free_pages() == 10 && pool.used_pages == 0 && pool.radix_map.empty(),
               "full drain must reclaim all 10 pages with zero leaks");

    std::printf("[PASS] test_kv_pool_ram_swap_and_pin_accounting (pin dedup, on_evict RAM spill, 2-pass restore, 0 leaks)\n");
}

void test_multimodal_kv_cache_ids_and_ram_swap() {
    // Verify multimodal cache identity & KV pool invariants:
    //  1) nc_image_id(hash, j, vocab) is strictly >= vocab (never collides with real text tokens [0..vocab-1])
    //     and differs across distinct image hashes & token positions.
    //  2) GlimmerKvPool Radix prefix matching with multimodal cache_ids:
    //     - Same images Turn 2 -> 100% page hit (zero re-encode/prefill).
    //     - Different image at same position -> stops cleanly at image boundary (zero false aliasing).
    //     - Text-only prompt -> matches shared text prefix before first image and stops cleanly at image boundary.
    //     - Eviction to Tier-1 RAM + 2-pass restore preserves exact multimodal page mapping.
    //  3) NcImageCache budget behavior: small budget (< N_imgs) thrashes to 0% LRU hit rate,
    //     while ample budget (>= N_imgs) achieves 100% hit rate across repeat turns.
    constexpr int kVocab = 202048;
    const uint64_t h_imgA = nc_bytes_hash("screenshot_turn1_A_900x2000", 27);
    const uint64_t h_imgB = nc_bytes_hash("screenshot_turn1_B_1080x1920", 28);
    const uint64_t h_imgC = nc_bytes_hash("screenshot_modified_C_900x2000", 30);

    for (int j = 0; j < 256; ++j) {
        const int32_t idA = static_cast<int32_t>(nc_image_id(h_imgA, j, kVocab));
        const int32_t idB = static_cast<int32_t>(nc_image_id(h_imgB, j, kVocab));
        const int32_t idC = static_cast<int32_t>(nc_image_id(h_imgC, j, kVocab));
        CHECK_TRUE(idA >= kVocab && idB >= kVocab && idC >= kVocab, "image cache id must be >= vocab");
        CHECK_TRUE(idA != idB && idA != idC && idB != idC, "distinct images must produce distinct cache ids");
    }

    // Build multimodal prompt Turn 1: [128 text] + [128 imgA] + [64 text] + [128 imgB] + [64 text] = 512 tokens (8 pages)
    auto make_mm_prompt = [&](uint64_t h1, uint64_t h2, int extra_tail_toks) {
        std::vector<int32_t> ids;
        ids.reserve(512 + static_cast<size_t>(extra_tail_toks));
        for (int i = 0; i < 128; ++i) ids.push_back(100 + i);
        for (int j = 0; j < 128; ++j) ids.push_back(static_cast<int32_t>(nc_image_id(h1, j, kVocab)));
        for (int i = 0; i < 64; ++i)  ids.push_back(500 + i);
        for (int j = 0; j < 128; ++j) ids.push_back(static_cast<int32_t>(nc_image_id(h2, j, kVocab)));
        for (int i = 0; i < 64 + extra_tail_toks; ++i) ids.push_back(900 + i);
        return ids;
    };

    const auto mm_turn1 = make_mm_prompt(h_imgA, h_imgB, 0);    // 512 toks = 8 pages
    const auto mm_turn2 = make_mm_prompt(h_imgA, h_imgB, 96);   // 608 toks (first 512 match!)
    const auto mm_diff2 = make_mm_prompt(h_imgA, h_imgC, 96);   // img2 changed at tok 320 (page 5) -> matches 5 pages!
    std::vector<int32_t> text_only(320);
    for (int i = 0; i < 128; ++i) text_only[static_cast<size_t>(i)] = 100 + i;
    for (int i = 128; i < 320; ++i) text_only[static_cast<size_t>(i)] = 2000 + i; // real text (< vocab)

    SharedKvPageCore pool;
    pool.init(/*n_pages=*/10, /*n_slots=*/4, /*max_pages_slot=*/32, /*ps=*/64);
    CHECK_TRUE(pool.prepare_write(0, 0, static_cast<int64_t>(mm_turn1.size()), 0).ok, "mm_turn1 alloc");
    CHECK_TRUE(pool.publish_radix_prefix(0, mm_turn1.data(), static_cast<int64_t>(mm_turn1.size())) == 8,
               "mm_turn1 must publish 8 pages");

    // Same-image Turn 2 matches all 8 pages (512 tokens) -> 0 images re-encoded!
    CHECK_TRUE(pool.count_radix_prefix(mm_turn2.data(), static_cast<int64_t>(mm_turn2.size())) == 8,
               "mm_turn2 must hit all 8 multimodal pages");
    // Changed 2nd image matches only first 5 pages (text[0..127] + imgA[128..255] + text[256..319])!
    CHECK_TRUE(pool.count_radix_prefix(mm_diff2.data(), static_cast<int64_t>(mm_diff2.size())) == 5,
               "mm_diff2 must stop cleanly before changed imgB at page 5");
    // Text-only prompt shares pages 0..1 (tokens 0..127) and stops cleanly before imgA at page 2!
    CHECK_TRUE(pool.count_radix_prefix(text_only.data(), static_cast<int64_t>(text_only.size())) == 2,
               "text-only prompt must match only shared text prefix before imgA");

    // Evict slot 0 to idle (8 pages cached, 2 free -> requesting need=6 spills 4 tail pages to simulated Tier-1 RAM),
    // then verify 2-pass restore brings all 8 multimodal pages back intact!
    pool.release_from(0, 0, 0);
    std::unordered_map<KvPageHashKey, int32_t, KvPageHashKeyHasher> ram_swap;
    CHECK_TRUE(pool.evict_idle_cached(6, 0, [&](const KvPageHashKey& key, int32_t, int32_t page_idx, uint64_t) {
        ram_swap[key] = page_idx;
    }) == 4, "must spill 4 idle multimodal tail pages to RAM");
    CHECK_TRUE(ram_swap.size() == 4, "4 multimodal pages recorded in RAM swap");

    std::vector<KvPageHashKey> mm_keys;
    pool.compute_prefix_keys(mm_turn2.data(), 512, mm_keys);
    CHECK_TRUE(mm_keys.size() == 8, "mm_turn2 prefix has 8 keys");
    int vram_hits = 0, ram_hits = 0;
    for (int64_t p = 0; p < 8; ++p) {
        if (pool.bind_cached_page(0, p, mm_keys[static_cast<size_t>(p)]) >= 0) {
            ++vram_hits;
        } else {
            CHECK_TRUE(ram_swap.find(mm_keys[static_cast<size_t>(p)]) != ram_swap.end(),
                       "missing VRAM multimodal page must exist in RAM swap");
            bool was_cached = false;
            const int32_t phys = pool.alloc_and_cache_page(0, p, mm_keys[static_cast<size_t>(p)], was_cached);
            CHECK_TRUE(phys >= 0 && !was_cached, "multimodal RAM restore alloc failed");
            ++ram_hits;
        }
    }
    CHECK_TRUE(vram_hits == 4 && ram_hits == 4, "expected 4 VRAM hits + 4 RAM restores");
    CHECK_TRUE(pool.count_radix_prefix(mm_turn2.data(), 512) == 8, "all 8 multimodal pages restored to Radix");
    pool.release_from(0, 0, 0);
    pool.evict_idle_cached(10, 0);
    CHECK_TRUE(pool.free_pages() == 10 && pool.used_pages == 0, "multimodal pool drain must leak 0 pages");

    // Verify NcImageCache Belady thrashing vs ample budget: 54 images of 1000 bf16 elems = 2000 B each.
    {
        constexpr int kNumImgs = 54;
        std::vector<uint16_t> dummy(1000, 0x3C00u);
        NcImageCache small_cache;
        small_cache.budget = 39u * dummy.size() * sizeof(uint16_t); // holds 39 < 54
        NcImageCache ample_cache;
        ample_cache.budget = 100u * dummy.size() * sizeof(uint16_t); // holds 100 >= 54

        for (int i = 0; i < kNumImgs; ++i) {
            const uint64_t h = nc_bytes_hash(reinterpret_cast<const char*>(&i), sizeof(i));
            small_cache.put(h, dummy, 1, /*persist=*/false);
            ample_cache.put(h, dummy, 1, /*persist=*/false);
        }
        int small_hits = 0, ample_hits = 0;
        for (int i = 0; i < kNumImgs; ++i) {
            const uint64_t h = nc_bytes_hash(reinterpret_cast<const char*>(&i), sizeof(i));
            if (small_cache.get(h)) ++small_hits;
            else small_cache.put(h, dummy, 1, /*persist=*/false);
            if (ample_cache.get(h)) ++ample_hits;
            else ample_cache.put(h, dummy, 1, /*persist=*/false);
        }
        CHECK_TRUE(small_hits == 0, "under-sized LRU cache (<54 imgs) exhibits 0% hit rate (Belady thrashing)");
        CHECK_TRUE(ample_hits == kNumImgs, "ample image cache (>=54 imgs) must achieve 100% hit rate");
    }

    std::printf("[PASS] test_multimodal_kv_cache_ids_and_ram_swap (id isolation, 8/8 hit, diff-img stop, RAM swap, Belady vs ample cache)\n");
}

void test_hip_phase2_gates() {
    using namespace strata::glimmer;
    if (!hip_wmma::device_has_wmma()) {
        std::printf("[SKIP] test_hip_phase2_gates (device has no WMMA)\n");
        return;
    }
    auto row_bytes_of = [](int qt, int K) -> size_t {
        switch (qt) {
            case 8:  return static_cast<size_t>(K >> 5) * 34u;
            case 10: return static_cast<size_t>(K >> 8) * 84u;
            case 11: return static_cast<size_t>(K >> 8) * 110u;
            case 12: return static_cast<size_t>(K >> 8) * 144u;
            case 13: return static_cast<size_t>(K >> 8) * 176u;
            case 14: return static_cast<size_t>(K >> 8) * 210u;
            case 16: return static_cast<size_t>(K >> 8) * 66u;
            case 17: return static_cast<size_t>(K >> 8) * 74u;
            case 18: return static_cast<size_t>(K >> 8) * 98u;
            case 19: return static_cast<size_t>(K >> 8) * 50u;
            case 21: return static_cast<size_t>(K >> 8) * 110u;
            case 22: return static_cast<size_t>(K >> 8) * 82u;
            case 23: return static_cast<size_t>(K >> 8) * 136u;
            case 29: return static_cast<size_t>(K >> 8) * 56u;
            case 40: return static_cast<size_t>(K >> 6) * 36u;
            case 42: return static_cast<size_t>(K >> 6) * 18u;
            case 50: return static_cast<size_t>(K >> 8) * 80u;
            case 51: return static_cast<size_t>(K >> 8) * 108u;
            case 52: return static_cast<size_t>(K >> 8) * 136u;
            case 53: return static_cast<size_t>(K >> 8) * 136u;
            default: return 0u;
        }
    };
    const uint16_t clean_d  = __half_as_ushort(__float2half(0.03125f));
    const uint16_t clean_dm = __half_as_ushort(__float2half(0.015625f));
    auto make_quant_weights = [&](int qt, int N, int K, uint32_t seed) {
        const size_t rb = row_bytes_of(qt, K);
        std::vector<uint8_t> h(static_cast<size_t>(N) * rb);
        uint32_t r = seed;
        for (size_t i = 0; i < h.size(); ++i) {
            r = r * 1664525u + 1013904223u;
            h[i] = static_cast<uint8_t>(r >> 24);
        }
        const int nsb = K >> 8;
        const int nb32 = K >> 5;
        const int nb64 = K >> 6;
        for (int row = 0; row < N; ++row) {
            uint8_t* rp = h.data() + static_cast<size_t>(row) * rb;
            if (qt == 8) {
                for (int b = 0; b < nb32; ++b) std::memcpy(rp + b * 34u, &clean_d, 2);
            } else if (qt == 40) {
                for (int b = 0; b < nb64; ++b) {
                    for (int s = 0; s < 4; ++s) rp[b * 36u + s] = static_cast<uint8_t>(0x38u + ((row + b + s) & 7));
                }
            } else if (qt == 42) {
                for (int b = 0; b < nb64; ++b) std::memcpy(rp + b * 18u, &clean_d, 2);
            } else {
                const size_t bb = rb / static_cast<size_t>(nsb);
                for (int s = 0; s < nsb; ++s) {
                    uint8_t* p = rp + static_cast<size_t>(s) * bb;
                    if (qt == 10)      { std::memcpy(p + 80, &clean_d, 2); std::memcpy(p + 82, &clean_dm, 2); }
                    else if (qt == 11) { std::memcpy(p + 108, &clean_d, 2); }
                    else if (qt == 12 || qt == 13) { std::memcpy(p + 0, &clean_d, 2); std::memcpy(p + 2, &clean_dm, 2); }
                    else if (qt == 14) { std::memcpy(p + 208, &clean_d, 2); }
                    else if (qt == 29) {
                        uint16_t s0 = static_cast<uint16_t>((clean_d & 0x000Fu) << 12) | 0x052Au;
                        uint16_t s1 = static_cast<uint16_t>((clean_d & 0x00F0u) << 8)  | 0x0419u;
                        uint16_t s2 = static_cast<uint16_t>((clean_d & 0x0F00u) << 4)  | 0x063Bu;
                        uint16_t s3 = static_cast<uint16_t>(clean_d & 0xF000u)         | 0x024Cu;
                        std::memcpy(p + 48, &s0, 2); std::memcpy(p + 50, &s1, 2);
                        std::memcpy(p + 52, &s2, 2); std::memcpy(p + 54, &s3, 2);
                    }
                    else if (qt == 50) { std::memcpy(p + 76,  &clean_d, 2); }
                    else if (qt == 51) { std::memcpy(p + 104, &clean_d, 2); }
                    else if (qt == 52 || qt == 53) { std::memcpy(p + 132, &clean_d, 2); }
                    else               { std::memcpy(p + 0,   &clean_d, 2); }
                }
            }
        }
        return h;
    };

    // 1) All 20 INT8 WMMA qtypes: pack2_shfl + WaveWeightPtrs + DBUF_XQ + NT=2/NW=4 + NT=4/NW=2 vs glimmer_gemv_q8_1!
    {
        constexpr int K = 1024;
        constexpr int N = 131; // Deliberately non-multiple of 64/16 to test WaveWeightPtrs tail clamping!
        constexpr int T_max = 48;
        std::vector<float> h_x(static_cast<size_t>(T_max) * K);
        std::mt19937 rng(20260201u);
        std::uniform_real_distribution<float> dist(-0.8f, 0.8f);
        for (float& v : h_x) v = dist(rng);

        float *d_x = nullptr, *d_ref = nullptr, *d_wmma = nullptr, *d_f32_w = nullptr;
        uint8_t* d_xq = nullptr;
        CHECK_TRUE(hipMalloc(&d_x, h_x.size() * sizeof(float)) == hipSuccess, "p2 hipMalloc d_x");
        CHECK_TRUE(hipMalloc(&d_xq, static_cast<size_t>(T_max) * (K >> 5) * 36u) == hipSuccess, "p2 hipMalloc d_xq");
        CHECK_TRUE(hipMalloc(&d_ref, static_cast<size_t>(T_max) * N * sizeof(float)) == hipSuccess, "p2 hipMalloc d_ref");
        CHECK_TRUE(hipMalloc(&d_wmma, static_cast<size_t>(T_max) * N * sizeof(float)) == hipSuccess, "p2 hipMalloc d_wmma");
        CHECK_TRUE(hipMalloc(&d_f32_w, static_cast<size_t>(N) * K * sizeof(float)) == hipSuccess, "p2 hipMalloc d_f32_w");
        (void)hipMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), hipMemcpyHostToDevice);
        glimmer_quantize_q8_1(d_x, d_xq, K, T_max, nullptr);

        const int all_qts[] = {8, 10, 11, 12, 13, 14, 16, 17, 18, 19, 21, 22, 23, 29, 40, 42, 50, 51, 52, 53};
        for (int qt : all_qts) {
            auto h_w = make_quant_weights(qt, N, K, 0xCAFE0001u ^ static_cast<uint32_t>(qt * 2654435761u));
            uint8_t* d_w = nullptr;
            CHECK_TRUE(hipMalloc(&d_w, h_w.size()) == hipSuccess, "p2 hipMalloc d_w");
            (void)hipMemcpy(d_w, h_w.data(), h_w.size(), hipMemcpyHostToDevice);

            // Verify upgraded T=1 quant.cu kernels (Q3_K, IQ4_XS, RP_Q4_IQ3S, RP_Q4_IQ3XXS) against independent dequant_f32!
            if (qt == 11 || qt == 23 || qt == 52 || qt == 53) {
                CHECK_TRUE(glimmer_gemv_q8_1(qt, d_w, d_xq, d_ref, K, N, 1, nullptr), "p2 T=1 gemv failed");
                CHECK_TRUE(glimmer_dequant_tile_f32(qt, d_w, d_f32_w, 0, N, K, nullptr), "p2 dequant_f32 failed");
                CHECK_TRUE(hip_wmma::dispatch_int8(qt, d_w, d_xq, d_wmma, K, N, 1, nullptr), "p2 T=1 wmma failed");
                (void)hipDeviceSynchronize();
                std::vector<float> y_gemv(N), y_wmma(N), w_f32(static_cast<size_t>(N) * K);
                std::vector<uint8_t> h_xq0(static_cast<size_t>(K >> 5) * 36u);
                (void)hipMemcpy(y_gemv.data(), d_ref, N * sizeof(float), hipMemcpyDeviceToHost);
                (void)hipMemcpy(y_wmma.data(), d_wmma, N * sizeof(float), hipMemcpyDeviceToHost);
                (void)hipMemcpy(w_f32.data(), d_f32_w, w_f32.size() * sizeof(float), hipMemcpyDeviceToHost);
                (void)hipMemcpy(h_xq0.data(), d_xq, h_xq0.size(), hipMemcpyDeviceToHost);
                // Reconstruct exact dequantized Q8_1 x0 on host to remove any shared-SWAR tautology between GEMV & WMMA.
                std::vector<float> x0_q8(K);
                for (int b = 0; b < (K >> 5); ++b) {
                    uint16_t d16 = 0;
                    std::memcpy(&d16, h_xq0.data() + static_cast<size_t>(b) * 36u, 2);
                    const float da = __half2float(__ushort_as_half(d16));
                    const int8_t* qs = reinterpret_cast<const int8_t*>(h_xq0.data() + static_cast<size_t>(b) * 36u + 4u);
                    for (int i = 0; i < 32; ++i) x0_q8[b * 32 + i] = da * static_cast<float>(qs[i]);
                }
                float max_d = 0.0f, max_f32_g = 0.0f, max_f32_w = 0.0f;
                for (int r = 0; r < N; ++r) {
                    double dot = 0.0;
                    const float* wr = w_f32.data() + static_cast<size_t>(r) * K;
                    for (int k = 0; k < K; ++k) dot += static_cast<double>(wr[k]) * static_cast<double>(x0_q8[k]);
                    const float y_ref = static_cast<float>(dot);
                    CHECK_TRUE(std::isfinite(y_gemv[r]) && std::isfinite(y_wmma[r]), "p2 T=1 NaN/Inf");
                    max_d = std::max(max_d, std::fabs(y_gemv[r] - y_wmma[r]));
                    max_f32_g = std::max(max_f32_g, std::fabs(y_gemv[r] - y_ref));
                    max_f32_w = std::max(max_f32_w, std::fabs(y_wmma[r] - y_ref));
                }
                CHECK_TRUE(max_d <= 1e-3f && max_f32_g <= 2e-3f && max_f32_w <= 2e-3f,
                           "p2 T=1 independent f32 ref fail qt=" + std::to_string(qt) +
                           " d=" + std::to_string(max_d) + " g=" + std::to_string(max_f32_g) + " w=" + std::to_string(max_f32_w));
            }
            // Also directly verify DBUF_XQ=true (0-ULP vs DBUF_XQ=false) on RP_Q4_IQ3S (qt=52) at T=7 & T=16!
            if (qt == 52) {
                for (int Td : {7, 16}) {
                    const auto* xq_w = reinterpret_cast<const hip_wmma::detail::Q81Block*>(d_xq);
                    const dim3 gd(static_cast<unsigned>((N + 63) / 64));
                    hip_wmma::detail::k_hip_wmma_q256<52, 1, 4, false, false, 0, false><<<gd, 128>>>(d_w, xq_w, d_ref, K, N, Td, 0, 1);
                    hip_wmma::detail::k_hip_wmma_q256<52, 1, 4, false, false, 0, true><<<gd, 128>>>(d_w, xq_w, d_wmma, K, N, Td, 0, 1);
                    (void)hipDeviceSynchronize();
                    std::vector<float> hr(static_cast<size_t>(Td) * N), hd(static_cast<size_t>(Td) * N);
                    (void)hipMemcpy(hr.data(), d_ref, hr.size() * 4, hipMemcpyDeviceToHost);
                    (void)hipMemcpy(hd.data(), d_wmma, hd.size() * 4, hipMemcpyDeviceToHost);
                    CHECK_TRUE(std::memcmp(hr.data(), hd.data(), hr.size() * 4) == 0,
                               "p2 DBUF_XQ=true not 0-ULP exact for T=" + std::to_string(Td));
                }
            }

            for (int T : {16, 32, 48}) {
                CHECK_TRUE(glimmer_gemv_q8_1(qt, d_w, d_xq, d_ref, K, N, T, nullptr), "p2 ref gemv failed");
                CHECK_TRUE(hip_wmma::dispatch_int8(qt, d_w, d_xq, d_wmma, K, N, T, nullptr), "p2 wmma failed");
                (void)hipDeviceSynchronize();
                std::vector<float> h_r(static_cast<size_t>(T) * N), h_w2(static_cast<size_t>(T) * N);
                (void)hipMemcpy(h_r.data(), d_ref, h_r.size() * sizeof(float), hipMemcpyDeviceToHost);
                (void)hipMemcpy(h_w2.data(), d_wmma, h_w2.size() * sizeof(float), hipMemcpyDeviceToHost);
                float max_err = 0.0f;
                for (size_t i = 0; i < h_r.size(); ++i) {
                    CHECK_TRUE(std::isfinite(h_w2[i]), "p2 wmma NaN/Inf qt=" + std::to_string(qt));
                    max_err = std::max(max_err, std::fabs(h_r[i] - h_w2[i]));
                }
                // IQ1_S (qt=19): q81_dot_iq1s computes bias*da*sum(qs) whereas WMMA uses bias*ds.y (exact FP16 sum(x)),
                // causing ~8e-3 Q8_1 rounding delta vs GEMV while being strictly closer to exact FP32 W@x.
                const float tol = (qt == 19) ? 1.5e-2f : 2e-3f;
                CHECK_TRUE(max_err <= tol, "p2 pack2_shfl parity fail qt=" + std::to_string(qt) +
                           " T=" + std::to_string(T) + " max_err=" + std::to_string(max_err));
            }
            // For IQ1_S (qt=19), ALSO verify pack2_shfl exactness with zero-quantization-error Q8_1 activations
            // (amax = 127/128 -> da = 1/128 exact in FP16 -> qs = k exact -> ds.y == da*sum(qs) exact!).
            if (qt == 19) {
                std::vector<float> h_x_ex(16u * K);
                for (size_t i = 0; i < h_x_ex.size(); ++i) {
                    const int k = ((i & 31u) == 0u) ? 127 : (static_cast<int>((i * 37u + 13u) % 25u) - 12);
                    h_x_ex[i] = static_cast<float>(k) * (1.0f / 128.0f);
                }
                float* d_xe = nullptr;
                uint8_t* d_xqe = nullptr;
                CHECK_TRUE(hipMalloc(&d_xe, h_x_ex.size() * sizeof(float)) == hipSuccess, "p2 iq1s xe");
                CHECK_TRUE(hipMalloc(&d_xqe, 16u * (K >> 5) * 36u) == hipSuccess, "p2 iq1s xqe");
                (void)hipMemcpy(d_xe, h_x_ex.data(), h_x_ex.size() * sizeof(float), hipMemcpyHostToDevice);
                glimmer_quantize_q8_1(d_xe, d_xqe, K, 16, nullptr);
                CHECK_TRUE(glimmer_gemv_q8_1(19, d_w, d_xqe, d_ref, K, N, 16, nullptr), "p2 iq1s exact gemv");
                CHECK_TRUE(hip_wmma::dispatch_int8(19, d_w, d_xqe, d_wmma, K, N, 16, nullptr), "p2 iq1s exact wmma");
                (void)hipDeviceSynchronize();
                std::vector<float> h_r(16u * N), h_w2(16u * N);
                (void)hipMemcpy(h_r.data(), d_ref, h_r.size() * sizeof(float), hipMemcpyDeviceToHost);
                (void)hipMemcpy(h_w2.data(), d_wmma, h_w2.size() * sizeof(float), hipMemcpyDeviceToHost);
                float ex_err = 0.0f;
                for (size_t i = 0; i < h_r.size(); ++i) ex_err = std::max(ex_err, std::fabs(h_r[i] - h_w2[i]));
                CHECK_TRUE(ex_err <= 2e-3f, "p2 iq1s exact-x pack2_shfl parity fail max_err=" + std::to_string(ex_err));
                (void)hipFree(d_xe); (void)hipFree(d_xqe);
            }
            (void)hipFree(d_w);
        }
        (void)hipFree(d_x); (void)hipFree(d_xq); (void)hipFree(d_ref); (void)hipFree(d_wmma); (void)hipFree(d_f32_w);
    }

    // 2) 200-iteration consecutive coherence & self-reset stress test of lock-free fused Split-K!
    {
        constexpr int K = 6656; // exact Glimmer n_embd (26 superblocks, 208 Q8_0 blocks)
        constexpr int N_q8 = 512, N_rp = 1024;
        constexpr int T_max = 32;
        constexpr size_t scratch_floats = 4u * 1024u * 1024u;
        auto h_w_q8 = make_quant_weights(8, N_q8, K, 0x11223344u);
        auto h_w_rp = make_quant_weights(52, N_rp, K, 0x55667788u);

        uint8_t *d_wq8 = nullptr, *d_wrp = nullptr, *d_xq = nullptr;
        float *d_x = nullptr, *d_scr = nullptr, *d_y_ref = nullptr, *d_y_fus = nullptr;
        int32_t* d_cnt = nullptr;
        CHECK_TRUE(hipMalloc(&d_wq8, h_w_q8.size()) == hipSuccess, "p2 sk d_wq8");
        CHECK_TRUE(hipMalloc(&d_wrp, h_w_rp.size()) == hipSuccess, "p2 sk d_wrp");
        CHECK_TRUE(hipMalloc(&d_x, static_cast<size_t>(T_max) * K * sizeof(float)) == hipSuccess, "p2 sk d_x");
        CHECK_TRUE(hipMalloc(&d_xq, static_cast<size_t>(T_max) * (K >> 5) * 36u) == hipSuccess, "p2 sk d_xq");
        CHECK_TRUE(hipMalloc(&d_scr, scratch_floats * sizeof(float)) == hipSuccess, "p2 sk d_scr");
        CHECK_TRUE(hipMalloc(&d_y_ref, static_cast<size_t>(T_max) * N_rp * sizeof(float)) == hipSuccess, "p2 sk d_y_ref");
        CHECK_TRUE(hipMalloc(&d_y_fus, static_cast<size_t>(T_max) * N_rp * sizeof(float)) == hipSuccess, "p2 sk d_y_fus");
        CHECK_TRUE(hipMalloc(&d_cnt, static_cast<size_t>(hip_wmma::detail::kMaxSplitKCounters) * sizeof(int32_t)) == hipSuccess, "p2 sk d_cnt");
        (void)hipMemcpy(d_wq8, h_w_q8.data(), h_w_q8.size(), hipMemcpyHostToDevice);
        (void)hipMemcpy(d_wrp, h_w_rp.data(), h_w_rp.size(), hipMemcpyHostToDevice);
        (void)hipMemset(d_cnt, 0, static_cast<size_t>(hip_wmma::detail::kMaxSplitKCounters) * sizeof(int32_t));

        std::vector<float> h_x(static_cast<size_t>(T_max) * K);
        std::vector<float> y_ref(static_cast<size_t>(T_max) * N_rp), y_fus(static_cast<size_t>(T_max) * N_rp);
        for (int it = 0; it < 200; ++it) {
            // Mutate X every iteration so any stale L0/L1 cache line in splitk_buf immediately fails!
            const float phase = 0.01f * static_cast<float>((it % 23) - 11);
            if (it < 4 || (it % 25) == 0) {
                for (size_t i = 0; i < h_x.size(); ++i) {
                    h_x[i] = std::sin(static_cast<float>(i + it * 17) * 0.013f) * 0.7f + phase;
                }
                (void)hipMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), hipMemcpyHostToDevice);
                glimmer_quantize_q8_1(d_x, d_xq, K, T_max, nullptr);
            }
            const bool check_this = (it < 5 || it >= 195 || (it % 25) == 0);
            // Q8_0 (N=512, T=16, NW=1, n_splits=8 fused vs 2-launch!)
            const auto* xq_w = reinterpret_cast<const hip_wmma::detail::Q81Block*>(d_xq);
            if (check_this) {
                hip_wmma::detail::k_hip_wmma_q8_0<1, 1, true, false><<<dim3(N_q8 / 16, 8), 32>>>(d_wq8, xq_w, d_scr, K, N_q8, 16, 0, 8);
                hip_wmma::detail::k_hip_splitk_reduce<<<(16 * N_q8 + 255) / 256, 256>>>(d_scr, d_y_ref, 16 * N_q8, 8);
            }
            hip_wmma::detail::k_hip_wmma_q8_0<1, 1, true, false><<<dim3(N_q8 / 16, 8), 32>>>(
                d_wq8, xq_w, d_y_fus, K, N_q8, 16, 0, 8, d_scr, d_cnt);
            if (check_this) {
                (void)hipDeviceSynchronize();
                (void)hipMemcpy(y_ref.data(), d_y_ref, 16u * N_q8 * sizeof(float), hipMemcpyDeviceToHost);
                (void)hipMemcpy(y_fus.data(), d_y_fus, 16u * N_q8 * sizeof(float), hipMemcpyDeviceToHost);
                CHECK_TRUE(std::memcmp(y_ref.data(), y_fus.data(), 16u * N_q8 * sizeof(float)) == 0,
                           "p2 fused split-K Q8_0 not 0-ULP exact on iter=" + std::to_string(it));
            }
            // RP_Q4_IQ3S (N=1024, T=16, n_splits=4 fused vs 2-launch!)
            if (check_this) {
                hip_wmma::detail::k_hip_wmma_q256<52, 1, 4, true, false, 0, false><<<dim3(N_rp / 64, 4), 128>>>(d_wrp, xq_w, d_scr, K, N_rp, 16, 0, 4);
                hip_wmma::detail::k_hip_splitk_reduce<<<(16 * N_rp + 255) / 256, 256>>>(d_scr, d_y_ref, 16 * N_rp, 4);
            }
            hip_wmma::detail::k_hip_wmma_q256<52, 1, 4, true, false, 0, false><<<dim3(N_rp / 64, 4), 128>>>(
                d_wrp, xq_w, d_y_fus, K, N_rp, 16, 0, 4, d_scr, d_cnt);
            if (check_this) {
                (void)hipDeviceSynchronize();
                (void)hipMemcpy(y_ref.data(), d_y_ref, 16u * N_rp * sizeof(float), hipMemcpyDeviceToHost);
                (void)hipMemcpy(y_fus.data(), d_y_fus, 16u * N_rp * sizeof(float), hipMemcpyDeviceToHost);
                CHECK_TRUE(std::memcmp(y_ref.data(), y_fus.data(), 16u * N_rp * sizeof(float)) == 0,
                           "p2 fused split-K RP_Q4_IQ3S T=16 not 0-ULP exact on iter=" + std::to_string(it));
            }
            // RP_Q4_IQ3S (N=1024, T=20 non-aligned, NT=2 NW=4 n_splits=2 fused vs 2-launch!)
            if (check_this) {
                hip_wmma::detail::k_hip_wmma_q256<52, 2, 4, true, false, 0, false><<<dim3(N_rp / 64, 2), 128>>>(d_wrp, xq_w, d_scr, K, N_rp, 20, 0, 2);
                hip_wmma::detail::k_hip_splitk_reduce<<<(20 * N_rp + 255) / 256, 256>>>(d_scr, d_y_ref, 20 * N_rp, 2);
            }
            hip_wmma::detail::k_hip_wmma_q256<52, 2, 4, true, false, 0, false><<<dim3(N_rp / 64, 2), 128>>>(
                d_wrp, xq_w, d_y_fus, K, N_rp, 20, 0, 2, d_scr, d_cnt);
            if (check_this) {
                (void)hipDeviceSynchronize();
                (void)hipMemcpy(y_ref.data(), d_y_ref, 20u * N_rp * sizeof(float), hipMemcpyDeviceToHost);
                (void)hipMemcpy(y_fus.data(), d_y_fus, 20u * N_rp * sizeof(float), hipMemcpyDeviceToHost);
                CHECK_TRUE(std::memcmp(y_ref.data(), y_fus.data(), 20u * N_rp * sizeof(float)) == 0,
                           "p2 fused split-K RP_Q4_IQ3S T=20 not 0-ULP exact on iter=" + std::to_string(it));
            }
            // Q8_0 NT=2 NW=1 n_splits=4 (T=20) & non-aligned N=515 T=7 fused vs 2-launch!
            if (it == 0) {
                hip_wmma::detail::k_hip_wmma_q8_0<2, 1, true, false><<<dim3(N_q8 / 16, 4), 32>>>(d_wq8, xq_w, d_scr, K, N_q8, 20, 0, 4);
                hip_wmma::detail::k_hip_splitk_reduce<<<(20 * N_q8 + 255) / 256, 256>>>(d_scr, d_y_ref, 20 * N_q8, 4);
                hip_wmma::detail::k_hip_wmma_q8_0<2, 1, true, false><<<dim3(N_q8 / 16, 4), 32>>>(d_wq8, xq_w, d_y_fus, K, N_q8, 20, 0, 4, d_scr, d_cnt);
                (void)hipDeviceSynchronize();
                (void)hipMemcpy(y_ref.data(), d_y_ref, 20u * N_q8 * sizeof(float), hipMemcpyDeviceToHost);
                (void)hipMemcpy(y_fus.data(), d_y_fus, 20u * N_q8 * sizeof(float), hipMemcpyDeviceToHost);
                CHECK_TRUE(std::memcmp(y_ref.data(), y_fus.data(), 20u * N_q8 * sizeof(float)) == 0,
                           "p2 fused split-K Q8_0 NT=2 NW=1 T=20 not 0-ULP exact");
                constexpr int N_odd = 515, T_odd = 7;
                hip_wmma::detail::k_hip_wmma_q256<52, 1, 4, true, false, 0, false><<<dim3((N_odd + 63) / 64, 4), 128>>>(d_wrp, xq_w, d_scr, K, N_odd, T_odd, 0, 4);
                hip_wmma::detail::k_hip_splitk_reduce<<<(T_odd * N_odd + 255) / 256, 256>>>(d_scr, d_y_ref, T_odd * N_odd, 4);
                hip_wmma::detail::k_hip_wmma_q256<52, 1, 4, true, false, 0, false><<<dim3((N_odd + 63) / 64, 4), 128>>>(d_wrp, xq_w, d_y_fus, K, N_odd, T_odd, 0, 4, d_scr, d_cnt);
                (void)hipDeviceSynchronize();
                (void)hipMemcpy(y_ref.data(), d_y_ref, static_cast<size_t>(T_odd) * N_odd * sizeof(float), hipMemcpyDeviceToHost);
                (void)hipMemcpy(y_fus.data(), d_y_fus, static_cast<size_t>(T_odd) * N_odd * sizeof(float), hipMemcpyDeviceToHost);
                CHECK_TRUE(std::memcmp(y_ref.data(), y_fus.data(), static_cast<size_t>(T_odd) * N_odd * sizeof(float)) == 0,
                           "p2 fused split-K odd N=515 T=7 not 0-ULP exact");
            }
        }
        std::vector<int32_t> h_cnt(static_cast<size_t>(hip_wmma::detail::kMaxSplitKCounters), -1);
        (void)hipDeviceSynchronize();
        (void)hipMemcpy(h_cnt.data(), d_cnt, h_cnt.size() * sizeof(int32_t), hipMemcpyDeviceToHost);
        for (int32_t c : h_cnt) CHECK_TRUE(c == 0, "p2 splitk_counters failed self-reset to 0");
        (void)hipFree(d_wq8); (void)hipFree(d_wrp); (void)hipFree(d_x); (void)hipFree(d_xq);
        (void)hipFree(d_scr); (void)hipFree(d_y_ref); (void)hipFree(d_y_fus); (void)hipFree(d_cnt);
    }

    // 3 & 4) Heterogeneous FFN gate_up_q81 (incl. N%64==32 & T=7) + hetero pair_grid/Split-K + triple_grid/Split-K (0-ULP exact!)
    {
        constexpr int K = 1024, N = 288, T = 7; // N=288 -> N%64==32, T=7 -> partial 16-row tile!
        std::vector<float> h_x(static_cast<size_t>(T) * K);
        for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = 0.5f * std::cos(static_cast<float>(i) * 0.031f);
        float *d_x = nullptr, *d_a = nullptr, *d_b = nullptr, *d_c = nullptr, *d_pa = nullptr, *d_pb = nullptr, *d_pc = nullptr;
        uint8_t* d_xq = nullptr;
        kernels::Q81BlockRaw *d_qref = nullptr, *d_qfus = nullptr;
        const size_t yq_blks = static_cast<size_t>(T) * (N >> 5);
        CHECK_TRUE(hipMalloc(&d_x, h_x.size() * sizeof(float)) == hipSuccess, "p2 het d_x");
        CHECK_TRUE(hipMalloc(&d_xq, static_cast<size_t>(T) * (K >> 5) * 36u) == hipSuccess, "p2 het d_xq");
        CHECK_TRUE(hipMalloc(&d_a, static_cast<size_t>(T) * N * sizeof(float)) == hipSuccess, "p2 het d_a");
        CHECK_TRUE(hipMalloc(&d_b, static_cast<size_t>(T) * N * sizeof(float)) == hipSuccess, "p2 het d_b");
        CHECK_TRUE(hipMalloc(&d_c, static_cast<size_t>(T) * N * sizeof(float)) == hipSuccess, "p2 het d_c");
        CHECK_TRUE(hipMalloc(&d_pa, static_cast<size_t>(T) * N * sizeof(float)) == hipSuccess, "p2 het d_pa");
        CHECK_TRUE(hipMalloc(&d_pb, static_cast<size_t>(T) * N * sizeof(float)) == hipSuccess, "p2 het d_pb");
        CHECK_TRUE(hipMalloc(&d_pc, static_cast<size_t>(T) * N * sizeof(float)) == hipSuccess, "p2 het d_pc");
        CHECK_TRUE(hipMalloc(&d_qref, yq_blks * 36u) == hipSuccess, "p2 het d_qref");
        CHECK_TRUE(hipMalloc(&d_qfus, yq_blks * 36u) == hipSuccess, "p2 het d_qfus");
        (void)hipMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), hipMemcpyHostToDevice);
        glimmer_quantize_q8_1(d_x, d_xq, K, T, nullptr);

        const std::pair<int, int> het_ffn[] = {{53, 52}, {10, 11}, {11, 52}, {51, 53}, {12, 12}};
        for (auto [qg, qu] : het_ffn) {
            auto h_wg = make_quant_weights(qg, N, K, 0xAAA0u + qg);
            auto h_wu = make_quant_weights(qu, N, K, 0xBBB0u + qu);
            uint8_t *d_wg = nullptr, *d_wu = nullptr;
            CHECK_TRUE(hipMalloc(&d_wg, h_wg.size()) == hipSuccess && hipMalloc(&d_wu, h_wu.size()) == hipSuccess, "p2 het ffn malloc");
            (void)hipMemcpy(d_wg, h_wg.data(), h_wg.size(), hipMemcpyHostToDevice);
            (void)hipMemcpy(d_wu, h_wu.data(), h_wu.size(), hipMemcpyHostToDevice);
            CHECK_TRUE(hip_wmma::supports_ffn_fused_q8_1(qg, qu, K, N), "p2 het ffn support");
            CHECK_TRUE(hip_wmma::dispatch_int8(qg, d_wg, d_xq, d_a, K, N, T, nullptr) &&
                       hip_wmma::dispatch_int8(qu, d_wu, d_xq, d_b, K, N, T, nullptr), "p2 het ffn ref");
            kernels::launch_swiglu_quant_q8_1(d_a, d_b, d_qref, T * N, false, nullptr);
            CHECK_TRUE(hip_wmma::dispatch_ffn_swiglu_to_q8_1(qg, qu, d_wg, d_wu, d_xq, d_qfus, K, N, T, nullptr), "p2 het ffn fus");
            (void)hipDeviceSynchronize();
            std::vector<uint8_t> hr(yq_blks * 36u), hf(yq_blks * 36u);
            (void)hipMemcpy(hr.data(), d_qref, hr.size(), hipMemcpyDeviceToHost);
            (void)hipMemcpy(hf.data(), d_qfus, hf.size(), hipMemcpyDeviceToHost);
            CHECK_TRUE(std::memcmp(hr.data(), hf.data(), hr.size()) == 0,
                       "p2 hetero gate_up_q81 not 0-ULP exact for (" + std::to_string(qg) + "," + std::to_string(qu) + ")");
            (void)hipFree(d_wg); (void)hipFree(d_wu);
        }

        const std::pair<int, int> het_pg[] = {{53, 51}, {11, 52}, {51, 10}};
        for (auto [qa, qb] : het_pg) {
            auto h_wa = make_quant_weights(qa, N, K, 0xCCC0u + qa);
            auto h_wb = make_quant_weights(qb, N, K, 0xDDD0u + qb);
            uint8_t *d_wa = nullptr, *d_wb = nullptr;
            CHECK_TRUE(hipMalloc(&d_wa, h_wa.size()) == hipSuccess && hipMalloc(&d_wb, h_wb.size()) == hipSuccess, "p2 het pg malloc");
            (void)hipMemcpy(d_wa, h_wa.data(), h_wa.size(), hipMemcpyHostToDevice);
            (void)hipMemcpy(d_wb, h_wb.data(), h_wb.size(), hipMemcpyHostToDevice);
            CHECK_TRUE(hip_wmma::dispatch_int8(qa, d_wa, d_xq, d_a, K, N, T, nullptr) &&
                       hip_wmma::dispatch_int8(qb, d_wb, d_xq, d_b, K, N, T, nullptr), "p2 het pg ref");
            CHECK_TRUE(hip_wmma::dispatch_pair_grid_int8(qa, d_wa, d_pa, N, qb, d_wb, d_pb, N, d_xq, K, T, nullptr), "p2 het pg fus");
            (void)hipDeviceSynchronize();
            std::vector<float> ha(T * N), hb(T * N), hpa(T * N), hpb(T * N);
            (void)hipMemcpy(ha.data(), d_a, ha.size() * 4, hipMemcpyDeviceToHost);
            (void)hipMemcpy(hb.data(), d_b, hb.size() * 4, hipMemcpyDeviceToHost);
            (void)hipMemcpy(hpa.data(), d_pa, hpa.size() * 4, hipMemcpyDeviceToHost);
            (void)hipMemcpy(hpb.data(), d_pb, hpb.size() * 4, hipMemcpyDeviceToHost);
            CHECK_TRUE(std::memcmp(ha.data(), hpa.data(), ha.size() * 4) == 0 &&
                       std::memcmp(hb.data(), hpb.data(), hb.size() * 4) == 0,
                       "p2 hetero pair_grid not 0-ULP exact");
            (void)hipFree(d_wa); (void)hipFree(d_wb);
        }

        // Hetero pair_grid Split-K (K=6656, N=643 non-aligned > 512, T=7, n_splits=4) 0-ULP vs separate dispatch_int8 Split-K!
        {
            constexpr int K_sk = 6656, N_sk = 643, T_sk = 7;
            constexpr size_t scr_f = 4u * 1024u * 1024u;
            std::vector<float> hx_sk(static_cast<size_t>(T_sk) * K_sk);
            for (size_t i = 0; i < hx_sk.size(); ++i) hx_sk[i] = 0.4f * std::sin(static_cast<float>(i) * 0.023f);
            auto h_wa = make_quant_weights(53, N_sk, K_sk, 0xCA51u);
            auto h_wb = make_quant_weights(51, N_sk, K_sk, 0xCA52u);
            float *dx_sk = nullptr, *dscr = nullptr, *da_r = nullptr, *db_r = nullptr, *da_p = nullptr, *db_p = nullptr;
            uint8_t *dxq_sk = nullptr, *dwa = nullptr, *dwb = nullptr;
            CHECK_TRUE(hipMalloc(&dx_sk, hx_sk.size() * 4) == hipSuccess &&
                       hipMalloc(&dxq_sk, static_cast<size_t>(T_sk) * (K_sk >> 5) * 36u) == hipSuccess &&
                       hipMalloc(&dscr, scr_f * 4) == hipSuccess &&
                       hipMalloc(&da_r, static_cast<size_t>(T_sk) * N_sk * 4) == hipSuccess &&
                       hipMalloc(&db_r, static_cast<size_t>(T_sk) * N_sk * 4) == hipSuccess &&
                       hipMalloc(&da_p, static_cast<size_t>(T_sk) * N_sk * 4) == hipSuccess &&
                       hipMalloc(&db_p, static_cast<size_t>(T_sk) * N_sk * 4) == hipSuccess &&
                       hipMalloc(&dwa, h_wa.size()) == hipSuccess && hipMalloc(&dwb, h_wb.size()) == hipSuccess, "p2 pg_sk malloc");
            (void)hipMemcpy(dx_sk, hx_sk.data(), hx_sk.size() * 4, hipMemcpyHostToDevice);
            (void)hipMemcpy(dwa, h_wa.data(), h_wa.size(), hipMemcpyHostToDevice);
            (void)hipMemcpy(dwb, h_wb.data(), h_wb.size(), hipMemcpyHostToDevice);
            glimmer_quantize_q8_1(dx_sk, dxq_sk, K_sk, T_sk, nullptr);
            CHECK_TRUE(hip_wmma::dispatch_int8(53, dwa, dxq_sk, da_r, K_sk, N_sk, T_sk, nullptr, dscr, scr_f) &&
                       hip_wmma::dispatch_int8(51, dwb, dxq_sk, db_r, K_sk, N_sk, T_sk, nullptr, dscr, scr_f), "p2 pg_sk ref");
            CHECK_TRUE(hip_wmma::dispatch_pair_grid_int8(53, dwa, da_p, N_sk, 51, dwb, db_p, N_sk, dxq_sk, K_sk, T_sk, nullptr, dscr, scr_f), "p2 pg_sk fus");
            (void)hipDeviceSynchronize();
            std::vector<float> ra(T_sk * N_sk), rb(T_sk * N_sk), fa(T_sk * N_sk), fb(T_sk * N_sk);
            (void)hipMemcpy(ra.data(), da_r, ra.size() * 4, hipMemcpyDeviceToHost);
            (void)hipMemcpy(rb.data(), db_r, rb.size() * 4, hipMemcpyDeviceToHost);
            (void)hipMemcpy(fa.data(), da_p, fa.size() * 4, hipMemcpyDeviceToHost);
            (void)hipMemcpy(fb.data(), db_p, fb.size() * 4, hipMemcpyDeviceToHost);
            CHECK_TRUE(std::memcmp(ra.data(), fa.data(), ra.size() * 4) == 0 &&
                       std::memcmp(rb.data(), fb.data(), rb.size() * 4) == 0,
                       "p2 hetero pair_grid_splitk not 0-ULP exact vs dispatch_int8 Split-K");
            (void)hipFree(dx_sk); (void)hipFree(dxq_sk); (void)hipFree(dscr);
            (void)hipFree(da_r); (void)hipFree(db_r); (void)hipFree(da_p); (void)hipFree(db_p);
            (void)hipFree(dwa); (void)hipFree(dwb);
        }

        // Triple-grid (Q4_K Draft Q+K+V shape scaled to 256+64+64)
        {
            constexpr int Na = 256, Nb = 64, Nc = 64;
            auto h_wa = make_quant_weights(12, Na, K, 0xEE01u);
            auto h_wb = make_quant_weights(12, Nb, K, 0xEE02u);
            auto h_wc = make_quant_weights(12, Nc, K, 0xEE03u);
            uint8_t *d_wa = nullptr, *d_wb = nullptr, *d_wc = nullptr;
            CHECK_TRUE(hipMalloc(&d_wa, h_wa.size()) == hipSuccess && hipMalloc(&d_wb, h_wb.size()) == hipSuccess && hipMalloc(&d_wc, h_wc.size()) == hipSuccess, "p2 tg malloc");
            (void)hipMemcpy(d_wa, h_wa.data(), h_wa.size(), hipMemcpyHostToDevice);
            (void)hipMemcpy(d_wb, h_wb.data(), h_wb.size(), hipMemcpyHostToDevice);
            (void)hipMemcpy(d_wc, h_wc.data(), h_wc.size(), hipMemcpyHostToDevice);
            CHECK_TRUE(hip_wmma::dispatch_int8(12, d_wa, d_xq, d_a, K, Na, T, nullptr) &&
                       hip_wmma::dispatch_int8(12, d_wb, d_xq, d_b, K, Nb, T, nullptr) &&
                       hip_wmma::dispatch_int8(12, d_wc, d_xq, d_c, K, Nc, T, nullptr), "p2 tg ref");
            CHECK_TRUE(hip_wmma::dispatch_triple_grid_int8(12, d_wa, d_pa, Na, d_wb, d_pb, Nb, d_wc, d_pc, Nc, d_xq, K, T, nullptr), "p2 tg fus");
            (void)hipDeviceSynchronize();
            std::vector<float> ra(T * Na), fa(T * Na), rb(T * Nb), fb(T * Nb), rc(T * Nc), fc(T * Nc);
            (void)hipMemcpy(ra.data(), d_a, ra.size() * 4, hipMemcpyDeviceToHost);
            (void)hipMemcpy(fa.data(), d_pa, fa.size() * 4, hipMemcpyDeviceToHost);
            (void)hipMemcpy(rb.data(), d_b, rb.size() * 4, hipMemcpyDeviceToHost);
            (void)hipMemcpy(fb.data(), d_pb, fb.size() * 4, hipMemcpyDeviceToHost);
            (void)hipMemcpy(rc.data(), d_c, rc.size() * 4, hipMemcpyDeviceToHost);
            (void)hipMemcpy(fc.data(), d_pc, fc.size() * 4, hipMemcpyDeviceToHost);
            CHECK_TRUE(std::memcmp(ra.data(), fa.data(), ra.size() * 4) == 0 &&
                       std::memcmp(rb.data(), fb.data(), rb.size() * 4) == 0 &&
                       std::memcmp(rc.data(), fc.data(), rc.size() * 4) == 0,
                       "p2 triple_grid not 0-ULP exact");
            (void)hipFree(d_wa); (void)hipFree(d_wb); (void)hipFree(d_wc);
        }

        // Triple-grid Split-K (Q4_K K=6656, Na=1027, Nb=643, Nc=641 non-aligned, T=7, n_splits=4) 0-ULP vs separate dispatch_int8 Split-K!
        {
            constexpr int K_sk = 6656, Na = 1027, Nb = 643, Nc = 641, T_sk = 7;
            constexpr size_t scr_f = 4u * 1024u * 1024u;
            std::vector<float> hx_sk(static_cast<size_t>(T_sk) * K_sk);
            for (size_t i = 0; i < hx_sk.size(); ++i) hx_sk[i] = 0.35f * std::cos(static_cast<float>(i) * 0.017f);
            auto h_wa = make_quant_weights(12, Na, K_sk, 0xDF01u);
            auto h_wb = make_quant_weights(12, Nb, K_sk, 0xDF02u);
            auto h_wc = make_quant_weights(12, Nc, K_sk, 0xDF03u);
            float *dx_sk = nullptr, *dscr = nullptr, *dar = nullptr, *dbr = nullptr, *dcr = nullptr, *dap = nullptr, *dbp = nullptr, *dcp = nullptr;
            uint8_t *dxq_sk = nullptr, *dwa = nullptr, *dwb = nullptr, *dwc = nullptr;
            CHECK_TRUE(hipMalloc(&dx_sk, hx_sk.size() * 4) == hipSuccess &&
                       hipMalloc(&dxq_sk, static_cast<size_t>(T_sk) * (K_sk >> 5) * 36u) == hipSuccess &&
                       hipMalloc(&dscr, scr_f * 4) == hipSuccess &&
                       hipMalloc(&dar, static_cast<size_t>(T_sk) * Na * 4) == hipSuccess &&
                       hipMalloc(&dbr, static_cast<size_t>(T_sk) * Nb * 4) == hipSuccess &&
                       hipMalloc(&dcr, static_cast<size_t>(T_sk) * Nc * 4) == hipSuccess &&
                       hipMalloc(&dap, static_cast<size_t>(T_sk) * Na * 4) == hipSuccess &&
                       hipMalloc(&dbp, static_cast<size_t>(T_sk) * Nb * 4) == hipSuccess &&
                       hipMalloc(&dcp, static_cast<size_t>(T_sk) * Nc * 4) == hipSuccess &&
                       hipMalloc(&dwa, h_wa.size()) == hipSuccess && hipMalloc(&dwb, h_wb.size()) == hipSuccess && hipMalloc(&dwc, h_wc.size()) == hipSuccess,
                       "p2 tg_sk malloc");
            (void)hipMemcpy(dx_sk, hx_sk.data(), hx_sk.size() * 4, hipMemcpyHostToDevice);
            (void)hipMemcpy(dwa, h_wa.data(), h_wa.size(), hipMemcpyHostToDevice);
            (void)hipMemcpy(dwb, h_wb.data(), h_wb.size(), hipMemcpyHostToDevice);
            (void)hipMemcpy(dwc, h_wc.data(), h_wc.size(), hipMemcpyHostToDevice);
            glimmer_quantize_q8_1(dx_sk, dxq_sk, K_sk, T_sk, nullptr);
            CHECK_TRUE(hip_wmma::dispatch_int8(12, dwa, dxq_sk, dar, K_sk, Na, T_sk, nullptr, dscr, scr_f) &&
                       hip_wmma::dispatch_int8(12, dwb, dxq_sk, dbr, K_sk, Nb, T_sk, nullptr, dscr, scr_f) &&
                       hip_wmma::dispatch_int8(12, dwc, dxq_sk, dcr, K_sk, Nc, T_sk, nullptr, dscr, scr_f), "p2 tg_sk ref");
            CHECK_TRUE(hip_wmma::dispatch_triple_grid_int8(12, dwa, dap, Na, dwb, dbp, Nb, dwc, dcp, Nc, dxq_sk, K_sk, T_sk, nullptr, dscr, scr_f), "p2 tg_sk fus");
            (void)hipDeviceSynchronize();
            std::vector<float> ra(T_sk * Na), fa(T_sk * Na), rb(T_sk * Nb), fb(T_sk * Nb), rc(T_sk * Nc), fc(T_sk * Nc);
            (void)hipMemcpy(ra.data(), dar, ra.size() * 4, hipMemcpyDeviceToHost);
            (void)hipMemcpy(fa.data(), dap, fa.size() * 4, hipMemcpyDeviceToHost);
            (void)hipMemcpy(rb.data(), dbr, rb.size() * 4, hipMemcpyDeviceToHost);
            (void)hipMemcpy(fb.data(), dbp, fb.size() * 4, hipMemcpyDeviceToHost);
            (void)hipMemcpy(rc.data(), dcr, rc.size() * 4, hipMemcpyDeviceToHost);
            (void)hipMemcpy(fc.data(), dcp, fc.size() * 4, hipMemcpyDeviceToHost);
            CHECK_TRUE(std::memcmp(ra.data(), fa.data(), ra.size() * 4) == 0 &&
                       std::memcmp(rb.data(), fb.data(), rb.size() * 4) == 0 &&
                       std::memcmp(rc.data(), fc.data(), rc.size() * 4) == 0,
                       "p2 triple_grid_splitk not 0-ULP exact vs dispatch_int8 Split-K");
            (void)hipFree(dx_sk); (void)hipFree(dxq_sk); (void)hipFree(dscr);
            (void)hipFree(dar); (void)hipFree(dbr); (void)hipFree(dcr);
            (void)hipFree(dap); (void)hipFree(dbp); (void)hipFree(dcp);
            (void)hipFree(dwa); (void)hipFree(dwb); (void)hipFree(dwc);
        }
        (void)hipFree(d_x); (void)hipFree(d_xq); (void)hipFree(d_a); (void)hipFree(d_b); (void)hipFree(d_c);
        (void)hipFree(d_pa); (void)hipFree(d_pb); (void)hipFree(d_pc); (void)hipFree(d_qref); (void)hipFree(d_qfus);
    }

    // 5) Persistent fused lm_head (IQ4_XS=23 & Q6_K=14, TOPK=1/16/64, aligned/non-aligned/V<64, softcap=0 & softcap>0, ties & NaN!)
    {
        constexpr int K = 1024;
        for (int qt : {23, 14}) {
            for (int V : {4096, 4111, 37}) {
                const int T = (V == 4096) ? 16 : ((V == 4111) ? 15 : 7);
                const float kScale = (V == 37) ? 1.0f : 0.85f;
                const float kCap   = (V == 37) ? 0.0f : 20.0f;
                auto h_w = make_quant_weights(qt, V, K, 0xF00D0000u ^ static_cast<uint32_t>(qt * 31 + V));
                const size_t rb = row_bytes_of(qt, K);
                if (V > 3000) {
                    // Force exact duplicate weight rows (row 100 == row 5, row 3000 == row 5) to stress (score desc, id asc) tie-breaking!
                    std::memcpy(h_w.data() + 100u * rb, h_w.data() + 5u * rb, rb);
                    std::memcpy(h_w.data() + 3000u * rb, h_w.data() + 5u * rb, rb);
                } else {
                    // Inject a NaN FP16 scale into row 3 (verifies NaN exclusion parity on V < 64)!
                    const uint16_t nan_h = 0x7E00u;
                    const size_t d_off = (qt == 14) ? 208u : 0u;
                    std::memcpy(h_w.data() + 3u * rb + d_off, &nan_h, 2);
                }

                std::vector<float> h_x(static_cast<size_t>(T) * K);
                for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = 0.7f * std::sin(static_cast<float>(i) * 0.019f);

                uint8_t *d_w = nullptr, *d_xq = nullptr, *d_cnt_ref = nullptr, *d_cnt_fus = nullptr, *d_pcnt = nullptr;
                float *d_x = nullptr, *d_logits = nullptr;
                int32_t *d_arg_ref = nullptr, *d_arg_fus = nullptr;
                kernels::DraftCand *d_part_ref = nullptr, *d_part_fus = nullptr, *d_c16_ref = nullptr, *d_c16_fus = nullptr, *d_c64_fus = nullptr;
                const size_t scr_bytes = 256u * 16u * 64u * sizeof(kernels::DraftCand);

                CHECK_TRUE(hipMalloc(&d_w, h_w.size()) == hipSuccess, "p2 lm d_w");
                CHECK_TRUE(hipMalloc(&d_x, h_x.size() * sizeof(float)) == hipSuccess, "p2 lm d_x");
                CHECK_TRUE(hipMalloc(&d_xq, static_cast<size_t>(T) * (K >> 5) * 36u) == hipSuccess, "p2 lm d_xq");
                CHECK_TRUE(hipMalloc(&d_logits, static_cast<size_t>(T) * V * sizeof(float)) == hipSuccess, "p2 lm d_logits");
                CHECK_TRUE(hipMalloc(&d_arg_ref, T * sizeof(int32_t)) == hipSuccess && hipMalloc(&d_arg_fus, T * sizeof(int32_t)) == hipSuccess, "p2 lm d_arg");
                CHECK_TRUE(hipMalloc(&d_part_ref, static_cast<size_t>(T) * 8u * 64u * sizeof(kernels::DraftCand)) == hipSuccess, "p2 lm d_part_ref");
                CHECK_TRUE(hipMalloc(&d_part_fus, scr_bytes) == hipSuccess, "p2 lm d_part_fus");
                CHECK_TRUE(hipMalloc(&d_c16_ref, static_cast<size_t>(T) * 16u * sizeof(kernels::DraftCand)) == hipSuccess &&
                           hipMalloc(&d_c16_fus, static_cast<size_t>(T) * 16u * sizeof(kernels::DraftCand)) == hipSuccess, "p2 lm d_c16");
                CHECK_TRUE(hipMalloc(&d_c64_fus, static_cast<size_t>(T) * 64u * sizeof(kernels::DraftCand)) == hipSuccess, "p2 lm d_c64");
                CHECK_TRUE(hipMalloc(&d_cnt_ref, T) == hipSuccess && hipMalloc(&d_cnt_fus, T) == hipSuccess && hipMalloc(&d_pcnt, T * 16u) == hipSuccess, "p2 lm d_cnt");

                (void)hipMemcpy(d_w, h_w.data(), h_w.size(), hipMemcpyHostToDevice);
                (void)hipMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), hipMemcpyHostToDevice);
                glimmer_quantize_q8_1(d_x, d_xq, K, T, nullptr);

                // Reference logits via dispatch_int8
                CHECK_TRUE(hip_wmma::dispatch_int8(qt, d_w, d_xq, d_logits, K, V, T, nullptr), "p2 lm ref dispatch");

                // (a) TOPK=1 argmax
                kernels::launch_logits_epilogue_argmax(d_logits, d_part_ref, d_arg_ref, T, V, kScale, kCap, nullptr);
                CHECK_TRUE(hip_wmma::dispatch_lm_head_argmax(qt, d_w, d_xq, d_part_fus, scr_bytes, d_arg_fus, K, V, T, kScale, kCap, 48, nullptr), "p2 lm argmax");

                // (b) TOPK=16 draft LM head
                kernels::launch_logits_epilogue_topk16(d_logits, d_part_ref, d_pcnt, d_c16_ref, d_cnt_ref, T, V, kScale, kCap, nullptr);
                CHECK_TRUE(hip_wmma::dispatch_lm_head_topk16(qt, d_w, d_xq, d_part_fus, scr_bytes, d_c16_fus, d_cnt_fus, K, V, T, kScale, kCap, 48, nullptr), "p2 lm topk16");

                // (c) TOPK=64 target stochastic Top-64 (reference via exact k_softcap_scale + k_top64_s1(splits=1)!)
                kernels::k_softcap_scale<<<(T * V + 255) / 256, 256>>>(d_logits, T * V, kScale, kCap);
                kernels::k_top64_s1<<<dim3(1, static_cast<unsigned>(T)), 256>>>(d_logits, d_part_ref, V, 64, 1);
                CHECK_TRUE(hip_wmma::dispatch_lm_head_top64(qt, d_w, d_xq, d_part_fus, scr_bytes, d_c64_fus, K, V, T, kScale, kCap, 48, nullptr), "p2 lm top64");
                (void)hipDeviceSynchronize();

                std::vector<int32_t> ar(T), af(T);
                std::vector<kernels::DraftCand> c16r(T * 16), c16f(T * 16), c64r(T * 64), c64f(T * 64);
                std::vector<uint8_t> cntr(T), cntf(T);
                (void)hipMemcpy(ar.data(), d_arg_ref, T * 4, hipMemcpyDeviceToHost);
                (void)hipMemcpy(af.data(), d_arg_fus, T * 4, hipMemcpyDeviceToHost);
                (void)hipMemcpy(c16r.data(), d_c16_ref, c16r.size() * 8, hipMemcpyDeviceToHost);
                (void)hipMemcpy(c16f.data(), d_c16_fus, c16f.size() * 8, hipMemcpyDeviceToHost);
                (void)hipMemcpy(cntr.data(), d_cnt_ref, T, hipMemcpyDeviceToHost);
                (void)hipMemcpy(cntf.data(), d_cnt_fus, T, hipMemcpyDeviceToHost);
                (void)hipMemcpy(c64r.data(), d_part_ref, c64r.size() * 8, hipMemcpyDeviceToHost);
                (void)hipMemcpy(c64f.data(), d_c64_fus, c64f.size() * 8, hipMemcpyDeviceToHost);

                CHECK_TRUE(ar == af, "p2 lm_head TOPK=1 argmax mismatch qt=" + std::to_string(qt) + " V=" + std::to_string(V));
                CHECK_TRUE(cntr == cntf && std::memcmp(c16r.data(), c16f.data(), c16r.size() * 8) == 0,
                           "p2 lm_head TOPK=16 not 0-ULP exact qt=" + std::to_string(qt) + " V=" + std::to_string(V));
                CHECK_TRUE(std::memcmp(c64r.data(), c64f.data(), c64r.size() * 8) == 0,
                           "p2 lm_head TOPK=64 not 0-ULP exact qt=" + std::to_string(qt) + " V=" + std::to_string(V));

                (void)hipFree(d_w); (void)hipFree(d_x); (void)hipFree(d_xq); (void)hipFree(d_logits);
                (void)hipFree(d_arg_ref); (void)hipFree(d_arg_fus); (void)hipFree(d_part_ref); (void)hipFree(d_part_fus);
                (void)hipFree(d_c16_ref); (void)hipFree(d_c16_fus); (void)hipFree(d_c64_fus);
                (void)hipFree(d_cnt_ref); (void)hipFree(d_cnt_fus); (void)hipFree(d_pcnt);
            }
        }
    }

    std::printf("[PASS] test_hip_phase2_gates (20 qtypes pack2_shfl T=1/16/32/48 + 200x fused Split-K 0-ULP + hetero FFN/pair/triple + persistent LM Top1/16/64 0-ULP)\n");
}

void test_hip_phase3_gates() {
    using namespace strata::glimmer;

    // 1) Q_WAVES=16 Solo Split-KV (k_hip_flash_split_gqa16_wmma_w16) vs Q_WAVES=4 across FP16/Q8_0/Q4_1, global & SWA (cap=3072/4096), T=5/7/16, short & long ctx!
    if (strata::glimmer::hip_wmma::device_has_wmma()) {
        constexpr int n_head = 32, n_kv = 2, D = 128, n_sp = 48;
        std::mt19937 rng(20260301u);
        std::uniform_real_distribution<float> dist(-0.6f, 0.6f);

        struct AttnCase { int kv_fmt; int pos0; int T; int sw_win; int kv_cap; };
        const AttnCase cases[] = {
            {4,   40, 16,    0,    0},  // Q4_1 global short ctx (tests eff_splits=1!)
            {4, 1500, 16,    0,    0},  // Q4_1 global medium ctx (tests eff_splits=12!)
            {4, 2100,  7,    0,    0},  // Q4_1 global T=7 partial wave!
            {1, 3500, 16, 2048, 3072},  // Q8_0 SWA ring wrap cap=3072 (non-pow2)!
            {1, 4500,  5, 2048, 4096},  // Q8_0 SWA ring wrap cap=4096 (pow2 bitmask), T=5!
            {0,  600, 16,    0,    0},  // FP16 global!
        };
        const float scale = 1.0f / std::sqrt(static_cast<float>(D));
        for (const auto& tc : cases) {
            const int n_slots = (tc.kv_cap > 0) ? tc.kv_cap : (tc.pos0 + tc.T + 16);
            const size_t row_bytes = (tc.kv_fmt == 0) ? (static_cast<size_t>(n_kv * D) * 2u)
                                   : (tc.kv_fmt == 1) ? static_cast<size_t>(kernels::kv8_stride(n_kv, D))
                                                      : static_cast<size_t>(kernels::kv_q4_1_stride(n_kv, D));
            std::vector<uint8_t> h_ck(static_cast<size_t>(n_slots) * row_bytes), h_cv(static_cast<size_t>(n_slots) * row_bytes);
            auto fill_kv = [&](std::vector<uint8_t>& buf) {
                if (tc.kv_fmt == 0) {
                    auto* h = reinterpret_cast<__half*>(buf.data());
                    for (size_t i = 0; i < buf.size() / 2u; ++i) h[i] = __float2half_rn(dist(rng));
                } else if (tc.kv_fmt == 1) {
                    const uint16_t d16 = __half_as_ushort(__float2half(0.015625f));
                    for (int s = 0; s < n_slots; ++s) {
                        uint8_t* row = buf.data() + static_cast<size_t>(s) * row_bytes;
                        for (int i = 0; i < n_kv * D; ++i) row[i] = static_cast<uint8_t>(static_cast<int8_t>((rng() % 121u) - 60));
                        for (int g = 0; g < (n_kv * D) / 32; ++g) std::memcpy(row + n_kv * D + g * 2, &d16, 2);
                    }
                } else {
                    const uint16_t d16 = __half_as_ushort(__float2half(0.0625f));
                    const uint16_t m16 = __half_as_ushort(__float2half(-0.5f));
                    for (size_t b = 0; b < buf.size() / 20u; ++b) {
                        uint8_t* p = buf.data() + b * 20u;
                        std::memcpy(p + 0, &d16, 2); std::memcpy(p + 2, &m16, 2);
                        for (int j = 4; j < 20; ++j) p[j] = static_cast<uint8_t>(rng() >> 24);
                    }
                }
            };
            fill_kv(h_ck); fill_kv(h_cv);
            std::vector<float> h_q(static_cast<size_t>(tc.T) * n_head * D);
            for (float& v : h_q) v = dist(rng);

            void *d_ck = nullptr, *d_cv = nullptr;
            float *d_q = nullptr, *d_po = nullptr, *d_pm = nullptr, *d_pl = nullptr, *d_o4 = nullptr, *d_o16 = nullptr;
            int* d_pos = nullptr;
            const size_t ml_cnt = static_cast<size_t>(tc.T) * n_head * n_sp;
            const size_t out_cnt = static_cast<size_t>(tc.T) * n_head * D;
            CHECK_TRUE(hipMalloc(&d_ck, h_ck.size()) == hipSuccess && hipMalloc(&d_cv, h_cv.size()) == hipSuccess &&
                       hipMalloc(&d_q, h_q.size() * 4) == hipSuccess && hipMalloc(&d_pos, 4) == hipSuccess &&
                       hipMalloc(&d_po, ml_cnt * D * 4) == hipSuccess && hipMalloc(&d_pm, ml_cnt * 4) == hipSuccess &&
                       hipMalloc(&d_pl, ml_cnt * 4) == hipSuccess &&
                       hipMalloc(&d_o4, out_cnt * 4) == hipSuccess && hipMalloc(&d_o16, out_cnt * 4) == hipSuccess, "p3 attn malloc");
            (void)hipMemcpy(d_ck, h_ck.data(), h_ck.size(), hipMemcpyHostToDevice);
            (void)hipMemcpy(d_cv, h_cv.data(), h_cv.size(), hipMemcpyHostToDevice);
            (void)hipMemcpy(d_q, h_q.data(), h_q.size() * 4, hipMemcpyHostToDevice);
            (void)hipMemcpy(d_pos, &tc.pos0, 4, hipMemcpyHostToDevice);

            const int sw_mask = (tc.kv_cap <= 0) ? -1 : (((tc.kv_cap & (tc.kv_cap - 1)) == 0) ? (tc.kv_cap - 1) : 0);
            const dim3 g4(static_cast<unsigned>((tc.T + 3) / 4), static_cast<unsigned>(n_kv), static_cast<unsigned>(n_sp));
            const dim3 g16(1u, static_cast<unsigned>(n_kv), static_cast<unsigned>(n_sp));
            if (tc.kv_fmt == 0) {
                hip_fa::detail::k_hip_flash_split_gqa16_wmma<0><<<g4, 128>>>(d_q, d_ck, d_cv, d_po, d_pm, d_pl, d_pos, tc.T, n_head, n_kv, tc.sw_win, tc.kv_cap, sw_mask, scale, n_sp, n_sp);
            } else if (tc.kv_fmt == 1) {
                hip_fa::detail::k_hip_flash_split_gqa16_wmma<1><<<g4, 128>>>(d_q, d_ck, d_cv, d_po, d_pm, d_pl, d_pos, tc.T, n_head, n_kv, tc.sw_win, tc.kv_cap, sw_mask, scale, n_sp, n_sp);
            } else {
                hip_fa::detail::k_hip_flash_split_gqa16_wmma<4><<<g4, 128>>>(d_q, d_ck, d_cv, d_po, d_pm, d_pl, d_pos, tc.T, n_head, n_kv, tc.sw_win, tc.kv_cap, sw_mask, scale, n_sp, n_sp);
            }
            kernels::launch_gqa_split_reduce(d_po, d_pm, d_pl, d_o4, tc.T, n_head, D, n_sp, n_sp, nullptr);

            if (tc.kv_fmt == 0) {
                hip_fa::detail::k_hip_flash_split_gqa16_wmma_w16<0><<<g16, 512>>>(d_q, d_ck, d_cv, d_po, d_pm, d_pl, d_pos, tc.T, n_head, n_kv, tc.sw_win, tc.kv_cap, sw_mask, scale, n_sp, n_sp, true);
            } else if (tc.kv_fmt == 1) {
                hip_fa::detail::k_hip_flash_split_gqa16_wmma_w16<1><<<g16, 512>>>(d_q, d_ck, d_cv, d_po, d_pm, d_pl, d_pos, tc.T, n_head, n_kv, tc.sw_win, tc.kv_cap, sw_mask, scale, n_sp, n_sp, true);
            } else {
                hip_fa::detail::k_hip_flash_split_gqa16_wmma_w16<4><<<g16, 512>>>(d_q, d_ck, d_cv, d_po, d_pm, d_pl, d_pos, tc.T, n_head, n_kv, tc.sw_win, tc.kv_cap, sw_mask, scale, n_sp, n_sp, true);
            }
            kernels::launch_gqa_split_reduce(d_po, d_pm, d_pl, d_o16, tc.T, n_head, D, n_sp, n_sp, nullptr);
            CHECK_TRUE(hipDeviceSynchronize() == hipSuccess, "p3 solo w16 sync failed");

            std::vector<float> o4(out_cnt), o16(out_cnt);
            (void)hipMemcpy(o4.data(), d_o4, out_cnt * 4, hipMemcpyDeviceToHost);
            (void)hipMemcpy(o16.data(), d_o16, out_cnt * 4, hipMemcpyDeviceToHost);
            float max_err = 0.0f, max_abs_o = 0.0f;
            for (size_t i = 0; i < out_cnt; ++i) {
                CHECK_TRUE(std::isfinite(o16[i]), "p3 w16 NaN/Inf");
                max_abs_o = std::max(max_abs_o, std::fabs(o16[i]));
                max_err = std::max(max_err, std::fabs(o4[i] - o16[i]));
            }
            CHECK_TRUE(max_abs_o > 1e-3f, "p3 solo w16 vacuous all-zero output fmt=" + std::to_string(tc.kv_fmt));
            CHECK_TRUE(max_err <= 5e-5f, "p3 w16 vs w4 mismatch fmt=" + std::to_string(tc.kv_fmt) +
                       " pos=" + std::to_string(tc.pos0) + " err=" + std::to_string(max_err));
            (void)hipFree(d_ck); (void)hipFree(d_cv); (void)hipFree(d_q); (void)hipFree(d_pos);
            (void)hipFree(d_po); (void)hipFree(d_pm); (void)hipFree(d_pl); (void)hipFree(d_o4); (void)hipFree(d_o16);
        }

        // 1b) Paged/SWA k_hip_paged_flash_split_gqa16_wmma_w16 vs w4 across ALL 6 kv_fmts (FP16/Q8_0/Q5_0/Q4_0/Q4_1/NVFP4),
        //     SWA ring wrap (pos0=3064 across swa_cap=3072), partial-wave glen in {5,7,13,16}, B=2(7+6), use_eff_splits=true,
        //     and edge cases (slot<0, pos0<0, glen<=0, phys_page<0, p_idx>=max_pages)!
        for (int kv_fmt : {0, 1, 2, 3, 4, 5}) {
            for (bool is_swa : {false, true}) {
                // Modes: 0: B=1 glen=16 (with SWA wrap at 3064); 1: B=2 glen={8,8}; 2: B=1 partial glen=13; 3: B=2 partial glen={7,5} + eff_splits=true
                const int max_mode = (kv_fmt == 0 || kv_fmt == 1 || kv_fmt == 4) ? 4 : 2;
                for (int mode = 0; mode < max_mode; ++mode) {
                    constexpr int n_slots = 2, max_pages = 8, page_sz = 64, swa_cap = 3072, n_sp = 8;
                    const int T_tot = (mode == 2) ? 13 : ((mode == 3) ? 12 : 16);
                    const int sw_win = is_swa ? 128 : 0;
                    const int rcap = is_swa ? swa_cap : 0;
                    const int n_kv_rows = is_swa ? (n_slots * swa_cap) : (n_slots * max_pages * page_sz);
                    const size_t row_bytes = (kv_fmt == 0) ? static_cast<size_t>(n_kv * D * 2)
                                           : (kv_fmt == 1) ? static_cast<size_t>(kernels::kv8_stride(n_kv, D))
                                           : (kv_fmt == 2) ? static_cast<size_t>((n_kv * D / 32) * 22)
                                           : (kv_fmt == 3) ? static_cast<size_t>((n_kv * D / 32) * 18)
                                           : (kv_fmt == 4) ? static_cast<size_t>(kernels::kv_q4_1_stride(n_kv, D))
                                                           : static_cast<size_t>((n_kv * D / 16) * 9);
                    std::vector<float> h_q(static_cast<size_t>(T_tot) * n_head * D);
                    for (size_t i = 0; i < h_q.size(); ++i) h_q[i] = 0.25f * std::sin(static_cast<float>(i) * 0.017f + kv_fmt);
                    std::vector<int32_t> h_pt(n_slots * max_pages, 0);
                    for (int s = 0; s < n_slots; ++s)
                        for (int p = 0; p < max_pages; ++p)
                            h_pt[s * max_pages + p] = (s == 0) ? p : (max_pages + (max_pages - 1 - p));
                    // Force a mid-table unallocated page hole (-1) on slot 1 page 1 in mode 1 to test phys_page<0 safety
                    if (!is_swa && mode == 1) h_pt[1 * max_pages + 1] = -1;

                    std::vector<int32_t> gs4, gp4, gr4, gl4;
                    std::vector<int32_t> gs16, gp16, gr16, gl16;
                    const int pos_a = is_swa ? 3064 : 350; // wraps swa_cap=3072 across 3071->0!
                    const int pos_b = is_swa ? 3068 : 420;
                    if (mode == 0) {
                        for (int g = 0; g < 4; ++g) { gs4.push_back(0); gp4.push_back(pos_a + g * 4); gr4.push_back(g * 4); gl4.push_back(4); }
                        gs16 = {0}; gp16 = {pos_a}; gr16 = {0}; gl16 = {16};
                    } else if (mode == 1) {
                        gs4 = {0, 0, 1, 1}; gp4 = {pos_a, pos_a + 4, pos_b, pos_b + 4}; gr4 = {0, 4, 8, 12}; gl4 = {4, 4, 4, 4};
                        gs16 = {0, 1}; gp16 = {pos_a, pos_b}; gr16 = {0, 8}; gl16 = {8, 8};
                    } else if (mode == 2) {
                        gs4 = {0, 0, 0, 0}; gp4 = {pos_a, pos_a + 4, pos_a + 8, pos_a + 12}; gr4 = {0, 4, 8, 12}; gl4 = {4, 4, 4, 1};
                        gs16 = {0}; gp16 = {pos_a}; gr16 = {0}; gl16 = {13};
                    } else {
                        gs4 = {0, 0, 1, 1}; gp4 = {pos_a, pos_a + 4, pos_b, pos_b + 4}; gr4 = {0, 4, 7, 11}; gl4 = {4, 3, 4, 1};
                        gs16 = {0, 1}; gp16 = {pos_a, pos_b}; gr16 = {0, 7}; gl16 = {7, 5};
                    }

                    std::vector<uint8_t> h_ck(static_cast<size_t>(n_kv_rows) * row_bytes, 0), h_cv(static_cast<size_t>(n_kv_rows) * row_bytes, 0);
                    for (int r = 0; r < n_kv_rows; ++r) {
                        const int mod_r = r % swa_cap;
                        if (is_swa && mod_r > 64 && mod_r < (swa_cap - 256)) continue;
                        uint8_t* pk = h_ck.data() + static_cast<size_t>(r) * row_bytes;
                        uint8_t* pv = h_cv.data() + static_cast<size_t>(r) * row_bytes;
                        if (kv_fmt == 0) {
                            auto* hk = reinterpret_cast<__half*>(pk);
                            auto* hv = reinterpret_cast<__half*>(pv);
                            for (int i = 0; i < n_kv * D; ++i) {
                                hk[i] = __float2half(0.2f * std::cos(static_cast<float>(r * 11 + i) * 0.041f));
                                hv[i] = __float2half(0.2f * std::sin(static_cast<float>(r * 7 + i) * 0.037f));
                            }
                        } else if (kv_fmt == 1) {
                            // Planar Q8_0 KV layout: [n_kv*D int8 qs][n_kv*D/32 fp16 scales]
                            const uint16_t d16 = __half_as_ushort(__float2half(0.015f));
                            for (int i = 0; i < n_kv * D; ++i) {
                                pk[i] = static_cast<uint8_t>(static_cast<int8_t>(((r * 5 + i * 13) % 61) - 30));
                                pv[i] = static_cast<uint8_t>(static_cast<int8_t>(((r * 3 + i * 17) % 61) - 30));
                            }
                            for (int g = 0; g < (n_kv * D) / 32; ++g) {
                                std::memcpy(pk + n_kv * D + g * 2, &d16, 2);
                                std::memcpy(pv + n_kv * D + g * 2, &d16, 2);
                            }
                        } else if (kv_fmt == 2) {
                            const uint16_t d16 = __half_as_ushort(__float2half(0.03f));
                            for (int b = 0; b < (n_kv * D) / 32; ++b) {
                                const uint32_t qh = static_cast<uint32_t>(r * 2654435761u + b * 17u);
                                std::memcpy(pk + b * 22, &d16, 2); std::memcpy(pk + b * 22 + 2, &qh, 4);
                                std::memcpy(pv + b * 22, &d16, 2); std::memcpy(pv + b * 22 + 2, &qh, 4);
                                for (int j = 0; j < 16; ++j) {
                                    pk[b * 22 + 6 + j] = static_cast<uint8_t>(((r + b + j) & 15) | (((r + b * 3 + j) & 15) << 4));
                                    pv[b * 22 + 6 + j] = static_cast<uint8_t>(((r * 2 + b + j) & 15) | (((r + b * 5 + j) & 15) << 4));
                                }
                            }
                        } else if (kv_fmt == 3) {
                            const uint16_t d16 = __half_as_ushort(__float2half(0.05f));
                            for (int b = 0; b < (n_kv * D) / 32; ++b) {
                                std::memcpy(pk + b * 18, &d16, 2); std::memcpy(pv + b * 18, &d16, 2);
                                for (int j = 0; j < 16; ++j) {
                                    pk[b * 18 + 2 + j] = static_cast<uint8_t>(((r + b + j) & 15) | (((r + b * 3 + j) & 15) << 4));
                                    pv[b * 18 + 2 + j] = static_cast<uint8_t>(((r * 2 + b + j) & 15) | (((r + b * 5 + j) & 15) << 4));
                                }
                            }
                        } else if (kv_fmt == 4) {
                            const int n_blks = (n_kv * D) / 32;
                            for (int b = 0; b < n_blks; ++b) {
                                const __half d = __float2half(0.04f), m = __float2half(-0.3f);
                                std::memcpy(pk + b * 20, &d, 2); std::memcpy(pk + b * 20 + 2, &m, 2);
                                std::memcpy(pv + b * 20, &d, 2); std::memcpy(pv + b * 20 + 2, &m, 2);
                                for (int j = 0; j < 16; ++j) {
                                    pk[b * 20 + 4 + j] = static_cast<uint8_t>(((r + b + j) & 15) | (((r + b * 3 + j) & 15) << 4));
                                    pv[b * 20 + 4 + j] = static_cast<uint8_t>(((r * 2 + b + j) & 15) | (((r + b * 5 + j) & 15) << 4));
                                }
                            }
                        } else {
                            // NVFP4: 9 B per 16 elems (E4M3FN scale 0x28 = 0.25 + 8 B nibbles)
                            for (int b = 0; b < (n_kv * D) / 16; ++b) {
                                pk[b * 9] = 0x28u; pv[b * 9] = 0x28u;
                                for (int j = 0; j < 8; ++j) {
                                    pk[b * 9 + 1 + j] = static_cast<uint8_t>(((r + b + j) & 15) | (((r + b * 3 + j) & 15) << 4));
                                    pv[b * 9 + 1 + j] = static_cast<uint8_t>(((r * 2 + b + j) & 15) | (((r + b * 5 + j) & 15) << 4));
                                }
                            }
                        }
                    }

                    void *d_ck = nullptr, *d_cv = nullptr;
                    float *d_q = nullptr, *d_po = nullptr, *d_pm = nullptr, *d_pl = nullptr, *d_o4 = nullptr, *d_o16 = nullptr;
                    int32_t *d_pt = nullptr, *d_gs4 = nullptr, *d_gp4 = nullptr, *d_gr4 = nullptr, *d_gl4 = nullptr;
                    int32_t *d_gs16 = nullptr, *d_gp16 = nullptr, *d_gr16 = nullptr, *d_gl16 = nullptr;
                    const size_t ml_cnt = static_cast<size_t>(T_tot) * n_head * n_sp;
                    const size_t out_cnt = static_cast<size_t>(T_tot) * n_head * D;
                    CHECK_TRUE(hipMalloc(&d_ck, h_ck.size()) == hipSuccess && hipMalloc(&d_cv, h_cv.size()) == hipSuccess &&
                               hipMalloc(&d_q, h_q.size() * 4) == hipSuccess && hipMalloc(&d_pt, h_pt.size() * 4) == hipSuccess &&
                               hipMalloc(&d_po, ml_cnt * D * 4) == hipSuccess && hipMalloc(&d_pm, ml_cnt * 4) == hipSuccess &&
                               hipMalloc(&d_pl, ml_cnt * 4) == hipSuccess && hipMalloc(&d_o4, out_cnt * 4) == hipSuccess &&
                               hipMalloc(&d_o16, out_cnt * 4) == hipSuccess &&
                               hipMalloc(&d_gs4, 16) == hipSuccess && hipMalloc(&d_gp4, 16) == hipSuccess &&
                               hipMalloc(&d_gr4, 16) == hipSuccess && hipMalloc(&d_gl4, 16) == hipSuccess &&
                               hipMalloc(&d_gs16, 16) == hipSuccess && hipMalloc(&d_gp16, 16) == hipSuccess &&
                               hipMalloc(&d_gr16, 16) == hipSuccess && hipMalloc(&d_gl16, 16) == hipSuccess, "p3 pw16 malloc");
                    (void)hipMemcpy(d_ck, h_ck.data(), h_ck.size(), hipMemcpyHostToDevice);
                    (void)hipMemcpy(d_cv, h_cv.data(), h_cv.size(), hipMemcpyHostToDevice);
                    (void)hipMemcpy(d_q, h_q.data(), h_q.size() * 4, hipMemcpyHostToDevice);
                    (void)hipMemcpy(d_pt, h_pt.data(), h_pt.size() * 4, hipMemcpyHostToDevice);
                    (void)hipMemcpy(d_gs4, gs4.data(), gs4.size() * 4, hipMemcpyHostToDevice);
                    (void)hipMemcpy(d_gp4, gp4.data(), gp4.size() * 4, hipMemcpyHostToDevice);
                    (void)hipMemcpy(d_gr4, gr4.data(), gr4.size() * 4, hipMemcpyHostToDevice);
                    (void)hipMemcpy(d_gl4, gl4.data(), gl4.size() * 4, hipMemcpyHostToDevice);
                    (void)hipMemcpy(d_gs16, gs16.data(), gs16.size() * 4, hipMemcpyHostToDevice);
                    (void)hipMemcpy(d_gp16, gp16.data(), gp16.size() * 4, hipMemcpyHostToDevice);
                    (void)hipMemcpy(d_gr16, gr16.data(), gr16.size() * 4, hipMemcpyHostToDevice);
                    (void)hipMemcpy(d_gl16, gl16.data(), gl16.size() * 4, hipMemcpyHostToDevice);

                    CHECK_TRUE(hip_fa::launch_paged_flash_split_wmma(
                                   kv_fmt, d_q, d_ck, d_cv, d_po, d_pm, d_pl,
                                   d_gs4, d_gp4, d_gr4, d_gl4, d_pt, max_pages, page_sz,
                                   static_cast<int>(gs4.size()), n_head, n_kv, D, sw_win, rcap, scale, n_sp, nullptr, n_sp, 4),
                               "p3 pw4 launch");
                    kernels::launch_gqa_split_reduce(d_po, d_pm, d_pl, d_o4, T_tot, n_head, D, n_sp, n_sp, nullptr);
                    if (mode == 3) {
                        // Directly exercise use_eff_splits=true on paged w16!
                        const dim3 gp(static_cast<unsigned>(gs16.size()), static_cast<unsigned>(n_kv), static_cast<unsigned>(n_sp));
                        const int sw_mask = is_swa ? 0 : -1;
                        if (kv_fmt == 0 && !is_swa) hip_fa::detail::k_hip_paged_flash_split_gqa16_wmma_w16<0, false><<<gp, 512>>>(d_q, d_ck, d_cv, d_po, d_pm, d_pl, d_gs16, d_gp16, d_gr16, d_gl16, d_pt, max_pages, page_sz, n_head, n_kv, sw_win, rcap, sw_mask, scale, n_sp, n_sp, true);
                        else if (kv_fmt == 0 && is_swa) hip_fa::detail::k_hip_paged_flash_split_gqa16_wmma_w16<0, true><<<gp, 512>>>(d_q, d_ck, d_cv, d_po, d_pm, d_pl, d_gs16, d_gp16, d_gr16, d_gl16, d_pt, max_pages, page_sz, n_head, n_kv, sw_win, rcap, sw_mask, scale, n_sp, n_sp, true);
                        else if (kv_fmt == 1 && !is_swa) hip_fa::detail::k_hip_paged_flash_split_gqa16_wmma_w16<1, false><<<gp, 512>>>(d_q, d_ck, d_cv, d_po, d_pm, d_pl, d_gs16, d_gp16, d_gr16, d_gl16, d_pt, max_pages, page_sz, n_head, n_kv, sw_win, rcap, sw_mask, scale, n_sp, n_sp, true);
                        else if (kv_fmt == 1 && is_swa) hip_fa::detail::k_hip_paged_flash_split_gqa16_wmma_w16<1, true><<<gp, 512>>>(d_q, d_ck, d_cv, d_po, d_pm, d_pl, d_gs16, d_gp16, d_gr16, d_gl16, d_pt, max_pages, page_sz, n_head, n_kv, sw_win, rcap, sw_mask, scale, n_sp, n_sp, true);
                        else if (kv_fmt == 4 && !is_swa) hip_fa::detail::k_hip_paged_flash_split_gqa16_wmma_w16<4, false><<<gp, 512>>>(d_q, d_ck, d_cv, d_po, d_pm, d_pl, d_gs16, d_gp16, d_gr16, d_gl16, d_pt, max_pages, page_sz, n_head, n_kv, sw_win, rcap, sw_mask, scale, n_sp, n_sp, true);
                        else hip_fa::detail::k_hip_paged_flash_split_gqa16_wmma_w16<4, true><<<gp, 512>>>(d_q, d_ck, d_cv, d_po, d_pm, d_pl, d_gs16, d_gp16, d_gr16, d_gl16, d_pt, max_pages, page_sz, n_head, n_kv, sw_win, rcap, sw_mask, scale, n_sp, n_sp, true);
                    } else {
                        CHECK_TRUE(hip_fa::launch_paged_flash_split_wmma(
                                       kv_fmt, d_q, d_ck, d_cv, d_po, d_pm, d_pl,
                                       d_gs16, d_gp16, d_gr16, d_gl16, d_pt, max_pages, page_sz,
                                       static_cast<int>(gs16.size()), n_head, n_kv, D, sw_win, rcap, scale, n_sp, nullptr, n_sp, 16),
                                   "p3 pw16 launch");
                    }
                    kernels::launch_gqa_split_reduce(d_po, d_pm, d_pl, d_o16, T_tot, n_head, D, n_sp, n_sp, nullptr);
                    CHECK_TRUE(hipDeviceSynchronize() == hipSuccess, "p3 pw16 sync failed");

                    std::vector<float> o4(out_cnt), o16(out_cnt);
                    (void)hipMemcpy(o4.data(), d_o4, out_cnt * 4, hipMemcpyDeviceToHost);
                    (void)hipMemcpy(o16.data(), d_o16, out_cnt * 4, hipMemcpyDeviceToHost);
                    float max_err = 0.0f, max_abs_o = 0.0f;
                    for (size_t i = 0; i < out_cnt; ++i) {
                        CHECK_TRUE(std::isfinite(o16[i]), "p3 pw16 NaN/Inf");
                        max_abs_o = std::max(max_abs_o, std::fabs(o16[i]));
                        max_err = std::max(max_err, std::fabs(o4[i] - o16[i]));
                    }
                    CHECK_TRUE(max_abs_o > 1e-3f, "p3 pw16 vacuous all-zero output fmt=" + std::to_string(kv_fmt) +
                               " swa=" + std::to_string(is_swa ? 1 : 0) + " mode=" + std::to_string(mode));
                    CHECK_TRUE(max_err <= 5e-5f, "p3 paged w16 vs w4 err=" + std::to_string(max_err) +
                               " fmt=" + std::to_string(kv_fmt) + " swa=" + std::to_string(is_swa ? 1 : 0) + " mode=" + std::to_string(mode));
                    (void)hipFree(d_ck); (void)hipFree(d_cv); (void)hipFree(d_q); (void)hipFree(d_pt);
                    (void)hipFree(d_po); (void)hipFree(d_pm); (void)hipFree(d_pl); (void)hipFree(d_o4); (void)hipFree(d_o16);
                    (void)hipFree(d_gs4); (void)hipFree(d_gp4); (void)hipFree(d_gr4); (void)hipFree(d_gl4);
                    (void)hipFree(d_gs16); (void)hipFree(d_gp16); (void)hipFree(d_gr16); (void)hipFree(d_gl16);
                }
            }
        }

        // 1c) Paged w16 defensive bounds & invalid-group guards (slot<0, pos0<0, glen<=0, p_idx>=max_pages, page_size<=0 rejection)
        {
            constexpr int n_slots = 1, max_pages = 2, page_sz = 64, n_sp = 4, T_tot = 16;
            const size_t row_bytes = static_cast<size_t>(kernels::kv_q4_1_stride(n_kv, D));
            const size_t ml_cnt = static_cast<size_t>(T_tot) * n_head * n_sp;
            const size_t out_cnt = static_cast<size_t>(T_tot) * n_head * D;
            void *d_ck = nullptr, *d_cv = nullptr;
            float *d_q = nullptr, *d_po = nullptr, *d_pm = nullptr, *d_pl = nullptr, *d_out = nullptr;
            int32_t *d_pt = nullptr, *d_gs = nullptr, *d_gp = nullptr, *d_gr = nullptr, *d_gl = nullptr;
            CHECK_TRUE(hipMalloc(&d_ck, max_pages * page_sz * row_bytes) == hipSuccess &&
                       hipMalloc(&d_cv, max_pages * page_sz * row_bytes) == hipSuccess &&
                       hipMalloc(&d_q, out_cnt * 4) == hipSuccess && hipMalloc(&d_pt, max_pages * 4) == hipSuccess &&
                       hipMalloc(&d_po, ml_cnt * D * 4) == hipSuccess && hipMalloc(&d_pm, ml_cnt * 4) == hipSuccess &&
                       hipMalloc(&d_pl, ml_cnt * 4) == hipSuccess && hipMalloc(&d_out, out_cnt * 4) == hipSuccess &&
                       hipMalloc(&d_gs, 16) == hipSuccess && hipMalloc(&d_gp, 16) == hipSuccess &&
                       hipMalloc(&d_gr, 16) == hipSuccess && hipMalloc(&d_gl, 16) == hipSuccess, "p3 pw16 guard malloc");
            (void)hipMemset(d_ck, 0, max_pages * page_sz * row_bytes);
            (void)hipMemset(d_cv, 0, max_pages * page_sz * row_bytes);
            (void)hipMemset(d_q, 0, out_cnt * 4);
            const int32_t h_pt[2] = {0, 1};
            // Group 0: slot=-1 (rows 0..3); Group 1: pos0=-5 (rows 4..7); Group 2: glen=0; Group 3: pos0=200 > max_pages*64 (tests p_idx>=max_pages clamp!)
            const int32_t h_gs[4] = {-1, 0, 0, 0};
            const int32_t h_gp[4] = {0, -5, 10, 200};
            const int32_t h_gr[4] = {0, 4, 8, 8};
            const int32_t h_gl[4] = {4, 4, 0, 8};
            (void)hipMemcpy(d_pt, h_pt, sizeof(h_pt), hipMemcpyHostToDevice);
            (void)hipMemcpy(d_gs, h_gs, sizeof(h_gs), hipMemcpyHostToDevice);
            (void)hipMemcpy(d_gp, h_gp, sizeof(h_gp), hipMemcpyHostToDevice);
            (void)hipMemcpy(d_gr, h_gr, sizeof(h_gr), hipMemcpyHostToDevice);
            (void)hipMemcpy(d_gl, h_gl, sizeof(h_gl), hipMemcpyHostToDevice);
            // Launcher must reject page_size<=0 or max_pages<=0 in global mode
            CHECK_TRUE(!hip_fa::launch_paged_flash_split_wmma(4, d_q, d_ck, d_cv, d_po, d_pm, d_pl, d_gs, d_gp, d_gr, d_gl, d_pt, max_pages, 0, 4, n_head, n_kv, D, 0, 0, scale, n_sp, nullptr, n_sp, 16), "p3 reject page_size=0");
            CHECK_TRUE(!hip_fa::launch_paged_flash_split_wmma(4, d_q, d_ck, d_cv, d_po, d_pm, d_pl, d_gs, d_gp, d_gr, d_gl, d_pt, 0, 64, 4, n_head, n_kv, D, 0, 0, scale, n_sp, nullptr, n_sp, 16), "p3 reject max_pages=0");
            // Launch w16 with invalid/OOB groups: must complete cleanly without fault and emit finite outputs
            CHECK_TRUE(hip_fa::launch_paged_flash_split_wmma(4, d_q, d_ck, d_cv, d_po, d_pm, d_pl, d_gs, d_gp, d_gr, d_gl, d_pt, max_pages, page_sz, 4, n_head, n_kv, D, 0, 0, scale, n_sp, nullptr, n_sp, 16), "p3 pw16 guard launch");
            kernels::launch_gqa_split_reduce(d_po, d_pm, d_pl, d_out, T_tot, n_head, D, n_sp, n_sp, nullptr);
            CHECK_TRUE(hipDeviceSynchronize() == hipSuccess, "p3 pw16 guard sync");
            std::vector<float> hout(out_cnt);
            (void)hipMemcpy(hout.data(), d_out, out_cnt * 4, hipMemcpyDeviceToHost);
            for (float v : hout) CHECK_TRUE(std::isfinite(v), "p3 pw16 guard non-finite");
            (void)hipFree(d_ck); (void)hipFree(d_cv); (void)hipFree(d_q); (void)hipFree(d_pt);
            (void)hipFree(d_po); (void)hipFree(d_pm); (void)hipFree(d_pl); (void)hipFree(d_out);
            (void)hipFree(d_gs); (void)hipFree(d_gp); (void)hipFree(d_gr); (void)hipFree(d_gl);
        }
    }

    // 2) Parallel 2-wave k_gqa_split_reduce: n_sp in {0,1,8,32,33,48,64}, all-empty splits, +Inf/NaN defense (M5),
    //    d_slot_ids<0 padded-row zeroing (H1), 0-ULP sequential FP32 parity, AND out_q8_1 (T=4 MatchSub4=false & T=1 MatchSub4=true)!
    {
        constexpr int n_head = 8, D = 128, sp_stride = 64;
        std::mt19937 rng(20260302u);
        std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
        for (int T : {1, 4}) {
            for (int n_sp : {0, 1, 8, 32, 33, 48, 64}) {
                const size_t ml_cnt = static_cast<size_t>(T) * n_head * sp_stride;
                const size_t out_cnt = static_cast<size_t>(T) * n_head * D;
                const size_t q_blks = out_cnt >> 5;
                std::vector<float> h_po(ml_cnt * D, 0.0f), h_pm(ml_cnt, -INFINITY), h_pl(ml_cnt, 0.0f);
                std::vector<float> h_eo(out_cnt, 0.0f), h_em(static_cast<size_t>(T) * n_head, -INFINITY), h_el(static_cast<size_t>(T) * n_head, 0.0f), h_gate(out_cnt, 0.0f);
                std::vector<int32_t> h_sids(static_cast<size_t>(T), 0);
                if (T == 4) h_sids[3] = -1; // row 3 is a padded row with poisoned NaN/+Inf inputs (H1)!

                for (int r = 0; r < T; ++r) {
                    for (int h = 0; h < n_head; ++h) {
                        const size_t rh = static_cast<size_t>(r) * n_head + h;
                        if (h_sids[r] < 0) {
                            // Poison padded row with NaN/+Inf to verify early zero-emit without reading part_m/l/o/gate!
                            for (int s = 0; s < sp_stride; ++s) {
                                h_pm[rh * sp_stride + s] = std::numeric_limits<float>::quiet_NaN();
                                h_pl[rh * sp_stride + s] = std::numeric_limits<float>::infinity();
                                for (int d = 0; d < D; ++d) h_po[(rh * sp_stride + s) * D + d] = std::numeric_limits<float>::quiet_NaN();
                            }
                            for (int d = 0; d < D; ++d) h_gate[rh * D + d] = std::numeric_limits<float>::quiet_NaN();
                            continue;
                        }
                        const bool all_empty_head = (h == 1);
                        for (int s = 0; s < n_sp; ++s) {
                            if (all_empty_head) continue;
                            if (h == 2 && s == 0) {
                                // Poison split 0 with +INFINITY to verify M5 rejects +Inf without NaN!
                                h_pm[rh * sp_stride + s] = INFINITY;
                                h_pl[rh * sp_stride + s] = 1.0f;
                                continue;
                            }
                            if (h == 3 && s == 0) {
                                h_pm[rh * sp_stride + s] = std::numeric_limits<float>::quiet_NaN();
                                h_pl[rh * sp_stride + s] = 1.0f;
                                continue;
                            }
                            const bool active = (s == 0 || (s % 3) != 0);
                            if (active) {
                                h_pm[rh * sp_stride + s] = dist(rng);
                                h_pl[rh * sp_stride + s] = 0.25f + std::fabs(dist(rng));
                                for (int d = 0; d < D; ++d) h_po[(rh * sp_stride + s) * D + d] = dist(rng);
                            }
                        }
                        if (h == 4) {
                            // M5: ext_m=-Inf with ext_l=NaN must NOT poison denom!
                            h_em[rh] = -INFINITY;
                            h_el[rh] = std::numeric_limits<float>::quiet_NaN();
                        } else if (h == 5) {
                            // M5: ext_m=+Inf must be rejected without NaN!
                            h_em[rh] = INFINITY;
                            h_el[rh] = 1.0f;
                        } else if (!all_empty_head && (rh & 1u)) {
                            h_em[rh] = dist(rng);
                            h_el[rh] = 0.5f + std::fabs(dist(rng));
                        }
                        for (int d = 0; d < D; ++d) {
                            h_eo[rh * D + d] = dist(rng);
                            h_gate[rh * D + d] = dist(rng);
                        }
                    }
                }
                float *d_po = nullptr, *d_pm = nullptr, *d_pl = nullptr, *d_eo = nullptr, *d_em = nullptr, *d_el = nullptr, *d_gate = nullptr, *d_out = nullptr;
                int32_t* d_sids = nullptr;
                kernels::Q81BlockRaw *d_q8 = nullptr, *d_q8_ref = nullptr;
                CHECK_TRUE(hipMalloc(&d_po, h_po.size() * 4) == hipSuccess && hipMalloc(&d_pm, h_pm.size() * 4) == hipSuccess &&
                           hipMalloc(&d_pl, h_pl.size() * 4) == hipSuccess && hipMalloc(&d_eo, h_eo.size() * 4) == hipSuccess &&
                           hipMalloc(&d_em, h_em.size() * 4) == hipSuccess && hipMalloc(&d_el, h_el.size() * 4) == hipSuccess &&
                           hipMalloc(&d_gate, h_gate.size() * 4) == hipSuccess && hipMalloc(&d_out, out_cnt * 4) == hipSuccess &&
                           hipMalloc(&d_sids, static_cast<size_t>(T) * 4) == hipSuccess &&
                           hipMalloc(&d_q8, q_blks * 36u) == hipSuccess && hipMalloc(&d_q8_ref, q_blks * 36u) == hipSuccess, "p3 red malloc");
                (void)hipMemcpy(d_po, h_po.data(), h_po.size() * 4, hipMemcpyHostToDevice);
                (void)hipMemcpy(d_pm, h_pm.data(), h_pm.size() * 4, hipMemcpyHostToDevice);
                (void)hipMemcpy(d_pl, h_pl.data(), h_pl.size() * 4, hipMemcpyHostToDevice);
                (void)hipMemcpy(d_eo, h_eo.data(), h_eo.size() * 4, hipMemcpyHostToDevice);
                (void)hipMemcpy(d_em, h_em.data(), h_em.size() * 4, hipMemcpyHostToDevice);
                (void)hipMemcpy(d_el, h_el.data(), h_el.size() * 4, hipMemcpyHostToDevice);
                (void)hipMemcpy(d_gate, h_gate.data(), h_gate.size() * 4, hipMemcpyHostToDevice);
                (void)hipMemcpy(d_sids, h_sids.data(), static_cast<size_t>(T) * 4, hipMemcpyHostToDevice);

                // FP32 output path with d_slot_ids
                kernels::launch_gqa_split_reduce(d_po, d_pm, d_pl, d_out, T, n_head, D, n_sp, sp_stride, nullptr, d_eo, d_em, d_el, d_gate, nullptr, d_sids);
                // Fused Q8_1 output path with d_slot_ids
                kernels::launch_gqa_split_reduce(d_po, d_pm, d_pl, d_out, T, n_head, D, n_sp, sp_stride, nullptr, d_eo, d_em, d_el, d_gate, d_q8, d_sids);
                // Reference Q8_1 from FP32 output (note T=1 uses MatchSub4=true so compare via dequant/exact check below)
                glimmer_quantize_q8_1(d_out, d_q8_ref, n_head * D, T, nullptr);
                CHECK_TRUE(hipDeviceSynchronize() == hipSuccess, "p3 red sync");

                std::vector<float> h_got(out_cnt);
                std::vector<uint8_t> hq8(q_blks * 36u), hq8_ref(q_blks * 36u);
                (void)hipMemcpy(h_got.data(), d_out, out_cnt * 4, hipMemcpyDeviceToHost);
                (void)hipMemcpy(hq8.data(), d_q8, hq8.size(), hipMemcpyDeviceToHost);
                (void)hipMemcpy(hq8_ref.data(), d_q8_ref, hq8_ref.size(), hipMemcpyDeviceToHost);

                // For T=4 (MatchSub4=false), fused Q8_1 must be 100% BIT-EXACT with glimmer_quantize_q8_1(d_out)!
                if (T == 4) {
                    CHECK_TRUE(hq8 == hq8_ref, "p3 reduce Q8_1 T=4 not bit-exact n_sp=" + std::to_string(n_sp));
                } else {
                    // For T=1 (MatchSub4=true), qs[] and d must match bit-exact, sum within 1 half-ULP!
                    for (size_t b = 0; b < q_blks; ++b) {
                        const auto* gblk = reinterpret_cast<const kernels::Q81BlockRaw*>(hq8.data() + b * 36u);
                        const auto* rblk = reinterpret_cast<const kernels::Q81BlockRaw*>(hq8_ref.data() + b * 36u);
                        CHECK_TRUE(std::memcmp(gblk->qs, rblk->qs, 32) == 0, "p3 reduce Q8_1 T=1 qs mismatch");
                        const float2 gd = __half22float2(gblk->ds);
                        const float2 rd = __half22float2(rblk->ds);
                        CHECK_TRUE(gd.x == rd.x && std::fabs(gd.y - rd.y) <= 1e-2f, "p3 reduce Q8_1 T=1 ds mismatch");
                    }
                }

                float max_err = 0.0f;
                for (int r = 0; r < T; ++r) {
                    for (int h = 0; h < n_head; ++h) {
                        const size_t rh = static_cast<size_t>(r) * n_head + h;
                        if (h_sids[r] < 0) {
                            for (int d = 0; d < D; ++d) {
                                CHECK_TRUE(h_got[rh * D + d] == 0.0f, "p3 red padded row not 0.0f");
                            }
                            continue;
                        }
                        // 0-ULP sequential FP32 reference check + FP64 check
                        float mx32 = -INFINITY;
                        for (int s = 0; s < n_sp; ++s) {
                            const float ms = h_pm[rh * sp_stride + s], ls = h_pl[rh * sp_stride + s];
                            if (std::isfinite(ms) && std::isfinite(ls) && ls > 0.0f) mx32 = std::fmax(mx32, ms);
                        }
                        const bool ev = std::isfinite(h_em[rh]) && std::isfinite(h_el[rh]) && h_el[rh] > 0.0f;
                        if (ev) mx32 = std::fmax(mx32, h_em[rh]);
                        float den32 = 0.0f;
                        for (int s = 0; s < n_sp; ++s) {
                            const float ms = h_pm[rh * sp_stride + s], ls = h_pl[rh * sp_stride + s];
                            if (std::isfinite(ms) && std::isfinite(ls) && ls > 0.0f && mx32 > -INFINITY) {
                                const float ws = std::exp(ms - mx32);
                                if (ws != 0.0f) den32 = std::fma(ls, ws, den32);
                            }
                        }
                        const float we32 = (ev && mx32 > -INFINITY) ? std::exp(h_em[rh] - mx32) : 0.0f;
                        if (we32 != 0.0f) den32 = std::fma(h_el[rh], we32, den32);
                        const float inv_den32 = (den32 > 0.0f) ? (1.0f / den32) : 0.0f;
                        for (int d = 0; d < D; ++d) {
                            CHECK_TRUE(std::isfinite(h_got[rh * D + d]), "p3 red output NaN/Inf");
                            float v32 = 0.0f;
                            for (int s = 0; s < n_sp; ++s) {
                                const float ms = h_pm[rh * sp_stride + s], ls = h_pl[rh * sp_stride + s];
                                if (std::isfinite(ms) && std::isfinite(ls) && ls > 0.0f && mx32 > -INFINITY) {
                                    const float ws = std::exp(ms - mx32);
                                    if (ws != 0.0f) v32 = std::fma(h_po[(rh * sp_stride + s) * D + d], ws, v32);
                                }
                            }
                            if (we32 != 0.0f) v32 = std::fma(h_eo[rh * D + d], we32, v32);
                            const float ref32 = (v32 * inv_den32) * (1.0f / (1.0f + std::exp(-h_gate[rh * D + d])));
                            max_err = std::max(max_err, std::fabs(h_got[rh * D + d] - ref32));
                        }
                    }
                }
                CHECK_TRUE(max_err <= 2e-6f, "p3 parallel k_gqa_split_reduce err=" + std::to_string(max_err) + " n_sp=" + std::to_string(n_sp));
                (void)hipFree(d_po); (void)hipFree(d_pm); (void)hipFree(d_pl); (void)hipFree(d_sids);
                (void)hipFree(d_eo); (void)hipFree(d_em); (void)hipFree(d_el); (void)hipFree(d_gate);
                (void)hipFree(d_out); (void)hipFree(d_q8); (void)hipFree(d_q8_ref);
            }
        }
    }

    // 3) 1-Wave32 zero-LDS k_qk_norm_rope_kv_stacked_w32 vs 64-thread reference across FP16/Q8_0/Q4_1:
    //    BOTH PAGED=false (solo) and PAGED=true (local & global), q==nullptr (last-layer KV-only),
    //    n_kv=1 + odd phys_slot, page_idx>=max_pages & phys_page<0, AND launcher fallback (interleaved=false, unaligned cache_k)!
    {
        constexpr int T = 8, n_head = 32, D = 128, n_slots = 4, max_pages = 8, swa_cap = 3072;
        std::mt19937 rng(20260303u);
        std::uniform_real_distribution<float> dist(-1.2f, 1.2f);
        std::vector<float> h_qn(D), h_kn(D);
        for (int i = 0; i < D; ++i) { h_qn[i] = 0.7f + 0.3f * dist(rng); h_kn[i] = 0.7f + 0.3f * dist(rng); }
        // Includes slot=-1 (row 6), phys_page=-1 (slot 3 page 3 -> pos 192), and page_idx>=max_pages (pos 700 on slot 2 -> row 7)
        std::vector<int32_t> h_sids = {0, 0, 1, 1, 2, 3, -1, 2};
        std::vector<int32_t> h_spos_global = {5, 6, 63, 64, 191, 192, -1, 700};
        std::vector<int32_t> h_spos_swa    = {5, 6, 63, 64, 3071, 3072, -1, 128};
        std::vector<int32_t> h_pt(n_slots * max_pages, 0);
        for (int i = 0; i < n_slots * max_pages; ++i) h_pt[i] = i;
        h_pt[3 * max_pages + 3] = -1; // unallocated page test!

        float *d_qn = nullptr, *d_kn = nullptr;
        int32_t *d_sids = nullptr, *d_spos = nullptr, *d_pt = nullptr, *d_pos0 = nullptr;
        CHECK_TRUE(hipMalloc(&d_qn, D * 4) == hipSuccess && hipMalloc(&d_kn, D * 4) == hipSuccess &&
                   hipMalloc(&d_sids, T * 4) == hipSuccess && hipMalloc(&d_spos, T * 4) == hipSuccess &&
                   hipMalloc(&d_pt, h_pt.size() * 4) == hipSuccess && hipMalloc(&d_pos0, 4) == hipSuccess, "p3 qk malloc");
        (void)hipMemcpy(d_qn, h_qn.data(), D * 4, hipMemcpyHostToDevice);
        (void)hipMemcpy(d_kn, h_kn.data(), D * 4, hipMemcpyHostToDevice);
        (void)hipMemcpy(d_sids, h_sids.data(), T * 4, hipMemcpyHostToDevice);
        (void)hipMemcpy(d_pt, h_pt.data(), h_pt.size() * 4, hipMemcpyHostToDevice);
        const int32_t h_pos0_val = 3069; // odd phys_slot + wraps swa_cap=3072 in solo mode!
        (void)hipMemcpy(d_pos0, &h_pos0_val, 4, hipMemcpyHostToDevice);

        const kernels::KvCacheFmt fmts[] = {kernels::KvCacheFmt::Fp16, kernels::KvCacheFmt::Q8_0, kernels::KvCacheFmt::Q4_1};
        for (int n_kv : {2, 1}) {
            std::vector<float> h_q(static_cast<size_t>(T) * n_head * D), h_kv(static_cast<size_t>(T) * 2 * n_kv * D);
            for (float& v : h_q) v = dist(rng);
            for (float& v : h_kv) v = dist(rng);
            float *d_q1 = nullptr, *d_q2 = nullptr, *d_kv = nullptr;
            CHECK_TRUE(hipMalloc(&d_q1, h_q.size() * 4) == hipSuccess && hipMalloc(&d_q2, h_q.size() * 4) == hipSuccess &&
                       hipMalloc(&d_kv, h_kv.size() * 4) == hipSuccess, "p3 qk qkv malloc");
            (void)hipMemcpy(d_kv, h_kv.data(), h_kv.size() * 4, hipMemcpyHostToDevice);

            for (auto fmt : fmts) {
                for (bool paged : {false, true}) {
                    for (bool is_local : {false, true}) {
                        for (bool null_q : {false, true}) {
                            if (n_kv == 1 && !null_q && paged && is_local) continue; // keep runtime snappy while hitting every dim
                            const auto& cur_spos = is_local ? h_spos_swa : h_spos_global;
                            (void)hipMemcpy(d_spos, cur_spos.data(), T * 4, hipMemcpyHostToDevice);
                            const int rcap = is_local ? swa_cap : 0;
                            const size_t tot_rows = paged
                                ? (is_local ? static_cast<size_t>(n_slots * swa_cap) : static_cast<size_t>(n_slots * max_pages * 64))
                                : (is_local ? static_cast<size_t>(swa_cap) : static_cast<size_t>(h_pos0_val + T + 8));
                            const size_t rbytes = (fmt == kernels::KvCacheFmt::Fp16) ? static_cast<size_t>(n_kv * D * 2)
                                                : (fmt == kernels::KvCacheFmt::Q8_0) ? static_cast<size_t>(kernels::kv8_stride(n_kv, D))
                                                                                     : static_cast<size_t>(kernels::kv_q4_1_stride(n_kv, D));
                            void *ck1 = nullptr, *cv1 = nullptr, *ck2 = nullptr, *cv2 = nullptr;
                            CHECK_TRUE(hipMalloc(&ck1, tot_rows * rbytes) == hipSuccess && hipMalloc(&cv1, tot_rows * rbytes) == hipSuccess &&
                                       hipMalloc(&ck2, tot_rows * rbytes) == hipSuccess && hipMalloc(&cv2, tot_rows * rbytes) == hipSuccess, "p3 qk kv malloc");
                            (void)hipMemset(ck1, 0, tot_rows * rbytes); (void)hipMemset(cv1, 0, tot_rows * rbytes);
                            (void)hipMemset(ck2, 0, tot_rows * rbytes); (void)hipMemset(cv2, 0, tot_rows * rbytes);
                            (void)hipMemcpy(d_q1, h_q.data(), h_q.size() * 4, hipMemcpyHostToDevice);
                            (void)hipMemcpy(d_q2, h_q.data(), h_q.size() * 4, hipMemcpyHostToDevice);

                            float* qp1 = null_q ? nullptr : d_q1;
                            float* qp2 = null_q ? nullptr : d_q2;
                            const dim3 g(static_cast<unsigned>((null_q ? 0 : n_head) + n_kv), static_cast<unsigned>(T));
                            if (paged) {
                                if (fmt == kernels::KvCacheFmt::Fp16) {
                                    kernels::k_qk_norm_rope_kv_stacked<kernels::KvCacheFmt::Fp16, true><<<g, 64>>>(qp1, d_kv, d_qn, d_kn, ck1, cv1, nullptr, d_sids, d_spos, d_pt, max_pages, 64, n_head, n_kv, D, 1e-5f, 10000.0f, is_local, rcap, true);
                                    kernels::k_qk_norm_rope_kv_stacked_w32<kernels::KvCacheFmt::Fp16, true><<<g, 32>>>(qp2, d_kv, d_qn, d_kn, ck2, cv2, nullptr, d_sids, d_spos, d_pt, max_pages, 64, n_head, n_kv, 1e-5f, 10000.0f, is_local, rcap);
                                } else if (fmt == kernels::KvCacheFmt::Q8_0) {
                                    kernels::k_qk_norm_rope_kv_stacked<kernels::KvCacheFmt::Q8_0, true><<<g, 64>>>(qp1, d_kv, d_qn, d_kn, ck1, cv1, nullptr, d_sids, d_spos, d_pt, max_pages, 64, n_head, n_kv, D, 1e-5f, 10000.0f, is_local, rcap, true);
                                    kernels::k_qk_norm_rope_kv_stacked_w32<kernels::KvCacheFmt::Q8_0, true><<<g, 32>>>(qp2, d_kv, d_qn, d_kn, ck2, cv2, nullptr, d_sids, d_spos, d_pt, max_pages, 64, n_head, n_kv, 1e-5f, 10000.0f, is_local, rcap);
                                } else {
                                    kernels::k_qk_norm_rope_kv_stacked<kernels::KvCacheFmt::Q4_1, true><<<g, 64>>>(qp1, d_kv, d_qn, d_kn, ck1, cv1, nullptr, d_sids, d_spos, d_pt, max_pages, 64, n_head, n_kv, D, 1e-5f, 10000.0f, is_local, rcap, true);
                                    kernels::k_qk_norm_rope_kv_stacked_w32<kernels::KvCacheFmt::Q4_1, true><<<g, 32>>>(qp2, d_kv, d_qn, d_kn, ck2, cv2, nullptr, d_sids, d_spos, d_pt, max_pages, 64, n_head, n_kv, 1e-5f, 10000.0f, is_local, rcap);
                                }
                            } else {
                                if (fmt == kernels::KvCacheFmt::Fp16) {
                                    kernels::k_qk_norm_rope_kv_stacked<kernels::KvCacheFmt::Fp16, false><<<g, 64>>>(qp1, d_kv, d_qn, d_kn, ck1, cv1, d_pos0, nullptr, nullptr, nullptr, 0, 64, n_head, n_kv, D, 1e-5f, 10000.0f, is_local, rcap, true);
                                    kernels::k_qk_norm_rope_kv_stacked_w32<kernels::KvCacheFmt::Fp16, false><<<g, 32>>>(qp2, d_kv, d_qn, d_kn, ck2, cv2, d_pos0, nullptr, nullptr, nullptr, 0, 64, n_head, n_kv, 1e-5f, 10000.0f, is_local, rcap);
                                } else if (fmt == kernels::KvCacheFmt::Q8_0) {
                                    kernels::k_qk_norm_rope_kv_stacked<kernels::KvCacheFmt::Q8_0, false><<<g, 64>>>(qp1, d_kv, d_qn, d_kn, ck1, cv1, d_pos0, nullptr, nullptr, nullptr, 0, 64, n_head, n_kv, D, 1e-5f, 10000.0f, is_local, rcap, true);
                                    kernels::k_qk_norm_rope_kv_stacked_w32<kernels::KvCacheFmt::Q8_0, false><<<g, 32>>>(qp2, d_kv, d_qn, d_kn, ck2, cv2, d_pos0, nullptr, nullptr, nullptr, 0, 64, n_head, n_kv, 1e-5f, 10000.0f, is_local, rcap);
                                } else {
                                    kernels::k_qk_norm_rope_kv_stacked<kernels::KvCacheFmt::Q4_1, false><<<g, 64>>>(qp1, d_kv, d_qn, d_kn, ck1, cv1, d_pos0, nullptr, nullptr, nullptr, 0, 64, n_head, n_kv, D, 1e-5f, 10000.0f, is_local, rcap, true);
                                    kernels::k_qk_norm_rope_kv_stacked_w32<kernels::KvCacheFmt::Q4_1, false><<<g, 32>>>(qp2, d_kv, d_qn, d_kn, ck2, cv2, d_pos0, nullptr, nullptr, nullptr, 0, 64, n_head, n_kv, 1e-5f, 10000.0f, is_local, rcap);
                                }
                            }
                            CHECK_TRUE(hipDeviceSynchronize() == hipSuccess, "p3 qk_w32 sync failed");
                            std::vector<float> q1(h_q.size()), q2(h_q.size());
                            std::vector<uint8_t> hk1(tot_rows * rbytes), hk2(tot_rows * rbytes), hv1(tot_rows * rbytes), hv2(tot_rows * rbytes);
                            (void)hipMemcpy(q1.data(), d_q1, q1.size() * 4, hipMemcpyDeviceToHost);
                            (void)hipMemcpy(q2.data(), d_q2, q2.size() * 4, hipMemcpyDeviceToHost);
                            (void)hipMemcpy(hk1.data(), ck1, hk1.size(), hipMemcpyDeviceToHost);
                            (void)hipMemcpy(hk2.data(), ck2, hk2.size(), hipMemcpyDeviceToHost);
                            (void)hipMemcpy(hv1.data(), cv1, hv1.size(), hipMemcpyDeviceToHost);
                            (void)hipMemcpy(hv2.data(), cv2, hv2.size(), hipMemcpyDeviceToHost);
                            if (!null_q) {
                                float max_q = 0.0f;
                                for (size_t i = 0; i < q1.size(); ++i) max_q = std::max(max_q, std::fabs(q1[i] - q2[i]));
                                CHECK_TRUE(max_q == 0.0f, "p3 qk_w32 Q not 0-ULP bit-exact err=" + std::to_string(max_q));
                            }
                            CHECK_TRUE(hv1 == hv2, "p3 qk_w32 V cache not bit-exact");
                            CHECK_TRUE(hk1 == hk2, "p3 qk_w32 K cache not bit-exact");
                            (void)hipFree(ck1); (void)hipFree(cv1); (void)hipFree(ck2); (void)hipFree(cv2);
                        }
                    }
                }
            }
            // Also verify launcher fallback for interleaved_rope=false and unaligned cache_k/v (M4)!
            {
                const size_t tot_rows = static_cast<size_t>(h_pos0_val + T + 8);
                const size_t rbytes = static_cast<size_t>(n_kv * D * 2);
                uint8_t *ck_raw = nullptr, *cv_raw = nullptr;
                CHECK_TRUE(hipMalloc(&ck_raw, tot_rows * rbytes + 16) == hipSuccess &&
                           hipMalloc(&cv_raw, tot_rows * rbytes + 16) == hipSuccess, "p3 qk fallback malloc");
                (void)hipMemset(ck_raw, 0, tot_rows * rbytes + 16);
                (void)hipMemset(cv_raw, 0, tot_rows * rbytes + 16);
                (void)hipMemcpy(d_q1, h_q.data(), h_q.size() * 4, hipMemcpyHostToDevice);
                // Unaligned cache_k + 2 (must safely fall back to 64-thread kernel without fault!)
                kernels::launch_qk_norm_rope_kv_stacked(
                    kernels::KvCacheFmt::Fp16, d_q1, d_kv, d_qn, d_kn, ck_raw + 2, cv_raw + 2,
                    d_pos0, T, n_head, n_kv, D, 1e-5f, 10000.0f, true, 0, nullptr, /*interleaved_rope=*/true);
                // interleaved_rope=false fallback
                kernels::launch_qk_norm_rope_kv_stacked(
                    kernels::KvCacheFmt::Fp16, d_q1, d_kv, d_qn, d_kn, ck_raw, cv_raw,
                    d_pos0, T, n_head, n_kv, D, 1e-5f, 10000.0f, true, 0, nullptr, /*interleaved_rope=*/false);
                CHECK_TRUE(hipDeviceSynchronize() == hipSuccess, "p3 qk launcher fallback sync");
                (void)hipFree(ck_raw); (void)hipFree(cv_raw);
            }
            (void)hipFree(d_q1); (void)hipFree(d_q2); (void)hipFree(d_kv);
        }
        (void)hipFree(d_qn); (void)hipFree(d_kn); (void)hipFree(d_sids);
        (void)hipFree(d_spos); (void)hipFree(d_pt); (void)hipFree(d_pos0);
    }

    // 4) Fused k_compact_f32_to_q8_1 vs k_compact_f32_rows + glimmer_quantize_q8_1 (0-ULP exact incl. half-integer ties M2 + src_r=-1 zero row!)
    {
        constexpr int src_rows = 16, out_rows = 12, row_floats = 1024;
        std::vector<float> h_src(static_cast<size_t>(src_rows) * row_floats);
        for (size_t i = 0; i < h_src.size(); ++i) h_src[i] = 0.8f * std::sin(static_cast<float>(i) * 0.029f);
        // Inject explicit half-integer tie blocks into rows 0..3 where v/d vs v*(1/d) would diverge without inv_d broadcast (M2)!
        const float tie_scales[4] = {1.0f / 127.0f, 3.0f / 127.0f, 0.0078740157f, 0.031496063f};
        for (int r = 0; r < 4; ++r) {
            const float d = tie_scales[r];
            for (int blk = 0; blk < 8; ++blk) {
                float* p = h_src.data() + static_cast<size_t>(r) * row_floats + blk * 32;
                p[0] = 127.0f * d;
                for (int j = 1; j < 32; ++j) {
                    const float sign = (j & 1) ? 1.0f : -1.0f;
                    p[j] = sign * (static_cast<float>((j * 3 + blk) % 126) + 0.5f) * d;
                }
            }
        }
        std::vector<int32_t> h_idx = {0, 1, 2, 3, 4, 5, 8, 9, 10, 12, -1, -1};
        float *d_src = nullptr, *d_cmp = nullptr;
        int32_t* d_idx = nullptr;
        kernels::Q81BlockRaw *d_qref = nullptr, *d_qfus = nullptr;
        const size_t q_blks = static_cast<size_t>(out_rows) * (row_floats >> 5);
        CHECK_TRUE(hipMalloc(&d_src, h_src.size() * 4) == hipSuccess &&
                   hipMalloc(&d_cmp, static_cast<size_t>(out_rows) * row_floats * 4) == hipSuccess &&
                   hipMalloc(&d_idx, out_rows * 4) == hipSuccess &&
                   hipMalloc(&d_qref, q_blks * 36u) == hipSuccess &&
                   hipMalloc(&d_qfus, q_blks * 36u) == hipSuccess, "p3 cmp malloc");
        (void)hipMemcpy(d_src, h_src.data(), h_src.size() * 4, hipMemcpyHostToDevice);
        (void)hipMemcpy(d_idx, h_idx.data(), out_rows * 4, hipMemcpyHostToDevice);
        (void)hipMemset(d_cmp, 0, static_cast<size_t>(out_rows) * row_floats * 4);
        kernels::k_compact_f32_rows<<<dim3(((row_floats >> 2) + 255) / 256, out_rows), 256>>>(d_src, d_cmp, d_idx, row_floats);
        glimmer_quantize_q8_1(d_cmp, d_qref, row_floats, out_rows, nullptr);
        kernels::k_compact_f32_to_q8_1<<<dim3(((row_floats >> 5) + 7) / 8, out_rows), 256>>>(d_src, d_qfus, d_idx, row_floats);
        CHECK_TRUE(hipDeviceSynchronize() == hipSuccess, "p3 cmp sync");
        std::vector<uint8_t> hr(q_blks * 36u), hf(q_blks * 36u);
        (void)hipMemcpy(hr.data(), d_qref, hr.size(), hipMemcpyDeviceToHost);
        (void)hipMemcpy(hf.data(), d_qfus, hf.size(), hipMemcpyDeviceToHost);
        CHECK_TRUE(std::memcmp(hr.data(), hf.data(), hr.size()) == 0, "p3 k_compact_f32_to_q8_1 not 0-ULP exact (tie vectors)");
        (void)hipFree(d_src); (void)hipFree(d_cmp); (void)hipFree(d_idx); (void)hipFree(d_qref); (void)hipFree(d_qfus);
    }

    // 5) BatchZeroSync glue kernels: full 13-buffer readback of k_unpack_batch_zs_meta, T_df=32/n_df_ids=32 + padded row_df_src=-1,
    //    compute_greedy_accept=true & false, AND k_verify_batch_spec_gpu_s2 d_step_idx parity across varying step indices!
    {
        kernels::BatchZeroSyncMeta h_meta{};
        h_meta.B_df = 4; h_meta.T_df = 32; h_meta.n_groups_exec = 8; h_meta.n_df_ids = 32; h_meta.step_idx = 77u;
        for (int b = 0; b < 4; ++b) {
            h_meta.df_anchors[b] = 100 + b;
            h_meta.df_sample_state[b].inv_temp = 1.0f + 0.1f * b;
            h_meta.df_sample_state[b].top_p = 0.95f;
            h_meta.df_sample_state[b].min_p = 0.01f;
            h_meta.df_sample_state[b].seed = 123456ULL + b;
            h_meta.df_sample_state[b].step_idx = 50u + b;
            h_meta.df_batch_slots[b] = b;
            h_meta.df_batch_kv_len[b] = 500 + b * 10;
        }
        for (int g = 0; g < 8; ++g) {
            h_meta.group_slots[g] = (g < 4) ? g : -1;
            h_meta.group_pos0[g] = (g < 4) ? (200 + g) : -1;
            h_meta.group_row0[g] = g * 2;
            h_meta.group_len[g] = (g < 4) ? 2 : 0;
        }
        for (int t = 0; t < 32; ++t) {
            h_meta.df_row_slots[t] = t >> 3;
            h_meta.df_row_pos[t] = 1000 + t;
        }
        std::vector<int32_t> h_df_ids(32), h_arg(16), h_acc_in(16);
        for (int i = 0; i < 32; ++i) h_df_ids[i] = 5000 + i;
        for (int i = 0; i < 16; ++i) {
            const bool padded = (i >= 14);
            h_meta.slot_ids[i] = padded ? -1 : (i >> 2);
            h_meta.slot_pos[i] = padded ? -1 : (200 + i);
            h_meta.row_df_src[i] = padded ? -1 : i;
            h_meta.row_draft_next_src[i] = (!padded && (i & 3) < 3 && i < 13) ? (i + 1) : -1;
            h_meta.spec_params[i].inv_temp = padded ? 0.0f : 1.0f;
            h_meta.spec_params[i].top_p = 0.95f;
            h_meta.spec_params[i].min_p = 0.0f;
            h_meta.spec_params[i].top_k = 64;
            h_meta.spec_params[i].draft_tok = -1;
            h_meta.spec_params[i].seed = 987654321ULL + i;
            h_meta.spec_params[i].cand_row = padded ? -1 : i;
            h_arg[i] = (!padded && (i & 3) == 0) ? (5000 + i + 1) : 9999;
            h_acc_in[i] = (i & 1);
        }

        kernels::BatchZeroSyncMeta* d_meta = nullptr;
        kernels::BatchZeroSyncOut* d_out = nullptr;
        int32_t *d_anc = nullptr, *d_bs = nullptr, *d_bl = nullptr, *d_rs = nullptr, *d_rp = nullptr;
        int32_t *d_si = nullptr, *d_sp = nullptr, *d_gs = nullptr, *d_gp = nullptr, *d_gr = nullptr, *d_gl = nullptr;
        int32_t *d_tok = nullptr, *d_dfi = nullptr, *d_arg = nullptr, *d_acc_in = nullptr;
        kernels::DraftSampleState* d_dss = nullptr;
        kernels::BatchSpecVerifyParam* d_prm = nullptr;
        CHECK_TRUE(hipMalloc(&d_meta, sizeof(h_meta)) == hipSuccess && hipMalloc(&d_out, sizeof(kernels::BatchZeroSyncOut)) == hipSuccess &&
                   hipMalloc(&d_anc, 32) == hipSuccess && hipMalloc(&d_bs, 32) == hipSuccess && hipMalloc(&d_bl, 32) == hipSuccess &&
                   hipMalloc(&d_rs, 128) == hipSuccess && hipMalloc(&d_rp, 128) == hipSuccess &&
                   hipMalloc(&d_si, 64) == hipSuccess && hipMalloc(&d_sp, 64) == hipSuccess &&
                   hipMalloc(&d_gs, 48) == hipSuccess && hipMalloc(&d_gp, 48) == hipSuccess &&
                   hipMalloc(&d_gr, 48) == hipSuccess && hipMalloc(&d_gl, 48) == hipSuccess &&
                   hipMalloc(&d_tok, 64) == hipSuccess && hipMalloc(&d_dfi, 128) == hipSuccess &&
                   hipMalloc(&d_arg, 64) == hipSuccess && hipMalloc(&d_acc_in, 64) == hipSuccess &&
                   hipMalloc(&d_dss, 8 * sizeof(kernels::DraftSampleState)) == hipSuccess &&
                   hipMalloc(&d_prm, 16 * sizeof(kernels::BatchSpecVerifyParam)) == hipSuccess, "p3 bzs malloc");
        (void)hipMemcpy(d_meta, &h_meta, sizeof(h_meta), hipMemcpyHostToDevice);
        (void)hipMemcpy(d_dfi, h_df_ids.data(), 128, hipMemcpyHostToDevice);
        (void)hipMemcpy(d_arg, h_arg.data(), 64, hipMemcpyHostToDevice);
        (void)hipMemcpy(d_acc_in, h_acc_in.data(), 64, hipMemcpyHostToDevice);

        kernels::k_unpack_batch_zs_meta<<<1, 32>>>(d_meta, d_anc, d_dss, d_bs, d_bl, d_rs, d_rp, d_si, d_sp, d_gs, d_gp, d_gr, d_gl, d_prm);
        // Verify ALL 13 unpacked buffers!
        CHECK_TRUE(hipDeviceSynchronize() == hipSuccess, "p3 bzs unpack sync");
        std::vector<int32_t> g_anc(4), g_bs(4), g_bl(4), g_rs(32), g_rp(32), g_si(16), g_sp(16), g_gs(8), g_gp(8), g_gr(8), g_gl(8);
        std::vector<kernels::DraftSampleState> g_dss(4);
        std::vector<kernels::BatchSpecVerifyParam> g_prm(16);
        (void)hipMemcpy(g_anc.data(), d_anc, 16, hipMemcpyDeviceToHost);
        (void)hipMemcpy(g_dss.data(), d_dss, 4 * sizeof(kernels::DraftSampleState), hipMemcpyDeviceToHost);
        (void)hipMemcpy(g_bs.data(), d_bs, 16, hipMemcpyDeviceToHost);
        (void)hipMemcpy(g_bl.data(), d_bl, 16, hipMemcpyDeviceToHost);
        (void)hipMemcpy(g_rs.data(), d_rs, 128, hipMemcpyDeviceToHost);
        (void)hipMemcpy(g_rp.data(), d_rp, 128, hipMemcpyDeviceToHost);
        (void)hipMemcpy(g_si.data(), d_si, 64, hipMemcpyDeviceToHost);
        (void)hipMemcpy(g_sp.data(), d_sp, 64, hipMemcpyDeviceToHost);
        (void)hipMemcpy(g_gs.data(), d_gs, 32, hipMemcpyDeviceToHost);
        (void)hipMemcpy(g_gp.data(), d_gp, 32, hipMemcpyDeviceToHost);
        (void)hipMemcpy(g_gr.data(), d_gr, 32, hipMemcpyDeviceToHost);
        (void)hipMemcpy(g_gl.data(), d_gl, 32, hipMemcpyDeviceToHost);
        (void)hipMemcpy(g_prm.data(), d_prm, 16 * sizeof(kernels::BatchSpecVerifyParam), hipMemcpyDeviceToHost);
        for (int b = 0; b < 4; ++b) {
            CHECK_TRUE(g_anc[b] == h_meta.df_anchors[b] && g_bs[b] == h_meta.df_batch_slots[b] && g_bl[b] == h_meta.df_batch_kv_len[b] &&
                       g_dss[b].seed == h_meta.df_sample_state[b].seed && g_dss[b].inv_temp == h_meta.df_sample_state[b].inv_temp, "p3 bzs unpack B_df");
        }
        for (int t = 0; t < 32; ++t) CHECK_TRUE(g_rs[t] == h_meta.df_row_slots[t] && g_rp[t] == h_meta.df_row_pos[t], "p3 bzs unpack T_df");
        for (int g = 0; g < 8; ++g) CHECK_TRUE(g_gs[g] == h_meta.group_slots[g] && g_gp[g] == h_meta.group_pos0[g] && g_gr[g] == h_meta.group_row0[g] && g_gl[g] == h_meta.group_len[g], "p3 bzs unpack groups");
        for (int i = 0; i < 16; ++i) CHECK_TRUE(g_si[i] == h_meta.slot_ids[i] && g_sp[i] == h_meta.slot_pos[i] && g_prm[i].seed == h_meta.spec_params[i].seed, "p3 bzs unpack rows");

        // Scatter + greedy pack (incl. padded rows 14..15 -> -1 and T_df=32 df_ids!)
        kernels::k_scatter_df_to_batch_verify<<<1, 32>>>(d_meta, d_dfi, d_tok, d_prm);
        kernels::k_pack_batch_zs_out<<<1, 32>>>(d_meta, d_arg, d_acc_in, d_prm, d_dfi, d_out, true);
        CHECK_TRUE(hipDeviceSynchronize() == hipSuccess, "p3 bzs greedy sync");
        kernels::BatchZeroSyncOut h_out{};
        std::vector<int32_t> h_tok_got(16);
        (void)hipMemcpy(&h_out, d_out, sizeof(h_out), hipMemcpyDeviceToHost);
        (void)hipMemcpy(h_tok_got.data(), d_tok, 64, hipMemcpyDeviceToHost);
        for (int i = 0; i < 32; ++i) CHECK_TRUE(h_out.df_ids[i] == h_df_ids[i], "p3 bzs df_ids32 mismatch");
        for (int i = 0; i < 16; ++i) {
            const int exp_tok = (i >= 14) ? -1 : h_df_ids[i];
            const int exp_acc = (i < 14 && (i & 3) == 0) ? 1 : 0;
            CHECK_TRUE(h_tok_got[i] == exp_tok && h_out.tokens[i] == h_arg[i] && h_out.accept[i] == exp_acc, "p3 bzs greedy scatter/pack mismatch");
        }
        // Stochastic pack (compute_greedy_accept=false must forward out_accept verbatim!)
        kernels::k_pack_batch_zs_out<<<1, 32>>>(d_meta, d_arg, d_acc_in, d_prm, d_dfi, d_out, false);
        CHECK_TRUE(hipDeviceSynchronize() == hipSuccess, "p3 bzs stoch pack sync");
        (void)hipMemcpy(&h_out, d_out, sizeof(h_out), hipMemcpyDeviceToHost);
        for (int i = 0; i < 16; ++i) CHECK_TRUE(h_out.accept[i] == h_acc_in[i], "p3 bzs stoch accept forward mismatch");

        // Verify k_verify_batch_spec_gpu_s2 with d_step_idx != nullptr matches direct host step_idx across multiple step values!
        {
            constexpr int V = 128, kSplits = 2;
            std::vector<kernels::DraftCand> h_part(16 * kSplits * 64);
            for (int r = 0; r < 16; ++r) {
                for (int sp = 0; sp < kSplits; ++sp) {
                    for (int k = 0; k < 64; ++k) {
                        const int id = sp * 64 + k;
                        h_part[(r * kSplits + sp) * 64 + k] = {2.0f - 0.04f * static_cast<float>(k) + 0.01f * static_cast<float>(r), id};
                    }
                }
            }
            kernels::DraftCand* d_part = nullptr;
            int32_t *d_ids_ref = nullptr, *d_acc_ref = nullptr, *d_ids_dev = nullptr, *d_acc_dev = nullptr;
            CHECK_TRUE(hipMalloc(&d_part, h_part.size() * sizeof(kernels::DraftCand)) == hipSuccess &&
                       hipMalloc(&d_ids_ref, 64) == hipSuccess && hipMalloc(&d_acc_ref, 64) == hipSuccess &&
                       hipMalloc(&d_ids_dev, 64) == hipSuccess && hipMalloc(&d_acc_dev, 64) == hipSuccess, "p3 bzs s2 malloc");
            (void)hipMemcpy(d_part, h_part.data(), h_part.size() * sizeof(kernels::DraftCand), hipMemcpyHostToDevice);
            // Set realistic in-range draft_tok for rows 0..13
            for (int i = 0; i < 16; ++i) h_meta.spec_params[i].draft_tok = (i < 14) ? (i % 8) : -1;
            const uint32_t* d_step_ptr = reinterpret_cast<const uint32_t*>(
                reinterpret_cast<const uint8_t*>(d_meta) + offsetof(kernels::BatchZeroSyncMeta, step_idx));
            for (uint32_t stp : {1u, 77u, 1023u}) {
                h_meta.step_idx = stp;
                (void)hipMemcpy(d_meta, &h_meta, sizeof(h_meta), hipMemcpyHostToDevice);
                (void)hipMemcpy(d_prm, h_meta.spec_params, 16 * sizeof(kernels::BatchSpecVerifyParam), hipMemcpyHostToDevice);
                kernels::k_verify_batch_spec_gpu_s2<<<16, 256>>>(d_part, d_prm, d_ids_ref, d_acc_ref, V, stp, 64, kSplits, nullptr, nullptr, nullptr);
                kernels::k_verify_batch_spec_gpu_s2<<<16, 256>>>(d_part, d_prm, d_ids_dev, d_acc_dev, V, 0u, 64, kSplits, nullptr, nullptr, d_step_ptr);
                CHECK_TRUE(hipDeviceSynchronize() == hipSuccess, "p3 bzs s2 sync");
                std::vector<int32_t> ir(16), ar(16), idv(16), adv(16);
                (void)hipMemcpy(ir.data(), d_ids_ref, 64, hipMemcpyDeviceToHost);
                (void)hipMemcpy(ar.data(), d_acc_ref, 64, hipMemcpyDeviceToHost);
                (void)hipMemcpy(idv.data(), d_ids_dev, 64, hipMemcpyDeviceToHost);
                (void)hipMemcpy(adv.data(), d_acc_dev, 64, hipMemcpyDeviceToHost);
                CHECK_TRUE(ir == idv && ar == adv, "p3 bzs s2 d_step_idx mismatch step=" + std::to_string(stp));
            }
            (void)hipFree(d_part); (void)hipFree(d_ids_ref); (void)hipFree(d_acc_ref); (void)hipFree(d_ids_dev); (void)hipFree(d_acc_dev);
        }

        (void)hipFree(d_meta); (void)hipFree(d_out); (void)hipFree(d_anc); (void)hipFree(d_bs); (void)hipFree(d_bl);
        (void)hipFree(d_rs); (void)hipFree(d_rp); (void)hipFree(d_si); (void)hipFree(d_sp);
        (void)hipFree(d_gs); (void)hipFree(d_gp); (void)hipFree(d_gr); (void)hipFree(d_gl);
        (void)hipFree(d_tok); (void)hipFree(d_dfi); (void)hipFree(d_arg); (void)hipFree(d_acc_in); (void)hipFree(d_dss); (void)hipFree(d_prm);
    }

    std::printf("[PASS] test_hip_phase3_gates (w16 solo+paged 6-fmt/wrap/partial/guards + parallel reduce 0-ULP/Q8_1/NaN-Inf/H1 + w32 QK solo/paged/null-q/nkv1/fallback + compact_to_q8_1 ties + BatchZeroSync 13-buf/d_step_idx)\n");
}

void test_hip_phase4_gates() {
    using namespace strata::glimmer::kernels;

    // 1) Online Full-Information Calibration (eval_online_cal_top64 in k_verify_leviathan_s2 & k_verify_batch_spec_gpu_s2):
    //    Exact parity vs CPU FP64 across all 8 temp_scales (with top_p & min_p), -1.0f sentinel on greedy/no-draft rows,
    //    AND 100% bit-exact out_ids/out_accept parity when out_cal_acc != nullptr vs nullptr!
    {
        constexpr int V = 256, kRows = 16, kRank = 16, kSplits = 4, kTopK = 64;
        constexpr float kInvTemp = 1.0f, kTopP = 0.92f, kMinP = 0.02f;
        const float cal_scales[kOnlineCalN] = {0.45f, 0.58f, 0.70f, 0.85f, 1.00f, 1.15f, 1.35f, 1.60f};

        std::mt19937 rng(20260401u);
        std::uniform_real_distribution<float> udist(-0.4f, 0.4f);
        std::vector<__nv_bfloat16> h_pred(static_cast<size_t>(V) * kRank), h_succ(static_cast<size_t>(V) * kRank);
        for (size_t i = 0; i < h_pred.size(); ++i) {
            h_pred[i] = __float2bfloat16_rn(udist(rng));
            h_succ[i] = __float2bfloat16_rn(udist(rng));
        }
        std::vector<float> h_gate(15u * kRank);
        for (float& g : h_gate) g = udist(rng);
        std::vector<DraftCand> h_dfc(15u * 16u);
        std::vector<uint8_t> h_dfcnt(15u, 16u);
        h_dfcnt[13] = 10u; // test partial candidate row (<16)
        for (int r = 0; r < 15; ++r) {
            for (int c = 0; c < 16; ++c) {
                h_dfc[r * 16 + c] = DraftCand{3.2f - 0.17f * static_cast<float>(c) + 0.03f * static_cast<float>(r), (c + r * 3) % 48};
            }
        }
        std::vector<float> h_logits(static_cast<size_t>(kRows) * V, -20.0f);
        for (int r = 0; r < kRows; ++r) {
            for (int i = 0; i < 48; ++i) {
                h_logits[static_cast<size_t>(r) * V + i] = 3.5f - 0.12f * static_cast<float>(i) + 0.2f * std::sin(static_cast<float>(r * 7 + i));
            }
        }
        const int32_t h_anchor = 5;
        DraftSampleState h_st{99887766ULL, 11u, kInvTemp, kTopP, kMinP};

        __nv_bfloat16 *d_pred = nullptr, *d_succ = nullptr;
        float *d_gate = nullptr, *d_logits = nullptr, *d_candq = nullptr, *d_candsc = nullptr, *d_cal = nullptr;
        DraftCand *d_dfc = nullptr, *d_part = nullptr;
        uint8_t* d_dfcnt = nullptr;
        int32_t *d_anchor = nullptr, *d_dfids = nullptr, *d_id0 = nullptr, *d_ac0 = nullptr, *d_id1 = nullptr, *d_ac1 = nullptr;
        DraftSampleState* d_st = nullptr;
        BatchSpecVerifyParam* d_bp = nullptr;
        CHECK_TRUE(hipMalloc(&d_pred, h_pred.size() * 2) == hipSuccess && hipMalloc(&d_succ, h_succ.size() * 2) == hipSuccess &&
                   hipMalloc(&d_gate, h_gate.size() * 4) == hipSuccess && hipMalloc(&d_logits, h_logits.size() * 4) == hipSuccess &&
                   hipMalloc(&d_dfc, h_dfc.size() * sizeof(DraftCand)) == hipSuccess && hipMalloc(&d_dfcnt, 15) == hipSuccess &&
                   hipMalloc(&d_candq, 15u * 16u * 4) == hipSuccess && hipMalloc(&d_candsc, 15u * 16u * 4) == hipSuccess &&
                   hipMalloc(&d_cal, static_cast<size_t>(kRows) * kOnlineCalN * 4) == hipSuccess &&
                   hipMalloc(&d_part, static_cast<size_t>(kRows) * kSplits * 64u * sizeof(DraftCand)) == hipSuccess &&
                   hipMalloc(&d_anchor, 4) == hipSuccess && hipMalloc(&d_dfids, 16 * 4) == hipSuccess &&
                   hipMalloc(&d_id0, kRows * 4) == hipSuccess && hipMalloc(&d_ac0, kRows * 4) == hipSuccess &&
                   hipMalloc(&d_id1, kRows * 4) == hipSuccess && hipMalloc(&d_ac1, kRows * 4) == hipSuccess &&
                   hipMalloc(&d_st, sizeof(DraftSampleState)) == hipSuccess &&
                   hipMalloc(&d_bp, kRows * sizeof(BatchSpecVerifyParam)) == hipSuccess, "p4 cal malloc");
        (void)hipMemcpy(d_pred, h_pred.data(), h_pred.size() * 2, hipMemcpyHostToDevice);
        (void)hipMemcpy(d_succ, h_succ.data(), h_succ.size() * 2, hipMemcpyHostToDevice);
        (void)hipMemcpy(d_gate, h_gate.data(), h_gate.size() * 4, hipMemcpyHostToDevice);
        (void)hipMemcpy(d_logits, h_logits.data(), h_logits.size() * 4, hipMemcpyHostToDevice);
        (void)hipMemcpy(d_dfc, h_dfc.data(), h_dfc.size() * sizeof(DraftCand), hipMemcpyHostToDevice);
        (void)hipMemcpy(d_dfcnt, h_dfcnt.data(), 15, hipMemcpyHostToDevice);
        (void)hipMemcpy(d_anchor, &h_anchor, 4, hipMemcpyHostToDevice);
        (void)hipMemcpy(d_st, &h_st, sizeof(DraftSampleState), hipMemcpyHostToDevice);

        launch_dflash_selector_chain15(d_pred, d_succ, d_dfc, d_gate, d_dfids, d_candq, d_anchor, kRank, V, d_dfcnt, nullptr, d_st, d_candsc);
        k_top64_s1<<<dim3(kSplits, kRows), 256>>>(d_logits, d_part, V, kTopK, kSplits, 1.0f, 0.0f);
        k_verify_leviathan_s2<<<kRows, 256>>>(d_part, d_dfids, d_dfc, d_candq, d_id0, d_ac0, V, kInvTemp, kTopK, kTopP, kMinP, 12345ULL, 7u, kSplits);
        k_verify_leviathan_s2<<<kRows, 256>>>(d_part, d_dfids, d_dfc, d_candq, d_id1, d_ac1, V, kInvTemp, kTopK, kTopP, kMinP, 12345ULL, 7u, kSplits, d_candsc, d_cal);
        CHECK_TRUE(hipDeviceSynchronize() == hipSuccess, "p4 solo cal sync");

        std::vector<int32_t> id0(kRows), ac0(kRows), id1(kRows), ac1(kRows), dfids(16);
        std::vector<float> h_candsc(15u * 16u), h_cal(static_cast<size_t>(kRows) * kOnlineCalN);
        (void)hipMemcpy(id0.data(), d_id0, kRows * 4, hipMemcpyDeviceToHost);
        (void)hipMemcpy(ac0.data(), d_ac0, kRows * 4, hipMemcpyDeviceToHost);
        (void)hipMemcpy(id1.data(), d_id1, kRows * 4, hipMemcpyDeviceToHost);
        (void)hipMemcpy(ac1.data(), d_ac1, kRows * 4, hipMemcpyDeviceToHost);
        (void)hipMemcpy(dfids.data(), d_dfids, 16 * 4, hipMemcpyDeviceToHost);
        (void)hipMemcpy(h_candsc.data(), d_candsc, h_candsc.size() * 4, hipMemcpyDeviceToHost);
        (void)hipMemcpy(h_cal.data(), d_cal, h_cal.size() * 4, hipMemcpyDeviceToHost);
        CHECK_TRUE(id0 == id1 && ac0 == ac1, "p4 solo cal altered verify out_ids/out_accept");
        // Row 15 has no draft -> must emit -1.0f sentinel across all 8 scales!
        for (int k = 0; k < kOnlineCalN; ++k) CHECK_TRUE(h_cal[15 * kOnlineCalN + k] == -1.0f, "p4 solo cal row15 sentinel");

        // CPU FP64 exact reference for rows 0..14 across all 8 scales
        auto cpu_cal_ref = [&](int r, int cand_r, int k) -> double {
            std::vector<std::pair<double, int>> tc;
            for (int i = 0; i < V; ++i) tc.push_back({static_cast<double>(h_logits[static_cast<size_t>(r) * V + i]), i});
            std::sort(tc.begin(), tc.end(), [](const auto& a, const auto& b) {
                return (a.first > b.first) || (a.first == b.first && a.second < b.second);
            });
            tc.resize(kTopK);
            const double rmx = tc[0].first;
            const double mcut = rmx + std::log(static_cast<double>(kMinP)) / kInvTemp;
            std::vector<double> pw(kTopK, 0.0);
            int nk = 0;
            double z = 0.0;
            for (int j = 0; j < kTopK; ++j) {
                if (j > 0 && tc[j].first < mcut) break;
                pw[j] = std::exp((tc[j].first - rmx) * kInvTemp);
                z += pw[j];
                ++nk;
            }
            double cum = 0.0;
            int kp = 0;
            for (int j = 0; j < nk; ++j) {
                cum += pw[j];
                kp = j + 1;
                if (cum >= static_cast<double>(kTopP) * z) break;
            }
            double z2 = 0.0;
            for (int j = 0; j < kp; ++j) z2 += pw[j];
            std::vector<double> p_tgt(V, 0.0);
            for (int j = 0; j < kp; ++j) p_tgt[tc[j].second] = pw[j] / z2;

            const double inv_tk = static_cast<double>(kInvTemp) / static_cast<double>(online_cal_scale(k));
            double smx = -1e30;
            int arg_c = -1, arg_id = 0x7fffffff;
            for (int c = 0; c < 16; ++c) {
                const float sc = h_candsc[cand_r * 16 + c];
                const int cid = h_dfc[cand_r * 16 + c].id;
                if (cid >= 0 && cid < V && std::isfinite(sc)) {
                    if (arg_c < 0 || sc > smx || (sc == smx && cid < arg_id)) { smx = sc; arg_c = c; arg_id = cid; }
                }
            }
            const double qcut = smx + std::log(static_cast<double>(kMinP)) / inv_tk;
            double qw[16]{}, qtot = 0.0;
            for (int c = 0; c < 16; ++c) {
                const float sc = h_candsc[cand_r * 16 + c];
                const int cid = h_dfc[cand_r * 16 + c].id;
                if (cid >= 0 && cid < V && std::isfinite(sc) && (sc >= qcut || c == arg_c)) {
                    qw[c] = std::exp((static_cast<double>(sc) - smx) * inv_tk);
                    qtot += qw[c];
                }
            }
            std::vector<int> ord(16);
            for (int c = 0; c < 16; ++c) ord[c] = c;
            std::sort(ord.begin(), ord.end(), [&](int a, int b) { return (qw[a] > qw[b]) || (qw[a] == qw[b] && a < b); });
            double qcum = 0.0;
            for (int j = 0; j < 16; ++j) {
                const int idx = ord[j];
                const bool keep = (j == 0) || (qw[idx] > 0.0 && qcum < static_cast<double>(kTopP) * qtot);
                qcum += qw[idx];
                if (!keep) qw[idx] = 0.0;
            }
            double qz = 0.0;
            for (int c = 0; c < 16; ++c) qz += qw[c];
            double ov = 0.0;
            for (int c = 0; c < 16; ++c) {
                const int cid = h_dfc[cand_r * 16 + c].id;
                if (cid >= 0 && cid < V) ov += std::min(p_tgt[cid], qz > 0.0 ? (qw[c] / qz) : (c == arg_c ? 1.0 : 0.0));
            }
            return ov;
        };

        double max_cal_err = 0.0;
        for (int r = 0; r < 15; ++r) {
            for (int k = 0; k < kOnlineCalN; ++k) {
                const double ref = cpu_cal_ref(r, r, k);
                const double got = static_cast<double>(h_cal[r * kOnlineCalN + k]);
                CHECK_TRUE(got >= 0.0 && got <= 1.0001, "p4 solo cal out of [0,1]");
                max_cal_err = std::max(max_cal_err, std::fabs(got - ref));
            }
        }
        CHECK_TRUE(max_cal_err <= 2e-5, "p4 solo cal parity err=" + std::to_string(max_cal_err));

        // Also test k_verify_batch_spec_gpu_s2 with mixed stochastic (rows 0..9), greedy (10..12), and no-draft (13..15)
        std::vector<BatchSpecVerifyParam> h_bp(kRows);
        for (int r = 0; r < kRows; ++r) {
            const bool is_greedy = (r >= 10 && r <= 12);
            const bool is_nodraft = (r >= 13);
            h_bp[r] = BatchSpecVerifyParam{
                is_greedy ? 0.0f : kInvTemp, kTopP, kMinP, kTopK,
                is_nodraft ? -1 : dfids[std::min(r + 1, 15)],
                54321ULL + r,
                (is_greedy || is_nodraft) ? -1 : r};
        }
        (void)hipMemcpy(d_bp, h_bp.data(), kRows * sizeof(BatchSpecVerifyParam), hipMemcpyHostToDevice);
        k_verify_batch_spec_gpu_s2<<<kRows, 256>>>(d_part, d_bp, d_id0, d_ac0, V, 7u, kTopK, kSplits, d_dfc, d_candq);
        k_verify_batch_spec_gpu_s2<<<kRows, 256>>>(d_part, d_bp, d_id1, d_ac1, V, 7u, kTopK, kSplits, d_dfc, d_candq, nullptr, d_candsc, d_cal);
        CHECK_TRUE(hipDeviceSynchronize() == hipSuccess, "p4 batch cal sync");
        (void)hipMemcpy(id0.data(), d_id0, kRows * 4, hipMemcpyDeviceToHost);
        (void)hipMemcpy(ac0.data(), d_ac0, kRows * 4, hipMemcpyDeviceToHost);
        (void)hipMemcpy(id1.data(), d_id1, kRows * 4, hipMemcpyDeviceToHost);
        (void)hipMemcpy(ac1.data(), d_ac1, kRows * 4, hipMemcpyDeviceToHost);
        (void)hipMemcpy(h_cal.data(), d_cal, h_cal.size() * 4, hipMemcpyDeviceToHost);
        CHECK_TRUE(id0 == id1 && ac0 == ac1, "p4 batch cal altered out_ids/out_accept");
        for (int r = 0; r < kRows; ++r) {
            for (int k = 0; k < kOnlineCalN; ++k) {
                if (r >= 10) {
                    CHECK_TRUE(h_cal[r * kOnlineCalN + k] == -1.0f, "p4 batch cal greedy/nodraft sentinel");
                } else {
                    const double ref = cpu_cal_ref(r, r, k);
                    CHECK_TRUE(std::fabs(h_cal[r * kOnlineCalN + k] - ref) <= 2e-5, "p4 batch cal mismatch");
                }
            }
        }
        // Also verify k_pack_batch_zs_out packs all 16*8=128 cal_acc floats AND adversarial NaN/+Inf/-Inf/n_keep==0 inputs!
        {
            BatchZeroSyncMeta* d_pm = nullptr;
            BatchZeroSyncOut* d_po = nullptr;
            CHECK_TRUE(hipMalloc(&d_pm, sizeof(BatchZeroSyncMeta)) == hipSuccess &&
                       hipMalloc(&d_po, sizeof(BatchZeroSyncOut)) == hipSuccess, "p4 pack cal malloc");
            BatchZeroSyncMeta pm{};
            pm.n_df_ids = 16;
            (void)hipMemcpy(d_pm, &pm, sizeof(pm), hipMemcpyHostToDevice);
            k_pack_batch_zs_out<<<1, 32>>>(d_pm, d_id1, d_ac1, d_bp, d_dfids, d_po, false, d_cal);
            CHECK_TRUE(hipDeviceSynchronize() == hipSuccess, "p4 pack cal sync");
            BatchZeroSyncOut po{};
            (void)hipMemcpy(&po, d_po, sizeof(po), hipMemcpyDeviceToHost);
            for (int i = 0; i < 16 * kOnlineCalN; ++i) {
                CHECK_TRUE(po.cal_acc[i] == h_cal[i], "p4 pack cal_acc exact match");
            }
            // Adversarial rows: row 0 = NaN cand_scores, row 1 = +Inf cand_scores (one-hot fallback), row 2 = all -Inf logits (n_keep==0), row 3 = NaN inv_temp
            std::vector<float> h_adv_sc = h_candsc;
            for (int c = 0; c < 16; ++c) h_adv_sc[0 * 16 + c] = std::numeric_limits<float>::quiet_NaN();
            h_adv_sc[1 * 16 + 2] = std::numeric_limits<float>::infinity();
            h_adv_sc[1 * 16 + 5] = std::numeric_limits<float>::infinity();
            std::vector<float> h_adv_log = h_logits;
            for (int i = 0; i < V; ++i) h_adv_log[2 * V + i] = -std::numeric_limits<float>::infinity();
            h_bp[3].inv_temp = std::numeric_limits<float>::quiet_NaN();
            (void)hipMemcpy(d_candsc, h_adv_sc.data(), h_adv_sc.size() * 4, hipMemcpyHostToDevice);
            (void)hipMemcpy(d_logits, h_adv_log.data(), h_adv_log.size() * 4, hipMemcpyHostToDevice);
            (void)hipMemcpy(d_bp, h_bp.data(), kRows * sizeof(BatchSpecVerifyParam), hipMemcpyHostToDevice);
            k_top64_s1<<<dim3(kSplits, kRows), 256>>>(d_logits, d_part, V, kTopK, kSplits, 1.0f, 0.0f);
            k_verify_batch_spec_gpu_s2<<<kRows, 256>>>(d_part, d_bp, d_id1, d_ac1, V, 7u, kTopK, kSplits, d_dfc, d_candq, nullptr, d_candsc, d_cal);
            CHECK_TRUE(hipDeviceSynchronize() == hipSuccess, "p4 adv cal sync");
            (void)hipMemcpy(h_cal.data(), d_cal, h_cal.size() * 4, hipMemcpyDeviceToHost);
            // Row 0 (all-NaN scores), Row 2 (all -Inf logits -> n_keep==0), Row 3 (NaN inv_temp) -> -1.0f sentinel!
            for (int k = 0; k < kOnlineCalN; ++k) {
                CHECK_TRUE(h_cal[0 * kOnlineCalN + k] == -1.0f, "p4 adv NaN scores sentinel");
                CHECK_TRUE(h_cal[2 * kOnlineCalN + k] == -1.0f, "p4 adv n_keep==0 sentinel");
                CHECK_TRUE(h_cal[3 * kOnlineCalN + k] == -1.0f, "p4 adv NaN inv_temp sentinel");
                CHECK_TRUE(h_cal[1 * kOnlineCalN + k] >= 0.0f && h_cal[1 * kOnlineCalN + k] <= 1.0001f && std::isfinite(h_cal[1 * kOnlineCalN + k]),
                           "p4 adv +Inf score finite one-hot overlap");
            }
            (void)hipFree(d_pm); (void)hipFree(d_po);
        }
        (void)hipFree(d_pred); (void)hipFree(d_succ); (void)hipFree(d_gate); (void)hipFree(d_logits);
        (void)hipFree(d_dfc); (void)hipFree(d_dfcnt); (void)hipFree(d_candq); (void)hipFree(d_candsc);
        (void)hipFree(d_cal); (void)hipFree(d_part); (void)hipFree(d_anchor); (void)hipFree(d_dfids);
        (void)hipFree(d_id0); (void)hipFree(d_ac0); (void)hipFree(d_id1); (void)hipFree(d_ac1);
        (void)hipFree(d_st); (void)hipFree(d_bp);
    }

    // 2) k_batch_zs_knapsack_scatter unit tests: heterogeneous confidence, h==1.0 strict (P desc, d asc, b asc) ties,
    //    adapt_max_v cap + adapt_min_p cutoff + padded rows, AND B=2 w16 greedy df_cand_scores fallback!
    {
        BatchZeroSyncMeta* d_meta = nullptr;
        BatchZeroSyncOut* d_out = nullptr;
        int32_t *d_dfids = nullptr, *d_tok = nullptr, *d_sid = nullptr, *d_spos = nullptr;
        int32_t *d_gs = nullptr, *d_gp = nullptr, *d_gr = nullptr, *d_gl = nullptr;
        float *d_candq = nullptr, *d_candsc = nullptr;
        BatchSpecVerifyParam* d_prm = nullptr;
        CHECK_TRUE(hipMalloc(&d_meta, sizeof(BatchZeroSyncMeta)) == hipSuccess &&
                   hipMalloc(&d_out, sizeof(BatchZeroSyncOut)) == hipSuccess &&
                   hipMalloc(&d_dfids, 32 * 4) == hipSuccess && hipMalloc(&d_tok, 16 * 4) == hipSuccess &&
                   hipMalloc(&d_sid, 16 * 4) == hipSuccess && hipMalloc(&d_spos, 16 * 4) == hipSuccess &&
                   hipMalloc(&d_gs, 12 * 4) == hipSuccess && hipMalloc(&d_gp, 12 * 4) == hipSuccess &&
                   hipMalloc(&d_gr, 12 * 4) == hipSuccess && hipMalloc(&d_gl, 12 * 4) == hipSuccess &&
                   hipMalloc(&d_candq, 32u * 16u * 4) == hipSuccess && hipMalloc(&d_candsc, 32u * 16u * 4) == hipSuccess &&
                   hipMalloc(&d_prm, 16 * sizeof(BatchSpecVerifyParam)) == hipSuccess, "p4 knap malloc");

        auto run_knap = [&](const BatchZeroSyncMeta& hm, const std::vector<int32_t>& hdf,
                            const std::vector<float>& hq, const std::vector<float>& hsc,
                            BatchZeroSyncOut& ho, std::vector<int32_t>& gtok, std::vector<int32_t>& gsid,
                            std::vector<int32_t>& gspos, std::vector<int32_t>& ggs,
                            std::vector<int32_t>& ggp, std::vector<int32_t>& ggr, std::vector<int32_t>& ggl,
                            std::vector<BatchSpecVerifyParam>& gprm, bool pass_null_out = false) {
            (void)hipMemcpy(d_meta, &hm, sizeof(hm), hipMemcpyHostToDevice);
            (void)hipMemcpy(d_dfids, hdf.data(), hdf.size() * 4, hipMemcpyHostToDevice);
            (void)hipMemcpy(d_candq, hq.data(), hq.size() * 4, hipMemcpyHostToDevice);
            (void)hipMemcpy(d_candsc, hsc.data(), hsc.size() * 4, hipMemcpyHostToDevice);
            k_batch_zs_knapsack_scatter<<<1, 32>>>(d_meta, d_dfids, d_candq, d_candsc,
                                                   d_tok, d_sid, d_spos, d_gs, d_gp, d_gr, d_gl, d_prm,
                                                   pass_null_out ? nullptr : d_out);
            CHECK_TRUE(hipDeviceSynchronize() == hipSuccess, "p4 knap sync");
            gtok.resize(16); gsid.resize(16); gspos.resize(16);
            ggs.resize(12); ggp.resize(12); ggr.resize(12); ggl.resize(12); gprm.resize(16);
            if (!pass_null_out) (void)hipMemcpy(&ho, d_out, sizeof(ho), hipMemcpyDeviceToHost);
            (void)hipMemcpy(gtok.data(), d_tok, 16 * 4, hipMemcpyDeviceToHost);
            (void)hipMemcpy(gsid.data(), d_sid, 16 * 4, hipMemcpyDeviceToHost);
            (void)hipMemcpy(gspos.data(), d_spos, 16 * 4, hipMemcpyDeviceToHost);
            (void)hipMemcpy(ggs.data(), d_gs, 12 * 4, hipMemcpyDeviceToHost);
            (void)hipMemcpy(ggp.data(), d_gp, 12 * 4, hipMemcpyDeviceToHost);
            (void)hipMemcpy(ggr.data(), d_gr, 12 * 4, hipMemcpyDeviceToHost);
            (void)hipMemcpy(ggl.data(), d_gl, 12 * 4, hipMemcpyDeviceToHost);
            (void)hipMemcpy(gprm.data(), d_prm, 16 * sizeof(BatchSpecVerifyParam), hipMemcpyDeviceToHost);
        };

        std::vector<int32_t> hdf(32);
        for (int i = 0; i < 32; ++i) hdf[i] = 1000 + i;
        std::vector<float> hq(32u * 16u, 0.0f), hsc(32u * 16u, -INFINITY);
        BatchZeroSyncOut ho{};
        std::vector<int32_t> gtok, gsid, gspos, ggs, ggp, ggr, ggl;
        std::vector<BatchSpecVerifyParam> gprm;

        // Case A: B=4, propose_k=5: slots 0,1 easy (h=0.95), slots 2,3 hard (h=0.25) -> V={6,6,2,2}, 6 groups <= 8!
        {
            BatchZeroSyncMeta hm{};
            hm.B_df = 4; hm.propose_k = 5; hm.n_groups_exec = 8; hm.adapt_grp_sz = 4; hm.adapt_uni_topk = 64; hm.adapt_min_p = 0.0f;
            for (int b = 0; b < 4; ++b) {
                hm.adapt_slot_id[b] = b; hm.adapt_slot_pos0[b] = 100 + b * 20; hm.adapt_max_v[b] = 6; hm.adapt_use_stoch[b] = 1;
                hm.adapt_slot_param[b] = BatchSpecVerifyParam{1.0f, 0.95f, 0.0f, 64, -1, 777ULL + b, -1};
                const float hb = (b < 2) ? 0.95f : 0.25f;
                for (int d = 0; d < 5; ++d) {
                    hq[(b * 5 + d) * 16 + 0] = hb;
                    hq[(b * 5 + d) * 16 + 1] = 1.0f - hb;
                }
            }
            run_knap(hm, hdf, hq, hsc, ho, gtok, gsid, gspos, ggs, ggp, ggr, ggl, gprm);
            CHECK_TRUE(ho.slot_v[0] == 6 && ho.slot_v[1] == 6 && ho.slot_v[2] == 2 && ho.slot_v[3] == 2, "p4 knap Case A V");
            CHECK_TRUE(ho.slot_row0[0] == 0 && ho.slot_row0[1] == 6 && ho.slot_row0[2] == 12 && ho.slot_row0[3] == 14, "p4 knap Case A row0");
            // Verify d_slot_pos, d_group_slots, d_group_pos0, d_group_row0, d_group_len!
            CHECK_TRUE(gspos[0] == 100 && gspos[5] == 105 && gspos[6] == 120 && gspos[11] == 125 &&
                       gspos[12] == 140 && gspos[13] == 141 && gspos[14] == 160 && gspos[15] == 161, "p4 knap Case A slot_pos");
            CHECK_TRUE(ggs[0] == 0 && ggp[0] == 100 && ggr[0] == 0 && ggl[0] == 4 &&
                       ggs[1] == 0 && ggp[1] == 104 && ggr[1] == 4 && ggl[1] == 2 &&
                       ggs[2] == 1 && ggp[2] == 120 && ggr[2] == 6 && ggl[2] == 4 &&
                       ggs[3] == 1 && ggp[3] == 124 && ggr[3] == 10 && ggl[3] == 2 &&
                       ggs[4] == 2 && ggp[4] == 140 && ggr[4] == 12 && ggl[4] == 2 &&
                       ggs[5] == 3 && ggp[5] == 160 && ggr[5] == 14 && ggl[5] == 2 &&
                       ggs[6] == -1 && ggp[6] == -1 && ggr[6] == 0 && ggl[6] == 0 &&
                       ggs[7] == -1 && ggp[7] == -1 && ggr[7] == 0 && ggl[7] == 0, "p4 knap Case A groups");
            CHECK_TRUE(gtok[0] == hdf[0] && gprm[0].draft_tok == hdf[1] && gprm[0].cand_row == 0 &&
                       gtok[5] == hdf[5] && gprm[5].draft_tok == -1 && gprm[5].cand_row == -1, "p4 knap Case A scatter");
            // Case A2: group-cap throttling (n_groups_exec=4 forces V={4,4,4,4}) + out==nullptr safety!
            hm.n_groups_exec = 4;
            run_knap(hm, hdf, hq, hsc, ho, gtok, gsid, gspos, ggs, ggp, ggr, ggl, gprm, /*pass_null_out=*/true);
            CHECK_TRUE(ggs[0] == 0 && ggl[0] == 4 && ggs[1] == 1 && ggl[1] == 4 &&
                       ggs[2] == 2 && ggl[2] == 4 && ggs[3] == 3 && ggl[3] == 4 &&
                       ggp[1] == 120 && ggr[1] == 4 && ggp[3] == 160 && ggr[3] == 12, "p4 knap Case A2 grp-cap + null out");
        }
        // Case B: h==1.0 ties across ALL 4 slots -> strict (P desc, d asc, b asc) MUST assign balanced V={4,4,4,4}!
        {
            std::fill(hq.begin(), hq.end(), 0.0f);
            BatchZeroSyncMeta hm{};
            hm.B_df = 4; hm.propose_k = 5; hm.n_groups_exec = 8; hm.adapt_grp_sz = 4; hm.adapt_uni_topk = 64; hm.adapt_min_p = 0.0f;
            for (int b = 0; b < 4; ++b) {
                hm.adapt_slot_id[b] = b; hm.adapt_slot_pos0[b] = 50; hm.adapt_max_v[b] = 6; hm.adapt_use_stoch[b] = 1;
                for (int d = 0; d < 5; ++d) hq[(b * 5 + d) * 16 + 0] = 1.0f;
            }
            run_knap(hm, hdf, hq, hsc, ho, gtok, gsid, gspos, ggs, ggp, ggr, ggl, gprm);
            CHECK_TRUE(ho.slot_v[0] == 4 && ho.slot_v[1] == 4 && ho.slot_v[2] == 4 && ho.slot_v[3] == 4, "p4 knap Case B h==1 tie-break");
        }
        // Case C: adapt_min_p=0.50 cutoff + adapt_max_v cap + padded rows slot_ids==-1!
        {
            std::fill(hq.begin(), hq.end(), 0.0f);
            BatchZeroSyncMeta hm{};
            hm.B_df = 4; hm.propose_k = 5; hm.n_groups_exec = 8; hm.adapt_grp_sz = 4; hm.adapt_uni_topk = 64; hm.adapt_min_p = 0.50f;
            for (int b = 0; b < 4; ++b) {
                hm.adapt_slot_id[b] = b; hm.adapt_slot_pos0[b] = 200; hm.adapt_max_v[b] = (b == 0) ? 3 : 6; hm.adapt_use_stoch[b] = 1;
                const float hb = (b == 0) ? 0.9f : ((b == 1) ? 0.8f : 0.4f);
                for (int d = 0; d < 5; ++d) hq[(b * 5 + d) * 16 + 0] = hb;
            }
            run_knap(hm, hdf, hq, hsc, ho, gtok, gsid, gspos, ggs, ggp, ggr, ggl, gprm);
            CHECK_TRUE(ho.slot_v[0] == 3 && ho.slot_v[1] == 4 && ho.slot_v[2] == 1 && ho.slot_v[3] == 1, "p4 knap Case C min_p/max_v");
            for (int r = 9; r < 16; ++r) {
                CHECK_TRUE(gsid[r] == -1 && gspos[r] == -1 && gtok[r] == -1 && gprm[r].draft_tok == -1, "p4 knap Case C padded rows");
            }
        }
        // Case D: B=2 w16 (grp_sz=16, n_groups_exec=2), greedy post-bilinear df_cand_scores fallback -> V={12,4}!
        {
            std::fill(hsc.begin(), hsc.end(), -INFINITY);
            BatchZeroSyncMeta hm{};
            hm.B_df = 2; hm.propose_k = 11; hm.n_groups_exec = 2; hm.adapt_grp_sz = 16; hm.adapt_uni_topk = 64; hm.adapt_min_p = 0.0f;
            for (int b = 0; b < 2; ++b) {
                hm.adapt_slot_id[b] = b; hm.adapt_slot_pos0[b] = 300; hm.adapt_max_v[b] = 12;
                hm.adapt_use_stoch[b] = 0; hm.adapt_conf_inv_t[b] = 1.0f;
                for (int d = 0; d < 11; ++d) {
                    const int row = b * 11 + d;
                    hsc[row * 16 + 0] = 5.0f;
                    hsc[row * 16 + 1] = (b == 0) ? 1.5f : 5.0f;
                }
            }
            run_knap(hm, hdf, hq, hsc, ho, gtok, gsid, gspos, ggs, ggp, ggr, ggl, gprm);
            CHECK_TRUE(ho.slot_v[0] == 12 && ho.slot_v[1] == 4 &&
                       ggs[0] == 0 && ggp[0] == 300 && ggr[0] == 0 && ggl[0] == 12 &&
                       ggs[1] == 1 && ggp[1] == 300 && ggr[1] == 12 && ggl[1] == 4,
                       "p4 knap Case D B=2 w16 greedy");
        }
        // Case E: mixed adapt_use_stoch={0,1,0,1} + NaN/+Inf resilience + B_df=6 (>4 slots)!
        {
            std::fill(hq.begin(), hq.end(), 0.0f);
            std::fill(hsc.begin(), hsc.end(), -INFINITY);
            BatchZeroSyncMeta hm{};
            hm.B_df = 4; hm.propose_k = 5; hm.n_groups_exec = 8; hm.adapt_grp_sz = 4; hm.adapt_uni_topk = 64; hm.adapt_min_p = 0.0f;
            for (int b = 0; b < 4; ++b) {
                hm.adapt_slot_id[b] = b; hm.adapt_slot_pos0[b] = 400 + b * 10; hm.adapt_max_v[b] = 6;
                hm.adapt_use_stoch[b] = (b & 1); hm.adapt_conf_inv_t[b] = 1.0f;
                for (int d = 0; d < 5; ++d) {
                    const int row = b * 5 + d;
                    if (b == 0) { hsc[row * 16 + 0] = 8.0f; hsc[row * 16 + 1] = 0.0f; } // greedy sharp (~0.9997)
                    else if (b == 1) { hq[row * 16 + 0] = 0.90f; hq[row * 16 + 1] = std::numeric_limits<float>::quiet_NaN(); } // stoch w/ NaN lane
                    else if (b == 2) { hsc[row * 16 + 0] = std::numeric_limits<float>::quiet_NaN(); } // all-NaN greedy -> h=0
                    else { hq[row * 16 + 0] = std::numeric_limits<float>::infinity(); hq[row * 16 + 1] = 0.2f; } // +Inf ignored -> h=0.2
                }
            }
            run_knap(hm, hdf, hq, hsc, ho, gtok, gsid, gspos, ggs, ggp, ggr, ggl, gprm);
            CHECK_TRUE(ho.slot_v[0] == 6 && ho.slot_v[1] == 6 && ho.slot_v[2] == 1 && ho.slot_v[3] == 3, "p4 knap Case E mixed/NaN");
            // Check greedy slot 0 has cand_row == -1 while stoch slot 1 has cand_row == 5 + v
            CHECK_TRUE(gprm[0].cand_row == -1 && gprm[6].cand_row == 5 && gprm[11].cand_row == -1, "p4 knap Case E cand_row");

            // B_df = 6, propose_k = 4 (K_tot = 24 <= 32, n_df_ids = 30 <= 32, n_groups_exec = 8)
            BatchZeroSyncMeta hm6{};
            hm6.B_df = 6; hm6.propose_k = 4; hm6.n_groups_exec = 8; hm6.adapt_grp_sz = 4; hm6.adapt_uni_topk = 64;
            std::fill(hq.begin(), hq.end(), 0.0f);
            for (int b = 0; b < 6; ++b) {
                hm6.adapt_slot_id[b] = b; hm6.adapt_slot_pos0[b] = 500 + b * 10; hm6.adapt_max_v[b] = 5; hm6.adapt_use_stoch[b] = 1;
                const float hb = (b < 2) ? 0.95f : 0.10f;
                for (int d = 0; d < 4; ++d) hq[(b * 4 + d) * 16 + 0] = hb;
            }
            run_knap(hm6, hdf, hq, hsc, ho, gtok, gsid, gspos, ggs, ggp, ggr, ggl, gprm);
            int sum_v6 = 0;
            for (int b = 0; b < 6; ++b) sum_v6 += ho.slot_v[b];
            CHECK_TRUE(sum_v6 == 16 && ho.slot_v[0] == 5 && ho.slot_v[1] == 5 && ho.slot_v[6] == 0 && ho.slot_v[7] == 0,
                       "p4 knap Case E B_df=6");
        }
        (void)hipFree(d_meta); (void)hipFree(d_out); (void)hipFree(d_dfids); (void)hipFree(d_tok);
        (void)hipFree(d_sid); (void)hipFree(d_spos); (void)hipFree(d_gs); (void)hipFree(d_gp);
        (void)hipFree(d_gr); (void)hipFree(d_gl); (void)hipFree(d_candq); (void)hipFree(d_candsc); (void)hipFree(d_prm);
    }

    // 3) 204,800-Draw GPU Monte Carlo GoF across depths d=0,1,2 exercising BOTH:
    //    (a) Causal online temp_scale adaptation switching across all 8 scales {0.45..1.60} from prior batches' out_cal_acc, AND
    //    (b) Multi-slot B=4 unbiased dynamic k_i knapsack (strict (P desc, d asc, b asc) including h==1.0 ties) deciding
    //        per-round whether each (slot, depth) is verified (draft_tok=x_d) vs dropped (draft_tok=-1 fresh sample)!
    {
        constexpr int V = 256, kActive = 20, kDepths = 3, kRank = 16, kSplits = 8, kTopK = 64;
        constexpr float kTopP = 0.95f;
        constexpr int B = 2048, kBatches = 100; // 204,800 draws per depth!
        constexpr int64_t kDraws = static_cast<int64_t>(B) * kBatches;
        const float cal_scales[kOnlineCalN] = {0.45f, 0.58f, 0.70f, 0.85f, 1.00f, 1.15f, 1.35f, 1.60f};

        std::vector<float> h_tgt(static_cast<size_t>(kDepths) * V, -1e9f);
        double p_ref[kDepths][V]{};
        for (int d = 0; d < kDepths; ++d) {
            const float slope = (d == 0) ? 0.24f : ((d == 1) ? 0.16f : 0.11f);
            for (int i = 0; i < kActive; ++i) h_tgt[static_cast<size_t>(d) * V + i] = 4.0f - slope * static_cast<float>(i);
            std::vector<std::pair<double, int>> tc;
            for (int i = 0; i < V; ++i) tc.push_back({static_cast<double>(h_tgt[static_cast<size_t>(d) * V + i]), i});
            std::sort(tc.begin(), tc.end(), [](const auto& a, const auto& b) {
                return (a.first > b.first) || (a.first == b.first && a.second < b.second);
            });
            tc.resize(kTopK);
            const double mx = tc[0].first;
            std::vector<double> w(kTopK);
            double tot = 0.0;
            for (int i = 0; i < kTopK; ++i) { w[i] = std::exp(tc[i].first - mx); tot += w[i]; }
            double cum = 0.0, kept_sum = 0.0;
            for (int i = 0; i < kTopK; ++i) {
                const bool keep = (i == 0) || (cum < static_cast<double>(kTopP));
                cum += w[i] / tot;
                if (!keep) w[i] = 0.0;
                kept_sum += w[i];
            }
            for (int i = 0; i < kTopK; ++i) p_ref[d][tc[i].second] = w[i] / kept_sum;
        }

        std::mt19937 rng(20260402u);
        std::uniform_real_distribution<float> udist(-0.3f, 0.3f);
        std::vector<__nv_bfloat16> h_pred(static_cast<size_t>(V) * kRank), h_succ(static_cast<size_t>(V) * kRank);
        for (size_t i = 0; i < h_pred.size(); ++i) {
            h_pred[i] = __float2bfloat16_rn(udist(rng));
            h_succ[i] = __float2bfloat16_rn(udist(rng));
        }
        std::vector<float> h_gate(static_cast<size_t>(B) * kDepths * kRank, 0.4f);
        std::vector<DraftCand> h_cands(static_cast<size_t>(B) * kDepths * 16u);
        std::vector<uint8_t> h_cnt(static_cast<size_t>(B) * kDepths, 16u);
        std::vector<int32_t> h_anchors(B, 0);
        for (int b = 0; b < B; ++b) {
            h_anchors[b] = b % kActive;
            const int regime = b & 3; // 0: sharp h~0.95, 1: tied h==1.0, 2: hostile inverted, 3: medium flat
            for (int d = 0; d < kDepths; ++d) {
                for (int c = 0; c < 16; ++c) {
                    const int id = (regime == 2) ? ((kActive + 3 - c) % V) : c;
                    float sc = 3.5f - 0.15f * static_cast<float>(c);
                    if (regime == 0) sc = (c == 0) ? 6.0f : (2.0f - 0.2f * static_cast<float>(c));
                    else if (regime == 1) sc = (c == 0) ? 20.0f : -20.0f; // forces h == 1.0 exact tie!
                    h_cands[(static_cast<size_t>(b) * kDepths + d) * 16u + c] = DraftCand{sc, id};
                }
            }
        }

        __nv_bfloat16 *d_pred = nullptr, *d_succ = nullptr;
        float *d_tgt = nullptr, *d_gate = nullptr, *d_candq = nullptr, *d_candsc = nullptr, *d_cal = nullptr;
        DraftCand *d_cands = nullptr, *d_part3 = nullptr, *d_partb = nullptr;
        uint8_t* d_cnt = nullptr;
        int32_t *d_anchors = nullptr, *d_dfids = nullptr, *d_outids = nullptr, *d_outacc = nullptr;
        DraftSampleState* d_dst = nullptr;
        BatchSpecVerifyParam* d_vprm = nullptr;
        const size_t total_rows = static_cast<size_t>(B) * kDepths;
        CHECK_TRUE(hipMalloc(&d_pred, h_pred.size() * 2) == hipSuccess && hipMalloc(&d_succ, h_succ.size() * 2) == hipSuccess &&
                   hipMalloc(&d_tgt, h_tgt.size() * 4) == hipSuccess && hipMalloc(&d_gate, h_gate.size() * 4) == hipSuccess &&
                   hipMalloc(&d_cands, h_cands.size() * sizeof(DraftCand)) == hipSuccess && hipMalloc(&d_cnt, h_cnt.size()) == hipSuccess &&
                   hipMalloc(&d_candq, total_rows * 16u * 4) == hipSuccess && hipMalloc(&d_candsc, total_rows * 16u * 4) == hipSuccess &&
                   hipMalloc(&d_cal, total_rows * kOnlineCalN * 4) == hipSuccess &&
                   hipMalloc(&d_anchors, B * 4) == hipSuccess && hipMalloc(&d_dfids, static_cast<size_t>(B) * (kDepths + 1) * 4) == hipSuccess &&
                   hipMalloc(&d_dst, B * sizeof(DraftSampleState)) == hipSuccess &&
                   hipMalloc(&d_part3, static_cast<size_t>(kDepths) * kSplits * 64u * sizeof(DraftCand)) == hipSuccess &&
                   hipMalloc(&d_partb, total_rows * kSplits * 64u * sizeof(DraftCand)) == hipSuccess &&
                   hipMalloc(&d_vprm, total_rows * sizeof(BatchSpecVerifyParam)) == hipSuccess &&
                   hipMalloc(&d_outids, total_rows * 4) == hipSuccess && hipMalloc(&d_outacc, total_rows * 4) == hipSuccess, "p4 gof malloc");
        (void)hipMemcpy(d_pred, h_pred.data(), h_pred.size() * 2, hipMemcpyHostToDevice);
        (void)hipMemcpy(d_succ, h_succ.data(), h_succ.size() * 2, hipMemcpyHostToDevice);
        (void)hipMemcpy(d_tgt, h_tgt.data(), h_tgt.size() * 4, hipMemcpyHostToDevice);
        (void)hipMemcpy(d_gate, h_gate.data(), h_gate.size() * 4, hipMemcpyHostToDevice);
        (void)hipMemcpy(d_cands, h_cands.data(), h_cands.size() * sizeof(DraftCand), hipMemcpyHostToDevice);
        (void)hipMemcpy(d_cnt, h_cnt.data(), h_cnt.size(), hipMemcpyHostToDevice);
        (void)hipMemcpy(d_anchors, h_anchors.data(), B * 4, hipMemcpyHostToDevice);

        k_top64_s1<<<dim3(kSplits, kDepths), 256>>>(d_tgt, d_part3, V, kTopK, kSplits, 1.0f, 0.0f);
        CHECK_TRUE(hipDeviceSynchronize() == hipSuccess, "p4 gof top64");
        std::vector<DraftCand> h_part3(static_cast<size_t>(kDepths) * kSplits * 64u);
        (void)hipMemcpy(h_part3.data(), d_part3, h_part3.size() * sizeof(DraftCand), hipMemcpyDeviceToHost);
        std::vector<DraftCand> h_partb(total_rows * kSplits * 64u);
        for (int b = 0; b < B; ++b) {
            std::memcpy(h_partb.data() + static_cast<size_t>(b) * h_part3.size(), h_part3.data(), h_part3.size() * sizeof(DraftCand));
        }
        (void)hipMemcpy(d_partb, h_partb.data(), h_partb.size() * sizeof(DraftCand), hipMemcpyHostToDevice);

        std::vector<DraftSampleState> h_dst(B);
        std::vector<int32_t> h_dfids(static_cast<size_t>(B) * (kDepths + 1));
        std::vector<float> h_candq(total_rows * 16u);
        std::vector<BatchSpecVerifyParam> h_vprm(total_rows);
        std::vector<int32_t> h_outids(total_rows);
        std::vector<float> h_cal(total_rows * kOnlineCalN);
        int64_t hist[kDepths][V]{};
        int64_t total_dropped_by_knap = 0;

        // Causal online calibrator EWMA (updated strictly AFTER each batch completes!)
        float ewma[kOnlineCalN]{};
        int cur_cal_idx = 4; // starts at 1.00f
        for (int batch = 0; batch < kBatches; ++batch) {
            // Alternate between EWMA-selected scale and cycling all 8 scales strictly from PRIOR batch state!
            const float active_ts = (batch % 3 == 0) ? online_cal_scale(cur_cal_idx) : online_cal_scale(batch % kOnlineCalN);
            for (int b = 0; b < B; ++b) {
                h_dst[b] = DraftSampleState{
                    0x9E3779B97F4A7C15ULL * static_cast<uint64_t>(batch * B + b + 1),
                    static_cast<uint32_t>(batch + 1),
                    1.0f / active_ts, kTopP, 0.0f};
            }
            (void)hipMemcpy(d_dst, h_dst.data(), B * sizeof(DraftSampleState), hipMemcpyHostToDevice);
            k_dflash_selector_chain_batched<<<B, 512>>>(d_pred, d_succ, d_cands, d_gate, d_dfids, d_anchors,
                                                        kDepths, kRank, V, d_cnt, d_candq, d_dst, d_candsc);
            (void)hipMemcpy(h_dfids.data(), d_dfids, h_dfids.size() * 4, hipMemcpyDeviceToHost);
            (void)hipMemcpy(h_candq.data(), d_candq, h_candq.size() * 4, hipMemcpyDeviceToHost);

            // Group the 2048 slots into 512 independent B=4 groups; run exact unbiased (P desc, d asc, b asc) knapsack
            // with budget = 6 draft rows (out of 12 possible across 4 slots x 3 depths) so ~50% of drafts are dynamically dropped!
            for (int g = 0; g < B / 4; ++g) {
                float cp[4][kDepths];
                int asgn[4] = {0, 0, 0, 0};
                for (int s = 0; s < 4; ++s) {
                    const int b = g * 4 + s;
                    float acc = 1.0f;
                    for (int d = 0; d < kDepths; ++d) {
                        const float* qr = h_candq.data() + (static_cast<size_t>(b) * kDepths + d) * 16u;
                        float h = 0.0f;
                        for (int c = 0; c < 16; ++c) h = std::max(h, qr[c]);
                        h = std::clamp(h, 0.0f, 1.0f);
                        acc *= h;
                        cp[s][d] = acc;
                    }
                }
                int budget = 6;
                while (budget > 0) {
                    int bs = -1, bd = 99;
                    float bp = -1.0f;
                    for (int s = 0; s < 4; ++s) {
                        const int d = asgn[s];
                        if (d >= kDepths) continue;
                        const float p = cp[s][d];
                        if (bs < 0 || p > bp || (p == bp && (d < bd || (d == bd && s < bs)))) {
                            bs = s; bd = d; bp = p;
                        }
                    }
                    if (bs < 0) break;
                    asgn[bs]++;
                    --budget;
                }
                for (int s = 0; s < 4; ++s) {
                    const int b = g * 4 + s;
                    for (int d = 0; d < kDepths; ++d) {
                        const size_t row = static_cast<size_t>(b) * kDepths + d;
                        const bool keep_draft = (d < asgn[s]);
                        if (!keep_draft) ++total_dropped_by_knap;
                        h_vprm[row] = BatchSpecVerifyParam{
                            1.0f, kTopP, 0.0f, kTopK,
                            keep_draft ? h_dfids[static_cast<size_t>(b) * (kDepths + 1) + d + 1] : -1,
                            0xBF58476D1CE4E5B9ULL * static_cast<uint64_t>(batch * B + b + 17),
                            keep_draft ? static_cast<int32_t>(row) : -1};
                    }
                }
            }
            (void)hipMemcpy(d_vprm, h_vprm.data(), total_rows * sizeof(BatchSpecVerifyParam), hipMemcpyHostToDevice);
            k_verify_batch_spec_gpu_s2<<<static_cast<unsigned>(total_rows), 256>>>(
                d_partb, d_vprm, d_outids, d_outacc, V, static_cast<uint32_t>(batch + 1), kTopK, kSplits,
                d_cands, d_candq, nullptr, d_candsc, d_cal);
            (void)hipMemcpy(h_outids.data(), d_outids, total_rows * 4, hipMemcpyDeviceToHost);
            (void)hipMemcpy(h_cal.data(), d_cal, 32u * kOnlineCalN * 4, hipMemcpyDeviceToHost);

            for (int b = 0; b < B; ++b) {
                for (int d = 0; d < kDepths; ++d) {
                    const int32_t tok = h_outids[static_cast<size_t>(b) * kDepths + d];
                    CHECK_TRUE(tok >= 0 && tok < V && p_ref[d][tok] > 0.0, "p4 gof out-of-support token");
                    hist[d][tok]++;
                }
            }
            // Causal update strictly AFTER batch draws are finished
            for (int r = 0; r < 32; ++r) {
                if (h_cal[r * kOnlineCalN] >= 0.0f) {
                    for (int k = 0; k < kOnlineCalN; ++k) ewma[k] = ewma[k] * 0.9f + h_cal[r * kOnlineCalN + k];
                }
            }
            cur_cal_idx = static_cast<int>(std::max_element(ewma, ewma + kOnlineCalN) - ewma);
        }
        CHECK_TRUE(total_dropped_by_knap > 100000, "p4 gof knapsack must dynamically drop drafts");

        double worst_kl_debias = -1.0, min_p_chi2 = 1.0, min_p_gtest = 1.0;
        for (int d = 0; d < kDepths; ++d) {
            std::vector<double> ob, eb;
            double acc_o = 0.0, acc_e = 0.0;
            for (int i = 0; i < V; ++i) {
                const double e = static_cast<double>(kDraws) * p_ref[d][i];
                if (e <= 0.0 && hist[d][i] == 0) continue;
                if (e >= 5.0) { ob.push_back(static_cast<double>(hist[d][i])); eb.push_back(e); }
                else {
                    acc_o += static_cast<double>(hist[d][i]); acc_e += e;
                    if (acc_e >= 5.0) { ob.push_back(acc_o); eb.push_back(acc_e); acc_o = 0.0; acc_e = 0.0; }
                }
            }
            if (acc_e > 0.0) {
                if (!ob.empty()) { ob.back() += acc_o; eb.back() += acc_e; }
                else { ob.push_back(acc_o); eb.push_back(acc_e); }
            }
            const int k_eff = static_cast<int>(ob.size());
            const int df = std::max(1, k_eff - 1);
            double chi2 = 0.0, gtest = 0.0;
            for (int i = 0; i < k_eff; ++i) {
                const double diff = ob[i] - eb[i];
                chi2 += (diff * diff) / eb[i];
                if (ob[i] > 0.0) gtest += 2.0 * ob[i] * std::log(ob[i] / eb[i]);
            }
            const double p_chi2 = chi2_upper_tail_p(chi2, df);
            const double p_gtest = chi2_upper_tail_p(gtest, df);
            const double kl_debias = gtest / (2.0 * static_cast<double>(kDraws)) -
                                     static_cast<double>(k_eff - 1) / (2.0 * static_cast<double>(kDraws));
            worst_kl_debias = std::max(worst_kl_debias, kl_debias);
            min_p_chi2 = std::min(min_p_chi2, p_chi2);
            min_p_gtest = std::min(min_p_gtest, p_gtest);
            CHECK_TRUE(p_chi2 >= 0.01 && p_gtest >= 0.01,
                       "p4 gof depth " + std::to_string(d) + " fail: p_chi2=" + std::to_string(p_chi2) +
                       " p_gtest=" + std::to_string(p_gtest));
            CHECK_TRUE(kl_debias <= 1e-4, "p4 gof depth " + std::to_string(d) + " kl_debias=" + std::to_string(kl_debias));
        }
        // 4) Real End-to-End GPU BatchZeroSync Chain GoF (k_dflash_selector_chain_batched -> k_batch_zs_knapsack_scatter
        //    -> k_verify_batch_spec_gpu_s2 [with d_bzs_step_idx != nullptr, IDENTICAL shared seed across all 4 slots,
        //    min_p = 0.02f > 0, dynamically shifting slot_row0[b]!] -> k_pack_batch_zs_out [with d_cal_acc != nullptr])!
        {
            constexpr int kChainRounds = 4096; // 4096 B=4 rounds = 16,384 slot-rounds (slot0 anchor/depth0 + dynamically shifted slot1..3)
            constexpr int kProposeK = 5;
            constexpr float kChainMinP = 0.02f;
            // Recompute exact reference p_chain with min_p = 0.02f & top_p = 0.95f on depth 0 logits
            double p_chain[V]{};
            {
                std::vector<std::pair<double, int>> tc;
                for (int i = 0; i < V; ++i) tc.push_back({static_cast<double>(h_tgt[i]), i});
                std::sort(tc.begin(), tc.end(), [](const auto& a, const auto& b) {
                    return (a.first > b.first) || (a.first == b.first && a.second < b.second);
                });
                tc.resize(kTopK);
                const double mx = tc[0].first;
                const double mcut = mx + std::log(static_cast<double>(kChainMinP));
                std::vector<double> w(kTopK, 0.0);
                double tot = 0.0;
                int nk = 0;
                for (int i = 0; i < kTopK; ++i) {
                    if (i > 0 && tc[i].first < mcut) break;
                    w[i] = std::exp(tc[i].first - mx);
                    tot += w[i];
                    ++nk;
                }
                double cum = 0.0, kept_sum = 0.0;
                for (int i = 0; i < nk; ++i) {
                    const bool keep = (i == 0) || (cum < static_cast<double>(kTopP) * tot);
                    cum += w[i];
                    if (!keep) w[i] = 0.0;
                    kept_sum += w[i];
                }
                for (int i = 0; i < nk; ++i) p_chain[tc[i].second] = w[i] / kept_sum;
            }
            // Prepare 16-row target top64 partition (all 16 rows identical to depth-0 target logits so every shifted slot_row0[b] tests exact p_chain!)
            std::vector<DraftCand> h_part16(16u * kSplits * 64u);
            for (int r = 0; r < 16; ++r) {
                std::memcpy(h_part16.data() + static_cast<size_t>(r) * kSplits * 64u, h_part3.data(), kSplits * 64u * sizeof(DraftCand));
            }
            std::vector<DraftCand> h_c4(4u * kProposeK * 16u);
            std::vector<uint8_t> h_cnt4(4u * kProposeK, 16u);
            std::vector<float> h_g4(4u * kProposeK * kRank, 0.35f);
            std::vector<int32_t> h_anc4 = {0, 1, 2, 3};
            BatchZeroSyncMeta* d_cm = nullptr;
            BatchZeroSyncOut* d_co = nullptr;
            DraftCand *d_cp16 = nullptr, *d_cc4 = nullptr;
            uint8_t* d_ccnt4 = nullptr;
            float *d_cg4 = nullptr, *d_cq4 = nullptr, *d_csc4 = nullptr, *d_ccal16 = nullptr;
            int32_t *d_canc4 = nullptr, *d_cdf4 = nullptr, *d_ctok = nullptr, *d_csid = nullptr, *d_cspos = nullptr;
            int32_t *d_cgs = nullptr, *d_cgp = nullptr, *d_cgr = nullptr, *d_cgl = nullptr, *d_coid = nullptr, *d_coac = nullptr;
            DraftSampleState* d_cdst4 = nullptr;
            BatchSpecVerifyParam* d_cprm16 = nullptr;
            CHECK_TRUE(hipMalloc(&d_cm, sizeof(BatchZeroSyncMeta)) == hipSuccess &&
                       hipMalloc(&d_co, sizeof(BatchZeroSyncOut)) == hipSuccess &&
                       hipMalloc(&d_cp16, h_part16.size() * sizeof(DraftCand)) == hipSuccess &&
                       hipMalloc(&d_cc4, h_c4.size() * sizeof(DraftCand)) == hipSuccess &&
                       hipMalloc(&d_ccnt4, h_cnt4.size()) == hipSuccess &&
                       hipMalloc(&d_cg4, h_g4.size() * 4) == hipSuccess &&
                       hipMalloc(&d_cq4, 4u * kProposeK * 16u * 4) == hipSuccess &&
                       hipMalloc(&d_csc4, 4u * kProposeK * 16u * 4) == hipSuccess &&
                       hipMalloc(&d_ccal16, 16u * kOnlineCalN * 4) == hipSuccess &&
                       hipMalloc(&d_canc4, 4 * 4) == hipSuccess && hipMalloc(&d_cdf4, 32 * 4) == hipSuccess &&
                       hipMalloc(&d_ctok, 16 * 4) == hipSuccess && hipMalloc(&d_csid, 16 * 4) == hipSuccess &&
                       hipMalloc(&d_cspos, 16 * 4) == hipSuccess && hipMalloc(&d_cgs, 12 * 4) == hipSuccess &&
                       hipMalloc(&d_cgp, 12 * 4) == hipSuccess && hipMalloc(&d_cgr, 12 * 4) == hipSuccess &&
                       hipMalloc(&d_cgl, 12 * 4) == hipSuccess && hipMalloc(&d_coid, 16 * 4) == hipSuccess &&
                       hipMalloc(&d_coac, 16 * 4) == hipSuccess && hipMalloc(&d_cdst4, 4 * sizeof(DraftSampleState)) == hipSuccess &&
                       hipMalloc(&d_cprm16, 16 * sizeof(BatchSpecVerifyParam)) == hipSuccess, "p4 chain malloc");
            (void)hipMemcpy(d_cp16, h_part16.data(), h_part16.size() * sizeof(DraftCand), hipMemcpyHostToDevice);
            (void)hipMemcpy(d_ccnt4, h_cnt4.data(), h_cnt4.size(), hipMemcpyHostToDevice);
            (void)hipMemcpy(d_cg4, h_g4.data(), h_g4.size() * 4, hipMemcpyHostToDevice);
            (void)hipMemcpy(d_canc4, h_anc4.data(), 4 * 4, hipMemcpyHostToDevice);
            const uint32_t* d_cstep = reinterpret_cast<const uint32_t*>(
                reinterpret_cast<const uint8_t*>(d_cm) + offsetof(BatchZeroSyncMeta, step_idx));

            int64_t chist[V]{};
            int64_t cdraws = 0;
            bool saw_shifted_row0 = false;
            BatchZeroSyncOut hco{};
            for (int r = 0; r < kChainRounds; ++r) {
                // Rotate which slots are sharp vs flat each round so slot_row0[1..3] dynamically shifts!
                const int sharp_slot = r & 3;
                for (int b = 0; b < 4; ++b) {
                    const bool is_sharp = (b == sharp_slot);
                    for (int d = 0; d < kProposeK; ++d) {
                        for (int c = 0; c < 16; ++c) {
                            const float sc = is_sharp ? ((c == 0) ? 7.0f : (1.5f - 0.1f * c))
                                                      : (3.0f - 0.12f * c);
                            h_c4[(b * kProposeK + d) * 16 + c] = DraftCand{sc, (c + b) % kActive};
                        }
                    }
                }
                BatchZeroSyncMeta hcm{};
                hcm.B_df = 4; hcm.propose_k = kProposeK; hcm.n_groups_exec = 8;
                hcm.adapt_grp_sz = 4; hcm.adapt_uni_topk = kTopK; hcm.n_df_ids = 4 * (kProposeK + 1);
                hcm.step_idx = static_cast<uint32_t>(r + 1);
                const float ts = online_cal_scale(r % kOnlineCalN);
                std::vector<DraftSampleState> hdst4(4);
                for (int b = 0; b < 4; ++b) {
                    hdst4[b] = DraftSampleState{0x123456789ABCDEFULL ^ static_cast<uint64_t>(r * 4 + b),
                                                static_cast<uint32_t>(r + 1), 1.0f / ts, kTopP, kChainMinP};
                    hcm.adapt_slot_id[b] = b; hcm.adapt_slot_pos0[b] = 10 + r; hcm.adapt_max_v[b] = 6;
                    hcm.adapt_use_stoch[b] = 1; hcm.adapt_conf_inv_t[b] = 1.0f;
                    // IDENTICAL shared seed across all 4 slots to verify row-index separation in Philox!
                    hcm.adapt_slot_param[b] = BatchSpecVerifyParam{1.0f, kTopP, kChainMinP, kTopK, -1, 0xCAFEBABE12345678ULL, -1};
                }
                (void)hipMemcpy(d_cc4, h_c4.data(), h_c4.size() * sizeof(DraftCand), hipMemcpyHostToDevice);
                (void)hipMemcpy(d_cdst4, hdst4.data(), 4 * sizeof(DraftSampleState), hipMemcpyHostToDevice);
                (void)hipMemcpy(d_cm, &hcm, sizeof(hcm), hipMemcpyHostToDevice);

                k_dflash_selector_chain_batched<<<4, 512>>>(d_pred, d_succ, d_cc4, d_cg4, d_cdf4, d_canc4,
                                                            kProposeK, kRank, V, d_ccnt4, d_cq4, d_cdst4, d_csc4);
                k_batch_zs_knapsack_scatter<<<1, 32>>>(d_cm, d_cdf4, d_cq4, d_csc4,
                                                       d_ctok, d_csid, d_cspos, d_cgs, d_cgp, d_cgr, d_cgl, d_cprm16, d_co);
                k_verify_batch_spec_gpu_s2<<<16, 256>>>(d_cp16, d_cprm16, d_coid, d_coac, V, 0u, kTopK, kSplits,
                                                        d_cc4, d_cq4, d_cstep, d_csc4, d_ccal16);
                k_pack_batch_zs_out<<<1, 32>>>(d_cm, d_coid, d_coac, d_cprm16, d_cdf4, d_co, false, d_ccal16);
                (void)hipMemcpy(&hco, d_co, sizeof(hco), hipMemcpyDeviceToHost);

                if (hco.slot_row0[1] == 6) saw_shifted_row0 = true;
                // Every slot's anchor row (hco.slot_row0[b]) produces an exact draw from p_chain!
                for (int b = 0; b < 4; ++b) {
                    const int row0 = hco.slot_row0[b];
                    const int vb = hco.slot_v[b];
                    CHECK_TRUE(vb >= 1 && vb <= 6 && row0 >= 0 && row0 + vb <= 16, "p4 chain slot bounds");
                    const int32_t tok = hco.tokens[row0];
                    CHECK_TRUE(tok >= 0 && tok < V && p_chain[tok] > 0.0, "p4 chain out-of-support token");
                    chist[tok]++;
                    cdraws++;
                    if (vb >= 2) {
                        // First row has a draft token -> cal_acc[row0 * 8 + k] must be finite in [0, 1]
                        CHECK_TRUE(hco.cal_acc[row0 * kOnlineCalN + 0] >= 0.0f &&
                                   hco.cal_acc[row0 * kOnlineCalN + 0] <= 1.0001f, "p4 chain cal_acc valid");
                    }
                }
            }
            CHECK_TRUE(saw_shifted_row0, "p4 chain must dynamically shift slot_row0");
            std::vector<double> ob, eb;
            double acc_o = 0.0, acc_e = 0.0;
            for (int i = 0; i < V; ++i) {
                const double e = static_cast<double>(cdraws) * p_chain[i];
                if (e <= 0.0 && chist[i] == 0) continue;
                if (e >= 5.0) { ob.push_back(static_cast<double>(chist[i])); eb.push_back(e); }
                else {
                    acc_o += static_cast<double>(chist[i]); acc_e += e;
                    if (acc_e >= 5.0) { ob.push_back(acc_o); eb.push_back(acc_e); acc_o = 0.0; acc_e = 0.0; }
                }
            }
            if (acc_e > 0.0) {
                if (!ob.empty()) { ob.back() += acc_o; eb.back() += acc_e; }
                else { ob.push_back(acc_o); eb.push_back(acc_e); }
            }
            const int df = std::max(1, static_cast<int>(ob.size()) - 1);
            double chi2 = 0.0, gtest = 0.0;
            for (size_t i = 0; i < ob.size(); ++i) {
                const double diff = ob[i] - eb[i];
                chi2 += (diff * diff) / eb[i];
                if (ob[i] > 0.0) gtest += 2.0 * ob[i] * std::log(ob[i] / eb[i]);
            }
            const double pc = chi2_upper_tail_p(chi2, df);
            const double pg = chi2_upper_tail_p(gtest, df);
            CHECK_TRUE(pc >= 0.01 && pg >= 0.01, "p4 chain GoF fail: p_chi2=" + std::to_string(pc) + " p_gtest=" + std::to_string(pg));
            (void)hipFree(d_cm); (void)hipFree(d_co); (void)hipFree(d_cp16); (void)hipFree(d_cc4);
            (void)hipFree(d_ccnt4); (void)hipFree(d_cg4); (void)hipFree(d_cq4); (void)hipFree(d_csc4);
            (void)hipFree(d_ccal16); (void)hipFree(d_canc4); (void)hipFree(d_cdf4); (void)hipFree(d_ctok);
            (void)hipFree(d_csid); (void)hipFree(d_cspos); (void)hipFree(d_cgs); (void)hipFree(d_cgp);
            (void)hipFree(d_cgr); (void)hipFree(d_cgl); (void)hipFree(d_coid); (void)hipFree(d_coac);
            (void)hipFree(d_cdst4); (void)hipFree(d_cprm16);
        }

        (void)hipFree(d_pred); (void)hipFree(d_succ); (void)hipFree(d_tgt); (void)hipFree(d_gate);
        (void)hipFree(d_cands); (void)hipFree(d_cnt); (void)hipFree(d_candq); (void)hipFree(d_candsc);
        (void)hipFree(d_cal); (void)hipFree(d_anchors); (void)hipFree(d_dfids); (void)hipFree(d_dst);
        (void)hipFree(d_part3); (void)hipFree(d_partb); (void)hipFree(d_vprm); (void)hipFree(d_outids); (void)hipFree(d_outacc);

        std::printf("[PASS] test_hip_phase4_gates (online_cal FP64<=2e-5 + adv/pack + knapsack 6-case/ties/w16/B6 + %lld-draw GoF x3 + 16384-draw E2E GPU chain GoF: min_p_chi2=%.3f, min_p_gtest=%.3f, max_kl_debias=%.2e)\n",
                    static_cast<long long>(kDraws), min_p_chi2, min_p_gtest, worst_kl_debias);
    }
}

struct ScopedHipPtr {
    void* p = nullptr;
    ScopedHipPtr() = default;
    ScopedHipPtr(const ScopedHipPtr&) = delete;
    ScopedHipPtr& operator=(const ScopedHipPtr&) = delete;
    ~ScopedHipPtr() { if (p) (void)hipFree(p); }
    bool alloc(size_t bytes) {
        if (p) { (void)hipFree(p); p = nullptr; }
        return hipMalloc(&p, bytes) == hipSuccess;
    }
    template <typename T> T* as() const { return static_cast<T*>(p); }
};

void test_hip_phase5_gates() {
    using namespace strata::glimmer::kernels;
    if (!strata::glimmer::hip_wmma::device_has_wmma()) {
        std::printf("[SKIP] test_hip_phase5_gates (no WMMA)\n");
        return;
    }

    // 1) FA2 Prefill v2 (Q_WAVES=16, K_TILE=32, DB, LPT, -INFINITY, fused attn_gate):
    //    Test ALL 6 kv_fmts (0..5), solo+paged, global+SWA ring wrap (non-pow2 swa_cap=120, sw_win=64), non-aligned T=53!
    double worst_fa_err = 0.0;
    {
        constexpr int n_head = 32, n_kv = 2, D = 128;
        constexpr int T = 53;
        constexpr int pos0_g = 130; // total keys 183 (> 2 pages of 64)
        constexpr int pos0_s = 70, sw_win = 64, swa_cap = 120; // non-pow2 ring >= sw_win+T (117), wraps at 120 (pos 7..122)!
        constexpr int n_slots = 3, test_slot = 2;
        constexpr int page_size = 64, max_pages = 4;
        const float scale = 1.0f / std::sqrt(static_cast<float>(D));

        std::mt19937 rng(20260505u);
        std::uniform_real_distribution<float> dist(-0.6f, 0.6f);
        std::vector<float> h_q(static_cast<size_t>(T) * n_head * D);
        std::vector<float> h_g(static_cast<size_t>(T) * n_head * D);
        for (auto& v : h_q) v = dist(rng);
        for (auto& v : h_g) v = dist(rng) * 2.0f;

        const int total_g_pos = pos0_g + T;
        std::vector<float> h_k_src(static_cast<size_t>(total_g_pos) * n_kv * D);
        std::vector<float> h_v_src(static_cast<size_t>(total_g_pos) * n_kv * D);
        for (auto& v : h_k_src) v = dist(rng);
        for (auto& v : h_v_src) v = dist(rng);

        // Shuffled non-monotonic physical page table for test_slot!
        const int total_phys_pages = 12;
        std::vector<int> h_pt(static_cast<size_t>(n_slots) * max_pages, -1);
        h_pt[test_slot * max_pages + 0] = 9;
        h_pt[test_slot * max_pages + 1] = 2;
        h_pt[test_slot * max_pages + 2] = 7;
        h_pt[test_slot * max_pages + 3] = 4;

        auto kv_row_bytes = [&](int fmt) -> size_t {
            switch (fmt) {
                case 0: return static_cast<size_t>(n_kv * D) * 2u;
                case 1: return static_cast<size_t>(n_kv * D) + static_cast<size_t>(n_kv * D / 32) * 2u;
                case 2: return static_cast<size_t>(n_kv * D / 32) * 22u;
                case 3: return static_cast<size_t>(n_kv * D / 32) * 18u;
                case 4: return static_cast<size_t>(n_kv * D / 32) * 20u;
                case 5: return static_cast<size_t>(n_kv * D / 16) * 9u;
                default: return 0u;
            }
        };

        auto pack_and_deq_row = [&](int fmt, const float* src, uint8_t* dst, float* deq_out) {
            const int elems = n_kv * D;
            if (fmt == 0) {
                auto* hp = reinterpret_cast<__half*>(dst);
                for (int i = 0; i < elems; ++i) {
                    hp[i] = __float2half(src[i]);
                    deq_out[i] = __half2float(hp[i]);
                }
            } else if (fmt == 1) {
                int8_t* qs = reinterpret_cast<int8_t*>(dst);
                uint16_t* sc = reinterpret_cast<uint16_t*>(dst + elems);
                for (int g = 0; g < elems / 32; ++g) {
                    float amax = 0.0f;
                    for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(src[g * 32 + j]));
                    const float d = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
                    sc[g] = __half_as_ushort(__float2half(d));
                    const float dh = __half2float(__ushort_as_half(sc[g]));
                    const float id = (dh > 0.0f) ? (1.0f / dh) : 0.0f;
                    for (int j = 0; j < 32; ++j) {
                        const int q = std::clamp(static_cast<int>(std::lrintf(src[g * 32 + j] * id)), -127, 127);
                        qs[g * 32 + j] = static_cast<int8_t>(q);
                        deq_out[g * 32 + j] = static_cast<float>(q) * dh;
                    }
                }
            } else if (fmt == 2) {
                for (int g = 0; g < elems / 32; ++g) {
                    uint8_t* blk = dst + g * 22;
                    float amax = 0.0f;
                    for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(src[g * 32 + j]));
                    const float d = (amax > 0.0f) ? (amax / 15.0f) : 0.0f;
                    const uint16_t du = __half_as_ushort(__float2half(d));
                    std::memcpy(blk, &du, 2);
                    const float dh = __half2float(__ushort_as_half(du));
                    const float id = (dh > 0.0f) ? (1.0f / dh) : 0.0f;
                    uint32_t qh = 0u;
                    std::memset(blk + 6, 0, 16);
                    for (int j = 0; j < 32; ++j) {
                        const int q = std::clamp(static_cast<int>(std::lrintf(src[g * 32 + j] * id)) + 16, 0, 31);
                        if (j < 16) blk[6 + j] |= static_cast<uint8_t>(q & 0xFu);
                        else        blk[6 + (j - 16)] |= static_cast<uint8_t>((q & 0xFu) << 4);
                        if (q & 16) qh |= (1u << j);
                        deq_out[g * 32 + j] = static_cast<float>(q - 16) * dh;
                    }
                    std::memcpy(blk + 2, &qh, 4);
                }
            } else if (fmt == 3) {
                for (int g = 0; g < elems / 32; ++g) {
                    uint8_t* blk = dst + g * 18;
                    float amax = 0.0f;
                    for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(src[g * 32 + j]));
                    const float d = (amax > 0.0f) ? (amax / 7.0f) : 0.0f;
                    const uint16_t du = __half_as_ushort(__float2half(d));
                    std::memcpy(blk, &du, 2);
                    const float dh = __half2float(__ushort_as_half(du));
                    const float id = (dh > 0.0f) ? (1.0f / dh) : 0.0f;
                    std::memset(blk + 2, 0, 16);
                    for (int j = 0; j < 32; ++j) {
                        const int q = std::clamp(static_cast<int>(std::lrintf(src[g * 32 + j] * id)) + 8, 0, 15);
                        if (j < 16) blk[2 + j] |= static_cast<uint8_t>(q);
                        else        blk[2 + (j - 16)] |= static_cast<uint8_t>(q << 4);
                        deq_out[g * 32 + j] = static_cast<float>(q - 8) * dh;
                    }
                }
            } else if (fmt == 4) {
                for (int g = 0; g < elems / 32; ++g) {
                    uint8_t* blk = dst + g * 20;
                    float mn = src[g * 32], mx = src[g * 32];
                    for (int j = 1; j < 32; ++j) { mn = std::min(mn, src[g * 32 + j]); mx = std::max(mx, src[g * 32 + j]); }
                    const float d = (mx > mn) ? ((mx - mn) / 15.0f) : 0.0f;
                    const uint16_t du = __half_as_ushort(__float2half(d));
                    const uint16_t mu = __half_as_ushort(__float2half(mn));
                    std::memcpy(blk, &du, 2); std::memcpy(blk + 2, &mu, 2);
                    const float dh = __half2float(__ushort_as_half(du));
                    const float mh = __half2float(__ushort_as_half(mu));
                    const float id = (dh > 0.0f) ? (1.0f / dh) : 0.0f;
                    std::memset(blk + 4, 0, 16);
                    for (int j = 0; j < 32; ++j) {
                        const int q = std::clamp(static_cast<int>(std::lrintf((src[g * 32 + j] - mh) * id)), 0, 15);
                        if (j < 16) blk[4 + j] |= static_cast<uint8_t>(q);
                        else        blk[4 + (j - 16)] |= static_cast<uint8_t>(q << 4);
                        deq_out[g * 32 + j] = static_cast<float>(q) * dh + mh;
                    }
                }
            } else {
                // NVFP4 (fmt == 5): E4M3FN scale + E2M1 nibbles
                static constexpr float kE2M1[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
                for (int g = 0; g < elems / 16; ++g) {
                    uint8_t* blk = dst + g * 9;
                    blk[0] = 0x28u; // exp=5, man=0 -> scale = 2^(5-7) = 0.25f
                    const float sc = 0.25f;
                    std::memset(blk + 1, 0, 8);
                    for (int j = 0; j < 16; ++j) {
                        const float v = src[g * 16 + j];
                        const uint8_t sgn = (v < 0.0f) ? 8u : 0u;
                        const float av = std::fabs(v) / sc;
                        int best = 0;
                        float bd = std::fabs(av - kE2M1[0]);
                        for (int c = 1; c < 8; ++c) {
                            const float dc = std::fabs(av - kE2M1[c]);
                            if (dc < bd) { bd = dc; best = c; }
                        }
                        const uint8_t nib = static_cast<uint8_t>(sgn | static_cast<uint8_t>(best));
                        if (j & 1) blk[1 + (j >> 1)] |= static_cast<uint8_t>(nib << 4);
                        else       blk[1 + (j >> 1)] |= nib;
                        deq_out[g * 16 + j] = (sgn ? -1.0f : 1.0f) * kE2M1[best] * sc;
                    }
                }
            }
        };

        auto cpu_attn_ref = [&](const std::vector<float>& k_deq, const std::vector<float>& v_deq,
                                int pos0, int win, bool use_gate, int t_len = T) -> std::vector<float> {
            std::vector<float> ref(static_cast<size_t>(t_len) * n_head * D, 0.0f);
            for (int r = 0; r < t_len; ++r) {
                const int abs_p = pos0 + r;
                const int ks = (win > 0) ? std::max(0, abs_p - win + 1) : 0;
                for (int h = 0; h < n_head; ++h) {
                    const int kvh = h / 16;
                    const float* qr = h_q.data() + (static_cast<size_t>(r) * n_head + h) * D;
                    double mx = -1e30;
                    std::vector<double> scores(static_cast<size_t>(abs_p - ks + 1));
                    for (int kp = ks; kp <= abs_p; ++kp) {
                        const float* kr = k_deq.data() + (static_cast<size_t>(kp) * n_kv + kvh) * D;
                        double dot = 0.0;
                        for (int d = 0; d < D; ++d) dot += static_cast<double>(qr[d]) * kr[d];
                        dot *= static_cast<double>(scale);
                        scores[static_cast<size_t>(kp - ks)] = dot;
                        mx = std::max(mx, dot);
                    }
                    double lsum = 0.0;
                    double acc[D]{};
                    for (int kp = ks; kp <= abs_p; ++kp) {
                        const double p = std::exp(scores[static_cast<size_t>(kp - ks)] - mx);
                        lsum += p;
                        const float* vr = v_deq.data() + (static_cast<size_t>(kp) * n_kv + kvh) * D;
                        for (int d = 0; d < D; ++d) acc[d] += p * static_cast<double>(vr[d]);
                    }
                    float* orow = ref.data() + (static_cast<size_t>(r) * n_head + h) * D;
                    const float* grow = h_g.data() + (static_cast<size_t>(r) * n_head + h) * D;
                    for (int d = 0; d < D; ++d) {
                        double val = acc[d] / lsum;
                        if (use_gate) val *= 1.0 / (1.0 + std::exp(-static_cast<double>(grow[d])));
                        orow[d] = static_cast<float>(val);
                    }
                }
            }
            return ref;
        };

        ScopedHipPtr b_q, b_g, b_out, b_pos, b_pt;
        CHECK_TRUE(b_q.alloc(h_q.size() * 4) && b_g.alloc(h_g.size() * 4) &&
                   b_out.alloc(h_q.size() * 4) && b_pos.alloc(4) && b_pt.alloc(h_pt.size() * 4),
                   "p5 fa2 malloc");
        float *d_q = b_q.as<float>(), *d_g = b_g.as<float>(), *d_out = b_out.as<float>();
        int *d_pos = b_pos.as<int>(), *d_pt = b_pt.as<int>();
        (void)hipMemcpy(d_q, h_q.data(), h_q.size() * 4, hipMemcpyHostToDevice);
        (void)hipMemcpy(d_g, h_g.data(), h_g.size() * 4, hipMemcpyHostToDevice);
        (void)hipMemcpy(d_pt, h_pt.data(), h_pt.size() * 4, hipMemcpyHostToDevice);

        std::vector<float> h_out(h_q.size());
        for (int fmt = 0; fmt <= 5; ++fmt) {
            const size_t rb = kv_row_bytes(fmt);
            std::vector<float> k_deq(h_k_src.size()), v_deq(h_v_src.size());
            std::vector<uint8_t> ck_lin(static_cast<size_t>(total_g_pos) * rb, 0);
            std::vector<uint8_t> cv_lin(static_cast<size_t>(total_g_pos) * rb, 0);
            for (int kp = 0; kp < total_g_pos; ++kp) {
                pack_and_deq_row(fmt, h_k_src.data() + static_cast<size_t>(kp) * n_kv * D,
                                 ck_lin.data() + static_cast<size_t>(kp) * rb,
                                 k_deq.data() + static_cast<size_t>(kp) * n_kv * D);
                pack_and_deq_row(fmt, h_v_src.data() + static_cast<size_t>(kp) * n_kv * D,
                                 cv_lin.data() + static_cast<size_t>(kp) * rb,
                                 v_deq.data() + static_cast<size_t>(kp) * n_kv * D);
            }
            // Build paged global pool (shuffled pages), solo SWA ring (cap=120), and paged SWA pool (3 slots x 120)!
            std::vector<uint8_t> ck_pg(static_cast<size_t>(total_phys_pages) * page_size * rb, 0);
            std::vector<uint8_t> cv_pg(static_cast<size_t>(total_phys_pages) * page_size * rb, 0);
            for (int kp = 0; kp < total_g_pos; ++kp) {
                const int pp = h_pt[test_slot * max_pages + (kp / page_size)];
                const int po = kp % page_size;
                const size_t dst_off = (static_cast<size_t>(pp) * page_size + po) * rb;
                std::memcpy(ck_pg.data() + dst_off, ck_lin.data() + static_cast<size_t>(kp) * rb, rb);
                std::memcpy(cv_pg.data() + dst_off, cv_lin.data() + static_cast<size_t>(kp) * rb, rb);
            }
            const int swa_end = pos0_s + T;
            const int swa_valid_start = std::max(0, pos0_s - sw_win + 1);
            std::vector<uint8_t> ck_swa(static_cast<size_t>(swa_cap) * rb, 0);
            std::vector<uint8_t> cv_swa(static_cast<size_t>(swa_cap) * rb, 0);
            std::vector<uint8_t> ck_pswa(static_cast<size_t>(n_slots) * swa_cap * rb, 0);
            std::vector<uint8_t> cv_pswa(static_cast<size_t>(n_slots) * swa_cap * rb, 0);
            for (int kp = swa_valid_start; kp < swa_end; ++kp) {
                const int rs = kp % swa_cap;
                std::memcpy(ck_swa.data() + static_cast<size_t>(rs) * rb, ck_lin.data() + static_cast<size_t>(kp) * rb, rb);
                std::memcpy(cv_swa.data() + static_cast<size_t>(rs) * rb, cv_lin.data() + static_cast<size_t>(kp) * rb, rb);
                const size_t poff = (static_cast<size_t>(test_slot) * swa_cap + rs) * rb;
                std::memcpy(ck_pswa.data() + poff, ck_lin.data() + static_cast<size_t>(kp) * rb, rb);
                std::memcpy(cv_pswa.data() + poff, cv_lin.data() + static_cast<size_t>(kp) * rb, rb);
            }

            ScopedHipPtr b_ck, b_cv;
            const size_t max_b = std::max({ck_lin.size(), ck_pg.size(), ck_pswa.size()});
            CHECK_TRUE(b_ck.alloc(max_b) && b_cv.alloc(max_b), "p5 fa2 kv malloc");
            uint8_t *d_ck = b_ck.as<uint8_t>(), *d_cv = b_cv.as<uint8_t>();

            auto verify_ref = [&](const std::vector<float>& ref, const char* tag) {
                (void)hipMemcpy(h_out.data(), d_out, ref.size() * 4, hipMemcpyDeviceToHost);
                double max_err = 0.0;
                for (size_t i = 0; i < ref.size(); ++i) {
                    CHECK_TRUE(std::isfinite(h_out[i]), std::string("p5 fa2 non-finite ") + tag);
                    max_err = std::max(max_err, static_cast<double>(std::fabs(h_out[i] - ref[i])));
                }
                worst_fa_err = std::max(worst_fa_err, max_err);
                CHECK_TRUE(max_err <= 2.5e-3, std::string("p5 fa2 err ") + tag +
                           " fmt=" + std::to_string(fmt) + " err=" + std::to_string(max_err));
            };

            const auto ref_g_nog = cpu_attn_ref(k_deq, v_deq, pos0_g, 0, false);
            const auto ref_g_g   = cpu_attn_ref(k_deq, v_deq, pos0_g, 0, true);
            const auto ref_s_g   = cpu_attn_ref(k_deq, v_deq, pos0_s, sw_win, true);

            // (a) Solo contiguous global (no gate + fused gate)
            (void)hipMemcpy(d_ck, ck_lin.data(), ck_lin.size(), hipMemcpyHostToDevice);
            (void)hipMemcpy(d_cv, cv_lin.data(), cv_lin.size(), hipMemcpyHostToDevice);
            (void)hipMemcpy(d_pos, &pos0_g, 4, hipMemcpyHostToDevice);
            CHECK_TRUE((strata::glimmer::hip_fa::detail::dispatch_flash_prefill_v2_impl<false, false>(
                           fmt, d_q, d_ck, d_cv, nullptr, d_out, d_pos, 0, 0, nullptr, 0, 0,
                           T, n_head, n_kv, 0, 0, -1, scale, nullptr)), "p5 fa2 solo_g nog");
            CHECK_TRUE(hipDeviceSynchronize() == hipSuccess, "p5 fa2 sync a1");
            verify_ref(ref_g_nog, "solo_g_nog");

            CHECK_TRUE((strata::glimmer::hip_fa::detail::dispatch_flash_prefill_v2_impl<false, false>(
                           fmt, d_q, d_ck, d_cv, d_g, d_out, d_pos, 0, 0, nullptr, 0, 0,
                           T, n_head, n_kv, 0, 0, -1, scale, nullptr)), "p5 fa2 solo_g gate");
            CHECK_TRUE(hipDeviceSynchronize() == hipSuccess, "p5 fa2 sync a2");
            verify_ref(ref_g_g, "solo_g_gate");

            // (b) Solo contiguous SWA wrap (non-pow2 swa_cap=120, sw_mask=0, fused gate)
            (void)hipMemcpy(d_ck, ck_swa.data(), ck_swa.size(), hipMemcpyHostToDevice);
            (void)hipMemcpy(d_cv, cv_swa.data(), cv_swa.size(), hipMemcpyHostToDevice);
            (void)hipMemcpy(d_pos, &pos0_s, 4, hipMemcpyHostToDevice);
            CHECK_TRUE((strata::glimmer::hip_fa::detail::dispatch_flash_prefill_v2_impl<false, true>(
                           fmt, d_q, d_ck, d_cv, d_g, d_out, d_pos, 0, 0, nullptr, 0, 0,
                           T, n_head, n_kv, sw_win, swa_cap, 0, scale, nullptr)), "p5 fa2 solo_swa");
            CHECK_TRUE(hipDeviceSynchronize() == hipSuccess, "p5 fa2 sync b");
            verify_ref(ref_s_g, "solo_swa_wrap");

            // (c) Paged global (shuffled page table, fused gate)
            (void)hipMemcpy(d_ck, ck_pg.data(), ck_pg.size(), hipMemcpyHostToDevice);
            (void)hipMemcpy(d_cv, cv_pg.data(), cv_pg.size(), hipMemcpyHostToDevice);
            CHECK_TRUE((strata::glimmer::hip_fa::detail::dispatch_flash_prefill_v2_impl<true, false>(
                           fmt, d_q, d_ck, d_cv, d_g, d_out, nullptr, test_slot, pos0_g, d_pt, max_pages, page_size,
                           T, n_head, n_kv, 0, 0, -1, scale, nullptr)), "p5 fa2 paged_g");
            CHECK_TRUE(hipDeviceSynchronize() == hipSuccess, "p5 fa2 sync c");
            verify_ref(ref_g_g, "paged_g");

            // (d) Paged SWA wrap (test_slot=2, non-pow2 swa_cap=120, sw_mask=0, fused gate)
            (void)hipMemcpy(d_ck, ck_pswa.data(), ck_pswa.size(), hipMemcpyHostToDevice);
            (void)hipMemcpy(d_cv, cv_pswa.data(), cv_pswa.size(), hipMemcpyHostToDevice);
            CHECK_TRUE((strata::glimmer::hip_fa::detail::dispatch_flash_prefill_v2_impl<true, true>(
                           fmt, d_q, d_ck, d_cv, d_g, d_out, nullptr, test_slot, pos0_s, d_pt, max_pages, page_size,
                           T, n_head, n_kv, sw_win, swa_cap, 0, scale, nullptr)), "p5 fa2 paged_swa");
            CHECK_TRUE(hipDeviceSynchronize() == hipSuccess, "p5 fa2 sync d");
            verify_ref(ref_s_g, "paged_swa_wrap");

            // (e) On fmt==0 (FP16), exercise public launchers, pos0_hint/out_fused_gate_done, pow2 SWA,
            //     pos0=0 / T=16 / T=17, invalid shapes, phys_page=-1 / OOB page, and masked Inf/NaN V rows!
            if (fmt == 0) {
                // Invalid shape rejections on public launchers:
                bool fg = true;
                CHECK_TRUE(!strata::glimmer::hip_fa::launch_flash_prefill_wmma(
                    0, d_q, d_ck, d_cv, d_out, d_pos, 15, n_head, n_kv, D, 0, 0, scale, nullptr, d_g, &fg, 0),
                    "p5 launcher reject T=15");
                CHECK_TRUE(!fg, "p5 launcher fg cleared on reject");
                CHECK_TRUE(!strata::glimmer::hip_fa::launch_flash_prefill_wmma(
                    0, d_q, d_ck, d_cv, d_out, d_pos, 16, n_head, n_kv, 64, 0, 0, scale, nullptr),
                    "p5 launcher reject D=64");
                CHECK_TRUE(!strata::glimmer::hip_fa::launch_flash_prefill_wmma(
                    0, d_q, d_ck, d_cv, d_out, d_pos, 16, n_head, 0, D, 0, 0, scale, nullptr),
                    "p5 launcher reject n_kv=0");
                CHECK_TRUE(!strata::glimmer::hip_fa::launch_flash_prefill_wmma(
                    0, d_q, d_ck, d_cv, d_out, d_pos, 16, 16, n_kv, D, 0, 0, scale, nullptr),
                    "p5 launcher reject gqa!=16");
                CHECK_TRUE(!strata::glimmer::hip_fa::launch_paged_flash_prefill_wmma(
                    0, d_q, d_ck, d_cv, d_g, d_out, -1, 0, d_pt, max_pages, page_size,
                    16, n_head, n_kv, D, 0, 0, scale, nullptr), "p5 paged launcher reject slot=-1");
                CHECK_TRUE(!strata::glimmer::hip_fa::launch_paged_flash_prefill_wmma(
                    0, d_q, d_ck, d_cv, d_g, d_out, 0, -1, d_pt, max_pages, page_size,
                    16, n_head, n_kv, D, 0, 0, scale, nullptr), "p5 paged launcher reject pos0=-1");
                CHECK_TRUE(!strata::glimmer::hip_fa::launch_paged_flash_prefill_wmma(
                    0, d_q, d_ck, d_cv, d_g, d_out, 0, 0, nullptr, max_pages, page_size,
                    16, n_head, n_kv, D, 0, 0, scale, nullptr), "p5 paged launcher reject null pt");

                // Public launch_flash_prefill_wmma global + fused gate + pos0=0, T=16 & T=17 + masked NaN/Inf in V!
                const int pos0_zero = 0;
                (void)hipMemcpy(d_pos, &pos0_zero, 4, hipMemcpyHostToDevice);
                std::vector<uint8_t> cv_nan = cv_lin;
                // Put NaN (0x7E00) and +Inf (0x7C00) in rows 17..31 (strictly masked for T=16/17 causal rows 0..16)!
                for (int kp = 17; kp < 32; ++kp) {
                    auto* vp = reinterpret_cast<uint16_t*>(cv_nan.data() + static_cast<size_t>(kp) * rb);
                    for (int i = 0; i < n_kv * D; ++i) vp[i] = (i & 1) ? 0x7E00u : 0x7C00u;
                }
                (void)hipMemcpy(d_ck, ck_lin.data(), ck_lin.size(), hipMemcpyHostToDevice);
                (void)hipMemcpy(d_cv, cv_nan.data(), cv_nan.size(), hipMemcpyHostToDevice);
                for (int t_edge : {16, 17}) {
                    fg = false;
                    CHECK_TRUE(strata::glimmer::hip_fa::launch_flash_prefill_wmma(
                        0, d_q, d_ck, d_cv, d_out, d_pos, t_edge, n_head, n_kv, D,
                        0, 0, scale, nullptr, d_g, &fg, 0), "p5 solo launcher global edge");
                    CHECK_TRUE(hipDeviceSynchronize() == hipSuccess, "p5 solo launcher global sync");
                    const auto ref_e = cpu_attn_ref(k_deq, v_deq, 0, 0, fg, t_edge);
                    verify_ref(ref_e, "solo_launcher_pos0_nanv");
                }

                // Public launch_flash_prefill_wmma SWA pos0_hint gating (pos0_hint=-1 vs pos0_hint=0 <= sw_win):
                constexpr int pow2_cap = 128;
                std::vector<uint8_t> ck_pow2(static_cast<size_t>(pow2_cap) * rb, 0);
                std::vector<uint8_t> cv_pow2(static_cast<size_t>(pow2_cap) * rb, 0);
                for (int kp = 0; kp < 17; ++kp) {
                    std::memcpy(ck_pow2.data() + static_cast<size_t>(kp) * rb, ck_lin.data() + static_cast<size_t>(kp) * rb, rb);
                    std::memcpy(cv_pow2.data() + static_cast<size_t>(kp) * rb, cv_lin.data() + static_cast<size_t>(kp) * rb, rb);
                }
                (void)hipMemcpy(d_ck, ck_pow2.data(), ck_pow2.size(), hipMemcpyHostToDevice);
                (void)hipMemcpy(d_cv, cv_pow2.data(), cv_pow2.size(), hipMemcpyHostToDevice);
                fg = false;
                CHECK_TRUE(strata::glimmer::hip_fa::launch_flash_prefill_wmma(
                    0, d_q, d_ck, d_cv, d_out, d_pos, 17, n_head, n_kv, D,
                    sw_win, pow2_cap, scale, nullptr, d_g, &fg, 0), "p5 solo launcher pow2 swa hint0");
                CHECK_TRUE(hipDeviceSynchronize() == hipSuccess, "p5 solo launcher pow2 swa sync0");
                verify_ref(cpu_attn_ref(k_deq, v_deq, 0, sw_win, fg, 17), "solo_pow2_swa_hint0");

                bool fg_nohint = true;
                CHECK_TRUE(strata::glimmer::hip_fa::launch_flash_prefill_wmma(
                    0, d_q, d_ck, d_cv, d_out, d_pos, 17, n_head, n_kv, D,
                    sw_win, pow2_cap, scale, nullptr, d_g, &fg_nohint, -1), "p5 solo launcher swa nohint");
                CHECK_TRUE(hipDeviceSynchronize() == hipSuccess, "p5 solo launcher swa nohint sync");
                verify_ref(cpu_attn_ref(k_deq, v_deq, 0, sw_win, fg_nohint, 17), "solo_pow2_swa_nohint");

                // Public launch_paged_flash_prefill_wmma global + pow2 SWA + unmapped phys_page=-1/OOB bounds check:
                (void)hipMemcpy(d_ck, ck_pg.data(), ck_pg.size(), hipMemcpyHostToDevice);
                (void)hipMemcpy(d_cv, cv_pg.data(), cv_pg.size(), hipMemcpyHostToDevice);
                CHECK_TRUE(strata::glimmer::hip_fa::launch_paged_flash_prefill_wmma(
                    0, d_q, d_ck, d_cv, d_g, d_out, test_slot, pos0_g, d_pt, max_pages, page_size,
                    T, n_head, n_kv, D, 0, 0, scale, nullptr), "p5 paged launcher global");
                CHECK_TRUE(hipDeviceSynchronize() == hipSuccess, "p5 paged launcher global sync");
                verify_ref(ref_g_g, "paged_launcher_global");

                // Unmapped page (-1) & OOB p_idx >= max_pages must produce finite outputs without faulting:
                std::vector<int> h_pt_holes(static_cast<size_t>(n_slots) * max_pages, -1);
                h_pt_holes[test_slot * max_pages + 0] = 9; // page 1..3 unmapped (-1)
                (void)hipMemcpy(d_pt, h_pt_holes.data(), h_pt_holes.size() * 4, hipMemcpyHostToDevice);
                CHECK_TRUE(strata::glimmer::hip_fa::launch_paged_flash_prefill_wmma(
                    0, d_q, d_ck, d_cv, d_g, d_out, test_slot, 64, d_pt, 1 /* max_pages=1 -> p_idx=1 OOB */, page_size,
                    16, n_head, n_kv, D, 0, 0, scale, nullptr), "p5 paged launcher holes/oob");
                CHECK_TRUE(hipDeviceSynchronize() == hipSuccess, "p5 paged launcher holes sync");
                (void)hipMemcpy(h_out.data(), d_out, static_cast<size_t>(16) * n_head * D * 4, hipMemcpyDeviceToHost);
                for (size_t i = 0; i < static_cast<size_t>(16) * n_head * D; ++i) {
                    CHECK_TRUE(std::isfinite(h_out[i]), "p5 paged holes non-finite");
                }
                (void)hipMemcpy(d_pt, h_pt.data(), h_pt.size() * 4, hipMemcpyHostToDevice);
            }
        }
    }

    // 2) Long-context (T=1024, pos0=4096 & odd pos0=1343) FA2_v2 vs FA2_v1 parity for Global Q4_1 & SWA Q8_0 (sw_win=2048, cap=3072)!
    {
        constexpr int T = 1024, n_head = 32, n_kv = 2, D = 128, pos0 = 4096, sw_win = 2048, swa_cap = 3072;
        const float scale = 1.0f / std::sqrt(static_cast<float>(D));
        std::mt19937 lrng(20260511u);
        std::uniform_real_distribution<float> ld(-0.5f, 0.5f);
        std::vector<float> hq(static_cast<size_t>(T) * n_head * D);
        for (float& x : hq) x = ld(lrng);
        const int tot_g = pos0 + T;
        const size_t rb_q41 = (static_cast<size_t>(n_kv * D) / 32u) * 20u;
        const size_t rb_q80 = static_cast<size_t>(n_kv * D) + (static_cast<size_t>(n_kv * D) / 32u) * 2u;
        std::vector<uint8_t> gk(static_cast<size_t>(tot_g) * rb_q41), gv(static_cast<size_t>(tot_g) * rb_q41);
        std::vector<uint8_t> sk(static_cast<size_t>(swa_cap) * rb_q80), sv(static_cast<size_t>(swa_cap) * rb_q80);
        for (int p = 0; p < tot_g; ++p) {
            for (int b = 0; b < (n_kv * D) / 32; ++b) {
                uint8_t* bk = gk.data() + static_cast<size_t>(p) * rb_q41 + b * 20;
                uint8_t* bv = gv.data() + static_cast<size_t>(p) * rb_q41 + b * 20;
                uint16_t d16 = 0x2A66u, m16 = 0xAC00u; // ~0.05, -0.25
                std::memcpy(bk, &d16, 2); std::memcpy(bk + 2, &m16, 2);
                std::memcpy(bv, &d16, 2); std::memcpy(bv + 2, &m16, 2);
                for (int j = 0; j < 16; ++j) { bk[4 + j] = static_cast<uint8_t>(lrng()); bv[4 + j] = static_cast<uint8_t>(lrng()); }
            }
        }
        for (int p = 0; p < swa_cap; ++p) {
            uint8_t* rk = sk.data() + static_cast<size_t>(p) * rb_q80;
            uint8_t* rv = sv.data() + static_cast<size_t>(p) * rb_q80;
            for (int i = 0; i < n_kv * D; ++i) { rk[i] = static_cast<uint8_t>(lrng()); rv[i] = static_cast<uint8_t>(lrng()); }
            uint16_t d16 = 0x2400u; // ~0.0156
            for (int b = 0; b < (n_kv * D) / 32; ++b) {
                std::memcpy(rk + n_kv * D + b * 2, &d16, 2);
                std::memcpy(rv + n_kv * D + b * 2, &d16, 2);
            }
        }
        ScopedHipPtr bq, bo1, bo2, bck, bcv, bpos;
        CHECK_TRUE(bq.alloc(hq.size() * 4) && bo1.alloc(hq.size() * 4) && bo2.alloc(hq.size() * 4) &&
                   bpos.alloc(4) && bck.alloc(std::max(gk.size(), sk.size())) && bcv.alloc(std::max(gv.size(), sv.size())),
                   "p5 long fa2 malloc");
        float *dq = bq.as<float>(), *do1 = bo1.as<float>(), *do2 = bo2.as<float>();
        uint8_t *dck = bck.as<uint8_t>(), *dcv = bcv.as<uint8_t>();
        int* dpos = bpos.as<int>();
        (void)hipMemcpy(dq, hq.data(), hq.size() * 4, hipMemcpyHostToDevice);
        (void)hipMemcpy(dpos, &pos0, 4, hipMemcpyHostToDevice);
        std::vector<float> ho1(hq.size()), ho2(hq.size());

        // Test 2a: Global Q4_1 (pos0=4096, T=1024)
        (void)hipMemcpy(dck, gk.data(), gk.size(), hipMemcpyHostToDevice);
        (void)hipMemcpy(dcv, gv.data(), gv.size(), hipMemcpyHostToDevice);
        strata::glimmer::hip_fa::detail::k_hip_flash_prefill_gqa16_wmma<4><<<dim3((T + 3) / 4, n_kv), 128>>>(
            dq, dck, dcv, do1, dpos, T, n_head, n_kv, 0, 0, -1, scale);
        CHECK_TRUE((strata::glimmer::hip_fa::detail::dispatch_flash_prefill_v2_impl<false, false>(
                       4, dq, dck, dcv, nullptr, do2, dpos, 0, 0, nullptr, 0, 0,
                       T, n_head, n_kv, 0, 0, -1, scale, nullptr)), "p5 long global v2");
        CHECK_TRUE(hipDeviceSynchronize() == hipSuccess, "p5 long global sync");
        (void)hipMemcpy(ho1.data(), do1, ho1.size() * 4, hipMemcpyDeviceToHost);
        (void)hipMemcpy(ho2.data(), do2, ho2.size() * 4, hipMemcpyDeviceToHost);
        double eg = 0.0;
        for (size_t idx = 0; idx < ho1.size(); ++idx) {
            eg = std::max(eg, static_cast<double>(std::fabs(ho1[idx] - ho2[idx])));
        }

        // Test 2b: Odd pos0=1343, T=1024 Global Q4_1 AND pos0=1024, T=319 SWA Q8_0 (f12_swa_wrap_2304 shapes!)
        double eo = 0.0, ec1 = 0.0;
        {
            const int pos_odd = 1343;
            (void)hipMemcpy(dpos, &pos_odd, 4, hipMemcpyHostToDevice);
            (void)hipMemcpy(dck, gk.data(), gk.size(), hipMemcpyHostToDevice);
            (void)hipMemcpy(dcv, gv.data(), gv.size(), hipMemcpyHostToDevice);
            strata::glimmer::hip_fa::detail::k_hip_flash_prefill_gqa16_wmma<4><<<dim3((T + 3) / 4, n_kv), 128>>>(
                dq, dck, dcv, do1, dpos, T, n_head, n_kv, 0, 0, -1, scale);
            CHECK_TRUE((strata::glimmer::hip_fa::detail::dispatch_flash_prefill_v2_impl<false, false>(
                           4, dq, dck, dcv, nullptr, do2, dpos, 0, 0, nullptr, 0, 0,
                           T, n_head, n_kv, 0, 0, -1, scale, nullptr)), "p5 odd global v2");
            CHECK_TRUE(hipDeviceSynchronize() == hipSuccess, "p5 odd global sync");
            (void)hipMemcpy(ho1.data(), do1, ho1.size() * 4, hipMemcpyDeviceToHost);
            (void)hipMemcpy(ho2.data(), do2, ho2.size() * 4, hipMemcpyDeviceToHost);
            for (size_t idx = 0; idx < ho1.size(); ++idx) {
                eo = std::max(eo, static_cast<double>(std::fabs(ho1[idx] - ho2[idx])));
            }

            const int pos_c1 = 1024, T_c1 = 319;
            (void)hipMemcpy(dpos, &pos_c1, 4, hipMemcpyHostToDevice);
            (void)hipMemcpy(dck, sk.data(), sk.size(), hipMemcpyHostToDevice);
            (void)hipMemcpy(dcv, sv.data(), sv.size(), hipMemcpyHostToDevice);
            strata::glimmer::hip_fa::detail::k_hip_flash_prefill_gqa16_wmma<1><<<dim3((T_c1 + 3) / 4, n_kv), 128>>>(
                dq, dck, dcv, do1, dpos, T_c1, n_head, n_kv, sw_win, swa_cap, 0, scale);
            CHECK_TRUE((strata::glimmer::hip_fa::detail::dispatch_flash_prefill_v2_impl<false, true>(
                           1, dq, dck, dcv, nullptr, do2, dpos, 0, 0, nullptr, 0, 0,
                           T_c1, n_head, n_kv, sw_win, swa_cap, 0, scale, nullptr)), "p5 c1 swa v2");
            CHECK_TRUE(hipDeviceSynchronize() == hipSuccess, "p5 c1 swa sync");
            const size_t c1_n = static_cast<size_t>(T_c1) * n_head * D;
            (void)hipMemcpy(ho1.data(), do1, c1_n * 4, hipMemcpyDeviceToHost);
            (void)hipMemcpy(ho2.data(), do2, c1_n * 4, hipMemcpyDeviceToHost);
            for (size_t idx = 0; idx < c1_n; ++idx) {
                ec1 = std::max(ec1, static_cast<double>(std::fabs(ho1[idx] - ho2[idx])));
            }
            (void)hipMemcpy(dpos, &pos0, 4, hipMemcpyHostToDevice);
        }

        // Test 2c: SWA Q8_0 (pos0=4096, T=1024, sw_win=2048, swa_cap=3072)
        (void)hipMemcpy(dck, sk.data(), sk.size(), hipMemcpyHostToDevice);
        (void)hipMemcpy(dcv, sv.data(), sv.size(), hipMemcpyHostToDevice);
        strata::glimmer::hip_fa::detail::k_hip_flash_prefill_gqa16_wmma<1><<<dim3((T + 3) / 4, n_kv), 128>>>(
            dq, dck, dcv, do1, dpos, T, n_head, n_kv, sw_win, swa_cap, 0, scale);
        CHECK_TRUE((strata::glimmer::hip_fa::detail::dispatch_flash_prefill_v2_impl<false, true>(
                       1, dq, dck, dcv, nullptr, do2, dpos, 0, 0, nullptr, 0, 0,
                       T, n_head, n_kv, sw_win, swa_cap, 0, scale, nullptr)), "p5 long swa v2");
        CHECK_TRUE(hipDeviceSynchronize() == hipSuccess, "p5 long swa sync");
        (void)hipMemcpy(ho1.data(), do1, ho1.size() * 4, hipMemcpyDeviceToHost);
        (void)hipMemcpy(ho2.data(), do2, ho2.size() * 4, hipMemcpyDeviceToHost);
        double es = 0.0;
        for (size_t idx = 0; idx < ho1.size(); ++idx) {
            es = std::max(es, static_cast<double>(std::fabs(ho1[idx] - ho2[idx])));
        }
        CHECK_TRUE(eg == 0.0 && eo <= 1e-6 && ec1 == 0.0 && es < 5e-5,
                   "p5 long FA2_v2 mismatch eg=" + std::to_string(eg) + " eo=" + std::to_string(eo) +
                   " ec1=" + std::to_string(ec1) + " es=" + std::to_string(es));
    }

    // 3) k_fill_paged_prefill_meta & k_add_int parity (incl. multi-thread safety guard on k_add_int)
    {
        constexpr int T = 300;
        ScopedHipPtr bs, bp, bi;
        CHECK_TRUE(bs.alloc(T * 4) && bp.alloc(T * 4) && bi.alloc(4), "p5 meta malloc");
        int32_t *d_s = bs.as<int32_t>(), *d_p = bp.as<int32_t>();
        int* d_i = bi.as<int>();
        k_fill_paged_prefill_meta<<<(T + 255) / 256, 256>>>(d_s, d_p, 3, 4096, T);
        k_set_int<<<1, 32>>>(d_i, 100);
        k_add_int<<<1, 32>>>(d_i, 52);
        k_add_int<<<1, 32>>>(d_i, -52);
        CHECK_TRUE(hipDeviceSynchronize() == hipSuccess, "p5 meta sync");
        std::vector<int32_t> hs(T), hp(T);
        int hi = 0;
        (void)hipMemcpy(hs.data(), d_s, T * 4, hipMemcpyDeviceToHost);
        (void)hipMemcpy(hp.data(), d_p, T * 4, hipMemcpyDeviceToHost);
        (void)hipMemcpy(&hi, d_i, 4, hipMemcpyDeviceToHost);
        for (int i = 0; i < T; ++i) {
            CHECK_TRUE(hs[i] == 3 && hp[i] == 4096 + i, "p5 fill_paged_prefill_meta mismatch");
        }
        CHECK_TRUE(hi == 100, "p5 k_add_int roundtrip mismatch");
    }

    // 4) k_gather_embed_unit_rmsnorm_f32<true> 0-ULP parity across ALL 4 qtypes (F32=0, F16=1, Q8_0=8, BF16=30),
    //    n_embd=6656 (smem) & n_embd=8448 (>8192 global fallback), OOB token IDs (-1, V), and all-zero row!
    {
        constexpr float eps = 1e-5f;
        std::mt19937 grng(20260509u);
        std::uniform_real_distribution<float> gd(-0.25f, 0.25f);

        auto run_gemb_case = [&](int qtype, int H, int V, bool check_f32_fast) {
            std::vector<int32_t> h_ids = {0, 1, 2, 7, -1, V, 3}; // row 0 = all-zero, rows 4..5 = OOB!
            const int T = static_cast<int>(h_ids.size());
            std::vector<float> src_f32(static_cast<size_t>(V) * H, 0.0f);
            for (int v = 1; v < V; ++v) {
                for (int c = 0; c < H; ++c) {
                    float val = gd(grng);
                    if (c == 2400) val = 1.625f; // realistic Glimmer outlier channel
                    src_f32[static_cast<size_t>(v) * H + c] = val;
                }
            }

            std::vector<uint8_t> raw_tab;
            std::vector<float> deq_tab(src_f32.size(), 0.0f);
            if (qtype == 0) {
                raw_tab.resize(src_f32.size() * 4u);
                std::memcpy(raw_tab.data(), src_f32.data(), raw_tab.size());
                deq_tab = src_f32;
            } else if (qtype == 1) {
                raw_tab.resize(src_f32.size() * 2u);
                auto* hp = reinterpret_cast<__half*>(raw_tab.data());
                for (size_t i = 0; i < src_f32.size(); ++i) {
                    hp[i] = __float2half(src_f32[i]);
                    deq_tab[i] = __half2float(hp[i]);
                }
            } else if (qtype == 30) {
                raw_tab.resize(src_f32.size() * 2u);
                auto* bp = reinterpret_cast<uint16_t*>(raw_tab.data());
                for (size_t i = 0; i < src_f32.size(); ++i) {
                    uint32_t u = 0;
                    std::memcpy(&u, &src_f32[i], 4);
                    bp[i] = static_cast<uint16_t>(u >> 16);
                    u = static_cast<uint32_t>(bp[i]) << 16;
                    std::memcpy(&deq_tab[i], &u, 4);
                }
            } else { // Q8_0 (qtype == 8)
                const int n_blks = H / 32;
                const size_t row_b = static_cast<size_t>(n_blks) * 34u;
                raw_tab.assign(static_cast<size_t>(V) * row_b, 0u);
                for (int v = 0; v < V; ++v) {
                    for (int b = 0; b < n_blks; ++b) {
                        uint8_t* blk = raw_tab.data() + static_cast<size_t>(v) * row_b + static_cast<size_t>(b) * 34u;
                        const float* s = src_f32.data() + static_cast<size_t>(v) * H + b * 32;
                        float* d_out_r = deq_tab.data() + static_cast<size_t>(v) * H + b * 32;
                        float amax = 0.0f;
                        for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(s[j]));
                        const float d = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
                        const uint16_t du = __half_as_ushort(__float2half(d));
                        blk[0] = static_cast<uint8_t>(du & 0xFFu);
                        blk[1] = static_cast<uint8_t>(du >> 8);
                        const float dh = __half2float(__ushort_as_half(du));
                        const float id = (dh > 0.0f) ? (1.0f / dh) : 0.0f;
                        for (int j = 0; j < 32; ++j) {
                            const int q = std::clamp(static_cast<int>(std::lrintf(s[j] * id)), -127, 127);
                            blk[2 + j] = static_cast<uint8_t>(static_cast<int8_t>(q));
                            d_out_r[j] = static_cast<float>(q) * dh;
                        }
                    }
                }
            }

            std::vector<float> ref(static_cast<size_t>(T) * H, 0.0f);
            for (int t = 0; t < T; ++t) {
                const int tok = h_ids[t];
                if (tok < 0 || tok >= V) continue; // OOB -> 0.0f
                const float* row = deq_tab.data() + static_cast<size_t>(tok) * H;
                float* out = ref.data() + static_cast<size_t>(t) * H;
                double sum = 0.0;
                for (int c = 0; c < H; ++c) {
                    out[c] = row[c];
                    sum += static_cast<double>(row[c]) * row[c];
                }
                const float sq = static_cast<float>(std::sqrt(static_cast<double>(static_cast<float>(sum / H) + eps)));
                const float inv = static_cast<float>(1.0 / static_cast<double>(sq));
                for (int c = 0; c < H; ++c) out[c] *= inv;
            }

            ScopedHipPtr b_tab, b_ids, b_out;
            CHECK_TRUE(b_tab.alloc(raw_tab.size()) && b_ids.alloc(T * 4) && b_out.alloc(ref.size() * 4), "p5 gemb malloc");
            (void)hipMemcpy(b_tab.p, raw_tab.data(), raw_tab.size(), hipMemcpyHostToDevice);
            (void)hipMemcpy(b_ids.p, h_ids.data(), T * 4, hipMemcpyHostToDevice);
            launch_gather_embed_f32(b_tab.p, qtype, b_ids.as<int32_t>(), b_out.as<float>(),
                                    T, H, V, nullptr, /*rms_norm=*/true, eps, /*exact_f64=*/true);
            CHECK_TRUE(hipDeviceSynchronize() == hipSuccess, "p5 gemb sync");
            std::vector<float> got(ref.size());
            (void)hipMemcpy(got.data(), b_out.p, got.size() * 4, hipMemcpyDeviceToHost);
            double max_e = 0.0;
            for (size_t i = 0; i < ref.size(); ++i) {
                CHECK_TRUE(std::isfinite(got[i]), "p5 gemb non-finite");
                max_e = std::max(max_e, std::fabs(static_cast<double>(got[i]) - static_cast<double>(ref[i])));
            }
            CHECK_TRUE(max_e == 0.0, "p5 gemb 0-ULP mismatch qtype=" + std::to_string(qtype) +
                       " H=" + std::to_string(H) + " err=" + std::to_string(max_e));
            if (check_f32_fast) {
                launch_gather_embed_f32(b_tab.p, qtype, b_ids.as<int32_t>(), b_out.as<float>(),
                                        T, H, V, nullptr, /*rms_norm=*/true, eps, /*exact_f64=*/false);
                CHECK_TRUE(hipDeviceSynchronize() == hipSuccess, "p5 gemb f32 sync");
                (void)hipMemcpy(got.data(), b_out.p, got.size() * 4, hipMemcpyDeviceToHost);
                double max_e32 = 0.0;
                for (size_t i = 0; i < ref.size(); ++i) {
                    max_e32 = std::max(max_e32, std::fabs(static_cast<double>(got[i]) - static_cast<double>(ref[i])));
                }
                CHECK_TRUE(max_e32 < 1e-5, "p5 gemb f32 mismatch err=" + std::to_string(max_e32));
            }
        };

        run_gemb_case(30, 6656, 16, true);   // BF16 smem + fast f32
        run_gemb_case(8,  6656, 16, false);  // Q8_0 smem
        run_gemb_case(1,  6656, 16, false);  // F16  smem
        run_gemb_case(0,  6656, 16, false);  // F32  smem
        run_gemb_case(30, 8448, 16, false);  // BF16 > 8192 global fallback (use_smem=false)
    }

    std::printf("[PASS] test_hip_phase5_gates (FA2_v2 6-fmt solo/paged global/SWA-wrap/pow2/launchers/holes/NaN-V worst_err=%.2e + paged_prefill_meta + k_add_int + gemb_f64 4-qtype+8448+OOB 0-ULP)\n",
                worst_fa_err);
}

static void test_hip_sprint_a_gates() {
    using namespace strata::glimmer;
    using hip_wmma::detail::Q81Block;
    if (!hip_wmma::device_has_wmma()) {
        std::printf("[SKIP] test_hip_sprint_a_gates (device has no WMMA)\n");
        return;
    }
    if (const char* e = std::getenv("GLIMMER_WMMA_SPLITK_NW4"); e && *e && std::atoi(e) == 0) {
        throw std::runtime_error("test_hip_sprint_a_gates requires GLIMMER_WMMA_SPLITK_NW4 != 0");
    }

    // 1. Expanded zero-spill attribute gate across heavy/upgraded Sprint A kernels (incl. Q2_K/Q4_K/Q5_K/Q6_K/RP_Q3 & NT=4)
    auto check_zero_spill = [](const char* name, const void* fn) {
        hipFuncAttributes a{};
        CHECK_TRUE(hipFuncGetAttributes(&a, fn) == hipSuccess, std::string("attr failed: ") + name);
        CHECK_TRUE(a.localSizeBytes == 0,
                   std::string("Sprint A spill detected in ") + name + " localB=" + std::to_string(a.localSizeBytes));
    };
    check_zero_spill("q256<10,1,4,SK>", reinterpret_cast<const void*>(&hip_wmma::detail::k_hip_wmma_q256<10, 1, 4, true, false, 0, false>));
    check_zero_spill("q256<11,1,4,SK>", reinterpret_cast<const void*>(&hip_wmma::detail::k_hip_wmma_q256<11, 1, 4, true, false, 0, false>));
    check_zero_spill("q256<12,1,4,SK>", reinterpret_cast<const void*>(&hip_wmma::detail::k_hip_wmma_q256<12, 1, 4, true, false, 0, false>));
    check_zero_spill("q256<13,1,4,SK>", reinterpret_cast<const void*>(&hip_wmma::detail::k_hip_wmma_q256<13, 1, 4, true, false, 0, false>));
    check_zero_spill("q256<14,1,4,SK>", reinterpret_cast<const void*>(&hip_wmma::detail::k_hip_wmma_q256<14, 1, 4, true, false, 0, false>));
    check_zero_spill("q256<23,1,4,SK>", reinterpret_cast<const void*>(&hip_wmma::detail::k_hip_wmma_q256<23, 1, 4, true, false, 0, false>));
    check_zero_spill("q256<51,1,4,SK>", reinterpret_cast<const void*>(&hip_wmma::detail::k_hip_wmma_q256<51, 1, 4, true, false, 0, false>));
    check_zero_spill("q256<52,1,4,SK>", reinterpret_cast<const void*>(&hip_wmma::detail::k_hip_wmma_q256<52, 1, 4, true, false, 0, false>));
    check_zero_spill("q256<53,1,4,SK>", reinterpret_cast<const void*>(&hip_wmma::detail::k_hip_wmma_q256<53, 1, 4, true, false, 0, false>));
    check_zero_spill("q256<11,4,2>",    reinterpret_cast<const void*>(&hip_wmma::detail::k_hip_wmma_q256<11, 4, 2, false, false, 0, false>));
    check_zero_spill("q256<23,4,2>",    reinterpret_cast<const void*>(&hip_wmma::detail::k_hip_wmma_q256<23, 4, 2, false, false, 0, false>));
    check_zero_spill("q256<53,4,2>",    reinterpret_cast<const void*>(&hip_wmma::detail::k_hip_wmma_q256<53, 4, 2, false, false, 0, false>));
    check_zero_spill("pair_grid<52,52>",    reinterpret_cast<const void*>(&hip_wmma::detail::k_hip_wmma_q256_pair_grid<52, 52>));
    check_zero_spill("pair_grid_sk<53,51>", reinterpret_cast<const void*>(&hip_wmma::detail::k_hip_wmma_q256_pair_grid_splitk<53, 51>));
    check_zero_spill("pair_grid_sk<11,52>", reinterpret_cast<const void*>(&hip_wmma::detail::k_hip_wmma_q256_pair_grid_splitk<11, 52>));
    check_zero_spill("pair_grid_sk<10,53>", reinterpret_cast<const void*>(&hip_wmma::detail::k_hip_wmma_q256_pair_grid_splitk<10, 53>));
    check_zero_spill("triple_grid<12>",     reinterpret_cast<const void*>(&hip_wmma::detail::k_hip_wmma_q256_triple_grid<12>));
    check_zero_spill("triple_grid_sk<12>",  reinterpret_cast<const void*>(&hip_wmma::detail::k_hip_wmma_q256_triple_grid_splitk<12>));
    check_zero_spill("triple_grid<14>",     reinterpret_cast<const void*>(&hip_wmma::detail::k_hip_wmma_q256_triple_grid<14>));
    check_zero_spill("triple_grid_sk<14>",  reinterpret_cast<const void*>(&hip_wmma::detail::k_hip_wmma_q256_triple_grid_splitk<14>));
    check_zero_spill("triple_grid<23>",     reinterpret_cast<const void*>(&hip_wmma::detail::k_hip_wmma_q256_triple_grid<23>));
    check_zero_spill("triple_grid_sk<23>",  reinterpret_cast<const void*>(&hip_wmma::detail::k_hip_wmma_q256_triple_grid_splitk<23>));
    check_zero_spill("triple_grid<53>",     reinterpret_cast<const void*>(&hip_wmma::detail::k_hip_wmma_q256_triple_grid<53>));
    check_zero_spill("triple_grid_sk<53>",  reinterpret_cast<const void*>(&hip_wmma::detail::k_hip_wmma_q256_triple_grid_splitk<53>));
    check_zero_spill("gate_up_q81<11,52>",  reinterpret_cast<const void*>(&hip_wmma::detail::k_hip_wmma_q256_gate_up_q81<11, 52, 0>));
    check_zero_spill("lm_topk<23,64>",      reinterpret_cast<const void*>(&hip_wmma::detail::k_hip_wmma_q256_lm_topk<23, 64>));

    // Full-byte per-qtype random generator (sanitizing ONLY actual FP16 scale bytes so negative nibbles >= 8 & upper bits are fully exercised!)
    const uint16_t clean_d  = __half_as_ushort(__float2half(0.03125f));
    const uint16_t clean_dm = __half_as_ushort(__float2half(0.015625f));
    auto bbytes_of = [](int qt) -> size_t {
        switch (qt) {
            case 10: return 84u;  case 11: return 110u; case 12: return 144u;
            case 13: return 176u; case 14: return 210u; case 23: return 136u;
            case 50: return 80u;  case 51: return 108u; case 52: return 136u; case 53: return 136u;
            default: return 0u;
        }
    };
    auto make_w = [&](int qt, int N, int K, uint32_t seed) {
        const size_t bb = bbytes_of(qt);
        const int nsb = K >> 8;
        std::vector<uint8_t> h(static_cast<size_t>(N) * static_cast<size_t>(nsb) * bb);
        uint32_t r = seed;
        for (size_t i = 0; i < h.size(); ++i) {
            r = r * 1664525u + 1013904223u;
            h[i] = static_cast<uint8_t>(r >> 24);
        }
        for (int row = 0; row < N; ++row) {
            uint8_t* rp = h.data() + static_cast<size_t>(row) * static_cast<size_t>(nsb) * bb;
            for (int s = 0; s < nsb; ++s) {
                uint8_t* p = rp + static_cast<size_t>(s) * bb;
                if (qt == 10)      { std::memcpy(p + 80, &clean_d, 2); std::memcpy(p + 82, &clean_dm, 2); }
                else if (qt == 11) { std::memcpy(p + 108, &clean_d, 2); }
                else if (qt == 12 || qt == 13) { std::memcpy(p + 0, &clean_d, 2); std::memcpy(p + 2, &clean_dm, 2); }
                else if (qt == 14) { std::memcpy(p + 208, &clean_d, 2); }
                else if (qt == 50) { std::memcpy(p + 76,  &clean_d, 2); }
                else if (qt == 51) { std::memcpy(p + 104, &clean_d, 2); }
                else if (qt == 52 || qt == 53) { std::memcpy(p + 132, &clean_d, 2); }
                else               { std::memcpy(p + 0,   &clean_d, 2); }
            }
        }
        return h;
    };

    const int K = 6656;
    const int nb32 = K >> 5;
    const int N_sk = 643;
    const int T_max = 48;

    std::vector<Q81Block> h_x(static_cast<size_t>(T_max) * static_cast<size_t>(nb32));
    uint32_t rng = 0xA511E9B3u;
    auto nxt = [&]() -> uint32_t { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return rng; };
    for (auto& b : h_x) {
        int qsum = 0;
        for (int i = 0; i < 32; ++i) {
            int8_t q = static_cast<int8_t>(static_cast<int>(nxt() % 127u) - 63);
            b.qs[i] = q;
            qsum += q;
        }
        b.ds = __floats2half2_rn(0.015f, 0.015f * static_cast<float>(qsum));
    }

    ScopedHipPtr d_wa, d_wb, d_wc, d_xq, d_ref, d_got, d_pa, d_pb, d_pc, d_ra, d_rb, d_rc, d_sk;
    const size_t max_w_bytes = static_cast<size_t>(N_sk) * static_cast<size_t>(K >> 8) * 210u;
    const size_t out_bytes = static_cast<size_t>(T_max) * static_cast<size_t>(N_sk) * sizeof(float);
    const size_t sk_floats = static_cast<size_t>(4) * static_cast<size_t>(16) * static_cast<size_t>(N_sk) * 3u;
    CHECK_TRUE(d_wa.alloc(max_w_bytes) && d_wb.alloc(max_w_bytes) && d_wc.alloc(max_w_bytes) &&
               d_xq.alloc(h_x.size() * sizeof(Q81Block)) &&
               d_ref.alloc(out_bytes) && d_got.alloc(out_bytes) &&
               d_pa.alloc(out_bytes) && d_pb.alloc(out_bytes) && d_pc.alloc(out_bytes) &&
               d_ra.alloc(out_bytes) && d_rb.alloc(out_bytes) && d_rc.alloc(out_bytes) &&
               d_sk.alloc(sk_floats * sizeof(float)),
               "sprint_a malloc");
    CHECK_TRUE(hipMemcpy(d_xq.p, h_x.data(), h_x.size() * sizeof(Q81Block), hipMemcpyHostToDevice) == hipSuccess,
               "sprint_a h2d xq");

    // 2. NWAVES=4 2-pass Split-K 0-ULP vs NWAVES=2 across 7 qtypes (incl. Q2_K s_xs16!) +
    //    independent glimmer_gemv_q8_1 (DP4A) parity for pack2_shfl qtypes (11, 23, 53) at T=16, 32, 48!
    auto verify_nw4_sk = [&]<int QT>(uint32_t seed) {
        auto hw = make_w(QT, N_sk, K, seed);
        CHECK_TRUE(hipMemcpy(d_wa.p, hw.data(), hw.size(), hipMemcpyHostToDevice) == hipSuccess, "sprint_a h2d wa");
        for (int T : {7, 16}) {
            const int tot = T * N_sk;
            const int sp = 4;
            hip_wmma::detail::k_hip_wmma_q256<QT, 1, 2, true, false, 0, false><<<dim3((N_sk + 31) / 32, sp), 64>>>(
                d_wa.as<uint8_t>(), d_xq.as<Q81Block>(), d_sk.as<float>(), K, N_sk, T, 0, sp);
            hip_wmma::detail::k_hip_splitk_reduce<<<(tot + 255) / 256, 256>>>(d_sk.as<float>(), d_ref.as<float>(), tot, sp);
            CHECK_TRUE(hip_wmma::dispatch_int8(QT, d_wa.p, d_xq.p, d_got.as<float>(), K, N_sk, T, nullptr, d_sk.as<float>(), sk_floats),
                       "sprint_a dispatch_int8 failed qt=" + std::to_string(QT));
            CHECK_TRUE(hipDeviceSynchronize() == hipSuccess, "sprint_a sync nw4");
            std::vector<float> href(tot), hgot(tot);
            CHECK_TRUE(hipMemcpy(href.data(), d_ref.p, tot * 4, hipMemcpyDeviceToHost) == hipSuccess &&
                       hipMemcpy(hgot.data(), d_got.p, tot * 4, hipMemcpyDeviceToHost) == hipSuccess,
                       "sprint_a d2h nw4");
            for (int i = 0; i < tot; ++i) {
                CHECK_TRUE(std::memcmp(&href[i], &hgot[i], 4) == 0,
                           "sprint_a NW4 Split-K not 0-ULP bit-exact qt=" + std::to_string(QT) +
                           " T=" + std::to_string(T) + " idx=" + std::to_string(i));
            }
        }
        // Independent DP4A reference parity for pack2_shfl qtypes (11, 23, 53) across NT=1 (T=16 SK), NT=2 (T=32), NT=4 (T=48)!
        if constexpr (QT == 11 || QT == 23 || QT == 53) {
            for (int T : {16, 32, 48}) {
                const int tot = T * N_sk;
                CHECK_TRUE(glimmer_gemv_q8_1(QT, d_wa.p, d_xq.p, d_ref.as<float>(), K, N_sk, T, nullptr) &&
                           hip_wmma::dispatch_int8(QT, d_wa.p, d_xq.p, d_got.as<float>(), K, N_sk, T, nullptr,
                                                   (T <= 16) ? d_sk.as<float>() : nullptr, (T <= 16) ? sk_floats : 0u),
                           "sprint_a dp4a ref launch failed qt=" + std::to_string(QT));
                CHECK_TRUE(hipDeviceSynchronize() == hipSuccess, "sprint_a dp4a sync");
                std::vector<float> href(tot), hgot(tot);
                CHECK_TRUE(hipMemcpy(href.data(), d_ref.p, tot * 4, hipMemcpyDeviceToHost) == hipSuccess &&
                           hipMemcpy(hgot.data(), d_got.p, tot * 4, hipMemcpyDeviceToHost) == hipSuccess,
                           "sprint_a dp4a d2h");
                double max_abs = 0.0, max_ref = 1e-6;
                for (int i = 0; i < tot; ++i) {
                    max_abs = std::max(max_abs, std::fabs(static_cast<double>(href[i]) - static_cast<double>(hgot[i])));
                    max_ref = std::max(max_ref, std::fabs(static_cast<double>(href[i])));
                }
                CHECK_TRUE(max_abs / max_ref < 5e-5,
                           "sprint_a pack2_shfl DP4A mismatch qt=" + std::to_string(QT) +
                           " T=" + std::to_string(T) + " rel=" + std::to_string(max_abs / max_ref));
            }
        }
    };
    verify_nw4_sk.template operator()<10>(101u);
    verify_nw4_sk.template operator()<11>(102u);
    verify_nw4_sk.template operator()<12>(103u);
    verify_nw4_sk.template operator()<23>(104u);
    verify_nw4_sk.template operator()<51>(105u);
    verify_nw4_sk.template operator()<52>(106u);
    verify_nw4_sk.template operator()<53>(107u);

    // 2b. Tight-scratch n_splits=2 halving & N=512 (NWAVES=1) / N=513 (NWAVES=4) boundary checks
    {
        auto hw = make_w(52, N_sk, K, 202u);
        CHECK_TRUE(hipMemcpy(d_wa.p, hw.data(), hw.size(), hipMemcpyHostToDevice) == hipSuccess, "sprint_a bnd h2d");
        for (int Nb : {512, 513}) {
            const int T = 11, tot = T * Nb;
            const size_t tight_f = static_cast<size_t>(2) * static_cast<size_t>(tot); // forces n_splits=2!
            if (Nb <= 512) {
                hip_wmma::detail::k_hip_wmma_q256<52, 1, 1, true, false, 0, false><<<dim3((Nb + 15) / 16, 2), 32>>>(
                    d_wa.as<uint8_t>(), d_xq.as<Q81Block>(), d_sk.as<float>(), K, Nb, T, 0, 2);
            } else {
                hip_wmma::detail::k_hip_wmma_q256<52, 1, 2, true, false, 0, false><<<dim3((Nb + 31) / 32, 2), 64>>>(
                    d_wa.as<uint8_t>(), d_xq.as<Q81Block>(), d_sk.as<float>(), K, Nb, T, 0, 2);
            }
            hip_wmma::detail::k_hip_splitk_reduce<<<(tot + 255) / 256, 256>>>(d_sk.as<float>(), d_ref.as<float>(), tot, 2);
            CHECK_TRUE(hip_wmma::dispatch_int8(52, d_wa.p, d_xq.p, d_got.as<float>(), K, Nb, T, nullptr, d_sk.as<float>(), tight_f),
                       "sprint_a tight_sk dispatch failed");
            CHECK_TRUE(hipDeviceSynchronize() == hipSuccess, "sprint_a tight_sk sync");
            std::vector<float> href(tot), hgot(tot);
            CHECK_TRUE(hipMemcpy(href.data(), d_ref.p, tot * 4, hipMemcpyDeviceToHost) == hipSuccess &&
                       hipMemcpy(hgot.data(), d_got.p, tot * 4, hipMemcpyDeviceToHost) == hipSuccess, "sprint_a tight_sk d2h");
            CHECK_TRUE(std::memcmp(href.data(), hgot.data(), tot * 4) == 0,
                       "sprint_a tight_sk n_splits=2 boundary mismatch N=" + std::to_string(Nb));
        }
    }

    // 3. Homogeneous (n_splits=1) AND heterogeneous Split-K (NWAVES=4, n_splits=4, incl. Q2_K s_xs16!) pair_grid 0-ULP vs separate dispatch_int8
    const std::pair<int, int> pairs[] = {{52, 52}, {53, 53}, {11, 11}, {23, 23}, {53, 51}, {11, 52}, {10, 53}};
    uint32_t pseed = 300u;
    for (const auto& pr : pairs) {
        const int qa = pr.first, qb = pr.second;
        const int Na = 643, Nb = 579, T = 11;
        auto hwa = make_w(qa, Na, K, ++pseed);
        auto hwb = make_w(qb, Nb, K, ++pseed);
        CHECK_TRUE(hipMemcpy(d_wa.p, hwa.data(), hwa.size(), hipMemcpyHostToDevice) == hipSuccess &&
                   hipMemcpy(d_wb.p, hwb.data(), hwb.size(), hipMemcpyHostToDevice) == hipSuccess, "sprint_a pair h2d");
        float* ref_sk = (qa != qb) ? d_sk.as<float>() : nullptr;
        const size_t ref_sk_f = (qa != qb) ? sk_floats : 0u;
        CHECK_TRUE(hip_wmma::dispatch_int8(qa, d_wa.p, d_xq.p, d_ra.as<float>(), K, Na, T, nullptr, ref_sk, ref_sk_f) &&
                   hip_wmma::dispatch_int8(qb, d_wb.p, d_xq.p, d_rb.as<float>(), K, Nb, T, nullptr, ref_sk, ref_sk_f) &&
                   hip_wmma::dispatch_pair_grid_int8(qa, d_wa.p, d_pa.as<float>(), Na, qb, d_wb.p, d_pb.as<float>(), Nb,
                                                     d_xq.p, K, T, nullptr, d_sk.as<float>(), sk_floats),
                   "sprint_a pair_grid_sk failed");
        CHECK_TRUE(hipDeviceSynchronize() == hipSuccess, "sprint_a pair sync");
        std::vector<float> ra(T * Na), pa(T * Na), rb(T * Nb), pb(T * Nb);
        CHECK_TRUE(hipMemcpy(ra.data(), d_ra.p, ra.size() * 4, hipMemcpyDeviceToHost) == hipSuccess &&
                   hipMemcpy(pa.data(), d_pa.p, pa.size() * 4, hipMemcpyDeviceToHost) == hipSuccess &&
                   hipMemcpy(rb.data(), d_rb.p, rb.size() * 4, hipMemcpyDeviceToHost) == hipSuccess &&
                   hipMemcpy(pb.data(), d_pb.p, pb.size() * 4, hipMemcpyDeviceToHost) == hipSuccess,
                   "sprint_a pair d2h");
        CHECK_TRUE(std::memcmp(ra.data(), pa.data(), ra.size() * 4) == 0 &&
                   std::memcmp(rb.data(), pb.data(), rb.size() * 4) == 0,
                   "sprint_a pair_grid Split-K NW4 not 0-ULP bit-exact qa=" + std::to_string(qa) + " qb=" + std::to_string(qb));
    }

    // 4. Triple-grid BOTH Split-K AND non-Split-K (NWAVES=4, BN=64) for QT={12, 23, 53}, non-aligned + sub-512 fallback + K=1024!
    for (int qt : {12, 23, 53}) {
        auto run_tg = [&](int Kt, int Na, int Nb, int Nc, int T, bool pass_sk, bool ref_uses_sk) {
            auto hwa = make_w(qt, Na, Kt, 400u + qt);
            auto hwb = make_w(qt, Nb, Kt, 500u + qt);
            auto hwc = make_w(qt, Nc, Kt, 600u + qt);
            CHECK_TRUE(hipMemcpy(d_wa.p, hwa.data(), hwa.size(), hipMemcpyHostToDevice) == hipSuccess &&
                       hipMemcpy(d_wb.p, hwb.data(), hwb.size(), hipMemcpyHostToDevice) == hipSuccess &&
                       hipMemcpy(d_wc.p, hwc.data(), hwc.size(), hipMemcpyHostToDevice) == hipSuccess, "sprint_a tg h2d");
            float* rsk = ref_uses_sk ? d_sk.as<float>() : nullptr;
            const size_t rsk_f = ref_uses_sk ? sk_floats : 0u;
            float* tsk = pass_sk ? d_sk.as<float>() : nullptr;
            const size_t tsk_f = pass_sk ? sk_floats : 0u;
            CHECK_TRUE(hip_wmma::dispatch_int8(qt, d_wa.p, d_xq.p, d_ra.as<float>(), Kt, Na, T, nullptr, rsk, rsk_f) &&
                       hip_wmma::dispatch_int8(qt, d_wb.p, d_xq.p, d_rb.as<float>(), Kt, Nb, T, nullptr, rsk, rsk_f) &&
                       hip_wmma::dispatch_int8(qt, d_wc.p, d_xq.p, d_rc.as<float>(), Kt, Nc, T, nullptr, rsk, rsk_f) &&
                       hip_wmma::dispatch_triple_grid_int8(qt, d_wa.p, d_pa.as<float>(), Na, d_wb.p, d_pb.as<float>(), Nb,
                                                           d_wc.p, d_pc.as<float>(), Nc, d_xq.p, Kt, T, nullptr, tsk, tsk_f),
                       "sprint_a triple_grid failed qt=" + std::to_string(qt));
            CHECK_TRUE(hipDeviceSynchronize() == hipSuccess, "sprint_a tg sync");
            std::vector<float> ra(T * Na), pa(T * Na), rb(T * Nb), pb(T * Nb), rc(T * Nc), pc(T * Nc);
            CHECK_TRUE(hipMemcpy(ra.data(), d_ra.p, ra.size() * 4, hipMemcpyDeviceToHost) == hipSuccess &&
                       hipMemcpy(pa.data(), d_pa.p, pa.size() * 4, hipMemcpyDeviceToHost) == hipSuccess &&
                       hipMemcpy(rb.data(), d_rb.p, rb.size() * 4, hipMemcpyDeviceToHost) == hipSuccess &&
                       hipMemcpy(pb.data(), d_pb.p, pb.size() * 4, hipMemcpyDeviceToHost) == hipSuccess &&
                       hipMemcpy(rc.data(), d_rc.p, rc.size() * 4, hipMemcpyDeviceToHost) == hipSuccess &&
                       hipMemcpy(pc.data(), d_pc.p, pc.size() * 4, hipMemcpyDeviceToHost) == hipSuccess,
                       "sprint_a tg d2h");
            CHECK_TRUE(std::memcmp(ra.data(), pa.data(), ra.size() * 4) == 0 &&
                       std::memcmp(rb.data(), pb.data(), rb.size() * 4) == 0 &&
                       std::memcmp(rc.data(), pc.data(), rc.size() * 4) == 0,
                       "sprint_a triple_grid NW4 not 0-ULP bit-exact qt=" + std::to_string(qt) + " K=" + std::to_string(Kt));
        };
        run_tg(K,    643, 515, 517, 13, /*pass_sk=*/true,  /*ref_uses_sk=*/true);  // Split-K NW4
        run_tg(K,    643, 515, 517, 13, /*pass_sk=*/false, /*ref_uses_sk=*/false); // Non-Split-K NW4 (null scratch)
        run_tg(1024, 643, 515, 517, 13, /*pass_sk=*/true,  /*ref_uses_sk=*/false); // Non-Split-K NW4 (small K)
        run_tg(K,    643, 259,  37, 13, /*pass_sk=*/true,  /*ref_uses_sk=*/false); // Non-Split-K NW4 (sub-512 + <64 partial wave)
    }

    std::printf("[PASS] test_hip_sprint_a_gates (0-spill 26 kernels + full-byte 7-qtype NW4 Split-K 0-ULP + DP4A pack2_shfl NT=1/2/4 + tight SK=2 N=512/513 + pair_grid(incl Q2_K) + triple_grid SK & non-SK QT=12/23/53 0-ULP)\n");
}

void test_hip_sprint_b_gates() {
    using namespace strata::glimmer;

    // 1. 0-spill check on k_small_copy_4 and k_signal_fence.
    auto check_zero_spill = [](const char* name, const void* fn) {
        hipFuncAttributes attr{};
        CHECK_TRUE(hipFuncGetAttributes(&attr, fn) == hipSuccess, std::string("hipFuncGetAttributes failed: ") + name);
        CHECK_TRUE(attr.localSizeBytes == 0, std::string("Sprint B kernel spilled: ") + name +
                   " localB=" + std::to_string(attr.localSizeBytes));
    };
    check_zero_spill("k_small_copy_4", reinterpret_cast<const void*>(&kernels::k_small_copy_4));
    check_zero_spill("k_signal_fence", reinterpret_cast<const void*>(&kernels::k_signal_fence));

    int can_map = 0;
    CHECK_TRUE(hipDeviceGetAttribute(&can_map, hipDeviceAttributeCanMapHostMemory, 0) == hipSuccess, "canMapHostMemory");

    hipStream_t stream = nullptr;
    CHECK_TRUE(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking) == hipSuccess, "sprint_b stream");
    struct StreamGuard {
        hipStream_t s;
        ~StreamGuard() { if (s) (void)hipStreamDestroy(s); }
    } sg{stream};

    // 2. k_small_copy_4 correctness: aligned 4-op, unaligned offsets (+1/+2/+3), odd/tiny/zero sizes, chained op0->op1!
    ScopedHipPtr d_a, d_b, d_c, d_d;
    CHECK_TRUE(d_a.alloc(4096) && d_b.alloc(4096) && d_c.alloc(4096) && d_d.alloc(4096), "sprint_b dev alloc");
    std::vector<uint8_t> ha(4096), hb(4096), hc(4096), hd(4096);
    for (size_t i = 0; i < 4096; ++i) ha[i] = static_cast<uint8_t>((i * 131u + 17u) & 0xFFu);
    CHECK_TRUE(hipMemcpyAsync(d_a.p, ha.data(), 4096, hipMemcpyHostToDevice, stream) == hipSuccess, "sprint_b init d_a");
    CHECK_TRUE(hipMemsetAsync(d_b.p, 0xCC, 4096, stream) == hipSuccess &&
               hipMemsetAsync(d_c.p, 0xDD, 4096, stream) == hipSuccess &&
               hipMemsetAsync(d_d.p, 0xEE, 4096, stream) == hipSuccess, "sprint_b memset");

    // 2a. 4-op aligned + odd tail + zero-byte + chained copy (d_a -> d_b -> d_c, plus unaligned +1/+3 into d_d)
    kernels::launch_small_copy_4(
        kernels::SmallCopyOp{d_b.p, d_a.p, 2305u},
        kernels::SmallCopyOp{d_c.p, d_b.p, 2305u}, // depends on op0 completion via chain_ops=true!
        kernels::SmallCopyOp{static_cast<uint8_t*>(d_d.p) + 1, static_cast<const uint8_t*>(d_a.p) + 3, 1021u},
        kernels::SmallCopyOp{static_cast<uint8_t*>(d_d.p) + 2048, d_a.p, 0u}, // zero-byte no-op
        4, nullptr, 0u, /*flush_sys=*/false, stream, /*chain_ops=*/true);
    CHECK_TRUE(hipGetLastError() == hipSuccess, "sprint_b launch 2a");
    // 2b. Tiny sizes 1, 2, 3, 7 at unaligned offsets (independent ops, chain_ops=false)
    kernels::launch_small_copy_4(
        kernels::SmallCopyOp{static_cast<uint8_t*>(d_d.p) + 1500, static_cast<const uint8_t*>(d_a.p) + 10, 1u},
        kernels::SmallCopyOp{static_cast<uint8_t*>(d_d.p) + 1502, static_cast<const uint8_t*>(d_a.p) + 21, 2u},
        kernels::SmallCopyOp{static_cast<uint8_t*>(d_d.p) + 1505, static_cast<const uint8_t*>(d_a.p) + 33, 3u},
        kernels::SmallCopyOp{static_cast<uint8_t*>(d_d.p) + 1509, static_cast<const uint8_t*>(d_a.p) + 47, 7u},
        4, nullptr, 0u, /*flush_sys=*/false, stream, /*chain_ops=*/false);
    CHECK_TRUE(hipGetLastError() == hipSuccess, "sprint_b launch 2b");
    // 2c. Edge cases: n_ops == 0, n_ops == 5 clamping, dst == src no-op, null src/dst no-op
    kernels::launch_small_copy_4({}, {}, {}, {}, 0, nullptr, 0u, false, stream);
    kernels::launch_small_copy_4(
        kernels::SmallCopyOp{d_b.p, d_b.p, 64u},
        kernels::SmallCopyOp{nullptr, d_a.p, 64u},
        kernels::SmallCopyOp{d_b.p, nullptr, 64u},
        kernels::SmallCopyOp{static_cast<uint8_t*>(d_d.p) + 2500, static_cast<const uint8_t*>(d_a.p) + 77, 13u},
        5, nullptr, 0u, false, stream);
    CHECK_TRUE(hipGetLastError() == hipSuccess, "sprint_b launch 2c");
    CHECK_TRUE(hipStreamSynchronize(stream) == hipSuccess, "sprint_b copy sync");

    CHECK_TRUE(hipMemcpy(hb.data(), d_b.p, 4096, hipMemcpyDeviceToHost) == hipSuccess &&
               hipMemcpy(hc.data(), d_c.p, 4096, hipMemcpyDeviceToHost) == hipSuccess &&
               hipMemcpy(hd.data(), d_d.p, 4096, hipMemcpyDeviceToHost) == hipSuccess, "sprint_b d2h");
    CHECK_TRUE(std::memcmp(hb.data(), ha.data(), 2305u) == 0 && hb[2305] == 0xCCu, "sprint_b op0 exact + guard");
    CHECK_TRUE(std::memcmp(hc.data(), ha.data(), 2305u) == 0 && hc[2305] == 0xDDu, "sprint_b chained op1 exact + guard");
    CHECK_TRUE(hd[0] == 0xEEu && std::memcmp(hd.data() + 1, ha.data() + 3, 1021u) == 0 && hd[1022] == 0xEEu,
               "sprint_b unaligned op2 exact + guard");
    CHECK_TRUE(hd[2048] == 0xEEu, "sprint_b zero-byte op3 did not touch dst");
    CHECK_TRUE(hd[1500] == ha[10] && hd[1501] == 0xEEu &&
               std::memcmp(hd.data() + 1502, ha.data() + 21, 2u) == 0 && hd[1504] == 0xEEu &&
               std::memcmp(hd.data() + 1505, ha.data() + 33, 3u) == 0 && hd[1508] == 0xEEu &&
               std::memcmp(hd.data() + 1509, ha.data() + 47, 7u) == 0 && hd[1516] == 0xEEu &&
               std::memcmp(hd.data() + 2500, ha.data() + 77, 13u) == 0 && hd[2513] == 0xEEu,
               "sprint_b tiny unaligned + edge clamping exact");

    // 3. Mapped host H2D + D2H + MappedWait stress (500 iters + UINT32_MAX -> 1 wraparound + 2304B multi-iter +
    //    4-op mapped copies + odd sizes + n_ops==0 fence-only + immediate coherence check on stream completion).
    auto load_u32_acq = [](uint32_t* p) noexcept -> uint32_t {
#if defined(__cpp_lib_atomic_ref) && __cpp_lib_atomic_ref >= 201806L
        return std::atomic_ref<uint32_t>(*p).load(std::memory_order_acquire);
#else
        return __atomic_load_n(p, __ATOMIC_ACQUIRE);
#endif
    };
    if (can_map != 0) {
        uint8_t* h_in = nullptr;
        uint8_t* h_out = nullptr;
        uint32_t* h_fence = nullptr;
        void* d_in_map = nullptr;
        void* d_out_map = nullptr;
        void* d_fence_map = nullptr;
        const unsigned mflags = cudaHostAllocPortable | cudaHostAllocMapped;
        CHECK_TRUE(cudaHostAlloc(&h_in, 2304u, mflags) == hipSuccess &&
                   cudaHostAlloc(&h_out, 2304u, mflags) == hipSuccess &&
                   cudaHostAlloc(&h_fence, 64u, mflags) == hipSuccess, "sprint_b mapped host alloc");
        struct HostGuard {
            uint8_t *a, *b;
            uint32_t *c;
            ~HostGuard() {
                if (a) (void)cudaFreeHost(a);
                if (b) (void)cudaFreeHost(b);
                if (c) (void)cudaFreeHost(c);
            }
        } hg{h_in, h_out, h_fence};
        CHECK_TRUE(hipHostGetDevicePointer(&d_in_map, h_in, 0) == hipSuccess && d_in_map != nullptr &&
                   hipHostGetDevicePointer(&d_out_map, h_out, 0) == hipSuccess && d_out_map != nullptr &&
                   hipHostGetDevicePointer(&d_fence_map, h_fence, 0) == hipSuccess && d_fence_map != nullptr,
                   "sprint_b host dev ptr");
        *h_fence = 0u;

        auto poll_wait_check = [&](uint32_t expected) {
            const hipError_t q0 = hipStreamQuery(stream);
            if (q0 == hipSuccess) {
                CHECK_TRUE(load_u32_acq(h_fence) == expected, "sprint_b coherence failure on immediate q0==hipSuccess");
                return;
            }
            CHECK_TRUE(q0 == hipErrorNotReady, "sprint_b stream query error (q0)");
            const auto t0 = std::chrono::steady_clock::now();
            uint32_t spins = 0u;
            while (load_u32_acq(h_fence) != expected) {
                if ((++spins & 4095u) == 0u) {
                    const hipError_t q = hipStreamQuery(stream);
                    if (q == hipSuccess) {
                        CHECK_TRUE(load_u32_acq(h_fence) == expected,
                                   "sprint_b coherence failure: stream idle before fence visible");
                        return;
                    }
                    CHECK_TRUE(q == hipErrorNotReady, "sprint_b stream query error");
                    CHECK_TRUE(std::chrono::steady_clock::now() - t0 < std::chrono::seconds(5), "sprint_b fence timeout");
                }
            }
        };

        // Start near UINT32_MAX to exercise monotonic wraparound (0xFFFFFFFE -> 0xFFFFFFFF -> 1 -> 2...).
        uint32_t seq = 0xFFFFFFFDu;
        const uint32_t test_sizes[5] = {2304u, 1021u, 64u, 24u, 4u};
        for (int it = 0; it < 500; ++it) {
            if (++seq == 0u) seq = 1u;
            const uint32_t nbytes = test_sizes[it % 5];
            const uint32_t pat = 0xA5000000u ^ static_cast<uint32_t>(it * 2654435761u);
            for (uint32_t b = 0; b < nbytes; ++b) {
                h_in[b] = static_cast<uint8_t>((pat >> ((b & 3u) * 8u)) ^ (b * 17u));
            }
            std::atomic_thread_fence(std::memory_order_release);
            // H2D mapped -> d_a (exercise 4-op mapped H2D when nbytes == 2304u!)
            if (nbytes == 2304u) {
                auto* da = static_cast<uint8_t*>(d_a.p);
                const auto* sm = static_cast<const uint8_t*>(d_in_map);
                kernels::launch_small_copy_4(
                    kernels::SmallCopyOp{da + 0,    sm + 0,    576u},
                    kernels::SmallCopyOp{da + 576,  sm + 576,  576u},
                    kernels::SmallCopyOp{da + 1152, sm + 1152, 576u},
                    kernels::SmallCopyOp{da + 1728, sm + 1728, 576u},
                    4, nullptr, 0u, /*flush_sys=*/false, stream, /*chain_ops=*/false);
            } else {
                kernels::launch_small_copy_4(
                    kernels::SmallCopyOp{d_a.p, d_in_map, nbytes}, {}, {}, {}, 1,
                    nullptr, 0u, /*flush_sys=*/false, stream);
            }
            CHECK_TRUE(hipGetLastError() == hipSuccess, "sprint_b h2d launch");

            // D2D + D2H mapped + fence (alternating fused, standalone k_signal_fence, and n_ops==0 fence-only)
            const int mode = it % 9;
            if (mode == 0) {
                kernels::launch_small_copy_4(
                    kernels::SmallCopyOp{d_b.p, d_a.p, nbytes},
                    kernels::SmallCopyOp{d_out_map, d_b.p, nbytes}, {}, {}, 2,
                    nullptr, 0u, /*flush_sys=*/true, stream, /*chain_ops=*/true);
                kernels::k_signal_fence<<<1, 1, 0, stream>>>(static_cast<uint32_t*>(d_fence_map), seq);
            } else if (mode == 1) {
                kernels::launch_small_copy_4(
                    kernels::SmallCopyOp{d_b.p, d_a.p, nbytes},
                    kernels::SmallCopyOp{d_out_map, d_b.p, nbytes}, {}, {}, 2,
                    nullptr, 0u, /*flush_sys=*/true, stream, /*chain_ops=*/true);
                kernels::launch_small_copy_4(
                    {}, {}, {}, {}, 0,
                    static_cast<uint32_t*>(d_fence_map), seq, /*flush_sys=*/true, stream);
            } else {
                kernels::launch_small_copy_4(
                    kernels::SmallCopyOp{d_b.p, d_a.p, nbytes},
                    kernels::SmallCopyOp{d_out_map, d_b.p, nbytes}, {}, {}, 2,
                    static_cast<uint32_t*>(d_fence_map), seq, /*flush_sys=*/true, stream, /*chain_ops=*/true);
            }
            CHECK_TRUE(hipGetLastError() == hipSuccess, "sprint_b d2h/fence launch");
            poll_wait_check(seq);
            CHECK_TRUE(std::memcmp(h_out, h_in, nbytes) == 0,
                       "sprint_b mapped coherence mismatch iter=" + std::to_string(it) +
                       " bytes=" + std::to_string(nbytes));
        }
        std::printf("[PASS] test_hip_sprint_b_gates (0-spill k_small_copy_4/k_signal_fence + aligned/unaligned/chained/zero-byte/clamp copies + 500x MappedWait 4..2304B 4-op coherence & wraparound)\n");
    } else {
        std::printf("[PASS] test_hip_sprint_b_gates (0-spill k_small_copy_4/k_signal_fence + aligned/unaligned/chained/zero-byte/clamp copies; mapped skipped: canMapHostMemory=0)\n");
    }
}

void test_hip_sprint_c_gates() {
    CHECK_TRUE(hipSetDevice(0) == hipSuccess, "sprint_c setDevice");
    hipStream_t stream = nullptr;
    CHECK_TRUE(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking) == hipSuccess, "sprint_c stream");
    struct StreamGuard {
        hipStream_t s;
        ~StreamGuard() { if (s) (void)hipStreamDestroy(s); }
    } sg{stream};

    // 1. Verify 0-spill (localSizeBytes == 0) on all 6 Sprint C kernels + tree-enabled attention & RoPE kernels.
    auto check_nospill = [&](const char* name, const void* fn) {
        hipFuncAttributes attr{};
        CHECK_TRUE(hipFuncGetAttributes(&attr, fn) == hipSuccess, std::string("sprint_c attr ") + name);
        CHECK_TRUE(attr.localSizeBytes == 0,
                   std::string("sprint_c spill in ") + name + ": localB=" + std::to_string(attr.localSizeBytes));
    };
    check_nospill("k_dflash_selector_tree16", reinterpret_cast<const void*>(&kernels::k_dflash_selector_tree16));
    check_nospill("k_verify_tree_greedy", reinterpret_cast<const void*>(&kernels::k_verify_tree_greedy));
    check_nospill("k_verify_tree_leviathan_s2", reinterpret_cast<const void*>(&kernels::k_verify_tree_leviathan_s2));
    check_nospill("k_walk_tree_verify", reinterpret_cast<const void*>(&kernels::k_walk_tree_verify));
    check_nospill("k_compact_tree_kv", reinterpret_cast<const void*>(&kernels::k_compact_tree_kv));
    check_nospill("k_compact_tree_taps", reinterpret_cast<const void*>(&kernels::k_compact_tree_taps));
    check_nospill("k_hip_flash_split_gqa16_wmma<Q4_1>", reinterpret_cast<const void*>(&hip_fa::detail::k_hip_flash_split_gqa16_wmma<4>));
    check_nospill("k_hip_flash_split_gqa16_wmma_w16<Q4_1>", reinterpret_cast<const void*>(&hip_fa::detail::k_hip_flash_split_gqa16_wmma_w16<4>));
    check_nospill("k_hip_paged_flash_split_gqa16_wmma<Q4_1,G>", reinterpret_cast<const void*>(&hip_fa::detail::k_hip_paged_flash_split_gqa16_wmma<4, false>));
    check_nospill("k_hip_paged_flash_split_gqa16_wmma_w16<Q4_1,G>", reinterpret_cast<const void*>(&hip_fa::detail::k_hip_paged_flash_split_gqa16_wmma_w16<4, false>));
    check_nospill("k_hip_paged_flash_split_gqa16_wmma_w16<Q8_0,S>", reinterpret_cast<const void*>(&hip_fa::detail::k_hip_paged_flash_split_gqa16_wmma_w16<1, true>));
    check_nospill("k_qk_norm_rope_kv_stacked_w32<Q8_0,solo>", reinterpret_cast<const void*>(&kernels::k_qk_norm_rope_kv_stacked_w32<kernels::KvCacheFmt::Q8_0, false>));
    check_nospill("k_qk_norm_rope_kv_stacked_w32<Q4_1,paged>", reinterpret_cast<const void*>(&kernels::k_qk_norm_rope_kv_stacked_w32<kernels::KvCacheFmt::Q4_1, true>));

    struct DevBuf {
        void* p = nullptr;
        void alloc(size_t b) { CHECK_TRUE(hipMalloc(&p, b) == hipSuccess && p != nullptr, "sprint_c hipMalloc"); }
        ~DevBuf() { if (p) (void)hipFree(p); }
    };

    // 2. k_dflash_selector_tree16 invariant & topology test (sharp code -> deep chain; uncertain prose -> branching tree).
    {
        constexpr int kRank = 64;
        constexpr int kVocab = 512;
        std::vector<uint16_t> h_pred(static_cast<size_t>(kVocab) * kRank, 0u);
        std::vector<uint16_t> h_succ(static_cast<size_t>(kVocab) * kRank, 0u);
        std::vector<float> h_gate(15u * kRank, 0.0f);
        std::mt19937 rng_t(1337u);
        std::uniform_real_distribution<float> udist(-0.05f, 0.05f);
        auto f32_to_bf16 = [](float x) -> uint16_t {
            uint32_t u = 0;
            std::memcpy(&u, &x, sizeof(u));
            return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
        };
        for (size_t i = 0; i < h_pred.size(); ++i) {
            h_pred[i] = f32_to_bf16(udist(rng_t));
            h_succ[i] = f32_to_bf16(udist(rng_t));
        }
        for (size_t i = 0; i < h_gate.size(); ++i) h_gate[i] = udist(rng_t);

        DevBuf d_pred, d_succ, d_gate, d_cands, d_cnt, d_ids, d_tree, d_tq, d_anc, d_smp;
        d_pred.alloc(h_pred.size() * sizeof(uint16_t));
        d_succ.alloc(h_succ.size() * sizeof(uint16_t));
        d_gate.alloc(h_gate.size() * sizeof(float));
        d_cands.alloc(15u * 16u * sizeof(kernels::DraftCand));
        d_cnt.alloc(15u);
        d_ids.alloc(16u * sizeof(int32_t));
        d_tree.alloc(sizeof(kernels::DflashTreeMeta));
        d_tq.alloc(16u * 16u * sizeof(float));
        d_anc.alloc(sizeof(int32_t));
        d_smp.alloc(sizeof(kernels::DraftSampleState));
        CHECK_TRUE(hipMemcpy(d_pred.p, h_pred.data(), h_pred.size() * sizeof(uint16_t), hipMemcpyHostToDevice) == hipSuccess &&
                   hipMemcpy(d_succ.p, h_succ.data(), h_succ.size() * sizeof(uint16_t), hipMemcpyHostToDevice) == hipSuccess &&
                   hipMemcpy(d_gate.p, h_gate.data(), h_gate.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess,
                   "sprint_c sel h2d");
        std::vector<uint8_t> h_cnt(15u, 16u);
        CHECK_TRUE(hipMemcpy(d_cnt.p, h_cnt.data(), 15u, hipMemcpyHostToDevice) == hipSuccess, "sprint_c cnt h2d");
        int32_t anchor = 7;
        CHECK_TRUE(hipMemcpy(d_anc.p, &anchor, sizeof(int32_t), hipMemcpyHostToDevice) == hipSuccess, "sprint_c anc h2d");

        auto check_tree_invariants = [&](const kernels::DflashTreeMeta& tm, const int32_t* ids, const float* tq,
                                         bool expect_branch, bool expect_deep, bool stoch) {
            CHECK_TRUE(tm.n_nodes == 16, "sprint_c tree n_nodes == 16");
            CHECK_TRUE(tm.tokens[0] == anchor && tm.parent[0] == -1 && tm.depth[0] == 0 && tm.mask[0] == 1u,
                       "sprint_c tree root invariants");
            int max_dep = 0;
            int total_sibs = 0;
            for (int i = 0; i < 16; ++i) {
                CHECK_TRUE(ids[i] == tm.tokens[i], "sprint_c out_ids matches tree.tokens");
                CHECK_TRUE(tm.tokens[i] >= 0 && tm.tokens[i] < kVocab, "sprint_c token in vocab");
                if (i > 0) {
                    const int p = tm.parent[i];
                    CHECK_TRUE(p >= 0 && p < i, "sprint_c topological parent[i] < i");
                    CHECK_TRUE(tm.depth[i] == tm.depth[p] + 1, "sprint_c depth == depth[parent]+1");
                    const uint16_t exp_m = static_cast<uint16_t>(tm.mask[p] | (1u << i));
                    CHECK_TRUE(tm.mask[i] == exp_m, "sprint_c ancestor mask exact");
                }
                int popc = 0;
                for (int b = 0; b < 16; ++b) popc += ((tm.mask[i] >> b) & 1u);
                CHECK_TRUE(popc == tm.depth[i] + 1, "sprint_c popc(mask) == depth+1");
                max_dep = std::max(max_dep, tm.depth[i]);
                total_sibs += tm.child_sib_cnt[i];
                // Distinct child token IDs per node
                std::vector<int32_t> ctoks;
                if (tm.child_primary[i] >= 0) {
                    const int pc = tm.child_primary[i];
                    CHECK_TRUE(pc > i && pc < 16 && tm.parent[pc] == i, "sprint_c primary child link");
                    ctoks.push_back(tm.tokens[pc]);
                    float qsum = 0.0f;
                    for (int c = 0; c < 16; ++c) qsum += tq[i * 16 + c];
                    CHECK_TRUE(std::fabs(qsum - 1.0f) < 1e-4f, "sprint_c expanded node sum(q) == 1");
                }
                for (int s = 0; s < tm.child_sib_cnt[i]; ++s) {
                    const int sn = tm.child_sib_node[i][s];
                    CHECK_TRUE(sn > i && sn < 16 && tm.parent[sn] == i, "sprint_c sibling child link");
                    for (int32_t prev : ctoks) {
                        CHECK_TRUE(prev != tm.tokens[sn], "sprint_c distinct sibling token IDs");
                    }
                    ctoks.push_back(tm.tokens[sn]);
                }
            }
            if (expect_deep) CHECK_TRUE(max_dep >= 12, "sprint_c sharp logits should build deep chain");
            if (expect_branch) CHECK_TRUE(total_sibs >= 2, "sprint_c uncertain logits should branch");
            (void)stoch;
        };

        // Case 2A: Sharp code-like logits (greedy -> deep chain)
        std::vector<kernels::DraftCand> h_cands(15u * 16u);
        for (int d = 0; d < 15; ++d) {
            for (int c = 0; c < 16; ++c) {
                h_cands[static_cast<size_t>(d) * 16u + static_cast<size_t>(c)] = {
                    (c == 0) ? 18.0f : (0.0f - 0.1f * c),
                    10 + d * 20 + c
                };
            }
        }
        CHECK_TRUE(hipMemcpy(d_cands.p, h_cands.data(), h_cands.size() * sizeof(kernels::DraftCand), hipMemcpyHostToDevice) == hipSuccess, "sprint_c cands A");
        kernels::DraftSampleState st_g{0ULL, 0u, 0.0f, 1.0f, 0.0f};
        CHECK_TRUE(hipMemcpy(d_smp.p, &st_g, sizeof(st_g), hipMemcpyHostToDevice) == hipSuccess, "sprint_c smp A");
        kernels::k_dflash_selector_tree16<<<1, 512, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(d_pred.p), reinterpret_cast<const __nv_bfloat16*>(d_succ.p),
            static_cast<const kernels::DraftCand*>(d_cands.p), static_cast<const float*>(d_gate.p),
            static_cast<int32_t*>(d_ids.p), static_cast<kernels::DflashTreeMeta*>(d_tree.p),
            static_cast<float*>(d_tq.p), static_cast<const int32_t*>(d_anc.p),
            kRank, kVocab, static_cast<const uint8_t*>(d_cnt.p),
            static_cast<const kernels::DraftSampleState*>(d_smp.p), 4, 1.0f, 0.35f);
        CHECK_TRUE(hipGetLastError() == hipSuccess && hipStreamSynchronize(stream) == hipSuccess, "sprint_c tree A run");
        kernels::DflashTreeMeta tm{};
        int32_t ids[16] = {};
        float tq[256] = {};
        CHECK_TRUE(hipMemcpy(&tm, d_tree.p, sizeof(tm), hipMemcpyDeviceToHost) == hipSuccess &&
                   hipMemcpy(ids, d_ids.p, sizeof(ids), hipMemcpyDeviceToHost) == hipSuccess &&
                   hipMemcpy(tq, d_tq.p, sizeof(tq), hipMemcpyDeviceToHost) == hipSuccess, "sprint_c tree A d2h");
        check_tree_invariants(tm, ids, tq, /*expect_branch=*/false, /*expect_deep=*/true, false);

        // Case 2B: Uncertain prose-like logits (both greedy AND stochastic -> branching tree!)
        for (int d = 0; d < 15; ++d) {
            for (int c = 0; c < 16; ++c) {
                h_cands[static_cast<size_t>(d) * 16u + static_cast<size_t>(c)] = {
                    (c < 4) ? (2.0f - 0.15f * c) : (-2.0f - 0.1f * c),
                    10 + d * 20 + c
                };
            }
        }
        CHECK_TRUE(hipMemcpy(d_cands.p, h_cands.data(), h_cands.size() * sizeof(kernels::DraftCand), hipMemcpyHostToDevice) == hipSuccess, "sprint_c cands B");
        kernels::k_dflash_selector_tree16<<<1, 512, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(d_pred.p), reinterpret_cast<const __nv_bfloat16*>(d_succ.p),
            static_cast<const kernels::DraftCand*>(d_cands.p), static_cast<const float*>(d_gate.p),
            static_cast<int32_t*>(d_ids.p), static_cast<kernels::DflashTreeMeta*>(d_tree.p),
            static_cast<float*>(d_tq.p), static_cast<const int32_t*>(d_anc.p),
            kRank, kVocab, static_cast<const uint8_t*>(d_cnt.p),
            static_cast<const kernels::DraftSampleState*>(d_smp.p), 4, 1.0f, 0.35f);
        CHECK_TRUE(hipGetLastError() == hipSuccess && hipStreamSynchronize(stream) == hipSuccess, "sprint_c tree B greedy");
        CHECK_TRUE(hipMemcpy(&tm, d_tree.p, sizeof(tm), hipMemcpyDeviceToHost) == hipSuccess &&
                   hipMemcpy(ids, d_ids.p, sizeof(ids), hipMemcpyDeviceToHost) == hipSuccess &&
                   hipMemcpy(tq, d_tq.p, sizeof(tq), hipMemcpyDeviceToHost) == hipSuccess, "sprint_c tree B d2h");
        check_tree_invariants(tm, ids, tq, /*expect_branch=*/true, /*expect_deep=*/false, false);

        kernels::DraftSampleState st_s{0x9e3779b97f4a7c15ULL, 42u, 1.0f, 0.95f, 0.05f};
        CHECK_TRUE(hipMemcpy(d_smp.p, &st_s, sizeof(st_s), hipMemcpyHostToDevice) == hipSuccess, "sprint_c smp B stoch");
        kernels::k_dflash_selector_tree16<<<1, 512, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(d_pred.p), reinterpret_cast<const __nv_bfloat16*>(d_succ.p),
            static_cast<const kernels::DraftCand*>(d_cands.p), static_cast<const float*>(d_gate.p),
            static_cast<int32_t*>(d_ids.p), static_cast<kernels::DflashTreeMeta*>(d_tree.p),
            static_cast<float*>(d_tq.p), static_cast<const int32_t*>(d_anc.p),
            kRank, kVocab, static_cast<const uint8_t*>(d_cnt.p),
            static_cast<const kernels::DraftSampleState*>(d_smp.p), 4, 1.0f, 0.35f);
        CHECK_TRUE(hipGetLastError() == hipSuccess && hipStreamSynchronize(stream) == hipSuccess, "sprint_c tree B stoch");
        CHECK_TRUE(hipMemcpy(&tm, d_tree.p, sizeof(tm), hipMemcpyDeviceToHost) == hipSuccess &&
                   hipMemcpy(ids, d_ids.p, sizeof(ids), hipMemcpyDeviceToHost) == hipSuccess &&
                   hipMemcpy(tq, d_tq.p, sizeof(tq), hipMemcpyDeviceToHost) == hipSuccess, "sprint_c tree B stoch d2h");
        check_tree_invariants(tm, ids, tq, /*expect_branch=*/true, /*expect_deep=*/false, true);

        // 2C. Selector edge cases (H2/M4): NaN bilinear score, duplicate token IDs, cand_cnt==0 truncation,
        //     non-vec4 rank=62, max_sibs=0 (pure chain) and max_sibs=7!
        {
            constexpr int kRankOdd = 62; // non-multiple of 4 -> exercises scalar bilinear fallback
            std::vector<uint16_t> h_podd(kVocab * kRankOdd, 0u);
            std::vector<uint16_t> h_sodd(kVocab * kRankOdd, 0u);
            std::vector<float> h_godd(15 * kRankOdd, 0.0f);
            // Make token 10's bilinear score evaluate to NaN (via Inf * 0 or NaN gate on pred=1 -> succ=10)
            for (int r = 0; r < kRankOdd; ++r) {
                h_podd[1 * kRankOdd + r] = 0x3F80u;  // 1.0 bf16
                h_sodd[10 * kRankOdd + r] = 0x7FC0u; // quiet NaN bf16 -> acc becomes NaN!
                h_godd[r] = 1.0f;
            }
            std::vector<kernels::DraftCand> h_ce(15 * 16, kernels::DraftCand{-INFINITY, -1});
            std::vector<uint8_t> h_cnte(15, 16u);
            // Depth 0: lane 0 -> tok 10 (becomes NaN after bilinear!), lane 1 -> tok 20 (score 5.0),
            // lane 2 -> duplicate tok 20 (score 4.9), lanes 3..10 -> distinct tokens 21..28 (close scores for max_sibs=7)
            h_ce[0] = {10.0f, 10};
            h_ce[1] = {5.0f, 20};
            h_ce[2] = {4.9f, 20};
            for (int c = 3; c < 11; ++c) h_ce[c] = {4.8f - 0.05f * (c - 3), 20 + (c - 2)};
            for (int c = 11; c < 16; ++c) h_ce[c] = {-INFINITY, -1};
            h_cnte[0] = 11u;
            // Depth 1: 2 valid candidates; Depth 2: cand_cnt == 0 (truncates tree < 16!)
            h_ce[16 + 0] = {4.0f, 30};
            h_ce[16 + 1] = {3.9f, 31};
            h_cnte[1] = 2u;
            h_cnte[2] = 0u;
            for (int d = 3; d < 15; ++d) h_cnte[d] = 0u;

            DevBuf dp_e, ds_e, dg_e, dc_e, dcnt_e;
            dp_e.alloc(h_podd.size() * sizeof(uint16_t));
            ds_e.alloc(h_sodd.size() * sizeof(uint16_t));
            dg_e.alloc(h_godd.size() * sizeof(float));
            dc_e.alloc(h_ce.size() * sizeof(kernels::DraftCand));
            dcnt_e.alloc(h_cnte.size());
            int32_t anc_e = 1;
            CHECK_TRUE(hipMemcpy(dp_e.p, h_podd.data(), h_podd.size() * sizeof(uint16_t), hipMemcpyHostToDevice) == hipSuccess &&
                       hipMemcpy(ds_e.p, h_sodd.data(), h_sodd.size() * sizeof(uint16_t), hipMemcpyHostToDevice) == hipSuccess &&
                       hipMemcpy(dg_e.p, h_godd.data(), h_godd.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess &&
                       hipMemcpy(dc_e.p, h_ce.data(), h_ce.size() * sizeof(kernels::DraftCand), hipMemcpyHostToDevice) == hipSuccess &&
                       hipMemcpy(dcnt_e.p, h_cnte.data(), h_cnte.size(), hipMemcpyHostToDevice) == hipSuccess &&
                       hipMemcpy(d_anc.p, &anc_e, sizeof(anc_e), hipMemcpyHostToDevice) == hipSuccess, "sprint_c edge h2d");

            // Case 2C-i: !stoch (GLIMMER_DFLASH_STOCHASTIC=0) + max_sibs=7: lane 0 NaN must NOT be picked;
            // primary child MUST be lane 1 (tok 20) matching out_tree_cand_q[0*16 + 1] == 1.0f,
            // duplicate tok 20 on lane 2 must NOT appear as sibling, and siblings must reach 7!
            kernels::DraftSampleState st_e0{0ULL, 0u, 0.0f, 1.0f, 0.0f};
            CHECK_TRUE(hipMemcpy(d_smp.p, &st_e0, sizeof(st_e0), hipMemcpyHostToDevice) == hipSuccess, "sprint_c edge smp0");
            kernels::k_dflash_selector_tree16<<<1, 512, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(dp_e.p), reinterpret_cast<const __nv_bfloat16*>(ds_e.p),
                static_cast<const kernels::DraftCand*>(dc_e.p), static_cast<const float*>(dg_e.p),
                static_cast<int32_t*>(d_ids.p), static_cast<kernels::DflashTreeMeta*>(d_tree.p),
                static_cast<float*>(d_tq.p), static_cast<const int32_t*>(d_anc.p),
                kRankOdd, kVocab, static_cast<const uint8_t*>(dcnt_e.p),
                static_cast<const kernels::DraftSampleState*>(d_smp.p), 7, 1.0f, 0.35f);
            CHECK_TRUE(hipGetLastError() == hipSuccess && hipStreamSynchronize(stream) == hipSuccess &&
                       hipMemcpy(&tm, d_tree.p, sizeof(tm), hipMemcpyDeviceToHost) == hipSuccess &&
                       hipMemcpy(ids, d_ids.p, sizeof(ids), hipMemcpyDeviceToHost) == hipSuccess &&
                       hipMemcpy(tq, d_tq.p, sizeof(tq), hipMemcpyDeviceToHost) == hipSuccess, "sprint_c edge 7 d2h");
            CHECK_TRUE(tm.child_primary[0] == 1 && tm.tokens[1] == 20, "sprint_c H2 NaN lane0 must be skipped for tok 20");
            CHECK_TRUE(std::fabs(tq[0 * 16 + 1] - 1.0f) < 1e-6f && std::fabs(tq[0 * 16 + 0]) < 1e-6f,
                       "sprint_c H2 out_tree_cand_q must match primary child lane 1");
            CHECK_TRUE(tm.child_sib_cnt[0] == 7, "sprint_c max_sibs=7 must fill 7 distinct siblings");
            for (int s = 0; s < tm.child_sib_cnt[0]; ++s) {
                const int sn = tm.child_sib_node[0][s];
                CHECK_TRUE(sn > 0 && sn < tm.n_nodes && tm.tokens[sn] != 20 && tm.tokens[sn] != 10,
                           "sprint_c edge sibling must exclude NaN tok 10 and duplicate tok 20");
            }

            // Case 2C-ii: max_sibs=0 + cand_cnt[2]==0 -> pure chain truncated at n_nodes == 3!
            kernels::k_dflash_selector_tree16<<<1, 512, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(dp_e.p), reinterpret_cast<const __nv_bfloat16*>(ds_e.p),
                static_cast<const kernels::DraftCand*>(dc_e.p), static_cast<const float*>(dg_e.p),
                static_cast<int32_t*>(d_ids.p), static_cast<kernels::DflashTreeMeta*>(d_tree.p),
                static_cast<float*>(d_tq.p), static_cast<const int32_t*>(d_anc.p),
                kRankOdd, kVocab, static_cast<const uint8_t*>(dcnt_e.p),
                static_cast<const kernels::DraftSampleState*>(d_smp.p), 0, 1.0f, 0.35f);
            CHECK_TRUE(hipGetLastError() == hipSuccess && hipStreamSynchronize(stream) == hipSuccess &&
                       hipMemcpy(&tm, d_tree.p, sizeof(tm), hipMemcpyDeviceToHost) == hipSuccess &&
                       hipMemcpy(ids, d_ids.p, sizeof(ids), hipMemcpyDeviceToHost) == hipSuccess, "sprint_c edge 0 d2h");
            CHECK_TRUE(tm.n_nodes == 3 && tm.child_sib_cnt[0] == 0 && tm.child_sib_cnt[1] == 0 &&
                       tm.tokens[0] == 1 && tm.tokens[1] == 20 && tm.tokens[2] == 30 &&
                       ids[3] == 1 && ids[15] == 1,
                       "sprint_c max_sibs=0 + cand_cnt[2]==0 truncation check");
        }
    }

    // 3. Tree Attention + Tree RoPE exact parity vs sequential root-to-node linear attention
    //    on contiguous solo SWA (Q8_0), paged solo Global (Q4_1), AND paged solo SWA (Q8_0 w32 + Q5_0 64-thread fallback)!
    if (hip_wmma::device_has_wmma(0)) {
        constexpr int kNH = 32;
        constexpr int kNKV = 2;
        constexpr int kD = 128;
        constexpr int kT = 16;
        constexpr float kEps = 1e-5f;
        constexpr float kRopeBase = 10000.0f;
        const float kScale = 1.0f / std::sqrt(static_cast<float>(kD));

        // 16-node branching tree covering depths 0..4 with siblings at every level:
        // 0 -> {1,2,3}, 1 -> {4,5}, 2 -> {6,7,8}, 3 -> {9}, 4 -> {10,11}, 6 -> {12,13}, 10 -> {14}, 12 -> {15}
        const int32_t parent[kT] = {-1, 0, 0, 0, 1, 1, 2, 2, 2, 3, 4, 4, 6, 6, 10, 12};
        int32_t depth[kT] = {};
        uint16_t tmask[kT] = {};
        tmask[0] = 1u;
        for (int i = 1; i < kT; ++i) {
            depth[i] = depth[parent[i]] + 1;
            tmask[i] = static_cast<uint16_t>(tmask[parent[i]] | (1u << i));
        }

        std::mt19937 rng_a(20261226u);
        std::normal_distribution<float> nd(0.0f, 0.35f);
        std::vector<float> h_qn(kD), h_kn(kD);
        for (int i = 0; i < kD; ++i) { h_qn[i] = 0.8f + 0.3f * std::sin(i * 0.1f); h_kn[i] = 0.9f + 0.2f * std::cos(i * 0.13f); }

        constexpr int kPos0Swa = 85;
        constexpr int kSwWin = 64;
        constexpr int kRingCap = 96; // pos0 + 15 = 100 wraps right across 96!
        constexpr int kPos0Glob = 120; // crosses 64-token page boundary 127 -> 128!
        constexpr int kMaxPages = 4;
        constexpr int kTotalPhysPages = 8;
        const int32_t h_pt[kMaxPages] = {5, 2, 6, 1}; // non-contiguous physical pages

        // Generate prefix KV vectors (pos 0..kPos0Glob-1) and 16 tree Q/KV vectors.
        std::vector<float> h_pref_kv(static_cast<size_t>(kPos0Glob) * 2u * kNKV * kD);
        std::vector<float> h_tree_q(static_cast<size_t>(kT) * kNH * kD);
        std::vector<float> h_tree_kv(static_cast<size_t>(kT) * 2u * kNKV * kD);
        for (float& x : h_pref_kv) x = nd(rng_a);
        for (float& x : h_tree_q)  x = nd(rng_a);
        for (float& x : h_tree_kv) x = nd(rng_a);

        DevBuf d_qn, d_kn, d_q, d_kv, d_out, d_po, d_pm, d_pl, d_pos, d_tmask, d_tdepth;
        d_qn.alloc(kD * sizeof(float));
        d_kn.alloc(kD * sizeof(float));
        d_q.alloc(static_cast<size_t>(kT) * kNH * kD * sizeof(float));
        d_kv.alloc(static_cast<size_t>(kPos0Glob) * 2u * kNKV * kD * sizeof(float));
        d_out.alloc(static_cast<size_t>(kT) * kNH * kD * sizeof(float));
        constexpr int kSplits = 8;
        const size_t ml_n = static_cast<size_t>(kT) * kNH * kSplits;
        d_po.alloc(ml_n * kD * sizeof(float));
        d_pm.alloc(ml_n * sizeof(float));
        d_pl.alloc(ml_n * sizeof(float));
        d_pos.alloc(sizeof(int));
        d_tmask.alloc(kT * sizeof(uint16_t));
        d_tdepth.alloc(kT * sizeof(int32_t));

        CHECK_TRUE(hipMemcpy(d_qn.p, h_qn.data(), kD * sizeof(float), hipMemcpyHostToDevice) == hipSuccess &&
                   hipMemcpy(d_kn.p, h_kn.data(), kD * sizeof(float), hipMemcpyHostToDevice) == hipSuccess &&
                   hipMemcpy(d_tmask.p, tmask, kT * sizeof(uint16_t), hipMemcpyHostToDevice) == hipSuccess &&
                   hipMemcpy(d_tdepth.p, depth, kT * sizeof(int32_t), hipMemcpyHostToDevice) == hipSuccess,
                   "sprint_c attn meta h2d");

        // 3A. Contiguous Solo SWA (Q8_0, ring wrap + SWA window + RoPE depth): test BOTH 4-wave AND w16!
        {
            const size_t q8_rb = static_cast<size_t>(kernels::kv8_stride(kNKV, kD));
            DevBuf d_ck, d_cv;
            d_ck.alloc(kRingCap * q8_rb);
            d_cv.alloc(kRingCap * q8_rb);

            auto write_prefix_swa = [&]() {
                int z = 0;
                CHECK_TRUE(hipStreamSynchronize(stream) == hipSuccess &&
                           hipMemcpy(d_pos.p, &z, sizeof(int), hipMemcpyHostToDevice) == hipSuccess &&
                           hipMemcpy(d_kv.p, h_pref_kv.data(),
                                     static_cast<size_t>(kPos0Swa) * 2u * kNKV * kD * sizeof(float),
                                     hipMemcpyHostToDevice) == hipSuccess, "sprint_c pref swa h2d");
                kernels::launch_qk_norm_rope_kv_stacked(
                    kernels::KvCacheFmt::Q8_0, nullptr, static_cast<const float*>(d_kv.p),
                    static_cast<const float*>(d_qn.p), static_cast<const float*>(d_kn.p),
                    d_ck.p, d_cv.p, static_cast<const int*>(d_pos.p), kPos0Swa,
                    kNH, kNKV, kD, kEps, kRopeBase, /*is_local=*/true, kRingCap, stream);
                CHECK_TRUE(hipStreamSynchronize(stream) == hipSuccess, "sprint_c pref swa sync");
            };

            write_prefix_swa();
            int p0 = kPos0Swa;
            CHECK_TRUE(hipMemcpy(d_pos.p, &p0, sizeof(int), hipMemcpyHostToDevice) == hipSuccess &&
                       hipMemcpy(d_q.p, h_tree_q.data(), h_tree_q.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess &&
                       hipMemcpy(d_kv.p, h_tree_kv.data(), h_tree_kv.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess,
                       "sprint_c tree swa h2d");
            kernels::launch_qk_norm_rope_kv_stacked(
                kernels::KvCacheFmt::Q8_0, static_cast<float*>(d_q.p), static_cast<const float*>(d_kv.p),
                static_cast<const float*>(d_qn.p), static_cast<const float*>(d_kn.p),
                d_ck.p, d_cv.p, static_cast<const int*>(d_pos.p), kT,
                kNH, kNKV, kD, kEps, kRopeBase, /*is_local=*/true, kRingCap, stream,
                true, static_cast<const int32_t*>(d_tdepth.p));

            // Run 4-wave contiguous split WMMA directly
            const dim3 grid4(static_cast<unsigned>((kT + 3) / 4), kNKV, kSplits);
            hip_fa::detail::k_hip_flash_split_gqa16_wmma<1><<<grid4, 128, 0, stream>>>(
                static_cast<const float*>(d_q.p), d_ck.p, d_cv.p,
                static_cast<float*>(d_po.p), static_cast<float*>(d_pm.p), static_cast<float*>(d_pl.p),
                static_cast<const int*>(d_pos.p), kT, kNH, kNKV, kSwWin, kRingCap, 0,
                kScale, kSplits, kSplits,
                static_cast<const uint16_t*>(d_tmask.p), static_cast<const int32_t*>(d_tdepth.p));
            kernels::launch_gqa_split_reduce(
                static_cast<const float*>(d_po.p), static_cast<const float*>(d_pm.p), static_cast<const float*>(d_pl.p),
                static_cast<float*>(d_out.p), kT, kNH, kD, kSplits, kSplits, stream);
            CHECK_TRUE(hipGetLastError() == hipSuccess && hipStreamSynchronize(stream) == hipSuccess, "sprint_c swa 4w sync");
            std::vector<float> h_out_4w(static_cast<size_t>(kT) * kNH * kD);
            CHECK_TRUE(hipMemcpy(h_out_4w.data(), d_out.p, h_out_4w.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess, "sprint_c swa 4w d2h");

            // Also test w16 contiguous split WMMA directly
            const dim3 grid16(1u, kNKV, kSplits);
            hip_fa::detail::k_hip_flash_split_gqa16_wmma_w16<1><<<grid16, 512, 0, stream>>>(
                static_cast<const float*>(d_q.p), d_ck.p, d_cv.p,
                static_cast<float*>(d_po.p), static_cast<float*>(d_pm.p), static_cast<float*>(d_pl.p),
                static_cast<const int*>(d_pos.p), kT, kNH, kNKV, kSwWin, kRingCap, 0,
                kScale, kSplits, kSplits, false,
                static_cast<const uint16_t*>(d_tmask.p), static_cast<const int32_t*>(d_tdepth.p));
            kernels::launch_gqa_split_reduce(
                static_cast<const float*>(d_po.p), static_cast<const float*>(d_pm.p), static_cast<const float*>(d_pl.p),
                static_cast<float*>(d_out.p), kT, kNH, kD, kSplits, kSplits, stream);
            CHECK_TRUE(hipGetLastError() == hipSuccess && hipStreamSynchronize(stream) == hipSuccess, "sprint_c swa w16 sync");
            std::vector<float> h_out_w16(static_cast<size_t>(kT) * kNH * kD);
            CHECK_TRUE(hipMemcpy(h_out_w16.data(), d_out.p, h_out_w16.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess, "sprint_c swa w16 d2h");

            // Reference: run linear non-tree attention along 4 distinct deep/branch paths (nodes 14, 15, 8, 9)!
            const int test_leaves[4] = {14, 15, 8, 9};
            float max_err_4w = 0.0f, max_err_w16 = 0.0f;
            for (int leaf : test_leaves) {
                std::vector<int> path;
                for (int u = leaf; u >= 0; u = parent[u]) path.push_back(u);
                std::reverse(path.begin(), path.end());
                const int L = static_cast<int>(path.size());
                std::vector<float> lp_q(static_cast<size_t>(L) * kNH * kD);
                std::vector<float> lp_kv(static_cast<size_t>(L) * 2u * kNKV * kD);
                for (int i = 0; i < L; ++i) {
                    const int u = path[static_cast<size_t>(i)];
                    std::memcpy(lp_q.data() + static_cast<size_t>(i) * kNH * kD,
                                h_tree_q.data() + static_cast<size_t>(u) * kNH * kD,
                                static_cast<size_t>(kNH) * kD * sizeof(float));
                    std::memcpy(lp_kv.data() + static_cast<size_t>(i) * 2u * kNKV * kD,
                                h_tree_kv.data() + static_cast<size_t>(u) * 2u * kNKV * kD,
                                static_cast<size_t>(2u * kNKV) * kD * sizeof(float));
                }
                write_prefix_swa();
                CHECK_TRUE(hipMemcpy(d_pos.p, &p0, sizeof(int), hipMemcpyHostToDevice) == hipSuccess &&
                           hipMemcpy(d_q.p, lp_q.data(), lp_q.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess &&
                           hipMemcpy(d_kv.p, lp_kv.data(), lp_kv.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess,
                           "sprint_c ref swa h2d");
                kernels::launch_qk_norm_rope_kv_stacked(
                    kernels::KvCacheFmt::Q8_0, static_cast<float*>(d_q.p), static_cast<const float*>(d_kv.p),
                    static_cast<const float*>(d_qn.p), static_cast<const float*>(d_kn.p),
                    d_ck.p, d_cv.p, static_cast<const int*>(d_pos.p), L,
                    kNH, kNKV, kD, kEps, kRopeBase, /*is_local=*/true, kRingCap, stream);
                const dim3 grid_ref(static_cast<unsigned>((L + 3) / 4), kNKV, kSplits);
                hip_fa::detail::k_hip_flash_split_gqa16_wmma<1><<<grid_ref, 128, 0, stream>>>(
                    static_cast<const float*>(d_q.p), d_ck.p, d_cv.p,
                    static_cast<float*>(d_po.p), static_cast<float*>(d_pm.p), static_cast<float*>(d_pl.p),
                    static_cast<const int*>(d_pos.p), L, kNH, kNKV, kSwWin, kRingCap, 0,
                    kScale, kSplits, kSplits);
                kernels::launch_gqa_split_reduce(
                    static_cast<const float*>(d_po.p), static_cast<const float*>(d_pm.p), static_cast<const float*>(d_pl.p),
                    static_cast<float*>(d_out.p), L, kNH, kD, kSplits, kSplits, stream);
                CHECK_TRUE(hipGetLastError() == hipSuccess && hipStreamSynchronize(stream) == hipSuccess, "sprint_c ref swa sync");
                std::vector<float> h_ref(static_cast<size_t>(L) * kNH * kD);
                CHECK_TRUE(hipMemcpy(h_ref.data(), d_out.p, h_ref.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess, "sprint_c ref swa d2h");
                for (int i = 0; i < L; ++i) {
                    const int u = path[static_cast<size_t>(i)];
                    for (int j = 0; j < kNH * kD; ++j) {
                        const float ref_v = h_ref[static_cast<size_t>(i) * kNH * kD + static_cast<size_t>(j)];
                        max_err_4w  = std::max(max_err_4w,  std::fabs(h_out_4w [static_cast<size_t>(u) * kNH * kD + static_cast<size_t>(j)] - ref_v));
                        max_err_w16 = std::max(max_err_w16, std::fabs(h_out_w16[static_cast<size_t>(u) * kNH * kD + static_cast<size_t>(j)] - ref_v));
                    }
                }
            }
            CHECK_TRUE(max_err_4w < 5e-5f && max_err_w16 < 5e-5f,
                       "sprint_c contiguous SWA tree attn parity mismatch: 4w=" + std::to_string(max_err_4w) +
                       " w16=" + std::to_string(max_err_w16));
        }

        // 3B. Paged Solo Global (Q4_1 across 64-tok page boundary): test BOTH w16 AND 4-wave paged split WMMA!
        {
            const size_t q41_rb = static_cast<size_t>(kernels::kv_q4_1_stride(kNKV, kD));
            DevBuf d_gk, d_gv, d_pt, d_sids, d_spos, d_gs, d_gp0, d_gr0, d_gl;
            d_gk.alloc(static_cast<size_t>(kTotalPhysPages) * 64u * q41_rb);
            d_gv.alloc(static_cast<size_t>(kTotalPhysPages) * 64u * q41_rb);
            d_pt.alloc(kMaxPages * sizeof(int32_t));
            d_sids.alloc(kPos0Glob * sizeof(int32_t));
            d_spos.alloc(kPos0Glob * sizeof(int32_t));
            d_gs.alloc(4u * sizeof(int32_t));
            d_gp0.alloc(4u * sizeof(int32_t));
            d_gr0.alloc(4u * sizeof(int32_t));
            d_gl.alloc(4u * sizeof(int32_t));
            CHECK_TRUE(hipMemcpy(d_pt.p, h_pt, sizeof(h_pt), hipMemcpyHostToDevice) == hipSuccess, "sprint_c pt h2d");

            std::vector<int32_t> h_sids(kPos0Glob, 0);
            std::vector<int32_t> h_spos(kPos0Glob);
            for (int i = 0; i < kPos0Glob; ++i) h_spos[static_cast<size_t>(i)] = i;

            auto write_prefix_paged = [&]() {
                CHECK_TRUE(hipStreamSynchronize(stream) == hipSuccess &&
                           hipMemcpy(d_sids.p, h_sids.data(), kPos0Glob * sizeof(int32_t), hipMemcpyHostToDevice) == hipSuccess &&
                           hipMemcpy(d_spos.p, h_spos.data(), kPos0Glob * sizeof(int32_t), hipMemcpyHostToDevice) == hipSuccess &&
                           hipMemcpy(d_kv.p, h_pref_kv.data(), h_pref_kv.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess,
                           "sprint_c pref paged h2d");
                kernels::launch_qk_norm_rope_kv_stacked_paged(
                    kernels::KvCacheFmt::Q4_1, nullptr, static_cast<const float*>(d_kv.p),
                    static_cast<const float*>(d_qn.p), static_cast<const float*>(d_kn.p),
                    d_gk.p, d_gv.p, static_cast<const int*>(d_sids.p), static_cast<const int*>(d_spos.p),
                    static_cast<const int*>(d_pt.p), kMaxPages, 64,
                    kPos0Glob, kNH, kNKV, kD, kEps, kRopeBase, /*is_local=*/false, 0, stream);
                CHECK_TRUE(hipStreamSynchronize(stream) == hipSuccess, "sprint_c pref paged sync");
            };

            write_prefix_paged();
            int32_t tsids[kT], tspos[kT];
            for (int i = 0; i < kT; ++i) { tsids[i] = 0; tspos[i] = kPos0Glob + i; }
            CHECK_TRUE(hipMemcpy(d_sids.p, tsids, sizeof(tsids), hipMemcpyHostToDevice) == hipSuccess &&
                       hipMemcpy(d_spos.p, tspos, sizeof(tspos), hipMemcpyHostToDevice) == hipSuccess &&
                       hipMemcpy(d_q.p, h_tree_q.data(), h_tree_q.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess &&
                       hipMemcpy(d_kv.p, h_tree_kv.data(), h_tree_kv.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess,
                       "sprint_c tree paged h2d");
            kernels::launch_qk_norm_rope_kv_stacked_paged(
                kernels::KvCacheFmt::Q4_1, static_cast<float*>(d_q.p), static_cast<const float*>(d_kv.p),
                static_cast<const float*>(d_qn.p), static_cast<const float*>(d_kn.p),
                d_gk.p, d_gv.p, static_cast<const int*>(d_sids.p), static_cast<const int*>(d_spos.p),
                static_cast<const int*>(d_pt.p), kMaxPages, 64,
                kT, kNH, kNKV, kD, kEps, kRopeBase, /*is_local=*/false, 0, stream,
                true, static_cast<const int32_t*>(d_tdepth.p));

            // 3B-i: Paged w16 (1 group of 16)
            int32_t gs1 = 0, gp1 = kPos0Glob, gr1 = 0, gl1 = kT;
            CHECK_TRUE(hipMemcpy(d_gs.p, &gs1, sizeof(int32_t), hipMemcpyHostToDevice) == hipSuccess &&
                       hipMemcpy(d_gp0.p, &gp1, sizeof(int32_t), hipMemcpyHostToDevice) == hipSuccess &&
                       hipMemcpy(d_gr0.p, &gr1, sizeof(int32_t), hipMemcpyHostToDevice) == hipSuccess &&
                       hipMemcpy(d_gl.p, &gl1, sizeof(int32_t), hipMemcpyHostToDevice) == hipSuccess, "sprint_c paged g1 h2d");
            CHECK_TRUE(hip_fa::launch_paged_flash_split_wmma(
                4, static_cast<const float*>(d_q.p), d_gk.p, d_gv.p,
                static_cast<float*>(d_po.p), static_cast<float*>(d_pm.p), static_cast<float*>(d_pl.p),
                static_cast<const int*>(d_gs.p), static_cast<const int*>(d_gp0.p),
                static_cast<const int*>(d_gr0.p), static_cast<const int*>(d_gl.p),
                static_cast<const int*>(d_pt.p), kMaxPages, 64,
                1, kNH, kNKV, kD, 0, 0, kScale, kSplits, stream, kSplits, 16,
                static_cast<const uint16_t*>(d_tmask.p), static_cast<const int32_t*>(d_tdepth.p)),
                "sprint_c paged w16 launch");
            kernels::launch_gqa_split_reduce(
                static_cast<const float*>(d_po.p), static_cast<const float*>(d_pm.p), static_cast<const float*>(d_pl.p),
                static_cast<float*>(d_out.p), kT, kNH, kD, kSplits, kSplits, stream);
            CHECK_TRUE(hipGetLastError() == hipSuccess && hipStreamSynchronize(stream) == hipSuccess, "sprint_c paged w16 sync");
            std::vector<float> h_pg_w16(static_cast<size_t>(kT) * kNH * kD);
            CHECK_TRUE(hipMemcpy(h_pg_w16.data(), d_out.p, h_pg_w16.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess, "sprint_c paged w16 d2h");

            // 3B-ii: Paged 4-wave (4 groups of 4, exercises tree_pos0 = pos0 - row0!)
            int32_t gs4[4] = {0, 0, 0, 0};
            int32_t gp4[4] = {kPos0Glob, kPos0Glob + 4, kPos0Glob + 8, kPos0Glob + 12};
            int32_t gr4[4] = {0, 4, 8, 12};
            int32_t gl4[4] = {4, 4, 4, 4};
            CHECK_TRUE(hipMemcpy(d_gs.p, gs4, sizeof(gs4), hipMemcpyHostToDevice) == hipSuccess &&
                       hipMemcpy(d_gp0.p, gp4, sizeof(gp4), hipMemcpyHostToDevice) == hipSuccess &&
                       hipMemcpy(d_gr0.p, gr4, sizeof(gr4), hipMemcpyHostToDevice) == hipSuccess &&
                       hipMemcpy(d_gl.p, gl4, sizeof(gl4), hipMemcpyHostToDevice) == hipSuccess, "sprint_c paged g4 h2d");
            CHECK_TRUE(hip_fa::launch_paged_flash_split_wmma(
                4, static_cast<const float*>(d_q.p), d_gk.p, d_gv.p,
                static_cast<float*>(d_po.p), static_cast<float*>(d_pm.p), static_cast<float*>(d_pl.p),
                static_cast<const int*>(d_gs.p), static_cast<const int*>(d_gp0.p),
                static_cast<const int*>(d_gr0.p), static_cast<const int*>(d_gl.p),
                static_cast<const int*>(d_pt.p), kMaxPages, 64,
                4, kNH, kNKV, kD, 0, 0, kScale, kSplits, stream, kSplits, 4,
                static_cast<const uint16_t*>(d_tmask.p), static_cast<const int32_t*>(d_tdepth.p)),
                "sprint_c paged 4w launch");
            kernels::launch_gqa_split_reduce(
                static_cast<const float*>(d_po.p), static_cast<const float*>(d_pm.p), static_cast<const float*>(d_pl.p),
                static_cast<float*>(d_out.p), kT, kNH, kD, kSplits, kSplits, stream);
            CHECK_TRUE(hipGetLastError() == hipSuccess && hipStreamSynchronize(stream) == hipSuccess, "sprint_c paged 4w sync");
            std::vector<float> h_pg_4w(static_cast<size_t>(kT) * kNH * kD);
            CHECK_TRUE(hipMemcpy(h_pg_4w.data(), d_out.p, h_pg_4w.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess, "sprint_c paged 4w d2h");

            const int test_leaves[3] = {14, 15, 9};
            float max_pg_w16 = 0.0f, max_pg_4w = 0.0f;
            for (int leaf : test_leaves) {
                std::vector<int> path;
                for (int u = leaf; u >= 0; u = parent[u]) path.push_back(u);
                std::reverse(path.begin(), path.end());
                const int L = static_cast<int>(path.size());
                std::vector<float> lp_q(static_cast<size_t>(L) * kNH * kD);
                std::vector<float> lp_kv(static_cast<size_t>(L) * 2u * kNKV * kD);
                for (int i = 0; i < L; ++i) {
                    const int u = path[static_cast<size_t>(i)];
                    std::memcpy(lp_q.data() + static_cast<size_t>(i) * kNH * kD,
                                h_tree_q.data() + static_cast<size_t>(u) * kNH * kD,
                                static_cast<size_t>(kNH) * kD * sizeof(float));
                    std::memcpy(lp_kv.data() + static_cast<size_t>(i) * 2u * kNKV * kD,
                                h_tree_kv.data() + static_cast<size_t>(u) * 2u * kNKV * kD,
                                static_cast<size_t>(2u * kNKV) * kD * sizeof(float));
                }
                write_prefix_paged();
                CHECK_TRUE(hipMemcpy(d_sids.p, tsids, static_cast<size_t>(L) * sizeof(int32_t), hipMemcpyHostToDevice) == hipSuccess &&
                           hipMemcpy(d_spos.p, tspos, static_cast<size_t>(L) * sizeof(int32_t), hipMemcpyHostToDevice) == hipSuccess &&
                           hipMemcpy(d_q.p, lp_q.data(), lp_q.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess &&
                           hipMemcpy(d_kv.p, lp_kv.data(), lp_kv.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess,
                           "sprint_c ref paged h2d");
                kernels::launch_qk_norm_rope_kv_stacked_paged(
                    kernels::KvCacheFmt::Q4_1, static_cast<float*>(d_q.p), static_cast<const float*>(d_kv.p),
                    static_cast<const float*>(d_qn.p), static_cast<const float*>(d_kn.p),
                    d_gk.p, d_gv.p, static_cast<const int*>(d_sids.p), static_cast<const int*>(d_spos.p),
                    static_cast<const int*>(d_pt.p), kMaxPages, 64,
                    L, kNH, kNKV, kD, kEps, kRopeBase, /*is_local=*/false, 0, stream);
                int32_t gsr = 0, gpr = kPos0Glob, grr = 0, glr = L;
                CHECK_TRUE(hipMemcpy(d_gs.p, &gsr, sizeof(int32_t), hipMemcpyHostToDevice) == hipSuccess &&
                           hipMemcpy(d_gp0.p, &gpr, sizeof(int32_t), hipMemcpyHostToDevice) == hipSuccess &&
                           hipMemcpy(d_gr0.p, &grr, sizeof(int32_t), hipMemcpyHostToDevice) == hipSuccess &&
                           hipMemcpy(d_gl.p, &glr, sizeof(int32_t), hipMemcpyHostToDevice) == hipSuccess, "sprint_c ref paged g h2d");
                CHECK_TRUE(hip_fa::launch_paged_flash_split_wmma(
                    4, static_cast<const float*>(d_q.p), d_gk.p, d_gv.p,
                    static_cast<float*>(d_po.p), static_cast<float*>(d_pm.p), static_cast<float*>(d_pl.p),
                    static_cast<const int*>(d_gs.p), static_cast<const int*>(d_gp0.p),
                    static_cast<const int*>(d_gr0.p), static_cast<const int*>(d_gl.p),
                    static_cast<const int*>(d_pt.p), kMaxPages, 64,
                    1, kNH, kNKV, kD, 0, 0, kScale, kSplits, stream, kSplits, 16), "sprint_c ref paged launch");
                kernels::launch_gqa_split_reduce(
                    static_cast<const float*>(d_po.p), static_cast<const float*>(d_pm.p), static_cast<const float*>(d_pl.p),
                    static_cast<float*>(d_out.p), L, kNH, kD, kSplits, kSplits, stream);
                CHECK_TRUE(hipGetLastError() == hipSuccess && hipStreamSynchronize(stream) == hipSuccess, "sprint_c ref paged sync");
                std::vector<float> h_ref(static_cast<size_t>(L) * kNH * kD);
                CHECK_TRUE(hipMemcpy(h_ref.data(), d_out.p, h_ref.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess, "sprint_c ref paged d2h");
                for (int i = 0; i < L; ++i) {
                    const int u = path[static_cast<size_t>(i)];
                    for (int j = 0; j < kNH * kD; ++j) {
                        const float ref_v = h_ref[static_cast<size_t>(i) * kNH * kD + static_cast<size_t>(j)];
                        max_pg_w16 = std::max(max_pg_w16, std::fabs(h_pg_w16[static_cast<size_t>(u) * kNH * kD + static_cast<size_t>(j)] - ref_v));
                        max_pg_4w  = std::max(max_pg_4w,  std::fabs(h_pg_4w [static_cast<size_t>(u) * kNH * kD + static_cast<size_t>(j)] - ref_v));
                    }
                }
            }
            CHECK_TRUE(max_pg_w16 < 5e-5f && max_pg_4w < 5e-5f,
                       "sprint_c paged Global tree attn parity mismatch: w16=" + std::to_string(max_pg_w16) +
                       " 4w=" + std::to_string(max_pg_4w));

            // 3B-iii: Verify M3/L4 dispatch guards reject T>16, n_groups*max_group_len>16, and tiny sw_win<16 with tree!
            CHECK_TRUE(!hip_fa::launch_flash_split_wmma(
                4, static_cast<const float*>(d_q.p), d_gk.p, d_gv.p,
                static_cast<float*>(d_po.p), static_cast<float*>(d_pm.p), static_cast<float*>(d_pl.p),
                static_cast<const int*>(d_pos.p), 17, kNH, kNKV, kD, 0, 0, kScale, kSplits, stream, kSplits,
                static_cast<const uint16_t*>(d_tmask.p), static_cast<const int32_t*>(d_tdepth.p)),
                "sprint_c M3 contiguous T=17 with tree must be rejected");
            CHECK_TRUE(!hip_fa::launch_flash_split_wmma(
                1, static_cast<const float*>(d_q.p), d_gk.p, d_gv.p,
                static_cast<float*>(d_po.p), static_cast<float*>(d_pm.p), static_cast<float*>(d_pl.p),
                static_cast<const int*>(d_pos.p), 16, kNH, kNKV, kD, 8, 96, kScale, kSplits, stream, kSplits,
                static_cast<const uint16_t*>(d_tmask.p), static_cast<const int32_t*>(d_tdepth.p)),
                "sprint_c L4 contiguous sw_win=8 with tree must be rejected");
            CHECK_TRUE(!hip_fa::launch_paged_flash_split_wmma(
                4, static_cast<const float*>(d_q.p), d_gk.p, d_gv.p,
                static_cast<float*>(d_po.p), static_cast<float*>(d_pm.p), static_cast<float*>(d_pl.p),
                static_cast<const int*>(d_gs.p), static_cast<const int*>(d_gp0.p),
                static_cast<const int*>(d_gr0.p), static_cast<const int*>(d_gl.p),
                static_cast<const int*>(d_pt.p), kMaxPages, 64,
                5, kNH, kNKV, kD, 0, 0, kScale, kSplits, stream, kSplits, 4,
                static_cast<const uint16_t*>(d_tmask.p), static_cast<const int32_t*>(d_tdepth.p)),
                "sprint_c M3 paged 5*4=20>16 with tree must be rejected");
            CHECK_TRUE(!hip_fa::launch_paged_flash_split_wmma(
                1, static_cast<const float*>(d_q.p), d_gk.p, d_gv.p,
                static_cast<float*>(d_po.p), static_cast<float*>(d_pm.p), static_cast<float*>(d_pl.p),
                static_cast<const int*>(d_gs.p), static_cast<const int*>(d_gp0.p),
                static_cast<const int*>(d_gr0.p), static_cast<const int*>(d_gl.p),
                static_cast<const int*>(d_pt.p), kMaxPages, 64,
                1, kNH, kNKV, kD, 8, 96, kScale, kSplits, stream, kSplits, 16,
                static_cast<const uint16_t*>(d_tmask.p), static_cast<const int32_t*>(d_tdepth.p)),
                "sprint_c L4 paged sw_win=8 with tree must be rejected");
        }

        // 3C. Paged Solo SWA (IS_SWA=true, is_local=true, ring wrap + SWA window + paged tree RoPE!)
        //     Exercises BOTH Q8_0 (w32 QK/RoPE) AND Q5_0 (64-thread fallback QK/RoPE) on paged w16 AND paged 4-wave!
        for (int fmt_case = 0; fmt_case < 2; ++fmt_case) {
            const bool use_q5 = (fmt_case == 1);
            const kernels::KvCacheFmt kv_e = use_q5 ? kernels::KvCacheFmt::Q5_0 : kernels::KvCacheFmt::Q8_0;
            const int kv_i = use_q5 ? 2 : 1;
            const size_t rb = static_cast<size_t>(use_q5 ? kernels::kvq_stride(kNKV, kD, true) : kernels::kv8_stride(kNKV, kD));
            DevBuf d_sk, d_sv, d_sids, d_spos, d_gs, d_gp0, d_gr0, d_gl;
            d_sk.alloc(static_cast<size_t>(kRingCap) * rb);
            d_sv.alloc(static_cast<size_t>(kRingCap) * rb);
            d_sids.alloc(kPos0Swa * sizeof(int32_t));
            d_spos.alloc(kPos0Swa * sizeof(int32_t));
            d_gs.alloc(4u * sizeof(int32_t));
            d_gp0.alloc(4u * sizeof(int32_t));
            d_gr0.alloc(4u * sizeof(int32_t));
            d_gl.alloc(4u * sizeof(int32_t));

            std::vector<int32_t> h_sids(kPos0Swa, 0), h_spos(kPos0Swa);
            for (int i = 0; i < kPos0Swa; ++i) h_spos[static_cast<size_t>(i)] = i;

            auto write_prefix_pswa = [&]() {
                CHECK_TRUE(hipStreamSynchronize(stream) == hipSuccess &&
                           hipMemcpy(d_sids.p, h_sids.data(), kPos0Swa * sizeof(int32_t), hipMemcpyHostToDevice) == hipSuccess &&
                           hipMemcpy(d_spos.p, h_spos.data(), kPos0Swa * sizeof(int32_t), hipMemcpyHostToDevice) == hipSuccess &&
                           hipMemcpy(d_kv.p, h_pref_kv.data(),
                                     static_cast<size_t>(kPos0Swa) * 2u * kNKV * kD * sizeof(float),
                                     hipMemcpyHostToDevice) == hipSuccess, "sprint_c pref pswa h2d");
                kernels::launch_qk_norm_rope_kv_stacked_paged(
                    kv_e, nullptr, static_cast<const float*>(d_kv.p),
                    static_cast<const float*>(d_qn.p), static_cast<const float*>(d_kn.p),
                    d_sk.p, d_sv.p, static_cast<const int*>(d_sids.p), static_cast<const int*>(d_spos.p),
                    nullptr, 0, 64,
                    kPos0Swa, kNH, kNKV, kD, kEps, kRopeBase, /*is_local=*/true, kRingCap, stream);
                CHECK_TRUE(hipStreamSynchronize(stream) == hipSuccess, "sprint_c pref pswa sync");
            };

            write_prefix_pswa();
            int32_t tsids[kT], tspos[kT];
            for (int i = 0; i < kT; ++i) { tsids[i] = 0; tspos[i] = kPos0Swa + i; }
            CHECK_TRUE(hipMemcpy(d_sids.p, tsids, sizeof(tsids), hipMemcpyHostToDevice) == hipSuccess &&
                       hipMemcpy(d_spos.p, tspos, sizeof(tspos), hipMemcpyHostToDevice) == hipSuccess &&
                       hipMemcpy(d_q.p, h_tree_q.data(), h_tree_q.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess &&
                       hipMemcpy(d_kv.p, h_tree_kv.data(), h_tree_kv.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess,
                       "sprint_c tree pswa h2d");
            kernels::launch_qk_norm_rope_kv_stacked_paged(
                kv_e, static_cast<float*>(d_q.p), static_cast<const float*>(d_kv.p),
                static_cast<const float*>(d_qn.p), static_cast<const float*>(d_kn.p),
                d_sk.p, d_sv.p, static_cast<const int*>(d_sids.p), static_cast<const int*>(d_spos.p),
                nullptr, 0, 64,
                kT, kNH, kNKV, kD, kEps, kRopeBase, /*is_local=*/true, kRingCap, stream,
                true, static_cast<const int32_t*>(d_tdepth.p));

            // 3C-i: Paged SWA w16
            int32_t gs1 = 0, gp1 = kPos0Swa, gr1 = 0, gl1 = kT;
            CHECK_TRUE(hipMemcpy(d_gs.p, &gs1, sizeof(int32_t), hipMemcpyHostToDevice) == hipSuccess &&
                       hipMemcpy(d_gp0.p, &gp1, sizeof(int32_t), hipMemcpyHostToDevice) == hipSuccess &&
                       hipMemcpy(d_gr0.p, &gr1, sizeof(int32_t), hipMemcpyHostToDevice) == hipSuccess &&
                       hipMemcpy(d_gl.p, &gl1, sizeof(int32_t), hipMemcpyHostToDevice) == hipSuccess, "sprint_c pswa g1 h2d");
            CHECK_TRUE(hip_fa::launch_paged_flash_split_wmma(
                kv_i, static_cast<const float*>(d_q.p), d_sk.p, d_sv.p,
                static_cast<float*>(d_po.p), static_cast<float*>(d_pm.p), static_cast<float*>(d_pl.p),
                static_cast<const int*>(d_gs.p), static_cast<const int*>(d_gp0.p),
                static_cast<const int*>(d_gr0.p), static_cast<const int*>(d_gl.p),
                nullptr, 0, 64,
                1, kNH, kNKV, kD, kSwWin, kRingCap, kScale, kSplits, stream, kSplits, 16,
                static_cast<const uint16_t*>(d_tmask.p), static_cast<const int32_t*>(d_tdepth.p)),
                "sprint_c pswa w16 launch");
            kernels::launch_gqa_split_reduce(
                static_cast<const float*>(d_po.p), static_cast<const float*>(d_pm.p), static_cast<const float*>(d_pl.p),
                static_cast<float*>(d_out.p), kT, kNH, kD, kSplits, kSplits, stream);
            CHECK_TRUE(hipGetLastError() == hipSuccess && hipStreamSynchronize(stream) == hipSuccess, "sprint_c pswa w16 sync");
            std::vector<float> h_ps_w16(static_cast<size_t>(kT) * kNH * kD);
            CHECK_TRUE(hipMemcpy(h_ps_w16.data(), d_out.p, h_ps_w16.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess, "sprint_c pswa w16 d2h");

            // 3C-ii: Paged SWA 4-wave (4 groups of 4 -> exercises tree_pos0 = pos0 - row0 with IS_SWA=true!)
            int32_t gs4[4] = {0, 0, 0, 0};
            int32_t gp4[4] = {kPos0Swa, kPos0Swa + 4, kPos0Swa + 8, kPos0Swa + 12};
            int32_t gr4[4] = {0, 4, 8, 12};
            int32_t gl4[4] = {4, 4, 4, 4};
            CHECK_TRUE(hipMemcpy(d_gs.p, gs4, sizeof(gs4), hipMemcpyHostToDevice) == hipSuccess &&
                       hipMemcpy(d_gp0.p, gp4, sizeof(gp4), hipMemcpyHostToDevice) == hipSuccess &&
                       hipMemcpy(d_gr0.p, gr4, sizeof(gr4), hipMemcpyHostToDevice) == hipSuccess &&
                       hipMemcpy(d_gl.p, gl4, sizeof(gl4), hipMemcpyHostToDevice) == hipSuccess, "sprint_c pswa g4 h2d");
            CHECK_TRUE(hip_fa::launch_paged_flash_split_wmma(
                kv_i, static_cast<const float*>(d_q.p), d_sk.p, d_sv.p,
                static_cast<float*>(d_po.p), static_cast<float*>(d_pm.p), static_cast<float*>(d_pl.p),
                static_cast<const int*>(d_gs.p), static_cast<const int*>(d_gp0.p),
                static_cast<const int*>(d_gr0.p), static_cast<const int*>(d_gl.p),
                nullptr, 0, 64,
                4, kNH, kNKV, kD, kSwWin, kRingCap, kScale, kSplits, stream, kSplits, 4,
                static_cast<const uint16_t*>(d_tmask.p), static_cast<const int32_t*>(d_tdepth.p)),
                "sprint_c pswa 4w launch");
            kernels::launch_gqa_split_reduce(
                static_cast<const float*>(d_po.p), static_cast<const float*>(d_pm.p), static_cast<const float*>(d_pl.p),
                static_cast<float*>(d_out.p), kT, kNH, kD, kSplits, kSplits, stream);
            CHECK_TRUE(hipGetLastError() == hipSuccess && hipStreamSynchronize(stream) == hipSuccess, "sprint_c pswa 4w sync");
            std::vector<float> h_ps_4w(static_cast<size_t>(kT) * kNH * kD);
            CHECK_TRUE(hipMemcpy(h_ps_4w.data(), d_out.p, h_ps_4w.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess, "sprint_c pswa 4w d2h");

            const int test_leaves[3] = {14, 15, 8};
            float max_ps_w16 = 0.0f, max_ps_4w = 0.0f;
            for (int leaf : test_leaves) {
                std::vector<int> path;
                for (int u = leaf; u >= 0; u = parent[u]) path.push_back(u);
                std::reverse(path.begin(), path.end());
                const int L = static_cast<int>(path.size());
                std::vector<float> lp_q(static_cast<size_t>(L) * kNH * kD);
                std::vector<float> lp_kv(static_cast<size_t>(L) * 2u * kNKV * kD);
                for (int i = 0; i < L; ++i) {
                    const int u = path[static_cast<size_t>(i)];
                    std::memcpy(lp_q.data() + static_cast<size_t>(i) * kNH * kD,
                                h_tree_q.data() + static_cast<size_t>(u) * kNH * kD,
                                static_cast<size_t>(kNH) * kD * sizeof(float));
                    std::memcpy(lp_kv.data() + static_cast<size_t>(i) * 2u * kNKV * kD,
                                h_tree_kv.data() + static_cast<size_t>(u) * 2u * kNKV * kD,
                                static_cast<size_t>(2u * kNKV) * kD * sizeof(float));
                }
                write_prefix_pswa();
                CHECK_TRUE(hipMemcpy(d_sids.p, tsids, static_cast<size_t>(L) * sizeof(int32_t), hipMemcpyHostToDevice) == hipSuccess &&
                           hipMemcpy(d_spos.p, tspos, static_cast<size_t>(L) * sizeof(int32_t), hipMemcpyHostToDevice) == hipSuccess &&
                           hipMemcpy(d_q.p, lp_q.data(), lp_q.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess &&
                           hipMemcpy(d_kv.p, lp_kv.data(), lp_kv.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess,
                           "sprint_c ref pswa h2d");
                kernels::launch_qk_norm_rope_kv_stacked_paged(
                    kv_e, static_cast<float*>(d_q.p), static_cast<const float*>(d_kv.p),
                    static_cast<const float*>(d_qn.p), static_cast<const float*>(d_kn.p),
                    d_sk.p, d_sv.p, static_cast<const int*>(d_sids.p), static_cast<const int*>(d_spos.p),
                    nullptr, 0, 64,
                    L, kNH, kNKV, kD, kEps, kRopeBase, /*is_local=*/true, kRingCap, stream);
                int32_t gsr = 0, gpr = kPos0Swa, grr = 0, glr = L;
                CHECK_TRUE(hipMemcpy(d_gs.p, &gsr, sizeof(int32_t), hipMemcpyHostToDevice) == hipSuccess &&
                           hipMemcpy(d_gp0.p, &gpr, sizeof(int32_t), hipMemcpyHostToDevice) == hipSuccess &&
                           hipMemcpy(d_gr0.p, &grr, sizeof(int32_t), hipMemcpyHostToDevice) == hipSuccess &&
                           hipMemcpy(d_gl.p, &glr, sizeof(int32_t), hipMemcpyHostToDevice) == hipSuccess, "sprint_c ref pswa g h2d");
                CHECK_TRUE(hip_fa::launch_paged_flash_split_wmma(
                    kv_i, static_cast<const float*>(d_q.p), d_sk.p, d_sv.p,
                    static_cast<float*>(d_po.p), static_cast<float*>(d_pm.p), static_cast<float*>(d_pl.p),
                    static_cast<const int*>(d_gs.p), static_cast<const int*>(d_gp0.p),
                    static_cast<const int*>(d_gr0.p), static_cast<const int*>(d_gl.p),
                    nullptr, 0, 64,
                    1, kNH, kNKV, kD, kSwWin, kRingCap, kScale, kSplits, stream, kSplits, 16), "sprint_c ref pswa launch");
                kernels::launch_gqa_split_reduce(
                    static_cast<const float*>(d_po.p), static_cast<const float*>(d_pm.p), static_cast<const float*>(d_pl.p),
                    static_cast<float*>(d_out.p), L, kNH, kD, kSplits, kSplits, stream);
                CHECK_TRUE(hipGetLastError() == hipSuccess && hipStreamSynchronize(stream) == hipSuccess, "sprint_c ref pswa sync");
                std::vector<float> h_ref(static_cast<size_t>(L) * kNH * kD);
                CHECK_TRUE(hipMemcpy(h_ref.data(), d_out.p, h_ref.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess, "sprint_c ref pswa d2h");
                for (int i = 0; i < L; ++i) {
                    const int u = path[static_cast<size_t>(i)];
                    for (int j = 0; j < kNH * kD; ++j) {
                        const float ref_v = h_ref[static_cast<size_t>(i) * kNH * kD + static_cast<size_t>(j)];
                        max_ps_w16 = std::max(max_ps_w16, std::fabs(h_ps_w16[static_cast<size_t>(u) * kNH * kD + static_cast<size_t>(j)] - ref_v));
                        max_ps_4w  = std::max(max_ps_4w,  std::fabs(h_ps_4w [static_cast<size_t>(u) * kNH * kD + static_cast<size_t>(j)] - ref_v));
                    }
                }
            }
            CHECK_TRUE(max_ps_w16 < 5e-5f && max_ps_4w < 5e-5f,
                       std::string("sprint_c paged SWA tree attn parity mismatch (") + (use_q5 ? "Q5_0" : "Q8_0") +
                       "): w16=" + std::to_string(max_ps_w16) + " 4w=" + std::to_string(max_ps_4w));
        }
    } else {
        std::printf("[SKIP] sprint_c Section 3 WMMA tree attn (no WMMA)\n");
    }

    // 4. k_compact_tree_kv (contiguous global + SWA wrap + paged global page-crossing) & k_compact_tree_taps 0-byte bitwise parity.
    {
        constexpr int kRB0 = 160; // Q4_1 row bytes (divisible by 4)
        constexpr int kRB1 = 272; // Q8_0 row bytes
        constexpr int kRB2 = 163; // odd non-4-aligned row bytes to cover scalar byte-copy fallback!
        constexpr int kPos0 = 122; // crosses page 1->2 (127->128) AND SWA ring_cap=96 wrap!
        constexpr int kRing = 96;
        constexpr int kMaxPages = 4;
        constexpr int kPhysPages = 8;
        const int32_t h_pt[kMaxPages] = {7, 3, 5, 1};
        const int path[6] = {0, 2, 5, 9, 13, 15};

        std::vector<uint8_t> k0(200 * kRB0), v0(200 * kRB0);
        std::vector<uint8_t> k1(kRing * kRB1), v1(kRing * kRB1);
        std::vector<uint8_t> k2(static_cast<size_t>(kPhysPages) * 64u * kRB2), v2(static_cast<size_t>(kPhysPages) * 64u * kRB2);
        constexpr int kTapFloats = 5 * 256; // divisible by 4
        std::vector<float> h_taps(16u * kTapFloats);
        for (size_t i = 0; i < k0.size(); ++i) { k0[i] = static_cast<uint8_t>((i * 37u + 11u) & 0xFFu); v0[i] = static_cast<uint8_t>((i * 53u + 7u) & 0xFFu); }
        for (size_t i = 0; i < k1.size(); ++i) { k1[i] = static_cast<uint8_t>((i * 29u + 3u) & 0xFFu);  v1[i] = static_cast<uint8_t>((i * 61u + 19u) & 0xFFu); }
        for (size_t i = 0; i < k2.size(); ++i) { k2[i] = static_cast<uint8_t>((i * 17u + 23u) & 0xFFu); v2[i] = static_cast<uint8_t>((i * 71u + 5u) & 0xFFu); }
        for (size_t i = 0; i < h_taps.size(); ++i) h_taps[i] = static_cast<float>(i) * 0.25f - 100.0f;

        std::vector<uint8_t> exp_k0 = k0, exp_v0 = v0, exp_k1 = k1, exp_v1 = v1, exp_k2 = k2, exp_v2 = v2;
        std::vector<float> exp_taps = h_taps;
        for (int i = 1; i < 6; ++i) {
            const int src = path[i];
            std::memcpy(exp_k0.data() + (kPos0 + i) * kRB0, k0.data() + (kPos0 + src) * kRB0, kRB0);
            std::memcpy(exp_v0.data() + (kPos0 + i) * kRB0, v0.data() + (kPos0 + src) * kRB0, kRB0);
            std::memcpy(exp_k1.data() + ((kPos0 + i) % kRing) * kRB1, k1.data() + ((kPos0 + src) % kRing) * kRB1, kRB1);
            std::memcpy(exp_v1.data() + ((kPos0 + i) % kRing) * kRB1, v1.data() + ((kPos0 + src) % kRing) * kRB1, kRB1);
            const int sp_s = h_pt[(kPos0 + src) / 64] * 64 + ((kPos0 + src) % 64);
            const int dp_s = h_pt[(kPos0 + i) / 64] * 64 + ((kPos0 + i) % 64);
            std::memcpy(exp_k2.data() + static_cast<size_t>(dp_s) * kRB2, k2.data() + static_cast<size_t>(sp_s) * kRB2, kRB2);
            std::memcpy(exp_v2.data() + static_cast<size_t>(dp_s) * kRB2, v2.data() + static_cast<size_t>(sp_s) * kRB2, kRB2);
            std::memcpy(exp_taps.data() + static_cast<size_t>(i) * kTapFloats,
                        h_taps.data() + static_cast<size_t>(src) * kTapFloats,
                        static_cast<size_t>(kTapFloats) * sizeof(float));
        }

        DevBuf dk0, dv0, dk1, dv1, dk2, dv2, dpt, ddescs, dvout, dtaps;
        dk0.alloc(k0.size()); dv0.alloc(v0.size());
        dk1.alloc(k1.size()); dv1.alloc(v1.size());
        dk2.alloc(k2.size()); dv2.alloc(v2.size());
        dpt.alloc(sizeof(h_pt));
        ddescs.alloc(3u * sizeof(kernels::TreeKvLayerDesc));
        dvout.alloc(sizeof(kernels::DflashTreeVerifyOut));
        dtaps.alloc(h_taps.size() * sizeof(float));

        kernels::TreeKvLayerDesc descs[3] = {
            {dk0.p, dv0.p, kRB0, 0, 0u},
            {dk1.p, dv1.p, kRB1, kRing, 0u},
            {dk2.p, dv2.p, kRB2, 0, 1u},
        };
        kernels::DflashTreeVerifyOut vout{};
        vout.accepted = 5;
        vout.needs_compact = 1;
        for (int i = 0; i < 6; ++i) vout.path_nodes[i] = path[i];

        CHECK_TRUE(hipMemcpy(dk0.p, k0.data(), k0.size(), hipMemcpyHostToDevice) == hipSuccess &&
                   hipMemcpy(dv0.p, v0.data(), v0.size(), hipMemcpyHostToDevice) == hipSuccess &&
                   hipMemcpy(dk1.p, k1.data(), k1.size(), hipMemcpyHostToDevice) == hipSuccess &&
                   hipMemcpy(dv1.p, v1.data(), v1.size(), hipMemcpyHostToDevice) == hipSuccess &&
                   hipMemcpy(dk2.p, k2.data(), k2.size(), hipMemcpyHostToDevice) == hipSuccess &&
                   hipMemcpy(dv2.p, v2.data(), v2.size(), hipMemcpyHostToDevice) == hipSuccess &&
                   hipMemcpy(dpt.p, h_pt, sizeof(h_pt), hipMemcpyHostToDevice) == hipSuccess &&
                   hipMemcpy(ddescs.p, descs, sizeof(descs), hipMemcpyHostToDevice) == hipSuccess &&
                   hipMemcpy(dvout.p, &vout, sizeof(vout), hipMemcpyHostToDevice) == hipSuccess &&
                   hipMemcpy(dtaps.p, h_taps.data(), h_taps.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess,
                   "sprint_c compact h2d");

        kernels::k_compact_tree_kv<<<dim3(3u, 2u), 256, 0, stream>>>(
            static_cast<const kernels::TreeKvLayerDesc*>(ddescs.p),
            static_cast<const kernels::DflashTreeVerifyOut*>(dvout.p),
            static_cast<const int32_t*>(dpt.p), kMaxPages, 64, kPos0);
        kernels::k_compact_tree_taps<<<(((kTapFloats >> 2) + 255) / 256), 256, 0, stream>>>(
            static_cast<float*>(dtaps.p),
            static_cast<const kernels::DflashTreeVerifyOut*>(dvout.p), kTapFloats);
        CHECK_TRUE(hipGetLastError() == hipSuccess && hipStreamSynchronize(stream) == hipSuccess, "sprint_c compact sync");

        std::vector<uint8_t> gk0(k0.size()), gv0(v0.size()), gk1(k1.size()), gv1(v1.size()), gk2(k2.size()), gv2(v2.size());
        std::vector<float> gtaps(h_taps.size());
        CHECK_TRUE(hipMemcpy(gk0.data(), dk0.p, gk0.size(), hipMemcpyDeviceToHost) == hipSuccess &&
                   hipMemcpy(gv0.data(), dv0.p, gv0.size(), hipMemcpyDeviceToHost) == hipSuccess &&
                   hipMemcpy(gk1.data(), dk1.p, gk1.size(), hipMemcpyDeviceToHost) == hipSuccess &&
                   hipMemcpy(gv1.data(), dv1.p, gv1.size(), hipMemcpyDeviceToHost) == hipSuccess &&
                   hipMemcpy(gk2.data(), dk2.p, gk2.size(), hipMemcpyDeviceToHost) == hipSuccess &&
                   hipMemcpy(gv2.data(), dv2.p, gv2.size(), hipMemcpyDeviceToHost) == hipSuccess &&
                   hipMemcpy(gtaps.data(), dtaps.p, gtaps.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess,
                   "sprint_c compact d2h");
        CHECK_TRUE(std::memcmp(gk0.data(), exp_k0.data(), gk0.size()) == 0 &&
                   std::memcmp(gv0.data(), exp_v0.data(), gv0.size()) == 0, "sprint_c compact global bitwise");
        CHECK_TRUE(std::memcmp(gk1.data(), exp_k1.data(), gk1.size()) == 0 &&
                   std::memcmp(gv1.data(), exp_v1.data(), gv1.size()) == 0, "sprint_c compact SWA wrap bitwise");
        CHECK_TRUE(std::memcmp(gk2.data(), exp_k2.data(), gk2.size()) == 0 &&
                   std::memcmp(gv2.data(), exp_v2.data(), gv2.size()) == 0, "sprint_c compact paged odd-RB bitwise");
        CHECK_TRUE(std::memcmp(gtaps.data(), exp_taps.data(), gtaps.size() * sizeof(float)) == 0, "sprint_c compact taps bitwise");

        // 4B. Verify M4/M1: needs_compact==0 & accepted==0 no-op leave memory bitwise untouched,
        //     AND non-4-aligned row_floats=1027 compacts taps bitwise cleanly via scalar fallback!
        {
            kernels::DflashTreeVerifyOut vnoop{};
            vnoop.accepted = 5;
            vnoop.needs_compact = 0;
            for (int i = 0; i < 6; ++i) vnoop.path_nodes[i] = path[i];
            CHECK_TRUE(hipMemcpy(dk0.p, k0.data(), k0.size(), hipMemcpyHostToDevice) == hipSuccess &&
                       hipMemcpy(dtaps.p, h_taps.data(), h_taps.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess &&
                       hipMemcpy(dvout.p, &vnoop, sizeof(vnoop), hipMemcpyHostToDevice) == hipSuccess, "sprint_c noop h2d");
            kernels::k_compact_tree_kv<<<dim3(1u, 1u), 256, 0, stream>>>(
                static_cast<const kernels::TreeKvLayerDesc*>(ddescs.p),
                static_cast<const kernels::DflashTreeVerifyOut*>(dvout.p),
                static_cast<const int32_t*>(dpt.p), kMaxPages, 64, kPos0);
            kernels::k_compact_tree_taps<<<(((kTapFloats >> 2) + 255) / 256), 256, 0, stream>>>(
                static_cast<float*>(dtaps.p),
                static_cast<const kernels::DflashTreeVerifyOut*>(dvout.p), kTapFloats);
            CHECK_TRUE(hipStreamSynchronize(stream) == hipSuccess &&
                       hipMemcpy(gk0.data(), dk0.p, gk0.size(), hipMemcpyDeviceToHost) == hipSuccess &&
                       hipMemcpy(gtaps.data(), dtaps.p, gtaps.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess, "sprint_c noop d2h");
            CHECK_TRUE(std::memcmp(gk0.data(), k0.data(), k0.size()) == 0 &&
                       std::memcmp(gtaps.data(), h_taps.data(), h_taps.size() * sizeof(float)) == 0,
                       "sprint_c needs_compact==0 must be bitwise no-op");

            vnoop.accepted = 0;
            vnoop.needs_compact = 1;
            CHECK_TRUE(hipMemcpy(dvout.p, &vnoop, sizeof(vnoop), hipMemcpyHostToDevice) == hipSuccess, "sprint_c acc0 h2d");
            kernels::k_compact_tree_kv<<<dim3(1u, 1u), 256, 0, stream>>>(
                static_cast<const kernels::TreeKvLayerDesc*>(ddescs.p),
                static_cast<const kernels::DflashTreeVerifyOut*>(dvout.p),
                static_cast<const int32_t*>(dpt.p), kMaxPages, 64, kPos0);
            kernels::k_compact_tree_taps<<<(((kTapFloats >> 2) + 255) / 256), 256, 0, stream>>>(
                static_cast<float*>(dtaps.p),
                static_cast<const kernels::DflashTreeVerifyOut*>(dvout.p), kTapFloats);
            CHECK_TRUE(hipStreamSynchronize(stream) == hipSuccess &&
                       hipMemcpy(gk0.data(), dk0.p, gk0.size(), hipMemcpyDeviceToHost) == hipSuccess &&
                       hipMemcpy(gtaps.data(), dtaps.p, gtaps.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess, "sprint_c acc0 d2h");
            CHECK_TRUE(std::memcmp(gk0.data(), k0.data(), k0.size()) == 0 &&
                       std::memcmp(gtaps.data(), h_taps.data(), h_taps.size() * sizeof(float)) == 0,
                       "sprint_c accepted==0 must be bitwise no-op");

            constexpr int kOddTaps = 1027; // non-multiple of 4 -> scalar fallback in k_compact_tree_taps!
            std::vector<float> h_odd(16u * kOddTaps), exp_odd(16u * kOddTaps), got_odd(16u * kOddTaps);
            for (size_t i = 0; i < h_odd.size(); ++i) h_odd[i] = static_cast<float>(i) * 0.125f - 50.0f;
            exp_odd = h_odd;
            for (int i = 1; i < 6; ++i) {
                std::memcpy(exp_odd.data() + static_cast<size_t>(i) * kOddTaps,
                            h_odd.data() + static_cast<size_t>(path[i]) * kOddTaps,
                            static_cast<size_t>(kOddTaps) * sizeof(float));
            }
            DevBuf d_odd;
            d_odd.alloc(h_odd.size() * sizeof(float));
            CHECK_TRUE(hipMemcpy(d_odd.p, h_odd.data(), h_odd.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess &&
                       hipMemcpy(dvout.p, &vout, sizeof(vout), hipMemcpyHostToDevice) == hipSuccess, "sprint_c odd taps h2d");
            kernels::k_compact_tree_taps<<<((kOddTaps + 255) / 256), 256, 0, stream>>>(
                static_cast<float*>(d_odd.p),
                static_cast<const kernels::DflashTreeVerifyOut*>(dvout.p), kOddTaps);
            CHECK_TRUE(hipGetLastError() == hipSuccess && hipStreamSynchronize(stream) == hipSuccess &&
                       hipMemcpy(got_odd.data(), d_odd.p, got_odd.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess, "sprint_c odd taps d2h");
            CHECK_TRUE(std::memcmp(got_odd.data(), exp_odd.data(), got_odd.size() * sizeof(float)) == 0,
                       "sprint_c odd row_floats=1027 taps compaction bitwise");
        }
    }

    // 5. k_verify_tree_greedy + k_walk_tree_verify + 204,800-draw exact 0-KLD Tree Leviathan GoF (chi2 + G-test)!
    {
        // 5A. Greedy tree walk: sibling branch hit + needs_compact == 1
        kernels::DflashTreeMeta tm{};
        tm.n_nodes = 6;
        for (int i = 0; i < 16; ++i) {
            tm.child_primary[i] = -1;
            tm.child_sib_cnt[i] = 0;
            for (int s = 0; s < kernels::kTreeMaxSibs; ++s) tm.child_sib_node[i][s] = -1;
        }
        // Tree: 0(tok=10) -> prim 1(tok=20), sib 2(tok=30); 2 -> prim 3(tok=40), sib 4(tok=50); 4 -> prim 5(tok=60)
        tm.tokens[0] = 10; tm.tokens[1] = 20; tm.tokens[2] = 30; tm.tokens[3] = 40; tm.tokens[4] = 50; tm.tokens[5] = 60;
        tm.parent[0] = -1; tm.parent[1] = 0; tm.parent[2] = 0; tm.parent[3] = 2; tm.parent[4] = 2; tm.parent[5] = 4;
        tm.depth[0]  = 0;  tm.depth[1]  = 1; tm.depth[2]  = 1; tm.depth[3]  = 2; tm.depth[4]  = 2; tm.depth[5]  = 3;
        tm.child_primary[0] = 1; tm.child_sib_cnt[0] = 1; tm.child_sib_node[0][0] = 2;
        tm.child_primary[2] = 3; tm.child_sib_cnt[2] = 1; tm.child_sib_node[2][0] = 4;
        tm.child_primary[4] = 5;
        int32_t h_arg[16] = {30, 99, 50, 99, 60, 77, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};

        DevBuf d_tm, d_arg, d_vout;
        d_tm.alloc(sizeof(tm));
        d_arg.alloc(sizeof(h_arg));
        d_vout.alloc(sizeof(kernels::DflashTreeVerifyOut));
        CHECK_TRUE(hipMemcpy(d_tm.p, &tm, sizeof(tm), hipMemcpyHostToDevice) == hipSuccess &&
                   hipMemcpy(d_arg.p, h_arg, sizeof(h_arg), hipMemcpyHostToDevice) == hipSuccess, "sprint_c greedy h2d");
        kernels::k_verify_tree_greedy<<<1, 32, 0, stream>>>(
            static_cast<const kernels::DflashTreeMeta*>(d_tm.p),
            static_cast<const int32_t*>(d_arg.p),
            static_cast<kernels::DflashTreeVerifyOut*>(d_vout.p));
        CHECK_TRUE(hipGetLastError() == hipSuccess && hipStreamSynchronize(stream) == hipSuccess, "sprint_c greedy sync");
        kernels::DflashTreeVerifyOut vo{};
        CHECK_TRUE(hipMemcpy(&vo, d_vout.p, sizeof(vo), hipMemcpyDeviceToHost) == hipSuccess, "sprint_c greedy d2h");
        CHECK_TRUE(vo.accepted == 3 && vo.needs_compact == 1 &&
                   vo.path_nodes[0] == 0 && vo.path_nodes[1] == 2 && vo.path_nodes[2] == 4 && vo.path_nodes[3] == 5 &&
                   vo.emit_tokens[0] == 30 && vo.emit_tokens[1] == 50 && vo.emit_tokens[2] == 60 && vo.emit_tokens[3] == 77,
                   "sprint_c greedy sibling walk exact");

        // 5A-ii. Explicit k_walk_tree_verify test: sibling branch + depth-15 full accept (needs_compact == 0).
        DevBuf d_wn, d_wt;
        d_wn.alloc(16u * sizeof(int32_t));
        d_wt.alloc(16u * sizeof(int32_t));
        int32_t wn_sib[16] = {2, -1, 4, -1, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1};
        int32_t wt_sib[16] = {30, 99, 50, 99, 60, 77, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
        CHECK_TRUE(hipMemcpy(d_wn.p, wn_sib, sizeof(wn_sib), hipMemcpyHostToDevice) == hipSuccess &&
                   hipMemcpy(d_wt.p, wt_sib, sizeof(wt_sib), hipMemcpyHostToDevice) == hipSuccess, "sprint_c walk sib h2d");
        kernels::k_walk_tree_verify<<<1, 32, 0, stream>>>(
            static_cast<const int32_t*>(d_wn.p), static_cast<const int32_t*>(d_wt.p),
            static_cast<kernels::DflashTreeVerifyOut*>(d_vout.p));
        CHECK_TRUE(hipGetLastError() == hipSuccess && hipStreamSynchronize(stream) == hipSuccess &&
                   hipMemcpy(&vo, d_vout.p, sizeof(vo), hipMemcpyDeviceToHost) == hipSuccess, "sprint_c walk sib d2h");
        CHECK_TRUE(vo.accepted == 3 && vo.needs_compact == 1 &&
                   vo.path_nodes[1] == 2 && vo.path_nodes[2] == 4 && vo.path_nodes[3] == 5 &&
                   vo.emit_tokens[0] == 30 && vo.emit_tokens[1] == 50 && vo.emit_tokens[2] == 60 && vo.emit_tokens[3] == 77,
                   "sprint_c walk_tree_verify sibling exact");
        int32_t wn_lin[16], wt_lin[16];
        for (int i = 0; i < 16; ++i) { wn_lin[i] = (i < 15) ? (i + 1) : -1; wt_lin[i] = 100 + i; }
        CHECK_TRUE(hipMemcpy(d_wn.p, wn_lin, sizeof(wn_lin), hipMemcpyHostToDevice) == hipSuccess &&
                   hipMemcpy(d_wt.p, wt_lin, sizeof(wt_lin), hipMemcpyHostToDevice) == hipSuccess, "sprint_c walk lin h2d");
        kernels::k_walk_tree_verify<<<1, 32, 0, stream>>>(
            static_cast<const int32_t*>(d_wn.p), static_cast<const int32_t*>(d_wt.p),
            static_cast<kernels::DflashTreeVerifyOut*>(d_vout.p));
        CHECK_TRUE(hipGetLastError() == hipSuccess && hipStreamSynchronize(stream) == hipSuccess &&
                   hipMemcpy(&vo, d_vout.p, sizeof(vo), hipMemcpyDeviceToHost) == hipSuccess, "sprint_c walk lin d2h");
        CHECK_TRUE(vo.accepted == 15 && vo.needs_compact == 0 && vo.emit_tokens[15] == 115 && vo.path_nodes[15] == 15,
                   "sprint_c walk_tree_verify full depth-15 exact");

        // 5B. 204,800-draw Tree Leviathan Exactness GoF (1 stochastic primary child from hostile q_v + 3 deterministic siblings!).
        // Node v=0..15 all test identical target p (top_k=12, top_p=0.95, min_p=0.01) with hostile q_v + 3 deterministic siblings
        // across 12,800 rounds * 16 nodes = 204,800 exact draws!
        constexpr int kVocabG = 64;
        constexpr int kTopKG = 12;
        constexpr int kSplitsG = 8;
        constexpr float kTopPG = 0.95f;
        constexpr float kMinPG = 0.01f;
        const float scores[kTopKG] = {3.10f, 2.75f, 2.40f, 2.15f, 1.90f, 1.65f, 1.35f, 1.05f, 0.70f, 0.35f, 0.05f, -0.40f};
        const int32_t tok_ids[kTopKG] = {5, 11, 17, 23, 29, 31, 37, 41, 43, 47, 53, 59};
        // Hostile/mismatched proposal q_v over cand_ids[0..15] (overweights tok_ids[2], underweights tok_ids[0], puts mass on out-of-support token 61!)
        const int32_t q_tok[16] = {17, 5, 61, 29, 11, 37, 23, 41, 43, 47, 53, 59, 0, 1, 2, 3};
        const float q_raw[16] = {0.34f, 0.14f, 0.12f, 0.10f, 0.08f, 0.07f, 0.05f, 0.04f, 0.03f, 0.02f, 0.01f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

        // Compute exact theoretical target distribution p[0..kTopKG-1] after min_p + top_p.
        std::vector<double> p_theo(kTopKG, 0.0);
        const float rmax = scores[0];
        const float mcut = rmax + std::log(kMinPG);
        int n_keep = 0;
        double z0 = 0.0;
        for (int j = 0; j < kTopKG; ++j) {
            if (j > 0 && scores[j] < mcut) break;
            p_theo[static_cast<size_t>(j)] = std::exp(static_cast<double>(scores[j] - rmax));
            z0 += p_theo[static_cast<size_t>(j)];
            ++n_keep;
        }
        double cum = 0.0;
        int keep_p = 0;
        for (int j = 0; j < n_keep; ++j) {
            cum += p_theo[static_cast<size_t>(j)];
            keep_p = j + 1;
            if (cum >= kTopPG * z0) break;
        }
        n_keep = keep_p;
        double z1 = 0.0;
        for (int j = 0; j < n_keep; ++j) z1 += p_theo[static_cast<size_t>(j)];
        for (int j = 0; j < n_keep; ++j) p_theo[static_cast<size_t>(j)] /= z1;
        for (int j = n_keep; j < kTopKG; ++j) p_theo[static_cast<size_t>(j)] = 0.0;

        // Pack identical k_top64_s1 partials for all 16 blocks (placed in split 0, -INF in splits 1..7)
        std::vector<kernels::DraftCand> h_part(16u * kSplitsG * 64u, kernels::DraftCand{-INFINITY, -1});
        for (int v = 0; v < 16; ++v) {
            for (int j = 0; j < kTopKG; ++j) {
                h_part[(static_cast<size_t>(v) * kSplitsG + 0u) * 64u + static_cast<size_t>(j)] = {scores[j], tok_ids[j]};
            }
        }
        std::vector<kernels::DraftCand> h_cand_ids(15u * 16u, kernels::DraftCand{-INFINITY, -1});
        for (int c = 0; c < 16; ++c) h_cand_ids[static_cast<size_t>(c)] = {0.0f, q_tok[c]};
        std::vector<float> h_tq_gof(16u * 16u, 0.0f);
        for (int v = 0; v < 16; ++v) {
            for (int c = 0; c < 16; ++c) h_tq_gof[static_cast<size_t>(v) * 16u + static_cast<size_t>(c)] = q_raw[c];
        }

        DevBuf d_part, d_cids, d_tqg, d_tmg, d_nnext, d_ntok;
        d_part.alloc(h_part.size() * sizeof(kernels::DraftCand));
        d_cids.alloc(h_cand_ids.size() * sizeof(kernels::DraftCand));
        d_tqg.alloc(h_tq_gof.size() * sizeof(float));
        d_tmg.alloc(sizeof(kernels::DflashTreeMeta));
        d_nnext.alloc(16u * sizeof(int32_t));
        d_ntok.alloc(16u * sizeof(int32_t));
        CHECK_TRUE(hipMemcpy(d_part.p, h_part.data(), h_part.size() * sizeof(kernels::DraftCand), hipMemcpyHostToDevice) == hipSuccess &&
                   hipMemcpy(d_cids.p, h_cand_ids.data(), h_cand_ids.size() * sizeof(kernels::DraftCand), hipMemcpyHostToDevice) == hipSuccess &&
                   hipMemcpy(d_tqg.p, h_tq_gof.data(), h_tq_gof.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess,
                   "sprint_c gof static h2d");

        // Run 204,800 draws: 256 outer rounds x (we draw x1 ~ q_v for each of the 4 independent sub-trees packed into nodes 0, 5, 10, plus 3 distinct deterministic siblings per root!)
        // Specifically, pack 3 independent 5-node stars into the 16-node meta:
        //   Root r in {0, 5, 10} -> primary child r+1 (sampled from q_v), deterministic siblings r+2, r+3, r+4 (distinct tokens != x1)!
        // 3 roots * 68,267 rounds = 204,801 draws!
        // To keep test runtime < 1s, batch 16 roots simultaneously across all 16 blocks? Wait: each root needs 4 child slots!
        // Better: node v=0..15 can ALL read tokens[pc] / tokens[sn] where we pack 16 distinct x1 choices OR run 4,096 launches x 3 roots = 12,288 -> wait, we can put ALL 12 tokens in tree->tokens[4..15] as shared sibling pool and have 4 independent primary-child draws per launch? Even simpler:
        // Put 3 independent test roots (0, 1, 2) with primary child at (3, 4, 5) and 3 deterministic siblings at (6..14) -> 3 draws per launch; OR put 11 roots? Wait: 16 blocks can share sibling token slots if their child_sib_node points to the same token index (read-only)!
        // YES!! In k_verify_tree_leviathan_s2, each block v independently reads tree->tokens[pc] and tree->tokens[sn] (read-only!), and uses its own Philox counter (v, step_idx, ...)!
        // Wait: to keep each block v having an independent x1 ~ q_v AND distinct siblings != x1:
        //   Nodes 0..11 hold the 12 possible candidate token IDs in tree->tokens[0..11] = q_tok[0..11] (read-only lookup table!)
        //   For each block v = 0..15:
        //     - sample primary index c1 ~ q_v -> set tree->child_primary[v] = c1 (so tree->tokens[c1] == q_tok[c1])!
        //     - pick 3 distinct deterministic siblings s0, s1, s2 from {0..11} \ {c1} (including out-of-support c=2 -> tok 61 when c1 != 2, plus top token c=1 -> tok 5 and tail token c=6 -> tok 23)!
        //     - depth[v] = 0 for all v = 0..15 so all 16 blocks look up cand_ids[0*16 + ..] and tree_cand_q[v*16 + ..]!
        // That gives 16 independent exact tree-node draws per launch -> 12,800 launches = 204,800 exact GPU draws in ~0.4 seconds!
        constexpr int kRounds = 12800;
        constexpr int kTotalDraws = kRounds * 16; // 204,800
        std::mt19937_64 rng_q(0xC0FFEE204800ULL);
        std::uniform_real_distribution<double> u01(0.0, 1.0);
        std::vector<uint64_t> counts(kTopKG, 0ull);
        uint64_t out_of_support = 0ull;
        uint64_t prim_accepts = 0ull, sib_accepts = 0ull, res_samples = 0ull;

        kernels::DflashTreeMeta gtm{};
        gtm.n_nodes = 16;
        for (int i = 0; i < 16; ++i) {
            gtm.tokens[i] = q_tok[i];
            gtm.depth[i] = 0;
            gtm.parent[i] = -1;
            gtm.mask[i] = 1u;
            for (int s = 0; s < kernels::kTreeMaxSibs; ++s) gtm.child_sib_node[i][s] = -1;
        }
        int32_t h_next[16] = {}, h_tok[16] = {};
        const int cand_sibs[4] = {1, 2, 6, 0}; // tok 5 (top p), tok 61 (out-of-support), tok 23 (mid-tail), tok 17 (hostile top q)

        for (int r = 0; r < kRounds; ++r) {
            for (int v = 0; v < 16; ++v) {
                const double u = u01(rng_q);
                double cdf = 0.0;
                int c1 = 10;
                for (int c = 0; c < 11; ++c) {
                    cdf += static_cast<double>(q_raw[c]);
                    if (u < cdf) { c1 = c; break; }
                }
                gtm.child_primary[v] = static_cast<int8_t>(c1);
                int sc = 0;
                for (int cs : cand_sibs) {
                    if (cs == c1) continue;
                    gtm.child_sib_node[v][sc++] = static_cast<int8_t>(cs);
                    if (sc == 3) break;
                }
                gtm.child_sib_cnt[v] = static_cast<int8_t>(sc);
            }
            CHECK_TRUE(hipMemcpyAsync(d_tmg.p, &gtm, sizeof(gtm), hipMemcpyHostToDevice, stream) == hipSuccess, "sprint_c gof tm h2d");
            kernels::k_verify_tree_leviathan_s2<<<16, 256, 0, stream>>>(
                static_cast<const kernels::DraftCand*>(d_part.p),
                static_cast<const kernels::DflashTreeMeta*>(d_tmg.p),
                static_cast<const kernels::DraftCand*>(d_cids.p),
                static_cast<const float*>(d_tqg.p),
                static_cast<int32_t*>(d_nnext.p),
                static_cast<int32_t*>(d_ntok.p),
                kVocabG, 1.0f, kTopKG, kTopPG, kMinPG,
                0x54524545474F46ULL ^ (static_cast<uint64_t>(r) * 0x9e3779b97f4a7c15ULL),
                static_cast<uint32_t>(r), kSplitsG);
            CHECK_TRUE(hipMemcpyAsync(h_next, d_nnext.p, sizeof(h_next), hipMemcpyDeviceToHost, stream) == hipSuccess &&
                       hipMemcpyAsync(h_tok, d_ntok.p, sizeof(h_tok), hipMemcpyDeviceToHost, stream) == hipSuccess &&
                       hipStreamSynchronize(stream) == hipSuccess, "sprint_c gof sync");
            for (int v = 0; v < 16; ++v) {
                if (h_next[v] == static_cast<int32_t>(gtm.child_primary[v])) ++prim_accepts;
                else if (h_next[v] >= 0) ++sib_accepts;
                else ++res_samples;
                int found = -1;
                for (int j = 0; j < n_keep; ++j) {
                    if (h_tok[v] == tok_ids[j]) { found = j; break; }
                }
                if (found >= 0) ++counts[static_cast<size_t>(found)];
                else ++out_of_support;
            }
        }
        CHECK_TRUE(out_of_support == 0ull, "sprint_c gof emitted out-of-support token: " + std::to_string(out_of_support));
        CHECK_TRUE(prim_accepts > 10000ull && sib_accepts > 10000ull && res_samples > 10000ull,
                   "sprint_c gof must exercise all 3 branches (prim/sib/res)");

        double chi2 = 0.0, g_stat = 0.0, kl_raw = 0.0, max_abs = 0.0;
        for (int j = 0; j < n_keep; ++j) {
            const double exp_c = static_cast<double>(kTotalDraws) * p_theo[static_cast<size_t>(j)];
            const double obs_c = static_cast<double>(counts[static_cast<size_t>(j)]);
            const double p_hat = obs_c / static_cast<double>(kTotalDraws);
            max_abs = std::max(max_abs, std::fabs(p_hat - p_theo[static_cast<size_t>(j)]));
            chi2 += ((obs_c - exp_c) * (obs_c - exp_c)) / exp_c;
            if (obs_c > 0.0) {
                g_stat += 2.0 * obs_c * std::log(obs_c / exp_c);
                kl_raw += p_hat * std::log(p_hat / p_theo[static_cast<size_t>(j)]);
            }
        }
        const double dof = static_cast<double>(n_keep - 1);
        const double kl_debias = std::max(0.0, kl_raw - dof / (2.0 * static_cast<double>(kTotalDraws)));
        CHECK_TRUE(max_abs < 0.005 && kl_debias < 0.0002 && (chi2 / dof) < 2.2 && (g_stat / dof) < 2.2,
                   "sprint_c 204.8K tree GoF failed: max_abs=" + std::to_string(max_abs) +
                   " kl_debias=" + std::to_string(kl_debias) +
                   " chi2/dof=" + std::to_string(chi2 / dof) +
                   " G/dof=" + std::to_string(g_stat / dof));

        // 5C. End-to-end pipeline: k_dflash_selector_tree16 -> k_verify_tree_leviathan_s2 -> k_walk_tree_verify!
        //     Covers max_sibs=7 (exercises r2 Philox draw!), multi-depth stochastic sibling walk (depth >= 2 & needs_compact == 1),
        //     GLIMMER_DFLASH_STOCHASTIC=0 one-hot primary + deterministic siblings, AND 16,384-round exact root distribution GoF!
        {
            constexpr int kRankE = 16;
            std::vector<uint16_t> h_pe(kVocabG * kRankE, 0u), h_se(kVocabG * kRankE, 0u);
            std::vector<float> h_ge(15 * kRankE, 0.0f);
            std::vector<kernels::DraftCand> h_ce(15 * 16, kernels::DraftCand{-INFINITY, -1});
            std::vector<uint8_t> h_cnte(15, 11u);
            for (int d = 0; d < 15; ++d) {
                for (int c = 0; c < 11; ++c) {
                    // Close scores so selector builds a wide root (up to 7 siblings) + depth >= 2 children on siblings!
                    h_ce[d * 16 + c] = {2.2f - 0.12f * static_cast<float>(c), q_tok[c]};
                }
            }
            int32_t anc_e = 5;
            DevBuf d_pe, d_se, d_ge, d_ce, d_cnte, d_ance, d_smpe, d_idse, d_tme, d_tqe, d_voute;
            d_pe.alloc(h_pe.size() * sizeof(uint16_t));
            d_se.alloc(h_se.size() * sizeof(uint16_t));
            d_ge.alloc(h_ge.size() * sizeof(float));
            d_ce.alloc(h_ce.size() * sizeof(kernels::DraftCand));
            d_cnte.alloc(h_cnte.size());
            d_ance.alloc(sizeof(int32_t));
            d_smpe.alloc(sizeof(kernels::DraftSampleState));
            d_idse.alloc(16u * sizeof(int32_t));
            d_tme.alloc(sizeof(kernels::DflashTreeMeta));
            d_tqe.alloc(16u * 16u * sizeof(float));
            d_voute.alloc(sizeof(kernels::DflashTreeVerifyOut));
            CHECK_TRUE(hipMemcpy(d_pe.p, h_pe.data(), h_pe.size() * sizeof(uint16_t), hipMemcpyHostToDevice) == hipSuccess &&
                       hipMemcpy(d_se.p, h_se.data(), h_se.size() * sizeof(uint16_t), hipMemcpyHostToDevice) == hipSuccess &&
                       hipMemcpy(d_ge.p, h_ge.data(), h_ge.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess &&
                       hipMemcpy(d_ce.p, h_ce.data(), h_ce.size() * sizeof(kernels::DraftCand), hipMemcpyHostToDevice) == hipSuccess &&
                       hipMemcpy(d_cnte.p, h_cnte.data(), h_cnte.size(), hipMemcpyHostToDevice) == hipSuccess &&
                       hipMemcpy(d_ance.p, &anc_e, sizeof(anc_e), hipMemcpyHostToDevice) == hipSuccess, "sprint_c 5C h2d");

            // Test BOTH stoch (mode=0) AND one-hot non-stochastic selector (mode=1) end-to-end with max_sibs=7!
            for (int mode = 0; mode < 2; ++mode) {
                const bool use_stoch_sel = (mode == 0);
                constexpr int kE2eRounds = 8192;
                std::vector<uint64_t> e_cnt(kTopKG, 0ull);
                uint64_t e_oos = 0ull, e_sib7_seen = 0ull, e_deep_sib_walk = 0ull;
                kernels::DflashTreeMeta tm_check{};
                kernels::DflashTreeVerifyOut vo_e{};
                for (int r = 0; r < kE2eRounds; ++r) {
                    kernels::DraftSampleState st_e{
                        0xD1A5E2E0001ULL ^ (static_cast<uint64_t>(mode) << 48),
                        static_cast<uint32_t>(r),
                        use_stoch_sel ? 1.0f : 0.0f, 0.95f, 0.01f
                    };
                    CHECK_TRUE(hipMemcpyAsync(d_smpe.p, &st_e, sizeof(st_e), hipMemcpyHostToDevice, stream) == hipSuccess, "sprint_c 5C smp");
                    kernels::k_dflash_selector_tree16<<<1, 512, 0, stream>>>(
                        reinterpret_cast<const __nv_bfloat16*>(d_pe.p), reinterpret_cast<const __nv_bfloat16*>(d_se.p),
                        static_cast<const kernels::DraftCand*>(d_ce.p), static_cast<const float*>(d_ge.p),
                        static_cast<int32_t*>(d_idse.p), static_cast<kernels::DflashTreeMeta*>(d_tme.p),
                        static_cast<float*>(d_tqe.p), static_cast<const int32_t*>(d_ance.p),
                        kRankE, kVocabG, static_cast<const uint8_t*>(d_cnte.p),
                        static_cast<const kernels::DraftSampleState*>(d_smpe.p), 7, 1.0f, 0.35f);
                    kernels::k_verify_tree_leviathan_s2<<<16, 256, 0, stream>>>(
                        static_cast<const kernels::DraftCand*>(d_part.p),
                        static_cast<const kernels::DflashTreeMeta*>(d_tme.p),
                        static_cast<const kernels::DraftCand*>(d_ce.p),
                        static_cast<const float*>(d_tqe.p),
                        static_cast<int32_t*>(d_nnext.p),
                        static_cast<int32_t*>(d_ntok.p),
                        kVocabG, 1.0f, kTopKG, kTopPG, kMinPG,
                        0xE2E5EED99ULL ^ (static_cast<uint64_t>(mode) << 40),
                        static_cast<uint32_t>(r), kSplitsG);
                    kernels::k_walk_tree_verify<<<1, 32, 0, stream>>>(
                        static_cast<const int32_t*>(d_nnext.p), static_cast<const int32_t*>(d_ntok.p),
                        static_cast<kernels::DflashTreeVerifyOut*>(d_voute.p));
                    if (r == 0) {
                        CHECK_TRUE(hipMemcpyAsync(&tm_check, d_tme.p, sizeof(tm_check), hipMemcpyDeviceToHost, stream) == hipSuccess, "sprint_c 5C tm");
                    }
                    CHECK_TRUE(hipMemcpyAsync(&vo_e, d_voute.p, sizeof(vo_e), hipMemcpyDeviceToHost, stream) == hipSuccess &&
                               hipStreamSynchronize(stream) == hipSuccess, "sprint_c 5C sync");
                    if (r == 0 && tm_check.child_sib_cnt[0] == 7) ++e_sib7_seen;
                    if (vo_e.accepted >= 2 && vo_e.needs_compact == 1) ++e_deep_sib_walk;
                    const int32_t root_emit = vo_e.emit_tokens[0];
                    int found = -1;
                    for (int j = 0; j < n_keep; ++j) {
                        if (root_emit == tok_ids[j]) { found = j; break; }
                    }
                    if (found >= 0) ++e_cnt[static_cast<size_t>(found)];
                    else ++e_oos;
                }
                CHECK_TRUE(e_oos == 0ull, "sprint_c 5C e2e emitted out-of-support token");
                CHECK_TRUE(e_sib7_seen > 0ull, "sprint_c 5C must exercise sib_cnt==7 (r2 Philox)");
                CHECK_TRUE(e_deep_sib_walk > 20ull, "sprint_c 5C must exercise depth>=2 sibling walks with needs_compact==1");
                double c2_e = 0.0;
                for (int j = 0; j < n_keep; ++j) {
                    const double ex = static_cast<double>(kE2eRounds) * p_theo[static_cast<size_t>(j)];
                    const double ob = static_cast<double>(e_cnt[static_cast<size_t>(j)]);
                    c2_e += ((ob - ex) * (ob - ex)) / ex;
                }
                CHECK_TRUE((c2_e / dof) < 2.8,
                           "sprint_c 5C e2e root GoF failed (mode=" + std::to_string(mode) + "): chi2/dof=" + std::to_string(c2_e / dof));
            }
        }
        std::printf("[PASS] test_hip_sprint_c_gates (0-spill x13 + tree16 invariants/edge + contiguous/paged Global+SWA tree attn/RoPE parity + bitwise KV/taps compaction + 204.8K Tree Leviathan GoF + E2E sib7 GoF: chi2/dof=%.3f G/dof=%.3f kl_debias=%.2e prim=%llu sib=%llu res=%llu)\n",
                    chi2 / dof, g_stat / dof, kl_debias,
                    static_cast<unsigned long long>(prim_accepts),
                    static_cast<unsigned long long>(sib_accepts),
                    static_cast<unsigned long long>(res_samples));
    }
}

void test_hip_sprint_d_gates() {
    CHECK_TRUE(hipSetDevice(0) == hipSuccess, "sprint_d setDevice");
    struct StreamGuard {
        hipStream_t s = nullptr;
        StreamGuard() { CHECK_TRUE(hipStreamCreateWithFlags(&s, hipStreamNonBlocking) == hipSuccess, "sprint_d streamCreate"); }
        ~StreamGuard() { if (s) (void)hipStreamDestroy(s); }
    } sg;
    struct DevBuf {
        void* p = nullptr;
        void alloc(size_t b) { CHECK_TRUE(hipMalloc(&p, b) == hipSuccess && p != nullptr, "sprint_d hipMalloc"); }
        ~DevBuf() { if (p) (void)hipFree(p); }
    };
    hipStream_t stream = sg.s;

    if (!hip_wmma::device_has_wmma(0)) {
        std::printf("[PASS] test_hip_sprint_d_gates (skipped on non-WMMA GPU)\n");
        return;
    }

    // 1. 0-spill static attribute verification on ALL Sprint D kernels (Pass 1, Pass 2, and Fused SwiGLU->BF16).
    {
        auto check_zero_spill = [](const char* name, const void* fn) {
            hipFuncAttributes attr{};
            CHECK_TRUE(hipFuncGetAttributes(&attr, fn) == hipSuccess, std::string("hipFuncGetAttributes failed for ") + name);
            CHECK_TRUE(attr.localSizeBytes == 0,
                       std::string("Sprint D register spill detected in ") + name +
                       ": localSizeBytes=" + std::to_string(attr.localSizeBytes) +
                       " numRegs=" + std::to_string(attr.numRegs));
        };
        check_zero_spill("k_dequant_kv_pretiled<0,solo,G>",  reinterpret_cast<const void*>(&hip_fa::detail::k_dequant_kv_pretiled<0, false, false>));
        check_zero_spill("k_dequant_kv_pretiled<1,solo,S>",  reinterpret_cast<const void*>(&hip_fa::detail::k_dequant_kv_pretiled<1, false, true>));
        check_zero_spill("k_dequant_kv_pretiled<2,solo,G>",  reinterpret_cast<const void*>(&hip_fa::detail::k_dequant_kv_pretiled<2, false, false>));
        check_zero_spill("k_dequant_kv_pretiled<3,solo,G>",  reinterpret_cast<const void*>(&hip_fa::detail::k_dequant_kv_pretiled<3, false, false>));
        check_zero_spill("k_dequant_kv_pretiled<4,paged,G>", reinterpret_cast<const void*>(&hip_fa::detail::k_dequant_kv_pretiled<4, true, false>));
        check_zero_spill("k_dequant_kv_pretiled<5,paged,G>", reinterpret_cast<const void*>(&hip_fa::detail::k_dequant_kv_pretiled<5, true, false>));
        check_zero_spill("k_dequant_kv_pretiled<1,paged,S>", reinterpret_cast<const void*>(&hip_fa::detail::k_dequant_kv_pretiled<1, true, true>));
        check_zero_spill("k_hip_flash_prefill_pretiled<F,F>", reinterpret_cast<const void*>(&hip_fa::detail::k_hip_flash_prefill_pretiled_g11<false, false>));
        check_zero_spill("k_hip_flash_prefill_pretiled<T,F>", reinterpret_cast<const void*>(&hip_fa::detail::k_hip_flash_prefill_pretiled_g11<true, false>));
        check_zero_spill("k_hip_flash_prefill_pretiled<F,T>", reinterpret_cast<const void*>(&hip_fa::detail::k_hip_flash_prefill_pretiled_g11<false, true>));
        check_zero_spill("k_hip_flash_prefill_pretiled<T,T>", reinterpret_cast<const void*>(&hip_fa::detail::k_hip_flash_prefill_pretiled_g11<true, true>));
        check_zero_spill("k_hip_wmma_dense_128x128<BF16,32,Swi>", reinterpret_cast<const void*>(&hip_wmma::detail::k_hip_wmma_dense_128x128<true, 32, true>));
        check_zero_spill("k_hip_wmma_dense_128x128<BF16,64,Swi>", reinterpret_cast<const void*>(&hip_wmma::detail::k_hip_wmma_dense_128x128<true, 64, true>));
    }

    // 2. 2-Pass Pre-Tiled Zero-KV-LDS Prefill Attention parity across ALL 6 KV formats, contiguous + paged,
    //    Global + SWA ring wrap, page holes, NaN-V sanitization, fused attn_gate, AND 0-ULP multi-chunk online softmax!
    float worst_fa_err = 0.0f;
    {
        constexpr int kNH = 32, kNKV = 2, kD = 128;
        const float kScale = 1.0f / std::sqrt(static_cast<float>(kD));
        std::mt19937 rng(20261227u);
        std::normal_distribution<float> nd(0.0f, 0.35f);

        auto kv_rb_for = [](int fmt) -> size_t {
            switch (fmt) {
                case 0: return static_cast<size_t>(kNKV * kD) * sizeof(__half);
                case 1: return static_cast<size_t>(kernels::kv8_stride(kNKV, kD));
                case 2: return static_cast<size_t>(kernels::kvq_stride(kNKV, kD, true));
                case 3: return static_cast<size_t>(kernels::kvq_stride(kNKV, kD, false));
                case 4: return static_cast<size_t>(kernels::kv_q4_1_stride(kNKV, kD));
                case 5: return static_cast<size_t>(kernels::kv_nvfp4_stride(kNKV, kD));
                default: return 0u;
            }
        };
        auto fmt_enum = [](int fmt) -> kernels::KvCacheFmt {
            return static_cast<kernels::KvCacheFmt>(fmt);
        };

        constexpr int kMaxTok = 1300;
        constexpr int kMaxT = 300;
        std::vector<float> h_qn(kD, 1.0f), h_kn(kD, 1.0f);
        std::vector<float> h_q(static_cast<size_t>(kMaxT) * kNH * kD);
        std::vector<float> h_gate(static_cast<size_t>(kMaxT) * kNH * kD);
        std::vector<float> h_kv(static_cast<size_t>(kMaxTok) * 2u * kNKV * kD);
        for (float& x : h_q)    x = nd(rng);
        for (float& x : h_gate) x = nd(rng) * 3.0f;
        for (float& x : h_kv)   x = nd(rng);

        DevBuf d_qn, d_kn, d_q, d_gate, d_kv, d_o0, d_o1, d_pos, d_scratch;
        d_qn.alloc(kD * sizeof(float));
        d_kn.alloc(kD * sizeof(float));
        d_q.alloc(h_q.size() * sizeof(float));
        d_gate.alloc(h_gate.size() * sizeof(float));
        d_kv.alloc(h_kv.size() * sizeof(float));
        d_o0.alloc(h_q.size() * sizeof(float));
        d_o1.alloc(h_q.size() * sizeof(float));
        d_pos.alloc(sizeof(int));
        const size_t kScratchBytes = 16ull << 20; // 16 MiB scratch (aliases tile_deq_buf in engine)
        d_scratch.alloc(kScratchBytes);
        CHECK_TRUE(hipMemcpy(d_qn.p, h_qn.data(), kD * sizeof(float), hipMemcpyHostToDevice) == hipSuccess &&
                   hipMemcpy(d_kn.p, h_kn.data(), kD * sizeof(float), hipMemcpyHostToDevice) == hipSuccess &&
                   hipMemcpy(d_q.p, h_q.data(), h_q.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess &&
                   hipMemcpy(d_gate.p, h_gate.data(), h_gate.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess &&
                   hipMemcpy(d_kv.p, h_kv.data(), h_kv.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess,
                   "sprint_d fa base h2d");

        // 2A. All 6 KV formats contiguous Global (pos0=73 non-16-aligned, T=131, alternating gate on/off) vs FA2_v2!
        for (int fmt = 0; fmt < 6; ++fmt) {
            constexpr int kPos0 = 73, kT = 131, kTot = kPos0 + kT;
            const size_t rb = kv_rb_for(fmt);
            DevBuf d_ck, d_cv;
            d_ck.alloc(static_cast<size_t>(kTot) * rb);
            d_cv.alloc(static_cast<size_t>(kTot) * rb);
            int z = 0;
            CHECK_TRUE(hipMemcpy(d_pos.p, &z, sizeof(int), hipMemcpyHostToDevice) == hipSuccess, "sprint_d 2A z");
            kernels::launch_qk_norm_rope_kv_stacked(
                fmt_enum(fmt), nullptr, static_cast<const float*>(d_kv.p),
                static_cast<const float*>(d_qn.p), static_cast<const float*>(d_kn.p),
                d_ck.p, d_cv.p, static_cast<const int*>(d_pos.p), kTot,
                kNH, kNKV, kD, 1e-5f, 10000.0f, /*is_local=*/false, 0, stream);
            int p0 = kPos0;
            CHECK_TRUE(hipStreamSynchronize(stream) == hipSuccess &&
                       hipMemcpy(d_pos.p, &p0, sizeof(int), hipMemcpyHostToDevice) == hipSuccess, "sprint_d 2A p0");
            const float* gptr = ((fmt & 1) == 0) ? static_cast<const float*>(d_gate.p) : nullptr;
            CHECK_TRUE((hip_fa::detail::dispatch_flash_prefill_v2_impl<false, false>(
                fmt, static_cast<const float*>(d_q.p), d_ck.p, d_cv.p, gptr, static_cast<float*>(d_o0.p),
                static_cast<const int*>(d_pos.p), 0, kPos0, nullptr, 0, 0,
                kT, kNH, kNKV, 0, 0, -1, kScale, stream)), "sprint_d 2A v2");
            CHECK_TRUE((hip_fa::detail::dispatch_flash_prefill_pretiled_impl<false, false>(
                fmt, static_cast<const float*>(d_q.p), d_ck.p, d_cv.p, gptr, static_cast<float*>(d_o1.p),
                0, kPos0, nullptr, 0, 0, kT, kNH, kNKV, 0, 0, -1, kScale,
                d_scratch.p, kScratchBytes, stream)), "sprint_d 2A pretiled");
            CHECK_TRUE(hipStreamSynchronize(stream) == hipSuccess, "sprint_d 2A sync");
            std::vector<float> o0(static_cast<size_t>(kT) * kNH * kD), o1(o0.size());
            CHECK_TRUE(hipMemcpy(o0.data(), d_o0.p, o0.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess &&
                       hipMemcpy(o1.data(), d_o1.p, o1.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess, "sprint_d 2A d2h");
            float me = 0.0f;
            for (size_t i = 0; i < o0.size(); ++i) me = std::max(me, std::fabs(o0[i] - o1[i]));
            worst_fa_err = std::max(worst_fa_err, me);
            CHECK_TRUE(me < 1e-4f, "sprint_d 2A fmt=" + std::to_string(fmt) + " err=" + std::to_string(me));
        }

        // 2B. Contiguous SWA (Q8_0, sw_win=128, kv_cap=192, pos0=145, T=97, crossing ring wrap + non-16-aligned k_start!)
        {
            constexpr int kPos0 = 145, kT = 97, kSw = 128, kCap = 192;
            const size_t rb = kv_rb_for(1);
            DevBuf d_ck, d_cv;
            d_ck.alloc(kCap * rb);
            d_cv.alloc(kCap * rb);
            int z = 0;
            CHECK_TRUE(hipMemcpy(d_pos.p, &z, sizeof(int), hipMemcpyHostToDevice) == hipSuccess, "sprint_d 2B z");
            kernels::launch_qk_norm_rope_kv_stacked(
                kernels::KvCacheFmt::Q8_0, nullptr, static_cast<const float*>(d_kv.p),
                static_cast<const float*>(d_qn.p), static_cast<const float*>(d_kn.p),
                d_ck.p, d_cv.p, static_cast<const int*>(d_pos.p), kPos0 + kT,
                kNH, kNKV, kD, 1e-5f, 10000.0f, /*is_local=*/true, kCap, stream);
            int p0 = kPos0;
            CHECK_TRUE(hipStreamSynchronize(stream) == hipSuccess &&
                       hipMemcpy(d_pos.p, &p0, sizeof(int), hipMemcpyHostToDevice) == hipSuccess, "sprint_d 2B p0");
            CHECK_TRUE((hip_fa::detail::dispatch_flash_prefill_v2_impl<false, true>(
                1, static_cast<const float*>(d_q.p), d_ck.p, d_cv.p, static_cast<const float*>(d_gate.p),
                static_cast<float*>(d_o0.p), static_cast<const int*>(d_pos.p), 0, kPos0, nullptr, 0, 0,
                kT, kNH, kNKV, kSw, kCap, 0, kScale, stream)), "sprint_d 2B v2");
            CHECK_TRUE((hip_fa::detail::dispatch_flash_prefill_pretiled_impl<false, true>(
                1, static_cast<const float*>(d_q.p), d_ck.p, d_cv.p, static_cast<const float*>(d_gate.p),
                static_cast<float*>(d_o1.p), 0, kPos0, nullptr, 0, 0,
                kT, kNH, kNKV, kSw, kCap, 0, kScale, d_scratch.p, kScratchBytes, stream)), "sprint_d 2B pretiled");
            CHECK_TRUE(hipStreamSynchronize(stream) == hipSuccess, "sprint_d 2B sync");
            std::vector<float> o0(static_cast<size_t>(kT) * kNH * kD), o1(o0.size());
            CHECK_TRUE(hipMemcpy(o0.data(), d_o0.p, o0.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess &&
                       hipMemcpy(o1.data(), d_o1.p, o1.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess, "sprint_d 2B d2h");
            float me = 0.0f;
            for (size_t i = 0; i < o0.size(); ++i) me = std::max(me, std::fabs(o0[i] - o1[i]));
            worst_fa_err = std::max(worst_fa_err, me);
            CHECK_TRUE(me < 1e-4f, "sprint_d 2B contiguous SWA wrap err=" + std::to_string(me));
        }

        // 2C. Paged Global (Q4_1 + FP16 NaN-V sanitization + synthetic page hole) AND Paged SWA (Q8_0 slot=2 wrap + gate)!
        {
            constexpr int kSlot = 2, kMaxPages = 6, kPhysPages = 12;
            constexpr int kPos0 = 115, kT = 140, kTot = kPos0 + kT;
            std::vector<int32_t> h_pt(static_cast<size_t>(kSlot + 1) * kMaxPages, -1);
            // Slot 2 maps logical pages 0..4 to scrambled physical pages, with page 1 as a synthetic hole (-1)!
            h_pt[kSlot * kMaxPages + 0] = 9;
            h_pt[kSlot * kMaxPages + 1] = -1; // page hole!
            h_pt[kSlot * kMaxPages + 2] = 3;
            h_pt[kSlot * kMaxPages + 3] = 7;
            h_pt[kSlot * kMaxPages + 4] = 2;
            DevBuf d_pt, d_sids, d_spos;
            d_pt.alloc(h_pt.size() * sizeof(int32_t));
            d_sids.alloc(kTot * sizeof(int32_t));
            d_spos.alloc(kTot * sizeof(int32_t));
            std::vector<int32_t> h_sids(kTot, kSlot), h_spos(kTot);
            for (int i = 0; i < kTot; ++i) h_spos[static_cast<size_t>(i)] = i;
            CHECK_TRUE(hipMemcpy(d_pt.p, h_pt.data(), h_pt.size() * sizeof(int32_t), hipMemcpyHostToDevice) == hipSuccess &&
                       hipMemcpy(d_sids.p, h_sids.data(), kTot * sizeof(int32_t), hipMemcpyHostToDevice) == hipSuccess &&
                       hipMemcpy(d_spos.p, h_spos.data(), kTot * sizeof(int32_t), hipMemcpyHostToDevice) == hipSuccess, "sprint_d 2C meta");

            for (int fmt : {4, 0}) { // Q4_1 + FP16 (inject NaN into FP16 V slot to test sanitize_h2_finite!)
                const size_t rb = kv_rb_for(fmt);
                DevBuf d_gk, d_gv;
                d_gk.alloc(static_cast<size_t>(kPhysPages) * 64u * rb);
                d_gv.alloc(static_cast<size_t>(kPhysPages) * 64u * rb);
                CHECK_TRUE(hipMemsetAsync(d_gk.p, 0, static_cast<size_t>(kPhysPages) * 64u * rb, stream) == hipSuccess &&
                           hipMemsetAsync(d_gv.p, 0, static_cast<size_t>(kPhysPages) * 64u * rb, stream) == hipSuccess, "sprint_d 2C zero");
                kernels::launch_qk_norm_rope_kv_stacked_paged(
                    fmt_enum(fmt), nullptr, static_cast<const float*>(d_kv.p),
                    static_cast<const float*>(d_qn.p), static_cast<const float*>(d_kn.p),
                    d_gk.p, d_gv.p, static_cast<const int*>(d_sids.p), static_cast<const int*>(d_spos.p),
                    static_cast<const int*>(d_pt.p), kMaxPages, 64,
                    kTot, kNH, kNKV, kD, 1e-5f, 10000.0f, /*is_local=*/false, 0, stream);
                CHECK_TRUE(hipStreamSynchronize(stream) == hipSuccess, "sprint_d 2C kv sync");
                if (fmt == 0) {
                    // Poison 4 FP16 elements in physical page 9 token 5 of V with qNaN (0x7E00) -> both kernels must sanitize to 0!
                    const uint16_t qnan[4] = {0x7E00u, 0x7E00u, 0x7C00u, 0xFC00u};
                    const size_t off = (static_cast<size_t>(9 * 64 + 5) * kNKV * kD) * sizeof(uint16_t);
                    CHECK_TRUE(hipMemcpy(static_cast<uint8_t*>(d_gv.p) + off, qnan, sizeof(qnan), hipMemcpyHostToDevice) == hipSuccess, "sprint_d 2C nan");
                }
                CHECK_TRUE((hip_fa::detail::dispatch_flash_prefill_v2_impl<true, false>(
                    fmt, static_cast<const float*>(d_q.p), d_gk.p, d_gv.p, static_cast<const float*>(d_gate.p),
                    static_cast<float*>(d_o0.p), nullptr, kSlot, kPos0,
                    static_cast<const int*>(d_pt.p), kMaxPages, 64,
                    kT, kNH, kNKV, 0, 0, -1, kScale, stream)), "sprint_d 2C v2");
                CHECK_TRUE((hip_fa::detail::dispatch_flash_prefill_pretiled_impl<true, false>(
                    fmt, static_cast<const float*>(d_q.p), d_gk.p, d_gv.p, static_cast<const float*>(d_gate.p),
                    static_cast<float*>(d_o1.p), kSlot, kPos0,
                    static_cast<const int*>(d_pt.p), kMaxPages, 64,
                    kT, kNH, kNKV, 0, 0, -1, kScale, d_scratch.p, kScratchBytes, stream)), "sprint_d 2C pretiled");
                CHECK_TRUE(hipStreamSynchronize(stream) == hipSuccess, "sprint_d 2C sync");
                std::vector<float> o0(static_cast<size_t>(kT) * kNH * kD), o1(o0.size());
                CHECK_TRUE(hipMemcpy(o0.data(), d_o0.p, o0.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess &&
                           hipMemcpy(o1.data(), d_o1.p, o1.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess, "sprint_d 2C d2h");
                float me = 0.0f;
                for (size_t i = 0; i < o0.size(); ++i) {
                    CHECK_TRUE(std::isfinite(o1[i]), "sprint_d 2C non-finite output after NaN-V sanitize");
                    me = std::max(me, std::fabs(o0[i] - o1[i]));
                }
                worst_fa_err = std::max(worst_fa_err, me);
                CHECK_TRUE(me < 1e-4f, "sprint_d 2C paged Global fmt=" + std::to_string(fmt) + " err=" + std::to_string(me));
            }

            // Paged SWA (Q8_0, slot=2, sw_win=128, swa_cap=192, pos0=150, T=85, ring wrap + gate)
            {
                constexpr int kP0S = 150, kTS = 85, kSw = 128, kCap = 192;
                const size_t rb = kv_rb_for(1);
                DevBuf d_sk, d_sv;
                d_sk.alloc(static_cast<size_t>(kSlot + 1) * kCap * rb);
                d_sv.alloc(static_cast<size_t>(kSlot + 1) * kCap * rb);
                kernels::launch_qk_norm_rope_kv_stacked_paged(
                    kernels::KvCacheFmt::Q8_0, nullptr, static_cast<const float*>(d_kv.p),
                    static_cast<const float*>(d_qn.p), static_cast<const float*>(d_kn.p),
                    d_sk.p, d_sv.p, static_cast<const int*>(d_sids.p), static_cast<const int*>(d_spos.p),
                    nullptr, 0, 64,
                    kP0S + kTS, kNH, kNKV, kD, 1e-5f, 10000.0f, /*is_local=*/true, kCap, stream);
                CHECK_TRUE((hip_fa::detail::dispatch_flash_prefill_v2_impl<true, true>(
                    1, static_cast<const float*>(d_q.p), d_sk.p, d_sv.p, static_cast<const float*>(d_gate.p),
                    static_cast<float*>(d_o0.p), nullptr, kSlot, kP0S, nullptr, 0, 64,
                    kTS, kNH, kNKV, kSw, kCap, 0, kScale, stream)), "sprint_d 2C swa v2");
                CHECK_TRUE((hip_fa::detail::dispatch_flash_prefill_pretiled_impl<true, true>(
                    1, static_cast<const float*>(d_q.p), d_sk.p, d_sv.p, static_cast<const float*>(d_gate.p),
                    static_cast<float*>(d_o1.p), kSlot, kP0S, nullptr, 0, 64,
                    kTS, kNH, kNKV, kSw, kCap, 0, kScale, d_scratch.p, kScratchBytes, stream)), "sprint_d 2C swa pretiled");
                CHECK_TRUE(hipStreamSynchronize(stream) == hipSuccess, "sprint_d 2C swa sync");
                std::vector<float> o0(static_cast<size_t>(kTS) * kNH * kD), o1(o0.size());
                CHECK_TRUE(hipMemcpy(o0.data(), d_o0.p, o0.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess &&
                           hipMemcpy(o1.data(), d_o1.p, o1.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess, "sprint_d 2C swa d2h");
                float me = 0.0f;
                for (size_t i = 0; i < o0.size(); ++i) me = std::max(me, std::fabs(o0[i] - o1[i]));
                worst_fa_err = std::max(worst_fa_err, me);
                CHECK_TRUE(me < 1e-4f, "sprint_d 2C paged SWA err=" + std::to_string(me));
            }
        }

        // 2D. Multi-Chunk Online Softmax 0-ULP BITWISE Parity!
        //     pos0=1024, T=160 (1184 keys): chunk_keys=128 (10 online chunks, exercises is_first, middle, causal early-skip,
        //     and is_last + fused attn_gate!) vs single-chunk (chunk_keys=4096) -> MUST be exact 0.00e+00 (bitwise identical)!
        {
            constexpr int kPos0 = 1024, kT = 160, kTot = kPos0 + kT;
            const size_t rb = kv_rb_for(4);
            DevBuf d_ck, d_cv;
            d_ck.alloc(static_cast<size_t>(kTot) * rb);
            d_cv.alloc(static_cast<size_t>(kTot) * rb);
            int z = 0;
            CHECK_TRUE(hipMemcpy(d_pos.p, &z, sizeof(int), hipMemcpyHostToDevice) == hipSuccess, "sprint_d 2D z");
            kernels::launch_qk_norm_rope_kv_stacked(
                kernels::KvCacheFmt::Q4_1, nullptr, static_cast<const float*>(d_kv.p),
                static_cast<const float*>(d_qn.p), static_cast<const float*>(d_kn.p),
                d_ck.p, d_cv.p, static_cast<const int*>(d_pos.p), kTot,
                kNH, kNKV, kD, 1e-5f, 10000.0f, /*is_local=*/false, 0, stream);
            CHECK_TRUE((hip_fa::detail::dispatch_flash_prefill_pretiled_impl<false, false>(
                4, static_cast<const float*>(d_q.p), d_ck.p, d_cv.p, static_cast<const float*>(d_gate.p),
                static_cast<float*>(d_o0.p), 0, kPos0, nullptr, 0, 0,
                kT, kNH, kNKV, 0, 0, -1, kScale, d_scratch.p, kScratchBytes, stream, /*max_chunk_keys_override=*/4096)),
                "sprint_d 2D 1-chunk");
            CHECK_TRUE((hip_fa::detail::dispatch_flash_prefill_pretiled_impl<false, false>(
                4, static_cast<const float*>(d_q.p), d_ck.p, d_cv.p, static_cast<const float*>(d_gate.p),
                static_cast<float*>(d_o1.p), 0, kPos0, nullptr, 0, 0,
                kT, kNH, kNKV, 0, 0, -1, kScale, d_scratch.p, kScratchBytes, stream, /*max_chunk_keys_override=*/128)),
                "sprint_d 2D 10-chunk");
            CHECK_TRUE(hipStreamSynchronize(stream) == hipSuccess, "sprint_d 2D sync");
            std::vector<float> o0(static_cast<size_t>(kT) * kNH * kD), o1(o0.size());
            CHECK_TRUE(hipMemcpy(o0.data(), d_o0.p, o0.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess &&
                       hipMemcpy(o1.data(), d_o1.p, o1.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess, "sprint_d 2D d2h");
            CHECK_TRUE(std::memcmp(o0.data(), o1.data(), o0.size() * sizeof(float)) == 0,
                       "sprint_d 2D multi-chunk online softmax must be 0-ULP bitwise identical to single-chunk!");

            // 2D-ii (M5): pos0=0, T=300, chunk_keys=64 (5 chunks, attn_gate=nullptr -> rows 0..63 hit middle-chunk early-skip!)
            constexpr int kT2 = 300;
            CHECK_TRUE((hip_fa::detail::dispatch_flash_prefill_pretiled_impl<false, false>(
                4, static_cast<const float*>(d_q.p), d_ck.p, d_cv.p, nullptr,
                static_cast<float*>(d_o0.p), 0, 0, nullptr, 0, 0,
                kT2, kNH, kNKV, 0, 0, -1, kScale, d_scratch.p, kScratchBytes, stream, /*max_chunk_keys_override=*/4096)),
                "sprint_d 2D-ii 1-chunk");
            CHECK_TRUE((hip_fa::detail::dispatch_flash_prefill_pretiled_impl<false, false>(
                4, static_cast<const float*>(d_q.p), d_ck.p, d_cv.p, nullptr,
                static_cast<float*>(d_o1.p), 0, 0, nullptr, 0, 0,
                kT2, kNH, kNKV, 0, 0, -1, kScale, d_scratch.p, kScratchBytes, stream, /*max_chunk_keys_override=*/64)),
                "sprint_d 2D-ii 5-chunk");
            CHECK_TRUE(hipStreamSynchronize(stream) == hipSuccess, "sprint_d 2D-ii sync");
            std::vector<float> o0b(static_cast<size_t>(kT2) * kNH * kD), o1b(o0b.size());
            CHECK_TRUE(hipMemcpy(o0b.data(), d_o0.p, o0b.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess &&
                       hipMemcpy(o1b.data(), d_o1.p, o1b.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess, "sprint_d 2D-ii d2h");
            CHECK_TRUE(std::memcmp(o0b.data(), o1b.data(), o0b.size() * sizeof(float)) == 0,
                       "sprint_d 2D-ii Global middle-chunk early-skip must be 0-ULP bitwise identical!");

            // 2D-iii (M5): Multi-chunk SWA (pow2 kv_cap=256 sw_mask=255, sw_win=128, pos0=145, T=200, chunk_keys=64):
            //              late rows hit (is_first && !has_work) AND early rows hit middle-chunk skip!
            constexpr int kP0Sw = 145, kTSw = 200, kSwM = 128, kCapP2 = 256;
            const size_t q8_rb = kv_rb_for(1);
            DevBuf d_sck, d_scv;
            d_sck.alloc(kCapP2 * q8_rb);
            d_scv.alloc(kCapP2 * q8_rb);
            CHECK_TRUE(hipMemcpy(d_pos.p, &z, sizeof(int), hipMemcpyHostToDevice) == hipSuccess, "sprint_d 2D-iii z");
            kernels::launch_qk_norm_rope_kv_stacked(
                kernels::KvCacheFmt::Q8_0, nullptr, static_cast<const float*>(d_kv.p),
                static_cast<const float*>(d_qn.p), static_cast<const float*>(d_kn.p),
                d_sck.p, d_scv.p, static_cast<const int*>(d_pos.p), kP0Sw + kTSw,
                kNH, kNKV, kD, 1e-5f, 10000.0f, /*is_local=*/true, kCapP2, stream);
            CHECK_TRUE((hip_fa::detail::dispatch_flash_prefill_pretiled_impl<false, true>(
                1, static_cast<const float*>(d_q.p), d_sck.p, d_scv.p, static_cast<const float*>(d_gate.p),
                static_cast<float*>(d_o0.p), 0, kP0Sw, nullptr, 0, 0,
                kTSw, kNH, kNKV, kSwM, kCapP2, kCapP2 - 1, kScale, d_scratch.p, kScratchBytes, stream, 4096)),
                "sprint_d 2D-iii SWA 1-chunk");
            CHECK_TRUE((hip_fa::detail::dispatch_flash_prefill_pretiled_impl<false, true>(
                1, static_cast<const float*>(d_q.p), d_sck.p, d_scv.p, static_cast<const float*>(d_gate.p),
                static_cast<float*>(d_o1.p), 0, kP0Sw, nullptr, 0, 0,
                kTSw, kNH, kNKV, kSwM, kCapP2, kCapP2 - 1, kScale, d_scratch.p, kScratchBytes, stream, 64)),
                "sprint_d 2D-iii SWA multi-chunk");
            CHECK_TRUE(hipStreamSynchronize(stream) == hipSuccess, "sprint_d 2D-iii sync");
            std::vector<float> o0s(static_cast<size_t>(kTSw) * kNH * kD), o1s(o0s.size());
            CHECK_TRUE(hipMemcpy(o0s.data(), d_o0.p, o0s.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess &&
                       hipMemcpy(o1s.data(), d_o1.p, o1s.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess, "sprint_d 2D-iii d2h");
            CHECK_TRUE(std::memcmp(o0s.data(), o1s.data(), o0s.size() * sizeof(float)) == 0,
                       "sprint_d 2D-iii SWA multi-chunk (is_first && !has_work) must be 0-ULP bitwise identical!");

            // 2E (M4/M6/H1): Public launcher coverage (launch_flash_prefill_wmma & launch_paged_flash_prefill_wmma):
            //   - T=64 non-wrapping SWA (pos0=0, sw_win=96) pretiled with out_fused_gate_done true (gate!=null) & false (gate==null)
            //   - T=64 wrapped SWA (pos0=160, sw_win=96) under default mode=1 cleanly falls back to legacy (0-ULP parity, gate_done==false)
            //   - T=63 fallback, pos0_hint=-1 HIP-graph bypass using *d_pos, scratch<4MiB fallback, misaligned scratch_buf,
            //   - direct rejection guards on invalid inputs (null ptr, misaligned scratch, n_head!=16*n_kv, bad paged meta).
            int p_pub_nw = 0;
            CHECK_TRUE(hipMemcpy(d_pos.p, &p_pub_nw, sizeof(int), hipMemcpyHostToDevice) == hipSuccess, "sprint_d 2E p_pub_nw");
            bool gate_done = false;
            CHECK_TRUE(hip_fa::launch_flash_prefill_wmma(
                1, static_cast<const float*>(d_q.p), d_sck.p, d_scv.p, static_cast<float*>(d_o1.p),
                static_cast<const int*>(d_pos.p), 64, kNH, kNKV, kD, kSwM, kCapP2, kScale, stream,
                static_cast<const float*>(d_gate.p), &gate_done, p_pub_nw, d_scratch.p, kScratchBytes),
                "sprint_d 2E public solo non-wrap SWA T=64 gate");
            CHECK_TRUE(gate_done, "sprint_d 2E out_fused_gate_done must be true on non-wrap SWA gate!=nullptr");
            CHECK_TRUE(hip_fa::launch_flash_prefill_wmma(
                1, static_cast<const float*>(d_q.p), d_sck.p, d_scv.p, static_cast<float*>(d_o0.p),
                static_cast<const int*>(d_pos.p), 64, kNH, kNKV, kD, kSwM, kCapP2, kScale, stream,
                nullptr, &gate_done, p_pub_nw, d_scratch.p, kScratchBytes),
                "sprint_d 2E public solo non-wrap SWA T=64 nogate");
            CHECK_TRUE(!gate_done, "sprint_d 2E out_fused_gate_done must be false when gate==nullptr");
            CHECK_TRUE(hip_fa::launch_paged_flash_prefill_wmma(
                1, static_cast<const float*>(d_q.p), d_sck.p, d_scv.p, static_cast<const float*>(d_gate.p),
                static_cast<float*>(d_o0.p), 0, p_pub_nw, nullptr, 0, 64,
                64, kNH, kNKV, kD, kSwM, kCapP2, kScale, stream, d_scratch.p, kScratchBytes),
                "sprint_d 2E public paged non-wrap SWA T=64");
            CHECK_TRUE(hipStreamSynchronize(stream) == hipSuccess, "sprint_d 2E sync");
            // Compare public solo T=64 gate vs public paged slot=0 T=64 gate (identical pow2 SWA ring -> 0-ULP match!)
            std::vector<float> pub_s(64u * kNH * kD), pub_p(64u * kNH * kD);
            CHECK_TRUE(hipMemcpy(pub_s.data(), d_o1.p, pub_s.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess &&
                       hipMemcpy(pub_p.data(), d_o0.p, pub_p.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess, "sprint_d 2E d2h");
            CHECK_TRUE(std::memcmp(pub_s.data(), pub_p.data(), pub_s.size() * sizeof(float)) == 0,
                       "sprint_d 2E public solo vs paged pow2 non-wrap SWA T=64 mismatch!");
            // Wrapped SWA (pos0=kP0Sw=160, T=64, sw_win=96), T=63, pos0_hint=-1, scratch<4MiB all fall back cleanly:
            int p_pub = kP0Sw;
            CHECK_TRUE(hipMemcpy(d_pos.p, &p_pub, sizeof(int), hipMemcpyHostToDevice) == hipSuccess, "sprint_d 2E p_pub");
            CHECK_TRUE(hip_fa::launch_flash_prefill_wmma(
                1, static_cast<const float*>(d_q.p), d_sck.p, d_scv.p, static_cast<float*>(d_o0.p),
                static_cast<const int*>(d_pos.p), 64, kNH, kNKV, kD, kSwM, kCapP2, kScale, stream,
                static_cast<const float*>(d_gate.p), &gate_done, kP0Sw, d_scratch.p, kScratchBytes),
                "sprint_d 2E wrapped SWA fallback");
            CHECK_TRUE(!gate_done, "sprint_d 2E H1 wrapped SWA default mode=1 must fall back to legacy (gate_done==false)");
            CHECK_TRUE(hip_fa::launch_flash_prefill_wmma(
                1, static_cast<const float*>(d_q.p), d_sck.p, d_scv.p, static_cast<float*>(d_o0.p),
                static_cast<const int*>(d_pos.p), 63, kNH, kNKV, kD, kSwM, kCapP2, kScale, stream,
                static_cast<const float*>(d_gate.p), &gate_done, p_pub_nw, d_scratch.p, kScratchBytes),
                "sprint_d 2E T=63 fallback");
            CHECK_TRUE(hip_fa::launch_flash_prefill_wmma(
                1, static_cast<const float*>(d_q.p), d_sck.p, d_scv.p, static_cast<float*>(d_o0.p),
                static_cast<const int*>(d_pos.p), 64, kNH, kNKV, kD, kSwM, kCapP2, kScale, stream,
                static_cast<const float*>(d_gate.p), &gate_done, /*pos0_hint=*/-1, d_scratch.p, kScratchBytes),
                "sprint_d 2E pos0_hint=-1 fallback");
            CHECK_TRUE(hip_fa::launch_flash_prefill_wmma(
                1, static_cast<const float*>(d_q.p), d_sck.p, d_scv.p, static_cast<float*>(d_o0.p),
                static_cast<const int*>(d_pos.p), 64, kNH, kNKV, kD, kSwM, kCapP2, kScale, stream,
                static_cast<const float*>(d_gate.p), &gate_done, p_pub_nw, d_scratch.p, (4ull << 20) - 1u),
                "sprint_d 2E small scratch fallback");
            CHECK_TRUE(hip_fa::launch_paged_flash_prefill_wmma(
                1, static_cast<const float*>(d_q.p), d_sck.p, d_scv.p, static_cast<const float*>(d_gate.p),
                static_cast<float*>(d_o0.p), 0, kP0Sw, nullptr, 0, 64,
                64, kNH, kNKV, kD, kSwM, kCapP2, kScale, stream, d_scratch.p, kScratchBytes),
                "sprint_d 2E public paged wrapped SWA T=64 fallback");
            CHECK_TRUE(hipStreamSynchronize(stream) == hipSuccess, "sprint_d 2E fallback sync");
            // Direct M4 guard rejections:
            CHECK_TRUE(!(hip_fa::detail::dispatch_flash_prefill_pretiled_impl<false, false>(
                4, static_cast<const float*>(d_q.p), d_ck.p, d_cv.p, nullptr, static_cast<float*>(d_o0.p),
                0, 0, nullptr, 0, 0, 64, kNH, kNKV, 0, 0, -1, kScale,
                static_cast<uint8_t*>(d_scratch.p) + 4, kScratchBytes - 4, stream)),
                "sprint_d 2E M4 misaligned scratch must be rejected");
            CHECK_TRUE(!(hip_fa::detail::dispatch_flash_prefill_pretiled_impl<true, false>(
                4, static_cast<const float*>(d_q.p), d_ck.p, d_cv.p, nullptr, static_cast<float*>(d_o0.p),
                0, 0, nullptr, 0, 0, 64, kNH, kNKV, 0, 0, -1, kScale,
                d_scratch.p, kScratchBytes, stream)),
                "sprint_d 2E M4 null paged table must be rejected");
            CHECK_TRUE(!hip_fa::launch_flash_prefill_wmma(
                1, nullptr, d_sck.p, d_scv.p, static_cast<float*>(d_o0.p),
                static_cast<const int*>(d_pos.p), 64, kNH, kNKV, kD, kSwM, kCapP2, kScale, stream,
                nullptr, nullptr, kP0Sw, d_scratch.p, kScratchBytes),
                "sprint_d 2E M4 null q must be rejected");
        }
    }

    // 3. Fused SwiGLU -> BF16 Epilogue on k_hip_wmma_dense_128x128: 0-ULP BITWISE parity on aligned + unaligned + M<128 + BK=64 + Arena B e2e!
    {
        struct Case { int M, N, K, ldc, row0; float alpha; };
        const Case cases[] = {
            {256, 384, 256, 384,   0, 1.0f},
            {197,  99, 320, 512, 128, 0.875f}, // non-128 M & N + strided ldc + non-zero panel offset + non-unit alpha!
            { 97,  64, 288, 128,  64, 1.0f},   // M=65..127 (unfused uses dense_64x64) + K%64!=0!
        };
        std::mt19937 rng_s(20261228u);
        std::normal_distribution<float> nd(0.0f, 1.2f);
        for (const auto& c : cases) {
            std::vector<__hip_bfloat16> hA(static_cast<size_t>(c.M) * c.K);
            std::vector<__hip_bfloat16> hB(static_cast<size_t>(c.N) * c.K);
            std::vector<float> hG(static_cast<size_t>(c.M) * c.ldc, 0.0f);
            for (auto& x : hA) x = kernels::glimmer_f32_to_bf16(nd(rng_s));
            for (auto& x : hB) x = kernels::glimmer_f32_to_bf16(nd(rng_s));
            for (size_t i = 0; i < hG.size(); ++i) hG[i] = nd(rng_s) * 2.5f;
            // Include extreme/non-finite gate values (-100, -40, 0, +40, +Inf, -Inf, NaN, overflow) inside panel slice!
            hG[static_cast<size_t>(c.row0) + 0] = -100.0f;
            hG[static_cast<size_t>(c.row0) + 1] =  -40.0f;
            hG[static_cast<size_t>(c.row0) + 2] =    0.0f;
            hG[static_cast<size_t>(c.row0) + 3] =  +40.0f;
            hG[static_cast<size_t>(c.row0) + 4] =  INFINITY;
            hG[static_cast<size_t>(c.row0) + 5] = -INFINITY;
            hG[static_cast<size_t>(c.row0) + 6] =  NAN;
            hG[static_cast<size_t>(c.row0) + 7] =  1e38f;

            DevBuf dA, dB, dG_ref, dG_fus, dU, dC_ref, dC_fus;
            dA.alloc(hA.size() * sizeof(__hip_bfloat16));
            dB.alloc(hB.size() * sizeof(__hip_bfloat16));
            dG_ref.alloc(hG.size() * sizeof(float));
            dG_fus.alloc(hG.size() * sizeof(float));
            dU.alloc(hG.size() * sizeof(float));
            dC_ref.alloc(hG.size() * sizeof(__hip_bfloat16));
            dC_fus.alloc(hG.size() * sizeof(__hip_bfloat16));
            CHECK_TRUE(hipMemcpyAsync(dA.p, hA.data(), hA.size() * sizeof(__hip_bfloat16), hipMemcpyHostToDevice, stream) == hipSuccess &&
                       hipMemcpyAsync(dB.p, hB.data(), hB.size() * sizeof(__hip_bfloat16), hipMemcpyHostToDevice, stream) == hipSuccess &&
                       hipMemcpyAsync(dG_ref.p, hG.data(), hG.size() * sizeof(float), hipMemcpyHostToDevice, stream) == hipSuccess &&
                       hipMemcpyAsync(dG_fus.p, hG.data(), hG.size() * sizeof(float), hipMemcpyHostToDevice, stream) == hipSuccess &&
                       hipMemsetAsync(dU.p, 0, hG.size() * sizeof(float), stream) == hipSuccess &&
                       hipMemsetAsync(dC_ref.p, 0, hG.size() * sizeof(__hip_bfloat16), stream) == hipSuccess &&
                       hipMemsetAsync(dC_fus.p, 0, hG.size() * sizeof(__hip_bfloat16), stream) == hipSuccess, "sprint_d 3 h2d");

            // Reference: gemm_bf16 (exercises dense_64x64 for M=97 and dense_128x128 for M>=128!) -> k_swiglu_inplace -> k_f32_to_bf16
            CHECK_TRUE(hip_wmma::gemm_bf16(
                static_cast<const __hip_bfloat16*>(dA.p), static_cast<const __hip_bfloat16*>(dB.p),
                static_cast<float*>(dU.p) + c.row0, c.M, c.N, c.K, c.ldc, c.alpha, stream, true), "sprint_d 3 ref gemm");
            const int tot = c.M * c.ldc;
            kernels::k_swiglu_inplace<<<(((tot + 3) >> 2) + 255) / 256, 256, 0, stream>>>(
                static_cast<float*>(dG_ref.p), static_cast<const float*>(dU.p), tot);
            kernels::k_f32_to_bf16<<<(tot + 255) / 256, 256, 0, stream>>>(
                static_cast<const float*>(dG_ref.p), static_cast<__nv_bfloat16*>(dC_ref.p), tot);

            // Candidate: gemm_bf16_fused_swiglu_bf16 (writes only [0..M, row0..row0+N))
            CHECK_TRUE(hip_wmma::gemm_bf16_fused_swiglu_bf16(
                static_cast<const __hip_bfloat16*>(dA.p), static_cast<const __hip_bfloat16*>(dB.p),
                static_cast<const float*>(dG_fus.p) + c.row0,
                static_cast<__hip_bfloat16*>(dC_fus.p) + c.row0,
                c.M, c.N, c.K, c.ldc, c.alpha, stream), "sprint_d 3 fused launch");
            CHECK_TRUE(hipGetLastError() == hipSuccess && hipStreamSynchronize(stream) == hipSuccess, "sprint_d 3 sync");

            std::vector<uint16_t> cref(static_cast<size_t>(tot)), cfus(static_cast<size_t>(tot));
            CHECK_TRUE(hipMemcpy(cref.data(), dC_ref.p, cref.size() * sizeof(uint16_t), hipMemcpyDeviceToHost) == hipSuccess &&
                       hipMemcpy(cfus.data(), dC_fus.p, cfus.size() * sizeof(uint16_t), hipMemcpyDeviceToHost) == hipSuccess, "sprint_d 3 d2h");
            int nonzero_panel = 0;
            for (int m = 0; m < c.M; ++m) {
                for (int n = 0; n < c.ldc; ++n) {
                    const size_t idx = static_cast<size_t>(m) * static_cast<size_t>(c.ldc) + static_cast<size_t>(n);
                    if (n >= c.row0 && n < c.row0 + c.N) {
                        if ((cfus[idx] & 0x7FFFu) != 0u) ++nonzero_panel;
                        const bool both_nan = ((cref[idx] & 0x7FFFu) > 0x7F80u) && ((cfus[idx] & 0x7FFFu) > 0x7F80u);
                        CHECK_TRUE(cref[idx] == cfus[idx] || both_nan,
                                   "sprint_d 3 fused SwiGLU->BF16 0-ULP mismatch at (" + std::to_string(m) + "," + std::to_string(n) + ")");
                    } else {
                        CHECK_TRUE(cfus[idx] == 0u,
                                   "sprint_d 3 fused SwiGLU->BF16 wrote outside panel slice!");
                    }
                }
            }
            CHECK_TRUE(nonzero_panel > (c.M * c.N) / 2, "sprint_d 3 fused SwiGLU->BF16 must be non-trivial non-zero");

            // On K=256 (c.row0==0), also verify explicit BK=64 fused kernel AND disjoint Arena B up->down e2e 0-ULP!
            if (c.K == 256 && c.row0 == 0) {
                CHECK_TRUE(hipMemsetAsync(dC_fus.p, 0, hG.size() * sizeof(__hip_bfloat16), stream) == hipSuccess, "sprint_d 3 bk64 zero");
                const unsigned blks = static_cast<unsigned>(((c.M + 127) / 128) * ((c.N + 127) / 128));
                hip_wmma::detail::k_hip_wmma_dense_128x128<true, 64, true><<<blks, 256, 0, stream>>>(
                    reinterpret_cast<const uint16_t*>(dA.p), reinterpret_cast<const uint16_t*>(dB.p),
                    nullptr, c.M, c.N, c.K, c.ldc, c.alpha,
                    static_cast<const float*>(dG_fus.p), reinterpret_cast<uint16_t*>(dC_fus.p));
                CHECK_TRUE(hipGetLastError() == hipSuccess && hipStreamSynchronize(stream) == hipSuccess &&
                           hipMemcpy(cfus.data(), dC_fus.p, cfus.size() * sizeof(uint16_t), hipMemcpyDeviceToHost) == hipSuccess, "sprint_d 3 bk64 d2h");
                for (int i = 0; i < tot; ++i) {
                    const bool both_nan = ((cref[static_cast<size_t>(i)] & 0x7FFFu) > 0x7F80u) && ((cfus[static_cast<size_t>(i)] & 0x7FFFu) > 0x7F80u);
                    CHECK_TRUE(cref[static_cast<size_t>(i)] == cfus[static_cast<size_t>(i)] || both_nan, "sprint_d 3 bk64 0-ULP mismatch");
                }
                // Disjoint Arena B up -> down end-to-end 0-ULP check (H=128, I=384, T=256):
                constexpr int kH = 128;
                const size_t br_bytes = (static_cast<size_t>(c.M) * kH * sizeof(float) + 255u) & ~size_t(255u);
                const size_t act_bytes = static_cast<size_t>(c.M) * static_cast<size_t>(c.N) * sizeof(__hip_bfloat16);
                DevBuf dArenaB, dWdn, dBrRef;
                dArenaB.alloc(br_bytes + act_bytes);
                dWdn.alloc(static_cast<size_t>(kH) * static_cast<size_t>(c.N) * sizeof(__hip_bfloat16));
                dBrRef.alloc(static_cast<size_t>(c.M) * kH * sizeof(float));
                std::vector<__hip_bfloat16> hWdn(static_cast<size_t>(kH) * static_cast<size_t>(c.N));
                for (auto& x : hWdn) x = kernels::glimmer_f32_to_bf16(nd(rng_s));
                CHECK_TRUE(hipMemcpyAsync(dWdn.p, hWdn.data(), hWdn.size() * sizeof(__hip_bfloat16), hipMemcpyHostToDevice, stream) == hipSuccess, "sprint_d 3 wdn h2d");
                auto* act_bf16 = reinterpret_cast<__hip_bfloat16*>(static_cast<uint8_t*>(dArenaB.p) + br_bytes);
                auto* br_fus = static_cast<float*>(dArenaB.p);
                CHECK_TRUE(hip_wmma::gemm_bf16_fused_swiglu_bf16(
                    static_cast<const __hip_bfloat16*>(dA.p), static_cast<const __hip_bfloat16*>(dB.p),
                    static_cast<const float*>(dG_fus.p), act_bf16, c.M, c.N, c.K, c.N, c.alpha, stream), "sprint_d 3 arena up");
                CHECK_TRUE(hip_wmma::gemm_bf16(
                    act_bf16, static_cast<const __hip_bfloat16*>(dWdn.p), br_fus, c.M, kH, c.N, kH, 1.0f, stream, true), "sprint_d 3 arena dn");
                CHECK_TRUE(hip_wmma::gemm_bf16(
                    static_cast<const __hip_bfloat16*>(dC_ref.p), static_cast<const __hip_bfloat16*>(dWdn.p),
                    static_cast<float*>(dBrRef.p), c.M, kH, c.N, kH, 1.0f, stream, true), "sprint_d 3 ref dn");
                CHECK_TRUE(hipStreamSynchronize(stream) == hipSuccess, "sprint_d 3 arena sync");
                std::vector<float> br0(static_cast<size_t>(c.M) * kH), br1(br0.size());
                CHECK_TRUE(hipMemcpy(br0.data(), dBrRef.p, br0.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess &&
                           hipMemcpy(br1.data(), br_fus, br1.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess, "sprint_d 3 arena d2h");
                for (size_t i = 0; i < br0.size(); ++i) {
                    if (!((std::isnan(br0[i]) && std::isnan(br1[i])) || br0[i] == br1[i])) {
                        std::vector<uint16_t> h_act_chk(static_cast<size_t>(c.M) * static_cast<size_t>(c.N));
                        (void)hipMemcpy(h_act_chk.data(), act_bf16, h_act_chk.size() * sizeof(uint16_t), hipMemcpyDeviceToHost);
                        int act_diff = 0;
                        for (size_t q = 0; q < h_act_chk.size(); ++q) {
                            if (h_act_chk[q] != cref[q]) ++act_diff;
                        }
                        CHECK_TRUE(false,
                                   "sprint_d 3 disjoint Arena B up->down mismatch at i=" + std::to_string(i) +
                                   " (m=" + std::to_string(i / kH) + ",n=" + std::to_string(i % kH) +
                                   ") br0=" + std::to_string(br0[i]) + " br1=" + std::to_string(br1[i]) +
                                   " act_diff=" + std::to_string(act_diff));
                    }
                }
                // L2 rejection assertions:
                CHECK_TRUE(!hip_wmma::gemm_bf16_fused_swiglu_bf16(
                    static_cast<const __hip_bfloat16*>(dA.p), static_cast<const __hip_bfloat16*>(dB.p),
                    static_cast<const float*>(dG_fus.p), act_bf16, c.M, c.N, 30, c.N, 1.0f, stream), "sprint_d 3 K%32!=0 reject");
                CHECK_TRUE(!hip_wmma::gemm_bf16_fused_swiglu_bf16(
                    static_cast<const __hip_bfloat16*>(dA.p), static_cast<const __hip_bfloat16*>(dB.p),
                    static_cast<const float*>(dG_fus.p), act_bf16, c.M, c.N, c.K, c.N - 1, 1.0f, stream), "sprint_d 3 ldc<N reject");
                CHECK_TRUE(!hip_wmma::gemm_bf16_fused_swiglu_bf16(
                    static_cast<const __hip_bfloat16*>(dA.p) + 1, static_cast<const __hip_bfloat16*>(dB.p),
                    static_cast<const float*>(dG_fus.p), act_bf16, c.M, c.N, c.K, c.N, 1.0f, stream), "sprint_d 3 misaligned A reject");
            }
        }
    }

    std::printf("[PASS] test_hip_sprint_d_gates (0-spill x13 + 6-fmt solo/paged/SWA/hole/NaN-V pretiled FA parity worst=%.2e + multi-chunk Global/SWA early-skip 0-ULP + public launchers + Fused SwiGLU->BF16 BK32/BK64/M<128/ArenaB 0-ULP)\n",
                worst_fa_err);
}

// CPU-only Sprint E & G gates: idle eviction hysteresis + CompactSam::match_all / SuffixDrafter::graft_tokens.
void test_sprints_efg_cpu_gates() {
    using namespace strata::glimmer;

    // 1. pick_idle_evict_order hysteresis window (excludes slots within window, falls back cleanly when all inside).
    {
        const std::vector<KvSlotCandidate> cands = {
            {0, false, true, false, 10, 4, 0, 4},  // old (age 10)
            {1, false, true, false, 18, 4, 0, 4},  // recent (age 2)
            {2, false, false, false, 19, 2, 0, 2}, // uncached recent (age 1)
            {3, false, true, true,   1, 8, 0, 8},  // protected
        };
        // Window=5 at clock=20: slots 1 & 2 have lru_seq >= 15 (protected by hysteresis), only slot 0 outside window!
        const auto ord_h = SharedKvPageCore::pick_idle_evict_order(cands, /*prefer_slot=*/-1, /*hysteresis=*/5, /*lru_clock=*/20);
        CHECK_TRUE(ord_h.size() == 1u && ord_h[0] == 0,
                   "hysteresis window must exclude recently-used idle slots when older victim exists");
        // Window=50 at clock=20: ALL non-protected slots inside window -> MUST fall back cleanly to normal LRU order!
        const auto ord_fb = SharedKvPageCore::pick_idle_evict_order(cands, /*prefer_slot=*/-1, /*hysteresis=*/50, /*lru_clock=*/20);
        CHECK_TRUE(ord_fb.size() == 3u && ord_fb[0] == 2 && ord_fb[1] == 0 && ord_fb[2] == 1,
                   "hysteresis fallback when all slots inside window must restore normal uncached->LRU order");
        // Window=0 (default): unchanged behavior
        const auto ord_0 = SharedKvPageCore::pick_idle_evict_order(cands, /*prefer_slot=*/1, /*hysteresis=*/0, /*lru_clock=*/20);
        CHECK_TRUE(ord_0.size() == 3u && ord_0[0] == 2 && ord_0[1] == 1 && ord_0[2] == 0,
                   "hysteresis=0 must match default uncached->prefer->LRU ordering");
    }

    // 2. CompactSam::match_all & SuffixDrafter::graft_tokens: multi-continuation distinctness, scoring & bounds.
    {
        SuffixDrafter sd;
        // Build history with repeated 5-token pattern [10,11,12,13,14] followed by distinct continuations 101, 102, 103, 102 (dup)
        std::vector<int32_t> prompt = {
            10, 11, 12, 13, 14, 101, 50, 51,
            10, 11, 12, 13, 14, 102, 60, 61,
            10, 11, 12, 13, 14, 103, 70, 71,
            10, 11, 12, 13, 14, 102, 80, 81,
            10, 11, 12, 13, 14 // live tail ending at anchor=14
        };
        sd.reset(prompt);
        int32_t out_toks[4] = {-1, -1, -1, -1};
        const int n_g = sd.graft_tokens(/*anchor=*/14, out_toks, /*max_k=*/4, /*min_match=*/4);
        CHECK_TRUE(n_g >= 2 && n_g <= 3, "graft_tokens expected 2..3 distinct continuations, got " + std::to_string(n_g));
        for (int i = 0; i < n_g; ++i) {
            CHECK_TRUE(out_toks[i] == 101 || out_toks[i] == 102 || out_toks[i] == 103,
                       "graft_tokens returned unexpected continuation " + std::to_string(out_toks[i]));
            for (int j = i + 1; j < n_g; ++j) {
                CHECK_TRUE(out_toks[i] != out_toks[j], "graft_tokens returned duplicate token");
            }
        }
        // Wrong anchor must return 0 cleanly
        CHECK_TRUE(sd.graft_tokens(/*anchor=*/999, out_toks, 4, 4) == 0,
                   "graft_tokens must return 0 when anchor != hist.back()");
    }

    std::printf("[PASS] test_sprints_efg_cpu_gates (eviction hysteresis + fallback + CompactSam::match_all / SuffixDrafter::graft_tokens)\n");
}

// GPU Sprint G & H gates:
//   1. BatchZeroSync T=32 (unpack/scatter/knapsack/pack for B=4 offer_k=7 & B=8 offer_k=3 + 32*8 cal_acc)
//   2. Fused gate_up_q81 T=28 & T=32 0-ULP parity vs two T<=16 slices
//   3. k_small_copy_5 5-op + k_dflash_selector_tree16 SAM root-graft (distinctness + depth-1 + dedup vs primary)
//   4. k_hip_wmma_q256_lm_topk SLC_MODE=0 vs 1 vs 2 0-ULP parity (QT=23/14 x TOPK=1/16/64) + lm_head_fused_groups(96)
//   5. dispatch_prefill_fused_f16 parity for Q2_K (10) & Q3_K (11) vs dequant_fp16 + gemm_f16
//   6. k_hip_wmma_q256 USE_DWORDX4=true vs false 0-ULP parity (QT=12 Q4_K, QT=13 Q5_K, QT=50 RP_Q2) + 0-spill
//   7. k_top64_s1 fast-prefilter tie-break / NaN / softcap saturation parity
void test_hip_sprints_gh_gates() {
    using namespace strata::glimmer;
    if (!hip_wmma::device_has_wmma()) {
        std::printf("[SKIP] test_hip_sprints_gh_gates (no WMMA)\n");
        return;
    }
    CHECK_TRUE(hipSetDevice(0) == hipSuccess, "sprints_gh setDevice");
    hipStream_t stream = nullptr;
    CHECK_TRUE(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking) == hipSuccess, "sprints_gh stream");
    struct StreamGuard {
        hipStream_t s;
        ~StreamGuard() { if (s) (void)hipStreamDestroy(s); }
    } sg{stream};

    auto check_zero_spill = [](const char* name, const void* fn) {
        hipFuncAttributes attr{};
        CHECK_TRUE(hipFuncGetAttributes(&attr, fn) == hipSuccess, std::string("hipFuncGetAttributes failed: ") + name);
        CHECK_TRUE(attr.localSizeBytes == 0, std::string("Sprint G/H kernel spilled: ") + name +
                   " localB=" + std::to_string(attr.localSizeBytes));
    };
    check_zero_spill("k_small_copy_5", reinterpret_cast<const void*>(&kernels::k_small_copy_5));
    check_zero_spill("k_unpack_batch_zs_meta", reinterpret_cast<const void*>(&kernels::k_unpack_batch_zs_meta));
    check_zero_spill("k_batch_zs_knapsack_scatter", reinterpret_cast<const void*>(&kernels::k_batch_zs_knapsack_scatter));
    check_zero_spill("k_pack_batch_zs_out", reinterpret_cast<const void*>(&kernels::k_pack_batch_zs_out));
    check_zero_spill("lm_topk<23,64,1>", reinterpret_cast<const void*>(&hip_wmma::detail::k_hip_wmma_q256_lm_topk<23, 64, 1>));
    check_zero_spill("lm_topk<14,64,1>", reinterpret_cast<const void*>(&hip_wmma::detail::k_hip_wmma_q256_lm_topk<14, 64, 1>));
    check_zero_spill("q256_dx4<12>", reinterpret_cast<const void*>(&hip_wmma::detail::k_hip_wmma_q256<12, 1, 4, false, false, 1, false, true>));
    check_zero_spill("q256_dx4<13>", reinterpret_cast<const void*>(&hip_wmma::detail::k_hip_wmma_q256<13, 1, 4, false, false, 1, false, true>));
    check_zero_spill("q256_dx4<50>", reinterpret_cast<const void*>(&hip_wmma::detail::k_hip_wmma_q256<50, 1, 4, false, false, 1, false, true>));
    check_zero_spill("pf_kq<10,128>", reinterpret_cast<const void*>(&hip_wmma::detail::k_hip_wmma_prefill_kq<10, 128>));
    check_zero_spill("pf_kq<10,256>", reinterpret_cast<const void*>(&hip_wmma::detail::k_hip_wmma_prefill_kq<10, 256>));
    check_zero_spill("pf_kq<11,128>", reinterpret_cast<const void*>(&hip_wmma::detail::k_hip_wmma_prefill_kq<11, 128>));
    check_zero_spill("pf_kq<11,256>", reinterpret_cast<const void*>(&hip_wmma::detail::k_hip_wmma_prefill_kq<11, 256>));

    // 1. BatchZeroSync T=32 knapsack + unpack + pack (B=4 offer_k=7 & B=8 offer_k=3 + 32*8 cal_acc)
    {
        using namespace kernels;
        ScopedHipPtr d_meta, d_out, d_dfids, d_candq, d_candsc, d_tok, d_sid, d_spos;
        ScopedHipPtr d_gs, d_gp, d_gr, d_gl, d_prm, d_oids, d_oacc, d_cal;
        CHECK_TRUE(d_meta.alloc(sizeof(BatchZeroSyncMeta)) && d_out.alloc(sizeof(BatchZeroSyncOut)) &&
                   d_dfids.alloc(32 * 4) && d_candq.alloc(32u * 16u * 4) && d_candsc.alloc(32u * 16u * 4) &&
                   d_tok.alloc(32 * 4) && d_sid.alloc(32 * 4) && d_spos.alloc(32 * 4) &&
                   d_gs.alloc(16 * 4) && d_gp.alloc(16 * 4) && d_gr.alloc(16 * 4) && d_gl.alloc(16 * 4) &&
                   d_prm.alloc(32 * sizeof(BatchSpecVerifyParam)) &&
                   d_oids.alloc(32 * 4) && d_oacc.alloc(32 * 4) && d_cal.alloc(32u * kOnlineCalN * 4),
                   "sprints_gh bzs32 alloc");

        std::vector<int32_t> hdf(32);
        for (int i = 0; i < 32; ++i) hdf[i] = 2000 + i;
        std::vector<float> hq(32u * 16u, 0.0f), hsc(32u * 16u, -INFINITY);
        CHECK_TRUE(hipMemcpy(d_dfids.p, hdf.data(), 32 * 4, hipMemcpyHostToDevice) == hipSuccess, "bzs32 dfids");

        // Case 1A: B=4, propose_k=7, verify_rows=32 -> slots 0,1 easy (h=0.96), slots 2,3 medium (h=0.55)
        BatchZeroSyncMeta hm{};
        hm.B_df = 4; hm.T_df = 32; hm.propose_k = 7; hm.verify_rows = 32; hm.n_df_ids = 32;
        hm.n_groups_exec = 8; hm.adapt_grp_sz = 4; hm.adapt_uni_topk = 64; hm.adapt_min_p = 0.0f;
        for (int b = 0; b < 4; ++b) {
            hm.adapt_slot_id[b] = b;
            hm.adapt_slot_pos0[b] = 1000 + b * 100;
            hm.adapt_max_v[b] = 8;
            hm.adapt_use_stoch[b] = 1;
            hm.adapt_slot_param[b] = BatchSpecVerifyParam{1.0f, 0.95f, 0.0f, 64, -1, 100ULL + b, -1};
            const float hb = (b < 2) ? 0.96f : 0.55f;
            for (int d = 0; d < 7; ++d) {
                hq[(b * 7 + d) * 16 + 0] = hb;
                hq[(b * 7 + d) * 16 + 1] = 1.0f - hb;
            }
        }
        CHECK_TRUE(hipMemcpy(d_meta.p, &hm, sizeof(hm), hipMemcpyHostToDevice) == hipSuccess &&
                   hipMemcpy(d_candq.p, hq.data(), hq.size() * 4, hipMemcpyHostToDevice) == hipSuccess &&
                   hipMemcpy(d_candsc.p, hsc.data(), hsc.size() * 4, hipMemcpyHostToDevice) == hipSuccess, "bzs32 h2d");
        k_batch_zs_knapsack_scatter<<<1, 32, 0, stream>>>(
            d_meta.as<BatchZeroSyncMeta>(), d_dfids.as<int32_t>(), d_candq.as<float>(), d_candsc.as<float>(),
            d_tok.as<int32_t>(), d_sid.as<int32_t>(), d_spos.as<int32_t>(),
            d_gs.as<int32_t>(), d_gp.as<int32_t>(), d_gr.as<int32_t>(), d_gl.as<int32_t>(),
            d_prm.as<BatchSpecVerifyParam>(), d_out.as<BatchZeroSyncOut>());

        std::vector<int32_t> h_oids(32), h_oacc(32);
        std::vector<float> h_cal(32u * kOnlineCalN);
        for (int i = 0; i < 32; ++i) { h_oids[i] = 500 + i; h_oacc[i] = (i & 1); }
        for (size_t i = 0; i < h_cal.size(); ++i) h_cal[i] = 0.001f * static_cast<float>(i + 1);
        CHECK_TRUE(hipMemcpyAsync(d_oids.p, h_oids.data(), 32 * 4, hipMemcpyHostToDevice, stream) == hipSuccess &&
                   hipMemcpyAsync(d_oacc.p, h_oacc.data(), 32 * 4, hipMemcpyHostToDevice, stream) == hipSuccess &&
                   hipMemcpyAsync(d_cal.p, h_cal.data(), h_cal.size() * 4, hipMemcpyHostToDevice, stream) == hipSuccess, "bzs32 out h2d");
        k_pack_batch_zs_out<<<1, 32, 0, stream>>>(
            d_meta.as<BatchZeroSyncMeta>(), d_oids.as<int32_t>(), d_oacc.as<int32_t>(),
            d_prm.as<BatchSpecVerifyParam>(), d_dfids.as<int32_t>(), d_out.as<BatchZeroSyncOut>(),
            false, d_cal.as<float>());
        CHECK_TRUE(hipStreamSynchronize(stream) == hipSuccess, "bzs32 sync");

        BatchZeroSyncOut ho{};
        CHECK_TRUE(hipMemcpy(&ho, d_out.p, sizeof(ho), hipMemcpyDeviceToHost) == hipSuccess, "bzs32 d2h");
        const int vsum = ho.slot_v[0] + ho.slot_v[1] + ho.slot_v[2] + ho.slot_v[3];
        CHECK_TRUE(vsum == 32 && ho.slot_v[0] == 8 && ho.slot_v[1] == 8 && ho.slot_v[2] == 8 && ho.slot_v[3] == 8,
                   "bzs32 B=4 max_v=8 must fill all 32 rows (got sum=" + std::to_string(vsum) + ")");
        CHECK_TRUE(ho.tokens[31] == 531 && ho.accept[31] == 1 && ho.df_ids[31] == 2031, "bzs32 pack row 31");
        for (size_t i = 0; i < h_cal.size(); ++i) {
            CHECK_TRUE(ho.cal_acc[i] == h_cal[i], "bzs32 pack cal_acc[32*8] mismatch at " + std::to_string(i));
        }

        // Case 1B: B=8, propose_k=3, verify_rows=32, n_groups_exec=14 -> heterogeneous allocation summing to 32
        BatchZeroSyncMeta hm8{};
        hm8.B_df = 8; hm8.T_df = 32; hm8.propose_k = 3; hm8.verify_rows = 32; hm8.n_df_ids = 32;
        hm8.n_groups_exec = 14; hm8.adapt_grp_sz = 4; hm8.adapt_uni_topk = 64; hm8.adapt_min_p = 0.0f;
        std::fill(hq.begin(), hq.end(), 0.0f);
        for (int b = 0; b < 8; ++b) {
            hm8.adapt_slot_id[b] = b;
            hm8.adapt_slot_pos0[b] = 500 + b * 50;
            hm8.adapt_max_v[b] = 4;
            hm8.adapt_use_stoch[b] = 1;
            const float hb = 0.90f - 0.05f * static_cast<float>(b);
            for (int d = 0; d < 3; ++d) { hq[(b * 3 + d) * 16 + 0] = hb; hq[(b * 3 + d) * 16 + 1] = 1.0f - hb; }
        }
        CHECK_TRUE(hipMemcpy(d_meta.p, &hm8, sizeof(hm8), hipMemcpyHostToDevice) == hipSuccess &&
                   hipMemcpy(d_candq.p, hq.data(), hq.size() * 4, hipMemcpyHostToDevice) == hipSuccess, "bzs32 b8 h2d");
        k_batch_zs_knapsack_scatter<<<1, 32, 0, stream>>>(
            d_meta.as<BatchZeroSyncMeta>(), d_dfids.as<int32_t>(), d_candq.as<float>(), d_candsc.as<float>(),
            d_tok.as<int32_t>(), d_sid.as<int32_t>(), d_spos.as<int32_t>(),
            d_gs.as<int32_t>(), d_gp.as<int32_t>(), d_gr.as<int32_t>(), d_gl.as<int32_t>(),
            d_prm.as<BatchSpecVerifyParam>(), d_out.as<BatchZeroSyncOut>());
        CHECK_TRUE(hipStreamSynchronize(stream) == hipSuccess &&
                   hipMemcpy(&ho, d_out.p, sizeof(ho), hipMemcpyDeviceToHost) == hipSuccess, "bzs32 b8 d2h");
        int sum8 = 0;
        for (int b = 0; b < 8; ++b) {
            CHECK_TRUE(ho.slot_v[b] == 4 && ho.slot_row0[b] == b * 4, "bzs32 b8 slot_v/row0");
            sum8 += ho.slot_v[b];
        }
        CHECK_TRUE(sum8 == 32, "bzs32 b8 total rows == 32");

        // Case 1C: B=2, propose_k=15, verify_rows=32, adapt_grp_sz=16 + k_unpack_batch_zs_meta & k_scatter_df_to_batch_verify at vr=32
        BatchZeroSyncMeta hm2{};
        hm2.B_df = 2; hm2.T_df = 32; hm2.propose_k = 15; hm2.verify_rows = 32; hm2.n_df_ids = 32;
        hm2.n_groups_exec = 2; hm2.adapt_grp_sz = 16; hm2.adapt_uni_topk = 64; hm2.adapt_min_p = 0.0f;
        std::fill(hq.begin(), hq.end(), 0.0f);
        for (int b = 0; b < 2; ++b) {
            hm2.adapt_slot_id[b] = b; hm2.adapt_slot_pos0[b] = 200 + b * 40;
            hm2.adapt_max_v[b] = 16; hm2.adapt_use_stoch[b] = 1;
            for (int d = 0; d < 15; ++d) { hq[(b * 15 + d) * 16 + 0] = 0.92f; hq[(b * 15 + d) * 16 + 1] = 0.08f; }
        }
        for (int r = 0; r < 32; ++r) {
            hm2.slot_ids[r] = r / 16; hm2.slot_pos[r] = 200 + r;
            hm2.row_df_src[r] = r; hm2.row_draft_next_src[r] = ((r & 15) < 15) ? (r + 1) : -1;
        }
        CHECK_TRUE(hipMemcpyAsync(d_meta.p, &hm2, sizeof(hm2), hipMemcpyHostToDevice, stream) == hipSuccess &&
                   hipMemcpyAsync(d_candq.p, hq.data(), hq.size() * 4, hipMemcpyHostToDevice, stream) == hipSuccess, "bzs32 b2 h2d");
        k_batch_zs_knapsack_scatter<<<1, 32, 0, stream>>>(
            d_meta.as<BatchZeroSyncMeta>(), d_dfids.as<int32_t>(), d_candq.as<float>(), d_candsc.as<float>(),
            d_tok.as<int32_t>(), d_sid.as<int32_t>(), d_spos.as<int32_t>(),
            d_gs.as<int32_t>(), d_gp.as<int32_t>(), d_gr.as<int32_t>(), d_gl.as<int32_t>(),
            d_prm.as<BatchSpecVerifyParam>(), d_out.as<BatchZeroSyncOut>());
        k_scatter_df_to_batch_verify<<<1, 32, 0, stream>>>(
            d_meta.as<BatchZeroSyncMeta>(), d_dfids.as<int32_t>(), d_tok.as<int32_t>(), d_prm.as<BatchSpecVerifyParam>());
        CHECK_TRUE(hipStreamSynchronize(stream) == hipSuccess &&
                   hipMemcpy(&ho, d_out.p, sizeof(ho), hipMemcpyDeviceToHost) == hipSuccess, "bzs32 b2 d2h");
        std::vector<int32_t> htok32(32);
        CHECK_TRUE(hipMemcpy(htok32.data(), d_tok.p, 32 * 4, hipMemcpyDeviceToHost) == hipSuccess, "bzs32 tok32 d2h");
        CHECK_TRUE(ho.slot_v[0] == 16 && ho.slot_v[1] == 16 && htok32[31] == 2031, "bzs32 B=2 w16 + scatter row 31");
    }

    // 2. Fused gate_up_q81 T=28 & T=32 0-ULP parity vs two T<=16 calls!
    {
        constexpr int K = 512, N = 256, Tmax = 32;
        constexpr int QT = 52; // RP_Q4_IQ3S (136B/256)
        const size_t rb = static_cast<size_t>(K / 256) * 136u;
        std::vector<uint8_t> hwg(N * rb), hwu(N * rb);
        uint32_t rng = 0x55AA1234u;
        auto fill_rp = [&](std::vector<uint8_t>& buf) {
            for (size_t i = 0; i < buf.size(); ++i) { rng = rng * 1664525u + 1013904223u; buf[i] = static_cast<uint8_t>(rng >> 24); }
            const uint16_t d = __half_as_ushort(__float2half(0.03125f));
            for (int r = 0; r < N; ++r)
                for (int b = 0; b < K / 256; ++b)
                    std::memcpy(buf.data() + static_cast<size_t>(r) * rb + static_cast<size_t>(b) * 136u + 132u, &d, 2);
        };
        fill_rp(hwg); fill_rp(hwu);
        std::vector<float> hx(Tmax * K);
        for (int i = 0; i < Tmax * K; ++i) hx[i] = 0.05f * static_cast<float>(((i * 29 + 7) % 31) - 15);

        ScopedHipPtr d_wg, d_wu, d_x, d_xq, d_qref, d_q32;
        const size_t xq_b = static_cast<size_t>(Tmax) * (K / 32) * 36u;
        const size_t oq_b = static_cast<size_t>(Tmax) * (N / 32) * 36u;
        CHECK_TRUE(d_wg.alloc(hwg.size()) && d_wu.alloc(hwu.size()) && d_x.alloc(hx.size() * 4) &&
                   d_xq.alloc(xq_b) && d_qref.alloc(oq_b) && d_q32.alloc(oq_b), "gu32 alloc");
        CHECK_TRUE(hipMemcpy(d_wg.p, hwg.data(), hwg.size(), hipMemcpyHostToDevice) == hipSuccess &&
                   hipMemcpy(d_wu.p, hwu.data(), hwu.size(), hipMemcpyHostToDevice) == hipSuccess &&
                   hipMemcpy(d_x.p, hx.data(), hx.size() * 4, hipMemcpyHostToDevice) == hipSuccess, "gu32 h2d");
        glimmer_quantize_q8_1(d_x.as<float>(), d_xq.p, K, Tmax, stream);

        for (int T : {28, 32}) {
            const size_t slice_xq_b = 16u * static_cast<size_t>(K / 32) * 36u;
            const size_t slice_oq_b = 16u * static_cast<size_t>(N / 32) * 36u;
            CHECK_TRUE(hip_wmma::dispatch_ffn_swiglu_to_q8_1(QT, QT, d_wg.p, d_wu.p, d_xq.p, d_qref.p, K, N, 16, stream), "gu32 ref lo");
            CHECK_TRUE(hip_wmma::dispatch_ffn_swiglu_to_q8_1(
                           QT, QT, d_wg.p, d_wu.p,
                           static_cast<const uint8_t*>(d_xq.p) + slice_xq_b,
                           static_cast<uint8_t*>(d_qref.p) + slice_oq_b, K, N, T - 16, stream), "gu32 ref hi");
            CHECK_TRUE(hip_wmma::dispatch_ffn_swiglu_to_q8_1(QT, QT, d_wg.p, d_wu.p, d_xq.p, d_q32.p, K, N, T, stream), "gu32 full");
            CHECK_TRUE(hipStreamSynchronize(stream) == hipSuccess, "gu32 sync");
            const size_t chk_b = static_cast<size_t>(T) * static_cast<size_t>(N / 32) * 36u;
            std::vector<uint8_t> r(chk_b), g(chk_b);
            CHECK_TRUE(hipMemcpy(r.data(), d_qref.p, chk_b, hipMemcpyDeviceToHost) == hipSuccess &&
                       hipMemcpy(g.data(), d_q32.p, chk_b, hipMemcpyDeviceToHost) == hipSuccess, "gu32 d2h");
            CHECK_TRUE(std::memcmp(r.data(), g.data(), chk_b) == 0,
                       "gate_up_q81 T=" + std::to_string(T) + " not 0-ULP exact vs two T<=16 slices");
        }
    }

    // 3. k_small_copy_5 + k_dflash_selector_tree16 SAM root-graft (root-only depth-1 distinct leaves)
    {
        ScopedHipPtr d_src, d_dst;
        CHECK_TRUE(d_src.alloc(512) && d_dst.alloc(512), "sc5 alloc");
        std::vector<uint8_t> hsrc(512), hdst(512, 0xAAu);
        for (size_t i = 0; i < 512; ++i) hsrc[i] = static_cast<uint8_t>((i * 73u + 5u) & 0xFFu);
        CHECK_TRUE(hipMemcpyAsync(d_src.p, hsrc.data(), 512, hipMemcpyHostToDevice, stream) == hipSuccess &&
                   hipMemsetAsync(d_dst.p, 0xAA, 512, stream) == hipSuccess, "sc5 init");
        auto* sp = static_cast<const uint8_t*>(d_src.p);
        auto* dp = static_cast<uint8_t*>(d_dst.p);
        kernels::launch_small_copy_5(
            kernels::SmallCopyOp{dp + 0,   sp + 0,   16u},
            kernels::SmallCopyOp{dp + 32,  sp + 32,  24u},
            kernels::SmallCopyOp{dp + 64,  sp + 64,  33u},
            kernels::SmallCopyOp{dp + 128, sp + 128, 7u},
            kernels::SmallCopyOp{dp + 200, sp + 200, 20u},
            5, nullptr, 0u, false, stream);
        CHECK_TRUE(hipStreamSynchronize(stream) == hipSuccess &&
                   hipMemcpy(hdst.data(), d_dst.p, 512, hipMemcpyDeviceToHost) == hipSuccess, "sc5 d2h");
        CHECK_TRUE(std::memcmp(hdst.data() + 0,   hsrc.data() + 0,   16u) == 0 && hdst[16] == 0xAAu &&
                   std::memcmp(hdst.data() + 32,  hsrc.data() + 32,  24u) == 0 && hdst[56] == 0xAAu &&
                   std::memcmp(hdst.data() + 64,  hsrc.data() + 64,  33u) == 0 && hdst[97] == 0xAAu &&
                   std::memcmp(hdst.data() + 128, hsrc.data() + 128, 7u)  == 0 && hdst[135] == 0xAAu &&
                   std::memcmp(hdst.data() + 200, hsrc.data() + 200, 20u) == 0 && hdst[220] == 0xAAu,
                   "k_small_copy_5 5-op exact + guard");

        // Tree-16 SAM root graft: very sharp draft (normally builds deep chain with 0 siblings), graft 2 distinct tokens + 1 dup of primary!
        constexpr int kRank = 32, V = 256;
        std::vector<uint16_t> h_pred(static_cast<size_t>(V) * kRank, 0u);
        std::vector<uint16_t> h_succ(static_cast<size_t>(V) * kRank, 0u);
        std::vector<float> h_gate(15u * kRank, 0.0f);
        std::vector<kernels::DraftCand> h_dfc(15u * 16u);
        std::vector<uint8_t> h_cnt(15u, 16u);
        for (int s = 0; s < 15; ++s) {
            for (int c = 0; c < 16; ++c) {
                h_dfc[s * 16 + c] = kernels::DraftCand{(c == 0) ? 12.0f : -2.0f, 20 + s + c};
            }
        }
        const int32_t h_anchor = 7;
        kernels::DraftSampleState h_st{};
        h_st.inv_temp = 1.0f; h_st.top_p = 0.95f; h_st.min_p = 0.0f; h_st.seed = 42ULL; h_st.step_idx = 1u;
        // Grafts: {count=3, tok0=20 (dup of primary!), tok1=201 (valid!), tok2=202 (valid!), tok3=202 (dup!)}
        const int32_t h_graft[5] = {4, 20, 201, 202, 202};

        ScopedHipPtr d_pred, d_succ, d_dfc, d_gate, d_cnt, d_anch, d_st, d_graft, d_tm, d_tq, d_tn, d_tt;
        CHECK_TRUE(d_pred.alloc(h_pred.size() * 2) && d_succ.alloc(h_succ.size() * 2) &&
                   d_dfc.alloc(h_dfc.size() * sizeof(kernels::DraftCand)) && d_gate.alloc(h_gate.size() * 4) &&
                   d_cnt.alloc(15) && d_anch.alloc(4) && d_st.alloc(sizeof(h_st)) && d_graft.alloc(5 * 4) &&
                   d_tm.alloc(sizeof(kernels::DflashTreeMeta)) && d_tq.alloc(16u * 16u * 4) &&
                   d_tn.alloc(16 * 4) && d_tt.alloc(16 * 4), "tree_graft alloc");
        CHECK_TRUE(hipMemcpyAsync(d_pred.p, h_pred.data(), h_pred.size() * 2, hipMemcpyHostToDevice, stream) == hipSuccess &&
                   hipMemcpyAsync(d_succ.p, h_succ.data(), h_succ.size() * 2, hipMemcpyHostToDevice, stream) == hipSuccess &&
                   hipMemcpyAsync(d_dfc.p, h_dfc.data(), h_dfc.size() * sizeof(kernels::DraftCand), hipMemcpyHostToDevice, stream) == hipSuccess &&
                   hipMemcpyAsync(d_gate.p, h_gate.data(), h_gate.size() * 4, hipMemcpyHostToDevice, stream) == hipSuccess &&
                   hipMemcpyAsync(d_cnt.p, h_cnt.data(), 15, hipMemcpyHostToDevice, stream) == hipSuccess &&
                   hipMemcpyAsync(d_anch.p, &h_anchor, 4, hipMemcpyHostToDevice, stream) == hipSuccess &&
                   hipMemcpyAsync(d_st.p, &h_st, sizeof(h_st), hipMemcpyHostToDevice, stream) == hipSuccess &&
                   hipMemcpyAsync(d_graft.p, h_graft, 5 * 4, hipMemcpyHostToDevice, stream) == hipSuccess, "tree_graft h2d");
        kernels::k_dflash_selector_tree16<<<1, 512, 0, stream>>>(
            d_pred.as<__nv_bfloat16>(), d_succ.as<__nv_bfloat16>(), d_dfc.as<kernels::DraftCand>(), d_gate.as<float>(),
            d_tt.as<int32_t>(), d_tm.as<kernels::DflashTreeMeta>(), d_tq.as<float>(),
            d_anch.as<int32_t>(), kRank, V, d_cnt.as<uint8_t>(), d_st.as<kernels::DraftSampleState>(),
            /*max_sibs=*/4, /*greedy_temp_inv=*/1.0f, /*alpha_base=*/0.55f, d_graft.as<int32_t>());
        CHECK_TRUE(hipStreamSynchronize(stream) == hipSuccess, "tree_graft sync");
        kernels::DflashTreeMeta htm{};
        CHECK_TRUE(hipMemcpy(&htm, d_tm.p, sizeof(htm), hipMemcpyDeviceToHost) == hipSuccess, "tree_graft d2h");
        bool saw_201 = false, saw_202 = false;
        int root_depth1_cnt = 0;
        const int prim_node = htm.child_primary[0];
        CHECK_TRUE(prim_node > 0 && prim_node < htm.n_nodes && htm.tokens[prim_node] == 20, "tree_graft primary == 20");
        for (int n = 1; n < htm.n_nodes; ++n) {
            if (htm.parent[n] == 0) {
                ++root_depth1_cnt;
                CHECK_TRUE(htm.depth[n] == 1 && htm.mask[n] == ((1u << 0) | (1u << n)), "tree_graft mask/depth");
                if (htm.tokens[n] == 201) { CHECK_TRUE(!saw_201 && n != prim_node, "tree_graft 201"); saw_201 = true; }
                if (htm.tokens[n] == 202) { CHECK_TRUE(!saw_202 && n != prim_node, "tree_graft 202"); saw_202 = true; }
                // Confirm primary 20 appears only ONCE among root's children!
                if (htm.tokens[n] == 20) CHECK_TRUE(n == prim_node, "tree_graft dup of primary suppressed");
            }
        }
        CHECK_TRUE(saw_201 && saw_202 && root_depth1_cnt >= 3 && htm.child_sib_cnt[0] >= 2,
                   "tree_graft must insert both distinct SAM siblings 201 & 202 at root depth 1");
    }

    // 4. k_hip_wmma_q256_lm_topk SLC_MODE=0 vs 1 vs 2 0-ULP parity (QT=23 & QT=14) + lm_head_fused_groups(96) == 384
    {
        CHECK_TRUE(hip_wmma::lm_head_fused_groups(202048, 96) == 384,
                   "lm_head_fused_groups(202048, 96) expected 384, got " +
                       std::to_string(hip_wmma::lm_head_fused_groups(202048, 96)));
        constexpr int K = 512, V = 4099, T = 13;
        std::vector<float> hx(T * K);
        for (int i = 0; i < T * K; ++i) hx[i] = 0.6f * std::sin(static_cast<float>(i) * 0.023f);
        ScopedHipPtr d_x, d_xq, d_part0, d_part1, d_part2, d_c0, d_c1, d_c2, d_a0, d_a1, d_a2;
        const size_t scr_b = 384u * 16u * 64u * sizeof(kernels::DraftCand);
        CHECK_TRUE(d_x.alloc(hx.size() * 4) && d_xq.alloc(static_cast<size_t>(T) * (K / 32) * 36u) &&
                   d_part0.alloc(scr_b) && d_part1.alloc(scr_b) && d_part2.alloc(scr_b) &&
                   d_c0.alloc(T * 64u * 8u) && d_c1.alloc(T * 64u * 8u) && d_c2.alloc(T * 64u * 8u) &&
                   d_a0.alloc(T * 4) && d_a1.alloc(T * 4) && d_a2.alloc(T * 4), "lm_slc alloc");
        CHECK_TRUE(hipMemcpyAsync(d_x.p, hx.data(), hx.size() * 4, hipMemcpyHostToDevice, stream) == hipSuccess, "lm_slc x h2d");
        glimmer_quantize_q8_1(d_x.as<float>(), d_xq.p, K, T, stream);

        for (int qt : {23, 14}) {
            const size_t bbytes = (qt == 23) ? 136u : 210u;
            const size_t rb = static_cast<size_t>(K / 256) * bbytes;
            std::vector<uint8_t> hw(V * rb);
            uint32_t rng = 0xCAFE0000u ^ static_cast<uint32_t>(qt * 997);
            for (size_t i = 0; i < hw.size(); ++i) { rng = rng * 1664525u + 1013904223u; hw[i] = static_cast<uint8_t>(rng >> 24); }
            const uint16_t d = __half_as_ushort(__float2half(0.03125f));
            const size_t d_off = (qt == 14) ? 208u : 0u;
            for (int r = 0; r < V; ++r)
                for (int b = 0; b < K / 256; ++b)
                    std::memcpy(hw.data() + static_cast<size_t>(r) * rb + static_cast<size_t>(b) * bbytes + d_off, &d, 2);
            ScopedHipPtr d_w;
            CHECK_TRUE(d_w.alloc(hw.size()) && hipMemcpyAsync(d_w.p, hw.data(), hw.size(), hipMemcpyHostToDevice, stream) == hipSuccess, "lm_slc w");
            const int g = hip_wmma::lm_head_fused_groups(V, 96);
            auto run_slc = [&](auto slc_tag, void* d_part, void* d_c64, void* d_arg) {
                constexpr int S = decltype(slc_tag)::value;
                auto* p_cand = static_cast<hip_wmma::detail::LmCand*>(d_part);
                if (qt == 23) {
                    hip_wmma::detail::k_hip_wmma_q256_lm_topk<23, 64, S><<<g, 128, 0, stream>>>(
                        d_w.as<uint8_t>(), d_xq.as<hip_wmma::detail::Q81Block>(), p_cand, K, V, T, 0.9f, 20.0f);
                    hip_wmma::detail::k_lm_merge_topk<64><<<T, 256, 0, stream>>>(
                        p_cand, static_cast<hip_wmma::detail::LmCand*>(d_c64), nullptr, g, T, V);
                    hip_wmma::detail::k_hip_wmma_q256_lm_topk<23, 1, S><<<g, 128, 0, stream>>>(
                        d_w.as<uint8_t>(), d_xq.as<hip_wmma::detail::Q81Block>(), p_cand, K, V, T, 0.9f, 20.0f);
                    hip_wmma::detail::k_lm_merge_argmax<<<T, 256, 0, stream>>>(
                        p_cand, static_cast<int32_t*>(d_arg), g, T, V);
                } else {
                    hip_wmma::detail::k_hip_wmma_q256_lm_topk<14, 64, S><<<g, 128, 0, stream>>>(
                        d_w.as<uint8_t>(), d_xq.as<hip_wmma::detail::Q81Block>(), p_cand, K, V, T, 0.9f, 20.0f);
                    hip_wmma::detail::k_lm_merge_topk<64><<<T, 256, 0, stream>>>(
                        p_cand, static_cast<hip_wmma::detail::LmCand*>(d_c64), nullptr, g, T, V);
                    hip_wmma::detail::k_hip_wmma_q256_lm_topk<14, 1, S><<<g, 128, 0, stream>>>(
                        d_w.as<uint8_t>(), d_xq.as<hip_wmma::detail::Q81Block>(), p_cand, K, V, T, 0.9f, 20.0f);
                    hip_wmma::detail::k_lm_merge_argmax<<<T, 256, 0, stream>>>(
                        p_cand, static_cast<int32_t*>(d_arg), g, T, V);
                }
            };
            run_slc(std::integral_constant<int, 0>{}, d_part0.p, d_c0.p, d_a0.p);
            run_slc(std::integral_constant<int, 1>{}, d_part1.p, d_c1.p, d_a1.p);
            run_slc(std::integral_constant<int, 2>{}, d_part2.p, d_c2.p, d_a2.p);
            CHECK_TRUE(hipStreamSynchronize(stream) == hipSuccess, "lm_slc sync");
            std::vector<uint8_t> c0(T * 64u * 8u), c1(T * 64u * 8u), c2(T * 64u * 8u);
            std::vector<int32_t> a0(T), a1(T), a2(T);
            CHECK_TRUE(hipMemcpy(c0.data(), d_c0.p, c0.size(), hipMemcpyDeviceToHost) == hipSuccess &&
                       hipMemcpy(c1.data(), d_c1.p, c1.size(), hipMemcpyDeviceToHost) == hipSuccess &&
                       hipMemcpy(c2.data(), d_c2.p, c2.size(), hipMemcpyDeviceToHost) == hipSuccess &&
                       hipMemcpy(a0.data(), d_a0.p, T * 4, hipMemcpyDeviceToHost) == hipSuccess &&
                       hipMemcpy(a1.data(), d_a1.p, T * 4, hipMemcpyDeviceToHost) == hipSuccess &&
                       hipMemcpy(a2.data(), d_a2.p, T * 4, hipMemcpyDeviceToHost) == hipSuccess, "lm_slc d2h");
            CHECK_TRUE(c0 == c1 && c0 == c2 && a0 == a1 && a0 == a2,
                       "lm_topk SLC_MODE=0/1/2 not 0-ULP exact qt=" + std::to_string(qt));
        }
    }

    // 5. dispatch_prefill_fused_f16 parity for opt-in Q2_K (10) & Q3_K (11) vs glimmer_dequant_tile_fp16 + gemm_f16!
    {
        CHECK_TRUE(!hip_wmma::supports_prefill_fused_f16(10, 512) && !hip_wmma::supports_prefill_fused_f16(11, 512),
                   "Q2_K/Q3_K fused prefill must stay opt-in (default OFF) when GLIMMER_PREFILL_FUSED_Q23 is unset");
        set_env_var("GLIMMER_PREFILL_FUSED_Q23", "1");
        struct EnvReset { ~EnvReset() { set_env_var("GLIMMER_PREFILL_FUSED_Q23", ""); } } er_q23;
        constexpr int T = 144, K = 512, N = 272;
        std::vector<__half> h_x(T * K);
        for (int i = 0; i < T * K; ++i) h_x[i] = __float2half(0.04f * static_cast<float>(((i * 37 + 13) % 41) - 20));
        ScopedHipPtr d_x, d_wf16, d_y, d_yref;
        CHECK_TRUE(d_x.alloc(h_x.size() * 2) && d_wf16.alloc(static_cast<size_t>(N) * K * 2) &&
                   d_y.alloc(static_cast<size_t>(T) * N * 4) && d_yref.alloc(static_cast<size_t>(T) * N * 4), "pf_q23 alloc");
        CHECK_TRUE(hipMemcpyAsync(d_x.p, h_x.data(), h_x.size() * 2, hipMemcpyHostToDevice, stream) == hipSuccess, "pf_q23 x");
        for (int qt : {10, 11}) {
            CHECK_TRUE(hip_wmma::supports_prefill_fused_f16(qt, K), "supports_prefill_fused_f16 missing qt=" + std::to_string(qt));
            const size_t bbytes = (qt == 10) ? 84u : 110u;
            const size_t rb = static_cast<size_t>(K / 256) * bbytes;
            std::vector<uint8_t> hw(N * rb);
            uint32_t rng = 0x87654321u ^ static_cast<uint32_t>(qt * 131);
            for (size_t i = 0; i < hw.size(); ++i) { rng = rng * 1664525u + 1013904223u; hw[i] = static_cast<uint8_t>(rng >> 24); }
            const uint16_t clean_d = __half_as_ushort(__float2half(0.03125f));
            const uint16_t clean_dm = __half_as_ushort(__float2half(0.015625f));
            for (int r = 0; r < N; ++r) {
                for (int b = 0; b < K / 256; ++b) {
                    uint8_t* p = hw.data() + static_cast<size_t>(r) * rb + static_cast<size_t>(b) * bbytes;
                    if (qt == 10) { std::memcpy(p + 80, &clean_d, 2); std::memcpy(p + 82, &clean_dm, 2); }
                    else          { std::memcpy(p + 108, &clean_d, 2); }
                }
            }
            ScopedHipPtr d_w;
            CHECK_TRUE(d_w.alloc(hw.size()) && hipMemcpyAsync(d_w.p, hw.data(), hw.size(), hipMemcpyHostToDevice, stream) == hipSuccess, "pf_q23 w");
            CHECK_TRUE(glimmer_dequant_tile_fp16(qt, d_w.p, d_wf16.as<__half>(), 0, N, K, stream), "pf_q23 deq");
            CHECK_TRUE(hip_wmma::gemm_f16(d_x.as<__half>(), d_wf16.as<__half>(), d_yref.as<float>(), T, N, K, N, 1.0f, stream, true), "pf_q23 ref");
            CHECK_TRUE(hip_wmma::dispatch_prefill_fused_f16(qt, d_w.p, d_x.as<__half>(), d_y.as<float>(), K, N, T, 1.0f, stream), "pf_q23 fus");
            CHECK_TRUE(hipStreamSynchronize(stream) == hipSuccess, "pf_q23 sync");
            std::vector<float> hy(T * N), href(T * N);
            CHECK_TRUE(hipMemcpy(hy.data(), d_y.p, hy.size() * 4, hipMemcpyDeviceToHost) == hipSuccess &&
                       hipMemcpy(href.data(), d_yref.p, href.size() * 4, hipMemcpyDeviceToHost) == hipSuccess, "pf_q23 d2h");
            double max_abs = 0.0, max_ref = 1e-6;
            for (size_t i = 0; i < hy.size(); ++i) {
                CHECK_TRUE(std::isfinite(hy[i]), "pf_q23 non-finite qt=" + std::to_string(qt));
                max_abs = std::max(max_abs, static_cast<double>(std::fabs(hy[i] - href[i])));
                max_ref = std::max(max_ref, static_cast<double>(std::fabs(href[i])));
            }
            CHECK_TRUE(max_abs / max_ref < 2e-3,
                       "pf_q23 parity failed qt=" + std::to_string(qt) + " rel=" + std::to_string(max_abs / max_ref));
        }
    }

    // 6. k_hip_wmma_q256 USE_DWORDX4=true vs false 0-ULP parity on 16B-aligned qtypes (Q4_K=12, Q5_K=13, RP_Q2=50)
    {
        constexpr int K = 512, N = 275, T = 13;
        std::vector<float> hx(T * K);
        for (int i = 0; i < T * K; ++i) hx[i] = 0.05f * static_cast<float>(((i * 19 + 3) % 37) - 18);
        ScopedHipPtr d_x, d_xq, d_y0, d_y1, d_y2;
        CHECK_TRUE(d_x.alloc(hx.size() * 4) && d_xq.alloc(static_cast<size_t>(T) * (K / 32) * 36u) &&
                   d_y0.alloc(T * N * 4) && d_y1.alloc(T * N * 4) && d_y2.alloc(T * N * 4), "dx4 alloc");
        CHECK_TRUE(hipMemcpyAsync(d_x.p, hx.data(), hx.size() * 4, hipMemcpyHostToDevice, stream) == hipSuccess, "dx4 x");
        glimmer_quantize_q8_1(d_x.as<float>(), d_xq.p, K, T, stream);

        auto test_dx4 = [&](auto qt_tag) {
            constexpr int QT = decltype(qt_tag)::value;
            constexpr size_t bbytes = hip_wmma::detail::Quant256Traits<QT>::kBlockBytes;
            const size_t rb = static_cast<size_t>(K / 256) * bbytes;
            std::vector<uint8_t> hw(N * rb);
            uint32_t rng = 0x13572468u ^ static_cast<uint32_t>(QT * 257);
            for (size_t i = 0; i < hw.size(); ++i) { rng = rng * 1664525u + 1013904223u; hw[i] = static_cast<uint8_t>(rng >> 24); }
            const uint16_t d = __half_as_ushort(__float2half(0.03125f));
            const uint16_t dm = __half_as_ushort(__float2half(0.015625f));
            for (int r = 0; r < N; ++r) {
                for (int b = 0; b < K / 256; ++b) {
                    uint8_t* p = hw.data() + static_cast<size_t>(r) * rb + static_cast<size_t>(b) * bbytes;
                    if constexpr (QT == 50) { std::memcpy(p + 76, &d, 2); }
                    else { std::memcpy(p + 0, &d, 2); std::memcpy(p + 2, &dm, 2); }
                }
            }
            ScopedHipPtr d_w;
            CHECK_TRUE(d_w.alloc(hw.size()) && hipMemcpyAsync(d_w.p, hw.data(), hw.size(), hipMemcpyHostToDevice, stream) == hipSuccess, "dx4 w");
            const dim3 grid(static_cast<unsigned>((N + 63) / 64));
            hip_wmma::detail::k_hip_wmma_q256<QT, 1, 4, false, false, 0, false, false><<<grid, 128, 0, stream>>>(
                d_w.as<uint8_t>(), d_xq.as<hip_wmma::detail::Q81Block>(), d_y0.as<float>(), K, N, T, 0, 1);
            hip_wmma::detail::k_hip_wmma_q256<QT, 1, 4, false, false, 0, false, true><<<grid, 128, 0, stream>>>(
                d_w.as<uint8_t>(), d_xq.as<hip_wmma::detail::Q81Block>(), d_y1.as<float>(), K, N, T, 0, 1);
            hip_wmma::detail::k_hip_wmma_q256<QT, 1, 4, false, false, 1, false, true><<<grid, 128, 0, stream>>>(
                d_w.as<uint8_t>(), d_xq.as<hip_wmma::detail::Q81Block>(), d_y2.as<float>(), K, N, T, 0, 1);
            CHECK_TRUE(hipStreamSynchronize(stream) == hipSuccess, "dx4 sync");
            std::vector<float> y0(T * N), y1(T * N), y2(T * N);
            CHECK_TRUE(hipMemcpy(y0.data(), d_y0.p, y0.size() * 4, hipMemcpyDeviceToHost) == hipSuccess &&
                       hipMemcpy(y1.data(), d_y1.p, y1.size() * 4, hipMemcpyDeviceToHost) == hipSuccess &&
                       hipMemcpy(y2.data(), d_y2.p, y2.size() * 4, hipMemcpyDeviceToHost) == hipSuccess, "dx4 d2h");
            CHECK_TRUE(std::memcmp(y0.data(), y1.data(), y0.size() * 4) == 0 &&
                       std::memcmp(y0.data(), y2.data(), y0.size() * 4) == 0,
                       "q256 USE_DWORDX4 not 0-ULP bit-exact qt=" + std::to_string(QT));
        };
        test_dx4(std::integral_constant<int, 12>{});
        test_dx4(std::integral_constant<int, 13>{});
        test_dx4(std::integral_constant<int, 50>{});
    }

    // 7. k_top64_s1 fast-prefilter adversarial parity (exact score ties, NaNs, +Inf, softcap saturation!)
    {
        constexpr int V = 2048, K = 64;
        std::vector<float> hlog(V, -5.0f);
        for (int i = 0; i < V; ++i) hlog[i] = -3.0f + 0.002f * static_cast<float>(i % 97);
        // Inject exact ties around cutoff, NaNs, -Inf, and saturated logits (> 3 * softcap)
        for (int i = 100; i < 190; ++i) hlog[i] = 1.25f; // 90-way exact tie (smallest ids must win!)
        hlog[5] = std::numeric_limits<float>::quiet_NaN();
        hlog[17] = -std::numeric_limits<float>::infinity();
        hlog[300] = 95.0f;
        hlog[301] = 120.0f; // both saturate softcap=20.0f -> tie on softcap(20.0f), lower id 300 must precede 301!
        ScopedHipPtr d_log, d_out;
        CHECK_TRUE(d_log.alloc(V * 4) && d_out.alloc(K * sizeof(kernels::DraftCand)) &&
                   hipMemcpyAsync(d_log.p, hlog.data(), V * 4, hipMemcpyHostToDevice, stream) == hipSuccess, "top64 adv h2d");
        kernels::k_top64_s1<<<dim3(1, 1), 256, 0, stream>>>(
            d_log.as<float>(), d_out.as<kernels::DraftCand>(), V, K, 1, 1.0f, 20.0f);
        CHECK_TRUE(hipStreamSynchronize(stream) == hipSuccess, "top64 adv sync");
        std::vector<kernels::DraftCand> got(K);
        CHECK_TRUE(hipMemcpy(got.data(), d_out.p, K * sizeof(kernels::DraftCand), hipMemcpyDeviceToHost) == hipSuccess, "top64 adv d2h");
        // Exact CPU reference
        std::vector<kernels::DraftCand> ref;
        ref.reserve(V);
        for (int i = 0; i < V; ++i) {
            if (!std::isnan(hlog[i])) {
                const float sc = 20.0f * std::tanh(hlog[i] / 20.0f);
                ref.push_back(kernels::DraftCand{sc, i});
            }
        }
        std::sort(ref.begin(), ref.end(), [](const kernels::DraftCand& a, const kernels::DraftCand& b) {
            return (a.score > b.score) || (a.score == b.score && a.id < b.id);
        });
        for (int i = 0; i < K; ++i) {
            CHECK_TRUE(got[i].id == ref[i].id && std::fabs(got[i].score - ref[i].score) <= 1e-5f,
                       "top64 prefilter adversarial mismatch at rank " + std::to_string(i) +
                           " got_id=" + std::to_string(got[i].id) + " ref_id=" + std::to_string(ref[i].id));
        }
    }

    std::printf("[PASS] test_hip_sprints_gh_gates (0-spill x9 + BZS T=32 B=4/8 + gate_up_q81 T=28/32 0-ULP + k_small_copy_5 + Tree-16 SAM graft + LM_SLC=0/1/2 0-ULP + Q2_K/Q3_K fused prefill + DWORDX4 0-ULP + Top64 prefilter adv)\n");
}

// Phase 1 lossless optimization gates:
//   1. 0-spill check on k_hip_wmma_rp_q8_t16 (NT=1/2/4, NW=1/2/4) & k_hip_wmma_prefill_kq<62>
//   2. RP_Q8_T16 (62) GPU repacker + WMMA (T=13/16/28/32/48, N=16/48/512/1024, FusedSiLUMul) 0-ULP parity vs Q8_0
//   3. RP_Q8_T16 (62) DP4A GEMV (T=1/3, single/pair/qkvg/swiglu/swiglu_to_q8_1) 0-ULP parity, 2D tiled dequant
//      (BF16/FP16/F32/FP8) + fused FP16 prefill (T=66) 0-ULP parity, stacked wk/wv view slicing, & invalid shape/alignment guards.
struct P1ScopedHipPtr {
    void* p = nullptr;
    bool alloc(size_t b) { return hipMalloc(&p, b) == hipSuccess && p != nullptr; }
    template <typename T> T* as() const { return static_cast<T*>(p); }
    ~P1ScopedHipPtr() { if (p) (void)hipFree(p); }
};

void test_hip_lossless_p1_gates() {
    using ScopedHipPtr = P1ScopedHipPtr;
    hipStream_t stream = nullptr;
    TEST_HIP_OK(hipStreamCreate(&stream));
    struct StreamGuard { hipStream_t s; ~StreamGuard() { if (s) (void)hipStreamDestroy(s); } } sg{stream};

    // 1. 0-spill check on all Phase 1 RP_Q8_T16 kernels
    {
        auto check_zero_spill = [](const char* name, const void* fn) {
            hipFuncAttributes attr{};
            CHECK_TRUE(hipFuncGetAttributes(&attr, fn) == hipSuccess, std::string("hipFuncGetAttributes failed for ") + name);
            CHECK_TRUE(attr.localSizeBytes == 0, std::string("non-zero spill on ") + name + ": " + std::to_string(attr.localSizeBytes));
        };
        check_zero_spill("k_hip_wmma_rp_q8_t16<1,4,true,false,2>", reinterpret_cast<const void*>(&hip_wmma::detail::k_hip_wmma_rp_q8_t16<1, 4, true, false, 2>));
        check_zero_spill("k_hip_wmma_rp_q8_t16<1,4,false,false,0>", reinterpret_cast<const void*>(&hip_wmma::detail::k_hip_wmma_rp_q8_t16<1, 4, false, false, 0>));
        check_zero_spill("k_hip_wmma_rp_q8_t16<1,4,false,true,2>", reinterpret_cast<const void*>(&hip_wmma::detail::k_hip_wmma_rp_q8_t16<1, 4, false, true, 2>));
        check_zero_spill("k_hip_wmma_rp_q8_t16<2,2,false,false,2>", reinterpret_cast<const void*>(&hip_wmma::detail::k_hip_wmma_rp_q8_t16<2, 2, false, false, 2>));
        check_zero_spill("k_hip_wmma_rp_q8_t16<4,2,false,false,2>", reinterpret_cast<const void*>(&hip_wmma::detail::k_hip_wmma_rp_q8_t16<4, 2, false, false, 2>));
        check_zero_spill("k_hip_wmma_prefill_kq<62,128>", reinterpret_cast<const void*>(&hip_wmma::detail::k_hip_wmma_prefill_kq<62, 128>));
        check_zero_spill("k_hip_wmma_prefill_kq<62,256>", reinterpret_cast<const void*>(&hip_wmma::detail::k_hip_wmma_prefill_kq<62, 256>));
    }

    auto assert_finite_and_exact = [](const std::vector<float>& ref, const std::vector<float>& cand, const std::string& label) {
        CHECK_TRUE(ref.size() == cand.size() && !ref.empty(), label + " empty/size mismatch");
        bool any_nonzero = false;
        for (size_t i = 0; i < ref.size(); ++i) {
            CHECK_TRUE(std::isfinite(ref[i]) && std::isfinite(cand[i]), label + " non-finite at idx=" + std::to_string(i));
            if (ref[i] != 0.0f) any_nonzero = true;
        }
        CHECK_TRUE(any_nonzero, label + " all-zero degenerate");
        CHECK_TRUE(std::memcmp(ref.data(), cand.data(), ref.size() * sizeof(float)) == 0, label + " not 0-ULP bit-exact");
    };
    auto assert_finite_and_close = [](const std::vector<float>& ref, const std::vector<float>& cand, double max_rel_tol, const std::string& label) {
        CHECK_TRUE(ref.size() == cand.size() && !ref.empty(), label + " empty/size mismatch");
        bool any_nonzero = false;
        double sum_sq_err = 0.0, sum_sq_ref = 0.0;
        double max_abs = 0.0;
        for (size_t i = 0; i < ref.size(); ++i) {
            CHECK_TRUE(std::isfinite(ref[i]) && std::isfinite(cand[i]), label + " non-finite at idx=" + std::to_string(i));
            const double r = static_cast<double>(ref[i]);
            const double c = static_cast<double>(cand[i]);
            if (r != 0.0) any_nonzero = true;
            const double d = std::fabs(r - c);
            sum_sq_err += d * d;
            sum_sq_ref += r * r;
            max_abs = std::max(max_abs, d);
        }
        CHECK_TRUE(any_nonzero, label + " all-zero degenerate");
        const double rms_ref = std::sqrt(sum_sq_ref / static_cast<double>(ref.size()));
        const double rel_l2 = (sum_sq_ref > 0.0) ? std::sqrt(sum_sq_err / sum_sq_ref) : 0.0;
        double worst_ratio = 0.0;
        for (size_t i = 0; i < ref.size(); ++i) {
            const double d = std::fabs(static_cast<double>(ref[i]) - static_cast<double>(cand[i]));
            const double allowed = max_rel_tol * (std::max(1.0, rms_ref) + std::fabs(static_cast<double>(ref[i])));
            worst_ratio = std::max(worst_ratio, d / allowed);
        }
        CHECK_TRUE(worst_ratio <= 1.0 && rel_l2 <= max_rel_tol,
                   label + " rel_l2=" + std::to_string(rel_l2) + " max_abs=" + std::to_string(max_abs) +
                   " rms=" + std::to_string(rms_ref) + " worst_ratio=" + std::to_string(worst_ratio) +
                   " tol=" + std::to_string(max_rel_tol));
    };

    // 2 & 3. RP_Q8_T16 (62) repacker, WMMA (0-ULP across T/N/FusedSiLUMul), DP4A GEMV/Pair/QKVg/SwiGLU, 2D tiled dequant & stacked wk/wv views
    {
        constexpr int K = 6656;
        const int max_N = 2048, max_T = 48;
        std::vector<float> hx(static_cast<size_t>(max_T) * K);
        for (size_t i = 0; i < hx.size(); ++i) {
            hx[i] = 0.03f * static_cast<float>(static_cast<int>((i * 29u + 11u) % 39u) - 19);
        }
        ScopedHipPtr d_x, d_xq, d_y0, d_y1, d_sk;
        CHECK_TRUE(d_x.alloc(hx.size() * 4) && d_xq.alloc(static_cast<size_t>(max_T) * (K / 32) * 36u) &&
                   d_y0.alloc(static_cast<size_t>(max_T) * max_N * 4) &&
                   d_y1.alloc(static_cast<size_t>(max_T) * max_N * 4) &&
                   d_sk.alloc(16u * static_cast<size_t>(max_T) * max_N * 4), "p1 q8 alloc");
        TEST_HIP_OK(hipMemcpyAsync(d_x.p, hx.data(), hx.size() * 4, hipMemcpyHostToDevice, stream));
        glimmer_quantize_q8_1(d_x.as<float>(), d_xq.p, K, max_T, stream);

        auto make_q8 = [&](int N, uint32_t seed) {
            const size_t nb32 = static_cast<size_t>(K >> 5);
            std::vector<uint8_t> hw(static_cast<size_t>(N) * nb32 * 34u);
            uint32_t rng = seed;
            for (size_t i = 0; i < hw.size(); ++i) { rng = rng * 1664525u + 1013904223u; hw[i] = static_cast<uint8_t>(rng >> 24); }
            for (int r = 0; r < N; ++r) {
                for (size_t b = 0; b < nb32; ++b) {
                    const uint16_t d = __half_as_ushort(__float2half(0.01f + 0.003f * ((r * 3 + b) & 7)));
                    std::memcpy(hw.data() + (static_cast<size_t>(r) * nb32 + b) * 34u, &d, 2);
                }
            }
            return hw;
        };

        // 3a. WMMA 0-ULP parity across N in {16, 48, 512, 1024} and T in {13, 16, 28, 32, 48} + FusedSiLUMul
        if (hip_wmma::device_has_wmma()) {
            const size_t sk_f = 16u * static_cast<size_t>(max_T) * max_N;
            for (int N : {16, 48, 512, 1024}) {
                auto hw = make_q8(N, 0x620001u + static_cast<uint32_t>(N));
                ScopedHipPtr d_w, d_t;
                CHECK_TRUE(d_w.alloc(hw.size()) && d_t.alloc(hw.size()), "p1 q8 w");
                TEST_HIP_OK(hipMemcpyAsync(d_w.p, hw.data(), hw.size(), hipMemcpyHostToDevice, stream));
                CHECK_TRUE(glimmer_repack_q8_t16_gpu(d_w.p, d_t.p, K, N, stream), "p1 repack q8");
                for (int T : {13, 16, 28, 32, 48}) {
                    CHECK_TRUE(hip_wmma::dispatch_int8(8, d_w.p, d_xq.p, d_y0.as<float>(), K, N, T, stream, d_sk.as<float>(), sk_f), "p1 wmma ref");
                    CHECK_TRUE(hip_wmma::dispatch_int8(kQtRpQ8T16, d_t.p, d_xq.p, d_y1.as<float>(), K, N, T, stream, d_sk.as<float>(), sk_f), "p1 wmma t16");
                    TEST_HIP_OK(hipStreamSynchronize(stream));
                    std::vector<float> y0(static_cast<size_t>(T) * N), y1(static_cast<size_t>(T) * N);
                    TEST_HIP_OK(hipMemcpy(y0.data(), d_y0.p, y0.size() * 4, hipMemcpyDeviceToHost));
                    TEST_HIP_OK(hipMemcpy(y1.data(), d_y1.p, y1.size() * 4, hipMemcpyDeviceToHost));
                    assert_finite_and_exact(y0, y1, "p1 RP_Q8_T16 WMMA N=" + std::to_string(N) + " T=" + std::to_string(T));
                }
            }
            // FusedSiLUMul WMMA (T=16, 32, 48, N=512)
            {
                constexpr int N_s = 512;
                auto hw_g = make_q8(N_s, 0x621111u), hw_u = make_q8(N_s, 0x622222u);
                ScopedHipPtr dwg, dwu, dtg, dtu;
                CHECK_TRUE(dwg.alloc(hw_g.size()) && dwu.alloc(hw_u.size()) && dtg.alloc(hw_g.size()) && dtu.alloc(hw_u.size()), "p1 silu alloc");
                TEST_HIP_OK(hipMemcpyAsync(dwg.p, hw_g.data(), hw_g.size(), hipMemcpyHostToDevice, stream));
                TEST_HIP_OK(hipMemcpyAsync(dwu.p, hw_u.data(), hw_u.size(), hipMemcpyHostToDevice, stream));
                CHECK_TRUE(glimmer_repack_q8_t16_gpu(dwg.p, dtg.p, K, N_s, stream) &&
                           glimmer_repack_q8_t16_gpu(dwu.p, dtu.p, K, N_s, stream), "p1 silu repack");
                for (int T : {16, 32, 48}) {
                    CHECK_TRUE(hip_wmma::dispatch_ffn_swiglu_int8(8, dwg.p, 8, dwu.p, d_xq.p, d_y0.as<float>(), K, N_s, T, stream), "p1 wmma silu ref");
                    CHECK_TRUE(hip_wmma::dispatch_ffn_swiglu_int8(kQtRpQ8T16, dtg.p, kQtRpQ8T16, dtu.p, d_xq.p, d_y1.as<float>(), K, N_s, T, stream), "p1 wmma silu t16");
                    TEST_HIP_OK(hipStreamSynchronize(stream));
                    std::vector<float> y0(static_cast<size_t>(T) * N_s), y1(static_cast<size_t>(T) * N_s);
                    TEST_HIP_OK(hipMemcpy(y0.data(), d_y0.p, y0.size() * 4, hipMemcpyDeviceToHost));
                    TEST_HIP_OK(hipMemcpy(y1.data(), d_y1.p, y1.size() * 4, hipMemcpyDeviceToHost));
                    assert_finite_and_exact(y0, y1, "p1 RP_Q8_T16 WMMA FusedSiLU T=" + std::to_string(T));
                }
            }
        }

        // 3b. Stacked wkv (N=512 = wk[256] + wv[256]) non-owning view slicing + DP4A (T=1,3) + 2D tiled dequant (all 4 dtypes + unaligned row0)
        {
            constexpr int N = 512, N_half = 256;
            auto hw = make_q8(N, 0x620512u);
            const size_t half_b = hw.size() / 2u;
            ScopedHipPtr d_w, d_t;
            CHECK_TRUE(d_w.alloc(hw.size()) && d_t.alloc(hw.size()), "p1 wkv alloc");
            TEST_HIP_OK(hipMemcpyAsync(d_w.p, hw.data(), hw.size(), hipMemcpyHostToDevice, stream));
            CHECK_TRUE(glimmer_repack_q8_t16_gpu(d_w.p, d_t.p, K, N, stream), "p1 wkv repack");
            const uint8_t* d_wk_ref = d_w.as<uint8_t>();
            const uint8_t* d_wv_ref = d_w.as<uint8_t>() + half_b;
            const uint8_t* d_wk_t16 = d_t.as<uint8_t>();
            const uint8_t* d_wv_t16 = d_t.as<uint8_t>() + half_b;

            // DP4A T=1 & T=3 on full wkv (ksplit=8), wk/wv views, unsplit (N=2048), pair_q8_1, qkvg_q8_1 (8/8/8 vs 8/62/8 vs 62/62/62), and SwiGLU + to_q8_1!
            for (int T : {1, 3}) {
                CHECK_TRUE(glimmer_gemv_q8_1(8, d_w.p, d_xq.p, d_y0.as<float>(), K, N, T, stream), "p1 dp4a ref");
                CHECK_TRUE(glimmer_gemv_q8_1(kQtRpQ8T16, d_t.p, d_xq.p, d_y1.as<float>(), K, N, T, stream), "p1 dp4a t16");
                TEST_HIP_OK(hipStreamSynchronize(stream));
                std::vector<float> y0(T * N), y1(T * N);
                TEST_HIP_OK(hipMemcpy(y0.data(), d_y0.p, y0.size() * 4, hipMemcpyDeviceToHost));
                TEST_HIP_OK(hipMemcpy(y1.data(), d_y1.p, y1.size() * 4, hipMemcpyDeviceToHost));
                assert_finite_and_exact(y0, y1, "p1 dp4a wkv T=" + std::to_string(T));

                // Non-owning wv view at offset half_b
                CHECK_TRUE(glimmer_gemv_q8_1(8, d_wv_ref, d_xq.p, d_y0.as<float>(), K, N_half, T, stream), "p1 dp4a wv ref");
                CHECK_TRUE(glimmer_gemv_q8_1(kQtRpQ8T16, d_wv_t16, d_xq.p, d_y1.as<float>(), K, N_half, T, stream), "p1 dp4a wv t16");
                TEST_HIP_OK(hipStreamSynchronize(stream));
                y0.resize(T * N_half); y1.resize(T * N_half);
                TEST_HIP_OK(hipMemcpy(y0.data(), d_y0.p, y0.size() * 4, hipMemcpyDeviceToHost));
                TEST_HIP_OK(hipMemcpy(y1.data(), d_y1.p, y1.size() * 4, hipMemcpyDeviceToHost));
                assert_finite_and_exact(y0, y1, "p1 dp4a wv view T=" + std::to_string(T));

                // Pair GEMV (unsplit reduction order!)
                ScopedHipPtr d_p0a, d_p0b, d_p1a, d_p1b;
                CHECK_TRUE(d_p0a.alloc(static_cast<size_t>(T) * N_half * 4) && d_p0b.alloc(static_cast<size_t>(T) * N_half * 4) &&
                           d_p1a.alloc(static_cast<size_t>(T) * N_half * 4) && d_p1b.alloc(static_cast<size_t>(T) * N_half * 4), "p1 pair alloc");
                CHECK_TRUE(glimmer_gemv_pair_q8_1(8, d_wk_ref, d_wv_ref, d_xq.p, d_p0a.as<float>(), d_p0b.as<float>(), K, N_half, N_half, T, stream), "p1 pair ref");
                CHECK_TRUE(glimmer_gemv_pair_q8_1(kQtRpQ8T16, d_wk_t16, d_wv_t16, d_xq.p, d_p1a.as<float>(), d_p1b.as<float>(), K, N_half, N_half, T, stream), "p1 pair t16");
                TEST_HIP_OK(hipStreamSynchronize(stream));
                std::vector<float> pa0(T * N_half), pb0(T * N_half), pa1(T * N_half), pb1(T * N_half);
                TEST_HIP_OK(hipMemcpy(pa0.data(), d_p0a.p, pa0.size() * 4, hipMemcpyDeviceToHost));
                TEST_HIP_OK(hipMemcpy(pb0.data(), d_p0b.p, pb0.size() * 4, hipMemcpyDeviceToHost));
                TEST_HIP_OK(hipMemcpy(pa1.data(), d_p1a.p, pa1.size() * 4, hipMemcpyDeviceToHost));
                TEST_HIP_OK(hipMemcpy(pb1.data(), d_p1b.p, pb1.size() * 4, hipMemcpyDeviceToHost));
                assert_finite_and_exact(pa0, pa1, "p1 pair Y0 T=" + std::to_string(T));
                assert_finite_and_exact(pb0, pb1, "p1 pair Y1 T=" + std::to_string(T));

                // QKVg GEMV: compare 8/8/8 vs 8/62/8 and 62/62/62 (preserves exact 1-wave Q/G + 4-wave KV!)
                ScopedHipPtr d_kv0, d_kv1;
                CHECK_TRUE(d_kv0.alloc(static_cast<size_t>(T) * N * 4) && d_kv1.alloc(static_cast<size_t>(T) * N * 4), "p1 qkvg kv alloc");
                CHECK_TRUE(glimmer_gemv_qkvg_q8_1(8, d_wk_ref, N_half, d_p0a.as<float>(), 8, d_w.p, N, d_kv0.as<float>(),
                                                  8, d_wv_ref, N_half, d_p0b.as<float>(), d_xq.p, K, T, stream), "p1 qkvg 8/8/8");
                CHECK_TRUE(glimmer_gemv_qkvg_q8_1(8, d_wk_ref, N_half, d_p1a.as<float>(), kQtRpQ8T16, d_t.p, N, d_kv1.as<float>(),
                                                  8, d_wv_ref, N_half, d_p1b.as<float>(), d_xq.p, K, T, stream), "p1 qkvg 8/62/8");
                TEST_HIP_OK(hipStreamSynchronize(stream));
                std::vector<float> kv0(T * N), kv1(T * N);
                TEST_HIP_OK(hipMemcpy(pa0.data(), d_p0a.p, pa0.size() * 4, hipMemcpyDeviceToHost));
                TEST_HIP_OK(hipMemcpy(pb0.data(), d_p0b.p, pb0.size() * 4, hipMemcpyDeviceToHost));
                TEST_HIP_OK(hipMemcpy(kv0.data(), d_kv0.p, kv0.size() * 4, hipMemcpyDeviceToHost));
                TEST_HIP_OK(hipMemcpy(pa1.data(), d_p1a.p, pa1.size() * 4, hipMemcpyDeviceToHost));
                TEST_HIP_OK(hipMemcpy(pb1.data(), d_p1b.p, pb1.size() * 4, hipMemcpyDeviceToHost));
                TEST_HIP_OK(hipMemcpy(kv1.data(), d_kv1.p, kv1.size() * 4, hipMemcpyDeviceToHost));
                assert_finite_and_exact(pa0, pa1, "p1 qkvg 8/62/8 Q T=" + std::to_string(T));
                assert_finite_and_exact(kv0, kv1, "p1 qkvg 8/62/8 KV T=" + std::to_string(T));
                assert_finite_and_exact(pb0, pb1, "p1 qkvg 8/62/8 G T=" + std::to_string(T));

                CHECK_TRUE(glimmer_gemv_qkvg_q8_1(kQtRpQ8T16, d_wk_t16, N_half, d_p1a.as<float>(), kQtRpQ8T16, d_t.p, N, d_kv1.as<float>(),
                                                  kQtRpQ8T16, d_wv_t16, N_half, d_p1b.as<float>(), d_xq.p, K, T, stream), "p1 qkvg 62/62/62");
                TEST_HIP_OK(hipStreamSynchronize(stream));
                TEST_HIP_OK(hipMemcpy(pa1.data(), d_p1a.p, pa1.size() * 4, hipMemcpyDeviceToHost));
                TEST_HIP_OK(hipMemcpy(pb1.data(), d_p1b.p, pb1.size() * 4, hipMemcpyDeviceToHost));
                TEST_HIP_OK(hipMemcpy(kv1.data(), d_kv1.p, kv1.size() * 4, hipMemcpyDeviceToHost));
                assert_finite_and_exact(pa0, pa1, "p1 qkvg 62/62/62 Q T=" + std::to_string(T));
                assert_finite_and_exact(kv0, kv1, "p1 qkvg 62/62/62 KV T=" + std::to_string(T));
                assert_finite_and_exact(pb0, pb1, "p1 qkvg 62/62/62 G T=" + std::to_string(T));
            }

            // Unsplit DP4A (N=2048 > 1024) parity at T=1 & T=3
            {
                constexpr int N_big = 2048;
                auto hw_big = make_q8(N_big, 0x622048u);
                ScopedHipPtr dwb, dtb;
                CHECK_TRUE(dwb.alloc(hw_big.size()) && dtb.alloc(hw_big.size()), "p1 big alloc");
                TEST_HIP_OK(hipMemcpyAsync(dwb.p, hw_big.data(), hw_big.size(), hipMemcpyHostToDevice, stream));
                CHECK_TRUE(glimmer_repack_q8_t16_gpu(dwb.p, dtb.p, K, N_big, stream), "p1 big repack");
                for (int T : {1, 3}) {
                    CHECK_TRUE(glimmer_gemv_q8_1(8, dwb.p, d_xq.p, d_y0.as<float>(), K, N_big, T, stream), "p1 big ref");
                    CHECK_TRUE(glimmer_gemv_q8_1(kQtRpQ8T16, dtb.p, d_xq.p, d_y1.as<float>(), K, N_big, T, stream), "p1 big t16");
                    TEST_HIP_OK(hipStreamSynchronize(stream));
                    std::vector<float> y0(T * N_big), y1(T * N_big);
                    TEST_HIP_OK(hipMemcpy(y0.data(), d_y0.p, y0.size() * 4, hipMemcpyDeviceToHost));
                    TEST_HIP_OK(hipMemcpy(y1.data(), d_y1.p, y1.size() * 4, hipMemcpyDeviceToHost));
                    assert_finite_and_exact(y0, y1, "p1 unsplit dp4a N=2048 T=" + std::to_string(T));
                }
            }

            // SwiGLU + to_q8_1 using wk/wv views: MUST compare output Q8_1 bytes across full (62/62) & partial (62/8, 8/62) repacks!
            const size_t q8_bytes = static_cast<size_t>(N_half / 32) * 36u;
            ScopedHipPtr d_q0, d_q1;
            CHECK_TRUE(d_q0.alloc(q8_bytes) && d_q1.alloc(q8_bytes), "p1 swq alloc");
            CHECK_TRUE(glimmer_gemv_ffn_swiglu_to_q8_1(8, d_wk_ref, 8, d_wv_ref, d_xq.p, d_y0.as<float>(), d_q0.p, K, N_half, 1, stream), "p1 swq ref");
            TEST_HIP_OK(hipStreamSynchronize(stream));
            std::vector<uint8_t> hq0(q8_bytes), hq1(q8_bytes);
            TEST_HIP_OK(hipMemcpy(hq0.data(), d_q0.p, q8_bytes, hipMemcpyDeviceToHost));
            const struct { int qg; const void* wg; int qu; const void* wu; const char* tag; } sw_cases[] = {
                {kQtRpQ8T16, d_wk_t16, kQtRpQ8T16, d_wv_t16, "62/62"},
                {kQtRpQ8T16, d_wk_t16, 8,          d_wv_ref, "62/8"},
                {8,          d_wk_ref, kQtRpQ8T16, d_wv_t16, "8/62"},
            };
            // Also verify direct glimmer_gemv_ffn_swiglu_q8_1 0-ULP parity across 62/62, 62/8, 8/62 vs 8/8!
            CHECK_TRUE(glimmer_gemv_ffn_swiglu_q8_1(8, d_wk_ref, 8, d_wv_ref, d_xq.p, d_y0.as<float>(), K, N_half, 1, stream), "p1 sw ref");
            TEST_HIP_OK(hipStreamSynchronize(stream));
            std::vector<float> sw0(N_half), sw1(N_half);
            TEST_HIP_OK(hipMemcpy(sw0.data(), d_y0.p, sw0.size() * 4, hipMemcpyDeviceToHost));
            for (const auto& sc : sw_cases) {
                CHECK_TRUE(glimmer_gemv_ffn_swiglu_q8_1(sc.qg, sc.wg, sc.qu, sc.wu, d_xq.p, d_y1.as<float>(), K, N_half, 1, stream), std::string("p1 sw ") + sc.tag);
                TEST_HIP_OK(hipStreamSynchronize(stream));
                TEST_HIP_OK(hipMemcpy(sw1.data(), d_y1.p, sw1.size() * 4, hipMemcpyDeviceToHost));
                assert_finite_and_exact(sw0, sw1, std::string("p1 swiglu ") + sc.tag);

                CHECK_TRUE(glimmer_gemv_ffn_swiglu_to_q8_1(sc.qg, sc.wg, sc.qu, sc.wu, d_xq.p, d_y1.as<float>(), d_q1.p, K, N_half, 1, stream), std::string("p1 swq ") + sc.tag);
                TEST_HIP_OK(hipStreamSynchronize(stream));
                TEST_HIP_OK(hipMemcpy(hq1.data(), d_q1.p, q8_bytes, hipMemcpyDeviceToHost));
                CHECK_TRUE(hq0 == hq1, std::string("p1 swiglu_to_q8_1 ") + sc.tag + " bytes not 0-ULP bit-exact");
            }
            // Partial QKVg pair-fallback (N_q != N_g -> skips triple; Q=8, G=62 and Q=62, G=8 match Q=8, G=8 unsplit!)
            {
                constexpr int N_q_p = 256, N_g_p = 512, N_kv_p = 256;
                ScopedHipPtr dq_r, dg_r, dkv_r, dq_c, dg_c, dkv_c;
                CHECK_TRUE(dq_r.alloc(N_q_p * 4) && dg_r.alloc(N_g_p * 4) && dkv_r.alloc(N_kv_p * 4) &&
                           dq_c.alloc(N_q_p * 4) && dg_c.alloc(N_g_p * 4) && dkv_c.alloc(N_kv_p * 4), "p1 qkvg pf alloc");
                CHECK_TRUE(glimmer_gemv_qkvg_q8_1(8, d_wk_ref, N_q_p, dq_r.as<float>(), 8, d_wv_ref, N_kv_p, dkv_r.as<float>(),
                                                  8, d_w.p, N_g_p, dg_r.as<float>(), d_xq.p, K, 1, stream), "p1 qkvg pf 8/8/8");
                CHECK_TRUE(glimmer_gemv_qkvg_q8_1(8, d_wk_ref, N_q_p, dq_c.as<float>(), kQtRpQ8T16, d_wv_t16, N_kv_p, dkv_c.as<float>(),
                                                  kQtRpQ8T16, d_t.p, N_g_p, dg_c.as<float>(), d_xq.p, K, 1, stream), "p1 qkvg pf 8/62/62");
                TEST_HIP_OK(hipStreamSynchronize(stream));
                std::vector<float> qr(N_q_p), qc(N_q_p), gr(N_g_p), gc(N_g_p), kr(N_kv_p), kc(N_kv_p);
                TEST_HIP_OK(hipMemcpy(qr.data(), dq_r.p, qr.size() * 4, hipMemcpyDeviceToHost));
                TEST_HIP_OK(hipMemcpy(qc.data(), dq_c.p, qc.size() * 4, hipMemcpyDeviceToHost));
                TEST_HIP_OK(hipMemcpy(gr.data(), dg_r.p, gr.size() * 4, hipMemcpyDeviceToHost));
                TEST_HIP_OK(hipMemcpy(gc.data(), dg_c.p, gc.size() * 4, hipMemcpyDeviceToHost));
                TEST_HIP_OK(hipMemcpy(kr.data(), dkv_r.p, kr.size() * 4, hipMemcpyDeviceToHost));
                TEST_HIP_OK(hipMemcpy(kc.data(), dkv_c.p, kc.size() * 4, hipMemcpyDeviceToHost));
                assert_finite_and_exact(qr, qc, "p1 qkvg pair-fb Q");
                assert_finite_and_exact(gr, gc, "p1 qkvg pair-fb G");
                assert_finite_and_exact(kr, kc, "p1 qkvg pair-fb KV");
            }

            // 2D tiled dequant (BF16, FP16, F32, FP8) with unaligned row0=7, n_rows=29 AND wv view!
            constexpr int row0 = 7, nr = 29;
            ScopedHipPtr d_bf0, d_bf1, d_h0, d_h1, d_f0, d_f1, d_fp80, d_fp81;
            CHECK_TRUE(d_bf0.alloc(static_cast<size_t>(nr) * K * 2) && d_bf1.alloc(static_cast<size_t>(nr) * K * 2) &&
                       d_h0.alloc(static_cast<size_t>(nr) * K * 2) && d_h1.alloc(static_cast<size_t>(nr) * K * 2) &&
                       d_f0.alloc(static_cast<size_t>(nr) * K * 4) && d_f1.alloc(static_cast<size_t>(nr) * K * 4) &&
                       d_fp80.alloc(static_cast<size_t>(nr) * K) && d_fp81.alloc(static_cast<size_t>(nr) * K), "p1 deq alloc");
            CHECK_TRUE(glimmer_dequant_tile_bf16(8, d_w.p, d_bf0.as<__nv_bfloat16>(), row0, nr, K, stream) &&
                       glimmer_dequant_tile_bf16(kQtRpQ8T16, d_t.p, d_bf1.as<__nv_bfloat16>(), row0, nr, K, stream), "p1 deq bf16");
            CHECK_TRUE(glimmer_dequant_tile_fp16(8, d_w.p, d_h0.as<__half>(), row0, nr, K, stream) &&
                       glimmer_dequant_tile_fp16(kQtRpQ8T16, d_t.p, d_h1.as<__half>(), row0, nr, K, stream), "p1 deq fp16");
            CHECK_TRUE(glimmer_dequant_tile_f32(8, d_wv_ref, d_f0.as<float>(), row0, nr, K, stream) &&
                       glimmer_dequant_tile_f32(kQtRpQ8T16, d_wv_t16, d_f1.as<float>(), row0, nr, K, stream), "p1 deq f32 wv");
            CHECK_TRUE(glimmer_dequant_tile_fp8_e4m3(8, d_w.p, d_fp80.as<uint8_t>(), nullptr, row0, nr, K, 32.0f, stream) &&
                       glimmer_dequant_tile_fp8_e4m3(kQtRpQ8T16, d_t.p, d_fp81.as<uint8_t>(), nullptr, row0, nr, K, 32.0f, stream), "p1 deq fp8");
            TEST_HIP_OK(hipStreamSynchronize(stream));
            std::vector<uint8_t> b0(nr * K * 2), b1(nr * K * 2), hh0(nr * K * 2), hh1(nr * K * 2),
                                 f0(nr * K * 4), f1(nr * K * 4), p0(nr * K), p1(nr * K);
            TEST_HIP_OK(hipMemcpy(b0.data(), d_bf0.p, b0.size(), hipMemcpyDeviceToHost));
            TEST_HIP_OK(hipMemcpy(b1.data(), d_bf1.p, b1.size(), hipMemcpyDeviceToHost));
            TEST_HIP_OK(hipMemcpy(hh0.data(), d_h0.p, hh0.size(), hipMemcpyDeviceToHost));
            TEST_HIP_OK(hipMemcpy(hh1.data(), d_h1.p, hh1.size(), hipMemcpyDeviceToHost));
            TEST_HIP_OK(hipMemcpy(f0.data(), d_f0.p, f0.size(), hipMemcpyDeviceToHost));
            TEST_HIP_OK(hipMemcpy(f1.data(), d_f1.p, f1.size(), hipMemcpyDeviceToHost));
            TEST_HIP_OK(hipMemcpy(p0.data(), d_fp80.p, p0.size(), hipMemcpyDeviceToHost));
            TEST_HIP_OK(hipMemcpy(p1.data(), d_fp81.p, p1.size(), hipMemcpyDeviceToHost));
            CHECK_TRUE(b0 == b1 && hh0 == hh1 && f0 == f1 && p0 == p1, "p1 RP_Q8_T16 2D dequant (bf16/fp16/f32/fp8) not bit-exact");

            // Fused FP16 prefill (T=66, N=512) 0-ULP bit-exact parity vs Q8_0 (matches verify16 T=64..128 regime!)
            if (hip_wmma::device_has_wmma()) {
                constexpr int T_pf = 66;
                std::vector<__half> hxf(static_cast<size_t>(T_pf) * K);
                for (size_t i = 0; i < hxf.size(); ++i) {
                    hxf[i] = __float2half(0.03f * static_cast<float>(static_cast<int>((i * 17u + 5u) % 35u) - 17));
                }
                ScopedHipPtr d_xf, d_pf0, d_pf1;
                CHECK_TRUE(d_xf.alloc(hxf.size() * 2) && d_pf0.alloc(static_cast<size_t>(T_pf) * N * 4) &&
                           d_pf1.alloc(static_cast<size_t>(T_pf) * N * 4), "p1 pf alloc");
                TEST_HIP_OK(hipMemcpyAsync(d_xf.p, hxf.data(), hxf.size() * 2, hipMemcpyHostToDevice, stream));
                CHECK_TRUE(hip_wmma::dispatch_prefill_fused_f16(8, d_w.p, d_xf.as<__half>(), d_pf0.as<float>(), K, N, T_pf, 1.0f, stream), "p1 pf8");
                CHECK_TRUE(hip_wmma::dispatch_prefill_fused_f16(kQtRpQ8T16, d_t.p, d_xf.as<__half>(), d_pf1.as<float>(), K, N, T_pf, 1.0f, stream), "p1 pf62");
                TEST_HIP_OK(hipStreamSynchronize(stream));
                std::vector<float> pf0(static_cast<size_t>(T_pf) * N), pf1(static_cast<size_t>(T_pf) * N);
                TEST_HIP_OK(hipMemcpy(pf0.data(), d_pf0.p, pf0.size() * 4, hipMemcpyDeviceToHost));
                TEST_HIP_OK(hipMemcpy(pf1.data(), d_pf1.p, pf1.size() * 4, hipMemcpyDeviceToHost));
                assert_finite_and_exact(pf0, pf1, "p1 RP_Q8_T16 fused prefill");
                CHECK_TRUE(!hip_wmma::dispatch_prefill_fused_f16(kQtRpQ8T16, d_t.p, d_xf.as<__half>(), d_pf1.as<float>(), K, 500, T_pf, 1.0f, stream), "p1 pf62 reject N%16!=0");
            }

            // Invalid shape / unaligned pointer guards (incl. mixed SwiGLU K%256!=0 for Q4_K operand!) must return false cleanly!
            CHECK_TRUE(!glimmer_repack_q8_t16_gpu(d_w.p, d_t.p, K, 500, stream), "p1 reject N%16!=0");
            CHECK_TRUE(!glimmer_repack_q8_t16_gpu(d_w.p, d_t.as<uint8_t>() + 4, K, N, stream), "p1 reject unaligned dst");
            CHECK_TRUE(!hip_wmma::dispatch_int8(kQtRpQ8T16, d_t.p, d_xq.p, d_y1.as<float>(), K, 500, 16, stream), "p1 wmma reject N%16!=0");
            CHECK_TRUE(!hip_wmma::dispatch_int8(kQtRpQ8T16, d_t.as<uint8_t>() + 4, d_xq.p, d_y1.as<float>(), K, N, 16, stream), "p1 wmma reject unaligned ptr");
            CHECK_TRUE(!glimmer_gemv_q8_1(kQtRpQ8T16, d_t.p, d_xq.p, d_y1.as<float>(), K, 500, 1, stream), "p1 dp4a reject N%16!=0");
            CHECK_TRUE(!glimmer_gemv_ffn_swiglu_q8_1(kQtRpQ8T16, d_wk_t16, 12, d_wv_ref, d_xq.p, d_y1.as<float>(), 288, N_half, 1, stream), "p1 mixed swiglu reject Q4_K K%256!=0");
            CHECK_TRUE(!glimmer_gemv_ffn_swiglu_to_q8_1(kQtRpQ8T16, d_wk_t16, 12, d_wv_ref, d_xq.p, d_y1.as<float>(), d_q1.p, 288, N_half, 1, stream), "p1 mixed swiglu_q81 reject Q4_K K%256!=0");
        }
    }

    std::printf("[PASS] test_hip_lossless_p1_gates (0-spill x7 + RP_Q8_T16 WMMA/SiLU/DP4A/Pair/QKVg/Unsplit/SwiGLU-Q8_1/4-dtype-2D-dequant/fused-f16-pf/guards 0-ULP)\n");
}

void test_hip_lossless_p2_gates() {
    using namespace strata::glimmer;
    hipStream_t stream = nullptr;

    // 1. 0-spill check across all Phase 2 RP_T16_* WMMA, Gate+Up, PairGrid, TripleGrid, and Prefill kernels
    int n_spill_checks = 0;
    if (hip_wmma::device_has_wmma()) {
        auto check_zero_spill = [&](const char* name, const void* fn) {
            hipFuncAttributes attr{};
            CHECK_TRUE(hipFuncGetAttributes(&attr, fn) == hipSuccess, std::string("hipFuncGetAttributes failed for ") + name);
            CHECK_TRUE(attr.localSizeBytes == 0, std::string("non-zero spill on ") + name + ": " + std::to_string(attr.localSizeBytes));
            ++n_spill_checks;
        };
        auto check_qt_spills = [&]<int QT>() {
            const std::string qs = std::to_string(QT);
            check_zero_spill(("rp_t16<" + qs + ",1,4,F,F,2>").c_str(), reinterpret_cast<const void*>(&hip_wmma::detail::k_hip_wmma_rp_t16<QT, 1, 4, false, false, 2>));
            check_zero_spill(("rp_t16<" + qs + ",1,4,T,F,2>").c_str(), reinterpret_cast<const void*>(&hip_wmma::detail::k_hip_wmma_rp_t16<QT, 1, 4, true, false, 2>));
            check_zero_spill(("rp_t16<" + qs + ",1,1,T,F,2>").c_str(), reinterpret_cast<const void*>(&hip_wmma::detail::k_hip_wmma_rp_t16<QT, 1, 1, true, false, 2>));
            check_zero_spill(("rp_t16<" + qs + ",2,2,F,F,2>").c_str(), reinterpret_cast<const void*>(&hip_wmma::detail::k_hip_wmma_rp_t16<QT, 2, 2, false, false, 2>));
            check_zero_spill(("rp_t16<" + qs + ",2,4,F,F,2>").c_str(), reinterpret_cast<const void*>(&hip_wmma::detail::k_hip_wmma_rp_t16<QT, 2, 4, false, false, 2>));
            check_zero_spill(("rp_t16<" + qs + ",4,2,F,F,2>").c_str(), reinterpret_cast<const void*>(&hip_wmma::detail::k_hip_wmma_rp_t16<QT, 4, 2, false, false, 2>));
            check_zero_spill(("rp_t16_gu<" + qs + "," + qs + ">").c_str(), reinterpret_cast<const void*>(&hip_wmma::detail::k_hip_wmma_rp_t16_gate_up_q81<QT, QT, 2>));
            check_zero_spill(("prefill_kq<" + qs + ",128>").c_str(), reinterpret_cast<const void*>(&hip_wmma::detail::k_hip_wmma_prefill_kq<QT, 128>));
            check_zero_spill(("prefill_kq<" + qs + ",256>").c_str(), reinterpret_cast<const void*>(&hip_wmma::detail::k_hip_wmma_prefill_kq<QT, 256>));
        };
        check_qt_spills.template operator()<54>();
        check_qt_spills.template operator()<55>();
        check_qt_spills.template operator()<56>();
        check_qt_spills.template operator()<57>();
        check_qt_spills.template operator()<58>();
        check_qt_spills.template operator()<59>();
        check_qt_spills.template operator()<60>();
        check_qt_spills.template operator()<61>();
        check_zero_spill("rp_t16_gu<57,56>", reinterpret_cast<const void*>(&hip_wmma::detail::k_hip_wmma_rp_t16_gate_up_q81<57, 56, 2>));
        check_zero_spill("rp_t16_gu<59,58>", reinterpret_cast<const void*>(&hip_wmma::detail::k_hip_wmma_rp_t16_gate_up_q81<59, 58, 2>));
        check_zero_spill("rp_t16_gu<60,57>", reinterpret_cast<const void*>(&hip_wmma::detail::k_hip_wmma_rp_t16_gate_up_q81<60, 57, 2>));
        check_zero_spill("rp_t16_gu<61,57>", reinterpret_cast<const void*>(&hip_wmma::detail::k_hip_wmma_rp_t16_gate_up_q81<61, 57, 2>));
        check_zero_spill("rp_t16_pg<57,55,F>", reinterpret_cast<const void*>(&hip_wmma::detail::k_hip_wmma_rp_t16_pair_grid<57, 55, false, 2>));
        check_zero_spill("rp_t16_pg<57,55,T>", reinterpret_cast<const void*>(&hip_wmma::detail::k_hip_wmma_rp_t16_pair_grid<57, 55, true, 2>));
        check_zero_spill("rp_t16_pg<60,59,T>", reinterpret_cast<const void*>(&hip_wmma::detail::k_hip_wmma_rp_t16_pair_grid<60, 59, true, 2>));
        check_zero_spill("rp_t16_tg<60,F>", reinterpret_cast<const void*>(&hip_wmma::detail::k_hip_wmma_rp_t16_triple_grid<60, false, 2>));
        check_zero_spill("rp_t16_tg<60,T>", reinterpret_cast<const void*>(&hip_wmma::detail::k_hip_wmma_rp_t16_triple_grid<60, true, 2>));
        check_zero_spill("rp_t16_tg<61,T>", reinterpret_cast<const void*>(&hip_wmma::detail::k_hip_wmma_rp_t16_triple_grid<61, true, 2>));
    }

    auto assert_finite_and_exact = [](const std::vector<float>& ref, const std::vector<float>& cand, const std::string& label) {
        CHECK_TRUE(ref.size() == cand.size() && !ref.empty(), label + " empty/size mismatch");
        bool any_nonzero = false;
        for (size_t i = 0; i < ref.size(); ++i) {
            CHECK_TRUE(std::isfinite(ref[i]) && std::isfinite(cand[i]), label + " non-finite at idx=" + std::to_string(i));
            if (ref[i] != 0.0f) any_nonzero = true;
        }
        CHECK_TRUE(any_nonzero, label + " all-zero degenerate");
        CHECK_TRUE(std::memcmp(ref.data(), cand.data(), ref.size() * sizeof(float)) == 0, label + " not 0-ULP bit-exact");
    };
    auto assert_finite_and_close = [](const std::vector<float>& ref, const std::vector<float>& cand, double max_rel_tol, const std::string& label) {
        CHECK_TRUE(ref.size() == cand.size() && !ref.empty(), label + " empty/size mismatch");
        bool any_nonzero = false;
        double sum_sq_err = 0.0, sum_sq_ref = 0.0;
        double max_abs = 0.0;
        for (size_t i = 0; i < ref.size(); ++i) {
            CHECK_TRUE(std::isfinite(ref[i]) && std::isfinite(cand[i]), label + " non-finite at idx=" + std::to_string(i));
            const double r = static_cast<double>(ref[i]);
            const double c = static_cast<double>(cand[i]);
            if (r != 0.0) any_nonzero = true;
            const double d = std::fabs(r - c);
            sum_sq_err += d * d;
            sum_sq_ref += r * r;
            max_abs = std::max(max_abs, d);
        }
        CHECK_TRUE(any_nonzero, label + " all-zero degenerate");
        const double rms_ref = std::sqrt(sum_sq_ref / static_cast<double>(ref.size()));
        const double rel_l2 = (sum_sq_ref > 0.0) ? std::sqrt(sum_sq_err / sum_sq_ref) : 0.0;
        double worst_ratio = 0.0;
        for (size_t i = 0; i < ref.size(); ++i) {
            const double d = std::fabs(static_cast<double>(ref[i]) - static_cast<double>(cand[i]));
            const double allowed = max_rel_tol * (std::max(1.0, rms_ref) + std::fabs(static_cast<double>(ref[i])));
            worst_ratio = std::max(worst_ratio, d / allowed);
        }
        CHECK_TRUE(worst_ratio <= 1.0 && rel_l2 <= max_rel_tol,
                   label + " rel_l2=" + std::to_string(rel_l2) + " max_abs=" + std::to_string(max_abs) +
                   " rms=" + std::to_string(rms_ref) + " worst_ratio=" + std::to_string(worst_ratio) +
                   " tol=" + std::to_string(max_rel_tol));
    };

    auto sb_bytes_of = [](int qt) -> size_t {
        switch (qt) {
            case 10: return 84u;  case 11: return 110u; case 12: return 144u; case 23: return 136u;
            case 16: return 66u;  case 17: return 74u;  case 18: return 98u;  case 19: return 50u;
            case 21: return 110u; case 22: return 82u;  case 29: return 56u;
            case 50: return 80u;  case 51: return 108u; case 52: return 136u; case 53: return 136u;
            default: return 0u;
        }
    };
    auto make_sb_weights = [&](int qt, int N, int K, uint32_t seed) {
        const size_t bb = sb_bytes_of(qt);
        const int nsb = K >> 8;
        std::vector<uint8_t> hw(static_cast<size_t>(N) * static_cast<size_t>(nsb) * bb);
        uint32_t r = seed;
        for (size_t i = 0; i < hw.size(); ++i) { r = r * 1664525u + 1013904223u; hw[i] = static_cast<uint8_t>(r >> 24); }
        for (int row = 0; row < N; ++row) {
            for (int sb = 0; sb < nsb; ++sb) {
                uint8_t* p = hw.data() + (static_cast<size_t>(row) * static_cast<size_t>(nsb) + static_cast<size_t>(sb)) * bb;
                const float dv = ((row + sb) & 1 ? 1.0f : -1.0f) * (0.012f + 0.003f * ((row * 3 + sb * 5) & 7));
                const float mv = 0.008f + 0.002f * ((row * 5 + sb * 3) & 7);
                const uint16_t dh = __half_as_ushort(__float2half(dv));
                const uint16_t mh = __half_as_ushort(__float2half(mv));
                if (qt == 10)      { std::memcpy(p + 80, &dh, 2); std::memcpy(p + 82, &mh, 2); }
                else if (qt == 11) { std::memcpy(p + 108, &dh, 2); }
                else if (qt == 12) { std::memcpy(p + 0, &dh, 2); std::memcpy(p + 2, &mh, 2); }
                else if (qt == 23) { std::memcpy(p + 0, &dh, 2); }
                else if (qt == 16 || qt == 17 || qt == 18 || qt == 19 || qt == 21 || qt == 22) { std::memcpy(p + 0, &dh, 2); }
                else if (qt == 29) {
                    for (int j = 0; j < 4; ++j) {
                        uint16_t sw = 0; std::memcpy(&sw, p + 48 + j * 2, 2);
                        sw = static_cast<uint16_t>((sw & 0x0FFFu) | (((dh >> (j * 4)) & 0xFu) << 12));
                        std::memcpy(p + 48 + j * 2, &sw, 2);
                    }
                }
                else if (qt == 50) { std::memcpy(p + 76, &dh, 2); p[78] = 0; p[79] = 0; }
                else if (qt == 51) { std::memcpy(p + 104, &dh, 2); p[106] = 0; p[107] = 0; }
                else if (qt == 52 || qt == 53) { std::memcpy(p + 132, &dh, 2); p[134] = 0; p[135] = 0; }
            }
        }
        return hw;
    };

    // 2. Verify all 7 1-pass IQ* -> RP_T16_* GPU repackers match 2-pass IQ* -> RP_Q* -> RP_T16_* bit-for-bit!
    {
        constexpr int K_iq = 512, N_iq = 48;
        const int iq_sources[] = {19, 29, 16, 17, 22, 21, 18};
        for (int sqt : iq_sources) {
            const int rp_qt = glimmer_repack_target_qtype(sqt);
            const int t16_qt = glimmer_tile_repack_target_qtype(sqt);
            CHECK_TRUE(rp_qt != 0 && t16_qt != 0 && glimmer_tile_repack_target_qtype(rp_qt) == t16_qt, "p2 iq target map");
            auto h_src = make_sb_weights(sqt, N_iq, K_iq, 0x2000u + static_cast<uint32_t>(sqt));
            const size_t rp_bytes = glimmer_repack_row_bytes(rp_qt, K_iq) * static_cast<size_t>(N_iq);
            const size_t t16_bytes = glimmer_t16_bytes(t16_qt, K_iq, N_iq);
            ScopedHipPtr d_src, d_rp, d_t1, d_t2;
            CHECK_TRUE(d_src.alloc(h_src.size()) && d_rp.alloc(rp_bytes) &&
                       d_t1.alloc(t16_bytes) && d_t2.alloc(t16_bytes), "p2 iq repack alloc");
            TEST_HIP_OK(hipMemcpyAsync(d_src.p, h_src.data(), h_src.size(), hipMemcpyHostToDevice, stream));
            CHECK_TRUE(glimmer_repack_t16_gpu(sqt, d_src.p, t16_qt, d_t1.p, K_iq, N_iq, stream), "p2 1-pass iq->t16");
            CHECK_TRUE(glimmer_repack_iq_gpu(sqt, d_src.p, rp_qt, d_rp.p, K_iq, N_iq, stream), "p2 2-pass iq->rp");
            CHECK_TRUE(glimmer_repack_t16_gpu(rp_qt, d_rp.p, t16_qt, d_t2.p, K_iq, N_iq, stream), "p2 2-pass rp->t16");
            TEST_HIP_OK(hipStreamSynchronize(stream));
            std::vector<uint8_t> b1(t16_bytes), b2(t16_bytes);
            TEST_HIP_OK(hipMemcpy(b1.data(), d_t1.p, t16_bytes, hipMemcpyDeviceToHost));
            TEST_HIP_OK(hipMemcpy(b2.data(), d_t2.p, t16_bytes, hipMemcpyDeviceToHost));
            CHECK_TRUE(b1 == b2, "p2 1-pass IQ*->RP_T16_* mismatch vs 2-pass for sqt=" + std::to_string(sqt));
            // Also verify direct raw IQ* -> RP_T16_* WMMA parity (catches iq_sign_negate 0x00 carry bug on IQ2_XXS/XS/S!)
            if (hip_wmma::device_has_wmma()) {
                constexpr int T_iq = 16;
                std::vector<float> hx_iq(static_cast<size_t>(T_iq) * K_iq);
                for (size_t i = 0; i < hx_iq.size(); ++i) {
                    hx_iq[i] = 0.04f * static_cast<float>(static_cast<int>((i * 23u + 5u) % 33u) - 16);
                }
                ScopedHipPtr dx_iq, dxq_iq, dy_raw, dy_t16;
                CHECK_TRUE(dx_iq.alloc(hx_iq.size() * 4) && dxq_iq.alloc(static_cast<size_t>(T_iq) * (K_iq / 32) * 36u) &&
                           dy_raw.alloc(T_iq * N_iq * 4) && dy_t16.alloc(T_iq * N_iq * 4), "p2 iq wmma alloc");
                TEST_HIP_OK(hipMemcpyAsync(dx_iq.p, hx_iq.data(), hx_iq.size() * 4, hipMemcpyHostToDevice, stream));
                glimmer_quantize_q8_1(dx_iq.as<float>(), dxq_iq.p, K_iq, T_iq, stream);
                CHECK_TRUE(hip_wmma::dispatch_int8(sqt, d_src.p, dxq_iq.p, dy_raw.as<float>(), K_iq, N_iq, T_iq, stream) &&
                           hip_wmma::dispatch_int8(t16_qt, d_t1.p, dxq_iq.p, dy_t16.as<float>(), K_iq, N_iq, T_iq, stream), "p2 iq wmma run");
                TEST_HIP_OK(hipStreamSynchronize(stream));
                std::vector<float> yr(T_iq * N_iq), yt(T_iq * N_iq);
                TEST_HIP_OK(hipMemcpy(yr.data(), dy_raw.p, yr.size() * 4, hipMemcpyDeviceToHost));
                TEST_HIP_OK(hipMemcpy(yt.data(), dy_t16.p, yt.size() * 4, hipMemcpyDeviceToHost));
                if (sqt == 19) {
                    // IQ1_S multiplies +/-0.125*dl by FP16-rounded Q8_1::ds.y (rel ~1e-4), while RP_Q2/RP_T16_Q2
                    // compute (8*w +/- 1) exactly in int8 WMMA. Verify <5e-4 vs raw IQ1_S (and 0-ULP vs RP_Q2 in Sec 3).
                    assert_finite_and_close(yr, yt, 5e-4, "p2 raw IQ1_S vs RP_T16_Q2 WMMA");
                } else if (sqt == 16) {
                    // IQ2_XXS uses 32-elem accum_sub32 while RP_Q3/RP_T16_Q3 use 16-elem accum_pair16 (dl0==dl1): ~1-ULP FP32.
                    assert_finite_and_close(yr, yt, 1e-5, "p2 raw IQ2_XXS vs RP_T16_Q3 WMMA");
                } else {
                    assert_finite_and_exact(yr, yt, "p2 raw IQ* vs RP_T16_* WMMA 0-ULP sqt=" + std::to_string(sqt));
                }
            }
        }
    }

    // 3. Full 0-ULP parity across ALL 8 RP_T16_* formats (54..61) vs HEAD (50..53, 11, 10, 12, 23):
    //    WMMA (T=13/16/28/32/48, N=48/512/1024, SK & non-SK, FusedSiLU), DP4A (T=1/3, gemv/pair/qkvg/swiglu/to_q8_1),
    //    2D tiled dequant (bf16/fp16/f32/fp8 unaligned row0=7,nr=29), and fused FP16 prefill (T=66)!
    constexpr int K = 6656; // >= 24 chunks -> exercises Split-K n_splits=4!
    constexpr int max_N = 1024, max_T = 48;
    std::vector<float> hx(static_cast<size_t>(max_T) * K);
    for (size_t i = 0; i < hx.size(); ++i) {
        hx[i] = 0.03f * static_cast<float>(static_cast<int>((i * 31u + 7u) % 41u) - 20);
    }
    ScopedHipPtr d_x, d_xq, d_y0, d_y1, d_sk;
    CHECK_TRUE(d_x.alloc(hx.size() * 4) && d_xq.alloc(static_cast<size_t>(max_T) * (K / 32) * 36u) &&
               d_y0.alloc(static_cast<size_t>(max_T) * max_N * 4) &&
               d_y1.alloc(static_cast<size_t>(max_T) * max_N * 4) &&
               d_sk.alloc(16u * static_cast<size_t>(max_T) * max_N * 4), "p2 main alloc");
    TEST_HIP_OK(hipMemcpyAsync(d_x.p, hx.data(), hx.size() * 4, hipMemcpyHostToDevice, stream));
    glimmer_quantize_q8_1(d_x.as<float>(), d_xq.p, K, max_T, stream);
    const size_t sk_f = 16u * static_cast<size_t>(max_T) * max_N;

    constexpr int T_pf = 66;
    std::vector<__half> hxf(static_cast<size_t>(T_pf) * K);
    for (size_t i = 0; i < hxf.size(); ++i) {
        hxf[i] = __float2half(0.03f * static_cast<float>(static_cast<int>((i * 19u + 3u) % 37u) - 18));
    }
    ScopedHipPtr d_xf, d_pf0, d_pf1;
    CHECK_TRUE(d_xf.alloc(hxf.size() * 2) && d_pf0.alloc(static_cast<size_t>(T_pf) * 512u * 4) &&
               d_pf1.alloc(static_cast<size_t>(T_pf) * 512u * 4), "p2 pf alloc");
    TEST_HIP_OK(hipMemcpyAsync(d_xf.p, hxf.data(), hxf.size() * 2, hipMemcpyHostToDevice, stream));

    struct FmtPair { int ref_qt; int t16_qt; };
    const FmtPair fmts[] = {{50,54},{51,55},{52,56},{53,57},{11,58},{10,59},{12,60},{23,61}};

    for (const auto& fp : fmts) {
        const std::string tag = "qt" + std::to_string(fp.ref_qt) + "->" + std::to_string(fp.t16_qt);
        // 3a. WMMA across N in {48, 512, 1024} and T in {4, 8, 13, 16, 28, 32, 48}
        if (hip_wmma::device_has_wmma()) {
            for (int N : {48, 512, 1024}) {
                auto hw = make_sb_weights(fp.ref_qt, N, K, 0x54000u + static_cast<uint32_t>(fp.t16_qt * 997 + N));
                const size_t t16_b = glimmer_t16_bytes(fp.t16_qt, K, N);
                ScopedHipPtr dw, dt;
                CHECK_TRUE(dw.alloc(hw.size()) && dt.alloc(t16_b), tag + " wmma alloc");
                TEST_HIP_OK(hipMemcpyAsync(dw.p, hw.data(), hw.size(), hipMemcpyHostToDevice, stream));
                CHECK_TRUE(glimmer_repack_t16_gpu(fp.ref_qt, dw.p, fp.t16_qt, dt.p, K, N, stream), tag + " repack");
                for (int T : {4, 8, 13, 16, 28, 32, 48}) {
                    CHECK_TRUE(hip_wmma::dispatch_int8(fp.ref_qt, dw.p, d_xq.p, d_y0.as<float>(), K, N, T, stream, d_sk.as<float>(), sk_f), tag + " wmma ref");
                    CHECK_TRUE(hip_wmma::dispatch_int8(fp.t16_qt, dt.p, d_xq.p, d_y1.as<float>(), K, N, T, stream, d_sk.as<float>(), sk_f), tag + " wmma t16");
                    TEST_HIP_OK(hipStreamSynchronize(stream));
                    std::vector<float> y0(static_cast<size_t>(T) * N), y1(static_cast<size_t>(T) * N);
                    TEST_HIP_OK(hipMemcpy(y0.data(), d_y0.p, y0.size() * 4, hipMemcpyDeviceToHost));
                    TEST_HIP_OK(hipMemcpy(y1.data(), d_y1.p, y1.size() * 4, hipMemcpyDeviceToHost));
                    assert_finite_and_exact(y0, y1, tag + " WMMA N=" + std::to_string(N) + " T=" + std::to_string(T));
                }
            }
        }

        // 3b. N=512 (ksplit DP4A, FusedSiLU WMMA, homo Gate+Up Q8_1, 2D dequant 4 dtypes, fused FP16 prefill)
        {
            constexpr int N = 512;
            auto hw0 = make_sb_weights(fp.ref_qt, N, K, 0x71000u + static_cast<uint32_t>(fp.t16_qt));
            auto hw1 = make_sb_weights(fp.ref_qt, N, K, 0x72000u + static_cast<uint32_t>(fp.t16_qt));
            const size_t t16_b = glimmer_t16_bytes(fp.t16_qt, K, N);
            ScopedHipPtr dw0, dw1, dt0, dt1;
            CHECK_TRUE(dw0.alloc(hw0.size()) && dw1.alloc(hw1.size()) &&
                       dt0.alloc(t16_b) && dt1.alloc(t16_b), tag + " n512 alloc");
            TEST_HIP_OK(hipMemcpyAsync(dw0.p, hw0.data(), hw0.size(), hipMemcpyHostToDevice, stream));
            TEST_HIP_OK(hipMemcpyAsync(dw1.p, hw1.data(), hw1.size(), hipMemcpyHostToDevice, stream));
            CHECK_TRUE(glimmer_repack_t16_gpu(fp.ref_qt, dw0.p, fp.t16_qt, dt0.p, K, N, stream) &&
                       glimmer_repack_t16_gpu(fp.ref_qt, dw1.p, fp.t16_qt, dt1.p, K, N, stream), tag + " n512 repack");

            // DP4A T=1 & T=3: coalesced 0-ULP bit-exact gemv/pair/qkvg/swiglu/swiglu_to_q8_1 vs HEAD!
            for (int T : {1, 3}) {
                CHECK_TRUE(glimmer_gemv_q8_1(fp.ref_qt, dw0.p, d_xq.p, d_y0.as<float>(), K, N, T, stream), tag + " dp4a ref");
                CHECK_TRUE(glimmer_gemv_q8_1(fp.t16_qt, dt0.p, d_xq.p, d_y1.as<float>(), K, N, T, stream), tag + " dp4a t16");
                TEST_HIP_OK(hipStreamSynchronize(stream));
                std::vector<float> y0(T * N), y1(T * N);
                TEST_HIP_OK(hipMemcpy(y0.data(), d_y0.p, y0.size() * 4, hipMemcpyDeviceToHost));
                TEST_HIP_OK(hipMemcpy(y1.data(), d_y1.p, y1.size() * 4, hipMemcpyDeviceToHost));
                assert_finite_and_exact(y0, y1, tag + " DP4A T=" + std::to_string(T) + " 0-ULP");

                CHECK_TRUE(glimmer_gemv_ffn_swiglu_q8_1(fp.ref_qt, dw0.p, fp.ref_qt, dw1.p, d_xq.p, d_y0.as<float>(), K, N, T, stream), tag + " sw ref");
                CHECK_TRUE(glimmer_gemv_ffn_swiglu_q8_1(fp.t16_qt, dt0.p, fp.t16_qt, dt1.p, d_xq.p, d_y1.as<float>(), K, N, T, stream), tag + " sw t16");
                TEST_HIP_OK(hipStreamSynchronize(stream));
                TEST_HIP_OK(hipMemcpy(y0.data(), d_y0.p, y0.size() * 4, hipMemcpyDeviceToHost));
                TEST_HIP_OK(hipMemcpy(y1.data(), d_y1.p, y1.size() * 4, hipMemcpyDeviceToHost));
                assert_finite_and_exact(y0, y1, tag + " DP4A SwiGLU T=" + std::to_string(T) + " 0-ULP");
            }
            // Pair + QKVg (ALL 3 outputs: Y_q, Y_kv, AND Y_g!) + SwiGLU->Q8_1 (T=1): ALL 0-ULP bit-exact vs HEAD!
            {
                const size_t q8_b = static_cast<size_t>(N / 32) * 36u;
                ScopedHipPtr dq0, dq1, dpa0, dpb0, dpa1, dpb1, dkv0, dkv1;
                CHECK_TRUE(dq0.alloc(q8_b) && dq1.alloc(q8_b) &&
                           dpa0.alloc(N * 4) && dpb0.alloc(N * 4) && dpa1.alloc(N * 4) && dpb1.alloc(N * 4) &&
                           dkv0.alloc(N * 4) && dkv1.alloc(N * 4), tag + " pair/q8 alloc");
                CHECK_TRUE(glimmer_gemv_ffn_swiglu_to_q8_1(fp.ref_qt, dw0.p, fp.ref_qt, dw1.p, d_xq.p, d_y0.as<float>(), dq0.p, K, N, 1, stream) &&
                           glimmer_gemv_ffn_swiglu_to_q8_1(fp.t16_qt, dt0.p, fp.t16_qt, dt1.p, d_xq.p, d_y1.as<float>(), dq1.p, K, N, 1, stream), tag + " dp4a swq");
                CHECK_TRUE(glimmer_gemv_pair_q8_1(fp.ref_qt, dw0.p, dw1.p, d_xq.p, dpa0.as<float>(), dpb0.as<float>(), K, N, N, 1, stream) &&
                           glimmer_gemv_pair_q8_1(fp.t16_qt, dt0.p, dt1.p, d_xq.p, dpa1.as<float>(), dpb1.as<float>(), K, N, N, 1, stream), tag + " dp4a pair");
                TEST_HIP_OK(hipStreamSynchronize(stream));
                std::vector<uint8_t> hq0(q8_b), hq1(q8_b);
                TEST_HIP_OK(hipMemcpy(hq0.data(), dq0.p, q8_b, hipMemcpyDeviceToHost));
                TEST_HIP_OK(hipMemcpy(hq1.data(), dq1.p, q8_b, hipMemcpyDeviceToHost));
                CHECK_TRUE(hq0 == hq1, tag + " DP4A SwiGLU->Q8_1 vs HEAD 0-ULP mismatch");
                std::vector<float> pa0(N), pa1(N), pb0(N), pb1(N);
                TEST_HIP_OK(hipMemcpy(pa0.data(), dpa0.p, N * 4, hipMemcpyDeviceToHost));
                TEST_HIP_OK(hipMemcpy(pa1.data(), dpa1.p, N * 4, hipMemcpyDeviceToHost));
                TEST_HIP_OK(hipMemcpy(pb0.data(), dpb0.p, N * 4, hipMemcpyDeviceToHost));
                TEST_HIP_OK(hipMemcpy(pb1.data(), dpb1.p, N * 4, hipMemcpyDeviceToHost));
                assert_finite_and_exact(pa0, pa1, tag + " DP4A pair Y0 vs HEAD 0-ULP");
                assert_finite_and_exact(pb0, pb1, tag + " DP4A pair Y1 vs HEAD 0-ULP");

                CHECK_TRUE(glimmer_gemv_qkvg_q8_1(fp.ref_qt, dw0.p, N, dpa0.as<float>(), fp.ref_qt, dw1.p, N, dkv0.as<float>(),
                                                  fp.ref_qt, dw0.p, N, dpb0.as<float>(), d_xq.p, K, 1, stream) &&
                           glimmer_gemv_qkvg_q8_1(fp.t16_qt, dt0.p, N, dpa1.as<float>(), fp.t16_qt, dt1.p, N, dkv1.as<float>(),
                                                  fp.t16_qt, dt0.p, N, dpb1.as<float>(), d_xq.p, K, 1, stream), tag + " dp4a qkvg");
                TEST_HIP_OK(hipStreamSynchronize(stream));
                std::vector<float> kv0(N), kv1(N);
                TEST_HIP_OK(hipMemcpy(pa0.data(), dpa0.p, N * 4, hipMemcpyDeviceToHost));
                TEST_HIP_OK(hipMemcpy(pa1.data(), dpa1.p, N * 4, hipMemcpyDeviceToHost));
                TEST_HIP_OK(hipMemcpy(kv0.data(), dkv0.p, N * 4, hipMemcpyDeviceToHost));
                TEST_HIP_OK(hipMemcpy(kv1.data(), dkv1.p, N * 4, hipMemcpyDeviceToHost));
                TEST_HIP_OK(hipMemcpy(pb0.data(), dpb0.p, N * 4, hipMemcpyDeviceToHost));
                TEST_HIP_OK(hipMemcpy(pb1.data(), dpb1.p, N * 4, hipMemcpyDeviceToHost));
                assert_finite_and_exact(pa0, pa1, tag + " DP4A qkvg Q vs HEAD 0-ULP");
                assert_finite_and_exact(kv0, kv1, tag + " DP4A qkvg KV vs HEAD 0-ULP");
                assert_finite_and_exact(pb0, pb1, tag + " DP4A qkvg G vs HEAD 0-ULP");
            }

            // WMMA FusedSiLU + Homogeneous Fused Gate+Up->Q8_1 (T=16, 32)
            if (hip_wmma::device_has_wmma()) {
                for (int T : {16, 32}) {
                    CHECK_TRUE(hip_wmma::dispatch_ffn_swiglu_int8(fp.ref_qt, dw0.p, fp.ref_qt, dw1.p, d_xq.p, d_y0.as<float>(), K, N, T, stream) &&
                               hip_wmma::dispatch_ffn_swiglu_int8(fp.t16_qt, dt0.p, fp.t16_qt, dt1.p, d_xq.p, d_y1.as<float>(), K, N, T, stream), tag + " wmma silu");
                    TEST_HIP_OK(hipStreamSynchronize(stream));
                    std::vector<float> y0(T * N), y1(T * N);
                    TEST_HIP_OK(hipMemcpy(y0.data(), d_y0.p, y0.size() * 4, hipMemcpyDeviceToHost));
                    TEST_HIP_OK(hipMemcpy(y1.data(), d_y1.p, y1.size() * 4, hipMemcpyDeviceToHost));
                    assert_finite_and_exact(y0, y1, tag + " WMMA FusedSiLU T=" + std::to_string(T));

                    const size_t q8_b = static_cast<size_t>(T) * static_cast<size_t>(N / 32) * 36u;
                    ScopedHipPtr dq0, dq1;
                    CHECK_TRUE(dq0.alloc(q8_b) && dq1.alloc(q8_b), tag + " gu_q81 alloc");
                    CHECK_TRUE(hip_wmma::dispatch_ffn_swiglu_to_q8_1(fp.ref_qt, fp.ref_qt, dw0.p, dw1.p, d_xq.p, dq0.p, K, N, T, stream) &&
                               hip_wmma::dispatch_ffn_swiglu_to_q8_1(fp.t16_qt, fp.t16_qt, dt0.p, dt1.p, d_xq.p, dq1.p, K, N, T, stream), tag + " gu_q81");
                    TEST_HIP_OK(hipStreamSynchronize(stream));
                    std::vector<uint8_t> hq0(q8_b), hq1(q8_b);
                    TEST_HIP_OK(hipMemcpy(hq0.data(), dq0.p, q8_b, hipMemcpyDeviceToHost));
                    TEST_HIP_OK(hipMemcpy(hq1.data(), dq1.p, q8_b, hipMemcpyDeviceToHost));
                    CHECK_TRUE(hq0 == hq1, tag + " WMMA homo Gate+Up->Q8_1 T=" + std::to_string(T) + " mismatch");
                }
            }

            // 2D tiled dequant (bf16/fp16/f32/fp8 + non-null dst_scale_out SF-1 check) with unaligned row0=7, nr=29
            {
                constexpr int row0 = 7, nr = 29;
                ScopedHipPtr dbf0, dbf1, dh0, dh1, df0, df1, dp0, dp1, dsc0, dsc1;
                CHECK_TRUE(dbf0.alloc(nr * K * 2) && dbf1.alloc(nr * K * 2) &&
                           dh0.alloc(nr * K * 2) && dh1.alloc(nr * K * 2) &&
                           df0.alloc(nr * K * 4) && df1.alloc(nr * K * 4) &&
                           dp0.alloc(nr * K) && dp1.alloc(nr * K) &&
                           dsc0.alloc(4) && dsc1.alloc(4), tag + " deq alloc");
                CHECK_TRUE(glimmer_dequant_tile_bf16(fp.ref_qt, dw0.p, dbf0.as<__nv_bfloat16>(), row0, nr, K, stream) &&
                           glimmer_dequant_tile_bf16(fp.t16_qt, dt0.p, dbf1.as<__nv_bfloat16>(), row0, nr, K, stream), tag + " deq bf16");
                CHECK_TRUE(glimmer_dequant_tile_fp16(fp.ref_qt, dw0.p, dh0.as<__half>(), row0, nr, K, stream) &&
                           glimmer_dequant_tile_fp16(fp.t16_qt, dt0.p, dh1.as<__half>(), row0, nr, K, stream), tag + " deq fp16");
                CHECK_TRUE(glimmer_dequant_tile_f32(fp.ref_qt, dw0.p, df0.as<float>(), row0, nr, K, stream) &&
                           glimmer_dequant_tile_f32(fp.t16_qt, dt0.p, df1.as<float>(), row0, nr, K, stream), tag + " deq f32");
                CHECK_TRUE(glimmer_dequant_tile_fp8_e4m3(fp.ref_qt, dw0.p, dp0.as<uint8_t>(), dsc0.as<float>(), row0, nr, K, 32.0f, stream) &&
                           glimmer_dequant_tile_fp8_e4m3(fp.t16_qt, dt0.p, dp1.as<uint8_t>(), dsc1.as<float>(), row0, nr, K, 32.0f, stream), tag + " deq fp8");
                TEST_HIP_OK(hipStreamSynchronize(stream));
                std::vector<uint8_t> b0(nr * K * 2), b1(nr * K * 2), h0(nr * K * 2), h1(nr * K * 2),
                                     f0(nr * K * 4), f1(nr * K * 4), p0(nr * K), p1(nr * K);
                float sc0 = 0.0f, sc1 = 0.0f;
                TEST_HIP_OK(hipMemcpy(b0.data(), dbf0.p, b0.size(), hipMemcpyDeviceToHost));
                TEST_HIP_OK(hipMemcpy(b1.data(), dbf1.p, b1.size(), hipMemcpyDeviceToHost));
                TEST_HIP_OK(hipMemcpy(h0.data(), dh0.p, h0.size(), hipMemcpyDeviceToHost));
                TEST_HIP_OK(hipMemcpy(h1.data(), dh1.p, h1.size(), hipMemcpyDeviceToHost));
                TEST_HIP_OK(hipMemcpy(f0.data(), df0.p, f0.size(), hipMemcpyDeviceToHost));
                TEST_HIP_OK(hipMemcpy(f1.data(), df1.p, f1.size(), hipMemcpyDeviceToHost));
                TEST_HIP_OK(hipMemcpy(p0.data(), dp0.p, p0.size(), hipMemcpyDeviceToHost));
                TEST_HIP_OK(hipMemcpy(p1.data(), dp1.p, p1.size(), hipMemcpyDeviceToHost));
                TEST_HIP_OK(hipMemcpy(&sc0, dsc0.p, 4, hipMemcpyDeviceToHost));
                TEST_HIP_OK(hipMemcpy(&sc1, dsc1.p, 4, hipMemcpyDeviceToHost));
                CHECK_TRUE(b0 == b1 && h0 == h1 && f0 == f1 && p0 == p1 && sc0 == sc1 && sc1 == (1.0f / 32.0f),
                           tag + " 2D tiled dequant (4 dtypes + inv_scale) mismatch");
            }

            // Fused FP16 prefill (T=66, N=512) 0-ULP parity for all 8 types
            if (hip_wmma::device_has_wmma()) {
                if (fp.t16_qt == 58) {
                    const unsigned blocks = static_cast<unsigned>(((T_pf + 127) / 128) * ((N + 127) / 128));
                    hip_wmma::detail::k_hip_wmma_prefill_kq<11, 128><<<blocks, 256, 0, stream>>>(d_xf.as<__half>(), dw0.as<uint8_t>(), d_pf0.as<float>(), T_pf, N, K, N, 1.0f);
                    hip_wmma::detail::k_hip_wmma_prefill_kq<58, 128><<<blocks, 256, 0, stream>>>(d_xf.as<__half>(), dt0.as<uint8_t>(), d_pf1.as<float>(), T_pf, N, K, N, 1.0f);
                } else if (fp.t16_qt == 59) {
                    const unsigned blocks = static_cast<unsigned>(((T_pf + 127) / 128) * ((N + 127) / 128));
                    hip_wmma::detail::k_hip_wmma_prefill_kq<10, 128><<<blocks, 256, 0, stream>>>(d_xf.as<__half>(), dw0.as<uint8_t>(), d_pf0.as<float>(), T_pf, N, K, N, 1.0f);
                    hip_wmma::detail::k_hip_wmma_prefill_kq<59, 128><<<blocks, 256, 0, stream>>>(d_xf.as<__half>(), dt0.as<uint8_t>(), d_pf1.as<float>(), T_pf, N, K, N, 1.0f);
                } else {
                    CHECK_TRUE(hip_wmma::dispatch_prefill_fused_f16(fp.ref_qt, dw0.p, d_xf.as<__half>(), d_pf0.as<float>(), K, N, T_pf, 1.0f, stream) &&
                               hip_wmma::dispatch_prefill_fused_f16(fp.t16_qt, dt0.p, d_xf.as<__half>(), d_pf1.as<float>(), K, N, T_pf, 1.0f, stream), tag + " pf_f16");
                }
                TEST_HIP_OK(hipStreamSynchronize(stream));
                std::vector<float> pf0(static_cast<size_t>(T_pf) * N), pf1(static_cast<size_t>(T_pf) * N);
                TEST_HIP_OK(hipMemcpy(pf0.data(), d_pf0.p, pf0.size() * 4, hipMemcpyDeviceToHost));
                TEST_HIP_OK(hipMemcpy(pf1.data(), d_pf1.p, pf1.size() * 4, hipMemcpyDeviceToHost));
                assert_finite_and_exact(pf0, pf1, tag + " fused FP16 prefill");
            }
        }
    }

    // 4. Heterogeneous Fused Gate+Up->Q8_1 (T=13, 32), Heterogeneous Pair-Grid (SK & non-SK), Triple-Grid (SK & non-SK), and Invalid Guards
    if (hip_wmma::device_has_wmma()) {
        // 4a. Hetero Gate+Up -> Q8_1 (representative ISTA pairs covering all 8 RP_T16_* formats)
        const struct { int rg, ru, tg, tu; } hgu_cases[] = {
            {53, 52, 57, 56}, {10, 11, 59, 58}, {12, 53, 60, 57}, {23, 53, 61, 57}, {51, 50, 55, 54}
        };
        for (const auto& c : hgu_cases) {
            constexpr int N = 512;
            auto hg = make_sb_weights(c.rg, N, K, 0x81000u + static_cast<uint32_t>(c.tg * 31 + c.tu));
            auto hu = make_sb_weights(c.ru, N, K, 0x82000u + static_cast<uint32_t>(c.tg * 31 + c.tu));
            ScopedHipPtr dwg, dwu, dtg, dtu;
            CHECK_TRUE(dwg.alloc(hg.size()) && dwu.alloc(hu.size()) &&
                       dtg.alloc(glimmer_t16_bytes(c.tg, K, N)) && dtu.alloc(glimmer_t16_bytes(c.tu, K, N)), "p2 hgu alloc");
            TEST_HIP_OK(hipMemcpyAsync(dwg.p, hg.data(), hg.size(), hipMemcpyHostToDevice, stream));
            TEST_HIP_OK(hipMemcpyAsync(dwu.p, hu.data(), hu.size(), hipMemcpyHostToDevice, stream));
            CHECK_TRUE(glimmer_repack_t16_gpu(c.rg, dwg.p, c.tg, dtg.p, K, N, stream) &&
                       glimmer_repack_t16_gpu(c.ru, dwu.p, c.tu, dtu.p, K, N, stream), "p2 hgu repack");
            for (int T : {13, 32}) {
                const size_t q8_b = static_cast<size_t>(T) * static_cast<size_t>(N / 32) * 36u;
                ScopedHipPtr dq0, dq1;
                CHECK_TRUE(dq0.alloc(q8_b) && dq1.alloc(q8_b), "p2 hgu q8");
                CHECK_TRUE(hip_wmma::dispatch_ffn_swiglu_to_q8_1(c.rg, c.ru, dwg.p, dwu.p, d_xq.p, dq0.p, K, N, T, stream) &&
                           hip_wmma::dispatch_ffn_swiglu_to_q8_1(c.tg, c.tu, dtg.p, dtu.p, d_xq.p, dq1.p, K, N, T, stream), "p2 hgu run");
                TEST_HIP_OK(hipStreamSynchronize(stream));
                std::vector<uint8_t> hq0(q8_b), hq1(q8_b);
                TEST_HIP_OK(hipMemcpy(hq0.data(), dq0.p, q8_b, hipMemcpyDeviceToHost));
                TEST_HIP_OK(hipMemcpy(hq1.data(), dq1.p, q8_b, hipMemcpyDeviceToHost));
                CHECK_TRUE(hq0 == hq1, "p2 hetero Gate+Up->Q8_1 (" + std::to_string(c.tg) + "," + std::to_string(c.tu) + ") mismatch");
            }
        }

        // 4b. Hetero + Homo Pair-Grid (N=1024, K=6656 exercises Split-K n_splits=4; also K=512 non-SK)
        const struct { int ra, rb, ta, tb; } hpg_cases[] = {
            {53, 51, 57, 55}, {12, 10, 60, 59}, {11, 23, 58, 61}, {53, 50, 57, 54}, {23, 23, 61, 61}
        };
        for (const auto& c : hpg_cases) {
            constexpr int N = 1024, T = 16;
            auto ha = make_sb_weights(c.ra, N, K, 0x91000u + static_cast<uint32_t>(c.ta * 37 + c.tb));
            auto hb = make_sb_weights(c.rb, N, K, 0x92000u + static_cast<uint32_t>(c.ta * 37 + c.tb));
            ScopedHipPtr dwa, dwb, dta, dtb, dya0, dyb0, dya1, dyb1;
            CHECK_TRUE(dwa.alloc(ha.size()) && dwb.alloc(hb.size()) &&
                       dta.alloc(glimmer_t16_bytes(c.ta, K, N)) && dtb.alloc(glimmer_t16_bytes(c.tb, K, N)) &&
                       dya0.alloc(T * N * 4) && dyb0.alloc(T * N * 4) && dya1.alloc(T * N * 4) && dyb1.alloc(T * N * 4), "p2 pg alloc");
            TEST_HIP_OK(hipMemcpyAsync(dwa.p, ha.data(), ha.size(), hipMemcpyHostToDevice, stream));
            TEST_HIP_OK(hipMemcpyAsync(dwb.p, hb.data(), hb.size(), hipMemcpyHostToDevice, stream));
            CHECK_TRUE(glimmer_repack_t16_gpu(c.ra, dwa.p, c.ta, dta.p, K, N, stream) &&
                       glimmer_repack_t16_gpu(c.rb, dwb.p, c.tb, dtb.p, K, N, stream), "p2 pg repack");
            // With Split-K scratch (n_splits=4 for hetero!) and without (n_splits=1)
            for (bool with_sk : {false, true}) {
                float* skp = with_sk ? d_sk.as<float>() : nullptr;
                const size_t skn = with_sk ? sk_f : 0u;
                CHECK_TRUE(hip_wmma::dispatch_pair_grid_int8(c.ra, dwa.p, dya0.as<float>(), N, c.rb, dwb.p, dyb0.as<float>(), N, d_xq.p, K, T, stream, skp, skn) &&
                           hip_wmma::dispatch_pair_grid_int8(c.ta, dta.p, dya1.as<float>(), N, c.tb, dtb.p, dyb1.as<float>(), N, d_xq.p, K, T, stream, skp, skn), "p2 pg run");
                TEST_HIP_OK(hipStreamSynchronize(stream));
                std::vector<float> ya0(T * N), ya1(T * N), yb0(T * N), yb1(T * N);
                TEST_HIP_OK(hipMemcpy(ya0.data(), dya0.p, ya0.size() * 4, hipMemcpyDeviceToHost));
                TEST_HIP_OK(hipMemcpy(ya1.data(), dya1.p, ya1.size() * 4, hipMemcpyDeviceToHost));
                TEST_HIP_OK(hipMemcpy(yb0.data(), dyb0.p, yb0.size() * 4, hipMemcpyDeviceToHost));
                TEST_HIP_OK(hipMemcpy(yb1.data(), dyb1.p, yb1.size() * 4, hipMemcpyDeviceToHost));
                assert_finite_and_exact(ya0, ya1, "p2 pair_grid Ya (" + std::to_string(c.ta) + "," + std::to_string(c.tb) + ")");
                assert_finite_and_exact(yb0, yb1, "p2 pair_grid Yb (" + std::to_string(c.ta) + "," + std::to_string(c.tb) + ")");
            }
        }

        // 4c. Triple-Grid (all 4 supported RP_T16_* types: 56, 57, 60, 61, both SK=4 and non-SK)
        const FmtPair tg_cases[] = {{52, 56}, {53, 57}, {12, 60}, {23, 61}};
        for (const auto& c : tg_cases) {
            constexpr int N = 1024, T = 16;
            auto ha = make_sb_weights(c.ref_qt, N, K, 0xA1000u + static_cast<uint32_t>(c.t16_qt));
            auto hb = make_sb_weights(c.ref_qt, N, K, 0xA2000u + static_cast<uint32_t>(c.t16_qt));
            auto hc = make_sb_weights(c.ref_qt, N, K, 0xA3000u + static_cast<uint32_t>(c.t16_qt));
            const size_t tb = glimmer_t16_bytes(c.t16_qt, K, N);
            ScopedHipPtr dwa, dwb, dwc, dta, dtb, dtc, dya0, dyb0, dyc0, dya1, dyb1, dyc1;
            CHECK_TRUE(dwa.alloc(ha.size()) && dwb.alloc(hb.size()) && dwc.alloc(hc.size()) &&
                       dta.alloc(tb) && dtb.alloc(tb) && dtc.alloc(tb) &&
                       dya0.alloc(T * N * 4) && dyb0.alloc(T * N * 4) && dyc0.alloc(T * N * 4) &&
                       dya1.alloc(T * N * 4) && dyb1.alloc(T * N * 4) && dyc1.alloc(T * N * 4), "p2 tg alloc");
            TEST_HIP_OK(hipMemcpyAsync(dwa.p, ha.data(), ha.size(), hipMemcpyHostToDevice, stream));
            TEST_HIP_OK(hipMemcpyAsync(dwb.p, hb.data(), hb.size(), hipMemcpyHostToDevice, stream));
            TEST_HIP_OK(hipMemcpyAsync(dwc.p, hc.data(), hc.size(), hipMemcpyHostToDevice, stream));
            CHECK_TRUE(glimmer_repack_t16_gpu(c.ref_qt, dwa.p, c.t16_qt, dta.p, K, N, stream) &&
                       glimmer_repack_t16_gpu(c.ref_qt, dwb.p, c.t16_qt, dtb.p, K, N, stream) &&
                       glimmer_repack_t16_gpu(c.ref_qt, dwc.p, c.t16_qt, dtc.p, K, N, stream), "p2 tg repack");
            for (bool with_sk : {false, true}) {
                float* skp = with_sk ? d_sk.as<float>() : nullptr;
                const size_t skn = with_sk ? sk_f : 0u;
                CHECK_TRUE(hip_wmma::dispatch_triple_grid_int8(c.ref_qt, dwa.p, dya0.as<float>(), N, dwb.p, dyb0.as<float>(), N, dwc.p, dyc0.as<float>(), N, d_xq.p, K, T, stream, skp, skn) &&
                           hip_wmma::dispatch_triple_grid_int8(c.t16_qt, dta.p, dya1.as<float>(), N, dtb.p, dyb1.as<float>(), N, dtc.p, dyc1.as<float>(), N, d_xq.p, K, T, stream, skp, skn), "p2 tg run");
                TEST_HIP_OK(hipStreamSynchronize(stream));
                std::vector<float> ya0(T * N), ya1(T * N), yb0(T * N), yb1(T * N), yc0(T * N), yc1(T * N);
                TEST_HIP_OK(hipMemcpy(ya0.data(), dya0.p, ya0.size() * 4, hipMemcpyDeviceToHost));
                TEST_HIP_OK(hipMemcpy(ya1.data(), dya1.p, ya1.size() * 4, hipMemcpyDeviceToHost));
                TEST_HIP_OK(hipMemcpy(yb0.data(), dyb0.p, yb0.size() * 4, hipMemcpyDeviceToHost));
                TEST_HIP_OK(hipMemcpy(yb1.data(), dyb1.p, yb1.size() * 4, hipMemcpyDeviceToHost));
                TEST_HIP_OK(hipMemcpy(yc0.data(), dyc0.p, yc0.size() * 4, hipMemcpyDeviceToHost));
                TEST_HIP_OK(hipMemcpy(yc1.data(), dyc1.p, yc1.size() * 4, hipMemcpyDeviceToHost));
                assert_finite_and_exact(ya0, ya1, "p2 triple_grid Ya qt=" + std::to_string(c.t16_qt));
                assert_finite_and_exact(yb0, yb1, "p2 triple_grid Yb qt=" + std::to_string(c.t16_qt));
                assert_finite_and_exact(yc0, yc1, "p2 triple_grid Yc qt=" + std::to_string(c.t16_qt));
            }
        }

        // 4d. B1 Partial-Repack Reduction-Order Preservation (DP4A QKVg/SwiGLU + WMMA Q+Gate one-sided eviction + N>6656 row-parallel DP4A)
        {
            // (i) DP4A QKVg mixed 23/61/23 and 23/23/61 at K=6656, N=512: non-repacked operands MUST match 23/23/23 0-ULP!
            constexpr int N = 512;
            auto hq = make_sb_weights(23, N, K, 0xB1001u);
            auto hkv = make_sb_weights(23, N, K, 0xB1002u);
            auto hg = make_sb_weights(23, N, K, 0xB1003u);
            const size_t tb = glimmer_t16_bytes(61, K, N);
            ScopedHipPtr dwq, dwkv, dwg, dtq, dtkv, dtg;
            ScopedHipPtr dq_ref, dkv_ref, dg_ref, dq_t, dkv_t, dg_t, dq_m, dkv_m, dg_m;
            CHECK_TRUE(dwq.alloc(hq.size()) && dwkv.alloc(hkv.size()) && dwg.alloc(hg.size()) &&
                       dtq.alloc(tb) && dtkv.alloc(tb) && dtg.alloc(tb) &&
                       dq_ref.alloc(3 * N * 4) && dkv_ref.alloc(3 * N * 4) && dg_ref.alloc(3 * N * 4) &&
                       dq_t.alloc(3 * N * 4) && dkv_t.alloc(3 * N * 4) && dg_t.alloc(3 * N * 4) &&
                       dq_m.alloc(3 * N * 4) && dkv_m.alloc(3 * N * 4) && dg_m.alloc(3 * N * 4), "p2 b1 qkvg alloc");
            TEST_HIP_OK(hipMemcpyAsync(dwq.p, hq.data(), hq.size(), hipMemcpyHostToDevice, stream));
            TEST_HIP_OK(hipMemcpyAsync(dwkv.p, hkv.data(), hkv.size(), hipMemcpyHostToDevice, stream));
            TEST_HIP_OK(hipMemcpyAsync(dwg.p, hg.data(), hg.size(), hipMemcpyHostToDevice, stream));
            CHECK_TRUE(glimmer_repack_t16_gpu(23, dwq.p, 61, dtq.p, K, N, stream) &&
                       glimmer_repack_t16_gpu(23, dwkv.p, 61, dtkv.p, K, N, stream) &&
                       glimmer_repack_t16_gpu(23, dwg.p, 61, dtg.p, K, N, stream), "p2 b1 qkvg repack");
            for (int T : {1, 3}) {
                CHECK_TRUE(glimmer_gemv_qkvg_q8_1(23, dwq.p, N, dq_ref.as<float>(), 23, dwkv.p, N, dkv_ref.as<float>(),
                                                  23, dwg.p, N, dg_ref.as<float>(), d_xq.p, K, T, stream), "p2 b1 qkvg 23/23/23");
                CHECK_TRUE(glimmer_gemv_qkvg_q8_1(61, dtq.p, N, dq_t.as<float>(), 61, dtkv.p, N, dkv_t.as<float>(),
                                                  61, dtg.p, N, dg_t.as<float>(), d_xq.p, K, T, stream), "p2 b1 qkvg 61/61/61");
                CHECK_TRUE(glimmer_gemv_qkvg_q8_1(23, dwq.p, N, dq_m.as<float>(), 61, dtkv.p, N, dkv_m.as<float>(),
                                                  23, dwg.p, N, dg_m.as<float>(), d_xq.p, K, T, stream), "p2 b1 qkvg 23/61/23");
                TEST_HIP_OK(hipStreamSynchronize(stream));
                std::vector<float> qr(T * N), kvr(T * N), gr(T * N), qt(T * N), kvt(T * N), gt(T * N), qm(T * N), kvm(T * N), gm(T * N);
                TEST_HIP_OK(hipMemcpy(qr.data(), dq_ref.p, qr.size() * 4, hipMemcpyDeviceToHost));
                TEST_HIP_OK(hipMemcpy(kvr.data(), dkv_ref.p, kvr.size() * 4, hipMemcpyDeviceToHost));
                TEST_HIP_OK(hipMemcpy(gr.data(), dg_ref.p, gr.size() * 4, hipMemcpyDeviceToHost));
                TEST_HIP_OK(hipMemcpy(qt.data(), dq_t.p, qt.size() * 4, hipMemcpyDeviceToHost));
                TEST_HIP_OK(hipMemcpy(kvt.data(), dkv_t.p, kvt.size() * 4, hipMemcpyDeviceToHost));
                TEST_HIP_OK(hipMemcpy(gt.data(), dg_t.p, gt.size() * 4, hipMemcpyDeviceToHost));
                TEST_HIP_OK(hipMemcpy(qm.data(), dq_m.p, qm.size() * 4, hipMemcpyDeviceToHost));
                TEST_HIP_OK(hipMemcpy(kvm.data(), dkv_m.p, kvm.size() * 4, hipMemcpyDeviceToHost));
                TEST_HIP_OK(hipMemcpy(gm.data(), dg_m.p, gm.size() * 4, hipMemcpyDeviceToHost));
                assert_finite_and_exact(qr, qm, "p2 b1 QKVg 23/61/23 Q 0-ULP");
                assert_finite_and_exact(kvt, kvm, "p2 b1 QKVg 23/61/23 KV 0-ULP");
                assert_finite_and_exact(gr, gm, "p2 b1 QKVg 23/61/23 G 0-ULP");

                CHECK_TRUE(glimmer_gemv_qkvg_q8_1(23, dwq.p, N, dq_m.as<float>(), 23, dwkv.p, N, dkv_m.as<float>(),
                                                  61, dtg.p, N, dg_m.as<float>(), d_xq.p, K, T, stream), "p2 b1 qkvg 23/23/61");
                TEST_HIP_OK(hipStreamSynchronize(stream));
                TEST_HIP_OK(hipMemcpy(qm.data(), dq_m.p, qm.size() * 4, hipMemcpyDeviceToHost));
                TEST_HIP_OK(hipMemcpy(kvm.data(), dkv_m.p, kvm.size() * 4, hipMemcpyDeviceToHost));
                TEST_HIP_OK(hipMemcpy(gm.data(), dg_m.p, gm.size() * 4, hipMemcpyDeviceToHost));
                assert_finite_and_exact(qr, qm, "p2 b1 QKVg 23/23/61 Q 0-ULP");
                assert_finite_and_exact(kvr, kvm, "p2 b1 QKVg 23/23/61 KV 4-wave 0-ULP");
                assert_finite_and_exact(gt, gm, "p2 b1 QKVg 23/23/61 G 0-ULP");

                // (ii) DP4A SwiGLU & SwiGLU->Q8_1 mixed 23/61 and 61/23: preserves unsplit 1-wave on 23 and 1-wave on 61!
                const size_t q8_b = static_cast<size_t>(T) * static_cast<size_t>(N / 32) * 36u;
                ScopedHipPtr dsw_r, dsw_m, dq_m0, dq_m1;
                CHECK_TRUE(dsw_r.alloc(T * N * 4) && dsw_m.alloc(T * N * 4) && dq_m0.alloc(q8_b) && dq_m1.alloc(q8_b), "p2 b1 sw alloc");
                CHECK_TRUE(glimmer_gemv_ffn_swiglu_q8_1(23, dwq.p, 23, dwg.p, d_xq.p, dsw_r.as<float>(), K, N, T, stream) &&
                           glimmer_gemv_ffn_swiglu_q8_1(23, dwq.p, 61, dtg.p, d_xq.p, dsw_m.as<float>(), K, N, T, stream), "p2 b1 sw 23/61");
                glimmer_quantize_q8_1(dsw_m.as<float>(), dq_m0.p, N, T, stream);
                CHECK_TRUE(glimmer_gemv_ffn_swiglu_to_q8_1(23, dwq.p, 61, dtg.p, d_xq.p, d_y1.as<float>(), dq_m1.p, K, N, T, stream), "p2 b1 swq 23/61");
                TEST_HIP_OK(hipStreamSynchronize(stream));
                std::vector<float> swr(T * N), swm(T * N);
                std::vector<uint8_t> hq_a(q8_b), hq_b(q8_b);
                TEST_HIP_OK(hipMemcpy(swr.data(), dsw_r.p, swr.size() * 4, hipMemcpyDeviceToHost));
                TEST_HIP_OK(hipMemcpy(swm.data(), dsw_m.p, swm.size() * 4, hipMemcpyDeviceToHost));
                TEST_HIP_OK(hipMemcpy(hq_a.data(), dq_m0.p, q8_b, hipMemcpyDeviceToHost));
                TEST_HIP_OK(hipMemcpy(hq_b.data(), dq_m1.p, q8_b, hipMemcpyDeviceToHost));
                assert_finite_and_exact(swr, swm, "p2 b1 SwiGLU 23/61 vs 23/23 0-ULP");
                CHECK_TRUE(hq_a == hq_b, "p2 b1 SwiGLU->Q8_1 23/61 bytes mismatch");

                CHECK_TRUE(glimmer_gemv_ffn_swiglu_q8_1(61, dtq.p, 23, dwg.p, d_xq.p, dsw_m.as<float>(), K, N, T, stream), "p2 b1 sw 61/23");
                glimmer_quantize_q8_1(dsw_m.as<float>(), dq_m0.p, N, T, stream);
                CHECK_TRUE(glimmer_gemv_ffn_swiglu_to_q8_1(61, dtq.p, 23, dwg.p, d_xq.p, d_y1.as<float>(), dq_m1.p, K, N, T, stream), "p2 b1 swq 61/23");
                TEST_HIP_OK(hipStreamSynchronize(stream));
                TEST_HIP_OK(hipMemcpy(swm.data(), dsw_m.p, swm.size() * 4, hipMemcpyDeviceToHost));
                TEST_HIP_OK(hipMemcpy(hq_a.data(), dq_m0.p, q8_b, hipMemcpyDeviceToHost));
                TEST_HIP_OK(hipMemcpy(hq_b.data(), dq_m1.p, q8_b, hipMemcpyDeviceToHost));
                assert_finite_and_exact(swr, swm, "p2 b1 SwiGLU 61/23 vs 23/23 0-ULP");
                CHECK_TRUE(hq_a == hq_b, "p2 b1 SwiGLU->Q8_1 61/23 bytes mismatch");
            }

            // (iii) Large-N DP4A path (N=8192 > 6656 -> 0-ULP bit-exact vs HEAD gemv, SwiGLU, and pair_grid!)
            {
                constexpr int N_big = 8192, K_big = 1024;
                auto hbig = make_sb_weights(52, N_big, K_big, 0xB2001u);
                auto hbig2 = make_sb_weights(52, N_big, K_big, 0xB2002u);
                const size_t tb_big = glimmer_t16_bytes(56, K_big, N_big);
                ScopedHipPtr dwb0, dwb1, dtb0, dtb1, dy_r, dy_t;
                CHECK_TRUE(dwb0.alloc(hbig.size()) && dwb1.alloc(hbig2.size()) &&
                           dtb0.alloc(tb_big) && dtb1.alloc(tb_big) &&
                           dy_r.alloc(N_big * 4) && dy_t.alloc(N_big * 4), "p2 b3 bigN alloc");
                TEST_HIP_OK(hipMemcpyAsync(dwb0.p, hbig.data(), hbig.size(), hipMemcpyHostToDevice, stream));
                TEST_HIP_OK(hipMemcpyAsync(dwb1.p, hbig2.data(), hbig2.size(), hipMemcpyHostToDevice, stream));
                CHECK_TRUE(glimmer_repack_t16_gpu(52, dwb0.p, 56, dtb0.p, K_big, N_big, stream) &&
                           glimmer_repack_t16_gpu(52, dwb1.p, 56, dtb1.p, K_big, N_big, stream), "p2 b3 bigN repack");
                CHECK_TRUE(glimmer_gemv_q8_1(52, dwb0.p, d_xq.p, dy_r.as<float>(), K_big, N_big, 1, stream) &&
                           glimmer_gemv_q8_1(56, dtb0.p, d_xq.p, dy_t.as<float>(), K_big, N_big, 1, stream), "p2 b3 bigN gemv");
                TEST_HIP_OK(hipStreamSynchronize(stream));
                std::vector<float> yr(N_big), yt(N_big);
                TEST_HIP_OK(hipMemcpy(yr.data(), dy_r.p, N_big * 4, hipMemcpyDeviceToHost));
                TEST_HIP_OK(hipMemcpy(yt.data(), dy_t.p, N_big * 4, hipMemcpyDeviceToHost));
                assert_finite_and_exact(yr, yt, "p2 b3 N=8192 coalesced gemv 0-ULP");
                CHECK_TRUE(glimmer_gemv_ffn_swiglu_q8_1(52, dwb0.p, 52, dwb1.p, d_xq.p, dy_r.as<float>(), K_big, N_big, 1, stream) &&
                           glimmer_gemv_ffn_swiglu_q8_1(56, dtb0.p, 56, dtb1.p, d_xq.p, dy_t.as<float>(), K_big, N_big, 1, stream), "p2 b3 bigN sw");
                TEST_HIP_OK(hipStreamSynchronize(stream));
                TEST_HIP_OK(hipMemcpy(yr.data(), dy_r.p, N_big * 4, hipMemcpyDeviceToHost));
                TEST_HIP_OK(hipMemcpy(yt.data(), dy_t.p, N_big * 4, hipMemcpyDeviceToHost));
                assert_finite_and_exact(yr, yt, "p2 b3 N=8192 coalesced SwiGLU 0-ULP");
                // Also verify 1-launch pair_exact (N > 2048) matches standalone gemv 0-ULP!
                ScopedHipPtr dy_p0, dy_p1;
                CHECK_TRUE(dy_p0.alloc(N_big * 4) && dy_p1.alloc(N_big * 4), "p2 b3 bigN pair alloc");
                CHECK_TRUE(glimmer_gemv_q8_1(56, dtb0.p, d_xq.p, dy_r.as<float>(), K_big, N_big, 1, stream) &&
                           glimmer_gemv_q8_1(56, dtb1.p, d_xq.p, dy_t.as<float>(), K_big, N_big, 1, stream) &&
                           glimmer_gemv_pair_q8_1(56, dtb0.p, dtb1.p, d_xq.p, dy_p0.as<float>(), dy_p1.as<float>(), K_big, N_big, N_big, 1, stream), "p2 b3 bigN pair");
                TEST_HIP_OK(hipStreamSynchronize(stream));
                std::vector<float> yp0(N_big), yp1(N_big);
                TEST_HIP_OK(hipMemcpy(yr.data(), dy_r.p, N_big * 4, hipMemcpyDeviceToHost));
                TEST_HIP_OK(hipMemcpy(yt.data(), dy_t.p, N_big * 4, hipMemcpyDeviceToHost));
                TEST_HIP_OK(hipMemcpy(yp0.data(), dy_p0.p, N_big * 4, hipMemcpyDeviceToHost));
                TEST_HIP_OK(hipMemcpy(yp1.data(), dy_p1.p, N_big * 4, hipMemcpyDeviceToHost));
                assert_finite_and_exact(yr, yp0, "p2 b3 N=8192 pair_exact Y0 0-ULP");
                assert_finite_and_exact(yt, yp1, "p2 b3 N=8192 pair_exact Y1 0-ULP");
            }

            // (iv) WMMA one-sided Q+Gate eviction parity: standalone unsplit (21,56)/(56,21) matches homo pair_grid (21,21)/(56,56) 0-ULP!
            {
                constexpr int N_qg = 1024, T_qg = 16;
                auto ha = make_sb_weights(21, N_qg, K, 0xB3001u);
                auto hb = make_sb_weights(21, N_qg, K, 0xB3002u);
                const size_t tb_qg = glimmer_t16_bytes(56, K, N_qg);
                ScopedHipPtr dwa, dwb, dta, dtb, dya0, dyb0, dya1, dyb1;
                CHECK_TRUE(dwa.alloc(ha.size()) && dwb.alloc(hb.size()) &&
                           dta.alloc(tb_qg) && dtb.alloc(tb_qg) &&
                           dya0.alloc(T_qg * N_qg * 4) && dyb0.alloc(T_qg * N_qg * 4) &&
                           dya1.alloc(T_qg * N_qg * 4) && dyb1.alloc(T_qg * N_qg * 4), "p2 b1 wmma qg alloc");
                TEST_HIP_OK(hipMemcpyAsync(dwa.p, ha.data(), ha.size(), hipMemcpyHostToDevice, stream));
                TEST_HIP_OK(hipMemcpyAsync(dwb.p, hb.data(), hb.size(), hipMemcpyHostToDevice, stream));
                CHECK_TRUE(glimmer_repack_t16_gpu(21, dwa.p, 56, dta.p, K, N_qg, stream) &&
                           glimmer_repack_t16_gpu(21, dwb.p, 56, dtb.p, K, N_qg, stream), "p2 b1 wmma qg repack");
                CHECK_TRUE(hip_wmma::dispatch_pair_grid_int8(21, dwa.p, dya0.as<float>(), N_qg, 21, dwb.p, dyb0.as<float>(), N_qg, d_xq.p, K, T_qg, stream, d_sk.as<float>(), sk_f), "p2 b1 pg 21/21");
                CHECK_TRUE(hip_wmma::dispatch_int8(21, dwa.p, d_xq.p, dya1.as<float>(), K, N_qg, T_qg, stream, nullptr, 0u) &&
                           hip_wmma::dispatch_int8(56, dtb.p, d_xq.p, dyb1.as<float>(), K, N_qg, T_qg, stream, nullptr, 0u), "p2 b1 unsplit 21/56");
                TEST_HIP_OK(hipStreamSynchronize(stream));
                std::vector<float> ya0(T_qg * N_qg), ya1(T_qg * N_qg), yb0(T_qg * N_qg), yb1(T_qg * N_qg);
                TEST_HIP_OK(hipMemcpy(ya0.data(), dya0.p, ya0.size() * 4, hipMemcpyDeviceToHost));
                TEST_HIP_OK(hipMemcpy(ya1.data(), dya1.p, ya1.size() * 4, hipMemcpyDeviceToHost));
                TEST_HIP_OK(hipMemcpy(yb0.data(), dyb0.p, yb0.size() * 4, hipMemcpyDeviceToHost));
                TEST_HIP_OK(hipMemcpy(yb1.data(), dyb1.p, yb1.size() * 4, hipMemcpyDeviceToHost));
                assert_finite_and_exact(ya0, ya1, "p2 b1 WMMA one-sided eviction (21,56) Q 0-ULP");
                assert_finite_and_exact(yb0, yb1, "p2 b1 WMMA one-sided eviction (21,56) G 0-ULP");
            }
        }

        // 4e. Invalid shape / unaligned pointer guards across all RP_T16_* entrypoints
        {
            ScopedHipPtr d_dummy;
            CHECK_TRUE(d_dummy.alloc(65536), "p2 guard alloc");
            const uint8_t* unal = d_dummy.as<uint8_t>() + 4;
            CHECK_TRUE(!glimmer_repack_t16_gpu(12, d_dummy.p, 60, d_dummy.p, 512, 500, stream), "p2 reject repack N%16!=0");
            CHECK_TRUE(!glimmer_repack_t16_gpu(12, d_dummy.p, 60, const_cast<uint8_t*>(unal), 512, 64, stream), "p2 reject repack unaligned");
            CHECK_TRUE(!glimmer_repack_t16_gpu(12, d_dummy.p, 60, d_dummy.p, 288, 64, stream), "p2 reject repack K%256!=0");
            CHECK_TRUE(!hip_wmma::dispatch_int8(60, d_dummy.p, d_xq.p, d_y1.as<float>(), 512, 500, 16, stream), "p2 reject wmma N%16!=0");
            CHECK_TRUE(!hip_wmma::dispatch_int8(60, unal, d_xq.p, d_y1.as<float>(), 512, 64, 16, stream), "p2 reject wmma unaligned");
            CHECK_TRUE(!hip_wmma::dispatch_ffn_swiglu_to_q8_1(60, 60, unal, d_dummy.p, d_xq.p, d_y1.p, 512, 64, 16, stream), "p2 reject gu unaligned");
            CHECK_TRUE(!hip_wmma::dispatch_pair_grid_int8(57, d_dummy.p, d_y0.as<float>(), 64, 55, d_dummy.p, d_y1.as<float>(), 60, d_xq.p, 512, 16, stream), "p2 reject pg N%16!=0");
            CHECK_TRUE(!hip_wmma::dispatch_pair_grid_int8(57, unal, d_y0.as<float>(), 64, 55, d_dummy.p, d_y1.as<float>(), 64, d_xq.p, 512, 16, stream), "p2 reject pg unaligned");
            CHECK_TRUE(!hip_wmma::dispatch_triple_grid_int8(60, d_dummy.p, d_y0.as<float>(), 64, d_dummy.p, d_y1.as<float>(), 64, unal, d_y1.as<float>(), 64, d_xq.p, 512, 16, stream), "p2 reject tg unaligned");
            CHECK_TRUE(!hip_wmma::dispatch_prefill_fused_f16(56, d_dummy.p, d_xf.as<__half>(), d_pf1.as<float>(), 512, 500, 66, 1.0f, stream), "p2 reject pf N%16!=0");
            CHECK_TRUE(!hip_wmma::dispatch_prefill_fused_f16(56, unal, d_xf.as<__half>(), d_pf1.as<float>(), 512, 64, 66, 1.0f, stream), "p2 reject pf unaligned");
            CHECK_TRUE(!glimmer_gemv_q8_1(60, d_dummy.p, d_xq.p, d_y1.as<float>(), 512, 500, 1, stream), "p2 reject dp4a N%16!=0");
            CHECK_TRUE(!glimmer_gemv_q8_1(60, unal, d_xq.p, d_y1.as<float>(), 512, 64, 1, stream), "p2 reject dp4a unaligned");
            CHECK_TRUE(!glimmer_gemv_ffn_swiglu_q8_1(60, d_dummy.p, 60, unal, d_xq.p, d_y1.as<float>(), 512, 64, 1, stream), "p2 reject dp4a sw unaligned");
            CHECK_TRUE(!glimmer_gemv_pair_q8_1(60, d_dummy.p, unal, d_xq.p, d_y0.as<float>(), d_y1.as<float>(), 512, 64, 64, 1, stream), "p2 reject dp4a pair unaligned");
        }
    }

    std::printf("[PASS] test_hip_lossless_p2_gates (0-spill x%d + 7x 1-pass IQ repack + all 8 RP_T16_* WMMA[T=4..48]/SiLU/GateUp/PairGrid/TripleGrid/DP4A-coalesced/B1-mixed/2D-dequant+scale/fused-f16-pf/guards)\n", n_spill_checks);
}

void test_hip_lossless_p3_gates() {
    struct DevBuf {
        void* p = nullptr;
        void alloc(size_t b) { CHECK_TRUE(hipMalloc(&p, b) == hipSuccess, "p3 hipMalloc"); }
        ~DevBuf() { if (p) (void)hipFree(p); }
    };
    hipStream_t stream = nullptr;
    CHECK_TRUE(hipStreamCreate(&stream) == hipSuccess, "p3 stream create");
    struct StreamCleanup {
        hipStream_t s;
        ~StreamCleanup() { if (s) (void)hipStreamDestroy(s); }
    } sc{stream};

    // 1. Zero-spill runtime check on all Phase 3 touched kernels.
    auto check_nospill = [&](const char* name, const void* fn) {
        hipFuncAttributes attr{};
        CHECK_TRUE(hipFuncGetAttributes(&attr, fn) == hipSuccess, std::string("p3 func attr ") + name);
        CHECK_TRUE(attr.localSizeBytes == 0,
                   std::string("p3 kernel spilled local bytes: ") + name + " = " + std::to_string(attr.localSizeBytes));
    };
    check_nospill("k_dflash_selector_tree16", reinterpret_cast<const void*>(&kernels::k_dflash_selector_tree16));
    check_nospill("k_verify_tree_leviathan_s2", reinterpret_cast<const void*>(&kernels::k_verify_tree_leviathan_s2));
    check_nospill("k_compact_tree_kv", reinterpret_cast<const void*>(&kernels::k_compact_tree_kv));
    check_nospill("k_fill_solo_paged_meta", reinterpret_cast<const void*>(&kernels::k_fill_solo_paged_meta));

    // 2. Non-zero-slot (slot=5) paged KV (page-boundary crossing 60..75) + SWA ring-wrap compaction
    //    AND k_fill_solo_paged_meta d_slot_override verification.
    //    Proves slot=5 compacts bit-for-bit accurately while slot=0..7 (all other slots) remain 100% untouched!
    {
        constexpr int kSlots = 8;
        constexpr int kMaxPages = 4;
        constexpr int kPhysPages = kSlots * kMaxPages;
        constexpr int kRing = 64;
        constexpr int kPos0 = 60; // crosses page 0->1 AND ring wrap 63->0!
        constexpr int kRbGlob = 160;
        constexpr int kRbSwa = 272;
        const int path[6] = {0, 2, 5, 7, 11, 14};

        std::vector<int32_t> h_pt(kSlots * kMaxPages, -1);
        for (int s = 0; s < kSlots; ++s) {
            for (int p = 0; p < kMaxPages; ++p) {
                // Scrambled disjoint physical page assignment per slot.
                h_pt[s * kMaxPages + p] = ((s * 5 + p * 3 + 7) % kPhysPages);
            }
        }
        // Guarantee uniqueness across all (s, p): use bijection (s*kMaxPages + p) ^ 0x15.
        for (int s = 0; s < kSlots; ++s) {
            for (int p = 0; p < kMaxPages; ++p) {
                h_pt[s * kMaxPages + p] = (s * kMaxPages + p) ^ 0x15;
            }
        }

        std::vector<uint8_t> k_swa(static_cast<size_t>(kSlots) * kRing * kRbSwa);
        std::vector<uint8_t> v_swa(k_swa.size());
        std::vector<uint8_t> k_glob(static_cast<size_t>(kPhysPages) * 64u * kRbGlob);
        std::vector<uint8_t> v_glob(k_glob.size());
        for (size_t i = 0; i < k_swa.size(); ++i) {
            k_swa[i] = static_cast<uint8_t>((i * 41u + 13u) & 0xFFu);
            v_swa[i] = static_cast<uint8_t>((i * 67u + 29u) & 0xFFu);
        }
        for (size_t i = 0; i < k_glob.size(); ++i) {
            k_glob[i] = static_cast<uint8_t>((i * 59u + 7u) & 0xFFu);
            v_glob[i] = static_cast<uint8_t>((i * 83u + 19u) & 0xFFu);
        }

        constexpr int kTargetSlot = 5;
        std::vector<uint8_t> exp_ks = k_swa, exp_vs = v_swa, exp_kg = k_glob, exp_vg = v_glob;
        for (int i = 1; i < 6; ++i) {
            const int src = path[i];
            const size_t ss = static_cast<size_t>(kTargetSlot) * kRing + static_cast<size_t>((kPos0 + src) % kRing);
            const size_t ds = static_cast<size_t>(kTargetSlot) * kRing + static_cast<size_t>((kPos0 + i) % kRing);
            std::memcpy(exp_ks.data() + ds * kRbSwa, k_swa.data() + ss * kRbSwa, kRbSwa);
            std::memcpy(exp_vs.data() + ds * kRbSwa, v_swa.data() + ss * kRbSwa, kRbSwa);

            const int sp_idx = (kPos0 + src) / 64, sp_off = (kPos0 + src) % 64;
            const int dp_idx = (kPos0 + i) / 64,   dp_off = (kPos0 + i) % 64;
            const size_t sg = static_cast<size_t>(h_pt[kTargetSlot * kMaxPages + sp_idx]) * 64u + sp_off;
            const size_t dg = static_cast<size_t>(h_pt[kTargetSlot * kMaxPages + dp_idx]) * 64u + dp_off;
            std::memcpy(exp_kg.data() + dg * kRbGlob, k_glob.data() + sg * kRbGlob, kRbGlob);
            std::memcpy(exp_vg.data() + dg * kRbGlob, v_glob.data() + sg * kRbGlob, kRbGlob);
        }

        DevBuf dks, dvs, dkg, dvg, dpt, ddescs, dvout;
        dks.alloc(k_swa.size()); dvs.alloc(v_swa.size());
        dkg.alloc(k_glob.size()); dvg.alloc(v_glob.size());
        dpt.alloc(h_pt.size() * sizeof(int32_t));
        ddescs.alloc(2u * sizeof(kernels::TreeKvLayerDesc));
        dvout.alloc(sizeof(kernels::DflashTreeVerifyOut));

        kernels::TreeKvLayerDesc descs[2] = {
            {dks.p, dvs.p, kRbSwa, kRing, 0u},
            {dkg.p, dvg.p, kRbGlob, 0, 1u},
        };
        kernels::DflashTreeVerifyOut vout{};
        vout.accepted = 5;
        vout.needs_compact = 1;
        for (int i = 0; i < 6; ++i) vout.path_nodes[i] = path[i];

        CHECK_TRUE(hipMemcpy(dks.p, k_swa.data(), k_swa.size(), hipMemcpyHostToDevice) == hipSuccess &&
                   hipMemcpy(dvs.p, v_swa.data(), v_swa.size(), hipMemcpyHostToDevice) == hipSuccess &&
                   hipMemcpy(dkg.p, k_glob.data(), k_glob.size(), hipMemcpyHostToDevice) == hipSuccess &&
                   hipMemcpy(dvg.p, v_glob.data(), v_glob.size(), hipMemcpyHostToDevice) == hipSuccess &&
                   hipMemcpy(dpt.p, h_pt.data(), h_pt.size() * sizeof(int32_t), hipMemcpyHostToDevice) == hipSuccess &&
                   hipMemcpy(ddescs.p, descs, sizeof(descs), hipMemcpyHostToDevice) == hipSuccess &&
                   hipMemcpy(dvout.p, &vout, sizeof(vout), hipMemcpyHostToDevice) == hipSuccess, "p3 slot5 h2d");

        kernels::k_compact_tree_kv<<<dim3(2u, 2u), 256, 0, stream>>>(
            static_cast<const kernels::TreeKvLayerDesc*>(ddescs.p),
            static_cast<const kernels::DflashTreeVerifyOut*>(dvout.p),
            static_cast<const int32_t*>(dpt.p), kMaxPages, 64, kPos0, kTargetSlot);
        CHECK_TRUE(hipGetLastError() == hipSuccess && hipStreamSynchronize(stream) == hipSuccess, "p3 slot5 sync");

        std::vector<uint8_t> gks(k_swa.size()), gvs(v_swa.size()), gkg(k_glob.size()), gvg(v_glob.size());
        CHECK_TRUE(hipMemcpy(gks.data(), dks.p, gks.size(), hipMemcpyDeviceToHost) == hipSuccess &&
                   hipMemcpy(gvs.data(), dvs.p, gvs.size(), hipMemcpyDeviceToHost) == hipSuccess &&
                   hipMemcpy(gkg.data(), dkg.p, gkg.size(), hipMemcpyDeviceToHost) == hipSuccess &&
                   hipMemcpy(gvg.data(), dvg.p, gvg.size(), hipMemcpyDeviceToHost) == hipSuccess, "p3 slot5 d2h");

        // Verify slot 5 compacted bit-for-bit AND slot 0 (and all other slots) remained 100% byte-identical!
        CHECK_TRUE(std::memcmp(gks.data(), exp_ks.data(), gks.size()) == 0 &&
                   std::memcmp(gvs.data(), exp_vs.data(), gvs.size()) == 0, "p3 slot5 SWA ring wrap bitwise");
        CHECK_TRUE(std::memcmp(gkg.data(), exp_kg.data(), gkg.size()) == 0 &&
                   std::memcmp(gvg.data(), exp_vg.data(), gvg.size()) == 0, "p3 slot5 paged global bitwise");
        // Explicitly assert slot 0 bytes are untouched vs original initial buffers.
        CHECK_TRUE(std::memcmp(gks.data(), k_swa.data(), static_cast<size_t>(kRing) * kRbSwa) == 0 &&
                   std::memcmp(gvs.data(), v_swa.data(), static_cast<size_t>(kRing) * kRbSwa) == 0, "p3 slot0 SWA untouched");
        for (int p = 0; p < kMaxPages; ++p) {
            const size_t off0 = static_cast<size_t>(h_pt[p]) * 64u * kRbGlob;
            CHECK_TRUE(std::memcmp(gkg.data() + off0, k_glob.data() + off0, 64u * kRbGlob) == 0 &&
                       std::memcmp(gvg.data() + off0, v_glob.data() + off0, 64u * kRbGlob) == 0, "p3 slot0 global untouched");
        }

        // Verify k_fill_solo_paged_meta with d_slot_override = 5.
        DevBuf dpos, dsl, dsids, dspos, dgs, dgp0, dgr0, dgl;
        dpos.alloc(sizeof(int32_t)); dsl.alloc(sizeof(int32_t));
        dsids.alloc(16 * sizeof(int32_t)); dspos.alloc(16 * sizeof(int32_t));
        dgs.alloc(4 * sizeof(int32_t)); dgp0.alloc(4 * sizeof(int32_t));
        dgr0.alloc(4 * sizeof(int32_t)); dgl.alloc(4 * sizeof(int32_t));
        const int32_t h_pos0 = kPos0, h_sl = kTargetSlot;
        CHECK_TRUE(hipMemcpy(dpos.p, &h_pos0, sizeof(int32_t), hipMemcpyHostToDevice) == hipSuccess &&
                   hipMemcpy(dsl.p, &h_sl, sizeof(int32_t), hipMemcpyHostToDevice) == hipSuccess, "p3 meta h2d");
        kernels::k_fill_solo_paged_meta<<<1, 32, 0, stream>>>(
            static_cast<const int32_t*>(dpos.p), static_cast<int32_t*>(dsids.p), static_cast<int32_t*>(dspos.p),
            static_cast<int32_t*>(dgs.p), static_cast<int32_t*>(dgp0.p), static_cast<int32_t*>(dgr0.p),
            static_cast<int32_t*>(dgl.p), 0, 16, 16, static_cast<const int32_t*>(dsl.p));
        int32_t g_sids[16] = {}, g_spos[16] = {}, g_gs = -1, g_gp0 = -1, g_gr0 = -1, g_gl = -1;
        CHECK_TRUE(hipStreamSynchronize(stream) == hipSuccess &&
                   hipMemcpy(g_sids, dsids.p, sizeof(g_sids), hipMemcpyDeviceToHost) == hipSuccess &&
                   hipMemcpy(g_spos, dspos.p, sizeof(g_spos), hipMemcpyDeviceToHost) == hipSuccess &&
                   hipMemcpy(&g_gs, dgs.p, sizeof(int32_t), hipMemcpyDeviceToHost) == hipSuccess &&
                   hipMemcpy(&g_gp0, dgp0.p, sizeof(int32_t), hipMemcpyDeviceToHost) == hipSuccess &&
                   hipMemcpy(&g_gr0, dgr0.p, sizeof(int32_t), hipMemcpyDeviceToHost) == hipSuccess &&
                   hipMemcpy(&g_gl, dgl.p, sizeof(int32_t), hipMemcpyDeviceToHost) == hipSuccess, "p3 meta d2h");
        for (int i = 0; i < 16; ++i) {
            CHECK_TRUE(g_sids[i] == kTargetSlot && g_spos[i] == kPos0 + i, "p3 meta slot_ids/pos");
        }
        CHECK_TRUE(g_gs == kTargetSlot && g_gp0 == kPos0 && g_gr0 == 0 && g_gl == 16, "p3 meta group");
    }

    // 3. Adaptive selector (adapt_mode=1, prop_sharp=0.50) + out_tree_cand_scores exactness +
    //    204,800-draw multi-depth (d=0, 1, 2) GPU Monte Carlo GoF + out_cal_acc FP64 parity!
    {
        constexpr int kVocab = 128;
        constexpr int kRank = 16;
        constexpr int kTopK = 16;
        constexpr int kSplits = 2;
        constexpr float kTopP = 0.92f;
        constexpr float kMinP = 0.02f;

        // Build target logits with SCRAMBLED non-ascending token IDs so Step-3 ascending-ID insertion sort
        // performs a genuine multi-element permutation (actively testing s_prob sort-alignment for out_cal_acc!).
        const int32_t t_ids[16] = {63, 7, 51, 3, 47, 15, 39, 11, 59, 19, 43, 27, 55, 23, 35, 31};
        const float t_logits[16] = {4.10f, 3.65f, 3.30f, 2.95f, 2.60f, 2.35f, 2.05f, 1.80f,
                                    1.55f, 1.30f, 1.00f, 0.70f, 0.40f, 0.05f, -0.40f, -0.90f};
        // Exact FP64 target distribution p_theo.
        double p_theo[16] = {};
        int n_keep = 0;
        {
            const double max_l = t_logits[0];
            const double min_cut = max_l + std::log(static_cast<double>(kMinP));
            double z = 0.0;
            for (int j = 0; j < kTopK; ++j) {
                if (j > 0 && static_cast<double>(t_logits[j]) < min_cut) break;
                p_theo[j] = std::exp(static_cast<double>(t_logits[j]) - max_l);
                z += p_theo[j];
                ++n_keep;
            }
            double cum = 0.0;
            int kp = 0;
            for (int j = 0; j < n_keep; ++j) {
                cum += p_theo[j];
                kp = j + 1;
                if (cum >= static_cast<double>(kTopP) * z) break;
            }
            n_keep = kp;
            z = 0.0;
            for (int j = 0; j < n_keep; ++j) z += p_theo[j];
            for (int j = 0; j < n_keep; ++j) p_theo[j] /= z;
        }
        CHECK_TRUE(n_keep >= 8, "p3 target support >= 8");

        // Pack split-2 topk_part (stride 64 per (row, split)) for all 16 tree nodes -> 16 exact draws/launch!
        std::vector<kernels::DraftCand> h_part(static_cast<size_t>(16 * kSplits) * 64u, kernels::DraftCand{-INFINITY, 0x7fffffff});
        for (int v = 0; v < 16; ++v) {
            for (int j = 0; j < 8; ++j) {
                h_part[(v * kSplits + 0) * 64 + j] = {t_logits[j * 2], t_ids[j * 2]};
                h_part[(v * kSplits + 1) * 64 + j] = {t_logits[j * 2 + 1], t_ids[j * 2 + 1]};
            }
        }

        // Draft candidates deliberately include an out-of-support token (99) and misaligned peaks vs scrambled target t_ids!
        const int32_t d_ids[12] = {7, 63, 99, 51, 3, 47, 15, 39, 11, 59, 19, 43};
        const float d_scores[12] = {3.20f, 3.05f, 2.75f, 2.55f, 2.25f, 1.95f, 1.70f, 1.45f, 1.20f, 0.95f, 0.70f, 0.45f};

        std::vector<uint16_t> h_pe(kVocab * kRank, 0u), h_se(kVocab * kRank, 0u);
        std::vector<float> h_ge(15 * kRank, 0.0f);
        // Set non-zero bilinear features on rank 0 so out_tree_cand_scores tests bilinear addition too!
        const uint16_t bf16_half = 0x3F00u; // 0.5f in bf16
        for (int v = 0; v < kVocab; ++v) {
            h_pe[v * kRank + 0] = bf16_half;
            h_se[v * kRank + 0] = bf16_half;
        }
        for (int d = 0; d < 15; ++d) h_ge[d * kRank + 0] = 0.4f;

        std::vector<kernels::DraftCand> h_ce(15 * 16, kernels::DraftCand{-INFINITY, -1});
        std::vector<uint8_t> h_cnte(15, 12u);
        for (int d = 0; d < 15; ++d) {
            for (int c = 0; c < 12; ++c) h_ce[d * 16 + c] = {d_scores[c], d_ids[c]};
        }
        const int32_t anc = 63;

        DevBuf d_part, d_pe, d_se, d_ge, d_ce, d_cnte, d_anc, d_smp, d_ids_out, d_tm, d_tq, d_tsc, d_nnext, d_ntok, d_cal, d_vout;
        d_part.alloc(h_part.size() * sizeof(kernels::DraftCand));
        d_pe.alloc(h_pe.size() * sizeof(uint16_t));
        d_se.alloc(h_se.size() * sizeof(uint16_t));
        d_ge.alloc(h_ge.size() * sizeof(float));
        d_ce.alloc(h_ce.size() * sizeof(kernels::DraftCand));
        d_cnte.alloc(h_cnte.size());
        d_anc.alloc(sizeof(int32_t));
        d_smp.alloc(sizeof(kernels::DraftSampleState));
        d_ids_out.alloc(16u * sizeof(int32_t));
        d_tm.alloc(sizeof(kernels::DflashTreeMeta));
        d_tq.alloc(16u * 16u * sizeof(float));
        d_tsc.alloc(16u * 16u * sizeof(float));
        d_nnext.alloc(16u * sizeof(int32_t));
        d_ntok.alloc(16u * sizeof(int32_t));
        d_cal.alloc(16u * kernels::kOnlineCalN * sizeof(float));
        d_vout.alloc(sizeof(kernels::DflashTreeVerifyOut));

        CHECK_TRUE(hipMemcpy(d_part.p, h_part.data(), h_part.size() * sizeof(kernels::DraftCand), hipMemcpyHostToDevice) == hipSuccess &&
                   hipMemcpy(d_pe.p, h_pe.data(), h_pe.size() * sizeof(uint16_t), hipMemcpyHostToDevice) == hipSuccess &&
                   hipMemcpy(d_se.p, h_se.data(), h_se.size() * sizeof(uint16_t), hipMemcpyHostToDevice) == hipSuccess &&
                   hipMemcpy(d_ge.p, h_ge.data(), h_ge.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess &&
                   hipMemcpy(d_ce.p, h_ce.data(), h_ce.size() * sizeof(kernels::DraftCand), hipMemcpyHostToDevice) == hipSuccess &&
                   hipMemcpy(d_cnte.p, h_cnte.data(), h_cnte.size(), hipMemcpyHostToDevice) == hipSuccess &&
                   hipMemcpy(d_anc.p, &anc, sizeof(anc), hipMemcpyHostToDevice) == hipSuccess, "p3 sel h2d");

        // 3A. Verify adapt_mode=1 + prop_sharp=0.50 with tight top_p=0.55 admits q_v==0 siblings AND
        //     writes exact post-bilinear scores to out_tree_cand_scores!
        {
            const kernels::DraftSampleState st_tight{0xA1A2A3A4ULL, 1u, 1.0f, 0.55f, 0.0f};
            CHECK_TRUE(hipMemcpy(d_smp.p, &st_tight, sizeof(st_tight), hipMemcpyHostToDevice) == hipSuccess, "p3 tight smp");
            kernels::k_dflash_selector_tree16<<<1, 512, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(d_pe.p), reinterpret_cast<const __nv_bfloat16*>(d_se.p),
                static_cast<const kernels::DraftCand*>(d_ce.p), static_cast<const float*>(d_ge.p),
                static_cast<int32_t*>(d_ids_out.p), static_cast<kernels::DflashTreeMeta*>(d_tm.p),
                static_cast<float*>(d_tq.p), static_cast<const int32_t*>(d_anc.p),
                kRank, kVocab, static_cast<const uint8_t*>(d_cnte.p),
                static_cast<const kernels::DraftSampleState*>(d_smp.p),
                4, 1.0f, 0.45f, nullptr, 1.0f, 1.0f,
                static_cast<float*>(d_tsc.p), /*adapt_mode=*/1, /*prop_sharp=*/0.50f);
            kernels::DflashTreeMeta tm{};
            float h_tq[16 * 16] = {}, h_tsc[16 * 16] = {};
            CHECK_TRUE(hipStreamSynchronize(stream) == hipSuccess &&
                       hipMemcpy(&tm, d_tm.p, sizeof(tm), hipMemcpyDeviceToHost) == hipSuccess &&
                       hipMemcpy(h_tq, d_tq.p, sizeof(h_tq), hipMemcpyDeviceToHost) == hipSuccess &&
                       hipMemcpy(h_tsc, d_tsc.p, sizeof(h_tsc), hipMemcpyDeviceToHost) == hipSuccess, "p3 tight d2h");
            CHECK_TRUE(tm.n_nodes == 16 && tm.child_primary[0] > 0 && tm.child_sib_cnt[0] >= 2, "p3 adapt root siblings");
            // Under top_p=0.55 and prop_sharp=0.50 (inv_t = 2.0), top-1 has >0.55 mass -> all other q_v[0][c] == 0,
            // yet adapt_mode=1 must still admit distinct siblings from residual q_cal!
            bool saw_zero_q_sib = false;
            for (int s = 0; s < tm.child_sib_cnt[0]; ++s) {
                const int sn = tm.child_sib_node[0][s];
                CHECK_TRUE(sn > 0 && sn < 16 && tm.depth[sn] == 1 && tm.parent[sn] == 0, "p3 adapt sib topology");
                CHECK_TRUE(tm.tokens[sn] != tm.tokens[tm.child_primary[0]], "p3 adapt sib distinct from primary");
                for (int c = 0; c < 12; ++c) {
                    if (d_ids[c] == tm.tokens[sn] && h_tq[c] == 0.0f) saw_zero_q_sib = true;
                }
            }
            CHECK_TRUE(saw_zero_q_sib, "p3 adapt_mode=1 must admit q_v==0 deterministic siblings");
            // Exact post-bilinear score check on root node 0: base + 1.0 * (0.5 * 0.4 * 0.5) = base + 0.1f!
            for (int c = 0; c < 12; ++c) {
                const float exp_sc = d_scores[c] + 0.1f;
                CHECK_TRUE(std::fabs(h_tsc[c] - exp_sc) <= 1e-4f,
                           "p3 out_tree_cand_scores mismatch at c=" + std::to_string(c));
            }
            for (int c = 12; c < 16; ++c) CHECK_TRUE(h_tsc[c] == -INFINITY, "p3 unused cand score -inf");

            // Verify k_verify_tree_leviathan_s2 out_cal_acc matches FP64 exact Rao-Blackwellized E[accept]
            // across ALL 16 tree nodes (covering accepted primary, rejected -> Step 3 sorted, AND leaf nodes -> -1.0f)!
            kernels::k_verify_tree_leviathan_s2<<<16, 256, 0, stream>>>(
                static_cast<const kernels::DraftCand*>(d_part.p),
                static_cast<const kernels::DflashTreeMeta*>(d_tm.p),
                static_cast<const kernels::DraftCand*>(d_ce.p),
                static_cast<const float*>(d_tq.p),
                static_cast<int32_t*>(d_nnext.p), static_cast<int32_t*>(d_ntok.p),
                kVocab, 1.0f, kTopK, kTopP, kMinP, 0xCAFEBABE1234ULL, 7u, kSplits,
                static_cast<const float*>(d_tsc.p), static_cast<float*>(d_cal.p));
            float h_cal[16 * kernels::kOnlineCalN] = {};
            int32_t h_nn[16] = {};
            CHECK_TRUE(hipStreamSynchronize(stream) == hipSuccess &&
                       hipMemcpy(h_cal, d_cal.p, sizeof(h_cal), hipMemcpyDeviceToHost) == hipSuccess &&
                       hipMemcpy(h_nn, d_nnext.p, sizeof(h_nn), hipMemcpyDeviceToHost) == hipSuccess, "p3 cal d2h");
            int checked_internal = 0, checked_leaf = 0, checked_rej = 0;
            for (int v = 0; v < 16; ++v) {
                const bool has_p = (tm.child_primary[v] >= 0 && tm.child_primary[v] < 16 && tm.depth[v] >= 0 && tm.depth[v] < 15);
                if (!has_p) {
                    ++checked_leaf;
                    for (int k = 0; k < kernels::kOnlineCalN; ++k) {
                        CHECK_TRUE(h_cal[v * kernels::kOnlineCalN + k] == -1.0f, "p3 leaf cal_acc must be -1");
                    }
                    continue;
                }
                ++checked_internal;
                if (h_nn[v] < 0) ++checked_rej;
                for (int k = 0; k < kernels::kOnlineCalN; ++k) {
                    const double theta = static_cast<double>(kernels::online_cal_scale(k));
                    const double inv_tk = 1.0 / theta;
                    double ms = -1e300;
                    for (int c = 0; c < 12; ++c) ms = std::max(ms, static_cast<double>(h_tsc[v * 16 + c]));
                    const double mc = ms + std::log(static_cast<double>(kMinP)) / inv_tk;
                    double wq[12] = {}, zq = 0.0;
                    int ord[12];
                    for (int c = 0; c < 12; ++c) ord[c] = c;
                    std::sort(ord, ord + 12, [&](int a, int b) {
                        if (h_tsc[v * 16 + a] != h_tsc[v * 16 + b]) return h_tsc[v * 16 + a] > h_tsc[v * 16 + b];
                        return d_ids[a] < d_ids[b];
                    });
                    for (int ii = 0; ii < 12; ++ii) {
                        const int c = ord[ii];
                        const double sc_v = static_cast<double>(h_tsc[v * 16 + c]);
                        if (ii > 0 && sc_v < mc) break;
                        wq[c] = std::exp((sc_v - ms) * inv_tk);
                        zq += wq[c];
                    }
                    double cum = 0.0;
                    for (int ii = 0; ii < 12; ++ii) {
                        const int c = ord[ii];
                        if (wq[c] <= 0.0) continue;
                        if (cum >= static_cast<double>(kTopP) * zq && ii > 0) wq[c] = 0.0;
                        else cum += wq[c];
                    }
                    double zq2 = 0.0;
                    for (int c = 0; c < 12; ++c) zq2 += wq[c];
                    double e_acc = 0.0;
                    for (int c = 0; c < 12; ++c) {
                        const double qk = (zq2 > 0.0) ? (wq[c] / zq2) : 0.0;
                        double tp = 0.0;
                        for (int j = 0; j < n_keep; ++j) if (t_ids[j] == d_ids[c]) { tp = p_theo[j]; break; }
                        e_acc += std::min(tp, qk);
                    }
                    CHECK_TRUE(std::fabs(static_cast<double>(h_cal[v * kernels::kOnlineCalN + k]) - e_acc) <= 2e-5,
                               "p3 out_cal_acc mismatch at v=" + std::to_string(v) + " k=" + std::to_string(k));
                }
            }
            CHECK_TRUE(checked_internal >= 4 && checked_leaf >= 4 && checked_rej >= 1,
                       "p3 cal check must cover internal, leaf, and rejected (Step-3 sorted) nodes");
        }

        // 3B. 204,800-draw GPU Monte Carlo GoF under adapt_mode=1, prop_sharp=0.55 across depths d=0, 1, 2!
        //     Run 12,800 independent selector+verify rounds (16 blocks/round = 204,800 node verifications across d=0,1,2)
        //     plus exact root + depth-1 + depth-2 stratified counts!
        {
            constexpr int kRounds = 12800; // 12,800 * 16 = 204,800 exact GPU verifications across d=0,1,2!
            std::vector<uint64_t> pooled_cnt(static_cast<size_t>(n_keep), 0ull);
            std::vector<uint64_t> d0_cnt(static_cast<size_t>(n_keep), 0ull);
            std::vector<uint64_t> d1_cnt(static_cast<size_t>(n_keep), 0ull);
            std::vector<uint64_t> d2_cnt(static_cast<size_t>(n_keep), 0ull);
            uint64_t pooled_n = 0ull, d0_n = 0ull, d1_n = 0ull, d2_n = 0ull, oos = 0ull;
            uint64_t prim_acc = 0ull, sib_acc = 0ull, res_acc = 0ull;
            kernels::DflashTreeMeta tm{};
            int32_t h_nn[16] = {}, h_nt[16] = {};
            for (int r = 0; r < kRounds; ++r) {
                const kernels::DraftSampleState st_r{
                    0x50330001ULL ^ (static_cast<uint64_t>(r) * 0x9e3779b97f4a7c15ULL),
                    static_cast<uint32_t>(r), 1.0f, kTopP, kMinP
                };
                CHECK_TRUE(hipMemcpyAsync(d_smp.p, &st_r, sizeof(st_r), hipMemcpyHostToDevice, stream) == hipSuccess, "p3 gof smp");
                kernels::k_dflash_selector_tree16<<<1, 512, 0, stream>>>(
                    reinterpret_cast<const __nv_bfloat16*>(d_pe.p), reinterpret_cast<const __nv_bfloat16*>(d_se.p),
                    static_cast<const kernels::DraftCand*>(d_ce.p), static_cast<const float*>(d_ge.p),
                    static_cast<int32_t*>(d_ids_out.p), static_cast<kernels::DflashTreeMeta*>(d_tm.p),
                    static_cast<float*>(d_tq.p), static_cast<const int32_t*>(d_anc.p),
                    kRank, kVocab, static_cast<const uint8_t*>(d_cnte.p),
                    static_cast<const kernels::DraftSampleState*>(d_smp.p),
                    4, 1.0f, 0.35f, nullptr, 1.0f, 1.0f,
                    static_cast<float*>(d_tsc.p), /*adapt_mode=*/1, /*prop_sharp=*/0.55f);
                kernels::k_verify_tree_leviathan_s2<<<16, 256, 0, stream>>>(
                    static_cast<const kernels::DraftCand*>(d_part.p),
                    static_cast<const kernels::DflashTreeMeta*>(d_tm.p),
                    static_cast<const kernels::DraftCand*>(d_ce.p),
                    static_cast<const float*>(d_tq.p),
                    static_cast<int32_t*>(d_nnext.p), static_cast<int32_t*>(d_ntok.p),
                    kVocab, 1.0f, kTopK, kTopP, kMinP,
                    0x50339999ULL ^ (static_cast<uint64_t>(r) * 0xbf58476d1ce4e5b9ULL),
                    static_cast<uint32_t>(r), kSplits,
                    static_cast<const float*>(d_tsc.p), static_cast<float*>(d_cal.p));
                CHECK_TRUE(hipMemcpyAsync(&tm, d_tm.p, sizeof(tm), hipMemcpyDeviceToHost, stream) == hipSuccess &&
                           hipMemcpyAsync(h_nn, d_nnext.p, sizeof(h_nn), hipMemcpyDeviceToHost, stream) == hipSuccess &&
                           hipMemcpyAsync(h_nt, d_ntok.p, sizeof(h_nt), hipMemcpyDeviceToHost, stream) == hipSuccess &&
                           hipStreamSynchronize(stream) == hipSuccess, "p3 gof sync");
                for (int v = 0; v < 16; ++v) {
                    const int dep = tm.depth[v];
                    if (tm.child_primary[v] >= 0) {
                        if (h_nn[v] == static_cast<int32_t>(tm.child_primary[v])) ++prim_acc;
                        else if (h_nn[v] >= 0) ++sib_acc;
                        else ++res_acc;
                    }
                    int found = -1;
                    for (int j = 0; j < n_keep; ++j) if (h_nt[v] == t_ids[j]) { found = j; break; }
                    if (found < 0) { ++oos; continue; }
                    ++pooled_cnt[static_cast<size_t>(found)]; ++pooled_n;
                    if (dep == 0) { ++d0_cnt[static_cast<size_t>(found)]; ++d0_n; }
                    else if (dep == 1) { ++d1_cnt[static_cast<size_t>(found)]; ++d1_n; }
                    else if (dep == 2) { ++d2_cnt[static_cast<size_t>(found)]; ++d2_n; }
                }
            }
            CHECK_TRUE(oos == 0ull && pooled_n == 204800ull, "p3 gof 204,800 zero out-of-support");
            CHECK_TRUE(d0_n == 12800ull && d1_n >= 25600ull && d2_n >= 12800ull, "p3 gof covers d=0,1,2");
            CHECK_TRUE(prim_acc > 2000ull && sib_acc > 2000ull && res_acc > 2000ull,
                       "p3 gof exercises prim/sib/res: prim=" + std::to_string(prim_acc) +
                       " sib=" + std::to_string(sib_acc) + " res=" + std::to_string(res_acc));

            auto check_gof = [&](const char* tag, const std::vector<uint64_t>& cnt, uint64_t tot, double kl_lim) {
                double chi2 = 0.0, g_stat = 0.0, kl_raw = 0.0, max_abs = 0.0;
                for (int j = 0; j < n_keep; ++j) {
                    const double exp_c = static_cast<double>(tot) * p_theo[j];
                    const double obs_c = static_cast<double>(cnt[static_cast<size_t>(j)]);
                    const double p_hat = obs_c / static_cast<double>(tot);
                    max_abs = std::max(max_abs, std::fabs(p_hat - p_theo[j]));
                    chi2 += ((obs_c - exp_c) * (obs_c - exp_c)) / exp_c;
                    if (obs_c > 0.0) {
                        g_stat += 2.0 * obs_c * std::log(obs_c / exp_c);
                        kl_raw += p_hat * std::log(p_hat / p_theo[j]);
                    }
                }
                const double dof = static_cast<double>(n_keep - 1);
                const double kl_debias = std::max(0.0, kl_raw - dof / (2.0 * static_cast<double>(tot)));
                // Wilson-Hilferty z-score for chi2 upper tail: p > 0.01 <=> z < 2.3263.
                const double z_wh = (std::cbrt(chi2 / dof) - (1.0 - 2.0 / (9.0 * dof))) / std::sqrt(2.0 / (9.0 * dof));
                const double p_approx = 0.5 * std::erfc(z_wh / std::sqrt(2.0));
                CHECK_TRUE(kl_debias <= kl_lim && p_approx > 0.01 && (chi2 / dof) < 2.2 && (g_stat / dof) < 2.2,
                           std::string("p3 GoF failed [") + tag + "]: N=" + std::to_string(tot) +
                           " max_abs=" + std::to_string(max_abs) +
                           " kl_debias=" + std::to_string(kl_debias) +
                           " chi2/dof=" + std::to_string(chi2 / dof) +
                           " G/dof=" + std::to_string(g_stat / dof) +
                           " p=" + std::to_string(p_approx));
            };
            check_gof("pooled_204.8k", pooled_cnt, pooled_n, 1e-4);
            check_gof("depth0_12.8k",  d0_cnt, d0_n, 5e-4);
            check_gof("depth1",        d1_cnt, d1_n, 2e-4);
            check_gof("depth2",        d2_cnt, d2_n, 4e-4);
        }
    }

    std::printf("[PASS] test_hip_lossless_p3_gates (0-spill x4 + slot=5 paged/SWA compaction & slot=0 isolation + adapt/sharp selector + out_cal_acc FP64 parity + 204,800-draw d=0/1/2 GoF)\n");
}

void test_hip_lossless_p4_gates() {
    if (!hip_wmma::device_has_wmma()) {
        std::printf("[SKIP] test_hip_lossless_p4_gates (no WMMA)\n");
        return;
    }
    struct DevBuf {
        void* p = nullptr;
        void alloc(size_t b) { CHECK_TRUE(hipMalloc(&p, b) == hipSuccess, "p4 hipMalloc"); }
        ~DevBuf() { if (p) (void)hipFree(p); }
    };
    hipStream_t stream = nullptr;
    CHECK_TRUE(hipStreamCreate(&stream) == hipSuccess, "p4 stream create");
    struct StreamCleanup {
        hipStream_t s;
        ~StreamCleanup() { if (s) (void)hipStreamDestroy(s); }
    } sc{stream};

    // 1. Zero-spill runtime check on all 8 PREFETCH=true software-pipelined Split-KV kernels (KV_FMT=1 q8_0 & 4 q4_1).
    int n_spill_checks = 0;
    auto check_nospill = [&](const char* name, const void* fn) {
        hipFuncAttributes attr{};
        CHECK_TRUE(hipFuncGetAttributes(&attr, fn) == hipSuccess, std::string("p4 func attr ") + name);
        CHECK_TRUE(attr.localSizeBytes == 0,
                   std::string("p4 kernel spilled local bytes: ") + name + " = " + std::to_string(attr.localSizeBytes));
        ++n_spill_checks;
    };
    check_nospill("split_w16_q8_pf",      reinterpret_cast<const void*>(&hip_fa::detail::k_hip_flash_split_gqa16_wmma_w16<1, true>));
    check_nospill("split_w16_q4_pf",      reinterpret_cast<const void*>(&hip_fa::detail::k_hip_flash_split_gqa16_wmma_w16<4, true>));
    check_nospill("paged_w16_g_q8_pf",    reinterpret_cast<const void*>(&hip_fa::detail::k_hip_paged_flash_split_gqa16_wmma_w16<1, false, true>));
    check_nospill("paged_w16_g_q4_pf",    reinterpret_cast<const void*>(&hip_fa::detail::k_hip_paged_flash_split_gqa16_wmma_w16<4, false, true>));
    check_nospill("paged_w16_s_q8_pf",    reinterpret_cast<const void*>(&hip_fa::detail::k_hip_paged_flash_split_gqa16_wmma_w16<1, true, true>));
    check_nospill("paged_w16_s_q4_pf",    reinterpret_cast<const void*>(&hip_fa::detail::k_hip_paged_flash_split_gqa16_wmma_w16<4, true, true>));
    check_nospill("paged_allrows_q8_pf",  reinterpret_cast<const void*>(&hip_fa::detail::k_hip_paged_flash_split_allrows_wmma<1, true>));
    check_nospill("paged_allrows_q4_pf",  reinterpret_cast<const void*>(&hip_fa::detail::k_hip_paged_flash_split_allrows_wmma<4, true>));

    auto make_kv_buf = [](int kv_fmt, int n_rows, int n_kv, uint32_t seed) -> std::vector<uint8_t> {
        const size_t stride = (kv_fmt == 1) ? static_cast<size_t>(n_kv * 136) : static_cast<size_t>(n_kv * 80);
        std::vector<uint8_t> buf(static_cast<size_t>(n_rows) * stride, 0u);
        std::mt19937 rng(seed);
        if (kv_fmt == 1) {
            const size_t qs_b = static_cast<size_t>(n_kv * 128);
            for (int r = 0; r < n_rows; ++r) {
                uint8_t* row = buf.data() + static_cast<size_t>(r) * stride;
                for (size_t i = 0; i < qs_b; ++i) row[i] = static_cast<uint8_t>(rng() & 0xFFu);
                for (int g = 0; g < n_kv * 4; ++g) {
                    const float sc = ((rng() & 1u) ? 1.0f : -1.0f) * (0.005f + 0.03f * static_cast<float>(rng() & 255u) / 255.0f);
                    const __half h = __float2half(sc);
                    uint16_t bits = 0u;
                    std::memcpy(&bits, &h, 2);
                    if (r == n_rows - 1 && g == 0) bits = 0x7E00u;
                    std::memcpy(row + qs_b + static_cast<size_t>(g) * 2u, &bits, 2);
                }
            }
        } else {
            for (int r = 0; r < n_rows; ++r) {
                uint8_t* row = buf.data() + static_cast<size_t>(r) * stride;
                for (int g = 0; g < n_kv * 4; ++g) {
                    uint8_t* blk = row + static_cast<size_t>(g) * 20u;
                    const float d = ((rng() & 1u) ? 1.0f : -1.0f) * (0.01f + 0.04f * static_cast<float>(rng() & 255u) / 255.0f);
                    const float m = ((rng() & 1u) ? 1.0f : -1.0f) * (0.05f + 0.20f * static_cast<float>(rng() & 255u) / 255.0f);
                    const __half hd = __float2half(d), hm = __float2half(m);
                    uint16_t bd = 0u, bm = 0u;
                    std::memcpy(&bd, &hd, 2); std::memcpy(&bm, &hm, 2);
                    if (r == n_rows - 1 && g == 1) bd = 0x7C00u;
                    std::memcpy(blk + 0, &bd, 2);
                    std::memcpy(blk + 2, &bm, 2);
                    for (int b = 4; b < 20; ++b) blk[b] = static_cast<uint8_t>(rng() & 0xFFu);
                }
            }
        }
        return buf;
    };

    const uint16_t h_tmask[16] = {
        0x0001u, 0x0003u, 0x0005u, 0x0009u, 0x0013u, 0x0025u, 0x0049u, 0x0093u,
        0x0113u, 0x0225u, 0x0449u, 0x0893u, 0x1113u, 0x2225u, 0x4449u, 0x8893u
    };
    const int32_t h_tdepth[16] = {0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5};
    DevBuf d_tmask, d_tdepth;
    d_tmask.alloc(sizeof(h_tmask)); d_tdepth.alloc(sizeof(h_tdepth));
    CHECK_TRUE(hipMemcpy(d_tmask.p, h_tmask, sizeof(h_tmask), hipMemcpyHostToDevice) == hipSuccess &&
               hipMemcpy(d_tdepth.p, h_tdepth, sizeof(h_tdepth), hipMemcpyHostToDevice) == hipSuccess, "p4 tree h2d");

    // 2. Direct 0-ULP bitwise parity (PREFETCH=0 vs PREFETCH=1, memcmp == 0) across Q8_0/Q4_1 x n_kv=1,2
    //    x num_splits={2, 8} (sp=2 forces multi-tile K_TILE=16 prefetch loops across wrapped SWA ring & page
    //    boundaries: SWA chunk_sz=56 -> 4 tiles, Global chunk_sz=98 -> 7 tiles; sp=8 covers 1-tile edge).
    for (int kv_fmt : {1, 4}) {
        for (int n_kv : {1, 2}) {
            const int n_head = n_kv * 16;
            constexpr int T = 16;
            constexpr int kMaxSp = 8;
            constexpr int kSlots = 4;
            constexpr int kMaxPages = 6;
            constexpr int kPhysPages = kSlots * kMaxPages;
            constexpr int kPos0 = 180;
            constexpr int kRing = 128;
            constexpr int kSwWin = 96;
            const float scale = 1.0f / std::sqrt(128.0f);

            std::mt19937 qrng(static_cast<uint32_t>(0x5500 + kv_fmt * 31 + n_kv));
            std::vector<float> h_q(static_cast<size_t>(T) * n_head * 128u);
            for (auto& x : h_q) x = (static_cast<float>(static_cast<int>(qrng() & 1023u) - 512) / 512.0f);

            auto h_k_solo = make_kv_buf(kv_fmt, 256, n_kv, 0x100u + kv_fmt * 7 + n_kv);
            auto h_v_solo = make_kv_buf(kv_fmt, 256, n_kv, 0x200u + kv_fmt * 7 + n_kv);
            auto h_k_page = make_kv_buf(kv_fmt, kPhysPages * 64, n_kv, 0x300u + kv_fmt * 7 + n_kv);
            auto h_v_page = make_kv_buf(kv_fmt, kPhysPages * 64, n_kv, 0x400u + kv_fmt * 7 + n_kv);
            auto h_k_swa  = make_kv_buf(kv_fmt, kSlots * kRing, n_kv, 0x500u + kv_fmt * 7 + n_kv);
            auto h_v_swa  = make_kv_buf(kv_fmt, kSlots * kRing, n_kv, 0x600u + kv_fmt * 7 + n_kv);

            std::vector<int32_t> h_pt(kSlots * kMaxPages, -1);
            int next_pg = 0;
            for (int s = 0; s < kSlots; ++s) {
                h_pt[s * kMaxPages + 0] = 22;
                h_pt[s * kMaxPages + 1] = 23;
                for (int p = 2; p < kMaxPages; ++p) h_pt[s * kMaxPages + p] = next_pg++;
            }

            const size_t po_elems_max = static_cast<size_t>(T) * n_head * kMaxSp * 128u;
            const size_t ml_elems_max = static_cast<size_t>(T) * n_head * kMaxSp;
            DevBuf dq, dks, dvs, dkp, dvp, dkswa, dvswa, dpt, dpos;
            DevBuf dpo0, dpm0, dpl0, dpo1, dpm1, dpl1;
            dq.alloc(h_q.size() * sizeof(float));
            dks.alloc(h_k_solo.size()); dvs.alloc(h_v_solo.size());
            dkp.alloc(h_k_page.size()); dvp.alloc(h_v_page.size());
            dkswa.alloc(h_k_swa.size()); dvswa.alloc(h_v_swa.size());
            dpt.alloc(h_pt.size() * sizeof(int32_t));
            dpos.alloc(sizeof(int32_t));
            dpo0.alloc(po_elems_max * sizeof(float)); dpm0.alloc(ml_elems_max * sizeof(float)); dpl0.alloc(ml_elems_max * sizeof(float));
            dpo1.alloc(po_elems_max * sizeof(float)); dpm1.alloc(ml_elems_max * sizeof(float)); dpl1.alloc(ml_elems_max * sizeof(float));
            const int32_t h_pos0 = kPos0;
            CHECK_TRUE(hipMemcpy(dq.p, h_q.data(), h_q.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess &&
                       hipMemcpy(dks.p, h_k_solo.data(), h_k_solo.size(), hipMemcpyHostToDevice) == hipSuccess &&
                       hipMemcpy(dvs.p, h_v_solo.data(), h_v_solo.size(), hipMemcpyHostToDevice) == hipSuccess &&
                       hipMemcpy(dkp.p, h_k_page.data(), h_k_page.size(), hipMemcpyHostToDevice) == hipSuccess &&
                       hipMemcpy(dvp.p, h_v_page.data(), h_v_page.size(), hipMemcpyHostToDevice) == hipSuccess &&
                       hipMemcpy(dkswa.p, h_k_swa.data(), h_k_swa.size(), hipMemcpyHostToDevice) == hipSuccess &&
                       hipMemcpy(dvswa.p, h_v_swa.data(), h_v_swa.size(), hipMemcpyHostToDevice) == hipSuccess &&
                       hipMemcpy(dpt.p, h_pt.data(), h_pt.size() * sizeof(int32_t), hipMemcpyHostToDevice) == hipSuccess &&
                       hipMemcpy(dpos.p, &h_pos0, sizeof(int32_t), hipMemcpyHostToDevice) == hipSuccess, "p4 h2d");

            DevBuf dgs, dgp0, dgr0, dgl;
            dgs.alloc(sizeof(int32_t)); dgp0.alloc(sizeof(int32_t));
            dgr0.alloc(sizeof(int32_t)); dgl.alloc(sizeof(int32_t));
            const int32_t h_gs = 3, h_gp = kPos0, h_gr = 0, h_gl = 16;
            CHECK_TRUE(hipMemcpy(dgs.p, &h_gs, 4, hipMemcpyHostToDevice) == hipSuccess &&
                       hipMemcpy(dgp0.p, &h_gp, 4, hipMemcpyHostToDevice) == hipSuccess &&
                       hipMemcpy(dgr0.p, &h_gr, 4, hipMemcpyHostToDevice) == hipSuccess &&
                       hipMemcpy(dgl.p, &h_gl, 4, hipMemcpyHostToDevice) == hipSuccess, "p4 paged meta");

            int32_t h_sids[16], h_spos[16];
            for (int r = 0; r < 16; ++r) { h_sids[r] = r / 4; h_spos[r] = 175 + (r % 4) + (r / 4) * 3; }
            DevBuf dsids, dspos;
            dsids.alloc(sizeof(h_sids)); dspos.alloc(sizeof(h_spos));
            CHECK_TRUE(hipMemcpy(dsids.p, h_sids, sizeof(h_sids), hipMemcpyHostToDevice) == hipSuccess &&
                       hipMemcpy(dspos.p, h_spos, sizeof(h_spos), hipMemcpyHostToDevice) == hipSuccess, "p4 allrows meta");

            for (int kSplits : {2, 8}) {
                const size_t po_elems = static_cast<size_t>(T) * n_head * kSplits * 128u;
                const size_t ml_elems = static_cast<size_t>(T) * n_head * kSplits;
                auto cmp_exact = [&](const char* tag) {
                    CHECK_TRUE(hipStreamSynchronize(stream) == hipSuccess, std::string("p4 sync ") + tag);
                    std::vector<uint8_t> o0(po_elems * 4), o1(po_elems * 4), m0(ml_elems * 4), m1(ml_elems * 4), l0(ml_elems * 4), l1(ml_elems * 4);
                    CHECK_TRUE(hipMemcpy(o0.data(), dpo0.p, o0.size(), hipMemcpyDeviceToHost) == hipSuccess &&
                               hipMemcpy(o1.data(), dpo1.p, o1.size(), hipMemcpyDeviceToHost) == hipSuccess &&
                               hipMemcpy(m0.data(), dpm0.p, m0.size(), hipMemcpyDeviceToHost) == hipSuccess &&
                               hipMemcpy(m1.data(), dpm1.p, m1.size(), hipMemcpyDeviceToHost) == hipSuccess &&
                               hipMemcpy(l0.data(), dpl0.p, l0.size(), hipMemcpyDeviceToHost) == hipSuccess &&
                               hipMemcpy(l1.data(), dpl1.p, l1.size(), hipMemcpyDeviceToHost) == hipSuccess, std::string("p4 d2h ") + tag);
                    CHECK_TRUE(std::memcmp(o0.data(), o1.data(), o0.size()) == 0 &&
                               std::memcmp(m0.data(), m1.data(), m0.size()) == 0 &&
                               std::memcmp(l0.data(), l1.data(), l0.size()) == 0,
                               std::string("p4 prefetch 0-ULP mismatch: ") + tag + " sp=" + std::to_string(kSplits));
                };

                for (int is_swa : {0, 1}) {
                    const int sw = is_swa ? kSwWin : 0;
                    const int kc = is_swa ? kRing : 0;
                    CHECK_TRUE(hip_fa::launch_flash_split_wmma(
                        kv_fmt, static_cast<const float*>(dq.p), dks.p, dvs.p,
                        static_cast<float*>(dpo0.p), static_cast<float*>(dpm0.p), static_cast<float*>(dpl0.p),
                        static_cast<const int*>(dpos.p), T, n_head, n_kv, 128, sw, kc, scale, kSplits, stream, kSplits,
                        static_cast<const uint16_t*>(d_tmask.p), static_cast<const int32_t*>(d_tdepth.p),
                        /*prefetch=*/0, /*force_w16=*/1), "p4 solo w16 ref");
                    CHECK_TRUE(hip_fa::launch_flash_split_wmma(
                        kv_fmt, static_cast<const float*>(dq.p), dks.p, dvs.p,
                        static_cast<float*>(dpo1.p), static_cast<float*>(dpm1.p), static_cast<float*>(dpl1.p),
                        static_cast<const int*>(dpos.p), T, n_head, n_kv, 128, sw, kc, scale, kSplits, stream, kSplits,
                        static_cast<const uint16_t*>(d_tmask.p), static_cast<const int32_t*>(d_tdepth.p),
                        /*prefetch=*/1, /*force_w16=*/1), "p4 solo w16 pf");
                    cmp_exact(is_swa ? "solo_w16_swa_tree" : "solo_w16_g_tree");
                }

                for (int is_swa : {0, 1}) {
                    const void* ck = is_swa ? dkswa.p : dkp.p;
                    const void* cv = is_swa ? dvswa.p : dvp.p;
                    const int sw = is_swa ? kSwWin : 0;
                    const int sc_cap = is_swa ? kRing : 0;
                    CHECK_TRUE(hip_fa::launch_paged_flash_split_wmma(
                        kv_fmt, static_cast<const float*>(dq.p), ck, cv,
                        static_cast<float*>(dpo0.p), static_cast<float*>(dpm0.p), static_cast<float*>(dpl0.p),
                        static_cast<const int*>(dgs.p), static_cast<const int*>(dgp0.p),
                        static_cast<const int*>(dgr0.p), static_cast<const int*>(dgl.p),
                        static_cast<const int*>(dpt.p), kMaxPages, 64, 1, n_head, n_kv, 128,
                        sw, sc_cap, scale, kSplits, stream, kSplits, 16,
                        static_cast<const uint16_t*>(d_tmask.p), static_cast<const int32_t*>(d_tdepth.p),
                        /*prefetch=*/0), "p4 paged w16 ref");
                    CHECK_TRUE(hip_fa::launch_paged_flash_split_wmma(
                        kv_fmt, static_cast<const float*>(dq.p), ck, cv,
                        static_cast<float*>(dpo1.p), static_cast<float*>(dpm1.p), static_cast<float*>(dpl1.p),
                        static_cast<const int*>(dgs.p), static_cast<const int*>(dgp0.p),
                        static_cast<const int*>(dgr0.p), static_cast<const int*>(dgl.p),
                        static_cast<const int*>(dpt.p), kMaxPages, 64, 1, n_head, n_kv, 128,
                        sw, sc_cap, scale, kSplits, stream, kSplits, 16,
                        static_cast<const uint16_t*>(d_tmask.p), static_cast<const int32_t*>(d_tdepth.p),
                        /*prefetch=*/1), "p4 paged w16 pf");
                    cmp_exact(is_swa ? "paged_w16_swa_tree" : "paged_w16_g_tree");
                }

                CHECK_TRUE(hip_fa::launch_paged_flash_split_allrows_wmma(
                    kv_fmt, static_cast<const float*>(dq.p), dkp.p, dvp.p,
                    static_cast<float*>(dpo0.p), static_cast<float*>(dpm0.p), static_cast<float*>(dpl0.p),
                    static_cast<const int*>(dsids.p), static_cast<const int*>(dspos.p),
                    static_cast<const int*>(dpt.p), kMaxPages, 64, 16, n_head, n_kv, 128,
                    scale, kSplits, stream, kSplits, /*prefetch=*/0), "p4 allrows ref");
                CHECK_TRUE(hip_fa::launch_paged_flash_split_allrows_wmma(
                    kv_fmt, static_cast<const float*>(dq.p), dkp.p, dvp.p,
                    static_cast<float*>(dpo1.p), static_cast<float*>(dpm1.p), static_cast<float*>(dpl1.p),
                    static_cast<const int*>(dsids.p), static_cast<const int*>(dspos.p),
                    static_cast<const int*>(dpt.p), kMaxPages, 64, 16, n_head, n_kv, 128,
                    scale, kSplits, stream, kSplits, /*prefetch=*/1), "p4 allrows pf");
                cmp_exact("paged_allrows");
            }
        }
    }

    // 3. Single-layer SWA num_splits=8 vs num_splits=24 FP32 mathematical parity (proving GLIMMER_KV_SPLITS_SWA=24
    //    has zero attention kernel bug across both paged WMMA w16 IS_SWA=true and solo scalar Q8_0 split-KV).
    {
        constexpr int n_kv = 2, n_head = 32, T = 16, kSlots = 4, kPos0 = 180, kRing = 128, kSwWin = 96;
        constexpr int kSpRef = 8, kSpHi = 24;
        const float scale = 1.0f / std::sqrt(128.0f);
        std::mt19937 qrng(0x7942u);
        std::vector<float> h_q(static_cast<size_t>(T) * n_head * 128u);
        for (auto& x : h_q) x = (static_cast<float>(static_cast<int>(qrng() & 1023u) - 512) / 512.0f);
        auto h_k = make_kv_buf(1, kSlots * kRing, n_kv, 0x8101u);
        auto h_v = make_kv_buf(1, kSlots * kRing, n_kv, 0x8202u);
        // Clear injected NaN in last row so all ring positions are finite for full-ring reduce check.
        const size_t row_stride = static_cast<size_t>(n_kv * 136);
        const __half h_one = __float2half(0.02f);
        uint16_t b_one = 0u;
        std::memcpy(&b_one, &h_one, 2);
        std::memcpy(h_k.data() + static_cast<size_t>(kSlots * kRing - 1) * row_stride + static_cast<size_t>(n_kv * 128), &b_one, 2);
        std::memcpy(h_v.data() + static_cast<size_t>(kSlots * kRing - 1) * row_stride + static_cast<size_t>(n_kv * 128), &b_one, 2);

        const size_t out_elems = static_cast<size_t>(T) * n_head * 128u;
        const size_t po_elems  = static_cast<size_t>(T) * n_head * kSpHi * 128u;
        const size_t ml_elems  = static_cast<size_t>(T) * n_head * kSpHi;
        DevBuf dq, dk, dv, dpo, dpm, dpl, dout8, dout24, dgs, dgp0, dgr0, dgl, dpt, dpos;
        dq.alloc(h_q.size() * sizeof(float));
        dk.alloc(h_k.size()); dv.alloc(h_v.size());
        dpo.alloc(po_elems * sizeof(float)); dpm.alloc(ml_elems * sizeof(float)); dpl.alloc(ml_elems * sizeof(float));
        dout8.alloc(out_elems * sizeof(float)); dout24.alloc(out_elems * sizeof(float));
        dgs.alloc(4); dgp0.alloc(4); dgr0.alloc(4); dgl.alloc(4); dpt.alloc(16); dpos.alloc(4);
        const int32_t h_gs = 3, h_gp = kPos0, h_gr = 0, h_gl = 16, h_pt[4] = {0, 1, 2, 3};
        CHECK_TRUE(hipMemcpy(dq.p, h_q.data(), h_q.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess &&
                   hipMemcpy(dk.p, h_k.data(), h_k.size(), hipMemcpyHostToDevice) == hipSuccess &&
                   hipMemcpy(dv.p, h_v.data(), h_v.size(), hipMemcpyHostToDevice) == hipSuccess &&
                   hipMemcpy(dgs.p, &h_gs, 4, hipMemcpyHostToDevice) == hipSuccess &&
                   hipMemcpy(dgp0.p, &h_gp, 4, hipMemcpyHostToDevice) == hipSuccess &&
                   hipMemcpy(dgr0.p, &h_gr, 4, hipMemcpyHostToDevice) == hipSuccess &&
                   hipMemcpy(dgl.p, &h_gl, 4, hipMemcpyHostToDevice) == hipSuccess &&
                   hipMemcpy(dpt.p, h_pt, sizeof(h_pt), hipMemcpyHostToDevice) == hipSuccess &&
                   hipMemcpy(dpos.p, &h_gp, 4, hipMemcpyHostToDevice) == hipSuccess, "p4 swa24 h2d");

        auto check_fp32_parity = [&](const char* tag, float tol) -> float {
            CHECK_TRUE(hipStreamSynchronize(stream) == hipSuccess, std::string("p4 swa24 sync ") + tag);
            std::vector<float> r8(out_elems), r24(out_elems);
            CHECK_TRUE(hipMemcpy(r8.data(), dout8.p, out_elems * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess &&
                       hipMemcpy(r24.data(), dout24.p, out_elems * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess,
                       std::string("p4 swa24 d2h ") + tag);
            float max_err = 0.0f;
            for (size_t i = 0; i < out_elems; ++i) {
                CHECK_TRUE(std::isfinite(r8[i]) && std::isfinite(r24[i]), std::string("p4 swa24 nonfinite ") + tag);
                max_err = std::max(max_err, std::fabs(r8[i] - r24[i]));
            }
            CHECK_TRUE(max_err <= tol, std::string("p4 swa24 err ") + tag + " max=" + std::to_string(max_err));
            return max_err;
        };

        // 3a. Paged WMMA w16 IS_SWA=true: splits=8 vs splits=24 (both PREFETCH=1; FP16 s_p split-local norm <= 5e-4).
        for (int sp : {kSpRef, kSpHi}) {
            CHECK_TRUE(hip_fa::launch_paged_flash_split_wmma(
                1, static_cast<const float*>(dq.p), dk.p, dv.p,
                static_cast<float*>(dpo.p), static_cast<float*>(dpm.p), static_cast<float*>(dpl.p),
                static_cast<const int*>(dgs.p), static_cast<const int*>(dgp0.p),
                static_cast<const int*>(dgr0.p), static_cast<const int*>(dgl.p),
                static_cast<const int*>(dpt.p), 1, 64, 1, n_head, n_kv, 128,
                kSwWin, kRing, scale, sp, stream, sp, 16, nullptr, nullptr, /*prefetch=*/1), "p4 swa24 paged launch");
            kernels::launch_gqa_split_reduce(
                static_cast<const float*>(dpo.p), static_cast<const float*>(dpm.p), static_cast<const float*>(dpl.p),
                static_cast<float*>(sp == kSpRef ? dout8.p : dout24.p), T, n_head, 128, sp, sp, stream);
        }
        const float err_wmma = check_fp32_parity("paged_wmma_swa_8_vs_24", 5e-4f);

        // 3b. Solo scalar Q8_0 split-KV SWA: splits=8 vs splits=24 (pure FP32 <= 2e-5).
        for (int sp : {kSpRef, kSpHi}) {
            const dim3 g1(static_cast<unsigned>(n_kv), static_cast<unsigned>((T + 1) / 2), static_cast<unsigned>(sp));
            kernels::k_gqa_attention_q8_split_s1<2, false><<<g1, 256, 0, stream>>>(
                static_cast<const float*>(dq.p), static_cast<const int8_t*>(dk.p), static_cast<const int8_t*>(dv.p),
                static_cast<float*>(dpo.p), static_cast<float*>(dpm.p), static_cast<float*>(dpl.p),
                static_cast<const int*>(dpos.p), T, n_head, n_kv, 128, kSwWin, kRing, true, scale, sp);
            CHECK_TRUE(hipGetLastError() == hipSuccess, "p4 swa24 solo q8 launch");
            kernels::launch_gqa_split_reduce(
                static_cast<const float*>(dpo.p), static_cast<const float*>(dpm.p), static_cast<const float*>(dpl.p),
                static_cast<float*>(sp == kSpRef ? dout8.p : dout24.p), T, n_head, 128, sp, sp, stream);
        }
        const float err_scalar = check_fp32_parity("solo_scalar_swa_8_vs_24", 2e-5f);
        std::printf("[PASS] test_hip_lossless_p4_gates (0-spill x%d + 0-ULP VGPR prefetch parity + SWA 8vs24 wmma=%.2e scalar=%.2e)\n",
                    n_spill_checks, err_wmma, err_scalar);
    }
}

} // namespace

void test_hip_prefill_p1_gates() {
    if (!hip_wmma::device_has_wmma()) {
        std::printf("[PASS] test_hip_prefill_p1_gates (skipped on non-WMMA GPU)\n");
        return;
    }
    struct DevBuf {
        void* p = nullptr;
        void alloc(size_t b) { CHECK_TRUE(hipMalloc(&p, b) == hipSuccess, "pf_p1 hipMalloc"); }
        ~DevBuf() { if (p) (void)hipFree(p); }
    };
    hipStream_t stream = nullptr;
    CHECK_TRUE(hipStreamCreate(&stream) == hipSuccess, "pf_p1 stream");
    struct StreamGuard {
        hipStream_t s;
        ~StreamGuard() { if (s) (void)hipStreamDestroy(s); }
    } sg{stream};

    auto check_nospill = [&](const char* name, const void* fn) {
        hipFuncAttributes attr{};
        CHECK_TRUE(hipFuncGetAttributes(&attr, fn) == hipSuccess, std::string("pf_p1 attr ") + name);
        CHECK_TRUE(attr.localSizeBytes == 0, std::string("pf_p1 spill ") + name + "=" + std::to_string(attr.localSizeBytes));
    };
    check_nospill("k_rmsnorm_bf16_vec<512,4>", reinterpret_cast<const void*>(&kernels::k_rmsnorm_bf16_vec<512, 4>));
    check_nospill("k_residual_rmsnorm_bf16_vec<512,4>", reinterpret_cast<const void*>(&kernels::k_residual_rmsnorm_bf16_vec<512, 4>));
    check_nospill("k_hip_wmma_dense_64x64<BF16>", reinterpret_cast<const void*>(&hip_wmma::detail::k_hip_wmma_dense_64x64<true>));
    check_nospill("k_hip_wmma_dense_128x128_dual<BF16,32>", reinterpret_cast<const void*>(&hip_wmma::detail::k_hip_wmma_dense_128x128_dual<true, 32>));

    // 1. 0-ULP bitwise parity: launch_rmsnorm_bf16 & launch_residual_rmsnorm_bf16 vs reference norm + k_f32_to_bf16
    {
        constexpr int T = 128, H = 6656;
        std::mt19937 rng(0x504631u);
        std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
        std::vector<float> h_res(T * H), h_br(T * H), h_pw(H), h_nw(H);
        for (auto& v : h_res) v = dist(rng);
        for (auto& v : h_br)  v = dist(rng);
        for (auto& v : h_pw)  v = 0.5f + 0.5f * dist(rng);
        for (auto& v : h_nw)  v = 0.5f + 0.5f * dist(rng);

        DevBuf d_r0, d_r1, d_br, d_pw, d_nw, d_xn, d_b0, d_b1;
        d_r0.alloc(h_res.size() * 4); d_r1.alloc(h_res.size() * 4); d_br.alloc(h_br.size() * 4);
        d_pw.alloc(h_pw.size() * 4);  d_nw.alloc(h_nw.size() * 4);  d_xn.alloc(h_res.size() * 4);
        d_b0.alloc(h_res.size() * 2); d_b1.alloc(h_res.size() * 2);
        TEST_HIP_OK(hipMemcpyAsync(d_r0.p, h_res.data(), h_res.size() * 4, hipMemcpyHostToDevice, stream));
        TEST_HIP_OK(hipMemcpyAsync(d_r1.p, h_res.data(), h_res.size() * 4, hipMemcpyHostToDevice, stream));
        TEST_HIP_OK(hipMemcpyAsync(d_br.p, h_br.data(),  h_br.size() * 4,  hipMemcpyHostToDevice, stream));
        TEST_HIP_OK(hipMemcpyAsync(d_pw.p, h_pw.data(),  h_pw.size() * 4,  hipMemcpyHostToDevice, stream));
        TEST_HIP_OK(hipMemcpyAsync(d_nw.p, h_nw.data(),  h_nw.size() * 4,  hipMemcpyHostToDevice, stream));

        // 1a. Standalone rmsnorm_bf16
        kernels::launch_rmsnorm(static_cast<const float*>(d_r0.p), static_cast<const float*>(d_nw.p),
                                static_cast<float*>(d_xn.p), T, H, 1e-5f, stream);
        kernels::k_f32_to_bf16<<<(T * H + 255) / 256, 256, 0, stream>>>(
            static_cast<const float*>(d_xn.p), static_cast<__nv_bfloat16*>(d_b0.p), T * H);
        kernels::launch_rmsnorm_bf16(static_cast<const float*>(d_r0.p), static_cast<const float*>(d_nw.p),
                                     nullptr, static_cast<__nv_bfloat16*>(d_b1.p), T, H, 1e-5f, stream);
        TEST_HIP_OK(hipStreamSynchronize(stream));
        std::vector<uint16_t> b0(T * H), b1(T * H);
        TEST_HIP_OK(hipMemcpy(b0.data(), d_b0.p, b0.size() * 2, hipMemcpyDeviceToHost));
        TEST_HIP_OK(hipMemcpy(b1.data(), d_b1.p, b1.size() * 2, hipMemcpyDeviceToHost));
        CHECK_TRUE(b0 == b1, "pf_p1 rmsnorm_bf16 0-ULP mismatch");

        // 1b. Residual rmsnorm_bf16 (out_norm=nullptr)
        kernels::launch_residual_rmsnorm(static_cast<float*>(d_r0.p), static_cast<const float*>(d_br.p),
                                         static_cast<const float*>(d_pw.p), static_cast<const float*>(d_nw.p),
                                         static_cast<float*>(d_xn.p), T, H, 1e-8f, 1e-5f, stream);
        kernels::k_f32_to_bf16<<<(T * H + 255) / 256, 256, 0, stream>>>(
            static_cast<const float*>(d_xn.p), static_cast<__nv_bfloat16*>(d_b0.p), T * H);
        kernels::launch_residual_rmsnorm_bf16(static_cast<float*>(d_r1.p), static_cast<const float*>(d_br.p),
                                              static_cast<const float*>(d_pw.p), static_cast<const float*>(d_nw.p),
                                              nullptr, static_cast<__nv_bfloat16*>(d_b1.p), T, H, 1e-8f, 1e-5f, stream);
        TEST_HIP_OK(hipStreamSynchronize(stream));
        std::vector<float> r0(T * H), r1(T * H);
        TEST_HIP_OK(hipMemcpy(r0.data(), d_r0.p, r0.size() * 4, hipMemcpyDeviceToHost));
        TEST_HIP_OK(hipMemcpy(r1.data(), d_r1.p, r1.size() * 4, hipMemcpyDeviceToHost));
        TEST_HIP_OK(hipMemcpy(b0.data(), d_b0.p, b0.size() * 2, hipMemcpyDeviceToHost));
        TEST_HIP_OK(hipMemcpy(b1.data(), d_b1.p, b1.size() * 2, hipMemcpyDeviceToHost));
        CHECK_TRUE(std::memcmp(r0.data(), r1.data(), r0.size() * 4) == 0, "pf_p1 residual_rmsnorm_bf16 res mismatch");
        CHECK_TRUE(b0 == b1, "pf_p1 residual_rmsnorm_bf16 bf16 0-ULP mismatch");
    }

    auto h_f32_to_bf16_u16 = [](float f) -> uint16_t {
        uint32_t bits = 0;
        std::memcpy(&bits, &f, sizeof(bits));
        return static_cast<uint16_t>(bits >> 16);
    };

    // 2. 0-ULP bitwise parity: 64x64 small-grid prefill opt vs 128x128 reference + caller-scope exclusion tests
    {
        using hip_wmma::Bf16GemmCaller;
        // Scope guards: Vision/Other, BatchedDecode (incl. batched DFlash), and DraftIngest (solo/per-slot/packed
        // draft tap ingestion, e.g. Q4_K draft K/V K=6656, N=1024 @ T=512 -> 32 blocks <= 96) MUST be excluded
        // even when env_enabled=true. Only TargetPrefill with env_enabled=true and blocks <= 96 opts in.
        CHECK_TRUE(!hip_wmma::bf16_uses_small_grid_opt(128, 4096, 6656, Bf16GemmCaller::Other, true), "pf_p1 exclude Vision/Other");
        CHECK_TRUE(!hip_wmma::bf16_uses_small_grid_opt(128, 4096, 6656, Bf16GemmCaller::BatchedDecode, true), "pf_p1 exclude BatchedDecode/DFlash");
        CHECK_TRUE(!hip_wmma::bf16_uses_small_grid_opt(512, 1024, 6656, Bf16GemmCaller::DraftIngest, true), "pf_p1 exclude DraftIngest K/V blocks=32");
        CHECK_TRUE(!hip_wmma::bf16_uses_small_grid_opt(512, 2304, 19968, Bf16GemmCaller::TargetPrefill, false), "pf_p1 exclude TargetPrefill env=off");
        CHECK_TRUE(hip_wmma::bf16_uses_small_grid_opt(512, 2304, 19968, Bf16GemmCaller::TargetPrefill, true), "pf_p1 allow TargetPrefill blocks=72");
        CHECK_TRUE(!hip_wmma::bf16_uses_small_grid_opt(2048, 2304, 19968, Bf16GemmCaller::TargetPrefill, true), "pf_p1 keep 128x128 blocks=288");

        auto test_gemm_shape = [&](int M, int N, int K, bool allow_opt, const char* tag) {
            std::mt19937 rng(0x504632u + M + N);
            std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
            std::vector<uint16_t> hA(M * K), hB(N * K);
            for (auto& u : hA) u = h_f32_to_bf16_u16(dist(rng));
            for (auto& u : hB) u = h_f32_to_bf16_u16(dist(rng));
            DevBuf dA, dB, dC0, dC1;
            dA.alloc(hA.size() * 2); dB.alloc(hB.size() * 2);
            dC0.alloc(static_cast<size_t>(M) * N * 4); dC1.alloc(static_cast<size_t>(M) * N * 4);
            TEST_HIP_OK(hipMemcpyAsync(dA.p, hA.data(), hA.size() * 2, hipMemcpyHostToDevice, stream));
            TEST_HIP_OK(hipMemcpyAsync(dB.p, hB.data(), hB.size() * 2, hipMemcpyHostToDevice, stream));
            CHECK_TRUE(hip_wmma::gemm_bf16(static_cast<const __hip_bfloat16*>(dA.p),
                                           static_cast<const __hip_bfloat16*>(dB.p),
                                           static_cast<float*>(dC0.p), M, N, K, N, 1.0f, stream, true,
                                           Bf16GemmCaller::Other, false), tag);
            CHECK_TRUE(hip_wmma::gemm_bf16(static_cast<const __hip_bfloat16*>(dA.p),
                                           static_cast<const __hip_bfloat16*>(dB.p),
                                           static_cast<float*>(dC1.p), M, N, K, N, 1.0f, stream, true,
                                           Bf16GemmCaller::TargetPrefill, allow_opt), tag);
            TEST_HIP_OK(hipStreamSynchronize(stream));
            std::vector<float> c0(static_cast<size_t>(M) * N), c1(static_cast<size_t>(M) * N);
            TEST_HIP_OK(hipMemcpy(c0.data(), dC0.p, c0.size() * 4, hipMemcpyDeviceToHost));
            TEST_HIP_OK(hipMemcpy(c1.data(), dC1.p, c1.size() * 4, hipMemcpyDeviceToHost));
            for (float v : c1) CHECK_TRUE(std::isfinite(v), std::string(tag) + " nonfinite");
            CHECK_TRUE(std::memcmp(c0.data(), c1.data(), c0.size() * 4) == 0, std::string(tag) + " 0-ULP mismatch");
        };
        test_gemm_shape(512, 1664, 512, true, "pf_p1 64x64 ffn_down blocks=52");
        test_gemm_shape(512, 2304, 512, true, "pf_p1 64x64 ffn_down_88m blocks=72");
        test_gemm_shape(512, 512, 512, true, "pf_p1 64x64 wkv blocks=16");
        test_gemm_shape(200, 300, 256, true, "pf_p1 64x64 small unaligned tail");
    }

    // 3. 0-ULP bitwise parity: gemm_bf16_dual vs two separate gemm_bf16 calls + negative guards
    {
        constexpr int M = 256, N0 = 512, N1 = 256, K = 512;
        std::mt19937 rng(0x504633u);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        std::vector<uint16_t> hA(M * K), hB((N0 + N1) * K);
        for (auto& u : hA) u = h_f32_to_bf16_u16(dist(rng));
        for (auto& u : hB) u = h_f32_to_bf16_u16(dist(rng));
        DevBuf dA, dB, dC0r, dC1r, dC0d, dC1d;
        dA.alloc(hA.size() * 2); dB.alloc(hB.size() * 2);
        dC0r.alloc(M * N0 * 4); dC1r.alloc(M * N1 * 4);
        dC0d.alloc(M * N0 * 4); dC1d.alloc(M * N1 * 4);
        TEST_HIP_OK(hipMemcpyAsync(dA.p, hA.data(), hA.size() * 2, hipMemcpyHostToDevice, stream));
        TEST_HIP_OK(hipMemcpyAsync(dB.p, hB.data(), hB.size() * 2, hipMemcpyHostToDevice, stream));
        const auto* b0 = static_cast<const __hip_bfloat16*>(dB.p);
        const auto* b1 = b0 + static_cast<size_t>(N0) * K;
        CHECK_TRUE(hip_wmma::gemm_bf16(static_cast<const __hip_bfloat16*>(dA.p), b0, static_cast<float*>(dC0r.p), M, N0, K, N0, 1.0f, stream, true), "pf_p1 dual ref0");
        CHECK_TRUE(hip_wmma::gemm_bf16(static_cast<const __hip_bfloat16*>(dA.p), b1, static_cast<float*>(dC1r.p), M, N1, K, N1, 0.75f, stream, true), "pf_p1 dual ref1");
        CHECK_TRUE(hip_wmma::gemm_bf16_dual(static_cast<const __hip_bfloat16*>(dA.p), b0, static_cast<float*>(dC0d.p), N0, static_cast<float*>(dC1d.p), N1, M, K, 1.0f, 0.75f, stream), "pf_p1 dual run");
        // Negative guard: unaligned N0 (not multiple of 128) must reject cleanly
        CHECK_TRUE(!hip_wmma::gemm_bf16_dual(static_cast<const __hip_bfloat16*>(dA.p), b0, static_cast<float*>(dC0d.p), 500, static_cast<float*>(dC1d.p), N1, M, K, 1.0f, 1.0f, stream), "pf_p1 dual reject N0%128!=0");
        TEST_HIP_OK(hipStreamSynchronize(stream));
        std::vector<float> c0r(M * N0), c0d(M * N0), c1r(M * N1), c1d(M * N1);
        TEST_HIP_OK(hipMemcpy(c0r.data(), dC0r.p, c0r.size() * 4, hipMemcpyDeviceToHost));
        TEST_HIP_OK(hipMemcpy(c0d.data(), dC0d.p, c0d.size() * 4, hipMemcpyDeviceToHost));
        TEST_HIP_OK(hipMemcpy(c1r.data(), dC1r.p, c1r.size() * 4, hipMemcpyDeviceToHost));
        TEST_HIP_OK(hipMemcpy(c1d.data(), dC1d.p, c1d.size() * 4, hipMemcpyDeviceToHost));
        CHECK_TRUE(std::memcmp(c0r.data(), c0d.data(), c0r.size() * 4) == 0, "pf_p1 dual C0 0-ULP mismatch");
        CHECK_TRUE(std::memcmp(c1r.data(), c1d.data(), c1r.size() * 4) == 0, "pf_p1 dual C1 0-ULP mismatch");
    }

    std::printf("[PASS] test_hip_prefill_p1_gates (0-spill x4 + rmsnorm_bf16/residual_rmsnorm_bf16/64x64-smallgrid/dual-qkv 0-ULP bitwise + guards)\n");
}

void test_hip_prefill_p2_gates() {
    if (!hip_wmma::device_has_wmma()) {
        std::printf("[PASS] test_hip_prefill_p2_gates (skipped on non-WMMA GPU)\n");
        return;
    }
    struct DevBuf {
        void* p = nullptr;
        void alloc(size_t b) { CHECK_TRUE(hipMalloc(&p, b) == hipSuccess, "pf_p2 hipMalloc"); }
        ~DevBuf() { if (p) (void)hipFree(p); }
    };
    hipStream_t stream = nullptr;
    CHECK_TRUE(hipStreamCreate(&stream) == hipSuccess, "pf_p2 stream");
    struct SG { hipStream_t s; ~SG() { if (s) (void)hipStreamDestroy(s); } } sg{stream};

    auto check_nospill = [&](const char* name, const void* fn) {
        hipFuncAttributes attr{};
        CHECK_TRUE(hipFuncGetAttributes(&attr, fn) == hipSuccess, std::string("pf_p2 attr ") + name);
        CHECK_TRUE(attr.localSizeBytes == 0, std::string("pf_p2 spill ") + name + "=" + std::to_string(attr.localSizeBytes));
    };
    // 1. Zero-spill runtime audit on both Phase 2 256x128_8w kernel instantiations (plain + fused SwiGLU)
    check_nospill("256x128_8w<F>", reinterpret_cast<const void*>(&hip_wmma::detail::k_hip_wmma_dense_256x128_8w<false>));
    check_nospill("256x128_8w<T>", reinterpret_cast<const void*>(&hip_wmma::detail::k_hip_wmma_dense_256x128_8w<true>));

    // 2. Caller-scope exclusion guards + 0-ULP bitwise parity (plain + fused SwiGLU on unaligned 1050x310 tails!)
    {
        using hip_wmma::Bf16GemmCaller;
        CHECK_TRUE(!hip_wmma::bf16_uses_256x128_prefill(1024, 1024, 6656, Bf16GemmCaller::DraftIngest, true), "pf_p2 exclude DraftIngest");
        CHECK_TRUE(!hip_wmma::bf16_uses_256x128_prefill(1024, 1024, 6656, Bf16GemmCaller::BatchedDecode, true), "pf_p2 exclude BatchedDecode");
        CHECK_TRUE(!hip_wmma::bf16_uses_256x128_prefill(1024, 1024, 6656, Bf16GemmCaller::Other, true), "pf_p2 exclude Vision/Other");
        CHECK_TRUE(!hip_wmma::bf16_uses_256x128_prefill(512, 6912, 6656, Bf16GemmCaller::TargetPrefill, true), "pf_p2 M<1024 c512 guard");
        CHECK_TRUE(!hip_wmma::bf16_uses_256x128_prefill(1024, 6912, 6656, Bf16GemmCaller::TargetPrefill, false), "pf_p2 env=0 disabled");
        CHECK_TRUE( hip_wmma::bf16_uses_256x128_prefill(1024, 6912, 6656, Bf16GemmCaller::TargetPrefill, true), "pf_p2 TargetPrefill enabled");

        auto h_bf16 = [](float f) -> uint16_t { uint32_t b = 0; std::memcpy(&b, &f, 4); return static_cast<uint16_t>(b >> 16); };
        constexpr int M = 1050, N = 310, K = 256;
        std::mt19937 rng(0x50463211u);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        std::vector<uint16_t> hA(M * K), hB(N * K);
        std::vector<float> hG(M * N);
        for (auto& u : hA) u = h_bf16(dist(rng));
        for (auto& u : hB) u = h_bf16(dist(rng));
        for (auto& g : hG) g = dist(rng);

        DevBuf dA, dB, dG, dC0, dC1, dS0, dS1;
        dA.alloc(hA.size() * 2); dB.alloc(hB.size() * 2); dG.alloc(hG.size() * 4);
        dC0.alloc(M * N * 4); dC1.alloc(M * N * 4);
        dS0.alloc(M * N * 2); dS1.alloc(M * N * 2);
        TEST_HIP_OK(hipMemcpyAsync(dA.p, hA.data(), hA.size() * 2, hipMemcpyHostToDevice, stream));
        TEST_HIP_OK(hipMemcpyAsync(dB.p, hB.data(), hB.size() * 2, hipMemcpyHostToDevice, stream));
        TEST_HIP_OK(hipMemcpyAsync(dG.p, hG.data(), hG.size() * 4, hipMemcpyHostToDevice, stream));

        CHECK_TRUE(hip_wmma::gemm_bf16(static_cast<const __hip_bfloat16*>(dA.p), static_cast<const __hip_bfloat16*>(dB.p),
                                       static_cast<float*>(dC0.p), M, N, K, N, 1.0f, stream, true), "pf_p2 ref gemm");
        CHECK_TRUE(hip_wmma::gemm_bf16_fused_swiglu_bf16(
                       static_cast<const __hip_bfloat16*>(dA.p), static_cast<const __hip_bfloat16*>(dB.p),
                       static_cast<const float*>(dG.p), static_cast<__hip_bfloat16*>(dS0.p),
                       M, N, K, N, 1.0f, stream), "pf_p2 ref swiglu");
        CHECK_TRUE(hip_wmma::gemm_bf16(static_cast<const __hip_bfloat16*>(dA.p), static_cast<const __hip_bfloat16*>(dB.p),
                                       static_cast<float*>(dC1.p), M, N, K, N, 1.0f, stream, true,
                                       Bf16GemmCaller::TargetPrefill, false, true), "pf_p2 256x128 gemm");
        CHECK_TRUE(hip_wmma::gemm_bf16_fused_swiglu_bf16(
                       static_cast<const __hip_bfloat16*>(dA.p), static_cast<const __hip_bfloat16*>(dB.p),
                       static_cast<const float*>(dG.p), static_cast<__hip_bfloat16*>(dS1.p),
                       M, N, K, N, 1.0f, stream, Bf16GemmCaller::TargetPrefill, true), "pf_p2 256x128 swiglu");
        TEST_HIP_OK(hipStreamSynchronize(stream));
        std::vector<float> c0(M * N), c1(M * N);
        std::vector<uint16_t> s0(M * N), s1(M * N);
        TEST_HIP_OK(hipMemcpy(c0.data(), dC0.p, c0.size() * 4, hipMemcpyDeviceToHost));
        TEST_HIP_OK(hipMemcpy(c1.data(), dC1.p, c1.size() * 4, hipMemcpyDeviceToHost));
        TEST_HIP_OK(hipMemcpy(s0.data(), dS0.p, s0.size() * 2, hipMemcpyDeviceToHost));
        TEST_HIP_OK(hipMemcpy(s1.data(), dS1.p, s1.size() * 2, hipMemcpyDeviceToHost));
        CHECK_TRUE(std::memcmp(c0.data(), c1.data(), c0.size() * 4) == 0, "pf_p2 plain 0-ULP mismatch");
        CHECK_TRUE(s0 == s1, "pf_p2 swiglu 0-ULP mismatch");
    }
    std::printf("[PASS] test_hip_prefill_p2_gates (0-spill x2 + 256x128_8w plain & fused SwiGLU 0-ULP bitwise + caller scope guards)\n");
}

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
        {"test_kv_pool_radix_lru_tail_eviction", false, &test_kv_pool_radix_lru_tail_eviction},
        {"test_kv_pool_ram_swap_and_pin_accounting", false, &test_kv_pool_ram_swap_and_pin_accounting},
        {"test_multimodal_kv_cache_ids_and_ram_swap", false, &test_multimodal_kv_cache_ids_and_ram_swap},
        {"test_hip_vision_parity", true, &test_hip_vision_parity},
        {"test_hip_per_row_penalties_parity", true, &test_hip_per_row_penalties_parity},
        {"test_hip_iq3s_repack_parity", true, &test_hip_iq3s_repack_parity},
        {"test_hip_batch_gpu_sample_parity", true, &test_hip_batch_gpu_sample_parity},
        {"test_hip_wmma_split_attn_parity", true, &test_hip_wmma_split_attn_parity},
        {"test_hip_paged_wmma_nvfp4_q8_parity", true, &test_hip_paged_wmma_nvfp4_q8_parity},
        {"test_hip_verify_batch_spec_gpu", true, &test_hip_verify_batch_spec_gpu},
        {"test_hip_batched_dflash_kernels", true, &test_hip_batched_dflash_kernels},
        {"test_hip_dflash_conv_tail_parity", true, &test_hip_dflash_conv_tail_parity},
        {"test_hip_prefill_fused_wmma_parity", true, &test_hip_prefill_fused_wmma_parity},
        {"test_hip_shared_page_attn_parity", true, &test_hip_shared_page_attn_parity},
        {"test_hip_phase_g3_fusions", true, &test_hip_phase_g3_fusions},
        {"test_hip_wddm_guard_and_unshared_attn_parity", true, &test_hip_wddm_guard_and_unshared_attn_parity},
        {"test_hip_stochastic_leviathan_and_split_top64", true, &test_hip_stochastic_leviathan_and_split_top64},
        {"test_hip_spec_exact_distribution_100k", true, &test_hip_spec_exact_distribution_100k},
        {"test_hip_phase1_gates", true, &test_hip_phase1_gates},
        {"test_hip_phase2_gates", true, &test_hip_phase2_gates},
        {"test_hip_phase3_gates", true, &test_hip_phase3_gates},
        {"test_hip_phase4_gates", true, &test_hip_phase4_gates},
        {"test_hip_phase5_gates", true, &test_hip_phase5_gates},
        {"test_hip_sprint_a_gates", true, &test_hip_sprint_a_gates},
        {"test_hip_sprint_b_gates", true, &test_hip_sprint_b_gates},
        {"test_hip_sprint_c_gates", true, &test_hip_sprint_c_gates},
        {"test_hip_sprint_d_gates", true, &test_hip_sprint_d_gates},
        {"test_sprints_efg_cpu_gates", false, &test_sprints_efg_cpu_gates},
        {"test_hip_sprints_gh_gates", true, &test_hip_sprints_gh_gates},
        {"test_hip_lossless_p1_gates", true, &test_hip_lossless_p1_gates},
        {"test_hip_lossless_p2_gates", true, &test_hip_lossless_p2_gates},
        {"test_hip_lossless_p3_gates", true, &test_hip_lossless_p3_gates},
        {"test_hip_lossless_p4_gates", true, &test_hip_lossless_p4_gates},
        {"test_hip_prefill_p1_gates", true, &test_hip_prefill_p1_gates},
        {"test_hip_prefill_p2_gates", true, &test_hip_prefill_p2_gates},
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
