// engine/src/nemochonk/nc_win_hip_wddm.cpp - Windows WDDM DXGI video-memory budget shim for standalone HIP builds.
// Mirrors engine/src/core/device.cu so strata-nemochonk links cleanly against strata/hip_compat/cuda_runtime.h on
// Windows and respects Windows' per-process DXGI local VRAM budget (preventing WDDM spill to system RAM).
#if defined(STRATA_USE_HIP) && defined(_WIN32)

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <dxgi1_4.h>
#include <hip/hip_runtime.h>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>

namespace strata::hip_compat {
namespace {

IDXGIAdapter3* budget_adapter(int device) {
    constexpr int kMaxDevices = 16;
    static std::mutex mu;
    static IDXGIAdapter3* adapters[kMaxDevices] = {};
    static bool tried[kMaxDevices] = {};
    if (device < 0 || device >= kMaxDevices) return nullptr;
    std::lock_guard<std::mutex> lock(mu);
    if (tried[device]) return adapters[device];
    tried[device] = true;
    hipDeviceProp_t p{};
    if (hipGetDeviceProperties(&p, device) != hipSuccess) {
        (void)hipGetLastError();
        return nullptr;
    }
    LUID luid{};
    std::memcpy(&luid, p.luid, sizeof(luid));
    using CreateFactory = HRESULT(WINAPI*)(REFIID, void**);
    static HMODULE dxgi = LoadLibraryW(L"dxgi.dll");
    const auto create = dxgi ? reinterpret_cast<CreateFactory>(reinterpret_cast<void*>(
                                   GetProcAddress(dxgi, "CreateDXGIFactory1")))
                             : nullptr;
    IDXGIFactory4* factory = nullptr;
    if (create == nullptr || FAILED(create(__uuidof(IDXGIFactory4), reinterpret_cast<void**>(&factory)))) {
        return nullptr;
    }
    IDXGIAdapter3* adapter = nullptr;
    if (FAILED(factory->EnumAdapterByLuid(luid, __uuidof(IDXGIAdapter3), reinterpret_cast<void**>(&adapter)))) {
        adapter = nullptr;
    }
    factory->Release();
    adapters[device] = adapter;
    return adapter;
}

hipError_t first_mem_get_info(size_t* free_bytes, size_t* total_bytes) {
    static std::atomic<bool> warmed{false}, retried{false};
    if (!warmed.exchange(true)) (void)hipFree(nullptr);
    hipError_t e = hipMemGetInfo(free_bytes, total_bytes);
    if (e == hipErrorInvalidValue && !retried.exchange(true)) {
        (void)hipGetLastError();
        std::fprintf(stderr, "strata-nemochonk: hipMemGetInfo failed (%s); retrying once after 250 ms\n",
                     hipGetErrorString(e));
        Sleep(250);
        e = hipMemGetInfo(free_bytes, total_bytes);
    }
    return e;
}

}  // namespace

hipError_t mem_get_info(size_t* free_bytes, size_t* total_bytes) {
    if (free_bytes == nullptr || total_bytes == nullptr) return hipMemGetInfo(free_bytes, total_bytes);
    const hipError_t e = first_mem_get_info(free_bytes, total_bytes);
    static const bool off = [] {
        const char* v = std::getenv("STRATA_WDDM_BUDGET");
        return v != nullptr && std::atoi(v) == 0;
    }();
    if (e != hipSuccess || off) return e;
    int device = 0;
    if (hipGetDevice(&device) != hipSuccess) {
        (void)hipGetLastError();
        return e;
    }
    IDXGIAdapter3* adapter = budget_adapter(device);
    DXGI_QUERY_VIDEO_MEMORY_INFO local{};
    if (adapter == nullptr || FAILED(adapter->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &local)) ||
        local.Budget == 0) {
        return e;
    }
    // Keep physical GDDR6 headroom below WDDM's soft local budget so rocBLAS workspaces, HIP runtime
    // page tables, and Windows DWM never trigger silent WDDM demotion of expert slabs to system RAM over PCIe.
    static const size_t margin_b = [] {
        const char* v = std::getenv("STRATA_WDDM_MARGIN_MB");
        const long long mb = (v && v[0]) ? std::atoll(v) : 2048LL;
        return (mb > 0) ? (static_cast<size_t>(mb) << 20) : size_t(0);
    }();
    const size_t safe_budget = (local.Budget > margin_b) ? (static_cast<size_t>(local.Budget) - margin_b) : 0;
    const size_t dxgi_free = (safe_budget > static_cast<size_t>(local.CurrentUsage))
                           ? (safe_budget - static_cast<size_t>(local.CurrentUsage)) : 0;
    static std::atomic<bool> said{false};
    if (!said.exchange(true)) {
        std::fprintf(stderr, "strata-nemochonk: Windows budgets %llu of %llu MiB VRAM (safe cap %llu MiB, "
                             "margin %llu MiB; STRATA_WDDM_BUDGET=0: off, STRATA_WDDM_MARGIN_MB=N)\n",
                     static_cast<unsigned long long>(local.Budget >> 20),
                     static_cast<unsigned long long>(*total_bytes >> 20),
                     static_cast<unsigned long long>(safe_budget >> 20),
                     static_cast<unsigned long long>(margin_b >> 20));
    }
    if (*free_bytes > dxgi_free) *free_bytes = dxgi_free;
    return e;
}

bool wddm_local_info(int device, uint64_t* budget_bytes, uint64_t* usage_bytes) {
    if (budget_bytes == nullptr || usage_bytes == nullptr) return false;
    static const bool off = [] {
        const char* v = std::getenv("STRATA_WDDM_BUDGET");
        return v != nullptr && std::atoi(v) == 0;
    }();
    if (off) return false;
    IDXGIAdapter3* adapter = budget_adapter(device);
    DXGI_QUERY_VIDEO_MEMORY_INFO local{};
    if (adapter == nullptr || FAILED(adapter->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &local)) ||
        local.Budget == 0) {
        return false;
    }
    *budget_bytes = local.Budget;
    *usage_bytes = local.CurrentUsage;
    return true;
}

}  // namespace strata::hip_compat
#endif
