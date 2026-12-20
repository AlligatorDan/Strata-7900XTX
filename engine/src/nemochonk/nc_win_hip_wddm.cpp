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

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>

namespace strata::hip_compat {
namespace {

struct AdapterEntry {
    IDXGIAdapter3* adapter = nullptr;
    LUID luid{};
    bool has_luid = false;
};

AdapterEntry budget_adapter_entry(int device) {
    constexpr int kMaxDevices = 16;
    static std::mutex mu;
    static AdapterEntry entries[kMaxDevices] = {};
    static bool tried[kMaxDevices] = {};
    if (device < 0 || device >= kMaxDevices) return {};
    std::lock_guard<std::mutex> lock(mu);
    if (tried[device]) return entries[device];
    tried[device] = true;
    hipDeviceProp_t p{};
    if (hipGetDeviceProperties(&p, device) != hipSuccess) {
        (void)hipGetLastError();
        return {};
    }
    LUID luid{};
    std::memcpy(&luid, p.luid, sizeof(luid));
    entries[device].luid = luid;
    entries[device].has_luid = (luid.LowPart != 0 || luid.HighPart != 0);
    using CreateFactory = HRESULT(WINAPI*)(REFIID, void**);
    static HMODULE dxgi = LoadLibraryW(L"dxgi.dll");
    const auto create = dxgi ? reinterpret_cast<CreateFactory>(reinterpret_cast<void*>(
                                   GetProcAddress(dxgi, "CreateDXGIFactory1")))
                             : nullptr;
    IDXGIFactory4* factory = nullptr;
    if (create == nullptr || FAILED(create(__uuidof(IDXGIFactory4), reinterpret_cast<void**>(&factory)))) {
        return entries[device];
    }
    IDXGIAdapter3* adapter = nullptr;
    if (FAILED(factory->EnumAdapterByLuid(luid, __uuidof(IDXGIAdapter3), reinterpret_cast<void**>(&adapter)))) {
        adapter = nullptr;
    }
    factory->Release();
    entries[device].adapter = adapter;
    return entries[device];
}

// Query adapter-wide dedicated VRAM across ALL Windows processes via gdi32.dll!D3DKMTQueryStatistics
// (same kernel interface backing Task Manager and PerfMon '\GPU Adapter Memory(*)\Dedicated Usage').
// Unlike IDXGIAdapter3::QueryVideoMemoryInfo (which only reports per-process CurrentUsage against a
// soft Budget), this sees desktop apps (DWM, Firefox, Steam, Discord, etc.) holding dedicated GDDR6.
bool query_adapter_dedicated_vram(LUID luid, uint64_t total_hint_bytes,
                                  uint64_t* limit_bytes, uint64_t* used_bytes) {
    if (!limit_bytes || !used_bytes) return false;
#if defined(_M_X64) || defined(__x86_64__)
    using FnQueryStats = LONG(WINAPI*)(void*);
    static HMODULE gdi32 = LoadLibraryW(L"gdi32.dll");
    static const FnQueryStats fn = gdi32
        ? reinterpret_cast<FnQueryStats>(reinterpret_cast<void*>(GetProcAddress(gdi32, "D3DKMTQueryStatistics")))
        : nullptr;
    if (!fn) return false;

    // Windows x64 WDK ABI-frozen D3DKMT_QUERYSTATISTICS layout:
    //   +0:   Type (uint32_t: 0 = ADAPTER, 3 = SEGMENT)
    //   +4:   AdapterLuid (LUID, 8B)
    //   +16:  hProcess (HANDLE, 8B)
    //   +24:  QueryResult (776B union)
    //   +800: QueryElement (QuerySegment.SegmentId at +800, uint32_t)
    alignas(8) uint8_t buf[2048];
    auto read_u32 = [&](size_t off) -> uint32_t {
        uint32_t v = 0;
        std::memcpy(&v, buf + off, sizeof(v));
        return v;
    };
    auto read_u64 = [&](size_t off) -> uint64_t {
        uint64_t v = 0;
        std::memcpy(&v, buf + off, sizeof(v));
        return v;
    };
    auto write_u32 = [&](size_t off, uint32_t v) {
        std::memcpy(buf + off, &v, sizeof(v));
    };

    std::memset(buf, 0, sizeof(buf));
    write_u32(0, 0u);  // D3DKMT_QUERYSTATISTICS_ADAPTER
    std::memcpy(buf + 4, &luid, sizeof(luid));
    if (fn(buf) != 0) return false;

    const uint32_t nb_segments = read_u32(24);
    if (nb_segments == 0 || nb_segments > 64) return false;

    uint64_t ded_limit = 0;
    uint64_t ded_used = 0;
    for (uint32_t s = 0; s < nb_segments; ++s) {
        std::memset(buf, 0, sizeof(buf));
        write_u32(0, 3u);  // D3DKMT_QUERYSTATISTICS_SEGMENT
        std::memcpy(buf + 4, &luid, sizeof(luid));
        write_u32(800, s);
        if (fn(buf) != 0) continue;
        // D3DKMT_QUERYSTATISTICS_SEGMENT_INFORMATION at +24:
        //   +0:  CommitLimit (uint64_t)
        //   +8:  BytesCommitted (uint64_t)
        //   +16: BytesResident (uint64_t)
        //   +40: Aperture (uint32_t: 0 = dedicated local VRAM, 1 = system/aperture)
        const uint64_t seg_limit = read_u64(24 + 0);
        const uint64_t seg_comm  = read_u64(24 + 8);
        const uint64_t seg_res   = read_u64(24 + 16);
        const uint32_t aperture  = read_u32(24 + 40);
        if (aperture == 0 && seg_limit > 0) {
            ded_limit += seg_limit;
            ded_used  += std::max(seg_res, seg_comm);
        }
    }
    if (ded_limit == 0) return false;
    if (total_hint_bytes > 0 && (ded_limit > total_hint_bytes * 2u || ded_used > ded_limit * 2u)) {
        return false;
    }
    *limit_bytes = ded_limit;
    *used_bytes = ded_used;
    return true;
#else
    (void)luid; (void)total_hint_bytes;
    return false;
#endif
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
    const AdapterEntry entry = budget_adapter_entry(device);
    DXGI_QUERY_VIDEO_MEMORY_INFO local{};
    if (entry.adapter == nullptr ||
        FAILED(entry.adapter->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &local)) ||
        local.Budget == 0) {
        return e;
    }
    // Keep physical GDDR6 headroom below WDDM's soft local budget so rocBLAS workspaces, HIP runtime
    // page tables, and Windows DWM never trigger silent WDDM demotion of expert slabs to system RAM over PCIe.
    static const size_t margin_b = [] {
        const char* v = std::getenv("STRATA_WDDM_MARGIN_MB");
        const long long mb = (v && v[0]) ? std::atoll(v) : 3584LL;
        return (mb > 0) ? (static_cast<size_t>(mb) << 20) : size_t(0);
    }();
    static const size_t phys_margin_b = [] {
        const char* v = std::getenv("STRATA_WDDM_PHYS_MARGIN_MB");
        const long long mb = (v && v[0]) ? std::atoll(v) : 2304LL;
        const size_t pm = (mb > 0) ? (static_cast<size_t>(mb) << 20) : size_t(0);
        return std::min(pm, margin_b);
    }();
    const size_t safe_budget = (local.Budget > margin_b) ? (static_cast<size_t>(local.Budget) - margin_b) : 0;
    const size_t dxgi_free = (safe_budget > static_cast<size_t>(local.CurrentUsage))
                           ? (safe_budget - static_cast<size_t>(local.CurrentUsage)) : 0;

    uint64_t adapter_limit = 0, adapter_used = 0;
    const bool has_adapter_stats = entry.has_luid &&
        query_adapter_dedicated_vram(entry.luid, static_cast<uint64_t>(*total_bytes),
                                     &adapter_limit, &adapter_used);
    size_t eff_free = dxgi_free;
    uint64_t other_used = 0;
    size_t phys_cap = 0;
    if (has_adapter_stats) {
        const uint64_t used_all = std::max(adapter_used, static_cast<uint64_t>(local.CurrentUsage));
        other_used = (used_all > static_cast<uint64_t>(local.CurrentUsage))
                   ? (used_all - static_cast<uint64_t>(local.CurrentUsage)) : 0;
        const uint64_t reserve = used_all + static_cast<uint64_t>(phys_margin_b);
        const size_t phys_free = (adapter_limit > reserve)
                               ? static_cast<size_t>(adapter_limit - reserve) : 0;
        const uint64_t cap_u64 = (adapter_limit > other_used + static_cast<uint64_t>(phys_margin_b))
                               ? (adapter_limit - other_used - static_cast<uint64_t>(phys_margin_b)) : 0;
        phys_cap = static_cast<size_t>(cap_u64);
        if (eff_free > phys_free) eff_free = phys_free;
    }

    static std::atomic<bool> said{false};
    if (!said.exchange(true)) {
        if (has_adapter_stats) {
            std::fprintf(stderr, "strata-nemochonk: Windows budgets %llu of %llu MiB VRAM (safe cap %llu MiB, "
                                 "margin %llu MiB; adapter dedicated %llu/%llu MiB, other apps %llu MiB, "
                                 "phys cap %llu MiB, phys margin %llu MiB)\n",
                         static_cast<unsigned long long>(local.Budget >> 20),
                         static_cast<unsigned long long>(*total_bytes >> 20),
                         static_cast<unsigned long long>(safe_budget >> 20),
                         static_cast<unsigned long long>(margin_b >> 20),
                         static_cast<unsigned long long>(adapter_used >> 20),
                         static_cast<unsigned long long>(adapter_limit >> 20),
                         static_cast<unsigned long long>(other_used >> 20),
                         static_cast<unsigned long long>(phys_cap >> 20),
                         static_cast<unsigned long long>(phys_margin_b >> 20));
        } else {
            std::fprintf(stderr, "strata-nemochonk: Windows budgets %llu of %llu MiB VRAM (safe cap %llu MiB, "
                                 "margin %llu MiB; STRATA_WDDM_BUDGET=0: off, STRATA_WDDM_MARGIN_MB=N)\n",
                         static_cast<unsigned long long>(local.Budget >> 20),
                         static_cast<unsigned long long>(*total_bytes >> 20),
                         static_cast<unsigned long long>(safe_budget >> 20),
                         static_cast<unsigned long long>(margin_b >> 20));
        }
    }
    if (*free_bytes > eff_free) *free_bytes = eff_free;
    return e;
}

bool wddm_local_info(int device, uint64_t* budget_bytes, uint64_t* usage_bytes) {
    if (budget_bytes == nullptr || usage_bytes == nullptr) return false;
    static const bool off = [] {
        const char* v = std::getenv("STRATA_WDDM_BUDGET");
        return v != nullptr && std::atoi(v) == 0;
    }();
    if (off) return false;
    const AdapterEntry entry = budget_adapter_entry(device);
    DXGI_QUERY_VIDEO_MEMORY_INFO local{};
    if (entry.adapter == nullptr ||
        FAILED(entry.adapter->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &local)) ||
        local.Budget == 0) {
        return false;
    }
    *budget_bytes = local.Budget;
    *usage_bytes = local.CurrentUsage;
    return true;
}

}  // namespace strata::hip_compat
#endif
