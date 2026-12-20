//
// Created by carlosad on 25/03/24.
//

#include "CudaUtils.cuh"
#include <algorithm>
#include <cassert>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <execinfo.h>
#include <atomic>
#include <string_view>
#include <stdexcept>
#include <charconv>
#include <list>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include <new>
#include <set>
#include <string>
#include <utility>
#include <unistd.h>

#include "nvtx3/nvtx3.hpp"
#include <iostream>

// #include "driver_types.h"
#include "CKKS/Context.cuh"
#define DISABLE_STREAMS false

#include <cuda_runtime.h>

namespace FIDESlib {
extern std::vector<cudaDeviceProp> GPUprop;

[[noreturn]] void ReportCudaFailure(cudaError_t error, const char* file, int line, bool printBacktrace) {
    std::fprintf(stderr, "Cuda failure %s:%d: '%s'\n", file, line, cudaGetErrorString(error));
    std::fflush(stderr);
    if (printBacktrace) {
        void* frames[10];
        const int count = backtrace(frames, 10);
        backtrace_symbols_fd(frames, count, STDERR_FILENO);
    }
    breakpoint();

    // CUDA errors can be sticky. Static destructors could call CUDA again and re-enter here.
    std::fflush(stdout);
    std::_Exit(EXIT_FAILURE);
}

void CheckCudaSynchronization(cudaError_t result, const char* file, int line) {
    if (result != cudaSuccess && result != cudaErrorPeerAccessAlreadyEnabled)
        ReportCudaFailure(result, file, line);

    const cudaError_t lastError = cudaGetLastError();
    if (lastError != cudaSuccess && lastError != cudaErrorPeerAccessAlreadyEnabled)
        ReportCudaFailure(lastError, file, line);
}

struct my_domain {
    static constexpr char const* name{ "FIDESlib" };
};

nvtx3::domain const& D = nvtx3::domain::get<my_domain>();

// The memory-pool ranges live on their own domain so nsight-systems renders them as a separate
// NVTX row ("FIDESlibPool") instead of intermixing them with the FIDESlib stack/lifetime ranges.
struct memory_pool_domain {
    static constexpr char const* name{ "FIDESlibPool" };
};

nvtx3::domain const& D_pool = nvtx3::domain::get<memory_pool_domain>();

namespace {
bool EnvFlagEnabled(const char* name) {
    const char* value = std::getenv(name);
    if (value == nullptr)
        return false;
    std::string v(value);
    for (auto& c : v)
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return v == "1" || v == "true" || v == "on" || v == "yes";
}

bool SlabPoolDisabled() {
    // Keep the allocation and free paths paired for the lifetime of the process.
    static const bool disabled = EnvFlagEnabled("FIDESLIB_DISABLE_SLAB_POOL");
    return disabled;
}

void CheckAllocatorCuda(cudaError_t result, const char* operation) {
    if (result != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(result));
        std::exit(EXIT_FAILURE);
    }
}

void SelectAllocatorStreamDevice(int device, cudaStream_t stream) {
    if (stream == nullptr || stream == cudaStreamLegacy || stream == cudaStreamPerThread) {
        // Implicit streams are resolved on the calling thread's current device.
        CheckAllocatorCuda(cudaSetDevice(device), "cudaSetDevice");
        return;
    }
#if CUDART_VERSION >= 12080
    int streamDevice;
    CheckAllocatorCuda(cudaStreamGetDevice(stream, &streamDevice), "cudaStreamGetDevice");
    if (streamDevice != device) {
        std::fprintf(stderr, "GPU allocator received a stream on device %d for device %d\n", streamDevice, device);
        std::exit(EXIT_FAILURE);
    }
#endif
    // CUDA uses an explicit stream's device for stream-ordered allocation.
}

// A LIFETIME range aggregates every live object of one label: the entry keeps the number of
// live objects and, per named component, per-object getters returning their current memory
// footprint (in bytes), so the range message can render both the live count and the aggregate
// memory (e.g. "124 x Plaintext - 345.67 MB" or "1 x Context - 345.67 MB (Buffers 100.50 MB,
// Precomputed 245.17 MB)"). Re-rendering is deduplicated against the last emitted (count, bytes).
struct LifetimeEntry {
    void reset() {
        range.reset();
        count = 0;
        objects.clear();
        renderedCount = -1;
        renderedBytes = 0;
    }

    std::unique_ptr<nvtx3::unique_range_in<my_domain>> range;
    int count = 0;
    std::map<std::string, std::map<const void*, NvtxLifetimeBytesProvider>> objects; // component -> obj -> getter
    int renderedCount = -1;
    uint64_t renderedBytes = 0;
};
} // namespace

std::map<std::string, LifetimeEntry> lifetimes_map;
// Objects are created and destroyed from several host threads (e.g. Python threads preparing
// plaintexts), so the registry is serialized while tracking is on.
std::mutex lifetimes_lock;

bool CudaNvtxLifetimesEnabled() {
    static const bool enabled = EnvFlagEnabled("FIDESLIB_NVTX_LIFETIMES");
    return enabled;
}

std::string CudaNvtxFormatBytes(uint64_t bytes) {
    const double KB = 1024.0;
    const double MB = 1024.0 * 1024.0;
    const double GB = 1024.0 * 1024.0 * 1024.0;
    char buf[64];
    if (bytes >= GB) {
        snprintf(buf, sizeof(buf), "%.2f GB", bytes / GB);
    } else if (bytes >= MB) {
        snprintf(buf, sizeof(buf), "%.2f MB", bytes / MB);
    } else if (bytes >= KB) {
        snprintf(buf, sizeof(buf), "%.2f KB", bytes / KB);
    } else {
        snprintf(buf, sizeof(buf), "%llu B", static_cast<unsigned long long>(bytes));
    }
    return std::string(buf);
}

static void NvtxLifetimeRender(const std::string& msg, int count) {
    using namespace nvtx3;
    int size = msg.size();
    auto& entry = lifetimes_map[msg];

    // Sum the registered getters per component.
    uint64_t totalBytes = 0;
    std::map<std::string, uint64_t> componentBytes;
    for (const auto& [component, objs] : entry.objects) {
        uint64_t compBytes = 0;
        for (const auto& [obj, getter] : objs)
            compBytes += getter();
        componentBytes[component] = compBytes;
        totalBytes += compBytes;
    }

    // Nothing observable changed and the range is already emitted: skip to avoid churning the
    // timeline with identical updates (count unchanged and total memory unchanged).
    if (entry.range && entry.renderedCount == count && entry.renderedBytes == totalBytes) {
        return;
    }

    std::string m = std::to_string(count) + std::string(" x ") + msg + " - " + CudaNvtxFormatBytes(totalBytes);
    if (entry.objects.size() > 1) {
        m += " (";
        bool first = true;
        for (const auto& [component, compBytes] : componentBytes) {
            if (!first)
                m += ", ";
            m += component + " " + CudaNvtxFormatBytes(compBytes);
            first = false;
        }
        m += ")";
    }
    const event_attributes attr{ m,
        rgb{ (uint8_t)(255 - 101 * msg[size / 6]), (uint8_t)(255 - 101 * msg[size * 3 / 6]), (uint8_t)(255 - 101 * msg[size * 5 / 6]) },
        payload{ count },
        category{ static_cast<unsigned int>(LIFETIME) } };

    if (!entry.range) {
        entry.range = std::make_unique<unique_range_in<my_domain>>(attr);
    } else {
        *entry.range = unique_range_in<my_domain>(attr);
    }
    entry.renderedCount = count;
    entry.renderedBytes = totalBytes;
}

void CudaNvtxStart(const std::string msg, NVTX_CATEGORIES cat, int val) {
    if (cat == FUNCTION) {
        using namespace nvtx3;
        int size = msg.size();
        const event_attributes attr{ msg,
            rgb{ (uint8_t)(255 - 101 * msg[size / 6]), (uint8_t)(255 - 101 * msg[size * 3 / 6]), (uint8_t)(255 - 101 * msg[size * 5 / 6]) },
            payload{ val },
            category{ static_cast<unsigned int>(cat) } };

        nvtxDomainRangePushEx_impl_init_v3(D, reinterpret_cast<const nvtxEventAttributes_t*>(&attr));
        // nvtxRangePushEx(reinterpret_cast<const nvtxEventAttributes_t*>(&attr));
    } else if (cat == LIFETIME && CudaNvtxLifetimesEnabled()) {
        std::lock_guard<std::mutex> lock(lifetimes_lock);
        auto& entry = lifetimes_map[msg];
        entry.count += 1;
        NvtxLifetimeRender(msg, entry.count);
    }
    // nvtxRangePushA(msg.c_str());
}

void CudaNvtxStop(const std::string msg, NVTX_CATEGORIES cat) {
    if (cat == FUNCTION) {
        nvtxDomainRangePop(D);
    } else if (cat == LIFETIME && CudaNvtxLifetimesEnabled()) {
        std::lock_guard<std::mutex> lock(lifetimes_lock);
        auto it = lifetimes_map.find(msg);
        if (it == lifetimes_map.end()) {
            return;
        }
        auto& entry = it->second;
        entry.count -= 1;
        if (entry.count <= 0) {
            entry.reset();
        } else {
            NvtxLifetimeRender(msg, entry.count);
        }
    }
}

void CudaNvtxLifetimeRegisterBytes(const std::string& msg, const void* obj, const NvtxLifetimeBytesProvider& getter, const std::string& component) {
    if (!CudaNvtxLifetimesEnabled())
        return;
    std::lock_guard<std::mutex> lock(lifetimes_lock);
    auto& entry = lifetimes_map[msg];
    entry.objects[component][obj] = getter;
    if (entry.range) {
        NvtxLifetimeRender(msg, entry.count);
    }
}

void CudaNvtxLifetimeUnregisterBytes(const std::string& msg, const void* obj, const std::string& component) {
    if (!CudaNvtxLifetimesEnabled())
        return;
    std::lock_guard<std::mutex> lock(lifetimes_lock);
    auto it = lifetimes_map.find(msg);
    if (it == lifetimes_map.end()) {
        return;
    }
    auto& entry = it->second;
    auto compIt = entry.objects.find(component);
    if (compIt == entry.objects.end()) {
        return;
    }
    compIt->second.erase(obj);
    if (compIt->second.empty()) {
        entry.objects.erase(compIt);
    }
    if (entry.range) {
        NvtxLifetimeRender(msg, entry.count);
    }
}

void CudaNvtxLifetimeRefresh(const std::string& msg) {
    if (!CudaNvtxLifetimesEnabled())
        return;
    std::lock_guard<std::mutex> lock(lifetimes_lock);
    auto it = lifetimes_map.find(msg);
    if (it != lifetimes_map.end() && it->second.range) {
        NvtxLifetimeRender(msg, it->second.count);
    }
}

int getNumDevices() {
    int d;
    cudaGetDeviceCount(&d);
    return d;
};

void CudaHostSync() {
    cudaDeviceSynchronize();
}

namespace {
// NVTX lifetime ranges for the FIDESlib memory pool (see GPUmalloc): one persistent range per
// (device, chunk size) rendered as e.g. "Chunks of 512KB (2048 chunks) = 1GB".
// Allocation and explicit pool trimming update the reserved-memory total.
struct PoolLifetime {
    std::unique_ptr<nvtx3::unique_range_in<memory_pool_domain>> range;
    uint64_t chunks = 0;
    uint64_t totalBytes = 0;
};

std::map<int, std::map<int, PoolLifetime>> pool_lifetimes; // [device][chunkBytes]
std::set<int> pool_devices;                                // devices that allocated pool slabs
std::mutex pool_lifetimes_lock;                            // pool allocs are multi-threaded (per-device mempool locks differ)

std::string NvtxPoolFormatSize(uint64_t bytes) {
    const double KB = 1024.0;
    const double MB = 1024.0 * 1024.0;
    const double GB = 1024.0 * 1024.0 * 1024.0;
    char buf[64];
    if (bytes >= GB) {
        snprintf(buf, sizeof(buf), "%.0fGB", bytes / GB);
    } else if (bytes >= MB) {
        snprintf(buf, sizeof(buf), "%.0fMB", bytes / MB);
    } else if (bytes >= KB) {
        snprintf(buf, sizeof(buf), "%.0fKB", bytes / KB);
    } else {
        snprintf(buf, sizeof(buf), "%lluB", static_cast<unsigned long long>(bytes));
    }
    return std::string(buf);
}

void NvtxPoolRender(int device, int chunkBytes) {
    using namespace nvtx3;
    auto& info = pool_lifetimes[device][chunkBytes];
    std::string m = "Chunks of " + NvtxPoolFormatSize(chunkBytes) + " (" + std::to_string(info.chunks) + " chunks) = " + NvtxPoolFormatSize(info.totalBytes);
    if (pool_devices.size() > 1) {
        m = "GPU " + std::to_string(device) + ": " + m;
    }
    int size = m.size();
    const event_attributes attr{ m,
        rgb{ (uint8_t)(255 - 101 * m[size / 6]), (uint8_t)(255 - 101 * m[size * 3 / 6]), (uint8_t)(255 - 101 * m[size * 5 / 6]) },
        payload{ static_cast<int>(info.chunks) },
        category{ static_cast<unsigned int>(LIFETIME) } };
    if (!info.range) {
        info.range = std::make_unique<unique_range_in<memory_pool_domain>>(attr);
    } else {
        *info.range = unique_range_in<memory_pool_domain>(attr);
    }
}

void NvtxPoolRecordSlab(int device, int chunkBytes, uint64_t slabBytes) {
    if (!CudaNvtxLifetimesEnabled())
        return;
    std::lock_guard<std::mutex> lock(pool_lifetimes_lock);
    pool_devices.insert(device);
    auto& info = pool_lifetimes[device][chunkBytes];
    info.chunks += slabBytes / chunkBytes;
    info.totalBytes += slabBytes;
    NvtxPoolRender(device, chunkBytes);
}

void NvtxPoolReleaseSlab(int device, int chunkBytes, uint64_t slabBytes) {
    if (!CudaNvtxLifetimesEnabled())
        return;
    std::lock_guard<std::mutex> lock(pool_lifetimes_lock);
    auto& info = pool_lifetimes[device][chunkBytes];
    info.chunks -= slabBytes / chunkBytes;
    info.totalBytes -= slabBytes;
    if (info.totalBytes == 0)
        info.range.reset();
    else
        NvtxPoolRender(device, chunkBytes);
}

} // namespace

template <bool capture> void run_in_graph(cudaGraphExec_t& exec, Stream& s, std::function<void()> run) {
    cudaGraph_t graph;
    if constexpr (capture) {
        cudaStreamBeginCapture(s.ptr(), cudaStreamCaptureModeRelaxed);
        CudaCheckErrorModNoSync;
    }
    run();
    if constexpr (capture) {
        cudaStreamEndCapture(s.ptr(), &graph);
        if (!exec) {
            cudaGraphInstantiateWithFlags(&exec, graph, cudaGraphInstantiateFlagUseNodePriority);
            // cudaGraphInstantiate(&exec, graph, NULL, NULL, 0);
            CudaCheckErrorModNoSync;
        } else {
            if (cudaGraphExecUpdate(exec, graph, NULL) != cudaSuccess) {
                CudaCheckErrorModNoSync;
                // only instantiate a new graph if update fails
                cudaGraphExecDestroy(exec);
                cudaGraphInstantiateWithFlags(&exec, graph, cudaGraphInstantiateFlagUseNodePriority);
                // cudaGraphInstantiate(&exec, graph, NULL, NULL, 0);
                CudaCheckErrorModNoSync;
            }
        }
        cudaGraphDestroy(graph);
        cudaGraphLaunch(exec, s.ptr());
    }
}

template void run_in_graph<false>(cudaGraphExec_t& exec, Stream& s, std::function<void()> run);

template void run_in_graph<true>(cudaGraphExec_t& exec, Stream& s, std::function<void()> run);

/*
void Stream::wait(const Event &ev) const {
cudaStreamWaitEvent(ptr, ev.ptr());
}
*/
void Stream::capture_begin() {
    CudaCheckErrorMod;
    std::cout << "Hello capture" << std::endl;
    cudaStreamCaptureStatus cap;
    cudaStreamIsCapturing(ptr(), &cap);

    CudaCheckErrorMod;
    if (cap == cudaStreamCaptureStatusNone) {
        std::cout << "None" << std::endl;
        cudaStreamBeginCapture(ptr(), cudaStreamCaptureModeGlobal);
    } else if (cap == cudaStreamCaptureStatusActive) {
        std::cout << "Fail: activo" << std::endl;
    } else if (cap == cudaStreamCaptureStatusInvalidated) {
        std::cout << "Fail: invalidado" << std::endl;
    } else {
        std::cout << "Fail" << std::endl;
    }
    CudaCheckErrorMod;
}

void Stream::capture_end() {
    cudaGraph_t graph;
    cudaStreamEndCapture(ptr(), &graph);
    CudaCheckErrorMod;
    cudaGraphExec_t graphExec;
    cudaGraphInstantiate(&graphExec, graph, nullptr, nullptr, 0);
    CudaCheckErrorMod;
    cudaGraphDestroy(graph);
    CudaCheckErrorMod;
    cudaGraphLaunch(graphExec, 0);
    cudaGraphExecDestroy(graphExec);

    cudaStreamSynchronize(0);
}

void Stream::record(bool external) {
    // if (ptr_ == 0)
    //	return;
    CudaCheckErrorModNoSync;
#if !DISABLE_STREAMS
    // cudaEventDestroy(ev);
    // cudaEventCreate(&ev, cudaEventDisableTiming);
    assert(ptr_ != nullptr);
    assert(ev != nullptr);
    cudaEventRecordWithFlags(ev, ptr_, external ? cudaEventRecordExternal : cudaEventRecordDefault);
    updated = true;
#endif
}

void Stream::wait_recorded(const Stream& s) {
    if (ptr_ == 0 || s.ptr_ == 0 || ptr_ == s.ptr_)
        return;
#if !DISABLE_STREAMS
    assert(s.updated);
    cudaStreamWaitEvent(ptr_, s.ev);
    this->updated = false;
#endif
}

void Stream::wait(Stream& s, bool external) {
#if !DISABLE_STREAMS
    // CudaCheckErrorModNoSync;
    if (/*ptr_ == 0 ||*/ s.ptr_ == 0 || ptr_ == s.ptr_) {
        updated = false;
        return;
    }
    // assert(ptr_ != nullptr);
    // assert(s.ptr_ != nullptr);
    assert(s.ev != nullptr);
    if (!s.updated) {
        assert(!external); // Has to be recorded in the origin graph
        CudaCheckErrorModNoSync;
        cudaEventRecordWithFlags(s.ev, s.ptr_, cudaEventRecordDefault);
        s.updated = true;
        CudaCheckErrorModNoSync;
    }
    CudaCheckErrorModNoSync;
    cudaStreamWaitEvent(ptr_, s.ev, external ? cudaEventWaitExternal : cudaEventWaitDefault);
    this->updated = false;
#endif
    CudaCheckErrorModNoSync;
}

void Stream::wait(cudaStream_t s) {
#if !DISABLE_STREAMS
    // CudaCheckErrorModNoSync;
    if (s == 0 || s == ptr_) {
        updated = false;
        return;
    }
    assert(ptr_ != nullptr);
    assert(ev != nullptr);
    CudaCheckErrorModNoSync;
    cudaEventRecordWithFlags(ev, s, cudaEventRecordDefault);
    updated = false;
    CudaCheckErrorModNoSync;

    CudaCheckErrorModNoSync;
    cudaStreamWaitEvent(ptr_, ev, cudaEventWaitDefault);
#endif
    CudaCheckErrorModNoSync;
}

int low = -1;
int high = -1;

constexpr int POOL_SIZE = 37;
cudaStream_t stream_pool[MAXG][POOL_SIZE];

bool initPool() {
    int current;
    CheckAllocatorCuda(cudaGetDevice(&current), "cudaGetDevice");
    int devs;
    CheckAllocatorCuda(cudaGetDeviceCount(&devs), "cudaGetDeviceCount");
    for (int j = 0; j < devs; j++) {
        cudaSetDevice(j);
        for (int i = 0; i < POOL_SIZE; ++i) {
            cudaStreamCreateWithFlags(&stream_pool[j][i], 0);
        }
    }
    CheckAllocatorCuda(cudaSetDevice(current), "cudaSetDevice");
    return true;
}

#define USEPOOL true
#if USEPOOL
// The pool is created on first use instead of from a static initializer. A static
// initializer issues the first CUDA runtime calls of the process before main(); if one
// of them fails (e.g. cudaGetDeviceCount on a host with a degraded GPU) the runtime
// stays in the error state, the pool remains empty and Stream::init crashes later.
bool poolInitialized() {
    static const bool initialized = initPool();
    return initialized;
}
#else
bool initialized = false;
#endif

void Stream::init(int priority) {
    static int assigner_idx[MAXD] = { 0 };
    if (ptr_) {
        // free[ptr]++;
        cudaEventDestroy(ev);
        // cudaStreamDestroy(ptr_);
        ptr_ = nullptr;
        ev = nullptr;
    }

#if !DISABLE_STREAMS
#if USEPOOL
    poolInitialized();
#endif
    if (high == -1) {
        cudaDeviceGetStreamPriorityRange(&low, &high);
    }

    // int prio = low + priority * ((high - low - 1)) / 100;

#if USEPOOL
    int dev;
    cudaGetDevice(&dev);
    ptr_ = stream_pool[dev][assigner_idx[dev]];
    assigner_idx[dev] += 1;
    if (assigner_idx[dev] >= POOL_SIZE)
        assigner_idx[dev] -= POOL_SIZE;
#else
    cudaStreamCreateWithPriority(&ptr_, 0 /*cudaStreamNonBlocking*/, priority);
    // cudaStreamCreateWithFlags(&ptr, cudaStreamNonBlocking);
#endif

    // One event per stream, and ONE creation: the second call used to overwrite `ev`
    // with a fresh event and strand the first one. Nothing held its handle any more, so
    // ~Stream() could not destroy it and every Stream::init() leaked ~500 B of host
    // driver memory. With the auxiliary-RNSPoly cache disabled (see
    // FIDESLIB_AUX_POLY_CACHE_LIMIT) each ciphertext builds fresh RNSPolys, so this ran
    // at hundreds of thousands of events per training step.
    cudaEventCreateWithFlags(&ev, cudaEventDisableTiming);
#else
    ptr_ = nullptr;
    ev = nullptr;
#endif
    // free[ptr] = 0;
}

void Stream::initDefault() {
    ptr_ = 0;
    ev = nullptr;
    updated = true;
}

// std::map<void *, int> free;

Stream::~Stream() {
    if (ptr_) {
        // free[ptr]++;
        // cudaStreamDestroy(ptr_);
        ptr_ = nullptr;
    }
    if (ev) {
        cudaEventDestroy(ev);
        ev = nullptr;
    }
}

Stream::Stream() = default;

Stream::Stream(Stream&& s) noexcept : ptr_(s.ptr_), ev(s.ev) {
    s.ptr_ = nullptr;
    s.ev = nullptr;
}

std::vector<cudaDeviceProp> GPUprop;

void initGPUprop() {
    if (GPUprop.empty()) {
        int count = 0;
        cudaGetDeviceCount(&count);
        for (int i = 0; i < count; ++i) {
            GPUprop.emplace_back();
            cudaGetDeviceProperties(&GPUprop.back(), i);

            std::cout << "GPU " << i << ": " << GPUprop[i].name << "\n SMs: " << GPUprop[i].multiProcessorCount
                      << ", SharedMem: " << GPUprop[i].sharedMemPerMultiprocessor / 1024l << " KB, Blocks/SM: " << GPUprop[i].maxBlocksPerMultiProcessor
                      << ", Threads/SM: " << GPUprop[i].maxThreadsPerMultiProcessor << ", L2 size: " << GPUprop[i].l2CacheSize / (1024l * 1024l)
                      << " MB, Bus: " << (long long)GPUprop[i].memoryBusWidth

                      << "-bit" << std::endl;
        }
    }
}

std::mutex mempool_lock[MAXG];

std::map<int, std::vector<void*>> size_to_memory[MAXG];

// GPUtrim needs to give whole slabs back to the driver, but the free list above is a flat
// list of interchangeable void* slices with no record of which cudaMallocAsync slab each
// one came from -- and only a slab's original base pointer is a valid cudaFreeAsync
// argument, never a mid-slab slice. So, non-invasively, we remember every slab we carve
// (its base + full size) here at allocation time and leave the malloc/free hot path
// otherwise untouched. Pointers that end up in a bucket without belonging to any recorded
// slab (e.g. a foreign cudaMalloc'd buffer freed with bytes<64K, which the coercion below
// files into the 1024-byte bucket) simply fall inside no slab and are never trimmed --
// exactly the original behavior.

// chunk size -> slab base -> full slab size; ordered by base so a chunk finds its slab in O(log n)
std::map<int, std::map<char*, size_t>> slab_registry[MAXG];

FIDESlib::Stream s[MAXG];

#define MEMPOOL true

// ---- VRAM budget ----
// vram_reserved: bytes the allocator holds from CUDA, slabs plus direct allocations; the latter are recorded by
// pointer, as some callers free with a size other than the one they allocated.
std::atomic<size_t> vram_reserved[MAXG];
std::atomic<size_t> vram_peak[MAXG];
std::atomic<size_t> vram_budget[MAXG]; // 0: no budget
std::unordered_map<void*, size_t> direct_bytes[MAXG];
std::mutex direct_lock[MAXG];
std::mutex reclaim_lock;
std::map<int, GPUreclaimer> reclaimers[MAXG];
int next_reclaimer = 1;
std::mutex reclaim_run_lock;
thread_local bool in_reclaim = false;
// reserved bytes when making room last came up short (0: it did not); the next try waits for budget/16 more
std::atomic<size_t> room_short_at[MAXG];
// bytes handed out and not yet freed (reserved less idle), and their peak since GPUresetLivePeak()
std::atomic<size_t> vram_live[MAXG];
std::atomic<size_t> vram_live_peak[MAXG];

static void addLive(const int device, const size_t bytes) {
    const size_t now = vram_live[device].fetch_add(bytes) + bytes;
    size_t peak = vram_live_peak[device].load();
    while (now > peak && !vram_live_peak[device].compare_exchange_weak(peak, now)) {
    }
}

// floored at 0: a foreign buffer freed into the pool (see above) was never added
static void subLive(const int device, const size_t bytes) {
    size_t now = vram_live[device].load();
    while (!vram_live[device].compare_exchange_weak(now, now - std::min(now, bytes))) {
    }
}

static void addReserved(const int device, const size_t bytes) {
    const size_t now = vram_reserved[device].fetch_add(bytes) + bytes;
    size_t peak = vram_peak[device].load();
    while (now > peak && !vram_peak[device].compare_exchange_weak(peak, now)) {
    }
}

static void recordDirect(const int device, void* ptr, const size_t bytes) {
    {
        std::lock_guard lock(direct_lock[device]);
        direct_bytes[device][ptr] = bytes;
    }
    addReserved(device, bytes);
    addLive(device, bytes);
}

static void forgetDirect(const int device, void* ptr) {
    size_t bytes = 0;
    {
        std::lock_guard lock(direct_lock[device]);
        auto it = direct_bytes[device].find(ptr);
        if (it == direct_bytes[device].end())
            return;
        bytes = it->second;
        direct_bytes[device].erase(it);
    }
    vram_reserved[device].fetch_sub(bytes);
    subLive(device, bytes);
}

/// Give every slab whose slices are all back in the free lists to CUDA. Call with mempool_lock[device] held. The
/// cudaFreeAsync goes on the pool stream, which waited for every freed slice's last user (GPUfree), so no kernel
/// can still be using a slab it releases; CUDA's pool keeps the memory for the next cudaMallocAsync.
static size_t releaseIdleSlabsLocked(const int device) {
    size_t released = 0;
    for (auto& [bytes, slabs] : slab_registry[device]) {
        std::vector<void*>& free_limb = size_to_memory[device][bytes];
        if (slabs.empty() || free_limb.empty())
            continue;
        // the slab holding p, or end() for a foreign pointer
        auto slabOf = [&](void* p) {
            auto it = slabs.upper_bound((char*)p);
            if (it == slabs.begin())
                return slabs.end();
            --it;
            const size_t offset = (char*)p - it->first;
            return offset < it->second && offset % bytes == 0 ? it : slabs.end();
        };
        // a slab is idle when every slice carved from it is back in the free list
        std::unordered_map<char*, size_t> free_count;
        for (void* p : free_limb) {
            const auto it = slabOf(p);
            if (it != slabs.end())
                free_count[it->first]++;
        }
        std::unordered_set<char*> idle;
        for (const auto& [base, n] : free_count)
            if (n == slabs.at(base) / bytes)
                idle.insert(base);
        if (idle.empty())
            continue;
        std::vector<void*> surviving;
        surviving.reserve(free_limb.size());
        for (void* p : free_limb) {
            const auto it = slabOf(p);
            if (it == slabs.end() || !idle.contains(it->first))
                surviving.push_back(p);
        }
        free_limb = std::move(surviving);
        for (char* base : idle) {
            const size_t slab_bytes = slabs.at(base);
            cudaFreeAsync(base, s[device].ptr());
            NvtxPoolReleaseSlab(device, bytes, slab_bytes);
            released += slab_bytes;
            slabs.erase(base);
        }
    }
    vram_reserved[device].fetch_sub(released);
    return released;
}

static size_t releaseIdleSlabs(const int device) {
    if (SlabPoolDisabled() || s[device].ptr() == nullptr)
        return 0;
    std::lock_guard lock(mempool_lock[device]);
    return releaseIdleSlabsLocked(device);
}

/// Ask the reclaimers of `device` to evict until `want` more bytes are back with CUDA. Reclaimers only free, but the
/// guard keeps an allocation made from inside one from reclaiming again.
static void reclaimFor(const int device, const size_t want) {
    if (in_reclaim || want == 0)
        return;
    std::vector<GPUreclaimer> fs;
    {
        std::lock_guard lock(reclaim_lock);
        for (auto& [id, f] : reclaimers[device])
            fs.push_back(f);
    }
    std::lock_guard run(reclaim_run_lock);
    struct Guard {
        Guard() { in_reclaim = true; }
        ~Guard() { in_reclaim = false; }
    } guard;
    const size_t start = vram_reserved[device].load();
    for (auto& f : fs) {
        const size_t now = vram_reserved[device].load();
        const size_t done = start > now ? start - now : 0;
        if (done >= want)
            break;
        f(want - done);
        releaseIdleSlabs(device);
    }
}

size_t GPUreleaseIdle(const int device) {
    return releaseIdleSlabs(device);
}

size_t GPUidleBytes(const int device, const size_t min_chunk) {
    if (SlabPoolDisabled())
        return 0;
    std::lock_guard lock(mempool_lock[device]);
    size_t idle = 0;
    for (const auto& [bytes, chunks] : size_to_memory[device])
        if (static_cast<size_t>(bytes) >= min_chunk)
            idle += chunks.size() * static_cast<size_t>(bytes);
    return idle;
}

void GPUsetBudget(const int device, const size_t bytes) {
    vram_budget[device] = bytes == SIZE_MAX ? 0 : std::max<size_t>(bytes, 1);
}

size_t GPUbudget(const int device) {
    const size_t b = vram_budget[device].load();
    return b == 0 ? SIZE_MAX : b;
}

size_t GPUliveBytes(const int device) {
    return vram_live[device].load();
}

size_t GPUlivePeak(const int device) {
    return vram_live_peak[device].load();
}

void GPUresetLivePeak(const int device) {
    vram_live_peak[device] = vram_live[device].load();
}

size_t GPUreservedBytes(const int device) {
    return vram_reserved[device].load();
}

size_t GPUpeakReservedBytes(const int device) {
    return vram_peak[device].load();
}

void GPUresetPeak(const int device) {
    vram_peak[device] = vram_reserved[device].load();
}

int GPUaddReclaimer(const int device, GPUreclaimer reclaim) {
    std::lock_guard lock(reclaim_lock);
    const int id = next_reclaimer++;
    reclaimers[device].emplace(id, std::move(reclaim));
    return id;
}

void GPUremoveReclaimer(const int device, const int id) {
    std::lock_guard lock(reclaim_lock);
    reclaimers[device].erase(id);
}

bool GPUmakeRoom(const int device, const size_t bytes) {
    const size_t budget = vram_budget[device].load();
    if (budget == 0)
        return true;
    auto fits = [&] { return vram_reserved[device].load() + bytes <= budget; };
    if (fits()) {
        room_short_at[device] = 0;
        return true;
    }
    // over budget with nothing left to evict: retry only after budget/16 more, not on every allocation
    const size_t short_at = room_short_at[device].load();
    if (short_at != 0 && vram_reserved[device].load() + bytes < short_at + budget / 16)
        return false;
    releaseIdleSlabs(device);
    if (!fits())
        // evict 1/16 of the budget past the request, so the allocations right after it do not come back here at once
        reclaimFor(device, vram_reserved[device].load() + bytes + budget / 16 - budget);
    const bool ok = fits();
    room_short_at[device] = ok ? 0 : std::max<size_t>(vram_reserved[device].load(), 1);
    return ok;
}

/// CUDA itself is out of memory: release everything idle (FIDESlib's slabs and CUDA's pool) and evict what can be
/// evicted, budget or not, before the caller retries once. Call without mempool_lock[device].
static void recoverFromOutOfMemory(const int device, const size_t bytes) {
    cudaGetLastError();
    releaseIdleSlabs(device);
    const size_t budget = vram_budget[device].load();
    reclaimFor(device, bytes + (budget ? budget / 16 : bytes));
    int current;
    cudaGetDevice(&current);
    cudaSetDevice(device);
    cudaDeviceSynchronize();
    cudaMemPool_t mp;
    cudaDeviceGetDefaultMemPool(&mp, device);
    cudaMemPoolTrimTo(mp, 0);
    cudaSetDevice(current);
}

/// cudaMallocAsync under the budget, with one retry after recoverFromOutOfMemory(). Call without mempool_lock[device].
static cudaError_t reserveFromCuda(const int device, void** ptr, const size_t bytes, cudaStream_t stream) {
    GPUmakeRoom(device, bytes);
    cudaError_t err = cudaMallocAsync(ptr, bytes, stream);
    if (err != cudaErrorMemoryAllocation)
        return err;
    recoverFromOutOfMemory(device, bytes);
    return cudaMallocAsync(ptr, bytes, stream);
}

/// Slab size for chunks of 64 KiB and up: FIDESLIB_SLAB_SIZE_MIB (default 1024) rounded down to whole chunks, at least
/// one chunk. 0 gives one chunk per slab, so a freed chunk can go back to CUDA on its own.
static size_t largeSlabBytes(const size_t chunkBytes) {
    static const size_t target = []() -> size_t {
        constexpr size_t MiB = 1024 * 1024;
        const char* value = std::getenv("FIDESLIB_SLAB_SIZE_MIB");
        if (!value || !*value)
            return 1024 * MiB;
        std::string_view text(value);
        size_t mib = 0;
        const auto end = text.data() + text.size();
        const auto result = std::from_chars(text.data(), end, mib);
        if (result.ec != std::errc{} || result.ptr != end || mib > SIZE_MAX / MiB)
            throw std::invalid_argument("FIDESLIB_SLAB_SIZE_MIB must be a nonnegative integer MiB size that fits in size_t");
        return mib * MiB;
    }();
    return std::max(size_t{ 1 }, target / chunkBytes) * chunkBytes;
}

// void* GPUmalloc(int id, int bytes, cudaStream_t stream, FIDESlib::CKKS::Context& cc) {
void* GPUmalloc(int device, int bytes, cudaStream_t stream, bool cache) {
    void* ptr = nullptr;

    const bool small = bytes < 64 * 1024;
    if (small) {
        int next_pow2 = 1024;
        while (next_pow2 < bytes) {
            next_pow2 *= 2;
        }
        bytes = next_pow2;
        cache = true;
    }
    if (SlabPoolDisabled()) {
        SelectAllocatorStreamDevice(device, stream);
        CheckAllocatorCuda(reserveFromCuda(device, &ptr, bytes, stream), "cudaMallocAsync");
        recordDirect(device, ptr, bytes);
        return ptr;
    }
#if MEMPOOL
    if (cache && (bytes & (bytes - 1)) == 0) {
        // Observe the free list and order the handoff under the same lock: a slice freed after our wait was enqueued
        // cannot be handed over unordered.
        std::unique_lock lock(mempool_lock[device]);
        auto& free_limb = size_to_memory[device][bytes];
        if (s[device].ptr() == nullptr)
            s[device].init();
        CudaCheckErrorModNoSync;
        const size_t slab_bytes = small ? size_t(bytes) * 1024 : largeSlabBytes(bytes);
        if (free_limb.empty() && GPUbudget(device) != SIZE_MAX) {
            // making room evicts, and evictions free through this lock: let go of it meanwhile
            lock.unlock();
            GPUmakeRoom(device, slab_bytes);
            lock.lock();
        }
        if (free_limb.empty()) {
            void* base = nullptr;
            cudaError_t err = cudaMallocAsync(&base, slab_bytes, s[device].ptr());
            if (err == cudaErrorMemoryAllocation) {
                lock.unlock();
                recoverFromOutOfMemory(device, slab_bytes);
                lock.lock();
                err = cudaMallocAsync(&base, slab_bytes, s[device].ptr());
            }
            CheckAllocatorCuda(err, "cudaMallocAsync");
            addReserved(device, slab_bytes);
            slab_registry[device][bytes].emplace((char*)base, slab_bytes);
            for (size_t i = 0; i < slab_bytes; i += bytes)
                free_limb.emplace_back(((char*)base) + i);
            // Keep the pool NVTX lifetime in sync with the memory actually reserved for this chunk size.
            NvtxPoolRecordSlab(device, bytes, slab_bytes);
        }
        CudaCheckErrorModNoSync;
        s[device].record();
        CudaCheckErrorModNoSync;
        cudaStreamWaitEvent(stream, s[device].ev);
        CudaCheckErrorModNoSync;
        ptr = free_limb.back();
        free_limb.pop_back();
        addLive(device, bytes);
        return ptr;
    }

#endif
    // std::cout << bytes << std::endl;
    CheckAllocatorCuda(reserveFromCuda(device, &ptr, bytes, 0), "cudaMallocAsync");
    recordDirect(device, ptr, bytes);

    return ptr;
}

thread_local bool gpufree_presynced = false;

void GPUfree(void* ptr, int device, int bytes, cudaStream_t stream, bool cache) {
    if (SlabPoolDisabled()) {
        if (ptr != nullptr) {
            SelectAllocatorStreamDevice(device, stream);
            CheckAllocatorCuda(cudaFreeAsync(ptr, stream), "cudaFreeAsync");
            forgetDirect(device, ptr);
        }
        return;
    }

    if (bytes < 64 * 1024) {
        int next_pow2 = 1024;
        while (next_pow2 < bytes) {
            next_pow2 *= 2;
        }
        bytes = next_pow2;
        cache = true;
    }

#if MEMPOOL
    if (cache && (bytes & (bytes - 1)) == 0) {
        std::lock_guard lock(mempool_lock[device]);
        auto& free_limb = size_to_memory[device][bytes];
        if (s[device].ptr() == nullptr)
            s[device].init();
        CudaCheckErrorModNoSync;
        if (!gpufree_presynced) // redundant while ContextData::clearAuxilarPoly holds the device synchronized
            s[device].wait(stream);
        CudaCheckErrorModNoSync;
        free_limb.emplace_back(ptr);
        subLive(device, bytes);
        return;
    }
#endif

    cudaFreeAsync(ptr, stream);
    forgetDirect(device, ptr);
}

__global__ void fenceKernel() {}

cudaEvent_t fence_ev[MAXG];

void GPUfence(const int device) {
    int current;
    cudaGetDevice(&current);
    cudaSetDevice(device);
    // the legacy stream waits for every blocking stream, so its kernel ends after all work enqueued so far
    fenceKernel<<<1, 1, 0, cudaStreamLegacy>>>();
    std::lock_guard lock(mempool_lock[device]);
    if (s[device].ptr() == nullptr)
        s[device].init();
    if (fence_ev[device] == nullptr)
        cudaEventCreateWithFlags(&fence_ev[device], cudaEventDisableTiming);
    cudaEventRecord(fence_ev[device], cudaStreamLegacy);
    // every later handoff waits on the pool stream, so memory freed from here on is reused after the fence
    cudaStreamWaitEvent(s[device].ptr(), fence_ev[device]);
    cudaSetDevice(current);
}

void GPUpoolWait(const int device, cudaEvent_t event) {
    std::lock_guard lock(mempool_lock[device]);
    if (s[device].ptr() == nullptr)
        s[device].init();
    cudaStreamWaitEvent(s[device].ptr(), event);
}

void GPUorderAfterPool(const int device, cudaStream_t stream) {
    std::lock_guard lock(mempool_lock[device]);
    if (s[device].ptr() == nullptr)
        s[device].init();
    s[device].record();
    cudaStreamWaitEvent(stream, s[device].ev);
}

void GPUtrim(int device) {
    if (SlabPoolDisabled()) {
        CheckAllocatorCuda(cudaSetDevice(device), "cudaSetDevice");
        CheckAllocatorCuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
        cudaMemPool_t pool;
        CheckAllocatorCuda(cudaDeviceGetMemPool(&pool, device), "cudaDeviceGetMemPool");
        CheckAllocatorCuda(cudaMemPoolTrimTo(pool, 0), "cudaMemPoolTrimTo");
        return;
    }
    cudaSetDevice(device);
    if (s[device].ptr() == nullptr) {
        s[device].init();
    }
    // Slices were pushed back onto the free list only after waiting on their owning stream
    // (see GPUfree), but that wait is stream-ordered, not host-blocking: sync here so the
    // cudaFreeAsync below cannot race a kernel still using a slab we are about to release.
    cudaStreamSynchronize(s[device].ptr());

    {
        std::lock_guard lock(mempool_lock[device]);
        releaseIdleSlabsLocked(device);
    }

    // The cudaFreeAsync calls above only return slabs to the async-malloc pool; because the
    // pool's release threshold is pinned to UINT64_MAX at context creation (see
    // ContextData::ContextData), the pool caches that memory instead of handing it back to
    // the OS -- so cudaMemGetInfo/nvidia-smi would still report it as used. Drain the frees,
    // then explicitly trim the pool to 0 bytes reserved so the now-idle slabs actually
    // become free VRAM the rest of the system can use. Live allocations are untouched.
    cudaStreamSynchronize(s[device].ptr());
    cudaMemPool_t mp;
    cudaDeviceGetDefaultMemPool(&mp, device);
    cudaMemPoolTrimTo(mp, 0);
}

std::vector<GPUPoolBucketStats> GPUmemoryPoolStats(int device) {
    if (SlabPoolDisabled())
        return {};
    cudaSetDevice(device);
    if (s[device].ptr() != nullptr)
        cudaStreamSynchronize(s[device].ptr());

    std::lock_guard<std::mutex> guard(mempool_lock[device]);
    std::vector<GPUPoolBucketStats> result;
    for (const auto& [bytes, slabs] : slab_registry[device]) {
        size_t reserved = 0;
        size_t total = 0;
        for (const auto& [base, slab_bytes] : slabs) {
            reserved += slab_bytes;
            total += slab_bytes / static_cast<size_t>(bytes);
        }
        const size_t free = size_to_memory[device][bytes].size();
        result.push_back(GPUPoolBucketStats{ static_cast<size_t>(bytes), slabs.size(), reserved, total, free, total >= free ? total - free : 0 });
    }
    return result;
}

int GetTargetThreads(int id) {
    return GPUprop[id].multiProcessorCount * GPUprop[id].maxThreadsPerMultiProcessor;
}

namespace {
// free pinned buffers by size in words, each with the event of its last copy (shortcut: never shrinks; it peaks at the
// most ciphertext data offloaded at once, as the pageable copies did)
std::mutex pinned_lock;
std::map<size_t, std::vector<std::pair<uint64_t*, cudaEvent_t>>> pinned_free;
} // namespace

PinnedBuffer::PinnedBuffer(const size_t words) : n(words) {
    if (words == 0)
        return;
    {
        std::lock_guard lock(pinned_lock);
        auto& list = pinned_free[words];
        for (auto it = list.begin(); it != list.end(); ++it) {
            if (it->second == nullptr || cudaEventQuery(it->second) == cudaSuccess) {
                p = it->first;
                done = it->second;
                list.erase(it);
                return;
            }
        }
    }
    cudaGetLastError();
    if (cudaHostAlloc(reinterpret_cast<void**>(&p), words * sizeof(uint64_t), cudaHostAllocPortable) != cudaSuccess) {
        cudaGetLastError();
        p = nullptr;
    }
}

PinnedBuffer::~PinnedBuffer() {
    release();
}

void PinnedBuffer::release() {
    if (p != nullptr) {
        std::lock_guard lock(pinned_lock);
        pinned_free[n].emplace_back(p, done);
    } else if (done != nullptr) {
        cudaEventDestroy(done);
    }
    p = nullptr;
    done = nullptr;
}

PinnedBuffer::PinnedBuffer(PinnedBuffer&& o) noexcept
: p(std::exchange(o.p, nullptr)), n(std::exchange(o.n, 0)), done(std::exchange(o.done, nullptr)) {
}

PinnedBuffer& PinnedBuffer::operator=(PinnedBuffer&& o) noexcept {
    if (this != &o) {
        release();
        p = std::exchange(o.p, nullptr);
        n = std::exchange(o.n, 0);
        done = std::exchange(o.done, nullptr);
    }
    return *this;
}

void PinnedBuffer::record(cudaStream_t stream) {
    if (done == nullptr)
        cudaEventCreateWithFlags(&done, cudaEventDisableTiming);
    cudaEventRecord(done, stream);
}

void PinnedBuffer::wait(cudaStream_t stream) const {
    if (done != nullptr)
        cudaStreamWaitEvent(stream, done);
}

HostRows::HostRows(const size_t rows_, const size_t n_) : nrows(rows_), n(n_) {
    const size_t bytes = nrows * n * sizeof(uint64_t);
    if (bytes == 0)
        return;
    // Portable: a multi-GPU context copies from here onto every one of its devices.
    if (cudaHostAlloc(reinterpret_cast<void**>(&words), bytes, cudaHostAllocPortable) == cudaSuccess) {
        is_pinned = true;
    } else {
        cudaGetLastError(); // clear the failed allocation: ordinary memory still works, slower
        words = static_cast<uint64_t*>(std::malloc(bytes));
        if (words == nullptr)
            throw std::bad_alloc();
    }
}

HostRows::~HostRows() {
    release();
}

HostRows::HostRows(HostRows&& o) noexcept
: words(std::exchange(o.words, nullptr)), nrows(std::exchange(o.nrows, 0)), n(std::exchange(o.n, 0)), is_pinned(o.is_pinned) {
}

HostRows& HostRows::operator=(HostRows&& o) noexcept {
    if (this != &o) {
        release();
        words = std::exchange(o.words, nullptr);
        nrows = std::exchange(o.nrows, 0);
        n = std::exchange(o.n, 0);
        is_pinned = o.is_pinned;
    }
    return *this;
}

void HostRows::release() {
    if (words != nullptr) {
        if (is_pinned) {
            // Fails harmlessly when the CUDA runtime is already gone at process exit.
            if (cudaFreeHost(words) != cudaSuccess)
                cudaGetLastError();
        } else {
            std::free(words);
        }
        words = nullptr;
    }
}

} // namespace FIDESlib
