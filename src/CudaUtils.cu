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
#include <list>
#include <mutex>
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
struct GPUSlab {
    void* base;
    size_t bytes; // full slab size
};

std::map<int, std::vector<GPUSlab>> slab_registry[MAXG];

FIDESlib::Stream s[MAXG];

#define MEMPOOL true

// void* GPUmalloc(int id, int bytes, cudaStream_t stream, FIDESlib::CKKS::Context& cc) {
void* GPUmalloc(int device, int bytes, cudaStream_t stream, bool cache) {
    void* ptr = nullptr;

    // one chunk per slab from 64 KiB up, so GPUtrim can return every freed limb to CUDA
    uint64_t slab_bytes = 0;

    if (bytes < 64 * 1024) {
        int next_pow2 = 1024;
        while (next_pow2 < bytes) {
            next_pow2 *= 2;
        }
        bytes = next_pow2;
        cache = true;
        slab_bytes = (uint64_t)bytes * 1024;   // small chunks keep FIDESlib's 1024 per slab
    }
    if (slab_bytes == 0) {
        slab_bytes = (uint64_t)bytes;
    }
    if (SlabPoolDisabled()) {
        SelectAllocatorStreamDevice(device, stream);
        CheckAllocatorCuda(cudaMallocAsync(&ptr, bytes, stream), "cudaMallocAsync");
        return ptr;
    }
#if MEMPOOL
    if (cache && (bytes & (bytes - 1)) == 0) {
        std::vector<void*>& free_limb = size_to_memory[device][bytes];

        if (s[device].ptr() == nullptr) {
            mempool_lock[device].lock();
            if (s[device].ptr() == nullptr) {
                s[device].init();
            }
            mempool_lock[device].unlock();
        }
        CudaCheckErrorModNoSync;
        if (free_limb.empty()) {
            uint64_t* base;
            cudaMallocAsync(&base, slab_bytes, s[device].ptr());

            mempool_lock[device].lock();
            slab_registry[device][bytes].push_back(GPUSlab{ (void*)base, slab_bytes });
            for (uint64_t i = 0; i < slab_bytes; i += bytes) {
                free_limb.emplace_back(((char*)base) + i);
            }
            // Keep the pool NVTX lifetime in sync with the memory actually reserved for this chunk size.
            NvtxPoolRecordSlab(device, bytes, slab_bytes);
            mempool_lock[device].unlock();
        }
        CudaCheckErrorModNoSync;

        // if (stream != nullptr) {
        s[device].record();
        CudaCheckErrorModNoSync;
        cudaStreamWaitEvent(stream, s[device].ev);
        //}

        CudaCheckErrorModNoSync;
        mempool_lock[device].lock();
        ptr = free_limb.back();
        free_limb.pop_back();
        mempool_lock[device].unlock();
        // ptr = free_limb.front();
        // free_limb.pop_front();
        // std::cout << "get " << ptr << std::endl;
        return ptr;
    }

#endif
    // std::cout << bytes << std::endl;
    cudaMallocAsync(&ptr, bytes, 0);

    return ptr;
}

thread_local bool gpufree_presynced = false;

void GPUfree(void* ptr, int device, int bytes, cudaStream_t stream, bool cache) {
    if (SlabPoolDisabled()) {
        if (ptr != nullptr) {
            SelectAllocatorStreamDevice(device, stream);
            CheckAllocatorCuda(cudaFreeAsync(ptr, stream), "cudaFreeAsync");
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
        std::vector<void*>& free_limb = size_to_memory[device][bytes];
        if (s[device].ptr() == nullptr) {
            mempool_lock[device].lock();
            s[device].init();
            mempool_lock[device].unlock();
        }
        CudaCheckErrorModNoSync;
        // cudaDeviceSynchronize();
        // if (stream != nullptr) {
        if (!gpufree_presynced) // redundant while ContextData::clearAuxilarPoly holds the device synchronized
            s[device].wait(stream);
        //}
        CudaCheckErrorModNoSync;
        mempool_lock[device].lock();
        free_limb.emplace_back(ptr);
        mempool_lock[device].unlock();
        // std::cout << "free " << ptr << std::endl;
        return;
    }
#endif

    cudaFreeAsync(ptr, stream);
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

    mempool_lock[device].lock();
    for (auto& [bytes, slabs] : slab_registry[device]) {
        std::vector<void*>& free_limb = size_to_memory[device][bytes];
        if (slabs.empty()) {
            continue;
        }

        // A slab is fully idle iff every slice we carved from it is back in the free list.
        // Count the free slices that fall inside each slab; foreign pointers match no slab.
        // binary search over sorted slab bases (one-chunk slabs make the linear scan quadratic)
        std::vector<size_t> order(slabs.size());
        for (size_t i = 0; i < order.size(); ++i)
            order[i] = i;
        std::sort(order.begin(), order.end(), [&](size_t x, size_t y) { return (char*)slabs[x].base < (char*)slabs[y].base; });
        auto slabOf = [&](void* p) -> long {
            auto it = std::upper_bound(order.begin(), order.end(), (char*)p,
                                       [&](char* q, size_t i) { return q < (char*)slabs[i].base; });
            if (it == order.begin())
                return -1;
            const size_t i = *(it - 1);
            return (char*)p < (char*)slabs[i].base + slabs[i].bytes ? (long)i : -1;
        };
        std::vector<size_t> freeCount(slabs.size(), 0);
        for (void* p : free_limb) {
            const long i = slabOf(p);
            if (i >= 0)
                freeCount[i]++;
        }

        std::vector<bool> freed(slabs.size(), false);
        bool any = false;
        for (size_t i = 0; i < slabs.size(); ++i) {
            if (freeCount[i] == slabs[i].bytes / bytes) {
                cudaFreeAsync(slabs[i].base, s[device].ptr());
                NvtxPoolReleaseSlab(device, bytes, slabs[i].bytes);
                freed[i] = true;
                any = true;
            }
        }
        if (!any) {
            continue;
        }

        // Drop the freed slabs' slices from the free list and the slabs from the registry.
        std::vector<void*> survivingChunks;
        survivingChunks.reserve(free_limb.size());
        for (void* p : free_limb) {
            const long i = slabOf(p);
            if (i < 0 || !freed[i]) {
                survivingChunks.push_back(p);
            }
        }
        free_limb = std::move(survivingChunks);

        std::vector<GPUSlab> survivingSlabs;
        for (size_t i = 0; i < slabs.size(); ++i) {
            if (!freed[i]) {
                survivingSlabs.push_back(slabs[i]);
            }
        }
        slabs = std::move(survivingSlabs);
    }
    mempool_lock[device].unlock();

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
        for (const auto& slab : slabs) {
            reserved += slab.bytes;
            total += slab.bytes / static_cast<size_t>(bytes);
        }
        const size_t free = size_to_memory[device][bytes].size();
        result.push_back(GPUPoolBucketStats{ static_cast<size_t>(bytes), slabs.size(), reserved, total, free, total >= free ? total - free : 0 });
    }
    return result;
}

int GetTargetThreads(int id) {
    return GPUprop[id].multiProcessorCount * GPUprop[id].maxThreadsPerMultiProcessor;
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
