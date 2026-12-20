//
// Created by carlosad on 14/03/24.
//

#ifndef FIDESLIB_CUDAUTILS_CUH
#define FIDESLIB_CUDAUTILS_CUH

#include <cuda.h>
#include <driver_types.h>
#include <cstdlib>
#include <functional>
#include <map>
#include <memory>
#include <string>

namespace FIDESlib {
void initGPUprop();
int GetTargetThreads(int id);

enum NVTX_CATEGORIES { NONE, LIFETIME, FUNCTION };

void CudaNvtxStart(const std::string msg, NVTX_CATEGORIES cat = FUNCTION, int val = 0);
void CudaNvtxStop(const std::string msg = "", NVTX_CATEGORIES cat = FUNCTION);

// Lifetime-range memory tracking. Objects that open a LIFETIME range (via CudaNvtxStart /
// CudaNvtxRange) can register a getter returning their current memory footprint; the range
// message then renders as "N x Label - X.XX MB". Getter values can be registered per named
// component (e.g. "Precomputed" and "Buffers"), which renders a breakdown like
// "1 x Context - 345.67 MB (Buffers 100.50 MB, Precomputed 245.17 MB)". Unregister is
// idempotent, and getters are only queried while their object is registered (an object must
// unregister before its members die).
//
// Re-rendering is deduplicated: the range is only (re)emitted when the live count or the
// aggregate byte total actually changed, so size-change notifications that end up not altering
// the value (e.g. an aux poly that reallocates to the same size) do not churn the timeline.
//
// Lifetime tracking is off by default: every registration, release and size change re-sums the
// footprint of all live objects of its label, which costs host time proportional to the number of
// resident objects even when no profiler is attached. Set FIDESLIB_NVTX_LIFETIMES=1 (or true, on,
// yes) before the process starts to turn it on for memory profiling in Nsight Systems. The
// environment is read once, at the first query. With it off, the LIFETIME ranges below (objects
// and the FIDESlibPool memory-pool row) are not emitted, and the registry calls return at once
// without querying getters. FUNCTION ranges and the caches' resident-byte counters are unaffected.
bool CudaNvtxLifetimesEnabled();

using NvtxLifetimeBytesProvider = std::function<uint64_t()>;
void CudaNvtxLifetimeRegisterBytes(const std::string& msg, const void* obj, const NvtxLifetimeBytesProvider& getter, const std::string& component = "");
void CudaNvtxLifetimeUnregisterBytes(const std::string& msg, const void* obj, const std::string& component = "");
void CudaNvtxLifetimeRefresh(const std::string& msg);
std::string CudaNvtxFormatBytes(uint64_t bytes);

class CudaNvtxRange {
    const std::string msg;
    const NVTX_CATEGORIES cat;
    bool valid = true;

  public:
    explicit CudaNvtxRange(const std::string msg, NVTX_CATEGORIES cat = FUNCTION, int val = 0) : msg(msg), cat(cat) {
        CudaNvtxStart(msg, cat, val);
    }

    CudaNvtxRange(CudaNvtxRange&& r) noexcept : msg(r.msg), cat(r.cat) {
        this->valid = r.valid;
        r.valid = false;
    }

    ~CudaNvtxRange() {
        if (valid)
            CudaNvtxStop(msg, cat);
    }
};

int getNumDevices();

void CudaHostSync();

inline void breakpoint() {
}

[[noreturn]] void ReportCudaFailure(cudaError_t error, const char* file, int line, bool printBacktrace = false);
void CheckCudaSynchronization(cudaError_t result, const char* file, int line);

#define CudaCheckErrorMod FIDESlib::CheckCudaSynchronization(cudaDeviceSynchronize(), __FILE__, __LINE__)
#define CudaCheckErrorModMGPU FIDESlib::CheckCudaSynchronization(cudaStreamSynchronize(0), __FILE__, __LINE__)

#define CudaCheckErrorModNoSync                                                                                                     \
    do {                                                                                                                            \
        const cudaError_t error = cudaGetLastError();                                                                                \
        if (error != cudaSuccess && error != cudaErrorPeerAccessAlreadyEnabled && error != cudaErrorGraphExecUpdateFailure)         \
            FIDESlib::ReportCudaFailure(error, __FILE__, __LINE__, true);                                                            \
    } while (0)

#define NCCLCHECK(cmd)                                                                              \
    do {                                                                                            \
        ncclResult_t res = cmd;                                                                     \
        if (res != ncclSuccess) {                                                                   \
            printf("Failed, NCCL error %s:%d '%s'\n", __FILE__, __LINE__, ncclGetErrorString(res)); \
            exit(EXIT_FAILURE);                                                                     \
        }                                                                                           \
    } while (0)

class Event;

extern std::map<void*, int> free;

class Stream {
  private:
    cudaStream_t ptr_ = nullptr;

  public:
    cudaEvent_t ev = nullptr;
    bool updated = false;
    // Event ev;

    void init(int priority = 0);

    cudaStream_t ptr() {
        updated = false;
        return ptr_;
    }

    void initDefault();

    // void wait(const Event &ev) const;
    void wait(Stream& s, bool external = false);
    void wait(cudaStream_t s);

    Stream();

    Stream(Stream& s) = delete;

    Stream(const Stream& s) = delete;

    Stream& operator=(const Stream&) = delete;

    Stream(Stream&& s) noexcept;

    ~Stream();

    void record(bool external = false);

    void wait_recorded(const Stream& s);

    void capture_begin();

    void capture_end();
};

template <bool capture> void run_in_graph(cudaGraphExec_t& exec, Stream& s, std::function<void()> run);

/// Allocate and free GPU memory, using FIDESlib's slab pool by default. With
/// FIDESLIB_DISABLE_SLAB_POOL set, CUDA orders the allocation and free on `stream`.
/// `device` is the physical CUDA ordinal that owns the stream. Callers must order
/// the freeing stream after all uses of the allocation.
void* GPUmalloc(int device, int bytes, cudaStream_t stream, bool cache = false);
void GPUfree(void* ptr, int device, int bytes, cudaStream_t stream, bool cache = false);

/// Release unused slabs to the CUDA driver and trim its default pool on this device.
/// With the slab pool disabled, synchronize the device and trim its current CUDA pool.
void GPUtrim(int device);

struct GPUPoolBucketStats {
    size_t chunkBytes;
    size_t slabCount;
    size_t reservedBytes;
    size_t totalChunks;
    size_t freeChunks;
    size_t liveChunks;
};

/// Synchronous diagnostic snapshot of FIDESlib's slab pool, or empty when disabled.
/// Intended for profiling only; it does not allocate, free, or trim any buffer.
std::vector<GPUPoolBucketStats> GPUmemoryPoolStats(int device);

/// @name VRAM budget
/// One limit on what FIDESlib's allocator holds from CUDA on a device: slabs and direct allocations, whatever they
/// hold (cached keys, bootstrap matrices, plaintexts, ciphertexts or an operation's temporaries). An allocation that
/// would exceed it first hands idle slabs back to CUDA, then asks the registered reclaimers to evict cached data that
/// no queued or running operation still needs. The limit is soft: when nothing more can be evicted, the allocation
/// goes ahead. When CUDA itself runs out, everything idle is released and evictable data evicted before one retry,
/// budget or not.
/// @{
/// Set the budget in bytes (SIZE_MAX: none, the default).
void GPUsetBudget(int device, size_t bytes);
size_t GPUbudget(int device);
/// Bytes the allocator holds from CUDA now, and their peak since the last GPUresetPeak().
size_t GPUreservedBytes(int device);
size_t GPUpeakReservedBytes(int device);
void GPUresetPeak(int device);
/// Evicts cached data on one device until about `bytes` are freed, touching only what no queued or running operation
/// needs; returns the bytes it evicted. Contexts register one with GPUaddReclaimer.
using GPUreclaimer = std::function<size_t(size_t bytes)>;
int GPUaddReclaimer(int device, GPUreclaimer reclaim);
void GPUremoveReclaimer(int device, int id);
/// Make room under the budget for `bytes` more. Returns whether they now fit; true without a budget.
bool GPUmakeRoom(int device, size_t bytes);
/// Hand idle slabs back to CUDA (stream-ordered, no host sync); returns their bytes.
size_t GPUreleaseIdle(int device);
/// Bytes waiting in FIDESlib's free lists, in chunks of `min_chunk` bytes and up: held from CUDA (part of GPUreservedBytes)
/// but free to reuse.
size_t GPUidleBytes(int device, size_t min_chunk = 0);
/// Bytes handed out and not freed yet (GPUreservedBytes less GPUidleBytes), and their peak since GPUresetLivePeak().
size_t GPUliveBytes(int device);
size_t GPUlivePeak(int device);
void GPUresetLivePeak(int device);
/// A GPU-side barrier instead of a device drain: memory freed after this call is handed out again only once every operation
/// enqueued so far on the device's blocking streams has finished. For data read on streams other than the one it is freed on.
void GPUfence(int device);
/// Order `stream` after the pool's handoffs so far, for copies into fresh allocations on a stream the allocations did not name.
void GPUorderAfterPool(int device, cudaStream_t stream);
/// Memory freed after this call is handed out again only after `event`, for data a stream the frees do not name may still write.
void GPUpoolWait(int device, cudaEvent_t event);
/// @}

/// @brief A host-side table of `rows` x `n` 64-bit words in one buffer, page-locked when the
/// driver allows it (falling back to ordinary memory otherwise). Host->device copies from a
/// pinned buffer are plain DMA at full PCIe bandwidth -- several times what the staged copy
/// from pageable memory reaches -- which is what the VRAM caches reload their snapshots from.
/// A copy from it is asynchronous, so the buffer must outlive it.
/** Pinned host memory for asynchronous copies between host and device, from a pool reused by size. It carries the event
 * of the last copy recorded on it: wait() orders a stream after that copy, and a buffer handed back to the pool is reused
 * only once the event has completed. Empty when pinning fails; callers then copy synchronously. */
class PinnedBuffer {
  public:
    PinnedBuffer() = default;
    explicit PinnedBuffer(size_t words);
    ~PinnedBuffer();
    PinnedBuffer(PinnedBuffer&& o) noexcept;
    PinnedBuffer& operator=(PinnedBuffer&& o) noexcept;
    PinnedBuffer(const PinnedBuffer&) = delete;
    PinnedBuffer& operator=(const PinnedBuffer&) = delete;

    [[nodiscard]] uint64_t* data() const {
        return p;
    }

    explicit operator bool() const {
        return p != nullptr;
    }

    /** Mark the copies enqueued on `stream` so far as the last ones touching the buffer. */
    void record(cudaStream_t stream);
    /** Make `stream` wait for the copies marked by record(). */
    void wait(cudaStream_t stream) const;

  private:
    void release();
    uint64_t* p = nullptr;
    size_t n = 0;
    cudaEvent_t done = nullptr;
};

class HostRows {
  public:
    HostRows() = default;
    HostRows(size_t rows, size_t n);
    ~HostRows();
    HostRows(HostRows&& o) noexcept;
    HostRows& operator=(HostRows&& o) noexcept;
    HostRows(const HostRows&) = delete;
    HostRows& operator=(const HostRows&) = delete;

    [[nodiscard]] uint64_t* row(size_t r) {
        return words + r * n;
    }

    [[nodiscard]] const uint64_t* row(size_t r) const {
        return words + r * n;
    }

    [[nodiscard]] size_t rowWords() const {
        return n;
    }

    [[nodiscard]] size_t rows() const {
        return nrows;
    }

    [[nodiscard]] bool pinned() const {
        return is_pinned;
    }

  private:
    void release();
    uint64_t* words = nullptr;
    size_t nrows = 0;
    size_t n = 0;
    bool is_pinned = false;
};

} // namespace FIDESlib
#endif // FIDESLIB_CUDAUTILS_CUH
