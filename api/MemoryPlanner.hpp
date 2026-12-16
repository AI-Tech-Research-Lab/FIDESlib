#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <utility>

namespace fideslib {

enum class PlannerMode { Trace, NextUse, Prefetch };

/// One cache family. Transfers count logical object copies, not individual DMA calls.
struct CacheMemoryStats {
    size_t limitBytes = SIZE_MAX;
    size_t residentBytes = 0;
    size_t pinnedBytes = 0;
    size_t unevictableBytes = 0;
    size_t budgetExcess = 0;
    size_t hostSnapshotBytes = 0;
    size_t pinnedHostBytes = 0;
    size_t h2dTransfers = 0, h2dBytes = 0;
    size_t d2hTransfers = 0, d2hBytes = 0;
    size_t prefetches = 0;
};

/// Snapshot of one loaded context. Allocator and slab figures are device-wide.
/// Peaks cover observed operations since LoadContext or ResetMemoryStats.
struct MemoryStats {
    CacheMemoryStats rotationKeys, bootstrap, plaintexts, ciphertexts;
    size_t budgetBytes = SIZE_MAX, safetyMarginBytes = 0;
    size_t residentBytes = 0, fixedBytes = 0, auxiliaryPoolBytes = 0;
    size_t allocatorLiveBytes = 0, slabReservedBytes = 0, slabIdleBytes = 0;
    size_t trackedBytes = 0, peakTrackedBytes = 0;
    size_t budgetExcess = 0, peakBudgetExcess = 0;
    /// Partition of peakBudgetExcess into fixed, pre-existing, net new and transient bytes.
    size_t peakExcessFixedBytes = 0, peakExcessEntryBytes = 0;
    size_t peakExcessGrowthBytes = 0, peakExcessTemporaryBytes = 0;
    size_t overBudgetOperations = 0, maxAdmissionShortfallBytes = 0;
    size_t peakWorkingSetBytes = 0, peakTemporaryBytes = 0;
    size_t hostSnapshotBytes = 0, stagingHostBytes = 0, pinnedHostBytes = 0;
    size_t h2dTransfers = 0, h2dBytes = 0, d2hTransfers = 0, d2hBytes = 0;
    std::string peakOperation, peakExcessOperation, workingSetOperation;
};

struct PlannerOptions {
    /// Maximum events per segment, including group boundaries and evictions.
    size_t maxEvents = 262144;
    /// Maximum upcoming logical steps, counting a fused group once.
    size_t lookahead = SIZE_MAX;
    /// Reserve each prefetch against this limit until first use or eviction.
    /// The backend enforces the same upper bound on outstanding copies.
    size_t maxInFlightBytes = SIZE_MAX;
    bool rotationKeys = true;
    bool bootstrapBlocks = true;
    bool plaintexts = true;
    bool ciphertexts = true;
    /// Maximum additional pinned operand storage per execution.
    size_t maxPinnedBytes = 256ull << 20;
    /// Record per-marker allocation peaks even without a global limit.
    bool profileWorkspace = false;
    /// Prefer previously released slab slices with matching lifetimes.
    bool reuseWorkspace = true;
    /// Learn operand identities and intermediate producers in named segments.
    bool autoBindOperands = true;
};

struct PlannerCounters {
    size_t requests = 0;
    size_t hits = 0;
    /// Requests that found an upload still in progress (including repeated uses).
    size_t pendingRequests = 0;
    /// Demand loads only. loadedBytes also includes speculative payloads.
    size_t loads = 0;
    size_t loadedBytes = 0;
    size_t evictions = 0;
    size_t prefetches = 0;
    size_t prefetchedBytes = 0;
    size_t rotationPrefetches = 0;
    size_t bootstrapPrefetches = 0;
    size_t plaintextPrefetches = 0;
    size_t ciphertextPrefetches = 0;
    size_t asyncOffloads = 0;
    size_t downloadedBytes = 0;
    size_t readyPrefetches = 0;
    size_t latePrefetches = 0;
    size_t unusedPrefetches = 0;
    size_t unusedBytes = 0;
    size_t budgetSkips = 0;
    size_t synchronizedEvictions = 0;
    /// First uses of non-key uploads ordered on the GPU.
    size_t readerStreamWaits = 0;
    /// Blocking waits for transfer capacity, staging reuse or a CPU snapshot.
    /// Excludes the segment drain and demand paths outside the transfer engine.
    size_t transferHostWaits = 0;
    size_t workspaceAllocations = 0;
    size_t workspaceReuses = 0;
    size_t globalEvictions = 0;
};

struct MemoryPlannerStats {
    PlannerCounters last;
    PlannerCounters total;
    size_t executions = 0;
    size_t divergences = 0;
    size_t generation = 0;
    bool replayed = false;
    bool complete = false;
    /// Reused the compiled transfers for the same starting cache and limits.
    bool reusedTransferPlan = false;
    std::string fallback;
    PlannerMode effectiveMode = PlannerMode::Trace;
    /// Peak logical prefetch reservation, independent of DMA completion.
    size_t peakInFlightBytes = 0;
    size_t peakWorkspaceBytes = 0;
    size_t unmanagedBytes = 0;
    size_t peakPlannedBytes = 0;
    size_t peakBudgetExcess = 0;
};

/// Finish explicitly after a successful segment. Unwinding discards partial observations.
class ExecutionScope {
  public:
    explicit ExecutionScope(std::function<void(bool)> close) : close_(std::move(close)) {}
    ExecutionScope(const ExecutionScope&) = delete;
    ExecutionScope& operator=(const ExecutionScope&) = delete;
    ExecutionScope(ExecutionScope&& other) noexcept : close_(std::exchange(other.close_, {})) {}
    ~ExecutionScope() {
        if (close_)
            close_(false);
    }
    void Finish() {
        if (close_) {
            close_(true);
            close_ = {};
        }
    }

  private:
    std::function<void(bool)> close_;
};

namespace memory {
struct Plans;
struct Diagnostics;
}
} // namespace fideslib
