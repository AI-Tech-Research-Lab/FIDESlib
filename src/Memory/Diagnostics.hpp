#pragma once

#include "MemoryPlanner.hpp"
#include <algorithm>
#include <vector>

namespace FIDESlib {
void GPUslabBytes(int device, size_t& reserved, size_t& idle);
}

namespace fideslib::memory {
void measureStaging(const Plans& plans, MemoryStats& stats);

// An outer API call owns the measurement. Nested calls contribute to the
// same working set. Diagnostics never drive admission or the transfer plan.
struct Diagnostics {
    static inline thread_local Diagnostics* current = nullptr;
    MemoryStats stats;
    int device = -1;
    size_t start = 0, peak = 0, limit = SIZE_MAX, sequence = 0;
    // Count aliases once and account for growth during a call without
    // changing the cache's byte count or its recency order.
    template<class Entry> void touch(Entry& entry, size_t bytes) {
        if (entry.lastMeasurement != sequence) {
            entry.lastMeasurement = sequence;
            entry.measuredBytes = 0;
        }
        if (bytes > entry.measuredBytes) {
            operands += bytes - entry.measuredBytes;
            entry.measuredBytes = bytes;
        }
    }
    template<class Entry> void touch(Entry& entry) { touch(entry, entry.bytes); }
    size_t temporary = 0, operands = 0, block = 0, keys = 0, stage = 0;
    const char* operation = nullptr;
    std::vector<std::pair<void*, size_t>> arrays;
    std::vector<const void*> group;

    void allocated(int ordinal, size_t live) {
        if (ordinal == device)
            peak = std::max(peak, live + temporary);
    }
    void addArray(void* ptr, size_t bytes);
    void removeArray(void* ptr);
    void rotation(const void* key, size_t bytes, bool grouped) {
        if (grouped) {
            if (std::find(group.begin(), group.end(), key) != group.end())
                return;
            group.push_back(key);
            keys += bytes;
        }
        stage = std::max(stage, block + (grouped ? keys : bytes));
    }
    void sample(size_t tracked, const char* name, size_t entry = SIZE_MAX, size_t transient = 0);
};

inline void upload(CacheMemoryStats& cache, size_t bytes, bool prefetch = false) {
    ++cache.h2dTransfers;
    cache.h2dBytes += bytes;
    cache.prefetches += prefetch;
}

inline void download(CacheMemoryStats& cache, size_t bytes) {
    ++cache.d2hTransfers;
    cache.d2hBytes += bytes;
}

class OperationMeasurement {
    Diagnostics* previous = nullptr;
    Diagnostics* active = nullptr;
  public:
    OperationMeasurement() = default;
    OperationMeasurement(const OperationMeasurement&) = delete;
    void begin(Diagnostics* data, const char* operation);
    ~OperationMeasurement();
};

} // namespace fideslib::memory
