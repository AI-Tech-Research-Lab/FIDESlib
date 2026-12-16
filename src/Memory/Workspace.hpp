#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <unordered_map>
#include <vector>

namespace fideslib::memory {

// An allocation ordinal is local to one execution. Only logical markers and
// sizes go into the reusable profile, never addresses or CUDA stream handles.
struct Lifetime {
    size_t bytes, begin, end = SIZE_MAX;
    size_t freeBefore = SIZE_MAX, slot = SIZE_MAX;
    bool pooled = true;
};
struct Profile {
    std::vector<size_t> peaks;
    std::vector<Lifetime> allocations;
    void assignSlots();
};

struct Workspace {
    int device;
    size_t limit;
    size_t live = 0, peak = 0, peakTotal = 0, base = 0, managed = 0;
    size_t reuses = 0, marker = 0;
    unsigned suppressed = 0;
    bool overflow = false;
    Profile profile;
    std::unordered_map<void*, size_t> owners;
    const Profile* prior = nullptr;
    std::vector<void*> slots;

    Workspace(int device, size_t limit) : device(device), limit(limit) {}
    void sample();
    void step();
    void allocated(void* ptr, size_t bytes, bool pooled = true);
    void freed(void* ptr);
    void* preferred(size_t bytes) const;
    static thread_local std::weak_ptr<Workspace> current;
};

// Managed uploads are already charged as resources. Their frees still
// close any lifetimes that began before an intermediate was registered.
struct ManagedAllocation {
    Workspace* tracker;
    explicit ManagedAllocation(Workspace* w) : tracker(w) {
        if (tracker)
            ++tracker->suppressed;
    }
    ~ManagedAllocation() {
        if (tracker)
            --tracker->suppressed;
    }
};

} // namespace fideslib::memory
