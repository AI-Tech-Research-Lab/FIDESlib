#pragma once

#include "MemoryPlanner.hpp"
#include "Workspace.hpp"
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace fideslib::memory {

// Rank by farthest next use, preserving the cache's normal tie-breaker.
// For a scan already ordered by recency, equal ranks keep the first candidate.
inline bool preferVictim(size_t next, size_t best, uint64_t age = 0, uint64_t bestAge = 0, bool mru = false) {
    return next != best ? next > best : (mru ? age > bestAge : age < bestAge);
}

enum class Action { Require, BeginGroup, EndGroup, Offload, Evict, Prefetch, Release, Produce, Node, Retire };

enum class Kind { Rotation, Bootstrap, Plaintext, Ciphertext };

struct Event {
    Action action;
    size_t id = 0;
    bool hit = false;
};

struct Resource {
    size_t set; // Zero denotes the bootstrap cache. Each rotation key set has its own budget.
    int index;
    size_t bytes;
    bool snapshot;
    bool pinned;
    bool resident;
    uint64_t recency;
    Kind kind = set ? Kind::Rotation : Kind::Bootstrap;
    bool eligible = true;
    // A replacement input is unknown until its first request in this pass.
    bool lateBound = false;
    bool automatic = false;
    // A producer can retain extra limbs from the auxiliary pool. Reload
    // only restores the active levels represented by bytes.
    size_t producedBytes = 0;
    bool operator==(const Resource&) const = default;
};

struct TransferPlan;

struct Trace {
    std::vector<size_t> budgets;
    std::vector<Resource> resources;
    std::vector<Event> events;
    std::vector<std::string> nodes;
    size_t budget = SIZE_MAX, margin = 0, unmanaged = 0;
    Profile workspace;
    std::shared_ptr<const TransferPlan> executed;
    // No API objects or device pointers survive a segment.
    std::map<std::string, size_t> intermediates;
    void write(const std::string& name, const std::string& path) const;
};

// Each request points to the next step that needs the same resource. All requests
// inside a hold share a step. Evictions are observations, never replay commands.
struct Schedule {
    std::vector<Event> expected;
    std::vector<size_t> step;
    std::vector<size_t> first;
    std::vector<size_t> next;
    std::vector<std::string> nodes;
    std::vector<size_t> peaks;
    explicit Schedule(const Trace& trace);
    Schedule() = default;
};

// One baseline miss, with all victims needed to admit it. Markers count
// completed logical steps. Marker zero precedes the first kernel.
struct Transfer {
    size_t marker;
    size_t use;
    size_t id; // SIZE_MAX denotes an eviction-only command.
    std::vector<size_t> victims;
};

struct TransferPlan {
    std::vector<Transfer> commands;
    size_t budgetSkips = 0;
    TransferPlan(const Schedule& schedule, const Trace& initial, const PlannerOptions& options);
    bool matches(const Trace& initial, const PlannerOptions& options) const;

  private:
    std::vector<size_t> budgets;
    std::vector<Resource> resources;
    size_t lookahead, limit;
    size_t budget, margin, unmanaged;
};

struct AutoOperand {
    // Only external inputs have a weak identity across passes. An intermediate
    // must always come from the corresponding output of the current pass.
    std::weak_ptr<void> input;
    size_t producer = SIZE_MAX;
    // A previous argument survived but was replaced. Wait for the next
    // actual argument until the same object is observed twice in a row.
    bool changing = false;
};

struct Record {
    MemoryPlannerStats stats;
    std::map<size_t, AutoOperand> automatic;
    bool autoBind = true;
    uint64_t revision = 0;
    Trace trace;
    Schedule schedule;
    std::shared_ptr<const TransferPlan> program;
};

struct TransferStorage;

struct Operand {
    Kind kind;
    std::weak_ptr<void> owner;
};

struct Plans {
    PlannerMode mode;
    PlannerOptions options;
    std::map<std::string, Record> records;
    std::shared_ptr<TransferStorage> storage;
    std::map<std::string, Operand> operands;
};

// CUDA-independent interface. The backend exists only for a single execution.
class TransferEngine {
  public:
    virtual ~TransferEngine() = default;
    virtual bool tryIssue(const Transfer& transfer) = 0;
    virtual bool consume(size_t id) = 0;
    virtual void evicted(size_t id) = 0;
    // Physical completion is diagnostic only. Admission uses graph reservations.
    virtual size_t inFlightBytes(Kind kind) const = 0;
    virtual size_t stagingBytes() const { return 0; }
    virtual void drain() = 0;
};

// Shared by standalone cache admission and named executions. No trace,
// graph, workspace log or prefetch stream is needed for ordinary caching.
struct Admission {
    explicit Admission(const void* context) : context(context) {}
    virtual ~Admission() = default;
    virtual void makeRoom(Kind kind, size_t bytes) = 0;
    virtual size_t estimate(Kind kind, const void* operand) const = 0;
    void operand(Kind kind, const void* ptr, bool hit, uint32_t handle) {
        protect(handle);
        makeRoom(kind, hit ? 0 : estimate(kind, ptr));
    }
    void protect(uint32_t handle) {
        if (depth && handle)
            heldHandles.insert(handle);
    }

    const void* context;
    const std::thread::id thread = std::this_thread::get_id();
    size_t depth = 0;
    bool externalPlaintextHold = false;
    std::unordered_set<uint32_t> heldHandles;
    std::unordered_set<const void*> heldKeys, heldBlocks;
};

class Session {
  public:
    Session(Plans& plans, std::string name, uint64_t revision);
    ~Session() { transfers.reset(); } // Drain while observation data is still alive.
    void advance();
    void profile(int device, size_t live, size_t budget, size_t margin);
    void node(const char* operation);
    void checkProfileMode(bool enabled) {
        if (replay && enabled == replay->peaks.empty())
            replay = nullptr;
    }
    std::shared_ptr<Workspace> workspace;
    std::unique_ptr<Admission> demand;
    void requireOperand(const void* ptr, bool hit);
    bool invalidated() const { return changed; }
    bool fits(size_t incoming) const;
    void cancelTransfers();
    void releaseOperands();
    void retireIntermediates();
    void prepareIntermediates();
    bool automaticEnabled() const { return owner.options.autoBindOperands && !recordingFailure && !changed; }
    void discover(const std::shared_ptr<void>& value, Resource resource, uint32_t handle);
    void noteOutput(const std::shared_ptr<void>& value, uint32_t handle);
    size_t eventCount() const { return trace.events.size(); }
    void resolveOutput(const std::shared_ptr<void>& value, Resource resource, size_t producer);
    void restoreInput(size_t id, const std::shared_ptr<void>& value, Resource resource);
    const std::map<size_t, AutoOperand>& automaticOperands() const { return automatic; }
    struct Output {
        std::weak_ptr<void> value;
        size_t producer, position, marker;
    };
    std::unordered_map<uint32_t, Output> outputs;
    std::vector<uint32_t> pendingOutputs;
    std::map<size_t, size_t> producerSlots;
    size_t nextOutput = 0;
    bool expectsInput(Kind kind) const;
    size_t operandSet(Kind kind) const { return trace.budgets.size() - (kind == Kind::Plaintext ? 2 : 1); }
    void produce(const std::string& role, const std::shared_ptr<void>& value, size_t bytes, bool pinned);
    size_t operandDepth = 0;
    std::vector<const void*> activeOperands;
    std::map<size_t, std::shared_ptr<void>> bound;
    bool contains(const void* ptr) const { return ids.contains(ptr); }
    size_t resourceCount() const { return trace.resources.size(); }
    void setRecency(size_t id, size_t age) { trace.resources.at(id).recency = age; }
    void addBudget(size_t bytes);
    void add(const void* object, Resource resource);
    void observe(Action action, const void* object = nullptr, bool hit = false) noexcept;
    size_t nextUse(const void* object) const;
    bool predicting() const noexcept {
        return replay != nullptr;
    }
    void finish();
    const Schedule* schedule() const { return replay; }
    size_t resourceId(const void* ptr) const { return ids.at(ptr); }
    const Resource& resource(size_t id) const { return trace.resources.at(id); }
    PlannerCounters counters;
    size_t peakInFlight = 0;
    std::string backendFallback;
    std::unique_ptr<TransferEngine> transfers;
    void invalidate() noexcept {
        if (transfers)
            transfers->drain();
        if (workspace)
            workspace->prior = nullptr;
        changed = true;
        replay = nullptr;
    }
    Plans& owner;
    const std::thread::id thread = std::this_thread::get_id();

  private:
    void stopReplay();
    void mismatch();
    void finalizeAutomatic();
    std::map<size_t, AutoOperand> automatic;
    struct Producer {
        size_t id, position, marker;
    };
    std::vector<Producer> discoveredProducers;
    std::unordered_set<size_t> seenInputs;
    // Recording discovers outputs in reader order, replay in producer order.
    // Retire simultaneous deaths in the same slot order on both paths.
    std::set<size_t> liveIntermediates;
    std::string name;
    uint64_t revision;
    Trace trace;
    // Addresses are used only during this call sequence and never saved in a plan.
    std::unordered_map<const void*, size_t> ids;
    const Schedule* replay = nullptr;
    std::vector<size_t> future;
    std::shared_ptr<const TransferPlan> program;
    size_t instruction = 0;
    bool reused = false;
    std::vector<bool> reserved, blockedSets;
    size_t reservedBytes = 0;
    size_t cursor = 0;
    size_t groupDepth = 0;
    enum class Residency { Absent, Managed, Workspace };
    std::vector<Residency> residency;
    bool changed = false;
    const char* recordingFailure = nullptr;
    bool diverged = false;
};

class Device {
  public:
    mutable std::recursive_mutex mutex;
    uint64_t revision = 1;
    uint64_t token = 0;
    std::unique_ptr<Session> active;
    std::unique_ptr<Admission> ordinary;
    Admission* admission() const { return active ? active->demand.get() : ordinary.get(); }

    // Caller holds mutex throughout the cache access.
    Session* current() const;
    void idle() const;
    void checkOwner(const Plans* owner, const void* context = nullptr) const;
    void close(const Plans* owner, uint64_t expectedToken, bool commit);
};

} // namespace fideslib::memory
