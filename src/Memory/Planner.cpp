#include "Planner.hpp"
#include <algorithm>
#include <stdexcept>
#include <utility>

namespace fideslib::memory {

thread_local std::weak_ptr<Workspace> Workspace::current;

void Workspace::sample() {
    peak = std::max(peak, live);
    peakTotal = std::max(peakTotal, base + managed + live);
    profile.peaks.back() = std::max(profile.peaks.back(), live);
}

void Workspace::step() {
    while (profile.peaks.size() <= marker)
        profile.peaks.push_back(live);
}

// Color disjoint lifetimes separately for each slab size. Allocation
// ordinals also distinguish release/reacquire within a single graph node.
void Profile::assignSlots() {
    std::vector<size_t> byEnd;
    for (size_t i = 0; i < allocations.size(); ++i)
        if (allocations[i].pooled && allocations[i].freeBefore != SIZE_MAX)
            byEnd.push_back(i);
    std::stable_sort(byEnd.begin(), byEnd.end(), [&](size_t i, size_t j) {
        return allocations[i].freeBefore < allocations[j].freeBefore;
    });
    std::multimap<size_t, size_t> available;
    size_t cursor = 0, slots = 0;
    for (size_t i = 0; i < allocations.size(); ++i) {
        while (cursor < byEnd.size() && allocations[byEnd[cursor]].freeBefore <= i) {
            const auto& done = allocations[byEnd[cursor++]];
            available.emplace(done.bytes, done.slot);
        }
        auto& life = allocations[i];
        if (!life.pooled || life.freeBefore == SIZE_MAX)
            continue; // may escape to the next execution
        auto found = available.find(life.bytes);
        if (found == available.end())
            life.slot = slots++;
        else {
            life.slot = found->second;
            available.erase(found);
        }
    }
}

void Workspace::allocated(void* ptr, size_t bytes, bool pooled) {
    if (profile.allocations.size() == limit) {
        overflow = true;
        prior = nullptr;
        return;
    }
    const size_t ordinal = profile.allocations.size();
    if (prior) {
        if (ordinal >= prior->allocations.size() || prior->allocations[ordinal].bytes != bytes || prior->allocations[ordinal].pooled != pooled ||
            prior->allocations[ordinal].begin != profile.peaks.size() - 1)
            prior = nullptr;
        else if (pooled && ptr == preferred(bytes))
            ++reuses;
    }
    owners.emplace(ptr, ordinal);
    profile.allocations.push_back({ bytes, profile.peaks.size() - 1 });
    profile.allocations.back().pooled = pooled;
    live += bytes;
    sample();
}

void Workspace::freed(void* ptr) {
    auto owner = owners.find(ptr);
    if (owner == owners.end())
        return;
    auto& life = profile.allocations[owner->second];
    life.end = profile.peaks.size() - 1;
    life.freeBefore = profile.allocations.size();
    if (prior) {
        const auto& expected = prior->allocations[owner->second];
        if (expected.end != life.end || expected.freeBefore != life.freeBefore)
            prior = nullptr;
        else if (expected.slot != SIZE_MAX)
            slots[expected.slot] = ptr;
    }
    live -= life.bytes;
    owners.erase(owner);
}

void* Workspace::preferred(size_t bytes) const {
    const auto ordinal = profile.allocations.size();
    if (!prior || ordinal >= prior->allocations.size())
        return nullptr;
    const auto& life = prior->allocations[ordinal];
    return life.bytes == bytes && life.begin == profile.peaks.size() - 1 && life.slot != SIZE_MAX ?
        slots[life.slot] : nullptr;
}

void Session::profile(int device, size_t live, size_t budget, size_t margin) {
    if (!Workspace::current.expired())
        throw std::logic_error("Overlapping workspace profiles on one thread");
    workspace = std::make_shared<Workspace>(device, owner.options.maxEvents);
    trace.budget = budget;
    trace.margin = margin;
    for (const auto& r : trace.resources) {
        residency.push_back(r.resident ? Residency::Managed : Residency::Absent);
        if (r.resident)
            workspace->managed += r.bytes;
    }
    trace.unmanaged = workspace->base = live - std::min(live, workspace->managed);
    workspace->step();
    workspace->sample();
    if (replay && owner.options.reuseWorkspace) {
        workspace->prior = &owner.records.at(name).trace.workspace;
        workspace->slots.resize(workspace->prior->allocations.size());
    }
    Workspace::current = workspace;
}

void Session::node(const char* operation) {
    if (!workspace || truncated)
        return;
    trace.nodes.emplace_back(operation);
    observe(Action::Node);
    advance();
}

Schedule::Schedule(const Trace& trace) : first(trace.resources.size(), SIZE_MAX),
    nodes(trace.nodes), peaks(trace.workspace.peaks) {
    size_t step = 0, depth = 0;
    for (auto event : trace.events) {
        if (event.action == Action::Evict || event.action == Action::Prefetch)
            continue;
        expected.push_back(event);
        this->step.push_back(step);
        next.push_back(step);
        if (event.action == Action::BeginGroup)
            ++depth;
        if (event.action == Action::EndGroup) {
            if (!depth)
                throw std::invalid_argument("Unmatched rotation group end");
            --depth;
        }
        if (!depth)
            ++step;
    }
    if (depth)
        throw std::invalid_argument("Unclosed rotation group");
    for (size_t i = expected.size(); i-- > 0;) {
        if (expected[i].action == Action::Require)
            std::swap(next[i], first.at(expected[i].id));
    }
}

Session::Session(Plans& plans, std::string segment, uint64_t version)
    : owner(plans), name(std::move(segment)), revision(version) {
    if (name.empty())
        throw std::invalid_argument("Empty execution name");
    trace.events.reserve(owner.options.maxEvents);
    auto it = owner.records.find(name);
    if (owner.mode != PlannerMode::Trace && it != owner.records.end() && it->second.revision == revision &&
        it->second.autoBind == owner.options.autoBindOperands) {
        replay = &it->second.schedule;
        future = replay->first;
        if (owner.mode == PlannerMode::Prefetch)
            reserved.resize(future.size());
    }
}

void Session::stopReplay() {
    replay = nullptr;
    if (workspace)
        workspace->prior = nullptr;
}

void Session::advance() {
    if (workspace) {
        workspace->step();
        if (workspace->overflow) {
            truncated = true;
            stopReplay();
        }
    }
    if (!transfers || !replay || (cursor == replay->expected.size() && trace.budget == SIZE_MAX))
        return;
    if (!program) {
        const auto& cached = owner.records.at(name).program;
        reused = cached && cached->matches(trace, owner.options);
        program = reused ? cached : std::make_shared<TransferPlan>(*replay, trace, owner.options);
        counters.budgetSkips = program->budgetSkips;
        blockedSets.resize(trace.budgets.size());
    }
    ManagedAllocation managed(workspace.get());
    const size_t marker = cursor < replay->step.size() ? replay->step[cursor] : workspace->marker;
    while (replay && instruction < program->commands.size()) {
        const auto& command = program->commands[instruction];
        if (command.marker > marker)
            break;
        ++instruction;
        // A mandatory load or unexpected eviction changes this cache's
        // subsequent victim list. Other caches still have valid commands.
        const bool drop = command.id == SIZE_MAX;
        const auto set = drop ? 0 : resource(command.id).set;
        if (blockedSets[set])
            continue;
        const bool global = trace.budget != SIZE_MAX;
        const bool excess = global && !drop &&
            (workspace->base + workspace->live + workspace->managed + resource(command.id).bytes > trace.budget - trace.margin);
        if (command.marker != marker || excess || !transfers->tryIssue(command)) {
            if (global) {
                backendFallback = excess ? "workspace exceeded plan" : "global transfer plan no longer applicable";
                ++counters.budgetSkips;
                instruction = program->commands.size();
                break;
            }
            backendFallback = "transfer plan no longer applicable to cache " + std::to_string(set);
            blockedSets[set] = true;
            ++counters.budgetSkips;
            continue;
        }
        if (drop)
            continue;
        reserved[command.id] = true;
        reservedBytes += resource(command.id).bytes;
        peakInFlight = std::max(peakInFlight, reservedBytes);
    }
}

void Session::prepareIntermediates() {
    if (!replay)
        return;
    const auto& prior = owner.records.at(name).trace;
    trace.intermediates = prior.intermediates;
    automatic = owner.records.at(name).automatic;
    for (const auto& [id, operand] : automatic)
        if (operand.producer != SIZE_MAX)
            producerSlots.emplace(operand.producer, id);
    for (size_t i = trace.resources.size(); i < prior.resources.size(); ++i) {
        auto slot = prior.resources[i];
        slot.eligible = slot.snapshot && (slot.kind == Kind::Plaintext ? owner.options.plaintexts : owner.options.ciphertexts);
        slot.resident = false;
        slot.recency = 0;
        slot.lateBound = automatic.contains(i) && automatic.at(i).producer == SIZE_MAX;
        trace.resources.push_back(slot);
    }
}

void Session::mismatch() {
    if (!replay)
        return;
    if (transfers)
        transfers->drain();
    stopReplay();
    diverged = true;
}

void Session::restoreInput(size_t id, const std::shared_ptr<void>& value, Resource resource) {
    resource.index = int(id);
    resource.automatic = true;
    trace.resources.at(id) = resource;
    ids.emplace(value.get(), id);
    bound.emplace(id, value);
    if (automatic.at(id).producer != SIZE_MAX)
        liveIntermediates.insert(id);
}

bool Session::expectsInput(Kind kind) const {
    if (!replay || cursor >= replay->expected.size())
        return false;
    const auto& event = replay->expected[cursor];
    const auto it = automatic.find(event.id);
    return event.action == Action::Require && it != automatic.end() &&
           it->second.producer == SIZE_MAX && resource(event.id).kind == kind;
}

void Session::noteOutput(const std::shared_ptr<void>& value, uint32_t handle) {
    if (nextOutput >= owner.options.maxEvents || contains(value.get()) || outputs.contains(handle))
        return;
    outputs.emplace(handle, Output{value, nextOutput++, SIZE_MAX, 0});
    pendingOutputs.push_back(handle);
}

void Session::resolveOutput(const std::shared_ptr<void>& value, Resource r, size_t producer) {
    const auto id = producerSlots.at(producer);
    r.index = int(id);
    r.automatic = true;
    r.resident = false;
    r.recency = 0;
    // Auxiliary storage can vary without changing the ciphertext shape.
    // Admission checks actual residency. Recompile for the next execution.
    trace.resources.at(id).producedBytes = r.producedBytes;
    if (resource(id) != r)
        mismatch();
    restoreInput(id, value, r);
    seenInputs.insert(id); // keep this marker even if the remaining graph changes
    observe(Action::Produce, value.get());
    advance();
}

void Session::discover(const std::shared_ptr<void>& value, Resource r, uint32_t handle) {
    auto output = r.kind == Kind::Ciphertext ? outputs.find(handle) : outputs.end();
    if (output != outputs.end() && output->second.position == SIZE_MAX)
        return; // still inside the producer
    const bool produced = output != outputs.end() && output->second.value.lock() == value;
    size_t id = resourceCount();
    bool changing = false;
    if (!produced && expectsInput(r.kind)) {
        const auto expected = replay->expected[cursor].id;
        const auto& prior = automatic.at(expected);
        changing = bound.contains(expected) || (prior.changing && prior.input.lock() != value);
        if (!bound.contains(expected)) {
            // An expired weak reference cannot be prefetched. Resolve the
            // actual argument at this marker and reuse its later accesses.
            id = expected;
            r.lateBound = true;
            if (resource(id).bytes != r.bytes || resource(id).pinned != r.pinned)
                mismatch();
        }
    }
    if (id == resourceCount()) {
        mismatch();
        trace.resources.push_back(r);
        if (workspace)
            residency.push_back(Residency::Absent);
    }
    if (produced) {
        const auto& source = output->second;
        automatic[id] = { {}, source.producer };
        discoveredProducers.push_back({ id, source.position, source.marker });
        // The producer used either existing auxiliary buffers (entry
        // footprint) or allocations already tracked in the workspace.
        if (workspace && r.resident)
            residency[id] = Residency::Workspace;
        r.resident = false;
        r.recency = 0;
    } else {
        automatic[id] = { value, SIZE_MAX, changing };
        if (workspace && r.resident) {
            residency[id] = Residency::Managed;
            workspace->base -= std::min(workspace->base, r.bytes);
            trace.unmanaged = workspace->base;
            workspace->managed += r.bytes;
        }
    }
    restoreInput(id, value, r);
}

// The recorder knows which results become inputs only at their first use.
// Insert producer markers at their original call boundaries, in output order.
// Unconsumed outputs never become roots of the plan or extend object lifetimes.
void Session::finalizeAutomatic() {
    if (!discoveredProducers.empty()) {
        std::sort(discoveredProducers.begin(), discoveredProducers.end(), [&](auto a, auto b) {
            return automatic.at(a.id).producer < automatic.at(b.id).producer;
        });
        std::vector<Event> events;
        events.reserve(trace.events.size() + discoveredProducers.size());
        size_t from = 0;
        for (auto producer : discoveredProducers) {
            events.insert(events.end(), trace.events.begin() + from, trace.events.begin() + producer.position);
            events.push_back({ Action::Produce, producer.id });
            from = producer.position;
        }
        events.insert(events.end(), trace.events.begin() + from, trace.events.end());
        trace.events = std::move(events);
        // Keep the original peak on both sides of each new marker. The
        // next measured pass refines this conservative workspace estimate.
        if (workspace) {
            auto& profile = workspace->profile;
            std::vector<size_t> peaks, remap;
            auto next = discoveredProducers.begin();
            for (size_t i = 0; i < profile.peaks.size(); ++i) {
                while (next != discoveredProducers.end() && next->marker == i) {
                    peaks.push_back(profile.peaks[i]);
                    ++next;
                }
                remap.push_back(peaks.size());
                peaks.push_back(profile.peaks[i]);
            }
            profile.peaks = std::move(peaks);
            for (auto& life : profile.allocations) {
                life.begin = remap.at(life.begin);
                if (life.end != SIZE_MAX)
                    life.end = remap.at(life.end);
            }
        }
    }
    // A changed sequence can leave stale speculative inputs. Remove their
    // slots so a replaced batch cannot be prefetched on every future pass.
    if (!diverged || automatic.empty())
        return;
    std::vector<size_t> remap(resourceCount(), SIZE_MAX);
    size_t next = 0;
    std::map<size_t, AutoOperand> kept;
    for (size_t id = 0; id < resourceCount(); ++id) {
        if (automatic.contains(id)) {
            if (!seenInputs.contains(id))
                continue;
            kept.emplace(next, automatic.at(id));
        }
        remap[id] = next;
        trace.resources[next++] = trace.resources[id];
        if (automatic.contains(id))
            trace.resources[next - 1].index = int(next - 1);
    }
    trace.resources.resize(next);
    automatic = std::move(kept);
    for (auto& [role, id] : trace.intermediates)
        id = remap.at(id);
    for (auto& e : trace.events) {
        if (e.action == Action::Node || e.action == Action::BeginGroup || e.action == Action::EndGroup)
            continue;
        e.id = remap.at(e.id);
    }
    std::erase_if(trace.events, [](const Event& e) { return e.id == SIZE_MAX; });
}

void Session::produce(const std::string& role, const std::shared_ptr<void>& value, size_t bytes, bool pinned) {
    if (role.empty() || contains(value.get()) || owner.operands.contains(role))
        throw std::invalid_argument("Invalid or aliased intermediate role");
    auto [slot, inserted] = trace.intermediates.emplace(role, resourceCount());
    const auto id = slot->second;
    if (bound.contains(id))
        throw std::invalid_argument("Intermediate produced twice");
    if (inserted) {
        if (replay) {
            if (transfers)
                transfers->drain();
            stopReplay();
            diverged = true;
        }
        trace.resources.push_back({ trace.budgets.size() - 1, int(id), bytes, true, pinned, false, 0,
            Kind::Ciphertext, owner.options.ciphertexts });
    } else {
        auto& r = trace.resources.at(id);
        if (r.bytes != bytes || r.pinned != pinned) {
            // No old incarnation can be loaded. Relearn the shape on this pass.
            if (transfers)
                transfers->drain();
            stopReplay();
            diverged = true;
            r.bytes = bytes;
            r.pinned = pinned;
        }
    }
    if (workspace && id == residency.size())
        residency.push_back(Residency::Absent);
    ids.emplace(value.get(), id);
    bound.emplace(id, value);
    observe(Action::Produce, value.get());
    advance();
}

bool Session::fits(size_t incoming) const {
    const auto usable = trace.budget - trace.margin;
    const auto occupied = workspace->base + workspace->live + workspace->managed;
    return occupied <= usable && incoming <= usable - occupied;
}

void Session::cancelTransfers() {
    // Switching to synchronous eviction invalidates pending victim lists.
    if (transfers) {
        transfers->drain();
        transfers.reset();
        if (backendFallback.empty())
            backendFallback = "global demand eviction";
    }
}

void Session::requireOperand(const void* ptr, bool hit) {
    if (!contains(ptr))
        return;
    if (resource(resourceId(ptr)).automatic)
        seenInputs.insert(resourceId(ptr));
    observe(Action::Require, ptr, hit);
    if (operandDepth)
        activeOperands.push_back(ptr);
    advance();
}

void Session::releaseOperands() {
    for (auto ptr : activeOperands) {
        observe(Action::Release, ptr);
        advance();
    }
    activeOperands.clear();
}

// At the next outer API boundary the caller has finished assigning the
// previous result and dropping temporaries. A last predicted use alone
// cannot tell us whether the caller retained a ciphertext (or an alias).
void Session::retireIntermediates() {
    for (auto it = liveIntermediates.begin(); it != liveIntermediates.end();) {
        const auto id = *it;
        auto binding = bound.find(id);
        if (binding->second.use_count() != 1) {
            ++it;
            continue;
        }
        auto* ptr = binding->second.get();
        observe(Action::Retire, ptr);
        ids.erase(ptr);
        bound.erase(binding); // normal ciphertext destruction, no host snapshot
        it = liveIntermediates.erase(it);
        advance();
    }
}

void Session::addBudget(size_t bytes) {
    trace.budgets.push_back(bytes);
}

void Session::add(const void* object, Resource resource) {
    ids.emplace(object, trace.resources.size());
    trace.resources.push_back(resource);
}

void Session::observe(Action action, const void* object, bool hit) noexcept {
    const auto it = ids.find(object);
    if (object && it == ids.end()) {
        truncated = true;
        stopReplay();
        return;
    }
    const size_t id = object ? it->second : action == Action::Node ? trace.nodes.size() - 1 : 0;
    const bool removed = action == Action::Evict || action == Action::Retire;
    if (workspace && object && (action == Action::Require || action == Action::Prefetch ||
                               removed || action == Action::Produce)) {
        auto& current = residency[id];
        if (removed && current != Residency::Absent) {
            if (current == Residency::Managed)
                workspace->managed -= resource(id).bytes;
            current = Residency::Absent;
            workspace->sample();
        } else if (!removed && current == Residency::Absent) {
            // A reload after eviction is a managed upload, even for an
            // automatic result whose original storage was workspace.
            current = action == Action::Produce && resource(id).automatic ? Residency::Workspace : Residency::Managed;
            if (current == Residency::Managed)
                workspace->managed += resource(id).bytes;
            workspace->sample();
        }
    }
    if ((action == Action::Require || removed) && transfers && id < reserved.size() && reserved[id]) {
        reserved[id] = false;
        reservedBytes -= trace.resources[id].bytes;
    }
    if (action == Action::Require) {
        ++counters.requests;
        if (hit) {
            if (transfers && id < reserved.size() && transfers->consume(id)) {
                hit = false;
                ++counters.pendingRequests;
            } else
                ++counters.hits;
        } else {
            ++counters.loads;
            counters.loadedBytes += trace.resources[id].bytes;
        }
    } else if (removed) {
        if (transfers && id < reserved.size())
            transfers->evicted(id);
        if (action == Action::Evict)
            ++counters.evictions;
    } else if (action == Action::Prefetch) {
        ++counters.prefetches;
        switch (resource(id).kind) {
            case Kind::Rotation: ++counters.rotationPrefetches; break;
            case Kind::Bootstrap: ++counters.bootstrapPrefetches; break;
            case Kind::Plaintext: ++counters.plaintextPrefetches; break;
            case Kind::Ciphertext: ++counters.ciphertextPrefetches; break;
        }
        counters.prefetchedBytes += trace.resources[id].bytes;
        counters.loadedBytes += trace.resources[id].bytes;
    }

    if (trace.events.size() == owner.options.maxEvents) {
        truncated = true;
        stopReplay();
        return;
    }
    trace.events.push_back({ action, id, hit });
    if (workspace && action != Action::Evict && action != Action::Prefetch) {
        if (action == Action::BeginGroup)
            ++groupDepth;
        if (action == Action::EndGroup && groupDepth)
            --groupDepth;
        if (!groupDepth)
            ++workspace->marker;
    }
    if (!replay || action == Action::Evict || action == Action::Prefetch)
        return;

    if (cursor >= replay->expected.size() || replay->expected[cursor].action != action || replay->expected[cursor].id != id ||
        (action == Action::Node && (id >= replay->nodes.size() || trace.nodes[id] != replay->nodes[id]))) {
        diverged = true;
        stopReplay();
        return;
    }
    if (action == Action::Require)
        future[id] = replay->next[cursor];
    ++cursor;
}

size_t Session::nextUse(const void* object) const {
    return replay ? future.at(ids.at(object)) : 0;
}

void Session::finish() {
    if (replay && cursor != replay->expected.size()) {
        diverged = true;
        stopReplay();
    }
    truncated |= discoveredProducers.size() > owner.options.maxEvents - trace.events.size();
    if (!truncated && !changed)
        finalizeAutomatic();
    auto& record = owner.records[name];
    auto stats = record.stats;
    ++stats.executions;
    stats.peakWorkspaceBytes = workspace ? workspace->peak : 0;
    stats.unmanagedBytes = trace.unmanaged;
    stats.peakPlannedBytes = workspace ? workspace->peakTotal : 0;
    const auto usable = trace.budget - trace.margin;
    stats.peakBudgetExcess = stats.peakPlannedBytes - std::min(usable, stats.peakPlannedBytes);
    if (workspace) {
        truncated |= workspace->overflow;
        counters.workspaceAllocations = workspace->profile.allocations.size();
        counters.workspaceReuses = workspace->reuses;
        Workspace::current.reset();
        workspace->prior = nullptr;
        workspace->profile.assignSlots();
        trace.workspace = std::move(workspace->profile);
    }
    stats.total.workspaceAllocations += counters.workspaceAllocations;
    stats.total.workspaceReuses += counters.workspaceReuses;
    stats.total.globalEvictions += counters.globalEvictions;
    stats.last = counters;
    stats.total.requests += counters.requests;
    stats.total.hits += counters.hits;
    stats.total.pendingRequests += counters.pendingRequests;
    stats.total.loads += counters.loads;
    stats.total.loadedBytes += counters.loadedBytes;
    stats.total.evictions += counters.evictions;
    stats.total.rotationPrefetches += counters.rotationPrefetches;
    stats.total.bootstrapPrefetches += counters.bootstrapPrefetches;
    stats.total.plaintextPrefetches += counters.plaintextPrefetches;
    stats.total.ciphertextPrefetches += counters.ciphertextPrefetches;
    stats.total.asyncOffloads += counters.asyncOffloads;
    stats.total.downloadedBytes += counters.downloadedBytes;
    stats.total.prefetches += counters.prefetches;
    stats.total.prefetchedBytes += counters.prefetchedBytes;
    stats.total.readyPrefetches += counters.readyPrefetches;
    stats.total.latePrefetches += counters.latePrefetches;
    stats.total.unusedPrefetches += counters.unusedPrefetches;
    stats.total.unusedBytes += counters.unusedBytes;
    stats.total.budgetSkips += counters.budgetSkips;
    stats.total.synchronizedEvictions += counters.synchronizedEvictions;
    stats.total.readerStreamWaits += counters.readerStreamWaits;
    stats.total.transferHostWaits += counters.transferHostWaits;
    stats.peakInFlightBytes = peakInFlight;
    stats.reusedTransferPlan = reused;
    stats.effectiveMode = !replay ? PlannerMode::Trace :
        transfers && (backendFallback.empty() || counters.prefetches) ? PlannerMode::Prefetch : PlannerMode::NextUse;
    stats.divergences += diverged;
    stats.replayed = replay != nullptr;
    stats.complete = !truncated && !changed;
    stats.fallback = changed ? "cache configuration changed" : truncated ? "trace limit" : diverged ? "sequence changed" : backendFallback;
    if (stats.complete) {
        trace.events.shrink_to_fit();
        if (!replay) {
            record.schedule = Schedule(trace);
            record.program.reset();
            ++stats.generation;
        }
        if (replay && program && backendFallback.empty() && instruction == program->commands.size()) {
            record.program = program;
            trace.executed = program;
        }
        if (replay && record.schedule.peaks != trace.workspace.peaks) {
            record.schedule.peaks = trace.workspace.peaks;
            record.program.reset();
        }
        record.revision = revision;
        record.automatic = std::move(automatic);
        record.autoBind = owner.options.autoBindOperands;
        record.trace = std::move(trace);
    }
    record.stats = std::move(stats);
}

Session* Device::current() const {
    if ((active && active->thread != std::this_thread::get_id()) ||
        (ordinary && ordinary->thread != std::this_thread::get_id()))
        throw std::logic_error("GPU execution belongs to another thread");
    return active.get();
}

void Device::idle() const {
    if (active || ordinary)
        throw std::logic_error("GPU execution already active");
}

void Device::checkOwner(const Plans* owner, const void* context) const {
    if ((current() && &active->owner != owner) || (ordinary && ordinary->context != context))
        throw std::logic_error("GPU execution belongs to another context");
}

void Device::close(const Plans* owner, uint64_t expectedToken, bool commit) {
    std::lock_guard lock(mutex);
    if (!active || &active->owner != owner || expectedToken != token) {
        if (commit)
            throw std::logic_error("Execution is no longer active");
        return;
    }
    if (commit)
        current();
    auto session = std::move(active);
    if (session->transfers)
        session->transfers->drain();
    if (commit)
        session->finish();
}
} // namespace fideslib::memory
