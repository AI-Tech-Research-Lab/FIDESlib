#include "Simulator.hpp"
#include <algorithm>
#include <bit>
#include <random>
#include <sstream>
#include <stdexcept>

using namespace fideslib::memory;

namespace {
void check(bool condition) {
    if (!condition)
        throw std::runtime_error("Memory planner assertion failed");
}

Trace makeTrace(const std::string& sequence, size_t capacity) {
    Trace trace;
    trace.budgets = { 0, capacity };
    for (int i = 0; i < 5; ++i)
        trace.resources.push_back({ 1, i, 1, true, false, false, 0 });
    for (char key : sequence)
        trace.events.push_back({ Action::Require, static_cast<size_t>(key - 'A') });
    return trace;
}

// A synthetic resource adapter isolates launch policy from GPU execution.
struct TestTransfers final : TransferEngine {
    bool issued = false;
    bool tryIssue(const Transfer& transfer) override {
        check(transfer.id == 1 && transfer.use == 3 && transfer.marker == 1 && transfer.victims.empty());
        issued = true;
        return true;
    }
    size_t inFlightBytes(Kind) const override { throw std::logic_error("Scheduling queried CUDA progress"); }
    bool consume(size_t) override { return false; }
    void evicted(size_t) override {}
    void drain() override {}
};

void checkLaunchPolicy() {
    auto trace = makeTrace("AAAB", 7000);
    trace.resources[0].resident = true;
    trace.resources[1].bytes = 6000;
    Plans plans{ fideslib::PlannerMode::Prefetch, { .lookahead = 3 }, {} };
    auto& record = plans.records["launch"];
    record.revision = 1;
    record.schedule = Schedule(trace);
    Session session(plans, "launch", 1);
    for (auto budget : trace.budgets)
        session.addBudget(budget);
    for (auto& resource : trace.resources)
        session.add(&resource, resource);
    auto backend = std::make_unique<TestTransfers>();
    auto& adapter = *backend;
    session.transfers = std::move(backend);
    session.advance();
    check(!adapter.issued);
    session.observe(Action::Require, &trace.resources[0], true);
    session.advance();
    check(adapter.issued && session.peakInFlight == 6000);
}

void checkLongRecording() {
    // Exceed the former 2^18 ceiling for both logs without allocating GPU memory.
    constexpr size_t count = 300000;
    Plans plans{ fideslib::PlannerMode::NextUse, {}, {} };
    int key = 0, scratch = 0;
    for (size_t pass = 0; pass < 3; ++pass) {
        Session session(plans, "long", 1);
        session.addBudget(0);
        session.addBudget(1);
        session.add(&key, { 1, 0, 1, true, false, true, 0 });
        session.profile(0, 1, SIZE_MAX, 0);
        for (size_t i = 0; i < count; ++i) {
            session.observe(Action::Require, &key, true);
            session.advance();
            session.workspace->allocated(&scratch, sizeof(scratch));
            session.workspace->freed(&scratch);
        }
        session.finish();
        const auto& record = plans.records.at("long");
        check(record.stats.complete && record.stats.replayed == (pass != 0));
        check(record.trace.events.size() == count && record.schedule.expected.size() == count);
        check(record.trace.workspace.allocations.size() == count);
        check(record.trace.workspace.slotCount == 1);
        check(record.stats.last.workspaceReuses == (pass ? count - 1 : 0));
    }

    // An incomplete pass must still leave the last complete recording intact.
    Session failed(plans, "long", 1);
    failed.observe(Action::Require, &key, true);
    failed.finish();
    const auto& record = plans.records.at("long");
    check(!record.stats.complete && record.stats.fallback == "unregistered resource");
    check(record.trace.events.size() == count);
}

void checkGlobalPlan() {
    // Both future readers are idle. Keep the mutable ciphertext even if
    // the key is used sooner, avoiding a download to make room.
    auto shared = makeTrace("CAB", 5);
    shared.budget = 2;
    shared.budgets.push_back(1);
    shared.resources[0].resident = shared.resources[1].resident = true;
    shared.resources[1].kind = Kind::Ciphertext;
    shared.resources[1].set = 2;
    const TransferPlan exchange(Schedule(shared), shared, {});
    check(!exchange.commands.empty() && exchange.commands[0].victims == std::vector<size_t>{ 0 });
    shared.resources[1].kind = Kind::Plaintext;
    const TransferPlan staged(Schedule(shared), shared, {});
    check(!staged.commands.empty() && staged.commands[0].victims == std::vector<size_t>{ 0 });

    // At marker 1 the workspace leaves only room for A. B is warm and
    // must be dropped, then reloaded at marker 2, two steps before use.
    auto trace = makeTrace("AAAAB", 5);
    trace.resources[0].resident = trace.resources[1].resident = true;
    trace.budget = 9;
    trace.unmanaged = 5;
    trace.margin = 1;
    trace.workspace.peaks = { 0, 2, 1, 0, 0 };
    TransferPlan plan(Schedule(trace), trace, {});
    check(plan.commands.size() == 2);
    check(plan.commands[0].id == SIZE_MAX && plan.commands[0].marker == 1 &&
          plan.commands[0].victims == std::vector<size_t>{ 1 });
    check(plan.commands[1].id == 1 && plan.commands[1].marker == 2 && plan.commands[1].use == 4);
    trace.resources[1].resident = false;
    plan = TransferPlan(Schedule(trace), trace, {});
    check(plan.commands.size() == 1 && plan.commands.front().marker == 2);
    trace.margin = 2;
    check(!plan.matches(trace, {}));
    trace.resources[1].set = 0;
    trace.resources[1].kind = Kind::Bootstrap;
    trace.budgets[0] = 4;
    trace.workspace.peaks = { 1, 1, 1, 1, 1 };
    plan = TransferPlan(Schedule(trace), trace, {});
    check(plan.commands.size() == 2 && plan.commands[0].marker == 4 &&
          plan.commands[0].victims == std::vector<size_t>{ 0 } && plan.commands[1].id == 1);
    trace.resources[0].pinned = true;
    plan = TransferPlan(Schedule(trace), trace, {});
    check(plan.commands.empty() && plan.budgetSkips == 1);
    trace.resources[0].pinned = false;
    trace.events.push_back({ Action::Release, 0 });
    plan = TransferPlan(Schedule(trace), trace, {});
    check(plan.commands.empty() && plan.budgetSkips == 1);
}

// Exercise shrinking and expanding global capacity independently from
// per-set eviction, checking all intermediate states of a compiled replay.
void checkCapacity(Trace trace, std::mt19937& rng) {
    trace.budgets[0] = trace.budgets[1] = 5;
    trace.budget = 5;
    for (auto& r : trace.resources) {
        if (rng() % 2) {
            r.kind = Kind::Bootstrap;
            r.set = 0;
        }
    }
    for (size_t i = 0; i < trace.events.size(); ++i)
        trace.workspace.peaks.push_back(rng() % 5);
    const auto credit = 1 + rng() % 5;
    TransferPlan plan(Schedule(trace), trace, { .maxInFlightBytes = credit });
    check(!plan.budgetSkips);
    size_t cursor = 0;
    unsigned resident = 0, pending = 0;
    for (size_t step = 0; step < trace.events.size(); ++step) {
        const auto capacity = trace.budget - trace.workspace.peaks[step];
        while (cursor < plan.commands.size() && plan.commands[cursor].marker == step) {
            const auto& cmd = plan.commands[cursor++];
            for (auto id : cmd.victims) {
                unsigned bit = 1u << id;
                check((resident & bit) && !(pending & bit));
                resident &= ~bit;
            }
            if (cmd.id == SIZE_MAX)
                continue;
            unsigned bit = 1u << cmd.id;
            check(!(resident & bit));
            pending |= bit;
            resident |= bit;
            check(size_t(std::popcount(resident)) <= capacity && size_t(std::popcount(pending)) <= credit);
        }
        check(size_t(std::popcount(resident)) <= capacity);
        unsigned bit = 1u << trace.events[step].id;
        check(resident & bit);
        pending &= ~bit;
    }
    check(!pending && cursor == plan.commands.size());
}

void checkIntervals() {
    auto trace = makeTrace("ABCDBCE", 3);
    const Schedule schedule(trace);
    const TransferPlan plan(schedule, trace, {});
    check(plan.commands.size() == 5 && !plan.budgetSkips);
    const auto& d = plan.commands[3];
    const auto& e = plan.commands[4];
    check(d.marker == 1 && d.use == 3 && d.id == 3 && d.victims == std::vector<size_t>{ 0 });
    check(e.marker == 4 && e.use == 6 && e.id == 4 && e.victims == std::vector<size_t>{ 3 });
    check(plan.matches(trace, {}) && !plan.matches(trace, { .lookahead = 1 }));
    trace.resources[0].pinned = true;
    check(!plan.matches(trace, {}));
    const TransferPlan pinned(schedule, trace, {});
    for (const auto& cmd : pinned.commands)
        check(std::find(cmd.victims.begin(), cmd.victims.end(), 0) == cmd.victims.end());

    auto compound = makeTrace("ABCD", 3);
    compound.events.insert(compound.events.begin(), { Action::BeginGroup });
    compound.events.insert(compound.events.begin() + 3, { Action::EndGroup });
    const TransferPlan fused(Schedule(compound), compound, {});
    check(fused.commands.size() == 4 && fused.commands.back().marker == 1);
    const TransferPlan limited(Schedule(compound), compound, { .maxInFlightBytes = 1 });
    check(limited.budgetSkips == 1 && limited.commands.size() == 3);
    auto flush = makeTrace("ABC", 3);
    flush.events.insert(flush.events.begin() + 1, { Action::Offload, 0 });
    const TransferPlan flushed(Schedule(flush), flush, {});
    check(flushed.commands.size() == 2 && flushed.commands.back().marker == 3);
    auto sizes = makeTrace("ABC", 3);
    sizes.resources[0].bytes = 2;
    sizes.resources[2].bytes = 3;
    const TransferPlan variable(Schedule(sizes), sizes, {});
    check(variable.commands.back().marker == 2 && variable.commands.back().victims.size() == 2);
    auto unlimited = makeTrace("ABCDEABCDE", SIZE_MAX);
    const TransferPlan all(Schedule(unlimited), unlimited, {});
    check(all.commands.size() == 5);
    for (const auto& cmd : all.commands)
        check(!cmd.marker && cmd.victims.empty());
}

void checkOperandLifetimes() {
    Trace trace;
    trace.budgets = { 0, 4 };
    trace.resources = { { 1, 0, 4, true, false, false, 0, Kind::Ciphertext },
                        { 1, 1, 4, true, false, false, 0, Kind::Ciphertext } };
    trace.events = { { Action::Produce, 0 }, { Action::Require, 0 }, { Action::Release, 0 },
                     { Action::Require, 1 }, { Action::Release, 1 }, { Action::Require, 0 }, { Action::Release, 0 } };
    const TransferPlan plan(Schedule(trace), trace, {});
    check(plan.commands.size() == 2);
    check(plan.commands[0].marker == 3 && plan.commands[0].id == 1);
    check(plan.commands[1].marker == 5 && plan.commands[1].id == 0);
    check(simulate(trace, Policy::NextUse).counters.loads == 2);

    // At the next API boundary the caller released the last reference.
    // The following load can use that space without a transfer to the host.
    for (size_t budget : { SIZE_MAX, size_t{4} }) {
        Trace retired = trace;
        retired.budget = budget;
        retired.events.resize(3);
        retired.events.push_back({ Action::Retire, 0 });
        retired.events.push_back({ Action::Require, 1 });
        retired.events.push_back({ Action::Release, 1 });
        const TransferPlan reuse(Schedule(retired), retired, {});
        check(reuse.commands.size() == 1 && reuse.commands[0].victims.empty());
        check(reuse.commands[0].marker == 4 && reuse.commands[0].id == 1);
        const auto sim = simulate(retired, Policy::NextUse);
        check(sim.peak == 4 && sim.counters.evictions == 0 && sim.counters.loads == 1);
    }

    // An automatic result's first residency is already in the profile.
    // Its per-family cache charge still counts even with a shared budget.
    Trace pooled = trace;
    pooled.resources[0].automatic = true;
    pooled.budget = 8;
    pooled.workspace.peaks.assign(pooled.events.size(), 4);
    pooled.budgets[1] = 8;
    const TransferPlan noDoubleCharge(Schedule(pooled), pooled, {});
    check(noDoubleCharge.commands.size() == 1 && noDoubleCharge.commands[0].victims.empty());
    pooled.budgets[1] = 4;
    const TransferPlan constrained(Schedule(pooled), pooled, {});
    check(constrained.commands.size() == 4 && constrained.commands[0].victims == std::vector<size_t>{ 0 });

    // A six-byte result becomes a four-byte operand after a round trip.
    // Only the first admission needs to evict a victim.
    Trace oversized = trace;
    oversized.resources[0].automatic = true;
    oversized.resources[0].producedBytes = 6;
    oversized.budgets[1] = 8;
    const TransferPlan resize(Schedule(oversized), oversized, {});
    check(resize.commands.size() == 2 && resize.commands[0].victims == std::vector<size_t>{ 0 });
    check(resize.commands[1].victims.empty() && resize.commands[1].id == 0);
    check(simulate(oversized, Policy::NextUse).counters.loadedBytes == 8);

    Trace mixed = trace;
    mixed.budgets.push_back(1);
    mixed.resources.push_back({ 2, 1, 1, true, false, false, 0, Kind::Rotation });
    mixed.events.insert(mixed.events.begin() + 2, { Action::Require, 2 });
    const TransferPlan independent(Schedule(mixed), mixed, {});
    check(independent.commands.front().id == 2 && independent.commands.front().marker == 0);

    // If both inputs belong to one operation the second cannot evict
    // the first before dispatch, even with a one-object budget.
    std::swap(trace.events[2], trace.events[3]);
    const TransferPlan simultaneous(Schedule(trace), trace, {});
    check(simultaneous.budgetSkips && simultaneous.commands.size() == 1);
    check(simultaneous.commands[0].marker == 5 && simultaneous.commands[0].id == 0);
}

// Independently replay the compiled exchanges without a demand-load path.
// Check every interval, from the initial marker through the last consumer.
void checkReplay(const Trace& trace, size_t optimum, size_t lookahead, size_t limit) {
    const TransferPlan plan(Schedule(trace), trace, { .lookahead = lookahead, .maxInFlightBytes = limit });
    check(plan.commands.size() == optimum && !plan.budgetSkips);
    size_t cursor = 0;
    unsigned resident = 0, pending = 0;
    for (size_t step = 0; step < trace.events.size(); ++step) {
        while (cursor < plan.commands.size() && plan.commands[cursor].marker == step) {
            const auto& cmd = plan.commands[cursor++];
            check(cmd.use >= step && cmd.use - step < lookahead);
            for (auto id : cmd.victims) {
                unsigned bit = 1u << id;
                check((resident & bit) && !(pending & bit));
                resident &= ~bit;
            }
            const unsigned bit = 1u << cmd.id;
            check(!(resident & bit));
            pending |= bit;
            resident |= bit;
            check(size_t(std::popcount(resident)) <= trace.budgets[1]);
            check(size_t(std::popcount(pending)) <= limit);
        }
        const unsigned bit = 1u << trace.events[step].id;
        check(resident & bit);
        pending &= ~bit;
    }
    check(cursor == plan.commands.size() && !pending);
}

// Independent oracle for uniform keys with mandatory admission. Explore every
// reachable resident set and retain the minimum number of loads for that set.
size_t optimal(const Trace& trace) {
    std::map<unsigned, size_t> costs{ { 0, 0 } };
    for (const auto& event : trace.events) {
        const unsigned bit = 1u << event.id;
        std::map<unsigned, size_t> next;
        auto update = [&](unsigned mask, size_t cost) {
            auto [it, inserted] = next.emplace(mask, cost);
            if (!inserted)
                it->second = std::min(it->second, cost);
        };
        for (auto [mask, cost] : costs) {
            if (mask & bit)
                update(mask, cost);
            else if (size_t(std::popcount(mask)) < trace.budgets[1])
                update(mask | bit, cost + 1);
            else
                for (unsigned k = 1; k <= mask; k <<= 1)
                    if (mask & k)
                        update((mask ^ k) | bit, cost + 1);
        }
        costs.swap(next);
    }
    size_t result = SIZE_MAX;
    for (auto [mask, cost] : costs)
        result = std::min(result, cost);
    return result;
}
} // namespace

int main() {
    checkLaunchPolicy();
    checkLongRecording();
    checkGlobalPlan();
    checkIntervals();
    checkOperandLifetimes();
    auto cycle = makeTrace("ABCDEABCDEABCDE", 3);
    check(simulate(cycle, Policy::LRU).counters.loads == 15);
    check(simulate(cycle, Policy::MRU).counters.loads == 9);
    check(simulate(cycle, Policy::NextUse).counters.loads == 9);
    check(optimal(cycle) == 9);
    checkReplay(cycle, 9, SIZE_MAX, SIZE_MAX);
    std::mt19937 rng(173), capacities(11235);
    for (size_t i = 0; i < 1000; ++i) {
        std::string sequence;
        for (size_t j = 0; j < 12; ++j)
            sequence += char('A' + rng() % 5);
        auto trace = makeTrace(sequence, 1 + rng() % 5);
        checkCapacity(trace, capacities);
        auto optimum = optimal(trace);
        check(simulate(trace, Policy::NextUse).counters.loads == optimum);
        checkReplay(trace, optimum, 1 + rng() % 12, 1 + rng() % 5);
    }
    auto group = makeTrace("ABAC", 0);
    group.events.insert(group.events.begin(), { Action::BeginGroup });
    group.events.insert(group.events.begin() + 4, { Action::EndGroup });
    group.resources[0].pinned = true;
    group.resources[0].bytes = 10;
    auto result = simulate(group, Policy::NextUse);
    check(result.maxGroupBytes == 11 && result.peakOverBudget == 11);
    check(result.counters.evictions == 1 && result.counters.loads == 3);

    Trace boot;
    boot.budgets = { 7 };
    boot.resources = { { 0, 0, 4, true, false, true, 1 }, { 0, 1, 3, true, false, true, 2 } };
    boot.events = { { Action::Offload, 0 }, { Action::Offload, 1 }, { Action::Evict, 1 }, { Action::Evict, 0 } };
    check(simulate(boot, Policy::Baseline).matchesRecording);
    check(!simulate(boot, Policy::LRU).matchesRecording);

    auto twoSets = makeTrace("ABCA", 1);
    twoSets.budgets.push_back(1);
    twoSets.resources[1].set = twoSets.resources[2].set = 2;
    twoSets.resources[1].index = 0;
    twoSets.resources[1].snapshot = false;
    twoSets.resources[1].resident = true;
    check(simulate(twoSets, Policy::NextUse).counters.loads == 2);

    // A changed group shape must invalidate replay even if the raw keys match.
    Plans plans{ fideslib::PlannerMode::NextUse, {}, {} };
    Plans other{ fideslib::PlannerMode::NextUse, {}, {} };
    Device device;
    int key = 0;
    auto begin = [&] {
        device.active = std::make_unique<Session>(plans, "group", device.revision);
        ++device.token;
        device.active->addBudget(0);
        device.active->addBudget(1);
        device.active->add(&key, { 1, 0, 1, true, false, false, 0 });
    };
    begin();
    try {
        device.checkOwner(&other);
        return 1;
    } catch (const std::logic_error&) {
    }
    device.active->observe(Action::BeginGroup);
    device.active->observe(Action::Require, &key);
    device.active->observe(Action::EndGroup);
    device.close(&plans, device.token, true);
    begin();
    check(device.active->predicting());
    device.active->observe(Action::Require, &key);
    check(!device.active->predicting());
    device.close(&plans, device.token, true);
    check(plans.records.at("group").stats.divergences == 1);
    ++device.revision;
    begin();
    check(!device.active->predicting());
    device.close(&plans, device.token, false);
    check(plans.records.at("group").stats.executions == 2);

    std::istringstream malformed(R"({"schema":1,"complete":true,"budgets_bytes":[1],"resources":[],"events":[{"type":"require","id":9,"hit":true}]})");
    try {
        readTrace(malformed);
        return 1;
    } catch (const std::invalid_argument&) {
    }
}
