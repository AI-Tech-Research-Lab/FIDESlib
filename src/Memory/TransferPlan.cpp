#include "Planner.hpp"
#include <algorithm>
#include <set>
#include <stdexcept>
#include <tuple>

namespace fideslib::memory {
namespace {

// Smaller rank means a better victim. Use the same LRU tie-break as NextUse.
using Rank = std::tuple<size_t, uint64_t, size_t>;
struct Cache {
    std::set<Rank> candidates;
    size_t bytes = 0;
};

void add(size_t& total, size_t bytes) {
    if (bytes > SIZE_MAX - total)
        throw std::overflow_error("Cache byte count overflow");
    total += bytes;
}

struct Miss {
    Transfer transfer;
    size_t event;
    bool fits;
};
} // namespace

bool TransferPlan::matches(const Trace& initial, const PlannerOptions& options) const {
    if (budget != initial.budget || margin != initial.margin || (budget != SIZE_MAX && unmanaged != initial.unmanaged))
        return false;
    if (options.lookahead != lookahead || options.maxInFlightBytes != limit || budgets != initial.budgets ||
        resources.size() != initial.resources.size())
        return false;
    for (size_t id = 0; id < resources.size(); ++id)
        if (resources[id] != initial.resources[id])
            return false;
    return true;
}

TransferPlan::TransferPlan(const Schedule& schedule, const Trace& initial, const PlannerOptions& options)
    : budgets(initial.budgets), resources(initial.resources), lookahead(options.lookahead), limit(options.maxInFlightBytes),
      budget(initial.budget), margin(initial.margin), unmanaged(initial.unmanaged) {
    if (!lookahead || !limit)
        return;

    // Run demand-only NextUse once. Preserve its exact admission order,
    // including the soft budget during a fused group and manual flushes.
    auto state = resources;
    auto future = schedule.first;
    std::vector<Cache> caches(budgets.size());
    std::vector<Miss> misses;
    uint64_t age = 0;
    const bool global = budget != SIZE_MAX;
    size_t total = 0;
    const size_t usable = budget - std::min(budget, margin);
    const size_t available = usable - std::min(usable, unmanaged);
    size_t capacity = SIZE_MAX;
    // Keep only suffix minima of capacity. The predecessor of a load's
    // post-exchange footprint is the last marker that cannot admit it.
    std::map<size_t, size_t> minima;
    // Prefer ready host snapshots. Plaintexts need encoding/staging again,
    // ciphertexts also need a download. Retain farthest-next-use within
    // each class and leave the individual cache rankings unchanged.
    std::set<Rank> snapshots, plaintexts, ciphertexts;
    auto candidates = [&](size_t id) -> std::set<Rank>& {
        if (state[id].kind == Kind::Ciphertext)
            return ciphertexts;
        return state[id].kind == Kind::Plaintext ? plaintexts : snapshots;
    };
    auto rank = [&](size_t id) {
        const auto& r = state[id];
        return Rank{ SIZE_MAX - future[id], r.kind == Kind::Bootstrap ? UINT64_MAX - r.recency : r.recency, id };
    };
    for (size_t id = 0; id < state.size(); ++id) {
        const auto& r = state[id];
        age = std::max(age, r.recency);
        if (r.resident) {
            auto& cache = caches.at(r.set);
            add(cache.bytes, r.bytes);
            if (global) {
                add(total, r.bytes);
                if (r.eligible && r.snapshot && !r.pinned)
                    candidates(id).insert(rank(id));
            }
            if (r.snapshot && !r.pinned)
                cache.candidates.insert(rank(id));
        }
    }

    // A simultaneous operation can exceed a soft cache budget. Do not
    // schedule replacement of a still-live input by another of its inputs.
    std::vector<bool> hasRelease(state.size());
    std::vector<size_t> readers(state.size());
    // Per-cache limits always count the full ciphertext. Until the first
    // eviction, automatic results already occupy workspace or entry buffers.
    std::vector<bool> workspaceBacked(state.size());
    for (const auto& event : schedule.expected)
        if (event.action == Action::Release)
            hasRelease.at(event.id) = true;
    std::vector<size_t> producerBarrier(budgets.size());
    size_t depth = 0, barrier = 0;
    auto trim = [&](size_t incoming, size_t step, std::vector<size_t>& victims) {
        auto availableVictim = [&](const auto& choices) {
            return !choices.empty() && future[std::get<2>(*choices.begin())] != step;
        };
        while (incoming > capacity || total > capacity - incoming) {
            auto& choices = availableVictim(snapshots) ? snapshots :
                            availableVictim(plaintexts) ? plaintexts : ciphertexts;
            if (!availableVictim(choices))
                break; // all remaining candidates are inputs of this group
            const size_t id = std::get<2>(*choices.begin());
            auto& victim = state[id];
            auto& cache = caches.at(victim.set);
            choices.erase(choices.begin());
            cache.candidates.erase(rank(id));
            victim.resident = false;
            cache.bytes -= victim.bytes;
            total -= victim.bytes;
            victims.push_back(id);
        }
    };
    auto eligible = [&](size_t id) {
        const auto& r = state[id];
        return global && !workspaceBacked[id] && r.resident && r.eligible && r.snapshot && !r.pinned && !readers[id];
    };
    for (size_t i = 0; i < schedule.expected.size(); ++i) {
        const auto action = schedule.expected[i].action;
        const auto id = schedule.expected[i].id;
        const size_t step = schedule.step[i];
        if (action == Action::Retire) {
            // The caller dropped the intermediate. Reclaim it before any
            // pressure-driven eviction and never download a dead value.
            auto& r = state.at(id);
            if (readers[id] || future[id] != SIZE_MAX)
                throw std::invalid_argument("Intermediate retired with outstanding readers");
            if (r.resident) {
                auto& cache = caches.at(r.set);
                cache.candidates.erase(rank(id));
                cache.bytes -= r.bytes;
                if (global && !workspaceBacked[id]) {
                    candidates(id).erase(rank(id));
                    total -= r.bytes;
                    barrier = step + 1;
                }
                r.resident = false;
                // Loads relying on the recovered capacity must wait for
                // the observed lifetime boundary on this pass too.
                producerBarrier[r.set] = step + 1;
            }
            continue;
        }
        if (global && !depth) {
            const auto peak = step < schedule.peaks.size() ? schedule.peaks[step] : 0;
            capacity = available - std::min(available, peak);
            minima.erase(minima.lower_bound(capacity), minima.end());
            minima.emplace(capacity, step);
            Transfer drop{ step, step, SIZE_MAX, {} };
            trim(0, step, drop.victims);
            if (!drop.victims.empty())
                misses.push_back({ std::move(drop), i, true });
        }
        if (action == Action::Node)
            continue;
        if (action == Action::BeginGroup) {
            ++depth;
            continue;
        }
        if (action == Action::EndGroup) {
            --depth;
            continue;
        }
        if (action == Action::Release) {
            if (!readers.at(id))
                throw std::invalid_argument("Unmatched resource release");
            --readers[id];
            if (eligible(id))
                candidates(id).insert(rank(id));
            continue;
        }
        if (global)
            candidates(id).erase(rank(id));
        if (action == Action::Require && hasRelease.at(id))
            ++readers[id];
        // Explicit offload returns with the requested keys absent. Resume
        // after the next computation, which supplies the next safe marker.
        if (action == Action::Offload)
            barrier = step + 2;
        auto& r = state.at(id);
        auto& cache = caches.at(r.set);
        const size_t budget = budgets[r.set];
        if (r.resident && r.snapshot && !r.pinned)
            cache.candidates.erase(rank(id));
        if (action == Action::Offload) {
            if (r.resident && r.snapshot && !r.pinned) {
                if (global && !workspaceBacked[id])
                    total -= r.bytes;
                cache.bytes -= r.bytes;
                r.resident = false;
            }
            continue;
        }
        if (action == Action::Produce) {
            // The producer has just registered this iteration's result. It
            // costs device bytes, but does not require a host upload.
            if (r.resident)
                throw std::logic_error("Duplicate intermediate");
            r.resident = true;
            if (r.producedBytes)
                r.bytes = r.producedBytes;
            add(cache.bytes, r.bytes);
            r.recency = ++age;
            if (!r.pinned)
                cache.candidates.insert(rank(id));
            // The producer only changes residency in the ciphertext cache.
            // Independent keys and constants may cross this marker.
            producerBarrier[r.set] = step + 1;
            workspaceBacked[id] = r.automatic;
            if (global && !workspaceBacked[id]) {
                add(total, r.bytes);
                barrier = step + 1;
                if (eligible(id))
                    candidates(id).insert(rank(id));
            }
            continue;
        }
        if (!r.resident) {
            workspaceBacked[id] = false;
            r.bytes = resources[id].bytes;
            const auto earliest = std::max(barrier, producerBarrier[r.set]);
            Transfer load{ std::max(earliest, step + 1 - std::min(step + 1, lookahead)), step, id, {} };
            while ((!depth || r.kind != Kind::Rotation) && !cache.candidates.empty() && (r.bytes > budget || cache.bytes > budget - r.bytes)) {
                const size_t victim = std::get<2>(*cache.candidates.begin());
                if (global) {
                    if (readers[victim] || future[victim] == step)
                        break;
                    candidates(victim).erase(rank(victim));
                    if (!workspaceBacked[victim])
                        total -= state[victim].bytes;
                }
                cache.candidates.erase(cache.candidates.begin());
                cache.bytes -= state[victim].bytes;
                state[victim].resident = false;
                load.victims.push_back(victim);
            }
            if (global) {
                trim(r.bytes, step, load.victims);
                add(total, r.bytes);
                auto it = minima.lower_bound(total);
                if (it != minima.begin())
                    load.marker = std::max(load.marker, std::prev(it)->second + 1);
            }
            add(cache.bytes, r.bytes);
            r.resident = true;
            if (r.lateBound) {
                // A new input becomes available at its first API request.
                // Later reloads can use the regular backward schedule.
                r.lateBound = false;
                producerBarrier[r.set] = step + 1;
                if (global)
                    barrier = step + 1;
            } else if (r.eligible && r.snapshot && budget && r.bytes <= budget) {
                const bool safe = std::none_of(load.victims.begin(), load.victims.end(),
                    [&](size_t victim) { return readers[victim] != 0; });
                misses.push_back({ std::move(load), i, safe && cache.bytes <= budget && r.bytes <= limit && total <= capacity });
            } else if (global) {
                misses.push_back({ std::move(load), i, false });
            } else if (r.eligible && r.snapshot)
                ++budgetSkips;
        }
        if (age == UINT64_MAX)
            throw std::overflow_error("Cache recency overflow");
        r.recency = ++age;
        future[id] = schedule.next[i];
        if (eligible(id))
            candidates(id).insert(rank(id));
        if (r.snapshot && !r.pinned)
            cache.candidates.insert(rank(id));
    }

    if (global && !schedule.peaks.empty()) {
        const size_t tail = schedule.step.empty() ? 0 : schedule.step.back() + 1;
        if (tail < schedule.peaks.size()) {
            capacity = available - std::min(available, schedule.peaks[tail]);
            Transfer drop{ tail, tail, SIZE_MAX, {} };
            trim(0, tail, drop.victims);
            if (!drop.victims.empty())
                misses.push_back({ std::move(drop), schedule.expected.size(), true });
        }
    }

    // Walk backward. The first reader encountered for each pending eviction
    // is its last consumer. A group has one step, so no release can split it.
    std::vector<size_t> pending(state.size(), SIZE_MAX);
    size_t m = misses.size();
    for (size_t i = schedule.expected.size(); i-- > 0;) {
        const auto& event = schedule.expected[i];
        while (m && misses[m - 1].event > i)
            --m; // fixed workspace evictions at a non-resource marker
        if (event.action != Action::Require && event.action != Action::Release && event.action != Action::Produce)
            continue;
        auto& consumer = pending[event.id];
        if (consumer != SIZE_MAX) {
            auto& load = misses[consumer].transfer;
            load.marker = std::max(load.marker, schedule.step[i] + 1);
            consumer = SIZE_MAX;
        }
        if (m && misses[m - 1].event == i && misses[m - 1].transfer.id != SIZE_MAX) {
            --m;
            for (auto victim : misses[m].transfer.victims)
                pending[victim] = m;
        }
    }

    // Compact the ordered exchanges to their earliest legal markers. Each
    // prefix has exactly the baseline resident set after the same admissions,
    // so checking its byte count covers every intervening step. Reserve copies
    // through first use, releasing credits in use order without CUDA queries.
    size_t marker = 0, reserved = 0, oldest = 0;
    for (auto& miss : misses) {
        auto& load = miss.transfer;
        if (load.id == SIZE_MAX) {
            marker = std::max(marker, load.marker);
            commands.push_back(std::move(load));
            continue;
        }
        const size_t bytes = resources[load.id].bytes;
        marker = std::max(marker, load.marker);
        if (miss.fits) {
            while (oldest < commands.size() &&
                   (commands[oldest].use < marker || reserved > limit - bytes)) {
                const auto& done = commands[oldest++];
                marker = std::max(marker, done.use + 1);
                if (done.id != SIZE_MAX)
                    reserved -= resources[done.id].bytes;
            }
        }
        if (!miss.fits || marker > load.use) {
            // A mandatory miss performs its own eviction. Do not move any
            // subsequent replacement ahead of that change in residency.
            if (global && !load.victims.empty())
                commands.push_back({ load.use, load.use, SIZE_MAX, std::move(load.victims) });
            marker = load.use + 1;
            ++budgetSkips;
            continue;
        }
        load.marker = marker;
        reserved += bytes;
        if (global && !load.victims.empty()) {
            commands.push_back({ marker, marker, SIZE_MAX, std::move(load.victims) });
            load.victims.clear();
        }
        commands.push_back(std::move(load));
    }
}
} // namespace fideslib::memory
