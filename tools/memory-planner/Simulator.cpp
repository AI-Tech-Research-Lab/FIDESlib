#include "Simulator.hpp"
#include <algorithm>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <unordered_set>

namespace fideslib::memory {
namespace {
size_t number(const nlohmann::json& field) {
    if (!field.is_number_unsigned() || field.get<uint64_t>() > SIZE_MAX)
        throw std::invalid_argument("Invalid unsigned value");
    return field.get<size_t>();
}

void addBytes(size_t& value, size_t bytes) {
    if (value > SIZE_MAX - bytes)
        throw std::overflow_error("Byte count overflow");
    value += bytes;
}
} // namespace

Trace readTrace(std::istream& input) {
    const auto doc = nlohmann::json::parse(input);
    if (doc.at("schema") != 1 || doc.at("complete") != true || !doc.at("budgets_bytes").is_array() ||
        !doc.at("resources").is_array() || !doc.at("events").is_array())
        throw std::invalid_argument("Incomplete or unsupported trace");
    Trace trace;
    if (doc.contains("workspace_peak_bytes")) {
        trace.budget = number(doc.at("vram_budget_bytes"));
        trace.margin = number(doc.at("safety_margin_bytes"));
        trace.unmanaged = number(doc.at("unmanaged_bytes"));
        for (const auto& peak : doc.at("workspace_peak_bytes"))
            trace.workspace.peaks.push_back(number(peak));
    }
    for (const auto& budget : doc.at("budgets_bytes"))
        trace.budgets.push_back(number(budget));
    for (const auto& r : doc.at("resources")) {
        const auto set = number(r.at("set"));
        static const std::map<std::string, Kind> kinds{ { "rotation", Kind::Rotation }, { "bootstrap", Kind::Bootstrap },
            { "plaintext", Kind::Plaintext }, { "ciphertext", Kind::Ciphertext } };
        const auto kind = kinds.at(r.at("kind").get<std::string>());
        if (number(r.at("id")) != trace.resources.size() || set >= trace.budgets.size() ||
            (kind == Kind::Bootstrap) != (set == 0))
            throw std::invalid_argument("Invalid resource or cache id");
        trace.resources.push_back({ set, r.at("index").get<int>(), number(r.at("bytes")), r.at("snapshot").get<bool>(),
            r.at("pinned").get<bool>(), r.at("resident").get<bool>(), number(r.at("recency")), kind });
        trace.resources.back().automatic = r.value("automatic", false);
        trace.resources.back().lateBound = r.value("late_bound", false);
        if (r.contains("produced_bytes"))
            trace.resources.back().producedBytes = number(r.at("produced_bytes"));
        if (!trace.resources.back().snapshot && !trace.resources.back().resident)
            throw std::invalid_argument("Nonresident object without a snapshot");
    }
    const std::map<std::string, Action> names{ { "node", Action::Node }, { "require", Action::Require }, { "offload", Action::Offload },
        { "evict", Action::Evict }, { "prefetch", Action::Prefetch }, { "release", Action::Release }, { "produce", Action::Produce },
        { "retire", Action::Retire }, { "begin_group", Action::BeginGroup }, { "end_group", Action::EndGroup } };
    for (const auto& e : doc.at("events")) {
        Event event{ names.at(e.at("type").get<std::string>()) };
        if (event.action != Action::BeginGroup && event.action != Action::EndGroup) {
            event.id = number(e.at("id"));
            if (event.action == Action::Node) {
                if (event.id != trace.nodes.size())
                    throw std::invalid_argument("Invalid operation id");
                trace.nodes.push_back(e.at("operation").get<std::string>());
            } else if (event.id >= trace.resources.size())
                throw std::invalid_argument("Unknown resource id");
        }
        if (event.action == Action::Require)
            event.hit = e.at("hit").get<bool>();
        trace.events.push_back(event);
    }
    return trace;
}

Result simulate(const Trace& trace, Policy policy) {
    Schedule schedule(trace);
    auto future = schedule.first;
    auto resources = trace.resources;
    std::vector<size_t> resident(trace.budgets.size());
    size_t total = 0, depth = 0, groupBytes = 0;
    uint64_t clock = 0;
    std::unordered_set<size_t> group;
    Result result;
    auto updatePeak = [&](size_t set) {
        result.peak = std::max(result.peak, total);
        if (resident[set] > trace.budgets[set])
            result.peakOverBudget = std::max(result.peakOverBudget, resident[set] - trace.budgets[set]);
    };
    for (const auto& r : resources) {
        if (r.resident) {
            addBytes(total, r.bytes);
            resident.at(r.set) += r.bytes;
            updatePeak(r.set);
        }
        clock = std::max(clock, r.recency);
    }
    std::vector<size_t> actual, recorded;
    auto evict = [&](size_t id) {
        auto& r = resources[id];
        if (r.resident && r.snapshot && !r.pinned) {
            r.resident = false;
            resident[r.set] -= r.bytes;
            total -= r.bytes;
            actual.push_back(id);
            ++result.counters.evictions;
        }
    };
    for (const auto& e : trace.events)
        if (e.action == Action::Evict)
            recorded.push_back(e.id);

    auto preferred = [&](size_t a, size_t b) {
        const bool mru = policy == Policy::MRU || (!resources[a].set && policy != Policy::LRU);
        return preferVictim(policy == Policy::NextUse ? future[a] : 0, policy == Policy::NextUse ? future[b] : 0,
            resources[a].recency, resources[b].recency, mru);
    };
    for (size_t i = 0; i < schedule.expected.size(); ++i) {
        const auto& e = schedule.expected[i];
        if (e.action == Action::Release || e.action == Action::Node)
            continue;
        if (e.action == Action::BeginGroup) {
            ++depth;
            continue;
        }
        if (e.action == Action::EndGroup) {
            if (--depth == 0) {
                group.clear();
                groupBytes = 0;
            }
            continue;
        }
        if (e.action == Action::Offload) {
            if (resources.at(e.id).set) {
                evict(e.id);
            } else {
                // A manual bootstrap flush declares all its targets before
                // freeing the resident blocks in the cache's victim order.
                std::vector<size_t> blocks;
                do {
                    blocks.push_back(schedule.expected[i++].id);
                } while (i < schedule.expected.size() && schedule.expected[i].action == Action::Offload &&
                    !resources.at(schedule.expected[i].id).set);
                --i;
                std::sort(blocks.begin(), blocks.end(), preferred);
                for (auto block : blocks)
                    evict(block);
            }
            continue;
        }
        auto& r = resources.at(e.id);
        if (e.action == Action::Retire) {
            if (r.resident) {
                r.resident = false;
                resident.at(r.set) -= r.bytes;
                total -= r.bytes;
            }
            continue;
        }
        if (e.action == Action::Produce) {
            if (r.resident)
                throw std::invalid_argument("Duplicate intermediate");
            r.resident = true;
            if (r.producedBytes)
                r.bytes = r.producedBytes;
            r.recency = ++clock;
            addBytes(total, r.bytes);
            resident.at(r.set) += r.bytes;
            updatePeak(r.set);
            continue;
        }
        if (depth && group.insert(e.id).second)
            addBytes(groupBytes, r.bytes);
        result.maxGroupBytes = std::max(result.maxGroupBytes, depth ? groupBytes : r.bytes);
        future[e.id] = schedule.next[i];
        result.matchesRecording &= e.hit == r.resident;
        ++result.counters.requests;
        if (clock == UINT64_MAX)
            throw std::overflow_error("Recency overflow");
        r.recency = ++clock;
        if (r.resident) {
            ++result.counters.hits;
            continue;
        }
        r.bytes = trace.resources[e.id].bytes;
        const auto budget = trace.budgets.at(r.set);
        while ((!depth || !r.set) && (r.bytes > budget || resident[r.set] > budget - r.bytes)) {
            size_t victim = SIZE_MAX;
            for (size_t j = 0; j < resources.size(); ++j) {
                const auto& candidate = resources[j];
                if (!candidate.resident || !candidate.snapshot || candidate.pinned || r.set != candidate.set)
                    continue;
                if (victim == SIZE_MAX || preferred(j, victim))
                    victim = j;
            }
            if (victim == SIZE_MAX)
                break;
            evict(victim);
        }
        ++result.counters.loads;
        addBytes(result.counters.loadedBytes, r.bytes);
        r.resident = true;
        addBytes(total, r.bytes);
        resident[r.set] += r.bytes;
        updatePeak(r.set);
    }
    result.matchesRecording &= actual == recorded;
    return result;
}
} // namespace fideslib::memory
