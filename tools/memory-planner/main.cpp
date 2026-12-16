#include "Simulator.hpp"
#include <charconv>
#include <fstream>
#include <iostream>

using namespace fideslib::memory;

int main(int argc, char** argv) try {
    if (argc < 2)
        throw std::invalid_argument("Usage: memory-planner TRACE.json [rotation-budget-bytes ...]");
    std::ifstream input(argv[1]);
    auto trace = readTrace(input);
    std::cout << "rotation_budget,policy,hits,loads,loaded_bytes,evictions,peak_bytes,max_over_budget,max_group_bytes,matches_recording\n";
    for (int i = 1; i < argc; ++i) {
        if (i > 1) {
            std::string_view arg(argv[i]);
            size_t budget;
            auto [end, error] = std::from_chars(arg.begin(), arg.end(), budget);
            if (error != std::errc{} || end != arg.end())
                throw std::invalid_argument("Expected a byte count");
            for (const auto& resource : trace.resources)
                if (resource.kind == Kind::Rotation)
                    trace.budgets[resource.set] = budget;
        }
        for (auto [policy, label] : { std::pair{ Policy::Baseline, "baseline" }, { Policy::LRU, "lru" },
                 { Policy::MRU, "mru" }, { Policy::NextUse, "next_use" } }) {
            auto result = simulate(trace, policy);
            auto& c = result.counters;
            std::cout << (i == 1 ? "recorded" : argv[i]) << ',' << label << ',' << c.hits << ',' << c.loads << ','
                      << c.loadedBytes << ',' << c.evictions << ',' << result.peak << ',' << result.peakOverBudget << ','
                      << result.maxGroupBytes << ',' << result.matchesRecording << '\n';
        }
    }
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
