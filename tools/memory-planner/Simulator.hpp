#pragma once
#include "Planner.hpp"
#include <iosfwd>

namespace fideslib::memory {
enum class Policy { Baseline, LRU, MRU, NextUse };

struct Result {
    PlannerCounters counters;
    size_t peak = 0;
    size_t peakOverBudget = 0;
    size_t maxGroupBytes = 0;
    bool matchesRecording = true;
};

Trace readTrace(std::istream& input);
Result simulate(const Trace& trace, Policy policy);
} // namespace fideslib::memory
