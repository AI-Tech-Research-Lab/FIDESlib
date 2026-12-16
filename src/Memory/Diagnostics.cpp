#include "Diagnostics.hpp"
#include "Planner.hpp"
#include "CryptoContext.hpp"
#include "CKKS/BootstrapPrecomputation.cuh"
#include "CKKS/Context.cuh"
#include "CKKS/KeySwitchingKey.cuh"
#include "CKKS/Ciphertext.cuh"

namespace fideslib::memory {

void Diagnostics::addArray(void* ptr, size_t bytes) {
    arrays.emplace_back(ptr, bytes);
    temporary += bytes;
    allocated(device, FIDESlib::GPUliveBytes(device));
}

void Diagnostics::removeArray(void* ptr) {
    for (auto it = arrays.begin(); it != arrays.end(); ++it) {
        if (it->first == ptr) {
            temporary -= it->second;
            arrays.erase(it);
            return;
        }
    }
}

void Diagnostics::sample(size_t tracked, const char* name, size_t entry, size_t transient) {
    if (tracked > stats.peakTrackedBytes) {
        stats.peakTrackedBytes = tracked;
        stats.peakOperation = name;
    }
    const size_t excess = tracked - std::min(limit, tracked);
    if (excess > stats.peakBudgetExcess) {
        stats.peakBudgetExcess = excess;
        stats.peakExcessOperation = name;
        const auto above = [&](size_t bytes) { return bytes - std::min(bytes, limit); };
        const auto atEntry = above(std::min(entry, tracked));
        const auto retained = above(tracked - transient);
        stats.peakExcessFixedBytes = above(stats.fixedBytes);
        stats.peakExcessEntryBytes = atEntry - stats.peakExcessFixedBytes;
        stats.peakExcessGrowthBytes = retained - atEntry;
        stats.peakExcessTemporaryBytes = excess - retained;
    }
}

void OperationMeasurement::begin(Diagnostics* data, const char* name) {
    if (!data || Diagnostics::current == data)
        return;
    previous = Diagnostics::current;
    active = Diagnostics::current = data;
    ++data->sequence;
    data->operation = name;
    data->start = data->peak = FIDESlib::GPUliveBytes(data->device);
    data->temporary = data->operands = data->keys = data->stage = data->block = 0;
    data->group.clear();
    data->arrays.clear();
}

OperationMeasurement::~OperationMeasurement() {
    if (!active)
        return;
    Diagnostics::current = previous;
    auto& d = *active;
    auto& stats = d.stats;
    const auto end = FIDESlib::GPUliveBytes(d.device);
    const auto high = std::max(end, d.peak);
    const auto tracked = stats.fixedBytes + high;
    const auto transient = high - std::max(d.start, end);
    d.sample(tracked, d.operation, stats.fixedBytes + d.start, transient);
    stats.overBudgetOperations += tracked > d.limit;
    // The part of the peak above both endpoints was transient. Persistent
    // allocations can hide scratch, so this is deliberately a lower bound.
    stats.peakTemporaryBytes = std::max(stats.peakTemporaryBytes, transient);
    if (d.operands + d.stage > stats.peakWorkingSetBytes) {
        stats.peakWorkingSetBytes = d.operands + d.stage;
        stats.workingSetOperation = d.operation;
    }
}
} // namespace fideslib::memory

namespace fideslib {

MemoryStats CryptoContextImpl<DCRTPoly>::GetMemoryStats() const {
    if (!loaded || !diagnostics)
        throw std::logic_error("Memory diagnostics require a loaded single-GPU context");
    const auto& context = *std::any_cast<const FIDESlib::CKKS::Context&>(gpu);
    auto& state = *context.planner;
    std::lock_guard lock(state.mutex);
    state.checkOwner(memory_plans.get(), this);
    const auto device = diagnostics->device;
    const auto live = FIDESlib::GPUliveBytes(device);
    diagnostics->sample(diagnostics->stats.fixedBytes + live, "snapshot");
    MemoryStats result = diagnostics->stats;
    result.budgetBytes = vram_budget;
    result.safetyMarginBytes = vram_margin;
    result.allocatorLiveBytes = live;
    result.trackedBytes = result.fixedBytes + result.allocatorLiveBytes;
    result.budgetExcess = result.trackedBytes - std::min(result.trackedBytes, diagnostics->limit);
    FIDESlib::GPUslabBytes(device, result.slabReservedBytes, result.slabIdleBytes);
    for (const auto& poly : context.precom.auxPoly)
        result.auxiliaryPoolBytes += poly.limbBytes();

    auto& keys = result.rotationKeys;
    auto& boot = result.bootstrap;
    auto& pt = result.plaintexts;
    auto& ct = result.ciphertexts;
    keys.limitBytes = context.GetRotationKeyCache();
    boot.limitBytes = context.GetBootstrapCache();
    pt.limitBytes = GetPlaintextCache();
    ct.limitBytes = GetCiphertextCache();
    for (const auto& [hash, set] : context.precom.keys) {
        // Rotation caps apply separately to each key set.
        keys.residentBytes += set.resident_bytes;
        keys.budgetExcess += set.resident_bytes - std::min(set.resident_bytes, keys.limitBytes);
        for (const auto& [index, key] : set.rot_keys) {
            if (key.isResident()) {
                if (set.pinned.contains(index))
                    keys.pinnedBytes += key.limbBytes();
                if (set.pinned.contains(index) || !key.hasSnapshot())
                    keys.unevictableBytes += key.limbBytes();
            }
            const auto& rows = key.snapshot.rows;
            const size_t bytes = rows.rows() * rows.rowWords() * sizeof(uint64_t);
            keys.hostSnapshotBytes += bytes;
            if (rows.pinned())
                keys.pinnedHostBytes += bytes;
        }
    }
    for (const auto& [key, precomp] : context.precom.boot) {
        precomp.forEachBlock([&](const auto& block, const auto&) {
            if (block.resident) {
                boot.residentBytes += block.bytes;
                if (!block.hasSnapshot())
                    boot.unevictableBytes += block.bytes;
            }
            boot.hostSnapshotBytes += block.snapshot.hostBytes();
            if (block.snapshot.pinned())
                boot.pinnedHostBytes += block.snapshot.hostBytes();
        });
    }
    pt.residentBytes = plaintext_resident_bytes;
    for (auto handle : plaintext_pinned)
        if (auto it = plaintext_cache.find(handle); it != plaintext_cache.end())
            pt.pinnedBytes += it->second.bytes;
    pt.unevictableBytes = plaintext_cache_hold ? pt.residentBytes : pt.pinnedBytes;
    // Inspect the device objects directly. GetDeviceCiphertext would reload
    // an offloaded value and update the very LRU we are observing.
    for (const auto& [handle, object] : device_ciphertexts) {
        const auto& value = *std::static_pointer_cast<FIDESlib::CKKS::Ciphertext>(object);
        if (value.isOffloaded()) {
            ct.hostSnapshotBytes += 2ull * (value.getLevel() + 1) * context.N * sizeof(uint64_t);
            continue;
        }
        const auto bytes = value.limbBytes();
        ct.residentBytes += bytes;
        if (ciphertext_pinned.contains(handle))
            ct.pinnedBytes += bytes;
        if (ciphertext_pinned.contains(handle) || value.c0.isModUp() || value.c1.isModUp())
            ct.unevictableBytes += bytes;
    }
    if (memory_plans)
        memory::measureStaging(*memory_plans, result);
    if (state.active && state.active->transfers) {
        const auto staging = state.active->transfers->stagingBytes();
        result.stagingHostBytes += staging;
        result.pinnedHostBytes += staging;
    }
    for (auto* cache : { &keys, &boot, &pt, &ct }) {
        if (cache != &keys)
            cache->budgetExcess = cache->residentBytes - std::min(cache->residentBytes, cache->limitBytes);
        result.residentBytes += cache->residentBytes;
        result.hostSnapshotBytes += cache->hostSnapshotBytes;
        result.pinnedHostBytes += cache->pinnedHostBytes;
        result.h2dTransfers += cache->h2dTransfers;
        result.h2dBytes += cache->h2dBytes;
        result.d2hTransfers += cache->d2hTransfers;
        result.d2hBytes += cache->d2hBytes;
    }
    return result;
}
} // namespace fideslib
