#include <openfhe.h>
#undef duration
#include "fideslib.hpp"
#include "CudaUtils.cuh"
#include "Memory/OperandScope.hpp"
#include <gtest/gtest.h>
#include <filesystem>
#include <fstream>
#include <future>
#include <unistd.h>

namespace {
using namespace fideslib;

class MemoryPlannerGpu : public testing::Test {
  protected:
    CryptoContext<DCRTPoly> cc;
    Ciphertext<DCRTPoly> input;
    std::vector<Ciphertext<DCRTPoly>> expected;
    size_t bytes = 0;

    void SetUp() override {
        CCParams<CryptoContextCKKSRNS> params;
        params.SetMultiplicativeDepth(4);
        params.SetScalingModSize(50);
        params.SetBatchSize(16);
        params.SetSecurityLevel(HEStd_NotSet);
        params.SetRingDim(4096);
        cc = GenCryptoContext(params);
        for (auto feature : { PKE, KEYSWITCH, LEVELEDSHE })
            cc->Enable(feature);
        auto keys = cc->KeyGen();
        cc->EvalRotateKeyGen(keys.secretKey, { 1, 2, 3, 4, 5 });
        auto pt = cc->MakeCKKSPackedPlaintext(std::vector<double>{ 1, 2, 3, 4 });
        input = cc->Encrypt(keys.publicKey, pt);
        for (int i = 1; i <= 5; ++i)
            expected.push_back(cc->EvalRotate(input, i));
        EXPECT_THROW(cc->EnableMemoryPlanner(), std::logic_error);
        cc->SetDevices({ 0 });
        cc->SetRotationKeyCache(0);
        cc->LoadContext(keys.publicKey);
        cc->EvalRotate(input, 1);
        bytes = cc->GetRotationKeyCacheResidentBytes();
        ASSERT_GT(bytes, 0u);
        cc->OffloadRotationKeys();
        cc->SetRotationKeyCache(3 * bytes);
        cc->EnableMemoryPlanner();
    }

    void run(const std::vector<int>& steps) {
        auto scope = cc->Execution("train");
        for (int i : steps) {
            auto result = cc->EvalRotate(input, i);
            EXPECT_EQ(expected.at(i - 1)->GetElements(), result->GetElements());
        }
        scope.Finish();
    }
};

TEST_F(MemoryPlannerGpu, StatsWithoutPlannerPreserveResidencyAndReset) {
    cc->DisableMemoryPlanner();
    cc->ResetMemoryStats();
    const auto base = cc->GetMemoryStats();
    EXPECT_EQ(base.h2dTransfers + base.d2hTransfers, 0u);
    EXPECT_EQ(base.rotationKeys.hostSnapshotBytes, 5 * bytes);
    EXPECT_EQ(base.rotationKeys.residentBytes, 0u);
    EXPECT_EQ(base.trackedBytes, base.allocatorLiveBytes + base.fixedBytes);
    EXPECT_EQ(base.allocatorLiveBytes, FIDESlib::GPUliveBytes(0));
    EXPECT_EQ(base.peakTrackedBytes, base.trackedBytes);
    EXPECT_LE(base.slabIdleBytes, base.slabReservedBytes);
    EXPECT_LE(base.pinnedHostBytes, base.hostSnapshotBytes);

    const auto original = input->GetElements();
    input->Offload();
    input->Offload();
    auto parked = cc->GetMemoryStats();
    EXPECT_TRUE(input->IsOffloaded());
    EXPECT_EQ(parked.ciphertexts.residentBytes, 0u);
    EXPECT_EQ(parked.d2hTransfers, 1u);
    EXPECT_EQ(parked.d2hBytes, parked.ciphertexts.hostSnapshotBytes);
    EXPECT_GT(parked.d2hBytes, 0u);
    EXPECT_LT(parked.d2hBytes, base.ciphertexts.residentBytes);
    input->Reload();
    input->Reload();
    auto restored = cc->GetMemoryStats();
    EXPECT_EQ(restored.ciphertexts.hostSnapshotBytes, 0u);
    EXPECT_EQ(restored.h2dTransfers, 1u);
    EXPECT_EQ(restored.h2dBytes, parked.d2hBytes);
    EXPECT_EQ(input->GetElements(), original);

    cc->SetRotationKeyCache(2 * bytes);
    cc->EvalRotate(input, 1);
    cc->EvalRotate(input, 2);
    cc->EvalRotate(input, 1);
    auto before = cc->GetMemoryStats();
    EXPECT_EQ(before.rotationKeys.h2dTransfers, 2u);
    EXPECT_EQ(before.rotationKeys.h2dBytes, 2 * bytes);
    EXPECT_EQ(before.rotationKeys.residentBytes, 2 * bytes);
    EXPECT_EQ(before.rotationKeys.limitBytes, 2 * bytes);
    cc->ResetMemoryStats();
    EXPECT_EQ(cc->GetMemoryStats().rotationKeys.h2dBytes, 0u);
    EXPECT_EQ(cc->GetMemoryStats().rotationKeys.residentBytes, 2 * bytes);
    cc->EvalRotate(input, 3);
    EXPECT_FALSE(cc->IsRotationKeyResident(2));
    EXPECT_EQ(cc->GetMemoryStats().rotationKeys.h2dTransfers, 1u);
    EXPECT_EQ(before.rotationKeys.h2dTransfers, 2u);
}

TEST_F(MemoryPlannerGpu, StatsAttributeWorkingSetAndBudgetPressure) {
    cc->DisableMemoryPlanner();
    cc->SetRotationKeyCache(bytes);
    cc->SetVRAMBudget(4096, 4096);
    cc->ResetMemoryStats();
    auto group = cc->EvalFastRotation(input, { 1, 2, 1, 3 }, cc->GetCyclotomicOrder(), nullptr);
    const auto stats = cc->GetMemoryStats();
    EXPECT_EQ(stats.rotationKeys.residentBytes, 3 * bytes);
    EXPECT_EQ(stats.rotationKeys.budgetExcess, 2 * bytes);
    EXPECT_EQ(stats.rotationKeys.h2dTransfers, 3u);
    EXPECT_EQ(stats.workingSetOperation, "EvalFastRotation");
    EXPECT_EQ(stats.peakWorkingSetBytes, stats.ciphertexts.residentBytes + 3 * bytes);
    EXPECT_EQ(stats.budgetExcess, stats.trackedBytes);
    EXPECT_EQ(stats.peakBudgetExcess, stats.peakTrackedBytes);
    EXPECT_EQ(stats.peakExcessOperation, "EvalFastRotation");
    EXPECT_EQ(stats.peakExcessFixedBytes, stats.fixedBytes);
    EXPECT_EQ(stats.peakBudgetExcess, stats.peakExcessFixedBytes + stats.peakExcessEntryBytes +
              stats.peakExcessGrowthBytes + stats.peakExcessTemporaryBytes);
    EXPECT_GT(stats.maxAdmissionShortfallBytes, 0u);
    EXPECT_EQ(stats.overBudgetOperations, 1u);
    cc->PinRotationKey(1);
    cc->PinCiphertext(input);
    auto pinned = cc->GetMemoryStats();
    EXPECT_EQ(pinned.rotationKeys.pinnedBytes, bytes);
    EXPECT_GT(pinned.ciphertexts.pinnedBytes, 0u);
    EXPECT_EQ(pinned.ciphertexts.unevictableBytes, pinned.ciphertexts.pinnedBytes);
    cc->SetVRAMBudget(SIZE_MAX);
    EXPECT_EQ(cc->GetMemoryStats().budgetExcess, 0u);
    EXPECT_GE(cc->GetMemoryStats().peakBudgetExcess, stats.peakBudgetExcess);
    cc->ResetMemoryStats();
    EXPECT_EQ(cc->GetMemoryStats().peakBudgetExcess, 0u);
}

TEST_F(MemoryPlannerGpu, StatsTransientPeakWithoutPlanner) {
    cc->DisableMemoryPlanner();
    const auto base = cc->GetMemoryStats().trackedBytes;
    constexpr int scratch = 1 << 20;
    cc->SetVRAMBudget(base + scratch / 2);
    cc->ResetMemoryStats();
    {
        memory::OperandScope call(*cc, "temporary");
        auto* p = FIDESlib::GPUmalloc(0, scratch, nullptr);
        FIDESlib::GPUfree(p, 0, scratch, nullptr);
    }
    const auto stats = cc->GetMemoryStats();
    EXPECT_EQ(stats.trackedBytes, base);
    EXPECT_EQ(stats.budgetExcess, 0u);
    EXPECT_EQ(stats.peakTemporaryBytes, scratch);
    EXPECT_EQ(stats.peakTrackedBytes, base + scratch);
    EXPECT_EQ(stats.peakBudgetExcess, scratch / 2);
    EXPECT_EQ(stats.peakExcessTemporaryBytes, scratch / 2);
    EXPECT_EQ(stats.peakExcessOperation, "temporary");
    EXPECT_EQ(stats.overBudgetOperations, 1u);
    size_t reserved = 0, idle = 0;
    for (const auto& bucket : FIDESlib::GPUmemoryPoolStats(0)) {
        reserved += bucket.reservedBytes;
        idle += bucket.freeChunks * bucket.chunkBytes;
    }
    EXPECT_EQ(stats.slabReservedBytes, reserved);
    EXPECT_EQ(stats.slabIdleBytes, idle);
}

TEST_F(MemoryPlannerGpu, StatsIncludeAsyncTrafficAndStaging) {
    auto other = input->Clone();
    cc->OffloadCiphertexts();
    cc->LoadCiphertext(other);
    cc->SetCiphertextCache(cc->GetCiphertextCacheResidentBytes());
    cc->EnableMemoryPlanner(PlannerMode::Prefetch);
    for (int pass = 0; pass < 2; ++pass) {
        cc->OffloadCiphertexts();
        cc->ResetMemoryStats();
        auto scope = cc->Execution("accounting");
        EXPECT_THROW(cc->ResetMemoryStats(), std::logic_error);
        if (pass) {
            auto live = cc->GetMemoryStats();
            EXPECT_GT(live.stagingHostBytes, 0u);
            EXPECT_GE(live.pinnedHostBytes, live.stagingHostBytes);
            EXPECT_EQ(live.ciphertexts.prefetches, 1u);
        }
        cc->EvalAddInPlace(input, 1.0);
        cc->EvalAddInPlace(other, 2.0);
        cc->EvalAddInPlace(input, 1.0);
        scope.Finish();
        auto stats = cc->GetMemoryStats();
        EXPECT_EQ(stats.ciphertexts.h2dTransfers, 3u);
        EXPECT_EQ(stats.ciphertexts.d2hTransfers, 2u);
        EXPECT_EQ(2 * stats.h2dBytes, 3 * stats.d2hBytes);
        EXPECT_EQ(stats.ciphertexts.prefetches, pass ? 3u : 0u);
        EXPECT_EQ(stats.ciphertexts.prefetches, cc->GetMemoryPlannerStats("accounting").last.ciphertextPrefetches);
        if (pass)
            EXPECT_EQ(stats.d2hBytes, cc->GetMemoryPlannerStats("accounting").last.downloadedBytes);
    }
    cc->DisableMemoryPlanner();
    EXPECT_EQ(cc->GetMemoryStats().stagingHostBytes, 0u);
}

TEST_F(MemoryPlannerGpu, ProfileAndReuseAcrossStreams) {
    cc->EnableMemoryPlanner(PlannerMode::Prefetch, { .profileWorkspace = true });
    cudaStream_t a, b;
    ASSERT_EQ(cudaStreamCreateWithFlags(&a, cudaStreamNonBlocking), cudaSuccess);
    ASSERT_EQ(cudaStreamCreateWithFlags(&b, cudaStreamNonBlocking), cudaSuccess);
    constexpr int n = 4096;
    const auto baseline = FIDESlib::GPUliveBytes(0);
    for (int pass = 0; pass < 3; ++pass) {
        auto scope = cc->Execution("scratch");
        auto* x = FIDESlib::GPUmalloc(0, n, a);
        auto* y = FIDESlib::GPUmalloc(0, n, b);
        ASSERT_NE(x, y);
        ASSERT_EQ(cudaMemsetAsync(x, 6, n, a), cudaSuccess);
        FIDESlib::GPUfree(x, 0, n, a);
        FIDESlib::GPUfree(y, 0, n, b);
        // Slab LIFO would pick y. The compiled first slot prefers x.
        auto* z = FIDESlib::GPUmalloc(0, n, b);
        if (pass && !FIDESlib::GPUmemoryPoolStats(0).empty())
            EXPECT_EQ(z, x);
        ASSERT_EQ(cudaMemsetAsync(z, 8, n, b), cudaSuccess);
        unsigned char value;
        ASSERT_EQ(cudaMemcpyAsync(&value, z, 1, cudaMemcpyDeviceToHost, b), cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(b), cudaSuccess);
        EXPECT_EQ(value, 8);
        FIDESlib::GPUfree(z, 0, n, b);
        scope.Finish();
        const auto stats = cc->GetMemoryPlannerStats("scratch");
        EXPECT_EQ(stats.peakWorkspaceBytes, 2 * n);
        EXPECT_EQ(stats.last.workspaceAllocations, 3u);
        EXPECT_EQ(stats.last.workspaceReuses, pass && !FIDESlib::GPUmemoryPoolStats(0).empty() ? 1u : 0u);
        EXPECT_EQ(FIDESlib::GPUliveBytes(0), baseline);
    }
    {
        auto scope = cc->Execution("scratch");
        auto* x = FIDESlib::GPUmalloc(0, n, a);
        auto* y = FIDESlib::GPUmalloc(0, n, b);
        auto* z = FIDESlib::GPUmalloc(0, n, b);
        EXPECT_NE(z, x);
        EXPECT_NE(z, y);
        FIDESlib::GPUfree(x, 0, n, a);
        FIDESlib::GPUfree(y, 0, n, b);
        FIDESlib::GPUfree(z, 0, n, b);
        scope.Finish();
        EXPECT_EQ(cc->GetMemoryPlannerStats("scratch").peakWorkspaceBytes, 3 * n);
    }
    ASSERT_EQ(cudaStreamDestroy(a), cudaSuccess);
    ASSERT_EQ(cudaStreamDestroy(b), cudaSuccess);
}

TEST_F(MemoryPlannerGpu, EvictBeforeWorkspaceAndReloadAfter) {
    cc->EnableMemoryPlanner(PlannerMode::Prefetch);
    cc->EvalRotate(input, 1);
    cc->SetVRAMBudget(1ull << 30);
    cc->Execution("baseline").Finish();
    const auto inputBytes = cc->GetCiphertextCacheResidentBytes();
    const auto base = cc->GetMemoryPlannerStats("baseline").unmanagedBytes;
    const int spike = 8 * 1024 * 1024;
    cc->SetVRAMBudget(base + spike + 123, 123);
    EXPECT_EQ(cc->GetVRAMSafetyMargin(), 123u);
    EXPECT_THROW(cc->SetVRAMBudget(0, 1), std::invalid_argument);
    for (int pass = 0; pass < 3; ++pass) {
        auto scope = cc->Execution("spike");
        EXPECT_THROW(cc->SetVRAMBudget(0), std::logic_error);
        cc->LoadCiphertext(input);
        EXPECT_EQ(cc->IsRotationKeyResident(1), pass == 0);
        auto* temporary = FIDESlib::GPUmalloc(0, spike, nullptr);
        FIDESlib::GPUfree(temporary, 0, spike, nullptr);
        cc->LoadCiphertext(input);
        EXPECT_TRUE(cc->IsRotationKeyResident(1));
        auto result = cc->EvalRotate(input, 1);
        EXPECT_EQ(expected[0]->GetElements(), result->GetElements());
        scope.Finish();
        auto stats = cc->GetMemoryPlannerStats("spike");
        EXPECT_EQ(stats.peakWorkspaceBytes, spike);
        EXPECT_EQ(stats.unmanagedBytes + inputBytes, base);
        EXPECT_EQ(stats.peakBudgetExcess, pass ? 0u : bytes);
        if (pass) {
            EXPECT_TRUE(stats.replayed) << stats.fallback;
            EXPECT_EQ(stats.last.globalEvictions, 1u) << stats.fallback;
            EXPECT_EQ(stats.last.rotationPrefetches, 1u) << stats.fallback;
            EXPECT_EQ(stats.last.loads, 0u);
        }
    }
    cc->SetVRAMBudget(0);
    cc->PinRotationKey(1);
    run({ 1, 2 });
    run({ 1, 2 });
    EXPECT_TRUE(cc->IsRotationKeyResident(1));
    EXPECT_GT(cc->GetMemoryPlannerStats("train").peakBudgetExcess, 0u);
    cc->PinRotationKey(1, false);
}

TEST_F(MemoryPlannerGpu, GlobalExchangesBetweenPlaintextAndCiphertext) {
    auto pt = cc->MakeCKKSPackedPlaintext(std::vector<double>{ 1, 2, 3, 4 });
    cc->LoadCiphertext(input);
    cc->LoadPlaintext(pt);
    const auto limit = std::max(cc->GetCiphertextCacheResidentBytes(), cc->GetPlaintextCacheResidentBytes());
    auto expectedResult = input->GetElements();
    cc->EnableMemoryPlanner(PlannerMode::Prefetch, { .profileWorkspace = true });
    cc->BindPlannerCiphertext("data", input);
    cc->BindPlannerPlaintext("bias", pt);
    cc->OffloadPlaintexts();
    cc->OffloadCiphertexts();
    cc->Execution("baseline").Finish();
    cc->SetVRAMBudget(cc->GetMemoryPlannerStats("baseline").unmanagedBytes + limit);
    for (int pass = 0; pass < 3; ++pass) {
        cc->OffloadPlaintexts();
        cc->OffloadCiphertexts();
        auto scope = cc->Execution("exchange");
        cc->LoadCiphertext(input);
        cc->LoadPlaintext(pt);
        cc->LoadCiphertext(input);
        scope.Finish();
        auto stats = cc->GetMemoryPlannerStats("exchange");
        EXPECT_EQ(stats.last.globalEvictions, 2u) << stats.fallback;
        EXPECT_EQ(stats.peakBudgetExcess, 0u);
        if (!pass) {
            EXPECT_EQ(stats.last.loads, 3u);
            EXPECT_EQ(stats.last.prefetches, 0u);
        } else {
            EXPECT_TRUE(stats.replayed) << stats.fallback;
            EXPECT_EQ(stats.last.asyncOffloads, 1u);
            EXPECT_EQ(stats.last.plaintextPrefetches, 1u);
            EXPECT_EQ(stats.last.ciphertextPrefetches, 2u);
        }
        EXPECT_EQ(expectedResult, input->GetElements());
    }
}

TEST_F(MemoryPlannerGpu, StandalonePositiveBudgetUsesLRU) {
    // Measure the fixed footprint once, then run all rotations without a planner.
    cc->SetRotationKeyCache(SIZE_MAX);
    cc->EnableMemoryPlanner(PlannerMode::Trace, { .profileWorkspace = true });
    cc->Execution("base").Finish();
    const auto base = cc->GetMemoryPlannerStats("base").unmanagedBytes;
    cc->DisableMemoryPlanner();
    cc->SetVRAMBudget(base + 2 * bytes + 4096, 4096);
    for (int i : { 1, 2, 1, 3 }) {
        auto result = cc->EvalRotate(input, i);
        EXPECT_EQ(expected[i - 1]->GetElements(), result->GetElements());
        EXPECT_LE(cc->GetRotationKeyCacheResidentBytes(), 2 * bytes);
    }
    EXPECT_EQ(cc->GetRotationKeyCacheResidentBytes(), 2 * bytes);
    EXPECT_TRUE(cc->IsRotationKeyResident(1));
    EXPECT_FALSE(cc->IsRotationKeyResident(2));
    EXPECT_TRUE(cc->IsRotationKeyResident(3));
}

TEST_F(MemoryPlannerGpu, StandaloneBudgetAndCacheLimitsCompose) {
    cc->DisableMemoryPlanner();
    cc->SetRotationKeyCache(SIZE_MAX);
    cc->SetVRAMBudget(0);
    for (int i : { 1, 2, 1, 3 }) {
        auto actual = cc->EvalRotate(input, i);
        EXPECT_EQ(actual->GetElements(), expected[i - 1]->GetElements());
        EXPECT_EQ(cc->GetRotationKeyCacheResidentBytes(), bytes);
        EXPECT_TRUE(cc->IsRotationKeyResident(i));
    }
    EXPECT_THROW(cc->BeginExecution("disabled"), std::logic_error);
    cc->SetVRAMBudget(1ull << 30);
    cc->SetRotationKeyCache(2 * bytes);
    for (int i : { 1, 2, 1, 3 })
        cc->EvalRotate(input, i);
    EXPECT_EQ(cc->GetRotationKeyCacheResidentBytes(), 2 * bytes);
    EXPECT_TRUE(cc->IsRotationKeyResident(1));
    EXPECT_FALSE(cc->IsRotationKeyResident(2));
    EXPECT_TRUE(cc->IsRotationKeyResident(3));

    // The margin consumes the entire global budget. Leave the local cap intact.
    cc->SetVRAMBudget(1ull << 30, 1ull << 30);
    cc->EvalRotate(input, 4);
    EXPECT_EQ(cc->GetRotationKeyCache(), 2 * bytes);
    EXPECT_EQ(cc->GetRotationKeyCacheResidentBytes(), bytes);
    cc->SetVRAMBudget(SIZE_MAX);
    cc->EvalRotate(input, 5);
    EXPECT_EQ(cc->GetRotationKeyCacheResidentBytes(), 2 * bytes);
}

TEST_F(MemoryPlannerGpu, StandaloneClonesEvictEarlierCopies) {
    cc->DisableMemoryPlanner();
    cc->SetVRAMBudget(0);
    const auto value = input->GetElements();
    auto first = input->Clone();
    auto second = input->Clone();
    EXPECT_FALSE(input->IsOffloaded());
    EXPECT_TRUE(first->IsOffloaded());
    EXPECT_FALSE(second->IsOffloaded());
    auto third = first->Clone();
    EXPECT_TRUE(second->IsOffloaded());
    EXPECT_EQ(third->GetElements(), value);
}

TEST_F(MemoryPlannerGpu, StandaloneProtectsActiveInputsAndRestoresMutableValues) {
    auto other = input->Clone();
    auto weight = cc->MakeCKKSPackedPlaintext(std::vector<double>{ 1, 2, 3, 4 });
    auto ref = cc->EvalAdd(other, 1.0)->GetElements();
    auto sum = cc->EvalAdd(input, other)->GetElements();
    cc->DisableMemoryPlanner();
    cc->SetVRAMBudget(0);
    cc->SetCiphertextCache(0);
    cc->OffloadCiphertexts();
    auto actual = cc->EvalAdd(input, other);
    EXPECT_EQ(actual->GetElements(), sum);
    EXPECT_FALSE(input->IsOffloaded());
    EXPECT_FALSE(other->IsOffloaded());
    cc->EvalAddInPlace(other, 1.0);
    EXPECT_TRUE(input->IsOffloaded());
    cc->LoadPlaintext(weight);
    EXPECT_TRUE(other->IsOffloaded());
    EXPECT_TRUE(weight->loaded);
    other->Reload();
    EXPECT_FALSE(weight->loaded);
    EXPECT_EQ(other->GetElements(), ref);
    cc->PinCiphertext(other);
    cc->LoadPlaintext(weight);
    EXPECT_FALSE(other->IsOffloaded());
    cc->PinCiphertext(other, false);
    cc->LoadCiphertext(input);
    EXPECT_TRUE(other->IsOffloaded());
    EXPECT_EQ(other->GetElements(), ref);
    EXPECT_TRUE(input->IsOffloaded());
}

TEST_F(MemoryPlannerGpu, StandaloneAndPlannedScopesAlternate) {
    cc->SetVRAMBudget(0);
    cc->EnableMemoryPlanner(PlannerMode::Prefetch);
    cc->EvalRotate(input, 1);
    cc->EvalRotate(input, 2);
    EXPECT_EQ(cc->GetRotationKeyCacheResidentBytes(), bytes);
    EXPECT_THROW((void)cc->GetMemoryPlannerStats("train"), std::out_of_range);
    EXPECT_THROW(cc->EvalRotate(input, 42), std::exception);
    cc->PinRotationKey(1);
    auto group = cc->EvalFastRotation(input, { 1, 2, 1, 3 }, cc->GetCyclotomicOrder(), nullptr);
    EXPECT_EQ(cc->GetRotationKeyCacheResidentBytes(), 3 * bytes);
    cc->EvalRotate(input, 4);
    EXPECT_EQ(cc->GetRotationKeyCacheResidentBytes(), 2 * bytes);
    EXPECT_TRUE(cc->IsRotationKeyResident(1));
    EXPECT_EQ(group[2]->GetElements(), expected[0]->GetElements());
    cc->PinRotationKey(1, false);
    run({ 1, 2 });
    run({ 1, 2 });
    auto stats = cc->GetMemoryPlannerStats("train");
    EXPECT_EQ(stats.executions, 2u);
    EXPECT_TRUE(stats.replayed);
    cc->EvalRotate(input, 3);
    EXPECT_EQ(cc->GetRotationKeyCacheResidentBytes(), bytes);
    EXPECT_EQ(cc->GetMemoryPlannerStats("train").executions, 2u);
    cc->DisableMemoryPlanner();
    cc->EvalRotate(input, 4);
    EXPECT_EQ(cc->GetRotationKeyCacheResidentBytes(), bytes);
}

TEST_F(MemoryPlannerGpu, RecordingUsesLRUWithOnlyAGlobalLimit) {
    cc->SetRotationKeyCache(SIZE_MAX);
    cc->EnableMemoryPlanner(PlannerMode::Prefetch, { .profileWorkspace = true });
    cc->Execution("base").Finish();
    const auto base = cc->GetMemoryPlannerStats("base").unmanagedBytes;
    cc->SetVRAMBudget(base + 2 * bytes + 4096, 4096);
    auto scope = cc->Execution("cold");
    for (auto index : { 1, 2, 1, 3, 1, 2 }) {
        auto result = cc->EvalRotate(input, index);
        EXPECT_EQ(expected[index - 1]->GetElements(), result->GetElements());
        EXPECT_LE(cc->GetRotationKeyCacheResidentBytes(), 2 * bytes);
        if (index == 3) {
            EXPECT_TRUE(cc->IsRotationKeyResident(1));
            EXPECT_FALSE(cc->IsRotationKeyResident(2));
        }
    }
    scope.Finish();
    const auto stats = cc->GetMemoryPlannerStats("cold");
    EXPECT_FALSE(stats.replayed);
    EXPECT_EQ(stats.last.prefetches, 0u);
    EXPECT_EQ(stats.last.loads, 4u);
    EXPECT_EQ(stats.last.globalEvictions, 2u);
    EXPECT_EQ(cc->GetRotationKeyCache(), SIZE_MAX);
}

TEST_F(MemoryPlannerGpu, RecordingReclaimsOutputsOnHitsAndProtectsCurrentOperands) {
    auto a = cc->MakeCKKSPackedPlaintext(std::vector<double>{ 1, 2, 3, 4 });
    auto b = cc->MakeCKKSPackedPlaintext(std::vector<double>{ 4, 3, 2, 1 });
    auto ref = cc->EvalMult(input, a)->GetElements();
    cc->OffloadPlaintexts();
    cc->SetVRAMBudget(0);
    cc->EnableMemoryPlanner(PlannerMode::Trace);
    auto scope = cc->Execution("outputs");
    auto first = cc->EvalMult(input, a);
    auto second = cc->EvalMult(input, b);
    EXPECT_TRUE(first->IsOffloaded());
    EXPECT_FALSE(input->IsOffloaded());
    EXPECT_FALSE(a->loaded);
    EXPECT_TRUE(b->loaded);
    auto third = cc->EvalAdd(input, 1.0);
    EXPECT_TRUE(second->IsOffloaded());
    EXPECT_FALSE(input->IsOffloaded());
    EXPECT_FALSE(third->IsOffloaded());
    scope.Finish();
    EXPECT_EQ(first->GetElements(), ref);

    // All inputs hit in both passes. A compiled plan has no load commands
    // here, but the unbound results still need ordinary demand eviction.
    cc->EnableMemoryPlanner(PlannerMode::Prefetch);
    for (int pass = 0; pass < 2; ++pass) {
        auto calls = cc->Execution("hits");
        auto x = cc->EvalAdd(input, 1.0);
        auto y = cc->EvalAdd(input, 2.0);
        EXPECT_TRUE(x->IsOffloaded());
        EXPECT_FALSE(y->IsOffloaded());
        calls.Finish();
        EXPECT_EQ(cc->GetMemoryPlannerStats("hits").replayed, pass != 0);
    }
}

TEST_F(MemoryPlannerGpu, RecordingUnboundOperandsAndFusedGroup) {
    cc->SetRotationKeyCache(SIZE_MAX);
    cc->EnableMemoryPlanner(PlannerMode::Prefetch);
    cc->SetVRAMBudget(0);
    auto weight = cc->MakeCKKSPackedPlaintext(std::vector<double>{ 1, 2, 3, 4 });
    auto original = input->GetElements();
    auto scope = cc->Execution("unbound");
    cc->LoadCiphertext(input);
    cc->LoadPlaintext(weight);
    EXPECT_TRUE(input->IsOffloaded());
    cc->LoadCiphertext(input);
    EXPECT_EQ(cc->GetPlaintextCacheResidentBytes(), 0u);
    EXPECT_EQ(input->GetElements(), original);
    auto results = cc->EvalFastRotation(input, { 1, 2, 1, 3 }, cc->GetCyclotomicOrder(), nullptr);
    EXPECT_EQ(cc->GetRotationKeyCacheResidentBytes(), 3 * bytes);
    const int indexes[] = { 0, 1, 0, 2 };
    for (size_t i = 0; i < results.size(); ++i)
        EXPECT_EQ(expected[indexes[i]]->GetElements(), results[i]->GetElements());
    auto tail = cc->EvalRotate(input, 4);
    EXPECT_EQ(cc->GetRotationKeyCacheResidentBytes(), bytes);
    EXPECT_EQ(tail->GetElements(), expected[3]->GetElements());
    scope.Finish();
    auto stats = cc->GetMemoryPlannerStats("unbound");
    EXPECT_GE(stats.last.globalEvictions, 5u);
    EXPECT_GT(stats.peakBudgetExcess, 0u);
}

TEST_F(MemoryPlannerGpu, DefaultModePrefetchesOnReplay) {
    run({ 1, 2 });
    EXPECT_EQ(cc->GetMemoryPlannerStats("train").effectiveMode, PlannerMode::Trace);
    cc->OffloadRotationKeys();
    run({ 1, 2 });
    const auto stats = cc->GetMemoryPlannerStats("train");
    EXPECT_EQ(stats.effectiveMode, PlannerMode::Prefetch) << stats.fallback;
    EXPECT_EQ(stats.last.rotationPrefetches, 2u);
    EXPECT_EQ(stats.last.loads, 0u);
}

TEST_F(MemoryPlannerGpu, ColdReplayUsesNineLoads) {
    const std::vector<int> cycle{ 1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 1, 2, 3, 4, 5 };
    cc->EnableMemoryPlanner(PlannerMode::Trace);
    run(cycle);
    auto first = cc->GetMemoryPlannerStats("train");
    EXPECT_EQ(first.last.loads, 15u);
    EXPECT_EQ(first.last.evictions, 12u);
    EXPECT_FALSE(first.replayed);
    const auto path = std::filesystem::temp_directory_path() / ("fides-plan-" + std::to_string(getpid()) + ".json");
    cc->ExportExecutionTrace("train", path.string());
    std::ifstream file(path);
    std::string json;
    std::getline(file, json);
    std::filesystem::remove(path);
    EXPECT_NE(json.find("\"schema\":1"), std::string::npos);
    EXPECT_NE(json.find("\"type\":\"evict\""), std::string::npos);

    cc->OffloadRotationKeys();
    cc->EnableMemoryPlanner(PlannerMode::NextUse);
    run(cycle);
    auto stats = cc->GetMemoryPlannerStats("train");
    EXPECT_TRUE(stats.replayed);
    EXPECT_EQ(stats.last.requests, 15u);
    EXPECT_EQ(stats.last.loads, 9u);
    EXPECT_EQ(stats.last.hits, 6u);
    EXPECT_EQ(stats.last.loadedBytes, 9 * bytes);
    EXPECT_EQ(stats.total.loads, 24u);
    EXPECT_EQ(cc->GetRotationKeyCacheResidentBytes(), 3 * bytes);
    cc->DisableMemoryPlanner();
    cc->OffloadRotationKeys();
    for (int i : { 1, 2, 3, 1, 4 })
        cc->EvalRotate(input, i);
    EXPECT_FALSE(cc->IsRotationKeyResident(2));
}

TEST_F(MemoryPlannerGpu, DivergenceAndAbort) {
    run({ 1, 2 });
    run({ 1 });
    run({ 1, 2, 3 });
    run({ 1, 4, 3 });
    run({ 1, 4, 3 });
    auto stats = cc->GetMemoryPlannerStats("train");
    EXPECT_EQ(stats.divergences, 3u);
    EXPECT_TRUE(stats.replayed);
    EXPECT_EQ(stats.generation, 4u);
    {
        auto scope = cc->Execution("train");
        cc->EvalRotate(input, 2);
        EXPECT_THROW(cc->BeginExecution("nested"), std::logic_error);
        EXPECT_THROW(cc->DisableMemoryPlanner(), std::logic_error);
        EXPECT_THROW(cc->ClearExecutionPlans(), std::logic_error);
        auto worker = std::async(std::launch::async, [&] { cc->OffloadRotationKeys(); });
        EXPECT_THROW(worker.get(), std::logic_error);
    }
    EXPECT_EQ(cc->GetMemoryPlannerStats("train").executions, stats.executions);
    run({ 1, 4, 3 });
    EXPECT_TRUE(cc->GetMemoryPlannerStats("train").replayed);
    cc->ClearExecutionPlans();
    run({});
    run({});
    EXPECT_TRUE(cc->GetMemoryPlannerStats("train").replayed);
}

TEST_F(MemoryPlannerGpu, ExplicitCommandsAndNamedPlans) {
    cc->EnableMemoryPlanner(PlannerMode::NextUse);
    auto stale = cc->Execution("discard");
    cc->AbortExecution();
    cc->BeginExecution("identity");
    EXPECT_THROW(stale.Finish(), std::logic_error);
    auto result = cc->EvalRotate(input, 0);
    cc->EndExecution();
    EXPECT_EQ(result->GetElements(), input->GetElements());
    EXPECT_EQ(cc->GetMemoryPlannerStats("identity").last.requests, 0u);
    EXPECT_THROW((void)cc->GetMemoryPlannerStats("discard"), std::out_of_range);

    run({ 1, 2, 1 });
    cc->SetRotationKeyCache(bytes);
    cc->OffloadRotationKeys();
    run({ 1, 2, 1 });
    EXPECT_TRUE(cc->GetMemoryPlannerStats("train").replayed);
    EXPECT_EQ(cc->GetMemoryPlannerStats("train").last.loads, 3u);
    for (int i = 0; i < 2; ++i) {
        cc->BeginExecution("eval");
        cc->EvalRotate(input, 1);
        cc->OffloadRotationKeys({ 1 });
        cc->EvalRotate(input, 1);
        cc->EndExecution();
        auto stats = cc->GetMemoryPlannerStats("eval");
        EXPECT_EQ(stats.last.loads, 1u);
        EXPECT_EQ(stats.last.evictions, 1u);
        EXPECT_EQ(stats.replayed, i == 1);
    }
    cc->BeginExecution("train");
    cc->PinRotationKey(1);
    cc->EndExecution();
    EXPECT_FALSE(cc->GetMemoryPlannerStats("train").complete);
    cc->PinRotationKey(1, false);
    run({ 1, 2, 1 });
    EXPECT_TRUE(cc->GetMemoryPlannerStats("train").replayed);
}

TEST_F(MemoryPlannerGpu, AsyncPlaintextsRebindAndEvict) {
    auto a = cc->MakeCKKSPackedPlaintext(std::vector<double>{ 1, 2, 3, 4 });
    auto b = cc->MakeCKKSPackedPlaintext(std::vector<double>{ 8, 7, 6, 5 });
    auto original = cc->EvalMult(input, a);
    auto replacement = cc->EvalMult(input, b);
    cc->OffloadPlaintexts();
    cc->LoadPlaintext(a);
    const auto size = cc->GetPlaintextCacheResidentBytes();
    cc->SetPlaintextCache(size);
    cc->EnableMemoryPlanner(PlannerMode::Prefetch);
    cc->BindPlannerPlaintext("weight", a);
    cc->BindPlannerPlaintext("bias", b);
    for (int pass = 0; pass < 3; ++pass) {
        cc->OffloadPlaintexts();
        auto scope = cc->Execution("weights");
        auto x = cc->EvalMult(input, a);
        auto y = cc->EvalMult(input, b);
        auto z = cc->EvalMult(input, a);
        scope.Finish();
        auto stats = cc->GetMemoryPlannerStats("weights");
        if (pass) {
            EXPECT_EQ(stats.last.plaintextPrefetches, 3u) << stats.fallback;
            EXPECT_EQ(stats.last.readerStreamWaits, 3u);
            EXPECT_EQ(stats.last.transferHostWaits, 0u);
            EXPECT_EQ(stats.last.loads, 0u);
        }
        EXPECT_EQ(stats.reusedTransferPlan, pass == 2);
        EXPECT_EQ(cc->GetPlaintextCacheResidentBytes(), size);
        EXPECT_EQ(x->GetElements(), original->GetElements());
        EXPECT_EQ(y->GetElements(), replacement->GetElements());
        EXPECT_EQ(z->GetElements(), original->GetElements());
    }
    auto c = cc->MakeCKKSPackedPlaintext(std::vector<double>{ 8, 7, 6, 5 });
    cc->OffloadPlaintexts();
    cc->BindPlannerPlaintext("weight", c);
    auto scope = cc->Execution("weights");
    auto changed = cc->EvalMult(input, c);
    cc->EvalMult(input, b);
    cc->EvalMult(input, c);
    scope.Finish();
    EXPECT_TRUE(cc->GetMemoryPlannerStats("weights").reusedTransferPlan);
    EXPECT_EQ(changed->GetElements(), replacement->GetElements());
}

TEST_F(MemoryPlannerGpu, AsyncCiphertextPreservesInPlaceWrites) {
    auto a = input->Clone();
    auto b = input->Clone();
    auto ref = input->Clone();
    cc->LoadCiphertext(a);
    cc->LoadCiphertext(b);
    cc->OffloadCiphertexts();
    a->Reload();
    const auto size = cc->GetCiphertextCacheResidentBytes();
    ASSERT_GT(size, 0u);
    cc->SetCiphertextCache(size);
    cc->EnableMemoryPlanner(PlannerMode::Prefetch);
    cc->BindPlannerCiphertext("left", a);
    cc->BindPlannerCiphertext("right", b);
    for (int pass = 0; pass < 3; ++pass) {
        cc->EvalAddInPlace(ref, 1.0);
        cc->OffloadCiphertexts();
        auto scope = cc->Execution("mutable");
        cc->EvalAddInPlace(a, 1.0);
        cc->EvalAddInPlace(b, 2.0);
        cc->LoadCiphertext(a);
        scope.Finish();
        const auto stats = cc->GetMemoryPlannerStats("mutable");
        if (pass) {
            EXPECT_EQ(stats.last.ciphertextPrefetches, 3u) << stats.fallback;
            EXPECT_EQ(stats.last.readerStreamWaits, 3u);
            EXPECT_EQ(stats.last.transferHostWaits, 0u);
            EXPECT_EQ(stats.last.asyncOffloads, 2u);
            EXPECT_GT(stats.last.downloadedBytes, 0u);
            EXPECT_EQ(stats.last.loads, 0u);
        }
        EXPECT_EQ(cc->GetCiphertextCacheResidentBytes(), size);
        EXPECT_TRUE(b->IsOffloaded());
        EXPECT_EQ(a->GetElements(), ref->GetElements());
    }
    auto right = input->Clone();
    for (int i = 0; i < 3; ++i)
        cc->EvalAddInPlace(right, 2.0);
    EXPECT_EQ(b->GetElements(), right->GetElements());
}

TEST_F(MemoryPlannerGpu, AsyncIntermediateUsesCurrentProducer) {
    auto other = input->Clone();
    cc->OffloadCiphertexts();
    cc->LoadCiphertext(other);
    const auto size = cc->GetCiphertextCacheResidentBytes();
    ASSERT_GT(size, 0u);
    cc->SetCiphertextCache(size);
    cc->EnableMemoryPlanner(PlannerMode::Prefetch, { .autoBindOperands = false });
    cc->BindPlannerCiphertext("other", other);
    for (int pass = 0; pass < 3; ++pass) {
        auto ref = cc->EvalAdd(input, double(pass + 1));
        cc->EvalAddInPlace(ref, 1.0);
        cc->EvalAddInPlace(ref, 1.0);
        cc->OffloadCiphertexts();
        auto scope = cc->Execution("hidden");
        auto mid = cc->EvalAdd(input, double(pass + 1));
        cc->BindPlannerIntermediate("mid", mid);
        EXPECT_THROW(cc->BindPlannerIntermediate("alias", mid), std::invalid_argument);
        cc->EvalAddInPlace(mid, 1.0);
        cc->EvalAddInPlace(other, 2.0);
        cc->EvalAddInPlace(mid, 1.0);
        scope.Finish();
        const auto stats = cc->GetMemoryPlannerStats("hidden");
        if (pass) {
            EXPECT_EQ(stats.last.ciphertextPrefetches, 2u) << stats.fallback;
            EXPECT_EQ(stats.last.asyncOffloads, 2u);
            EXPECT_EQ(stats.last.loads, 0u);
        }
        EXPECT_EQ(stats.reusedTransferPlan, pass == 2);
        EXPECT_EQ(mid->GetElements(), ref->GetElements());
    }
}

TEST_F(MemoryPlannerGpu, AutoInputsAndIntermediateWithoutBindings) {
    auto other = input->Clone();
    cc->OffloadCiphertexts();
    cc->LoadCiphertext(other);
    cc->SetCiphertextCache(cc->GetCiphertextCacheResidentBytes());
    cc->EnableMemoryPlanner(PlannerMode::Prefetch);
    for (int pass = 0; pass < 3; ++pass) {
        auto ref = cc->EvalAdd(input, double(pass + 1));
        cc->EvalAddInPlace(ref, 1.0);
        cc->EvalAddInPlace(ref, 1.0);
        auto limbs = ref->GetElements();
        cc->OffloadCiphertexts();
        auto scope = cc->Execution("auto");
        auto mid = cc->EvalAdd(input, double(pass + 1));
        cc->EvalAddInPlace(mid, 1.0);
        cc->EvalAddInPlace(other, 2.0);
        cc->EvalAddInPlace(mid, 1.0);
        scope.Finish();
        const auto stats = cc->GetMemoryPlannerStats("auto");
        if (pass) {
            EXPECT_TRUE(stats.replayed) << stats.fallback;
            EXPECT_EQ(stats.last.ciphertextPrefetches, 3u) << stats.fallback;
            EXPECT_EQ(stats.last.asyncOffloads, 2u);
            EXPECT_EQ(stats.last.loads, 0u);
        }
        EXPECT_EQ(stats.reusedTransferPlan, pass == 2);
        EXPECT_EQ(mid->GetElements(), limbs);
    }
}

TEST_F(MemoryPlannerGpu, AutomaticTemporariesExpireBetweenCalls) {
    cc->SetVRAMBudget(1ull << 30);
    cc->EnableMemoryPlanner(PlannerMode::Prefetch);
    auto ref = cc->EvalAdd(input, 1.0);
    cc->EvalAddInPlace(ref, 1.0);
    const auto reference = cc->EvalAdd(ref, 1.0)->GetElements();
    for (int pass = 0; pass < 3; ++pass) {
        cc->ResetMemoryStats();
        auto scope = cc->Execution("lifetime");
        auto mid = cc->EvalAdd(input, 1.0);
        std::weak_ptr<CiphertextImpl<DCRTPoly>> observer = mid;
        auto alias = mid;
        cc->EvalAddInPlace(mid, 1.0);
        mid.reset();
        cc->EvalAdd(input, 2.0);
        ASSERT_FALSE(observer.expired());
        auto result = cc->EvalAdd(alias, 1.0);
        alias.reset();
        cc->EvalAdd(input, 4.0);
        EXPECT_TRUE(observer.expired());
        scope.Finish();
        EXPECT_EQ(result->GetElements(), reference);
        const auto stats = cc->GetMemoryPlannerStats("lifetime");
        EXPECT_EQ(stats.replayed, pass > 0) << stats.fallback;
        EXPECT_EQ(stats.divergences, 0u);
        EXPECT_EQ(cc->GetMemoryStats().ciphertexts.d2hTransfers, 0u);
    }
}

TEST_F(MemoryPlannerGpu, RetainedIntermediateChangesLifetimeOnReplay) {
    cc->EnableMemoryPlanner(PlannerMode::Prefetch);
    auto expected = cc->EvalAdd(input, 4.0)->GetElements();
    for (int pass = 0; pass < 3; ++pass) {
        auto scope = cc->Execution("retain");
        auto mid = cc->EvalAdd(input, 1.0);
        cc->EvalAddInPlace(mid, 1.0);
        if (!pass)
            mid.reset();
        cc->EvalAdd(input, 3.0);
        if (pass)
            cc->EvalAddInPlace(mid, 2.0);
        scope.Finish();
        if (pass) {
            EXPECT_EQ(mid->GetElements(), expected);
            auto stats = cc->GetMemoryPlannerStats("retain");
            EXPECT_EQ(stats.divergences, 1u);
            EXPECT_EQ(stats.replayed, pass == 2) << stats.fallback;
        }
    }
}

TEST_F(MemoryPlannerGpu, AutoStableAndReplacedInputsWithWorkspace) {
    auto weight = cc->MakeCKKSPackedPlaintext(std::vector<double>{ 1, 2, 3, 4 });
    cc->SetVRAMBudget(1ull << 30);
    cc->EnableMemoryPlanner(PlannerMode::Prefetch);
    for (int pass = 0; pass < 4; ++pass) {
        auto fresh = expected.at(pass)->Clone();
        auto reference = cc->EvalRotate(cc->EvalMult(expected.at(pass), weight), 1)->GetElements();
        cc->OffloadPlaintexts();
        cc->OffloadRotationKeys();
        auto scope = cc->Execution("dynamic");
        auto mid = cc->EvalMult(fresh, weight);
        auto result = cc->EvalRotate(mid, 1);
        scope.Finish();
        const auto stats = cc->GetMemoryPlannerStats("dynamic");
        if (pass) {
            EXPECT_TRUE(stats.replayed) << stats.fallback;
            EXPECT_EQ(stats.last.plaintextPrefetches, 1u) << stats.fallback;
            EXPECT_EQ(stats.last.rotationPrefetches, 1u);
            EXPECT_EQ(stats.last.loads, 1u); // replacement input first seen at EvalMult
        }
        EXPECT_EQ(result->GetElements(), reference);
    }
}

TEST_F(MemoryPlannerGpu, AutoMultipleOutputsAndDivergence) {
    cc->EnableMemoryPlanner(PlannerMode::Prefetch);
    cc->SetVRAMBudget(1ull << 30);
    auto a = cc->MakeCKKSPackedPlaintext(std::vector<double>{ 1, 2, 3, 4 });
    auto b = cc->MakeCKKSPackedPlaintext(std::vector<double>{ 4, 3, 2, 1 });
    for (int pass = 0; pass < 4; ++pass) {
        auto weight = pass ? b : a;
        auto ref = cc->EvalMult(expected[1], weight)->GetElements();
        cc->OffloadPlaintexts();
        cc->OffloadCiphertexts();
        auto scope = cc->Execution("multiple");
        auto group = cc->EvalFastRotation(input, { 1, 2 }, cc->GetCyclotomicOrder(), nullptr);
        auto result = cc->EvalMult(group.at(1), weight);
        cc->EvalAddInPlace(group.at(0), 1.0);
        scope.Finish();
        auto stats = cc->GetMemoryPlannerStats("multiple");
        EXPECT_TRUE(stats.complete);
        EXPECT_EQ(stats.replayed, pass >= 2) << stats.fallback;
        EXPECT_EQ(result->GetElements(), ref);
        if (pass >= 2) {
            // After a replacement, confirm the new input once before speculating again.
            EXPECT_EQ(stats.last.plaintextPrefetches, pass == 3 ? 1u : 0u);
            EXPECT_EQ(stats.last.ciphertextPrefetches, 1u);
        }
    }
}

TEST_F(MemoryPlannerGpu, AsyncOperandLimitsAndBindings) {
    auto pt = cc->MakeCKKSPackedPlaintext(std::vector<double>{ 1, 2, 3, 4 });
    auto ref = cc->EvalMult(input, pt);
    cc->EnableMemoryPlanner(PlannerMode::Prefetch, { .maxPinnedBytes = 0 });
    cc->BindPlannerPlaintext("weight", pt);
    cc->BindPlannerCiphertext("input", input);
    EXPECT_THROW(cc->BindPlannerCiphertext("alias", input), std::invalid_argument);
    for (int pass = 0; pass < 3; ++pass) {
        if (pass == 2)
            cc->EnableMemoryPlanner(PlannerMode::Prefetch, { .plaintexts = false, .ciphertexts = false });
        cc->OffloadPlaintexts();
        cc->OffloadCiphertexts();
        auto scope = cc->Execution("limits");
        EXPECT_THROW(cc->UnbindPlannerOperand("input"), std::logic_error);
        auto actual = cc->EvalMult(input, pt);
        scope.Finish();
        const auto stats = cc->GetMemoryPlannerStats("limits");
        EXPECT_EQ(stats.last.prefetches, 0u);
        EXPECT_EQ(stats.last.loads, 2u);
        EXPECT_EQ(actual->GetElements(), ref->GetElements());
    }
    cc->UnbindPlannerOperand("input");
    cc->UnbindPlannerOperand("weight");
}

TEST_F(MemoryPlannerGpu, AsyncOperandFallbackIsLocal) {
    cc->SetGPUPlaintextEncoding(true);
    auto weight = cc->MakeCKKSPackedPlaintext(std::vector<double>{ 1, 2, 3, 4 });
    auto ref = cc->EvalMult(input, weight);
    cc->EnableMemoryPlanner(PlannerMode::Prefetch, { .maxPinnedBytes = 0 });
    cc->BindPlannerPlaintext("weight", weight);
    for (int pass = 0; pass < 3; ++pass) {
        if (pass == 2)
            cc->EnableMemoryPlanner(PlannerMode::Prefetch);
        cc->OffloadRotationKeys();
        cc->OffloadPlaintexts();
        auto scope = cc->Execution("local");
        auto x = cc->EvalMult(input, weight);
        auto y = cc->EvalRotate(input, 1);
        scope.Finish();
        auto stats = cc->GetMemoryPlannerStats("local");
        EXPECT_EQ(stats.last.plaintextPrefetches, pass == 2 ? 1u : 0u) << stats.fallback;
        EXPECT_EQ(stats.last.rotationPrefetches, pass ? 1u : 0u);
        EXPECT_EQ(x->GetElements(), ref->GetElements());
        EXPECT_EQ(y->GetElements(), expected[0]->GetElements());
    }
}

TEST_F(MemoryPlannerGpu, AsyncStagingReuseWithInPlaceWrites) {
    auto a = input->Clone();
    auto b = input->Clone();
    auto reference = input->Clone();
    cc->OffloadCiphertexts();
    cc->LoadCiphertext(a);
    const auto size = cc->GetCiphertextCacheResidentBytes();
    ASSERT_GT(size, 0u);
    cc->SetCiphertextCache(size);
    // One resident ciphertext including workspace, two pinned payloads.
    cc->EnableMemoryPlanner(PlannerMode::Prefetch, { .maxPinnedBytes = size });
    cc->BindPlannerCiphertext("a", a);
    cc->BindPlannerCiphertext("b", b);
    for (int pass = 0; pass < 3; ++pass) {
        cc->OffloadCiphertexts();
        auto scope = cc->Execution("ping-pong");
        for (int repeat = 0; repeat < 8; ++repeat) {
            cc->EvalAddInPlace(a, 1.0);
            cc->EvalAddInPlace(b, 1.0);
        }
        scope.Finish();
        const auto stats = cc->GetMemoryPlannerStats("ping-pong");
        if (pass) {
            EXPECT_EQ(stats.last.ciphertextPrefetches, 16u) << stats.fallback;
            EXPECT_EQ(stats.last.asyncOffloads, 15u);
            EXPECT_EQ(stats.last.readerStreamWaits, 16u);
            EXPECT_EQ(stats.total.readerStreamWaits, pass * 16u);
            EXPECT_EQ(stats.last.transferHostWaits, 0u);
        }
        for (int repeat = 0; repeat < 8; ++repeat)
            cc->EvalAddInPlace(reference, 1.0);
        EXPECT_EQ(reference->GetElements(), a->GetElements());
        EXPECT_EQ(reference->GetElements(), b->GetElements());
    }
}

TEST_F(MemoryPlannerGpu, AsyncWarmKeyEvictionUsesDeviceFences) {
    cc->SetRotationKeyCache(bytes);
    cc->EnableMemoryPlanner(PlannerMode::Prefetch);
    run({ 1, 2 });
    ASSERT_TRUE(cc->IsRotationKeyResident(2));
    run({ 1, 2 });
    auto stats = cc->GetMemoryPlannerStats("train");
    EXPECT_EQ(stats.last.rotationPrefetches, 2u);
    EXPECT_EQ(stats.last.evictions, 2u);
    EXPECT_EQ(stats.last.synchronizedEvictions, 0u);
    EXPECT_EQ(stats.last.transferHostWaits, 0u);
}

TEST_F(MemoryPlannerGpu, AsyncFreshHostInputs) {
    cc->EnableMemoryPlanner(PlannerMode::Prefetch);
    for (int pass = 0; pass < 3; ++pass) {
        // The reference rotations were computed before loading the context.
        auto fresh = expected.at(pass)->Clone();
        ASSERT_FALSE(fresh->loaded);
        cc->BindPlannerCiphertext("batch", fresh);
        auto scope = cc->Execution("host");
        auto actual = cc->EvalAdd(fresh, 1.0);
        scope.Finish();
        auto ref = cc->EvalAdd(expected.at(pass), 1.0);
        EXPECT_EQ(actual->GetElements(), ref->GetElements());
        auto stats = cc->GetMemoryPlannerStats("host");
        EXPECT_EQ(stats.last.ciphertextPrefetches, pass ? 1u : 0u) << stats.fallback;
        EXPECT_EQ(stats.reusedTransferPlan, pass == 2);
    }
}

TEST_F(MemoryPlannerGpu, AsyncMixedRolesAndAbort) {
    auto pt = cc->MakeCKKSPackedPlaintext(std::vector<double>{ 3, 2, 1, 4 });
    auto ref = cc->EvalRotate(cc->EvalMult(input, pt), 1);
    cc->EnableMemoryPlanner(PlannerMode::Prefetch);
    cc->BindPlannerPlaintext("weight", pt);
    cc->BindPlannerCiphertext("input", input);
    for (int pass = 0; pass < 3; ++pass) {
        cc->OffloadPlaintexts();
        cc->OffloadRotationKeys();
        cc->OffloadCiphertexts();
        auto scope = cc->Execution("mixed");
        if (pass == 1)
            continue;
        auto y = cc->EvalRotate(cc->EvalMult(input, pt), 1);
        scope.Finish();
        const auto stats = cc->GetMemoryPlannerStats("mixed");
        if (pass) {
            EXPECT_EQ(stats.last.plaintextPrefetches, 1u) << stats.fallback;
            EXPECT_EQ(stats.last.ciphertextPrefetches, 1u);
            EXPECT_EQ(stats.last.rotationPrefetches, 1u);
            EXPECT_EQ(stats.last.loads, 0u);
        }
        EXPECT_EQ(y->GetElements(), ref->GetElements());
    }
}

TEST_F(MemoryPlannerGpu, AsyncColdAndWarmReplays) {
    const std::vector<int> cycle{ 1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 1, 2, 3, 4, 5 };
    cc->EnableMemoryPlanner(PlannerMode::Prefetch, { .lookahead = 3, .maxInFlightBytes = 3 * bytes });
    run(cycle);
    for (int pass = 0; pass < 6; ++pass) {
        if (pass % 2 == 0)
            cc->OffloadRotationKeys();
        auto scope = cc->Execution("train");
        EXPECT_LE(cc->GetRotationKeyCacheInFlightBytes(), 3 * bytes);
        std::vector<Ciphertext<DCRTPoly>> outputs;
        for (auto index : cycle) {
            outputs.push_back(cc->EvalRotate(input, index));
            EXPECT_LE(cc->GetRotationKeyCacheResidentBytes(), 3 * bytes);
        }
        scope.Finish();
        auto stats = cc->GetMemoryPlannerStats("train");
        ASSERT_EQ(stats.effectiveMode, PlannerMode::Prefetch) << stats.fallback;
        EXPECT_TRUE(stats.replayed);
        EXPECT_EQ(stats.last.requests, cycle.size());
        EXPECT_EQ(stats.last.requests, stats.last.hits + stats.last.pendingRequests + stats.last.loads);
        EXPECT_EQ(stats.last.prefetches, stats.last.readyPrefetches + stats.last.latePrefetches);
        EXPECT_EQ(stats.last.unusedBytes, 0u);
        EXPECT_EQ(cc->GetRotationKeyCacheInFlightBytes(), 0u);
        EXPECT_LE(stats.peakInFlightBytes, 3 * bytes);
        if (pass % 2 == 0) {
            EXPECT_GT(stats.last.prefetches, 0u);
            EXPECT_EQ(stats.last.loadedBytes, 9 * bytes);
        }
        for (size_t i = 0; i < cycle.size(); ++i)
            EXPECT_EQ(expected.at(cycle[i] - 1)->GetElements(), outputs[i]->GetElements());
    }
}

TEST_F(MemoryPlannerGpu, AsyncCompiledIntervalsAndReuse) {
    const std::vector<int> sequence{ 1, 2, 3, 4, 2, 3, 5 };
    cc->EnableMemoryPlanner(PlannerMode::Prefetch);
    run(sequence);
    for (int pass = 0; pass < 2; ++pass) {
        cc->OffloadRotationKeys();
        auto scope = cc->Execution("train");
        std::vector<Ciphertext<DCRTPoly>> outputs;
        auto checkState = [&](unsigned mask) {
            for (int i = 1; i <= 5; ++i)
                EXPECT_EQ(cc->IsRotationKeyResident(i), bool(mask & (1u << (i - 1))));
            EXPECT_EQ(cc->GetRotationKeyCacheResidentBytes(), 3 * bytes);
        };
        checkState(0b00111); // A B C at entry
        for (size_t i = 0; i < sequence.size(); ++i) {
            outputs.push_back(cc->EvalRotate(input, sequence[i]));
            checkState(i < 3 ? 0b01110 : 0b10110); // D replaces A, then E replaces D
        }
        scope.Finish();
        auto stats = cc->GetMemoryPlannerStats("train");
        EXPECT_EQ(stats.reusedTransferPlan, pass == 1);
        EXPECT_EQ(stats.last.prefetches, 5u);
        EXPECT_EQ(stats.last.evictions, 2u);
        EXPECT_EQ(stats.last.loads, 0u);
        EXPECT_EQ(stats.last.loadedBytes, 5 * bytes);
        for (size_t i = 0; i < outputs.size(); ++i)
            EXPECT_EQ(expected[sequence[i] - 1]->GetElements(), outputs[i]->GetElements());
    }
    const auto path = std::filesystem::temp_directory_path() / ("fides-transfers-" + std::to_string(getpid()) + ".json");
    cc->ExportExecutionTrace("train", path.string());
    std::ifstream file(path);
    std::string json;
    std::getline(file, json);
    std::filesystem::remove(path);
    EXPECT_NE(json.find("\"after_steps\":1,\"use_step\":4"), std::string::npos);
    EXPECT_NE(json.find("\"after_steps\":4,\"use_step\":7"), std::string::npos);

    // Recompile the same demand sequence against a warm cache, then a smaller budget.
    run(sequence);
    EXPECT_FALSE(cc->GetMemoryPlannerStats("train").reusedTransferPlan);
    cc->OffloadRotationKeys();
    cc->SetRotationKeyCache(2 * bytes);
    run(sequence);
    EXPECT_FALSE(cc->GetMemoryPlannerStats("train").reusedTransferPlan);
    EXPECT_LE(cc->GetRotationKeyCacheResidentBytes(), 2 * bytes);
}

TEST_F(MemoryPlannerGpu, AsyncDecisionsFollowGraphMarkers) {
    const std::vector<int> cycle{ 1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 1, 2, 3, 4, 5 };
    cc->EnableMemoryPlanner(PlannerMode::Prefetch, { .lookahead = 3, .maxInFlightBytes = 2 * bytes });
    run(cycle);

    auto replay = [&](bool synchronize) {
        cc->OffloadRotationKeys();
        auto scope = cc->Execution("train");
        std::vector<unsigned> states;
        auto observe = [&] {
            if (synchronize)
                cc->Synchronize();
            unsigned mask = 0;
            for (int i = 1; i <= 5; ++i)
                if (cc->IsRotationKeyResident(i))
                    mask |= 1u << (i - 1);
            states.push_back(mask);
            EXPECT_LE(cc->GetRotationKeyCacheInFlightBytes(), 2 * bytes);
        };
        observe();
        std::vector<Ciphertext<DCRTPoly>> outputs;
        for (auto index : cycle) {
            outputs.push_back(cc->EvalRotate(input, index));
            observe();
        }
        scope.Finish();
        auto stats = cc->GetMemoryPlannerStats("train");
        EXPECT_EQ(stats.peakInFlightBytes, 2 * bytes);
        EXPECT_EQ(stats.last.loadedBytes, 9 * bytes);
        EXPECT_EQ(stats.last.evictions, 6u);
        EXPECT_EQ(states[0], 0b00011u);
        EXPECT_EQ(states[1], 0b00111u);
        for (size_t i = 0; i < cycle.size(); ++i)
            EXPECT_EQ(expected[cycle[i] - 1]->GetElements(), outputs[i]->GetElements());
        return std::make_tuple(states, stats.last.prefetches, stats.last.loads, stats.last.budgetSkips);
    };
    const auto normal = replay(false);
    EXPECT_EQ(replay(true), normal);
}

TEST_F(MemoryPlannerGpu, AsyncAbortDivergenceAndLimits) {
    cc->EnableMemoryPlanner(PlannerMode::Prefetch, { .lookahead = 3, .maxInFlightBytes = bytes });
    run({ 1, 2, 3 });
    cc->OffloadRotationKeys();
    {
        auto scope = cc->Execution("train");
        EXPECT_TRUE(cc->IsRotationKeyResident(1));
        EXPECT_LE(cc->GetRotationKeyCacheInFlightBytes(), bytes);
        cc->OffloadRotationKeys();
    }
    EXPECT_EQ(cc->GetRotationKeyCacheInFlightBytes(), 0u);
    EXPECT_EQ(cc->GetMemoryPlannerStats("train").executions, 1u);
    run({ 5 });
    auto stats = cc->GetMemoryPlannerStats("train");
    EXPECT_EQ(stats.divergences, 1u);
    EXPECT_GT(stats.last.unusedBytes, 0u);
    EXPECT_LE(stats.peakInFlightBytes, bytes);
    cc->OffloadRotationKeys();
    cc->EnableMemoryPlanner(PlannerMode::Prefetch, { .lookahead = 0 });
    run({ 5 });
    stats = cc->GetMemoryPlannerStats("train");
    EXPECT_EQ(stats.effectiveMode, PlannerMode::NextUse);
    EXPECT_FALSE(stats.fallback.empty());
    EXPECT_EQ(stats.last.prefetches, 0u);
    cc->EnableMemoryPlanner(PlannerMode::Prefetch);
    cc->SetRotationKeyCache(bytes - 1);
    cc->OffloadRotationKeys();
    run({ 5 });
    stats = cc->GetMemoryPlannerStats("train");
    EXPECT_EQ(stats.last.prefetches, 0u);
    EXPECT_GT(stats.last.budgetSkips, 0u);
    EXPECT_EQ(stats.last.loads, 1u);
}

TEST_F(MemoryPlannerGpu, AsyncTrimAndBudgetChange) {
    cc->EnableMemoryPlanner(PlannerMode::Prefetch, { .lookahead = 3 });
    run({ 1, 2, 3 });
    cc->OffloadRotationKeys();
    cc->BeginExecution("train");
    EXPECT_EQ(cc->GetRotationKeyCacheResidentBytes(), 3 * bytes);
    cc->TrimGPUMemoryPool();
    cc->SetRotationKeyCache(0);
    EXPECT_EQ(cc->GetRotationKeyCacheInFlightBytes(), 0u);
    EXPECT_EQ(cc->GetRotationKeyCacheResidentBytes(), 0u);
    auto result = cc->EvalRotate(input, 1);
    cc->EndExecution();
    EXPECT_FALSE(cc->GetMemoryPlannerStats("train").complete);
    EXPECT_EQ(expected[0]->GetElements(), result->GetElements());
    cc->SetRotationKeyCache(3 * bytes);
    run({ 1, 2, 3 });
    EXPECT_TRUE(cc->GetMemoryPlannerStats("train").replayed);
}

TEST_F(MemoryPlannerGpu, AsyncFusedGroup) {
    cc->EnableMemoryPlanner(PlannerMode::Prefetch);
    for (int pass = 0; pass < 3; ++pass) {
        cc->OffloadRotationKeys();
        auto scope = cc->Execution("fused");
        auto outputs = cc->EvalFastRotation(input, { 1, 2, 1, 3 }, cc->GetCyclotomicOrder(), nullptr);
        auto tail = cc->EvalRotate(input, 4);
        scope.Finish();
        if (pass)
            EXPECT_GE(cc->GetMemoryPlannerStats("fused").last.prefetches, 3u);
        const int indexes[] = { 0, 1, 0, 2 };
        for (size_t i = 0; i < 4; ++i)
            EXPECT_EQ(expected[indexes[i]]->GetElements(), outputs[i]->GetElements());
        EXPECT_EQ(expected[3]->GetElements(), tail->GetElements());
    }
}

TEST_F(MemoryPlannerGpu, GroupsAndPins) {
    cc->SetRotationKeyCache(0);
    cc->PinRotationKey(1);
    for (int i = 0; i < 2; ++i) {
        auto scope = cc->Execution("group");
        auto results = cc->EvalFastRotation(input, { 0, 1, 2, 1, 3 }, cc->GetCyclotomicOrder(), nullptr);
        scope.Finish();
        EXPECT_EQ(results[0]->GetElements(), input->GetElements());
        EXPECT_EQ(results[1]->GetElements(), expected[0]->GetElements());
        EXPECT_EQ(results[2]->GetElements(), expected[1]->GetElements());
        EXPECT_EQ(results[3]->GetElements(), expected[0]->GetElements());
        EXPECT_EQ(results[4]->GetElements(), expected[2]->GetElements());
        EXPECT_EQ(cc->GetMemoryPlannerStats("group").last.requests, 4u);
        cc->OffloadRotationKeys();
        EXPECT_TRUE(cc->IsRotationKeyResident(1));
        EXPECT_EQ(cc->GetRotationKeyCacheResidentBytes(), bytes);
    }
    EXPECT_TRUE(cc->GetMemoryPlannerStats("group").replayed);
    cc->PinRotationKey(1, false);
    cc->OffloadRotationKeys();
    EXPECT_EQ(cc->GetRotationKeyCacheResidentBytes(), 0u);
}
} // namespace
