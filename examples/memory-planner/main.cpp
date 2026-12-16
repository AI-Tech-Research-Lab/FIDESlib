#include <fideslib.hpp>
#include <algorithm>
#include <chrono>
#include <iostream>
#include <string_view>

using namespace fideslib;

// Optional arguments are paths for the recording, NextUse, Prefetch and interval JSON traces.
int main(int argc, char** argv) {
    CCParams<CryptoContextCKKSRNS> params;
    params.SetMultiplicativeDepth(4);
    params.SetScalingModSize(50);
    params.SetBatchSize(16);
    params.SetDevices({ 0 });
    params.SetCiphertextAutoload(true);
    auto cc = GenCryptoContext(params);
    for (auto feature : { PKE, KEYSWITCH, LEVELEDSHE })
        cc->Enable(feature);
    auto keys = cc->KeyGen();
    cc->EvalRotateKeyGen(keys.secretKey, { 1, 2, 3, 4, 5 });

    // A finite budget during setup enables lazy creation and host snapshots.
    cc->SetRotationKeyCache(0);
    cc->LoadContext(keys.publicKey);
    auto pt = cc->MakeCKKSPackedPlaintext(std::vector<double>{ 1, 2, 3, 4 });
    auto input = cc->Encrypt(keys.publicKey, pt);
    cc->EvalRotate(input, 1);
    cc->SetRotationKeyCache(3 * cc->GetRotationKeyCacheResidentBytes());
    cc->EnableMemoryPlanner();

    if (argc >= 2 && std::string_view(argv[1]) == "--operands") {
        cc->EnableMemoryPlanner(PlannerMode::Prefetch);
        cc->BindPlannerPlaintext("weight", pt);
        for (int pass = 0; pass < 3; ++pass) {
            auto batch = cc->EvalAdd(input, double(pass + 1));
            batch->Offload();
            cc->OffloadPlaintexts();
            cc->OffloadRotationKeys();
            cc->BindPlannerCiphertext("input", batch);
            auto scope = cc->Execution("layer");
            auto mid = cc->EvalMult(batch, pt);
            cc->BindPlannerIntermediate("hidden", mid);
            auto output = cc->EvalRotate(mid, 1);
            scope.Finish();
            auto stats = cc->GetMemoryPlannerStats("layer");
            std::cout << "Pass " << pass + 1 << " prefetched " << stats.last.plaintextPrefetches
                      << " weights, " << stats.last.ciphertextPrefetches << " ciphertexts and "
                      << stats.last.rotationPrefetches << " keys " << stats.fallback << '\n';
        }
        if (argc > 2)
            cc->ExportExecutionTrace("layer", argv[2]);
        cc->UnbindPlannerOperand("input");
        return 0;
    }

    auto cycle = [&] {
        auto scope = cc->Execution("cycle");
        for (int repeat = 0; repeat < 3; ++repeat)
            for (int i = 1; i <= 5; ++i)
                cc->EvalRotate(input, i);
        scope.Finish();
    };
    if (argc == 2 && std::string_view(argv[1]) == "--benchmark") {
        cycle(); // Record once. Alternate policies with the same cold starting state.
        struct Samples {
            std::vector<double> elapsed;
            size_t traffic = 0, prefetched = 0;
        } samples[2][2];
        for (int round = -3; round < 30; ++round) {
            for (int order : { 0, 1 }) {
                const int mode = round % 2 ? 1 - order : order;
                cc->EnableMemoryPlanner(mode ? PlannerMode::Prefetch : PlannerMode::NextUse, { .lookahead = 3 });
                cc->OffloadRotationKeys();
                for (int warm : { 0, 1 }) {
                    cc->Synchronize();
                    auto start = std::chrono::steady_clock::now();
                    cycle();
                    cc->Synchronize();
                    std::chrono::duration<double, std::milli> duration = std::chrono::steady_clock::now() - start;
                    auto stats = cc->GetMemoryPlannerStats("cycle");
                    if (mode && stats.effectiveMode != PlannerMode::Prefetch) {
                        std::cerr << "Prefetch unavailable: " << stats.fallback << '\n';
                        return 1;
                    }
                    if (round >= 0) {
                        auto& sample = samples[warm][mode];
                        sample.elapsed.push_back(duration.count());
                        sample.traffic += stats.last.loadedBytes;
                        sample.prefetched += stats.last.prefetches;
                    }
                }
            }
        }
        for (int warm : { 0, 1 }) {
            for (int mode : { 0, 1 }) {
                auto& sample = samples[warm][mode];
                auto& ms = sample.elapsed;
                std::sort(ms.begin(), ms.end());
                std::cout << (warm ? "Warm " : "Cold ") << (mode ? "Prefetch" : "NextUse")
                          << " median " << (ms[14] + ms[15]) / 2 << " ms, p95 " << ms[28]
                          << " ms, mean " << sample.traffic / ms.size() << " bytes, "
                          << double(sample.prefetched) / ms.size() << " prefetches per pass\n";
            }
        }
        return 0;
    }

    for (int pass = 1; pass <= 3; ++pass) {
        // Start cold only to compare policies. Normally keep keys across passes.
        cc->OffloadRotationKeys();
        if (pass == 3)
            cc->EnableMemoryPlanner(PlannerMode::Prefetch, { .lookahead = 3 });
        cycle();
        auto stats = cc->GetMemoryPlannerStats("cycle");
        std::cout << "Pass " << pass << " loaded " << stats.last.loads << " on demand and " << stats.last.prefetches
                  << " in advance (" << stats.last.loadedBytes << " bytes, " << stats.last.evictions
                  << " evictions) " << stats.fallback << '\n';
        if (argc > pass)
            cc->ExportExecutionTrace("cycle", argv[pass]);
    }

    if (argc > 4) {
        // With three slots, A can release its slot for D, then D for E.
        // Repeat from the same cold state to exercise compiled plan reuse.
        cc->EnableMemoryPlanner(PlannerMode::Prefetch);
        for (int pass = 0; pass < 3; ++pass) {
            cc->OffloadRotationKeys();
            auto scope = cc->Execution("intervals");
            for (int index : { 1, 2, 3, 4, 2, 3, 5 })
                cc->EvalRotate(input, index);
            scope.Finish();
        }
        const auto stats = cc->GetMemoryPlannerStats("intervals");
        std::cout << "Intervals loaded " << stats.last.prefetches << " keys in advance, reused plan "
                  << std::boolalpha << stats.reusedTransferPlan << ' ' << stats.fallback << '\n';
        cc->ExportExecutionTrace("intervals", argv[4]);
    }
}
