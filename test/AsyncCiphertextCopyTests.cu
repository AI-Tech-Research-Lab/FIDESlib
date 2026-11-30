//
// CryptoContextImpl::CopyDeviceCiphertext (every api:: EvalXxx and Clone()) orders the copy after
// the source's pending limb-stream work on the GPU instead of waiting on the host. These tests chain
// operations without any Synchronize/Decrypt in between and check the values, the level and the
// noise scale degree only at the end, also when the source is written to or released right after
// the copy is enqueued. --devices=... runs them on several GPUs.
//
#include <openfhe.h>
#undef duration
#include <fideslib.hpp>

#include <cmath>
#include <gtest/gtest.h>
#include <vector>

#include "ParametrizedTest.cuh"

using namespace fideslib;

namespace {

constexpr int kSlots = 1024;

class AsyncCiphertextCopyTest : public ::testing::Test {
  protected:
    static void SetUpTestSuite() {
        CCParams<CryptoContextCKKSRNS> params;
        params.SetSecurityLevel(HEStd_NotSet);
        params.SetRingDim(1 << 16);
        params.SetMultiplicativeDepth(20);
        params.SetScalingModSize(50);
        params.SetFirstModSize(60);
        params.SetNumLargeDigits(3);
        params.SetBatchSize(kSlots);
        params.SetScalingTechnique(FLEXIBLEAUTO);
        params.SetKeySwitchTechnique(HYBRID);
        params.SetSecretKeyDist(UNIFORM_TERNARY);
        params.SetDevices(std::vector<int>(devices));

        cc = GenCryptoContext(params);
        cc->Enable(PKE);
        cc->Enable(KEYSWITCH);
        cc->Enable(LEVELEDSHE);
        cc->Enable(ADVANCEDSHE);
        keys = cc->KeyGen();
        cc->EvalMultKeyGen(keys.secretKey);
        cc->EvalRotateKeyGen(keys.secretKey, { 1 });
        cc->LoadContext(keys.publicKey);

        x.resize(kSlots);
        w.resize(kSlots);
        for (int i = 0; i < kSlots; ++i) {
            x[i] = 0.1 * (i % 8 + 1);
            w[i] = 0.25 * (i % 4 + 1);
        }
    }

    static void TearDownTestSuite() {
        cc = nullptr;
    }

    static std::vector<double> decrypt(Ciphertext<DCRTPoly> ct) {
        Plaintext pt;
        cc->Decrypt(keys.secretKey, ct, &pt);
        pt->SetLength(kSlots);
        return pt->GetRealPackedValue();
    }

    static void expectNear(const std::vector<double>& got, const std::vector<double>& want, const std::string& what) {
        ASSERT_EQ(got.size(), want.size()) << what;
        for (size_t i = 0; i < want.size(); ++i)
            ASSERT_NEAR(got[i], want[i], 1e-5) << what << ", slot " << i;
    }

    static std::vector<double> xw(double factor = 1.0) {
        std::vector<double> r(kSlots);
        for (int i = 0; i < kSlots; ++i)
            r[i] = factor * x[i] * w[i];
        return r;
    }

    static std::vector<double> rotated(const std::vector<double>& v, int k) {
        std::vector<double> r(v.size());
        for (size_t i = 0; i < v.size(); ++i)
            r[i] = v[(i + k) % v.size()];
        return r;
    }

    static inline CryptoContext<DCRTPoly> cc;
    static inline KeyPair<DCRTPoly> keys;
    static inline std::vector<double> x, w;
};

// Plaintext multiplication, then Clone() and an op on the clone right away, at several levels.
TEST_F(AsyncCiphertextCopyTest, CloneRightAfterPlaintextMult) {
    Plaintext wpt = cc->MakeCKKSPackedPlaintext(w);
    Plaintext ones = cc->MakeCKKSPackedPlaintext(std::vector<double>(kSlots, 1.0));
    for (int sink : { 0, 1, 3, 6 }) {
        Plaintext xpt = cc->MakeCKKSPackedPlaintext(x);
        Ciphertext<DCRTPoly> ct = cc->Encrypt(keys.publicKey, xpt);
        for (int i = 0; i < sink; ++i)
            ct = cc->EvalMult(ct, ones);

        Ciphertext<DCRTPoly> a = cc->EvalMult(ct, wpt);
        Ciphertext<DCRTPoly> b = a->Clone();
        Ciphertext<DCRTPoly> c = cc->EvalRotate(b, 1);
        Ciphertext<DCRTPoly> d = cc->EvalAdd(c, a);

        const std::string tag = "sink " + std::to_string(sink);
        EXPECT_EQ(b->GetLevel(), a->GetLevel()) << tag;
        EXPECT_EQ(b->GetNoiseScaleDeg(), a->GetNoiseScaleDeg()) << tag;
        expectNear(decrypt(b), xw(), tag + ": clone");
        expectNear(decrypt(c), rotated(xw(), 1), tag + ": rotated clone");
        std::vector<double> sum = rotated(xw(), 1);
        for (int i = 0; i < kSlots; ++i)
            sum[i] += x[i] * w[i];
        expectNear(decrypt(d), sum, tag + ": rotated clone + source");
    }
}

// The source is written to right after the copy is enqueued: the clone keeps the old values.
TEST_F(AsyncCiphertextCopyTest, SourceWrittenWhileCopyInFlight) {
    Plaintext wpt = cc->MakeCKKSPackedPlaintext(w);
    Plaintext xpt = cc->MakeCKKSPackedPlaintext(x);
    Ciphertext<DCRTPoly> ct = cc->Encrypt(keys.publicKey, xpt);
    std::vector<Ciphertext<DCRTPoly>> clones, sources;
    for (int i = 0; i < 16; ++i) {
        Ciphertext<DCRTPoly> a = cc->EvalMult(ct, wpt);
        const uint32_t level = a->GetLevel();
        const size_t degree = a->GetNoiseScaleDeg();
        Ciphertext<DCRTPoly> b = a->Clone();
        cc->EvalAddInPlace(a, a);
        cc->EvalMultInPlace(a, 3.0);
        EXPECT_EQ(b->GetLevel(), level);
        EXPECT_EQ(b->GetNoiseScaleDeg(), degree);
        clones.push_back(b);
        sources.push_back(a);
    }
    for (size_t i = 0; i < clones.size(); ++i) {
        expectNear(decrypt(clones[i]), xw(), "clone " + std::to_string(i));
        expectNear(decrypt(sources[i]), xw(6.0), "source " + std::to_string(i));
    }
}

// The source is released right after the copy is enqueued, and new ciphertexts reuse its buffers.
TEST_F(AsyncCiphertextCopyTest, SourceReleasedWhileCopyInFlight) {
    Plaintext wpt = cc->MakeCKKSPackedPlaintext(w);
    Plaintext junk = cc->MakeCKKSPackedPlaintext(std::vector<double>(kSlots, 7.0));
    Plaintext xpt = cc->MakeCKKSPackedPlaintext(x);
    Ciphertext<DCRTPoly> ct = cc->Encrypt(keys.publicKey, xpt);
    std::vector<Ciphertext<DCRTPoly>> clones, fillers;
    for (int i = 0; i < 32; ++i) {
        Ciphertext<DCRTPoly> a = cc->EvalMult(ct, wpt);
        clones.push_back(a->Clone());
        a = nullptr;
        for (int j = 0; j < 2; ++j)
            fillers.push_back(cc->EvalRotate(cc->EvalMult(ct, junk), 1));
    }
    for (size_t i = 0; i < clones.size(); ++i)
        expectNear(decrypt(clones[i]), xw(), "clone " + std::to_string(i));
    std::vector<double> filler(kSlots);
    for (int i = 0; i < kSlots; ++i)
        filler[i] = 7.0 * x[(i + 1) % kSlots];
    expectNear(decrypt(fillers.back()), filler, "filler");
}

} // namespace
