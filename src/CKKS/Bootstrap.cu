//
// Created by carlosad on 4/12/24.
//

#include "CKKS/AccumulateBroadcast.cuh"
#include "CKKS/ApproxModEval.cuh"
#include "CKKS/Bootstrap.cuh"
#include "CKKS/BootstrapPrecomputation.cuh"
#include "CKKS/Ciphertext.cuh"
#include "CKKS/CoeffsToSlots.cuh"
#include "CKKS/Context.cuh"
#include <cmath>
#include <complex>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>
#if defined(__clang__)
#include <experimental/source_location>
using sc = std::experimental::source_location;
#else
#include <source_location>
using sc = std::source_location;
#endif

using namespace FIDESlib::CKKS;

constexpr bool PRINT = false;

void FIDESlib::CKKS::BootstrapCPUraise(Ciphertext& ctxt,
    const int slots,
    std::shared_ptr<lbcrypto::CryptoContextImpl<lbcrypto::DCRTPolyImpl<bigintdyn::mubintvec<bigintdyn::ubint<expdtype>>>>>& CPUcc,
    lbcrypto::KeyPair<lbcrypto::DCRTPoly> keys,
    const bool prescaled) {
    CudaNvtxRange r(std::string{ sc::current().function_name() });

    FIDESlib::CKKS::Context& cc_ = ctxt.cc_;
    ContextData& cc = ctxt.cc;
    Ciphertext aux(cc_);
    bool isLT = cc.GetBootPrecomputation(slots).LT.slots == slots;

    /////////////////////////////////////////////////////////////////////
    // NativeInteger q = elementParamsRaisedPtr->GetParams()[0]->GetModulus().ConvertToInt();
    uint64_t q = cc.prime[0].p;
    double qDouble = (double)q; // q.ConvertToDouble();

    if constexpr (PRINT) {
        std::cout << "q: " << q << " ";
        std::cout << qDouble << std::endl;
    }
    const auto p = cc.param.raw->p; // cryptoParams->GetPlaintextModulus();
    double powP = pow(2, p);

    if constexpr (PRINT) {
        std::cout << "p: " << p << std::endl;
    }
    int32_t deg = std::round(std::log2(qDouble / powP));
    /*
#if NATIVEINT != 128
    if (deg > static_cast<int32_t>(m_correctionFactor)) {
        OPENFHE_THROW("Degree [" + std::to_string(deg) + "] must be less than or equal to the correction factor [" +
                      std::to_string(m_correctionFactor) + "].");
    }
#endif
    */
    uint32_t correction = cc.GetBootPrecomputation(slots).correctionFactor - deg;
    if constexpr (PRINT)
        std::cout << cc.GetBootPrecomputation(slots).correctionFactor << " " << deg << std::endl;
    double post = std::pow(2, static_cast<double>(deg));

    double pre = 1. / post;
    uint64_t scalar = std::llround(post);

    //////////////////////////////////////////////////////////////////////

    {

        ModRaise(ctxt, slots, correction, prescaled);

        //------------------------------------------------------------------------------
        // SETTING PARAMETERS FOR APPROXIMATE MODULAR REDUCTION
        //------------------------------------------------------------------------------

        // Coefficients of the Chebyshev series interpolating 1/(2 Pi) Sin(2 Pi K x)
        double k = cc.GetBootK();

        double constantEvalMult = pre * (1.0 / (k * cc.N));

        if constexpr (PRINT)
            std::cout << "mult: " << constantEvalMult << std::endl;
        ctxt.multScalar(constantEvalMult, false);

        if constexpr (PRINT) {
            std::cout << "Raise scaled ";
            for (auto& j : ctxt.c0.GPU) {
                cudaSetDevice(j.device);
                for (auto& i : j.limb) {
                    SWITCH(i, printThisLimb(1));
                }
            }
            std::cout << std::endl;
        }

        ////////////////////////////////////////////////////////////////

        Accumulate(ctxt, cc.GetBootPrecomputation(slots).accumulate_bStep, slots, cc.N / 2 / slots);
        // The fold is metadata-neutral (O10 — `Accumulate` no longer narrows `ctxt.slots` after a
        // full fold). Spell out the sparse re-interpretation this call site needs here, so the
        // downstream CtS rotations keep normalizing indices through `ctxt.slots` exactly as before.
        if (cc.N / 2 == ctxt.slots)
            ctxt.slots = slots;
    }

    if (ctxt.NoiseLevel == 2) {
        ctxt.rescaleInternal();
    }

    //   std::cout << "LT" << std::endl;

    if (isLT) {
        EvalLinearTransform(ctxt, slots, false);
    } else {
        // EvalCoeffsToSlots rotates modulo min(M/4, 2*slots); a sparse slot count's effective
        // index space is 2*slots, so normalyzeIndex must see it.
        if (cc.N / 2 != slots)
            ctxt.slots = 2 * slots;
        EvalCoeffsToSlots(ctxt, slots, false);
        ctxt.slots = slots;
    }
    //  std::cout << "ModRed" << std::endl;

    if (cc.N / 2 == slots) {
        aux.conjugate(ctxt);
        Ciphertext ctxtEncI(cc_);
        ctxtEncI.sub(ctxt, aux);
        ctxt.add(aux);
        ctxtEncI.multMonomial(3 * 2 * cc.N / 4);
        if (cc.rescaleTechnique == CKKS::FIXEDMANUAL)
            ctxt.rescaleInternal();
        if (cc.rescaleTechnique == CKKS::FIXEDMANUAL)
            ctxtEncI.rescaleInternal();

        approxModReduction(ctxt, ctxtEncI, cc.GetEvalKey(ctxt.keyID), scalar);
    } else {
        aux.conjugate(ctxt);
        ctxt.add(aux);
        if (cc.rescaleTechnique == CKKS::FIXEDMANUAL)
            ctxt.rescaleInternal();
        approxModReductionSparse(ctxt, scalar);
    }

    if (ctxt.NoiseLevel == 2) {
        ctxt.rescaleInternal();
    }

    //  std::cout << "LT" << std::endl;

    if (isLT) {
        EvalLinearTransform(ctxt, slots, true);
    } else {
        // Same as the encode: the trailing decode's rotation index space is 2*slots for a sparse
        // slot count.
        if (cc.N / 2 != slots)
            ctxt.slots = 2 * slots;
        EvalCoeffsToSlots(ctxt, slots, true);
        ctxt.slots = slots;
    }

    if (cc.N / 2 != slots) {
        aux.rotate(ctxt, slots);
        ctxt.add(aux);
    }

    uint64_t corFactor = (uint64_t)1 << std::llround(correction);
    multIntScalar(ctxt, corFactor);
    if constexpr (PRINT) {
        cudaDeviceSynchronize();
        std::cout << "End bootstrap ";
        for (auto& j : ctxt.c0.GPU) {
            cudaSetDevice(j.device);
            for (auto& i : j.limb) {
                SWITCH(i, printThisLimb(2));
            }
        }
        std::cout << std::endl;
        cudaDeviceSynchronize();
    }
}

// The single-iteration bootstrap pipeline. Bit-compat transcription of the
// numIterations == 1 body of OpenFHE FHECKKSRNS::EvalBootstrap (mod-raise first).
namespace FIDESlib::CKKS {
static void BootstrapSingle(Ciphertext& ctxt, const int slots, const bool prescaled) {
    CudaNvtxRange r(std::string{ sc::current().function_name() });

    constexpr bool SPARSE_PLAINTEXT_BOOT = true;
    assert(slots >= ctxt.slots);
    int old_slots = ctxt.slots;

    FIDESlib::CKKS::Context& cc_ = ctxt.cc_;
    ContextData& cc = ctxt.cc;
    Ciphertext aux(cc_);
    bool isLT = cc.GetBootPrecomputation(slots).LT.slots == slots;

    /////////////////////////////////////////////////////////////////////
    // NativeInteger q = elementParamsRaisedPtr->GetParams()[0]->GetModulus().ConvertToInt();
    uint64_t q = cc.prime[0].p;
    double qDouble = (double)q; // q.ConvertToDouble();

    if constexpr (PRINT) {
        std::cout << "q: " << q << " ";
        std::cout << qDouble << std::endl;
    }
    const auto p = cc.param.raw->p; // cryptoParams->GetPlaintextModulus();
    double powP = pow(2, p);

    if constexpr (PRINT) {
        std::cout << "p: " << p << std::endl;
    }
    int32_t deg = std::round(std::log2(qDouble / powP));
    /*
#if NATIVEINT != 128
    if (deg > static_cast<int32_t>(m_correctionFactor)) {
        OPENFHE_THROW("Degree [" + std::to_string(deg) + "] must be less than or equal to the correction factor [" +
                      std::to_string(m_correctionFactor) + "].");
    }
#endif
    */
    uint32_t correction = cc.GetBootPrecomputation(slots).correctionFactor - deg;
    if constexpr (PRINT)
        std::cout << cc.GetBootPrecomputation(slots).correctionFactor << " " << deg << std::endl;
    double post = std::pow(2, static_cast<double>(deg));

    double pre = 1. / post;
    uint64_t scalar = std::llround(post);

    //////////////////////////////////////////////////////////////////////
    bool sparse_encaps = cc.GetBootPrecomputation(slots).sparse_encaps;

    {
        ModRaise(ctxt, slots, correction, prescaled, sparse_encaps);
        //------------------------------------------------------------------------------
        // SETTING PARAMETERS FOR APPROXIMATE MODULAR REDUCTION
        //------------------------------------------------------------------------------

        // Coefficients of the Chebyshev series interpolating 1/(2 Pi) Sin(2 Pi K x)
        double k = cc.GetBootK();

        // TO-DO: The 1/32 scale will be pre-applied with OpenFHE v1.4, so remove it from here
        double constantEvalMult = pre * (1.0 / (k * cc.N));

        /*
        if (sparse_encaps) {
            constantEvalMult = pre * (1.0 / (k * cc.N) / 32);
        }
        */

        if constexpr (PRINT)
            std::cout << "mult: " << constantEvalMult << std::endl;
        ctxt.multScalar(constantEvalMult, false);
        if (MODRAISE_WITH_P0) {
            ctxt.rescaleInternal();
            // ctxt.multScalar(1.0, false); // TODO remove
            // ctxt.rescale();
        }

        if constexpr (PRINT) {
            std::cout << "Raise scaled ";
            for (auto& j : ctxt.c0.GPU) {
                cudaSetDevice(j.device);
                for (auto& i : j.limb) {
                    SWITCH(i, printThisLimb(1));
                }
            }
            std::cout << std::endl;
        }

        ////////////////////////////////////////////////////////////////

        // The sparse switch-back is performed inside ModRaise (right after the raise), matching
        // OpenFHE's ModRaiseInPlace order; see ModRaise.
        Accumulate(ctxt, cc.GetBootPrecomputation(slots).accumulate_bStep, slots, cc.N / 2 / slots);
    }

    ctxt.slots = cc.N / 2 == slots ? slots : 2 * slots;

    if (ctxt.NoiseLevel == 2) {
        ctxt.rescaleInternal();
    }

    //   std::cout << "LT" << std::endl;

    if (isLT) {
        EvalLinearTransform(ctxt, slots, false);
    } else {
        // EvalCoeffsToSlots rotates modulo min(M/4, 2*slots); a sparse slot count's effective
        // index space is 2*slots.
        if (cc.N / 2 != slots)
            ctxt.slots = 2 * slots;
        EvalCoeffsToSlots(ctxt, slots, false);
        ctxt.slots = slots;
    }

    //  std::cout << "ModRed" << std::endl;

    if (cc.N / 2 == slots) {
        aux.conjugate(ctxt);
        Ciphertext ctxtEncI(cc_);
        ctxtEncI.sub(ctxt, aux);
        ctxt.add(aux);
        ctxtEncI.multMonomial(3 * 2 * cc.N / 4);
        if (cc.rescaleTechnique == CKKS::FIXEDMANUAL)
            ctxt.rescaleInternal();
        else if (ctxt.NoiseLevel == 2)
            ctxt.rescaleInternal(); // FIDESlib bit-compat: mirror OpenFHE's ModReduceInternal before the Chebyshev series
        if (cc.rescaleTechnique == CKKS::FIXEDMANUAL)
            ctxtEncI.rescaleInternal();
        else if (ctxtEncI.NoiseLevel == 2)
            ctxtEncI.rescaleInternal(); // FIDESlib bit-compat: same for the imaginary component
        approxModReduction(ctxt, ctxtEncI, cc.GetEvalKey(ctxt.keyID), scalar);
    } else {
        aux.conjugate(ctxt);
        if (SPARSE_PLAINTEXT_BOOT) {
        }
        ctxt.add(aux);

        if (cc.rescaleTechnique == CKKS::FIXEDMANUAL)
            ctxt.rescaleInternal();
        else if (ctxt.NoiseLevel == 2)
            ctxt.rescaleInternal(); // FIDESlib bit-compat: mirror OpenFHE's ModReduceInternal before the Chebyshev series
        approxModReductionSparse(ctxt, scalar);
    }

    if (ctxt.NoiseLevel == 2) {
        ctxt.rescaleInternal();
    }

    //  std::cout << "LT" << std::endl;

    if (isLT) {
        EvalLinearTransform(ctxt, slots, true);
    } else {
        // Same as the encode: the trailing decode's rotation index space is 2*slots for a sparse
        // slot count.
        if (cc.N / 2 != slots)
            ctxt.slots = 2 * slots;
        EvalCoeffsToSlots(ctxt, slots, true);
        ctxt.slots = slots;
    }

    if (cc.N / 2 != slots) {
        ctxt.slots = 2 * slots;
        aux.rotate(ctxt, slots);
        ctxt.add(aux);
        ctxt.slots = slots;
    }

    uint64_t corFactor = (uint64_t)1 << std::llround(correction);
    multIntScalar(ctxt, corFactor);
    if constexpr (PRINT) {
        cudaDeviceSynchronize();
        std::cout << "End bootstrap ";
        for (auto& j : ctxt.c0.GPU) {
            cudaSetDevice(j.device);
            for (auto& i : j.limb) {
                SWITCH(i, printThisLimb(2));
            }
        }
        std::cout << std::endl;
        cudaDeviceSynchronize();
    }

    ctxt.slots = old_slots;
}
} // namespace FIDESlib::CKKS

namespace FIDESlib::CKKS {

// Shared numIterations == 2 body of both bootstrap flavors. Bit-compat
// transcription of the corresponding branches of FHECKKSRNS::EvalBootstrap
// (mod-raise first) / EvalBootstrapStCFirst (decode first), compositeDegree == 1:
// bootstrap twice (input and bootstrapping error) and recombine so the residual
// error is cancelled. Levels are in FIDESlib space (highest active limb index).
// `single` is the single-iteration pipeline and `noiseAwareModReduce` selects the
// post-bootstrap tower drop: the mod-raise-first flavor passes
// ModReduceInternalInPlace(ct, compositeDegree) (one tower), the decode-first one
// ModReduceInternalInPlace(ct, compositeDegree * (noiseDeg - 1)).
template <typename Single>
static void BootstrapIterativeImpl(Ciphertext& ctxt,
    const int slots,
    const bool prescaled,
    const uint32_t precision,
    Single single,
    bool noiseAwareModReduce) {
    ContextData& cc = ctxt.cc;
    const Context& cc_ = ctxt.cc_;
    const uint32_t powerOfTwoModulus = 1u << precision;
    const int32_t initLevel = ctxt.getLevel(); // initSizeQ = initLevel + 1 towers

    const auto modReduceAfterBootstrap = [&](Ciphertext& ct) {
        if (noiseAwareModReduce) {
            for (int d = ct.NoiseLevel - 1; d > 0; --d)
                ct.rescaleInternal();
        } else {
            ct.rescaleInternal();
        }
    };

    // Step 3: bootstrap the initial ciphertext, then ModReduceInternalInPlace and
    // scale up by powerOfTwoModulus.
    Ciphertext ctInitial(cc_);
    ctInitial.copy(ctxt);
    single(ctInitial, slots, prescaled);
    modReduceAfterBootstrap(ctInitial);
    multIntScalar(ctInitial, powerOfTwoModulus); // MultByIntegerInPlace(ctInitialBootstrap, 2^precision)

    // If we start with more towers than we obtain from bootstrapping, return the
    // original ciphertext unchanged (OpenFHE: bootstrappingSizeQ <= initSizeQ).
    if (ctInitial.getLevel() <= initLevel) {
        return;
    }

    // Step 2: clone the input, and (FIXEDMANUAL only) first drop noiseDeg - 1
    // towers; then scale both up by powerOfTwoModulus, leaving the extended top
    // tower implicitly zero.
    Ciphertext ctScaledUp(cc_);
    ctScaledUp.copy(ctxt);
    if (cc.rescaleTechnique == CKKS::FIXEDMANUAL) {
        for (int d = ctScaledUp.NoiseLevel - 1; d > 0; --d) {
            ctScaledUp.rescaleInternal(); // ModReduceInternalInPlace(ctScaledUp, noiseDeg - 1)
        }
    }
    multIntScalar(ctScaledUp, powerOfTwoModulus);

    // Step 5: FIXEDAUTO only — mod the bootstrapped ciphertext down onto the
    // input's tower count (OpenFHE: DropLastElements + SetLevel).
    Ciphertext ctScaledDown(cc_);
    ctScaledDown.copy(ctInitial);
    if (cc.rescaleTechnique == CKKS::FIXEDAUTO) {
        ctScaledDown.dropToLevel(initLevel);
    }

    // Steps 6-7: the bootstrapping error is scaledDown - scaledUp. EvalSub's
    // AdjustForAddOrSubInPlace aligns level/scale first; FIDESlib's sub() is a
    // bit-exact transcription of that alignment.
    Ciphertext ctBootstrappingError(cc_);
    ctBootstrappingError.copy(ctScaledDown);
    ctBootstrappingError.sub(ctScaledUp);

    // Step 8: bootstrap the error, then ModReduceInternalInPlace.
    single(ctBootstrappingError, slots, prescaled);
    modReduceAfterBootstrap(ctBootstrappingError);

    // Step 9: subtract the bootstrapped error from the initial bootstrap.
    ctxt.copy(ctInitial);
    ctxt.sub(ctBootstrappingError);

    // Step 10: scale back down by powerOfTwoModulus (EvalMultInPlace(1/2^precision)).
    ctxt.multScalarNoPrecheck(1.0 / static_cast<double>(powerOfTwoModulus), false);
}

// The relative tolerance of FHECKKSRNS::STC_FIRST_SCALING_FACTOR_TOLERANCE.
constexpr double STC_FIRST_SCALING_FACTOR_TOLERANCE = 1e-9;

// OpenFHE FHECKKSRNS::EvalBootstrapStCFirst: bring the input down to the level where the
// decode-first SlotsToCoeffs precomputation lives (OpenFHE expectedLevel = L0 - (lvlbDec + 1),
// which is lvlbDec in FIDESlib level space), or throw when the input is already deeper than
// that. `who` names the operation in that error.
static void DepleteForStCFirst(Ciphertext& ctxt, const int slots, const char* who) {
    ContextData& cc = ctxt.cc;
    const int expectedLevel = cc.GetBootPrecomputation(slots).lvlbDec;

    if (ctxt.getLevel() < expectedLevel + ctxt.NoiseLevel - 1) {
        throw std::runtime_error(std::string("Not enough levels to perform ") + who + ".");
    }

    // ModReduceInternalInPlace(ct, noiseDeg - 1).
    if (ctxt.NoiseLevel == 2) {
        ctxt.rescaleInternal();
    }
    const int32_t ctxtLvl = ctxt.getLevel();

    if (cc.rescaleTechnique == CKKS::FIXEDMANUAL || cc.rescaleTechnique == CKKS::FIXEDAUTO) {
        // LevelReduceInternalInPlace(ct, expectedLevel - ctxtLevel) when needed.
        if (ctxtLvl > expectedLevel) {
            ctxt.dropToLevel(expectedLevel, /*skip_adjust=*/true);
        }
        return;
    }

    // FLEXIBLEAUTO / FLEXIBLEAUTOEXT (OpenFHE lines 1457-1479 / 1772-1785). NOTE: this is NOT the
    // AdjustLevelsAndDepthInPlace pattern — the correction uses the *inverted* ratio scf1/scf2/scf,
    // so Ciphertext::adjustScaleAndLevel must NOT be used here (EvalBootstrapStCFirstAboveTarget is
    // the coverage that guards this). OpenFHE (compositeDegree == 1):
    //   scf2      = GetScalingFactor();
    //   scf1      = GetScalingFactorRealBig(expectedLevel - compositeDegree);
    //   scf       = GetScalingFactorReal(ctxtLevel);
    //   targetScf = GetScalingFactorReal(expectedLevel);
    // FIDESlib stores these inverted: ScalingFactorReal[k] == GetScalingFactorReal(L - k)
    // (RawCiphertext.cu), and OpenFHE ctxtLevel == L - ctxtLvl, so
    //   scf1 -> ScalingFactorRealBig[expectedLevel + compositeDegree], scf -> ScalingFactorReal[ctxtLvl].
    constexpr uint32_t compositeDegree = 1;
    if (ctxtLvl > expectedLevel) {
        double scf2 = ctxt.NoiseFactor;
        double scf1 = cc.param.ScalingFactorRealBig[expectedLevel + compositeDegree]; // GetScalingFactorRealBig(expectedLevel - 1)
        double scf = cc.param.ScalingFactorReal[ctxtLvl];                             // GetScalingFactorReal(ctxtLevel)
        double targetScf = cc.param.ScalingFactorReal[expectedLevel];                 // GetScalingFactorReal(expectedLevel)
        ctxt.multScalarNoPrecheck(scf1 / scf2 / scf, false);      // EvalMult(ct, scf1/scf2/scf)
        if (ctxt.getLevel() - (ctxt.NoiseLevel - 1) > expectedLevel) {
            // LevelReduceInternalInPlace(ct, expectedLevel - ctxtLevel - (noiseDeg - 1)).
            ctxt.dropToLevel(expectedLevel + ctxt.NoiseLevel - 1, /*skip_adjust=*/true);
        }
        for (int d = 1; d < ctxt.NoiseLevel; ++d) {
            ctxt.rescaleInternal(); // ModReduceInternalInPlace(ct, noiseDeg - 1)
        }
        ctxt.NoiseFactor = targetScf; // SetScalingFactor(targetScf)
    } else {
        for (int d = 1; d < ctxt.NoiseLevel; ++d) {
            ctxt.rescaleInternal();
        }
    }
    // CheckStCFirstInputScalingFactor: the SlotsToCoeffs matrices assume the scaling factor of the level
    if (std::abs(ctxt.NoiseFactor / cc.param.ScalingFactorReal[ctxt.getLevel()] - 1.0) > STC_FIRST_SCALING_FACTOR_TOLERANCE)
        throw std::runtime_error("The scaling factor of the input to bootstrapping differs from the scaling factor of its level; "
                                 "provide an input with at least one more level.");
}

// FHECKKSRNS::RescaleStCFirstOutputInPlace, then the correction lowering of EvalBootstrapStCFirst: the last
// rescale of SlotsToCoeffs lands on the raising tower with 2^-folded and, for FLEXIBLE*, the scaling factor
// of the raised level folded into the matrices; a correction below the folded one is restored as an integer.
static void RescaleStCFirstOutput(Ciphertext& ctxt, const uint32_t correction, const uint32_t folded) {
    ContextData& cc = ctxt.cc;
    if (cc.rescaleTechnique == CKKS::FIXEDMANUAL || cc.rescaleTechnique == CKKS::FIXEDAUTO) {
        for (int d = 1; d < ctxt.NoiseLevel; ++d)
            ctxt.rescaleInternal();
    } else {
        const double sf = cc.param.ScalingFactorReal[1];
        if (ctxt.NoiseLevel != 2 || std::abs(ctxt.NoiseFactor / (sf * sf) - 1.0) > STC_FIRST_SCALING_FACTOR_TOLERANCE)
            throw std::runtime_error("Unexpected scaling factor of the SlotsToCoeffs output in bootstrapping.");
        ctxt.rescaleInternal();
        ctxt.NoiseFactor = cc.param.ScalingFactorReal[cc.L - (cc.rescaleTechnique == CKKS::FLEXIBLEAUTOEXT)];
    }
    if (correction > folded)
        throw std::invalid_argument("The correction factor of StC-first bootstrapping was raised after EvalBootstrapSetup; pass it to "
                                    "EvalBootstrapSetup instead.");
    if (correction < folded)
        multIntScalar(ctxt, uint64_t(1) << (folded - correction));
}

// The shared prefix of the two decode-first pipelines (EvalBootstrapStCFirst and
// EvalFEFuncBootstrapExp): deplete -> SlotsToCoeffs -> sparse fold -> ModRaise ->
// normalize -> PartialSum -> CoeffsToSlots -> conj+add -> pre-Chebyshev rescale.
// `correction` is the runtime correction exponent; the precomputation folds 2^-foldedCorrection into
// SlotsToCoeffs (see RescaleStCFirstOutput). `normalization` is the scalar applied right after
// the raise. On return `ctxt.slots` is the effective CoeffsToSlots slot count
// (2 * slots when sparsely packed); the caller restores it. `imag`, when given, receives the
// imaginary channel of a CKKSDataType COMPLEX encoding (EvalFEFuncBootstrapExp's second channel).
static void DecodeRaiseEncode(Ciphertext& ctxt,
    const int slots,
    const uint32_t correction,
    const double normalization,
    const char* who,
    Ciphertext* imag = nullptr) {
    Context& cc_ = ctxt.cc_;
    ContextData& cc = ctxt.cc;
    Ciphertext aux(cc_);
    const bool isLT = cc.GetBootPrecomputation(slots).LT.slots == slots;
    const bool sparse_encaps = cc.GetBootPrecomputation(slots).sparse_encaps;

    // Deplete the input to the decode level, then run the decode (SlotsToCoeffs)
    // FIRST, before the modulus raise.
    DepleteForStCFirst(ctxt, slots, who);
    if (isLT) {
        EvalLinearTransform(ctxt, slots, true);
    } else {
        // EvalSlotsToCoeffs rotates modulo min(M/4, 2*slots); a sparse slot
        // count's effective domain is 2*slots, so normalyzeIndex must see it. Restore the semantic
        // slot count afterwards (the reference keeps the input `slots`).
        if (cc.N / 2 != slots)
            ctxt.slots = 2 * slots;
        EvalCoeffsToSlots(ctxt, slots, true);
        ctxt.slots = slots;
    }
    // OpenFHE EvalBootstrapStCFirst: the sparsely packed case doubles the decoded message. The
    // reference guards this fold with `GetCKKSDataType() == REAL` (ckksrns-fhe.cpp, the StC-first
    // SlotsToCoeffs fold), so a COMPLEX precomputation deliberately skips it.
    if (cc.N / 2 != slots && !cc.GetBootPrecomputation(slots).isComplex) {
        ctxt.slots = 2 * slots;
        aux.rotate(ctxt, slots);
        ctxt.add(aux);
        ctxt.slots = slots;
    }

    RescaleStCFirstOutput(ctxt, correction, cc.GetBootPrecomputation(slots).foldedCorrection);
    // The remainder coincides with the mod-raise-first pipeline (ModRaise -> normalize -> PartialSum ->
    // CtS encode); the scaling is already done, so the raise takes the prescaled path.
    ModRaise(ctxt, slots, correction, /*prescaled=*/true, sparse_encaps);

    ctxt.multScalar(normalization, false);
    if (MODRAISE_WITH_P0) {
        ctxt.rescaleInternal();
    }
    // The sparse switch-back is performed inside ModRaise (right after the raise), matching
    // OpenFHE's ModRaiseInPlace order; see ModRaise.
    Accumulate(ctxt, cc.GetBootPrecomputation(slots).accumulate_bStep, slots, cc.N / 2 / slots);

    ctxt.slots = cc.N / 2 == slots ? slots : 2 * slots;

    if (ctxt.NoiseLevel == 2) {
        ctxt.rescaleInternal();
    }

    if (isLT) {
        EvalLinearTransform(ctxt, slots, false);
    } else {
        EvalCoeffsToSlots(ctxt, slots, false);
    }

    // conj + add: the real channel. For COMPLEX FE the imaginary channel is (ctxt - conj) * X^{3N/2}
    // (multiplication by -i), taken before the add, as EvalFEFuncBootstrapExp does.
    aux.conjugate(ctxt);
    if (imag) {
        imag->copy(ctxt);
        imag->sub(aux);
        imag->multMonomial(3 * cc.N / 2);
    }
    ctxt.add(aux);
    for (Ciphertext* channel : { &ctxt, imag }) {
        if (!channel)
            continue;
        if (cc.rescaleTechnique == CKKS::FIXEDMANUAL)
            channel->rescaleInternal();
        else if (channel->NoiseLevel == 2)
            channel->rescaleInternal(); // OpenFHE ModReduceInternalInPlace before the Chebyshev series
    }
}

// log2(q0 / 2^p) rounded, as FHECKKSRNS::EvalFEFuncBootstrapExp computes it.
static int32_t FirstModulusShrinkDegree(const ContextData& cc) {
    const double qDouble = static_cast<double>(cc.prime[0].p);
    const double powP = std::pow(2, cc.param.raw->p);
    return static_cast<int32_t>(std::round(std::log2(qDouble / powP)));
}

// The decode-first single-iteration pipeline: bit-compat transcription of
// FHECKKSRNS::EvalBootstrapStCFirst (numIterations == 1, lines 1434-1688).
// Unlike the mod-raise-first flavor, the SlotsToCoeffs decode runs on the
// *depleted* input before the modulus raise, and there is no trailing decode
// nor sparse doubling; the pipeline ends in the slots domain.
// `autoCorrection` is the two-iteration lowering (uint32_t(-1): none). There is no prescaled variant: the
// pre-raise scaling is folded into the SlotsToCoeffs matrices.
static void BootstrapStCSingle(Ciphertext& ctxt, const int slots, const uint32_t autoCorrection) {
    CudaNvtxRange r(std::string{ sc::current().function_name() });

    assert(slots >= ctxt.slots);
    const int old_slots = ctxt.slots;

    ContextData& cc = ctxt.cc;
    const auto& precom = cc.GetBootPrecomputation(slots);

    // Same prologue as the mod-raise-first flavor (q/p/deg/pre/scalar). The correction: the lowered one,
    // else an explicit factor (GetBootstrapCorrection), else the one folded at setup.
    int32_t deg = FirstModulusShrinkDegree(cc);
    uint32_t correction = autoCorrection != static_cast<uint32_t>(-1) ? autoCorrection :
        precom.correctionExplicit ? (deg < static_cast<int32_t>(precom.correctionFactor) ? precom.correctionFactor - deg : 0) :
                                    precom.foldedCorrection;
    double post = std::pow(2, static_cast<double>(deg));
    double pre = 1. / post;
    uint64_t scalar = std::llround(post);

    double k = cc.GetBootK();
    double constantEvalMult = pre * (1.0 / (k * cc.N));
    DecodeRaiseEncode(ctxt, slots, correction, constantEvalMult, "Bootstrapping");

    // Single-part approximate mod-reduction: EvalBootstrapStCFirst evaluates the
    // Chebyshev series over one ciphertext for REAL data (the OpenFHE default).
    approxModReductionSparse(ctxt, scalar);

    // Decode-first flavor: no trailing SlotsToCoeffs nor sparse doubling; scale
    // the message back up to its original scale (OpenFHE: MultByInteger(corFactor)).
    uint64_t corFactor = (uint64_t)1 << std::llround(correction);
    multIntScalar(ctxt, corFactor);

    ctxt.slots = old_slots;
}

//------------------------------------------------------------------------------
// FE (Fourier-extension) functional bootstrapping
//------------------------------------------------------------------------------

constexpr const char* FE_FUNC_NAME = "FE functional bootstrapping";

std::string FEFuncFirstModulusError(const int32_t degree) {
    return "CKKS FE functional bootstrapping requires the first level modulus to be twice the scaling "
           "factor (FirstModSize = ScalingModSize + 1); log2(q0/SF) = " + std::to_string(degree) + ".";
}

const char* FEFuncPrecomputeDegreeError() {
    return "CKKS FE functional bootstrapping needs a series of degree 5 or more to precompute shareable "
           "complex-exponential powers; use EvalFEFuncBootstrap for a shorter series.";
}

std::vector<std::complex<double>> NormalizeFEFuncCoefficients(const std::vector<std::complex<double>>& coefficients, const char* who) {
    if (coefficients.size() < 2)
        throw std::invalid_argument(std::string(who) + ": the coefficients vector should contain at least 2 elements.");
    for (const auto& c : coefficients) {
        if (!std::isfinite(c.real()) || !std::isfinite(c.imag()))
            throw std::invalid_argument(std::string(who) + ": the Fourier coefficients must be finite.");
    }
    auto last = coefficients.end();
    while (last != coefficients.begin() && *(last - 1) == std::complex<double>{ 0.0, 0.0 })
        --last;
    if (last - coefficients.begin() < 2)
        throw std::invalid_argument(std::string(who) + ": the Fourier series has no nonzero coefficient above the constant term.");
    std::vector<std::complex<double>> normalized(coefficients.begin(), last);
    // The linear evaluator regards coefficients below 2^-44 as zero. Passing such a top
    // coefficient would leave the highest power uninitialized, even though Degree sees it.
    if (normalized.size() <= 5 && !lbcrypto::IsNotEqualZero(normalized.back()))
        throw std::invalid_argument(std::string(who) + ": the highest-order coefficient of a series of degree below 5 must exceed the linear evaluator's zero tolerance (2^-44).");
    return normalized;
}

// Everything FEFuncBootstrap / FEFuncBootstrapPrecompute check before touching the ciphertext:
// the precomputation, the first modulus, the series and the level budget. OpenFHE discovers most
// of these mid-pipeline (or not at all: a ciphertext run out of towers is undefined behavior on
// the GPU), so they are all front-loaded here.
static void ValidateFEFunc(const Ciphertext& ctxt, const int slots, const std::vector<std::complex<double>>& coefficients, const char* who) {
    ContextData& cc = ctxt.cc;
    if (!cc.HasBootPrecomputation(slots))
        throw std::invalid_argument(std::string(who) + ": no bootstrapping precomputation for slots=" + std::to_string(slots) +
            " (run EvalFEFuncBootstrapSetup and EvalBootstrapKeyGen before LoadContext).");
    const auto& pre = cc.GetBootPrecomputation(slots);
    if (!pre.isFEFunc)
        throw std::invalid_argument(std::string(who) + ": slots=" + std::to_string(slots) +
            " was not set up with EvalFEFuncBootstrapSetup; FE functional bootstrapping needs its own precomputation.");
    if (!pre.btsfirstboot)
        throw std::invalid_argument(std::string(who) + ": FE functional bootstrapping requires a SlotsToCoeffs-first precomputation.");
    if (pre.lvlbEnc < 1 || pre.lvlbDec < 1 || pre.feExpCoefficients.empty())
        throw std::logic_error(std::string(who) + ": incomplete FE functional bootstrapping precomputation for slots=" + std::to_string(slots) + ".");

    const int32_t deg = FirstModulusShrinkDegree(cc);
    if (deg != 1)
        throw std::invalid_argument(FEFuncFirstModulusError(deg));

    // Levels left after the modulus raise (FIDESlib level cc.L - ext) must cover CoeffsToSlots,
    // the complex exponential, its double-angle squarings and the series: the sum below is
    // exactly what the pipeline consumes, so at equality the result keeps one tower per pending
    // rescale plus one (the last level at which it can still be decrypted).
    // The series is evaluated trimmed to its degree. The "normalized" table depth is exact for
    // the Paterson-Stockmeyer path (degree >= 5); the linear path (degree < 5) takes one level
    // more (GetFEFBTDepth undercounts it, which its lvlbDec margin hides).
    const uint32_t degree = static_cast<uint32_t>(coefficients.size() - 1);
    const int64_t required = static_cast<int64_t>(pre.lvlbEnc) +
        lbcrypto::GetMultiplicativeDepthByCoeffVector(pre.feExpCoefficients, false) + pre.feDoubleAngleIts +
        lbcrypto::GetMultiplicativeDepthByCoeffVector(coefficients, /*isNormalized=*/degree >= 5);
    const int64_t available = cc.L - (cc.rescaleTechnique == CKKS::FLEXIBLEAUTOEXT ? 1 : 0);
    if (required > available)
        throw std::invalid_argument(std::string(who) + ": not enough levels: the refresh and this series need " + std::to_string(required) +
            " levels after the modulus raise, the context has " + std::to_string(available) +
            " (size the depth with FHECKKSRNS::GetFEFBTDepth).");
}

// FHECKKSRNS::EvalFEFuncBootstrapExp: everything that does not depend on the target function.
// Leaves `ctxt` holding exp(2 * pi * i * t), t = m / 2; for CKKSDataType COMPLEX `imag` gets the same of the
// imaginary parts (the reference's second channel), else it must be null.
static void FEFuncBootstrapExp(Ciphertext& ctxt, const int slots, Ciphertext* imag = nullptr) {
    CudaNvtxRange r(std::string{ sc::current().function_name() });

    assert(slots >= ctxt.slots);
    const int old_slots = ctxt.slots;
    ContextData& cc = ctxt.cc;
    const auto& pre = cc.GetBootPrecomputation(slots);

    // No correction factor (2^-0, folded 0 at setup): the argument of the complex exponential must stay
    // at the exact message scale; the runtime normalization is 2^-deg / N
    // (K is folded into the CoeffsToSlots matrix, deg == 1 checked by ValidateFEFunc).
    const double shrink = std::pow(2, -FirstModulusShrinkDegree(cc));
    DecodeRaiseEncode(ctxt, slots, /*correction=*/0, shrink / cc.N, FE_FUNC_NAME, imag);

    for (Ciphertext* channel : { &ctxt, imag }) {
        if (!channel)
            continue;
        auto table = pre.feExpCoefficients; // evalChebyshevSeries takes a non-const vector
        evalChebyshevSeries(*channel, table, -1.0, 1.0);
        // Double-angle iterations: each squaring doubles the argument of the exponential.
        for (uint32_t i = 0; i < pre.feDoubleAngleIts; ++i) {
            channel->square();  // EvalSquareInPlace
            channel->rescale(); // ModReduceInPlace (FIXEDMANUAL only)
        }
        channel->slots = old_slots;
    }
}

// FHECKKSRNS::TwiceRealPart: series + conj(series).
static void TwiceRealPart(Ciphertext& series) {
    Ciphertext conj(series.cc_);
    conj.conjugate(series);
    series.add(conj);
}

// TwiceRealPartPair (ckksrns-fhe.cpp): 2Re(s0) + i*2Re(s1) = (s0 + i*s1) + conj(s0 - i*s1), one conjugation for
// both channels; i = X^{N/2} is a free monomial multiplication. Leaves the result in s0.
static void TwiceRealPartPair(Ciphertext& s0, Ciphertext& s1) {
    s1.multMonomial(static_cast<int>(s0.cc.N / 2));
    Ciphertext diff(s0.cc_);
    diff.copy(s0);
    diff.sub(s1);
    s0.add(s1);
    Ciphertext conj(s0.cc_);
    conj.conjugate(diff);
    s0.add(conj);
}

} // namespace FIDESlib::CKKS

void FIDESlib::CKKS::FEFuncBootstrap(Ciphertext& ctxt, const int slots, const std::vector<std::complex<double>>& coefficients) {
    CudaNvtxRange r(std::string{ sc::current().function_name() });
    const auto normalized = NormalizeFEFuncCoefficients(coefficients, "FEFuncBootstrap");
    // Every precomputation lookup below (including those of the shared CtS/StC/ModRaise building
    // blocks) resolves to the FE precomputation of `slots`, which may coexist with a regular one.
    BootPrecomputationScope scope(ctxt.cc, BootPrecomputationKind::FE_FUNC);
    ValidateFEFunc(ctxt, slots, normalized, "FEFuncBootstrap");

    const bool complex = ctxt.cc.GetBootPrecomputation(slots).isComplex;
    Ciphertext imag(ctxt.cc_);
    FEFuncBootstrapExp(ctxt, slots, complex ? &imag : nullptr);
    // EvalPoly == EvalPowers + EvalPolyWithPrecomp, dispatched on the series degree alike.
    auto powers = evalPowers(ctxt, normalized, /*fused=*/false);
    Ciphertext result = evalPolyWithPrecomp(powers, normalized, /*fused=*/false);
    if (complex) {
        auto powersIm = evalPowers(imag, normalized, /*fused=*/false);
        Ciphertext resultIm = evalPolyWithPrecomp(powersIm, normalized, /*fused=*/false);
        TwiceRealPartPair(result, resultIm);
    } else {
        TwiceRealPart(result);
    }
    ctxt.copy(result);
}

FIDESlib::CKKS::SeriesPowers FIDESlib::CKKS::FEFuncBootstrapPrecompute(Ciphertext& ctxt, const int slots, const std::vector<std::complex<double>>& coefficients) {
    CudaNvtxRange r(std::string{ sc::current().function_name() });
    const auto normalized = NormalizeFEFuncCoefficients(coefficients, "FEFuncBootstrapPrecompute");
    BootPrecomputationScope scope(ctxt.cc, BootPrecomputationKind::FE_FUNC); // see FEFuncBootstrap
    ValidateFEFunc(ctxt, slots, normalized, "FEFuncBootstrapPrecompute");
    // Below degree 5 EvalPowers builds only the powers this series needs, so they cannot be shared.
    if (normalized.size() <= 5)
        throw std::invalid_argument(FEFuncPrecomputeDegreeError());

    const bool complex = ctxt.cc.GetBootPrecomputation(slots).isComplex;
    Ciphertext imag(ctxt.cc_);
    FEFuncBootstrapExp(ctxt, slots, complex ? &imag : nullptr);
    auto powers = evalPowers(ctxt, normalized, /*fused=*/false);
    // CKKSDataType COMPLEX: the imaginary channel's powers ride along, as seriesPowers::powersIm
    if (complex)
        powers.im = std::make_shared<SeriesPowers>(evalPowers(imag, normalized, /*fused=*/false));
    return powers;
}

FIDESlib::CKKS::Ciphertext FIDESlib::CKKS::FEFuncBootstrapWithPrecomp(SeriesPowers& powers, const std::vector<std::complex<double>>& coefficients) {
    CudaNvtxRange r(std::string{ sc::current().function_name() });
    constexpr const char* who = "FEFuncBootstrapWithPrecomp";
    if (powers.powers.empty() || powers.powers2.empty() || powers.k == 0 || powers.m == 0 || powers.m >= 32)
        throw std::invalid_argument("The series powers were not produced by EvalFEFuncBootstrapPrecompute.");
    const auto normalized = NormalizeFEFuncCoefficients(coefficients, who);

    const uint32_t degree = static_cast<uint32_t>(normalized.size() - 1);
    if (degree < 5) {
        // The linear evaluator reads powers[0 .. degree-1] straight from the power basis.
        if (degree > powers.powers.size())
            throw std::invalid_argument("The Fourier series has degree " + std::to_string(degree) + ", above the maximum of " +
                std::to_string(powers.powers.size()) + " spanned by the precomputed complex-exponential powers.");
        for (uint32_t i = 0; i < degree; ++i) {
            if (powers.powers[i].getLevel() < 0)
                throw std::invalid_argument("The series powers were not produced by EvalFEFuncBootstrapPrecompute.");
        }
    } else {
        // The Paterson-Stockmeyer shape (k, m) spans degrees up to k*(2^m - 1) - 1.
        const uint64_t capacity = static_cast<uint64_t>(powers.k) * ((uint64_t{ 1 } << powers.m) - 1);
        if (degree >= capacity)
            throw std::invalid_argument("The Fourier series has degree " + std::to_string(degree) + ", above the maximum of " +
                std::to_string(capacity - 1) + " spanned by the precomputed complex-exponential powers.");
    }

    Ciphertext result = evalPolyWithPrecomp(powers, normalized, /*fused=*/false);
    if (powers.im) {
        Ciphertext resultIm = evalPolyWithPrecomp(*powers.im, normalized, /*fused=*/false);
        TwiceRealPartPair(result, resultIm);
    } else {
        TwiceRealPart(result);
    }
    return result;
}

void FIDESlib::CKKS::Bootstrap(Ciphertext& ctxt, const int slots, const bool prescaled) {
    Bootstrap(ctxt, slots, prescaled, /*numIterations=*/1, /*precision=*/0);
}

void FIDESlib::CKKS::Bootstrap(Ciphertext& ctxt,
    const int slots,
    const bool prescaled,
    const uint32_t numIterations,
    const uint32_t precision) {
    CudaNvtxRange r(std::string{ sc::current().function_name() });

    // The regular precomputation of `slots`, even when an FE one is registered next to it.
    BootPrecomputationScope scope(ctxt.cc, BootPrecomputationKind::REGULAR);
    const auto& pre = ctxt.cc.GetBootPrecomputation(slots);
    if (pre.isFEFunc) {
        throw std::invalid_argument(std::string("CKKS Bootstrap: slots=") + std::to_string(slots) +
                                    " is configured for FE functional bootstrapping (EvalFEFuncBootstrapSetup), not the "
                                    "standard bootstrap; use EvalFEFuncBootstrap.");
    }
    if (pre.isFBT) {
        throw std::invalid_argument(std::string("CKKS Bootstrap: slots=") + std::to_string(slots) +
                                    " is configured for a reserved mode, not the standard bootstrap.");
    }

    // OpenFHE FHECKKSRNS::EvalBootstrap dispatches to the decode-first pipeline
    // before validating numIterations when the setup used BTSlotsEncoding.
    if (pre.btsfirstboot) {
        BootstrapStCFirst(ctxt, slots, prescaled, numIterations, precision);
        return;
    }

    // OpenFHE supports exactly 1 or 2 iterations.
    if (numIterations != 1 && numIterations != 2) {
        throw std::invalid_argument("CKKS Bootstrapping only supported for 1 or 2 iterations.");
    }
    if (numIterations == 1) {
        BootstrapSingle(ctxt, slots, prescaled);
        return;
    }
    BootstrapIterativeImpl(ctxt, slots, prescaled, precision, &BootstrapSingle, /*noiseAwareModReduce=*/false);
}

void FIDESlib::CKKS::BootstrapStCFirst(Ciphertext& ctxt, const int slots, const bool prescaled) {
    BootstrapStCFirst(ctxt, slots, prescaled, /*numIterations=*/1, /*precision=*/0);
}

void FIDESlib::CKKS::BootstrapStCFirst(Ciphertext& ctxt,
    const int slots,
    const bool prescaled,
    const uint32_t numIterations,
    const uint32_t precision) {
    CudaNvtxRange r(std::string{ sc::current().function_name() });

    // The regular precomputation of `slots`, even when an FE one is registered next to it.
    BootPrecomputationScope scope(ctxt.cc, BootPrecomputationKind::REGULAR);
    const auto& pre = ctxt.cc.GetBootPrecomputation(slots);
    if (pre.isFEFunc) {
        throw std::invalid_argument(
            "CKKS BootstrapStCFirst: slots=" + std::to_string(slots) +
            " is configured for FE functional bootstrapping (EvalFEFuncBootstrapSetup), not the standard "
            "bootstrap; use EvalFEFuncBootstrap.");
    }
    if (pre.isFBT) {
        throw std::invalid_argument(
            "CKKS BootstrapStCFirst: slots=" + std::to_string(slots) +
            " is configured for a reserved mode, not the standard bootstrap.");
    }
    if (!pre.btsfirstboot) {
        throw std::invalid_argument(
            "CKKS BootstrapStCFirst: slots=" + std::to_string(slots) +
            " was not set up with EvalBootstrapSetup(btsfirstboot=true); the SlotsToCoeffs-first pipeline "
            "needs the decode-first precomputation.");
    }

    // OpenFHE FHECKKSRNS::EvalBootstrapStCFirst supports exactly 1 or 2 iterations.
    if (numIterations != 1 && numIterations != 2) {
        throw std::invalid_argument("CKKS Bootstrapping only supported for 1 or 2 iterations.");
    }
    if (numIterations == 1) {
        BootstrapStCSingle(ctxt, slots, static_cast<uint32_t>(-1));
        return;
    }
    // EvalBootstrapStCFirstInternal: a defaulted factor is lowered for both passes and caps the precision
    uint32_t cappedPrecision = precision;
    if (pre.autoCorrection != static_cast<uint32_t>(-1)) {
        cappedPrecision = std::min(precision, pre.autoPrecisionCap);
        if (pre.autoPrecisionAdaptive)
            cappedPrecision = std::min(cappedPrecision,
                static_cast<uint32_t>(std::max<int32_t>(static_cast<int32_t>(precision) + pre.autoPrecisionOffset, 1)));
    }
    const uint32_t autoCorrection = pre.autoCorrection;
    BootstrapIterativeImpl(ctxt, slots, prescaled, cappedPrecision,
        [autoCorrection](Ciphertext& ct, int s, bool) { BootstrapStCSingle(ct, s, autoCorrection); }, /*noiseAwareModReduce=*/true);
}

double FIDESlib::CKKS::GetPreScaleFactor(Context& cc_, int slots) {
    ContextData& cc = *cc_;
    SetCurrentContext(cc_);
    /////////////////////////////////////////////////////////////////////
    // NativeInteger q = elementParamsRaisedPtr->GetParams()[0]->GetModulus().ConvertToInt();
    uint64_t q = cc.prime[0].p;
    double qDouble = (double)q; // q.ConvertToDouble();

    if constexpr (PRINT) {
        std::cout << "q: " << q << " ";
        std::cout << qDouble << std::endl;
    }
    const auto p = cc.param.raw->p; // cryptoParams->GetPlaintextModulus();
    double powP = pow(2, p);

    if constexpr (PRINT) {
        std::cout << "p: " << p << std::endl;
    }
    int32_t deg = std::round(std::log2(qDouble / powP));
    /*
    #if NATIVEINT != 128
        if (deg > static_cast<int32_t>(m_correctionFactor)) {
            OPENFHE_THROW("Degree [" + std::to_string(deg) + "] must be less than or equal to the correction factor [" +
                          std::to_string(m_correctionFactor) + "].");
        }
    #endif
        */
    uint32_t correction = cc.GetBootPrecomputation(slots).correctionFactor - deg;

    double res = 0.0;
    if (cc.rescaleTechnique == CKKS::FLEXIBLEAUTO || cc.rescaleTechnique == CKKS::FLEXIBLEAUTOEXT) {
        uint32_t lvl = cc.rescaleTechnique == CKKS::FLEXIBLEAUTOEXT;
        double targetSF = cc.param.ScalingFactorReal[cc.L - lvl];
        double sourceSF = cc.param.ScalingFactorReal[1]; // ciphertext->GetScalingFactor();
        uint32_t numTowers = 2;                          // ciphertext->GetElements()[0].GetNumOfElements();
        double modToDrop = static_cast<double>(cc.prime.at(numTowers - 1).p);
        // cryptoParams->GetElementParams()->GetParams()[numTowers - 1]->GetModulus().ConvertToDouble();
        //  in the case of FLEXIBLEAUTO, we need to bring the ciphertext to the right scale using a
        //  a scaling multiplication. Note the at currently FLEXIBLEAUTO is only supported for NATIVEINT = 64.
        //  So the other branch is for future purposes (in case we decide to add add the FLEXIBLEAUTO support
        //  for NATIVEINT = 128.
        //  Scaling down the message by a correction factor to emulate using a larger q0.
        //  This step is needed so we could use a scaling factor of up to 2^59 with q9 ~= 2^60.
        double adjustmentFactor = (targetSF / sourceSF) * (modToDrop / sourceSF);
        double pow = std::pow((double)2.0, (double)-1.0 * (double)correction);
        adjustmentFactor *= pow;
        if constexpr (PRINT)
            std::cout << adjustmentFactor << std::endl;
        res = adjustmentFactor;
    } else {
        // THIS is only for FIXEDAUTO/FIXEDMANUAL (AdjustCiphertext)
        // Scaling down the message by a correction factor to emulate using a larger q0.
        // This step is needed so we could use a scaling factor of up to 2^59 with q9 ~= 2^60.
        res = std::pow((double)2.0, (double)-1.0 * (double)correction);
    }

    return res;
}

void FIDESlib::CKKS::ModRaise(Ciphertext& ctxt, const int slots, const uint32_t correction, const bool prescaled, const bool sparse_encaps) {
    CudaNvtxRange r(std::string{ sc::current().function_name() }.substr());
    ContextData& cc = ctxt.cc;
    //------------------------------------------------------------------------------
    // RAISING THE MODULUS
    //------------------------------------------------------------------------------

    if (!prescaled) {
        assert(ctxt.getLevel() - ctxt.NoiseLevel + 1 >= 1);
    } else {
        assert(ctxt.getLevel() - ctxt.NoiseLevel + 1 == 0);
    }
    // In FLEXIBLEAUTO, raising the ciphertext to a larger number
    // of towers is a bit more complex, because we need to adjust
    // it's scaling factor to the one that corresponds to the level
    // it's being raised to.
    // Increasing the modulus
    if constexpr (PRINT) {
        cudaDeviceSynchronize();
        std::cout << "Initial ";
        for (auto& j : ctxt.c0.GPU) {
            cudaSetDevice(j.device);
            for (auto& i : j.limb)
                SWITCH(i, printThisLimb(1));
        }
        std::cout << std::endl;
        cudaDeviceSynchronize();
        CudaCheckErrorMod;
    }
    if (ctxt.NoiseLevel == 2)
        ctxt.rescaleInternal();
    if constexpr (PRINT) {
        cudaDeviceSynchronize();
        std::cout << "Initial 2 ";
        CudaCheckErrorMod;
        for (auto& j : ctxt.c0.GPU) {
            cudaSetDevice(j.device);
            for (auto& i : j.limb)
                SWITCH(i, printThisLimb(1));
        }
        std::cout << std::endl;
        std::cout << correction << std::endl;
        std::cout << std::pow((double)2.0, (double)-1.0 * (double)correction) << std::endl;
        cudaDeviceSynchronize();
        CudaCheckErrorMod;
    }

    double targetSF = ctxt.NoiseFactor;
    if (cc.rescaleTechnique == CKKS::FLEXIBLEAUTO || cc.rescaleTechnique == CKKS::FLEXIBLEAUTOEXT) {
        uint32_t lvl = cc.rescaleTechnique == CKKS::FLEXIBLEAUTOEXT;
        if (MODRAISE_WITH_P0) {
            targetSF = cc.param.ScalingFactorReal[cc.L - lvl]; // Will multiply with scalar scaled by P_0 and rescaled down by P_0.
        } else {
            targetSF = cc.param.ScalingFactorReal[cc.L - lvl];
        }
        double sourceSF = ctxt.NoiseFactor;       // ciphertext->GetScalingFactor();
        uint32_t numTowers = ctxt.getLevel() + 1; // ciphertext->GetElements()[0].GetNumOfElements();
        double modToDrop = static_cast<double>(cc.prime.at(numTowers - 1).p);
        // cryptoParams->GetElementParams()->GetParams()[numTowers - 1]->GetModulus().ConvertToDouble();

        // in the case of FLEXIBLEAUTO, we need to bring the ciphertext to the right scale using a
        // a scaling multiplication. Note the at currently FLEXIBLEAUTO is only supported for NATIVEINT = 64.
        // So the other branch is for future purposes (in case we decide to add add the FLEXIBLEAUTO support
        // for NATIVEINT = 128.
        // Scaling down the message by a correction factor to emulate using a larger q0.
        // This step is needed so we could use a scaling factor of up to 2^59 with q9 ~= 2^60.
        double adjustmentFactor = (targetSF / sourceSF) * (modToDrop / sourceSF);
        double pow = std::pow((double)2.0, (double)-1.0 * (double)correction);
        adjustmentFactor *= pow;
        if constexpr (PRINT)
            std::cout << adjustmentFactor << std::endl;

        if (!prescaled) {
            if constexpr (PRINT) {
                cudaDeviceSynchronize();
                std::cout << "Initial ";
                for (auto& j : ctxt.c0.GPU) {
                    cudaSetDevice(j.device);
                    for (auto& i : j.limb)
                        SWITCH(i, printThisLimb(1));
                }
                std::cout << std::endl;
                cudaDeviceSynchronize();
                CudaCheckErrorMod;
            }
            ctxt.multScalar(adjustmentFactor);
            if constexpr (PRINT) {
                cudaDeviceSynchronize();
                std::cout << "Initial ";
                for (auto& j : ctxt.c0.GPU) {
                    cudaSetDevice(j.device);
                    for (auto& i : j.limb)
                        SWITCH(i, printThisLimb(1));
                }
                std::cout << std::endl;
                cudaDeviceSynchronize();
                CudaCheckErrorMod;
            }
            // cc->EvalMultInPlace(ciphertext, adjustmentFactor);
            ctxt.rescaleInternal();
            ctxt.dropToLevel(0, true);
            if constexpr (PRINT) {
                cudaDeviceSynchronize();
                std::cout << "Initial ";
                for (auto& j : ctxt.c0.GPU) {
                    cudaSetDevice(j.device);
                    for (auto& i : j.limb)
                        SWITCH(i, printThisLimb(1));
                }
                std::cout << std::endl;
                cudaDeviceSynchronize();
                CudaCheckErrorMod;
            }
        } else {
            if constexpr (PRINT) {
                cudaDeviceSynchronize();
                std::cout << "Prescale path ";
                for (auto& j : ctxt.c0.GPU) {
                    cudaSetDevice(j.device);
                    for (auto& i : j.limb)
                        SWITCH(i, printThisLimb(1));
                }
                std::cout << std::endl;
                cudaDeviceSynchronize();
                CudaCheckErrorMod;
            }
            if (ctxt.NoiseLevel == 2) {
                ctxt.dropToLevel(1, true);
                ctxt.rescaleInternal();
            } else {
                ctxt.dropToLevel(0, true);
            }
        }
        ctxt.NoiseFactor = targetSF;
    } else {
        // THIS is only for FIXEDAUTO/FIXEDMANUAL (AdjustCiphertext)
        // Scaling down the message by a correction factor to emulate using a larger q0.
        // This step is needed so we could use a scaling factor of up to 2^59 with q9 ~= 2^60.
        if (!prescaled) {
            if constexpr (PRINT) {
                cudaDeviceSynchronize();
                std::cout << "Initial ";
                for (auto& j : ctxt.c0.GPU) {
                    cudaSetDevice(j.device);
                    for (auto& i : j.limb)
                        SWITCH(i, printThisLimb(1));
                }
                std::cout << std::endl;
                cudaDeviceSynchronize();
                CudaCheckErrorMod;
            }
            ctxt.multScalar(std::pow((double)2.0, (double)-1.0 * (double)correction), false);
            if constexpr (PRINT) {
                cudaDeviceSynchronize();
                std::cout << "Initial ";
                for (auto& j : ctxt.c0.GPU) {
                    cudaSetDevice(j.device);
                    for (auto& i : j.limb)
                        SWITCH(i, printThisLimb(1));
                }
                std::cout << std::endl;
                cudaDeviceSynchronize();
                CudaCheckErrorMod;
            }
            ctxt.rescaleInternal();
            ctxt.dropToLevel(0);
            if constexpr (PRINT) {
                cudaDeviceSynchronize();
                std::cout << "Initial ";
                for (auto& j : ctxt.c0.GPU) {
                    cudaSetDevice(j.device);
                    for (auto& i : j.limb)
                        SWITCH(i, printThisLimb(1));
                }
                std::cout << std::endl;
                cudaDeviceSynchronize();
                CudaCheckErrorMod;
            }
        } else {
            if constexpr (PRINT) {
                cudaDeviceSynchronize();
                std::cout << "Prescale path ";
                for (auto& j : ctxt.c0.GPU) {
                    cudaSetDevice(j.device);
                    for (auto& i : j.limb)
                        SWITCH(i, printThisLimb(1));
                }
                std::cout << std::endl;
                cudaDeviceSynchronize();
                CudaCheckErrorMod;
            }
            if (ctxt.NoiseLevel == 2) {
                ctxt.dropToLevel(1);
                ctxt.rescaleInternal();
            } else {
                ctxt.dropToLevel(0);
            }
        }
    }

    if (sparse_encaps) {
        auto& sparse_context = cc.GetBootPrecomputation(slots).sparse_context;
        auto sparse_context_use = sparse_context.lock();
        Ciphertext sparse_ctxt(sparse_context_use);
        auto& atob = CKKS::GetSecretSwitchingKey(ctxt.cc_, sparse_context_use, ctxt.keyID);

        sparse_ctxt.reinterpretContext(ctxt);
        sparse_ctxt.keySwitchSparse(atob);
        ctxt.reinterpretContext(sparse_ctxt);
        ctxt.NoiseFactor = targetSF;
    }

    //   std::cout << "Boot start " << std::endl;
    // auto ctxtDCRT = raised->GetElements();
    if constexpr (PRINT) {
        std::cout << "Adjustment 1: ";
        CudaCheckErrorMod;
        for (auto& j : ctxt.c0.GPU) {
            cudaSetDevice(j.device);
            for (auto& i : j.limb) {
                SWITCH(i, printThisLimb(1));
            }
        }
        std::cout << std::endl;
    }

    ctxt.c0.INTT(cc.batch, true);

    if constexpr (PRINT) {
        CudaCheckErrorMod;
        std::cout << "Adjustment ";
        for (auto& j : ctxt.c0.GPU) {
            cudaSetDevice(j.device);
            for (auto& i : j.limb) {
                SWITCH(i, printThisLimb(1));
            }
        }
        std::cout << std::endl;
    }
    //   std::cout << "Grow" << std::endl;
    ctxt.c0.grow(cc.L - (cc.rescaleTechnique == FLEXIBLEAUTOEXT));
    if (MODRAISE_WITH_P0) {
        ctxt.c0.generateSpecialLimbs(false, true);
        ctxt.c0.setLevel(cc.L + 1);
    }
    //   std::cout << "Broadcast" << std::endl;
    if constexpr (PRINT) {
        CudaCheckErrorMod;
        std::cout << "Adjustment ";
        for (auto& j : ctxt.c0.GPU) {
            cudaSetDevice(j.device);
            for (auto& i : j.limb) {
                SWITCH(i, printThisLimb(1));
            }
        }
        std::cout << std::endl;
    }
    ctxt.c0.broadcastLimb0();
    if constexpr (PRINT) {
        CudaCheckErrorMod;
        std::cout << "Adjustment ";
        for (auto& j : ctxt.c0.GPU) {
            cudaSetDevice(j.device);
            for (auto& i : j.limb) {
                SWITCH(i, printThisLimb(1));
            }
        }
        std::cout << std::endl;
    }
    ctxt.c0.NTT(cc.batch, true);
    // std::cout << cc.batch << std::endl;
    if constexpr (PRINT) {
        std::cout << "ModRaise ";
        for (auto& j : ctxt.c0.GPU) {
            cudaSetDevice(j.device);
            for (auto& i : j.limb) {
                SWITCH(i, printThisLimb(1));
            }
        }
        std::cout << std::endl;
    }
    ctxt.c1.INTT(cc.batch, true);
    if constexpr (PRINT) {
        std::cout << "Adjustment c1 ";
        for (auto& j : ctxt.c1.GPU) {
            cudaSetDevice(j.device);
            for (auto& i : j.limb) {
                SWITCH(i, printThisLimb(1));
            }
        }
        std::cout << std::endl;
    }
    //  std::cout << "Grow" << std::endl;
    ctxt.c1.grow(cc.L - (cc.rescaleTechnique == FLEXIBLEAUTOEXT));
    if (MODRAISE_WITH_P0) {
        ctxt.c1.generateSpecialLimbs(false, true);
        ctxt.c1.setLevel(cc.L + 1);
    }
    //  std::cout << "Broadcast" << std::endl;
    if constexpr (PRINT) {
        std::cout << "Adjustment c1  ";
        for (auto& j : ctxt.c1.GPU) {
            cudaSetDevice(j.device);
            for (auto& i : j.limb) {
                SWITCH(i, printThisLimb(1));
            }
        }
        std::cout << std::endl;
    }
    ctxt.c1.broadcastLimb0();
    if constexpr (PRINT) {
        std::cout << "Adjustment c1";
        for (auto& j : ctxt.c1.GPU) {
            cudaSetDevice(j.device);
            for (auto& i : j.limb) {
                SWITCH(i, printThisLimb(1));
            }
        }
        std::cout << std::endl;
    }
    ctxt.c1.NTT(cc.batch, true);
    if constexpr (PRINT) {
        std::cout << "Adjustment c1";
        for (auto& j : ctxt.c1.GPU) {
            cudaSetDevice(j.device);
            for (auto& i : j.limb) {
                SWITCH(i, printThisLimb(1));
            }
        }
        std::cout << std::endl;
    }

    // Sparse secret encapsulation: switch back to the real key immediately after the modulus
    // raise (OpenFHE ModRaiseInPlace does KeySwitchInPlace(2N-2) here, before the caller's
    // pre/(k*N) scalar multiplication and before the rest of the bootstrap). Doing it earlier
    // (before the caller's multScalar) matches the reference's rounding/scale trajectory.
    if (sparse_encaps) {
        auto& sparse_context = cc.GetBootPrecomputation(slots).sparse_context;
        auto sparse_context_use = sparse_context.lock();
        auto& btoa = CKKS::GetSecretSwitchingKey(sparse_context_use, ctxt.cc_, ctxt.keyID);
        ctxt.keySwitch(btoa);
    }

    ctxt.slots = cc.N / 2;
}
