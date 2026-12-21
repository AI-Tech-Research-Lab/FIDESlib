#ifndef API_CRYPTOCONTEXT_HPP
#define API_CRYPTOCONTEXT_HPP

#include <any>
#include <complex>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <list>
#include <map>
#include <memory>
#include <set>
#include <shared_mutex>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "CCParams.hpp"
#include "Ciphertext.hpp"
#include "Definitions.hpp"
#include "KeyPair.hpp"
#include "Plaintext.hpp"
#include "PublicKey.hpp"
#include "Serialize.hpp"
#include "SeriesPowers.hpp"

namespace fideslib {
/// @brief Specialization of CryptoContext for the DCRTPoly representation.
template <> class CryptoContextImpl<DCRTPoly> {
  public:
    CryptoContextImpl() = default;
    ~CryptoContextImpl();

    // ---- Copy ----

    CryptoContextImpl(const CryptoContextImpl&) = delete;
    CryptoContextImpl& operator=(const CryptoContextImpl&) = delete;

    // ---- Move ----

    CryptoContextImpl(CryptoContextImpl&&) = default;
    CryptoContextImpl& operator=(CryptoContextImpl&&) = delete;

    // ---- Context Setup ----

    /// @brief Enable a particular feature in the context.
    void Enable(PKESchemeFeature feature);
    void Enable(uint32_t featureMask);

    // ---- Getters ----

    uint32_t GetCyclotomicOrder() const;
    uint32_t GetRingDimension() const;
    double GetPreScaleFactor(uint32_t slots);

    // ---- Setters ----
    void SetAutoLoadPlaintexts(bool autoload);
    void SetAutoLoadCiphertexts(bool autoload);
    void SetDevices(const std::vector<int>& devices);
    /// @brief Finish the CKKS encoding of new plaintexts on the GPU instead of the CPU.
    ///
    /// When enabled (and the context has devices), MakeCKKSPackedPlaintext() only runs the part
    /// of OpenFHE's encoding that is shared by all RNS limbs: the IFFT over the slots and the
    /// scaling and rounding to 2*slots integer coefficients. LoadPlaintext() then uploads those
    /// coefficients once and reduces them modulo each prime and takes the NTT on the GPU. The
    /// device limbs are bit-identical to the CPU path; the per-limb work, almost all of the
    /// encoding cost, leaves the CPU, and the plaintext keeps 8 bytes per coefficient in host
    /// memory instead of a full-ring element per limb.
    ///
    /// The OpenFHE plaintext in PlaintextImpl::cpu is created unencoded and encoded on the CPU
    /// only when something needs it (Encrypt, CPU-only operations, comparisons); call
    /// PlaintextImpl::EnsureCpuEncoding() before reading its element or metadata directly. A
    /// plaintext whose `cpu` is replaced is uploaded from the replacement. Plaintexts that
    /// already exist keep the representation they were made with. Default: on.
    void SetGPUPlaintextEncoding(bool enable);
    bool GetGPUPlaintextEncoding() const;

    // ---- VRAM budget ----

    /// @brief One VRAM limit for everything this context keeps on its devices: rotation keys, bootstrap matrices,
    /// plaintexts, ciphertexts and the temporaries of the operation running. Applied to each device, less the constant
    /// tables allocated when the context is created. An allocation that would exceed it first hands idle pool memory
    /// back to CUDA, then evicts least recently used plaintexts, rotation keys and bootstrap matrices that no running
    /// operation needs; ciphertexts over it are evicted on the next LoadCiphertext(). The budget is soft: it
    /// overshoots only when nothing is left to evict. Set it BEFORE LoadContext(), so that keys and bootstrap matrices
    /// are built evictable (with host snapshots). SIZE_MAX (the default): no budget. Per-cache limits (Set*Cache)
    /// still apply under it.
    void SetVRAMBudget(size_t bytes);
    size_t GetVRAMBudget() const;
    /// @brief {budget, bytes held from CUDA, their peak since ResetVRAMPeak(), the part of them idle in the pool} on the
    /// context's first device.
    std::vector<size_t> GetVRAMStats() const;
    void ResetVRAMPeak();

    // ---- Rotation-key VRAM cache ----

    /// @brief Cap the VRAM spent on rotation keys to `bytes`, offloading the least recently
    /// used ones to host RAM and reloading them on demand. SIZE_MAX (the default) keeps every
    /// rotation key permanently resident.
    ///
    /// Call it BEFORE LoadContext(): rotation keys can only be offloaded if they were created
    /// while a finite budget was set (they then keep the host-RAM snapshot that offload/reload
    /// round-trips through, and cost no VRAM until first used). Keys already resident when the
    /// budget is set have no snapshot and stay pinned; setting the budget after LoadContext()
    /// therefore only bounds keys added later (e.g. by EvalBootstrapKeyGen).
    ///
    /// The budget is soft: operations that need several keys at once (hoisted rotation,
    /// bootstrap's linear transforms) transiently overshoot it and the cache re-shrinks on the
    /// next load.
    void SetRotationKeyCache(size_t bytes);
    /// @brief The current rotation-key VRAM budget in bytes (SIZE_MAX = unlimited).
    size_t GetRotationKeyCache() const;
    /// @brief Offload rotation keys to host RAM now, without waiting for eviction. An empty
    /// `indexes` offloads all of them. Keys without a host snapshot, and pinned keys, are
    /// skipped. Requires the context to be loaded.
    void OffloadRotationKeys(const std::vector<int>& indexes = {});
    /// @brief Pin (or unpin) a rotation key so the cache never evicts it. Requires the context
    /// to be loaded.
    void PinRotationKey(int index, bool pin = true);
    /// @brief Whether the rotation key for `index` currently holds its VRAM limbs.
    bool IsRotationKeyResident(int index) const;
    /// @brief VRAM bytes currently spent on resident rotation keys.
    size_t GetRotationKeyCacheResidentBytes() const;
    /// @brief A step of `kind` ("train", "eval", ...) starts. Under a VRAM budget on one GPU, the rotation keys and bootstrap groups
    /// the last step of that kind asked for are replayed per operation: the next ones upload on a copy stream as soon as they fit,
    /// making room from those needed later, and eviction takes the one needed last. A kind's first step loads on demand.
    void BeginMemoryStep(const std::string& kind);
    /// @brief {key and group accesses, of them where the replay expected them, keys prefetched, groups prefetched, evictions for a
    /// prefetch, evictions for the allocator during a replay}, cumulative.
    std::vector<double> GetMemoryScheduleStats() const;
    /// @brief {synchronous key loads, their seconds, prefetched uploads, seconds spent waiting on them, bytes loaded synchronously}, cumulative.
    std::vector<double> GetRotationKeyLoadStats() const;
    /// @brief {ciphertext offloads to host RAM, their seconds, reloads, their seconds, bytes offloaded}, cumulative.
    std::vector<double> GetCiphertextTransferStats() const;

    // ---- Plaintext VRAM cache ----

    /// @brief Cap the VRAM spent on device plaintexts to `bytes`, dropping the least recently
    /// used ones and re-uploading them on demand. SIZE_MAX (the default) keeps every plaintext
    /// on the device until its Plaintext is destroyed.
    ///
    /// Unlike the rotation-key cache this can be called at any time, and needs no snapshot:
    /// the host-side encoding a plaintext was built from is kept by its Plaintext anyway, so
    /// eviction is a plain free and a miss costs one host->device upload of an unchanged
    /// encoding (plaintexts are read-only in every operation that takes one). Every operation
    /// re-uploads what it needs through LoadPlaintext(), so eviction is transparent.
    ///
    /// The budget is soft in three ways: a plaintext's size is only known once it is built, so
    /// a load overshoots by that one plaintext before the cache re-shrinks; an operation
    /// holding several plaintexts at once (the convolution transforms) keeps all of them
    /// resident until it returns; and a budget smaller than a single plaintext still keeps the
    /// one in use resident. Pinned plaintexts are never evicted.
    ///
    /// Only plaintexts registered through LoadPlaintext() are cached -- not the plaintexts
    /// inside the bootstrapping precomputation, which belong to the GPU context (see
    /// SetBootstrapCache()).
    void SetPlaintextCache(size_t bytes);
    /// @brief The current plaintext VRAM budget in bytes (SIZE_MAX = unlimited).
    size_t GetPlaintextCache() const;
    /// @brief VRAM bytes currently spent on device plaintexts. Tracked whether or not a
    /// budget is set, so it also answers "how much VRAM are my plaintexts holding?".
    size_t GetPlaintextCacheResidentBytes() const;
    /// @brief Drop every unpinned device plaintext now, without waiting for eviction. The
    /// plaintexts stay usable: the next operation re-uploads what it needs.
    void OffloadPlaintexts();
    /// @brief Pin (or unpin) a plaintext so the cache never evicts it, loading it to the
    /// device first if needed. The pin is tied to the current device copy: dropping it
    /// explicitly (Decrypt into it, or destroying it) also drops the pin.
    void PinPlaintext(Plaintext& pt, bool pin = true);

    // ---- Ciphertext VRAM cache ----

    /// @brief Cap the VRAM spent on device ciphertexts to `bytes`, parking the least recently
    /// used ones in host RAM (see OffloadCiphertext()) and reloading them on demand.
    /// SIZE_MAX (the default) keeps every ciphertext on the device until it is destroyed.
    ///
    /// This is the expensive one of the three caches, and it is a way to survive a working set
    /// that does not fit in VRAM, not a way to go faster: evicting a ciphertext synchronizes
    /// the device and copies its limbs to the host, reloading copies them back, and the host
    /// snapshot costs as much RAM as the ciphertext did VRAM. Prefer offloading explicitly
    /// (Ciphertext::Offload()) where the dataflow is known; use a budget when it is not.
    ///
    /// The round trip is bit-exact -- no decrypt, rescale or NTT -- and every operation
    /// reloads what it needs, so eviction is transparent.
    ///
    /// The budget is enforced at operation boundaries only: LoadCiphertext(), which every
    /// operation calls for its operands before it takes any device pointer. Ciphertexts
    /// created *during* an operation (its result, the batch a hoisted rotation builds) are
    /// therefore accounted for but not evicted until the next operation starts, so the budget
    /// overshoots by one operation's working set. A ciphertext caught in the extended basis
    /// mid-key-switch cannot be snapshotted and is skipped, as are pinned ones.
    void SetCiphertextCache(size_t bytes);
    /// @brief The current ciphertext VRAM budget in bytes (SIZE_MAX = unlimited).
    size_t GetCiphertextCache() const;
    /// @brief VRAM bytes currently spent on resident (non-offloaded) device ciphertexts.
    /// Tracked whether or not a budget is set.
    size_t GetCiphertextCacheResidentBytes() const;
    /// @brief Offload every unpinned device ciphertext to host RAM now, without waiting for
    /// eviction. The ciphertexts stay usable: the next operation reloads what it needs.
    void OffloadCiphertexts();
    /// @brief Pin (or unpin) a ciphertext so the cache never evicts it, loading and reloading
    /// it first if needed. The pin is tied to the current device copy.
    void PinCiphertext(Ciphertext<DCRTPoly>& ct, bool pin = true);

    // ---- Bootstrap-precomputation VRAM cache ----

    /// @brief Cap the VRAM spent on the bootstrap precomputation -- the CoeffsToSlots and
    /// SlotsToCoeffs matrices, kept as plaintexts in the extended basis -- to `bytes`. The
    /// matrices of one transform stage are loaded from host RAM right before the stage runs and
    /// evicted again to make room for others. SIZE_MAX (the default) keeps all of them
    /// permanently resident. The bootstrapping rotation keys are not part of this cache: they
    /// are rotation keys like any other, bounded by SetRotationKeyCache().
    ///
    /// Call it BEFORE LoadContext(), like SetRotationKeyCache(): only matrices built while a
    /// finite budget is set keep the host-RAM snapshot they reload from (as much host RAM as
    /// the VRAM they would otherwise hold), and they cost no VRAM until the first bootstrap.
    /// Calling it after LoadContext() re-tunes the budget, evicting immediately, for matrices
    /// that already have a snapshot; it cannot make the others evictable.
    ///
    /// A bootstrap visits its stages in a fixed order, so the most recently used stage is
    /// evicted first: a fixed subset stays resident and only the stages beyond the budget are
    /// reloaded on every bootstrap. The budget is soft by one stage -- the stage being loaded is
    /// never evicted -- so it should exceed the largest stage. The budget belongs to the GPU
    /// context, which contexts built from identical parameters share.
    void SetBootstrapCache(size_t bytes);
    /// @brief The current bootstrap-precomputation VRAM budget in bytes (SIZE_MAX = unlimited).
    size_t GetBootstrapCache() const;
    /// @brief VRAM bytes currently held by resident bootstrap-precomputation matrices.
    size_t GetBootstrapCacheResidentBytes() const;
    /// @brief Total bytes the cache has reloaded from host RAM since LoadContext(). Its growth
    /// over one bootstrap is the host->device traffic the budget costs per bootstrap.
    size_t GetBootstrapCacheLoadedBytes() const;
    /// @brief Total device bytes ever uploaded for cached plaintexts (first loads and re-uploads after eviction).
    size_t GetPlaintextLoadedBytes() const {
        return this->plaintext_loaded_bytes;
    }
    /// @brief The part of GetPlaintextLoadedBytes() spent re-uploading plaintexts the cache had evicted.
    size_t GetPlaintextReloadedBytes() const {
        return this->plaintext_reloaded_bytes;
    }
    /// @brief Evict every bootstrap matrix that has a host snapshot now. The next bootstrap
    /// reloads what it needs. Requires the context to be loaded.
    void OffloadBootstrapPrecomputation();

    // ---- Load to devices ----

    /// @brief Load the context to the devices.
    void LoadContext(const PublicKey<DCRTPoly>& publicKey);
    /// @brief Load a plaintext to the devices.
    /// @param pt Plaintext to load.
    void LoadPlaintext(Plaintext& pt);
    /// @brief Load a ciphertext to the devices.
    /// @param ct Ciphertext to load.
    void LoadCiphertext(Ciphertext<DCRTPoly>& ct);
    /// @brief Load @p ct and make VRAM room, under the budget, for rotating it by @p indices in one hoisted batch: its keys
    /// not on the GPU, its outputs and its ModUp digits. Idle caches go first, then least recently used ciphertexts.
    /// Inside the batch only keys and plaintexts can be evicted, so without this a GPU full of ciphertexts overshoots the
    /// budget by the whole batch. Call it, like LoadCiphertext(), before taking any device pointer.
    void MakeRoomForRotations(const Ciphertext<DCRTPoly>& ct, const std::vector<int32_t>& indices, bool normalize = true);
    /// @brief Unload a ciphertext from the devices, materializing its host copy.
    /// @param ct Ciphertext to unload.
    void UnloadCiphertext(Ciphertext<DCRTPoly>& ct);

    // ---- Offload to host RAM ----

    /// @brief Evict a loaded ciphertext's GPU limbs to host RAM, freeing VRAM. The ciphertext
    /// stays registered (its handle remains valid) so it can be transparently restored on next
    /// use. A no-op if the ciphertext isn't currently loaded on a device, or handle is 0.
    void OffloadCiphertext(uint32_t handle);
    /// @brief Restore a ciphertext previously evicted by OffloadCiphertext(). A no-op if the
    /// ciphertext isn't currently offloaded, or handle is 0.
    void ReloadCiphertext(uint32_t handle);
    /// @brief Whether the ciphertext behind `handle` is currently offloaded to host RAM.
    bool IsCiphertextOffloaded(uint32_t handle) const;
    /// @brief Reclaim idle VRAM from the GPU allocator's pool after offloading a batch
    /// of ciphertexts. When FIDESLIB_DISABLE_SLAB_POOL is enabled, this trims the
    /// current CUDA pool on each context device. A no-op before LoadContext().
    void TrimGPUMemoryPool();

    // ---- Key Generation ----

    /// @brief Generate a public/private key pair.
    KeyPair<DCRTPoly> KeyGen();
    /// @brief Generate the evaluation multiplication keys.
    void EvalMultKeyGen(const PrivateKey<DCRTPoly>& sk);
    /// @brief Generate the evaluation rotation keys for the given steps.
    void EvalRotateKeyGen(const PrivateKey<DCRTPoly>& sk, const std::vector<int32_t>& steps);
    /// @brief Generate the rotation keys used by EvalSum (OpenFHE's EvalSumKeyGen): the radix
    /// fold over the encoding batch size.
    void EvalSumKeyGen(const PrivateKey<DCRTPoly>& sk);
    /// @brief Generate the rotation keys used by EvalSumRows(ct, rowSize) (OpenFHE's
    /// EvalSumRowsKeyGen). The keys stay in the context, so unlike OpenFHE no key map is returned.
    /// Only subringDim == 0 or the cyclotomic order is supported.
    void EvalSumRowsKeyGen(const PrivateKey<DCRTPoly>& sk, uint32_t rowSize, uint32_t subringDim = 0);
    /// @brief Generate the rotation keys used by EvalSumCols (OpenFHE's EvalSumColsKeyGen): the
    /// EvalSum keys plus the right-rotation keys, both over the encoding batch size.
    void EvalSumColsKeyGen(const PrivateKey<DCRTPoly>& sk);

    // ---- Bootstrapping ----

    /// @brief Generate bootstrap precomputation data.
    void EvalBootstrapSetup(const std::vector<uint32_t>& levelBudget = { 5, 4 },
        std::vector<uint32_t> dim1 = { 0, 0 },
        uint32_t slots = 0,
        uint32_t correctionFactor = 0,
        bool precompute = true,
        bool btsfirstboot = false);
    /// @brief Generate the evaluation bootstrap keys.
    void EvalBootstrapKeyGen(const PrivateKey<DCRTPoly>& secretKey, uint32_t slots);

    // ---- FE functional bootstrapping ----

    /// @brief Set up Fourier-extension functional bootstrapping for @p slots: precompute the
    /// SlotsToCoeffs and CoeffsToSlots matrices (OpenFHE EvalFEFuncBootstrapSetup). Call it before
    /// LoadContext() and follow it with EvalBootstrapKeyGen(sk, slots). Requires HYBRID key
    /// switching and FirstModSize == ScalingModSize + 1. The slot count is then reserved for FE
    /// functional bootstrapping: EvalBootstrap on it throws, as does a second, different setup.
    /// @param levelBudget Levels spent on CoeffsToSlots and SlotsToCoeffs (exactly two entries).
    /// @param dim1 Baby-step dimensions of the two linear transforms (two entries, 0 = automatic).
    /// @param slots Number of slots (0 = full packing, otherwise a power of two up to N/2).
    void EvalFEFuncBootstrapSetup(const std::vector<uint32_t>& levelBudget = { 5, 4 },
        const std::vector<uint32_t>& dim1 = { 0, 0 },
        uint32_t slots = 0);
    /// @brief Refresh @p ciphertext and evaluate a real function on its slots in one pass (OpenFHE
    /// EvalFEFuncBootstrap). The slot values must lie in [-1/2, 1/2) (not checked: outside it the
    /// result is silently wrong), and @p coefficients must be the Fourier extension of the target
    /// function over that domain, c_0 first. The result is always real-valued. The input is never
    /// modified.
    Ciphertext<DCRTPoly> EvalFEFuncBootstrap(const Ciphertext<DCRTPoly>& ciphertext, const std::vector<std::complex<double>>& coefficients);
    /// @brief Run the function-independent part of EvalFEFuncBootstrap once and return the powers
    /// of the complex exponential, to evaluate several functions on one refresh with
    /// EvalFEFuncBootstrapWithPrecomp (OpenFHE EvalFEFuncBootstrapPrecompute). @p coefficients
    /// (degree 5 or more) fixes the Paterson-Stockmeyer shape: pass the longest series of the
    /// family. The input is never modified.
    SeriesPowers EvalFEFuncBootstrapPrecompute(const Ciphertext<DCRTPoly>& ciphertext, const std::vector<std::complex<double>>& coefficients);
    /// @brief Evaluate one function's Fourier series on powers from EvalFEFuncBootstrapPrecompute
    /// of this same context (OpenFHE EvalFEFuncBootstrapWithPrecomp). The powers are never
    /// modified. Powers built before LoadContext() cannot be used after it, nor the other way round.
    Ciphertext<DCRTPoly> EvalFEFuncBootstrapWithPrecomp(const SeriesPowers& powers, const std::vector<std::complex<double>>& coefficients);

    // ---- Serialization ----
    static bool SerializeEvalMultKey(std::ostream& ser, const SerType& sertype, const std::string& keyTag = "");
    static bool SerializeEvalAutomorphismKey(std::ostream& ser, const SerType& sertype, const std::string& keyTag = "");

    // ---- Deserialization ----
    bool DeserializeEvalMultKey(std::istream& ser, const SerType& sertype) const;
    bool DeserializeEvalAutomorphismKey(std::istream& ser, const SerType& sertype) const;

    // ---- Encoding ----

    Plaintext
    MakeCKKSPackedPlaintext(const std::vector<std::complex<double>>& value, size_t noiseScaleDeg = 1, uint32_t level = 0, std::shared_ptr<void> params = nullptr, uint32_t slots = 0);
    Plaintext
    MakeCKKSPackedPlaintext(const std::vector<double>& value, size_t noiseScaleDeg = 1, uint32_t level = 0, std::shared_ptr<void> params = nullptr, uint32_t slots = 0);

    // ---- Encryption ----

    Ciphertext<DCRTPoly> Encrypt(Plaintext& pt, const PublicKey<DCRTPoly>& pk);
    Ciphertext<DCRTPoly> Encrypt(const PublicKey<DCRTPoly>& pk, Plaintext& pt);
    Ciphertext<DCRTPoly> Encrypt(Plaintext& pt, const PrivateKey<DCRTPoly>& sk);
    Ciphertext<DCRTPoly> Encrypt(const PrivateKey<DCRTPoly>& sk, Plaintext& pt);
    DecryptResult Decrypt(Ciphertext<DCRTPoly>& ct, const PrivateKey<DCRTPoly>& sk, Plaintext* pt);
    DecryptResult Decrypt(const PrivateKey<DCRTPoly>& sk, Ciphertext<DCRTPoly>& ct, Plaintext* pt);

    // ---- Operations ----

    Ciphertext<DCRTPoly> EvalNegate(const Ciphertext<DCRTPoly>& ct);
    void EvalNegateInPlace(Ciphertext<DCRTPoly>& ct);

    Ciphertext<DCRTPoly> EvalAdd(const Ciphertext<DCRTPoly>& ct1, const Ciphertext<DCRTPoly>& ct2);
    Ciphertext<DCRTPoly> EvalAdd(const Ciphertext<DCRTPoly>& ct, Plaintext& pt);
    Ciphertext<DCRTPoly> EvalAdd(Plaintext& pt, const Ciphertext<DCRTPoly>& ct);
    Ciphertext<DCRTPoly> EvalAdd(const Ciphertext<DCRTPoly>& ct, double scalar);
    Ciphertext<DCRTPoly> EvalAdd(double scalar, const Ciphertext<DCRTPoly>& ct);
    void EvalAddInPlace(Ciphertext<DCRTPoly>& ct1, const Ciphertext<DCRTPoly>& ct2);
    void EvalAddInPlace(Ciphertext<DCRTPoly>& ct1, Plaintext& pt);
    void EvalAddInPlace(Plaintext& pt, Ciphertext<DCRTPoly>& ct1);
    void EvalAddInPlace(Ciphertext<DCRTPoly>& ct1, double scalar);
    void EvalAddInPlace(double scalar, Ciphertext<DCRTPoly>& ct1);
    Ciphertext<DCRTPoly> EvalAddMutable(Ciphertext<DCRTPoly>& ct1, Ciphertext<DCRTPoly>& ct2);
    Ciphertext<DCRTPoly> EvalAddMutable(Ciphertext<DCRTPoly>& ct, Plaintext& pt);
    Ciphertext<DCRTPoly> EvalAddMutable(Plaintext& pt, Ciphertext<DCRTPoly>& ct);
    void EvalAddMutableInPlace(Ciphertext<DCRTPoly>& ct1, Ciphertext<DCRTPoly>& ct2);

    Ciphertext<DCRTPoly> EvalAddMany(const std::vector<Ciphertext<DCRTPoly>>& ciphertexts);
    void EvalAddManyInPlace(std::vector<Ciphertext<DCRTPoly>>& ciphertexts);

    Ciphertext<DCRTPoly> EvalSub(const Ciphertext<DCRTPoly>& ct1, const Ciphertext<DCRTPoly>& ct2);
    Ciphertext<DCRTPoly> EvalSub(const Ciphertext<DCRTPoly>& ct, Plaintext& pt);
    Ciphertext<DCRTPoly> EvalSub(Plaintext& pt, const Ciphertext<DCRTPoly>& ct);
    Ciphertext<DCRTPoly> EvalSub(const Ciphertext<DCRTPoly>& ct, double scalar);
    Ciphertext<DCRTPoly> EvalSub(double scalar, const Ciphertext<DCRTPoly>& ct);
    void EvalSubInPlace(Ciphertext<DCRTPoly>& ct1, const Ciphertext<DCRTPoly>& ct2);
    void EvalSubInPlace(Ciphertext<DCRTPoly>& ct1, double scalar);
    void EvalSubInPlace(double scalar, Ciphertext<DCRTPoly>& ct1);
    Ciphertext<DCRTPoly> EvalSubMutable(Ciphertext<DCRTPoly>& ct1, Ciphertext<DCRTPoly>& ct2);
    Ciphertext<DCRTPoly> EvalSubMutable(Ciphertext<DCRTPoly>& ct, Plaintext& pt);
    Ciphertext<DCRTPoly> EvalSubMutable(Plaintext& pt, Ciphertext<DCRTPoly>& ct);
    void EvalSubMutableInPlace(Ciphertext<DCRTPoly>& ct1, Ciphertext<DCRTPoly>& ct2);

    Ciphertext<DCRTPoly> EvalMult(const Ciphertext<DCRTPoly>& ct1, const Ciphertext<DCRTPoly>& ct2);
    Ciphertext<DCRTPoly> EvalMult(const Ciphertext<DCRTPoly>& ct1, Plaintext& pt);
    Ciphertext<DCRTPoly> EvalMult(Plaintext& pt, const Ciphertext<DCRTPoly>& ct1);
    Ciphertext<DCRTPoly> EvalMult(const Ciphertext<DCRTPoly>& ct1, double scalar);
    Ciphertext<DCRTPoly> EvalMult(double scalar, const Ciphertext<DCRTPoly>& ct1);
    void EvalMultInPlace(Ciphertext<DCRTPoly>& ct1, Plaintext& pt);
    void EvalMultInPlace(Ciphertext<DCRTPoly>& ct1, double scalar);
    void EvalMultInPlace(double scalar, Ciphertext<DCRTPoly>& ct1);
    Ciphertext<DCRTPoly> EvalMultMutable(Ciphertext<DCRTPoly>& ct1, Ciphertext<DCRTPoly>& ct2);
    Ciphertext<DCRTPoly> EvalMultMutable(Ciphertext<DCRTPoly>& ct1, Plaintext& pt);
    Ciphertext<DCRTPoly> EvalMultMutable(Plaintext& pt, Ciphertext<DCRTPoly>& ct1);
    void EvalMultMutableInPlace(Ciphertext<DCRTPoly>& ct1, Ciphertext<DCRTPoly>& ct2);

    Ciphertext<DCRTPoly> EvalSquare(const Ciphertext<DCRTPoly>& ct);
    void EvalSquareInPlace(Ciphertext<DCRTPoly>& ct);
    Ciphertext<DCRTPoly> EvalSquareMutable(Ciphertext<DCRTPoly>& ct);

    Ciphertext<DCRTPoly> EvalRotate(const Ciphertext<DCRTPoly>& ciphertext, int32_t index);
    void EvalRotateInPlace(Ciphertext<DCRTPoly>& ciphertext, int32_t index);

    std::shared_ptr<void> EvalFastRotationPrecompute(const Ciphertext<DCRTPoly>& ct);
    Ciphertext<DCRTPoly> EvalFastRotation(const Ciphertext<DCRTPoly>& ct, int32_t index, uint32_t m, const std::shared_ptr<void>& precomp);
    Ciphertext<DCRTPoly> EvalFastRotationExt(const Ciphertext<DCRTPoly>& ct, int32_t index, const std::shared_ptr<void>& digits, bool addFirst);
    std::vector<Ciphertext<DCRTPoly>> EvalFastRotation(const Ciphertext<DCRTPoly>& ct, const std::vector<int32_t>& indices, uint32_t m, const std::shared_ptr<void>& precomp);
    std::vector<Ciphertext<DCRTPoly>>
    EvalFastRotationExt(const Ciphertext<DCRTPoly>& ct, const std::vector<int32_t>& indices, const std::shared_ptr<void>& digits, bool addFirst);

    Ciphertext<DCRTPoly> EvalChebyshevSeries(const Ciphertext<DCRTPoly>& ct, std::vector<double>& coeffs, double a, double b);
    void EvalChebyshevSeriesInPlace(Ciphertext<DCRTPoly>& ct, std::vector<double>& coeffs, double a, double b);
    static std::vector<double> GetChebyshevCoefficients(std::function<double(double)>& func, double a, double b, size_t degree);

    Ciphertext<DCRTPoly> Rescale(const Ciphertext<DCRTPoly>& ciphertext);
    void RescaleInPlace(Ciphertext<DCRTPoly>& ciphertext);

    static void SetLevel(Ciphertext<DCRTPoly>& ct, size_t level);

    Ciphertext<DCRTPoly> EvalBootstrap(const Ciphertext<DCRTPoly>& ciphertext, uint32_t numIterations = 1, uint32_t precision = 0, bool prescaled = false);
    void EvalBootstrapInPlace(Ciphertext<DCRTPoly>& ciphertext, uint32_t numIterations = 1, uint32_t precision = 0, bool prescaled = false);
    Ciphertext<DCRTPoly> EvalBootstrapStCFirst(const Ciphertext<DCRTPoly>& ciphertext, uint32_t numIterations = 1, uint32_t precision = 0);

    Ciphertext<DCRTPoly> AccumulateSum(const Ciphertext<DCRTPoly>& ct, int slots, int stride = 1);
    void AccumulateSumInPlace(Ciphertext<DCRTPoly>& ct, int slots, int stride = 1);
    void AccumulateSumInPlace(Ciphertext<DCRTPoly>& ct, int slots, int stride, int start);

    /// @brief OpenFHE's EvalSum: slot i receives sum_{k < batchSize} x[i + k] (cyclic).
    /// batchSize must be a power of two: as in OpenFHE, the radix fold otherwise sums the next power
    /// of two terms (the same holds for EvalSumCols' numCols). Needs the keys from EvalSumKeyGen (or
    /// EvalSumColsKeyGen).
    Ciphertext<DCRTPoly> EvalSum(const Ciphertext<DCRTPoly>& ct, uint32_t batchSize);
    /// @brief OpenFHE's EvalSumRows on a row-major matrix with rowSize columns: slot i receives
    /// sum_{k < (N/2)/rowSize} x[i + k*rowSize], i.e. each column sum over the whole ring. OpenFHE
    /// names the second argument numRows but uses it as the row size. Needs EvalSumRowsKeyGen with
    /// the same rowSize; the key map argument of OpenFHE is implicit.
    Ciphertext<DCRTPoly> EvalSumRows(const Ciphertext<DCRTPoly>& ct, uint32_t rowSize, uint32_t subringDim = 0);
    /// @brief OpenFHE's EvalSumCols: every slot of each block of numCols slots receives the sum of
    /// that block. Consumes one level (mask multiplication) and needs EvalSumColsKeyGen; the key map
    /// argument of OpenFHE is implicit.
    Ciphertext<DCRTPoly> EvalSumCols(const Ciphertext<DCRTPoly>& ct, uint32_t numCols);

    void ConvolutionTransformInPlace(Ciphertext<DCRTPoly>& ct, int gStep, int bStep, const std::vector<Plaintext>& pts, const std::vector<int>& indexes, int stride = 1, int rowSize = 0);

    void SpecialConvolutionTransformInPlace(Ciphertext<DCRTPoly>& ct,
        int gStep,
        int bStep,
        const std::vector<Plaintext>& pts,
        Plaintext& mask,
        const std::vector<int>& indexes,
        int stride = 1,
        int maskRotationStride = 1,
        int rowSize = 0);

  public:
    // ---- Internal State ----

    std::any cpu;
    std::any gpu;
    /// @brief Whether the context has been loaded to the devices.
    bool loaded = false;
    /// @brief List of devices the context is loaded on.
    std::vector<int> devices = { 0 };
    /// @brief Whether plaintexts should be automatically loaded to the device upon encryption.
    bool auto_load_plaintexts = false;
    /// @brief Whether ciphertexts should be automatically loaded to the device upon creation.
    bool auto_load_ciphertexts = true;
    /// @brief Whether new plaintexts finish their encoding on the GPU (SetGPUPlaintextEncoding).
    bool gpu_plaintext_encoding = true;
    /// @brief Self reference to enable shared_from_this-like behavior.
    std::weak_ptr<CryptoContextImpl<DCRTPoly>> self_reference;
    /// @brief Multiplicative depth of the context.
    uint32_t multiplicative_depth = 0;
    /// @brief Rotation indexes for which rotation keys are available.
    std::vector<int32_t> rotation_indexes;
    /// @brief Bootstrap slots available.
    std::vector<uint32_t> slots_bootstrap;
    /// @brief Secret key distribution.
    SecretKeyDist keyDist = UNIFORM_TERNARY;
    /// @brief Rotation-key VRAM budget in bytes, applied to the GPU context in LoadContext();
    /// SIZE_MAX means unlimited. See SetRotationKeyCache().
    size_t rotation_key_cache_bytes = SIZE_MAX;
    /// @brief VRAM budget in bytes, SIZE_MAX for none. See SetVRAMBudget().
    size_t vram_budget_bytes = SIZE_MAX;
    /// @brief {device, id} of the allocator reclaimers LoadContext() registered.
    std::vector<std::pair<int, int>> vram_reclaimers;
    /// @brief Bootstrap-precomputation VRAM budget in bytes, applied to the GPU context in
    /// LoadContext(); SIZE_MAX means unlimited. See SetBootstrapCache().
    size_t bootstrap_cache_bytes = SIZE_MAX;
    /// @brief Bootstrapping modes each slot count was set up for. A slot count holds at most one
    /// regular mode (STANDARD or STC_FIRST, which share OpenFHE's regular precomputation) and,
    /// independently, FEFBT: the two families fold different overflow bounds into CoeffsToSlots,
    /// so each keeps its own precomputation (see bootstrap_precom).
    std::map<uint32_t, std::set<fideslib::BootstrapMode>> bootstrap_mode;
    /// @brief The OpenFHE precomputation (std::shared_ptr<lbcrypto::CKKSBootstrapPrecom>) each
    /// (slot count, mode) setup built. OpenFHE itself keeps one entry per slot count
    /// (m_bootPrecomMap[slots]), so the one an operation needs is installed there before OpenFHE
    /// reads it (InstallBootstrapPrecomputation).
    std::map<std::pair<uint32_t, fideslib::BootstrapMode>, std::any> bootstrap_precom;
    /// @brief The (slot count, mode) pairs EvalBootstrapKeyGen generated keys for (see
    /// BootstrapModeHasKeys).
    std::set<std::pair<uint32_t, fideslib::BootstrapMode>> bootstrap_keyed;

  private:
    // ---- Bootstrapping guardrails and per-mode precomputations ----

    /// @brief Register @p mode for @p slot, throwing if it conflicts with a mode already set up,
    /// and keep the OpenFHE precomputation the setup just built for it.
    void RecordBootstrapMode(uint32_t slot, fideslib::BootstrapMode mode);
    /// @brief Throw if @p slot is already configured for a regular mode other than @p mode
    /// (STANDARD and STC_FIRST share OpenFHE's regular precomputation). Called before a setup
    /// mutates OpenFHE's precomputation entry.
    void CheckBootstrapModeConflict(uint32_t slot, fideslib::BootstrapMode mode) const;
    /// @brief Throw unless @p slot is configured for one of @p allowed, and install the
    /// precomputation of that mode in OpenFHE's entry for @p slot. `who` names the caller.
    void SelectBootstrapMode(uint32_t slot, std::initializer_list<fideslib::BootstrapMode> allowed, const char* who);
    /// @brief Put the precomputation set up for (@p slot, @p mode) back in OpenFHE's entry for
    /// @p slot, where OpenFHE's evaluators, key generation and the GPU upload read it. No-op when
    /// no such precomputation was recorded (e.g. after deserialization).
    void InstallBootstrapPrecomputation(uint32_t slot, fideslib::BootstrapMode mode);
    /// @brief Install the regular (STANDARD / STC_FIRST) precomputation of @p slot, if one was set
    /// up, before a CPU EvalBootstrap*; otherwise leave OpenFHE's entry alone.
    void InstallRegularBootstrapPrecomputation(uint32_t slot);
    /// @brief Whether LoadContext uploads (@p slot, @p mode): true when EvalBootstrapKeyGen covered
    /// it, or when it never ran for @p slot in this process (keys loaded from elsewhere, e.g.
    /// deserialized), in which case the keys are assumed present as before. False for a mode set up
    /// after the slot's last EvalBootstrapKeyGen.
    bool BootstrapModeHasKeys(uint32_t slot, fideslib::BootstrapMode mode) const;
    /// @brief Throw unless @p slot has any bootstrapping precomputation.
    void RequireBootstrapPrecomputation(uint32_t slot, const char* who) const;
    /// @brief Resolve the slot count a setup call will register (0 => full packing M/4).
    uint32_t ResolveBootstrapSlots(uint32_t slots) const;

    /// @brief Append to rotation_indexes the steps not already listed, so LoadContext uploads
    /// each rotation key once.
    void AddRotationIndexes(const std::vector<int32_t>& steps);

  public:
    // ---- Copy helpers ----

    uint32_t CopyDeviceCiphertext(const CiphertextImpl<DCRTPoly>& ct);

    // --- Map Handling ----

    /// @brief  Registry of plaintexts stored on the GPU (opaque types).
    std::unordered_map<uint32_t, std::shared_ptr<void>> device_plaintexts;
    /// @brief  Registry of ciphertexts stored on the GPU (opaque types).
    std::unordered_map<uint32_t, std::shared_ptr<void>> device_ciphertexts;
    /// @brief Next available handle for GPU objects. Zero is reserved as a null handle.
    uint32_t next_gpu_handle = 1;

    /// @brief Plaintext VRAM budget in bytes; SIZE_MAX means unlimited. See SetPlaintextCache().
    size_t plaintext_cache_bytes = SIZE_MAX;
    /// @brief VRAM bytes held by the plaintexts currently in `device_plaintexts`.
    size_t plaintext_resident_bytes = 0;
    size_t plaintext_loaded_bytes = 0;
    size_t plaintext_reloaded_bytes = 0;

    /// @brief Cache bookkeeping for one device plaintext.
    struct PlaintextCacheEntry {
        /// @brief The api-level plaintext owning this handle, so eviction can mark it unloaded.
        std::weak_ptr<PlaintextImpl> owner;
        /// @brief VRAM bytes the device plaintext held when it was loaded.
        size_t bytes = 0;
        /// @brief This handle's position in `plaintext_lru`.
        std::list<uint32_t>::iterator lru;
    };

    std::unordered_map<uint32_t, PlaintextCacheEntry> plaintext_cache;
    /// @brief Handles by recency of use, most recent first; eviction takes from the back.
    std::list<uint32_t> plaintext_lru;
    /// @brief Handles the cache must never evict. See PinPlaintext().
    std::unordered_set<uint32_t> plaintext_pinned;
    /// @brief Depth of active PlaintextCacheHold scopes; eviction is deferred while > 0.
    int plaintext_cache_hold = 0;

    /// @brief Start tracking a freshly loaded device plaintext as the most recently used one.
    void TrackPlaintext(uint32_t handle, const Plaintext& pt, size_t bytes);
    /// @brief Stop tracking a device plaintext that is about to leave `device_plaintexts`.
    void UntrackPlaintext(uint32_t handle);
    /// @brief Mark a device plaintext as the most recently used one.
    void TouchPlaintext(uint32_t handle);
    /// @brief Drop one device plaintext, marking its Plaintext unloaded so the next operation
    /// re-uploads it. Returns false if the handle isn't tracked.
    bool OffloadPlaintextHandle(uint32_t handle);
    /// @brief Evict least-recently-used plaintexts until the budget is met, never touching
    /// `protect`, a pinned handle, or anything at all while a PlaintextCacheHold is active.
    void EnforcePlaintextBudget(uint32_t protect = 0);

    /// @brief Ciphertext VRAM budget in bytes; SIZE_MAX means unlimited. See SetCiphertextCache().
    size_t ciphertext_cache_bytes = SIZE_MAX;
    /// @brief VRAM bytes held by the resident (non-offloaded) device ciphertexts.
    size_t ciphertext_resident_bytes = 0;

    /// @brief Cache bookkeeping for one device ciphertext. Unlike a plaintext, an evicted
    /// ciphertext stays registered -- it keeps a host snapshot and its handle stays valid --
    /// so entries outlive eviction and only leave the LRU while offloaded.
    struct CiphertextCacheEntry {
        /// @brief VRAM bytes as of the last use; re-read on every use, since key-switching
        /// grows and frees a ciphertext's special limbs. (Descending levels does not shrink
        /// it: FIDESlib keeps the limbs -- see RNSPoly::limbBytes.)
        size_t bytes = 0;
        /// @brief False while the ciphertext is offloaded to host RAM.
        bool resident = true;
        /// @brief Position in `ciphertext_lru`; only valid while `resident`.
        std::list<uint32_t>::iterator lru;
    };

    std::unordered_map<uint32_t, CiphertextCacheEntry> ciphertext_cache;
    /// @brief Resident handles by recency of use, most recent first; eviction takes from the back.
    std::list<uint32_t> ciphertext_lru;
    /// @brief Handles the cache must never evict. See PinCiphertext().
    std::unordered_set<uint32_t> ciphertext_pinned;

    /// @brief Start tracking a freshly registered device ciphertext as the most recently used.
    void TrackCiphertext(uint32_t handle, size_t bytes);
    /// @brief Stop tracking a device ciphertext that is about to leave `device_ciphertexts`.
    void UntrackCiphertext(uint32_t handle);
    /// @brief Mark a device ciphertext as the most recently used one and refresh its size,
    /// re-entering it into the LRU if it was offloaded.
    void TouchCiphertext(uint32_t handle, size_t bytes);
    /// @brief Drop a device ciphertext's accounting after it was offloaded to host RAM.
    void MarkCiphertextOffloaded(uint32_t handle);
    /// @brief Offload one device ciphertext on the cache's behalf. Returns false if it is
    /// untracked, already offloaded, or in the extended basis mid-key-switch (which cannot be
    /// snapshotted) -- eviction then moves on to the next candidate.
    bool OffloadCiphertextForCache(uint32_t handle);
    /// @brief Evict least-recently-used ciphertexts until the budget is met, never touching
    /// `protect` or a pinned handle, leaving `room` bytes under the VRAM budget. Called from
    /// LoadCiphertext() and MakeRoomForRotations() and nowhere else in the operation path:
    /// operations hold raw pointers to device ciphertexts across fetches, so eviction is only
    /// safe before an operation has taken any of them.
    void EnforceCiphertextBudget(uint32_t protect = 0, size_t room = 0);
    /// @brief Set the allocator budget of every device from vram_budget_bytes.
    void ApplyVRAMBudget();
    /// @brief The allocator's reclaimer: evict plaintexts (unless an operation holds them), then rotation keys and
    /// bootstrap matrices no operation needs, until about `bytes` are freed. Returns the bytes evicted.
    size_t ReclaimVRAM(size_t bytes);

    uint32_t RegisterDevicePlaintext(std::shared_ptr<void>&& p);
    uint32_t RegisterDeviceCiphertext(std::shared_ptr<void>&& c);
    std::shared_ptr<void>& GetDevicePlaintext(uint32_t handle);
    std::shared_ptr<void>& GetDeviceCiphertext(uint32_t handle);
    bool EvictDevicePlaintext(uint32_t handle);
    bool EvictDeviceCiphertext(uint32_t handle);

    void Synchronize() const;

    static std::vector<int> GetConvolutionTransformRotationIndices(int rowSize, int bStep, int stride, uint32_t gStep);
};

/// @brief RAII guard that defers plaintext cache eviction to the end of the scope, and runs it
/// there. Every operation that fetches device plaintexts takes one: an operation may hold
/// several of them (the convolution transforms keep raw pointers to a whole batch), and an
/// eviction triggered by loading one of them would free a plaintext whose consuming kernels
/// have not been enqueued yet. Loads still happen inside the scope, they just never evict, so
/// the budget is met again as soon as the operation returns.
struct PlaintextCacheHold {
    CryptoContextImpl<DCRTPoly>& cc;

    explicit PlaintextCacheHold(CryptoContextImpl<DCRTPoly>& cc_) : cc(cc_) {
        ++cc.plaintext_cache_hold;
    }

    ~PlaintextCacheHold() {
        if (--cc.plaintext_cache_hold == 0) {
            try {
                cc.EnforcePlaintextBudget();
            } catch (...) {
                // A destructor must not throw; the budget is soft and gets enforced again on
                // the next load anyway.
            }
        }
    }

    PlaintextCacheHold(const PlaintextCacheHold&) = delete;
    PlaintextCacheHold& operator=(const PlaintextCacheHold&) = delete;
};

} // namespace fideslib

#endif // API_CRYPTOCONTEXT_HPP
