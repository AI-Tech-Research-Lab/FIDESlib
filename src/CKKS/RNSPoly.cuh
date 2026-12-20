//
// Created by carlosad on 16/03/24.
//

#ifndef FIDESLIB_CKKS_RNSPOLY_CUH
#define FIDESLIB_CKKS_RNSPOLY_CUH

#include "CKKS/LimbPartition.cuh"
#include "CudaUtils.cuh"
#include <vector>

namespace FIDESlib::CKKS {
class KeySwitchingKey;

class RNSPoly {
    const uint64_t uid;
    ContextData& cc;
    int level;
    bool modUp = false;

  public:
    std::vector<LimbPartition> GPU;

    // Optional callback fired whenever this polynomial (re)allocates or frees GPU limb buffers so a
    // tracking owner can keep its NVTX lifetime stats fresh. It must not capture anything beyond the
    // owner's lifetime label: RNSPolys can outlive their owner through the aux-poly pool.
    std::function<void()> onSizeChanged;

    /** Total bytes currently held in GPU buffers (main + special + decomp/digit + gather limbs). */
    uint64_t getBytes() const;

    explicit RNSPoly(ContextData& context, int level = -1, bool single_malloc = false, bool def_stream = false);
    explicit RNSPoly(ContextData& context, const std::vector<std::vector<uint64_t>>& data);
    RNSPoly(RNSPoly&& src) noexcept;

    void grow(int level, bool single_malloc = false, bool constant = false, int num_elems = -1);

    void load(const std::vector<std::vector<uint64_t>>& data, const std::vector<uint64_t>& moduli);

    void store(std::vector<std::vector<uint64_t>>& data);

    bool isModUp() const;
    void SetModUp(bool newValue);

    void scaleByP();

    int32_t getLevel() const;

    void add(const RNSPoly& p, int slots);
    void add(const RNSPoly& a, const RNSPoly& b, int slots_b);

    void sub(const RNSPoly& p, int slots);

    void multPt(const RNSPoly& p, bool rescale, int slots);

    void modup();

    template <ALGO algo = ALGO_SHOUP> void moddown(bool ntt = true, bool free = true, int aux_num = 0);

    // Exact HPS mod-down (sparse secret-encapsulation key switch); single-GPU only.
    template <ALGO algo = ALGO_SHOUP> void exactModdown(bool ntt = true, bool free = true, int aux_num = 0);
    int automorph_index_precomp(int idx, int num_elems) const;

    void rescale(int slots);

    void sync();

    /** Order each partition's main stream after the work pending on its limb and special-limb
     * streams. Unlike sync(), the host does not wait: work enqueued on the main streams afterwards
     * runs after that work. */
    void waitLimbStreams();

    void freeSpecialLimbs();

    template <ALGO algo = ALGO_SHOUP> void NTT(int batch, bool sync);

    template <ALGO algo = ALGO_SHOUP> void INTT(int batch, bool sync);

    // std::array<RNSPoly, 2> dotKSK(const KeySwitchingKey& ksk);

    void generateSpecialLimbs(bool zero_out, bool for_communication);

    void multElement(const RNSPoly& poly, int slots);

    // Pointwise multiply over the full Q*P' basis (Q limbs and special limbs), for the sparse
    // secret-encapsulation key switch which multiplies the extended ciphertext by the key
    // directly (no RNS digit decomposition).
    void multElementAll(const RNSPoly& poly, int slots);

    // Exact Ql -> Ql*P' extension of a single-limb (level 0) polynomial: INTT, centred lift of
    // limb 0 into every special limb, NTT. Marks the result as modUp.
    void extendToSparseP();

    void generateDecompAndDigit(bool iskey);

    void mult1AddMult23Add4(const RNSPoly& poly1, const RNSPoly& poly2, const RNSPoly& poly3, const RNSPoly& poly4);

    void mult1Add2(const RNSPoly& poly1, const RNSPoly& poly2);

    void loadDecompDigit(const std::vector<std::vector<std::vector<uint64_t>>>& data, const std::vector<std::vector<uint64_t>>& moduli);
    /** Same, from host pointers of `n` words per limb ([digit][limb]); pinned rows upload
     * asynchronously and must outlive the copy. */
    void loadDecompDigit(const std::vector<std::vector<const uint64_t*>>& data, size_t n, const std::vector<std::vector<uint64_t>>& moduli);

    void dotKSKinto(RNSPoly& acc, const RNSPoly& ksk, const RNSPoly* limbsrc = nullptr);

    void multElement(const RNSPoly& poly1, const RNSPoly& poly2, int slots_p2);

    void multModupDotKSK(RNSPoly& c1, const RNSPoly& c1tilde, RNSPoly& c0, const RNSPoly& c0tilde, const KeySwitchingKey& key);

    void automorph(const int idx, RNSPoly* src, int slots, const int br = 1);

    RNSPoly& dotKSKInPlace(const KeySwitchingKey& ksk, RNSPoly* limb_src);

    void hoistedRotationFused(std::vector<int> indexes,
        std::vector<RNSPoly*>& c0,
        std::vector<RNSPoly*>& c1,
        const std::vector<RNSPoly*>& ksk_a,
        const std::vector<RNSPoly*>& ksk_b,
        const RNSPoly& src_c0,
        const RNSPoly& src_c1);

    /** Change the polynomial level only superficially, be very careful as this should only be used for lower
     * level optimizations.
     */
    void setLevel(const int level);
    void modupInto(RNSPoly& poly);
    RNSPoly& dotKSKInPlaceFrom(RNSPoly& poly, const KeySwitchingKey& ksk, const RNSPoly* limbsrc = nullptr);
    void multScalar(std::vector<uint64_t>& vector1);
    void squareElement(const RNSPoly& poly);
    void binomialSquareFold(RNSPoly& c0_res, const RNSPoly& c2_key_switched_0, const RNSPoly& c2_key_switched_1);
    void addScalar(std::vector<uint64_t>& vector1);
    void subScalar(std::vector<uint64_t>& vector1);
    void copy(const RNSPoly& poly, bool constant, int num_elems);
    void dropToLevel(int level);

    /** Release all limb device memory on every GPU partition, leaving the polynomial
     * in a valid, empty (level == -1) state that load()/grow() can repopulate from
     * scratch. Does not touch special/decomp/digit/gather limbs. Idempotent. */
    void freeGPU();

    /** Device bytes this polynomial currently holds: the owned payload+scratch of every
     * limb it has generated (regular, special, decomp, digit and gather) on every GPU
     * partition, plus the partition-level single limb buffer when one is in use. Limbs that
     * are views into a partition buffer report zero on their own, so nothing is counted
     * twice; the special/decomp/digit/gather single buffers of the key-switching paths are
     * not tracked (their sizes are not recorded at allocation) and are not counted. Changes
     * as the polynomial grows limbs or frees them, so re-read it rather than caching the
     * value -- but note that dropping the *level* frees nothing: the limb release in
     * dropToLevel() is disabled (`if (0 && ...)`), so a polynomial keeps its footprint all
     * the way down. */
    [[nodiscard]] size_t limbBytes() const;

    /** Free the DECOMP/DIGIT limbs of every GPU partition (see
     * LimbPartition::freeDecompDigitLimbs). Leaves the polynomial regenerable via
     * generateDecompAndDigit(); does not touch regular limbs nor the level. Idempotent. */
    void freeDecompDigitGPU();
    void addMult(const RNSPoly& poly, const RNSPoly& poly1, int slots);
    void broadcastLimb0();
    void evalLinearWSum(uint32_t i, std::vector<const RNSPoly*>& vector1, std::vector<uint64_t>& vector2, bool with_bias = false);
    void evalLinearWSumComplex(uint32_t n, std::vector<const RNSPoly*>& vec, std::vector<uint64_t>& w, bool with_bias);
    void loadConstant(const std::vector<std::vector<uint64_t>>& vector1, const std::vector<uint64_t>& vector2, int slots = -1, bool compress = false);
    /** Load already compressed, optionally pinned rows of 2*slots words. The caller
     * must keep them alive until all upload streams have completed. With `copy` (one GPU, 64-bit limbs)
     * every copy goes on that stream, after the pool's handoffs, instead of on the limbs' streams. */
    void loadConstant(const std::vector<const uint64_t*>& rows, size_t n, const std::vector<uint64_t>& moduli, int slots = -1, bool compress = false,
                      cudaStream_t copy = nullptr);
    void rotateModupDotKSK(RNSPoly& poly, RNSPoly& poly1, const KeySwitchingKey& key);
    void squareModupDotKSK(RNSPoly& c0, RNSPoly& c1, const KeySwitchingKey& key);
    void generatePartialSpecialLimbs(int slots);
    void dotKSKfused(RNSPoly& out2, const RNSPoly& digitSrc, const RNSPoly& ksk_a, const RNSPoly& ksk_b, const RNSPoly* source);
    void dotProductPt(RNSPoly& c1, const std::vector<const RNSPoly*>& c0s, const std::vector<const RNSPoly*>& c1s, const std::vector<const RNSPoly*>& pts, bool ext, int slots);
    RNSPoly& dotProduct(RNSPoly& c1,
        const RNSPoly& kskb,
        const RNSPoly& kska,
        const std::vector<const RNSPoly*>& c0in,
        const std::vector<const RNSPoly*>& c1in,
        const std::vector<const RNSPoly*>& d0in,
        const std::vector<const RNSPoly*>& d1in,
        bool ext_in,
        bool ext_out);
    void gatherAllLimbs();
    void generateGatherLimbs();
    void copyShallow(const RNSPoly& poly);
    RNSPoly& modup_ksk_moddown_mgpu(const KeySwitchingKey& key, bool moddown);
    void rescaleDouble(RNSPoly& poly);

    void multNoModdownEnd(RNSPoly& c0, const RNSPoly& bc0, const RNSPoly& bc1, const RNSPoly& in, const RNSPoly& aux);

    void binomialMult(RNSPoly& c1, RNSPoly& in, const RNSPoly& d0, const RNSPoly& d1, bool moddown, bool square);

    static void evalLinearWSumMultiple(int max_n, const std::vector<const RNSPoly*>& in, const std::vector<RNSPoly*>& out, const std::vector<uint64_t>& elem, bool isC1);
    static void evalLinearWSumComplexMultiple(int max_n, const std::vector<const RNSPoly*>& in, const std::vector<RNSPoly*>& out, std::vector<uint64_t>& w, bool isC1);
    static void multScalarBatchManyToOne(std::vector<RNSPoly*>& polya,
        const std::vector<std::vector<unsigned long int>>& vector,
        const std::vector<std::vector<unsigned long int>>& vectors,
        int stride,
        double usage);
    static void addScalarBatchManyToOne(std::vector<RNSPoly*>& polya, const std::vector<std::vector<unsigned long int>>& vector, int stride, double usage);
    static void multPtBatchManyToOne(std::vector<RNSPoly*>& polya, const std::vector<RNSPoly*>& polyb, int stride, double usage);
    static void addBatchManyToOne(std::vector<RNSPoly*>& polya, const std::vector<RNSPoly*>& polyb, int stride, double usage, bool sub, bool exta, bool extb);

    static void
    LTdotProductPtBatch(std::vector<RNSPoly*>& out, const std::vector<RNSPoly*>& in, const std::vector<RNSPoly*>& pt, int bStep, int gStep, int stride, double usage, bool ext, int pt_slots);
    static void fusedHoistedRotateBatch(std::vector<RNSPoly*>& out,
        const std::vector<RNSPoly*>& in,
        const std::vector<RNSPoly*>& ksk_a,
        const std::vector<RNSPoly*>& ksk_b,
        const std::vector<int>& indexes,
        int stride,
        double usage,
        bool c0_modup);
};
} // namespace FIDESlib::CKKS
#endif // FIDESLIB_CKKS_RNSPOLY_CUH
