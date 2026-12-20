//
// Created by carlosad on 26/09/24.
//

#include "CKKS/Context.cuh"
#include "CKKS/KeySwitchingKey.cuh"
#include "CKKS/RNSPoly.cuh"
#include <chrono>
#include <cstring>
#include <set>
#include <utility>
#include <source_location>
#include <stdexcept>
#if defined(__clang__)
#include <experimental/source_location>
using sc = std::experimental::source_location;
// constexpr int PREFIX_SIZE = 0;
#else
#include <source_location>
using sc = std::source_location;
// constexpr int PREFIX_SIZE = 23;
#endif

namespace FIDESlib::CKKS {

void KeySwitchingKey::Initialize(RawKeySwitchKey& rkk, const bool lazy) {
    CudaNvtxRange r(std::string{ sc::current().function_name() }.substr());
    CKKS::SetCurrentContext(cc);
    keyID = rkk.keyid;

    if (lazy) {
        // Rotation-key VRAM cache active: keep only the host snapshot. The limbs are
        // generated on first use (ensureResident), so creating a full set of rotation
        // keys never spikes VRAM by sum(key sizes).
        size_t rows = 0, n = 0;
        for (const auto& poly : rkk.r_key)
            for (const auto& digit : poly)
                for (const auto& limb : digit) {
                    n = limb.size();
                    ++rows;
                }
        snapshot.rows = HostRows(rows, n);
        snapshot.moduli = rkk.r_key_moduli;
        snapshot.first_row.assign(rkk.r_key.size(), {});
        size_t row = 0;
        for (size_t p = 0; p < rkk.r_key.size(); ++p) {
            for (const auto& digit : rkk.r_key[p]) {
                snapshot.first_row[p].push_back(row);
                for (const auto& limb : digit) {
                    if (limb.size() != n)
                        throw std::invalid_argument("KeySwitchingKey: limbs of different lengths");
                    std::memcpy(snapshot.rows.row(row++), limb.data(), n * sizeof(uint64_t));
                }
            }
        }
        has_snapshot = true;
        resident = false;
    } else {
        loadLimbs(rkk);
        resident = true;
    }
    limb_bytes = computeLimbBytes();
}

void KeySwitchingKey::allocateLimbs() {
    a.generateDecompAndDigit(true);
    b.generateDecompAndDigit(true);
    if (cc->GPUid.size() > 1) {
        a.grow(cc->L, false, true);
        b.grow(cc->L, false, true);
    }
}

void KeySwitchingKey::synchronizeDevices() {
    int current;
    cudaGetDevice(&current);
    for (int dev : std::set<int>(cc->GPUid.begin(), cc->GPUid.end())) {
        cudaSetDevice(dev);
        cudaDeviceSynchronize();
    }
    cudaSetDevice(current);
}

void KeySwitchingKey::loadLimbs(RawKeySwitchKey& rkk) {
    allocateLimbs();
    a.loadDecompDigit(rkk.r_key[0], rkk.r_key_moduli[0]);
    b.loadDecompDigit(rkk.r_key[1], rkk.r_key_moduli[1]);

    synchronizeDevices();
}

std::vector<std::vector<const uint64_t*>> KeySwitchingKey::snapshotRows(const size_t p) const {
    std::vector<std::vector<const uint64_t*>> rows(snapshot.moduli.at(p).size());
    for (size_t d = 0; d < rows.size(); ++d)
        for (size_t l = 0; l < snapshot.moduli[p][d].size(); ++l)
            rows[d].push_back(snapshot.rows.row(snapshot.first_row[p][d] + l));
    return rows;
}

void KeySwitchingKey::loadLimbsFromSnapshot() {
    allocateLimbs();
    RNSPoly* polys[2] = { &a, &b };
    for (size_t p = 0; p < 2; ++p) {
        polys[p]->loadDecompDigit(snapshotRows(p), snapshot.rows.rowWords(), snapshot.moduli[p]);
    }
    // The copies read straight from the pinned snapshot: wait for them before returning.
    synchronizeDevices();
}

size_t KeySwitchingKey::computeLimbBytes() const {
    size_t bytes = 0;
    const bool multi_gpu = cc->GPUid.size() > 1;
    for (size_t g = 0; g < cc->GPUid.size(); ++g) {
        for (const auto& grp : cc->decompMeta.at(g))
            for (const auto& rec : grp)
                bytes += (size_t)cc->N * (rec.type == U32 ? 4 : 8);
        for (const auto& grp : cc->digitMeta.at(g))
            for (const auto& rec : grp)
                bytes += (size_t)cc->N * (rec.type == U32 ? 4 : 8);
        if (multi_gpu) {
            // grow(L, false, true) allocates the regular limbs too (multi-GPU keys only).
            for (const auto& rec : cc->meta.at(g))
                bytes += (size_t)cc->N * (rec.type == U32 ? 4 : 8);
        }
    }
    return 2 * bytes; // a and b have identical shape
}

void KeySwitchingKey::offload() {
    CudaNvtxRange r(std::string{ sc::current().function_name() }.substr());
    if (!resident) {
        return;
    }
    if (upload != nullptr && cc->GPUid.size() == 1) {
        // a prefetch may still be landing: the pool hands the limbs out again after it, with no host wait
        GPUpoolWait(cc->GPUid[0], upload);
        cudaEventDestroy(upload);
        upload = nullptr;
    }
    awaitUpload();
    assert(has_snapshot && "Key without a host snapshot cannot be offloaded");
    CKKS::SetCurrentContext(cc);
    // KSK limbs are read by kernels enqueued on other partitions'/auxiliary streams (dotKSK waits on the ksk's stream but
    // launches elsewhere, fused hoisting collects keys before launching): the limbs are reused only after a fence over
    // every stream, or a full drain with several GPUs
    for (int dev : cc->GPUid) {
        if (cc->GPUid.size() == 1) {
            GPUfence(dev);
        } else {
            cudaSetDevice(dev);
            cudaDeviceSynchronize();
        }
    }
    for (RNSPoly* poly : { &a, &b }) {
        for (auto& g : poly->GPU)
            g.freeDecompDigitLimbs();
        if (cc->GPUid.size() > 1) {
            // Regular limbs allocated by grow() in the multi-GPU path.
            poly->freeGPU();
        }
    }
    resident = false;
}

void KeySwitchingKey::ensureResident() {
    if (resident) {
        awaitUpload();
        return;
    }
    assert(has_snapshot && "Key without a host snapshot cannot be reloaded");
    CudaNvtxRange r(std::string{ sc::current().function_name() }.substr());
    CKKS::SetCurrentContext(cc);
    const auto t0 = std::chrono::steady_clock::now();
    loadLimbsFromSnapshot();
    cc->key_sync_loads += 1;
    cc->key_sync_bytes += limbBytes();
    cc->key_sync_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    resident = true;
}

void KeySwitchingKey::prefetch(cudaStream_t copy) {
    if (resident) {
        return;
    }
    assert(has_snapshot && "Key without a host snapshot cannot be prefetched");
    CudaNvtxRange r(std::string{ sc::current().function_name() }.substr());
    CKKS::SetCurrentContext(cc);
    allocateLimbs();
    // the copies write memory the pool may have just recycled: they wait for its previous users
    if (cc->GPUid.size() == 1)
        GPUorderAfterPool(cc->GPUid[0], copy);
    // a and b share their shape, so b goes the way a went
    const bool async = cc->GPUid.size() == 1 && a.GPU[0].loadDecompDigitAsync(snapshotRows(0), snapshot.rows.rowWords(), snapshot.moduli[0], copy);
    if (async) {
        [[maybe_unused]] const bool both = b.GPU[0].loadDecompDigitAsync(snapshotRows(1), snapshot.rows.rowWords(), snapshot.moduli[1], copy);
        assert(both);
    } else {
        a.loadDecompDigit(snapshotRows(0), snapshot.rows.rowWords(), snapshot.moduli[0]);
        b.loadDecompDigit(snapshotRows(1), snapshot.rows.rowWords(), snapshot.moduli[1]);
        synchronizeDevices();
        cc->key_sync_loads += 1;
        cc->key_sync_bytes += limbBytes();
    }
    if (async) {
        cudaEventCreateWithFlags(&upload, cudaEventDisableTiming);
        cudaEventRecord(upload, copy);
        cc->key_prefetches += 1;
    }
    resident = true;
}

void KeySwitchingKey::awaitUpload() {
    if (upload == nullptr) {
        return;
    }
    const auto t0 = std::chrono::steady_clock::now();
    cudaEventSynchronize(upload);
    cudaEventDestroy(upload);
    upload = nullptr;
    cc->key_wait_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

void KeySwitchingKey::InitializeSparse(RawKeySwitchKey& rkk) {
    CudaNvtxRange r(std::string{ sc::current().function_name() }.substr());
    CKKS::SetCurrentContext(cc);
    keyID = rkk.keyid;

    // rkk.r_key[0] = a, rkk.r_key[1] = b, each over Ql*P' (limbs of the DCRTPoly in order
    // q0, p'_0, ...). RNSPoly::load routes the limbs by matching moduli against the context's
    // Q and special bases, so this places q0 in the Q limb and the p'_j in the special limbs.
    assert(!rkk.r_key.empty() && !rkk.r_key[0].empty());
    a.load(rkk.r_key[0][0], rkk.r_key_moduli[0][0]);
    b.load(rkk.r_key[1][0], rkk.r_key_moduli[1][0]);

    cudaDeviceSynchronize();
}

KeySwitchingKey::KeySwitchingKey(Context& cc)
: my_range(loc, LIFETIME), keyID(""), cc((assert(cc != nullptr), CudaNvtxStart(std::string{ sc::current().function_name() }.substr()), cc)),
  a(*cc, -1, false, true), b(*cc, -1, false, true) {
    CudaNvtxStop();
    a.onSizeChanged = [] { CudaNvtxLifetimeRefresh(KeySwitchingKey::loc); };
    b.onSizeChanged = [] { CudaNvtxLifetimeRefresh(KeySwitchingKey::loc); };
    CudaNvtxLifetimeRegisterBytes(loc, this, [this] { return this->getMemoryUsage(); });
    /*
if (cc.GPUid.size() > 1) {
for (int j = 0; j < cc.dnum; ++j) {
            mgpu_a.emplace_back(cc, -1);
            mgpu_b.emplace_back(cc, -1);
}
}
*/
}

KeySwitchingKey::KeySwitchingKey(KeySwitchingKey&& k) noexcept
: my_range(std::move(k.my_range)), keyID(std::move(k.keyID)), cc(k.cc), a(std::move(k.a)), b(std::move(k.b)), snapshot(std::move(k.snapshot)),
  resident(k.resident), has_snapshot(k.has_snapshot), limb_bytes(k.limb_bytes), upload(std::exchange(k.upload, nullptr)) {
    // Carry the NVTX lifetime registration over to the destination object.
    CudaNvtxLifetimeUnregisterBytes(loc, &k);
    a.onSizeChanged = [] { CudaNvtxLifetimeRefresh(KeySwitchingKey::loc); };
    b.onSizeChanged = [] { CudaNvtxLifetimeRefresh(KeySwitchingKey::loc); };
    CudaNvtxLifetimeRegisterBytes(loc, this, [this] { return this->getMemoryUsage(); });
}

KeySwitchingKey::~KeySwitchingKey() {
    // the limbs go back to the pool below, so an upload still writing them has to land first
    if (upload != nullptr) {
        cudaEventSynchronize(upload);
        cudaEventDestroy(upload);
    }
    // Drop the registry entry while both members (a, b) are still alive.
    CudaNvtxLifetimeUnregisterBytes(loc, this);
}

uint64_t KeySwitchingKey::getMemoryUsage() const {
    return a.getBytes() + b.getBytes();
}
} // namespace FIDESlib::CKKS
