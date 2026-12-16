#include "Planner.hpp"
#include "Diagnostics.hpp"
#include "CryptoContext.hpp"
#include "CKKS/Ciphertext.cuh"
#include <openfhe.h>
#include "CKKS/Context.cuh"
#include "CKKS/KeySwitchingKey.cuh"
#include "CKKS/BootstrapPrecomputation.cuh"
#include <algorithm>
#include <deque>
#include <stdexcept>

namespace fideslib::memory {
struct CipherAccess {
    static auto& state(FIDESlib::CKKS::Ciphertext& ct) { return ct.state; }
};

// Every exit drains DMA before another execution can reuse the staging tables.
struct TransferStorage {
    FIDESlib::HostRows tables;
};

void measureStaging(const Plans& plans, MemoryStats& stats) {
    if (plans.storage) {
        const auto& t = plans.storage->tables;
        const auto bytes = t.rows() * t.rowWords() * sizeof(uint64_t);
        stats.stagingHostBytes += bytes;
        if (t.pinned())
            stats.pinnedHostBytes += bytes;
    }
}

namespace {
using namespace FIDESlib;
using namespace FIDESlib::CKKS;
using KeySet = Precomputations::KeyPrecomputations;

// Follow the library's fail-fast policy for CUDA failures, including cleanup.
// A wrong prediction is a normal cache miss and never reaches this handler.
void check(cudaError_t result) {
    if (result != cudaSuccess)
        ReportCudaFailure(result, __FILE__, __LINE__);
}

struct DeviceGuard {
    int previous;
    explicit DeviceGuard(int device) {
        check(cudaGetDevice(&previous));
        check(cudaSetDevice(device));
    }
    ~DeviceGuard() { check(cudaSetDevice(previous)); }
};

struct Fence {
    cudaEvent_t event = nullptr;
    Fence() { check(cudaEventCreateWithFlags(&event, cudaEventDisableTiming)); }
    Fence(const Fence&) = delete;
    ~Fence() { check(cudaEventDestroy(event)); }
    void record(cudaStream_t stream) { check(cudaEventRecord(event, stream)); }
    void wait(cudaStream_t stream) const { check(cudaStreamWaitEvent(stream, event, 0)); }
    void waitForHost(size_t& waits) const {
        if (!ready()) {
            ++waits;
            check(cudaEventSynchronize(event));
        }
    }
    bool ready() const {
        const auto status = cudaEventQuery(event);
        if (status == cudaErrorNotReady)
            return false;
        check(status);
        return true;
    }
};

struct Upload {
    Fence allocated;
    std::shared_ptr<Fence> ready;
    bool submitted = false;
    bool unused = false;
};

struct Binding {
    BootCacheBlock* block = nullptr;
    std::vector<FIDESlib::CKKS::Plaintext>* matrix = nullptr;
    std::shared_ptr<HostRows> parked;
    std::unique_ptr<Fence> tablesRead;
    std::shared_ptr<FIDESlib::CKKS::Ciphertext> source;
    std::shared_ptr<void> keep;
    KeySet* set = nullptr;
    KeySwitchingKey* key = nullptr;
    size_t tableOffset = 0;
    std::unique_ptr<Upload> upload;
};

// One staging row per table. Allocation and validation of BOTH polynomials
// precede the first DMA. No pointers into temporary host vectors are enqueued.
struct Payload {
    LimbPartition::KeyRows rows;
    struct Table {
        void** destination;
        void** source;
        size_t count;
    };
    std::vector<Table> tables;
    void prepare(KeySwitchingKey& key, size_t p, HostRows& staging, size_t offset) {
        auto& g = (p ? key.b : key.a).GPU.front();
        if (!g.s.ev)
            g.s.init();
        auto table = [&] { return reinterpret_cast<void**>(staging.row(offset++)); };
        auto prepareGroup = [&](auto& meta, auto& limbs, auto& ptrs) {
            for (size_t i = 0; i < meta.size(); ++i) {
                const size_t count = meta[i].size();
                if (count > MAXP || !limbs[i].empty())
                    throw std::logic_error("Invalid prefetch destination");
                auto* host = table();
                if (!count)
                    continue;
                g.generate(meta[i], limbs[i], ptrs[i], int(count) - 1, nullptr, nullptr, 0, nullptr, 0, true);
                for (size_t j = 0; j < count; ++j) {
                    const auto& v = std::get<U64>(limbs[i][j]).v;
                    if (!v.data || v.size != g.cc.N)
                        throw std::logic_error("Invalid prefetch limb");
                    host[j] = v.data;
                }
                tables.push_back({ ptrs[i].data, host, count });
            }
        };
        prepareGroup(g.DECOMPmeta, g.DECOMPlimb, g.DECOMPlimbptr);
        prepareGroup(g.DIGITmeta, g.DIGITlimb, g.DIGITlimbptr);
        auto* host = table();
        std::fill_n(host, MAXP, nullptr);
        auto mapped = g.mapKeyRows(key.snapshotRows(p), key.snapshot.rows.rowWords(), key.snapshot.moduli.at(p), host);
        rows.insert(rows.end(), mapped.begin(), mapped.end());
        tables.push_back({ g.limbptr.data, host, g.meta.size() });
    }

    void submit(KeySwitchingKey& key, Upload& upload, Fence& tablesRead, cudaStream_t copy) {
        // GPUmalloc orders each allocation on the requesting partition stream,
        // including slab reuse. Bridge both streams only after all allocations.
        for (auto* poly : { &key.a, &key.b }) {
            upload.allocated.record(poly->GPU.front().s.ptr());
            upload.allocated.wait(copy);
        }
        for (const auto& t : tables)
            check(cudaMemcpyAsync(t.destination, t.source, t.count * sizeof(void*), cudaMemcpyHostToDevice, copy));
        // The small host pointer tables can be rewritten as soon as the
        // table DMAs finish, independently of the much larger limb payload.
        tablesRead.record(copy);
        for (auto [limb, row] : rows) {
            auto& v = std::get<U64>(*limb).v;
            check(cudaMemcpyAsync(v.data, row, v.size * sizeof(uint64_t), cudaMemcpyHostToDevice, copy));
        }
        upload.ready->record(copy);
        for (auto* poly : { &key.a, &key.b })
            upload.ready->wait(poly->GPU.front().s.ptr());
        key.streamOrdered = true;
        key.resident = true;
        upload.submitted = upload.unused = true;
        CudaNvtxLifetimeRefresh("KeySwitchingKey");
    }
};

using DevicePlain = FIDESlib::CKKS::Plaintext;
} // namespace

// Plaintext kernels also read on ciphertext streams. Order the partition
// stream after those readers before returning limbs to the allocator.
void orderPlaintextRelease(int device, const std::shared_ptr<void>& object) {
    DeviceGuard guard(device);
    auto dev = std::static_pointer_cast<DevicePlain>(object);
    Fence readers;
    readers.record(cudaStreamLegacy);
    readers.wait(dev->c0.GPU.front().s.ptr());
}

namespace {
using DeviceCipher = FIDESlib::CKKS::Ciphertext;
using Api = CryptoContextImpl<DCRTPoly>;
using ApiCipher = CiphertextImpl<DCRTPoly>;

// The regular, compressed and special limbs share a single copy path. Finish
// allocating and validating the entire object before submitting its first DMA.
struct Rows {
    struct Row {
        uint64_t* device;
        const uint64_t* host;
        size_t words;
    };
    std::vector<Row> rows;
    std::vector<Stream*> streams;

    void append(LimbImpl& limb, const uint64_t* host, size_t words) {
        if (limb.index() != U64 || !host)
            throw std::invalid_argument("Unsupported operand limb");
        const auto& v = std::get<U64>(limb).v;
        if (!v.data || size_t(v.size) != words)
            throw std::invalid_argument("Invalid operand limb size");
        rows.push_back({ v.data, host, words });
    }

    void constant(DevicePlain& pt, const BootSnapshot& snapshot, size_t i) {
        auto& cc = pt.cc;
        const auto& entry = snapshot.entry(i);
        const auto source = snapshot.rows(i);
        const size_t words = 2 * entry.slots;
        const auto& moduli = entry.moduli;
        size_t q = 0;
        while (q < moduli.size() && q <= size_t(cc.L) && cc.prime.at(q).p == moduli[q])
            ++q;
        auto& poly = pt.c0;
        if (!q || !words || words > snapshot.rowWords() || cc.N % words || poly.getLevel() >= 0)
            throw std::invalid_argument("Invalid constant snapshot");
        poly.grow(int(q) - 1, false, true, words);
        auto& g = poly.GPU.front();
        streams.push_back(&g.s);
        for (size_t j = 0; j < q; ++j)
            append(g.limb.at(cc.limbGPUid.at(j).y), source.at(j), words);
        if (q < moduli.size()) {
            poly.generatePartialSpecialLimbs(entry.slots);
            poly.SetModUp(true);
            if (moduli.size() != q + g.SPECIALlimb.size())
                throw std::invalid_argument("Incomplete special basis");
            for (size_t j = 0; j < g.SPECIALlimb.size(); ++j) {
                auto p = cc.specialPrime.at(cc.splitSpecialMeta.front().at(j).id - cc.L - 1).p;
                auto it = std::find(moduli.begin() + q, moduli.end(), p);
                if (it == moduli.end())
                    throw std::invalid_argument("Missing special modulus");
                append(g.SPECIALlimb[j], source.at(it - moduli.begin()), words);
            }
        }
        pt.NoiseFactor = entry.noise;
        pt.NoiseLevel = entry.noise_level;
        pt.slots = entry.slots;
    }

    void cipher(DeviceCipher& ct, const HostRows& host, size_t count) {
        for (auto* poly : { &ct.c0, &ct.c1 }) {
            poly->grow(int(count) - 1);
            auto& g = poly->GPU.front();
            streams.push_back(&g.s);
            for (size_t j = 0; j < count; ++j)
                append(g.limb.at(ct.cc.limbGPUid.at(j).y), host.row(rows.size()), ct.cc.N);
        }
    }

    void submit(Upload& u, cudaStream_t copy, bool cipher) {
        for (auto* stream : streams) {
            u.allocated.record(stream->ptr());
            u.allocated.wait(copy);
        }
        for (const auto& row : rows)
            check(cudaMemcpyAsync(row.device, row.host, row.words * sizeof(uint64_t), cudaMemcpyHostToDevice, copy));
        u.ready->record(copy);
        if (cipher)
            for (auto* stream : streams)
                u.ready->wait(stream->ptr());
        u.submitted = u.unused = true;
    }
};

class CudaTransfers final : public TransferEngine {
    Session& session;
    ContextData& gpu;
    Api& api;
    const int device;
    const size_t tablesPerPoly;
    HostRows* staging = nullptr;
    cudaStream_t copy = nullptr;
    std::vector<Binding> bindings;
    bool drained = false;
    // A logical resource can be evicted and loaded again while the previous
    // DMA still reads host memory. Keep ownership and a distinct event for
    // each submission. The single copy stream completes these in FIFO order.
    struct Pending {
        size_t bytes;
        std::shared_ptr<Fence> done;
        std::shared_ptr<HostRows> rows;
        std::shared_ptr<BootSnapshot> plain;
    };
    std::deque<Pending> pending;
    size_t submittedBytes = 0;
    size_t stagedBytes = 0;
    size_t parkedBytes = 0;

    // The materialization callback can be owned by the offloaded ciphertext.
    // Keep it independent of the lifetime of the transfer engine.
    std::shared_ptr<size_t> materializationWaits = std::make_shared<size_t>(0);

    void releaseFront() {
        const auto& transfer = pending.front();
        transfer.done->waitForHost(session.counters.transferHostWaits);
        submittedBytes -= transfer.bytes;
        if (transfer.plain || transfer.rows)
            stagedBytes -= transfer.bytes;
        pending.pop_front();
    }

    std::shared_ptr<HostRows> downloadRows(size_t count, size_t bytes) {
        // Queue the next D2H into an earlier H2D source. Both use the same
        // stream, so the GPU finishes reading the rows before overwriting
        // them, without the host touching or waiting for their contents.
        for (auto it = pending.rbegin(); it != pending.rend(); ++it) {
            if (it->rows && it->bytes == bytes) {
                stagedBytes -= bytes;
                return std::move(it->rows);
            }
        }
        if (!reserveHost(bytes))
            return {};
        return std::make_shared<HostRows>(2 * count, gpu.N);
    }

    bool reserveHost(size_t bytes) {
        // A parked ciphertext remains authoritative until reload or drain.
        // Upload staging, on the other hand, is recyclable after its DMA.
        const size_t available = session.owner.options.maxPinnedBytes - parkedBytes;
        if (bytes > available)
            return false;
        while (stagedBytes > available - bytes)
            releaseFront();
        return true;
    }

    std::shared_ptr<Fence> beginCopy(size_t bytes, std::shared_ptr<HostRows> rows = {}, std::shared_ptr<BootSnapshot> plain = {}) {
        const auto limit = session.owner.options.maxInFlightBytes;
        if (bytes > limit)
            throw std::logic_error("Transfer exceeds the physical copy limit");
        // Preserve the physical byte cap independently of logical admission.
        // Only back pressure can block submission. Completion never chooses
        // the next command, victim, or graph marker.
        while (submittedBytes > limit - bytes)
            releaseFront();
        // Avoid retaining one event per request on long, unbounded replays.
        while (!pending.empty() && !pending.front().rows && !pending.front().plain && pending.front().done->ready())
            releaseFront();
        auto done = std::make_shared<Fence>();
        if (rows || plain)
            stagedBytes += bytes;
        pending.push_back({ bytes, done, std::move(rows), std::move(plain) });
        submittedBytes += bytes;
        return done;
    }

    bool canEvict(size_t id) const {
        const auto& b = bindings.at(id);
        const auto& r = session.resource(id);
        if (!r.snapshot || r.pinned || (b.upload && b.upload->unused))
            return false;
        if (r.kind == Kind::Rotation)
            return !gpu.rotation_key_eviction_hold && b.key && b.key->isResident() &&
                   b.key->hasSnapshot() && !b.set->pinned.contains(r.index);
        if (r.kind == Kind::Bootstrap)
            return b.block && b.block->resident && b.block->hasSnapshot();
        if (!session.bound.contains(id))
            return false;
        const auto& object = session.bound.at(id);
        const auto& active = session.activeOperands;
        if (session.operandDepth && std::find(active.begin(), active.end(), object.get()) != active.end())
            return false;
        if (r.kind == Kind::Plaintext) {
            auto pt = std::static_pointer_cast<PlaintextImpl>(object);
            return !api.plaintext_cache_hold && pt->loaded && !api.plaintext_pinned.contains(pt->gpu) &&
                   api.plaintext_cache.contains(pt->gpu);
        }
        auto ct = std::static_pointer_cast<ApiCipher>(object);
        return ct->loaded && !api.ciphertext_pinned.contains(ct->gpu) && api.ciphertext_cache.contains(ct->gpu) &&
               api.ciphertext_cache.at(ct->gpu).resident;
    }

    bool evict(size_t id) {
        const auto kind = session.resource(id).kind;
        if (kind == Kind::Bootstrap) {
            auto& old = bindings[id];
            // The legacy stream joins the blocking compute streams. Free
            // each constant on its partition stream after the last reader.
            Fence readers;
            readers.record(cudaStreamLegacy);
            for (auto& pt : *old.matrix) {
                readers.wait(pt.c0.GPU.front().s.ptr());
                pt.c0.freeSpecialLimbs();
                pt.c0.freeGPU();
            }
            old.block->resident = false;
            session.observe(Action::Evict, old.block);
        } else if (kind == Kind::Plaintext) {
            auto old = std::static_pointer_cast<PlaintextImpl>(session.bound.at(id));
            orderPlaintextRelease(device, api.device_plaintexts.at(old->gpu));
            if (!api.OffloadPlaintextHandle(old->gpu))
                return false;
            session.observe(Action::Evict, old.get());
        } else if (kind == Kind::Rotation) {
            auto* key = bindings[id].key;
            if (!key->streamOrdered) {
                // A warm key from the recording pass may have been used on
                // default streams. Join all prior blocking readers on-device
                // before releasing either polynomial to the allocator.
                Fence readers;
                readers.record(cudaStreamLegacy);
                for (auto* poly : { &key->a, &key->b })
                    readers.wait(poly->GPU.front().s.ptr());
                key->streamOrdered = true;
            }
            if (!bindings[id].set->offloadKey(session.resource(id).index))
                return false;
            session.observe(Action::Evict, key);
        } else {
            return park(id);
        }
        return session.predicting();
    }

    bool bootstrap(const Transfer& job) {
        auto& b = bindings[job.id];
        if (!b.block || b.block->resident || !b.block->snapshot.pinned() ||
            b.block->snapshot.size() != b.matrix->size())
            return false;
        size_t remaining = gpu.BootstrapCacheResidentBytes();
        for (auto id : job.victims) {
            auto* old = bindings[id].block;
            if (!old || !old->resident || !old->hasSnapshot())
                return false;
            remaining -= old->bytes;
        }
        if (remaining > gpu.GetBootstrapCache() || b.block->bytes > gpu.GetBootstrapCache() - remaining)
            return false;
        for (auto id : job.victims) {
            if (!evict(id))
                return false;
        }
        Rows payload;
        size_t bytes = 0;
        try {
            for (size_t i = 0; i < b.matrix->size(); ++i) {
                auto& pt = b.matrix->at(i);
                payload.constant(pt, b.block->snapshot, i);
                bytes += pt.limbBytes();
            }
            if (bytes != b.block->bytes)
                throw std::logic_error("Invalid bootstrap transfer size");
            b.upload->ready = beginCopy(bytes);
            payload.submit(*b.upload, copy, false);
        } catch (...) {
            for (auto& pt : *b.matrix) {
                pt.c0.freeSpecialLimbs();
                pt.c0.freeGPU();
            }
            throw;
        }
        b.block->resident = true;
        gpu.bootstrap_cache_loaded_bytes += bytes;
        upload(api.diagnostics->stats.bootstrap, bytes, true);
        session.observe(Action::Prefetch, b.block);
        return true;
    }

    bool plaintext(const Transfer& job) {
        auto& b = bindings[job.id];
        auto pt = std::static_pointer_cast<PlaintextImpl>(session.bound.at(job.id));
        const size_t bytes = session.resource(job.id).bytes;
        if (pt->loaded || (api.plaintext_cache_hold && !job.victims.empty()))
            return false;
        size_t remaining = api.plaintext_resident_bytes;
        for (auto id : job.victims) {
            auto old = std::static_pointer_cast<PlaintextImpl>(session.bound.at(id));
            if (!old->loaded || api.plaintext_pinned.contains(old->gpu) || !api.plaintext_cache.contains(old->gpu))
                return false;
            remaining -= api.plaintext_cache.at(old->gpu).bytes;
        }
        if (remaining > api.GetPlaintextCache() || bytes > api.GetPlaintextCache() - remaining)
            return false;
        // Rebuild from the current host encoding, including after a role is rebound.
        if (!reserveHost(bytes))
            return false;
        pt->EnsureCpuEncoding();
        auto& cpu = std::any_cast<lbcrypto::CryptoContext<lbcrypto::DCRTPoly>&>(api.cpu);
        const auto& host = std::any_cast<const lbcrypto::Plaintext&>(pt->cpu);
        auto raw = GetRawPlainText(cpu, host);
        if (raw.moduli.size() * 2 * raw.slots * sizeof(uint64_t) != bytes)
            return false;
        auto snapshot = std::make_shared<BootSnapshot>(std::vector<RawPlainText>{ std::move(raw) }, gpu.N);
        if (!snapshot->pinned())
            return false;
        for (auto id : job.victims) {
            if (!evict(id))
                return false;
        }
        auto& context = std::any_cast<FIDESlib::CKKS::Context&>(api.gpu);
        auto target = std::make_shared<DevicePlain>(context);
        Rows payload;
        payload.constant(*target, *snapshot, 0);
        if (target->limbBytes() != bytes)
            return false;
        b.upload->ready = beginCopy(bytes, {}, std::move(snapshot));
        b.keep = target;
        payload.submit(*b.upload, copy, false);
        pt->gpu = api.RegisterDevicePlaintext(std::move(target));
        pt->loaded = true;
        api.TrackPlaintext(pt->gpu, pt, bytes);
        upload(api.diagnostics->stats.plaintexts, bytes, true);
        session.observe(Action::Prefetch, pt.get());
        return true;
    }

    std::shared_ptr<DeviceCipher> getCipher(const ApiCipher& ct) {
        if (!ct.loaded || !ct.gpu || !api.device_ciphertexts.contains(ct.gpu))
            return {};
        return std::static_pointer_cast<DeviceCipher>(api.device_ciphertexts.at(ct.gpu));
    }

    // Snapshot the live device value. In-place writes and changes of level
    // must never be undone by restoring an earlier CPU copy.
    bool park(size_t id) {
        if (!session.bound.contains(id))
            return false;
        auto ct = std::static_pointer_cast<ApiCipher>(session.bound.at(id));
        auto dev = getCipher(*ct);
        if (!dev || dev->isOffloaded() || dev->c0.isModUp() || dev->c1.isModUp() ||
            api.ciphertext_pinned.contains(ct->gpu) || dev->c0.getLevel() != dev->c1.getLevel())
            return false;
        const size_t count = dev->getLevel() + 1;
        const size_t bytes = 2 * count * gpu.N * sizeof(uint64_t);
        if (!count || bytes > session.owner.options.maxInFlightBytes)
            return false;
        auto host = downloadRows(count, bytes);
        if (!host || !host->pinned())
            return false;
        auto& state = CipherAccess::state(*dev);
        auto& raw = state.raw;
        raw = RawCipherText{};
        raw.numRes = count;
        raw.N = gpu.N;
        raw.sub_0.assign(count, std::vector<uint64_t>(gpu.N));
        raw.sub_1.assign(count, std::vector<uint64_t>(gpu.N));
        raw.Noise = dev->NoiseFactor;
        raw.NoiseLevel = dev->NoiseLevel;
        raw.slots = dev->slots;
        raw.keyid = dev->keyID;
        for (size_t j = 0; j < count; ++j)
            raw.moduli.push_back(gpu.prime.at(j).p);
        auto done = beginCopy(bytes);
        state.materialize = [host, done, count, ordinal = device, waits = materializationWaits](RawCipherText& out) {
            DeviceGuard guard(ordinal);
            // Demand reload needs CPU data. A planned reload instead uses the
            // same pinned rows on the copy stream, with no CPU round trip.
            done->waitForHost(*waits);
            for (size_t j = 0; j < 2 * count; ++j) {
                auto& row = j < count ? out.sub_0[j] : out.sub_1[j - count];
                std::copy_n(host->row(j), host->rowWords(), row.data());
            }
        };
        // All ordinary compute streams in this backend are blocking streams.
        // Join them at the legacy stream after the last reader was dispatched.
        Fence produced;
        produced.record(cudaStreamLegacy);
        produced.wait(copy);
        size_t row = 0;
        for (auto* poly : { &dev->c0, &dev->c1 }) {
            auto& g = poly->GPU.front();
            for (size_t j = 0; j < count; ++j) {
                const auto& v = std::get<U64>(g.limb.at(gpu.limbGPUid.at(j).y)).v;
                check(cudaMemcpyAsync(host->row(row++), v.data, gpu.N * sizeof(uint64_t), cudaMemcpyDeviceToHost, copy));
            }
        }
        done->record(copy);
        for (auto* poly : { &dev->c0, &dev->c1 }) {
            done->wait(poly->GPU.front().s.ptr());
            poly->freeGPU();
        }
        state.present = true;
        bindings[id].parked = std::move(host);
        bindings[id].source = dev;
        parkedBytes += bytes;
        download(api.diagnostics->stats.ciphertexts, bytes);
        ++session.counters.asyncOffloads;
        session.counters.downloadedBytes += bytes;
        api.MarkCiphertextOffloaded(ct->gpu);
        session.observe(Action::Evict, ct.get());
        return session.predicting();
    }

    bool ciphertext(const Transfer& job) {
        auto& b = bindings[job.id];
        auto ct = std::static_pointer_cast<ApiCipher>(session.bound.at(job.id));
        auto target = getCipher(*ct);
        const bool initial = !ct->loaded;
        if (!initial && (!target || !target->isOffloaded()))
            return false;
        auto& context = std::any_cast<FIDESlib::CKKS::Context&>(api.gpu);
        RawCipherText fromCpu{};
        if (initial) {
            auto& cpu = std::any_cast<lbcrypto::CryptoContext<lbcrypto::DCRTPoly>&>(api.cpu);
            fromCpu = GetRawCipherText(cpu, std::any_cast<const lbcrypto::Ciphertext<lbcrypto::DCRTPoly>&>(ct->cpu));
        }
        const auto& raw = initial ? fromCpu : CipherAccess::state(*target).raw;
        const size_t count = raw.numRes;
        const size_t bytes = session.resource(job.id).bytes;
        if (!count || count > size_t(gpu.L + 1) || raw.N != gpu.N || bytes != 4 * count * gpu.N * sizeof(uint64_t))
            return false;
        for (size_t j = 0; j < count; ++j)
            if (raw.moduli.at(j) != gpu.prime.at(j).p)
                return false;
        size_t remaining = api.ciphertext_resident_bytes;
        for (auto id : job.victims) {
            auto old = std::static_pointer_cast<ApiCipher>(session.bound.at(id));
            if (!old->loaded || !api.ciphertext_cache.contains(old->gpu))
                return false;
            // An intervening producer can force local demand eviction at
            // the next cache hit. Such a victim is already safe on the host.
            const auto& entry = api.ciphertext_cache.at(old->gpu);
            if (entry.resident)
                remaining -= entry.bytes;
        }
        if (remaining > api.GetCiphertextCache() || bytes > api.GetCiphertextCache() - remaining)
            return false;
        std::shared_ptr<HostRows> host;
        if (!initial && CipherAccess::state(*target).materialize && b.source == target)
            host = b.parked;
        if (!host) {
            if (!reserveHost(bytes / 2))
                return false;
            host = std::make_shared<HostRows>(2 * count, gpu.N);
            if (!host->pinned())
                return false;
            for (size_t j = 0; j < 2 * count; ++j) {
                const auto& src = j < count ? raw.sub_0.at(j) : raw.sub_1.at(j - count);
                if (src.size() != size_t(gpu.N))
                    return false;
                std::copy(src.begin(), src.end(), host->row(j));
            }
        }
        // Account for new staging while allocating the victims' snapshots.
        const bool fromParked = host == b.parked;
        if (!fromParked)
            parkedBytes += bytes / 2;
        for (auto id : job.victims) {
            auto old = std::static_pointer_cast<ApiCipher>(session.bound.at(id));
            if (api.ciphertext_cache.at(old->gpu).resident && !park(id)) {
                if (!fromParked)
                    parkedBytes -= bytes / 2;
                return false;
            }
        }
        if (initial) {
            target = std::make_shared<DeviceCipher>(context);
            for (auto* poly : { &target->c0, &target->c1 }) {
                poly->freeSpecialLimbs();
                poly->freeGPU();
            }
        }
        Rows payload;
        payload.cipher(*target, *host, count);
        target->NoiseFactor = raw.Noise;
        target->NoiseLevel = raw.NoiseLevel;
        target->keyID = raw.keyid;
        target->slots = raw.slots;
        b.keep = target;
        parkedBytes -= bytes / 2;
        b.upload->ready = beginCopy(bytes / 2, std::move(host));
        payload.submit(*b.upload, copy, true);
        if (initial) {
            ct->original_level = count - 1;
            ct->gpu = api.RegisterDeviceCiphertext(std::move(target));
            ct->loaded = true;
        } else {
            auto& state = CipherAccess::state(*target);
            state.materialize = {};
            state.present = false;
            state.raw = RawCipherText{};
            b.parked.reset();
            b.source.reset();
            api.TouchCiphertext(ct->gpu, target->limbBytes());
        }
        upload(api.diagnostics->stats.ciphertexts, bytes / 2, true);
        session.observe(Action::Prefetch, ct.get());
        return true;
    }

    void issue(size_t id) {
        auto& binding = bindings[id];
        auto& key = *binding.key;
        auto& set = *binding.set;
        if (!binding.upload)
            binding.upload = std::make_unique<Upload>();
        auto& u = *binding.upload;
        if (!binding.tablesRead)
            binding.tablesRead = std::make_unique<Fence>();
        else
            binding.tablesRead->waitForHost(session.counters.transferHostWaits);
        const int index = session.resource(id).index;
        set.resident_bytes += key.limbBytes();
        try {
            Payload payload;
            for (size_t p = 0; p < 2; ++p)
                payload.prepare(key, p, *staging, binding.tableOffset + p * tablesPerPoly);
            if (payload.rows.size() * key.snapshot.rows.rowWords() * sizeof(uint64_t) != key.limbBytes())
                throw std::logic_error("Incomplete prefetch payload");
            set.touch(index);
            u.ready = beginCopy(key.limbBytes());
            payload.submit(key, u, *binding.tablesRead, copy);
        } catch (...) {
            for (auto* poly : { &key.a, &key.b })
                poly->GPU.front().freeDecompDigitLimbs();
            set.resident_bytes -= key.limbBytes();
            throw;
        }
        upload(api.diagnostics->stats.rotationKeys, key.limbBytes(), true);
        session.observe(Action::Prefetch, &key);
    }

  public:
    CudaTransfers(Session& session, ContextData& gpu, Api& api)
        : session(session), gpu(gpu), api(api), device(gpu.GPUid.front()), tablesPerPoly(2 * gpu.decompMeta.front().size() + 1),
          bindings(session.schedule()->first.size()) {
        size_t rows = 0;
        for (auto& [key, precomp] : gpu.precom.boot)
            precomp.forEachBlock([&](auto& block, auto& matrix) {
                auto& b = bindings.at(session.resourceId(&block));
                b.block = &block;
                b.matrix = &matrix;
            });
        for (auto& [hash, set] : gpu.precom.keys)
            for (auto& [index, key] : set.rot_keys) {
                const auto id = session.resourceId(&key);
                auto& b = bindings.at(id);
                b.key = &key;
                b.set = &set;
                b.tableOffset = rows;
                if (key.hasSnapshot() && session.resource(id).eligible)
                    rows += 2 * tablesPerPoly;
            }
        auto& storage = session.owner.storage;
        if (!storage)
            storage = std::make_shared<TransferStorage>();
        staging = &storage->tables;
        if (rows && (staging->rows() < rows || !staging->pinned()))
            *staging = HostRows(rows, MAXP);
        check(cudaStreamCreateWithFlags(&copy, cudaStreamNonBlocking));
    }

    ~CudaTransfers() override {
        DeviceGuard guard(device);
        drain();
        bindings.clear();
        if (copy)
            check(cudaStreamDestroy(copy));
    }

    size_t inFlightBytes(Kind kind) const override {
        DeviceGuard guard(device);
        size_t bytes = 0;
        for (size_t id = 0; id < bindings.size(); ++id) {
            const auto& u = bindings[id].upload;
            if (session.resource(id).kind == kind && u && u->submitted && !u->ready->ready())
                bytes += session.resource(id).bytes;
        }
        return bytes;
    }

    bool consume(size_t id) override {
        auto& u = bindings[id].upload;
        if (!u || !u->submitted)
            return false;
        DeviceGuard guard(device);
        // Readiness affects statistics only, never the next graph action.
        const bool late = !u->ready->ready();
        if (u->unused) {
            u->unused = false;
            if (late)
                ++session.counters.latePrefetches;
            else
                ++session.counters.readyPrefetches;
            if (session.resource(id).kind != Kind::Rotation) {
                // All FIDESlib compute streams, including auxiliary readers,
                // are blocking streams. A wait on the legacy stream orders
                // subsequent work on all of them after this one upload. The
                // nonblocking copy stream can keep uploading later objects.
                u->ready->wait(cudaStreamLegacy);
                ++session.counters.readerStreamWaits;
                bindings[id].keep.reset();
            }
        }
        return late;
    }

    void evicted(size_t id) override {
        auto& u = bindings[id].upload;
        if (u && u->submitted) {
            DeviceGuard guard(device);
            // Cancellation can precede the first reader. Partition-ordered
            // key frees already wait for the upload, including on abort.
            if (u->unused && session.resource(id).kind != Kind::Rotation)
                u->ready->wait(cudaStreamLegacy);
            bindings[id].keep.reset();
            u->submitted = false;
        }
        if (u && u->unused) {
            u->unused = false;
            ++session.counters.unusedPrefetches;
            session.counters.unusedBytes += session.resource(id).bytes;
        }
    }

    bool tryIssue(const Transfer& command) override {
        DeviceGuard guard(device);
        if (drained)
            return false;
        if (command.id == SIZE_MAX) {
            for (auto id : command.victims)
                if (!canEvict(id))
                    return false;
            for (auto id : command.victims) {
                if (!evict(id))
                    return false;
                ++session.counters.globalEvictions;
            }
            return true;
        }
        auto& b = bindings.at(command.id);
        const auto& resource = session.resource(command.id);
        if (resource.kind == Kind::Ciphertext || resource.kind == Kind::Plaintext) {
            if (!session.bound.contains(command.id))
                return false;
            for (auto id : command.victims) {
                if (!session.bound.contains(id))
                    return false;
                const auto& active = session.activeOperands;
                if (session.operandDepth && std::find(active.begin(), active.end(), session.bound.at(id).get()) != active.end())
                    return false;
            }
        }
        if (resource.kind != Kind::Rotation) {
            if (!b.upload)
                b.upload = std::make_unique<Upload>();
            if (b.upload->submitted)
                return false;
            if (resource.kind == Kind::Bootstrap)
                return bootstrap(command);
            if (resource.kind == Kind::Plaintext)
                return plaintext(command);
            return ciphertext(command);
        }
        if (!staging->pinned() || !b.key || b.key->isResident() || !b.key->hasSnapshot())
            return false;
        // Validate the entire exchange before changing the cache. Victims
        // are preselected by the compiler, never chosen by CUDA readiness.
        size_t remaining = b.set->resident_bytes;
        for (auto id : command.victims) {
            const auto& victim = bindings.at(id);
            if (victim.set != b.set || !victim.key->isResident() || !victim.key->hasSnapshot() ||
                b.set->pinned.contains(session.resource(id).index) || (victim.upload && victim.upload->unused))
                return false;
            remaining -= victim.key->limbBytes();
        }
        const size_t budget = gpu.GetRotationKeyCache();
        if (remaining > budget || b.key->limbBytes() > budget - remaining)
            return false;
        for (auto id : command.victims) {
            if (!evict(id))
                return false;
        }
        issue(command.id);
        return true;
    }

    size_t stagingBytes() const override {
        return drained ? 0 : stagedBytes + parkedBytes;
    }

    void drain() override {
        if (drained || !copy)
            return;
        DeviceGuard guard(device);
        check(cudaStreamSynchronize(copy));
        pending.clear();
        submittedBytes = stagedBytes = 0;
        for (size_t id = 0; id < bindings.size(); ++id) {
            if (auto& source = bindings[id].source) {
                auto& state = CipherAccess::state(*source);
                if (state.materialize) {
                    state.materialize(state.raw);
                    state.materialize = {};
                }
            }
            if (auto& u = bindings[id].upload) {
                u->submitted = false;
                evicted(id);
            }
        }
        session.counters.transferHostWaits += *materializationWaits;
        drained = true;
    }
};
} // namespace

std::unique_ptr<TransferEngine> makePrefetch(Session& session, ContextData& gpu, Api& api) {
    auto fallback = [&](const char* reason) -> std::unique_ptr<TransferEngine> {
        session.backendFallback = reason;
        return nullptr;
    };
    if (gpu.GPUid.size() != 1)
        return fallback("multiple devices");
    if (PEER_ACCESS || GRAPH_CAPTURE)
        return fallback("peer access or graph capture");
    if (!session.owner.options.lookahead || !session.owner.options.maxInFlightBytes)
        return fallback("prefetch disabled by limits");
    for (const auto* groups : { &gpu.decompMeta.front(), &gpu.digitMeta.front() })
        for (const auto& group : *groups)
            for (const auto& limb : group)
                if (limb.type != U64)
                    return fallback("non-U64 limbs");
    bool eligible = false;
    for (size_t id = 0; id < session.resourceCount(); ++id)
        eligible |= session.resource(id).eligible && session.resource(id).snapshot;
    if (!eligible)
        return fallback("no eligible pinned snapshots or operands");
    DeviceGuard guard(gpu.GPUid.front());
    return std::make_unique<CudaTransfers>(session, gpu, api);
}
} // namespace fideslib::memory
