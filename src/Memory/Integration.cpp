#include "Planner.hpp"
#include "OperandScope.hpp"
#include "CryptoContext.hpp"
#include "CKKS/BootstrapPrecomputation.cuh"
#include "CKKS/Context.cuh"
#include "CKKS/KeySwitchingKey.cuh"
#include "CKKS/Ciphertext.cuh"
#include <openfhe.h>
#include <algorithm>
#include <stdexcept>

namespace fideslib {
namespace memory {
void orderPlaintextRelease(int device, const std::shared_ptr<void>& object);
std::unique_ptr<TransferEngine> makePrefetch(Session& session, FIDESlib::CKKS::ContextData& gpu, CryptoContextImpl<DCRTPoly>& api);
}
namespace {
using Context = CryptoContextImpl<DCRTPoly>;

FIDESlib::CKKS::ContextData& deviceContext(const Context& cc) {
    if (!cc.loaded)
        throw std::logic_error("LoadContext must precede memory planning");
    return *std::any_cast<const FIDESlib::CKKS::Context&>(cc.gpu);
}

size_t plaintextSize(const PlaintextImpl& pt) {
    if (pt.HasGPUEncoding())
        return pt.coefficients->moduli.size() * 2 * pt.coefficients->slots * sizeof(uint64_t);
    const auto& host = std::any_cast<const lbcrypto::Plaintext&>(pt.cpu);
    return host->GetElement<lbcrypto::DCRTPoly>().GetNumOfElements() * 2 * host->GetSlots() * sizeof(uint64_t);
}

size_t fixedBytes(const FIDESlib::CKKS::ContextData& gpu) {
    // Precomputed tables and top-limb buffers use direct cudaMalloc.
    return gpu.getPrecomputationsBytes() +
           (gpu.top_limb_buffer.size() + gpu.top_limb_buffer2.size()) * gpu.N * sizeof(uint64_t);
}

// Admission and eviction use the same cache policies with or without a trace.
class DemandCache final : public memory::Admission {
    using Kind = memory::Kind;
    memory::Session* session;
    FIDESlib::CKKS::ContextData& gpu;
    Context& api;

    const size_t fixed;
    const int device;

    bool fits(size_t bytes) const {
        if (session)
            return session->fits(bytes);
        const size_t limit = api.GetVRAMBudget() - api.GetVRAMSafetyMargin();
        const size_t live = FIDESlib::GPUliveBytes(device);
        return fixed <= limit && live <= limit - fixed && bytes <= limit - fixed - live;
    }

    size_t estimate(Kind kind, const void* ptr) const override {
        if (session && session->contains(ptr))
            return session->resource(session->resourceId(ptr)).bytes;
        // Unbound operands have no stable graph id. They still participate
        // in ordinary cache eviction and are charged as workspace on load.
        if (kind == Kind::Plaintext)
            return plaintextSize(*static_cast<const PlaintextImpl*>(ptr));
        if (kind != Kind::Ciphertext)
            return 0;
        const auto& ct = *static_cast<const CiphertextImpl<DCRTPoly>*>(ptr);
        if (ct.loaded)
            return api.ciphertext_cache.at(ct.gpu).bytes;
        const auto& host = std::any_cast<const lbcrypto::Ciphertext<lbcrypto::DCRTPoly>&>(ct.cpu);
        return 4ull * host->GetElements().at(0).GetNumOfElements() * gpu.N * sizeof(uint64_t);
    }

    bool evictOperand(bool plaintext) const {
        // An outer user hold may have readers from before this API call.
        // Inside a planner-aware operation heldHandles protects every input
        // fetched so far, including raw pointers in a convolution batch.
        if (plaintext && api.plaintext_cache_hold && (!depth || externalPlaintextHold))
            return false;
        const auto& lru = plaintext ? api.plaintext_lru : api.ciphertext_lru;
        const auto& pinned = plaintext ? api.plaintext_pinned : api.ciphertext_pinned;
        const auto& registry = plaintext ? api.device_plaintexts : api.device_ciphertexts;
        for (auto it = lru.rbegin(); it != lru.rend(); ++it) {
            const auto handle = *it;
            if (heldHandles.contains(handle) || pinned.contains(handle) || registry.at(handle).use_count() > 1)
                continue;
            const auto evictions = session ? session->counters.evictions : 0;
            const auto before = session ? FIDESlib::GPUliveBytes(device) : 0;
            const auto live = session ? session->workspace->live : 0;
            if (plaintext) {
                auto pt = api.plaintext_cache.at(handle).owner.lock();
                memory::orderPlaintextRelease(device, registry.at(handle));
                if (!api.OffloadPlaintextHandle(handle))
                    continue;
                if (session && pt && session->contains(pt.get()))
                    session->observe(memory::Action::Evict, pt.get());
            } else if (!api.OffloadCiphertextForCache(handle)) {
                continue;
            }
            if (session && session->counters.evictions == evictions) {
                auto& w = *session->workspace;
                // A pre-existing unbound allocation belongs to the entry
                // baseline. GPUfree already removed any post-entry bytes.
                auto after = FIDESlib::GPUliveBytes(w.device);
                auto released = before - std::min(before, after);
                auto recorded = live - std::min(live, w.live);
                if (released > recorded)
                    w.base -= std::min(w.base, released - recorded);
                ++session->counters.evictions;
            }
            return true;
        }
        return false;
    }

    bool evict(Kind kind) const {
        if (kind == Kind::Bootstrap)
            return gpu.EvictOneBootstrapBlock();
        if (kind != Kind::Rotation)
            return evictOperand(kind == Kind::Plaintext);
        for (auto& [hash, keys] : gpu.precom.keys) {
            const auto before = keys.resident_bytes;
            if (before)
                keys.evictToFit(before - 1, 0, session, this);
            if (keys.resident_bytes < before)
                return true;
        }
        return false;
    }

  public:
    DemandCache(FIDESlib::CKKS::ContextData& gpu, Context& api, memory::Session* session = nullptr)
        : Admission(&api), session(session), gpu(gpu), api(api), fixed(session ? 0 : fixedBytes(gpu)), device(gpu.GPUid.front()) {}

    void makeRoom(Kind kind, size_t bytes) override {
        if ((session && session->invalidated()) || fits(bytes))
            return;
        if (session)
            session->cancelTransfers();
        // Prefer the requesting cache, then reclaim other idle resources.
        // Pinned objects and simultaneous inputs can force a soft overshoot.
        auto reclaim = [&](Kind family) {
            while (!fits(bytes) && evict(family)) {
                if (session)
                    ++session->counters.globalEvictions;
            }
        };
        reclaim(kind);
        for (auto family : { Kind::Rotation, Kind::Bootstrap, Kind::Plaintext, Kind::Ciphertext })
            if (family != kind)
                reclaim(family);
        if (!fits(bytes) && api.diagnostics) {
            const size_t used = session ? session->workspace->base + session->workspace->live + session->workspace->managed
                                        : fixed + FIDESlib::GPUliveBytes(device);
            const size_t usable = api.GetVRAMBudget() - api.GetVRAMSafetyMargin();
            auto& shortfall = api.diagnostics->stats.maxAdmissionShortfallBytes;
            shortfall = std::max(shortfall, used + bytes - std::min(used + bytes, usable));
        }
    }
};

memory::Resource describe(const memory::Session& session, Context& api, memory::Kind kind,
                          const std::shared_ptr<void>& value, int index) {
    using memory::Kind;
    const auto& options = session.owner.options;
    if (kind == Kind::Plaintext) {
        const auto& pt = *std::static_pointer_cast<PlaintextImpl>(value);
        const auto bytes = pt.loaded ? api.plaintext_cache.at(pt.gpu).bytes : plaintextSize(pt);
        return { session.operandSet(kind), index, bytes, true, api.plaintext_pinned.contains(pt.gpu),
                 pt.loaded, 0, kind, options.plaintexts };
    }
    const auto& ct = *std::static_pointer_cast<CiphertextImpl<DCRTPoly>>(value);
    bool resident = false, regular = true;
    size_t limbs = 0;
    if (ct.loaded) {
        auto dev = std::static_pointer_cast<FIDESlib::CKKS::Ciphertext>(api.device_ciphertexts.at(ct.gpu));
        resident = !dev->isOffloaded();
        regular = !dev->c0.isModUp() && !dev->c1.isModUp() && dev->getLevel() >= 0;
        limbs = dev->getLevel() + 1;
    } else {
        const auto& host = std::any_cast<const lbcrypto::Ciphertext<lbcrypto::DCRTPoly>&>(ct.cpu);
        regular = host->GetElements().size() == 2;
        limbs = host->GetElements().at(0).GetNumOfElements();
    }
    const size_t bytes = 4 * limbs * deviceContext(api).N * sizeof(uint64_t);
    return { session.operandSet(kind), index, bytes, regular, api.ciphertext_pinned.contains(ct.gpu),
             resident, 0, kind, options.ciphertexts && regular };
}

void detachWorkspace(memory::Session& session, const FIDESlib::CKKS::Ciphertext& dev) {
    if (session.workspace)
        for (auto* poly : { &dev.c0, &dev.c1 })
            for (auto& limb : poly->GPU.front().limb)
                std::visit([&](auto& l) {
                    session.workspace->freed(l.v.data);
                    session.workspace->freed(l.aux.data);
                }, limb);
}

void snapshot(memory::Session& session, const FIDESlib::CKKS::ContextData& gpu, Context& api) {
    using memory::Kind;
    const auto& options = session.owner.options;
    // Normalize boot recency so repeated executions reuse the same schedule.
    std::vector<uint64_t> ages;
    for (const auto& [key, precomp] : gpu.precom.boot)
        precomp.forEachBlock([&](const auto& block, const auto&) {
            if (block.resident)
                ages.push_back(block.last_use);
        });
    std::sort(ages.begin(), ages.end());
    // Deterministic local ids for this revision, independent of residency and pinning.
    session.addBudget(gpu.GetBootstrapCache());
    int index = 0;
    for (const auto& [key, precomp] : gpu.precom.boot) {
        precomp.forEachBlock([&](const auto& block, const auto&) {
            const size_t age = block.resident ? std::lower_bound(ages.begin(), ages.end(), block.last_use) - ages.begin() + 1 : 0;
            session.add(&block, { 0, index++, block.bytes, block.hasSnapshot(), false, block.resident, age,
                Kind::Bootstrap, options.bootstrapBlocks && block.snapshot.pinned() });
        });
    }
    size_t set = 0;
    for (const auto& [hash, keys] : gpu.precom.keys) {
        if (keys.rot_keys.empty())
            continue;
        ++set;
        session.addBudget(gpu.GetRotationKeyCache());
        std::map<int, size_t> recency;
        for (auto it = keys.lru_order.rbegin(); it != keys.lru_order.rend(); ++it)
            recency.emplace(*it, recency.size() + 1);
        for (const auto& [idx, key] : keys.rot_keys)
            session.add(&key, { set, idx, key.limbBytes(), key.hasSnapshot(), keys.pinned.contains(idx), key.isResident(), recency[idx],
                Kind::Rotation, options.rotationKeys && key.snapshot.rows.pinned() });
    }
    session.addBudget(api.GetPlaintextCache());
    session.addBudget(api.GetCiphertextCache());
    int slot = 0;
    for (auto& [role, binding] : session.owner.operands) {
        auto owner = binding.owner.lock();
        if (!owner)
            throw std::logic_error("Expired planner operand: " + role);
        session.bound.emplace(session.resourceCount(), owner);
        session.add(owner.get(), describe(session, api, binding.kind, owner, slot++));
    }
}

void restoreOperands(memory::Session& session, Context& api) {
    session.prepareIntermediates();
    for (const auto& [id, operand] : session.automaticOperands()) {
        if (operand.changing)
            continue;
        auto value = operand.input.lock();
        if (!value || session.contains(value.get()))
            continue;
        const auto kind = session.resource(id).kind;
        session.restoreInput(id, value, describe(session, api, kind, value, int(id)));
    }
    if (session.bound.empty())
        return;
    std::map<uint32_t, size_t> ages;
    for (auto it = api.plaintext_lru.rbegin(); it != api.plaintext_lru.rend(); ++it)
        ages.emplace(*it, ages.size() + 1);
    for (auto it = api.ciphertext_lru.rbegin(); it != api.ciphertext_lru.rend(); ++it)
        ages.emplace(*it, ages.size() + 1);
    for (const auto& [id, object] : session.bound) {
        const auto handle = session.resource(id).kind == memory::Kind::Plaintext ?
            std::static_pointer_cast<PlaintextImpl>(object)->gpu :
            std::static_pointer_cast<CiphertextImpl<DCRTPoly>>(object)->gpu;
        if (handle && ages.contains(handle))
            session.setRecency(id, ages.at(handle));
    }
}

// Complete the previous producer after explicit bindings had a chance to
// claim its outputs and before this call can cause another eviction.
void resolveOutputs(memory::Session& session, Context& api) {
    for (auto handle : session.pendingOutputs) {
        auto& pending = session.outputs.at(handle);
        pending.position = session.eventCount();
        pending.marker = session.workspace ? session.workspace->marker : 0;
        if (!session.producerSlots.contains(pending.producer))
            continue;
        auto value = pending.value.lock();
        if (!value || session.contains(value.get()) || !api.device_ciphertexts.contains(handle) ||
            std::static_pointer_cast<CiphertextImpl<DCRTPoly>>(value)->gpu != handle)
            continue;
        auto r = describe(session, api, memory::Kind::Ciphertext, value, 0);
        if (!r.resident || !r.snapshot)
            continue;
        auto dev = std::static_pointer_cast<FIDESlib::CKKS::Ciphertext>(api.device_ciphertexts.at(handle));
        r.producedBytes = dev->limbBytes();
        api.TouchCiphertext(handle, r.producedBytes);
        session.resolveOutput(value, r, pending.producer);
    }
    session.pendingOutputs.clear();
}
} // namespace

memory::OperandScope::OperandScope(Context& cc, const char* operation) {
    if (!cc.loaded)
        return;
    if (!cc.memory_plans && cc.vram_budget == SIZE_MAX) {
        measurement.begin(cc.diagnostics.get(), operation);
        return;
    }
    auto& gpu = deviceContext(cc);
    auto& state = *gpu.planner;
    std::lock_guard lock(state.mutex);
    state.checkOwner(cc.memory_plans.get(), &cc);
    measurement.begin(cc.diagnostics.get(), operation);
    if (state.active) {
        if (state.active->workspace || !state.active->bound.empty() || state.active->automaticEnabled()) {
            session = state.active.get();
            if (!session->operandDepth) {
                session->retireIntermediates();
                resolveOutputs(*session, cc);
                session->node(operation);
            }
            ++session->operandDepth;
        }
    } else if (cc.vram_budget != SIZE_MAX && !state.ordinary) {
        // One admission policy per outer call. Nested loads share its holds.
        // No execution name or persistent record is created on this path.
        state.ordinary = std::make_unique<DemandCache>(gpu, cc);
        device = &state;
    }
    admission = state.admission();
    if (admission && !admission->depth++)
        admission->externalPlaintextHold = cc.plaintext_cache_hold != 0;
}

void memory::OperandScope::output(const Ciphertext<DCRTPoly>& ct) {
    if (auto* d = Diagnostics::current; d && ct && ct->loaded) {
        auto& api = *ct->parent_context;
        const auto& dev = *std::static_pointer_cast<FIDESlib::CKKS::Ciphertext>(api.device_ciphertexts.at(ct->gpu));
        d->touch(api.ciphertext_cache.at(ct->gpu), dev.limbBytes());
    }
    if (session && session->automaticEnabled() && session->owner.options.ciphertexts && ct && ct->loaded)
        session->noteOutput(ct, ct->gpu);
}

void memory::OperandScope::discover(Context& cc, const Plaintext& pt) {
    if (!session || !session->automaticEnabled() || !session->owner.options.plaintexts ||
        session->contains(pt.get()) || pt->parent_context.get() != &cc)
        return;
    if (pt->loaded && !session->demand && cc.GetPlaintextCache() == SIZE_MAX && !session->expectsInput(Kind::Plaintext))
        return;
    session->discover(pt, describe(*session, cc, Kind::Plaintext, pt, 0), pt->gpu);
}

void memory::OperandScope::discover(Context& cc, const Ciphertext<DCRTPoly>& ct, bool hit) {
    if (!session || !session->automaticEnabled() || !session->owner.options.ciphertexts ||
        session->contains(ct.get()) || ct->parent_context.get() != &cc)
        return;
    const bool output = session->outputs.contains(ct->gpu);
    if (!output && hit && !session->demand && cc.GetCiphertextCache() == SIZE_MAX && !session->expectsInput(Kind::Ciphertext))
        return;
    auto r = describe(*session, cc, Kind::Ciphertext, ct, 0);
    if (!r.snapshot)
        return;
    if (output && hit)
        r.producedBytes = std::static_pointer_cast<FIDESlib::CKKS::Ciphertext>(cc.device_ciphertexts.at(ct->gpu))->limbBytes();
    session->discover(ct, r, ct->gpu);
}

memory::OperandScope::~OperandScope() noexcept(false) {
    if (admission && !--admission->depth)
        admission->heldHandles.clear();
    if (device) {
        std::lock_guard lock(device->mutex);
        device->ordinary.reset();
    }
    if (session && !--session->operandDepth && !std::uncaught_exceptions())
        session->releaseOperands();
}

void Context::ProtectCacheHandle(uint32_t handle) const {
    if (vram_budget == SIZE_MAX || !loaded)
        return;
    auto& state = *deviceContext(*this).planner;
    std::lock_guard lock(state.mutex);
    state.checkOwner(memory_plans.get(), this);
    if (auto* admission = state.admission())
        admission->protect(handle);
}

bool Context::CacheHandleInUse(uint32_t handle) const {
    if (vram_budget == SIZE_MAX || !loaded)
        return false;
    auto& state = *deviceContext(*this).planner;
    std::lock_guard lock(state.mutex);
    state.checkOwner(memory_plans.get(), this);
    auto* admission = state.admission();
    return admission && admission->heldHandles.contains(handle);
}

void Context::AdmitCiphertextAllocation(uint32_t handle) {
    if (vram_budget == SIZE_MAX || !loaded)
        return;
    auto& gpu = deviceContext(*this);
    auto& state = *gpu.planner;
    std::lock_guard lock(state.mutex);
    state.checkOwner(memory_plans.get(), this);
    // A standalone Reload(), getter or Clone() can bypass LoadCiphertext.
    // The caller holds a shared pointer to the source during admission.
    if (!state.active && !state.ordinary)
        DemandCache(gpu, *this).makeRoom(memory::Kind::Ciphertext, ciphertext_cache.at(handle).bytes);
}

void Context::SetVRAMBudget(size_t bytes, size_t margin) {
    if (margin > bytes)
        throw std::invalid_argument("Safety margin exceeds VRAM budget");
    if (!loaded) {
        vram_budget = bytes;
        vram_margin = margin;
        return;
    }
    auto& device = *deviceContext(*this).planner;
    std::lock_guard lock(device.mutex);
    device.idle();
    if (bytes != SIZE_MAX && deviceContext(*this).GPUid.size() != 1)
        throw std::logic_error("A shared VRAM budget requires a single GPU");
    vram_budget = bytes;
    vram_margin = margin;
    if (diagnostics) {
        diagnostics->limit = bytes == SIZE_MAX ? SIZE_MAX : bytes - margin;
        diagnostics->sample(diagnostics->stats.fixedBytes + FIDESlib::GPUliveBytes(diagnostics->device), "SetVRAMBudget");
    }
}

void Context::ResetMemoryStats() {
    auto& context = deviceContext(*this);
    std::lock_guard lock(context.planner->mutex);
    context.planner->idle();
    if (context.GPUid.size() != 1)
        throw std::logic_error("Memory diagnostics require a single GPU");
    if (!diagnostics)
        diagnostics = std::make_shared<memory::Diagnostics>();
    auto& d = *diagnostics;
    d.stats = {};
    d.device = context.GPUid.front();
    d.limit = vram_budget == SIZE_MAX ? SIZE_MAX : vram_budget - vram_margin;
    d.stats.fixedBytes = fixedBytes(context);
    d.sample(d.stats.fixedBytes + FIDESlib::GPUliveBytes(d.device), "baseline");
}

size_t Context::GetVRAMBudget() const { return vram_budget; }
size_t Context::GetVRAMSafetyMargin() const { return vram_margin; }

void Context::EnableMemoryPlanner(PlannerMode mode, PlannerOptions options) {
    auto& device = *deviceContext(*this).planner;
    std::lock_guard lock(device.mutex);
    device.idle();
    if (!memory_plans)
        memory_plans = std::make_shared<memory::Plans>();
    memory_plans->mode = mode;
    memory_plans->options = options;
}

namespace {
void bindOperand(memory::Plans* plans, const std::string& role, memory::Kind kind, const std::shared_ptr<void>& value) {
    if (!plans || role.empty())
        throw std::invalid_argument("Enable the planner and supply a nonempty operand role");
    for (const auto& [other, binding] : plans->operands)
        if (other != role && binding.owner.lock() == value)
            throw std::invalid_argument("An operand cannot have two planner roles");
    auto it = plans->operands.find(role);
    if (it == plans->operands.end() || it->second.kind != kind)
        plans->records.clear(); // the local resource id schema changed
    plans->operands[role] = { kind, value };
}
} // namespace

void Context::BindPlannerPlaintext(const std::string& role, const Plaintext& pt) {
    auto& device = *deviceContext(*this).planner;
    std::lock_guard lock(device.mutex);
    device.idle();
    if (!pt || pt->parent_context.get() != this)
        throw std::invalid_argument("Invalid plaintext context");
    bindOperand(memory_plans.get(), role, memory::Kind::Plaintext, pt);
}

void Context::BindPlannerCiphertext(const std::string& role, const Ciphertext<DCRTPoly>& ct) {
    auto& device = *deviceContext(*this).planner;
    std::lock_guard lock(device.mutex);
    device.idle();
    if (!ct || ct->parent_context.get() != this)
        throw std::invalid_argument("Invalid ciphertext context");
    bindOperand(memory_plans.get(), role, memory::Kind::Ciphertext, ct);
}

void Context::BindPlannerIntermediate(const std::string& role, const Ciphertext<DCRTPoly>& ct) {
    auto& device = *deviceContext(*this).planner;
    std::lock_guard lock(device.mutex);
    device.checkOwner(memory_plans.get(), this);
    auto* session = device.current();
    if (!session || !ct || !ct->loaded || ct->parent_context.get() != this || !device_ciphertexts.contains(ct->gpu))
        throw std::invalid_argument("Bind a device result inside its execution");
    const auto dev = std::static_pointer_cast<FIDESlib::CKKS::Ciphertext>(device_ciphertexts.at(ct->gpu));
    if (dev->isOffloaded() || dev->c0.isModUp() || dev->c1.isModUp() || dev->getLevel() < 0)
        throw std::invalid_argument("Intermediate must be resident in the regular basis");
    for (const auto& [id, object] : session->bound)
        if (session->resource(id).kind == memory::Kind::Ciphertext &&
            std::static_pointer_cast<CiphertextImpl<DCRTPoly>>(object)->gpu == ct->gpu)
            throw std::invalid_argument("Aliased intermediate handle");
    TouchCiphertext(ct->gpu, dev->limbBytes());
    // Ownership moves from a workspace result to a named resource. Keep
    // other temporaries and the producer's peak charged to their own steps.
    detachWorkspace(*session, *dev);
    session->produce(role, ct, 4ull * (dev->getLevel() + 1) * dev->cc.N * sizeof(uint64_t), ciphertext_pinned.contains(ct->gpu));
}

void Context::UnbindPlannerOperand(const std::string& role) {
    auto& device = *deviceContext(*this).planner;
    std::lock_guard lock(device.mutex);
    device.idle();
    if (memory_plans && memory_plans->operands.erase(role))
        memory_plans->records.clear();
}

void Context::DisableMemoryPlanner() {
    auto& device = *deviceContext(*this).planner;
    std::lock_guard lock(device.mutex);
    device.idle();
    memory_plans.reset();
}

void Context::ClearExecutionPlans() {
    auto& device = *deviceContext(*this).planner;
    std::lock_guard lock(device.mutex);
    device.idle();
    if (memory_plans) {
        memory_plans->records.clear();
        memory_plans->storage.reset();
    }
}

void Context::BeginExecution(const std::string& name) {
    auto& gpuContext = deviceContext(*this);
    auto& device = *gpuContext.planner;
    std::lock_guard lock(device.mutex);
    device.idle();
    if (!memory_plans)
        throw std::logic_error("Memory planner is disabled");
    if (gpuContext.rotation_key_eviction_hold)
        throw std::logic_error("Cannot begin execution during a rotation group");
    memory::OperationMeasurement measurement;
    measurement.begin(diagnostics.get(), "BeginExecution");
    auto session = std::make_unique<memory::Session>(*memory_plans, name, device.revision);
    snapshot(*session, gpuContext, *this);
    const bool profiling = vram_budget != SIZE_MAX || memory_plans->options.profileWorkspace;
    session->checkProfileMode(profiling);
    restoreOperands(*session, *this);
    if (profiling) {
        if (gpuContext.GPUid.size() != 1)
            throw std::logic_error("Workspace profiling requires a single GPU");
        const auto id = gpuContext.GPUid.front();
        session->profile(id, FIDESlib::GPUliveBytes(id) + fixedBytes(gpuContext), vram_budget, vram_margin);
        if (vram_budget != SIZE_MAX)
            session->demand = std::make_unique<DemandCache>(gpuContext, *this, session.get());
    }
    if (memory_plans->mode == PlannerMode::Prefetch && session->predicting()) {
        session->transfers = memory::makePrefetch(*session, gpuContext, *this);
        if (session->transfers)
            session->advance();
    }
    ++device.token;
    device.active = std::move(session);
}

void Context::EndExecution() {
    auto& device = *deviceContext(*this).planner;
    std::lock_guard lock(device.mutex);
    device.close(memory_plans.get(), device.token, true);
}

void Context::AbortExecution() {
    auto& device = *deviceContext(*this).planner;
    std::lock_guard lock(device.mutex);
    device.checkOwner(memory_plans.get(), this);
    device.close(memory_plans.get(), device.token, false);
}

ExecutionScope Context::Execution(const std::string& name) {
    auto device = deviceContext(*this).planner;
    std::lock_guard lock(device->mutex);
    // Construct the callback before committing a session. A stale guard cannot
    // finish or abort a later execution, even after an explicit AbortExecution.
    ExecutionScope scope([device, plans = memory_plans, token = device->token + 1](bool commit) {
        device->close(plans.get(), token, commit);
    });
    BeginExecution(name);
    return scope;
}

MemoryPlannerStats Context::GetMemoryPlannerStats(const std::string& name) const {
    auto& device = *deviceContext(*this).planner;
    std::lock_guard lock(device.mutex);
    if (!memory_plans || !memory_plans->records.contains(name))
        throw std::out_of_range("Unknown execution");
    return memory_plans->records.at(name).stats;
}

void Context::ExportExecutionTrace(const std::string& name, const std::string& path) const {
    auto& device = *deviceContext(*this).planner;
    std::lock_guard lock(device.mutex);
    if (!memory_plans || !memory_plans->records.contains(name) || !memory_plans->records.at(name).revision)
        throw std::out_of_range("No complete trace for this execution");
    memory_plans->records.at(name).trace.write(name, path);
}

size_t Context::GetRotationKeyCacheInFlightBytes() const {
    if (!loaded)
        return 0;
    auto& device = *deviceContext(*this).planner;
    std::lock_guard lock(device.mutex);
    device.checkOwner(memory_plans.get(), this);
    return device.active && device.active->transfers ? device.active->transfers->inFlightBytes(memory::Kind::Rotation) : 0;
}

void Context::CheckPlannerAccess() const {
    if (loaded) {
        auto& device = *deviceContext(*this).planner;
        std::lock_guard lock(device.mutex);
        device.checkOwner(memory_plans.get(), this);
    }
}

void Context::ReleasePlanner() noexcept {
    if (loaded && memory_plans) {
        auto& device = *deviceContext(*this).planner;
        std::lock_guard lock(device.mutex);
        device.close(memory_plans.get(), device.token, false);
    }
}
} // namespace fideslib
