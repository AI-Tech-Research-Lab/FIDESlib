# C++ memory planner reference

Start with the [VRAM quick start](../README.md#vram-budgets-and-offload).
See [MemoryPlanner.hpp](../api/MemoryPlanner.hpp) for options and counters.

- [Memory diagnostics](#memory-diagnostics)
- [Learning recurring access patterns](#learning-recurring-access-patterns)
- [Shared VRAM budget and workspace](#shared-vram-budget-and-workspace)
- [Automatic operands and optional bindings](#automatic-operands-and-optional-bindings)
- [Asynchronous transfers](#asynchronous-transfers)
- [Example and offline simulator](#example-and-offline-simulator)

## Memory diagnostics

After loading a single-GPU context, measure an interval with or without the planner.
A snapshot reads bookkeeping without synchronizing CUDA, moving objects or touching
the cache recency order. Reset between executions to keep the current allocations,
cache contents and learned plans and start new counters at the current footprint.

```cpp
cc->ResetMemoryStats();
RunEpoch();
const auto m = cc->GetMemoryStats();
std::cout << m.peakOperation << " peaked at " << m.peakTrackedBytes << " bytes\n";
std::cout << "Key uploads " << m.rotationKeys.h2dTransfers << "\n";
```

| Measurement | Interpretation |
|---|---|
| `rotationKeys`, `bootstrap`, `plaintexts`, `ciphertexts` | Each has a soft `limitBytes`, `residentBytes`, explicitly `pinnedBytes`, `unevictableBytes` including pins and missing snapshots, and current `budgetExcess`. Rotation limits apply per key set. |
| `trackedBytes` | Live device-wide FIDESlib allocator bytes plus this context's fixed tables and top-limb buffers. Cache payloads and the auxiliary polynomial pool are already included. |
| `slabReservedBytes`, `slabIdleBytes` | Device-wide FIDESlib slabs and their unused slices. Do not add the entire reservation to live bytes. Driver reservations, fragmentation and other libraries are outside these figures. |
| `peakTrackedBytes`, `peakOperation` | Largest observed footprint, including temporary pointer arrays in instrumented calls. The initial baseline can itself be the peak. |
| `peakWorkingSetBytes`, `workingSetOperation` | Largest observed sum of distinct operand and result payloads plus the largest simultaneous rotation and bootstrap stage in one outer call. This estimates the required object payload. Allow additional room for fixed storage, other pins and scratch. |
| `peakTemporaryBytes` | Largest within-call peak above both entry and exit. This lower bound can miss temporary allocations hidden by simultaneous frees or persistent growth. |
| `budgetExcess`, `peakBudgetExcess`, `peakExcessOperation` | Current and largest observed excess over the shared budget less the margin. `overBudgetOperations` counts calls that exceeded it, including calls that started above the limit. |
| `maxAdmissionShortfallBytes` | Largest estimated shortfall after demand eviction exhausted eligible objects. Check pins, simultaneous inputs and fixed memory. |
| `hostSnapshotBytes`, `stagingHostBytes`, `pinnedHostBytes` | Host payloads for retained keys, padded bootstrap rows and parked ciphertexts, plus separate staging. Pinned host bytes are a subset of these two figures. Application-owned objects, OpenFHE encodings and container overhead are excluded. |

The four fields `peakExcessFixedBytes`, `peakExcessEntryBytes`, `peakExcessGrowthBytes`
and `peakExcessTemporaryBytes` partition the worst excess into fixed storage, other
bytes present at entry, net growth and the transient peak. Reset after changing
limits to measure only the new configuration.

Each cache and the total report `h2dTransfers`, `h2dBytes`, `d2hTransfers` and
`d2hBytes`. These count cache payloads submitted since context load or reset,
including explicit offload/reload and speculative transfers. A key, matrix block
or operand counts as one transfer regardless of the number of DMA calls.
Per-cache `prefetches` is a subset of uploads. Ciphertext transfers count the
two coefficient arrays, excluding scratch. GPU-encoded plaintext uploads count
the rounded coefficients. Setup, decryption, unrelated copies and pointer tables
are outside these traffic counters. A shared physical context can show other
callers' resident keys and matrices, while traffic belongs to the calling API context.

## Learning recurring access patterns

The optional C++ memory planner records rotation keys, bootstrap matrix blocks and
operands used by a sequence of operations. The first pass uses the usual
cache policies. On later passes `NextUse` evicts keys and bootstrap blocks whose next use
is farthest away, breaking ties with the existing policy (LRU for rotation keys, MRU for
bootstrap). `Prefetch` schedules asynchronous transfers for all four caches. Each cache
keeps its own budget. Operands outside the plan continue to use normal caching.

```cpp
// Configure budgets after key generation and before loading the context.
cc->SetRotationKeyCache(keyBudgetBytes);
cc->SetBootstrapCache(bootstrapBudgetBytes);
cc->LoadContext(keys.publicKey);
cc->EnableMemoryPlanner(fideslib::PlannerMode::Prefetch,
    { .lookahead = 3, .maxInFlightBytes = 32ull << 20 });

for (auto& batch : batches) {
    auto scope = cc->Execution("train");
    TrainStep(batch);
    scope.Finish();
}
auto stats = cc->GetMemoryPlannerStats("train");
cc->ExportExecutionTrace("train", "train.json");  // optional
```

- Use different names for different sequences. The planner observes actual resolved keys,
  including repeated requests and groups that must remain resident together. It never replays
  arithmetic or flushes the cache at a segment boundary. A change in the sequence or its
  length ends prediction and the next complete trace replaces the previous plan.
- A scope that exits without `Finish()` discards its observations. The explicit equivalents
  are `BeginExecution(name)`, `EndExecution()` and `AbortExecution()`. Run one segment at a
  time on a shared GPU context, on one thread. Start it when the context is idle.
- Use `PlannerMode::Trace` for baseline measurements. `stats.last` and `stats.total` report
  requests, hits, loads, logical bytes loaded and evictions. `stats.replayed`, `stats.complete`
  and `stats.fallback` describe the last finished pass. Changing cache budgets or pins during
  a pass makes that trace incomplete. The last complete trace remains available.
  Change budgets and pins between passes when possible.
- Trace storage grows with the actual number of events and workspace allocations
  in host RAM, outside the VRAM budget. During replay the previous trace and the
  new recording coexist. Each successful pass replaces the trace for its name.
  Reuse names across iterations and split very large graphs if RAM is scarce.
  When upgrading, remove `maxEvents` from `PlannerOptions` and rebuild C++ callers.
- `ClearExecutionPlans()` drops the records. `DisableMemoryPlanner()` also disables tracking.
  Both leave the cache contents and all configured limits intact. Individual cache limits
  cover payloads. The shared budget also accounts for workspace.
- JSON traces contain local object IDs, rotation indices, sizes, initial cache state and access
  events. They reveal access patterns. Export only to a suitable destination.

### Shared VRAM budget and workspace

For a single GPU, set the total before `LoadContext()` to start rotation keys and
bootstrap blocks offloaded, even with unlimited individual budgets. You can adjust
the total and margin between executions. A later change cannot make objects built
without host snapshots evictable. This example reserves 512 MiB within 12 GiB.

```cpp
cc->SetVRAMBudget(12ull << 30, 512ull << 20);
cc->LoadContext(keys.publicKey);
cc->EnableMemoryPlanner();  // Prefetch
for (auto& batch : batches) {
    auto pass = cc->Execution("layer");
    RunLayer(batch);
    pass.Finish();
    const auto stats = cc->GetMemoryPlannerStats("layer");
    // Inspect stats.peakWorkspaceBytes, stats.peakBudgetExcess and stats.last.globalEvictions.
}
cc->SetVRAMBudget(SIZE_MAX);
```

Ordinary calls and the first named pass use the same eviction policy.
Before each demand load FIDESlib tries to make room in the requesting cache, then in
the other caches. It uses LRU for keys and ordinary operands and MRU for bootstrap
blocks. Unbound operands participate in eviction. A result can be offloaded at
the next operand access even if that access hits. These demand paths also work
in `Trace`, `NextUse` and after a prediction fails. `stats.last.globalEvictions`
counts evictions triggered by the shared limit.

The recording pass measures allocation lifetimes and incremental workspace peaks
at graph markers, including the outer API calls that load operands. On a supported
Prefetch replay, the space for managed objects at each marker is the total minus
the margin, initial unmanaged bytes and recorded workspace peak, floored at zero.
Each cache also retains its own limit. When freeing shared space the compiler
first considers keys and bootstrap blocks with ready snapshots, then plaintexts
that require staging, then ciphertexts that require a download. It selects the
farthest next use within each class. It checks every intervening peak before
advancing the reload. A failed global exchange stops further speculative transfers
across caches. A new complete workspace profile updates the next replay.

- The recording pass cannot predict a new workspace peak.
  `GetVRAMBudget()` and `GetVRAMSafetyMargin()` report the configured values.
- `unmanagedBytes` includes live FIDESlib allocator bytes on the device at entry
  outside the tracked payloads, plus context tables and top-limb buffers.
  A warm auxiliary polynomial pool is already charged here. `peakWorkspaceBytes`
  counts new workspace, including unbound operands and temporary pointer arrays.
  `peakPlannedBytes` estimates the peak sum of unmanaged, managed and workspace bytes.
  `peakBudgetExcess` measures excess above the limit less the margin, including
  the starting state. Leave room for idle slabs, allocator fragmentation, CUDA
  overhead and allocations outside FIDESlib. Physical GPU usage can be higher.
- Set `PlannerOptions::profileWorkspace` to profile without a finite limit. Changing
  whether profiling is enabled requires a recording pass. The JSON adds `node`
  events, `workspace_peak_bytes` indexed by completed logical steps and
  `workspace_allocations` with marker intervals and reuse slots. An open lifetime
  has a null end. A transfer with a null load only frees space.
- During profiling, `reuseWorkspace` defaults to true. A replay can prefer a released
  slab slice for a later same-size allocation. The allocator checks its free list and
  orders the receiving stream after the freeing stream. A changed allocation sequence
  disables further hints. The direct CUDA allocator skips this optimization.
  `stats.last.workspaceAllocations` and `stats.last.workspaceReuses` count recorded
  allocations and successful reuse hints, respectively. The replay stores one
  device pointer per reuse slot. Disjoint lifetimes can share a slot.

### Automatic operands and optional bindings

By default the planner learns plaintexts and regular ciphertexts at their first use.
An already resident input with unlimited cache and shared budgets needs no transfer
and is skipped until a miss. In a repeated segment, a weak reference identifies the
same external object even if its device handle has changed. A consumed intermediate
is identified by the position of its producer's output, including the output order
of a fused rotation. Only the current pass can supply that value. Unused outputs
do not become planner inputs.

With the context loaded and rotation key 1 available, the following loop needs
no object registration.

```cpp
cc->EnableMemoryPlanner(fideslib::PlannerMode::Prefetch,
    { .maxInFlightBytes = 32ull << 20, .maxPinnedBytes = 64ull << 20 });
for (auto& input : batches) {
    auto scope = cc->Execution("layer");
    auto mid = cc->EvalMult(input, weight);
    auto output = cc->EvalRotate(mid, 1);
    scope.Finish();
    Consume(output);
}
```

- When an input expires, the first call that supplies its replacement resolves the
  slot on demand. Subsequent reloads can be planned. If the previous object is still
  alive, its speculative upload can go unused. A mismatch stops prediction and the
  graph is relearned. A changing slot waits for two consecutive uses of the same
  object across passes before speculating again. The API always uses its actual arguments.
- To make a fresh batch available for prefetch at entry, call
  `cc->BindPlannerCiphertext("input", input)` before opening each segment.
  `BindPlannerPlaintext("weight", weight)` also accepts replacements between passes.
  Call `BindPlannerIntermediate("hidden", mid)` immediately after its producer for
  an explicit intermediate role. Explicit bindings have priority. Set
  `PlannerOptions::autoBindOperands = false` for explicit operand roles only.
  JSON resource entries mark automatically discovered objects with `automatic`
  and inputs first resolved at demand with `late_bound`.
- Explicit roles for weights and inputs are context-wide weak references. Keep them alive, rebind
  them or call `UnbindPlannerOperand(role)` before starting another segment. Rebinding the
  same role and type preserves the trace. Adding, removing or changing the type of a role
  clears recorded plans and statistics. Each object can have one role.
- Explicit roles and external input bindings remain live through segment exit. Each
  intermediate has one producer per pass. The planner records a `produce` marker
  and protects operands through the outer API call's `release` markers.
  Releasing a bootstrap block also waits for its entire transform stage, including rotations.
- Before the next outer call the planner drops an automatic intermediate if
  the application has released its last reference. A `retire` marker records
  this point without downloading the result. A retained alias keeps the value
  usable. A change in the sequence of retirements invalidates the prediction
  for that pass. The ciphertext cache counts produced values, while the shared
  budget already includes their original buffers in the workspace or entry
  footprint. A later reload uses the ordinary managed transfer accounting.
- Only regular two-component ciphertexts are eligible. Each planned eviction copies the
  latest device value to the host, including in-place changes. A later upload can reuse
  that pinned snapshot. Finish and abort preserve offloaded results for ordinary reload.
  A shape change or insufficient space can force demand loading.
- `PlannerOptions` has independent switches `rotationKeys`, `bootstrapBlocks`, `plaintexts`
  and `ciphertexts`, all enabled by default. `maxPinnedBytes` limits extra plaintext and
  ciphertext staging per execution (256 MiB by default). Existing key and bootstrap
  snapshots use their own storage. Prefetching a plaintext with deferred GPU encoding
  materializes its CPU encoding to stage the upload.

### Asynchronous transfers

Prefetch currently requires one GPU, U64 limbs, pinned host snapshots and pinned staging
tables. The planner uses `NextUse` on unsupported replays. Check `stats.effectiveMode` and
`stats.fallback` for the actual policy and reason. A zero lookahead or in-flight limit disables
prefetch. Calling `EnableMemoryPlanner()` selects `Prefetch`. For predictive
eviction with on-demand loads, call `cc->EnableMemoryPlanner(fideslib::PlannerMode::NextUse)`.

- At the start of the first eligible replay the planner simulates demand-only `NextUse`.
  It pairs each load with its evictions and walks the recorded sequence backward to find
  the final reader of each victim. Each exchange moves to the earliest legal marker that
  preserves this order and fits the memory and transfer limits. The compiler keeps the
  simulated admission order. If a cache exchange becomes unsafe, remaining requests
  in that cache use the demand path. Independent caches can continue prefetching.
- `lookahead` counts upcoming steps including the next request. It defaults to `SIZE_MAX`,
  so capacity and dependencies can determine the full window. Set a finite value to
  limit speculation. A fused group occupies one step. Explicit offloads form barriers.
  A mandatory load that cannot be prefetched stays on demand.
- On subsequent passes `stats.reusedTransferPlan` tells you if the compiled commands
  were reused. Changes in starting residency, recency, pins, cache budgets or
  prefetch limits trigger recompilation. Execution dispatches commands at entry and
  at subsequent graph markers, independently of measured durations.
- A nonblocking CUDA stream uploads pointer tables and limbs and downloads modified
  ciphertexts. Key readers use partition stream dependencies. At first use of a
  bootstrap block, plaintext or ciphertext, the legacy CUDA stream waits on that
  upload event. This covers subsequent kernels on all blocking compute streams
  while the host can enqueue further operations. The independent copy stream can
  continue with later transfers. Events also protect reuse after the last reader.
  `IsRotationKeyResident()` is true once the key holds VRAM. The resident byte count
  includes `GetRotationKeyCacheInFlightBytes()`. Finish and abort drain outstanding copies.
  The planner reuses pinned pointer staging until plans are cleared or disabled.
- Each upload reserves part of `maxInFlightBytes` until first use or eviction, even if the
  GPU finishes the copy earlier. `peakInFlightBytes` reports the peak reservation. CUDA
  events enforce dependencies and the physical byte limit. Completion determines
  when storage is safe to recycle. It never selects a marker or a victim. For
  example, with lookahead three, room for three keys and
  a two-key transfer limit, a cold sequence A, B, C prefetches A and B at entry, then C
  after dispatching A. The sequence is the same even if B finishes copying before A runs.
- `readerStreamWaits` counts non-key uploads with a first-use dependency on the GPU.
  `transferHostWaits` counts blocking event waits for transfer capacity, host staging
  reuse or materializing a downloaded ciphertext for a demand reload. It excludes
  segment drains and synchronization inside ordinary HE operations. Planned ciphertext
  exchanges can reuse the same pinned rows in both directions, ordered on the copy stream.
- `stats.last.loads` counts demand loads. `loadedBytes` includes both demand and prefetched
  logical sizes, including ciphertext workspace. `asyncOffloads` and `downloadedBytes`
  count planned ciphertext downloads and their actual payload. The per-family counters
  are `rotationPrefetches`, `bootstrapPrefetches`, `plaintextPrefetches` and
  `ciphertextPrefetches`. `pendingRequests` counts requests for unfinished copies separately from hits.
  `readyPrefetches` and `latePrefetches` classify first use at host request time.
  `unusedPrefetches` and `unusedBytes` include uploads unused by segment end.

## Example and offline simulator

The [example](../examples/memory-planner) compares three cold passes for five keys and a cache
that holds three. It records the baseline, replays NextUse and runs Prefetch. A fourth
output path also exports the example below. The optional benchmark measures wall time
outside the planner. See the [single-GPU measurements](memory-planner-benchmarks.md)
for end-to-end comparisons with demand caching, including mixed epochs and bootstrap.

For `A B C D B C E` and a cold three-key cache, the compiled exchanges are

| After dispatching | Evict | Upload | First use (one-based) |
| --- | --- | --- | --- |
| At entry | — | A, B, C | 1, 2, 3 |
| A (step 1) | A | D | 4 |
| D (step 4) | D | E | 7 |

D and E each have two intervening steps. B and C remain available for reuse. After
a successful prefetch replay, the JSON field `compiled_transfers` contains the marker
(`after_steps`), first use (`use_step`), victim IDs (`evict`) and incoming ID (`load`).
IDs refer to the trace's `resources` array. With FIDESlib installed under `install/`, run these commands from the repository root.

```bash
cmake -S examples/memory-planner -B build/example -DCMAKE_PREFIX_PATH="$PWD/install"
cmake --build build/example
build/example/planner-example build/record.json build/replay.json build/prefetch.json build/intervals.json
# A weight, a new input per pass, a named intermediate and a rotation.
build/example/planner-example --operands build/operands.json
# Three warm-up rounds, then 30 timed cold/warm pairs per policy with GPU synchronization.
build/example/planner-example --benchmark

# The standalone simulator requires C++20 and the nlohmann_json CMake package, without CUDA.
cmake -S tools/memory-planner -B build/planner
cmake --build build/planner
ctest --test-dir build/planner
build/planner/memory-planner build/record.json
build/planner/memory-planner build/replay.json
```

The simulator emits CSV for the baseline, LRU, MRU and next-use policies, starting from
the recorded residency. Additional arguments set alternative rotation budgets in bytes per
key set. `matches_recording` compares hits and eviction order. Peaks count logical payload
bytes. On this cycle the baseline loads 15 keys and next-use loads 9. These counts measure
traffic, and wall time depends on the workload and hardware. The simulator evaluates
synchronous policies. It ignores speculative uploads when replaying the demand sequence,
so a prefetch trace can differ in hits and evictions. To verify overlap, run
`nsys profile --trace=cuda -o planner build/example/planner-example` and compare the
H2D and kernel rows during the prefetch pass.
