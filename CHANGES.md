# Changelog

All notable changes to FIDESlib are documented in this file. This release is the
result of the `cleanup` integration branch (merged PRs #47, #48 and #49) and the
work it accumulated since the previous release, **FIDESlib 2.1.3**. It closes
issues #11, #15, #29, #32, #33 and #42, and supersedes pull requests #18, #45
and #46.

## Fork: OpenFHE v1.6.2 security levels, complex FE bootstrapping, one level saved (unreleased)

- **New security levels** `HEORG24_128`, `HEORG24_192`, `HEORG24_256` and `HE_SPARSE_H192_128`
  (OpenFHE 247c691), appended to `SecurityLevel` with OpenFHE's values.
- **Complex FE functional bootstrapping** (OpenFHE c4355ef): with `CKKSDataType::COMPLEX`,
  `EvalFEFuncBootstrap` and the shared-powers precomputation evaluate the function on the real
  and the imaginary parts; the GPU runs the second channel bit-exact with the CPU reference.
- **StC-first and FE bootstrapping save a level** (OpenFHE ae8c8b7): SlotsToCoeffs ends on the
  towers the modulus raise starts from, with the correction and the raised scaling factor folded
  into its matrices, so the input needs `levelBudget[1]` levels instead of `levelBudget[1] + 1`.
  An input whose scaling factor differs from its level's now throws. The default correction
  factor follows OpenFHE's new noise-floor estimate for every bootstrap, and two-iteration
  StC-first lowers a defaulted factor as OpenFHE does (`GetStCFirstAutoIteration`, a FIDESlib
  accessor in the reference patch, hands the lowering to the GPU).
- Both OpenFHE patches in `deps/` carry the three backports on top of v1.6.1.
- New `ComplexSharedPrecomputation` FE test (CPU vs GPU, bit-exact).

## Fork: HYBRID_TERNARY secret key distribution (unreleased)

- **New `SecretKeyDist::HYBRID_TERNARY`**, backported from OpenFHE v1.6.2 (openfhe-development
  commit 8b0e4c6): a uniform ternary secret, with bootstrapping's modulus raise done under the sparse
  secret encapsulation of `SPARSE_ENCAPSULATED`. It keeps uniform ternary security (and its larger
  modulus budget) while bootstrapping with the encapsulated overflow bound, approximation and depth.
- Both OpenFHE patches in `deps/` carry the backport on top of v1.6.1; the FIDESlib reference
  changes they already held are unchanged, and `modevallevels` still sets the EvalMod depth.
- The GPU pipeline needs no new code: `HYBRID_TERNARY` takes the `ENCAPS` bootstrap configuration
  and OpenFHE's sparse switching keys, as `SPARSE_ENCAPSULATED` does (`IsSparseEncapsulated`).
- New `EvalBootstrapHybridTernaryDense` compat test (CPU vs GPU, bit-exact).

## Fork: device ciphertext copies without host waits (unreleased)

- **`CopyDeviceCiphertext` no longer blocks the host.** Every api `EvalXxx` and `Clone()` copies
  the source ciphertext on the GPU, and the copy used to call `RNSPoly::sync()` on both components
  first: one `cudaStreamSynchronize` per limb stream and per partition stream, about 59 per copy.
  The new `RNSPoly::waitLimbStreams()` orders each partition's main stream after the work pending
  on its limb and special-limb streams with events instead, so the copy still reads finished
  values and the host keeps enqueueing. A chain of plaintext multiplications, rotations and
  additions at N = 2^16 (one H100 NVL) went from 880 µs to 716 µs per step, the same as with no
  ordering at all.
- New `AsyncCiphertextCopyTests` chain operations without synchronizing until the end, also with
  the source written to or released right after the copy is enqueued, and check values, level and
  noise scale degree on one or several GPUs.

## Fork: opt-in NVTX memory timelines (unreleased)

- **NVTX lifetime tracking is off by default.** The memory timelines (`N x Label - X.XX MB` per
  object kind, the `Context` breakdown and the `FIDESlibPool` row) are drawn only when
  `FIDESLIB_NVTX_LIFETIMES` is `1`, `true`, `on` or `yes` at startup (read once, at the first
  query; `CudaNvtxLifetimesEnabled()` reports it). Tracking re-summed the footprint of every live
  object of a kind on each creation, destruction and resize, even without Nsight attached:
  loading and releasing 32 Kumo-S plaintexts took 31.7 ms with 424 plaintexts resident and
  75.7 ms with 2,183, against 17.8 ms for both with tracking suppressed. With it off, the
  registry calls return before touching the registry, querying memory getters or formatting
  ranges. NVTX function ranges and the cache resident-byte counters are unchanged.
- With tracking on, the lifetime registry is now guarded by a mutex: objects created and
  destroyed from several host threads no longer race on it.

## Fork: GPU plaintext encoding (unreleased)

- **`SetGPUPlaintextEncoding(bool)` / `GetGPUPlaintextEncoding()`** (default on) — with it on
  and devices set, `MakeCKKSPackedPlaintext` runs only the part of OpenFHE's CKKS encoding that
  all RNS limbs share (IFFT, scaling, rounding to `2*slots` integers) and keeps those
  coefficients (`PlaintextImpl::coefficients`, a `RawPlainCoefficients`). `LoadPlaintext` uploads
  them once and reduces them modulo each prime, applies the noise-degree / wide-value factor and
  takes the NTT on the GPU (`Plaintext::load(const RawPlainCoefficients&)`), which is also how an
  evicted plaintext reloads. The device limbs are bit-identical to the CPU path for the four
  scaling techniques, REAL and COMPLEX, dense and sparse packing, every level, noise scale degree
  1 and 2, scaled values wider than 64 bits, and two GPUs.
- The OpenFHE plaintext in `PlaintextImpl::cpu` stays unencoded until the CPU needs it:
  `Encrypt`, the CPU fallbacks, `==`, `SetLength`/`SetSlots` call the new
  `PlaintextImpl::EnsureCpuEncoding()`, which runs OpenFHE's `Encode()` once and applies the
  metadata OpenFHE sets afterwards. Requests OpenFHE would reject go through OpenFHE unchanged,
  with the same exceptions.
- **Behavior change for code that uses `PlaintextImpl::cpu` directly.** Plaintexts made on a
  context with devices now hold an unencoded OpenFHE plaintext: call `EnsureCpuEncoding()`
  before reading its element, scaling factor or noise scale degree (before it, the element is
  empty and in COEFFICIENT format, and the scale is not yet raised to the degree), or turn the
  option off with `SetGPUPlaintextEncoding(false)`. Replacing `cpu` with another OpenFHE
  plaintext stays safe: `HasGPUEncoding()` then turns false and `LoadPlaintext` uploads the
  replacement.

## Fork: OpenFHE EvalSum family (unreleased)

- **`EvalSum`, `EvalSumRows`, `EvalSumCols` on the GPU** — with `EvalSumKeyGen`,
  `EvalSumRowsKeyGen` and `EvalSumColsKeyGen`, and the CPU fallback before `LoadContext()`
  forwarding to OpenFHE. Bit-identical to OpenFHE 1.6.1 for FLEXIBLEAUTO, FLEXIBLEAUTOEXT,
  FIXEDAUTO and FIXEDMANUAL, dense and sparse packing. OpenFHE already folds all three with the
  lazy radix-`PARTIAL_SUM_RADIX` `EvalSumRadixFold`, so the GPU runs `Accumulate` with the same
  schedule; `EvalSumCols` adds OpenFHE's level-0 mask multiplication and its right fold.
- Differences from the OpenFHE signatures: the keygens return nothing and the evaluations take
  no key map (the keys stay in the context, like `EvalRotate`); `EvalSumRows`' second argument is
  named `rowSize`, which is how OpenFHE uses its `numRows`; only `subringDim` 0 or the cyclotomic
  order is accepted. Zero or out-of-range `rowSize`/`numCols` throw instead of dividing by zero.
- `Accumulate` accepts a negative stride (a rightward fold with the same schedule); `stride == 0`
  stays a no-op.
- `Ciphertext::rotate_hoisted` and `Accumulate` take an optional `normalize`/`normalizeIndexes`
  flag (default `true`, unchanged behavior). The EvalSum family passes `false`: OpenFHE applies
  the raw automorphism `5^step`, while the slot normalisation turns a step above `slots/2` into its
  negative equivalent and a multiple of `slots` into a plain copy — the same values on a sparse
  ciphertext, but not the same bits. `AccumulateSum` keeps the normalisation, so on sparse packing
  it can still differ bitwise from its CPU fallback when a step is a multiple of `slots` or the
  context also holds the key of a step's negative equivalent (unchanged, not covered by tests).

## Fork: FE functional bootstrapping (unreleased)

- **Fourier-extension functional bootstrapping on the GPU** — OpenFHE 1.6.1's
  `EvalFEFuncBootstrapSetup`, `EvalFEFuncBootstrap`, `EvalFEFuncBootstrapPrecompute` and
  `EvalFEFuncBootstrapWithPrecomp`, plus `FHECKKSRNS::GetFEFBTDepth`, with the CPU fallback before
  `LoadContext()`. Bit-identical to the CPU reference for the three secret distributions, the four
  scaling techniques, REAL and COMPLEX data, dense and sparse packing and level budgets `{3,2}` /
  `{1,1}`. `BootstrapMode::FEFBT` is no longer reserved: a slot set up only for it cannot be
  bootstrapped normally and vice versa.
- **Standard bootstrapping and FE functional bootstrapping on the same slot count** — one context
  can set up both for one slot count (each with its own level budget and `dim1`, in either order)
  and evaluate both on the same ciphertexts and keys. The api keeps one OpenFHE precomputation per
  (slot count, mode) and installs the one each operation reads; `EvalBootstrapKeyGen` covers every
  mode set up for the slot count; the GPU stores the precomputations by (slot count, kind), and the
  FE pipeline selects its own with `BootPrecomputationScope`. Previously the second setup threw
  `Bootstrap setup conflict for slots=…`. The standard and SlotsToCoeffs-first setups still
  exclude each other.
- **`SeriesPowers`** — an opaque handle to the shared powers of the complex exponential; it keeps
  its context alive, frees its VRAM first, and is not managed by the ciphertext cache.
- **Up-front validation** — setup arguments OpenFHE indexes unchecked or rejects only at the first
  evaluation, non-finite or degenerate coefficients, and an exact level-sufficiency check (the
  minimum workable depth runs; one level below throws instead of running the GPU out of towers).
  A series below degree 5 ending in zeros is rejected on both backends; the OpenFHE reference
  crashes on it.
- The decode-first bootstrap prefix (deplete, SlotsToCoeffs, ModRaise, CoeffsToSlots) is shared by
  `EvalBootstrapStCFirst` and the FE pipeline (no behavior change).
- Example `examples/fe-functional-bootstrap`, documentation
  [docs/fe-functional-bootstrapping.md](docs/fe-functional-bootstrapping.md) (usage, depth sizing,
  limits and security notes).

## FIDESlib 2.2.0

FIDESlib 2.2.0 is the **CPU/GPU bit-compatibility** release. Every GPU operation
that OpenFHE can evaluate on the CPU now produces a ciphertext that is *bit-identical*
to the patched-OpenFHE CPU reference, verified with exact ciphertext comparison
(`ASSERT_EQ_CIPHERTEXT`) rather than decrypt-level tolerance. That includes the
previously value-only cases: SPARSE_ENCAPSULATED bootstrapping and the start-offset
rotation fold. The release also adds SlotsToCoeffs-first and iterative bootstrapping,
complex-valued CKKS, the server→client return path, a full local coverage/tooling
pipeline, and portable NTT/INTT kernels.

### Requirements

- **OpenFHE 1.6.1 (patched)** is now required (`find_package(OpenFHE 1.6.1 ... EXACT)`),
  replacing the previous `fideslib-ref-v1.5.1.1` reference.
- The auto-installer (`FIDESLIB_INSTALL_OPENFHE=ON`) gains selectable source modes and
  now builds OpenFHE's **static** libraries so FIDESlib can link against the installed
  prefix:
  - `FIDESLIB_OPENFHE_SOURCE=patch` (default) — official v1.6.1 + `deps/fideslib-1.6.1-compile.patch`,
    the full set of reference changes FIDESlib matches bit-for-bit.
  - `FIDESLIB_OPENFHE_SOURCE=patch-minimal` — v1.6.1 + `deps/fideslib-1.6.1-compile-minimal.patch`,
    only the compilation/API surface FIDESlib builds against (no bit-exact reference changes).
  - `FIDESLIB_OPENFHE_SOURCE=port` — the fully modified 1.6.1-fideslib fork branch.
- **Non-FMA codegen guard.** FIDESlib reproduces OpenFHE's Chebyshev / functional-bootstrapping
  arithmetic bit-for-bit, which requires both sides to use identical (non-FMA) floating-point
  codegen. CMake now warns at configure time if OpenFHE was built with FMA-enabling flags, and
  a runtime probe (`OpenFheCompat`, `FIDESLIB_OPENFHE_FMA_FLAGS`) throws unless
  `FIDESLIB_ALLOW_OPENFHE_FMA=1` is set. Build OpenFHE with `-DWITH_NATIVEOPT=OFF`.

### Bootstrapping

- **SlotsToCoeffs-first (decode-first) bootstrap** — `EvalBootstrapStCFirst(ct, numIterations, precision)`
  and the `btsfirstboot` flag on `EvalBootstrapSetup`. Includes the FLEXIBLEAUTO/FLEXIBLEAUTOEXT
  depletion correction, the sparse-decode slot fix (sparse case doubles the decoded message under
  the REAL default), and the FIXEDAUTO tower drop.
- **Iterative bootstrap** — `EvalBootstrap`/`EvalBootstrapInPlace` accept `numIterations`
  (second error-correcting pass) and `precision`, with the level alignment of the first `EvalSub`
  and the FIXEDAUTO-only tower drop handled correctly. All four scaling techniques
  (FLEXIBLEAUTO, FLEXIBLEAUTOEXT, FIXEDAUTO, FIXEDMANUAL) are covered.
- **Per-slot bootstrap-mode guardrails** — a new `BootstrapMode` (UNCONFIGURED / STANDARD /
  STC_FIRST / FBT / FEFBT) prevents evaluating one bootstrap mode against a precomputation
  configured for the other (which would silently misroute). `isComplex` is populated from the
  OpenFHE CKKS datatype.
- **Latest Chebyshev / key-switch stack** — T2_norescale GPU reorder, fused complex weighted sum
  (WSum), `bootK = 1.0` `GetRawParams` fix (`g_coefficientsSparse` / SPARSE_TERNARY), the
  non-FMA `ElemForEvalMult`, and compressed 1-slot constant plaintexts that keep only the used
  slots (sparse/stride-compressed operands).

### API

- **Server→client return path** — `CryptoContextImpl::UnloadCiphertext(ct)` materializes the host
  copy (including the extended/modUp basis) and evicts the GPU ciphertext; `SerializeToFile` /
  `DeserializeFromFile` overloads for `Ciphertext` round-trip it. A GPU server can now compute,
  unload, serialize and ship results without holding the secret.
- **Mutable operations** — every `Eval*Mutable*` entry point is wired to the FIDESlib `*Mutable`
  GPU primitives and OpenFHE's mutable ops, mutating operands in place and matching the immutable
  forms bit-for-bit.
- **Complex-valued CKKS** — the public `CCParams<CryptoContextCKKSRNS>::SetCKKSDataType(COMPLEX)`
  / `GetCKKSDataType()` API is exposed (new `CKKSDataType` enum in `api/Definitions.hpp`), so
  `MakeCKKSPackedPlaintext` carries the imaginary parts through the encoding and complex ciphertext
  arithmetic runs on the GPU. The internal complex machinery (complex scalar `addScalar`/`multScalar`,
  the fused complex weighted sum) already backed complex bootstrapping; the missing piece was the
  public datatype switch. Covered by `OpenFHECompatTests.ComplexDataType` (encoding + GPU
  arithmetic) and `OpenFHECompatTests.ComplexBootstrap` (CPU and GPU complex bootstrap agree).
- **Sparse plaintext compression** — a plaintext created with fewer than the maximum slots
  (`MakeCKKSPackedPlaintext(..., slots)`) is stored **compressed** on the GPU: `RNSPoly::loadConstant`
  keeps only the used slots per limb (a stride-decimated `2*slots`-value representation) instead of
  `N` values, and the arithmetic kernels consume that layout directly through their
  strided/broadcast operand paths. This cuts VRAM for the bootstrap precomputation matrices
  (CtS / StC / LT) and for large constant plaintexts.
- `SetLevel` is now a **pure tower drop** on the GPU (matching OpenFHE, which never touches values).
- `EvalNegate` is an exact negation with no extra depth; the plaintext/ciphertext CPU fallbacks'
  bad `any_cast` is fixed.
- Guardrails converted from silent `assert` / `exit(-1)` / empty-return paths to exceptions
  (`GetBootPrecomputation`, `GetSecretSwitchingKey`, the `RawCiphertext` missing-key lookups, and
  the remaining `Ciphertext` adjust-failure paths, which previously default-constructed in release
  builds).

### Performance

- **Lazy Shoup / lazy modular reduction** across the arithmetic kernels.
- **Portable 1D NTT/INTT kernels** (`src/NTT_1D.cu`, `src/INTT.cu`, `src/INTT_1D.cu`) and a
  reworked NTT stack; the fusion kernels adopt the bit-identical **one-multiply rescale**
  (`(in - A) * q_l^-1`), removing the dead all-pairs `QlQlInvModqlDivqlModq` table (host mirror +
  device global) and one multiply + one global load per element.
- **Streamed weighted sum** in `evalPartialLinearWSumCompat` (one scaled term live at a time),
  dropping peak live temporaries from `limit + 1` ciphertexts to 3 at the widest bootstrap levels —
  important on small cards.
- Chebyshev / Paterson–Stockmeyer evaluation optimizations.
- `sm_75` added to the default CUDA architecture list.

### Bit-compatibility and interoperability

- New exhaustive `test/OpenFheCompatTests.cu` pins bit-exact CPU===GPU output for the whole
  ciphertext-producing API surface: arithmetic (ct∘ct, ct∘pt, ct∘scalar, in-place, mutable, swapped
  argument order), rotations (`EvalRotate`, `EvalFastRotation`, hoisted multi-index, extended-basis
  multi-index), Chebyshev, accumulate, all bootstrap modes and their FIXEDMANUAL/FIXEDAUTO/
  FLEXIBLEAUTOEXT combinations, `SetLevel`, extended-basis export, and the server→client path.
- **Extended (modUp) basis round-trip** — `Ciphertext::store`/`RNSPoly::store` and the api download
  path include the special/`P` towers, so `EvalFastRotationExt` (single- and multi-index) produces
  the same 5-tower `QL·P` result as the CPU reference.
- **FIXEDAUTO** plaintext degree raise in `Plaintext::adjustScaleAndLevel` mirrors the patched
  `AdjustLevelsAndDepthInPlace` (fixes `CiphertextAdjustMatrix` and the `ExtractContextShowPtMult*`
  cases).
- **FIXEDMANUAL** double-angle rescale placement and T2km1 level alignment fixed.
- **SPARSE_ENCAPSULATED bootstrap is bit-exact** against the in-context stock reference across
  the sparse ({3,3}), fully-packed, LT ({1,1}) and iterative (`numIterations=2`) configurations —
  the previously value-only O6c carve-out is resolved (`EvalBootstrapSparseEncaps`,
  `EvalBootstrapSparseEncapsDense`, `EvalBootstrapSparseEncapsLT`,
  `EvalBootstrapSparseEncapsIterative`).
- `Accumulate` unified into a single lazy radix fold driven by `ACCUMULATE_SUM_RADIX`
  (the previous radix-4 eager cascade is gone). The `start`-offset `AccumulateSum` variant is now
  **bit-exact** too: the patched OpenFHE reference's start-offset
  `EvalPartialSumInPlace(ct, stride, size, radix, startFactor)` runs the same lazy fold on the CPU
  (folded into `deps/fideslib-1.6.1-compile.patch` and the fork branch `1.6.1-fideslib`).
- `src/CKKS/openfhe-interface` ported to the mainline 1.6.1 API (canonical sparse-parameter getters,
  the 7-argument `EvalBootstrapSetup` with `modevallevels`).

### Tooling, testing and diagnostics

- **Local coverage pipeline** — `scripts/run_coverage.sh` and the sharded, resumable
  `scripts/run_coverage_sharded.sh` (one test case per process, crash-isolated, accumulating gcov
  counters, resumable via a done-file). Baseline figures and caveats are recorded in
  [COVERAGE.md](COVERAGE.md): api line coverage **96.7 %** / functions **100 %**, api-core view
  95.7 % lines / 99.5 % functions on the full suite.
- **Static kernel-usage report** — `scripts/kernel_usage.py` + [KERNEL_USAGE.md](KERNEL_USAGE.md)
  classify every `__global__` kernel under `src/` and `api/` by reachability and cross-check launch
  sites against the gcov report (gcov cannot instrument device code).
- **[BITCOMPAT.md](BITCOMPAT.md)** documents the CPU/GPU bit-compatibility campaign, its landing
  zones and the resolved issues (R1–R15).
- **NVTX memory-aware lifetimes** — object timelines render as `N x Label - X.XX MB`; the memory
  pool gets its own `FIDESlibPool` row (`Chunks of 512KB (2048 chunks) = 1GB`); the `Context` row
  reports its aggregate footprint with a `Precomputed`/`Buffers` breakdown, and re-renders are
  de-duplicated.
- Coverage builds skip `nvcc -G` (gcov only needs host data), fixing `too many resources requested
  for launch` on large kernels.

### Bug fixes

- Issue #42: `evalChebyshevSeries` mapped the interval into `[-1, 1]` with half the interval
  **width** instead of the **midpoint**; every interval not symmetric about 0 (or starting at 0)
  evaluated the polynomial at the wrong point. Both branches now shift by the midpoint, matching
  OpenFHE.
- Issue #15: the NTT/OpenFHE test failures reported against the 2.0 release are resolved — the NTT
  suites are rewritten against the current kernels and the OpenFHE interface/bootstrap suites are
  bit-exact.
- Issue #31: asymmetric Chebyshev-interval bootstrap failure.
- `rotate_hoisted` non-fused path copies all metadata to the results; the `ext` contract is documented.
- `LimbPartition::multPt` uses the top limb of the current level (FIXEDMANUAL `multPt` with rescale
  was wrong below the top level).
- `addPt`/`subPt`/`multPt` reject a plaintext with too few limbs instead of silently producing a
  wrong result.
- `Accumulate`/`Broadcast` reject `bStep` values that would hang or give wrong sums.
- Bootstrap rejects inputs with fewer limbs than their `NoiseLevel` needs (previously returned garbage).
- The CUDA stream pool is created lazily instead of from a static initializer.
- `clearAuxilarPoly` synchronizes once instead of recording an event per pooled buffer.
- `CiphertextImpl` copy-constructor infinite recursion fixed (a `shared_ptr` was `static_cast` to
  the reference type through the very constructor being defined).
- `Limb` size asserts corrected for the `num_elem = -1` default (Debug-only failure).
- `ASSERT_EQ_CIPHERTEXT` now evaluates its arguments exactly once; the suspected `rotate_hoisted`
  heap corruption (BITCOMPAT O2/P3) was a test-harness bug, and `EvalFastRotationHoisted` is
  re-enabled.

### Removed / changed

- `test/BugTests.cu` removed (superseded by the compat/interface suites).
- `deps/openfhe-1.5.1.patch` and `deps/fideslib-ref-1.5.1.1.patch` removed; superseded by the
  OpenFHE 1.6.1 patches.
- `deps/draft-start-accumulate-radix-lazy.patch` removed; folded into
  `deps/fideslib-1.6.1-compile.patch` (and the OpenFHE fork branch `1.6.1-fideslib`).
- The dead `QlQlInvModqlDivqlModq` table (host mirror and device global) removed.
- `clang-format` applied across the tree.

### Fixed issues

| Issue | Title | Resolution |
|---|---|---|
| **#42** | `evalChebyshevSeries` maps the domain with half the interval WIDTH instead of the MIDPOINT | Fixed: both affine-map branches shift by the midpoint, matching OpenFHE. |
| **#33** | CKKS bootstrapping incorrect under SPARSE_ENCAPSULATED on GPU (garbage output; SIGSEGV with `numIterations=2`) | Fixed: SPARSE_ENCAPSULATED bootstrap is **bit-exact** across sparse/dense/LT/iterative; the `numIterations=2` SIGSEGV is gone. |
| **#32** | Plans to add StC-first bootstrapping? | Implemented: `EvalBootstrapStCFirst` + the `btsfirstboot` setup flag (all scaling techniques). |
| **#29** | Iterative bootstrapping | Implemented: `EvalBootstrap(..., numIterations, precision)` (all four scaling techniques). |
| **#15** | Multiple NTT and OpenFHE Test Failures (FIDESLIB Release 2.0) | Fixed: NTT suites rewritten against the current kernels; OpenFHE interface/bootstrap suites are bit-exact. |
| **#11** | Complex-values Bootstrapping | Implemented: public `SetCKKSDataType(COMPLEX)` / `GetCKKSDataType()`; complex encoding, arithmetic and bootstrap covered by tests. |

The Chebyshev-interval family from the same report is also addressed: **#31** (asymmetric
Chebyshev-interval bootstrap failure) and **#24** (interior coefficients exactly `0.0`), both
previously closed and carried by this line.

### Superseded pull requests

| PR | Title | Why it is redundant |
|---|---|---|
| **#45** | Fix: GPU compatibility for V100, with CUDA 12.x and sm_70 | The `nvidia-smi` architecture auto-detection + portable default (incl. `70-real`) and the associated `MAXP`/level/limb-count/API fixes are all present in this tree. |
| **#18** | Added complex scalar addition and complex scalar multiplication | Implemented here: complex `addScalar`/`multScalar`, the fused complex WSum, the complex CKKS datatype API, and complex bootstrapping (see #11). |
| **#46** | Version 2.1.4 | Closed earlier; this release supersedes it (2.2.0). |

The merged PRs #47 (NVTX memory lifetimes), #48 (coverage/tooling) and #49 (StC + iterative
bootstrap + OpenFHE 1.6.1) are part of this release.

### Known issues

- **Multi-GPU** (`LimbPartitionMGPU.cu`) is not exercised by the single-GPU test/coverage run
  (see KERNEL_USAGE.md). Known multi-GPU limitations (peer-copy transport and P2P probing on
  hosts where `cudaDeviceCanAccessPeer` cannot be trusted, `ASSERT_ERROR_OK` NaN detection) are
  tracked as future work (issue #28) and are unrelated to the single-GPU bit-compatibility of
  this release.
- The batched (`LimbPartitionBatch.cu`) kernel paths are not exercised by the single-GPU
  coverage run (see KERNEL_USAGE.md).
- The only remaining note is a **non-compatibility** design decision, tracked in
  [BITCOMPAT.md](BITCOMPAT.md) (O7): the api type-erasure direction (`std::any` at the public
  header boundary). All bit-compatibility items (O1–O6, O8–O11) are resolved.

### Verification

Full test suite against the **full patched OpenFHE 1.6.1** reference
(`deps/fideslib-1.6.1-compile.patch`, `FIDESLIB_OPENFHE_SOURCE=patch`), `FIDESLIB_ARCH=89-real`,
on an RTX 4060 Ti (8 GB):

| Suite | Result |
|---|---|
| `OpenFHECompatTests` | 75 / 75 pass |
| `OpenFHEBootstrapTests` | 88 / 88 pass |
| `OpenFHEInterfaceTests` | 192 / 192 pass |
| `NTTTests` | 48 / 48 pass |
| `NegacyclicNTTTests` | 20 / 20 pass |
| `MathTests` | 5 / 5 pass |
| `AccumulateBroadcast` | 2 / 2 pass |
| `BaseTests` | 25 / 25 pass |
| `LimbKernelTests` (incl. `LimbKernelTest32`) | 26 / 26 pass |
| `OpenFHECompatTests.ComplexDataType` (new) | pass |
| `OpenFHECompatTests.ComplexBootstrap` (new) | pass |
| `OpenFHECompatTests.EvalBootstrapSparseEncaps` (newly enabled, bit-exact) | pass |
| `OpenFHECompatTests.EvalBootstrapSparseEncapsDense` | pass (bit-exact) |
| `OpenFHECompatTests.EvalBootstrapSparseEncapsLT` | pass (bit-exact) |
| `OpenFHECompatTests.EvalBootstrapSparseEncapsIterative` (new) | pass (bit-exact) |
| `OpenFHECompatTests.AccumulateSumInPlaceStart` (newly enabled, bit-exact) | pass |
| `P2PTransferTest` | 2 pass, 3 skipped (single GPU) |
| `APIbench` / `P2PBenchmark` | pass (1 skip) |

The `LLMTests` timing suite is excluded: it provisions ~7 GB of rotation keys plus ~1.3 GB of
plaintexts at 32768 slots and OOMs on an 8 GB card.
