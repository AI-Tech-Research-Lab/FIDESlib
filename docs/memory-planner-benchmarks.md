# Memory planner measurements on one L40S

## After the automatic intermediate lifetime fix

**15 December 2026.** The default automatic bindings stayed enabled. On
the shared-budget epoch Prefetch took 3.72 ms warm, down from 92.57 ms. It
also removed all 77 MiB of downloads per warm epoch. The new run used the
same L40S, graph, limits, seed and measurement protocol as the original run.

| Warm graph | Demand ms | NextUse ms | Prefetch ms | Prefetch p95 ms | Previous Prefetch ms | Prefetch D2H before / after MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Shared budget | 6.98 | 4.88 | 3.72 | 3.75 | 92.57 | 77 / 0 |
| Separate limits | 14.08 | 12.01 | 12.78 | 12.89 | 33.31 | 61.25 / 17.5 |
| Cycle, three keys | 6.53 | 4.46 | 3.12 | 3.16 | 3.22 | 0 / 0 |

An automatic result expires at the next outer call when only the planner
still holds it. The compiler models this `retire` event separately from a
cache eviction. The shared budget counts the original storage once, through
the workspace or initial footprint. The ciphertext cache uses the observed
producer footprint (`produced_bytes` in JSON), which can exceed the storage
needed to reload its active levels. Under shared pressure, the transfer
compiler prefers existing key and transform snapshots over restaging
plaintexts or downloading mutable ciphertexts.

On the shared-budget graph, H2D fell from 115.25 to 45 MiB. Peak tracked
memory was 93.37 MiB warm for Demand, NextUse and Prefetch, below the
93.90 MiB limit. The initial recording reached 95.25 MiB, the same soft
overshoot observed on cold Demand passes. The three-key cycle's warm
Prefetch peak dropped from 155.14 to 74.89 MiB.

**Cold and short runs still favor NextUse on these epochs.** With all
target caches emptied before each measurement, the shared-budget graph
took 18.74 ms with Prefetch and 6.93 ms with NextUse. The first recording
and first replay took 8.75 and 25.08 ms with Prefetch. Using those two
cold passes to estimate startup, Prefetch recovers its extra cost over
NextUse after about 16 further warm epochs. With separate limits NextUse
was faster even warm, and took 11.33 ms cold versus 16.69 ms with Prefetch.

All 960 samples passed the slot checks with maximum absolute error below
1.66e-8. No graph divergence or transfer fallback occurred. All 180 measured
warm and cold Prefetch samples reused compiled transfers. To reproduce the
new run after building the extension, run from PyFIDESlib

```bash
CUDA_VISIBLE_DEVICES=3 OMP_NUM_THREADS=4 .venv/bin/python benchmark/planner.py \
    --cases epoch epoch-cache cycle3 --output benchmark/results/planner-retire
```

The measured extension SHA-256 was
`41a51b3417cffe30b711225621b4975e59937e00f76a1a2ae3b6f2773a3622a7`.

## Original measurements before the fix

The following tables and Nsight captures document the original regression.
On five cyclic rotation keys with room for three,
Prefetch reduced median warm latency by 30.4% relative to NextUse. The
mixed epoch with a shared budget took 13.3 times as long as demand caching.
With [automatic operand tracking disabled](#isolating-automatic-operand-tracking),
the same epoch took 3.83 ms versus 6.97 ms on demand. Keep planning opt-in
and measure the complete segment, including evictions.

### Warm execution

Each cell gives the median of 30 synchronized passes in ms. The last column
gives the Prefetch p95. Demand uses ordinary caches. Flush clears them at
each term or group boundary inside the timed interval. For bootstrap, a
single API call has no such boundary.

| Graph | Demand | Flush | Trace | NextUse | Prefetch | Prefetch p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cycle, one key | 6.53 | 6.47 | 6.79 | 6.78 | 4.76 | 5.03 |
| Cycle, three keys | 6.54 | 6.47 | 6.81 | 4.62 | 3.22 | 3.37 |
| Cycle, five keys | 1.30 | 6.49 | 1.42 | 1.43 | 1.49 | 1.51 |
| Short reuse, three keys | 3.57 | 4.52 | 3.70 | 2.61 | 1.99 | 2.00 |
| Hoisted pairs, three keys | 0.79 | 4.89 | 0.89 | 0.88 | 0.95 | 0.98 |
| Epoch, separate limits | 14.02 | 19.31 | 26.35 | 24.21 | 33.31 | 33.55 |
| Epoch, shared budget | 6.98 | 19.43 | 33.39 | 34.21 | 92.57 | 93.33 |
| Two-iteration bootstrap | 51.24 | — | 51.01 | 51.45 | 51.16 | 51.59 |

Only the one- and three-key cycles and short reuse beat the fastest
synchronous median by at least 10% at steady state. With all keys resident,
the planner adds overhead. In the hoisted test the rotation cache ended
**15 MiB above** its 22.5 MiB limit, including with Demand. Eviction is
held during the fused calls. All five keys remained resident, so there
were no warm key uploads. This case cannot establish performance under
a strictly enforced three-key cap.

### Startup and cold execution

Times in ms. First and replay are the two initial cold passes, each sampled
once per block. Entry is the portion of the first replay inside BeginExecution,
including preparation and initial transfers. Cold is the median of 30
later passes with empty target caches. The estimate counts further warm
steps to recover the cost of the first two passes against the fastest
warm synchronous policy. A dash means no positive steady saving.

| Graph | First Prefetch recording | First replay | Entry | Cold Demand | Cold Prefetch | Further warm steps |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cycle, one key | 7.59 | 6.20 | 1.83 | 6.50 | 4.65 | 1 |
| Cycle, three keys | 7.56 | 5.30 | 2.21 | 6.48 | 3.48 | 0 |
| Cycle, five keys | 4.79 | 4.64 | 2.62 | 3.82 | 2.89 | — |
| Short reuse | 4.11 | 4.44 | 2.20 | 3.51 | 2.91 | 2 |
| Hoisted pairs | 4.01 | 4.69 | 2.21 | 3.32 | 3.11 | — |
| Epoch, separate limits | 46.19 | 29.98 | 2.13 | 12.78 | 26.79 | — |
| Epoch, shared budget | 45.43 | 99.47 | 4.63 | 8.47 | 92.89 | — |
| Bootstrap | 51.08 | 50.74 | 0.04 | 50.70 | 50.66 | — |

The first shared-budget replay switched to NextUse in both blocks after
a demand eviction. With separate limits, the first replay and all 30 cold
Prefetch passes reported a partially inapplicable transfer plan for cache 3.
The table retains these samples. No warm run reported a fallback.

### Memory and transfers

Values in MiB, shown as Demand / Prefetch. Traffic is the median logical
payload per warm pass. Peaks are maxima of the allocator's tracked footprint
over the warm samples. Neither figure measures total driver memory.

| Graph | H2D | D2H | Peak tracked |
| --- | ---: | ---: | ---: |
| Cycle, one key | 75 / 75 | 0 / 0 | 59.9 / 140.1 |
| Cycle, three keys | 75 / 45 | 0 / 0 | 74.9 / 155.1 |
| Cycle, five keys | 0 / 0 | 0 / 0 | 89.9 / 170.1 |
| Short reuse | 37.5 / 22.5 | 0 / 0 | 73.4 / 125.1 |
| Hoisted pairs | 0 / 0 | 0 / 0 | 93.4 / 145.6 |
| Epoch, separate limits | 93.75 / 63.75 | 17.5 / 61.25 | 89.0 / 123.4 |
| Epoch, shared budget | 75 / 115.25 | 0 / 77 | 93.4 / 88.2 |
| Bootstrap | 141.39 / 141.39 | 0 / 0 | 887.1 / 887.1 |

The shared limit was 93.90 MiB. Demand exceeded it by 1.34 MiB on
cold samples. Neither policy exceeded it on warm samples. The slab allocator
reserved 1,033 MiB for leveled graphs and 1,046 MiB for bootstrap. Pinned
host storage at the end of warm Prefetch passes reached 37.53 MiB and
70.70 MiB respectively. The shared budget covers tracked live memory,
while free slab space remains reserved.

### Separate CUDA captures

Nsight Systems 2025.5.2 captured one additional warm pass per configuration.
The table reports time with an H2D or D2H copy in progress, then the subset
with no concurrent kernel, in ms. The last column counts cudaDeviceSynchronize
calls in the capture, which includes the final drain.

| Graph | Policy | Copy active | Without kernel | Device synchronizations |
| --- | --- | ---: | ---: | ---: |
| Cycle, three keys | Demand | 3.98 | 3.98 | 21 |
| | NextUse | 2.38 | 2.38 | 13 |
| | Prefetch | 2.38 | 1.91 | 1 |
| Epoch, separate limits | Demand | 5.80 | 5.80 | 41 |
| | Prefetch | 6.27 | 6.11 | 61 |
| Epoch, shared budget | Demand | 4.04 | 4.04 | 21 |
| | Prefetch | 9.77 | 9.33 | 1 |
| Bootstrap | Demand | 14.99 | 14.96 | 21 |
| | Prefetch | 15.70 | 14.33 | 5 |

On the three-key cycle, about 20% of Prefetch copy time overlapped kernels.
Four out of six prefetches were typically still pending at host request
time. That counter alone cannot quantify GPU waiting. The shared-budget
epoch performed 44 asynchronous offloads per warm replay and had long gaps
between GPU activities. The profile does not attribute all of that time
to DMA. The same compiled transfer plan ran on all 30 warm samples of
both epoch variants. Both blocks showed the slowdown, even with policy
order reversed.

### Isolating automatic operand tracking

Repeating three cases with `autoBindOperands=False` kept the planner active
for keys while ordinary demand caching handled the weights and ciphertexts.
No explicit bindings were added. All 960 additional samples passed the same
slot checks without fallback or graph divergence.

| Warm graph | Demand ms | NextUse ms | Prefetch ms | Prefetch p95 ms | Prefetch tracked peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cycle, three keys | 6.55 | 4.43 | 3.10 | 3.14 | 74.9 |
| Epoch, separate limits | 14.15 | 11.92 | 11.58 | 11.79 | 89.0 |
| Epoch, shared budget | 6.97 | 4.85 | 3.83 | 3.87 | 93.4 |

Under the shared budget this reduced Prefetch D2H from 77 MiB to zero and
H2D from 115.25 to 45 MiB. Prefetch beat NextUse by 21.0% and recovered
the initial cost after one further warm pass. With separate limits the
gain over NextUse was only 2.8%. To try the shared-budget configuration
after setting the budget and loading the context, use

```python
cc.EnableMemoryPlanner(fhe.PlannerMode.Prefetch, fhe.PlannerOptions(autoBindOperands=False))
for _ in range(epochs):
    with cc.Execution("epoch"):
        result = run_epoch(batches, weights)
```

The original session retained strong references to consumed intermediates
until the end of the epoch. This comparison changed both object lifetimes
and eligibility for transfers. The new measurements above use automatic
discovery throughout.

The independent native example (`build/example/planner-example --benchmark`)
uses 15 rotations, a three-key limit and three steps of lookahead. NextUse
and Prefetch respectively took 5.51 and 3.99 ms cold, 5.20 and 3.56 ms warm.
Each transferred 48 MiB on the warm pass. This example discards the rotation
results, so it exercises a different graph from the Python sum.

## Reproduction

The Python driver is in the sibling PyFIDESlib checkout. Build the extension
against the local FIDESlib sources as described in PyFIDESlib's memory planner
instructions. From the PyFIDESlib root, select an idle GPU, then run

```bash
export CUDA_VISIBLE_DEVICES=3 OMP_NUM_THREADS=4
.venv/bin/python benchmark/planner.py --output benchmark/results/planner-l40s
.venv/bin/python benchmark/planner.py --trace-only --output benchmark/results/planner-l40s
.venv/bin/python benchmark/planner.py --no-auto-bind --cases cycle3 epoch-cache epoch \
    --output benchmark/results/planner-key-only
```

The original build used a single NVIDIA L40S, driver 595.112.07, CUDA 13.1,
Release, SM 89 and Python 3.13.17. FIDESlib base `322492f` and PyFIDESlib
base `6f41465` both had local planner changes. The measured extension
SHA-256 was `0ca03f65a1a2a65c5c6f24303648c9d7d98c1e4a5cd71da0987ec0d79cc8c8b0`.

Each block used a fresh process per policy with the same seeded plaintext
values (1742) and independent encryption. Each series had three warm-ups and
15 measurements per block, two blocks in opposite order. The worker primed
the CUDA runtime with a demand pass, then reset the target caches. GPU
synchronization brackets the measured scope. Decryption, statistics and cold
reset are outside it. The main run validated all slots for 2,496 samples,
with maximum absolute error 2.41e-8 against a 1e-5 tolerance and zero graph
divergences. The timing code runs outside the planner.

The leveled tests use a ring of 16,384, depth 6, full packing, 60/50-bit
moduli and three large digits. The cycles sum ten rotations (1 through 5
twice). Short reuse sums rotations 1, 2, 3, 4, 2, 3, 5. Hoisting uses pairs
(1,2), (3,4), (2,3), (4,5). An epoch sums ten weighted rotations across
five reused batches and five weights. The separate limits are 22.5 MiB
for keys, 0.375 MiB for plaintexts and 21 MiB for ciphertexts. Bootstrap
uses a ring of 8,192, depth 30, 60/59-bit moduli, 4,096 slots, level budgets
(4,4) and a 35.35 MiB matrix cache. Both parameter sets use HEStd_NotSet
for testing. The synthetic epoch does not cover end-to-end model training.

The output directory contains environment metadata, samples, summary,
comparisons and optional trace CSVs. The Demand comparison uses the same
binary with the planner disabled. These runs cannot quantify changes to
the default path relative to an earlier library build.
