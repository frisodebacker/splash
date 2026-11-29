# Cold-Miss-Aware Adaptive Verification

`--cold-miss-aware-verify on` extends `--verify-rows auto` for targets whose
routed experts stream from the SSD. It is **off by default** (`off`, the
baseline A/B against plain `auto`) and has no effect on `--verify-rows all`
or on targets whose experts are all resident.

## Why

Under SSD offloading, verifying more draft rows in one decode cycle expands
the **union** of unique cold experts a layer must fetch, so a row's real cost
is not just compute and KV: it is also the marginal SSD read that row adds.
The baseline streamed-expert cost line (`runtime/model/StepCosts.hpp`,
`CostLine`) fits `time = a + b·rows` from each committed cycle's wall clock
(decay `0.97`, about 33 cycles, with a prior toward a seed slope). That
aggregate line:

- conflates compute/KV latency with cold-expert I/O;
- lags regime shifts by tens of cycles (warm, repetitive code reuses hot
  experts; open-ended prose and topic switches trigger heavy SSD reads);
- does not model the sublinear growth of the cold-expert union with rows.

`ExpertStore` already counts the ingredients per use on `/status`:
`routed`, `read` (non-resident experts), `read_bytes`, `prefetched` and the
host-step latencies (`ExpertStoreStats::Use`). `WorkCount` samples the store's
`readBytes()` delta per command; the new mode samples the decode use's cold
misses and bytes the same way.

## What the mode does

1. **Decompose.** Each cycle passes its cold misses and bytes read into
   `CostLine::observe`. The line keeps its baseline fit for compute/KV + I/O
   and estimates what a row would cost with no cold misses from the seed's
   shape at the cycles' time level; the remainder is the SSD share.
2. **Marginal union.** The bytes a *further* row adds are calibrated online
   from how the bytes changed with the rows between consecutive cycles of the
   same regime, capped by the average bytes a row (a union grows sublinearly).
   Regime-changing cycles update the fast level estimate instead of the shape.
3. **Fast reaction without oscillation.** The SSD price is scaled by the
   ratio of the latest cycles' bytes a row to the line's window's, with a
   fast attack (`0.5`) and a slow release (`0.15`), bounded to `[0.5, 2]`.
   A small rise (under 15%) is read-ahead noise and leaves the floor alone;
   a cold spike therefore cuts the verified width on the next cycle, and a
   warm stretch regains it over several. The seed, exploration (every 32nd cycle),
   floor cap (`time / rows`), kernel-class snapping and the 32-row store round
   are unchanged, so no structural invariant moves.

Early-layer routing or a residency bitmask could in principle predict cold
misses before committing the pass, but the slot table lives in GPU memory and
querying it would add a CPU/GPU sync on the Metal hot path. The optional
stretch is deliberately skipped to keep the decode path stall-free.

## Configuration

| Flag | Environment | Default | Meaning |
| :--- | :--- | :--- | :--- |
| `--cold-miss-aware-verify on\|off` | `SPLASH_COLD_MISS_AWARE_VERIFY` | `off` | Split the streamed-expert auto cost line into compute/KV and SSD cold-miss I/O. |

Both `splash serve` and the native `serve-native` engine accept the flag.
It is parsed in `server/serve_options.py`, forwarded by `server/server.py`,
and plumbed through `NativeArguments` → `RuntimeResourcesConfig` →
`RuntimeContext` → `Runtime::Impl` → `CostLine`. `--verify-rows all` never
constructs a cost line, so its behavior and determinism are untouched.

## Validation

- `dev/tests/engine/verify_budget_test.cpp`: with the flag off, giving a line
  bytes and misses leaves its fit and floor unchanged; a cold spike raises the
  aware floor immediately while the baseline line barely moves; a warm
  stretch releases it.
- `dev/tests/engine/native_arguments_test.cpp` and
  `dev/tests/server/test_serve_options.py`: flag defaults, values and native
  command forwarding.
- A/B results on an SSD-offloaded `Qwen3.8-Flash-Next` (`IQ3_S`, 32 GB Apple
  M1 Pro, `--route-protect-top 2 --route-prior 0.8`) come from
  `dev/benchmarks/cold_miss_verify_ab.py` and are summarised in the
  [benchmark report](#benchmark-report).

## Benchmark report

Measured with two 300-token answers per workload (repetitive code; open-ended
prose that changes subject), one greedy lane, thinking off. The rows and
acceptance columns are lifetime counters' deltas from `/status`; SSD GB is the
delta of `streamed_experts.decode.read_bytes`.

Pass 1, run in the order `all`, `auto`, `cold aware`:

| Config | Workload | tok/s | Avg verified rows | Accepted/cycle | GB read / 1k tokens |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `all` | warm code | 49.46 | 7.79 | 6.42 | 77.00 |
| `all` | cold prose | 20.57 | 7.93 | 1.84 | 172.49 |
| `auto` | warm code | 48.61 | 7.79 | 6.42 | 75.65 |
| `auto` | cold prose | 19.91 | 4.12 | 1.33 | 158.76 |
| `cold aware` | warm code | 46.20 | 7.79 | 6.42 | 81.90 |
| `cold aware` | cold prose | 19.67 | 3.85 | 1.33 | 150.69 |

Pass 2 reverses the two auto configs, `cold aware` then `auto`, to separate
run-order drift from the feature:

| Config | Workload | tok/s | Avg verified rows | Accepted/cycle | GB read / 1k tokens |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `cold aware` | warm code | 49.17 | 7.79 | 6.42 | 74.56 |
| `cold aware` | cold prose | 20.13 | 5.77 | 1.46 | 161.66 |
| `auto` | warm code | 48.81 | 7.79 | 6.42 | 74.27 |
| `auto` | cold prose | 20.57 | 5.75 | 1.55 | 161.33 |

The warm workload verifies a full block in every config, so the mode cannot
widen it further; its warm tok/s in pass 1 was lower only because it ran last
under thermal and memory pressure — in the reversed pass it is level with or
slightly above `auto`. On cold prose the two modes are within run-to-run noise
of each other: pass 1 favored the mode on SSD bytes per token, pass 2 did not.
No setting therefore meets the bar for turning the mode on by default; it
stays an opt-in A/B flag, with `auto` and `all` behavior unchanged.
