# Top-K-Protected Cache-Aware MoE Routing

Top-k-protected, residency-biased (cache-aware) Mixture-of-Experts routing reduces cold NVMe SSD expert loads during decode and DFlash2 speculative verification when a streamed MoE model's experts do not fit in unified memory. It is **disabled by default** (`--route-prior 0.0`).

---

## Motivation

When Splash streams routed experts (`--expert-memory`, `runtime/model/ExpertStore.hpp`) on a 32 GB Apple Silicon Mac, only a subset of routed expert slots can reside in unified RAM at a given time (for example, `7,010 / 24,576` slots ≈ 28.5% for `Qwen3.8-Flash-Next-GSQ-RCO-GGUF:IQ3_S`). Because SSD random-read latency dominates decode time, even a small drop in cold expert misses per step yields a large decode throughput speedup—provided the model's strongest router picks and gating weights remain intact.

Instead of blindly biasing all routing slots or distorting gating probabilities, top-`P`-protected cache-aware routing:

1. Locks the top `P` (`--route-protect-top`) experts per token strictly from **unbiased** router scores.
2. Applies an additive logit bonus (`--route-prior`) only to already-resident experts when selecting the remaining lower-ranked slots (`P .. top_k - 1`).
3. Computes final softmax/sigmoid gating weights strictly from **unbiased** router logits (never including the prior).
4. Never biases **prefill** passes or read-ahead routing prediction, protecting KV/prefix cache parity and preventing artificial cache lock-in.

---

## Algorithm & Architecture

When `--route-prior > 0.0`, cache-aware routing executes inside the Metal router selection kernels (`runtime/metal/kernels/shared/moe.metal`) using parameters passed via `MoeRouteParams` (`runtime/metal/abi/MoE.h`):

1. **Prefill & baseline bypass:** In `MoE::addRouting` (`runtime/ops/MoE.cpp`), `routePrior` is passed only on decode/verification steps (`lanes > 0`) and only for streamed MoE blocks where `weights.slotTable` is present. Prefill steps (`lanes == 0`), resident single-block sizes (`!impl.streams(block)`), next-block read-ahead prediction (`ExpertStore::Impl`), and runs with `route_prior <= 0.0` pass `0.0f` and execute the unmodified baseline path.
2. **Protect top `P`:** With `protect_top = min(params.protect_top, top_k)`, ranks `0 .. protect_top - 1` select the highest unbiased router scores with tie-breaking by lowest expert ID. Even an arbitrarily large prior (`100.0`) cannot displace these top `P` experts.
3. **Residency-biased selection for slots `P .. top_k - 1`:** For remaining ranks `protect_top .. top_k - 1`, each thread checks `slot_table[expert] != MOE_SLOT_ABSENT` in O(1) read-only device memory and scores candidates as `logit + route_prior` (keeping selection scores unmodified for non-resident experts).
4. **Unbiased final gating weights:** Both softmax and sigmoid-normalized routing kernels store the winner's **original unbiased logit/sigmoid** in `ordered[rank]` before computing normalized `routing_weights`, so the prior influences slot membership beyond rank `P` without distorting weight magnitudes. (When `protect_top == 0`, softmax max-subtraction also takes the true max over the chosen unbiased `ordered[0 .. top_k - 1]` rather than assuming `ordered[0]` holds the overall maximum.)

### Reference Inspection Note (`dlync/splash-24gb`)

Inspection of `dlync/splash-24gb` alongside `paperniuk/splash` (`m1` branch) showed that `paperniuk/splash` already implements asynchronous SSD expert streaming overlapped with GPU execution in `runtime/model/ExpertStore.cpp` (two-pass resident-first + loaded-second dispatch, multi-round staging, and background next-block read-ahead) alongside Apple7/Apple8-specific Metal kernels. Cache-aware routing was ported directly onto `paperniuk/splash`'s `ExpertStore` slot table and `moe.metal` kernels without altering Apple7/8 compute kernels.

---

## Configuration

Expose cache-aware routing through `splash serve` flags, environment variables, native engine flags (`runtime/engine/NativeArguments.cpp`), or the dev `teacher-logits` tool (`dev/tools/LoadOptions.hpp`):

| CLI Flag | Environment Variable | Default | Description |
| :--- | :--- | :--- | :--- |
| `--route-prior <PRIOR>` | `SPLASH_ROUTE_PRIOR` | `0.0` | Nonnegative finite additive logit bonus for RAM-resident experts during decode and DFlash verification (`0.0` disables cache-aware routing). |
| `--route-protect-top <N>` | `SPLASH_ROUTE_PROTECT_TOP` | `4` | Nonnegative integer count of top experts per token left strictly unbiased when `--route-prior > 0` (clamped to `[0, top_k]`). |

Both options are passed from `server/serve_options.py` and `server/server.py` to `runtime/main.mm` (`Splash` native engine). Both must only target non-negative values (`--route-prior >= 0.0`, `--route-protect-top >= 0`).

### Recommended Optimal Launch Command (32 GB M1 Mac, `IQ3_S`)

```sh
./splash serve \
  --model ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:IQ3_S \
  --route-protect-top 2 \
  --route-prior 0.8
```

- **Why `--route-protect-top 2 --route-prior 0.8`:** On `IQ3_S` this raises expert RAM cache hit rate from **76.83%–78.28%** to **95.05%–95.24%** and nearly doubles decode throughput (**17.79–18.50 → 31.18–35.04 tok/s**, a **1.75×–1.89×** speedup), while preserving high DFlash2 draft acceptance (**0.7224–0.7486**), low full-vocab KLD (**0.03167**), **94.73%** top-1 agreement, and **7/7** accuracy on all end-to-end coding/math/logic/JSON/prose checks.
- **Peak-throughput / longer-generation alternative (`--route-protect-top 2 --route-prior 1.2`):** Reaches **31.63–35.52 tok/s** with **96.29%–96.36%** hit rate and **7/7** task pass rate, at a slightly higher full-vocab KLD (**0.05354**).
- **Most conservative quality setting (`--route-protect-top 3 --route-prior 0.8`):** Reaches **30.69–34.14 tok/s** (**94.05%–94.09%** hit rate), lower KLD (**0.02979**), and **7/7** task pass rate.

---

## Verification & Unit Tests

- **C++ / Metal shader validation (`MTL_SHADER_VALIDATION=1`):**
  - `dev/tests/engine/gguf_moe_test.mm` (`gguf-moe`, `gguf-moe-e512`, `gguf-moe-sigmoid`, `gguf-moe-biased`) verifies:
    - `route_prior == 0.0f` matches baseline selected experts and routing weights across softmax (256-slot and 512-slot `Qwen3.8-Flash-Next` shapes), sigmoid, and biased-selection kernels.
    - `route_prior = 100.0f` never displaces the top `protect_top` experts.
    - Slots `protect_top .. top_k - 1` prefer RAM-resident experts (`slot_table[e] != MOE_SLOT_ABSENT`) when `logit + route_prior` wins, while output gating weights stay computed strictly from unbiased logits (tested for `protect_top = 2`, `protect_top = 0`, tied-logit resident preference, and `protect_top > top_k` clamping).
  - `expert-store` verifies `ExpertStore` cache-aware routing configuration plumbing.
- **Argument & Python configuration tests:**
  - `dev/tests/engine/native_arguments_test.cpp` (`native-arguments`) verifies CLI/native-command parsing and validation of `--route-prior` and `--route-protect-top`.
  - `dev/tests/server/test_serve_options.py`, `dev/tests/install/test_families.py`, and `dev/tests/install/test_launcher.py` verify CLI defaults, env var precedence (`SPLASH_ROUTE_PRIOR`, `SPLASH_ROUTE_PROTECT_TOP`), validation errors, and forwarding to the native command line.

---

## Benchmark & Quality Results (32 GB Apple M1 Max)

All benchmarks were measured on `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF` (`512` routed experts/layer, `top_k = 10` + 1 shared expert, `24,576` total routed expert blocks).

### 1. `IQ3_S` Throughput Sweep & Full-Completion Sanity

- Model resident slots in default auto memory config (`--verify-rows auto` unless noted): `7,010 / 24,576` (`28.5%` resident in `22,758 / 24,535 MiB`).
- Three-prompt sweep (`coding`, `math`, `prose`; `max_tokens=450` on math) after warmup:

| Config (`protect_top`, `route_prior`) | Avg Decode (`tok/s`) | DFlash2 Accept | Cache Hit Rate | Cold Loads / Step | Cold Loads / Tok |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`p=4, prior=0.0` (baseline)** | **17.79** | **0.7046** | **78.28%** | 6.444 | 78.10 |
| `p=2, prior=0.3` | 25.47 | 0.7168 | 89.20% | 3.250 | 37.42 |
| `p=2, prior=0.5` | 29.40 | 0.7004 | 92.17% | 2.384 | 25.68 |
| **`p=2, prior=0.8` (recommended)** | **31.18** | **0.7224** | **95.05%** | **1.439** | **16.20** |
| `p=2, prior=1.2` | 31.63 | 0.6952 | 96.36% | 1.043 | 12.06 |
| `p=3, prior=0.3` | 26.40 | 0.7830 | 89.34% | 3.047 | 35.16 |
| `p=3, prior=0.5` | 29.60 | 0.6940 | 92.30% | 2.377 | 25.71 |
| `p=3, prior=0.8` | 30.69 | 0.7480 | 94.05% | 1.713 | 19.07 |
| `p=3, prior=1.2` | 31.10 | 0.7030 | 94.88% | 1.507 | 16.85 |
| `p=4, prior=0.3` | 26.00 | 0.7791 | 88.82% | 3.149 | 37.03 |
| `p=4, prior=0.5` | 27.59 | 0.6677 | 91.45% | 2.599 | 29.42 |
| `p=4, prior=0.8` | 29.11 | 0.7206 | 92.91% | 2.058 | 23.79 |
| `p=4, prior=1.2` | 29.53 | 0.7292 | 93.40% | 1.896 | 21.75 |

Full-completion verification (`max_tokens=1500` on math, executable Python assertions, correct arithmetic `10:30` / `189 km`):

| Config | Decode (`tok/s`) | DFlash2 Accept | Cache Hit Rate | Cold Loads / Step | Cold Loads / Tok | Quality Sanity |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `p=4, prior=0.0` (baseline) | 18.50 | 0.7241 | 76.83% | 7.500 | 80.82 | PASS |
| `p=3, prior=0.8` | 34.14 | 0.7518 | 94.09% | 1.940 | 18.41 | PASS |
| `p=3, prior=1.2` | 34.55 | 0.7658 | 95.03% | 1.563 | 15.44 | PASS |
| **`p=2, prior=0.8`** | **35.04** | **0.7486** | **95.24%** | **1.513** | **14.65** | **PASS** |
| `p=2, prior=1.2` | 35.52 | 0.7566 | 96.29% | 1.164 | 11.46 | PASS |
| `p=2, prior=0.8 --max-context 65536` (`7,090` slots) | 34.59 | 0.7638 | 95.31% | 1.452 | 14.50 | PASS |

### 2. `IQ3_S` Exact Full-Vocab KLD, Perplexity & 7-Task Accuracy

Measured with `teacher-logits` over all `248,320` vocabulary logits on a `512`-token evaluation window (`720:512`, `prefill_diff = 0.0` across all biased runs, confirming zero prefill divergence), alongside a 7-task deterministic suite (`--verify-rows all`):

| Config | NLL | Perplexity (PPL) | True Top-1 | Mean KLD vs Baseline | Max KLD | Top-1 Agree | Top-5 Agree | 7-Task Acc (`--verify-rows all`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `p=4, prior=0.0` (baseline) | 0.91990 | 2.509 | 80.90% | 0.00000 | — | 100.00% | 100.00% | 7/7 (`17.03 tok/s`) |
| `p=4, prior=0.3` | 0.93100 | 2.537 | — | 0.01139 | 0.2689 | 97.66% | 91.21% | — |
| `p=4, prior=0.5` | 0.92900 | 2.532 | — | 0.01787 | 0.5225 | 96.29% | 89.80% | 7/7 (`29.12 tok/s`) |
| `p=4, prior=0.8` | 0.93490 | 2.547 | — | 0.02661 | 0.5080 | 94.73% | 87.81% | — |
| `p=4, prior=1.2` | 0.96140 | 2.615 | — | 0.03615 | 0.7684 | 93.55% | 86.33% | — |
| `p=3, prior=0.3` | 0.93030 | 2.535 | — | 0.01417 | 0.3212 | 97.66% | 90.16% | — |
| `p=3, prior=0.5` | 0.93010 | 2.535 | — | 0.01889 | 0.6028 | 95.90% | 89.41% | — |
| `p=3, prior=0.8` | 0.93770 | 2.554 | — | 0.02979 | 0.5114 | 94.53% | 87.42% | 7/7 (`31.40 tok/s`) |
| `p=3, prior=1.2` | 0.97590 | 2.654 | — | 0.04134 | 0.7931 | 94.53% | 85.63% | 7/7 (`32.66 tok/s`) |
| `p=2, prior=0.3` | 0.92810 | 2.530 | — | 0.01407 | 0.4544 | 97.27% | 90.62% | — |
| `p=2, prior=0.5` | 0.92630 | 2.525 | — | 0.01999 | 0.6728 | 96.09% | 88.79% | — |
| **`p=2, prior=0.8`** | **0.94170** | **2.564** | — | **0.03167** | **0.5675** | **94.73%** | **87.11%** | **7/7 (`33.53 tok/s`)** |
| `p=2, prior=1.2` | 0.97340 | 2.647 | — | 0.05354 | 0.8643 | 93.36% | 84.88% | 7/7 (`36.54 tok/s`) |

### 3. `IQ2_XS` Quantization Results (`10,386 / 24,576` Slots Resident)

On `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:IQ2_XS`, 42.3% of expert slots reside in `14,780 MiB` (`237 MiB` PLE), yielding even lower KLD perturbations than `IQ3_S`:

| Config (`protect_top`, `route_prior`) | Decode (`tok/s`) | DFlash2 Accept | Cache Hit Rate | Cold Loads / Tok | 7-Task Acc | NLL | PPL | Mean KLD vs `IQ2_XS` Baseline | Top-1 Agree |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `p=4, prior=0.0` (baseline) | 33.73 | 0.8314 | 89.51% | 35.52 | 7/7 | 0.96570 | 2.627 | 0.00000 | 100.00% |
| `p=4, prior=0.8` | — | — | — | — | — | 0.98450 | 2.676 | 0.01903 | 96.48% |
| `p=4, prior=1.2` | — | — | — | — | — | 0.99060 | 2.693 | 0.02149 | 96.29% |
| `p=3, prior=0.3` | 39.95 | 0.8006 | 96.24% | 12.46 | 7/7 | — | — | — | — |
| `p=3, prior=0.5` | 40.41 | 0.7920 | 97.32% | 8.89 | 7/7 | 0.97440 | 2.650 | 0.01375 | 96.88% |
| `p=3, prior=0.8` | 41.40 | 0.7988 | 97.83% | 7.08 | 7/7 | 0.98160 | 2.669 | 0.02577 | 94.14% |
| `p=3, prior=1.2` | 41.50 | 0.8058 | 97.95% | 6.70 | 7/7 | 0.98380 | 2.675 | 0.03027 | 95.12% |
| `p=2, prior=0.5` | 40.45 | 0.7759 | 97.67% | 7.78 | 7/7 | 0.97660 | 2.655 | 0.01584 | 96.29% |
| **`p=2, prior=0.8`** | **41.99** | **0.8069** | **98.32%** | **5.48** | **7/7** | **0.98810** | **2.686** | **0.02676** | **95.51%** |
| `p=2, prior=1.2` | 41.32 | 0.7869 | 98.53% | 4.85 | 7/7 | 0.99990 | 2.718 | 0.03709 | 95.31% |

On `IQ2_XS`, `--route-protect-top 2 --route-prior 0.8` also hits the clean Pareto optimum (**41.99 tok/s**, **98.32%** cache hit rate, **0.8069** DFlash2 acceptance, **0.02676** KLD, **7/7** task accuracy). Beyond `prior=0.8` at `protect_top=2`, cold loads only drop from `5.48` to `4.85/tok`, so `prior=1.2` slightly lowers throughput because DFlash2 acceptance dips (`0.8069 → 0.7869`).
