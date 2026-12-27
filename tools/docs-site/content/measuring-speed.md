{"title":"How speed is measured","summary":"How forward and training sessions are timed, how main and GPU memory are measured separately, and how per-engine runtime memory pools are disclosed."}
---
# How speed is measured

Timing and memory measurement belong exclusively to the neutral harness. Nothing an engine reports
about itself is a timing, memory, or step-count measurement. Every comparison runs on one device
under a single exclusive measurement lock after a machine state check (aggregate host CPU busy
at most 5% over 10 s, GPU busy at most 5%, zero other GPU programs, mains power, and an
unchanged recorded power profile).

## Session completed-work protocol

Both timed forward runs (`ordinary_forward_session_completed_work_v1` with
`kamerton.forward-sequence-control/v1`) and timed training runs
(`ordinary_train_session_completed_work_v1` with `kamerton.train-sequence-control/v1`) execute over
the ordinary length-prefixed session wire (`OPEN`, `READY`, `RUN`, `completed`, `FINISH`) defined in
`spec/decisions/PROTOCOL-001.json` and `spec/decisions/MEAS-001.json`.

For training sessions:

- Each session supplies the mandatory training inputs (`parameters`, `optimizer_state_tensorpack`,
  `optimizer_state`, `neuron_reset_ledger`, `freeze_selection`, `initialization_record`, plus
  `last_reset_event` when the ledger is nonempty), one authenticated `train_sequence_control`
  artifact carrying the session upper-bound step limit `L` (`K <= L <= 2147483647`), and `K`
  distinct contiguous cyclic `(input, target)` pairs (`1 <= K <= 2045`). The training inputs are
  capped at 32 MB so that input data stays a small, known part of every engine's memory figure;
  even at the largest batch size this gives 245,760 different examples.
- Step `i` consumes pair `(step_(i mod K)_input, step_(i mod K)_target)`. Model parameters,
  optimizer state, `update_count`, and the cumulative input cursor advance continuously in working
  memory across warm-up and measured `RUN`s without reset.
- Every `RUN(count)` must complete exactly the requested step count (including device completion)
  or fail; no engine reports its own step count.
- During `RUN`, an engine writes no per-step files and performs no per-step host loss readback.
- At `FINISH` (outside the measured clock), the engine publishes the four ordinary final-state
  outputs (`next_parameters`, `next_optimizer_state_tensorpack`, `next_optimizer_state`,
  `next_neuron_reset_ledger`) and the ordinary `EngineReport` carrying
  `update_evidence.after.update_count == before.update_count + completed_total_work` and exactly
  one final-step record in `provenance.train_steps` (cyclic pair ordinal
  `(completed_total_work - 1) mod K`, input and target identities, exact binary32 loss, and final
  parameter generation). Under `records_only_diagnostic_v1`, the harness authenticates and hashes
  those outputs and removes transient final-state files.

## Calibration, warm-up, and three fresh scored starts

A point is measured in one calibration start, then 3 scored starts, each a fresh process that
compiles its own code; no start reuses compiled code from another start (governed by
`selected_sampling` and `selected_time_budget` in `spec/decisions/MEAS-001.json`):

1. **Warm-round size `W` (shared):** A calibration start ramps 1, 2, 4, and so on until a round
   reaches `warm_round_target_ns` (0.5 s); that count is `W`.
2. **Warm-up and stability checks (shared):** Warm-up runs rounds of `W` and stops as soon as the
   last three rounds agree within 10% (`stable_ratio_max` = 1.10), after at least
   `warm_minimum_ns` (2 s) of warm work. The `warm_maximum_ns` (30 s) maximum applies only after at
   least `min_warm_rounds` (6) rounds. Warm-up also has a maximum-round safety stop. The 10-minute warm-up time cap (`warm_time_cap_seconds` = 600 s per start) ends any
   warm-up still running, and that start is labeled `"warm-up cut by the time cap"`. A start whose
   warm-up ends without three agreeing rounds is labeled `"warm-up did not settle"`. A settled
   start is flagged as slowing down when the median of its last three same-`W` warm durations
   exceeds 1.10 times the minimum prior same-`W` round.
3. **Measured count `N` and doubling check:** Calibration doubles on warm work until one run
   reaches `target_duration_ns` (10 s for both forward and training), or uses a single forward or
   training step (`N = 1`) when one takes longer than 10 s; every scored interval does exactly that
   work. For forward points, calibration starts from `max(1, W/2)` with at least two calibration
   `RUN`s whenever `W >= 2`, so its last two runs do exactly half and all of the work; the second
   must take between 1.8182 and 2.2000 times as long as the first (`2 / 1.10` to `2 * 1.10`, to
   four decimals). Outside that band, the row is labeled `"outside the doubling band"` with its
   direction and triggers one more attempt without withholding the time; without an exact doubling
   pair (for example when one forward already exceeds 10 s), the check is `"not assessed"`.
   Training has no doubling check.
4. **Three fresh scored starts and nine intervals (workload-specific):**
   - **Forward sessions (`ordinary_forward_session_completed_work_v1`):** Calibration freezes `W`
     and `N`. Each of the 3 fresh scored starts warms independently with rounds of `W`, times 3
     consecutive `RUN(N)` intervals without restarting (9 intervals total for a complete point),
     and `FINISH`es its actual positive completed prefix (publishing the final ordinary output;
     post-clock diagnostic loss uses `target[(completed_total_work - 1) mod K]`).
   - **Training sessions (`ordinary_train_session_completed_work_v1`):** Calibration freezes `W`,
     the warm-up round count `R_warm`, and `N`. Each of the 3 fresh scored starts declares
     `L = max(K, min(2147483647, R_warm * W + 3 * N))`, replays the same `R_warm` warm-up rounds
     of `W` steps from the same initial state (bounded by the 10-minute warm-up cap), times 3
     consecutive `RUN(N)` intervals without restarting (9 intervals total for a complete point), and
     `FINISH`es its completed prefix.
5. **Published time, range, and steadiness:** Every completed interval is kept even if it ran
   faster or slower than 10 s; none is dropped, trimmed, replaced, or retried to pass. Each
   interval's estimate is external measured `elapsed_ns / completed_work`
   (`elapsed_ns / completed_forward_count` for forward; `elapsed_ns / N` for training — never
   subtracting an empty exchange). The point's time is the median of the three starts' medians so
   each start counts equally (for a partial point, the median of the medians of the starts that
   completed at least one interval; an even-count median is the mean of the two middle values).
   Every point with at least one completed interval shows its time (unless it fails a check that no
   label covers), and with two or more intervals shows its range (fastest and slowest interval
   estimate; no standard deviation is published). The range is the spread within that one run. A
   rerun on another day can fall outside it. A complete 9-interval point is steady when
   `observed_range_over_median <= 0.10` (unrounded; exactly 10% passes); otherwise it keeps its
   time and is labeled `"not steady"`. A partial point gets no steadiness verdict.

**Repeatability (training):** Authenticated state digests are compared only among starts with equal
total completed steps, warm-up included; a complete point compares all three starts. For a partial
point, the result says how many starts were comparable; fewer than two is `"not assessed"`, neither
a mismatch nor a pass. Each result names what the digest covers: the final state, or the trained
weights only where that is the route's declared proof scope. On a route that declares repeatability
in `PROTOCOL-001`, differing comparable starts keep their time with the label
`"starts gave different results"` (a failed check reviewed before publication, not a limitation).
On a route that does not declare repeatability, a difference is recorded in the row's details and
carries no label.

## Clock boundary, limits, labels, and second attempts

The neutral harness starts the measured clock immediately before transferring each measured
`RUN(N)` and stops only after receiving its completed-work acknowledgment, including actual device
completion (never on enqueue or future). Ordinary bookkeeping, supervision, and one control
exchange stay inside the interval; this is not pure kernel time. Process launch, authentication,
model loading, and compilation through `READY` (`load_to_ready` and `preparation_to_ready`),
warm-up rounds, `FINISH` publication, artifact consumption, and trace writing stay outside the
measured interval and are separately disclosed.

- **Time limits and evidence ceilings:** Retained evidence ceilings are 4096 files and 128 MiB for
  both workloads. Every time limit has an explicit value and role:
  - **Scored-time limit (`scored_run_budget_seconds`):** 10 minutes (600 s) per forward point and
    15 minutes (900 s) per training point, summed over the scored intervals across the three starts
    only. Calibration, warm-up, loading, and `FINISH` do not count. Once cumulative scored time
    reaches or exceeds 600 s or 900 s, no further interval is started; an interval already running
    is kept even if it crosses the threshold, and if that was the ninth interval, the point is
    complete, not partial.
  - **Loading (`load_compile_budget_seconds`):** 10 minutes (600 s) from launch to `READY` for the
    calibration start and for each scored start. Compiling that happens during the first runs
    counts as warm-up.
  - **Warm-up time cap (`warm_time_cap_seconds`):** 10 minutes (600 s) of warm-up per start.
  - **Hang limit for one command:** a command that gives no answer within its limit is stopped and
    recorded as a hang: 30 minutes (1,800 s) for one forward command, 5 minutes (300 s) for a
    training command that runs several steps, and 60 minutes (3,600 s) for a single training step
    (`step_safety_limit_seconds`) and for the final answer check (`FINISH`,
    `answer_wait_limit_seconds`).
  - **Outer limit for one point attempt (`point_wall_time_limit_seconds`):** 90 minutes (5,400 s)
    from the point's first launch. It is hard: work still running at the limit is stopped without
    its answer check. Intervals from starts that finished before the limit are kept; a start cut by
    the limit adds none because its answers were never checked, and the point's details name the
    limit.
- **Slow forward passes and skipped training (Clauses 4a and 4b):**
  - When one forward pass at a batch size takes longer than 600 s, that point runs one start: one
    prescribed warm-up pass (allowed to finish, not a `"warm-up did not settle"` failure), then one
    timed pass whose answers are checked as usual, subject to hang limits and the 90-minute outer
    limit. The point is shown as `"partial (1 of 9 intervals)"` and is not ranked.
  - Training at a batch size whose same-run answer-checked matching forward point had a timed pass
    longer than 600 s is not attempted; its row says `"not attempted at this size"` and links that
    forward evidence. When the matching forward point is missing or failed, training is attempted
    under normal limits and records why the forward comparison is unavailable, never `"too slow"`.
- **Post-clock-work watch (`FINISH` duration, training only):** On training sessions
  (`ordinary_train_session_completed_work_v1`), the harness records external `FINISH` duration (from
  transferring `FINISH` to receiving its acknowledgment) on every calibration and scored start.
  When `N > 1`, the harness also runs one separate short reference session finishing after `RUN(1)`.
  The finish-growth value
  (`(min(scored FINISH) - reference FINISH) / median(scored measured RUN)`) is reported with every
  point and changes no outcome, label, or ranking. Forward sessions
  (`ordinary_forward_session_completed_work_v1`) report no finish-growth value.
- **Outcomes, labels, and ranking:** Both forward and training sessions retain and number every
  attempt across all four outcomes (`scored`, `scored_unqualified`, `scored_outside_plan_limits`,
  and `unmeasurable_within_plan_limits`). Load errors, crashes, and invalid results are reported as
  what they are, never as `"too slow"`. Zero completed intervals shows no time and the reason; 1 to
  8 completed intervals make a partial point (whether stopped by a limit or by a crash, hang, or
  out-of-memory failure in a later start, with earlier finished starts kept); all 9 with checked
  answers make a complete point. Problems attach one or more of eight defined labels while keeping
  the time: `"not steady"`, `"warm-up did not settle"`, `"warm-up cut by the time cap"`,
  `"outside the doubling band"`, `"partial (N of 9 intervals)"`, `"starts gave different results"`,
  `"machine state check failed"`, and `"memory run failed"`. A point that fails any other check
  shows no time, and its row says so. Only complete, unlabeled
  points get a place in the ranking, counted within one device; equal shown times share a place and
  the next place is skipped (1, 1, 3). PyTorch rows are shown where their times put them, without a
  place, and marked as a comparison with PyTorch in eager mode, without its compiler, with this
  benchmark's BF16 and thread settings.
- **One more attempt (Clause 9):** Within each stage, every selected point gets its first attempt
  (or recorded skip reason) before any second attempt begins. A point gets exactly one more attempt
  of the whole point when another attempt can change the outcome: not steady, outside the doubling
  band, warm-up did not settle, a failed machine state check, a crash (signal termination or exit status 1
  without a valid failure report), a failed setup, or a hang-limit stop. Stops at the scored-time
  limit, outer point limit, or warm-up cap, out-of-memory or unsupported reports, a failed untimed
  memory run, unrecognized errors, and wrong answers never get a second attempt. The second result is final even if worse;
  the first stays linked in the records and the row states why there was a second attempt.
- **Telemetry recorded during each timed interval (Clause 8):** The harness records the GPU clock
  and the chip power (CPU + GPU + NPU), reported by the chip, smoothed over about 1 s, each with
  its source, units, and coverage (noting when one reading covers CPU and GPU together), plus
  whether tuning was applied and where each choice came from (claimed only from scored-run
  evidence, otherwise `"unknown"`). An unavailable sensor is recorded as `"unavailable"` with the
  reason; it never fails a point and is never estimated.
- **Physical limits and the library reference (Clause 11):** Physical limits come only from
  published chip-maker figures (peak data-type rate and memory bandwidth); an unpublished data type
  has no physical limit. A measured time faster than a physical limit is a measurement error shown
  only in the row's details. The library reference is a matrix product timed by the reference
  probes on the same machine with nothing else running before engine points run; if two or more
  engines beat it at a point, the doubt label goes on the reference and percentages derived from
  it, engines keep their times and places, and the reference is re-measured.
- **Correctness binding and wrong answers (Clause 12):** Forward points require all applicable
  numerical, warm-up, precision, fitness, memory, source, replay, and publication gates. A timed
  training point counts as verified only with three correctness records (build self-test/conformance,
  P-step reference comparison, and Fashion-MNIST learning check). No command collects these records
  for a timed point, so every training point is reported as not verified. A wrong answer in a final run stops the release; after a fix, diffing
  the frozen commits determines which engine, family, or full rerun is required, with rerun rows
  recording both commits, the reason, and the date.

## Memory measurement

Forward and training sessions measure memory differently:

- **Forward sessions (`ordinary_forward_session_completed_work_v1`):** Memory is collected in a
  separate untimed run after timing finishes (device-wide graphics memory on the GPU and process
  high-water mark on the CPU).
- **Training sessions (`ordinary_train_session_completed_work_v1`):** Both reported memory figures
  are steady-step peaks after warm-up (excluding load, compile, and warm-up peaks), collected
  externally by the neutral harness during the measured `RUN(N)` intervals while runtime
  ahead-of-time memory reservation is disabled or capped:
  - **Main memory peak after warm-up:** At the end of warm-up, the neutral harness resets each owned
    engine process's kernel high-water mark by writing 5 to `/proc/<pid>/clear_refs`, reads
    `/proc/<pid>/status` `VmHWM` after the measured `RUN(N)` intervals in each start, retains
    per-start peaks, and reports the largest across the three scored starts.
  - **GPU memory peak after warm-up:** During the measured `RUN(N)` intervals, the neutral harness
    samples per-process GPU driver counters (`/proc/<pid>/fdinfo` `drm-memory-*`, deduplicated by
    `drm-client-id` across owned PIDs) at a nominal 100 ms or shorter cooperative polling interval
    (actual intervals can vary under event-loop scheduling jitter, and transient spikes between
    polls can be missed) plus one final poll, retains per-start peaks, and reports the largest
    sample over the three scored starts. **The GPU memory figure is sampled and reports the memory
    the process holds, including what its runtime keeps in a pool.**
  - **Separate figures and pre-publication probe:** Main memory peak after warm-up and GPU memory
    peak after warm-up are reported as **two separate figures and never summed**. Unknown or
    unavailable counters carry an explicit reason and never zero. Before publishing a GPU run,
    the GPU memory counter is verified once with a standalone known-allocation probe on the same GPU
    runtime (allocating a known few GiB and confirming the GPU counter rises by that amount); the
    probe also records whether the main-memory figure (`VmHWM`) moves.

### Per-engine runtime memory-pool settings

CPU-only engines ({{fact:kp.cpu_only_engine_list}}) allocate host memory only and report main
memory (`VmHWM`). For GPU-capable engines, **engine standalone startup** and **measured benchmark
runs** handle XLA preallocation differently:

- **Engine standalone startup:** when launched outside the benchmark harness, each engine's own
  launch path applies its startup default below only when the corresponding environment variable is
  unset, so standalone runs allocate on demand by default while honoring explicit user overrides.
- **Measured benchmark runs:** the neutral benchmark harness constructs a closed child environment
  that unconditionally sets and enforces `XLA_PYTHON_CLIENT_PREALLOCATE=false` and
  `XLA_REACTANT_GPU_PREALLOCATE=false` (`runtime_routes.py`), and refuses any XLA GPU cell
  (`python_jax` or the Reactant ROCm route of `julia`) without both (`measurement_routes.py`). Other engine-startup
  defaults (such as Mojo's `MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE_PERCENT=0` and the XLA 0.25
  fraction caps) apply from each engine's own launch path inside that closed environment, while
  caller allocator overrides (such as `PYTORCH_HIP_ALLOC_CONF`) are unset.

| Engine | Runtime allocator behavior | Engine startup default (when unset) | Measured benchmark harness | Standalone override control |
| --- | --- | --- | --- | --- |
| `mojo` | Modular MAX {{fact:tool.max}} `AsyncRT` defaults to reserving 90% of free GPU memory upfront. | `MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE_PERCENT=0` (set when unset on CLI/session startup and engine `DeviceContext` creation). | Relies on the engine's startup default inside the closed environment (no harness-level override). | Export `MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE_PERCENT` before launch, or set `MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE` with `MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_CHUNK_PERCENT`. |
| `python_jax` | JAX {{fact:tool.jax}} XLA PJRT defaults to preallocating 75% of GPU memory at client creation, and `jaxlib` raises a configuration error if both fraction variables are set simultaneously. | `XLA_PYTHON_CLIENT_PREALLOCATE=false` and `XLA_PYTHON_CLIENT_MEM_FRACTION=0.25` (set on `kamerton_jax` import when unset; the fraction default is skipped if `XLA_CLIENT_MEM_FRACTION` is already set). | Forces `XLA_PYTHON_CLIENT_PREALLOCATE=false` and `XLA_REACTANT_GPU_PREALLOCATE=false` unconditionally and refuses any XLA GPU cell without both; `XLA_PYTHON_CLIENT_MEM_FRACTION=0.25` applies on `kamerton_jax` import. | Export `XLA_PYTHON_CLIENT_PREALLOCATE`, `XLA_PYTHON_CLIENT_MEM_FRACTION`, or `XLA_CLIENT_MEM_FRACTION` before standalone launch (optional `XLA_PYTHON_CLIENT_ALLOCATOR=platform`); measured GPU runs refuse disabling the preallocation guard. |
| `julia` (Reactant ROCm) | Reactant {{fact:tool.reactant}} XLA defaults to preallocating 75% of GPU memory upfront and caches both settings once at package import. | `XLA_REACTANT_GPU_PREALLOCATE=false` and `XLA_REACTANT_GPU_MEM_FRACTION=0.25` (set when unset by `kamerton-engine-julia`, `bin/reactant.jl`, and `_reactant_probe_command` before Reactant imports). | Forces `XLA_REACTANT_GPU_PREALLOCATE=false` and `XLA_PYTHON_CLIENT_PREALLOCATE=false` unconditionally and refuses any XLA GPU cell without both; `XLA_REACTANT_GPU_MEM_FRACTION=0.25` applies on engine startup. | Export `XLA_REACTANT_GPU_PREALLOCATE` or `XLA_REACTANT_GPU_MEM_FRACTION` before standalone launch; measured GPU runs refuse disabling the preallocation guard. |
| `cpp_hip` | Direct on-demand `hipMalloc` and `hipFree`, with on-demand `hipBLASLt` workspace; no upfront runtime pool. | None (on-demand by design). | On-demand allocation; no harness-level cap needed. | No environment override needed. |
| `cpp_kokkos` | Kokkos `HIPSpace` direct on-demand `hipMalloc` and `hipFree` with small per-instance scratch; no upfront runtime pool. | None (on-demand by design). | On-demand allocation; no harness-level cap needed. | No environment override needed. |
| `python_iree` | IREE HIP HAL allocates on demand through its HIP async memory pool (`hip_async_allocations`). | None (on-demand by design; JAX export uses `XLA_PYTHON_CLIENT_PREALLOCATE=false`). | On-demand allocation; no harness-level cap configured (JAX export keeps `XLA_PYTHON_CLIENT_PREALLOCATE=false`). | Pass `--hip_async_allocations=false` to disable HIP memory-pool retention if needed. |
| `python_triton` | PyTorch {{fact:tool.pytorch}} `HIPCachingAllocator` allocates on demand and caches freed blocks until process exit. | None (on-demand by design). | On-demand allocation; benchmark environment unsets caller allocator variables such as `PYTORCH_HIP_ALLOC_CONF`. | Export `PYTORCH_HIP_ALLOC_CONF` (for example `expandable_segments:True,max_split_size_mb:128`) for standalone runs; it does not apply in benchmark runs because the benchmark environment unsets allocator environment variables. |
| `rust_burn`, `rust_cubecl` | CubeCL HIP synchronous on-demand `hipMalloc` with `MemoryConfiguration::Adaptive` pages; no upfront runtime pool. | None (on-demand by design). | On-demand allocation; no harness-level cap configured. | No environment variable; `MemoryConfiguration::ExclusivePages` is selectable through the Rust API. |

## Energy

Energy is not measured (`not_measured`), and missing energy alone does not disqualify valid speed.
Where a host reports sampled power through a SoC sensor such as AMD `amdgpu` `power1_average`,
Kamerton describes that reading as **chip power (CPU + GPU + NPU), reported by the chip, smoothed
over about 1 s** — not full wall-plug system power and not isolated per-component power. The energy
rules differ by workload:

- **Forward sessions (`ordinary_forward_session_completed_work_v1`):** When energy is measured, it
  uses one separate sustained, untraced run of at least 60 s on mains power after each point's
  timed samples, retaining its steps and duration, sensor identities, machine coverage, and
  direct-energy versus sampled-power basis (or unknown with a reason where no sensor exists).
- **Training sessions (`ordinary_train_session_completed_work_v1`):** If an energy reading is added,
  it is read from the sensors around a RUN in the same session, with a longer RUN if the sensors
  need it; no separate mechanism.

## Running the benchmark

`./kamerton bench run-benchmark` executes the full benchmark sequence in one resumable pass:
library-reference probes (and the GPU memory counter pre-check whenever any GPU route is
selected), forward batch 1 (with cold-state reference-answer generation and verification on the
first canary route), forward batch 16,384, and training batch 16,384 (applying the forward-pass skip
rule against the same-run forward batch 16,384 summary). GPU routes run only under a held GPU lock
(see [Sharing a GPU during checks](verification.html#sharing-a-gpu-during-checks)).

The benchmark first measures the library references for the selected devices, then runs the engine
points. When it continues an interrupted run, it reuses the verified references from that run.

Each stage completes first attempts across all selected routes before running a second attempt for
eligible points (maximum two attempts per point). Passing `--output-directory` outside the
repository checkout exports path-free public result rows under `results/`, sanitized duration
receipts under `run-durations/`, and (when paired with a bound hardware device specification and
`--results-commit`) portable `hardware-probe-evidence.json`. Standalone `./kamerton bench`
subcommands remain available for diagnostics, single-stage development runs, and manual inspection;
their `--help` descriptions note that standalone output is diagnostic, not a benchmark result.

## Related pages

- [Verification and measurement scope](verification.html) separates implementation, tests, numerical
  qualification, and publication eligibility.
- [Decisions (`MEAS-001`)](decisions.html#meas-001) and [Decisions (`PROTOCOL-001`)](decisions.html#protocol-001)
  summarize the governing rule files.
- [What is verified, and known limits](limitations.html) lists scenario claims and what the
  benchmark does not measure.
- [Results](results.html) states current publication status.
- [Measurement lab](lab-measurement.html) illustrates completed-work session timing with synthetic
  user inputs.
