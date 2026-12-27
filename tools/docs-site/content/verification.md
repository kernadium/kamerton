{"title":"Verification and measurement scope","summary":"Read implementation, tests, numerical qualification and publication as separate claims."}
---
# Verification and measurement scope

Keep four claims separate: source implementation, the checks actually executed, numerical
qualification of an exact route, and eligibility to publish a result. None implies the next.

## Current answers and calibration

Supported checks can read the separately supplied current answer archive. Its manifests remain
part of the source: changing where the answer bytes are stored does not change which bytes are
accepted. Missing, changed or unlisted answers are refused rather than regenerated.

Current witness collection and the comparison algorithms are available in the source. Running
them does not approve newly generated tolerance limits: fresh calibration and adoption require
their own evidence and review. Checking the supplied answers is not a claim that this separate
calibration procedure has been completed.

The tolerance rule (TOL-001) covers the per-layer golden tests on the small conformance networks.
The benchmark comparison with the reference is a smoke check, not a tolerance judgment.

## Timing and memory

`spec/decisions/MEAS-001.json` defines completed-work session measurement for both forward and
training workloads (see [How speed is measured](measuring-speed.html) for full details and
per-engine runtime memory-pool settings):

- **Timed forward sessions (`ordinary_forward_session_completed_work_v1`):** one calibration
  start establishes warm-round count `W` and measured count `N` (targeting a 10 s measured `RUN`
  interval, or `N = 1` when one forward exceeds 10 s), followed by 3 fresh scored starts
  (`OPEN`, `READY`, `RUN`, `FINISH`) of 3 consecutive intervals each (9 intervals total; no start
  reuses compiled code from another start). Startup, loading and compilation through `READY`
  (600 s limit), warm-up (2 s minimum, 30 s maximum only after at least 6 rounds, 600 s cap), and
  `FINISH` lie outside the measured `RUN` window (`elapsed_ns / completed_forward_count`), while
  `load_to_ready` and `preparation_to_ready` are reported separately. Only scored intervals count
  toward the 600 s scored-time limit, with a 30-minute hang limit per forward command and a hard
  90-minute outer point limit. When one forward pass takes longer than 600 s, forward runs one
  start (one warm-up pass and one timed pass, shown as partial 1 of 9 intervals, unranked).
  Forward sessions report no finish-growth value and collect memory in a separate untimed run
  after timing finishes.
- **Timed training sessions (`ordinary_train_session_completed_work_v1`):** the only method for
  timed training measurements on every supported route, using `kamerton.train-sequence-control/v1`
  over `OPEN`, `READY`, `RUN`, `FINISH` with `K <= 2045` cyclic distinct authenticated
  `(input, target)` pairs and step allowance `L <= 2147483647`. Calibration freezes `W` (0.5 s warm
  target), `R_warm` (2 s minimum, 30 s maximum only after at least 6 rounds, 600 s cap), and `N`
  (targeting a 10 s sustained measured `RUN(N)`, or `N = 1` when one step exceeds 10 s). Loading
  and compilation through `READY` (`load_to_ready` and `preparation_to_ready`, 600 s limit),
  warm-up rounds, and `FINISH` publication lie outside the measured `RUN(N)` window and are
  separately disclosed. Three fresh scored starts of 3 consecutive intervals each (9 intervals
  total) score external `elapsed_ns / N` by the median of the starts' medians; a complete point is
  steady when `observed_range_over_median <= 0.10` and otherwise keeps its time with the label
  `"not steady"` and no place. Only scored intervals count
  toward the 900 s (15 min) scored-time limit; hang limits are 5 min (300 s) for a multi-step
  training command and 60 min (3,600 s) for a single training step (`step_safety_limit_seconds`)
  and for `FINISH` (`answer_wait_limit_seconds`), all bounded by the hard 90-minute (5,400 s)
  outer limit for one point attempt (starts finished before the limit keep their intervals; a
  start cut by the limit adds none because its answers were never checked). `FINISH` duration is
  recorded on every start; when `N > 1`, one short single-step `RUN(1)` reference session
  establishes baseline `FINISH` duration, and the resulting finish-growth value
  (`(min(scored FINISH) - reference FINISH) / median(scored measured RUN)`) is reported with every
  point without changing any outcome, label, or ranking. When a step hits the 60-minute step safety limit, the harness stops and
  reaps the engine and all descendants before releasing the machine lock (if any engine process
  fails to exit after stop, the harness keeps the locks held, ends the run, and reports that a
  person is needed). When the same run's answer-checked matching forward point had a timed pass
  longer than 600 s, training is not attempted and its row says `"not attempted at this size"`
  linking that forward evidence. Training reports show each admitted point's newest verified
  result from a recorded run, with verified same-run route stops marking skipped points as
  `no_result`.
- **External steady-step memory (training sessions):** during each scored `RUN(N)` across the
  three scored starts, the harness collects two separate, never-summed external OS/driver figures. Main memory
  resets kernel `VmHWM` by writing 5 to `/proc/<pid>/clear_refs` at warm-up end and sums `VmHWM` per
  session across all owned live PIDs. On GPU routes, GPU memory is **sampled** from
  `/proc/<pid>/fdinfo` (`drm-memory-vram` and `drm-memory-gtt`, deduplicated by `drm-client-id`) at
  nominal 100 ms or shorter cooperative polling on the harness's I/O selector loop (actual polling
  intervals can vary under event-loop scheduling jitter, and transient spikes between polls can be
  missed) plus a mandatory final poll after `RUN(N)` acknowledgment; the figure **reports the
  memory the process holds, which includes runtime/allocator pool memory**. To disable upfront XLA
  device reservation in measured runs, the harness unconditionally sets and enforces
  `XLA_PYTHON_CLIENT_PREALLOCATE=false` (`python_jax`) and
  `XLA_REACTANT_GPU_PREALLOCATE=false` (the Reactant ROCm route of `julia`) and refuses an XLA GPU cell without both.
  Per-engine runtime memory-pool defaults, harness behavior, and standalone overrides across all
  GPU-capable engines are listed on
  [How speed is measured](measuring-speed.html#per-engine-runtime-memory-pool-settings). Use
  `./kamerton bench probe-gpu-memory --json` to verify two-sided per-process `fdinfo` rise against a
  known allocation.
- **Correctness binding, energy, and replay scope:** a timed training point counts as verified
  only with three correctness records (build self-test/conformance, P-step reference comparison, and
  Fashion-MNIST learning check). No command collects these records for a timed point, so every
  training point is reported as not verified. Energy stays
  `not_measured` without disqualifying valid speed (see [Energy](measuring-speed.html#energy)).
  Saved session result bundles remain independently replayable through the verification commands
  below.

## Replay immutable results

```sh
./kamerton bench verify --bundle RESULT --json
./kamerton bench verify-report --bundle RESULT --json
```

Ordinary verification checks the inventory, strict documents, raw-to-report projection,
bindings and retained sample evidence. Publication assessment reports all twenty criteria,
including missing evidence; it never rewrites or upgrades a saved result.

## Sensitivity is evidence too

Run from the repository root. The current answers are a separately supplied archive: first verify
and extract it as described in the repository README, then set `KAMERTON_ANSWERS_ROOT` to its
absolute extracted top-level directory:

```sh
./kamerton bench wrong-answer-census --answers-root "${KAMERTON_ANSWERS_ROOT:?Set the extracted answer archive root}/docs/evidence/goldens/v1" --output-record build/census.json --json
```

The environment variable names the archive top; this command's `--answers-root` names the
object store inside it. The shell guard deliberately refuses an unset or empty variable.
The command does not download or regenerate missing data. It retains size, hash and membership
checks on the selected answers.

The explicit CPU-only census uses the canonical graph and optimizer judges.
It retains accepted wrong answers and unresolved prerequisites rather than changing limits
to make the census pass. Empty, partial, stale or interrupted records are not a complete passing
census. Published results stay marked as a [preview](results.html) until every required condition is
resolved.

## Choosing a check

During development, use `./kamerton check --changed` with your actual comparison ref and a fresh development output directory. The build selects affected checks. To reuse verified unchanged results, supply a development state file with `--development-state`. A scoped engine test does not verify changes to every consumer of shared code.

Before publication, run `./kamerton check --full --comparison-ref origin/main --release-output build/release-check`, substituting the actual base and a fresh output directory. This collects ordinary checks and coverage without development pass state. A missing runtime, hardware device or required answer is not a passing result.

## Sharing a GPU during checks

One GPU runs one job at a time. When `KAMERTON_GPU_AUTHORITY` names the shared lock file (an
absolute path; the file must already exist, readable and writable by everyone who uses the
machine, on a local file system, and must never be deleted or replaced), the front door holds an
operating-system lock on it around each command that may use the GPU, and runs the others without
it. A missing file is refused, never created; do not re-create one while a job may be running,
and never delete the lock file together with its `.queue` folder.

- `build`, `test` and `check` (with or without a selection) take the lock per command: every command of a gpu
  row; of a mixed row, every command unless its `command_routes` declare it `cpu`; of a cpu row,
  every command unless the row's `development` entry says `"proven_gpu_free": true`, or a
  non-engine shared component's top-level entry says `"proven_gpu_free": true`, each set only for a
  row traced and shown to open no GPU device. A command the executor already knows as a GPU user
  always takes it, whatever the routes and marks say. Routes are matched to commands by command
  line, not by place.
- `check --changed` and `check --full` also take the lock per command: ordinary commands follow the
  same registry routes and `proven_gpu_free` marks above, and coverage commands derive their scope
  from the same registry marks. Any command without a held GPU lease runs with GPU devices hidden;
  timing-sensitive and process-reaping test commands (`@pytest.mark.timing`) run exclusively under
  the turnstile-protected `.lanes` lock (sibling of `gpu.lock` when set, `KAMERTON_LANES_LOCK`, or
  the default machine lock when `KAMERTON_GPU_AUTHORITY` is unset), with supervised children
  inheriting the lock descriptor. Side-by-side lanes charge an expected footprint per newly started
  lane against `MemAvailable` and cgroup v2 headroom (`KAMERTON_MEMORY_RESERVE_MIB`, default
  16384 MiB), and per-command thread settings (OpenMP/BLAS/Rayon/Cargo/CMake/Julia/.NET/`make`) are
  bounded to the attested CPU affinity divided across lanes.
- `bench` does not use it: the harness takes its own machine lock on another file, so a
  benchmark that uses the GPU must still be run under a wrapper on the shared lock file. With the
  switch set, `bench` and the setup of the Julia depot (its precompilation can open the GPU)
  are refused unless a wrapper holds that lock, so a forgotten wrapper fails loudly.
- A command under the lock runs under a supervisor and is limited in time: `--gpu-time-limit
  SECONDS`, else its row's `gpu_time_limit_seconds`, else 6 hours for a command declared GPU in
  its `command_routes` or coverage resources, and 12 hours for any other command (the
  longest measured runs are 0.5 and 2.6 hours). The lock is released only after every process
  the command started, in its group or in a session of its own, has been stopped; an interrupt
  or termination request of the front door stops the command the same way. Killing the front
  door with SIGKILL leaves the supervisor to end the command when it ends or reaches its limit; a
  front door that is stopped (SIGSTOP) keeps the lock until it continues or is killed, even after
  its command and supervisor have ended. Do not also wrap the
  command in `flock` on the same file: the tool refuses to start when this process or one of its
  ancestors has the lock file open.

Jobs waiting for the lock form a line kept in small files beside the lock file: `--gpu-priority N`
puts a job ahead of lower numbers (default 0; with strict priority a low number can wait for as
long as higher numbers keep arriving), and equal numbers go by arrival. The line only decides who
tries next; the kernel lock alone grants the GPU. A job that dies leaves the line at once, a job
that stops polling within seconds; a file of another account that cannot be removed stays on disk
and is ignored. A waiting job says every minute why it waits. `./kamerton gpu-status` shows who
holds the lock and since when, and who waits (reading it also removes the files of gone jobs).
Each finished job adds one line to `<lock file>.log` (or the file named by
`KAMERTON_GPU_AUTHORITY_LOG`): its command, when it began waiting, was admitted and released, its
priority and its exit status; a line that cannot be written is reported, not lost silently. The
settings reach the re-entered quality host only, never a command that runs under the front door.
