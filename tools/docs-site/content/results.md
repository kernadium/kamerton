{"title":"Benchmark results","summary":"No eligible public benchmark results are loaded; publication gaps remain explicit."}
---
# Benchmark results

**No eligible published benchmark results are loaded.** There is no ranking table to infer
from diagnostic timings, synthetic fixtures, unverified hardware observations or incomplete evidence.
Check the [results repository](https://github.com/kernadium/kamerton-results) for published
preview results. When sharing benchmark measurements externally, share only closed public rows
exported through `./kamerton bench run-benchmark --output-directory` (or standalone diagnostic
exports via `./kamerton bench export-public-result`) — never internal result bundles or
`routes-summary.json`.

## Current publication status

```sh
./kamerton bench verify-report --bundle RESULT --assessment build/assessment.json --require-publishable --json
```

The current policy keeps `publishable=false`. Successful replay is not publication or release
authority. The optional assessment is a create-once file outside the immutable result bundle.

Outstanding conditions include publication/scenario selection, complete measured-workload
qualification, real same-computation observations, live route attestation and its executed
negative control, complete point observers, current sensitivity evidence, benchmark-size
conformance and authenticated tuning completion. Missing evidence is not a healthy zero.

## Read diagnostics without upgrading them

`spec/decisions/MEAS-001.json` (version 6) defines completed-work session measurement for both
forward sessions (`ordinary_forward_session_completed_work_v1`) and training sessions
(`ordinary_train_session_completed_work_v1` with `kamerton.train-sequence-control/v1`). Both target
a 10 s warmed `RUN(N)` interval (or a single step when one exceeds 10 s), run one calibration start
followed by 3 fresh scored starts of 3 consecutive intervals each (9 intervals total; no start
reuses compiled code from another start), score external `elapsed_ns / completed_work` by the
median of the starts' medians, report `load_to_ready` and `preparation_to_ready` separately, and
retain every attempt across all four outcomes (`scored`, `scored_unqualified`,
`scored_outside_plan_limits`, `unmeasurable_within_plan_limits`). Only scored intervals count
toward the scored-time limit (600 s forward, 900 s training); loading (600 s), warm-up cap
(600 s), command hang limits (30 min forward, 5 min multi-step training, 60 min single training
step and `FINISH`), and the hard 90-minute outer point limit apply separately. Every point with at
least one completed interval shows its time (and range for 2 or more intervals) unless it fails a
check that no label covers; problems carry explicit labels (`"not steady"`,
`"warm-up did not settle"`, `"warm-up cut by the time cap"`, `"outside the doubling band"`,
`"partial (N of 9 intervals)"`, `"starts gave different results"`, `"machine state check failed"`,
`"memory run failed"`) while keeping the time, and only complete unlabeled points receive a ranking
place within one device (equal shown times share a place, skipping the next: 1, 1, 3). Forward sessions report no
finish-growth value and collect memory in a separate untimed run after timing finishes; when one
forward pass takes longer than 600 s, forward runs one start (1 of 9 intervals, unranked) and
same-run training at that size says `"not attempted at this size"`. Training sessions report
`FINISH` duration growth against one short-session `RUN(1)` reference when `N > 1`
(`(min(scored FINISH) - reference FINISH) / median(scored measured RUN)`, changing no outcome,
label, or ranking) and collect
steady-step main memory (`VmHWM` after `/proc/<pid>/clear_refs`) and
sampled per-process GPU memory including runtime/allocator pool memory (`/proc/<pid>/fdinfo`)
during measured `RUN(N)` across the three scored starts as two separate figures that are never summed; unavailable counters carry an
explicit reason and never zero. The three-part overhead accounting separates scored work, design
runs and harness overhead. Missing complete chronology or same-session roof observations are
labeled `not_measured`. These disclosures do not create a speed claim or waive another publication
criterion.

Point cost receipts sit beside, not inside, immutable result inventories and bind their exact
raw/report digests. They cover preflight through result adoption; writing/checking the receipt
itself is explicitly outside that point scope. Comparisons account for the complete comparison
entry through result replay, including outer queue/verification time and point receipt work. Point
cost receipts break tuning runs into scored work, design runs (calibration, pilot, memory, and
warm-up), and harness overhead; completed-work session points report that breakdown as
`not_applicable` and keep each calibration, short-reference, and scored start (with its warm-up
rounds and scored intervals) in its own session record. Missing or
interrupted chronology does not become zero overhead. Exceeding the 10% non-design overhead target
(`overhead_fraction_outside_design > 0.10`) marks `analysis_required`, never an eligibility gate.
