{"title":"Comparing machines","summary":"How machines are compared fairly: within-machine rules from MEAS-001, strict workload separation, and cross-machine comparisons alongside each machine's own measured references."}
---
# Comparing machines

> **Scope: within-machine rules and cross-machine conventions.** The within-machine comparison
> rules below come from `MEAS-001`; the cross-machine sections describe comparison conventions
> outside `MEAS-001`'s single-device scope. No outside-machine submissions are published on this
> site.

## Same work and checks everywhere

Every machine runs the exact same residual SwiGLU network, starting weights, ordered inputs, and
verification rules (`PROTOCOL-001`, `NUMERICS-001`, and `TOL-001`). A speed figure qualifies only
after correctness for the measured work, warm-up stability, precision spread, repeatability checks
(where required by the route's declared repeatability), and machine state checks pass; on
training runs, the post-clock `FINISH` growth value is reported alongside the point without changing
any outcome, label, or ranking. A failed, refused, or `no_evidence` cell is
never dropped, imputed, or assigned zero; that identity stays unranked for the affected scope.

## Within-machine comparisons

Under `MEAS-001`, one comparison runs inside one lock-held session on one device, logical
configuration, recorded power profile, and workload basis, keeping training
(`ordinary_train_session_completed_work_v1`) and inference
(`ordinary_forward_session_completed_work_v1`) strictly separate:

- **Independent starts and paired comparisons:** standalone completed-work points take
  {{fact:meas.starts_per_point|count_word}} fresh scored starts of
  {{fact:meas.intervals_per_start|count_word}} intervals each
  ({{fact:meas.interval_count|count_word}} timed intervals total), and paired before-and-after
  comparisons run repeated adjacent A, B pairs on the same lock-held machine.
- **Median scoring and geometric aggregation:** each run is scored by its median while keeping
  every raw sample, minimum, maximum, range, and mean-median divergence; ratios across a fixed
  complete profile set are aggregated by geometric mean only — never by pooling separate sessions,
  taking a best-of sample, or averaging ratios arithmetically.
- **No silent retakes:** every started calibration and scored set is retained and numbered; a
  failing or interrupted run is kept with its outcome rather than replaced.

## Comparing across machines

For cross-machine comparisons (outside `MEAS-001`'s single-device scope), raw wall times
remain bound to the exact machine, device, power profile, driver, runtime, compiler, and source
commit that produced them. To compare different boxes without reducing a machine to one number,
each machine is described by its multi-view hardware profile alongside raw speeds:

- **Theoretical figures and measured references:** each workload can be placed against cited
  vendor-published theoretical figures (never substituting FP16 for an unpublished BF16 peak) and
  that machine's own output-checked measured references for the task's operand format and device.
  Measured references are not hard ceilings—an engine may exceed them, and percentages are never
  clipped.
- **Profile views:** share of the measured reference, plain versus tuned engines on the same box,
  spread across engines, scaling with batch and network size, and where the GPU overtakes the CPU
  (if it does).
- **Separate memory and unmeasured energy:** main memory and GPU memory stay two separate figures
  and are never summed. Energy is not measured, and missing energy alone does not disqualify valid
  speed; see [How speed is measured](measuring-speed.html#energy) for the energy scope.

## Scope of implemented probes and verification

CPU and AMD ROCm hardware-limit probes (`tools/test-harness/probes/hardware_limits/`) and the
`./kamerton bench verify-report --require-publishable` command are implemented in this repository.
`verify-report` keeps `publishable=false` and refuses every bundle under the publication
assessment gate, and energy is unmeasured. Cross-machine publication is outside the implemented
scope:

- hardware-limit probes cover host CPU and AMD ROCm devices only (no probes exist for non-AMD
  discrete GPUs, other accelerators, or Apple machines);
- the publication assessment gate keeps `publishable=false` and includes no energy observer; and
- only the single AMD test machine has measured-workload runs; no other device classes (discrete
  GPUs, other accelerators, or Apple machines) are tested.

## Related pages

- [How we benchmark hardware](how-we-benchmark-hardware.html) explains the multi-view hardware
  profile and device classes.
- [The machine's limits](machine-limits.html) explains how arithmetic and memory-copy measured references are
  measured with output-checked probes.
- [How speed is measured](measuring-speed.html) gives the full timing, memory, fitness, and energy
  protocol.
- [Verification and measurement scope](verification.html) and [Results](results.html) state what is
  verified and published.
