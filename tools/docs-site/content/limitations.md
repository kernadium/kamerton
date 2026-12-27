{"title":"What is verified, and known limits","summary":"Per-scenario claims, the numerical limits we know about, and which routes exist on which devices."}
---
# What is verified, and known limits

This is a preview. Every engine computes the same network, and every engine is checked against the
same readable reference. This page says what those checks cover, what they do not cover, and
which limits we already know about. It is written so that a reader can judge each claim without
taking our word for it.

Every engine here is our own code. A large gap to PyTorch is not a verdict on the language or the
framework behind it.

A ready-made build environment is not provided. To run an engine locally, install its
prerequisites using the [installation guide](install.html), then run `./kamerton doctor`
for that engine.

Correctness comes first. The benchmark compares the final outputs of a forward run with the
reference after the timing, and each published row shows the outcome of that check. Training results
are not compared with the reference, and each published training row says so.

## Claims are made per scenario

The reference check runs small, fixed scenarios. A scenario counts as verified for an engine only
when every operation in it has a recorded verdict that passes within the approved limits; one
failing or missing comparison means the scenario is not claimed. Missing evidence is never
counted as a pass. A scenario is never inferred from an engine's overall status or from some of
its operations passing: a scenario that cannot be verified is listed as unverified.

{{fact:calibration_scenario_table}}

Every scenario uses a batch of 4, input and model width 64 and inner width 170; the output width
is 64, or 63 in 2b and 3. Counts above are generated from `spec/assets/tolerance/calibration.json`
and `spec/decisions/TOL-001.json`.

What follows from this:

- **BF16 claims cover forward and backward passes only, not training.** Each of
  the three pass scenarios is claimed for an engine only once its own condition is met:
  - 1a, once its {{fact:calibration_1a_not_met}} remaining calibrated rows in
    `spec/assets/tolerance/calibration.json` that lack a passing wrong-answer control screen pass
    through the recalibration rule (`spec/decisions/SCEN-001.json`,
    `release_claims.hip_bf16_claims.case_1a`), including the targeted check at the
    counterexample positions and one bounded run (one CPU, 600 seconds, 2 GiB of memory, 96 MiB
    of output, no GPU);
  - 1b, after the acceptance run of the tolerance rule; installing the tools and regenerating the
    stored answers byte for byte are not enough on their own;
  - 1-adv, only if its six gaps under the scenario rule (`spec/decisions/SCEN-001.json`) are
    closed. This scenario applies the optimizer once, to hostile inputs; it is not multi-step
    training.
- **The training scenarios 2a, 2b and 3 are unverified.** Under `spec/decisions/SCEN-001.json`
  (`release_claims.unverified_scenarios`), they are listed here as unverified. No training route and
  no 8-bit optimizer route is claimed for any engine even where every BF16-mode calibration row has a passing control screen (scenarios
  {{fact:calibration_fully_checked_bf16_scenarios}} have zero unchecked BF16-mode comparisons, while
  scenarios {{fact:calibration_unchecked_bf16_scenarios}} retain unchecked BF16-mode rows). Listing
  a scenario as unverified is not a passing verdict.
- **{{fact:calibration_not_met}} of the {{fact:calibration_total}} BF16-mode calibrated comparisons are not
  checked, in every engine** (source: `spec/assets/tolerance/calibration.json`). The table
  counts them per scenario: of the {{fact:calibration_met}} checked rows (`control_screen_met=true`),
  {{fact:calibration_met_bf16}} compare BF16-stored tensors and {{fact:calibration_met_fp32}} compare
  FP32-stored tensors (losses, weight gradients, master parameters, moments and cohort products)
  inside BF16-mode runs (`spec/decisions/TOL-001.json`, `scope.dtype`). For the remaining
  {{fact:calibration_not_met}} rows, the wrong-answer control screen is not met, so each is reported
  as not checked.
- **{{fact:fp32_not_checked_count}} of the {{fact:fp32_total_count}} FP32-mode master comparisons are
  not checked** (source: `spec/decisions/TOL-001.json`, `scope.not_checked_inventory`).
  Across scenarios {{fact:fp32_not_checked_scenarios}}, {{fact:fp32_not_checked_count}} comparisons
  of the FP32 master parameters are reported as not checked because their wrong-answer control was
  not rejected. The remaining {{fact:fp32_checked_count}} FP32-mode master comparisons in
  `spec/assets/tolerance/calibration.json` are internal calibration controls, not FP32 release
  verdicts: all published release FP32 results are descriptive.
- **Three blocks are not sixteen.** Scenario 2a uses three blocks so that the first, a middle and
  the last block are all exercised. It does not show how rounding error accumulates over the
  sixteen blocks of the larger benchmark network.
- **Small fixtures cannot reach every code path.** Every fixture is a batch of vectors (no
  sequence or token axis), and small sizes cannot reach every tile size, split or workgroup
  threshold that a large matrix multiply may use.

No list of claimed scenarios is published for any engine, so read every scenario as not claimed.

## Numerical limits we know about

- **BF16 storage is declared, not attested.** Each engine declares BF16 storage through its own
  types, and some engines have tests that refuse a mismatched storage type. No project-wide check
  confirms the physical storage along a whole executed route. Outside packed matrix-multiply
  operands, the Mojo processor route keeps its unpacked tensor views, decoded parameters, and
  returned outputs and losses, BF16 codes included, in 8-byte slots: four times the size of the
  2-byte BF16 value. Its working compute buffers and its optimizer state keep each value at its
  own size. That is a property of this engine's design, not of Mojo.
- **Two positions without a per-row gradient verdict.** The per-row check compares every row of the
  weight gradients below the output layer against the reference where its wrong-answer control
  passes. In scenario 1a, for the block 1 down-projection and gate weight gradients, the per-row
  check does not detect an error of the required size, so those two positions receive no per-row
  verdict and are governed by their passing whole-matrix check instead.
- **.NET's built-in `BFloat16` type follows different rules from ours.** It keeps the payload
  bits of a NaN, and converting a double to BF16 through float rounds twice. The .NET engines
  therefore carry their own BF16 converter.
- **Mojo on the GPU is not qualified** (source: `src/mojo/README.md`). Its
  GPU route is tested on an AMD Radeon 8060S (`gfx1151`), and build and unit-test success is not
  full numerical or multi-device qualification. In addition, Modular MAX 26.7.0
  implements `use_tf32=False` only on NVIDIA SM100 matmul dispatch and fails `gfx1151` AMDGPU
  compilation when set to `False`, so
  `src/mojo/kamerton_mojo/kernels/modular_matrix_multiplication.mojo` keeps `use_tf32=True`. No
  output comparison between `True` and `False` is possible on this toolchain; AMD RDNA 3.5 has no
  documented TF32 instruction.
- C++ Kokkos widens BF16 operands to FP32 before its Kokkos Kernels matrix multiplication. In the
  Kokkos Kernels {{fact:tool.kokkos_kernels}} builds we tested, FP32 matrix multiplication can use a tuned math library
  (BLAS on the CPU, rocBLAS on the GPU), but BF16 inputs do not use those paths.
- In the Rust Burn engine on the CPU, we widen BF16 operands to FP32 before calling Burn's matrix
  multiplication.
- In the Rust Burn and Rust CubeCL engines on the GPU, we choose the kernel for the main BF16
  matrix product ourselves instead of using the library's automatic choice.
- In the Rust Burn engine on the GPU, we build Burn without its kernel autotuning.
- In the Julia Reactant engine, we widen BF16 operands to FP32 and ask Reactant for FP32 matrix
  multiplication. With native BF16 multiplication on this GPU, two weights exceed their limit in a
  four-step training check that uses the engine's own gradients. Our other GPU engines do not run
  that check.
- **The Python Triton engine computes its own exponential in the cross-entropy loss.** In the
  Python Triton engine, we compute the exponential in the cross-entropy loss with our own
  single-precision function instead of Triton's built-in one. `spec/decisions/NUMERICS-001.json`
  asks for pinned standard-library functions, so this departs from that rule. The published forward
  timings do not evaluate a loss, and the published training timings use mean squared error.
  Neither runs this function.

## Routes and devices

The table below is generated directly from `spec/engines.json`, `spec/*-package-layout.json` and
`benchmarks/route-names.json` across all **{{fact:engine_count}}** registered engines:

{{fact:engine_device_matrix}}

- **HIP, Triton and Rust CubeCL run on the GPU only.** They have no CPU route. We record this as a
  finding about portability: one framework's code does not run on every architecture.
- **C++ HIP refuses narrow backward widths on gfx1151.** Every matrix product in C++ HIP runs
  directly through hipBLASLt. On gfx1151, hipBLASLt has no FP32-store weight-gradient method
  for non-scalar column widths below 8, so models with input, model or intermediate width
  below 8 fail closed by name during backward and training.
- **Julia Reactant on the CPU refuses optimizer layouts that require blockwise-q8 moments.**
  Layouts with only FP32 moments are supported.
- **C++ Kokkos has no CPU route.**
- **Julia Reactant runs XLA with tuning switched off on chips its prebuilt library cannot tune.**
  On the test machine, that is the gfx1151 GPU. On every other chip tuning stays on. Each result
  records the tuning level and marks the row with an "XLA tuning off" note.
- **PyTorch CPU, PyTorch ROCm and Python Triton GPU run with `KMP_AFFINITY=disabled`.** With the
  default setting, the ROCm OpenMP runtime installed with this PyTorch build (`libomp.so`)
  temporarily narrows the engine's main-thread CPU mask while OpenMP initializes, then restores it.
  Our assigned-core check can refuse the run if it observes the narrower mask.
  `KMP_AFFINITY=disabled` turns off the runtime's use of the CPU affinity interface.

## How the code is checked

- **Module and include boundaries are machine-checked across all {{fact:family_count}} language families.** The architecture
  boundary audit (`tools/quality/src/kamerton_quality/architecture_edges/`, registered in
  `spec/checker-registry.json`) checks module and include edges across every language family,
  including C++ production `#include` directives via `architecture_edges_cpp_units.py`. A new
  violation fails the check, except in the C++ engines, where it is only reported.
- **Copy check scope.** The copy check covers C++, C#, Julia, Mojo, Python and Rust. JavaScript is outside it.
- **There is no overall coverage minimum.** Test coverage is measured per component, and each
  measured component has its own minimum. The total is shown for information only: one number would
  hide weak parts behind strong ones. The Mojo engine is not measured, because no usable coverage
  tool for Mojo was found.

## What the benchmark does not measure

- **Energy.** Energy is not measured, and missing energy alone does not disqualify valid speed;
  see [How speed is measured](measuring-speed.html#energy) for the energy measurement rule.
- **Allocator-internal GPU memory isolation.** Forward runs measure memory in a separate untimed run
  after timing finishes. For training runs, steady-step GPU memory peak is sampled from per-process
  driver counters (`/proc/<pid>/fdinfo` `drm-memory-*`, deduplicated by `drm-client-id`, at nominal
  100 ms or shorter cooperative polling where actual intervals can vary under event-loop scheduling
  jitter and transient spikes between polls can be missed, plus a mandatory final poll, largest
  across the three scored starts) and reports the memory the process holds, including what its
  runtime keeps in a pool. Main memory (`VmHWM` after writing 5 to `/proc/<pid>/clear_refs`) and
  GPU memory are reported as two separate figures and never summed. Per-engine runtime memory-pool
  settings and harness XLA preallocation enforcement are listed on
  [How speed is measured](measuring-speed.html#memory-measurement).
- **Model quality.** The optional learning check shows that training lowers the loss on a small
  task. It is not an accuracy benchmark.
- **Other models.** Only this network: a deep residual SwiGLU MLP on vectors. No attention, no
  convolutions, no sequences.
- **Other machines.** A result holds for the exact machine, device, route, source and settings
  it records. It is not a claim about other hardware.
- **Several devices at once.** Every result uses one device. There is no multi-GPU or
  distributed training.
