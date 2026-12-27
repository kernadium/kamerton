{"title":"Decisions","summary":"What each of the sixteen decision files decides, in plain words, with the file that holds the exact rule."}
---
# Decisions

Every rule that all engines must follow is written down once, in a decision file under
`spec/decisions/`. Each file states the question it answers, the exact value every engine must
meet, the properties that must always hold, and the wrong inputs a checker must refuse. This page
says in plain words what each file decides. The files are the authority: where this page and a
file differ, the file is right.

## The network and its numbers

### The network every engine trains (`GRAPH-001`)

One network shape: an input projection, a stack of identical blocks, a final RMS normalization
and an output projection. Each block normalizes what comes in, runs it through two side-by-side
projections (up and gate) joined by one SwiGLU operation, projects the result back down and adds
it to the stream it came from. There are no biases inside the stack; the output projection has a
bias only when the model's `output_bias` setting asks for one. Training uses one of two losses,
named by the workload and with no default: mean squared error or softmax cross-entropy.

### What counts as the same result (`NUMERICS-001`)

In the BF16 mode, the values passed between operations are stored in BF16, rounded to nearest
even; sums are kept in at least FP32; weight gradients, master weights and the optimizer use FP32.
In the FP32 mode everything is FP32. FP16 is refused for parameters, activation storage and
training execution (`ARCH-001` `fp16_refusal`; `PROTOCOL-001` limits the dtype denominator to
`bf16` and `fp32`). The reference computes every expected value in float64
from the rounded inputs, with a pinned NumPy and single-threaded OpenBLAS. Every route is
repeatable by default: two runs with the same inputs on the same machine give the same results,
and every conformance run compares two such runs.

### How close is close enough (`TOL-001`)

Each compared value has its own limit, worked out in advance from the legal ways of computing it
(products and sums in order, sums in pairs, fused multiply-add) and checked against an independent
high-precision baseline. No engine's result, and no distance between engines, ever sets a limit.
Shapes, data types, names, layouts, versions, digests, random bits and the 8-bit codec's outputs
for fixed test inputs must match exactly; closeness never excuses a wrong one. A limit must also show that it catches deliberately wrong
values; a comparison whose limit does not show that is reported as not checked
([what is verified](limitations.html)).

### Where random numbers come from (`PRNG-001`)

Every random number comes from Philox4x32-10, a counter-based generator: the value at any position
follows from a key and a counter, with no hidden state, so every engine can produce the same
numbers independently. A number between 0 and 1 keeps 24 random bits, which gives 16,777,216
possible values. Starting weights are standard normal draws scaled by one over the square root of
the number of inputs; the down projections are scaled down further by one over the square root
of the number of blocks. Normalization scales start at 1 and the output bias at 0. A neuron reset
draws from its own reserved range of streams ([neuron reset](neuron-reset.html)).

## The optimizer and its memory

### The optimizers (`OPT-STATE-001`)

Every engine implements two versions of AdamW. One keeps both running averages of every weight in
FP32. The other stores the running averages of matrix weights with at least 4,096 elements as
8-bit codes, in 256-value blocks that share one FP32 scale, and keeps smaller matrices and all
1D parameters in FP32. Two optional Muon hybrid variants (`muon_hybrid32` and
`muon_hybrid_blockwise8bit`, which uses per-neuron 256-value blocks with no 4,096-element
threshold) are defined for the reference and the .NET educational engine only. Weight decay applies
to every weight matrix and normalization scale, never to the output bias. An optimizer step either
completes or changes nothing: no failure leaves a half-updated state.

### How old each part of the optimizer's memory is (`OPT-AGE-001`)

AdamW corrects its running averages for how many steps they have seen. Every weight belongs to
exactly one update cohort, and each cohort keeps its own age as two FP32 products of the averaging
factors; only those products drive the correction. A frozen cohort does not age. A neuron reset
starts its part of the memory again. The step counter is a record of how many steps ran; it never
drives the correction.

## Files, names and versions

### How tensors are stored in files (`TENSORPACK-001`)

Weights, gradients and optimizer state travel as TensorPack files: a 32-byte header, then one
record per tensor with its name, data type and shape, in name order. Every payload starts at a
multiple of 64 bytes, is little-endian and carries a CRC-32; the whole file is identified by its
SHA-256, kept outside the file. Readers refuse anything unexpected, from an unknown version to a
trailing byte.

### How every file says what it is (`NAMESPACE-001`)

Every file and message carries its full identity, `kamerton:<family>:<major>.<minor>`; a version
number alone, a file name or a package version is never an identity. Configurations are closed
records: every field present, no defaults, no extra fields. JSON is strict: UTF-8 without a
byte-order mark, no NaN or infinity, and stored files use one canonical byte form (RFC 8785).

### What things are called (`VOCAB-001`)

One vocabulary of 85 concepts, spelled with 92 full-word stems, gives every part of the network
the same name in every language, in each language's own casing (8 kinds of name). No
abbreviations, no aliases and no single-character names, not even for loop counters.

### How formats change (`EVOLUTION-001`)

Every configuration, request, report, TensorPack, stored answer and benchmark file carries its
format and version, and its exact bytes are authenticated from outside. Each reader accepts a
closed list of versions and refuses anything else. A change that breaks any existing byte or
meaning needs a new major version.

### How a tensor sits in memory (`LAYOUT-001`)

Every tensor comes with a full description of its view: shape, the step between neighbors along
each axis, where it starts in its buffer, and any transpose. Each operation says which kinds of
view it handles directly. Any other view must first be copied by a separate, reported operation,
never hidden inside the operation or left out of timing and checks. Every output is a fresh
row-major tensor.

## Engines and the reference check

### How the harness talks to an engine (`PROTOCOL-001`)

Every engine is a program the harness runs the same way, without a shell:
`ENGINE VERB --request REQUEST.json --report REPORT.json`. There are twelve verbs, from
`capabilities` and `init` through `forward`, `backward`, `backward-from-cache`, `apply-optimizer`,
`train-step` and `train` to `inspect`, `reset-neurons`, `dump-activations` and `selftest`. Exit
codes mean the same in every engine. Every check in a plan ends in one of four states: passed, failed,
refused because the engine lacks the capability, or no evidence. Resident session execution uses
`--ordinary-session` (`OPEN`, `READY`, `RUN`, `completed`, `FINISH`), accepting
`forward_sequence_control` (`kamerton.forward-sequence-control/v1`) for cyclic forward runs and
`train_sequence_control` (`kamerton.train-sequence-control/v1`, `K <= 2045` cyclic `(input, target)`
pairs, step limit `L <= 2147483647`) for cyclic training runs that write no per-step files or host
loss readbacks during `RUN` and publish the four ordinary final-state outputs plus one final-step
provenance record at `FINISH`.

### The test cases every engine runs (`SCEN-001`)

Six small, fixed golden scenarios cover both losses, with and without the output bias, both AdamW
versions over four training steps, a three-block network, deliberately hostile inputs, and one
neuron reset, alongside goldenless case 4 (`measured_blas_dispatch_hedge_v1`). Claims are made per
scenario, and the rule file states which scenarios are claimable
([what is verified](limitations.html)).

### How speed is measured (`MEAS-001`)

Timing and memory measurement happen only in the shared neutral harness, never inside an engine. A
comparison runs on one device, holding an exclusive lock that keeps other measurements away, after
checking that the machine is quiet (at most 5% of the processor busy over 10 seconds). Both forward
measurements (`ordinary_forward_session_completed_work_v1`) and training measurements
(`ordinary_train_session_completed_work_v1` with `kamerton.train-sequence-control/v1`) target a
10 s measured `RUN(N)` interval (or a single step when one takes longer than 10 s), run one
calibration start followed by 3 fresh scored starts of 3 consecutive intervals each (9 intervals
total; no start reuses compiled code from another start), and score external
`elapsed_ns / completed_work` by the median of the starts' medians while reporting `load_to_ready`
and `preparation_to_ready` separately. Only scored intervals count toward the scored-time limit
(600 s forward, 900 s training); loading (600 s), warm-up cap (600 s), command hang limits (30 min
forward, 5 min multi-step training, 60 min single training step and `FINISH`), and a hard 90-minute
outer point limit apply separately. Forward sessions report no finish-growth value and collect
memory in a separate untimed run after timing finishes; when one forward pass exceeds 600 s,
forward runs one start (1 of 9 intervals, unranked) and same-run training at that size says
`"not attempted at this size"`. Training sessions freeze warm-round count `W`, warm-up round count
`R_warm`, measured work `N`, and session limit `L`, report `FINISH` duration growth against one
short-session `RUN(1)` reference when `N > 1` (`(min(scored FINISH) - reference FINISH) /
median(scored measured RUN)`, changing no outcome, label, or ranking), and keep completed
intervals from finished starts as partial points when a limit stops a point early. For
training sessions, steady-step main memory (`VmHWM` after writing 5 to `/proc/<pid>/clear_refs`,
summed per start across owned PIDs) and sampled GPU memory (`/proc/<pid>/fdinfo` `drm-memory-*`,
deduplicated by `drm-client-id`, at nominal 100 ms or shorter cooperative polling plus a final poll
after `RUN(N)` acknowledgment — a sampled figure that can miss transient spikes between polls and
reports the memory the process holds, which includes runtime/allocator pool memory) are collected
during `RUN(N)` across the three scored starts, reported as two separate figures, and never summed.
To disable upfront XLA device
reservation in measured runs, the harness unconditionally sets and enforces
`XLA_PYTHON_CLIENT_PREALLOCATE=false` (`python_jax`) and `XLA_REACTANT_GPU_PREALLOCATE=false`
(the Reactant ROCm route of `julia`) and refuses an XLA GPU cell without both; per-engine startup defaults and
overrides are listed on [How speed is measured](measuring-speed.html#per-engine-runtime-memory-pool-settings).
Energy is not measured and missing energy alone does not disqualify valid speed (see
[Energy](measuring-speed.html#energy)). Adjacent A, B comparisons score each run by its median and
aggregate pairs by geometric-mean ratio. A failed, refused or unmeasured cell is never dropped and
never counted as zero. There is no accuracy column: accuracy belongs to the reference check
([how speed is measured](measuring-speed.html)).

## The code

### How much code the tests must run (`COV-001`)

No usable coverage tool for Mojo was found, so Mojo coverage is reported as not measured. For every
other engine, the tests must run at least 80.00% of its own measurable code, computed with whole
numbers so that nothing is rounded up, alongside protected shared and canonical subfloors
(`protected_source_subfloors`). Generated source files (`generated_source_exclusions`) may be
excluded only one by one, each
with its path, SHA-256, reason and owner; compiler-nonreportable files are listed separately in
per-family manifests (`spec/coverage/*-nonreportable-files.json`). Whole folders cannot be
excluded. A total over all engines is shown for information only, never as a pass.

### How each engine's code is organized (`ARCH-001`)

Every language follows the same blueprint: 9 areas with one job each, and a fixed list of which
area may use which, with no cycles. The math defines 16 operators with the same contracts in every
engine. Explicit-kernel engines expose all 48 facade operations, while autodiff engines enforce the
same rules inside compiled graphs (`python_jax` omits the 7 standalone backward kernels, and
`python_iree` compiles whole graphs from `python_jax` with no kernel facade). The engine and the
optimizer never import each other; the runner connects them. No engine imports another engine's
numerical code.
