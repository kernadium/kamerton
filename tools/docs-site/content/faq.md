{"title":"Frequently asked questions","summary":"Direct answers to common questions about reading levels, engines, tolerances, measurement, hardware scope, and offline verification."}
---
# Frequently asked questions

Short answers pointing straight to the authoritative pages and decision files.

## Why are most pages written in two reading levels?

Readers span newcomers, practitioners, framework authors, and GPU hardware engineers. The
**Guided** track leads with everyday pictures, short sentences, and collapsible equations with
plain readings, while **Expert** presents formal definitions, inline formulas, and contract rules.
Both tracks are written to give the same facts, with build checks comparing data facts, visual
elements, and expert numbers per section. See
[How to read this project](how-to-read-this-project.html#two-reading-levels).

## Why build the same network in {{fact:engine_count}} engines across {{fact:family_count}} languages?

Implementing one closed graph (`GRAPH-001`) across {{fact:kp.family_list}} isolates what changes
when you move from readable single-threaded CPU code to hand-tuned SIMD, graph compilers, and
direct GPU kernels—without changing the model, initialization, or numerical checks. Every engine is
judged against one shared float64 reference implementation, never against another engine. See
[How Kamerton checks engines](method.html) and [Choose an engine](engines.html).

## Why are code identifiers spelled out in full words?

`VOCAB-001` defines one full-word vocabulary of `{{fact:vocab.concept_count}}` concepts across all
{{fact:family_count}} languages, forbidding abbreviations and single-character identifiers
(including loop counters) so every tensor and parameter keeps the same searchable name in every
engine. The [glossary symbol map](glossary.html#maths-symbols) translates Kamerton names to usual
textbook symbols; see [How to read this project](how-to-read-this-project.html#long-names).

## Are there published speed or memory rankings?

Places on the results page are preview places. No qualified ranking is published: benchmark policy
keeps `publishable=false` unless every publication criterion passes. No ranking table or speed
claim is published from diagnostic runs or incomplete evidence. See [Results](results.html) and
[What is verified, and known limits](limitations.html).

## How are speed, memory, and energy measured?

Only the neutral external harness owns clocks and memory scales; nothing an engine reports about
itself counts as a timing, memory, or step-count measurement. Forward sessions
(`ordinary_forward_session_completed_work_v1`) run one calibration start followed by
{{fact:meas.starts_per_point|count_word}} fresh scored `OPEN`/`READY`/`RUN`/`FINISH` starts of
{{fact:meas.intervals_per_start|count_word}} intervals each
({{fact:meas.interval_count|count_word}} timed intervals total) scoring external
`elapsed_ns / completed_forward_count`, report startup separately, report no finish-growth value,
and collect memory in a separate untimed run after timing finishes. Training sessions
(`ordinary_train_session_completed_work_v1` with `kamerton.train-sequence-control/v1`) run one
calibration start followed by {{fact:meas.starts_per_point|count_word}} fresh scored starts of
{{fact:meas.intervals_per_start|count_word}} intervals each
({{fact:meas.interval_count|count_word}} timed intervals total) scoring external `elapsed_ns / N`,
count only scored intervals toward the scored-time limit, report `FINISH` duration growth against
a short-session reference to watch for post-clock work (changing no outcome, label, or ranking),
and measure steady-step main memory (`VmHWM` after
`/proc/<pid>/clear_refs`) and sampled GPU memory (`/proc/<pid>/fdinfo` `drm-memory-*`, reporting
the memory the process holds including what its runtime keeps in a pool) during `RUN(N)` across
all {{fact:meas.starts_per_point|count_word}} scored starts as two separate figures that are never
summed. Energy is not measured (`not_measured`), and missing energy alone does not disqualify valid
speed; see [How speed is measured](measuring-speed.html#energy) for the per-workload energy rules
and full protocol.

## Why does BF16 differ from FP32, and why is FP16 refused?

BF16 keeps FP32's exponent range with a shorter significand
({{fact:nf.formats.bf16.fraction_bits}} explicit fraction bits versus
{{fact:nf.formats.fp32.fraction_bits}}), so values round to a coarser grid while avoiding FP16's
narrow exponent overflow range. Under `NUMERICS-001` and `ARCH-001`, FP16 is refused for parameters, activation storage, and
training execution; sums accumulate in at least FP32, and master weights, weight gradients, and
optimizer arithmetic stay in FP32. See [Number formats](number-formats.html),
[Rounding](rounding.html), and [Tolerances](tolerances.html).

## Does Kamerton support NVIDIA GPUs or multi-GPU training?

No. GPU routes run on a single AMD ROCm GPU (`gfx1151`), and every check runs on one device
at a time with no multi-GPU or distributed training. See
[What is verified, and known limits](limitations.html) and
[How engines reach the hardware](route-map.html).

## How do I install tools and verify an engine locally?

Run `./kamerton doctor --family <family>` to check host toolchains, `./kamerton setup --family <family>`
to fetch pinned dependencies (the sole step that uses the network), and then
`./kamerton build --family <family>` and `./kamerton test --family <family>` offline. Stored
reference answers are downloaded separately, verified by SHA-256, and pointed to with
`KAMERTON_ANSWERS_ROOT`. See [Install](install.html) and [Run your first inference](start.html).

## Where do the documentation's numbers and code excerpts come from?

Every count, version, calibration tally, and network example is generated at build time from
repository settings and `tools/docs-site/data/reference-examples.json`, and every code block is
quoted from live source files. The built site runs completely offline with zero network requests.
Explore live calculations in the [Model calculator](model-calculator.html),
[Network and optimizer player](lab-trace.html), and [Glossary](glossary.html).
