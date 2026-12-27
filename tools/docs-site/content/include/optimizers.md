# AdamW and Muon

:::guided
AdamW32 keeps both weight memories in FP32. Hybrid 8-bit AdamW packs big weight tables into 8-bit codes while keeping all update math and small layers in FP32.

## Optional Muon variants

`muon_hybrid32` and `muon_hybrid_blockwise8bit` pick the optional Muon update. Eligible block weight tables use momentum plus the Newton–Schulz polish rounds. All other weights keep regular AdamW. You must pick these variants on purpose; they do not replace AdamW or claim to run faster.

The 32-bit and 8-bit Muon momentum tables use separate exact file layouts. A Muon weight table does not invent a fake second AdamW memory. Saving state, freezing neurons, and resetting neurons all keep cohort age, step count, and weight version tags intact. See [Neuron reset](neuron-reset.html) for what a reset changes.

[Gupta and colleagues](https://arxiv.org/abs/2509.23106) used blockwise linear quantization to store 8-bit Muon momentum before Kamerton. Kamerton uses its own exact file layout. The paper's results are not results of this code.

## Implementations and checks

Only our reference program and {{fact:kp.muon_engine_list}} include these optional Muon modes. The fast .NET engine keeps its own math and does not borrow the teaching code. Shared file-saving helpers handle layout checks only, never Muon math.

Fixed known-answer tests check full updates, uneven weight shapes, partial 8-bit blocks, and frozen neurons. Passing those unit checks is not a full engine check, a real learning check, or a speed result.

The [interactive player](lab-trace.html) replays saved optimizer steps, curves, real Muon working tables, and a small two-weight dip demo. All of them are made-up teaching scenes, not a tuned race.
:::

:::expert
AdamW32 retains FP32 moments. Hybrid blockwise 8-bit AdamW uses its fixed q8 codecs for
eligible storage while retaining the declared FP32 optimizer arithmetic and other state.

## Optional Muon variants

`muon_hybrid32` and `muon_hybrid_blockwise8bit` select the optional Muon hybrid update.
Eligible block matrices use the specified momentum and Newton–Schulz matrix transform.
Other parameter roles retain the specified AdamW remainder. These variants are explicit
configuration choices, not a change to the default optimizer or an invented performance claim.

The Muon FP32 and q8 momentum representations have distinct exact layouts. A Muon matrix
does not carry a fabricated second AdamW moment. Persistence, freezing and neuron reset
must preserve the declared cohort products, update count and parameter generation.
[Neuron reset](neuron-reset.html) describes what one reset changes.

Storing Muon's momentum in 8-bit form with blockwise linear quantization was published before
Kamerton by Gupta et al.,
[“Effective Quantization of Muon Optimizer States”](https://arxiv.org/abs/2509.23106). Kamerton
uses its own exact file layout, and the paper's results are not results of this code.

## Implementations and checks

The canonical reference and {{fact:kp.muon_engine_list}} implement these optional variants.
The optimized .NET engine's mathematics are not replaced by the educational implementation.
Generic shared persistence hooks contain layout and byte-admission mechanics, not Muon equations.

Independent direct-optimizer known-answer vectors exercise complete transactions, rectangular
matrices, q8 block tails and frozen neurons. Passing those vectors is not full engine
conformance, a real learning check, a benchmark result, or release authority.

The [interactive player](lab-trace.html) shows captured optimizer state, variant curves,
the actual Muon working stores, and an explicitly requested two-weight landscape/dip toy.
These are labeled fictional teaching examples, not a tuned comparison.
:::
