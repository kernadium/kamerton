# Following the educational .NET model

The educational engine runs the same pre-RMSNorm residual SwiGLU graph with
named objects. These are internal teaching concepts, not new protocol fields,
configuration options, operators or a second engine.

FP32 means 32-bit binary floating-point storage; BF16 means 16-bit bfloat storage.
Q8 below means blockwise 8-bit optimizer-moment codes with a scale, not 8-bit parameters.

```text
Model
  InputProjection
  ResidualBlock[]
    RmsNormLayer
    SwiGluLayer → Neuron[]
    DownProjection
  FinalNormalization
  OutputHead
```

Start in `Engine/Model.cs`, then step into `ResidualBlock.Forward`. The block
normalizes the entering residual stream, computes every neuron's up projection,
computes every gate projection, activates the neurons, collects their output
into one block delta, and adds that stored delta to the stream once. The
normalization and down projection mix features or neurons, so they belong to the
layer rather than an individual neuron.

A neuron is one intermediate unit. Its up weights describe how it responds to
the normalized input features. Its gate weights describe the signal that gates
that response. Its down weights describe its contribution to each residual
feature. `Neuron.WeightedSum`, `Activate` and `SplitGradient`
use that neuron's own ordinal to call the existing kernel arithmetic. They are
not views wrapped around an unchanged bulk graph evaluator.

## Read numbers without owning another copy

The model, blocks, layers and sealed neurons hold structure. The registries own
the numbers: one contiguous row-major array per parameter tensor. A
`NeuronWeightsBinding` identifies one pass's parameter generation. Calling
`neuron.View(weights).TypedWeights<float>()` gives read-only up/gate row memory
and a strided down-column view. For BF16 compute weights use
`TypedWeights<BFloat16>()`; no FP32 row is substituted for the BF16 words. There
is no transposed parameter storage and no copied neuron-weight array.

`EducationalExecution.InspectNeuron` is an internal runner/debugger aid. With a
matching retained forward and optional backward result, it reads actual stored
signals and FP32 parameter-gradient slices. For training it also joins the
matching optimizer memory. Q8 values are decoded read-only with physical block
number, scale and code visible. Inspection does not recompute gradients, update
moments, or rebind an old view after adoption. A mixed-generation inspection
refuses. Optional gradients must also belong to that actual forward pass, even
when another pass uses the same generation and batch label. The native backward
inspection association retains its source forward; it does not grant another
backward use. The signal debugger proxy reads the first example's stored raw signals;
bounded tensor descriptions show shape, dtype and leading stored values. No GUI
debugger behavior is claimed from these source-level facilities.

## The same computation, two teaching views

The test-only whole-layer arithmetic reference uses the direct tensor operators.
`NeuronGraphEquivalenceTests.cs` compares it with the object model on the same
parameters, checking every activation-cache tensor, scalar loss, input and
parameter gradient, and selected diagnostic tensor for exact stored bits.
The helpers share current admission, one-use-cache consumption, and the loss leg
through `Loss`. Matrix, SwiGLU, normalization and residual graph orchestration is
independent; existing direct operator and loss controls exercise their numerical
behavior and refusal boundaries independently. The equivalence test does not claim
that the shared loss leg is an independent numerical oracle.
Neither reference helper is a runnable product strategy or another registration.

The correspondence for one block's SwiGLU stages is:

```csharp
// Object style: the layer visits actual Neuron objects in ascending ordinal order.
NeuronWeightsBinding weights = block.SwiGlu.Bind(pass.Parameters, block.DownProjection);
NeuronSignals signals = block.SwiGlu.Project(normalized, weights);
GatedActivation activation = block.SwiGlu.Activate(signals);

// Whole-layer style: the same scalar arithmetic and stored boundaries, through tensor operators.
TensorView up = MatrixMultiplication.Execute(normalized.Values,
    weights.Up.TransposeRankTwo(), pass.Execution).Result;
TensorView gate = MatrixMultiplication.Execute(normalized.Values,
    weights.Gate.TransposeRankTwo(), pass.Execution).Result;
TensorView gated = SwiGluForward.Execute(up, gate, pass.Execution);
```

The kernels retain ascending scalar reductions and the same FP32/BF16 stores.
Every up projection finishes before the gate stage; every gate finishes before
activation. SiLU remains a wide intermediate inside the compound SwiGLU
operation, not another stored tensor. Backward splits each neuron's gradient
with the up store before the gate store, then uses the existing collective
matrix-gradient and normalization operators. The external 16-operator seam is
unchanged, including direct-call validation.

Neuron-local matrix parts use only that neuron's weights and signals plus the block-shared input
and arriving output gradient. Sums across neurons or examples stay with the block.
Arithmetic, stores and the public operator seam are unchanged.

## Loss, optimizer and training

This walkthrough follows the AdamW training path. See the
[optimizer guide](../../../tools/docs-site/content/include/optimizers.md) for the optional optimizer contracts.

`Loss` is a closed family with mean-squared-error and softmax-cross-entropy
behavior, including each loss's own target admission. The configuration enum selects the loss;
targets, MSE round-in, unit loss gradient and optional per-example captures play their defined
roles.
`AdamWOptimizer` is one configured object per admitted configuration and parameter
plan. The runner calls `optimizer.Step(request, transaction)` repeatedly; mutable
training state is never hidden inside the optimizer. An allowed resume creates a
new configured optimizer. `AdamWVariant` is the closed family of the two
representations. Both use the same law, but only eligible hybrid matrices retain
q8 moments. This does not imply that other optimizers share AdamW's law.
The optimizer's own parameter loop visits each tensor's physical moment behavior;
an `AdmittedStep` can be created only by its private-constructor authentication path.

Follow one weight through `ParameterUpdate.UpdateActiveElements` into
`AdamWUpdateLaw.Update`. The names expose the equations directly:

Here `m` is the first moment, `v` the second moment, and the apostrophe marks the next value.

```text
m' = beta1*m + (1-beta1)*gradient
v' = beta2*v + (1-beta2)*gradient*gradient
direction = (m'/(1-first_beta_product)) /
            (sqrt(v'/(1-second_beta_product)) + optimizer_epsilon)
master' = master*decay_multiplier - learning_rate*direction
```

Each named primitive rounds at its explicit scalar boundary. The five finite
`Binary32Arithmetic` primitives and their NoInlining pins live once
in DataTypes. The educational and optimized AdamW formulas call those same primitives;
their operation order, bias correction, epsilon and weight decay remain engine-owned. Configuration constants
are evaluated once with those same operands and primitives. `BiasCorrections`
evaluates only active cohorts: a frozen cohort must never be checked as though it
advanced. `UpdateCohortMap` specializes integer addressing per tensor, rather than
rebuilding descriptors and interpreting graph roles for every weight.
At a breakpoint in `UpdateActiveElements`, `update` carries the tensor and flat
position, source generation, neuron coordinate where applicable, and named `Before`
and `After` values. Row/column and neuron interpretation are pure debugger getters,
not new per-weight checks or extra arithmetic on the scalar numerical path. These
views describe a private candidate; they cannot adopt or publish it.

`ParameterMoments` gives FP32 and q8 storage their own update/reset behavior. The
q8 path keeps the original block order and first-moment-before-second-moment
encoding. An entirely frozen block copies its codes and scale exactly; a mixed
block combines retained and updated logical values before its one re-encoding.
The BigInteger codec preserves exact binary32 ratios, ties, signed zero and
subnormals independently of the processor's underflow behavior. It has not been
replaced with hardware division or multiplication.

Parameter and gradient ports remain different types: parameter generation is
ownership, gradient source-generation is lineage. They share only mechanical
inventory validation, with the original role-specific refusal text and order.
Candidate completion still authenticates the complete next state before the
runner's one adoption. State has one immutable payload representation, not
different payload classes that repeat the same state authority.

The runner's `Trainer` prepares prediction, loss/gradients, the complete AdamW
snapshot, and the next compute mirrors/report. The existing training owner then
invalidates old caches and adopts one snapshot reference under the same lock.
A failure before adoption leaves the current parameter/optimizer generation
unchanged; a backward numerical refusal still consumes its admitted one-use cache.

Each execution explicitly creates one `Model`; later parameter generations reuse
that structure. Each SwiGLU layer selects its sealed typed implementation once at
construction, rather than repeating FP32/BF16 dispatch at three numerical stages.
Block names and named parameter roles come from the configuration-owned plan;
optimizer inspection validates those roles instead of repeating positional indices.
A neuron's debugger weight view shows only its own up/gate rows and down column.
Optional optimizer memory is one nullable record, not six unrelated null fields.

## Required results and optional observations

Forward returns its prediction. `IForwardObserver` receives already-computed
typed block values and completion values. `NullForwardObserver` retains nothing
and constructs no activation records; `ActivationRecorder` borrows the fresh
stored outputs and builds the one generation/batch/loss-bound `ActivationCache`.
A recorder is a per-pass builder, not backward authority before completion.

Backward always returns parameter and input gradients. `IBackwardObserver`
selects only optional diagnostics, so its no-op implementation cannot suppress
gradients. Exported signal selection is translated once at admission; exported
groups and schemas are unchanged. The final native composite loss gradient has shape
[batch size, output width], while the aligned normalization operand has shape
[batch size, residual width]. A layer
never stores mutable "last activations" on the structural model.

Read-only views are not sufficient by themselves: a buffer handed to an observer
must never be reused or written by a later pass. Fresh kernel outputs keep that
ownership, and the observer-storage test exercises a later prediction with
different input. Frozen neurons still compute gradients here; the optimizer
skips their update. Keeping one backward graph is simpler to teach than changing
its topology with each freeze selection.

`BlockForwardValues` and the normalization/signal value views group one stage and
one lifetime, rather than merely shortening an argument list. Their default
reference-holding value is not an admitted stage. `NeuronCoordinate` represents
a diagnostic coordinate as a readonly value; (0,0) is a valid unbound default,
but only the model and plan can admit its range and generation. Debugger
weight alternatives use closed typed FP32/BF16 cases.
`NeuronCoordinate` is also the native reset API's value, not an interchangeable pair
of integers. Raw wire indices become this value once at admission; optimizer-specific
messages and block-before-neuron refusal order stay at that boundary. Configuration,
selection action and borrowed ledger inputs form separate reset concepts. The request
still checks parameter source and state before constructing complete external authority.

## Admission, layout and source-size boundaries

Shape-only `ParameterShapePlan.Create` remains constant-memory even at the maximum
block count. Only an execution whose parameter inventory is already admitted
captures descriptors. That capture reuses each immutable descriptor; it is never
an eager allocation during resource forecasting.

The matrix operator borrows an example row and a contiguous weight row when the
actual strides prove that specialization. It keeps ascending shared-index order,
both load roles, the +0 accumulator and the completed output store. Every other
admitted layout retains the generic typed stride path, without a transpose copy.
Backward's column/batch reductions keep their explicit order. These structural
specializations do not establish a speed result.

Raw operator and protocol entry points keep their guards and first-refusal order.
In particular, an ordinary `TensorView` can contain a nonfinite value; readonly
storage is not a finite-value proof, so raw kernel loads still check finiteness.
Optimizer inventories instead authenticate the complete immutable source before
the admitted scalar traversal. Produced values keep their finite checks.

Long boundary signatures are not mechanically turned into bags: wire artifact
identities, exact raw codec inputs and independent operator operands retain their
named roles. The hot path carries coherent configured, admitted-step, cohort and
stage products; reset requests carry their existing immutable authority record.

The C# source budget counts code, not blank lines or teaching comments. Mixed
code/comment lines count, and used ordinary, verbatim, interpolated and raw
literal payload lines count, including whitespace within a used multiline
literal. Diagnostics retain physical sizes alongside code sizes. File/class/
function ceilings and complexity are unchanged; this C#-first change does not
switch another language's counter.

Family source folders use PascalCase, matching their namespaces. This naming convention
does not prescribe another language's folder casing.

## Readability and deferred performance shapes

RMSNorm uses named inputs, outputs and row values. Matrix products bind named
borrowed operands rather than pass view/span/index argument lists.
Equations sit beside the matrix, SwiGLU, RMSNorm and AdamW math. The remaining
counter-shaped `condition ? true : throw` guards are ordinary `if` guards. Repeated optimizer
storage policy is owned by `AdamWVariant`, with physical behavior in `ParameterMoments`.

Scalar stride-aware addressing, raw-load finite checks, static-abstract storage
semantics and this teaching law's FP32 rounding barriers remain visible.
None is a claim that every engine must use this implementation shape. SIMD stays in the
optimized-engine rung. Timing and allocation comparisons, including comparison with the
optimized engine, require separately collected measurements under the shared harness.

C# 12 primary constructors simplify immutable descriptors/adapters,
collection expressions clarify fixed shapes and coordinate spans, and C# 15
`closed` expresses the output-head, optimizer-variant and moment families.
SwiGLU retains one privately constructed generic implementation for FP32 or BF16.
A C# 15 `closed` base cannot name a generic direct descendant; duplicating per-dtype
drivers or inventing a bridge is less clear than a privately constructed generic
implementation.
Language features are selected for readability, not display. The pinned .NET SDK does not
enable preview language features.

## Shared optimizer mechanisms

The family module `Kamerton.OptimizerSupport` owns the four same-mechanism
groups: fp32 parameter-buffer traversal, q8 moment traversal, immutable state
admission, and physical/decoded record admission. Their immutable moment storage,
owned record buffers, staged record decoding, allocation boundary and authenticated q8 codebooks belong
to those groups. Its `State` folder also holds the optimizer-state record
inventory and layout, the record encoding, the TensorPack resource bounds, the
neuron-reset generation ledger with its codecs, and the persistence codec that dumps and
loads the three-member optimizer-state artifact. Each is a top-level generic type that the
engine closes over its own types in `Optimizer/State/OptimizerSupportBindings.cs`. The
engine's `OptimizerStatePolicy` names those types once, as the type arguments of
`IOptimizerEngineBindings`: plan, descriptor, payload and state; parameter inventory and
cohort layout; reset request, event binding, material rules and candidate completion. The
bindings hand every policy step that only forwards to one of those types to it, so the policy
itself keeps only the rules in which the engines differ: the update-cohort count, the moment
storage kind, the payload construction and the ledger advance.
Its `Reset` folder holds the neuron-reset operation, the reset candidate's checks, the request
authentication, the reset-material request and result authentication with the authenticated
slice, the material-provider port, the fp32 slice source, the event assembly and the check of
a direct reset's slices against the produced parameters. Each engine keeps its own reset
steps: its parameter inventory, cohort-layout ordinals, event post-generation binding, its walk
over a request's selections and its per-tensor slice decoding (`NeuronResetMaterialRules`),
and candidate completion. The package root
also holds the optimizer's parameter read and write ports, `IOptimizerParameterSource` and
`IOptimizerParameterUpdateTransaction`; each engine's parameter inventory stays its own. No engine
imports another engine's implementation.

In a debugger, the educational call to shared fp32 traversal returns directly
to `ParameterUpdate.UpdateActiveElements`: the named AdamW equations remain in the
educational update law, with explicit calls into the shared noncontracting primitives.
The optimized engine keeps its cached parameter/cohort update plans. Educational
linear nearest-code search and optimized binary search, and their distinct exact
Q8 binary32 arithmetic implementations, also remain engine-owned. Shared traversal
statically binds those existing functions without per-element delegates. Typed
borrowed parameter plans call the engine's static storage rule without boxing,
downcasts or a copied plan. This changes no arithmetic, element or store order. Graph roles, freeze selection, transaction adoption and generation
authority remain owned by each engine.

These shared mechanisms count as **one implementation and one evidence vote**,
not two independent corroborations because both .NET engines consume them. Distinct
engine-owned kernels and optimizer arithmetic keep their own evidence scope and
make no speedup, route or numerical qualification claim.
Checking-only bearing-descriptor admission lives in Contracts.Configuration; cohort
formulas and address compilation stay in their engine. Reset consumers use the
typed Authority rather than repeat its property projections. Shared block IO and saved-state
checks retain engine-owned transactions, payload construction and numerical callbacks.

RunnerSupport owns one authenticated selftest row loop. Each
engine supplies its capability validator, exact execution and numerical execution callbacks.
The driver preserves row order, selected-route filtering and authenticated input caching;
it does not provide engine mathematics or capability decisions. The architecture and
package-layout controls check these ownership boundaries. Sharing this driver does not
change the meaning of a numerical result.
