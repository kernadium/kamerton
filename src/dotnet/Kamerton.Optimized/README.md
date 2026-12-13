# dotnet_optimized

C#/.NET CPU implementation with tiled SIMD matrix and projection kernels. Registry status is preview; build and unit-test success is not numerical or device qualification.

## Execution routes and design role

- **`dotnet_optimized_cpu_simd_fp32` and `dotnet_optimized_cpu_simd_bf16` (`cpu_simd`, provider `project_owned_simd`):** CPU-only SIMD routes independent of `Kamerton.Educational`. Uses cache-blocked FP32 FMA (`Vector512.FusedMultiplyAdd` when hardware-accelerated, otherwise portable `Vector.FusedMultiplyAdd` and scalar `MathF.FusedMultiplyAdd`) for forward projections, input gradients / matrix multiplies, and weight-gradient accumulation at `batch >= 8` (using register-tiled direct unblocked non-FMA paths for `batch < 8`), `System.Numerics.Tensors.TensorPrimitives` for exact float element-wise loops, branchless vectorized BF16 narrowing, and vectorized 8-bit moment validation and coding.
- **Optimizers:** Supports `adamw32` and `hybrid_blockwise_adamw8bit` (parallelized across 256-element blocks for q8 transitions, with AdamW updates using `Vector512<float>` when hardware-accelerated, otherwise portable `Vector<float>`, and scalar fallback for non-accelerated hosts or tails). Optional Muon variants are not implemented in this engine.
- **Shared family packages:** Protocol contracts, data types, diagnostics, optimizer-state plumbing (including 8-bit codebooks and traversal), PRNG primitives, runner support, snapshot authentication, and TensorPack codecs live in shared `.NET` libraries (`Kamerton.Contracts`, `Kamerton.DataTypes`, `Kamerton.Diagnostics`, `Kamerton.OptimizerSupport`, `Kamerton.RandomNumberGeneration`, `Kamerton.RunnerSupport`, `Kamerton.SnapshotArtifacts`, `Kamerton.TensorPack`) and count as one implementation and one evidence vote across `dotnet_educational` and `dotnet_optimized`. All SIMD kernels, parallel scheduling, and optimizer update arithmetic remain engine-owned.

## Supported and refused protocol verbs

- **Implemented ordinary verbs:** `capabilities`, `init`, `forward`, `dump-activations`, `backward`, `backward-from-cache`, `apply-optimizer`, `reset-neurons`, `train-step`, and `train`.
- **Framed load-once sessions:** Supports persistent ordinary sessions for `forward` and `train` (including cyclic `train_sequence_control` sessions).
- **Refused preview routes:** `inspect`, ordinary `selftest` calls without prepared selftest fixture resources, and optional `diagnostic_capture_selection` capture roles refuse explicitly with `operation_not_implemented`.

## Hardware and toolchain requirements

- **Hardware:** Linux x86-64 CPU with hardware SIMD acceleration (`Vector512<float>` or portable `Vector<float>`); no GPU or external native BLAS is required.
- **Toolchain pins:** .NET SDK `11.0.100` (`global.json`, `rollForward: disable`, `net11.0`, C# 15 without preview features), `System.Numerics.Tensors` `11.0.0` (`Directory.Packages.props`), and CSharpier `1.4.2` (pinned in `.config/dotnet-tools.json`).
- **Telemetry opt-outs:** Set `DOTNET_CLI_TELEMETRY_OPTOUT=1` (reported by `./kamerton doctor`), `DOTNET_SDK_VULNERABILITY_CHECK_DISABLE=true`, and `ORT_DISABLE_TELEMETRY=1` in your shell; `./kamerton` forwards those settings and forces `DOTNET_CLI_WORKLOAD_UPDATE_NOTIFY_DISABLE=true` and `DOTNET_SKIP_FIRST_TIME_EXPERIENCE=1` for every native child.
- **Stored answers:** Conformance and stored-answer tests read external reference fixtures through `KAMERTON_ANSWERS_ROOT` (documented in `tools/docs-site/content/install.md`). Missing or modified answers fail closed.

## Build, test, and reproduce

From the repository root:

```sh
./kamerton doctor --engine dotnet_optimized
./kamerton setup --engine dotnet_optimized
./kamerton build --engine dotnet_optimized
./kamerton test --engine dotnet_optimized
./kamerton check --family dotnet --comparison-ref main
```

## Prepared prediction workspace reuse

For repeated native inference, an existing `OptimizedExecution<BFloat16>` can
prepare a private workspace once and write into caller-owned output storage:

```csharp
using var prediction = execution.PreparePrediction(new WorkloadConfiguration(batchSize, null));
var output = new BFloat16[checked(batchSize * execution.ModelConfiguration.OutputWidth)];
var identity = BatchIdentity.Parse(inputIdentity);
prediction.PredictInto(inputBinding, identity, output);
```

Use the normal `Kamerton.Optimized.Runner.Executions`, `Kamerton.Contracts.Semantics`,
`Kamerton.Contracts.V1.Configuration` and `System.Numerics` namespaces. Input must
already use the selected storage dtype and the prepared batch/input shape. The
destination has exactly batch size times output width elements and must not overlap
input or parameter storage; it changes only after a complete successful forward.
Changing weights or replacing the execution's graph requires a new prepared owner.
Each prepared owner has separate scratch; calls and disposal serialize with the
execution. `Predict` returns an independent owning tensor.
Preparation and final owning outputs allocate. Prepared prediction and row scheduling
reuse buffers and work items to avoid per-call allocation. The allocation tests measure
only `GC.GetAllocatedBytesForCurrentThread` over 1,000 measured calls after warm-up.
Tests that dispatch onto the runtime `ThreadPool` allow a one-time 20,480-byte growth
allowance over the measured block because the thread pool work queue's growth step for
1,024 slots is 16,640 bytes (16 bytes per slot plus 256 bytes), so 20,480 bytes covers
one growth step while one 24-byte allocation per call over 1,000 calls (24,000 bytes)
still fails. Prediction tests cover the two-block,
two-row FP32/BF16 fixture and a four-block, width-64 FP32/BF16 fixture at batch 1 and
batch 16 (1,000 measured calls after 1,000 warm-up calls each), plus a two-block,
width-256 parallel non-projection FP32/BF16 fixture at batch 16 with four workers
(1,000 measured calls after 200 warm-up calls); the scheduler tests cover eight rows
with two or four partitions on the runtime `ThreadPool`, small-batch feature partitions
(`batchSize` 1 to 4), and an injected immediate scheduler (`queueWork`) that isolates
`PreparedRowExecution` from `ThreadPool` queue growth and asserts exact 0 bytes
allocated on the calling thread across 1,000 measured calls. These tests do not measure
worker-thread allocations or all network shapes, or establish that garbage collection
cannot occur. The runtime may allocate as its workers and queues grow. Workspace reuse
is not a speed or qualification guarantee.

## Threading and physical-core topology

Forward projections and matrix multiplies (including backward input gradients) partition
across rows using cache-blocked FP32 FMA panels in strictly ascending reduction order for
`batch >= 8` (or `leftRows >= 8`); for smaller batches (`batch < 8`), forward projections
keep the direct unblocked non-FMA path partitioned across output features whenever feature
width can feed every worker or exceeds the batch size (including `batchSize = 1..4`,
keeping four-row `Dot4` weight reuse), and matrix multiplies keep 2D `(rowTile, columnPair)`
partitioning for small-row and narrow-column shapes. Weight gradients partition over output
features using cache-blocked FP32 FMA panels for `batch >= 8` (direct streaming FMA when
`outputWidth == 1`, while `batch < 8` uses the direct unblocked non-FMA path)
and strictly ascending batch order (`0..batch-1`) per output element. Because `batch >= 8`
uses fused multiply-add while `batch < 8` uses separate multiply and add, the same input row
can round differently at batch 7 and batch 8. By default there is one worker
per physical core of the CPUs the process may use, read once at start from the Linux
CPU topology (`/proc/self/status` and `/sys/devices/system/cpu`), and never more than
`Environment.ProcessorCount`, so an affinity mask, a container CPU quota or
`DOTNET_PROCESSOR_COUNT` can lower the count but not raise it. Without that topology,
every allowed logical CPU gets a worker. The active worker count is recorded in every
capability probe (`|workers=<N>`) and snapshot producer identity (`dotnet_workers`).
Each output element keeps one owner and one ascending-K order of sums, so results do
not depend on the worker count.

## Known limitations and numerical boundaries

- **Project-owned BF16 conversion:** .NET's built-in `System.Numerics.BFloat16` preserves NaN payload bits and double-rounds when converting `double` via `float`; both `.NET` engines use a project-owned BF16 converter in `Kamerton.DataTypes`.
- **CPU-only and AdamW-only scope:** There is no GPU route and no Muon optimizer route in `dotnet_optimized`.
- **Training and owning-call allocations:** Workspace reuse applies to prepared prediction (`PreparePrediction` / `PredictInto`), `PreparedRowExecution` scheduling, and private `SimdGemmWorkspace` tile buffers and owner-keyed schedulers for blocked forward (`batch >= 8` prepared prediction and training), input-gradient, and weight-gradient GEMM. Owning `Predict`, cached `Forward`, `Backward`, and `TrainStep` calls still allocate fresh activation-cache, gradient, and snapshot buffers per step to preserve atomic rollback and cache ownership.

## Help wanted

- Broadening hardware SIMD testing to non-x86-64 architectures (such as ARM64 AdvSimd).
- Controlled measurements of .NET runtime settings (`TieredPGO`, Server GC, `QuickJitForLoops`) under repeatable benchmark plans.
- Pre-allocated scratch reuse across training backward and optimizer steps without weakening atomic rollback or generation-ownership invariants.
- Implementing the `inspect` and `diagnostic_capture` protocol routes.

See the [engine documentation guide](../../../tools/docs-site/content/engines.md). After building the local documentation,
this engine's page is `build/docs-site/engine-dotnet-optimized.html`.
