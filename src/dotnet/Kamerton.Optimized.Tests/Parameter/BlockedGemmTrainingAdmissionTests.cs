using System;
using System.Collections.Generic;
using System.Numerics;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Optimized.Configuration;
using Kamerton.Optimized.Engine.Parameter;
using Kamerton.Optimized.Kernels;
using Kamerton.Optimized.Kernels.Simd;
using Kamerton.Optimized.Runner.Executions;
using Kamerton.Optimized.Runner.Initialization;
using Kamerton.Optimized.Runner.Training;
using Kamerton.Optimized.Tests.Executions;
using Xunit;

namespace Kamerton.Optimized.Tests.Parameter;

/// <summary>Verifies training admission charges retained GEMM workspace arrays at batch &gt;= 8.</summary>
public sealed class BlockedGemmTrainingAdmissionTests
{
    /// <summary>Training admission omits GEMM scratch below batch 8 and charges 512 KiB/worker at batch 8.</summary>
    [Fact]
    public void ShouldChargeRetainedGemmWorkspaceBytesWhenTrainingBatchReachesBlockedThreshold()
    {
        // Given: A BF16 training model whose width (16) exceeds batch 8 so dW expands workers beyond batch size.
        TrainingAdmissionFixture fixture = CreateWidthSixteenFixture();

        // When: Testing batch 7, workload-free optimizer admission, and batch 8 around the independent GEMM boundary.
        MaterializationAdmission.RequireTraining(fixture.Batch7Configuration, () =>
            new(fixture.BaseTrainingBytes, "TEST_ONLY:train-b7-exact")
        );
        MaterializationAdmission.RequireTraining(fixture.NoWorkloadConfiguration, () =>
            new(fixture.BaseTrainingBytes, "TEST_ONLY:train-nowork")
        );
        RequireCapacityRefusal(
            () =>
                MaterializationAdmission.RequireTraining(fixture.Batch7Configuration, () =>
                    new(fixture.BaseTrainingBytes - 1, "TEST_ONLY:train-b7-low")
                ),
            "Ordinary training",
            "TEST_ONLY:train-b7-low"
        );

        // Then: Batch 8 refuses base and boundary-1 limits, and admits at the exact GEMM-inclusive boundary.
        ulong batch8ExactLimit = checked(fixture.BaseTrainingBytes + fixture.IndependentGemmBytes);
        RequireCapacityRefusal(
            () =>
                MaterializationAdmission.RequireTraining(fixture.Batch8Configuration, () =>
                    new(fixture.BaseTrainingBytes, "TEST_ONLY:train-b8-base")
                ),
            "Ordinary training",
            "TEST_ONLY:train-b8-base"
        );
        RequireCapacityRefusal(
            () =>
                MaterializationAdmission.RequireTraining(fixture.Batch8Configuration, () =>
                    new(batch8ExactLimit - 1, "TEST_ONLY:train-b8-under")
                ),
            "Ordinary training",
            "TEST_ONLY:train-b8-under"
        );
        MaterializationAdmission.RequireTraining(fixture.Batch8Configuration, () =>
            new(batch8ExactLimit, "TEST_ONLY:train-b8-exact")
        );
    }

    /// <summary>
    /// A batch-7 training owner refuses a batch-8 step before mutation at the batch-7 limit and admits at the boundary.
    /// </summary>
    [Fact]
    public void ShouldEnforceGemmWorkspaceAdmissionWhenSameTrainingOwnerCrossesBatchSevenToEight()
    {
        // Given: A width-16 BF16 training owner admitted with batch 7 plus deterministic batch-7 and batch-8 tensors.
        TrainingAdmissionFixture fixture = CreateWidthSixteenFixture();
        OptimizedExecution<BFloat16> seedExecution = OptimizedExecutionTestContext.InitializedTraining<BFloat16>(
            fixture.Model,
            fixture.Execution,
            fixture.Optimizer,
            seed: 0x42UL
        );
        OptimizedTrainingSnapshot<BFloat16> initial = seedExecution.TrainingOwner.Snapshot;
        TensorViewBinding input7 = CreateDeterministicBatch(7, fixture.Model.InputWidth, 0.25F);
        TensorViewBinding target7 = CreateDeterministicBatch(7, fixture.Model.OutputWidth, -0.125F);
        TensorViewBinding input8 = CreateDeterministicBatch(8, fixture.Model.InputWidth, 0.5F);
        TensorViewBinding target8 = CreateDeterministicBatch(8, fixture.Model.OutputWidth, 0.125F);

        // When: The same batch-7 owner crosses to batch 8 under batch-7, boundary-1, and exact GEMM-inclusive limits.
        AssertSameOwnerRefusesBatchEightBeforeMutation(
            fixture,
            initial,
            fixture.BaseTrainingBytes,
            "TEST_ONLY:same-owner-b7-limit",
            input7,
            target7,
            input8,
            target8
        );
        AssertSameOwnerRefusesBatchEightBeforeMutation(
            fixture,
            initial,
            checked(fixture.BaseTrainingBytes + fixture.IndependentGemmBytes - 1),
            "TEST_ONLY:same-owner-b8-under",
            input7,
            target7,
            input8,
            target8
        );
        OptimizedExecution<BFloat16> exactOwner = CreateOwner(
            fixture.Batch7Configuration,
            initial,
            checked(fixture.BaseTrainingBytes + fixture.IndependentGemmBytes),
            "TEST_ONLY:same-owner-b8-exact"
        );
        _ = exactOwner.TrainStep(fixture.Batch7Workload, input7, target7, "same-owner-exact-b7-1");
        OptimizedTrainingSnapshot<BFloat16> afterBatch7 = exactOwner.TrainingOwner.Snapshot;
        Assert.Equal(1UL, exactOwner.Snapshot.UpdateCount);
        OptimizedExecutionStepResult<BFloat16> batch8Step = exactOwner.TrainStep(
            fixture.Batch8Workload,
            input8,
            target8,
            "same-owner-exact-b8-2"
        );

        // Then: At the corrected boundary, batch 8 advances state with finite loss while batch 7 remains runnable.
        Assert.True(float.IsFinite(batch8Step.Backward.Loss));
        Assert.Equal(2UL, exactOwner.Snapshot.UpdateCount);
        Assert.NotEqual(
            afterBatch7.Parameters.ParameterGenerationId,
            exactOwner.TrainingOwner.Snapshot.Parameters.ParameterGenerationId
        );
        OptimizedExecutionStepResult<BFloat16> batch7After = exactOwner.TrainStep(
            fixture.Batch7Workload,
            input7,
            target7,
            "same-owner-exact-b7-3"
        );
        Assert.True(float.IsFinite(batch7After.Backward.Loss));
        Assert.Equal(3UL, exactOwner.Snapshot.UpdateCount);
    }

    internal static void RequireCapacityRefusal(Action action, string role, string source)
    {
        MaterializationCapacityException error = Assert.Throws<MaterializationCapacityException>(action);
        Assert.Contains(role, error.Message, StringComparison.Ordinal);
        Assert.Contains(source, error.Message, StringComparison.Ordinal);
    }

    private static void AssertSameOwnerRefusesBatchEightBeforeMutation(
        TrainingAdmissionFixture fixture,
        OptimizedTrainingSnapshot<BFloat16> initial,
        ulong limitBytes,
        string source,
        TensorViewBinding input7,
        TensorViewBinding target7,
        TensorViewBinding input8,
        TensorViewBinding target8
    )
    {
        OptimizedExecution<BFloat16> owner = CreateOwner(fixture.Batch7Configuration, initial, limitBytes, source);
        _ = owner.TrainStep(fixture.Batch7Workload, input7, target7, source + "-b7-1");
        OptimizedTrainingSnapshot<BFloat16> beforeRefusal = owner.TrainingOwner.Snapshot;
        Dictionary<string, float[]> savedParameters = ClonePrimaryValues(beforeRefusal.Parameters);
        Assert.Equal(1UL, owner.Snapshot.UpdateCount);

        RequireCapacityRefusal(
            () => _ = owner.TrainStep(fixture.Batch8Workload, input8, target8, source + "-b8-refused"),
            "Ordinary training",
            source
        );

        Assert.Same(beforeRefusal, owner.TrainingOwner.Snapshot);
        Assert.Equal(1UL, owner.Snapshot.UpdateCount);
        AssertPrimaryValuesEqual(savedParameters, owner.TrainingOwner.Snapshot.Parameters);

        OptimizedExecutionStepResult<BFloat16> followUp = owner.TrainStep(
            fixture.Batch7Workload,
            input7,
            target7,
            source + "-b7-2"
        );
        Assert.True(float.IsFinite(followUp.Backward.Loss));
        Assert.Equal(2UL, owner.Snapshot.UpdateCount);
    }

    private static OptimizedExecution<BFloat16> CreateOwner(
        ConfigurationRecord configuration,
        OptimizedTrainingSnapshot<BFloat16> initial,
        ulong limitBytes,
        string source
    )
    {
        return new OptimizedExecution<BFloat16>(
            configuration,
            initial.Parameters,
            initial.InitializationRecord,
            initial.OptimizerState,
            initial.GenerationLedger,
            () => new(limitBytes, source)
        );
    }

    private static TrainingAdmissionFixture CreateWidthSixteenFixture()
    {
        ModelConfiguration model = new(4, 16, 16, 1, 1, false, 1.0E-6);
        OptimizerConfiguration optimizer = new(OptimizerVariant.AdamW32, 0.01, 0.9, 0.999, 1.0E-8, 0.1, new());
        ExecutionConfiguration execution = OptimizedExecutionTestContext.Execution<BFloat16>();
        WorkloadConfiguration batch7Workload = new(7, LossIdentity.MeanSquaredError);
        WorkloadConfiguration batch8Workload = new(8, LossIdentity.MeanSquaredError);
        ConfigurationRecord batch7 = ConfigurationRecord.Create(model, batch7Workload, optimizer, execution);
        ConfigurationRecord batch8 = ConfigurationRecord.Create(model, batch8Workload, optimizer, execution);
        ConfigurationRecord noWorkload = ConfigurationRecord.Create(model, null, optimizer, execution);

        ParameterShapePlan plan = ParameterShapePlan.Create(model);
        ulong primary = checked(ParameterMaterializationBudget.KnownParameterScalars(model) * sizeof(float));
        ulong moments = OptimizerStateResourceBudget
            .Derive(plan, OptimizerVariant.AdamW32)
            .MaximumTotalPayloadByteCount;
        ulong baseTrainingBytes = checked(
            (3UL * primary) + (primary / 2UL) + ((ulong)plan.Count * 3UL * (ulong)IntPtr.Size) + (2UL * moments)
        );
        int trainingWorkers = ParallelRowExecution.EffectiveDegree(16, maximumDegree: 0);
        ulong independentGemmBytes = checked(
            (ulong)trainingWorkers
            * (
                (ulong)(SimdGemmTileSizes.Mc * SimdGemmTileSizes.Kc)
                + (ulong)(SimdGemmTileSizes.Kc * SimdGemmTileSizes.Nc)
                + (ulong)(SimdGemmTileSizes.Mc * SimdGemmTileSizes.Nc)
            )
            * sizeof(float)
        );
        Assert.Equal(checked((ulong)trainingWorkers * 524_288UL), independentGemmBytes);

        return new TrainingAdmissionFixture(
            model,
            optimizer,
            execution,
            batch7Workload,
            batch8Workload,
            batch7,
            batch8,
            noWorkload,
            baseTrainingBytes,
            independentGemmBytes
        );
    }

    private static TensorViewBinding CreateDeterministicBatch(int batchSize, int width, float bias)
    {
        float[] values = new float[checked(batchSize * width)];
        for (int index = 0; index < values.Length; index++)
        {
            values[index] = bias + ((index % 7) - 3) * 0.0625F;
        }

        return OptimizedExecutionTestContext.View<BFloat16>(values, (ulong)batchSize, (ulong)width);
    }

    private static Dictionary<string, float[]> ClonePrimaryValues(OptimizedParameterRegistry parameters)
    {
        Dictionary<string, float[]> copies = [with(StringComparer.Ordinal)];
        for (int index = 0; index < parameters.Count; index++)
        {
            OptimizedParameterEntry entry = parameters[index];
            copies.Add(
                entry.Name.CanonicalName,
                entry.Tensor.BindDirectBinary32("Primary parameter").BorrowMemory().Span.ToArray()
            );
        }

        return copies;
    }

    private static void AssertPrimaryValuesEqual(
        Dictionary<string, float[]> expected,
        OptimizedParameterRegistry actual
    )
    {
        Assert.Equal(expected.Count, actual.Count);
        for (int index = 0; index < actual.Count; index++)
        {
            OptimizedParameterEntry entry = actual[index];
            Assert.Equal(
                expected[entry.Name.CanonicalName],
                entry.Tensor.BindDirectBinary32("Primary parameter").BorrowMemory().Span.ToArray()
            );
        }
    }

    private sealed record TrainingAdmissionFixture(
        ModelConfiguration Model,
        OptimizerConfiguration Optimizer,
        ExecutionConfiguration Execution,
        WorkloadConfiguration Batch7Workload,
        WorkloadConfiguration Batch8Workload,
        ConfigurationRecord Batch7Configuration,
        ConfigurationRecord Batch8Configuration,
        ConfigurationRecord NoWorkloadConfiguration,
        ulong BaseTrainingBytes,
        ulong IndependentGemmBytes
    );
}
