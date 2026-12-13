using System;
using System.Collections.Generic;
using System.Linq;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Engine;
using Kamerton.Educational.Engine.Parameter;
using Kamerton.Educational.Kernels;
using Kamerton.Educational.Optimizer;
using Kamerton.Educational.Runner.Executions;
using Kamerton.Educational.Runner.Training;
using Kamerton.Educational.Tests.TrainingState;
using Xunit;
using static Kamerton.Educational.Tests.Executions.EducationalExecutionTestContext;
using static Kamerton.Educational.Tests.TrainingState.TrainingStateCheckpointTestData;
using NonFiniteException = Kamerton.DataTypes.NonFiniteException;

namespace Kamerton.Educational.Tests.Executions;

/// <summary>
/// Trusted native gradient adoption only; process snapshot authentication is a separate prerequisite.
/// </summary>
public sealed class EducationalExecutionGradientAdoptionTests
{
    /// <summary>
    /// Two direct registry updates preserve every existing optimizer/state byte, including eligible q8 matrices.
    /// </summary>
    [Theory]
    [InlineData(false, false, Label = "fp32-adamw32")]
    [InlineData(true, false, Label = "bf16-adamw32")]
    [InlineData(false, true, Label = "fp32-q8")]
    [InlineData(true, true, Label = "bf16-q8")]
    public void ShouldMatchNativeStateApplicationWhenAdmittedGradientsAreApplied(bool bfloat16, bool hybrid)
    {
        // Given: Equal initialized lineages, with 4096-element q8-eligible block projections in the hybrid variant.
        ModelConfiguration model = hybrid ? new(2, 64, 64, 1, 2, true, 1.0E-6) : Model();
        EducationalExecution native = InitializedTraining(
            model,
            Execution(bfloat16),
            EducationalExecutionTestContext.Optimizer(hybrid)
        );
        EducationalExecution expected = InitializedTraining(
            model,
            Execution(bfloat16),
            EducationalExecutionTestContext.Optimizer(hybrid)
        );
        for (int update = 1; update <= 2; update++)
        {
            GradientRegistry gradients = GradientRegistry.Create(
                Owner(native).Snapshot.Parameters,
                Candidates(Owner(native).Snapshot.Parameters)
            );
            EducationalExecutionForwardResult cache = native.Forward(
                Workload(),
                Input(),
                "retained",
                Target(false),
                retainActivationCache: true
            );

            // When: The new runner entry applies trusted parameter gradients without constructing any backward result.
            EducationalExecutionSnapshot result = native.ApplyOptimizerOnlyGradients(gradients);
            _ = Owner(expected)
                .ApplyOptimizer(
                    gradients,
                    FreezeSelection.Create(OptimizerCohortLayout.Create(ParameterShapePlan.Create(model)), [])
                );

            // Then: Every complete checkpoint member agrees with native state application and the former cache is
            // stale.
            Assert.Equal((ulong)update, result.UpdateCount);
            RequireSameCheckpoint(Capture(Owner(expected)), Capture(Owner(native)));
            Assert.Throws<OperatorException>(() => native.Backward(Workload(), cache, Target(false), "retained"));
        }
    }

    /// <summary>
    /// Foreign generations and superseded gradients refuse before the state or current cache changes.
    /// </summary>
    [Theory]
    [InlineData(false, Label = "foreign-generation")]
    [InlineData(true, Label = "stale-generation")]
    public void ShouldPreserveStateAndCacheWhenGradientGenerationDoesNotMatch(bool stale)
    {
        // Given: A current cache and gradients from either another seed or a superseded generation.
        EducationalExecution native = Training();
        EducationalExecution source = stale
            ? native
            : InitializedTraining(Model(), Execution(false), EducationalExecutionTestContext.Optimizer(), 0x124UL);
        GradientRegistry gradients = GradientRegistry.Create(
            Owner(source).Snapshot.Parameters,
            Candidates(Owner(source).Snapshot.Parameters)
        );
        if (stale)
        {
            _ = native.ApplyOptimizerOnlyGradients(gradients);
        }

        EducationalTrainingSnapshot before = Owner(native).Snapshot;
        EducationalExecutionForwardResult cache = native.Forward(
            Workload(),
            Input(),
            "retained",
            Target(false),
            retainActivationCache: true
        );

        // When: The trusted-registry entry checks that the supplied generation is the owner's current one.
        OptimizerException error = Assert.Throws<OptimizerException>(() =>
            native.ApplyOptimizerOnlyGradients(gradients)
        );

        // Then: A generation refusal preserves the whole snapshot and leaves the current cache usable.
        Assert.Contains("generation", error.Message, StringComparison.Ordinal);
        Assert.Same(before, Owner(native).Snapshot);
        Assert.NotNull(native.Backward(Workload(), cache, Target(false), "retained"));
    }

    /// <summary>Malformed candidates never become the fully admitted registry accepted by the internal entry.</summary>
    [Theory]
    [InlineData("count", Label = "missing-gradient")]
    [InlineData("name", Label = "wrong-gradient-name")]
    [InlineData("shape", Label = "wrong-gradient-shape")]
    public void ShouldPreserveStateAndCacheWhenGradientInventoryCannotBeAdmitted(string mutation)
    {
        // Given: An incomplete or mismatched candidate list against the actual current parameter owner.
        EducationalExecution native = Training();
        EducationalTrainingSnapshot before = Owner(native).Snapshot;
        List<GradientRegistryCandidate> candidates = Candidates(before.Parameters);
        if (mutation == "count")
        {
            candidates.RemoveAt(candidates.Count - 1);
        }
        else
        {
            candidates[0] = new(
                mutation == "name" ? candidates[1].Name : candidates[0].Name,
                mutation == "shape" ? Values([0.25F], 1, 1) : candidates[0].Tensor
            );
        }

        EducationalExecutionForwardResult cache = native.Forward(
            Workload(),
            Input(),
            "retained",
            Target(false),
            retainActivationCache: true
        );

        // When: Existing registry admission precedes any native optimizer application.
        Assert.Throws<GradientRegistryException>(() =>
            native.ApplyOptimizerOnlyGradients(GradientRegistry.Create(before.Parameters, candidates))
        );

        // Then: No malformed inventory crosses the typed boundary or alters retained state/cache authority.
        Assert.Same(before, Owner(native).Snapshot);
        Assert.NotNull(native.Backward(Workload(), cache, Target(false), "retained"));
    }

    /// <summary>A finite master update that overflows BF16 storage must not be jointly adopted.</summary>
    [Fact]
    public void ShouldPreserveStateCacheAndGradientsWhenImportedUpdateComputeMaterializationFails()
    {
        // Given: The existing maximal-learning-rate discriminator, directly admitted constant gradients and a live
        // cache.
        OptimizerConfiguration optimizer = new(
            OptimizerVariant.AdamW32,
            float.MaxValue,
            0.0,
            0.0,
            1.0E-8,
            0.0,
            new OptimizerVariantPayload()
        );
        EducationalExecution native = InitializedTraining(Model(), Execution(true), optimizer);
        EducationalTrainingSnapshot before = Owner(native).Snapshot;
        GradientRegistry gradients = GradientRegistry.Create(before.Parameters, Candidates(before.Parameters));
        EducationalExecutionForwardResult cache = native.Forward(
            Workload(),
            Input(),
            "retained",
            Target(false),
            retainActivationCache: true
        );

        // When: The private FP32 candidate cannot materialize the next BF16 compute registry.
        Assert.Throws<NonFiniteException>(() => native.ApplyOptimizerOnlyGradients(gradients));

        // Then: The complete state and cache remain live; the same registry succeeds with every update cohort frozen.
        Assert.Same(before, Owner(native).Snapshot);
        Assert.NotNull(native.Backward(Workload(), cache, Target(false), "retained"));
        OptimizerCohortLayout layout = OptimizerCohortLayout.Create(ParameterShapePlan.Create(Model()));
        string[] frozen =
        [
            .. Enumerable
                .Range(0, checked((int)layout.CohortCount))
                .Select(index => index.ToString(System.Globalization.CultureInfo.InvariantCulture)),
        ];
        Assert.Equal(1UL, native.ApplyOptimizerOnlyGradients(gradients, frozen).UpdateCount);
    }

    /// <summary>Null registry and missing optimizer state are ordinary native admission failures.</summary>
    [Fact]
    public void ShouldRejectGradientAdoptionWhenTrainingStateOrRegistryIsAbsent()
    {
        // Given: A graph-only owner and a complete trusted gradient registry over its parameters.
        EducationalExecution graph = InitializedGraph(Model(), Execution(false));
        ParameterRegistry parameters = Parameters(graph.Snapshot);
        GradientRegistry gradients = GradientRegistry.Create(parameters, Candidates(parameters));

        // When: The internal entry receives null gradients or is asked to invent missing optimizer state.
        Assert.Throws<ArgumentNullException>(() => graph.ApplyOptimizerOnlyGradients(null!));
        Assert.Throws<InvalidOperationException>(() => graph.ApplyOptimizerOnlyGradients(gradients));

        // Then: No training state is synthesized and ordinary prediction remains usable.
        Assert.Null(graph.Snapshot.UpdateCount);
        Assert.NotNull(graph.Predict(PredictionWorkload(), Input(), "still-graph-only"));
    }

    private static List<GradientRegistryCandidate> Candidates(ParameterRegistry parameters)
    {
        List<GradientRegistryCandidate> candidates = [];
        for (int index = 0; index < parameters.Count; index++)
        {
            ParameterRegistryEntry parameter = parameters[index];
            float[] values = new float[checked((int)parameter.Tensor.Shape.ElementCount)];
            Array.Fill(values, 0.25F + index * 0.0625F);
            candidates.Add(
                new(parameter.Name, TensorView.AdmitContiguous(values, parameter.Tensor.Shape, ElementDType.Binary32))
            );
        }

        return candidates;
    }

    private static void RequireSameCheckpoint(
        TrainingStateCheckpointFixture expected,
        TrainingStateCheckpointFixture actual
    )
    {
        Assert.Equal(expected.ParameterBytes, actual.ParameterBytes);
        Assert.Equal(
            expected.OptimizerPayloads.DescriptorBytes.ToArray(),
            actual.OptimizerPayloads.DescriptorBytes.ToArray()
        );
        Assert.Equal(
            expected.OptimizerPayloads.StateTensorPackBytes.ToArray(),
            actual.OptimizerPayloads.StateTensorPackBytes.ToArray()
        );
        Assert.Equal(
            expected.OptimizerPayloads.NeuronResetGenerationLedgerBytes.ToArray(),
            actual.OptimizerPayloads.NeuronResetGenerationLedgerBytes.ToArray()
        );
        Assert.Equal(expected.Artifact.CompositeSha256, actual.Artifact.CompositeSha256);
        Assert.Equal(expected.Artifact.InitializationRecord, actual.Artifact.InitializationRecord);
    }
}
