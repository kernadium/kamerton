using System;
using System.Collections.Generic;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Engine;
using Kamerton.Educational.Engine.Graph;
using Kamerton.Educational.Engine.Parameter;
using Kamerton.Educational.Kernels;
using Kamerton.Educational.Runner.Executions;
using Kamerton.Educational.Runner.Optimizer;
using Kamerton.Educational.Runner.Training;
using Kamerton.Educational.Tests.Optimizer;
using Kamerton.Educational.Tests.Tensor.View;
using Xunit;
using static Kamerton.Educational.Tests.Executions.EducationalExecutionTestContext;
using NonFiniteException = Kamerton.DataTypes.NonFiniteException;

namespace Kamerton.Educational.Tests.Executions;

/// <summary>
/// Native training uses the existing graph and atomic optimizer owner, with retained immutable generations.
/// </summary>
public sealed class EducationalExecutionTrainingTests
{
    /// <summary>
    /// Compares two native steps with the preexisting individually composed graph and optimizer operations.
    /// </summary>
    [Theory]
    [InlineData(false, false, false, Label = "fp32-mse-adamw32")]
    [InlineData(false, true, false, Label = "fp32-ce-adamw32")]
    [InlineData(true, false, false, Label = "bf16-mse-adamw32")]
    [InlineData(true, true, false, Label = "bf16-ce-adamw32")]
    [InlineData(false, false, true, Label = "fp32-mse-hybrid-fallback")]
    [InlineData(false, true, true, Label = "fp32-ce-hybrid-fallback")]
    [InlineData(true, false, true, Label = "bf16-mse-hybrid-fallback")]
    [InlineData(true, true, true, Label = "bf16-ce-hybrid-fallback")]
    public void ShouldMatchSeparateCompositionWhenNativeTrainingAdvancesTwice(
        bool bfloat16,
        bool crossEntropy,
        bool hybrid
    )
    {
        // Given: Native state and separately composed reference state with identical initial tensors.
        EducationalExecution native = Training(bfloat16, hybrid: hybrid);
        EducationalExecutionSnapshot retained = native.Snapshot;
        float[] retainedValues = retained.Parameters["input_projection.weight"].GetReadOnlyStorage<float>().ToArray();
        AdmittedConfiguration configuration = EducationalExecutionTestContext.Configuration(
            native.ModelConfiguration,
            EducationalExecutionTestContext.Optimizer(hybrid),
            bfloat16
        );
        EducationalTrainingState reference = State(configuration, Parameters(retained));
        EducationalExecutionForwardResult stale = native.Forward(
            Workload(crossEntropy),
            Input(),
            "old-generation",
            Target(crossEntropy),
            retainActivationCache: true
        );

        // When: Two complete steps execute through both compositions.
        for (int stepIndex = 0; stepIndex < 2; stepIndex++)
        {
            VerifyStep(native, reference, configuration, bfloat16, crossEntropy);
        }

        // Then: Original values stay immutable, current buffers are exposed without copies, and old authority is stale.
        Assert.Equal(2UL, native.Snapshot.UpdateCount);
        Assert.Equal(0UL, retained.UpdateCount);
        Assert.Equal(
            retainedValues,
            retained.Parameters["input_projection.weight"].GetReadOnlyStorage<float>().ToArray()
        );
        Assert.NotEqual(retained.ParameterGenerationId, native.Snapshot.ParameterGenerationId);
        Assert.Throws<OperatorException>(() =>
            native.Backward(Workload(crossEntropy), stale, Target(crossEntropy), "old-generation")
        );
        Assert.Throws<NotSupportedException>(() => ((IDictionary<string, TensorView>)retained.Parameters).Clear());
    }

    /// <summary>
    /// Proves a failed graph does not mutate either side of a training generation or a prior native cache.
    /// </summary>
    [Theory]
    [InlineData(false, Label = "fp32-graph-failure")]
    [InlineData(true, Label = "bf16-graph-failure")]
    public void ShouldPreserveTrainingStateWhenLossEvaluationOverflows(bool bfloat16)
    {
        // Given: Matching pristine native lineages and a valid public cache retained by the tested owner.
        EducationalExecution native = Training(bfloat16);
        EducationalExecution control = Training(bfloat16);
        EducationalExecutionSnapshot before = native.Snapshot;
        EducationalExecutionForwardResult retained = native.Forward(
            Workload(false),
            Input(),
            "retained",
            Target(false),
            retainActivationCache: true
        );

        // When: A private training backward overflows its loss, then an ordinary step is run on both owners.
        Assert.Throws<NonFiniteException>(() =>
            native.TrainStep(Workload(false), Input(), Values([1.0E20F, 1.0E20F], 1, 2), "failed")
        );
        Assert.Equal(before.ParameterGenerationId, native.Snapshot.ParameterGenerationId);
        Assert.Equal(0UL, native.Snapshot.UpdateCount);
        Assert.Same(
            before.Parameters["input_projection.weight"],
            native.Snapshot.Parameters["input_projection.weight"]
        );
        Assert.NotNull(native.Backward(Workload(false), retained, Target(false), "retained"));
        EducationalExecutionStepResult actual = native.TrainStep(Workload(false), Input(), Target(false), "recovered");
        EducationalExecutionStepResult expected = control.TrainStep(
            Workload(false),
            Input(),
            Target(false),
            "recovered"
        );

        // Then: Recovery yields the exact control generation, including optimizer-dependent parameter values.
        Assert.Equal(expected.Snapshot.ParameterGenerationId, actual.Snapshot.ParameterGenerationId);
        Assert.Equal(expected.Snapshot.UpdateCount, actual.Snapshot.UpdateCount);
        foreach ((string name, TensorView tensor) in expected.Snapshot.Parameters)
        {
            TensorBitAssertions.Equal(tensor, actual.Snapshot.Parameters[name]);
        }
    }

    /// <summary>
    /// Exercises failure after a finite optimizer candidate exists but before BF16 compute storage is ready.
    /// </summary>
    [Fact]
    public void ShouldPreserveCompleteSnapshotWhenNextComputeMaterializationOverflows()
    {
        // Given: Zero input leaves only output bias with nonzero gradient; its AdamW step becomes finite
        // float.MaxValue.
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
        EducationalExecutionSnapshot beforeNative = native.Snapshot;
        AdmittedConfiguration configuration = EducationalExecutionTestContext.Configuration(Model(), optimizer, true);
        EducationalTrainingState state = State(configuration, Parameters(beforeNative));
        EducationalTrainingSnapshot before = state.Snapshot;
        ComputeParameterRegistry compute = ComputeParameterRegistry.Create(
            Model(),
            before.Parameters,
            Profile(true),
            new Model(Model(), Profile(true).Profile)
        );
        TensorView input = Values([0.0F, 0.0F], 1, 2);
        TensorView target = Values([1.0F, 1.0F], 1, 2);
        AssertFiniteMasterUpdate(configuration, beforeNative, input, target);

        // When: Both the native call and direct training owner attempt an update not representable as finite BF16.
        NonFiniteException nativeError = Assert.Throws<NonFiniteException>(() =>
            native.TrainStep(Workload(false), input, target, "bf16-overflow")
        );
        NonFiniteException stateError = Assert.Throws<NonFiniteException>(() =>
            state.TrainStep(
                Workload(),
                compute,
                input,
                target,
                "bf16-overflow",
                Profile(true),
                OptimizerStepTestData.EmptyFreeze(ParameterShapePlan.Create(Model()))
            )
        );

        // Then: Neither model nor optimizer/ledger state is adopted; the failure came from the final conversion.
        Assert.Equal("Dtype-conversion result must be finite.", nativeError.Message);
        Assert.Equal(nativeError.Message, stateError.Message);
        Assert.Same(before, state.Snapshot);
        Assert.Equal(beforeNative.ParameterGenerationId, native.Snapshot.ParameterGenerationId);
        Assert.Equal(0UL, native.Snapshot.UpdateCount);
        Assert.Same(
            beforeNative.Parameters["output_projection.bias"],
            native.Snapshot.Parameters["output_projection.bias"]
        );
    }

    /// <summary>
    /// Control: the same update on FP32 master parameters is finite, so only the BF16 conversion overflows.
    /// </summary>
    private static void AssertFiniteMasterUpdate(
        AdmittedConfiguration configuration,
        EducationalExecutionSnapshot beforeNative,
        TensorView input,
        TensorView target
    )
    {
        EducationalTrainingState control = State(configuration, Parameters(beforeNative));
        ComputeParameterRegistry controlCompute = ComputeParameterRegistry.Create(
            Model(),
            control.Snapshot.Parameters,
            Profile(true),
            new Model(Model(), Profile(true).Profile)
        );
        GraphForwardResult forward = GraphForward.Execute(
            Model(),
            Workload(false),
            controlCompute,
            input,
            "finite-master",
            Profile(true)
        );
        GraphBackwardResult backward = GraphBackward.Execute(
            Model(),
            Workload(false),
            control.Snapshot.Parameters,
            controlCompute,
            forward.ActivationCache,
            target,
            "finite-master",
            Profile(true)
        );
        EducationalTrainingSnapshot finite = control.ApplyOptimizer(
            backward.GradientRegistry,
            OptimizerStepTestData.EmptyFreeze(ParameterShapePlan.Create(Model()))
        );
        Assert.Equal(
            float.MaxValue,
            finite.Parameters.GetTensor(new ParameterName("output_projection.bias")).GetReadOnlyStorage<float>()[0]
        );
    }

    /// <summary>Checks request-local freeze admission before graph work or generation adoption.</summary>
    [Fact]
    public void ShouldPreserveGenerationWhenFreezeSelectionIsInvalid()
    {
        // Given: A live owner and matching public backward authority.
        EducationalExecution native = Training();
        EducationalExecutionSnapshot before = native.Snapshot;
        EducationalExecutionForwardResult forward = native.Forward(
            Workload(false),
            Input(),
            "retained",
            Target(false),
            retainActivationCache: true
        );

        // When: Duplicate cohort ordinals fail the existing exact freeze-selection admission.
        Assert.Throws<OptimizerException>(() =>
            native.TrainStep(Workload(false), Input(), Target(false), "invalid", ["1", "1"])
        );

        // Then: Parameters and optimizer age remain unchanged, and the previous public cache still works.
        Assert.Equal(before.ParameterGenerationId, native.Snapshot.ParameterGenerationId);
        Assert.Equal(0UL, native.Snapshot.UpdateCount);
        Assert.NotNull(native.Backward(Workload(false), forward, Target(false), "retained"));
    }

    private static void VerifyStep(
        EducationalExecution native,
        EducationalTrainingState reference,
        AdmittedConfiguration configuration,
        bool bfloat16,
        bool crossEntropy
    )
    {
        EducationalTrainingSnapshot source = reference.Snapshot;
        ComputeParameterRegistry compute = ComputeParameterRegistry.Create(
            configuration.ModelConfiguration,
            source.Parameters,
            Profile(bfloat16),
            new Model(configuration.ModelConfiguration, Profile(bfloat16).Profile)
        );
        GraphForwardResult forward = GraphForward.Execute(
            configuration.ModelConfiguration,
            Workload(crossEntropy),
            compute,
            Input(),
            "composition",
            Profile(bfloat16)
        );
        GraphBackwardResult backward = GraphBackward.Execute(
            configuration.ModelConfiguration,
            Workload(crossEntropy),
            source.Parameters,
            compute,
            forward.ActivationCache,
            Target(crossEntropy),
            "composition",
            Profile(bfloat16)
        );
        EducationalTrainingSnapshot expected = reference.ApplyOptimizer(
            backward.GradientRegistry,
            OptimizerStepTestData.EmptyFreeze(ParameterShapePlan.Create(configuration.ModelConfiguration)),
            reference.CreatePhase(
                Workload(crossEntropy),
                OptimizerPhaseIdentity.CaptureSource("input", Input()),
                Target(crossEntropy)
            )
        );
        EducationalExecutionStepResult actual = native.TrainStep(
            Workload(crossEntropy),
            Input(),
            Target(crossEntropy),
            "composition"
        );
        TensorBitAssertions.Equal(forward.Output, actual.Output);
        TensorBitAssertions.Equal(backward.InputGradient, actual.Backward.InputGradient);
        Assert.Equal(backward.Loss.GetReadOnlyStorage<float>()[0], actual.Backward.Loss);
        Assert.Equal(expected.Parameters.ParameterGenerationId, actual.Snapshot.ParameterGenerationId);
        Assert.Equal(expected.OptimizerState.CohortAges.UpdateCount, actual.Snapshot.UpdateCount);
        foreach (ParameterRegistryEntry parameter in expected.Parameters)
        {
            TensorBitAssertions.Equal(parameter.Tensor, actual.Snapshot.Parameters[parameter.Name.CanonicalName]);
            Assert.Same(
                actual.Snapshot.Parameters[parameter.Name.CanonicalName],
                native.Snapshot.Parameters[parameter.Name.CanonicalName]
            );
        }
    }
}
