using System;
using System.Collections.Generic;
using System.Linq;
using System.Numerics;
using Kamerton.Contracts.Semantics;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Runner.Executions;
using Kamerton.Educational.Runner.Snapshot;
using Kamerton.Educational.Tests.Tensor.View;
using Xunit;
using static Kamerton.Educational.Tests.Executions.EducationalExecutionTestContext;
using NonFiniteException = Kamerton.DataTypes.NonFiniteException;

namespace Kamerton.Educational.Tests.Executions;

/// <summary>Caller parameters enter the existing native owner through complete independent FP32 capture.</summary>
public sealed class EducationalExecutionParameterTests
{
    /// <summary>Public graph creation and persisted training restart compile without friend access.</summary>
    [Theory]
    [InlineData(false, false, Label = "fp32-mse-reload")]
    [InlineData(false, true, Label = "fp32-ce-reload")]
    [InlineData(true, false, Label = "bf16-mse-reload")]
    [InlineData(true, true, Label = "bf16-ce-reload")]
    public void ShouldReloadPrimariesAndResumeTrainingWhenAnExternalConsumerCreatesOwners(
        bool bfloat16,
        bool crossEntropy
    )
    {
        // Given: The non-friend consumer trains once and passes its complete snapshot to both creation factories.
        (EducationalExecution graph, EducationalExecution training, EducationalExecutionSnapshot source) =
            EducationalExecutionPublicConsumer.Reload(bfloat16, crossEntropy);
        TensorView retained = source.Parameters["input_projection.weight"];
        float[] retainedValues = retained.GetReadOnlyStorage<float>().ToArray();

        // When: Both new owners predict, and the resumed training owner performs its next update.
        TensorView expected = graph.Predict(PredictionWorkload(), Input(), "reloaded-graph");
        TensorView actual = training.Predict(PredictionWorkload(), Input(), "reloaded-training");
        Assert.NotEqual(source.ParameterGenerationId, graph.Snapshot.ParameterGenerationId);
        Assert.Equal(
            SnapshotParameterIdentity.Create(Model(), source.Parameters).FingerprintSha256,
            graph.Snapshot.ParameterGenerationId.Value
        );
        Assert.Equal(source.ParameterGenerationId, training.Snapshot.ParameterGenerationId);
        Assert.Null(graph.Snapshot.UpdateCount);
        Assert.Equal(1UL, source.UpdateCount);
        Assert.Equal(1UL, training.Snapshot.UpdateCount);
        EducationalExecutionStepResult step = training.TrainStep(
            Workload(crossEntropy),
            Input(),
            Target(crossEntropy),
            "fresh-step"
        );

        // Then: Predictions agree exactly, resumed optimizer age advances to two, and retained source values remain
        // intact.
        TensorBitAssertions.Equal(expected, actual);
        Assert.Equal(2UL, step.Snapshot.UpdateCount);
        Assert.Equal(retainedValues, retained.GetReadOnlyStorage<float>().ToArray());
        foreach ((string name, TensorView tensor) in source.Parameters)
        {
            TensorBitAssertions.Equal(tensor, graph.Snapshot.Parameters[name]);
            Assert.NotSame(tensor.GetStorageArray<float>(), graph.Snapshot.Parameters[name].GetStorageArray<float>());
        }
    }

    /// <summary>
    /// Complete captures preserve custom scale, bias and signed-zero bytes without any seed in the model identity.
    /// </summary>
    [Theory]
    [InlineData(false, Label = "fp32-supplied-values")]
    [InlineData(true, Label = "bf16-supplied-values")]
    public void ShouldPreserveAllSuppliedBitsWhenValuesDifferFromInitializationDefaults(bool bfloat16)
    {
        // Given: Complete primaries with deliberately nondefault block/final scales and bias, including negative zero.
        Dictionary<string, TensorView> parameters = Primaries();
        parameters["blocks.00000000.normalization_scale"] = Values([0.5F, -1.0F, 1.5F], 3);
        parameters["final_normalization.normalization_scale"] = Values([2.0F, 3.0F, 4.0F], 3);
        parameters["output_projection.bias"] = Values([BitConverter.UInt32BitsToSingle(0x8000_0000U), 0.375F], 2);

        // When: Factories receive these values under the same shape-only model.
        EducationalExecution first = EducationalExecution.CreateGraph(Model(), Execution(bfloat16), parameters);
        EducationalExecution second = EducationalExecution.CreateGraph(Model(), Execution(bfloat16), parameters);

        // Then: No initialization defaults or seed-dependent values replace any caller bits.
        Assert.Equal(first.Snapshot.ParameterGenerationId, second.Snapshot.ParameterGenerationId);
        TensorBitAssertions.Equal(
            first.Predict(PredictionWorkload(), Input(), "first-seed"),
            second.Predict(PredictionWorkload(), Input(), "second-seed")
        );
        Assert.Equal(
            0x8000_0000U,
            BitConverter.SingleToUInt32Bits(first.Snapshot.Parameters["output_projection.bias"].ReadValue<float>([0]))
        );
        foreach ((string name, TensorView tensor) in parameters)
        {
            TensorBitAssertions.Equal(tensor, first.Snapshot.Parameters[name]);
        }
    }

    /// <summary>
    /// Copies survive caller dictionary and backing-array mutation, including after a later optimizer update.
    /// </summary>
    [Theory]
    [InlineData(false, Label = "fp32-independent-capture")]
    [InlineData(true, Label = "bf16-independent-capture")]
    public void ShouldRetainIndependentStorageWhenCallerParametersChangeAfterCreation(bool bfloat16)
    {
        // Given: Both factories capture a caller dictionary whose backing arrays are exposed only by this friend
        // fixture.
        Dictionary<string, TensorView> parameters = Primaries();
        EducationalExecution graph = EducationalExecution.CreateGraph(Model(), Execution(bfloat16), parameters);
        EducationalExecution training = ResumedTraining(
            Model(),
            bfloat16,
            EducationalExecutionTestContext.Optimizer(),
            parameters
        );
        EducationalExecutionSnapshot retained = training.Snapshot;
        TensorView prediction = graph.Predict(PredictionWorkload(), Input(), "before-mutation");
        float[] retainedValues = retained.Parameters["input_projection.weight"].GetReadOnlyStorage<float>().ToArray();

        // When: The source arrays become NaN, the supplied collection is cleared, and training advances successfully.
        foreach ((string name, TensorView tensor) in parameters)
        {
            Assert.NotSame(tensor.GetStorageArray<float>(), retained.Parameters[name].GetStorageArray<float>());
            Array.Fill(tensor.GetStorageArray<float>(), float.NaN);
        }

        parameters.Clear();
        EducationalExecutionStepResult step = training.TrainStep(
            Workload(false),
            Input(),
            Target(false),
            "after-mutation"
        );

        // Then: Both owners and the retained pre-update snapshot are independent of all mutated caller storage.
        TensorBitAssertions.Equal(prediction, graph.Predict(PredictionWorkload(), Input(), "after-mutation"));
        TensorBitAssertions.Equal(prediction, step.Output);
        Assert.Equal(1UL, step.Snapshot.UpdateCount);
        Assert.Equal(
            retainedValues,
            retained.Parameters["input_projection.weight"].GetReadOnlyStorage<float>().ToArray()
        );
    }

    /// <summary>
    /// Admission reads supplied keys under ordinal equality, never through caller-provided comparer semantics.
    /// </summary>
    [Fact]
    public void ShouldAcceptOnlyCanonicalKeysWhenCallerDictionaryIgnoresCase()
    {
        // Given: A case-insensitive collection containing exact canonical keys and its uppercase-alias counterpart.
        Dictionary<string, TensorView> canonical = new(Primaries(), StringComparer.OrdinalIgnoreCase);
        Dictionary<string, TensorView> aliases = canonical.ToDictionary(
            entry => entry.Key.ToUpperInvariant(),
            entry => entry.Value,
            StringComparer.OrdinalIgnoreCase
        );

        // When: Both collections are supplied through the public graph factory.
        EducationalExecution accepted = EducationalExecution.CreateGraph(Model(), Execution(false), canonical);
        ArgumentException error = Assert.ThrowsAny<ArgumentException>(() =>
            EducationalExecution.CreateGraph(Model(), Execution(false), aliases)
        );

        // Then: Exact spelling succeeds, but aliases fail even though the caller's own lookup would resolve them.
        Assert.Equal(canonical.Count, accepted.Snapshot.Parameters.Count);
        Assert.Contains("omitted", error.Message, StringComparison.Ordinal);
    }

    /// <summary>Every malformed complete-registry boundary refuses before an execution owner is returned.</summary>
    [Theory]
    [InlineData("missing", Label = "missing-parameter")]
    [InlineData("extra", Label = "extra-parameter")]
    [InlineData("null", Label = "null-parameter")]
    [InlineData("shape", Label = "wrong-shape")]
    [InlineData("bf16", Label = "bf16-primary")]
    [InlineData("fp64", Label = "fp64-primary")]
    [InlineData("nan", Label = "nonfinite-nan")]
    [InlineData("infinity", Label = "nonfinite-infinity")]
    public void ShouldRefuseInvalidPrimariesWhenEitherCreationFactoryAdmits(string defect)
    {
        // Given: Exactly one coverage, shape, dtype, nullability or finite-value defect in the complete primary set.
        Dictionary<string, TensorView> parameters = Primaries();
        ChangeParameter(parameters, defect);

        // When: Graph-only and persisted-restart fixtures attempt the same complete registry admission.
        Exception? graphError = Record.Exception(() =>
            EducationalExecution.CreateGraph(Model(), Execution(false), parameters)
        );
        Exception? trainingError = Record.Exception(() =>
            ResumedTraining(Model(), true, EducationalExecutionTestContext.Optimizer(), parameters)
        );

        // Then: Both refuse through the existing argument-error hierarchy instead of publishing a partial owner.
        Assert.IsAssignableFrom<ArgumentException>(graphError);
        Assert.IsAssignableFrom<ArgumentException>(trainingError);
    }

    /// <summary>FP32-finite caller values must also fit the selected persistent BF16 compute representation.</summary>
    [Fact]
    public void ShouldRefuseBeforeReturningAnOwnerWhenCapturedParametersOverflowBFloat16()
    {
        // Given: Complete FP32 primaries whose output bias is finite but overflows the selected BF16 store.
        Dictionary<string, TensorView> parameters = Primaries();
        parameters["output_projection.bias"] = Values([float.MaxValue, 0.0F], 2);

        // When: FP32 capture succeeds, while BF16 graph and training materialization reject the same primaries.
        EducationalExecution fp32 = EducationalExecution.CreateGraph(Model(), Execution(false), parameters);
        Assert.Throws<NonFiniteException>(() => EducationalExecution.CreateGraph(Model(), Execution(true), parameters));
        Assert.Throws<NonFiniteException>(() =>
            ResumedTraining(Model(), true, EducationalExecutionTestContext.Optimizer(), parameters)
        );

        // Then: The caller's original finite FP32 value is preserved, without partial conversion or mutation.
        TensorBitAssertions.Equal(
            parameters["output_projection.bias"],
            fp32.Snapshot.Parameters["output_projection.bias"]
        );
        Assert.Equal(float.MaxValue, parameters["output_projection.bias"].ReadValue<float>([0]));
    }

    /// <summary>
    /// Existing logical tensor access copies matrix and vector views rather than unrelated allocation padding.
    /// </summary>
    [Fact]
    public void ShouldCaptureLogicalValuesWhenCallerParametersUseStridedViews()
    {
        // Given: Valid noncontiguous matrix and scale views whose padding is deliberately nonfinite.
        Dictionary<string, TensorView> parameters = Primaries();
        TensorView matrixStorage = Values(
            [float.NaN, 1, float.NaN, 2, float.NaN, 3, float.NaN, 4, float.NaN, 5, float.NaN, 6],
            12
        );
        TensorView vectorStorage = Values([float.NaN, 2, float.NaN, 3, float.NaN, 4], 6);
        parameters["input_projection.weight"] = matrixStorage.CreateView(
            new TensorViewDescriptor(
                new TensorShape([3, 2]),
                [4, 2],
                1,
                12,
                matrixStorage.Descriptor.StorageIdentity,
                [0, 1],
                new NormalizedLayoutTransform([0, 1], [4, 2]),
                ElementDType.Binary32
            )
        );
        parameters["final_normalization.normalization_scale"] = vectorStorage.CreateView(
            new TensorViewDescriptor(
                new TensorShape([3]),
                [2],
                1,
                6,
                vectorStorage.Descriptor.StorageIdentity,
                [0],
                new NormalizedLayoutTransform([0], [2]),
                ElementDType.Binary32
            )
        );

        // When: Complete admission captures exactly the logical values into owned contiguous primary tensors.
        EducationalExecution native = EducationalExecution.CreateGraph(Model(), Execution(false), parameters);

        // Then: Nonfinite padding is not a logical parameter, and both ranks are captured with exact planned order.
        TensorBitAssertions.Equal(
            Values([1, 2, 3, 4, 5, 6], 3, 2),
            native.Snapshot.Parameters["input_projection.weight"]
        );
        TensorBitAssertions.Equal(
            Values([2, 3, 4], 3),
            native.Snapshot.Parameters["final_normalization.normalization_scale"]
        );
    }

    private static Dictionary<string, TensorView> Primaries()
    {
        return new Dictionary<string, TensorView>(
            InitializedGraph(Model(), Execution(false)).Snapshot.Parameters,
            StringComparer.Ordinal
        );
    }

    private static void ChangeParameter(Dictionary<string, TensorView> parameters, string defect)
    {
        const string BiasName = "output_projection.bias";
        if (defect == "missing")
        {
            _ = parameters.Remove(BiasName);
        }
        else if (defect == "extra")
        {
            parameters.Add("extra.weight", Values([0.0F], 1));
        }
        else
        {
            parameters[BiasName] = defect switch
            {
                "null" => null!,
                "shape" => Values([0.0F], 1),
                "bf16" => TensorView.CopyFrom<BFloat16>(
                    [(BFloat16)0.0F, (BFloat16)0.0F],
                    new TensorShape([2]),
                    ElementDType.BFloat16
                ),
                "fp64" => TensorView.CopyFrom<double>([0.0, 0.0], new TensorShape([2]), ElementDType.Binary64),
                "nan" => Values([float.NaN, 0.0F], 2),
                _ => Values([float.PositiveInfinity, 0.0F], 2),
            };
        }
    }
}
