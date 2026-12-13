using System;
using System.Numerics;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Kernels;
using Kamerton.Educational.Runner.Executions;
using Xunit;
using static Kamerton.Educational.Tests.Executions.EducationalExecutionTestContext;

namespace Kamerton.Educational.Tests.Executions;

/// <summary>Proves public ownership, layout, exact route admission, and non-friend native usage.</summary>
public sealed class EducationalExecutionAdmissionTests
{
    /// <summary>Executes the actual public-only consumer also compiled without friend access.</summary>
    [Theory]
    [InlineData(false, false, Label = "fp32-mse")]
    [InlineData(false, true, Label = "fp32-cross-entropy")]
    [InlineData(true, false, Label = "bf16-mse")]
    [InlineData(true, true, Label = "bf16-cross-entropy")]
    public void ShouldTrainUsingOnlyPublicTypesWhenAnExternalConsumerCalls(bool bfloat16, bool crossEntropy)
    {
        // Given: An external-style source file referencing only the documented public types.
        EducationalExecutionStepResult Consumer()
        {
            return EducationalExecutionPublicConsumer.Run(bfloat16, crossEntropy);
        }

        // When: It initializes, forwards, backwards, reads parameters and performs a complete step.
        EducationalExecutionStepResult result = Consumer();

        // Then: The actual step advances the optimizer and preserves the selected physical output dtype.
        Assert.Equal(1UL, result.Snapshot.UpdateCount);
        Assert.True(float.IsFinite(result.Backward.Loss));
        Assert.Equal(bfloat16 ? ElementDType.BFloat16 : ElementDType.Binary32, result.Output.ElementDType);
    }

    /// <summary>Captures mutable caller buffers once and keeps descriptor-based aliasing read-only.</summary>
    [Fact]
    public void ShouldRetainOwnedValuesWhenCallerBuffersChangeAfterCapture()
    {
        // Given: Four copied FP32 values and a stride-two view into the retained allocation.
        float[] values = [1.0F, 2.0F, 3.0F, 4.0F];
        TensorView tensor = Values(values, 4);
        TensorViewDescriptor descriptor = new(
            new TensorShape([2]),
            [2],
            1,
            4,
            tensor.Descriptor.StorageIdentity,
            [0],
            new NormalizedLayoutTransform([0], [2]),
            ElementDType.Binary32
        );
        TensorView view = tensor.CreateView(descriptor);

        // When: The caller overwrites its original buffer and a distinct allocation offers a foreign descriptor.
        values[1] = -100.0F;
        TensorView foreign = Values([5.0F, 6.0F, 7.0F, 8.0F], 4);
        Assert.Throws<DataTypeException>(() => tensor.CreateView(foreign.Descriptor));

        // Then: Logical reads honor the preserved stride/offset and retain the original immutable storage identity.
        Assert.Equal(2.0F, view.ReadValue<float>([0]));
        Assert.Equal(4.0F, view.ReadValue<float>([1]));
        Assert.Same(tensor.GetStorageArray<float>(), view.GetStorageArray<float>());
        Assert.Equal([1.0F, 2.0F, 3.0F, 4.0F], tensor.GetReadOnlyStorage<float>().ToArray());
        Assert.Throws<DataTypeException>(() => tensor.ReadValue<BFloat16>([0]));
    }

    /// <summary>Exact identity admission does not allow a familiar name to hide a changed execution field.</summary>
    [Theory]
    [InlineData("engine", Label = "foreign-engine")]
    [InlineData("compute", Label = "fp16-refusal")]
    [InlineData("storage", Label = "dtype-substitution")]
    public void ShouldRejectConfigurationBeforeInitializationWhenAnIdentityFieldChanges(string field)
    {
        // Given: One otherwise canonical execution identity with exactly one changed binding.
        ExecutionConfiguration valid = Execution(false);
        ExecutionConfiguration invalid = field switch
        {
            "engine" => valid with { EngineId = "dotnet_optimized" },
            "compute" => valid with { ComputeDtype = "fp16" },
            _ => valid with { StorageDtype = "bf16" },
        };

        // When: Public graph initialization runs the existing exact execution mapper.
        ArgumentException error =
            field == "compute"
                ? Assert.Throws<TrainingRecipeDtypeException>(() => InitializedGraph(Model(), invalid))
                : Assert.Throws<ArgumentException>(() => InitializedGraph(Model(), invalid));

        // Then: The requested field is refused instead of selecting an alternate route.
        Assert.Contains(
            field == "compute" ? "FP16 is not in the training recipe" : field + "_",
            error.Message,
            StringComparison.Ordinal
        );
    }

    /// <summary>
    /// BF16 graph execution still requires FP32 source inputs, as prescribed by its existing graph admission.
    /// </summary>
    [Fact]
    public void ShouldRefuseComputeStorageInputWhenTheGraphRequiresFp32Source()
    {
        // Given: BF16 execution and a public buffer already stored as BF16.
        EducationalExecution native = InitializedGraph(Model(), Execution(true));
        TensorView input = TensorView.CopyFrom<BFloat16>(
            [(BFloat16)0.25F, (BFloat16)(-0.5F)],
            new TensorShape([1, 2]),
            ElementDType.BFloat16
        );

        // When: Native forward delegates to the existing source-dtype admission.
        OperatorException error = Assert.Throws<OperatorException>(() =>
            native.Forward(Workload(false), input, "wrong-source", Target(false), retainActivationCache: true)
        );

        // Then: No widening fallback or different numerical entrypoint is introduced.
        Assert.Equal(OperatorException.UnsupportedSourceDType, error.Code);
        Assert.NotNull(
            native.Forward(Workload(false), Input(), "valid-source", Target(false), retainActivationCache: true)
        );
    }
}
