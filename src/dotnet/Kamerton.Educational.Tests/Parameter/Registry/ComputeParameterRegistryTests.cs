using System;
using System.Linq;
using System.Numerics;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Engine;
using Kamerton.Educational.Engine.Parameter;
using Kamerton.Educational.Kernels.NumericKernel;
using Xunit;
using static Kamerton.Educational.Tests.Parameter.Registry.ParameterRegistryTestData;

namespace Kamerton.Educational.Tests.Parameter.Registry;

/// <summary>Verifies generation-bound parameter views for both compute-storage profiles.</summary>
public sealed class WhenComputeParametersAreResolved
{
    /// <summary>Verifies fp32 execution borrows the immutable master views without a full copy.</summary>
    [Fact]
    public void ShouldBorrowMasterViewsWhenTheComputeProfileIsFp32()
    {
        // Given: A complete immutable fp32 master generation.
        ModelConfiguration configuration = ParameterRegistryTestData.Configuration(outputBias: true);
        ParameterRegistry master = ParameterRegistry.CreateInitial(configuration, Candidates(configuration).Candidates);
        ValidatedExecutionConfiguration execution = Execution(EducationalExecutionProfile.Fp32Diagnostic);

        // When: The compute registry is resolved once for that generation.
        ComputeParameterRegistry compute = ComputeParameterRegistry.Create(
            configuration,
            master,
            execution,
            new Model(configuration, execution.Profile)
        );

        // Then: The immutable fp32 view and generation identity are safely reused.
        TensorView expected = master.GetTensor(new ParameterName("input_projection.weight"));
        TensorView actual = compute.GetTensor(new ParameterName("input_projection.weight"));
        Assert.Same(expected, actual);
        Assert.Same(master.ParameterGenerationId, compute.ParameterGenerationId);
        Assert.Equal(EducationalExecutionProfile.Fp32Diagnostic, compute.Profile);
    }

    /// <summary>Verifies bf16 execution owns one persistent RNE-rounded parameter snapshot.</summary>
    [Fact]
    public void ShouldOwnRoundedBfloat16ViewsWhenTheComputeProfileIsBfloat16()
    {
        // Given: A complete immutable fp32 master generation.
        ModelConfiguration configuration = ParameterRegistryTestData.Configuration(outputBias: true);
        ParameterRegistry master = ParameterRegistry.CreateInitial(configuration, Candidates(configuration).Candidates);
        ValidatedExecutionConfiguration execution = Execution(EducationalExecutionProfile.Bfloat16Conformance);

        // When: Its persistent mixed-precision compute registry is built.
        ComputeParameterRegistry compute = ComputeParameterRegistry.Create(
            configuration,
            master,
            execution,
            new Model(configuration, execution.Profile)
        );

        // Then: Compute storage is bf16, separately owned, and generation-bound.
        TensorView masterTensor = master.GetTensor(new ParameterName("input_projection.weight"));
        TensorView computeTensor = compute.GetTensor(new ParameterName("input_projection.weight"));
        Assert.Equal(ElementDType.BFloat16, computeTensor.ElementDType);
        Assert.NotEqual(masterTensor.StorageIdentity, computeTensor.StorageIdentity);
        Assert.Equal(
            masterTensor
                .GetReadOnlyStorage<float>()
                .ToArray()
                .Select(value =>
                    BitConverter.BFloat16ToUInt16Bits(BFloat16KernelStorage.Store(value, "Expected parameter"))
                ),
            computeTensor.GetReadOnlyStorage<BFloat16>().ToArray().Select(BitConverter.BFloat16ToUInt16Bits)
        );
        Assert.Same(master.ParameterGenerationId, compute.ParameterGenerationId);
    }

    /// <summary>Verifies a master registry from another graph cannot be relabeled.</summary>
    [Fact]
    public void ShouldRefuseRegistryWhenGraphShapePlanDiffers()
    {
        // Given: A registry created for a different output-bias inventory.
        ModelConfiguration sourceConfiguration = ParameterRegistryTestData.Configuration(outputBias: false);
        ParameterRegistry master = ParameterRegistry.CreateInitial(
            sourceConfiguration,
            Candidates(sourceConfiguration).Candidates
        );
        ModelConfiguration requestedConfiguration = ParameterRegistryTestData.Configuration(outputBias: true);

        // When: It is presented as the requested graph's parameter generation.
        ParameterRegistryException error = Assert.Throws<ParameterRegistryException>(() =>
            ComputeParameterRegistry.Create(
                requestedConfiguration,
                master,
                Execution(EducationalExecutionProfile.Fp32Diagnostic),
                new Model(requestedConfiguration, Execution(EducationalExecutionProfile.Fp32Diagnostic).Profile)
            )
        );

        // Then: Admission fails before a compute registry is exposed.
        Assert.Contains("count", error.Message, StringComparison.Ordinal);
    }

    private static ValidatedExecutionConfiguration Execution(EducationalExecutionProfile profile)
    {
        return new ValidatedExecutionConfiguration(profile);
    }
}
