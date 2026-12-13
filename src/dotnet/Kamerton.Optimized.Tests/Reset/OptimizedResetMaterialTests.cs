using System;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Optimized.Configuration;
using Kamerton.Optimized.Engine;
using Kamerton.Optimized.Optimizer.Cohort;
using Kamerton.Optimized.RandomNumberGeneration;
using Kamerton.Optimized.Runner;
using Kamerton.Optimized.Tests.Executions;
using Kamerton.Optimized.Tests.Kernels;
using Kamerton.Optimized.Tests.Optimizer;
using Kamerton.OptimizerSupport.Reset;
using Kamerton.RandomNumberGeneration;
using Xunit;

namespace Kamerton.Optimized.Tests.Reset;

/// <summary>Independent frozen PRNG reset coordinates, slices and provider authority tests.</summary>
public sealed class OptimizedResetMaterialTests
{
    /// <summary>Verifies generation stride and terminal stream arithmetic independently.</summary>
    [Theory]
    [InlineData(1, 1UL, 2UL, 0U, 0x4000_0000_0000_0080UL, 0, Label = "first-row")]
    [InlineData(1, 1UL, 2UL, 1U, 0x4000_0000_0000_0080UL, 2, Label = "second-lane-pair")]
    [InlineData(1, 1UL, 2UL, 2U, 0x4000_0000_0000_0081UL, 0, Label = "next-stream")]
    [InlineData(2, 1UL, 2UL, 0U, 0x4000_0008_F0D1_8180UL, 0, Label = "generation-stride")]
    [InlineData(
        30_023_997,
        300_000_000UL,
        4_611_686_014_132_420_608UL,
        255U,
        0x4FFF_FFFD_2D8C_BC7FUL,
        2,
        Label = "terminal-domain"
    )]
    public void ShouldMatchProtectedAddressWhenResetCoordinateIsValid(
        int generation,
        ulong matrix,
        ulong element,
        uint attempt,
        ulong expectedStream,
        int expectedLane
    )
    {
        // Given: A retained PRNG-001 coordinate, independent of the engine's mapper.

        // When: dotnet_optimized maps the complete checked reset address.
        (ulong stream, ulong counter, int first, int second) = NormalSampler.ResetAddress(
            generation,
            matrix,
            element,
            attempt
        );

        // Then: The registered stream, full-width element and lane pair match exactly.
        Assert.Equal(expectedStream, stream);
        Assert.Equal(element, counter);
        Assert.Equal(expectedLane, first);
        Assert.Equal(expectedLane + 1, second);
    }

    /// <summary>Verifies each finite reset domain edge refuses rather than wrapping.</summary>
    [Theory]
    [InlineData(0, 1UL, 0UL, 0U, Label = "zero-generation")]
    [InlineData(30_023_998, 1UL, 0UL, 0U, Label = "generation-tail")]
    [InlineData(1, 0UL, 0UL, 0U, Label = "input-matrix")]
    [InlineData(1, 300_000_001UL, 0UL, 0U, Label = "output-matrix")]
    [InlineData(1, 1UL, 4_611_686_014_132_420_609UL, 0U, Label = "element-tail")]
    [InlineData(1, 1UL, 0UL, 256U, Label = "attempt-tail")]
    public void ShouldRefuseAddressWhenResetCoordinateIsOutsideDomain(
        int generation,
        ulong matrix,
        ulong element,
        uint attempt
    )
    {
        // Given: One coordinate immediately outside its protected range.

        // When: dotnet_optimized validates it before reading any random words.
        // Then: No wrapped or partially valid address is returned.
        Assert.Throws<RandomInputException>(() => NormalSampler.ResetAddress(generation, matrix, element, attempt));
    }

    /// <summary>Verifies converted normal bits against retained canonical KAT values.</summary>
    [Theory]
    [InlineData(1, 2UL, 7UL, 0x3EC2_54EDU, Label = "generation-one")]
    [InlineData(2, 2UL, 7UL, 0x3F56_14B4U, Label = "generation-two")]
    [InlineData(30_023_997, 300_000_000UL, 4_611_686_014_132_420_608UL, 0xBFBB_EA34U, Label = "terminal-normal")]
    public void ShouldMatchCanonicalBitsWhenResetNormalIsSampled(
        int generation,
        ulong matrix,
        ulong element,
        uint expectedBits
    )
    {
        // Given: dotnet_optimized's independently assessed strict-math route and a frozen expected result.
        INormalMath math = StrictNormalMathProviderAdmission.AssessExecutionEnvironment().AdmitProvider();

        // When: The bounded sampler traverses the reset stream's lane pairs.
        float value = NormalSampler.ConvertReset(0x123UL, generation, matrix, element, math);

        // Then: Its result is bit-identical to the retained independent answer.
        Assert.Equal(expectedBits, BitConverter.SingleToUInt32Bits(value));
    }

    /// <summary>Verifies all three scaled slice layouts using frozen, non-generated expectations.</summary>
    [Fact]
    public void ShouldMatchCanonicalSlicesWhenMaterializingRowsAndColumn()
    {
        // Given: D=2, F=3, block zero and selected unit one from the retained reset case.
        ConfigurationRecord configuration = Configuration();
        ParameterShapePlan plan = ParameterShapePlan.Create(configuration.ModelConfiguration);
        INormalMath math = StrictNormalMathProviderAdmission.AssessExecutionEnvironment().AdmitProvider();
        uint[][] expected =
        [
            [0x3FB9_C173U, 0xBF93_1EC2U],
            [0xBE0B_5462U, 0xBF10_6CB5U],
            [0x3F54_3AEFU, 0x3E6E_1D75U],
        ];

        // When: Each independent graph role computes its row-major or column-strided slice.
        for (int role = 0; role < expected.Length; role++)
        {
            float[] values = NeuronResetWeightMaterializer.MaterializeSlice(
                configuration.ModelConfiguration,
                0x123UL,
                plan[role + 2],
                1,
                1,
                math
            );

            // Then: Up, gate and down match both the PRNG address and H_FANIN/D1 scale.
            Assert.Equal(expected[role], Array.ConvertAll(values, BitConverter.SingleToUInt32Bits));
        }
    }

    /// <summary>Verifies production provider output can be authenticated by its consumer.</summary>
    [Fact]
    public void ShouldReturnAuthenticatedMaterialWhenProviderAuthoritiesMatch()
    {
        // Given: One training config, complete request and independently observed math route.
        ConfigurationRecord configuration = Configuration();
        ParameterShapePlan plan = ParameterShapePlan.Create(configuration.ModelConfiguration);
        NeuronResetMaterialRequest request = Request(configuration);
        NeuronResetMaterialProvider provider = new(
            configuration,
            OptimizedExecutionTestContext.Initialization(
                configuration.ModelConfiguration,
                configuration.OptimizerConfiguration!
            ),
            StrictNormalMathProviderAdmission.AssessExecutionEnvironment()
        );

        // When: The production provider materializes its entire immutable result.
        NeuronResetMaterialResult material = provider.Materialize(request);

        // Then: The optimizer independently checks identities, bounds, slice hashes and finite values.
        AuthenticatedNeuronResetSlice slice = Assert.Single(
            ResetSliceAuthentication.AuthenticateAndDecodeResult(
                plan,
                request.CurrentParameterGenerationId,
                request,
                material
            )
        );
        Assert.Same(request, material.Request);
        Assert.Equal(0x3FB9_C173U, BitConverter.SingleToUInt32Bits(slice.UpProjectionRow[0]));
        Assert.Equal(0x3F54_3AEFU, BitConverter.SingleToUInt32Bits(slice.DownProjectionColumn[0]));
    }

    /// <summary>Verifies well-formed foreign authorities cannot select a different random computation.</summary>
    [Theory]
    [InlineData("seed", Label = "foreign-seed")]
    [InlineData("configuration", Label = "foreign-configuration")]
    public void ShouldRefuseMaterialWhenProviderAuthorityDiffers(string mutation)
    {
        // Given: A provider bound to one config and a request with one foreign authority.
        ConfigurationRecord configuration = Configuration();
        NeuronResetMaterialProvider provider = new(
            configuration,
            OptimizedExecutionTestContext.Initialization(
                configuration.ModelConfiguration,
                configuration.OptimizerConfiguration!
            ),
            StrictNormalMathProviderAdmission.AssessExecutionEnvironment()
        );

        // When: The foreign request reaches the production material port.
        // Then: It is refused before any material result is returned.
        OptimizerException error = Assert.Throws<OptimizerException>(() =>
            provider.Materialize(Request(configuration, mutation))
        );
        string expectedFragment =
            mutation == "configuration" ? "configuration digest mismatch" : "parameter-seed identity mismatch";
        Assert.Contains(expectedFragment, error.Message, StringComparison.Ordinal);
    }

    private static ConfigurationRecord Configuration()
    {
        ModelConfiguration model = new(2, 2, 3, 1, 1, false, 1.0E-6);
        return OptimizedKernelTestContext.CreateTrainingConfiguration(model, OptimizerFacadeTestContext.Optimizer());
    }

    private static NeuronResetMaterialRequest Request(ConfigurationRecord configuration, string mutation = "")
    {
        OptimizerCohortLayout layout = OptimizerCohortLayout.Create(
            ParameterShapePlan.Create(configuration.ModelConfiguration)
        );
        return new NeuronResetMaterialRequest(
            NeuronResetMaterialContract.ConfigurationIdentity,
            mutation == "configuration"
                ? new string('a', 64)
                : ConfigurationCodec.ComputeSha256(ConfigurationCodec.Serialize(configuration)),
            OptimizerParameterGenerationId.Parse(new string('c', 64)),
            mutation == "seed" ? "0x0000000000000124" : "0x0000000000000123",
            new string('b', 64),
            [new NeuronResetSelection(0, 1, layout.GetIntermediateCohortOrdinal(0, 1), 1)],
            NeuronResetMaterialContract.PrngSemanticsId
        );
    }
}
