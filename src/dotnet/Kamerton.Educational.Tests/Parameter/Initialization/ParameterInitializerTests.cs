using System;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Educational.Engine.Parameter;
using Kamerton.Educational.Engine.ScalarSemantics;
using Kamerton.Educational.Runner.Strict;
using Kamerton.Educational.Tests.Executions;
using Kamerton.Educational.Tests.ScalarSemantics;
using Kamerton.TestSupport.Parameter;
using Xunit;
using static Kamerton.Educational.Tests.Parameter.Registry.ParameterRegistryTestData;

namespace Kamerton.Educational.Tests.Parameter.Initialization;

/// <summary>Verifies complete row-major parameter initialization and atomic registry adoption.</summary>
public sealed class WhenAParameterGenerationIsInitialized
{
    /// <summary>Verifies deterministic tiny bytes, constants, order, and generation identity.</summary>
    [Fact]
    public void ShouldPublishPinnedTinyRegistryWhenInjectedMathIsDeterministic()
    {
        // Given: a tiny biased configuration and deterministic normal-math provider.
        ModelConfiguration configuration = TinyParameterInitializationAssertions.TinyModel(outputBias: true);
        UnitMultiplierNormalMath normalMath = new();

        // When: the complete parameter registry is initialized.
        ParameterRegistry registry = ParameterInitializer.Initialize(
            configuration,
            EducationalExecutionTestContext.InitializationInput(0UL),
            normalMath
        );

        // Then: order, parameter bits, generation identity, and math calls are pinned.
        TinyParameterInitializationAssertions.AssertPinnedUnitMultiplierRegistry(
            Names(registry),
            name => Bits(registry, name),
            registry.ParameterGenerationId.Value,
            normalMath.OperationCount
        );
    }

    /// <summary>Verifies enabling output bias consumes no random tuple and changes no shared byte.</summary>
    [Fact]
    public void ShouldPreserveSharedBytesWhenOutputBiasIsEnabled()
    {
        // Given: otherwise identical tiny configurations with output bias off and on.
        ModelConfiguration biaslessConfiguration = TinyParameterInitializationAssertions.TinyModel(outputBias: false);
        ModelConfiguration biasedConfiguration = TinyParameterInitializationAssertions.TinyModel(outputBias: true);

        // When: both parameter registries are initialized independently.
        ParameterRegistry biasless = ParameterInitializer.Initialize(
            biaslessConfiguration,
            EducationalExecutionTestContext.InitializationInput(0UL),
            new UnitMultiplierNormalMath()
        );
        ParameterRegistry biased = ParameterInitializer.Initialize(
            biasedConfiguration,
            EducationalExecutionTestContext.InitializationInput(0UL),
            new UnitMultiplierNormalMath()
        );

        // Then: every shared parameter is byte-identical and the added bias is zero.
        foreach (ParameterRegistryEntry entry in biasless)
        {
            Assert.Equal(Bits(biasless, entry.Name.CanonicalName), Bits(biased, entry.Name.CanonicalName));
        }

        Assert.Equal([0U], Bits(biased, "output_projection.bias"));
    }

    /// <summary>Proves row-major element addressing with an asymmetric multi-element matrix.</summary>
    [Fact]
    public void ShouldPublishPinnedRowMajorBitsWhenMatrixHasMultipleRowsAndColumns()
    {
        // Given: an asymmetric configuration with multi-row and multi-column matrices.
        ModelConfiguration configuration = AsymmetricConfiguration();

        // When: its parameters are initialized in canonical order.
        ParameterRegistry registry = ParameterInitializer.Initialize(
            configuration,
            EducationalExecutionTestContext.InitializationInput(0UL),
            new UnitMultiplierNormalMath()
        );

        // Then: row-major matrix bits and the generation identity match their pins.
        Assert.Equal(
            [0xBE8C_93A3U, 0xBF2A_6132U, 0x3EF4_9BA7U, 0x3F03_6D3AU, 0xBE4E_1778U, 0xBEC0_E04BU],
            Bits(registry, "input_projection.weight")
        );
        Assert.Equal(
            "69d6d3cdf8c75a78b48bba2b5ab64ab6cd93a9bf436781f74af2ca1da8e1e886",
            registry.ParameterGenerationId.Value
        );
    }

    /// <summary>Proves the assess-once production provider initializes through runner composition.</summary>
    [Fact]
    public void ShouldPublishCanonicalBitsWhenProductionProviderIsAdmitted()
    {
        // Given: an admitted production normal-math provider and its assessment.
        StrictScalarSemanticsAssessment assessment = StrictScalarSemantics.Evaluate(
            new StrictScalarSemanticsTestOperations()
        );
        StrictNormalMathProviderAdmission admission = StrictNormalMathProviderAdmission.FromAssessmentForComposition(
            assessment
        );

        // When: runner composition initializes the tiny parameter registry.
        ParameterRegistry registry = admission.InitializeParameters(
            TinyParameterInitializationAssertions.TinyModel(outputBias: true),
            EducationalExecutionTestContext.InitializationInput(0UL)
        );

        // Then: the assessment, canonical bits, and generation identity are retained.
        Assert.Same(assessment, admission.Assessment);
        TinyParameterInitializationAssertions.AssertPinnedCanonicalProviderRegistry(
            name => Bits(registry, name),
            registry.ParameterGenerationId.Value
        );
    }

    /// <summary>Verifies provider failure escapes before any complete registry is published.</summary>
    [Fact]
    public void ShouldPublishNothingWhenNormalMathFailsDuringMaterialization()
    {
        // Given: a normal-math provider that fails after partial materialization.
        InvalidOperationException providerFailure = new("injected strict-math refusal");
        UnitMultiplierNormalMath normalMath = new(providerFailure);
        ParameterRegistry? published = null;

        // When: parameter initialization reaches the injected provider failure.
        InvalidOperationException observed = Assert.Throws<InvalidOperationException>(() =>
            published = ParameterInitializer.Initialize(
                TinyParameterInitializationAssertions.TinyModel(outputBias: true),
                EducationalExecutionTestContext.InitializationInput(0UL),
                normalMath
            )
        );

        // Then: the failure escapes without publishing a partial registry.
        Assert.Same(providerFailure, observed);
        Assert.Null(published);
        Assert.Equal(7, normalMath.OperationCount);
        Assert.Equal(3, normalMath.LogCallCount);
    }

    private static uint[] Bits(ParameterRegistry registry, string parameterName)
    {
        float[] values = Values(registry, parameterName);
        uint[] bits = new uint[values.Length];
        for (int index = 0; index < values.Length; index++)
        {
            bits[index] = BitConverter.SingleToUInt32Bits(values[index]);
        }

        return bits;
    }

    private static ModelConfiguration AsymmetricConfiguration()
    {
        return new ModelConfiguration(
            inputWidth: 2,
            modelWidth: 3,
            intermediateWidth: 2,
            blockCount: 1,
            outputWidth: 2,
            outputBias: true,
            rmsEpsilon: 1.0E-6
        );
    }
}
