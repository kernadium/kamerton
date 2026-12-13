using System;
using System.Collections.Generic;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Educational.Engine.ScalarSemantics;
using Kamerton.Educational.Optimizer;
using Kamerton.Educational.Runner.Executions;
using Kamerton.Educational.Runner.Neurons;
using Kamerton.Educational.Runner.Strict;
using Kamerton.Educational.Tests.Configuration;
using Kamerton.Educational.Tests.Executions;
using Kamerton.Educational.Tests.ScalarSemantics;
using Kamerton.OptimizerSupport.Reset;
using Xunit;

namespace Kamerton.Educational.Tests.Neurons.ResetMaterial;

/// <summary>Verifies authority-bound composition of deterministic neuron-reset material.</summary>
public sealed class WhenNeuronResetMaterialProviderIsComposed
{
    /// <summary>Verifies the provider returns optimizer-authenticatable material.</summary>
    [Fact]
    public void ShouldReturnAuthenticatedSlicesWhenEveryAuthorityMatches()
    {
        // Given: One admitted training configuration and one independently admitted math route
        AdmittedConfiguration configuration = AdmitTrainingConfiguration();
        StrictNormalMathProviderAdmission mathAdmission = PassingMathAdmission();
        NeuronResetMaterialProvider provider = new(configuration, Initialization(configuration), mathAdmission);
        (ParameterShapePlan plan, OptimizerParameterGenerationId generation, NeuronResetMaterialRequest request) =
            CreateRequest(configuration);

        // When: The runner materializes and the optimizer authenticates the complete result
        NeuronResetMaterialResult result = provider.Materialize(request);
        IReadOnlyList<AuthenticatedNeuronResetSlice> slices = ResetSliceAuthentication.AuthenticateAndDecodeResult(
            plan,
            generation,
            request,
            result
        );

        // Then: The exact request and all three finite weight slices remain authority-bound
        Assert.Same(request, result.Request);
        NeuronResetSliceMaterial material = Assert.Single(result.Slices);
        Assert.Equal(
            "93aad0be38e7573ef6182a92a9d4d7ec00be045b47a95f60ffb2a84eb87b41e9",
            material.UpProjectionRow.PayloadSha256
        );
        Assert.Equal(
            "3cbc88b89ca91aa0badb585f3ce95287737402ae465b4b537d2c152decf1a9ac",
            material.GateProjectionRow.PayloadSha256
        );
        Assert.Equal(
            "60945ac194795407c2433177817345c5d388d4e721cefc6e76923029a6e86122",
            material.DownProjectionColumn.PayloadSha256
        );
        AuthenticatedNeuronResetSlice slice = Assert.Single(slices);
        Assert.Equal(request.Selections[0], slice.Selection);
        Assert.Equal(configuration.ModelConfiguration.ModelWidth, slice.UpProjectionRow.Length);
        Assert.Equal(configuration.ModelConfiguration.ModelWidth, slice.GateProjectionRow.Length);
        Assert.Equal(configuration.ModelConfiguration.ModelWidth, slice.DownProjectionColumn.Length);
    }

    /// <summary>Verifies graph-only configuration cannot compose a training reset provider.</summary>
    [Fact]
    public void ShouldRefuseCompositionWhenConfigurationIsGraphOnly()
    {
        // Given: An authenticated graph-only configuration and an admitted math route
        byte[] payload = ConfigurationCodecTestData.GraphOnlyPayload();
        AdmittedConfiguration graphOnly = AdmittedConfiguration.Admit(
            payload,
            ConfigurationCodecTestData.GraphOnlyByteCount,
            ConfigurationCodecTestData.GraphOnlySha256
        );

        // When: A reset provider is composed from a graph-only authority
        void Compose()
        {
            _ = new NeuronResetMaterialProvider(
                graphOnly,
                Initialization(AdmitTrainingConfiguration()),
                PassingMathAdmission()
            );
        }

        // Then: No training service exists behind the graph-only configuration identity
        OptimizerException error = Assert.Throws<OptimizerException>(Compose);
        Assert.Contains("training configuration", error.Message, StringComparison.Ordinal);
    }

    /// <summary>Verifies an unproved normal-math route cannot be injected into the provider.</summary>
    [Fact]
    public void ShouldRefuseCompositionWhenStrictMathAssessmentFails()
    {
        // Given: A training configuration and one strict-scalar assessment with a failed witness
        StrictScalarSemanticsAssessment assessment = StrictScalarSemantics.Evaluate(
            new StrictScalarSemanticsTestOperations(StrictScalarWitnessId.Binary32OperationStore)
        );
        StrictNormalMathProviderAdmission refused = StrictNormalMathProviderAdmission.FromAssessmentForComposition(
            assessment
        );

        // When: The runner tries to compose its fixed provider identity from that route
        void Compose()
        {
            _ = new NeuronResetMaterialProvider(
                AdmitTrainingConfiguration(),
                Initialization(AdmitTrainingConfiguration()),
                refused
            );
        }

        // Then: The same assessed refusal prevents provider construction
        StrictScalarSemanticsNotSupportedException error = Assert.Throws<StrictScalarSemanticsNotSupportedException>(
            Compose
        );
        Assert.Same(assessment, error.Assessment);
    }

    /// <summary>Verifies every request remains bound to the admitted configuration.</summary>
    /// <param name="mutation">The single authority to change.</param>
    [Theory]
    [InlineData("digest", Label = "configuration-digest")]
    [InlineData("seed", Label = "parameter-seed")]
    public void ShouldRefuseMaterializationWhenConfigurationAuthorityDiffers(string mutation)
    {
        // Given: A provider composed from one configuration and a request with one changed authority
        AdmittedConfiguration configuration = AdmitTrainingConfiguration();
        NeuronResetMaterialProvider provider = new(
            configuration,
            Initialization(configuration),
            PassingMathAdmission()
        );
        (_, _, NeuronResetMaterialRequest request) = CreateRequest(
            configuration,
            mutation == "digest" ? new string('0', 64) : null,
            mutation == "seed" ? "0x0000000000000124" : null
        );

        // When: The mismatched request reaches the runner-owned provider
        void Materialize()
        {
            _ = provider.Materialize(request);
        }

        // Then: No deterministic material is produced under a false configuration authority
        OptimizerException error = Assert.Throws<OptimizerException>(Materialize);
        string expectedFragment =
            mutation == "digest" ? "configuration digest mismatch" : "parameter-seed identity mismatch";
        Assert.Contains(expectedFragment, error.Message, StringComparison.Ordinal);
    }

    private static AdmittedConfiguration AdmitTrainingConfiguration()
    {
        byte[] payload = ConfigurationCodecTestData.TrainingPayload();
        return AdmittedConfiguration.Admit(
            payload,
            ConfigurationCodecTestData.TrainingByteCount,
            ConfigurationCodecTestData.TrainingSha256
        );
    }

    private static InitializationRecord Initialization(AdmittedConfiguration configuration)
    {
        return EducationalExecutionTestContext
            .InitializedTraining(
                configuration.ModelConfiguration,
                EducationalExecution.Float32Route,
                configuration.OptimizerConfiguration!
            )
            .InitializationRecord!;
    }

    private static StrictNormalMathProviderAdmission PassingMathAdmission()
    {
        return StrictNormalMathProviderAdmission.FromAssessmentForComposition(
            StrictScalarSemantics.Evaluate(new StrictScalarSemanticsTestOperations())
        );
    }

    private static (
        ParameterShapePlan Plan,
        OptimizerParameterGenerationId Generation,
        NeuronResetMaterialRequest Request
    ) CreateRequest(
        AdmittedConfiguration configuration,
        string? configurationSha256 = null,
        string? parameterSeedIdentity = null
    )
    {
        ParameterShapePlan plan = ParameterShapePlan.Create(configuration.ModelConfiguration);
        OptimizerCohortLayout layout = OptimizerCohortLayout.Create(plan);
        OptimizerParameterGenerationId generation = OptimizerParameterGenerationId.Parse(new string('c', 64));
        NeuronResetSelection selection = new(
            blockNumber: 0,
            intermediateIndex: 0,
            updateCohortOrdinal: layout.GetIntermediateCohortOrdinal(0, 0),
            resetGeneration: 1
        );
        return (
            plan,
            generation,
            new NeuronResetMaterialRequest(
                NeuronResetMaterialContract.ConfigurationIdentity,
                configurationSha256 ?? configuration.ConfigurationSha256,
                generation,
                parameterSeedIdentity ?? "0x0000000000000123",
                new string('b', 64),
                [selection],
                NeuronResetMaterialContract.PrngSemanticsId
            )
        );
    }
}
