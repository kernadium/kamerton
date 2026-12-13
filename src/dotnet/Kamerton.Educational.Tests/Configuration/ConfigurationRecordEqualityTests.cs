using Kamerton.Contracts.V1.Configuration;
using Xunit;

namespace Kamerton.Educational.Tests.Configuration;

/// <summary>Verifies nested canonical configuration value identity.</summary>
public sealed class WhenConfigurationRecordsAreCompared
{
    /// <summary>Verifies separately materialized canonical records compare by value.</summary>
    [Fact]
    public void ShouldCompareEqualWhenAllNestedConfigurationValuesMatch()
    {
        // Given: Independently constructed records with identical nested values.
        ConfigurationRecord left = CreateRecord();
        ConfigurationRecord right = CreateRecord();

        // When: The complete canonical records are compared.
        bool equal = left == right;

        // Then: Nested model, optimizer, payload, and execution values compare equal.
        Assert.True(equal);
        Assert.Equal(left, right);
        Assert.Equal(left.GetHashCode(), right.GetHashCode());
    }

    /// <summary>Verifies every top-level configuration component participates in equality.</summary>
    /// <param name="mutation">The single top-level configuration component to change.</param>
    [Theory]
    [InlineData("contract", Label = "contract")]
    [InlineData("model", Label = "model")]
    [InlineData("workload", Label = "workload")]
    [InlineData("optimizer", Label = "optimizer")]
    [InlineData("execution", Label = "execution")]
    public void ShouldCompareUnequalWhenAnyNestedConfigurationValueDiffers(string mutation)
    {
        // Given: A baseline record and a record with one changed top-level value.
        ConfigurationRecord baseline = CreateRecord();
        ConfigurationRecord changed = CreateRecord(mutation);

        // When: The complete canonical records are compared.
        bool equal = baseline == changed;

        // Then: The changed nested value gives the record a distinct identity.
        Assert.False(equal);
        Assert.NotEqual(baseline, changed);
    }

    private static ConfigurationRecord CreateRecord(string? mutation = null)
    {
        ModelConfiguration model = new(
            inputWidth: 2,
            modelWidth: 3,
            intermediateWidth: 4,
            blockCount: 1,
            outputWidth: 5,
            outputBias: false,
            rmsEpsilon: mutation == "model" ? 1.0E-5 : 1.0E-6
        );
        OptimizerConfiguration optimizer = new(
            OptimizerVariant.AdamW32,
            learningRate: mutation == "optimizer" ? 2.0E-3 : 1.0E-3,
            betaOne: 0.9,
            betaTwo: 0.95,
            optimizerEpsilon: 1.0E-8,
            weightDecay: 0.1,
            new OptimizerVariantPayload()
        );
        EngineNeutralExecutionConfiguration execution = new(
            engineId: "dotnet_educational",
            backendId: "cpu",
            providerId: "scalar",
            configurationId: "strict_fp32",
            targetId: "host",
            deviceId: mutation == "execution" ? "cpu_1" : "cpu_0",
            masterDtype: NumericDtype.Float32,
            computeDtype: NumericDtype.Float32,
            accumulationDtype: NumericDtype.Float32,
            storageDtype: NumericDtype.Float32,
            materializationPermission: "forbidden"
        );
        return new ConfigurationRecord(
            mutation == "contract" ? "kamerton:configuration:1.1" : AdmittedConfiguration.ContractId,
            model,
            new WorkloadConfiguration(mutation == "workload" ? 2 : 1, LossIdentity.MeanSquaredError),
            optimizer,
            execution
        );
    }
}
