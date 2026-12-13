using System;
using System.Collections.Generic;
using System.Linq;
using System.Security.Cryptography;
using Kamerton.Contracts.V1;
using Kamerton.Diagnostics;
using Kamerton.Optimized.Configuration;
using Kamerton.Optimized.Runner.Initialization;
using Kamerton.SnapshotArtifacts.Selftest;
using Xunit;

namespace Kamerton.Optimized.Tests.Initialization;

/// <summary>Executes the common initialization inputs retained by the shared selftest inventory.</summary>
public sealed class InitializationSelftestExecutionTests
{
    /// <summary>The exact master TensorPack is independent of the admitted compute dtype.</summary>
    /// <param name="bfloat16">Whether the selected ordinary route stores bf16 compute tensors.</param>
    [Theory]
    [InlineData(false, Label = "fp32")]
    [InlineData(true, Label = "bf16")]
    public void ShouldEmitRetainedMasterTensorPackWhenCommonInitializationExecutes(bool bfloat16)
    {
        // Given: the exact current common wrapper bytes from the shipped build resources.
        RetainedSelftestArtifact wrapper = SelftestFixtureInventory.Current.ReadCommonInput("initialization_kat");
        InitializationSelftestInputs fixture = InitializationSelftestInputs.Authenticate(
            wrapper.CopyBytes(),
            wrapper.ByteCount,
            wrapper.Identity.Sha256,
            Read
        );
        ExecutionConfiguration route = bfloat16
            ? ExecutionConfigurations.BFloat16Route
            : ExecutionConfigurations.Float32Route;

        // When: this engine executes ordinary graph initialization and dumps actual master parameters
        byte[] observed = InitializationSelftestExecution.Execute(fixture, route);

        // Then: the complete TensorPack matches the retained independent initialization answer
        Assert.NotEmpty(observed);
        Assert.Equal(
            "33a4695b8b36d1f876c782232ae75c87e19ea02330282ccf6c7586d47a8c74d7",
            Convert.ToHexStringLower(SHA256.HashData(observed))
        );
        ArtifactReference identity = fixture.SourceRecord.ParameterTensorPack;
        Dictionary<string, ComparisonTensor> expectedValues = ComparisonTensorPacks.Read(
            new RetainedSelftestArtifact(identity, Read(identity.Sha256)),
            static name => name
        );
        Dictionary<string, ComparisonTensor> observedValues = ComparisonTensorPacks.Read(
            new RetainedSelftestArtifact(identity, observed),
            static name => name
        );
        Assert.Equal(expectedValues.Keys, observedValues.Keys);
        foreach (KeyValuePair<string, ComparisonTensor> tensor in expectedValues)
        {
            Assert.Equal(
                tensor.Value.Values.Select(BitConverter.DoubleToUInt64Bits),
                observedValues[tensor.Key].Values.Select(BitConverter.DoubleToUInt64Bits)
            );
        }
    }

    private static byte[] Read(string digest)
    {
        return DeclaredSelftestRoster.ReadResource(
            typeof(DeclaredSelftestRoster).Assembly,
            "Kamerton.SnapshotArtifacts.Selftest." + digest
        );
    }
}
