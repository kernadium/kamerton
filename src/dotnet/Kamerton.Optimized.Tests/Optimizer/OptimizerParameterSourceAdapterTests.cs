using System;
using System.IO;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Optimized.Configuration;
using Kamerton.Optimized.Engine.Parameter;
using Kamerton.Optimized.Optimizer.State;
using Kamerton.Optimized.Runner.Optimizer;
using Kamerton.Optimized.Tests.Diagnostic;
using Kamerton.RunnerSupport;
using Xunit;

namespace Kamerton.Optimized.Tests.Optimizer;

/// <summary>Checks the actual engine-to-optimizer adapter and shared private file stages.</summary>
public sealed class OptimizerParameterSourceAdapterTests
{
    /// <summary>Verifies the immutable registry's real bytes and generation cross the optimizer port.</summary>
    [Fact]
    public void ShouldPreserveRegistryWhenParameterBlocksAreCopied()
    {
        // Given: a real complete dotnet_optimized graph generation, not a synthetic optimizer source.
        OptimizedParameterRegistry registry = EngineDiagnosticsFacadeTestContext.Parameters(
            EngineDiagnosticsFacadeTestContext.Configuration()
        );
        IOptimizerParameterSource source = new OptimizerParameterSourceAdapter(registry);

        // When: the optimizer consumes every parameter through bounded offset reads.
        for (int index = 0; index < source.Count; index++)
        {
            OptimizedParameterEntry entry = registry[index];
            ReadOnlySpan<float> expected = entry.Tensor.BindDirectBinary32(entry.Name.CanonicalName).Values;
            float[] observed = new float[expected.Length];
            for (int offset = 0; offset < observed.Length; offset++)
            {
                source.CopyParameterBlock(index, checked((ulong)offset), observed.AsSpan(offset, 1));
            }

            // Then: values and descriptors are exact, and editing the copy cannot mutate the registry.
            Assert.Equal(expected.ToArray(), observed);
            Assert.Equal(entry.Name, source.GetDescriptor(index).Name);
            Assert.Equal(entry.Tensor.Descriptor.Shape, source.GetDescriptor(index).Shape);
            observed[0] = float.NaN;
            Assert.True(float.IsFinite(expected[0]));
        }

        Assert.Equal(registry.Count, source.Count);
        Assert.Equal(registry.ParameterGenerationId.Value, source.GenerationId.Value);
    }

    /// <summary>Checks malformed ranges fail before touching caller storage.</summary>
    [Theory]
    [InlineData(ulong.MaxValue, 1, Label = "overflowing-offset")]
    [InlineData(0UL, 0, Label = "empty-block")]
    [InlineData(4UL, 1, Label = "past-end")]
    public void ShouldPreserveDestinationWhenParameterRangeIsInvalid(ulong offset, int count)
    {
        // Given: a four-element input matrix and a sentinel destination.
        OptimizedParameterRegistry registry = EngineDiagnosticsFacadeTestContext.Parameters(
            EngineDiagnosticsFacadeTestContext.Configuration()
        );
        IOptimizerParameterSource source = new OptimizerParameterSourceAdapter(registry);
        float[] destination = [123.0F];

        // When: the source receives an empty or out-of-range read.
        Assert.Throws<OptimizerException>(() => source.CopyParameterBlock(0, offset, destination.AsSpan(0, count)));

        // Then: failure is atomic with respect to caller-owned storage and parameter identity.
        Assert.Equal(123.0F, destination[0]);
        Assert.Equal(registry.ParameterGenerationId.Value, source.GenerationId.Value);
    }

    /// <summary>Checks index validation is identical for descriptor and bounded data access.</summary>
    [Theory]
    [InlineData(-1, Label = "negative-index")]
    [InlineData(int.MaxValue, Label = "past-registry")]
    public void ShouldRejectIndexWhenParameterDoesNotExist(int index)
    {
        // Given: a real registry adapted for the optimizer.
        OptimizedParameterRegistry registry = EngineDiagnosticsFacadeTestContext.Parameters(
            EngineDiagnosticsFacadeTestContext.Configuration()
        );
        IOptimizerParameterSource source = new OptimizerParameterSourceAdapter(registry);

        // When: either read operation names a nonexistent parameter.
        Assert.Throws<ArgumentOutOfRangeException>(() => source.GetDescriptor(index));
        Assert.Throws<ArgumentOutOfRangeException>(() => source.CopyParameterBlock(index, 0, new float[1]));

        // Then: its inventory remains unchanged.
        Assert.Equal(registry.Count, source.Count);
    }

    /// <summary>
    /// Verifies both optimizer variants stream actual engine state through shared filesystem staging.
    /// </summary>
    [Theory]
    [InlineData(false, Label = "adamw32")]
    [InlineData(true, Label = "hybrid-q8")]
    public void ShouldMatchBoundedCodecWhenActualRegistryUsesSharedFileStages(bool quantized)
    {
        // Given: a real generation, including a q8-eligible matrix in the hybrid case.
        ConfigurationRecord baseline = EngineDiagnosticsFacadeTestContext.Configuration();
        ConfigurationRecord configuration = ConfigurationValidator.Validate(
            new ConfigurationCandidate(
                ConfigurationRecord.ContractId,
                quantized ? OptimizerFacadeTestContext.HybridModel() : baseline.ModelConfiguration,
                null,
                quantized ? OptimizerFacadeTestContext.HybridOptimizer() : OptimizerFacadeTestContext.Optimizer(),
                baseline.ExecutionConfiguration
            )
        );
        OptimizedParameterRegistry registry = EngineDiagnosticsFacadeTestContext.Parameters(configuration);
        IOptimizerParameterSource source = new OptimizerParameterSourceAdapter(registry);
        ParameterShapePlan plan = ParameterShapePlan.Create(configuration.ModelConfiguration);
        OptimizerState state = OptimizerStateFactory.Create(configuration.OptimizerConfiguration!, plan, source);
        OptimizerStateAndLedger candidate = new(
            state,
            NeuronResetGenerationLedger.CreateRoot(OptimizerFacadeTestContext.InitializationSha256),
            OptimizerFacadeTestContext.ConfigurationSha256
        );
        OptimizerStateBindings bindings = new(
            plan,
            configuration.OptimizerConfiguration!,
            ConfigurationCodec.ComputeSha256(ConfigurationCodec.Serialize(configuration)),
            source,
            "fp32"
        );
        OptimizerStateArtifactPayloads expected = OptimizerStateCodec.Dump(bindings, candidate);
        using RunnerOptimizerArtifactStageSet stage = new();
        string privateDirectory = stage.StagingDirectory;

        // When: the production runner adapter streams and reloads all three authenticated state members.
        using (OptimizerStateArtifactSources artifacts = OptimizerStateCodec.Dump(bindings, candidate, stage))
        {
            OptimizerStateArtifactPayloads actual = OptimizerStateArtifactPayloads.FromSources(artifacts);
            OptimizerStateAndLedger loaded = OptimizerStateCodec.Load(
                bindings,
                artifacts,
                checked((ulong)actual.DescriptorBytes.Length),
                ConfigurationCodec.ComputeSha256(actual.DescriptorBytes)
            );

            // Then: file staging preserves every codec byte and reload binds the actual parameter generation.
            Assert.Equal(expected.DescriptorBytes.ToArray(), actual.DescriptorBytes.ToArray());
            Assert.Equal(expected.StateTensorPackBytes.ToArray(), actual.StateTensorPackBytes.ToArray());
            Assert.Equal(
                expected.NeuronResetGenerationLedgerBytes.ToArray(),
                actual.NeuronResetGenerationLedgerBytes.ToArray()
            );
            OptimizerStateArtifactPayloads reencoded = OptimizerStateCodec.Dump(bindings, loaded);
            Assert.Equal(expected.DescriptorBytes.ToArray(), reencoded.DescriptorBytes.ToArray());
        }

        Assert.False(Directory.Exists(privateDirectory));
    }
}
