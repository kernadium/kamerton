using System;
using System.IO;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.TensorPack;
using Xunit;
using static Kamerton.TestSupport.Execution.PersistedExecutionInputs;

namespace Kamerton.TestSupport.Execution;

/// <summary>Prepared BF16 checkpoint, retained cache, and gradient handles for physical corruption tests.</summary>
internal sealed record CorruptedCheckpointScenario(
    Func<Stream> OpenParameters,
    Func<Stream> OpenOptimizerState,
    Func<Stream> OpenGenerationLedger,
    Action ReloadExpectingFailure,
    Action AssertUnchangedAndAuthorityUsable,
    Func<ulong?> ReloadAfterRestore,
    IDisposable Cleanup
) : IDisposable
{
    internal Func<Stream> OpenMember(string member)
    {
        return member switch
        {
            "parameters" => OpenParameters,
            "optimizer" => OpenOptimizerState,
            _ => OpenGenerationLedger,
        };
    }

    public void Dispose() => Cleanup.Dispose();
}

/// <summary>Source checkpoint and destination handles for configuration-mismatch tests.</summary>
internal sealed record ConfigurationMismatchScenario(
    Func<ulong?> LoadIntoDestination,
    Action AssertDestinationPreservedAfterRefusal,
    Func<InitializationRecord?> SourceInitializationRecord,
    Func<InitializationRecord?> DestinationInitializationRecord,
    string DestinationInitialSeed,
    Func<ulong?> ReloadSource,
    IDisposable Cleanup
) : IDisposable
{
    public void Dispose() => Cleanup.Dispose();
}

/// <summary>BF16 destination and overflowing-FP32 checkpoint handles for compute-materialization tests.</summary>
internal sealed record ComputeOverflowScenario(
    Action LoadExpectingOverflow,
    Action<Action> AssertOverflowException,
    Action AssertOwnerAndCachePreserved,
    ulong ExpectedParameterByteCount,
    Func<Stream> OpenParameters,
    IDisposable Cleanup
) : IDisposable
{
    public void Dispose() => Cleanup.Dispose();
}

/// <summary>Graph-only and training handles for absent-training-state and null-handle refusal tests.</summary>
internal sealed record MissingTrainingStateScenario(
    Action DumpFromGraphOnly,
    Action LoadIntoGraphOnly,
    Action LoadNullHandle,
    Action AssertTrainingPreservedAndGraphPredicts,
    IDisposable Cleanup
) : IDisposable
{
    public void Dispose() => Cleanup.Dispose();
}

/// <summary>
/// Shared checkpoint authentication, compatibility, overflow, and missing-owner refusal tests run against each engine.
/// </summary>
public abstract class ExecutionCheckpointFailureSuite
{
    /// <summary>
    /// Physical corruption is refused without consuming state, cache or the caller's artifact handle.
    /// </summary>
    /// <param name="member">The checkpoint member to corrupt on disk.</param>
    /// <param name="expectedError">The expected codec refusal exception type.</param>
    [Theory]
    [InlineData("parameters", typeof(TensorPackFormatException), Label = "parameter-tensorpack")]
    [InlineData("optimizer", typeof(OptimizerException), Label = "optimizer-tensorpack")]
    [InlineData("ledger", typeof(OptimizerException), Label = "generation-ledger")]
    public void ShouldPreserveStateAndAllowRetryWhenCheckpointMemberIsCorrupted(string member, Type expectedError)
    {
        // Given: a valid BF16 checkpoint and separately retained destination authorities.
        using CorruptedCheckpointScenario scenario = OpenCorruptedCheckpointScenario();
        Func<Stream> openMember = scenario.OpenMember(member);
        byte[] original = ReadMember(openMember);
        string path;
        using (Stream reader = openMember())
        {
            path = Assert.IsType<FileStream>(reader).Name;
        }

        byte[] corrupted = (byte[])original.Clone();
        corrupted[^1] ^= 1;
        File.WriteAllBytes(path, corrupted);
        try
        {
            // When: existing codecs authenticate the modified private member.
            Assert.IsType(expectedError, Record.Exception(scenario.ReloadExpectingFailure));

            // Then: no candidate is adopted and both previous authorities still work.
            scenario.AssertUnchangedAndAuthorityUsable();
        }
        finally
        {
            File.WriteAllBytes(path, original);
        }

        Assert.Equal(1UL, scenario.ReloadAfterRestore());
        Assert.Equal(original, ReadMember(openMember));
    }

    /// <summary>
    /// State compatibility rejects changed optimizer semantics while source initialization owns its seed.
    /// </summary>
    /// <param name="optimizer">Whether the destination uses a different optimizer variant instead of seed.</param>
    [Theory]
    [InlineData(false, Label = "different-destination-seed")]
    [InlineData(true, Label = "optimizer-variant-mismatch")]
    public void ShouldPreserveDestinationWhenCheckpointConfigurationDiffers(bool optimizer)
    {
        // Given: matching parameter shapes with a different authenticated model seed or optimizer variant.
        using ConfigurationMismatchScenario scenario = OpenConfigurationMismatchScenario(optimizer);

        // When: load compares live state compatibility rather than unrelated destination seed provenance.
        if (optimizer)
        {
            Assert.Throws<OptimizerConfigurationException>(() => _ = scenario.LoadIntoDestination());
            scenario.AssertDestinationPreservedAfterRefusal();
        }
        else
        {
            Assert.Equal(0UL, scenario.LoadIntoDestination());
            Assert.Equal(scenario.SourceInitializationRecord(), scenario.DestinationInitializationRecord());
            Assert.NotEqual(scenario.DestinationInitialSeed, scenario.DestinationInitializationRecord()!.ParameterSeed);
        }

        // Then: the original compatible owner can still load the reusable checkpoint.
        Assert.Equal(0UL, scenario.ReloadSource());
    }

    /// <summary>
    /// Finite saved FP32 masters must still fit the destination's declared persistent BF16 compute storage.
    /// </summary>
    [Fact]
    public void ShouldPreserveCompleteStateWhenRestoredComputeMaterializationOverflows()
    {
        // Given: existing codecs encode a finite FP32 bias that cannot be represented in BF16.
        using ComputeOverflowScenario scenario = OpenComputeOverflowScenario();

        // When: authentication succeeds, but preparing the next compute registry refuses twice.
        scenario.AssertOverflowException(scenario.LoadExpectingOverflow);
        scenario.AssertOverflowException(scenario.LoadExpectingOverflow);

        // Then: repeated refusal preserves the owner and cache and does not consume the checkpoint's bytes.
        scenario.AssertOwnerAndCachePreserved();
        Assert.Equal(scenario.ExpectedParameterByteCount, checked((ulong)ReadMember(scenario.OpenParameters).Length));
    }

    /// <summary>Full native checkpoint operations require training state and a nonnull live handle.</summary>
    [Fact]
    public void ShouldRefuseWithoutMutationWhenCheckpointCallHasNoTrainingStateOrHandle()
    {
        // Given: a graph-only owner and a real training checkpoint.
        using MissingTrainingStateScenario scenario = OpenMissingTrainingStateScenario();

        // When: the caller requests a full checkpoint without an optimizer or without a handle.
        Assert.Throws<InvalidOperationException>(scenario.DumpFromGraphOnly);
        Assert.Throws<InvalidOperationException>(scenario.LoadIntoGraphOnly);
        Assert.Throws<ArgumentNullException>(scenario.LoadNullHandle);

        // Then: both existing execution routes remain available and no training state changes.
        scenario.AssertTrainingPreservedAndGraphPredicts();
    }

    internal abstract CorruptedCheckpointScenario OpenCorruptedCheckpointScenario();

    internal abstract ConfigurationMismatchScenario OpenConfigurationMismatchScenario(bool optimizerMismatch);

    internal abstract ComputeOverflowScenario OpenComputeOverflowScenario();

    internal abstract MissingTrainingStateScenario OpenMissingTrainingStateScenario();

    internal static TResult WithCleanupOnFailure<TResource, TResult>(TResource resource, Func<TResource, TResult> build)
        where TResource : IDisposable
    {
        try
        {
            return build(resource);
        }
        catch
        {
            resource.Dispose();
            throw;
        }
    }
}
