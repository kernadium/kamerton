using System;
using System.IO;
using System.Text.Json.Nodes;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Xunit;

namespace Kamerton.TestSupport.Execution;

/// <summary>Observed provenance and checkpoint bytes for compatible-configuration resume checks.</summary>
internal sealed record CompatibleResumeSession(
    string SourceConfigurationSha256,
    string DestinationSeed,
    string LoadedSourceStateConfigurationSha256,
    InitializationRecord SourceInitializationRecord,
    InitializationRecord ResumedInitializationRecord,
    byte[] SourceDescriptorBytes,
    Func<(string ConfigurationSha256, byte[] DescriptorBytes)> DumpNoOp,
    Func<(string ConsumedSourceSha256, string ExpectedProducedSha256, string ProducedSha256)> ProduceStepAndDump,
    Func<(
        string ConsumedSourceSha256,
        string ExpectedProducedSha256,
        string ProducedSha256,
        byte[] ResetPayload
    )> ProduceResetAndDump,
    IDisposable Cleanup
);

/// <summary>Shared persisted-restart authentication and provenance tests run against each engine.</summary>
public abstract class ExecutionResumeSuite
{
    /// <summary>A compatible destination owns new operations, never the source seed or no-op provenance.</summary>
    [Theory]
    [InlineData(false, Label = "step-produces-target")]
    [InlineData(true, Label = "reset-produces-target")]
    public void ShouldPreserveSourceUntilAnOperationProducesStateWhenLoadedUnderCompatibleConfiguration(bool reset)
    {
        // Given: A trained source A and a compatible B with a different learning rate and initialization seed.
        OptimizerConfiguration targetOptimizer = new(
            OptimizerVariant.AdamW32,
            0.02,
            0.9,
            0.99,
            1.0E-8,
            0.1,
            new OptimizerVariantPayload()
        );

        // When: Both live-handle adoption and the public persisted-input factory admit A under B.
        CompatibleResumeSession session = OpenCompatibleResumeSession(targetOptimizer);
        using (session.Cleanup)
        {
            (string noOpConfiguration, byte[] noOpDescriptor) = session.DumpNoOp();
            string consumed;
            string expectedProduced;
            string produced;
            byte[] resetPayload = [];
            if (reset)
            {
                (consumed, expectedProduced, produced, resetPayload) = session.ProduceResetAndDump();
            }
            else
            {
                (consumed, expectedProduced, produced) = session.ProduceStepAndDump();
            }

            // Then: Source provenance survives loading; the first real operation reports its input A and produces B.
            Assert.Equal(session.SourceConfigurationSha256, noOpConfiguration);
            Assert.Equal(session.SourceDescriptorBytes, noOpDescriptor);
            Assert.Equal(session.SourceConfigurationSha256, session.LoadedSourceStateConfigurationSha256);
            Assert.NotEqual(session.DestinationSeed, session.ResumedInitializationRecord.ParameterSeed);
            Assert.Equal(session.SourceInitializationRecord, session.ResumedInitializationRecord);
            Assert.Equal(session.SourceConfigurationSha256, consumed);
            Assert.Equal(expectedProduced, produced);
            if (reset)
            {
                JsonObject resetEvent = JsonNode.Parse(resetPayload)!.AsObject();
                Assert.Equal(
                    session.SourceInitializationRecord.ParameterSeed,
                    resetEvent["parameter_seed"]!.GetValue<string>()
                );
            }
        }
    }

    /// <summary>
    /// Reset history can precede later trained bytes; historical initial parameters are not current parameters.
    /// </summary>
    [Fact]
    public void ShouldRestartWithoutLiveHandlesWhenPersistedParametersWereTrainedAfterReset()
    {
        // Given: A real reset followed by another optimizer step, copied out of a now-disposed handle.
        (
            string sourceGenerationId,
            InitializationRecord sourceInitialization,
            string sourceNextGenerationId,
            PersistedExecutionInputs saved
        ) = CreateTrainedAfterResetScenario();

        // When: Only actual persisted inputs reach the public factory, and that resumed owner trains the next step.
        (PersistedResumeOutcome resumed, string resumedNextGenerationId) = saved.ResumeAndTrainNextStep();

        // Then: Training continues on that exact resumed owner and keeps the historical ordinary initialization record.
        Assert.NotEqual(sourceInitialization.ParameterGenerationId, resumed.ParameterGenerationId);
        Assert.Equal(sourceGenerationId, resumed.ParameterGenerationId);
        Assert.Equal(sourceInitialization, resumed.InitializationRecord);
        Assert.Equal(sourceNextGenerationId, resumedNextGenerationId);
    }

    /// <summary>Persisted tamper is authenticated before any public owner can escape.</summary>
    [Theory]
    [InlineData("parameters", Label = "parameter-bytes")]
    [InlineData("descriptor", Label = "descriptor-bytes")]
    [InlineData("state", Label = "state-bytes")]
    [InlineData("ledger", Label = "ledger-bytes")]
    [InlineData("record", Label = "ordinary-record-bytes")]
    [InlineData("reset-seed", Label = "reset-source-seed")]
    [InlineData("reset-root", Label = "reset-ledger-root")]
    [InlineData("reset-ledger", Label = "reset-post-ledger")]
    [InlineData("missing-reset", Label = "nonempty-ledger-needs-reset")]
    public void ShouldRefuseBeforeExposingAnOwnerWhenPersistedLineageIsTampered(string member)
    {
        // Given: Independently retained identities for one real reset checkpoint.
        (PersistedExecutionInputs saved, Func<ulong?> reloadSourceUpdateCount, IDisposable cleanup) =
            CreateResetTamperScenario();
        using (cleanup)
        {
            saved.Tamper(member);

            // When: The bounded input factory authenticates all members and their cross-member lineage.
            Exception? error = Record.Exception(saved.ResumeOutcome);

            // Then: Stored corruption refuses, without changing the source or consuming its reusable checkpoint.
            Assert.NotNull(error);
            Assert.True(error is IOException or OptimizerException, error.ToString());
            Assert.Equal(0UL, reloadSourceUpdateCount());
        }
    }

    /// <summary>Public restart accepts fragmented nonseekable readers without borrowing a live owner.</summary>
    [Fact]
    public void ShouldReadEveryBoundedMemberWhenPersistedSourcesAreNonseekableAndFragmented()
    {
        // Given: A trained checkpoint copied into independently reopenable bounded sources.
        (string sourceGenerationId, PersistedExecutionInputs saved) = CreateTrainedFragmentedScenario();
        saved.UseFragmentedSources();

        // When: Every source exposes short reads and no seek or length capability.
        PersistedResumeOutcome resumed = saved.ResumeOutcome();

        // Then: The actual bytes authenticate to the saved generation and update count.
        Assert.Equal(sourceGenerationId, resumed.ParameterGenerationId);
        Assert.Equal(1UL, resumed.UpdateCount);
    }

    /// <summary>Exact source extents are authenticated independently from their physical byte streams.</summary>
    [Theory]
    [InlineData("parameters", -1, Label = "short-parameter-bound")]
    [InlineData("parameters", 1, Label = "long-parameter-bound")]
    [InlineData("descriptor", -1, Label = "short-descriptor-bound")]
    [InlineData("descriptor", 1, Label = "long-descriptor-bound")]
    [InlineData("state", -1, Label = "short-state-bound")]
    [InlineData("state", 1, Label = "long-state-bound")]
    [InlineData("ledger", -1, Label = "short-ledger-bound")]
    [InlineData("ledger", 1, Label = "long-ledger-bound")]
    public void ShouldRefuseBeforeExposingAnOwnerWhenSourceExtentIsIncorrect(string member, int difference)
    {
        // Given: Correct physical bytes with one incorrect declared bounded extent.
        PersistedExecutionInputs saved = CreateFreshInputs();
        saved.ChangeExtent(member, difference);

        // When: Public restart authenticates the actual bounded sources.
        Exception? error = Record.Exception(saved.ResumeOutcome);

        // Then: No owner escapes a mismatch at any one of the four byte-source boundaries.
        Assert.NotNull(error);
        Assert.True(error is IOException or OptimizerException, error.ToString());
    }

    /// <summary>Envelope hashes alone cannot replace model/root lineage authentication.</summary>
    [Theory]
    [InlineData(false, Label = "unrelated-ledger-root")]
    [InlineData(true, Label = "reauthenticated-wrong-model")]
    public void ShouldClassifyStoredLineageFailureWhenContainingIdentitiesAreReauthenticated(bool wrongModel)
    {
        // Given: Valid member encodings whose containing identities authentically retain inconsistent lineage.
        PersistedExecutionInputs saved = CreateFreshInputs();
        saved.ReauthenticateInitialization(wrongModel);

        // When: The public restart path reaches the ordinary-record/model/root joins.
        OptimizerException error = Assert.Throws<OptimizerException>(saved.ResumeOutcome);

        // Then: Persisted inconsistency is not reported as a destination configuration refusal.
        Assert.IsType<InitializationRecordException>(error.InnerException);
    }

    internal abstract CompatibleResumeSession OpenCompatibleResumeSession(OptimizerConfiguration targetOptimizer);

    internal abstract (
        string SourceGenerationId,
        InitializationRecord SourceInitialization,
        string SourceNextGenerationId,
        PersistedExecutionInputs Saved
    ) CreateTrainedAfterResetScenario();

    internal abstract (
        PersistedExecutionInputs Saved,
        Func<ulong?> ReloadSourceUpdateCount,
        IDisposable Cleanup
    ) CreateResetTamperScenario();

    internal abstract (string SourceGenerationId, PersistedExecutionInputs Saved) CreateTrainedFragmentedScenario();

    internal abstract PersistedExecutionInputs CreateFreshInputs();
}
