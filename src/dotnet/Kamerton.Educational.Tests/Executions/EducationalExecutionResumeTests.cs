using System;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.Diagnostics;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Educational.Runner.Executions;
using Kamerton.Educational.Tests.Neurons.ResetOperations;
using Kamerton.TestSupport.Execution;
using Xunit;
using static Kamerton.Educational.Tests.Executions.EducationalExecutionTestContext;

namespace Kamerton.Educational.Tests.Executions;

/// <summary>Public persisted restart authenticates source lineage and keeps producing provenance distinct.</summary>
public sealed class EducationalExecutionResumeTests : ExecutionResumeSuite
{
    /// <summary>Canonical sorted ledger entries support exact binary-search endpoints and gaps.</summary>
    [Theory]
    [InlineData(0, 1, 3, Label = "first")]
    [InlineData(1, 0, 5, Label = "middle")]
    [InlineData(2, 2, 7, Label = "last")]
    [InlineData(0, 0, 0, Label = "before")]
    [InlineData(1, 1, 0, Label = "gap")]
    [InlineData(3, 0, 0, Label = "after")]
    public void ShouldReturnExactSparseGenerationWhenCanonicalLedgerIsSearched(int block, int neuron, int expected)
    {
        // Given: A canonical sparse ledger with distinguishable first, middle and last entries.
        NeuronResetGenerationLedger ledger = new(
            new string('a', 64),
            [
                new NeuronResetGenerationEntry(0, 1, 3),
                new NeuronResetGenerationEntry(1, 0, 5),
                new NeuronResetGenerationEntry(2, 2, 7),
            ]
        );

        // When: Binary search joins a requested coordinate.
        int actual = ledger.GetGenerationOrZero(new NeuronCoordinate(block, neuron));

        // Then: Present entries retain exact generations; absent entries remain generation zero.
        Assert.Equal(expected, actual);
    }

    internal override CompatibleResumeSession OpenCompatibleResumeSession(OptimizerConfiguration targetOptimizer)
    {
        EducationalExecution source = Training();
        _ = source.TrainStep(Workload(), Input(), Target(false), "source");
        EducationalExecutionCheckpoint checkpoint = source.DumpState();
        try
        {
            return BuildCompatibleResumeSession(source, checkpoint, targetOptimizer);
        }
        catch
        {
            checkpoint.Dispose();
            throw;
        }
    }

    private static CompatibleResumeSession BuildCompatibleResumeSession(
        EducationalExecution source,
        EducationalExecutionCheckpoint checkpoint,
        OptimizerConfiguration targetOptimizer
    )
    {
        EducationalExecution destination = InitializedTraining(Model(), Execution(false), targetOptimizer, 0x456UL);
        string destinationSeed = destination.InitializationRecord!.ParameterSeed;
        EducationalExecutionSnapshot loaded = destination.LoadState(checkpoint);
        EducationalExecution resumed = EducationalExecutionPublicConsumer.Resume(
            checkpoint,
            Model(),
            targetOptimizer,
            false
        );
        return new CompatibleResumeSession(
            checkpoint.ConfigurationSha256,
            destinationSeed,
            loaded.SourceStateConfigurationSha256!,
            source.InitializationRecord!,
            resumed.InitializationRecord!,
            PersistedExecutionInputs.ReadMember(checkpoint.OpenOptimizerDescriptor),
            () =>
            {
                using EducationalExecutionCheckpoint noOp = resumed.DumpState();
                return (noOp.ConfigurationSha256, PersistedExecutionInputs.ReadMember(noOp.OpenOptimizerDescriptor));
            },
            () =>
            {
                string consumed = resumed
                    .TrainStep(Workload(), Input(), Target(false), "target")
                    .SourceStateConfigurationSha256!;
                AdmittedConfiguration targetConfig = EducationalExecutionTestContext.Configuration(
                    Model(),
                    targetOptimizer,
                    false
                );
                ConfigurationRecord producing = new(
                    AdmittedConfiguration.ContractId,
                    Model(),
                    Workload(),
                    targetOptimizer,
                    targetConfig.ExecutionConfiguration
                );
                using EducationalExecutionCheckpoint produced = resumed.DumpState();
                return (
                    consumed,
                    ConfigurationCodec.ComputeSha256(ConfigurationCodec.Serialize(producing)),
                    produced.ConfigurationSha256
                );
            },
            () =>
            {
                string consumed = resumed
                    .ResetNeurons([new NeuronCoordinate(0, 1)], NeuronResetOperationTestData.ActionIdentity)
                    .SourceStateConfigurationSha256!;
                AdmittedConfiguration targetConfig = EducationalExecutionTestContext.Configuration(
                    Model(),
                    targetOptimizer,
                    false
                );
                ConfigurationRecord producing = new(
                    AdmittedConfiguration.ContractId,
                    Model(),
                    null,
                    targetOptimizer,
                    targetConfig.ExecutionConfiguration
                );
                using EducationalExecutionCheckpoint produced = resumed.DumpState();
                return (
                    consumed,
                    ConfigurationCodec.ComputeSha256(ConfigurationCodec.Serialize(producing)),
                    produced.ConfigurationSha256,
                    produced.LastResetEventPayload.ToArray()
                );
            },
            checkpoint
        );
    }

    internal override (
        string SourceGenerationId,
        InitializationRecord SourceInitialization,
        string SourceNextGenerationId,
        PersistedExecutionInputs Saved
    ) CreateTrainedAfterResetScenario()
    {
        EducationalExecution source = Training();
        _ = source.ResetNeurons([new NeuronCoordinate(0, 1)], NeuronResetOperationTestData.ActionIdentity);
        _ = source.TrainStep(Workload(), Input(), Target(false), "after-reset");
        EducationalExecutionPersistedInputs saved;
        using (EducationalExecutionCheckpoint checkpoint = source.DumpState())
        {
            saved = new EducationalExecutionPersistedInputs(checkpoint);
        }

        string sourceGenerationId = source.Snapshot.ParameterGenerationId.Value;
        string sourceNextGenerationId = source
            .TrainStep(Workload(), Input(), Target(false), "next")
            .Snapshot.ParameterGenerationId.Value;
        return (sourceGenerationId, source.InitializationRecord!, sourceNextGenerationId, saved);
    }

    internal override (
        PersistedExecutionInputs Saved,
        Func<ulong?> ReloadSourceUpdateCount,
        IDisposable Cleanup
    ) CreateResetTamperScenario()
    {
        EducationalExecution source = Training();
        _ = source.ResetNeurons([new NeuronCoordinate(0, 1)], NeuronResetOperationTestData.ActionIdentity);
        EducationalExecutionCheckpoint checkpoint = source.DumpState();
        try
        {
            return (
                new EducationalExecutionPersistedInputs(checkpoint),
                () => source.LoadState(checkpoint).UpdateCount,
                checkpoint
            );
        }
        catch
        {
            checkpoint.Dispose();
            throw;
        }
    }

    internal override (string SourceGenerationId, PersistedExecutionInputs Saved) CreateTrainedFragmentedScenario()
    {
        EducationalExecution source = Training();
        _ = source.TrainStep(Workload(), Input(), Target(false), "saved");
        using EducationalExecutionCheckpoint checkpoint = source.DumpState();
        return (source.Snapshot.ParameterGenerationId.Value, new EducationalExecutionPersistedInputs(checkpoint));
    }

    internal override PersistedExecutionInputs CreateFreshInputs()
    {
        using EducationalExecutionCheckpoint checkpoint = Training().DumpState();
        return new EducationalExecutionPersistedInputs(checkpoint);
    }
}

/// <summary>The educational engine's checkpoint members and restart behind the shared persisted-input edits.</summary>
internal sealed class EducationalExecutionPersistedInputs(EducationalExecutionCheckpoint checkpoint)
    : PersistedExecutionInputs(
        checkpoint.OpenParameters,
        checkpoint.OpenOptimizerDescriptor,
        checkpoint.OpenOptimizerState,
        checkpoint.OpenGenerationLedger,
        checkpoint.ParameterSha256,
        checkpoint.InitializationRecord,
        checkpoint.LastResetEventPayload,
        checkpoint.LastResetEventSha256
    )
{
    internal override PersistedResumeOutcome ResumeOutcome()
    {
        return OutcomeOf(Resume());
    }

    internal override (PersistedResumeOutcome Resumed, string NextParameterGenerationId) ResumeAndTrainNextStep()
    {
        EducationalExecution resumed = Resume();
        PersistedResumeOutcome outcome = OutcomeOf(resumed);
        string nextGenerationId = resumed
            .TrainStep(Workload(), Input(), Target(false), "next")
            .Snapshot.ParameterGenerationId.Value;
        return (outcome, nextGenerationId);
    }

    private static PersistedResumeOutcome OutcomeOf(EducationalExecution resumed)
    {
        return new PersistedResumeOutcome(
            resumed.Snapshot.ParameterGenerationId.Value,
            resumed.Snapshot.UpdateCount,
            resumed.InitializationRecord
        );
    }

    private EducationalExecution Resume()
    {
        return EducationalExecution.ResumeTraining(
            Model(),
            Execution(false),
            EducationalExecutionTestContext.Optimizer(),
            Parameters,
            ParameterSha256,
            Descriptor,
            DescriptorSha256,
            State,
            Ledger,
            InitializationRecord,
            ResetEvent,
            ResetEventSha256
        );
    }
}
