using System;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.Diagnostics;
using Kamerton.Optimized.Configuration;
using Kamerton.Optimized.Kernels;
using Kamerton.Optimized.Runner.Executions;
using Kamerton.Optimized.Tests.Graph;
using Kamerton.Optimized.Tests.Optimizer;
using Kamerton.TestSupport.Execution;
using static Kamerton.Optimized.Tests.Executions.OptimizedExecutionTestContext;

namespace Kamerton.Optimized.Tests.Executions;

/// <summary>Public persisted restart authenticates source lineage and keeps producing provenance distinct.</summary>
public sealed class OptimizedExecutionResumeTests : ExecutionResumeSuite
{
    internal override CompatibleResumeSession OpenCompatibleResumeSession(OptimizerConfiguration targetOptimizer)
    {
        OptimizedExecution<float> source = Training<float>();
        _ = source.TrainStep(Workload(Input()), Input(), Target<float>(false), "source");
        OptimizedExecutionCheckpoint checkpoint = source.DumpState();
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
        OptimizedExecution<float> source,
        OptimizedExecutionCheckpoint checkpoint,
        OptimizerConfiguration targetOptimizer
    )
    {
        OptimizedExecution<float> destination = InitializedTraining<float>(
            Model(),
            Execution<float>(),
            targetOptimizer,
            0x456UL
        );
        string destinationSeed = destination.InitializationRecord!.ParameterSeed;
        OptimizedExecutionSnapshot loaded = destination.LoadState(checkpoint);
        OptimizedExecution<float> resumed = OptimizedExecutionPublicConsumer.Resume<float>(
            checkpoint,
            Model(),
            Execution<float>(),
            targetOptimizer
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
                using OptimizedExecutionCheckpoint noOp = resumed.DumpState();
                return (noOp.ConfigurationSha256, PersistedExecutionInputs.ReadMember(noOp.OpenOptimizerDescriptor));
            },
            () =>
            {
                string consumed = resumed
                    .TrainStep(Workload(Input()), Input(), Target<float>(false), "target")
                    .SourceStateConfigurationSha256!;
                ConfigurationRecord producing = ConfigurationRecord.Create(
                    Model(),
                    Workload(Input()),
                    targetOptimizer,
                    Execution<float>()
                );
                using OptimizedExecutionCheckpoint produced = resumed.DumpState();
                return (
                    consumed,
                    ConfigurationCodec.ComputeSha256(ConfigurationCodec.Serialize(producing)),
                    produced.ConfigurationSha256
                );
            },
            () =>
            {
                string consumed = resumed
                    .ResetNeurons([new NeuronCoordinate(0, 1)], OptimizerFacadeTestContext.ActionSha256)
                    .SourceStateConfigurationSha256!;
                ConfigurationRecord producing = ConfigurationRecord.Create(
                    Model(),
                    null,
                    targetOptimizer,
                    Execution<float>()
                );
                using OptimizedExecutionCheckpoint produced = resumed.DumpState();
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
        OptimizedExecution<float> source = Training<float>();
        _ = source.ResetNeurons([new NeuronCoordinate(0, 1)], OptimizerFacadeTestContext.ActionSha256);
        _ = source.TrainStep(Workload(Input()), Input(), Target<float>(false), "after-reset");
        OptimizedExecutionPersistedInputs saved;
        using (OptimizedExecutionCheckpoint checkpoint = source.DumpState())
        {
            saved = new OptimizedExecutionPersistedInputs(checkpoint);
        }

        string sourceGenerationId = source.Snapshot.ParameterGenerationId.Value;
        string sourceNextGenerationId = source
            .TrainStep(Workload(Input()), Input(), Target<float>(false), "next")
            .Snapshot.ParameterGenerationId.Value;
        return (sourceGenerationId, source.InitializationRecord!, sourceNextGenerationId, saved);
    }

    internal override (
        PersistedExecutionInputs Saved,
        Func<ulong?> ReloadSourceUpdateCount,
        IDisposable Cleanup
    ) CreateResetTamperScenario()
    {
        OptimizedExecution<float> source = Training<float>();
        _ = source.ResetNeurons([new NeuronCoordinate(0, 1)], OptimizerFacadeTestContext.ActionSha256);
        OptimizedExecutionCheckpoint checkpoint = source.DumpState();
        try
        {
            return (
                new OptimizedExecutionPersistedInputs(checkpoint),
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
        OptimizedExecution<float> source = Training<float>();
        _ = source.TrainStep(Workload(Input()), Input(), Target<float>(false), "saved");
        using OptimizedExecutionCheckpoint checkpoint = source.DumpState();
        return (source.Snapshot.ParameterGenerationId.Value, new OptimizedExecutionPersistedInputs(checkpoint));
    }

    internal override PersistedExecutionInputs CreateFreshInputs()
    {
        using OptimizedExecutionCheckpoint checkpoint = Training<float>().DumpState();
        return new OptimizedExecutionPersistedInputs(checkpoint);
    }

    internal static TensorViewBinding Input()
    {
        return View<float>(OptimizedGraphKnownAnswerData.Input, 2, 2);
    }
}

/// <summary>The optimized engine's checkpoint members and restart behind the shared persisted-input edits.</summary>
internal sealed class OptimizedExecutionPersistedInputs(OptimizedExecutionCheckpoint checkpoint)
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
        OptimizedExecution<float> resumed = Resume();
        PersistedResumeOutcome outcome = OutcomeOf(resumed);
        TensorViewBinding input = OptimizedExecutionResumeTests.Input();
        string nextGenerationId = resumed
            .TrainStep(Workload(input), input, Target<float>(false), "next")
            .Snapshot.ParameterGenerationId.Value;
        return (outcome, nextGenerationId);
    }

    private static PersistedResumeOutcome OutcomeOf(OptimizedExecution<float> resumed)
    {
        return new PersistedResumeOutcome(
            resumed.Snapshot.ParameterGenerationId.Value,
            resumed.Snapshot.UpdateCount,
            resumed.InitializationRecord
        );
    }

    private OptimizedExecution<float> Resume()
    {
        return OptimizedExecution.ResumeTraining<float>(
            Model(),
            Execution<float>(),
            OptimizerFacadeTestContext.Optimizer(),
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
