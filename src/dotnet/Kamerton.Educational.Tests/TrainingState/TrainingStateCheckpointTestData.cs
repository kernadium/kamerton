using System;
using System.IO;
using System.Reflection;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Educational.Runner;
using Kamerton.Educational.Runner.Executions;
using Kamerton.Educational.Runner.Operation;
using Kamerton.Educational.Runner.Training;
using Kamerton.Educational.Tests.TensorPack;

namespace Kamerton.Educational.Tests.TrainingState;

internal sealed record TrainingStateCheckpointFixture(
    byte[] ParameterBytes,
    EducationalTrainingStateArtifact Artifact,
    OptimizerStateArtifactPayloads OptimizerPayloads
);

internal static class TrainingStateCheckpointTestData
{
    internal static EducationalTrainingState Owner(EducationalExecution execution)
    {
        return (EducationalTrainingState)
            typeof(EducationalExecution)
                .GetField("training", BindingFlags.Instance | BindingFlags.NonPublic)!
                .GetValue(execution)!;
    }

    internal static TrainingStateCheckpointFixture Capture(EducationalTrainingState state)
    {
        ArgumentNullException.ThrowIfNull(state);
        using InMemoryTensorPackStagedDestination parameterDestination = new(corruptReopenedBytes: false);
        using OptimizerTinyArtifactStageSet optimizerStageSet = new();
        OperationContract<EducationalTrainingStateDumpRequest, EducationalTrainingStateDumpResult> contract =
            EducationalOperationContractRegistry.Get<
                EducationalTrainingStateDumpRequest,
                EducationalTrainingStateDumpResult
            >(new("engine", "dump_state"));
        using EducationalTrainingStateDumpResult result = contract.Invoke(
            new EducationalTrainingStateDumpRequest(state, parameterDestination, optimizerStageSet)
        );
        OptimizerStateArtifactPayloads optimizerPayloads = OptimizerStateArtifactPayloads.FromSources(
            result.OptimizerSources
        );
        return new TrainingStateCheckpointFixture(
            parameterDestination.PublishedBytes,
            result.Artifact,
            optimizerPayloads
        );
    }

    internal static EducationalTrainingStateLoadRequest LoadRequest(
        EducationalTrainingState state,
        TrainingStateCheckpointFixture checkpoint
    )
    {
        ArgumentNullException.ThrowIfNull(state);
        ArgumentNullException.ThrowIfNull(checkpoint);
        return LoadRequest(state, checkpoint.ParameterBytes, checkpoint.OptimizerPayloads, checkpoint.Artifact);
    }

    internal static EducationalTrainingStateLoadRequest LoadRequest(
        EducationalTrainingState state,
        byte[] parameterBytes,
        OptimizerStateArtifactPayloads optimizerPayloads,
        EducationalTrainingStateArtifact artifact
    )
    {
        return new EducationalTrainingStateLoadRequest(
            state,
            new MemoryStream(parameterBytes, writable: false),
            optimizerPayloads.AsSources(),
            artifact
        );
    }

    internal static OptimizerStateArtifactPayloads MutateOptimizerMember(
        OptimizerStateArtifactPayloads source,
        string member
    )
    {
        byte[] descriptor = source.DescriptorBytes.ToArray();
        byte[] state = source.StateTensorPackBytes.ToArray();
        byte[] ledger = source.NeuronResetGenerationLedgerBytes.ToArray();
        byte[] selected = member switch
        {
            "optimizer" => state,
            "ledger" => ledger,
            _ => throw new ArgumentOutOfRangeException(nameof(member)),
        };
        selected[^1] ^= 1;
        return OptimizerStateArtifactPayloads.Capture(descriptor, state, ledger);
    }
}
