using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Numerics;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Diagnostics;
using Kamerton.Optimized.Configuration;
using Kamerton.Optimized.Runner.Artifact;
using Kamerton.Optimized.Runner.Executions;
using Kamerton.Optimized.Runner.Training;
using Kamerton.RunnerSupport;
using Kamerton.RunnerSupport.RequestContracts;

namespace Kamerton.Optimized.Runner.Reset;

/// <summary>One native PRNG reset transaction, published with its actual five checkpoint/event members.</summary>
internal sealed class OptimizedResetOperation : IOptimizedStateVerbOperation
{
    private OptimizedResetOperation() { }

    internal static int Execute(OptimizedRunnerDispatchRequest dispatch) =>
        OptimizedStateVerbExecutor.ExecuteWithDiagnosticGuard<OptimizedResetOperation>(dispatch);

    public static ConfigurationRecord Admit(EngineRequest request) => OptimizedResetRequest.Admit(request);

    public static int Run<TStorage>(
        OptimizedRunnerDispatchRequest dispatch,
        ConfigurationRecord configuration,
        ref bool started,
        ref string? sourceStateConfigurationSha256
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        ArtifactReference selection = dispatch.Request.Inputs.Single(input => input.Name == "reset_selection");
        IReadOnlyList<NeuronCoordinate> coordinates = ResetSelection.Read(
            dispatch.Invocation.RequestPath,
            selection,
            configuration.ModelConfiguration
        );
        OptimizedTrainingState<TStorage> owner = OptimizedTrainingInputs.Resume<TStorage>(dispatch, configuration);
        OptimizedTrainingSnapshot<TStorage> before = owner.Snapshot;
        sourceStateConfigurationSha256 = before.SourceConfigurationSha256;
        started = true;
        _ = owner.ResetNeurons(coordinates, dispatch.RequestSha256, null);
        if (
            owner.Snapshot.OptimizerState.CohortAges.UpdateCount != before.OptimizerState.CohortAges.UpdateCount
            || owner.Snapshot.Parameters.ParameterGenerationId == before.Parameters.ParameterGenerationId
        )
        {
            throw new InvalidOperationException("Reset must advance parameter generation without an optimizer update.");
        }

        using OptimizedExecutionCheckpoint checkpoint = owner.DumpCheckpoint();
        if (checkpoint.LastResetEventPayload.IsEmpty)
        {
            throw new InvalidOperationException("Reset must retain its actual event.");
        }

        using ArtifactPublicationTransaction transaction = new(
            dispatch.PublicationPlan,
            new FileSystemStagedArtifactStore()
        );
        using MemoryStream resetEvent = new(checkpoint.LastResetEventPayload.ToArray(), writable: false);
        List<ArtifactReference> outputs = [];
        foreach (OutputDeclaration output in dispatch.Request.ExpectedOutputs)
        {
            outputs.Add(
                output.Name == "neuron_reset_event"
                    ? transaction.StageOutput(output.Name, resetEvent, checked((ulong)resetEvent.Length))
                    : OptimizedTrainingOutputs.StageState(transaction, checkpoint, output.Name)
            );
        }

        transaction.Commit(
            OptimizedTrainingReport.Create(
                dispatch,
                ProtocolConstants.SuccessStatus,
                0,
                outputs,
                sourceStateConfigurationSha256: before.SourceConfigurationSha256
            )
        );
        return 0;
    }
}
