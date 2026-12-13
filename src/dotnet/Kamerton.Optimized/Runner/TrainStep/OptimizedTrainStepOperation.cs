using System;
using System.Collections.Generic;
using System.Linq;
using System.Numerics;
using System.Text.Json;
using Kamerton.Contracts.V1;
using Kamerton.Optimized.Configuration;
using Kamerton.Optimized.Kernels;
using Kamerton.Optimized.Optimizer;
using Kamerton.Optimized.Runner.Artifact;
using Kamerton.Optimized.Runner.Executions;
using Kamerton.Optimized.Runner.Forward;
using Kamerton.Optimized.Runner.Gradient;
using Kamerton.Optimized.Runner.Snapshot;
using Kamerton.Optimized.Runner.Training;
using Kamerton.RunnerSupport;
using Kamerton.SnapshotArtifacts;

namespace Kamerton.Optimized.Runner.TrainStep;

/// <summary>
/// One authenticated executable forward/backward/update through the dotnet_optimized native owner, with atomic
/// seven-output publication.
/// </summary>
internal sealed class OptimizedTrainStepOperation : IOptimizedStateVerbOperation
{
    private OptimizedTrainStepOperation() { }

    internal static int Execute(OptimizedRunnerDispatchRequest dispatch) =>
        OptimizedStateVerbExecutor.ExecuteWithDiagnosticGuard<OptimizedTrainStepOperation>(dispatch);

    public static ConfigurationRecord Admit(EngineRequest request) => OptimizedTrainStepRequest.Admit(request);

    public static int Run<TStorage>(
        OptimizedRunnerDispatchRequest dispatch,
        ConfigurationRecord configuration,
        ref bool started,
        ref string? sourceStateConfigurationSha256
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        Dictionary<string, ArtifactReference> inputs = dispatch.Request.Inputs.ToDictionary(
            input => input.Name,
            StringComparer.Ordinal
        );
        string path = dispatch.Invocation.RequestPath;
        FreezeSelection freeze = OptimizedTrainingInputs.ReadFreeze(
            path,
            inputs["freeze_selection"],
            ParameterShapePlan.Create(configuration.ModelConfiguration)
        );
        TensorViewBinding input = OptimizedForwardInputs.Batch<TStorage>(path, inputs["input"], configuration);
        TensorViewBinding target = OptimizedForwardInputs.Batch<TStorage>(path, inputs["target"], configuration);
        OptimizedTrainingState<TStorage> owner = OptimizedTrainingInputs.Resume<TStorage>(dispatch, configuration);
        OptimizedTrainingSnapshot<TStorage> before = owner.Snapshot;
        sourceStateConfigurationSha256 = before.SourceConfigurationSha256;
        OptimizedPhaseIdentity phase = new(
            ConfigurationCodec.ComputeSha256(ConfigurationCodec.Serialize(configuration)),
            inputs["input"],
            inputs["target"],
            inputs["freeze_selection"]
        );
        JsonElement producer = SnapshotProducer.ReadActual(dispatch.Invocation.SourceContext);
        SnapshotVersions versions = SnapshotVersions.ReadEmbedded();
        started = true;
        OptimizedTrainingStepResult<TStorage> step = owner.TrainStep(
            configuration.WorkloadConfiguration!,
            input,
            target,
            inputs["input"].Sha256,
            freeze,
            phase
        );
        Publish(dispatch, configuration, owner, before, step, phase, producer, versions);
        return 0;
    }

    /// <summary>Stages the next state and the graph outputs of one completed step, then commits the report.</summary>
    private static void Publish<TStorage>(
        OptimizedRunnerDispatchRequest dispatch,
        ConfigurationRecord configuration,
        OptimizedTrainingState<TStorage> owner,
        OptimizedTrainingSnapshot<TStorage> before,
        OptimizedTrainingStepResult<TStorage> step,
        OptimizedPhaseIdentity phase,
        JsonElement producer,
        SnapshotVersions versions
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        using OptimizedExecutionCheckpoint checkpoint = owner.DumpCheckpoint();
        using ArtifactPublicationTransaction transaction = new(
            dispatch.PublicationPlan,
            new FileSystemStagedArtifactStore()
        );
        List<ArtifactReference> outputs = [];
        List<JsonElement> snapshots = [];
        foreach (OutputDeclaration output in dispatch.Request.ExpectedOutputs)
        {
            if (output.Name.StartsWith("next_", StringComparison.Ordinal))
            {
                outputs.Add(OptimizedTrainingOutputs.StageState(transaction, checkpoint, output.Name));
                continue;
            }

            SnapshotPayload payload = OptimizedTrainingOutputs.StageGraph(
                transaction,
                output.Name,
                step.Forward,
                step.Backward
            );
            outputs.Add(payload.Artifact);
            if (output.Name == "gradient_snapshot")
            {
                snapshots.Add(
                    OptimizedGradientSnapshotBinding.Create(
                        dispatch,
                        configuration,
                        before.Parameters,
                        phase.Input,
                        phase.Target,
                        payload,
                        producer,
                        versions
                    )
                );
            }
        }

        transaction.Commit(
            OptimizedTrainingReport.Create(
                dispatch,
                ProtocolConstants.SuccessStatus,
                0,
                outputs,
                snapshots: snapshots,
                updateEvidence: OptimizedTrainingOutputs.Evidence(dispatch.Request, before, step.Snapshot, outputs),
                sourceStateConfigurationSha256: before.SourceConfigurationSha256
            )
        );
    }
}
