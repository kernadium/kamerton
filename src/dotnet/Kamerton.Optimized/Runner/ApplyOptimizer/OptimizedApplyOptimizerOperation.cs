using System.Collections.Generic;
using System.Linq;
using System.Numerics;
using Kamerton.Contracts.V1;
using Kamerton.Optimized.Configuration;
using Kamerton.Optimized.Engine;
using Kamerton.Optimized.Optimizer;
using Kamerton.Optimized.Runner.Artifact;
using Kamerton.Optimized.Runner.Executions;
using Kamerton.Optimized.Runner.Gradient;
using Kamerton.Optimized.Runner.Training;
using Kamerton.RunnerSupport;

namespace Kamerton.Optimized.Runner.ApplyOptimizer;

/// <summary>
/// One private optimizer update from supplied authenticated gradients; never executes a graph or constructs a batch.
/// </summary>
internal sealed class OptimizedApplyOptimizerOperation : IOptimizedStateVerbOperation
{
    private OptimizedApplyOptimizerOperation() { }

    internal static int Execute(OptimizedRunnerDispatchRequest dispatch) =>
        OptimizedStateVerbExecutor.Execute<OptimizedApplyOptimizerOperation>(dispatch);

    public static ConfigurationRecord Admit(EngineRequest request) => OptimizedApplyOptimizerRequest.Admit(request);

    public static int Run<TStorage>(
        OptimizedRunnerDispatchRequest dispatch,
        ConfigurationRecord configuration,
        ref bool started,
        ref string? sourceStateConfigurationSha256
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        FreezeSelection freeze = OptimizedTrainingInputs.ReadFreeze(
            dispatch.Invocation.RequestPath,
            dispatch.Request.Inputs.Single(input => input.Name == "freeze_selection"),
            ParameterShapePlan.Create(configuration.ModelConfiguration)
        );
        // This private owner is never exposed until the supplied gradient report joins its descriptor generation and
        // exact fingerprint.
        OptimizedTrainingState<TStorage> owner = OptimizedTrainingInputs.Resume<TStorage>(
            dispatch,
            configuration,
            gradientAuthority: true
        );
        OptimizedTrainingSnapshot<TStorage> before = owner.Snapshot;
        (OptimizedGradientRegistry gradients, OptimizedPhaseIdentity phase) = OptimizedGradientSnapshotAdmission.Read(
            dispatch,
            configuration,
            before.Parameters
        );
        sourceStateConfigurationSha256 = before.SourceConfigurationSha256;
        started = true;
        OptimizedTrainingSnapshot<TStorage> after = owner.ApplyOptimizer(gradients, freeze, phase);
        using OptimizedExecutionCheckpoint checkpoint = owner.DumpCheckpoint();
        using ArtifactPublicationTransaction transaction = new(
            dispatch.PublicationPlan,
            new FileSystemStagedArtifactStore()
        );
        List<ArtifactReference> outputs = [];
        foreach (OutputDeclaration output in dispatch.Request.ExpectedOutputs)
        {
            outputs.Add(OptimizedTrainingOutputs.StageState(transaction, checkpoint, output.Name));
        }

        transaction.Commit(
            OptimizedTrainingReport.Create(
                dispatch,
                ProtocolConstants.SuccessStatus,
                0,
                outputs,
                updateEvidence: OptimizedTrainingOutputs.Evidence(dispatch.Request, before, after, outputs),
                sourceStateConfigurationSha256: before.SourceConfigurationSha256
            )
        );
        return 0;
    }
}
