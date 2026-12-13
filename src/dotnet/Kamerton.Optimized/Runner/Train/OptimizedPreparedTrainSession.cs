using System;
using System.Collections.Generic;
using System.Linq;
using System.Numerics;
using System.Text.Json;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1;
using Kamerton.Optimized.Configuration;
using Kamerton.Optimized.Optimizer;
using Kamerton.Optimized.Runner.Artifact;
using Kamerton.Optimized.Runner.Executions;
using Kamerton.Optimized.Runner.Forward;
using Kamerton.Optimized.Runner.Training;
using Kamerton.RunnerSupport;
using Kamerton.RunnerSupport.RequestContracts;
using Kamerton.RunnerSupport.Session;
using Kamerton.SnapshotArtifacts;

namespace Kamerton.Optimized.Runner.Train;

/// <summary>
/// One ordinary loaded owner, ordered operands and complete native evidence; publication remains report-last.
/// </summary>
internal sealed class OptimizedPreparedTrainSession<TStorage> : IOrdinarySessionOperation
    where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
{
    private readonly OptimizedRunnerDispatchRequest dispatch;
    private readonly ConfigurationRecord configuration;
    private readonly TrainSessionAllowance allowance;
    private readonly FreezeSelection freeze;
    private readonly ArtifactReference freezeArtifact;
    private readonly OptimizedPreparedTrainPair[] steps;
    private readonly OptimizedTrainingState<TStorage> owner;
    private readonly OptimizedTrainingSnapshot<TStorage> before;
    private readonly string configurationSha256;
    private readonly TrainStepWitnessRecorder witnessRecorder;
    private int completedSteps;
    private bool published;

    internal OptimizedPreparedTrainSession(
        OptimizedRunnerDispatchRequest dispatch,
        OptimizedTrainRequest contract,
        TrainSessionAllowance allowance
    )
    {
        this.dispatch = dispatch;
        configuration = contract.Configuration;
        this.allowance = allowance;
        witnessRecorder = new TrainStepWitnessRecorder(allowance.WitnessMode);
        string path = dispatch.Invocation.RequestPath;
        freezeArtifact = dispatch.Request.Inputs.Single(input => input.Name == "freeze_selection");
        freeze = OptimizedTrainingInputs.ReadFreeze(
            path,
            freezeArtifact,
            ParameterShapePlan.Create(configuration.ModelConfiguration)
        );
        steps =
        [
            .. contract.Steps.Select(pair => new OptimizedPreparedTrainPair(
                pair,
                OptimizedForwardInputs.Batch<TStorage>(path, pair.Input, configuration, "input"),
                OptimizedForwardInputs.Batch<TStorage>(path, pair.Target, configuration, "target")
            )),
        ];
        owner = OptimizedTrainingInputs.Resume<TStorage>(dispatch, configuration);
        before = owner.Snapshot;
        configurationSha256 = ConfigurationCodec.ComputeSha256(ConfigurationCodec.Serialize(configuration));
    }

    public int WorkLimit => allowance.WorkLimit;
    public OrdinarySessionCompletionPolicy CompletionPolicy => allowance.CompletionPolicy;
    internal string SourceStateConfigurationSha256 => before.SourceConfigurationSha256;
    internal bool NumericalStarted { get; private set; }

    public void Run(int workCount)
    {
        allowance.RequireCanRun(
            new TrainSessionProgress(CompletedSteps: completedSteps, Published: published),
            workCount
        );
        NumericalStarted = true;
        for (int stepIndex = 0; stepIndex < workCount; stepIndex++)
        {
            OptimizedPreparedTrainPair step = steps[completedSteps % steps.Length];
            ParameterGenerationId incoming = owner.Snapshot.Parameters.ParameterGenerationId;
            OptimizedPhaseIdentity phase = new(
                configurationSha256,
                step.References.Input,
                step.References.Target,
                freezeArtifact
            );
            OptimizedTrainingStepResult<TStorage> result = owner.TrainStep(
                configuration.WorkloadConfiguration!,
                step.Input,
                step.Target,
                step.References.Input.Sha256,
                freeze,
                phase
            );
            witnessRecorder.Record(
                new TrainStepWitnessInput(
                    StepOrdinal: step.References.Ordinal,
                    Input: step.References.Input,
                    Target: step.References.Target,
                    Loss: result.Backward.Loss.Values[0],
                    IncomingGeneration: incoming,
                    OutgoingGeneration: result.Snapshot.Parameters.ParameterGenerationId
                )
            );
            completedSteps = checked(completedSteps + 1);
        }
    }

    internal void Publish()
    {
        allowance.RequireCanPublish(new TrainSessionProgress(CompletedSteps: completedSteps, Published: published));
        IReadOnlyList<JsonElement> trainSteps = witnessRecorder.Build();
        using OptimizedExecutionCheckpoint checkpoint = owner.DumpCheckpoint();
        using ArtifactPublicationTransaction transaction = new(
            dispatch.PublicationPlan,
            new FileSystemStagedArtifactStore()
        );
        ArtifactReference[] outputs =
        [
            .. dispatch.Request.ExpectedOutputs.Select(output =>
                OptimizedTrainingOutputs.StageState(transaction, checkpoint, output.Name)
            ),
        ];
        transaction.Commit(
            OptimizedTrainingReport.Create(
                dispatch,
                ProtocolConstants.SuccessStatus,
                0,
                outputs,
                updateEvidence: OptimizedTrainingOutputs.Evidence(
                    dispatch.Request,
                    before,
                    owner.Snapshot,
                    outputs,
                    checked((ulong)completedSteps)
                ),
                sourceStateConfigurationSha256: before.SourceConfigurationSha256,
                trainSteps: trainSteps
            )
        );
        published = true;
    }

    public ArtifactReference Finish()
    {
        Publish();
        return ArtifactPath.PublishedSessionReport(dispatch.Invocation.RequestPath, dispatch.PublicationPlan);
    }

    internal int Failure(Exception error)
    {
        return OptimizedTrainingReport.Failure(dispatch, error, NumericalStarted, before.SourceConfigurationSha256);
    }

    public void Dispose()
    {
        // This ordinary owner holds managed tensors only. Disposal never publishes or resets state.
    }
}
