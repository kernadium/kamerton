using System;
using System.Collections.Generic;
using System.Linq;
using System.Text.Json;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Engine;
using Kamerton.Educational.Runner.Artifact;
using Kamerton.Educational.Runner.Executions;
using Kamerton.Educational.Runner.Forward;
using Kamerton.Educational.Runner.Graph;
using Kamerton.Educational.Runner.Optimizer;
using Kamerton.Educational.Runner.Training;
using Kamerton.RunnerSupport;
using Kamerton.RunnerSupport.Admission;
using Kamerton.RunnerSupport.RequestContracts;
using Kamerton.RunnerSupport.Session;
using Kamerton.SnapshotArtifacts;

namespace Kamerton.Educational.Runner.Train;

/// <summary>The ordinary educational train lifetime, shared by finite one-shot and load-once control paths.</summary>
internal sealed class PreparedTrainSession : IOrdinarySessionOperation
{
    private readonly RunnerInvocation invocation;
    private readonly EngineRequest request;
    private readonly string requestSha256;
    private readonly ArtifactPublicationPlan plan;
    private readonly ValidatedExecutionConfiguration execution;
    private readonly AdmittedConfiguration configuration;
    private readonly TrainSessionAllowance allowance;
    private readonly string[] freeze;
    private readonly PreparedTrainStep[] steps;
    private readonly EducationalExecution owner;
    private readonly EducationalExecutionSnapshot before;
    private readonly TrainStepWitnessRecorder witnessRecorder;
    private int completedSteps;
    private bool published;

    internal PreparedTrainSession(
        RunnerInvocation invocation,
        EngineRequest request,
        string requestSha256,
        ArtifactPublicationPlan plan,
        ValidatedExecutionConfiguration execution,
        TrainRequestContract contract,
        TrainSessionAllowance allowance
    )
    {
        this.invocation = invocation;
        this.request = request;
        this.requestSha256 = requestSha256;
        this.plan = plan;
        this.execution = execution;
        configuration = contract.Configuration;
        this.allowance = allowance;
        witnessRecorder = new TrainStepWitnessRecorder(allowance.WitnessMode);
        freeze = OptimizerFreezeSelection.Read(
            invocation.RequestPath,
            request.Inputs.Single(input => input.Name == "freeze_selection"),
            configuration.ModelConfiguration
        );
        steps = Prepare(invocation, contract);
        owner = TrainingStateInputs.Resume(invocation, request, configuration, execution);
        StateParameterAuthority.Require(invocation, request, owner);
        before = owner.Snapshot;
    }

    public int WorkLimit => allowance.WorkLimit;
    public OrdinarySessionCompletionPolicy CompletionPolicy => allowance.CompletionPolicy;
    internal string? SourceStateConfigurationSha256 => before.SourceStateConfigurationSha256;
    internal bool NumericalStarted { get; private set; }

    public void Run(int workCount)
    {
        allowance.RequireCanRun(
            new TrainSessionProgress(CompletedSteps: completedSteps, Published: published),
            workCount
        );
        NumericalStarted = true;
        for (int index = 0; index < workCount; index++)
        {
            PreparedTrainStep step = steps[completedSteps % steps.Length];
            ParameterGenerationId incoming = owner.Snapshot.ParameterGenerationId;
            EducationalExecutionStepResult result = owner.TrainStep(
                configuration.WorkloadConfiguration!,
                step.Input,
                step.Target,
                step.References.Input.Sha256,
                freeze
            );
            witnessRecorder.Record(
                new TrainStepWitnessInput(
                    StepOrdinal: step.References.Ordinal,
                    Input: step.References.Input,
                    Target: step.References.Target,
                    Loss: result.Backward.Loss,
                    IncomingGeneration: incoming,
                    OutgoingGeneration: result.Snapshot.ParameterGenerationId
                )
            );
            completedSteps = checked(completedSteps + 1);
        }
    }

    internal void Publish()
    {
        allowance.RequireCanPublish(new TrainSessionProgress(CompletedSteps: completedSteps, Published: published));
        IReadOnlyList<JsonElement> trainSteps = witnessRecorder.Build();
        using EducationalExecutionCheckpoint checkpoint = owner.DumpState();
        using ArtifactPublicationTransaction transaction = new(plan, new FileSystemStagedArtifactStore());
        IReadOnlyList<ArtifactReference> outputs = TrainingStateOutputs.Stage(transaction, checkpoint);
        transaction.Commit(
            GraphOperationReport.Create(
                request,
                requestSha256,
                execution,
                ProtocolConstants.SuccessStatus,
                ProtocolConstants.SuccessExitCode,
                outputs,
                null,
                updateEvidence: TrainingStateOutputs.Evidence(
                    request,
                    before,
                    owner.Snapshot,
                    outputs,
                    checked((ulong)completedSteps)
                ),
                sourceStateConfigurationSha256: before.SourceStateConfigurationSha256,
                trainSteps: trainSteps
            )
        );
        published = true;
    }

    public ArtifactReference Finish()
    {
        Publish();
        return ArtifactPath.PublishedSessionReport(invocation.RequestPath, plan);
    }

    internal int Failure(Exception error)
    {
        return GraphOperationReport.StateFailure(
            request,
            requestSha256,
            plan,
            execution,
            error,
            NumericalStarted,
            before.SourceStateConfigurationSha256
        );
    }

    public void Dispose()
    {
        // This ordinary owner holds managed tensors only. Disposal never publishes or resets state.
    }

    private static PreparedTrainStep[] Prepare(RunnerInvocation invocation, TrainRequestContract contract)
    {
        List<PreparedTrainStep> prepared = [];
        ModelConfiguration model = contract.Configuration.ModelConfiguration;
        WorkloadConfiguration workload = contract.Configuration.WorkloadConfiguration!;
        foreach (TrainInputPair pair in contract.Steps)
        {
            TensorView input = ForwardTensorInputs.ReadBatch(
                invocation.RequestPath,
                pair.Input,
                model,
                workload,
                "input"
            );
            TensorView target = ForwardTensorInputs.ReadBatch(
                invocation.RequestPath,
                pair.Target,
                model,
                workload,
                "target"
            );
            Loss.RequireTarget(model, workload, target);
            prepared.Add(new PreparedTrainStep(pair, input, target));
        }
        return [.. prepared];
    }
}
