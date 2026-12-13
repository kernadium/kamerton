using System;
using System.Collections.Generic;
using System.Linq;
using Kamerton.Contracts.V1;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Engine.Parameter;
using Kamerton.Educational.Runner.Artifact;
using Kamerton.Educational.Runner.Executions;
using Kamerton.Educational.Runner.Graph;
using Kamerton.RunnerSupport;
using Kamerton.RunnerSupport.Admission;
using Kamerton.RunnerSupport.Session;

namespace Kamerton.Educational.Runner.Forward;

/// <summary>The ordinary finite output-only input cycle, retaining one native graph owner until publication.</summary>
internal sealed class PreparedForwardSession : IOrdinarySessionOperation
{
    private readonly RunnerInvocation invocation;
    private readonly EngineRequest request;
    private readonly string requestSha256;
    private readonly ArtifactPublicationPlan plan;
    private readonly ValidatedExecutionConfiguration execution;
    private readonly AdmittedConfiguration configuration;
    private readonly ForwardSequenceInput<TensorView>[] inputs;
    private readonly EducationalExecution owner;
    private TensorView? final;
    private int completed;
    private bool published;

    internal PreparedForwardSession(
        RunnerInvocation invocation,
        EngineRequest request,
        string requestSha256,
        ArtifactPublicationPlan plan,
        ValidatedExecutionConfiguration execution,
        AdmittedConfiguration configuration,
        int workLimit
    )
    {
        this.invocation = invocation;
        this.request = request;
        this.requestSha256 = requestSha256;
        this.plan = plan;
        this.execution = execution;
        this.configuration = configuration;
        WorkLimit = workLimit;
        IReadOnlyList<ArtifactReference> sources = ForwardSequenceContract.OrderedInputs(request);
        ParameterRegistry parameters = GraphParameterInputs.Read(invocation, request, configuration.ModelConfiguration);
        inputs =
        [
            .. sources.Select(source => new ForwardSequenceInput<TensorView>(
                ForwardTensorInputs.ReadBatch(
                    invocation.RequestPath,
                    source,
                    configuration.ModelConfiguration,
                    configuration.WorkloadConfiguration!,
                    "input"
                ),
                source.Sha256
            )),
        ];
        owner = EducationalExecution.AdoptGraphParameters(
            configuration.ModelConfiguration,
            request.RequestedExecution,
            parameters
        );
    }

    public int WorkLimit { get; }
    public OrdinarySessionCompletionPolicy CompletionPolicy =>
        OrdinarySessionCompletionPolicy.PositivePrefixWithinLimit;

    public void Run(int workCount)
    {
        if (published || workCount < 1 || workCount > WorkLimit - completed)
        {
            throw new ArgumentException("Ordinary forward work must fit the remaining authenticated cycle allowance.");
        }
        final = ForwardSequenceExecution.PredictRange(inputs, completed, workCount, (batch, identity) =>
            owner.Predict(configuration.WorkloadConfiguration!, batch, identity)
        );
        completed = checked(completed + workCount);
    }

    internal void Publish(bool allowPartialPrefix = false)
    {
        if (
            published
            || completed < 1
            || completed > WorkLimit
            || final is null
            || (!allowPartialPrefix && completed != WorkLimit)
        )
        {
            throw new ArgumentException(
                allowPartialPrefix
                    ? "Ordinary forward session publication requires a positive authenticated prefix once."
                    : "Ordinary forward publication requires its complete authenticated count once."
            );
        }
        using ArtifactPublicationTransaction transaction = new(plan, new FileSystemStagedArtifactStore());
        ArtifactReference artifact = ForwardTensorArtifacts.Stage(transaction, "output", final);
        transaction.Commit(
            GraphOperationReport.Create(
                request,
                requestSha256,
                execution,
                ProtocolConstants.SuccessStatus,
                ProtocolConstants.SuccessExitCode,
                [artifact],
                null
            )
        );
        published = true;
    }

    public ArtifactReference Finish()
    {
        Publish(allowPartialPrefix: true);
        return ArtifactPath.PublishedSessionReport(invocation.RequestPath, plan);
    }

    internal int Failure(Exception error)
    {
        return ForwardOperation.Failure(request, requestSha256, plan, execution, error);
    }

    public void Dispose()
    {
        // The graph-only owner retains managed parameters; disposal never predicts or publishes.
    }
}
