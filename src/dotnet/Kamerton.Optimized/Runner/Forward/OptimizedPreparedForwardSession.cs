using System;
using System.Collections.Generic;
using System.Linq;
using System.Numerics;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1;
using Kamerton.Optimized.Configuration;
using Kamerton.Optimized.Engine.Parameter;
using Kamerton.Optimized.Kernels;
using Kamerton.Optimized.Runner.Artifact;
using Kamerton.Optimized.Runner.Executions;
using Kamerton.RunnerSupport;
using Kamerton.RunnerSupport.Session;

namespace Kamerton.Optimized.Runner.Forward;

/// <summary>The existing output-only forward cycle over one loaded graph-only native owner.</summary>
internal sealed class OptimizedPreparedForwardSession<TStorage> : IOrdinarySessionOperation
    where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
{
    private readonly OptimizedRunnerDispatchRequest dispatch;
    private readonly ForwardSequenceInput<PredictionInput>[] inputs;
    private readonly OptimizedPreparedPrediction<TStorage> prediction;
    private readonly Func<PredictionInput, string, int> predict;
    private readonly TensorShape outputShape;
    private TStorage[] final;
    private int completed;
    private bool published;
    private bool disposed;

    private readonly record struct PredictionInput(TensorViewBinding Batch, BatchIdentity Identity);

    internal OptimizedPreparedForwardSession(
        OptimizedRunnerDispatchRequest dispatch,
        ConfigurationRecord configuration,
        int workLimit
    )
    {
        this.dispatch = dispatch;
        IReadOnlyList<ArtifactReference> sources = ForwardSequenceContract.OrderedInputs(dispatch.Request);
        WorkLimit = workLimit;
        OptimizedParameterRegistry parameters = OptimizedParameterAuthority.ReadGraph(dispatch, configuration);
        inputs =
        [
            .. sources.Select(source => new ForwardSequenceInput<PredictionInput>(
                new(
                    OptimizedForwardInputs.Batch<TStorage>(
                        dispatch.Invocation.RequestPath,
                        source,
                        configuration,
                        "input"
                    ),
                    BatchIdentity.Parse(source.Sha256)
                ),
                source.Sha256
            )),
        ];
        OptimizedExecution<TStorage> owner = new(configuration, parameters, null, null, null);
        prediction = owner.PreparePrediction(configuration.WorkloadConfiguration!);
        outputShape = new([
            (ulong)configuration.WorkloadConfiguration!.BatchSize,
            (ulong)configuration.ModelConfiguration.OutputWidth,
        ]);
        final = FloatTensor<TStorage>.Allocate(outputShape, "Prediction publication");
        predict = PredictBatch;
    }

    public int WorkLimit { get; }
    public OrdinarySessionCompletionPolicy CompletionPolicy =>
        OrdinarySessionCompletionPolicy.PositivePrefixWithinLimit;

    public void Run(int workCount)
    {
        ObjectDisposedException.ThrowIf(disposed, this);
        if (published || workCount < 1 || workCount > WorkLimit - completed)
        {
            throw new ArgumentException("Ordinary forward work must fit the remaining authenticated cycle allowance.");
        }
        _ = ForwardSequenceExecution.PredictRange(inputs, completed, workCount, predict);
        completed = checked(completed + workCount);
    }

    internal void Publish(bool allowPartialPrefix = false)
    {
        ObjectDisposedException.ThrowIf(disposed, this);
        if (published || completed < 1 || completed > WorkLimit || (!allowPartialPrefix && completed != WorkLimit))
        {
            throw new ArgumentException(
                allowPartialPrefix
                    ? "Ordinary forward session publication requires a positive authenticated prefix once."
                    : "Ordinary forward publication requires its complete authenticated count once."
            );
        }
        using ArtifactPublicationTransaction transaction = new(
            dispatch.PublicationPlan,
            new FileSystemStagedArtifactStore()
        );
        ArtifactReference output = OptimizedForwardOutputs.Stage(
            transaction,
            "output",
            new FloatTensor<TStorage>(final, outputShape)
        );
        transaction.Commit(
            OptimizedForwardOperation.Report(
                dispatch,
                ProtocolConstants.SuccessStatus,
                ProtocolConstants.SuccessExitCode,
                [output]
            )
        );
        published = true;
    }

    public ArtifactReference Finish()
    {
        Publish(allowPartialPrefix: true);
        return ArtifactPath.PublishedSessionReport(dispatch.Invocation.RequestPath, dispatch.PublicationPlan);
    }

    internal int Failure(Exception error)
    {
        return OptimizedForwardOperation.Failure(dispatch, error);
    }

    public void Dispose()
    {
        prediction.Dispose();
        disposed = true;
        final = [];
    }

    private int PredictBatch(PredictionInput input, string identity)
    {
        if (!string.Equals(input.Identity.Value, identity, StringComparison.Ordinal))
        {
            throw new ArgumentException("Prepared input identity differs from the ordinary cycle.");
        }
        prediction.PredictInto(input.Batch, input.Identity, final);
        return 0;
    }
}
