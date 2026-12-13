using System;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Optimized.Engine.Parameter;

namespace Kamerton.Optimized.Runner.Optimizer;

/// <summary>Adapts the dotnet_optimized engine's private replacement builder to the optimizer write port.</summary>
internal sealed class OptimizerParameterUpdateTransactionAdapter : IOptimizerParameterUpdateTransaction, IDisposable
{
    private readonly OptimizedParameterUpdate update;

    internal OptimizerParameterUpdateTransactionAdapter(
        OptimizedParameterRegistry source,
        string? transactionIdentity = null
    )
    {
        ArgumentNullException.ThrowIfNull(source);
        update = new OptimizedParameterUpdate(source, transactionIdentity);
        SourceParameterGenerationId = OptimizerParameterGenerationId.Parse(source.ParameterGenerationId.Value);
    }

    internal OptimizerParameterUpdateTransactionAdapter(
        OptimizedParameterRegistry source,
        Func<string> resolveTransactionIdentity
    )
    {
        ArgumentNullException.ThrowIfNull(source);
        ArgumentNullException.ThrowIfNull(resolveTransactionIdentity);
        update = new OptimizedParameterUpdate(source, resolveTransactionIdentity);
        SourceParameterGenerationId = OptimizerParameterGenerationId.Parse(source.ParameterGenerationId.Value);
    }

    public OptimizerParameterGenerationId SourceParameterGenerationId { get; }

    public void WriteParameterBlock(int parameterIndex, ulong elementOffset, ReadOnlySpan<float> values)
    {
        update.Write(parameterIndex, elementOffset, values);
    }

    public IOptimizerParameterSource Complete(OptimizerParameterGenerationId? resetGeneration = null)
    {
        return new OptimizerParameterSourceAdapter(
            update.Complete(resetGeneration is null ? null : ParameterGenerationId.Parse(resetGeneration.Value))
        );
    }

    public void Dispose()
    {
        update.Dispose();
    }
}
