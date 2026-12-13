using System;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Educational.Engine.Parameter;
using Kamerton.OptimizerSupport;

namespace Kamerton.Educational.Runner.Optimizer;

/// <summary>Composes an engine-owned update with the optimizer-owned transaction port.</summary>
internal sealed class OptimizerParameterUpdateTransactionAdapter : IOptimizerParameterUpdateTransaction
{
    private readonly OptimizerParameterGenerationId sourceParameterGenerationId;
    private readonly ParameterRegistryUpdate update;
    private readonly string? transactionIdentity;

    internal OptimizerParameterUpdateTransactionAdapter(
        ParameterRegistry sourceRegistry,
        string? transactionIdentity = null
    )
    {
        ArgumentNullException.ThrowIfNull(sourceRegistry);
        update = ParameterRegistryUpdate.Begin(sourceRegistry);
        this.transactionIdentity = transactionIdentity;
        sourceParameterGenerationId = OptimizerParameterGenerationId.Parse(update.SourceParameterGenerationId.Value);
    }

    OptimizerParameterGenerationId IOptimizerParameterUpdateTransaction.SourceParameterGenerationId =>
        sourceParameterGenerationId;

    void IOptimizerParameterBlockWriter.WriteParameterBlock(
        int parameterIndex,
        ulong elementOffset,
        ReadOnlySpan<float> values
    )
    {
        try
        {
            update.WriteParameterBlock(parameterIndex, elementOffset, values);
        }
        catch (ParameterRegistryException error)
        {
            throw new OptimizerException(error.Message, error);
        }
    }

    IOptimizerParameterSource IOptimizerParameterUpdateTransaction.Complete(
        OptimizerParameterGenerationId? resetGeneration
    )
    {
        try
        {
            ParameterRegistry registry = update.Complete(transactionIdentity);
            if (resetGeneration is not null)
            {
                registry = registry.RestoreGeneration(
                    Kamerton.Contracts.Semantics.ParameterGenerationId.Parse(resetGeneration.Value)
                );
            }
            return new OptimizerParameterSourceAdapter(registry);
        }
        catch (ParameterRegistryException error)
        {
            throw new OptimizerException(error.Message, error);
        }
    }
}
