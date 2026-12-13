using System;
using System.Collections.Generic;
using System.Threading;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Kernels;

namespace Kamerton.Educational.Engine.ActivationCaches;

/// <summary>Forward intermediates retained for the matching reverse evaluation of one block.</summary>
internal sealed record BlockActivationRecord(
    int BlockNumber,
    TensorView ResidualStream,
    TensorView NormalizationScale,
    TensorView MeanSquare,
    TensorView InverseRootMeanSquare,
    TensorView Normalized,
    TensorView UpProjection,
    TensorView GateProjection,
    TensorView GatedActivation,
    TensorView NextResidualStream
)
{
    /// <summary>
    /// Names the typed stage boundaries instead of accepting nine interchangeable tensors at the math site.
    /// </summary>
    internal BlockActivationRecord(int blockNumber, in BlockForwardValues values)
        : this(
            blockNumber,
            values.Normalization.ResidualStream,
            values.Normalization.NormalizationScale,
            values.Normalized.MeanSquare,
            values.Normalized.InverseRootMeanSquare,
            values.Normalized.Values,
            values.Signals.UpProjection,
            values.Signals.GateProjection,
            values.Activation.Values,
            values.Next.Values
        ) { }
}

/// <summary>Forward intermediates retained for the final RMS normalization.</summary>
internal sealed record FinalNormalizationActivationRecord(
    TensorView ResidualStream,
    TensorView NormalizationScale,
    TensorView MeanSquare,
    TensorView InverseRootMeanSquare,
    TensorView Normalized
);

/// <summary>
/// Engine-owned, parameter-generation-bound forward cache with one-use reverse authority.
/// Its tensor views expose no writable storage and all activation outputs are fresh allocations.
/// </summary>
internal sealed class ActivationCache
{
    private readonly ModelConfiguration configuration;
    private readonly WorkloadConfiguration workload;
    private int consumed;

    internal ActivationCache(
        ModelConfiguration configuration,
        WorkloadConfiguration workload,
        EducationalExecutionProfile profile,
        ParameterGenerationId parameterGenerationId,
        BatchIdentity batchIdentity,
        TensorView input,
        TensorView output,
        BlockActivationRecord[] blocks,
        FinalNormalizationActivationRecord finalNormalization
    )
    {
        this.configuration = configuration ?? throw new ArgumentNullException(nameof(configuration));
        this.workload = workload ?? throw new ArgumentNullException(nameof(workload));
        Profile = profile;
        ParameterGenerationId = parameterGenerationId ?? throw new ArgumentNullException(nameof(parameterGenerationId));
        BatchIdentity = batchIdentity ?? throw new ArgumentNullException(nameof(batchIdentity));
        Input = input ?? throw new ArgumentNullException(nameof(input));
        Output = output ?? throw new ArgumentNullException(nameof(output));
        Blocks = blocks is null
            ? throw new ArgumentNullException(nameof(blocks))
            : Array.AsReadOnly((BlockActivationRecord[])blocks.Clone());
        FinalNormalization = finalNormalization ?? throw new ArgumentNullException(nameof(finalNormalization));
    }

    internal BatchIdentity BatchIdentity { get; }

    internal IReadOnlyList<BlockActivationRecord> Blocks { get; }

    internal FinalNormalizationActivationRecord FinalNormalization { get; }

    internal TensorView Input { get; }

    internal TensorView Output { get; }

    internal ParameterGenerationId ParameterGenerationId { get; }

    internal EducationalExecutionProfile Profile { get; }

    /// <summary>Refuses a cache that is terminal or bound to another parameter generation.</summary>
    internal void RequireLiveGeneration(ParameterGenerationId expectedParameterGenerationId)
    {
        ArgumentNullException.ThrowIfNull(expectedParameterGenerationId);
        if (!ParameterGenerationId.Equals(expectedParameterGenerationId) || Volatile.Read(ref consumed) != 0)
        {
            throw new OperatorException(
                OperatorException.StaleOrMissingCache,
                "Activation cache is terminal or belongs to another parameter generation."
            );
        }
    }

    /// <summary>Makes a retained cache permanently unavailable to backward evaluation.</summary>
    internal void Invalidate()
    {
        Interlocked.Exchange(ref consumed, 1);
    }

    internal void RequireStructure(ModelConfiguration configuration, WorkloadConfiguration workload)
    {
        ArgumentNullException.ThrowIfNull(configuration);
        ArgumentNullException.ThrowIfNull(workload);
        if (this.configuration != configuration || this.workload != workload)
        {
            throw InvalidStructure("Activation cache model or workload does not match backward evaluation.");
        }

        ElementDType computeDType =
            Profile == EducationalExecutionProfile.Fp32Diagnostic ? ElementDType.Binary32 : ElementDType.BFloat16;
        RequireTensor(Input, computeDType, [(ulong)workload.BatchSize, (ulong)configuration.InputWidth]);
        RequireTensor(Output, computeDType, [(ulong)workload.BatchSize, (ulong)configuration.OutputWidth]);
        if (Blocks.Count != configuration.BlockCount)
        {
            throw InvalidStructure("Activation cache block count does not match the configuration.");
        }

        for (int blockNumber = 0; blockNumber < Blocks.Count; blockNumber++)
        {
            RequireBlock(Blocks[blockNumber], blockNumber, configuration, workload, computeDType);
        }

        RequireTensor(
            FinalNormalization.ResidualStream,
            computeDType,
            [(ulong)workload.BatchSize, (ulong)configuration.ModelWidth]
        );
        RequireTensor(FinalNormalization.NormalizationScale, computeDType, [(ulong)configuration.ModelWidth]);
        RequireStatistic(FinalNormalization.MeanSquare, workload.BatchSize);
        RequireStatistic(FinalNormalization.InverseRootMeanSquare, workload.BatchSize);
        RequireTensor(
            FinalNormalization.Normalized,
            computeDType,
            [(ulong)workload.BatchSize, (ulong)configuration.ModelWidth]
        );
    }

    internal void Consume(
        ParameterGenerationId expectedParameterGenerationId,
        BatchIdentity expectedBatchIdentity,
        EducationalExecutionProfile expectedProfile
    )
    {
        ArgumentNullException.ThrowIfNull(expectedParameterGenerationId);
        ArgumentNullException.ThrowIfNull(expectedBatchIdentity);
        if (
            !ParameterGenerationId.Equals(expectedParameterGenerationId)
            || BatchIdentity != expectedBatchIdentity
            || Profile != expectedProfile
        )
        {
            throw new OperatorException(
                OperatorException.StaleOrMissingCache,
                "Activation cache does not match the parameter generation, batch, or profile."
            );
        }

        if (Interlocked.CompareExchange(ref consumed, 1, 0) != 0)
        {
            throw new OperatorException(
                OperatorException.StaleOrMissingCache,
                "Activation cache was already consumed."
            );
        }
    }

    private static void RequireBlock(
        BlockActivationRecord block,
        int expectedBlockNumber,
        ModelConfiguration configuration,
        WorkloadConfiguration workload,
        ElementDType computeDType
    )
    {
        if (block is null || block.BlockNumber != expectedBlockNumber)
        {
            throw InvalidStructure("Activation cache block identity is invalid.");
        }

        ulong batchSize = (ulong)workload.BatchSize;
        ulong modelWidth = (ulong)configuration.ModelWidth;
        ulong intermediateWidth = (ulong)configuration.IntermediateWidth;
        RequireTensor(block.ResidualStream, computeDType, [batchSize, modelWidth]);
        RequireTensor(block.NormalizationScale, computeDType, [modelWidth]);
        RequireStatistic(block.MeanSquare, workload.BatchSize);
        RequireStatistic(block.InverseRootMeanSquare, workload.BatchSize);
        RequireTensor(block.Normalized, computeDType, [batchSize, modelWidth]);
        RequireTensor(block.UpProjection, computeDType, [batchSize, intermediateWidth]);
        RequireTensor(block.GateProjection, computeDType, [batchSize, intermediateWidth]);
        RequireTensor(block.GatedActivation, computeDType, [batchSize, intermediateWidth]);
        RequireTensor(block.NextResidualStream, computeDType, [batchSize, modelWidth]);
    }

    private static void RequireStatistic(TensorView tensor, int batchSize)
    {
        RequireTensor(tensor, ElementDType.Binary32, [(ulong)batchSize]);
    }

    private static void RequireTensor(TensorView tensor, ElementDType expectedDType, ulong[] expectedDimensions)
    {
        if (tensor is null || tensor.ElementDType != expectedDType || tensor.Shape.Rank != expectedDimensions.Length)
        {
            throw InvalidStructure("Activation cache tensor dtype or rank is invalid.");
        }

        for (int axis = 0; axis < expectedDimensions.Length; axis++)
        {
            if (tensor.Shape[axis] != expectedDimensions[axis])
            {
                throw InvalidStructure("Activation cache tensor dimensions are invalid.");
            }
        }
    }

    private static OperatorException InvalidStructure(string message)
    {
        return new OperatorException(OperatorException.StaleOrMissingCache, message);
    }
}
