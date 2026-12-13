using System;
using System.Collections.Generic;
using System.IO;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Contracts.V1.Streams;
using Kamerton.TensorPack;

namespace Kamerton.OptimizerSupport.State;

/// <summary>Creates stable reopenable record sources without materializing serialized payloads.</summary>
internal static class OptimizerStateRecordSources<TPlan, TDescriptor, TPayload, TState, TPolicy>
    where TPlan : class, IReadOnlyList<TDescriptor>
    where TDescriptor : class, IParameterShape
    where TPayload : class, IReadOnlyList<OptimizerParameterMomentState>
    where TState : class, IOptimizerStateContents<TPayload>
    where TPolicy : struct, IOptimizerStatePolicy<TPlan, TDescriptor, TPayload, TState>
{
    internal static IReadOnlyList<ITensorPackRecordSource> Create(TPlan parameterPlan, TState optimizerState)
    {
        ArgumentNullException.ThrowIfNull(parameterPlan);
        ArgumentNullException.ThrowIfNull(optimizerState);
        TState captured = OptimizerStateAdmission<
            TPlan,
            TDescriptor,
            TPayload,
            TState,
            TPolicy
        >.CaptureForRecordEmission(
            parameterPlan,
            optimizerState.OptimizerVariant,
            optimizerState.ParameterGenerationId,
            optimizerState
        );
        OptimizerStateRecordDescriptor[] layout = OptimizerStateRecordLayout<
            TPlan,
            TDescriptor,
            TPolicy
        >.CreateSemantic(parameterPlan, captured.OptimizerVariant);
        ITensorPackRecordSource[] sources = OptimizerArrayAllocation.Allocate<ITensorPackRecordSource>(
            checked((ulong)layout.Length),
            "state record source array"
        );
        for (int recordIndex = 0; recordIndex < layout.Length; recordIndex++)
        {
            sources[recordIndex] = new OptimizerStateRecordSource<TDescriptor, TPayload, TState, TPolicy>(
                layout[recordIndex],
                captured
            );
        }

        return sources;
    }
}

/// <summary>Maps one authenticated optimizer-state member to its exact TensorPack inventory.</summary>
internal static class OptimizerStateRecords<TPlan, TDescriptor, TPayload, TState, TPolicy>
    where TPlan : class, IReadOnlyList<TDescriptor>
    where TDescriptor : class, IParameterShape
    where TPayload : class, IReadOnlyList<OptimizerParameterMomentState>
    where TState : class, IOptimizerStateContents<TPayload>
    where TPolicy : struct, IOptimizerStatePolicy<TPlan, TDescriptor, TPayload, TState>
{
    /// <summary>
    /// Encodes one internal TensorPack member for its enclosing dump operation. This helper is not
    /// the combined descriptor, state, ledger, configuration, and generation authentication
    /// boundary and never publishes its records.
    /// </summary>
    internal static TensorPackRecord[] CreateRecords(TPlan parameterPlan, TState optimizerState)
    {
        ArgumentNullException.ThrowIfNull(parameterPlan);
        ArgumentNullException.ThrowIfNull(optimizerState);
        try
        {
            TState authenticated = OptimizerStateAdmission<
                TPlan,
                TDescriptor,
                TPayload,
                TState,
                TPolicy
            >.CaptureForRecordEmission(
                parameterPlan,
                optimizerState.OptimizerVariant,
                optimizerState.ParameterGenerationId,
                optimizerState
            );
            OptimizerStateRecordDescriptor[] layout = OptimizerStateRecordLayout<
                TPlan,
                TDescriptor,
                TPolicy
            >.CreateSemantic(parameterPlan, authenticated.OptimizerVariant);
            TensorPackRecord[] records = OptimizerArrayAllocation.Allocate<TensorPackRecord>(
                (ulong)layout.Length,
                "state record array"
            );
            for (int recordIndex = 0; recordIndex < layout.Length; recordIndex++)
            {
                OptimizerStateRecordDescriptor descriptor = layout[recordIndex];
                records[recordIndex] = CreateRecord(descriptor, authenticated);
            }

            return records;
        }
        catch (TensorPackConfigurationException error)
        {
            throw new OptimizerException("Optimizer state could not be represented as TensorPack records.", error);
        }
        catch (OverflowException error)
        {
            throw new OptimizerException(
                "Optimizer-state record mapping overflowed its bounded representation.",
                error
            );
        }
        catch (OutOfMemoryException error)
        {
            throw new OptimizerException("Optimizer-state record mapping allocation failed.", error);
        }
    }

    /// <summary>
    /// Decodes one internal TensorPack member after its enclosing load operation authenticates it.
    /// This helper is not the combined descriptor, state, ledger, configuration, and generation
    /// authentication boundary and never publishes or adopts its candidate.
    /// </summary>
    internal static TState CreateCandidateFromRecords(
        TPlan parameterPlan,
        OptimizerVariant optimizerVariant,
        OptimizerParameterGenerationId parameterGenerationId,
        IReadOnlyList<TensorPackRecord> records
    )
    {
        ArgumentNullException.ThrowIfNull(parameterPlan);
        ArgumentNullException.ThrowIfNull(parameterGenerationId);
        ArgumentNullException.ThrowIfNull(records);
        _ = OptimizerVariantContract.GetId(optimizerVariant);
        try
        {
            return OptimizerRecordCandidateAdmission.FromRecords<
                TDescriptor,
                TPolicy,
                TPayload,
                TState,
                OptimizerStateRecordAdmission<TPlan, TDescriptor, TPayload, TState, TPolicy>
            >(
                new OptimizerStateRecordAdmission<TPlan, TDescriptor, TPayload, TState, TPolicy>(
                    parameterPlan,
                    optimizerVariant
                ),
                parameterGenerationId,
                records
            );
        }
        catch (OverflowException error)
        {
            throw new OptimizerException(
                "Optimizer-state record decoding overflowed its bounded representation.",
                error
            );
        }
        catch (OutOfMemoryException error)
        {
            throw new OptimizerException("Optimizer-state record decoding allocation failed.", error);
        }
    }

    private static TensorPackRecord CreateRecord(OptimizerStateRecordDescriptor descriptor, TState optimizerState)
    {
        ReadOnlySpan<byte> payload = OptimizerStateRecordValues
            .Select<TDescriptor, TPolicy>(descriptor, optimizerState.Payload, optimizerState.CohortAges)
            .Encode();
        return new TensorPackRecord(descriptor.Name, descriptor.DType, descriptor.Shape.Dimensions, payload);
    }
}

/// <summary>One stable typed optimizer-state record encoded only as bounded reads request bytes.</summary>
internal sealed class OptimizerStateRecordSource<TDescriptor, TPayload, TState, TPolicy> : ITensorPackRecordSource
    where TDescriptor : IParameterShape
    where TPolicy : struct, IOptimizerMomentStoragePolicy<TDescriptor>
    where TPayload : class, IReadOnlyList<OptimizerParameterMomentState>
    where TState : class, IOptimizerStateContents<TPayload>
{
    private readonly OptimizerStateRecordDescriptor descriptor;
    private readonly ulong[] dimensions;
    private readonly TState state;

    internal OptimizerStateRecordSource(OptimizerStateRecordDescriptor descriptor, TState state)
    {
        this.descriptor = descriptor ?? throw new ArgumentNullException(nameof(descriptor));
        this.state = state ?? throw new ArgumentNullException(nameof(state));
        dimensions = descriptor.Shape.Dimensions.ToArray();
        PayloadByteCount = checked(
            descriptor.Shape.ElementCount * (ulong)ElementDTypeContract.GetByteCount(descriptor.DType)
        );
    }

    public ElementDType DType => descriptor.DType;

    public ReadOnlyMemory<ulong> Dimensions => dimensions;

    public string Name => descriptor.Name;

    public ulong PayloadByteCount { get; }

    public Stream OpenPayloadSource()
    {
        return new OptimizerStatePayloadReadStream<TDescriptor, TPayload, TState, TPolicy>(
            descriptor,
            state,
            PayloadByteCount
        );
    }
}

/// <summary>Forward-only little-endian view over immutable optimizer semantic arrays.</summary>
internal sealed class OptimizerStatePayloadReadStream<TDescriptor, TPayload, TState, TPolicy> : BoundedReadOnlyStream
    where TDescriptor : IParameterShape
    where TPolicy : struct, IOptimizerMomentStoragePolicy<TDescriptor>
    where TPayload : class, IReadOnlyList<OptimizerParameterMomentState>
    where TState : class, IOptimizerStateContents<TPayload>
{
    private readonly OptimizerStateRecordDescriptor descriptor;
    private readonly TState state;

    internal OptimizerStatePayloadReadStream(OptimizerStateRecordDescriptor descriptor, TState state, ulong byteCount)
        : base(byteCount, enforceDisposed: false)
    {
        this.descriptor = descriptor;
        this.state = state;
    }

    protected override void ReadRange(ulong byteOffset, Span<byte> destination)
    {
        OptimizerStateRecordValues
            .Select<TDescriptor, TPolicy>(descriptor, state.Payload, state.CohortAges)
            .Write(byteOffset, destination);
    }
}
