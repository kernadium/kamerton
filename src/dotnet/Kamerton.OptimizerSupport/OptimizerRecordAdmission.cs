using System;
using System.Collections.Generic;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.TensorPack;

namespace Kamerton.OptimizerSupport;

/// <summary>
/// Physical record schema from the shared record layout and resource bounds, evaluated only after the observed record
/// count is checked.
/// </summary>
internal interface IOptimizerRecordSchema
{
    uint MaximumTensorCount { get; }
    OptimizerStateRecordDescriptor[] CreatePhysical();
}

/// <summary>Authenticates exact ordered physical inventories before decoding owned state buffers.</summary>
internal static class OptimizerRecordAdmission
{
    internal static Dictionary<string, TensorPackRecord> AuthenticateInventory<TSchema>(
        TSchema schema,
        IReadOnlyList<TensorPackRecord> records
    )
        where TSchema : struct, IOptimizerRecordSchema
    {
        int initialCount = records.Count;
        RequireInventoryCount(schema.MaximumTensorCount, initialCount);
        return AuthenticateInventory(schema.CreatePhysical(), records, initialCount);
    }

    internal static Dictionary<string, OptimizerStateDecodedRecord> AuthenticateDecodedInventory<TSchema>(
        TSchema schema,
        IReadOnlyList<OptimizerStateDecodedRecord> records
    )
        where TSchema : struct, IOptimizerRecordSchema
    {
        int initialCount = records.Count;
        RequireInventoryCount(schema.MaximumTensorCount, initialCount);
        return AuthenticateDecodedInventory(schema.CreatePhysical(), records, initialCount);
    }

    internal static UpdateCohortAgeState ReadCohortAges(
        ulong cohortCount,
        IReadOnlyDictionary<string, OptimizerStateDecodedRecord> byName
    )
    {
        return UpdateCohortAgeState.CreateAuthenticated(
            cohortCount,
            RequireBinary32(byName["optimizer_state.first_beta_product"]),
            RequireBinary32(byName["optimizer_state.second_beta_product"]),
            byName["optimizer_state.update_count"].Unsigned64Value
        );
    }

    internal static UpdateCohortAgeState ReadCohortAges(
        ulong cohortCount,
        IReadOnlyDictionary<string, TensorPackRecord> byName
    )
    {
        return UpdateCohortAgeState.CreateAuthenticated(
            cohortCount,
            OptimizerStateRecordPayload.DecodeBinary32(byName["optimizer_state.first_beta_product"]),
            OptimizerStateRecordPayload.DecodeBinary32(byName["optimizer_state.second_beta_product"]),
            OptimizerStateRecordPayload.DecodeUnsigned64(byName["optimizer_state.update_count"])
        );
    }

    internal static Dictionary<string, TensorPackRecord> AuthenticateInventory(
        OptimizerStateRecordDescriptor[] expected,
        IReadOnlyList<TensorPackRecord> records,
        int initialCount
    )
    {
        RequireInventoryCount((uint)expected.Length, initialCount);
        Dictionary<string, TensorPackRecord> byName = new(expected.Length, StringComparer.Ordinal);
        for (int recordIndex = 0; recordIndex < expected.Length; recordIndex++)
        {
            TensorPackRecord record = records[recordIndex]
                ?? throw new OptimizerException("Optimizer-state TensorPack record is missing.");
            OptimizerStateRecordDescriptor descriptor = expected[recordIndex];
            if (
                !string.Equals(record.Name, descriptor.Name, StringComparison.Ordinal)
                || record.DType != descriptor.DType
                || !record.Dimensions.SequenceEqual(descriptor.Shape.Dimensions)
            )
            {
                throw new OptimizerException(
                    "Optimizer-state TensorPack inventory has a wrong name, order, dtype, or shape."
                );
            }

            byName.Add(record.Name, record);
        }

        return records.Count == initialCount
            ? byName
            : throw new OptimizerException("Optimizer-state TensorPack inventory changed during authentication.");
    }

    internal static Dictionary<string, OptimizerStateDecodedRecord> AuthenticateDecodedInventory(
        OptimizerStateRecordDescriptor[] expected,
        IReadOnlyList<OptimizerStateDecodedRecord> records,
        int initialCount
    )
    {
        RequireInventoryCount((uint)expected.Length, initialCount);
        Dictionary<string, OptimizerStateDecodedRecord> byName = new(expected.Length, StringComparer.Ordinal);
        for (int recordIndex = 0; recordIndex < expected.Length; recordIndex++)
        {
            OptimizerStateDecodedRecord record = records[recordIndex]
                ?? throw new OptimizerException("Optimizer-state decoded record is missing.");
            OptimizerStateRecordDescriptor descriptor = expected[recordIndex];
            if (
                !ReferenceEquals(record.Descriptor, descriptor)
                && (
                    !string.Equals(record.Descriptor.Name, descriptor.Name, StringComparison.Ordinal)
                    || record.Descriptor.DType != descriptor.DType
                    || !record.Descriptor.Shape.Equals(descriptor.Shape)
                )
            )
            {
                throw new OptimizerException("Optimizer-state decoded inventory disagrees with its physical layout.");
            }

            byName.Add(record.Descriptor.Name, record);
        }

        return byName;
    }

    internal static void RequireInventoryCount(uint expectedCount, int observedCount)
    {
        if (observedCount < 0 || (ulong)observedCount != expectedCount)
        {
            throw new OptimizerException("Optimizer-state TensorPack inventory is incomplete or unexpected.");
        }
    }

    internal static OptimizerParameterMomentState[] CreateParameterEntries<TDescriptor, TStoragePolicy>(
        IReadOnlyList<TDescriptor> parameterPlan,
        OptimizerVariant variant,
        Dictionary<string, TensorPackRecord> byName
    )
        where TDescriptor : IParameterShape
        where TStoragePolicy : struct, IOptimizerMomentStoragePolicy<TDescriptor>
    {
        return CreateEntries<TDescriptor, TStoragePolicy, TensorPackRecord, TensorPackMomentDecoder<TDescriptor>>(
            parameterPlan,
            variant,
            byName,
            new TensorPackMomentDecoder<TDescriptor>(byName)
        );
    }

    internal static OptimizerParameterMomentState[] CreateDecodedParameterEntries<TDescriptor, TStoragePolicy>(
        IReadOnlyList<TDescriptor> parameterPlan,
        OptimizerVariant variant,
        Dictionary<string, OptimizerStateDecodedRecord> byName
    )
        where TDescriptor : IParameterShape
        where TStoragePolicy : struct, IOptimizerMomentStoragePolicy<TDescriptor>
    {
        return CreateEntries<
            TDescriptor,
            TStoragePolicy,
            OptimizerStateDecodedRecord,
            DecodedMomentDecoder<TDescriptor>
        >(parameterPlan, variant, byName, new DecodedMomentDecoder<TDescriptor>(byName));
    }

    private interface IMomentRecordDecoder<in TDescriptor>
        where TDescriptor : IParameterShape
    {
        OptimizerMomentStorage Decode(TDescriptor descriptor, OptimizerMomentKind kind, string name, bool usesQ8);
    }

    private readonly struct TensorPackMomentDecoder<TDescriptor>(Dictionary<string, TensorPackRecord> byName)
        : IMomentRecordDecoder<TDescriptor>
        where TDescriptor : IParameterShape
    {
        public OptimizerMomentStorage Decode(TDescriptor descriptor, OptimizerMomentKind kind, string name, bool usesQ8)
        {
            return usesQ8
                ? DecodeQ8(descriptor, kind, name, byName)
                : Binary32MomentStorage.CreateAuthenticated(
                    descriptor.Shape,
                    kind,
                    OptimizerStateRecordPayload.DecodeBinary32(byName[name])
                );
        }
    }

    private readonly struct DecodedMomentDecoder<TDescriptor>(Dictionary<string, OptimizerStateDecodedRecord> byName)
        : IMomentRecordDecoder<TDescriptor>
        where TDescriptor : IParameterShape
    {
        public OptimizerMomentStorage Decode(TDescriptor descriptor, OptimizerMomentKind kind, string name, bool usesQ8)
        {
            return usesQ8
                ? DecodeStreamedQ8(descriptor, kind, name, byName)
                : Binary32MomentStorage.CreateAuthenticated(descriptor.Shape, kind, RequireBinary32(byName[name]));
        }
    }

    private static OptimizerParameterMomentState[] CreateEntries<TDescriptor, TStoragePolicy, TRecord, TDecoder>(
        IReadOnlyList<TDescriptor> parameterPlan,
        OptimizerVariant variant,
        IReadOnlyDictionary<string, TRecord> byName,
        TDecoder decoder
    )
        where TDescriptor : IParameterShape
        where TStoragePolicy : struct, IOptimizerMomentStoragePolicy<TDescriptor>
        where TDecoder : struct, IMomentRecordDecoder<TDescriptor>
    {
        OptimizerParameterMomentState[] entries = OptimizerArrayAllocation.Allocate<OptimizerParameterMomentState>(
            (ulong)parameterPlan.Count,
            "decoded state"
        );
        for (int parameterIndex = 0; parameterIndex < entries.Length; parameterIndex++)
        {
            TDescriptor descriptor = parameterPlan[parameterIndex];
            if (TStoragePolicy.GetMomentStorageKind(variant, descriptor) == OptimizerMomentStorageKind.EngineOwned)
            {
                entries[parameterIndex] = OptimizerOwnedState.Decode<TDescriptor, TStoragePolicy, TRecord>(
                    variant,
                    descriptor,
                    parameterIndex,
                    byName
                );
                continue;
            }
            string firstName = descriptor.Name.CanonicalName + ".first_moment";
            string secondName = descriptor.Name.CanonicalName + ".second_moment";
            bool usesQ8 =
                TStoragePolicy.GetMomentStorageKind(variant, descriptor) == OptimizerMomentStorageKind.BlockwiseQ8;
            OptimizerMomentStorage first = decoder.Decode(descriptor, OptimizerMomentKind.First, firstName, usesQ8);
            OptimizerMomentStorage second = decoder.Decode(descriptor, OptimizerMomentKind.Second, secondName, usesQ8);
            entries[parameterIndex] = new OptimizerParameterMomentState(descriptor.Name, first, second);
        }

        return entries;
    }

    internal static BlockwiseQ8MomentStorage DecodeQ8(
        IParameterShape descriptor,
        OptimizerMomentKind momentKind,
        string prefix,
        Dictionary<string, TensorPackRecord> byName
    )
    {
        return BlockwiseQ8MomentStorage.CreateAuthenticated(
            descriptor,
            momentKind,
            OptimizerStateRecordPayload.DecodeUnsigned8(byName[prefix + ".moment_code"]),
            OptimizerStateRecordPayload.DecodeBinary32(byName[prefix + ".moment_scale"])
        );
    }

    internal static BlockwiseQ8MomentStorage DecodeStreamedQ8(
        IParameterShape descriptor,
        OptimizerMomentKind momentKind,
        string prefix,
        Dictionary<string, OptimizerStateDecodedRecord> byName
    )
    {
        return BlockwiseQ8MomentStorage.CreateAuthenticated(
            descriptor,
            momentKind,
            RequireUnsigned8(byName[prefix + ".moment_code"]),
            RequireBinary32(byName[prefix + ".moment_scale"])
        );
    }

    internal static ReadOnlySpan<float> RequireBinary32(OptimizerStateDecodedRecord record)
    {
        return record.Binary32Values
            ?? throw new OptimizerException("Optimizer-state decoded record is not an exact binary32 payload.");
    }

    internal static ReadOnlySpan<byte> RequireUnsigned8(OptimizerStateDecodedRecord record)
    {
        return record.Unsigned8Values
            ?? throw new OptimizerException("Optimizer-state decoded record is not an exact unsigned8 payload.");
    }
}
