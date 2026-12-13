using System;
using System.Collections.Generic;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.TensorPack;

namespace Kamerton.OptimizerSupport;

/// <summary>Read-only access limited to one parameter's authenticated declared records.</summary>
internal sealed class OptimizerOwnedRecordLookup
{
    private readonly HashSet<string> allowed;
    private readonly IReadOnlyDictionary<string, TensorPackRecord>? whole;
    private readonly IReadOnlyDictionary<string, OptimizerStateDecodedRecord>? decoded;

    internal static OptimizerOwnedRecordLookup Create<TRecord>(
        OptimizerStateRecordDescriptor[] entries,
        IReadOnlyDictionary<string, TRecord> records
    )
    {
        return records switch
        {
            IReadOnlyDictionary<string, TensorPackRecord> whole => new(entries, whole),
            IReadOnlyDictionary<string, OptimizerStateDecodedRecord> decoded => new(entries, decoded),
            _ => throw new OptimizerException("Owned record input representation is unsupported."),
        };
    }

    internal OptimizerOwnedRecordLookup(
        OptimizerStateRecordDescriptor[] entries,
        IReadOnlyDictionary<string, TensorPackRecord> records
    )
    {
        allowed = Names(entries);
        whole = records;
    }

    internal OptimizerOwnedRecordLookup(
        OptimizerStateRecordDescriptor[] entries,
        IReadOnlyDictionary<string, OptimizerStateDecodedRecord> records
    )
    {
        allowed = Names(entries);
        decoded = records;
    }

    internal ReadOnlySpan<float> Binary32(string name)
    {
        RequireName(name);
        return whole is not null
            ? OptimizerStateRecordPayload.DecodeBinary32(whole[name])
            : OptimizerRecordAdmission.RequireBinary32(decoded![name]);
    }

    internal ReadOnlySpan<byte> Unsigned8(string name)
    {
        RequireName(name);
        return whole is not null
            ? OptimizerStateRecordPayload.DecodeUnsigned8(whole[name])
            : OptimizerRecordAdmission.RequireUnsigned8(decoded![name]);
    }

    private void RequireName(string name)
    {
        if (!allowed.Contains(name))
        {
            throw new OptimizerException("Owned decoder requested another parameter's record.");
        }
    }

    private static HashSet<string> Names(OptimizerStateRecordDescriptor[] entries)
    {
        HashSet<string> names = [with(StringComparer.Ordinal)];
        foreach (OptimizerStateRecordDescriptor record in entries)
        {
            if (!names.Add(record.Name))
            {
                throw new OptimizerException("Owned record lookup repeats a name.");
            }
        }
        return names;
    }
}
