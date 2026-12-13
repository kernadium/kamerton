using System;
using System.Buffers.Binary;
using System.Globalization;
using System.Linq;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json.Nodes;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1;
using Kamerton.TensorPack;

namespace Kamerton.TestSupport.StoredAnswerComparison;

/// <summary>Deterministic planted candidate faults sent through kamerton_canonical.</summary>
internal static class PlantedCandidateFaults
{
    private const uint RecordLimit = 1024;

    internal static byte[] MutateGraphForwardPack(byte[] forwardPack, string defectKind)
    {
        TensorPackRecord[] records = DecodePack(forwardPack);
        if (defectKind == "missing_role")
        {
            return TensorPackCodec.WriteTensorPack(records.Skip(1));
        }

        int logitsIndex = Array.FindIndex(records, record => record.Name == "logits");
        if (logitsIndex < 0)
        {
            throw new InvalidOperationException("Case 1b forward pack lacks logits record.");
        }

        TensorPackRecord logits = records[logitsIndex];
        byte[] payload = logits.Payload.ToArray();
        ulong[] dimensions = logits.Dimensions.ToArray();
        if (defectKind == "wrong_shape")
        {
            Array.Reverse(dimensions);
        }
        else
        {
            ushort plantedBits = defectKind == "nonfinite_bf16_infinity" ? (ushort)0x7f80 : (ushort)0x7f7f;
            BinaryPrimitives.WriteUInt16LittleEndian(payload.AsSpan(0, sizeof(ushort)), plantedBits);
        }

        records[logitsIndex] = new TensorPackRecord(logits.Name, logits.DType, dimensions, payload);
        return TensorPackCodec.WriteTensorPack(records);
    }

    internal static byte[] MutateControlGapBackwardRole(byte[] backwardPack, string roleName, string defectKind)
    {
        TensorPackRecord[] records = DecodePack(backwardPack);
        int targetIndex = Array.FindIndex(records, record => record.Name == roleName);
        if (targetIndex < 0)
        {
            throw new InvalidOperationException($"Case 1a backward pack lacks control-gap role {roleName}.");
        }

        TensorPackRecord target = records[targetIndex];
        if (defectKind == "wrong_shape")
        {
            ulong[] reversed = target.Dimensions.ToArray();
            if (reversed.Length < 2 || reversed[0] == reversed[^1])
            {
                throw new InvalidOperationException($"Control-gap role {roleName} requires non-square dimensions.");
            }

            Array.Reverse(reversed);
            records[targetIndex] = new TensorPackRecord(target.Name, target.DType, reversed, target.Payload.ToArray());
            return TensorPackCodec.WriteTensorPack(records);
        }

        if (defectKind == "wrong_dtype")
        {
            ElementDType alternateDType =
                target.DType == ElementDType.BFloat16 ? ElementDType.Binary32 : ElementDType.BFloat16;
            int bytesPerElement = alternateDType == ElementDType.Binary32 ? sizeof(float) : sizeof(ushort);
            byte[] replacementPayload = new byte[checked((int)target.ElementCount * bytesPerElement)];
            records[targetIndex] = new TensorPackRecord(
                target.Name,
                alternateDType,
                target.Dimensions.ToArray(),
                replacementPayload
            );
            return TensorPackCodec.WriteTensorPack(records);
        }

        throw new ArgumentOutOfRangeException(nameof(defectKind));
    }

    internal static CanonicalOptimizerMembers MutateOptimizerMembers(
        CanonicalOptimizerMembers baseline,
        string defectKind
    )
    {
        return defectKind switch
        {
            "master_rms" => baseline with
            {
                Parameters = ReplaceFirstFloat32(baseline.Parameters, "input_projection.weight", 100.0F),
            },
            "nonfinite_master" => baseline with
            {
                Parameters = ReplaceFirstFloat32(
                    baseline.Parameters,
                    "input_projection.weight",
                    float.PositiveInfinity
                ),
            },
            "exact_zero_moment" => MutateStateTensorAndDescriptor(
                baseline,
                FindAllZeroFirstMomentName(baseline.State),
                float.BitIncrement(0.0F)
            ),
            "cohort_beta_product" => MutateStateTensorAndDescriptor(
                baseline,
                "optimizer_state.first_beta_product",
                0.5F
            ),
            "wrong_update_count" => MutateStateUpdateCount(baseline, 2UL),
            _ => throw new ArgumentOutOfRangeException(nameof(defectKind)),
        };
    }

    private static CanonicalOptimizerMembers MutateStateTensorAndDescriptor(
        CanonicalOptimizerMembers baseline,
        string recordName,
        float replacement
    )
    {
        byte[] mutatedState = ReplaceFirstFloat32(baseline.State, recordName, replacement);
        return WithUpdatedStatePack(baseline, mutatedState);
    }

    private static CanonicalOptimizerMembers MutateStateUpdateCount(
        CanonicalOptimizerMembers baseline,
        ulong replacement
    )
    {
        TensorPackRecord[] records = DecodePack(baseline.State);
        int targetIndex = Array.FindIndex(records, record => record.Name == "optimizer_state.update_count");
        if (targetIndex < 0)
        {
            throw new InvalidOperationException("Optimizer state pack lacks optimizer_state.update_count.");
        }

        TensorPackRecord target = records[targetIndex];
        byte[] payload = new byte[sizeof(ulong)];
        BinaryPrimitives.WriteUInt64LittleEndian(payload, replacement);
        records[targetIndex] = new TensorPackRecord(target.Name, ElementDType.Unsigned64, target.Dimensions, payload);
        return WithUpdatedStatePack(baseline, TensorPackCodec.WriteTensorPack(records));
    }

    private static CanonicalOptimizerMembers WithUpdatedStatePack(
        CanonicalOptimizerMembers baseline,
        byte[] mutatedState
    )
    {
        string stateSha256 = Convert.ToHexStringLower(SHA256.HashData(mutatedState));
        JsonObject root = JsonNode.Parse(baseline.Descriptor)!.AsObject();
        JsonObject stateArtifact = root["state_tensorpack"]!.AsObject();
        stateArtifact["byte_count"] = mutatedState.LongLength.ToString(CultureInfo.InvariantCulture);
        stateArtifact["sha256"] = stateSha256;
        byte[] updatedDescriptor = ProtocolJson.Canonicalize(Encoding.UTF8.GetBytes(root.ToJsonString()));
        return baseline with { State = mutatedState, Descriptor = updatedDescriptor };
    }

    private static string FindAllZeroFirstMomentName(byte[] statePack)
    {
        foreach (TensorPackRecord record in DecodePack(statePack))
        {
            if (record.Name.EndsWith(".first_moment", StringComparison.Ordinal) && IsAllZeroFloat32(record))
            {
                return record.Name;
            }
        }

        throw new InvalidOperationException("No all-zero first_moment record found for negative control.");
    }

    private static byte[] ReplaceFirstFloat32(byte[] packBytes, string recordName, float replacement)
    {
        TensorPackRecord[] records = DecodePack(packBytes);
        int targetIndex = Array.FindIndex(records, record => record.Name == recordName);
        if (targetIndex < 0)
        {
            throw new InvalidOperationException($"TensorPack lacks record {recordName}.");
        }

        TensorPackRecord target = records[targetIndex];
        byte[] payload = target.Payload.ToArray();
        BinaryPrimitives.WriteUInt32LittleEndian(
            payload.AsSpan(0, sizeof(float)),
            BitConverter.SingleToUInt32Bits(replacement)
        );
        records[targetIndex] = new TensorPackRecord(target.Name, ElementDType.Binary32, target.Dimensions, payload);
        return TensorPackCodec.WriteTensorPack(records);
    }

    private static TensorPackRecord[] DecodePack(byte[] packBytes)
    {
        string sha256 = Convert.ToHexStringLower(SHA256.HashData(packBytes));
        ulong byteCount = checked((ulong)packBytes.LongLength);
        return TensorPackCodec.ReadTensorPack(
            packBytes,
            sha256,
            new TensorPackResourceBudget(byteCount, RecordLimit, byteCount)
        );
    }

    private static bool IsAllZeroFloat32(TensorPackRecord record)
    {
        ReadOnlySpan<byte> payload = record.Payload;
        for (int offset = 0; offset < payload.Length; offset += sizeof(float))
        {
            float value = BitConverter.UInt32BitsToSingle(
                BinaryPrimitives.ReadUInt32LittleEndian(payload.Slice(offset, sizeof(float)))
            );
            if (value != 0.0F)
            {
                return false;
            }
        }

        return true;
    }
}
