using System;
using System.Buffers.Binary;
using System.Security.Cryptography;
using System.Text;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Educational.Optimizer.State;

namespace Kamerton.Educational.Optimizer.Muon;

/// <summary>Read-only exact stored momentum identity for diagnostic custody, not numerical qualification.</summary>
internal static class MuonMomentumIdentity
{
    internal static string Capture(ParameterShapePlan plan, OptimizerState state)
    {
        using IncrementalHash hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        hash.AppendData("kamerton.educational-muon-diagnostic-momentum/v1\0"u8);
        hash.AppendData(Encoding.UTF8.GetBytes(OptimizerVariantContract.GetId(state.OptimizerVariant)));
        for (int index = 0; index < plan.Count; index++)
        {
            if (state.Payload[index].HasSecondMoment)
            {
                continue;
            }
            hash.AppendData([0]);
            hash.AppendData(Encoding.UTF8.GetBytes(plan[index].Name.CanonicalName));
            hash.AppendData([0]);
            if (state.Payload[index].FirstMoment is MuonMomentumStorage quantized)
            {
                hash.AppendData(quantized.Codes);
                Append(hash, quantized.Scales);
            }
            else
            {
                Append(hash, ((MuonBinary32MomentumStorage)state.Payload[index].FirstMoment).Values);
            }
        }
        return Convert.ToHexStringLower(hash.GetHashAndReset());
    }

    private static void Append(IncrementalHash hash, ReadOnlySpan<float> values)
    {
        Span<byte> word = stackalloc byte[sizeof(float)];
        foreach (float value in values)
        {
            BinaryPrimitives.WriteInt32LittleEndian(word, BitConverter.SingleToInt32Bits(value));
            hash.AppendData(word);
        }
    }
}
