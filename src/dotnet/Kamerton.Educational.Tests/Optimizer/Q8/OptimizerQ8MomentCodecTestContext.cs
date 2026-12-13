using System;
using System.Buffers.Binary;
using System.Security.Cryptography;
using Kamerton.TestSupport.Optimizer;

namespace Kamerton.Educational.Tests.Optimizer.Q8;

/// <summary>Builds exact shapes and byte views shared by the focused q8 codec tests.</summary>
internal static class OptimizerQ8MomentCodecTestContext
{
    internal static ParameterShapeDescriptor Descriptor(int elementCount)
    {
        return OptimizerQ8MomentCodecSuite.MatrixDescriptor(elementCount);
    }

    internal static uint[] Bits(ReadOnlySpan<float> values)
    {
        return OptimizerQ8PositiveMinimumSuite.Bits(values);
    }

    internal static byte[] EncodeLittleEndian(ReadOnlySpan<float> values)
    {
        byte[] payload = new byte[checked(values.Length * sizeof(float))];
        for (int elementNumber = 0; elementNumber < values.Length; elementNumber++)
        {
            BinaryPrimitives.WriteUInt32LittleEndian(
                payload.AsSpan(elementNumber * sizeof(float), sizeof(float)),
                BitConverter.SingleToUInt32Bits(values[elementNumber])
            );
        }

        return payload;
    }

    internal static string Digest(ReadOnlySpan<byte> payload)
    {
        return Convert.ToHexStringLower(SHA256.HashData(payload));
    }
}
