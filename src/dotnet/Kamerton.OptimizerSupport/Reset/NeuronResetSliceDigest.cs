using System;
using System.Buffers.Binary;
using System.Globalization;
using System.Security.Cryptography;
using System.Text;
using Kamerton.Contracts.V1.Configuration;

namespace Kamerton.OptimizerSupport.Reset;

/// <summary>The SHA-256 digest that binds one neuron-reset slice of one parameter to its event.</summary>
internal static class NeuronResetSliceDigest
{
    private const int BatchElementCount = 256;

    /// <summary>
    /// Hashes the domain tag, canonical parameter name, element count and little-endian binary32 values.
    /// </summary>
    internal static string Hash(ParameterName parameterName, ReadOnlySpan<float> values)
    {
        ArgumentNullException.ThrowIfNull(parameterName);
        using IncrementalHash digest = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);

        // This historical v1 domain tag is part of the frozen canonical wire identity.
        digest.AppendData("kamerton.neuron-reset-slice/v1\0"u8);
        digest.AppendData(Encoding.UTF8.GetBytes(parameterName.CanonicalName));
        digest.AppendData("\0fp32\0"u8);
        digest.AppendData(Encoding.ASCII.GetBytes(values.Length.ToString(CultureInfo.InvariantCulture)));
        digest.AppendData([0]);

        Span<byte> encodedBatch = stackalloc byte[BatchElementCount * sizeof(float)];
        int encodedByteCount = 0;
        foreach (float value in values)
        {
            BinaryPrimitives.WriteUInt32LittleEndian(
                encodedBatch[encodedByteCount..],
                BitConverter.SingleToUInt32Bits(value)
            );
            encodedByteCount += sizeof(float);
            if (encodedByteCount == encodedBatch.Length)
            {
                digest.AppendData(encodedBatch);
                encodedByteCount = 0;
            }
        }

        digest.AppendData(encodedBatch[..encodedByteCount]);
        return Convert.ToHexStringLower(digest.GetHashAndReset());
    }
}
