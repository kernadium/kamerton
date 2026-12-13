using System;
using System.Buffers.Binary;
using System.Security.Cryptography;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.DataTypes;

namespace Kamerton.Educational.Optimizer.Muon;

/// <summary>Exact linear Muon table, independently constructed and authenticated before use.</summary>
internal static class MuonCodebook
{
    private static readonly float[] Table = Create();
    internal static ReadOnlySpan<float> Values => Table;

    private static float[] Create()
    {
        // Contract: OPT-STATE-001 defines 255 entries; code255 is reserved, code127 is positive zero.
        float[] result = new float[255];
        byte[] packed = new byte[result.Length * sizeof(float)];
        for (int code = 0; code < result.Length; code++)
        {
            result[code] = code == 127 ? 0.0F : Binary32Arithmetic.Divide(code - 127, 127.0F, "Muon linear table");
            BinaryPrimitives.WriteInt32LittleEndian(
                packed.AsSpan(code * sizeof(float)),
                BitConverter.SingleToInt32Bits(result[code])
            );
        }
        if (
            Convert.ToHexStringLower(SHA256.HashData(packed))
            != "9001fd31ea1a3bb988c3e30c1ecee4e66f9b74a3b98bfad8a49541a6b8c082d4"
        )
        {
            throw new OptimizerException("Muon linear codebook differs from OPT-STATE-001.");
        }
        return result;
    }
}
