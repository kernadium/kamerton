using System;
using System.Buffers.Binary;
using System.IO;
using System.Text.Json;
using Kamerton.Contracts.V1;

namespace Kamerton.RunnerSupport.Session;

/// <summary>One bounded big-endian-length ordinary wire, with no engine timing or resynchronization.</summary>
internal static class OrdinarySessionWire
{
    // Contract: the sole framing prefix is an unsigned four-byte big-endian length.
    private const int LengthByteCount = sizeof(uint);

    internal static byte[] Read(Stream input)
    {
        Span<byte> prefix = stackalloc byte[LengthByteCount];
        input.ReadExactly(prefix);
        uint length = BinaryPrimitives.ReadUInt32BigEndian(prefix);
        if (length is 0 or > RunnerRequestMechanics.MaximumRequestByteCount)
        {
            throw new InvalidDataException("Ordinary session frame length exceeds the request budget.");
        }
        byte[] payload = new byte[checked((int)length)];
        input.ReadExactly(payload);
        return payload;
    }

    internal static void Write(Stream output, object value)
    {
        byte[] payload = ProtocolJson.Canonicalize(JsonSerializer.SerializeToUtf8Bytes(value));
        if (payload.Length is 0 or > RunnerRequestMechanics.MaximumRequestByteCount)
        {
            throw new InvalidDataException("Ordinary session acknowledgement exceeds the request budget.");
        }
        Span<byte> prefix = stackalloc byte[LengthByteCount];
        BinaryPrimitives.WriteUInt32BigEndian(prefix, checked((uint)payload.Length));
        output.Write(prefix);
        output.Write(payload);
        output.Flush();
    }
}
