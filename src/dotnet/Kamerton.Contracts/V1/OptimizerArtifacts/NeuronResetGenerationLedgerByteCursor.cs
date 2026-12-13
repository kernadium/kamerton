using System;
using System.Globalization;
using System.IO;
using System.Security.Cryptography;
using System.Text;

namespace Kamerton.Contracts.V1.OptimizerArtifacts;

/// <summary>Authenticating bounded cursor for the direct canonical ledger parser.</summary>
internal sealed class NeuronResetGenerationLedgerByteCursor : IDisposable
{
    private const int BufferByteCount = 64 * 1024;
    private readonly byte[] buffer = new byte[BufferByteCount];
    private readonly byte[] expectedDigest;
    private readonly IncrementalHash hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
    private readonly Stream source;
    private int bufferLength;
    private int bufferPosition;
    private ulong remainingByteCount;

    internal NeuronResetGenerationLedgerByteCursor(Stream source, ulong expectedByteCount, string expectedSha256)
    {
        this.source = source ?? throw new ArgumentNullException(nameof(source));
        if (!source.CanRead)
        {
            throw new OptimizerException("Neuron reset ledger source must be readable.");
        }

        expectedDigest = Convert.FromHexString(
            OptimizerStateArtifactCodec.RequireSha256(expectedSha256, "Neuron reset generation ledger")
        );
        remainingByteCount = expectedByteCount;
    }

    internal void Expect(ReadOnlySpan<byte> expected)
    {
        foreach (byte value in expected)
        {
            if (ReadRequiredByte() != value)
            {
                throw Malformed();
            }
        }
    }

    internal string ReadLowerSha256()
    {
        Span<byte> identity = stackalloc byte[64];
        for (int index = 0; index < identity.Length; index++)
        {
            int value = ReadRequiredByte();
            if (value is not (>= '0' and <= '9') and not (>= 'a' and <= 'f'))
            {
                throw Malformed();
            }

            identity[index] = checked((byte)value);
        }

        return Encoding.ASCII.GetString(identity);
    }

    internal int ReadCanonicalDecimal(byte terminator, int maximumValue)
    {
        Span<char> digits = stackalloc char[10];
        int digitCount = 0;
        while (true)
        {
            int value = ReadRequiredByte();
            if (value == terminator)
            {
                break;
            }

            if (value is < '0' or > '9' || digitCount == digits.Length)
            {
                throw Malformed();
            }

            digits[digitCount++] = checked((char)value);
        }

        int parsed = 0;
        bool canonical =
            digitCount != 0
            && (digitCount == 1 || digits[0] != '0')
            && int.TryParse(digits[..digitCount], NumberStyles.None, CultureInfo.InvariantCulture, out parsed)
            && parsed <= maximumValue;
        return canonical ? parsed : throw Malformed();
    }

    internal int ReadRequiredByte()
    {
        int value = ReadByte();
        return value >= 0 ? value : throw Malformed();
    }

    internal void Complete()
    {
        if (ReadByte() != -1 || source.ReadByte() != -1)
        {
            throw Malformed();
        }

        byte[] observedDigest = hash.GetHashAndReset();
        if (!CryptographicOperations.FixedTimeEquals(expectedDigest, observedDigest))
        {
            throw new OptimizerException("Neuron reset generation ledger SHA-256 mismatch.");
        }
    }

    public void Dispose()
    {
        hash.Dispose();
    }

    private int ReadByte()
    {
        return bufferPosition == bufferLength && !Fill() ? -1 : buffer[bufferPosition++];
    }

    private bool Fill()
    {
        if (remainingByteCount == 0)
        {
            return false;
        }

        int requested = checked((int)Math.Min(remainingByteCount, (ulong)buffer.Length));
        int read = source.Read(buffer, 0, requested);
        if (read == 0)
        {
            throw new OptimizerException("Neuron reset ledger ended before its authenticated extent.");
        }

        hash.AppendData(buffer, 0, read);
        remainingByteCount -= checked((ulong)read);
        bufferPosition = 0;
        bufferLength = read;
        return true;
    }

    private static OptimizerException Malformed()
    {
        return new OptimizerException("Neuron reset ledger must be exact canonical v1 JSON.");
    }
}
