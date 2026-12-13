using System;
using System.Text;

namespace Kamerton.TensorPack;

internal static class TensorPackName
{
    private static readonly UTF8Encoding StrictUtf8 = new(false, true);

    internal static byte[] Encode(string name)
    {
        ArgumentNullException.ThrowIfNull(name);
        if (name.Length is < 1 or > TensorPackFormat.MaximumNameByteCount || !HasCanonicalGrammar(name))
        {
            throw new TensorPackConfigurationException("Tensor name is outside the canonical grammar.");
        }

        try
        {
            return StrictUtf8.GetBytes(name);
        }
        catch (EncoderFallbackException error)
        {
            throw new TensorPackConfigurationException("Tensor name is not strict UTF-8.", error);
        }
    }

    internal static string Decode(ReadOnlySpan<byte> encoded)
    {
        ValidateEncoded(encoded);

        try
        {
            return StrictUtf8.GetString(encoded);
        }
        catch (DecoderFallbackException error)
        {
            throw new TensorPackFormatException("Tensor name is not strict UTF-8.", error);
        }
    }

    internal static void ValidateEncoded(ReadOnlySpan<byte> encoded)
    {
        if (encoded.Length is < 1 or > TensorPackFormat.MaximumNameByteCount)
        {
            throw new TensorPackFormatException("Tensor name byte count is invalid.");
        }

        if (!HasCanonicalGrammar(encoded))
        {
            throw new TensorPackFormatException("Tensor name is not strict UTF-8 with canonical grammar.");
        }
    }

    internal static int CompareUnsignedUtf8(ReadOnlySpan<byte> left, ReadOnlySpan<byte> right)
    {
        int sharedCount = Math.Min(left.Length, right.Length);
        for (int index = 0; index < sharedCount; index++)
        {
            int comparison = left[index].CompareTo(right[index]);
            if (comparison != 0)
            {
                return comparison;
            }
        }

        return left.Length.CompareTo(right.Length);
    }

    private static bool HasCanonicalGrammar(string name)
    {
        NameGrammarState state = NameGrammarState.FirstSegmentStart;
        foreach (char codeUnit in name.AsSpan())
        {
            if (!TryAdvanceGrammarState(codeUnit, ref state))
            {
                return false;
            }
        }

        return state is NameGrammarState.NamedSegment or NameGrammarState.NumericSegment;
    }

    private static bool HasCanonicalGrammar(ReadOnlySpan<byte> name)
    {
        NameGrammarState state = NameGrammarState.FirstSegmentStart;
        foreach (byte codeUnit in name)
        {
            if (!TryAdvanceGrammarState(codeUnit, ref state))
            {
                return false;
            }
        }

        return state is NameGrammarState.NamedSegment or NameGrammarState.NumericSegment;
    }

    private static bool TryAdvanceGrammarState(int codeUnit, ref NameGrammarState state)
    {
        if (codeUnit == '.')
        {
            bool completeSegment = state is NameGrammarState.NamedSegment or NameGrammarState.NumericSegment;
            state = NameGrammarState.LaterSegmentStart;
            return completeSegment;
        }

        switch (state)
        {
            case NameGrammarState.FirstSegmentStart:
                state = NameGrammarState.NamedSegment;
                return IsLowerAscii(codeUnit);
            case NameGrammarState.LaterSegmentStart:
                state = IsDigit(codeUnit) ? NameGrammarState.NumericSegment : NameGrammarState.NamedSegment;
                return IsLowerAscii(codeUnit) || IsDigit(codeUnit);
            case NameGrammarState.NamedSegment:
                return IsLowerAscii(codeUnit) || IsDigit(codeUnit) || codeUnit == '_';
            case NameGrammarState.NumericSegment:
                return IsDigit(codeUnit);
            default:
                return false;
        }
    }

    private static bool IsDigit(int value)
    {
        return value is >= '0' and <= '9';
    }

    private static bool IsLowerAscii(int value)
    {
        return value is >= 'a' and <= 'z';
    }

    private enum NameGrammarState
    {
        FirstSegmentStart,
        LaterSegmentStart,
        NamedSegment,
        NumericSegment,
    }
}
