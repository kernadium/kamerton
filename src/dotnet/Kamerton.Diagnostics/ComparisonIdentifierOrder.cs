using System;
using System.Collections.Generic;
using System.Text;

namespace Kamerton.Diagnostics;

/// <summary>Canonical comparison identifiers are ordered by strict UTF-8 bytes, not CLR UTF-16 code units.</summary>
internal static class ComparisonIdentifierOrder
{
    private static readonly UTF8Encoding Encoding = new(false, true);
    internal static IComparer<string> Bytewise { get; } = Comparer<string>.Create(Compare);

    private static int Compare(string left, string right)
    {
        return Encoding.GetBytes(left).AsSpan().SequenceCompareTo(Encoding.GetBytes(right));
    }
}
