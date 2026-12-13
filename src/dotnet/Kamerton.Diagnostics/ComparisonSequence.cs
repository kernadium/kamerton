using System;
using System.Collections;
using System.Collections.Generic;
using System.Linq;

namespace Kamerton.Diagnostics;

/// <summary>Detached ordered comparison values with structural equality, not mutable record-array identity.</summary>
internal sealed class ComparisonSequence<TValue> : IReadOnlyList<TValue>, IEquatable<ComparisonSequence<TValue>>
{
    private readonly TValue[] values;

    internal ComparisonSequence(IEnumerable<TValue> values)
    {
        this.values = [.. values];
    }

    public int Count => values.Length;
    public TValue this[int index] => values[index];

    public bool Equals(ComparisonSequence<TValue>? other)
    {
        return other is not null && values.SequenceEqual(other.values);
    }

    public override bool Equals(object? obj)
    {
        return obj is ComparisonSequence<TValue> other && Equals(other);
    }

    public override int GetHashCode()
    {
        HashCode hash = new();
        foreach (TValue value in values)
        {
            hash.Add(value);
        }
        return hash.ToHashCode();
    }

    public IEnumerator<TValue> GetEnumerator()
    {
        return ((IEnumerable<TValue>)values).GetEnumerator();
    }

    IEnumerator IEnumerable.GetEnumerator()
    {
        return GetEnumerator();
    }

    public static bool operator ==(ComparisonSequence<TValue>? left, ComparisonSequence<TValue>? right)
    {
        return left is null ? right is null : left.Equals(right);
    }

    public static bool operator !=(ComparisonSequence<TValue>? left, ComparisonSequence<TValue>? right)
    {
        return !(left == right);
    }
}
