using System;

namespace Kamerton.Contracts.Semantics;

/// <summary>Immutable source-axis permutation and positive logical-axis steps.</summary>
public sealed class NormalizedLayoutTransform : IEquatable<NormalizedLayoutTransform>
{
    private readonly byte[] sourceAxisForLogicalAxis;
    private readonly ulong[] stepElements;

    /// <summary>Creates a validated normalized layout transform.</summary>
    public NormalizedLayoutTransform(ReadOnlySpan<byte> sourceAxisForLogicalAxis, ReadOnlySpan<ulong> stepElements)
    {
        if (sourceAxisForLogicalAxis.Length != stepElements.Length)
        {
            throw new ArgumentException("Transform arrays must have equal lengths.");
        }

        RequirePermutation(sourceAxisForLogicalAxis);
        foreach (ulong step in stepElements)
        {
            if (step == 0)
            {
                throw new ArgumentOutOfRangeException(nameof(stepElements));
            }
        }

        this.sourceAxisForLogicalAxis = sourceAxisForLogicalAxis.ToArray();
        this.stepElements = stepElements.ToArray();
    }

    /// <summary>Gets the source axis corresponding to each logical axis.</summary>
    public ReadOnlySpan<byte> SourceAxisForLogicalAxis => sourceAxisForLogicalAxis;

    /// <summary>Gets the positive step in elements for each logical axis.</summary>
    public ReadOnlySpan<ulong> StepElements => stepElements;

    /// <summary>Gets whether the source-axis permutation is nonidentity.</summary>
    public bool HasNonidentityPermutation
    {
        get
        {
            for (int axis = 0; axis < sourceAxisForLogicalAxis.Length; axis++)
            {
                if (sourceAxisForLogicalAxis[axis] != axis)
                {
                    return true;
                }
            }

            return false;
        }
    }

    /// <summary>Gets whether both permutation and all steps form the identity transform.</summary>
    public bool IsIdentity
    {
        get
        {
            for (int axis = 0; axis < sourceAxisForLogicalAxis.Length; axis++)
            {
                if (sourceAxisForLogicalAxis[axis] != axis || stepElements[axis] != 1)
                {
                    return false;
                }
            }

            return true;
        }
    }

    /// <inheritdoc />
    public bool Equals(NormalizedLayoutTransform? other)
    {
        return ReferenceEquals(this, other)
            || (
                other is not null
                && SourceAxisForLogicalAxis.SequenceEqual(other.SourceAxisForLogicalAxis)
                && StepElements.SequenceEqual(other.StepElements)
            );
    }

    /// <inheritdoc />
    public override bool Equals(object? obj)
    {
        return Equals(obj as NormalizedLayoutTransform);
    }

    /// <inheritdoc />
    public override int GetHashCode()
    {
        HashCode hash = new();
        AddValues(ref hash, SourceAxisForLogicalAxis);
        AddValues(ref hash, StepElements);
        return hash.ToHashCode();
    }

    /// <summary>Returns whether two normalized transforms contain identical values.</summary>
    public static bool operator ==(NormalizedLayoutTransform? left, NormalizedLayoutTransform? right)
    {
        return left is null ? right is null : left.Equals(right);
    }

    /// <summary>Returns whether two normalized transforms contain different values.</summary>
    public static bool operator !=(NormalizedLayoutTransform? left, NormalizedLayoutTransform? right)
    {
        return !(left == right);
    }

    private static void RequirePermutation(ReadOnlySpan<byte> axes)
    {
        Span<bool> seen = stackalloc bool[axes.Length];
        foreach (byte axis in axes)
        {
            if (axis >= axes.Length || seen[axis])
            {
                throw new ArgumentException("Source axes must be an exact permutation.", nameof(axes));
            }

            seen[axis] = true;
        }
    }

    private static void AddValues<TValue>(ref HashCode hash, ReadOnlySpan<TValue> values)
    {
        foreach (TValue value in values)
        {
            hash.Add(value);
        }
    }
}
