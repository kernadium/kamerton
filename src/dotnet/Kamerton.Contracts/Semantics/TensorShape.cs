using System;

namespace Kamerton.Contracts.Semantics;

/// <summary>
/// Immutable backend-free tensor shape with a checked element count.
/// </summary>
public sealed class TensorShape : IEquatable<TensorShape>
{
    // TENSORPACK-001/LAYOUT-001 contract: canonical v1 admits ranks 0 through 8; changing this
    // value changes the shape/container contract rather than an implementation tuning choice.
    private const int MaximumRank = 8;
    private readonly ulong[] dimensions;

    /// <summary>Validates and owns dimensions for a rank-zero through rank-eight tensor.</summary>
    /// <param name="dimensions">The canonical positive dimensions; an empty span denotes a scalar.</param>
    /// <exception cref="ArgumentOutOfRangeException">
    /// The rank exceeds eight or a non-scalar dimension is zero.
    /// </exception>
    /// <exception cref="OverflowException">The checked element count exceeds <see cref="ulong.MaxValue"/>.</exception>
    public TensorShape(ReadOnlySpan<ulong> dimensions)
    {
        if (dimensions.Length > MaximumRank)
        {
            throw new ArgumentOutOfRangeException(nameof(dimensions));
        }

        this.dimensions = dimensions.ToArray();
        ulong elementCount = 1;
        foreach (ulong dimension in this.dimensions)
        {
            if (dimension == 0)
            {
                throw new ArgumentOutOfRangeException(nameof(dimensions));
            }

            elementCount = checked(elementCount * dimension);
        }

        ElementCount = elementCount;
    }

    /// <summary>Gets the immutable canonical dimensions.</summary>
    public ReadOnlySpan<ulong> Dimensions => dimensions;

    /// <summary>Gets the checked product of all dimensions; a scalar contains one element.</summary>
    public ulong ElementCount { get; }

    /// <summary>Gets the tensor rank.</summary>
    public int Rank => dimensions.Length;

    /// <summary>Gets the dimension at a zero-based axis.</summary>
    /// <param name="axis">The zero-based axis.</param>
    public ulong this[int axis] => dimensions[axis];

    /// <inheritdoc />
    public bool Equals(TensorShape? other)
    {
        return ReferenceEquals(this, other) || (other is not null && Dimensions.SequenceEqual(other.Dimensions));
    }

    /// <inheritdoc />
    public override bool Equals(object? obj)
    {
        return obj is TensorShape other && Equals(other);
    }

    /// <inheritdoc />
    public override int GetHashCode()
    {
        // HashCode is intentionally process-local. Shape hashes never enter wire or artifact identity.
        HashCode hash = new();
        foreach (ulong dimension in dimensions)
        {
            hash.Add(dimension);
        }

        return hash.ToHashCode();
    }

    /// <summary>Returns whether two tensor shapes contain the same ordered dimensions.</summary>
    public static bool operator ==(TensorShape? left, TensorShape? right)
    {
        return left is null ? right is null : left.Equals(right);
    }

    /// <summary>Returns whether two tensor shapes contain different ordered dimensions.</summary>
    public static bool operator !=(TensorShape? left, TensorShape? right)
    {
        return !(left == right);
    }
}
