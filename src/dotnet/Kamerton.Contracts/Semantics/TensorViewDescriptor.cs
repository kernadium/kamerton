using System;

namespace Kamerton.Contracts.Semantics;

/// <summary>Immutable backend-free value containing all nine LAYOUT-001 view fields.</summary>
public sealed class TensorViewDescriptor : IEquatable<TensorViewDescriptor>
{
    private readonly byte[] axisOrder;
    private readonly ulong[] stridesElements;

    /// <summary>Creates, validates, and classifies a complete tensor-view descriptor.</summary>
    public TensorViewDescriptor(
        TensorShape shape,
        ReadOnlySpan<ulong> stridesElements,
        ulong storageOffsetElements,
        ulong storageExtentElements,
        StorageIdentity storageIdentity,
        ReadOnlySpan<byte> axisOrder,
        NormalizedLayoutTransform transform,
        ElementDType elementDType
    )
    {
        Shape = shape ?? throw new ArgumentNullException(nameof(shape));
        StorageIdentity = storageIdentity ?? throw new ArgumentNullException(nameof(storageIdentity));
        Transform = transform ?? throw new ArgumentNullException(nameof(transform));
        this.stridesElements = stridesElements.ToArray();
        StorageOffsetElements = storageOffsetElements;
        StorageExtentElements = storageExtentElements;
        this.axisOrder = axisOrder.ToArray();
        ElementDType = elementDType;
        ViewClass = TensorViewDescriptorAdmission.ValidateAndClassify(this);
    }

    /// <summary>Gets the descriptor rank.</summary>
    public byte Rank => checked((byte)Shape.Rank);

    /// <summary>Gets the immutable logical shape.</summary>
    public TensorShape Shape { get; }

    /// <summary>Gets the logical element strides.</summary>
    public ReadOnlySpan<ulong> StridesElements => stridesElements;

    /// <summary>Gets the checked offset from the beginning of storage.</summary>
    public ulong StorageOffsetElements { get; }

    /// <summary>Gets the number of addressable elements in the identified storage.</summary>
    public ulong StorageExtentElements { get; }

    /// <summary>Gets the opaque allocation identity used for alias checks.</summary>
    public StorageIdentity StorageIdentity { get; }

    /// <summary>Gets logical axes ordered from slowest-changing to fastest-changing.</summary>
    public ReadOnlySpan<byte> AxisOrder => axisOrder;

    /// <summary>Gets the normalized source-axis permutation and positive steps.</summary>
    public NormalizedLayoutTransform Transform { get; }

    /// <summary>Gets the tensor element dtype identity.</summary>
    public ElementDType ElementDType { get; }

    /// <summary>Gets the uniquely derived LAYOUT-001 view class.</summary>
    public TensorViewClass ViewClass { get; }

    /// <summary>Creates a canonical zero-offset row-major descriptor.</summary>
    public static TensorViewDescriptor CreateContiguous(
        TensorShape shape,
        ulong storageExtentElements,
        StorageIdentity storageIdentity,
        ElementDType elementDType
    )
    {
        ArgumentNullException.ThrowIfNull(shape);
        byte[] axes = TensorViewDescriptorAdmission.IdentityAxes(shape.Rank);
        ulong[] steps = new ulong[shape.Rank];
        Array.Fill(steps, 1UL);
        return new TensorViewDescriptor(
            shape,
            TensorViewDescriptorAdmission.CanonicalStrides(shape),
            0,
            storageExtentElements,
            storageIdentity,
            axes,
            new NormalizedLayoutTransform(axes, steps),
            elementDType
        );
    }

    /// <inheritdoc />
    public bool Equals(TensorViewDescriptor? other)
    {
        return ReferenceEquals(this, other)
            || (
                other is not null
                && Shape == other.Shape
                && StridesElements.SequenceEqual(other.StridesElements)
                && StorageOffsetElements == other.StorageOffsetElements
                && StorageExtentElements == other.StorageExtentElements
                && StorageIdentity == other.StorageIdentity
                && AxisOrder.SequenceEqual(other.AxisOrder)
                && Transform.Equals(other.Transform)
                && ElementDType == other.ElementDType
            );
    }

    /// <inheritdoc />
    public override bool Equals(object? obj)
    {
        return Equals(obj as TensorViewDescriptor);
    }

    /// <inheritdoc />
    public override int GetHashCode()
    {
        HashCode hash = new();
        hash.Add(Shape);
        AddValues(ref hash, StridesElements);
        hash.Add(StorageOffsetElements);
        hash.Add(StorageExtentElements);
        hash.Add(StorageIdentity);
        AddValues(ref hash, AxisOrder);
        hash.Add(Transform);
        hash.Add(ElementDType);
        return hash.ToHashCode();
    }

    /// <summary>Returns whether two descriptors contain identical values.</summary>
    public static bool operator ==(TensorViewDescriptor? left, TensorViewDescriptor? right)
    {
        return left is null ? right is null : left.Equals(right);
    }

    /// <summary>Returns whether two descriptors contain different values.</summary>
    public static bool operator !=(TensorViewDescriptor? left, TensorViewDescriptor? right)
    {
        return !(left == right);
    }

    private static void AddValues<TValue>(ref HashCode hash, ReadOnlySpan<TValue> values)
    {
        foreach (TValue value in values)
        {
            hash.Add(value);
        }
    }
}
