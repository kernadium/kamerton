using System;

namespace Kamerton.Contracts.Semantics;

/// <summary>Closed LAYOUT-001 classification of one admitted tensor view.</summary>
public enum TensorViewClass
{
    /// <summary>Zero-offset identity-transform canonical row-major view.</summary>
    ContiguousZeroOffsetRowMajor,

    /// <summary>Zero-offset view with a nonidentity permutation.</summary>
    TransposedOrPermutedZeroOffset,

    /// <summary>Nonzero-offset identity-transform canonical row-major view.</summary>
    OffsetContiguous,

    /// <summary>Valid nonoverlapping positive-step view outside the other classes.</summary>
    StridedNoncontiguous,
}

/// <summary>Stable protected identifiers for <see cref="TensorViewClass"/>.</summary>
public static class TensorViewClassContract
{
    /// <summary>Returns the canonical protected identifier for a registered view class.</summary>
    public static string GetId(TensorViewClass value)
    {
        return value switch
        {
            TensorViewClass.ContiguousZeroOffsetRowMajor => "contiguous_zero_offset_row_major",
            TensorViewClass.TransposedOrPermutedZeroOffset => "transposed_or_permuted_zero_offset",
            TensorViewClass.OffsetContiguous => "offset_contiguous",
            TensorViewClass.StridedNoncontiguous => "strided_noncontiguous",
            _ => throw new ArgumentOutOfRangeException(nameof(value), "View class is outside the closed identity set."),
        };
    }
}
