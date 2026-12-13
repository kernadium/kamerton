using System;

namespace Kamerton.Optimized.Kernels.Kernel;

/// <summary>Reports a stable refusal from an optimized numerical operation.</summary>
public sealed class KernelException : ArgumentException
{
    internal const string EmptyTensor = "empty_tensor";
    internal const string ExtentOverflow = "extent_overflow";
    internal const string NonFinite = "non_finite";
    internal const string StaleOrMissingCache = "stale_or_missing_cache";
    internal const string ClassIndexOutOfRange = "class_index_out_of_range";
    internal const string DimensionMismatch = "dimension_mismatch";
    internal const string RankMismatch = "rank_mismatch";
    internal const string ShapeMismatch = "shape_mismatch";
    internal const string InvalidEpsilon = "invalid_epsilon";
    internal const string SimdUnavailable = "simd_unavailable";
    internal const string UnsupportedViewOrDType = "unsupported_view_or_dtype";

    internal KernelException(string code, string message)
        : base(message)
    {
        Code = code;
    }

    internal KernelException(string code, string message, Exception innerException)
        : base(message, innerException)
    {
        Code = code;
    }

    /// <summary>
    /// Gets the existing stable numerical failure identity, including stale-cache and dtype refusals.
    /// </summary>
    public string Code { get; }
}
