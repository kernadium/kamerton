using System;

namespace Kamerton.Educational.Kernels;

/// <summary>An educational graph/operator refusal with its existing stable classification code.</summary>
public sealed class OperatorException : Exception
{
    internal const string ClassIndexOutOfRange = "class_index_out_of_range";
    internal const string DimensionMismatch = "dimension_mismatch";
    internal const string ElementCountOverflow = "element_count_overflow";
    internal const string EmptyShape = "empty_shape";
    internal const string ExtentOverflow = "extent_overflow";
    internal const string InvalidEpsilon = "invalid_epsilon";
    internal const string RankMismatch = "rank_mismatch";
    internal const string ShapeMismatch = "shape_mismatch";
    internal const string SharedDimensionMismatch = "shared_dimension_mismatch";
    internal const string StaleOrMissingCache = "stale_or_missing_cache";
    internal const string UnsupportedDestinationDType = "unsupported_destination_dtype";
    internal const string UnsupportedSourceDType = "unsupported_source_dtype";
    internal const string UnsupportedView = "unsupported_view";
    internal const string UnsupportedViewOrDtype = "unsupported_view_or_dtype";

    internal OperatorException(string code, string message, Exception? innerException = null)
        : base(message, innerException)
    {
        Code = code;
    }

    /// <summary>Gets the existing shape, dtype, layout, or cache-refusal code without parsing the message.</summary>
    public string Code { get; }
}
