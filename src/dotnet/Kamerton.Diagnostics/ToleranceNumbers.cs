using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Numerics;
using System.Text.Json;
using Kamerton.SnapshotArtifacts;
using Kamerton.SnapshotArtifacts.Selftest;

namespace Kamerton.Diagnostics;

/// <summary>Strict numerical leaf decoding for exact retained TOL-001 comparison inputs.</summary>
internal static class ToleranceNumbers
{
    internal static double Nonnegative(JsonElement value)
    {
        if (value.ValueKind != JsonValueKind.Number || !value.TryGetDouble(out double number))
        {
            throw new JsonException("Tolerance leaf requires a finite nonnegative numerical value.");
        }
        DirectedBounds.RequireNonnegative(number);
        return number;
    }

    internal static double? OptionalNonnegative(JsonElement value)
    {
        return value.ValueKind == JsonValueKind.Null ? null : Nonnegative(value);
    }

    internal static ulong Count(JsonElement value)
    {
        SnapshotJson.RequireCount(value);
        return ulong.Parse(value.GetString()!, CultureInfo.InvariantCulture);
    }

    internal static BigInteger DecimalInteger(JsonElement value)
    {
        string text = SelftestComparisonRecords.Text(value);
        bool hasLeadingZero = text.Length > 1 && text[0] == '0';
        return hasLeadingZero || text.Any(character => character is < '0' or > '9')
            ? throw new JsonException("Tolerance fraction requires exact canonical nonnegative decimal text.")
            : BigInteger.Parse(text, NumberStyles.None, CultureInfo.InvariantCulture);
    }

    internal static ComparisonSequence<ulong> Shape(JsonElement value)
    {
        SnapshotJson.RequireArray(value);
        ulong[] shape =
        [
            .. value
                .EnumerateArray()
                .Select(dimension =>
                    dimension.ValueKind == JsonValueKind.Number
                    && dimension.TryGetUInt64(out ulong count)
                    && count is > 0 and <= int.MaxValue
                        ? count
                        : throw new JsonException(
                            "Retained comparison shape requires positive bounded integer dimensions."
                        )
                ),
        ];
        return new ComparisonSequence<ulong>(shape);
    }

    internal static double[] Tensor(JsonElement value, ComparisonSequence<ulong> shape)
    {
        List<double> values = [];
        AppendTensor(value, shape, 0, values);
        return [.. values];
    }

    private static void AppendTensor(JsonElement value, ComparisonSequence<ulong> shape, int depth, List<double> values)
    {
        if (depth == shape.Count)
        {
            values.Add(Nonnegative(value));
            return;
        }
        if (value.ValueKind != JsonValueKind.Array || (ulong)value.GetArrayLength() != shape[depth])
        {
            throw new JsonException("Retained tolerance coordinate tensor must match its exact declared shape.");
        }
        foreach (JsonElement child in value.EnumerateArray())
        {
            AppendTensor(child, shape, depth + 1, values);
        }
    }
}
