using System;
using System.Collections.Generic;
using System.Collections.ObjectModel;
using System.Globalization;

namespace Kamerton.Contracts.V1.Capability;

internal static class CapabilityContractValidation
{
    internal static string RequireIdentity(string value, string parameterName)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(value, parameterName);
        return value;
    }

    internal static string RequireDtype(string value, string parameterName)
    {
        return DtypeIndex(value) >= 0
            ? value
            : throw new ArgumentException("Dtype must be bf16, fp16, or fp32.", parameterName);
    }

    internal static int DtypeIndex(string value)
    {
        return value switch
        {
            "bf16" => 0,
            "fp16" => 1,
            "fp32" => 2,
            _ => -1,
        };
    }

    internal static string RequirePositiveUInt64(string value, string parameterName)
    {
        bool valid = ulong.TryParse(value, NumberStyles.None, CultureInfo.InvariantCulture, out ulong parsed);
        bool canonical =
            valid
            && parsed != 0
            && string.Equals(value, parsed.ToString(CultureInfo.InvariantCulture), StringComparison.Ordinal);
        return canonical
            ? value
            : throw new ArgumentException("Value must be a canonical positive-u64 string.", parameterName);
    }

    internal static string RequireSha256(string value, string parameterName)
    {
        if (!HexDigestFormat.IsLowerSha256(value))
        {
            throw new ArgumentException("Value must be lowercase SHA-256.", parameterName);
        }

        return value;
    }

    internal static string RequireEvidencePath(string value, string parameterName)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(value, parameterName);
        string[] segments = value.Split('/');
        bool invalid =
            value[0] == '/'
            || value.Contains('\\', StringComparison.Ordinal)
            || value.Contains('\0', StringComparison.Ordinal)
            || segments[0].Contains(':', StringComparison.Ordinal);
        foreach (string segment in segments)
        {
            invalid |= segment.Length == 0 || segment is "." or "..";
        }

        return invalid
            ? throw new ArgumentException(
                "Evidence path must be canonical and output-directory-relative.",
                parameterName
            )
            : value;
    }

    internal static string RequireJsonPointer(string value, string parameterName)
    {
        ArgumentNullException.ThrowIfNull(value, parameterName);
        if (value.Length != 0 && value[0] != '/')
        {
            throw new ArgumentException("Value must be an RFC 6901 JSON pointer.", parameterName);
        }

        for (int index = 0; index < value.Length; index++)
        {
            if (value[index] == '~' && (index + 1 == value.Length || value[index + 1] is not ('0' or '1')))
            {
                throw new ArgumentException("Value must be an RFC 6901 JSON pointer.", parameterName);
            }
        }

        return value;
    }

    internal static string RequireRfc3339Utc(string value, string parameterName)
    {
        bool valid = DateTimeOffset.TryParseExact(
            value,
            "yyyy-MM-dd'T'HH:mm:ss'Z'",
            CultureInfo.InvariantCulture,
            DateTimeStyles.AssumeUniversal | DateTimeStyles.AdjustToUniversal,
            out _
        );
        return valid
            ? value
            : throw new ArgumentException(
                "Value must be an exact second-precision RFC 3339 UTC instant.",
                parameterName
            );
    }

    internal static ReadOnlyCollection<TValue> Capture<TValue>(IReadOnlyList<TValue> values)
        where TValue : class
    {
        ArgumentNullException.ThrowIfNull(values);
        TValue[] captured = new TValue[values.Count];
        for (int index = 0; index < values.Count; index++)
        {
            captured[index] = values[index]
                ?? throw new ArgumentException("Collections cannot contain null.", nameof(values));
        }

        return Array.AsReadOnly(captured);
    }

    internal static void RequirePositiveUInt64WhenReported(CapabilityFactSlot<string> slot, string parameterName)
    {
        if (slot.SlotState == "reported")
        {
            _ = RequirePositiveUInt64(slot.Value!, parameterName);
        }
    }

    internal static void ValidateTileShapeSlot(CapabilityFactSlot<IReadOnlyList<NativeMatrixTileShape>> slot)
    {
        if (slot.SlotState != "reported")
        {
            return;
        }

        IReadOnlyList<NativeMatrixTileShape> shapes = slot.Value!;
        if (shapes.Count == 0)
        {
            throw new ArgumentException("Reported matrix tile shapes must be nonempty.");
        }

        for (int index = 1; index < shapes.Count; index++)
        {
            if (CompareTileShapes(shapes[index - 1], shapes[index]) >= 0)
            {
                throw new ArgumentException("Matrix tile shapes must be unique and in ascending numeric tuple order.");
            }
        }
    }

    internal static int CompareDeviceKeys(CapabilityDeviceKey left, CapabilityDeviceKey right)
    {
        int result = string.CompareOrdinal(left.EngineId, right.EngineId);
        result = result != 0 ? result : string.CompareOrdinal(left.BackendId, right.BackendId);
        result = result != 0 ? result : string.CompareOrdinal(left.ProviderId, right.ProviderId);
        result = result != 0 ? result : string.CompareOrdinal(left.DeviceId, right.DeviceId);
        result = result != 0 ? result : string.CompareOrdinal(left.TargetIdentity.Scheme, right.TargetIdentity.Scheme);
        return result != 0 ? result : string.CompareOrdinal(left.TargetIdentity.Value, right.TargetIdentity.Value);
    }

    private static int CompareTileShapes(NativeMatrixTileShape left, NativeMatrixTileShape right)
    {
        int result = ulong.Parse(left.Rows, CultureInfo.InvariantCulture)
            .CompareTo(ulong.Parse(right.Rows, CultureInfo.InvariantCulture));
        result =
            result != 0
                ? result
                : ulong.Parse(left.Columns, CultureInfo.InvariantCulture)
                    .CompareTo(ulong.Parse(right.Columns, CultureInfo.InvariantCulture));
        return result != 0
            ? result
            : ulong.Parse(left.Inner, CultureInfo.InvariantCulture)
                .CompareTo(ulong.Parse(right.Inner, CultureInfo.InvariantCulture));
    }
}
