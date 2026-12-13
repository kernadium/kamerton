using System;
using System.Numerics;

namespace Kamerton.Contracts.Semantics;

/// <summary>Closed scalar-storage identities used by tensor descriptors.</summary>
public enum ElementDType
{
    /// <summary>IEEE-754 binary16.</summary>
    Binary16,

    /// <summary>IEEE-754 bfloat16.</summary>
    BFloat16,

    /// <summary>IEEE-754 binary32.</summary>
    Binary32,

    /// <summary>IEEE-754 binary64.</summary>
    Binary64,

    /// <summary>Unsigned eight-bit integer.</summary>
    Unsigned8,

    /// <summary>Signed eight-bit integer.</summary>
    Signed8,

    /// <summary>Unsigned 32-bit integer.</summary>
    Unsigned32,

    /// <summary>Unsigned 64-bit integer.</summary>
    Unsigned64,
}

/// <summary>Stable protected identifiers and widths for <see cref="ElementDType"/>.</summary>
public static class ElementDTypeContract
{
    /// <summary>Returns the canonical scalar byte count for a registered dtype.</summary>
    public static int GetByteCount(ElementDType value)
    {
        return value switch
        {
            ElementDType.Binary16 or ElementDType.BFloat16 => 2,
            ElementDType.Binary32 or ElementDType.Unsigned32 => 4,
            ElementDType.Binary64 or ElementDType.Unsigned64 => 8,
            ElementDType.Unsigned8 or ElementDType.Signed8 => 1,
            _ => throw UnknownDType(),
        };
    }

    /// <summary>Returns the canonical protected identifier for a registered dtype.</summary>
    public static string GetId(ElementDType value)
    {
        return value switch
        {
            ElementDType.Binary16 => "fp16",
            ElementDType.BFloat16 => "bf16",
            ElementDType.Binary32 => "fp32",
            ElementDType.Binary64 => "fp64",
            ElementDType.Unsigned8 => "uint8",
            ElementDType.Signed8 => "int8",
            ElementDType.Unsigned32 => "uint32",
            ElementDType.Unsigned64 => "uint64",
            _ => throw UnknownDType(),
        };
    }

    /// <summary>Returns the exact CLR scalar type used by the standard .NET binding.</summary>
    public static Type GetStorageElementType(ElementDType value)
    {
        return value switch
        {
            ElementDType.Binary16 => typeof(Half),
            ElementDType.BFloat16 => typeof(BFloat16),
            ElementDType.Binary32 => typeof(float),
            ElementDType.Binary64 => typeof(double),
            ElementDType.Unsigned8 => typeof(byte),
            ElementDType.Signed8 => typeof(sbyte),
            ElementDType.Unsigned32 => typeof(uint),
            ElementDType.Unsigned64 => typeof(ulong),
            _ => throw UnknownDType(),
        };
    }

    /// <summary>Parses an exact protected dtype identifier without aliases.</summary>
    public static bool TryFromId(string id, out ElementDType value)
    {
        value = id switch
        {
            "fp16" => ElementDType.Binary16,
            "bf16" => ElementDType.BFloat16,
            "fp32" => ElementDType.Binary32,
            "fp64" => ElementDType.Binary64,
            "uint8" => ElementDType.Unsigned8,
            "int8" => ElementDType.Signed8,
            "uint32" => ElementDType.Unsigned32,
            "uint64" => ElementDType.Unsigned64,
            _ => default,
        };
        return id is "fp16" or "bf16" or "fp32" or "fp64" or "uint8" or "int8" or "uint32" or "uint64";
    }

    private static ArgumentOutOfRangeException UnknownDType()
    {
        return new ArgumentOutOfRangeException("value", "Dtype is outside the closed identity set.");
    }
}
