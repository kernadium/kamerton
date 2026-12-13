using Kamerton.Contracts.Semantics;

namespace Kamerton.TensorPack;

/// <summary>Owns the frozen TensorPack v1 wire mapping for semantic element dtypes.</summary>
internal static class TensorPackDataTypeCode
{
    internal static byte Encode(ElementDType value)
    {
        return value switch
        {
            ElementDType.Binary32 => 1,
            ElementDType.Binary64 => 2,
            ElementDType.Binary16 => 3,
            ElementDType.BFloat16 => 4,
            ElementDType.Unsigned8 => 5,
            ElementDType.Signed8 => 6,
            ElementDType.Unsigned32 => 7,
            ElementDType.Unsigned64 => 8,
            _ => throw new TensorPackConfigurationException("Element dtype has no TensorPack v1 wire code."),
        };
    }

    internal static bool TryDecode(byte code, out ElementDType value)
    {
        value = code switch
        {
            1 => ElementDType.Binary32,
            2 => ElementDType.Binary64,
            3 => ElementDType.Binary16,
            4 => ElementDType.BFloat16,
            5 => ElementDType.Unsigned8,
            6 => ElementDType.Signed8,
            7 => ElementDType.Unsigned32,
            8 => ElementDType.Unsigned64,
            _ => default,
        };
        return code is >= 1 and <= 8;
    }
}
