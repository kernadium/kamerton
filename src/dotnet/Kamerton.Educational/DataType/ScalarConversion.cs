using System.Numerics;
using DataTypeOperations = Kamerton.DataTypes.DataTypeOperations;

namespace Kamerton.Educational.DataType;

/// <summary>Binding-aware strict scalar conversion exposed to engine operations.</summary>
internal static class ScalarConversion
{
    internal static float ConvertToBinary32(double value, ConversionBinding binding)
    {
        ConversionBinding authenticated = RequireBinding(binding);
        authenticated.RequireBinary64ToBinary32();
        return DataTypeOperations.ConvertScalarToBinary32(value);
    }

    internal static BFloat16 ConvertToBFloat16(double value, ConversionBinding binding)
    {
        ConversionBinding authenticated = RequireBinding(binding);
        authenticated.RequireBinary64ToBFloat16();
        return DataTypeOperations.ConvertScalarToBFloat16(value);
    }

    private static ConversionBinding RequireBinding(ConversionBinding binding)
    {
        return binding
            ?? throw DataTypeBindingTokens.AuthenticationFailure(
                "Scalar conversion requires an authenticated conversion binding."
            );
    }
}
