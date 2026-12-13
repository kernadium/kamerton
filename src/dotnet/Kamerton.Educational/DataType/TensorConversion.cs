using System.Collections.Generic;
using System.Numerics;
using Kamerton.Contracts.Semantics;
using Kamerton.DataTypes;
using DataTypeOperations = Kamerton.DataTypes.DataTypeOperations;

namespace Kamerton.Educational.DataType;

/// <summary>Complete atomic result of one authenticated direct tensor conversion.</summary>
internal sealed record TensorConversionResult(
    TensorView Destination,
    ResolvedConversionRouteIdentity ExecutedRouteDisclosure,
    IReadOnlyList<TensorMaterializationRecord> MaterializationRecords
);

/// <summary>Direct rank-generic fp64 tensor conversion with no hidden materialization.</summary>
internal static class TensorConversion
{
    private static readonly IReadOnlyList<TensorMaterializationRecord> NoMaterializationRecords = [];

    internal static TensorConversionResult ConvertTensor(TensorView source, ConversionBinding binding)
    {
        ResolvedConversionRouteIdentity executedRoute = AuthenticateBinding(binding);
        RequireBinary64Source(source);

        TensorView destination = binding.IsBinary64ToBinary32()
            ? ConvertToBinary32(source, binding)
            : ConvertToBFloat16(source, binding);
        return new TensorConversionResult(destination, executedRoute, NoMaterializationRecords);
    }

    private static ResolvedConversionRouteIdentity AuthenticateBinding(ConversionBinding binding)
    {
        if (binding is null)
        {
            throw DataTypeBindingTokens.AuthenticationFailure("Tensor conversion binding is missing.");
        }

        if (binding.IsBinary64ToBinary32())
        {
            binding.RequireBinary64ToBinary32();
        }
        else
        {
            binding.RequireBinary64ToBFloat16();
        }

        return binding.CreateExecutedRouteDisclosure();
    }

    private static void RequireBinary64Source(TensorView source)
    {
        if (source is null)
        {
            throw new DataTypeException("Tensor-conversion source is missing.");
        }

        if (source.ElementDType != ElementDType.Binary64)
        {
            throw DataTypeBindingTokens.AuthenticationFailure(
                "Tensor-conversion source dtype does not match the authenticated route."
            );
        }
    }

    private static TensorView ConvertToBinary32(TensorView source, ConversionBinding binding)
    {
        try
        {
            binding.RequireBinary64ToBinary32();
            DataTypeTensorConversionResult converted = DataTypeOperations.ConvertTensor(
                source.GetStorageArray<double>(),
                source.Descriptor,
                ElementDType.Binary32
            );
            return TensorView.AdmitContiguous(converted.GetStorage<float>(), source.Shape, ElementDType.Binary32);
        }
        catch (DataTypeConversionException error)
        {
            throw new DataTypeException(error.Message, error);
        }
    }

    private static TensorView ConvertToBFloat16(TensorView source, ConversionBinding binding)
    {
        try
        {
            binding.RequireBinary64ToBFloat16();
            DataTypeTensorConversionResult converted = DataTypeOperations.ConvertTensor(
                source.GetStorageArray<double>(),
                source.Descriptor,
                ElementDType.BFloat16
            );
            return TensorView.AdmitContiguous(converted.GetStorage<BFloat16>(), source.Shape, ElementDType.BFloat16);
        }
        catch (DataTypeConversionException error)
        {
            throw new DataTypeException(error.Message, error);
        }
    }
}
