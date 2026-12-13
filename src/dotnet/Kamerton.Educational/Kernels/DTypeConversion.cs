using System;
using System.Numerics;
using Kamerton.Contracts.Semantics;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Kernels.NumericKernel;

namespace Kamerton.Educational.Kernels;

/// <summary>
/// Explicit NUMERICS-001 round-in operation from fp32 master/input storage to the selected
/// compute storage. Equal-dtype conversion still returns a fresh nonaliasing tensor.
/// </summary>
internal static class DTypeConversion
{
    internal static TensorView Execute(TensorView source, ValidatedExecutionConfiguration executionConfiguration)
    {
        ArgumentNullException.ThrowIfNull(source);
        ArgumentNullException.ThrowIfNull(executionConfiguration);
        return executionConfiguration.Profile switch
        {
            EducationalExecutionProfile.Fp32Diagnostic => ConvertToBinary32(source),
            EducationalExecutionProfile.Bfloat16Conformance => ConvertToBFloat16(source),
            _ => throw new OperatorException(
                OperatorException.UnsupportedDestinationDType,
                "Execution profile has no admitted destination dtype."
            ),
        };
    }

    private static TensorView ConvertToBinary32(TensorView source)
    {
        return source.ElementDType == ElementDType.Binary32
            ? ConvertTyped<float, Binary32KernelStorage, float, Binary32KernelStorage>(source)
            : throw new OperatorException(
                OperatorException.UnsupportedSourceDType,
                "The fp32 diagnostic route accepts only fp32 source storage."
            );
    }

    private static TensorView ConvertToBFloat16(TensorView source)
    {
        return source.ElementDType switch
        {
            ElementDType.Binary32 => ConvertTyped<float, Binary32KernelStorage, BFloat16, BFloat16KernelStorage>(
                source
            ),
            ElementDType.BFloat16 => ConvertTyped<BFloat16, BFloat16KernelStorage, BFloat16, BFloat16KernelStorage>(
                source
            ),
            _ => throw new OperatorException(
                OperatorException.UnsupportedSourceDType,
                "The bf16 conformance route accepts only fp32 or bf16 source storage."
            ),
        };
    }

    private static TensorView ConvertTyped<TSource, TSourceSemantics, TDestination, TDestinationSemantics>(
        TensorView source
    )
        where TSource : unmanaged
        where TSourceSemantics : struct, INumericKernelStorage<TSource>
        where TDestination : unmanaged
        where TDestinationSemantics : struct, INumericKernelStorage<TDestination>
    {
        ReadOnlySpan<TSource> sourceStorage;
        try
        {
            sourceStorage = source.GetReadOnlyStorage<TSource>();
        }
        catch (DataTypeException error)
        {
            throw new OperatorException(
                OperatorException.UnsupportedView,
                "Source view storage does not match its admitted dtype.",
                error
            );
        }

        TDestination[] destination = NumericKernelTensor.Allocate<TDestination>(
            source.Shape.ElementCount,
            "Dtype-conversion result"
        );
        Span<ulong> completeIndices = stackalloc ulong[8];
        Span<ulong> indices = completeIndices[..source.Shape.Rank];
        indices.Clear();
        for (int destinationIndex = 0; destinationIndex < destination.Length; destinationIndex++)
        {
            float value = TSourceSemantics.Load(
                sourceStorage[source.GetStorageIndex(indices)],
                "Dtype-conversion source"
            );
            destination[destinationIndex] = TDestinationSemantics.Store(value, "Dtype-conversion result");
            NumericKernelTensor.AdvanceLogicalIndex(source.Shape, indices);
        }

        return TensorView.AdmitContiguous(destination, source.Shape, TDestinationSemantics.ElementDType);
    }
}
