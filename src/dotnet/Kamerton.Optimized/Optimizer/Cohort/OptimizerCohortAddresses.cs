using System;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.OptimizerSupport;

namespace Kamerton.Optimized.Optimizer.Cohort;

internal sealed partial class OptimizerCohortLayout
{
    private static CohortAddress[] CompileAddresses(
        ParameterShapePlan parameterPlan,
        ulong modelWidth,
        ulong inputWidth,
        ulong intermediateWidth,
        ulong blocksEnd,
        ulong outputBase,
        ulong blockStride
    )
    {
        CohortAddress[] addresses = OptimizerArrayAllocation.Allocate<CohortAddress>(
            (ulong)parameterPlan.Count,
            "cohort address"
        );
        for (int parameterIndex = 0; parameterIndex < addresses.Length; parameterIndex++)
        {
            ParameterShapeDescriptor descriptor = parameterPlan[parameterIndex];
            ulong blockBase = descriptor.BlockOrdinal is int blockOrdinal
                ? checked(modelWidth + checked((ulong)blockOrdinal * blockStride))
                : 0UL;
            addresses[parameterIndex] = descriptor.GraphRole switch
            {
                GraphParameterRole.InputProjectionWeight => CohortAddress.Rows(
                    descriptor.Shape.ElementCount,
                    baseOrdinal: 0,
                    inputWidth
                ),
                GraphParameterRole.BlockNormalizationScale => CohortAddress.Direct(
                    descriptor.Shape.ElementCount,
                    blockBase
                ),
                GraphParameterRole.BlockUpProjectionWeight or GraphParameterRole.BlockGateProjectionWeight =>
                    CohortAddress.Rows(descriptor.Shape.ElementCount, checked(blockBase + modelWidth), modelWidth),
                GraphParameterRole.BlockDownProjectionWeight => CohortAddress.Columns(
                    descriptor.Shape.ElementCount,
                    checked(blockBase + modelWidth),
                    intermediateWidth
                ),
                GraphParameterRole.FinalNormalizationScale => CohortAddress.Direct(
                    descriptor.Shape.ElementCount,
                    blocksEnd
                ),
                GraphParameterRole.OutputProjectionWeight => CohortAddress.Rows(
                    descriptor.Shape.ElementCount,
                    outputBase,
                    modelWidth
                ),
                GraphParameterRole.OutputProjectionBias => CohortAddress.Direct(
                    descriptor.Shape.ElementCount,
                    outputBase
                ),
                _ => throw new OptimizerException("Parameter role is outside the closed GRAPH-001 registry."),
            };
        }

        return addresses;
    }

    private enum CohortAddressKind
    {
        Direct,
        Row,
        Column,
    }

    private readonly record struct CohortAddress(
        CohortAddressKind Kind,
        ulong ElementCount,
        ulong BaseOrdinal,
        ulong Stride
    )
    {
        internal static CohortAddress Direct(ulong elementCount, ulong baseOrdinal)
        {
            return new CohortAddress(CohortAddressKind.Direct, elementCount, baseOrdinal, Stride: 1);
        }

        internal static CohortAddress Rows(ulong elementCount, ulong baseOrdinal, ulong rowWidth)
        {
            return new CohortAddress(CohortAddressKind.Row, elementCount, baseOrdinal, rowWidth);
        }

        internal static CohortAddress Columns(ulong elementCount, ulong baseOrdinal, ulong columnCount)
        {
            return new CohortAddress(CohortAddressKind.Column, elementCount, baseOrdinal, columnCount);
        }

        internal ulong Resolve(ulong elementNumber)
        {
            ulong localOrdinal = Kind switch
            {
                CohortAddressKind.Direct => elementNumber,
                CohortAddressKind.Row => elementNumber / Stride,
                CohortAddressKind.Column => elementNumber % Stride,
                _ => throw new OptimizerException("Cohort address kind is outside the closed representation set."),
            };
            return checked(BaseOrdinal + localOrdinal);
        }

        internal void CopyOrdinals(ulong elementOffset, Span<ulong> destination)
        {
            if (destination.IsEmpty)
            {
                return;
            }

            switch (Kind)
            {
                case CohortAddressKind.Direct:
                    CopyDirect(elementOffset, destination);
                    return;
                case CohortAddressKind.Row:
                    CopyRows(elementOffset, destination);
                    return;
                case CohortAddressKind.Column:
                    CopyColumns(elementOffset, destination);
                    return;
                default:
                    throw new OptimizerException("Cohort address kind is outside the closed representation set.");
            }
        }

        private void CopyColumns(ulong elementOffset, Span<ulong> destination)
        {
            ulong column = elementOffset % Stride;
            for (int index = 0; index < destination.Length; index++)
            {
                destination[index] = checked(BaseOrdinal + column);
                column++;
                if (column == Stride)
                {
                    column = 0;
                }
            }
        }

        private void CopyDirect(ulong elementOffset, Span<ulong> destination)
        {
            ulong ordinal = checked(BaseOrdinal + elementOffset);
            for (int index = 0; index < destination.Length; index++)
            {
                destination[index] = ordinal;
                if (index + 1 < destination.Length)
                {
                    ordinal = checked(ordinal + 1);
                }
            }
        }

        private void CopyRows(ulong elementOffset, Span<ulong> destination)
        {
            ulong row = elementOffset / Stride;
            ulong elementsRemainingInRow = Stride - (elementOffset % Stride);
            int destinationOffset = 0;
            while (destinationOffset < destination.Length)
            {
                int runLength = checked(
                    (int)Math.Min(elementsRemainingInRow, (ulong)(destination.Length - destinationOffset))
                );
                destination.Slice(destinationOffset, runLength).Fill(checked(BaseOrdinal + row));
                destinationOffset += runLength;
                if (destinationOffset < destination.Length)
                {
                    row = checked(row + 1);
                }
                elementsRemainingInRow = Stride;
            }
        }
    }
}
