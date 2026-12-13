using System;
using System.Collections;
using System.Collections.Generic;
using System.Globalization;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1.Configuration;

namespace Kamerton.Contracts.Configuration;

internal sealed class ParameterShapePlan : IReadOnlyList<ParameterShapeDescriptor>, IParameterPlan
{
    // Contract: GRAPH-001 has normalization, up, gate, and down descriptors per residual block.
    // Shape-only admission stays O(1), even at 100,000,000 blocks. An admitted execution can capture
    // its materialized descriptor inventory once; forecasting must never allocate that inventory.
    internal const int DescriptorsPerBlock = 4;
    private const int MatricesPerBlock = 3;
    private readonly ParameterShapeDescriptor[]? descriptors;

    private ParameterShapePlan(ModelConfiguration modelConfiguration, ParameterShapeDescriptor[]? descriptors = null)
    {
        ModelConfiguration = modelConfiguration;
        this.descriptors = descriptors;
    }

    public ModelConfiguration ModelConfiguration { get; }

    public int Count =>
        checked((DescriptorsPerBlock * ModelConfiguration.BlockCount) + 3 + (ModelConfiguration.OutputBias ? 1 : 0));

    internal int MatrixCount => checked((MatricesPerBlock * ModelConfiguration.BlockCount) + 2);

    public ParameterShapeDescriptor this[int index]
    {
        get
        {
            if (index < 0 || index >= Count)
            {
                throw new ArgumentOutOfRangeException(nameof(index));
            }

            if (descriptors is not null)
            {
                return descriptors[index];
            }

            if (index == 0)
            {
                return Descriptor(
                    "input_projection.weight",
                    [(ulong)ModelConfiguration.ModelWidth, (ulong)ModelConfiguration.InputWidth],
                    ParameterKind.MatrixWeight,
                    GraphParameterRole.InputProjectionWeight,
                    null
                );
            }

            int blockRegionEnd = checked(1 + (DescriptorsPerBlock * ModelConfiguration.BlockCount));
            if (index < blockRegionEnd)
            {
                int blockOrdinal = Math.DivRem(index - 1, DescriptorsPerBlock, out int withinBlock);
                return BlockDescriptor(blockOrdinal, withinBlock);
            }

            return index == blockRegionEnd
                    ? Descriptor(
                        "final_normalization.normalization_scale",
                        [(ulong)ModelConfiguration.ModelWidth],
                        ParameterKind.NormalizationScale,
                        GraphParameterRole.FinalNormalizationScale,
                        null
                    )
                : index == blockRegionEnd + 1
                    ? Descriptor(
                        "output_projection.weight",
                        [(ulong)ModelConfiguration.OutputWidth, (ulong)ModelConfiguration.ModelWidth],
                        ParameterKind.MatrixWeight,
                        GraphParameterRole.OutputProjectionWeight,
                        null
                    )
                : Descriptor(
                    "output_projection.bias",
                    [(ulong)ModelConfiguration.OutputWidth],
                    ParameterKind.Bias,
                    GraphParameterRole.OutputProjectionBias,
                    null
                );
        }
    }

    internal static ParameterShapePlan Create(ModelConfiguration modelConfiguration)
    {
        ArgumentNullException.ThrowIfNull(modelConfiguration);
        return new ParameterShapePlan(modelConfiguration);
    }

    /// <summary>
    /// Captures immutable descriptors only for an execution whose parameter inventory is already admitted.
    /// </summary>
    internal ParameterShapePlan CaptureDescriptors()
    {
        if (descriptors is not null)
        {
            return this;
        }

        ParameterShapeDescriptor[] captured = new ParameterShapeDescriptor[Count];
        for (int index = 0; index < captured.Length; index++)
        {
            captured[index] = this[index];
        }

        return new ParameterShapePlan(ModelConfiguration, captured);
    }

    internal static string BlockName(int blockOrdinal)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(blockOrdinal);
        return "blocks." + blockOrdinal.ToString("D8", CultureInfo.InvariantCulture);
    }

    internal int BlockParameterIndex(int blockOrdinal, GraphParameterRole role)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(blockOrdinal);
        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(blockOrdinal, ModelConfiguration.BlockCount);
        int withinBlock = role switch
        {
            GraphParameterRole.BlockNormalizationScale => 0,
            GraphParameterRole.BlockUpProjectionWeight => 1,
            GraphParameterRole.BlockGateProjectionWeight => 2,
            GraphParameterRole.BlockDownProjectionWeight => 3,
            _ => throw new ArgumentOutOfRangeException(nameof(role), "Role is not a GRAPH-001 block parameter."),
        };
        return checked(1 + (DescriptorsPerBlock * blockOrdinal) + withinBlock);
    }

    internal ParameterShapeDescriptor GetMatrixDescriptor(int matrixIndex)
    {
        if (matrixIndex < 0 || matrixIndex >= MatrixCount)
        {
            throw new ArgumentOutOfRangeException(nameof(matrixIndex));
        }

        if (matrixIndex == 0)
        {
            return this[0];
        }

        int blockMatrixCount = checked(MatricesPerBlock * ModelConfiguration.BlockCount);
        if (matrixIndex <= blockMatrixCount)
        {
            int blockOrdinal = Math.DivRem(matrixIndex - 1, MatricesPerBlock, out int withinBlock);
            return this[checked(2 + (DescriptorsPerBlock * blockOrdinal) + withinBlock)];
        }

        int blockRegionEnd = checked(1 + (DescriptorsPerBlock * ModelConfiguration.BlockCount));
        return this[blockRegionEnd + 1];
    }

    internal int GetMatrixIndex(ParameterShapeDescriptor descriptor)
    {
        ArgumentNullException.ThrowIfNull(descriptor);
        int parameterIndex = ExpectedParameterIndex(descriptor);
        if (!(parameterIndex >= 0 && parameterIndex < Count && this[parameterIndex] == descriptor))
        {
            throw new ModelConfigurationException(
                "descriptor does not match the configuration-owned GRAPH-001 parameter plan.",
                nameof(descriptor)
            );
        }

        return descriptor.GraphRole switch
        {
            GraphParameterRole.InputProjectionWeight => 0,
            GraphParameterRole.BlockUpProjectionWeight => BlockMatrixIndex(descriptor, 0),
            GraphParameterRole.BlockGateProjectionWeight => BlockMatrixIndex(descriptor, 1),
            GraphParameterRole.BlockDownProjectionWeight => BlockMatrixIndex(descriptor, 2),
            GraphParameterRole.OutputProjectionWeight => MatrixCount - 1,
            GraphParameterRole.BlockNormalizationScale
            or GraphParameterRole.FinalNormalizationScale
            or GraphParameterRole.OutputProjectionBias => throw new InvalidOperationException(
                $"{descriptor.Name.CanonicalName} is not a random GRAPH-001 matrix."
            ),
            _ => throw new ModelConfigurationException(
                "descriptor graph role is outside GRAPH-001.",
                nameof(descriptor)
            ),
        };
    }

    public IEnumerator<ParameterShapeDescriptor> GetEnumerator()
    {
        for (int index = 0; index < Count; index++)
        {
            yield return this[index];
        }
    }

    IEnumerator IEnumerable.GetEnumerator()
    {
        return GetEnumerator();
    }

    private ParameterShapeDescriptor BlockDescriptor(int blockOrdinal, int withinBlock)
    {
        string prefix = BlockName(blockOrdinal) + ".";
        return withinBlock switch
        {
            0 => Descriptor(
                prefix + "normalization_scale",
                [(ulong)ModelConfiguration.ModelWidth],
                ParameterKind.NormalizationScale,
                GraphParameterRole.BlockNormalizationScale,
                blockOrdinal
            ),
            1 => Descriptor(
                prefix + "up_projection.weight",
                [(ulong)ModelConfiguration.IntermediateWidth, (ulong)ModelConfiguration.ModelWidth],
                ParameterKind.MatrixWeight,
                GraphParameterRole.BlockUpProjectionWeight,
                blockOrdinal
            ),
            2 => Descriptor(
                prefix + "gate_projection.weight",
                [(ulong)ModelConfiguration.IntermediateWidth, (ulong)ModelConfiguration.ModelWidth],
                ParameterKind.MatrixWeight,
                GraphParameterRole.BlockGateProjectionWeight,
                blockOrdinal
            ),
            _ => Descriptor(
                prefix + "down_projection.weight",
                [(ulong)ModelConfiguration.ModelWidth, (ulong)ModelConfiguration.IntermediateWidth],
                ParameterKind.MatrixWeight,
                GraphParameterRole.BlockDownProjectionWeight,
                blockOrdinal
            ),
        };
    }

    private int ExpectedParameterIndex(ParameterShapeDescriptor descriptor)
    {
        int blockRegionEnd = checked(1 + (DescriptorsPerBlock * ModelConfiguration.BlockCount));
        return descriptor.GraphRole switch
        {
            GraphParameterRole.InputProjectionWeight => 0,
            GraphParameterRole.BlockNormalizationScale => BlockParameterIndex(descriptor, 0),
            GraphParameterRole.BlockUpProjectionWeight => BlockParameterIndex(descriptor, 1),
            GraphParameterRole.BlockGateProjectionWeight => BlockParameterIndex(descriptor, 2),
            GraphParameterRole.BlockDownProjectionWeight => BlockParameterIndex(descriptor, 3),
            GraphParameterRole.FinalNormalizationScale => blockRegionEnd,
            GraphParameterRole.OutputProjectionWeight => blockRegionEnd + 1,
            GraphParameterRole.OutputProjectionBias => blockRegionEnd + 2,
            _ => throw new ModelConfigurationException(
                "descriptor graph role is outside GRAPH-001.",
                nameof(descriptor)
            ),
        };
    }

    private static int BlockParameterIndex(ParameterShapeDescriptor descriptor, int withinBlock)
    {
        int blockOrdinal = RequireBlockOrdinal(descriptor);
        return checked(1 + (DescriptorsPerBlock * blockOrdinal) + withinBlock);
    }

    private static int BlockMatrixIndex(ParameterShapeDescriptor descriptor, int withinBlock)
    {
        int blockOrdinal = RequireBlockOrdinal(descriptor);
        return checked(1 + (MatricesPerBlock * blockOrdinal) + withinBlock);
    }

    private static int RequireBlockOrdinal(ParameterShapeDescriptor descriptor)
    {
        return descriptor.BlockOrdinal is int blockOrdinal && blockOrdinal >= 0
            ? blockOrdinal
            : throw new ModelConfigurationException(
                "block parameter descriptor has no nonnegative block ordinal.",
                nameof(descriptor)
            );
    }

    private static ParameterShapeDescriptor Descriptor(
        string canonicalName,
        ReadOnlySpan<ulong> dimensions,
        ParameterKind kind,
        GraphParameterRole graphRole,
        int? blockOrdinal
    )
    {
        return new ParameterShapeDescriptor(
            new ParameterName(canonicalName),
            new TensorShape(dimensions),
            kind,
            graphRole,
            blockOrdinal
        );
    }
}
