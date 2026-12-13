using System;
using System.Globalization;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1.Configuration;

namespace Kamerton.Contracts.Configuration;

internal sealed record class ParameterShapeDescriptor : IGraphParameterMetadata
{
    internal ParameterShapeDescriptor(
        ParameterName name,
        TensorShape shape,
        ParameterKind kind,
        GraphParameterRole graphRole,
        int? blockOrdinal
    )
    {
        ArgumentNullException.ThrowIfNull(name);
        ArgumentNullException.ThrowIfNull(shape);
        ValidateRelationship(name, shape, kind, graphRole, blockOrdinal);
        Name = name;
        Shape = shape;
        Kind = kind;
        GraphRole = graphRole;
        BlockOrdinal = blockOrdinal;
    }

    public ParameterName Name { get; }

    public TensorShape Shape { get; }

    internal ParameterKind Kind { get; }

    public GraphParameterRole GraphRole { get; }

    public int? BlockOrdinal { get; }

    private static void ValidateRelationship(
        ParameterName name,
        TensorShape shape,
        ParameterKind kind,
        GraphParameterRole graphRole,
        int? blockOrdinal
    )
    {
        ExpectedParameterRelationship expected = ExpectedRelationship(graphRole, blockOrdinal);
        ValidateBlockOrdinal(graphRole, blockOrdinal);

        if (
            kind != expected.Kind
            || shape.Rank != expected.Rank
            || !string.Equals(name.CanonicalName, expected.Name, StringComparison.Ordinal)
        )
        {
            throw new ModelConfigurationException(
                "Parameter descriptor name, shape rank, kind, role, and block ordinal are inconsistent.",
                parameterName: null
            );
        }
    }

    private static ExpectedParameterRelationship ExpectedRelationship(GraphParameterRole graphRole, int? blockOrdinal)
    {
        return graphRole switch
        {
            GraphParameterRole.InputProjectionWeight => new(ParameterKind.MatrixWeight, 2, "input_projection.weight"),
            GraphParameterRole.BlockNormalizationScale => new(
                ParameterKind.NormalizationScale,
                1,
                BlockName(blockOrdinal, "normalization_scale")
            ),
            GraphParameterRole.BlockUpProjectionWeight => new(
                ParameterKind.MatrixWeight,
                2,
                BlockName(blockOrdinal, "up_projection.weight")
            ),
            GraphParameterRole.BlockGateProjectionWeight => new(
                ParameterKind.MatrixWeight,
                2,
                BlockName(blockOrdinal, "gate_projection.weight")
            ),
            GraphParameterRole.BlockDownProjectionWeight => new(
                ParameterKind.MatrixWeight,
                2,
                BlockName(blockOrdinal, "down_projection.weight")
            ),
            GraphParameterRole.FinalNormalizationScale => new(
                ParameterKind.NormalizationScale,
                1,
                "final_normalization.normalization_scale"
            ),
            GraphParameterRole.OutputProjectionWeight => new(ParameterKind.MatrixWeight, 2, "output_projection.weight"),
            GraphParameterRole.OutputProjectionBias => new(ParameterKind.Bias, 1, "output_projection.bias"),
            _ => throw new ModelConfigurationException(
                "graphRole is outside the closed GRAPH-001 parameter-role registry.",
                nameof(graphRole)
            ),
        };
    }

    private readonly record struct ExpectedParameterRelationship(ParameterKind Kind, int Rank, string Name);

    private static void ValidateBlockOrdinal(GraphParameterRole graphRole, int? blockOrdinal)
    {
        bool blockRole =
            graphRole
            is GraphParameterRole.BlockNormalizationScale
                or GraphParameterRole.BlockUpProjectionWeight
                or GraphParameterRole.BlockGateProjectionWeight
                or GraphParameterRole.BlockDownProjectionWeight;
        if (!blockRole && blockOrdinal is not null)
        {
            throw new ModelConfigurationException(
                "blockOrdinal must be absent for a fixed GRAPH-001 parameter.",
                nameof(blockOrdinal)
            );
        }
    }

    private static string BlockName(int? blockOrdinal, string suffix)
    {
        if (blockOrdinal is null or < 0 or >= ModelConfiguration.MaximumBlockCount)
        {
            throw new ModelConfigurationException(
                "blockOrdinal must be an integer in [0,99999999] for a block parameter.",
                nameof(blockOrdinal)
            );
        }

        // Contract: invariant D8 renders exactly eight ASCII digits regardless of host culture.
        return "blocks." + blockOrdinal.Value.ToString("D8", CultureInfo.InvariantCulture) + "." + suffix;
    }
}
