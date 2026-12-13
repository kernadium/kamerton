using System;
using System.Collections.Generic;
using System.Text.Json.Serialization;
using Kamerton.Contracts.V1.Capability;

namespace Kamerton.Contracts.V1;

/// <summary>One declared dtype and instruction-mechanism capability route.</summary>
public sealed class InstructionRoute
{
    /// <summary>Creates one closed instruction-route row.</summary>
    public InstructionRoute(
        string dtype,
        string instructionMechanism,
        string mechanismKind,
        bool claimed,
        CapabilityFactSlot<IReadOnlyList<NativeMatrixTileShape>> nativeMatrixTileShapes
    )
    {
        Dtype = CapabilityContractValidation.RequireDtype(dtype, nameof(dtype));
        InstructionMechanism = CapabilityContractValidation.RequireIdentity(
            instructionMechanism,
            nameof(instructionMechanism)
        );
        MechanismKind = mechanismKind is "matrix" or "vector"
            ? mechanismKind
            : throw new ArgumentException("Mechanism kind must be matrix or vector.", nameof(mechanismKind));
        Claimed = claimed;
        NativeMatrixTileShapes = nativeMatrixTileShapes
            ?? throw new ArgumentNullException(nameof(nativeMatrixTileShapes));
        CapabilityContractValidation.ValidateTileShapeSlot(NativeMatrixTileShapes);
        ValidateOwnShape();
    }

    /// <summary>Gets the canonical dtype identity.</summary>
    [JsonPropertyName("dtype"), JsonPropertyOrder(0)]
    public string Dtype { get; }

    /// <summary>Gets the registered instruction mechanism.</summary>
    [JsonPropertyName("instruction_mechanism"), JsonPropertyOrder(1)]
    public string InstructionMechanism { get; }

    /// <summary>Gets the matrix or vector mechanism classification.</summary>
    [JsonPropertyName("mechanism_kind"), JsonPropertyOrder(2)]
    public string MechanismKind { get; }

    /// <summary>Gets whether this exact instruction route is claimed.</summary>
    [JsonPropertyName("claimed"), JsonPropertyOrder(3)]
    public bool Claimed { get; }

    /// <summary>Gets the matrix tile-shape fact slot.</summary>
    [JsonPropertyName("native_matrix_tile_shapes"), JsonPropertyOrder(4)]
    public CapabilityFactSlot<IReadOnlyList<NativeMatrixTileShape>> NativeMatrixTileShapes { get; }

    private void ValidateOwnShape()
    {
        bool valid = (Claimed, MechanismKind, NativeMatrixTileShapes.SlotState) switch
        {
            (true, "matrix", "reported") => true,
            (true, "vector", "not_applicable") => true,
            (false, _, "not_applicable" or "not_exposed") => true,
            _ => false,
        };
        if (!valid)
        {
            throw new ArgumentException("Instruction-route claim and tile-shape state are inconsistent.");
        }
    }
}

/// <summary>One canonical native matrix tile shape.</summary>
public sealed record NativeMatrixTileShape
{
    /// <summary>Creates one positive-u64 matrix tile shape.</summary>
    public NativeMatrixTileShape(string rows, string columns, string inner)
    {
        Rows = CapabilityContractValidation.RequirePositiveUInt64(rows, nameof(rows));
        Columns = CapabilityContractValidation.RequirePositiveUInt64(columns, nameof(columns));
        Inner = CapabilityContractValidation.RequirePositiveUInt64(inner, nameof(inner));
    }

    /// <summary>Gets the output-row tile extent.</summary>
    [JsonPropertyName("m"), JsonPropertyOrder(0)]
    public string Rows { get; }

    /// <summary>Gets the output-column tile extent.</summary>
    [JsonPropertyName("n"), JsonPropertyOrder(1)]
    public string Columns { get; }

    /// <summary>Gets the shared-dimension tile extent.</summary>
    [JsonPropertyName("k"), JsonPropertyOrder(2)]
    public string Inner { get; }
}
