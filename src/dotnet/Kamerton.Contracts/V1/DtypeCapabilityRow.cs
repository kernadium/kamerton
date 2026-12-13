using System.Text.Json.Serialization;
using Kamerton.Contracts.V1.Capability;

namespace Kamerton.Contracts.V1;

/// <summary>Complete independent predicate values for one denominator dtype.</summary>
public sealed record DtypeCapabilityRow
{
    /// <summary>Creates one complete dtype-capability row.</summary>
    public DtypeCapabilityRow(
        string dtype,
        CapabilityAnswer typePresent,
        CapabilityAnswer libraryAccelerated,
        CapabilityAnswer nativeMatrixCoreOnThisDevice
    )
    {
        Dtype = CapabilityContractValidation.RequireDtype(dtype, nameof(dtype));
        TypePresent = typePresent;
        LibraryAccelerated = libraryAccelerated;
        NativeMatrixCoreOnThisDevice = nativeMatrixCoreOnThisDevice;
    }

    /// <summary>Gets the denominator dtype identity.</summary>
    [JsonPropertyName("dtype"), JsonPropertyOrder(0)]
    public string Dtype { get; }

    /// <summary>Gets whether the dtype exists on this exact device route.</summary>
    [JsonPropertyName("type_present"), JsonPropertyOrder(1)]
    public CapabilityAnswer TypePresent { get; }

    /// <summary>Gets whether a library-accelerated route exists.</summary>
    [JsonPropertyName("library_accelerated"), JsonPropertyOrder(2)]
    public CapabilityAnswer LibraryAccelerated { get; }

    /// <summary>Gets whether a native matrix-core route exists on this exact device.</summary>
    [JsonPropertyName("native_matrix_core_on_this_device"), JsonPropertyOrder(3)]
    public CapabilityAnswer NativeMatrixCoreOnThisDevice { get; }

    /// <summary>Gets the exact answer bound to one registered dtype predicate kind.</summary>
    public CapabilityAnswer ValueForPredicateKind(string predicateKind)
    {
        return predicateKind switch
        {
            "type_present" => TypePresent,
            "library_accelerated" => LibraryAccelerated,
            "native_matrix_core_on_this_device" => NativeMatrixCoreOnThisDevice,
            _ => throw new System.ArgumentException(
                "Predicate kind is not a dtype capability field.",
                nameof(predicateKind)
            ),
        };
    }
}
