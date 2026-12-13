using System;
using System.Collections.Generic;
using System.Collections.ObjectModel;

namespace Kamerton.Contracts.V1;

/// <summary>One immutable registered capability predicate and its refusal classification.</summary>
public sealed class CapabilityPredicateRegistration
{
    internal CapabilityPredicateRegistration(
        string providerRouteId,
        string? dtype,
        string predicateKind,
        string predicateId,
        string evaluationClassification,
        string unsupportedReasonCode
    )
    {
        ProviderRouteId = RequireValue(providerRouteId, nameof(providerRouteId));
        Dtype = dtype is null ? null : RequireValue(dtype, nameof(dtype));
        PredicateKind = RequireValue(predicateKind, nameof(predicateKind));
        PredicateId = RequireValue(predicateId, nameof(predicateId));
        EvaluationClassification = RequireValue(evaluationClassification, nameof(evaluationClassification));
        UnsupportedReasonCode = RequireValue(unsupportedReasonCode, nameof(unsupportedReasonCode));
        EnsureRouteQualifiedIdentity();
    }

    /// <summary>Gets the exact provider route whose execution the predicate governs.</summary>
    public string ProviderRouteId { get; }

    /// <summary>Gets the denominator dtype, or null for a provider-wide predicate.</summary>
    public string? Dtype { get; }

    /// <summary>Gets the registered kind of fact the predicate evaluates.</summary>
    public string PredicateKind { get; }

    /// <summary>Gets the registered kind of fact the predicate evaluates.</summary>
    public string Kind => PredicateKind;

    /// <summary>Gets the globally stable route-qualified predicate identifier.</summary>
    public string PredicateId { get; }

    /// <summary>Gets how the predicate value is obtained.</summary>
    public string EvaluationClassification { get; }

    /// <summary>Gets the refusal reason used when the predicate evaluates false.</summary>
    public string UnsupportedReasonCode { get; }

    private void EnsureRouteQualifiedIdentity()
    {
        string expectedId = CapabilityRegistry.ComposePredicateId(ProviderRouteId, Dtype, PredicateKind);
        if (!string.Equals(PredicateId, expectedId, StringComparison.Ordinal))
        {
            throw new ArgumentException(
                "A capability predicate identifier must bind its provider route, dtype, and kind.",
                nameof(PredicateId)
            );
        }
    }

    private static string RequireValue(string value, string parameterName)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(value, parameterName);
        return value;
    }
}

/// <summary>Stable typed capability registrations shared by engines and protocol composition.</summary>
public static class CapabilityRegistry
{
    private const string DotNetEducationalScalarProviderRoute = "dotnet_educational.cpu_scalar.project_owned_scalar";
    private const string DotNetOptimizedSimdProviderRoute = "dotnet_optimized.cpu_simd.project_owned_simd";
    private const string StrictScalarSemanticsKind = "execution_environment_strict_scalar_semantics";
    private const string VectorInstructionRouteKind = "vector_instruction_route_present";
    private const string SharedMemoryRouteKind = "software_managed_shared_memory_route_present";

    /// <summary>Gets the strict-scalar predicate for the educational scalar provider route.</summary>
    public static CapabilityPredicateRegistration DotNetEducationalStrictScalarSemantics { get; } =
        RegisterProviderPredicate(
            DotNetEducationalScalarProviderRoute,
            StrictScalarSemanticsKind,
            "runtime_query",
            "strict_scalar_semantics_not_supported"
        );

    /// <summary>Gets the vector-route predicate for the educational scalar provider route.</summary>
    public static CapabilityPredicateRegistration DotNetEducationalVectorInstructionRoutePresent { get; } =
        RegisterProviderPredicate(
            DotNetEducationalScalarProviderRoute,
            VectorInstructionRouteKind,
            "compile_target",
            "vector_instruction_route_not_supported"
        );

    /// <summary>Gets the shared-memory predicate for the educational scalar provider route.</summary>
    public static CapabilityPredicateRegistration DotNetEducationalSoftwareManagedSharedMemoryRoutePresent { get; } =
        RegisterProviderPredicate(
            DotNetEducationalScalarProviderRoute,
            SharedMemoryRouteKind,
            "compile_target",
            "software_managed_shared_memory_route_not_supported"
        );

    /// <summary>Gets the executed initialization scalar predicate for the optimized provider route.</summary>
    public static CapabilityPredicateRegistration DotNetOptimizedStrictScalarSemantics { get; } =
        RegisterProviderPredicate(
            DotNetOptimizedSimdProviderRoute,
            StrictScalarSemanticsKind,
            "runtime_query",
            "strict_scalar_semantics_not_supported"
        );

    /// <summary>Gets the vector-route predicate for the optimized SIMD provider route.</summary>
    public static CapabilityPredicateRegistration DotNetOptimizedVectorInstructionRoutePresent { get; } =
        RegisterProviderPredicate(
            DotNetOptimizedSimdProviderRoute,
            VectorInstructionRouteKind,
            "runtime_query",
            "vector_instruction_route_not_supported"
        );

    /// <summary>Gets the shared-memory predicate for the optimized SIMD provider route.</summary>
    public static CapabilityPredicateRegistration DotNetOptimizedSoftwareManagedSharedMemoryRoutePresent { get; } =
        RegisterProviderPredicate(
            DotNetOptimizedSimdProviderRoute,
            SharedMemoryRouteKind,
            "compile_target",
            "software_managed_shared_memory_route_not_supported"
        );

    private static readonly ReadOnlyCollection<CapabilityPredicateRegistration> PredicateRegistrationRows =
        CreatePredicateRegistrations();

    private static readonly ReadOnlyDictionary<string, CapabilityPredicateRegistration> PredicateRegistrationLookup =
        CreatePredicateRegistrationLookup();

    /// <summary>Gets every registered capability predicate in canonical predicate-id order.</summary>
    public static IReadOnlyList<CapabilityPredicateRegistration> PredicateRegistrations => PredicateRegistrationRows;

    internal static string ComposePredicateId(string providerRouteId, string? dtype, string predicateKind)
    {
        string dtypeSegment = dtype is null ? string.Empty : "." + dtype;
        return providerRouteId + dtypeSegment + "." + predicateKind;
    }

    internal static CapabilityPredicateRegistration RequirePredicateRegistration(string predicateId)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(predicateId);
        return PredicateRegistrationLookup.TryGetValue(predicateId, out CapabilityPredicateRegistration? registration)
            ? registration
            : throw new ArgumentException(
                "The capability predicate identifier is not registered.",
                nameof(predicateId)
            );
    }

    internal static CapabilityPredicateRegistration RequirePredicateRegistration(
        string providerRouteId,
        string? dtype,
        string predicateKind
    )
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(providerRouteId);
        ArgumentException.ThrowIfNullOrWhiteSpace(predicateKind);
        if (dtype is not null)
        {
            ArgumentException.ThrowIfNullOrWhiteSpace(dtype);
        }

        return RequirePredicateRegistration(ComposePredicateId(providerRouteId, dtype, predicateKind));
    }

    private static ReadOnlyCollection<CapabilityPredicateRegistration> CreatePredicateRegistrations()
    {
        List<CapabilityPredicateRegistration> registrations =
        [
            DotNetEducationalStrictScalarSemantics,
            DotNetEducationalVectorInstructionRoutePresent,
            DotNetEducationalSoftwareManagedSharedMemoryRoutePresent,
            DotNetOptimizedStrictScalarSemantics,
            DotNetOptimizedVectorInstructionRoutePresent,
            DotNetOptimizedSoftwareManagedSharedMemoryRoutePresent,
        ];
        AddDtypePredicates(registrations, DotNetEducationalScalarProviderRoute);
        AddDtypePredicates(registrations, DotNetOptimizedSimdProviderRoute);

        registrations.Sort(static (left, right) => string.CompareOrdinal(left.PredicateId, right.PredicateId));
        return registrations.AsReadOnly();
    }

    private static void AddDtypePredicates(List<CapabilityPredicateRegistration> registrations, string providerRouteId)
    {
        foreach (string dtype in new[] { "bf16", "fp32" })
        {
            registrations.Add(RegisterDtypePredicate(providerRouteId, dtype, "type_present", "dtype_not_present"));
            registrations.Add(
                RegisterDtypePredicate(
                    providerRouteId,
                    dtype,
                    "library_accelerated",
                    "library_acceleration_not_supported"
                )
            );
            registrations.Add(
                RegisterDtypePredicate(
                    providerRouteId,
                    dtype,
                    "native_matrix_core_on_this_device",
                    "native_matrix_core_not_supported_on_this_device"
                )
            );
        }
    }

    private static ReadOnlyDictionary<string, CapabilityPredicateRegistration> CreatePredicateRegistrationLookup()
    {
        Dictionary<string, CapabilityPredicateRegistration> lookup = [with(StringComparer.Ordinal)];
        foreach (CapabilityPredicateRegistration registration in PredicateRegistrationRows)
        {
            lookup.Add(registration.PredicateId, registration);
        }

        return new ReadOnlyDictionary<string, CapabilityPredicateRegistration>(lookup);
    }

    private static CapabilityPredicateRegistration RegisterDtypePredicate(
        string providerRouteId,
        string dtype,
        string predicateKind,
        string unsupportedReasonCode
    )
    {
        return new CapabilityPredicateRegistration(
            providerRouteId,
            dtype,
            predicateKind,
            ComposePredicateId(providerRouteId, dtype, predicateKind),
            "runtime_query",
            unsupportedReasonCode
        );
    }

    private static CapabilityPredicateRegistration RegisterProviderPredicate(
        string providerRouteId,
        string predicateKind,
        string evaluationClassification,
        string unsupportedReasonCode
    )
    {
        return new CapabilityPredicateRegistration(
            providerRouteId,
            null,
            predicateKind,
            ComposePredicateId(providerRouteId, null, predicateKind),
            evaluationClassification,
            unsupportedReasonCode
        );
    }
}
