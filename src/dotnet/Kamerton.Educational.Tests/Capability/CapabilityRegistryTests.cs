using System;
using System.Collections.Generic;
using System.Linq;
using Kamerton.Contracts.V1;
using Xunit;

namespace Kamerton.Educational.Tests.Capability;

/// <summary>Verifies the closed capability-predicate registration set.</summary>
public sealed class WhenCapabilityRegistryIsRead
{
    private const string ProviderRoute = "dotnet_educational.cpu_scalar.project_owned_scalar";

    /// <summary>Proves dtype predicates form the exact denominator-by-kind product.</summary>
    [Fact]
    public void ShouldExposeExactDtypeProductWhenRegistrationsAreEnumerated()
    {
        // Given: The protocol dtype and predicate-kind denominators
        string[] dtypes = ["bf16", "fp32"];
        string[] predicateKinds = ["type_present", "library_accelerated", "native_matrix_core_on_this_device"];

        // When: Dtype-specific registrations are selected
        CapabilityPredicateRegistration[] registrations =
        [
            .. CapabilityRegistry.PredicateRegistrations.Where(registration =>
                registration.Dtype is not null && registration.ProviderRouteId == ProviderRoute
            ),
        ];

        // Then: Every dtype and predicate kind has one exact route-qualified row
        Assert.Equal(6, registrations.Length);
        foreach (string dtype in dtypes)
        {
            foreach (string predicateKind in predicateKinds)
            {
                CapabilityPredicateRegistration registration = Assert.Single(registrations, candidate =>
                    candidate.Dtype == dtype && candidate.PredicateKind == predicateKind
                );
                Assert.Equal(ProviderRoute, registration.ProviderRouteId);
                Assert.Equal(ProviderRoute + "." + dtype + "." + predicateKind, registration.PredicateId);
                Assert.Equal("runtime_query", registration.EvaluationClassification);
                Assert.False(string.IsNullOrWhiteSpace(registration.UnsupportedReasonCode));
            }
        }
    }

    /// <summary>Proves provider-wide rows retain strict-scalar and topology identities.</summary>
    [Fact]
    public void ShouldExposeProviderWideRowsWhenRegistrationsAreEnumerated()
    {
        // Given: The three named provider-wide registrations
        CapabilityPredicateRegistration strictScalar = CapabilityRegistry.DotNetEducationalStrictScalarSemantics;
        CapabilityPredicateRegistration vectorRoute = CapabilityRegistry.DotNetEducationalVectorInstructionRoutePresent;
        CapabilityPredicateRegistration sharedMemoryRoute =
            CapabilityRegistry.DotNetEducationalSoftwareManagedSharedMemoryRoutePresent;

        // When: Registrations without a dtype are selected
        CapabilityPredicateRegistration[] providerRows =
        [
            .. CapabilityRegistry.PredicateRegistrations.Where(registration =>
                registration.Dtype is null && registration.ProviderRouteId == ProviderRoute
            ),
        ];

        // Then: The named objects are the exact provider-wide registration set
        Assert.Equal(3, providerRows.Length);
        Assert.Contains(strictScalar, providerRows);
        Assert.Contains(vectorRoute, providerRows);
        Assert.Contains(sharedMemoryRoute, providerRows);
        Assert.Equal(strictScalar.PredicateKind, strictScalar.Kind);
        Assert.Equal("execution_environment_strict_scalar_semantics", strictScalar.Kind);
        Assert.Equal("runtime_query", strictScalar.EvaluationClassification);
        Assert.Equal("compile_target", vectorRoute.EvaluationClassification);
        Assert.Equal("compile_target", sharedMemoryRoute.EvaluationClassification);
    }

    /// <summary>Proves the public registration list is unique, immutable, and canonical.</summary>
    [Fact]
    public void ShouldRemainCanonicalAndImmutableWhenRegistrationsAreRead()
    {
        // Given: The complete typed registration set
        IReadOnlyList<CapabilityPredicateRegistration> registrations = CapabilityRegistry.PredicateRegistrations;
        string[] predicateIds = [.. registrations.Select(registration => registration.PredicateId)];

        // When: The order and mutable interface are inspected
        string[] canonicalIds = [.. predicateIds.OrderBy(predicateId => predicateId, StringComparer.Ordinal)];
        IList<CapabilityPredicateRegistration> list = Assert.IsAssignableFrom<IList<CapabilityPredicateRegistration>>(
            registrations
        );

        // Then: Eighteen unique rows are ordinally ordered and reject replacement
        Assert.Equal(18, registrations.Count);
        Assert.Equal(canonicalIds, predicateIds);
        Assert.Equal(18, predicateIds.Distinct(StringComparer.Ordinal).Count());
        Assert.Throws<NotSupportedException>(() => list[0] = list[1]);
    }
}
