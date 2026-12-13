using System;
using System.Collections.Generic;
using System.Linq;
using Kamerton.Diagnostics;
using Xunit;
using ComparisonNoEvidence = Kamerton.Diagnostics.ToleranceComparisonResult.ComparisonNoEvidence;
using ResolvedEffectiveBounds = Kamerton.Diagnostics.EffectiveBoundsResolution.ResolvedEffectiveBounds;
using ToleranceComparisonVerdict = Kamerton.Diagnostics.ToleranceComparisonResult.ToleranceComparisonVerdict;
using UnresolvedEffectiveBounds = Kamerton.Diagnostics.EffectiveBoundsResolution.UnresolvedEffectiveBounds;

namespace Kamerton.Educational.Tests.Tolerance;

/// <summary>
/// Cross-checks the existing canonical resolver's directed products, ordering and missing-evidence cases.
/// </summary>
public sealed class ElementaryRouteResolutionTests
{
    /// <summary>Adds all independent elementary contributions in the frozen requirement-ID order.</summary>
    [Fact]
    public void ShouldAddEveryRouteFloorWhenExactReviewedCatalogInputsResolve()
    {
        // Given: the canonical test's two independent generated routes and fixed base floor
        ElementaryRouteRequirement first = Requirement("route_a", "division", "binary32", 0.1, 0.2) with
        {
            BaseFloorOverlapReasonId = "base_rounding",
        };
        ElementaryRouteRequirement second = Requirement("route_b", "sqrt", "binary32", 0.3, 0.4);

        // When: each slot explicitly selects the existing canonical reviewed route (not an engine route claim)
        ResolvedEffectiveBounds result = Assert.IsType<ResolvedEffectiveBounds>(
            ResolutionValue(
                ElementaryRouteResolution.Resolve(
                    new Dictionary<string, double> { ["target.output"] = 0.01 },
                    new ComparisonSequence<ElementaryRouteRequirement>([second, first]),
                    new ComparisonSequence<ElementaryRouteBinding>([Binding("route_b"), Binding("route_a")]),
                    Catalog()
                )
            )
        );

        // Then: per-route products, subtotal, effective bound and overlap evidence match directed canonical arithmetic
        double firstFloor = DirectedBounds.Product(DirectedBounds.Product(0.1, 0.2), 0.5);
        double secondFloor = DirectedBounds.Product(DirectedBounds.Product(0.3, 0.4), 0.5);
        Assert.Equal(["route_a", "route_b"], result.RouteContributions.Select(row => row.RequirementId));
        Assert.Equal(DirectedBounds.Sum(firstFloor, secondFloor), result.Bounds[0].RouteAbsoluteSubtotal);
        Assert.Equal(
            DirectedBounds.Sum(DirectedBounds.Sum(0.01, firstFloor), secondFloor),
            result.Bounds[0].EffectiveAbsoluteFloor
        );
        Assert.Equal(["base_rounding"], result.ConservativeOverlapReasonIds);
    }

    /// <summary>An actually empty generated route set leaves the concrete floor unchanged.</summary>
    [Fact]
    public void ShouldPreserveConcreteFloorWhenGeneratedRouteSetIsEmpty()
    {
        // Given: no elementary occurrence exists for a nonempty comparison inventory
        // When: the ordinary resolver receives that occurrence set.
        ResolvedEffectiveBounds result = Assert.IsType<ResolvedEffectiveBounds>(
            ResolutionValue(
                ElementaryRouteResolution.Resolve(
                    new Dictionary<string, double> { ["target.output"] = 0.25 },
                    new ComparisonSequence<ElementaryRouteRequirement>([]),
                    new ComparisonSequence<ElementaryRouteBinding>([]),
                    Catalog()
                )
            )
        );

        // Then: the zero subtotal does not alter the existing floor
        Assert.Equal(new ComparisonAbsoluteBound("target.output", 0.25, 0), result.Bounds[0]);
    }

    /// <summary>Matches all four canonical unresolved-bound cases without substituting a successful default.</summary>
    /// <param name="kind">The isolated missing binding, route, function or evaluation dtype.</param>
    [Theory]
    [InlineData("missing", Label = "missing-binding")]
    [InlineData("unknown", Label = "unknown-route")]
    [InlineData("family", Label = "family-mismatch")]
    [InlineData("dtype", Label = "dtype-mismatch")]
    public void ShouldReturnTypedNoEvidenceWhenGeneratedRouteCannotResolve(string kind)
    {
        // Given: one declared input cannot mechanically bind to a reviewed function envelope
        ElementaryRouteRequirement requirement = Requirement(
            kind,
            kind == "family" ? "exp" : "division",
            kind == "dtype" ? "binary64" : "binary32",
            1,
            1
        );
        ElementaryRouteBinding[] bindings =
            kind == "missing" ? [] : [Binding(kind, kind == "unknown" ? "not_admitted" : "canonical_strict_math_v1")];

        // When: the resolver receives incomplete evidence
        UnresolvedEffectiveBounds result = Assert.IsType<UnresolvedEffectiveBounds>(
            ResolutionValue(
                ElementaryRouteResolution.Resolve(
                    new Dictionary<string, double> { ["target.output"] = 0 },
                    new ComparisonSequence<ElementaryRouteRequirement>([requirement]),
                    new ComparisonSequence<ElementaryRouteBinding>(bindings),
                    Catalog()
                )
            )
        );

        // Then: there is no fallback bound and the exact unresolved slot is retained
        Assert.Equal("no_evidence", result.Evidence.Status);
        Assert.Equal("unresolved_elementary_function_envelope", result.Evidence.ReasonId);
        Assert.Equal([kind], result.Evidence.DetailIds);
    }

    /// <summary>Rejects down-rounded products, duplicate/unknown bindings and malformed catalog identities.</summary>
    [Fact]
    public void ShouldRefuseMutatedEvidenceWhenFrozenCoefficientOrMetadataDisagrees()
    {
        // Given: a lawful requirement and a product moved one representable step downward
        ElementaryRouteRequirement requirement = Requirement("mutated", "division", "binary32", 0.1, 0.2);
        ElementaryUlpCoefficient coefficient = requirement.UlpCoefficients[0];
        ElementaryRouteRequirement mutated = requirement with
        {
            UlpCoefficients = new ComparisonSequence<ElementaryUlpCoefficient>([
                coefficient with
                {
                    AbsoluteContributionPerUlp = Math.BitDecrement(coefficient.AbsoluteContributionPerUlp),
                },
            ]),
        };
        Dictionary<string, double> floors = new() { ["target.output"] = 0 };

        // When: the ordinary operation receives the supplied control.
        // Then: no changed product, unknown slot or catalog metadata can masquerade as the retained inputs
        Assert.Throws<ArgumentException>(() => ElementaryRouteValidation.Requirement(mutated));
        Assert.Throws<ArgumentException>(() =>
            ElementaryRouteResolution.Resolve(
                floors,
                new ComparisonSequence<ElementaryRouteRequirement>([requirement]),
                new ComparisonSequence<ElementaryRouteBinding>([Binding("mutated"), Binding("mutated")]),
                Catalog()
            )
        );
        Assert.Throws<ArgumentException>(() =>
            ElementaryRouteResolution.Resolve(
                floors,
                new ComparisonSequence<ElementaryRouteRequirement>([requirement]),
                new ComparisonSequence<ElementaryRouteBinding>([Binding("unknown")]),
                Catalog()
            )
        );
        Assert.Throws<ArgumentException>(() =>
            ElementaryRouteValidation.Catalog(Catalog() with { ToleranceDecisionId = "TOL-002" })
        );
        Assert.Throws<ArgumentException>(() =>
            ElementaryRouteValidation.Catalog(
                Catalog() with
                {
                    Routes = new ComparisonSequence<AdmittedElementaryRoute>([
                        ElementaryRouteValidation.SeedRoute() with
                        {
                            ImplementationIdentity = "fabricated_engine_route",
                        },
                    ]),
                }
            )
        );
    }

    /// <summary>Retains canonical UTF-8 order even where CLR UTF-16 ordinal order differs.</summary>
    [Fact]
    public void ShouldOrderUnresolvedIdsByUtf8WhenUnicodeRequirementIdsCrossUtf16Ordering()
    {
        // Given: two nonempty requirement IDs admitted by the selected contract
        ElementaryRouteRequirement first = Requirement("\uE000", "division", "binary32", 1, 1);
        ElementaryRouteRequirement second = Requirement("\U00010000", "division", "binary32", 1, 1);

        // When: missing binding IDs are sorted by exact UTF-8 bytes
        UnresolvedEffectiveBounds result = Assert.IsType<UnresolvedEffectiveBounds>(
            ResolutionValue(
                ElementaryRouteResolution.Resolve(
                    new Dictionary<string, double> { ["target.output"] = 0 },
                    new ComparisonSequence<ElementaryRouteRequirement>([second, first]),
                    new ComparisonSequence<ElementaryRouteBinding>([]),
                    Catalog()
                )
            )
        );

        // Then: canonical byte order is preserved, not CLR string storage order
        Assert.Equal(["\uE000", "\U00010000"], result.Evidence.DetailIds);
    }

    /// <summary>
    /// The stable representation selects the same resolved or no-evidence result without a default success.
    /// </summary>
    /// <param name="resolved">Whether exact bounds rather than missing evidence were supplied.</param>
    [Theory]
    [InlineData(true, Label = "resolved-bounds")]
    [InlineData(false, Label = "no-evidence")]
    public void ShouldSelectTheRetainedResultWhenEitherBoundsVariantIsCompared(bool resolved)
    {
        // Given: one declared tensor role and either its exact bound or its retained evidence refusal.
        ComparisonSequence<TensorComparisonContract> contracts = new([
            new("tensor", new([1UL]), "fp32", 0, null, null),
        ]);
        Dictionary<string, ComparisonTensor> tensors = new() { ["tensor"] = new("fp32", new([1UL]), new([1.0]), null) };
        ComparisonNoEvidence evidence = new("unresolved_elementary_function_envelope", new(["route"]));
        EffectiveBoundsResolution resolution = resolved
            ? new ResolvedEffectiveBounds(new([new("tensor", 0, 0)]), new([]), new([]))
            : new UnresolvedEffectiveBounds(evidence);

        // When: the unchanged comparator receives the selected variant.
        ToleranceComparisonResult result = NumericComparisonBatch.Compare(
            contracts,
            tensors,
            tensors,
            resolution,
            new([])
        );

        // Then: resolved bounds execute the comparison, while missing evidence retains its exact payload.
        if (resolved)
        {
            Assert.Equal("pass", Assert.IsType<ToleranceComparisonVerdict>(result).Status);
        }
        else
        {
            Assert.Same(evidence, Assert.IsType<ComparisonNoEvidence>(result));
        }
    }

    /// <summary>Null, default, and missing variant payloads cannot turn absent bounds into a verdict.</summary>
    /// <param name="kind">The independently malformed stable representation.</param>
    [Theory]
    [InlineData("null", Label = "null-resolution")]
    [InlineData("default", Label = "default-resolution")]
    [InlineData("resolved", Label = "missing-bound-payload")]
    [InlineData("unresolved", Label = "missing-evidence-payload")]
    public void ShouldRefuseInvalidBoundsWhenTheResolutionHasNoDeclaredPayload(string kind)
    {
        // Given: a missing resolution or a malformed payload, even with an unrelated exact failure.
        EffectiveBoundsResolution? resolution = kind switch
        {
            "null" => null,
            "default" => default,
            "resolved" => new ResolvedEffectiveBounds(null!, new([]), new([])),
            _ => new UnresolvedEffectiveBounds(null!),
        };

        // When: the comparator admits its supplied bounds before it can claim any result.
        Exception? refusal = Record.Exception(() =>
            NumericComparisonBatch.Compare(
                new([]),
                new Dictionary<string, ComparisonTensor>(),
                new Dictionary<string, ComparisonTensor>(),
                resolution!,
                new(["exact_failure"])
            )
        );

        // Then: explicit argument refusal replaces any default success or accidental dereference.
        Assert.IsAssignableFrom<ArgumentException>(refusal);
    }

    private static object ResolutionValue(EffectiveBoundsResolution resolution)
    {
        return resolution switch
        {
            ResolvedEffectiveBounds resolved => resolved,
            UnresolvedEffectiveBounds unresolved => unresolved,
            _ => throw new ArgumentException(
                "Resolution must retain one of its two declared variants.",
                nameof(resolution)
            ),
        };
    }

    private static ElementaryEnvelopeCatalog Catalog()
    {
        return new ElementaryEnvelopeCatalog(
            "tol001_elementary_envelope_catalog_v1",
            ElementaryRouteValidation.Series,
            "TOL-001",
            null,
            new ComparisonSequence<AdmittedElementaryRoute>([ElementaryRouteValidation.SeedRoute()])
        );
    }

    private static ElementaryRouteRequirement Requirement(
        string id,
        string family,
        string dtype,
        double quantum,
        double propagation
    )
    {
        return new ElementaryRouteRequirement(
            id,
            "occurrence.test",
            family,
            "target.output",
            new ComparisonSequence<ElementaryUlpCoefficient>([
                new(dtype, quantum, propagation, DirectedBounds.Product(quantum, propagation)),
            ]),
            ElementaryRouteValidation.Series,
            "elementary_function_route_envelope",
            null
        );
    }

    private static ElementaryRouteBinding Binding(string id, string route = "canonical_strict_math_v1")
    {
        return new ElementaryRouteBinding(id, route);
    }
}
