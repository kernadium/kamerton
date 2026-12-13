using System;
using System.Collections.Generic;
using System.Linq;
using Kamerton.Contracts.V1;
using Xunit;

namespace Kamerton.Educational.Tests.Capability;

/// <summary>Verifies unknown answers cannot justify matrix claims or not-applicable fact slots.</summary>
public sealed class CapabilityUnknownInstructionTests
{
    /// <summary>Proves retained FP16 identifiers cannot become an unjoined public instruction route.</summary>
    [Fact]
    public void ShouldRejectInstructionRouteWhenDtypeIsOutsideRequiredAnswers()
    {
        // Given: A recognized FP16 identifier with a valid unclaimed route shape.
        CapabilityPredicateRegistration predicate = CapabilityRegistry.DotNetEducationalVectorInstructionRoutePresent;
        CapabilityFactSlot<IReadOnlyList<NativeMatrixTileShape>> shapes = CapabilityFactSlot.NotApplicable<
            IReadOnlyList<NativeMatrixTileShape>
        >(predicate.UnsupportedReasonCode, new CapabilityPredicateReference(predicate.PredicateId, false));
        InstructionRoute route = new("fp16", "unclaimed_fp16", "vector", false, shapes);

        // When: The BF16/FP32 capability result validates its instruction dtype join.
        void Construct()
        {
            _ = CapabilityResultTestData.CreateResult(routes: [route]);
        }

        // Then: Recognizing a historical/conversion token does not offer a current FP16 route.
        ArgumentException error = Assert.Throws<ArgumentException>(Construct);
        Assert.Contains("advertised dtype row", error.Message, StringComparison.Ordinal);
    }

    /// <summary>Proves unknown native-matrix answers cannot offer instruction or negative-route evidence.</summary>
    /// <param name="claimed">Whether the mutated instruction route is offered as a positive claim.</param>
    [Theory]
    [InlineData(true, Label = "unproven-matrix-claim")]
    [InlineData(false, Label = "unknown-not-negative-route")]
    public void ShouldRejectInstructionEvidenceWhenNativeMatrixAnswerIsUnknown(bool claimed)
    {
        // Given: A complete unknown native-matrix answer joined to a matrix route or false fact reference.
        CapabilityDeviceKey key = CapabilityResultTestData.CreateDeviceKey();
        CapabilityPredicateRegistration registration = CapabilityRegistry.PredicateRegistrations.Single(row =>
            row.ProviderRouteId == CapabilityRegistry.DotNetEducationalStrictScalarSemantics.ProviderRouteId
            && row.Dtype == "bf16"
            && row.PredicateKind == "native_matrix_core_on_this_device"
        );
        List<CapabilityPredicateRow> predicates = CapabilityResultTestData.CreatePredicates(key);
        int selected = predicates.FindIndex(row => row.PredicateId == registration.PredicateId);
        predicates[selected] = new(
            key,
            registration.PredicateId,
            CapabilityAnswer.NotClaimed,
            null,
            "No native instruction proof is retained."
        );
        DtypeCapabilityRow[] dtypes =
        [
            new("bf16", true, false, CapabilityAnswer.NotClaimed),
            new("fp32", true, false, false),
        ];
        CapabilityFactSlot<IReadOnlyList<NativeMatrixTileShape>> shapes = claimed
            ? CapabilityFactSlot.Reported<IReadOnlyList<NativeMatrixTileShape>>(
                [new("1", "1", "1")],
                CapabilityResultTestData.CreateRuntimeEvidence(key)
            )
            : CapabilityFactSlot.NotApplicable<IReadOnlyList<NativeMatrixTileShape>>(
                registration.UnsupportedReasonCode,
                new CapabilityPredicateReference(registration.PredicateId, false)
            );
        InstructionRoute route = new("bf16", "test_matrix_route", "matrix", claimed, shapes);
        CapabilityDeviceRow device = CapabilityResultTestData.CreateDeviceRow(key, dtypes, [route]);

        // When: Instruction-claim and boolean fact-reference joins are validated.
        void Construct()
        {
            _ = new CapabilitiesResult(
                ProtocolConstants.ContractId,
                [device],
                predicates,
                CapabilityResultTestData.Sha256,
                []
            );
        }

        // Then: Missing proof cannot become either a positive instruction claim or a proven negative.
        ArgumentException error = Assert.Throws<ArgumentException>(Construct);
        Assert.Contains(
            claimed ? "Native matrix capability" : "same-device false",
            error.Message,
            StringComparison.Ordinal
        );
    }
}
