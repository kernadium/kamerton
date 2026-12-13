using System;
using System.Linq;
using System.Runtime.InteropServices;
using System.Text.Json;
using Kamerton.Contracts.V1;
using Xunit;

namespace Kamerton.Educational.Tests.Capability;

/// <summary>Verifies closed conditional JSON shapes for capability DTOs.</summary>
public sealed class WhenCapabilityDtosAreSerialized
{
    /// <summary>Proves the target identity is tagged and runtime-observed.</summary>
    [Fact]
    public void ShouldEmitClosedDotNetRidPairWhenTargetIdentityIsSerialized()
    {
        // Given: The target identity observed from this executing process
        TargetIdentity target = TargetIdentity.ObserveCurrentRuntime();

        // When: The public DTO is serialized
        JsonElement json = JsonSerializer.SerializeToElement(target);

        // Then: Exactly the scheme and unmodified runtime token are emitted
        Assert.Equal(["scheme", "value"], PropertyNames(json));
        Assert.Equal("dotnet_rid", json.GetProperty("scheme").GetString());
        Assert.Equal(RuntimeInformation.RuntimeIdentifier, json.GetProperty("value").GetString());
    }

    /// <summary>Proves each fact-slot variant omits every foreign field.</summary>
    [Fact]
    public void ShouldEmitOnlyVariantFieldsWhenFactSlotsAreSerialized()
    {
        // Given: Reported, not-exposed, and not-applicable fact variants
        CapabilityDeviceKey key = CapabilityResultTestData.CreateDeviceKey();
        CapabilityEvidenceReference evidence = CapabilityResultTestData.CreateRuntimeEvidence(key);
        CapabilityPredicateRegistration vector = CapabilityRegistry.DotNetEducationalVectorInstructionRoutePresent;
        CapabilityFactSlot<string> reported = CapabilityFactSlot.Reported("8", evidence);
        CapabilityFactSlot<string> notExposed = CapabilityFactSlot.NotExposed<string>(
            "runtime_did_not_expose",
            evidence
        );
        CapabilityFactSlot<string> notApplicable = CapabilityFactSlot.NotApplicable<string>(
            vector.UnsupportedReasonCode,
            new CapabilityPredicateReference(vector.PredicateId, false)
        );

        // When: Each closed union value is serialized
        JsonElement reportedJson = JsonSerializer.SerializeToElement(reported);
        JsonElement notExposedJson = JsonSerializer.SerializeToElement(notExposed);
        JsonElement notApplicableJson = JsonSerializer.SerializeToElement(notApplicable);

        // Then: Only the selected variant's three fields are present
        Assert.Equal(["slot_state", "value", "provenance"], PropertyNames(reportedJson));
        Assert.Equal(["slot_state", "reason_code", "non_exposure_evidence"], PropertyNames(notExposedJson));
        Assert.Equal(["slot_state", "reason_code", "route_predicate"], PropertyNames(notApplicableJson));
    }

    /// <summary>Proves the result and row wire surfaces use the approved field order.</summary>
    [Fact]
    public void ShouldEmitExactOrderedRowsWhenCompleteResultIsSerialized()
    {
        // Given: One structurally valid complete scalar capability result
        CapabilitiesResult result = CapabilityResultTestData.CreateResult();

        // When: The result is serialized as ordinary contract JSON
        string text = JsonSerializer.Serialize(result);
        using JsonDocument document = JsonDocument.Parse(text);
        JsonElement root = document.RootElement;
        JsonElement device = root.GetProperty("device_rows")[0];
        JsonElement predicate = root.GetProperty("predicate_rows")[0];

        // Then: Exact row fields and the target identity are emitted
        Assert.Equal(
            [
                "dtype_denominator_id",
                "device_rows",
                "predicate_rows",
                "selftest_fixture_roster_sha256",
                "training_state_residency",
                "repeatability",
            ],
            PropertyNames(root)
        );
        Assert.Equal(
            [
                "engine_id",
                "backend_id",
                "provider_id",
                "device_id",
                "target_identity",
                "topology",
                "dtype_capabilities",
                "instruction_routes",
            ],
            PropertyNames(device)
        );
        Assert.Equal(
            [
                "engine_id",
                "backend_id",
                "provider_id",
                "device_id",
                "target_identity",
                "predicate_id",
                "predicate_value",
                "evidence_reference",
            ],
            PropertyNames(predicate)
        );
        Assert.DoesNotContain("target_triple", text, StringComparison.Ordinal);
    }

    /// <summary>Proves evidence provenance classes emit only their exact deltas.</summary>
    [Fact]
    public void ShouldEmitOnlyClassDeltaWhenEvidenceIsSerialized()
    {
        // Given: One evidence reference from each closed provenance class
        CapabilityDeviceKey key = CapabilityResultTestData.CreateDeviceKey();
        CapabilityPredicateRegistration vector = CapabilityRegistry.DotNetEducationalVectorInstructionRoutePresent;
        CapabilityEvidenceReference runtime = CapabilityResultTestData.CreateRuntimeEvidence(key);
        CapabilityEvidenceReference compile = CapabilityEvidenceReference.CompileTarget(
            "evidence/compile.json",
            "application/json",
            "1",
            CapabilityResultTestData.Sha256,
            "/predicate_value",
            ["compile-probe"],
            CapabilityResultTestData.Sha256,
            key.TargetIdentity,
            new CapabilityPredicateReference(vector.PredicateId, false)
        );
        CapabilityEvidenceReference measured = CapabilityEvidenceReference.MeasuredForNamedTarget(
            "evidence/measured.json",
            "application/json",
            "1",
            CapabilityResultTestData.Sha256,
            "/value",
            ["measurement-probe"],
            CapabilityResultTestData.Sha256,
            "named_target",
            "measurement",
            "owner",
            "2030-01-02T03:04:05Z",
            "hardware_debt_entry"
        );

        // When: The three union variants are serialized
        JsonElement runtimeJson = JsonSerializer.SerializeToElement(runtime);
        JsonElement compileJson = JsonSerializer.SerializeToElement(compile);
        JsonElement measuredJson = JsonSerializer.SerializeToElement(measured);

        // Then: Each contains nine common fields plus only its class delta
        Assert.Equal(["query_id", "executed_device_identity"], PropertyNames(runtimeJson)[9..]);
        Assert.Equal(["target_identity", "capability_predicate"], PropertyNames(compileJson)[9..]);
        Assert.Equal(
            ["named_target_id", "measurement_id", "owner", "expiry", "hardware_debt_registry_entry"],
            PropertyNames(measuredJson)[9..]
        );
        Assert.Equal(0, runtimeJson.GetProperty("producer_exit_code").GetInt32());
    }

    private static string[] PropertyNames(JsonElement value)
    {
        return [.. value.EnumerateObject().Select(property => property.Name)];
    }
}

/// <summary>Verifies the C# target-identity scheme is a closed protocol set.</summary>
public sealed class CapabilityTargetIdentityTests
{
    /// <summary>Proves an unregistered target scheme is rejected.</summary>
    [Fact]
    public void ShouldRejectWhenTargetSchemeIsNotDotNetRid()
    {
        // Given: The exact runtime token mislabeled as another scheme
        static void Construct()
        {
            _ = new TargetIdentity("llvm_triple", RuntimeInformation.RuntimeIdentifier);
        }

        // When: The closed target identity is constructed
        ArgumentException error = Assert.Throws<ArgumentException>(Construct);

        // Then: Protocol 1.0 rejects the unregistered scheme
        Assert.Contains("dotnet_rid", error.Message, StringComparison.Ordinal);
    }

    /// <summary>Proves a retained identity from another runtime remains representable.</summary>
    [Fact]
    public void ShouldPreserveValueWhenTargetIdentityCameFromAnotherRuntime()
    {
        // Given: A retained .NET runtime identity produced on another target
        const string RetainedRuntimeIdentifier = "retained-runtime-rid";

        // When: The public wire DTO represents that retained identity
        TargetIdentity identity = new("dotnet_rid", RetainedRuntimeIdentifier);

        // Then: Representation does not conflate evidence reading with local observation
        Assert.Equal(RetainedRuntimeIdentifier, identity.Value);
    }

    /// <summary>Proves local observation captures the executing runtime exactly.</summary>
    [Fact]
    public void ShouldCaptureExecutingRuntimeWhenTargetIdentityIsObserved()
    {
        // Given: The target-identity local observation seam
        // When: The executing runtime is observed
        TargetIdentity identity = TargetIdentity.ObserveCurrentRuntime();

        // Then: The observation carries the exact current runtime identifier
        Assert.Equal(RuntimeInformation.RuntimeIdentifier, identity.Value);
    }
}
