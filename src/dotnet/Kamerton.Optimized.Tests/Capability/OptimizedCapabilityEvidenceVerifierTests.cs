using System;
using System.Collections.Generic;
using System.Collections.ObjectModel;
using System.Globalization;
using System.Linq;
using System.Reflection;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Capability;
using Kamerton.Optimized.Configuration;
using Kamerton.Optimized.Engine.Capability;
using Kamerton.Optimized.Runner.Capability;
using Kamerton.Optimized.Runner.Executions;
using Xunit;

namespace Kamerton.Optimized.Tests.Capability;

/// <summary>Mutation checks for the final dotnet_optimized capability-evidence verifier.</summary>
public sealed class OptimizedCapabilityEvidenceVerifierTests
{
    /// <summary>Targets the native verifier after the DTO constructor's proof guard.</summary>
    [Fact]
    public void ShouldRejectMissingProofWhenABooleanPredicateIsMutatedAfterConstruction()
    {
        // Given: Actual dotnet_optimized evidence and a planted null in a previously valid Boolean row.
        OptimizedCapabilityVerifierFixture fixture = new();
        typeof(CapabilityPredicateRow)
            .GetField("<EvidenceReference>k__BackingField", BindingFlags.Instance | BindingFlags.NonPublic)!
            .SetValue(fixture.Result.PredicateRows.First(row => !row.PredicateValue.IsNotClaimed), null);
        // When: Final native evidence verification visits that exact predicate.
        InvalidOperationException failure = Assert.Throws<InvalidOperationException>(() =>
            fixture.Verify(fixture.Result)
        );
        // Then: The proof-null guard itself fires before reference or pointer validation.
        Assert.Equal("The observed .NET predicate must retain its actual proof.", failure.Message);
    }

    /// <summary>An affirmative row cannot replace a failed executed resident predicate.</summary>
    [Fact]
    public void ShouldRejectResidentImplementationWhenExecutedEvidenceIsNonaffirmative()
    {
        // Given: an authenticated nonaffirmative probe, with ordinary producer/artifact binding.
        OptimizedCapabilityVerifierFixture fixture = new();
        TrainingStateResidencyRow[] observed = [new(ExecutionConfigurations.Float32Route, "not_started")];
        byte[] bytes = OptimizedCapabilityEvidenceJson.Serialize(
            fixture.Assessment,
            OptimizedCapabilityVerifierFixture.ProducerIdentity,
            observed
        );
        ArtifactReference artifact = new(
            fixture.Artifact.Name,
            fixture.Artifact.ContractId,
            fixture.Artifact.MediaType,
            fixture.Artifact.Path,
            bytes.Length.ToString(CultureInfo.InvariantCulture),
            Convert.ToHexStringLower(SHA256.HashData(bytes))
        );
        // When: a result row claims implementation while its executed predicate failed.
        CapabilitiesResult result = new OptimizedCapabilityResultComposer(
            fixture.Assessment,
            artifact,
            fixture.ProducerArgv,
            OptimizedCapabilityVerifierFixture.ProducerIdentity
        ).Compose(
            OptimizedCapabilityVerifierFixture.ProducerIdentity,
            [],
            [new TrainingStateResidencyRow(ExecutionConfigurations.Float32Route, "implemented")]
        );
        // Then: the native verifier refuses the mismatch before publication.
        InvalidOperationException failure = Assert.Throws<InvalidOperationException>(() =>
            OptimizedCapabilityEvidenceVerifier.Verify(
                bytes,
                artifact,
                result,
                fixture.Assessment,
                fixture.ProducerArgv,
                OptimizedCapabilityVerifierFixture.ProducerIdentity
            )
        );
        Assert.Equal("Resident forward advertisement differs from its executed probe.", failure.Message);
    }

    /// <summary>
    /// Both dotnet_optimized storage routes declare residency and assessment without a hardware not-applicable state.
    /// </summary>
    [Fact]
    public void ShouldPreserveCompleteResidencyRowsWhenOptimizedCapabilitiesAreComposed()
    {
        // Given: The engine-owned admitted route list and actual observed capability evidence
        OptimizedCapabilityVerifierFixture fixture = new();
        ExecutionConfiguration[] routes = [ExecutionConfigurations.Float32Route, ExecutionConfigurations.BFloat16Route];
        TrainingStateResidencyRow[] rows =
        [
            .. routes
                .OrderBy(
                    route => ProtocolJson.CanonicalSha256(JsonSerializer.SerializeToUtf8Bytes(route)),
                    StringComparer.Ordinal
                )
                .Select(route => new TrainingStateResidencyRow(route, "implemented")),
        ];

        // When: The composer emits the complete current capability envelope and its typed rows are read
        CapabilitiesResult result = new OptimizedCapabilityResultComposer(
            fixture.Assessment,
            fixture.Artifact,
            fixture.ProducerArgv,
            OptimizedCapabilityVerifierFixture.ProducerIdentity
        ).Compose(OptimizedCapabilityVerifierFixture.ProducerIdentity, rows);
        using JsonDocument document = JsonDocument.Parse(JsonSerializer.SerializeToUtf8Bytes(result));
        TrainingStateResidencyRow[] read = JsonSerializer.Deserialize<TrainingStateResidencyRow[]>(
            document.RootElement.GetProperty("training_state_residency")
        )!;

        // Then: The two complete identities and implemented states survive without a fake shipped roster claim
        Assert.Equal(
            [
                "dtype_denominator_id",
                "device_rows",
                "predicate_rows",
                "selftest_fixture_roster_sha256",
                "training_state_residency",
                "repeatability",
            ],
            document.RootElement.EnumerateObject().Select(property => property.Name)
        );
        Assert.Equal(rows.Select(row => row.ResolvedExecution), read.Select(row => row.ResolvedExecution));
        Assert.All(read, row => Assert.Equal("implemented", row.Status));
        RepeatabilityAssessmentRow[] assessments = JsonSerializer.Deserialize<RepeatabilityAssessmentRow[]>(
            document.RootElement.GetProperty("repeatability")
        )!;
        Assert.Equal(read.Select(row => row.ResolvedExecution), assessments.Select(row => row.ResolvedExecution));
        Assert.All(assessments, row =>
        {
            Assert.Equal("repeatable", row.Declaration);
            Assert.Equal("not_assessed", row.Status);
        });
        fixture.Verify(result);
    }

    /// <summary>Proves rehashing scalar evidence cannot replace the actual dotnet_optimized observation.</summary>
    [Theory]
    [InlineData("battery_revision", Label = "foreign-battery")]
    [InlineData("executed_runtime_identity", Label = "foreign-runtime")]
    [InlineData("fixture_sha256", Label = "foreign-fixture")]
    [InlineData("observed_bits", Label = "changed-witness")]
    public void ShouldRejectReauthenticatedScalarEvidenceWhenObservationDiffers(string field)
    {
        // Given: actual dotnet_optimized evidence with one changed scalar fact and fully recomputed artifact
        // references.
        OptimizedCapabilityVerifierFixture fixture = new();
        JsonObject evidence = JsonNode.Parse(fixture.EvidenceBytes)!.AsObject();
        JsonObject scalar = evidence["strict_scalar"]!.AsObject();
        if (field == "observed_bits")
        {
            scalar[field]![0] = "0000000000000001";
        }
        else
        {
            scalar[field] = "foreign";
        }

        byte[] bytes = ProtocolJson.Canonicalize(Encoding.UTF8.GetBytes(evidence.ToJsonString()));
        ArtifactReference artifact = new(
            fixture.Artifact.Name,
            fixture.Artifact.ContractId,
            fixture.Artifact.MediaType,
            fixture.Artifact.Path,
            bytes.Length.ToString(CultureInfo.InvariantCulture),
            Convert.ToHexStringLower(SHA256.HashData(bytes))
        );
        CapabilitiesResult result = new OptimizedCapabilityResultComposer(
            fixture.Assessment,
            artifact,
            fixture.ProducerArgv,
            OptimizedCapabilityVerifierFixture.ProducerIdentity
        ).Compose(OptimizedCapabilityVerifierFixture.ProducerIdentity, []);

        // When: self-consistent hashes and references reach the actual-observation verification boundary.
        void Verify()
        {
            OptimizedCapabilityEvidenceVerifier.Verify(
                bytes,
                artifact,
                result,
                fixture.Assessment,
                fixture.ProducerArgv,
                OptimizedCapabilityVerifierFixture.ProducerIdentity
            );
        }

        // Then: changing the executed scalar evidence is rejected even though its hashes are valid.
        Assert.Throws<InvalidOperationException>(Verify);
    }

    /// <summary>Proves internally consistent evidence cannot substitute another device.</summary>
    [Fact]
    public void ShouldRejectForeignDeviceWhenEvidenceAndResultAgreeWithEachOther()
    {
        // Given: A self-consistent result for another device on the same provider route
        OptimizedCapabilityVerifierFixture observed = new();
        CapabilityDeviceKey foreignKey = new(
            observed.Assessment.DeviceKey.EngineId,
            observed.Assessment.DeviceKey.BackendId,
            observed.Assessment.DeviceKey.ProviderId,
            "foreign_host_cpu",
            observed.Assessment.DeviceKey.TargetIdentity
        );
        OptimizedCapabilityVerifierFixture foreign = new(foreignKey);

        // When: Foreign evidence is reauthenticated against the actually observed assessment
        void Verify()
        {
            foreign.Verify(foreign.Result, observed.Assessment, foreign.ProducerArgv);
        }

        // Then: Agreement between the forged result and evidence cannot replace observation
        Assert.Throws<InvalidOperationException>(Verify);
    }

    /// <summary>Proves every reference authenticates the canonical producer invocation.</summary>
    [Fact]
    public void ShouldRejectForeignProducerArgumentsWhenEvidenceReferenceIsVerified()
    {
        // Given: An otherwise valid result and a substituted producer argument vector
        OptimizedCapabilityVerifierFixture fixture = new();
        ReadOnlyCollection<string> foreignArgv = Array.AsReadOnly(["foreign-producer"]);

        // When: The complete capability result is reverified with the foreign invocation
        void Verify()
        {
            fixture.Verify(fixture.Result, fixture.Assessment, foreignArgv);
        }

        // Then: Artifact hashes alone cannot authenticate a different producer invocation
        Assert.Throws<InvalidOperationException>(Verify);
    }

    /// <summary>Proves runtime predicate evidence binds the registered query identity.</summary>
    [Fact]
    public void ShouldRejectForeignQueryWhenRuntimePredicateIsReverified()
    {
        // Given: One runtime predicate reference carrying a substituted query identity
        OptimizedCapabilityVerifierFixture fixture = new();
        CapabilityPredicateRow original = fixture.Result.PredicateRows.First(row =>
            !row.PredicateValue.IsNotClaimed
            && OptimizedCapabilityEvidenceAddressing.Registration(row.PredicateId).EvaluationClassification
                == "runtime_query"
        );
        CapabilityEvidenceReference foreignReference = CapabilityEvidenceReference.RuntimeQuery(
            fixture.Artifact.Path,
            fixture.Artifact.MediaType,
            fixture.Artifact.ByteCount,
            fixture.Artifact.Sha256,
            original.EvidenceReference!.EvidenceJsonPointer,
            fixture.ProducerArgv,
            OptimizedCapabilityVerifierFixture.ProducerIdentity,
            "foreign.runtime.query",
            fixture.Assessment.DeviceKey
        );
        CapabilityPredicateRow mutated = new(
            fixture.Assessment.DeviceKey,
            original.PredicateId,
            original.PredicateValue,
            foreignReference
        );

        // When: The substituted row reaches final evidence verification
        void Verify()
        {
            fixture.Verify(fixture.ReplacePredicate(mutated));
        }

        // Then: A same-value pointer cannot stand in for the registered runtime query
        Assert.Throws<InvalidOperationException>(Verify);
    }

    /// <summary>Proves topology non-exposure keeps its exact stable reason.</summary>
    [Fact]
    public void ShouldRejectForeignReasonWhenTopologyNonExposureIsReverified()
    {
        // Given: A structurally valid compute-unit slot carrying another reason
        OptimizedCapabilityVerifierFixture fixture = new();
        CapabilityDeviceRow original = fixture.Result.DeviceRows[0];
        CapabilityTopology topology = original.Topology;
        CapabilityFactSlot<string> mutatedSlot = CapabilityFactSlot.NotExposed<string>(
            "foreign_non_exposure_reason",
            topology.ComputeUnitCount.NonExposureEvidence!
        );
        CapabilityTopology mutatedTopology = new(
            mutatedSlot,
            topology.WaveWidth,
            topology.CacheHierarchy,
            topology.SharedMemorySize
        );

        // When: The mutated topology reaches final evidence verification
        void Verify()
        {
            fixture.Verify(fixture.ReplaceTopology(mutatedTopology));
        }

        // Then: Matching bytes and pointers cannot replace the registered reason
        Assert.Throws<InvalidOperationException>(Verify);
    }

    /// <summary>Proves a reported wave width equals the engine-observed lane count.</summary>
    [Fact]
    public void ShouldRejectForeignLaneCountWhenReportedWaveIsReverified()
    {
        // Given: A reported wave slot differing from the observed SIMD lane count
        OptimizedCapabilityVerifierFixture fixture = new();
        Assert.True(fixture.Assessment.VectorInstructionRoutePresent);
        CapabilityFactSlot<string> original = fixture.Result.DeviceRows[0].Topology.WaveWidth;
        CapabilityFactSlot<string> mutated = CapabilityFactSlot.Reported(
            (fixture.Assessment.VectorLaneCount!.Value + 1).ToString(CultureInfo.InvariantCulture),
            original.Provenance!
        );

        // When: The reported slot is joined back to the observed assessment
        void Verify()
        {
            OptimizedCapabilityTopologyVerifier.VerifyObservedWaveWidth(mutated, fixture.Assessment);
        }

        // Then: Result/evidence agreement cannot invent another lane count
        Assert.Throws<InvalidOperationException>(Verify);
    }

    /// <summary>Proves optional instruction claims cannot borrow an unrelated false fact.</summary>
    [Fact]
    public void ShouldRejectForeignPredicateWhenVectorTileSlotIsReverified()
    {
        // Given: No claimed instruction route and a fabricated tile slot using another false fact
        OptimizedCapabilityVerifierFixture fixture = new();
        CapabilityDeviceRow original = fixture.Result.DeviceRows[0];
        Assert.Empty(original.InstructionRoutes);
        CapabilityPredicateRegistration sharedMemory =
            CapabilityRegistry.DotNetOptimizedSoftwareManagedSharedMemoryRoutePresent;
        CapabilityFactSlot<IReadOnlyList<NativeMatrixTileShape>> tileSlot = CapabilityFactSlot.NotApplicable<
            IReadOnlyList<NativeMatrixTileShape>
        >(sharedMemory.UnsupportedReasonCode, new CapabilityPredicateReference(sharedMemory.PredicateId, false));
        InstructionRoute mutatedRoute = new("fp32", fixture.Assessment.InstructionMechanism!, "vector", true, tileSlot);

        // When: The same-valued but wrong predicate reaches final route verification
        void Verify()
        {
            fixture.Verify(fixture.ReplaceInstructionRoute(mutatedRoute));
        }

        // Then: Unproved matrix applicability cannot become an optional vector instruction claim
        InvalidOperationException failure = Assert.Throws<InvalidOperationException>(Verify);
        Assert.Equal("Unproved matrix applicability cannot support an instruction-route claim.", failure.Message);
    }

    /// <summary>Proves a claimed vector route binds its actual executed chunk count.</summary>
    [Fact]
    public void ShouldRejectForeignExecutedChunkCountWhenInstructionRouteIsReverified()
    {
        // Given: Canonical route evidence whose executed counter was substituted.
        OptimizedCapabilityVerifierFixture fixture = new();
        string evidenceJson = Encoding.UTF8.GetString(fixture.EvidenceBytes);
        string expected = fixture.Assessment.ExecutedVectorChunkCount!.Value.ToString(CultureInfo.InvariantCulture);
        string mutatedJson = evidenceJson.Replace(
            $"\"executed_vector_chunk_count\":\"{expected}\"",
            "\"executed_vector_chunk_count\":\"2\"",
            StringComparison.Ordinal
        );
        Assert.NotEqual(evidenceJson, mutatedJson);
        using JsonDocument mutatedEvidence = JsonDocument.Parse(mutatedJson);

        // When: The substituted counter is joined to the actual capability assessment.
        void Verify()
        {
            OptimizedCapabilityInstructionRouteVerifier.Verify(
                fixture.Result.DeviceRows[0],
                mutatedEvidence.RootElement,
                fixture.Assessment
            );
        }

        // Then: Same route identity cannot replace proof of the executed SIMD path.
        Assert.Throws<InvalidOperationException>(Verify);
    }
}

internal sealed class OptimizedCapabilityVerifierFixture
{
    internal const string ProducerIdentity = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";

    internal OptimizedCapabilityVerifierFixture(CapabilityDeviceKey? deviceKey = null)
    {
        EngineRequest request = ProtocolJson.DeserializeRequest(
            Encoding.UTF8.GetBytes(OptimizedRunnerTestContext.CapabilitiesRequestJson)
        );
        ExecutionConfiguration execution = OptimizedExecutionConfigurationMapper.FromProtocol(
            request.RequestedExecution
        );
        OptimizedCapabilitySnapshot snapshot = OptimizedCapabilities.QueryCapabilities(execution);
        Assessment = deviceKey is null
            ? OptimizedCapabilityAssessment.Evaluate(execution)
            : new OptimizedCapabilityAssessment(deviceKey, snapshot);
        ProducerArgv = Array.AsReadOnly([
            "kamerton-engine-dotnet_optimized",
            "capabilities",
            "--request",
            "request.json",
            "--report",
            "outputs/report.json",
        ]);
        EvidenceBytes = OptimizedCapabilityEvidenceJson.Serialize(Assessment, ProducerIdentity);
        Artifact = new ArtifactReference(
            CapabilityReportBinding.EvidenceOutputName,
            ProtocolConstants.ContractId,
            CapabilityReportBinding.EvidenceMediaType,
            "outputs/capability.json",
            EvidenceBytes.LongLength.ToString(CultureInfo.InvariantCulture),
            Convert.ToHexStringLower(SHA256.HashData(EvidenceBytes))
        );
        Result = new OptimizedCapabilityResultComposer(Assessment, Artifact, ProducerArgv, ProducerIdentity).Compose(
            ProducerIdentity,
            []
        );
    }

    internal OptimizedCapabilityAssessment Assessment { get; }

    internal ArtifactReference Artifact { get; }

    internal byte[] EvidenceBytes { get; }

    internal ReadOnlyCollection<string> ProducerArgv { get; }

    internal CapabilitiesResult Result { get; }

    internal CapabilitiesResult ReplaceInstructionRoute(InstructionRoute route)
    {
        CapabilityDeviceRow original = Result.DeviceRows[0];
        CapabilityDeviceRow device = new(Assessment.DeviceKey, original.Topology, original.DtypeCapabilities, [route]);
        return new CapabilitiesResult(
            ProtocolConstants.ContractId,
            [device],
            Result.PredicateRows,
            Result.SelftestFixtureRosterSha256,
            Result.TrainingStateResidency
        );
    }

    internal CapabilitiesResult ReplacePredicate(CapabilityPredicateRow replacement)
    {
        CapabilityPredicateRow[] predicates =
        [
            .. Result.PredicateRows.Select(row =>
                string.Equals(row.PredicateId, replacement.PredicateId, StringComparison.Ordinal) ? replacement : row
            ),
        ];
        return new CapabilitiesResult(
            ProtocolConstants.ContractId,
            Result.DeviceRows,
            predicates,
            Result.SelftestFixtureRosterSha256,
            Result.TrainingStateResidency
        );
    }

    internal CapabilitiesResult ReplaceTopology(CapabilityTopology topology)
    {
        CapabilityDeviceRow original = Result.DeviceRows[0];
        CapabilityDeviceRow device = new(
            Assessment.DeviceKey,
            topology,
            original.DtypeCapabilities,
            original.InstructionRoutes
        );
        return new CapabilitiesResult(
            ProtocolConstants.ContractId,
            [device],
            Result.PredicateRows,
            Result.SelftestFixtureRosterSha256,
            Result.TrainingStateResidency
        );
    }

    internal void Verify(CapabilitiesResult result)
    {
        Verify(result, Assessment, ProducerArgv);
    }

    internal void Verify(
        CapabilitiesResult result,
        OptimizedCapabilityAssessment assessment,
        IReadOnlyList<string> producerArgv
    )
    {
        OptimizedCapabilityEvidenceVerifier.Verify(
            EvidenceBytes,
            Artifact,
            result,
            assessment,
            producerArgv,
            ProducerIdentity
        );
    }
}
