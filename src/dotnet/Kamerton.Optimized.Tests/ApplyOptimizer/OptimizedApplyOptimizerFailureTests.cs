using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Threading.Tasks;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Optimized.Kernels.Kernel;
using Kamerton.Optimized.Runner.Training;
using Kamerton.Optimized.Tests.Forward;
using Kamerton.Optimized.Tests.Train;
using Xunit;
using NonFiniteException = Kamerton.DataTypes.NonFiniteException;

namespace Kamerton.Optimized.Tests.ApplyOptimizer;

/// <summary>
/// Authenticated adjacent defects fail before publication; no partial update or invented gradient authority.
/// </summary>
public sealed class OptimizedApplyOptimizerFailureTests
{
    /// <summary>Optimized native ordinal failure retains its distinct outer explanation and optimizer cause.</summary>
    [Fact]
    public void ShouldKeepOptimizedCauseWhenFreezeOrdinalGrammarIsInvalid()
    {
        // Given: Canonical wire bytes and an engine-owned plan with a noncanonical native ordinal.
        ModelConfiguration model = new(2, 2, 3, 1, 2, true, 1.0E-6);
        ParameterShapePlan plan = ParameterShapePlan.Create(model);
        byte[] payload = "{\"frozen_cohort_ordinals\":[\"01\"]}"u8.ToArray();
        // When: The optimized wrapper reaches its own bitmap selection's ordinal admission.
        ArgumentException error = Assert.Throws<ArgumentException>(() =>
            OptimizedTrainingInputs.ReadFreeze(payload, plan)
        );
        // Then: The optimized wording remains distinct and retains the same native failure as its cause.
        Assert.Equal("Freeze selection is invalid for the parameter plan.", error.Message);
        OptimizerException cause = Assert.IsType<OptimizerException>(error.InnerException);
        Assert.Equal("Freeze cohort ordinals must be canonical unsigned-decimal strings.", cause.Message);
    }

    /// <summary>All ten original state-verb exception types remain inside their existing reportable boundary.</summary>
    [Fact]
    public void ShouldAcceptOriginalFailureUnionWhenStateVerbExceptionIsReportable()
    {
        // Given: Every explicitly admitted exception type, with a distinct case identity.
        Exception[] failures =
        [
            new ArgumentException("argument"),
            new NonFiniteException("non-finite"),
            new IOException("io"),
            new InvalidDataException("invalid-data"),
            new JsonException("json"),
            new UnauthorizedAccessException("unauthorized"),
            new OverflowException("overflow"),
            new InvalidOperationException("invalid-operation"),
            new KeyNotFoundException("missing-key"),
            new OptimizerException("optimizer"),
        ];
        foreach (Exception failure in failures)
        {
            // When: The shared state-verb filter checks that exact failure.
            bool reportable = OptimizedTrainingReport.IsStateVerbFailure(failure);
            // Then: None of the ten original alternatives is lost by extracting the predicate.
            Assert.True(reportable, failure.Message);
        }
    }

    /// <summary>Type-pattern admission retains derived argument, IO and invalid-operation failures.</summary>
    [Fact]
    public void ShouldAcceptDerivedFailuresWhenStateVerbExceptionMatchesAnOriginalBaseType()
    {
        // Given: Actual subclasses already covered by the original catch patterns, including kernel refusals.
        Exception[] failures =
        [
            new ArgumentNullException("derived-argument"),
            new EndOfStreamException("derived-io"),
            new ObjectDisposedException("derived-invalid-operation"),
            new KernelException(KernelException.SimdUnavailable, "derived-kernel-argument"),
        ];
        foreach (Exception failure in failures)
        {
            // When: The predicate evaluates the actual runtime exception type, not an exact-type list.
            bool reportable = OptimizedTrainingReport.IsStateVerbFailure(failure);
            // Then: Existing subclass behavior remains admitted without adding a new union alternative.
            Assert.True(reportable, failure.Message);
        }
    }

    /// <summary>Being classifiable by Failure does not broaden the state-verb catch boundary.</summary>
    [Fact]
    public void ShouldExcludeUnlistedFailuresWhenStateVerbFilterIsExtracted()
    {
        // Given: Ordinary adjacent exception families and raw OOM, none admitted by these three original filters.
        Exception[] failures =
        [
#pragma warning disable CA2201 // negative control: base Exception stays outside the exact state-verb filter.
            new Exception("unlisted-base"),
#pragma warning restore CA2201
#pragma warning disable CA2201 // negative control: base SystemException stays outside the state-verb filter.
            new SystemException("unlisted-system"),
#pragma warning restore CA2201
            new ArithmeticException("unlisted-arithmetic"),
#pragma warning disable CA2201 // negative control: raw OOM stays outside the exact state-verb filter.
            new OutOfMemoryException("unlisted-oom"),
#pragma warning restore CA2201
            new OperationCanceledException("unlisted-cancellation"),
            new NotImplementedException("unlisted-not-implemented"),
        ];
        foreach (Exception failure in failures)
        {
            // When: The state-verb filter decides whether the local catch should handle the failure.
            bool reportable = OptimizedTrainingReport.IsStateVerbFailure(failure);
            // Then: The extraction does not silently expand the boundary to Failure's broader taxonomy.
            Assert.False(reportable, failure.Message);
        }
    }

    /// <summary>
    /// Request, persisted shape and incompatible identity errors retain distinct exit classes and all source bytes.
    /// </summary>
    [Theory]
    [InlineData("missing-input", 2, Label = "missing-gradient-report")]
    [InlineData("extra-input", 2, Label = "forbidden-batch-input")]
    [InlineData("missing-output", 2, Label = "missing-state-output")]
    [InlineData("null-workload", 2, Label = "required-origin-workload")]
    [InlineData("workload", 2, Label = "origin-workload-mismatch")]
    [InlineData("configuration", 2, Label = "snapshot-configuration-mismatch")]
    [InlineData("generation", 2, Label = "snapshot-generation-mismatch")]
    [InlineData("fingerprint", 2, Label = "snapshot-fingerprint-mismatch")]
    [InlineData("meaning", 2, Label = "snapshot-consumed-meaning-mismatch")]
    [InlineData("inventory", 2, Label = "independently-derived-record-inventory")]
    [InlineData("record-digest", 2, Label = "decoded-record-digest")]
    [InlineData("producer-output", 2, Label = "report-output-identity")]
    [InlineData("producer-input", 2, Label = "report-source-input")]
    [InlineData("producer-target", 2, Label = "report-target-input")]
    [InlineData("producer-parameters", 2, Label = "report-source-parameters")]
    [InlineData("producer-engine", 2, Label = "producer-engine-identity")]
    [InlineData("producer-execution", 2, Label = "report-execution-resolution")]
    [InlineData("producer-status", 4, Label = "malformed-unsuccessful-producer")]
    [InlineData("producer-version", 4, Label = "unsupported-persisted-report")]
    [InlineData("producer-field", 4, Label = "unknown-producer-field")]
    [InlineData("snapshot-field", 4, Label = "unknown-snapshot-field")]
    [InlineData("snapshot-null", 4, Label = "missing-snapshot-binding")]
    [InlineData("snapshot-duplicate", 2, Label = "duplicate-gradient-snapshot")]
    [InlineData("snapshot-verb", 2, Label = "wrong-phase-producer-tuple")]
    [InlineData("source-digest", 4, Label = "malformed-producer-source")]
    [InlineData("freeze", 2, Label = "wrong-freeze-field-name")]
    [InlineData("reset", 4, Label = "invalid-supplied-reset-lineage")]
    public async Task ShouldPreserveAllInputsWhenApplyAdmissionRejectsAnAdjacentDefect(
        string mutation,
        int expectedExit
    )
    {
        // Given: Real producer bytes followed by exactly one request, identity or persisted-schema defect.
        using OptimizedApplyOptimizerProcessContext context = new();
        Assert.Equal(0, await context.Produce());
        Mutate(context, mutation);
        if (mutation != "missing-input")
        {
            context.WriteReport();
        }
        Dictionary<string, byte[]> before = context.Consumer.Process.InputBytes();

        // When: The actual optimized executable authenticates and attempts the isolated update.
        Assert.Equal(expectedExit, await context.Consumer.Run());

        // Then: A complete failure report has no published state or update, and no source was changed.
        OptimizedForwardOperationTests.RequireInputsUnchanged(before);
        OptimizedForwardFailureTests.RequireNoOutputs(context.Consumer.Process);
        using JsonDocument report = JsonDocument.Parse(File.ReadAllBytes(context.Consumer.Process.ReportPath));
        Assert.Equal(expectedExit, report.RootElement.GetProperty("exit_code").GetInt32());
        JsonElement provenance = report.RootElement.GetProperty("provenance");
        OptimizedTrainFailureTests.RequireSourceConfiguration(context.Consumer.Process, authenticated: false);
        Assert.Equal(5, provenance.EnumerateObject().Count());
        Assert.Empty(provenance.GetProperty("snapshots").EnumerateArray());
        Assert.Equal(JsonValueKind.Null, provenance.GetProperty("update_evidence").ValueKind);
    }

    /// <summary>The last create-once conflict rolls back all earlier newly published state members.</summary>
    [Fact]
    public async Task ShouldRollbackEarlierStateOutputsWhenLastDestinationAlreadyExists()
    {
        // Given: Authenticated producer evidence and a sentinel at the last declaration's destination.
        using OptimizedApplyOptimizerProcessContext context = new();
        Assert.Equal(0, await context.Produce());
        byte[] sentinel = [3, 7, 29];
        File.WriteAllBytes(context.Consumer.Process.OutputPath("next_neuron_reset_ledger"), sentinel);
        Dictionary<string, byte[]> before = context.Consumer.Process.InputBytes();

        // When: A complete private update reaches create-once publication.
        Assert.Equal(4, await context.Consumer.Run());

        // Then: The sentinel and all inputs survive while every newly staged output is absent.
        Assert.Equal(sentinel, File.ReadAllBytes(context.Consumer.Process.OutputPath("next_neuron_reset_ledger")));
        OptimizedTrainFailureTests.RequireSourceConfiguration(context.Consumer.Process, authenticated: true);
        OptimizedForwardFailureTests.RequireNoOutputs(context.Consumer.Process, "next_neuron_reset_ledger");
        OptimizedForwardOperationTests.RequireInputsUnchanged(before);
        using JsonDocument report = JsonDocument.Parse(File.ReadAllBytes(context.Consumer.Process.ReportPath));
        Assert.Equal(
            JsonValueKind.Null,
            report.RootElement.GetProperty("provenance").GetProperty("update_evidence").ValueKind
        );
    }

    private static void Mutate(OptimizedApplyOptimizerProcessContext context, string mutation)
    {
        JsonObject request = context.Consumer.Request;
        JsonObject snapshot = context.Report["provenance"]!["snapshots"]![0]!.AsObject();
        string otherDigest = new('f', 64);
        Dictionary<string, Action> mutations = new(StringComparer.Ordinal)
        {
            ["missing-input"] = () => context.RemoveInput("gradient_snapshot_report"),
            ["extra-input"] = () =>
                context.Consumer.WriteArtifact("input", "{}"u8.ToArray(), ProtocolConstants.ContractId),
            ["missing-output"] = () => request["expected_outputs"]!.AsArray().RemoveAt(0),
            ["null-workload"] = () => request["configuration"]!["workload_configuration"] = null,
            ["workload"] = () => request["configuration"]!["workload_configuration"]!["batch_size"] = 3,
            ["configuration"] = () => snapshot["configuration_sha256"] = otherDigest,
            ["generation"] = () => snapshot["parameter_generation_id"] = otherDigest,
            ["fingerprint"] = () => snapshot["parameter_fingerprint_sha256"] = otherDigest,
            ["meaning"] = () => snapshot["spec_versions"]!["graph"] = "residual_swiglu_mlp_v2",
            ["inventory"] = () => snapshot["payload_inventory_identity"]!["records"]![0]!["payload_offset_bytes"] = "0",
            ["record-digest"] = () => snapshot["payload_inventory_identity"]!["records_sha256"] = otherDigest,
            ["producer-output"] = () =>
                Artifact(context.Report, "outputs", "gradient_snapshot")["sha256"] = otherDigest,
            ["producer-input"] = () => Artifact(context.Report, "inputs", "input")["sha256"] = otherDigest,
            ["producer-target"] = () => Artifact(context.Report, "inputs", "target")["sha256"] = otherDigest,
            ["producer-parameters"] = () => Artifact(context.Report, "inputs", "parameters")["sha256"] = otherDigest,
            ["producer-engine"] = () =>
                snapshot["producer_identity"]!["implementation"]!["family_id"] = "dotnet_educational",
            ["producer-execution"] = () => context.Report["resolved_execution"]!["storage_dtype"] = "bf16",
            ["producer-status"] = () => context.Report["status"] = "failed",
            ["producer-version"] = () => context.Report["contract_id"] = "kamerton:engine_protocol:99.0",
            ["producer-field"] = () => snapshot["producer_identity"]!["extra"] = true,
            ["snapshot-field"] = () => snapshot["extra"] = true,
            ["snapshot-null"] = () => snapshot["parameter_fingerprint_sha256"] = null,
            ["snapshot-duplicate"] = () =>
                context.Report["provenance"]!["snapshots"]!.AsArray().Add(snapshot.DeepClone()),
            ["snapshot-verb"] = () => snapshot["snapshot_identity"]!["producer_verb"] = "forward",
            ["source-digest"] = () => snapshot["producer_identity"]!["source"]!["commit"] = "bad",
            ["freeze"] = () =>
                context.Consumer.WriteArtifact(
                    "freeze_selection",
                    "{\"update_cohort_ordinals\":[]}"u8.ToArray(),
                    ProtocolConstants.ContractId
                ),
            ["reset"] = () =>
                context.Consumer.WriteArtifact("last_reset_event", "{}"u8.ToArray(), ProtocolConstants.ContractId),
        };
        mutations[mutation]();
    }

    private static JsonNode Artifact(JsonObject report, string side, string role)
    {
        return report[side]!.AsArray().Single(value => value!["name"]!.GetValue<string>() == role)!;
    }
}
