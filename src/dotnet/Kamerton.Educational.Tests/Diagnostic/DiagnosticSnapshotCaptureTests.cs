using System;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.Diagnostics;
using Kamerton.Diagnostics;
using Kamerton.Educational.Runner.Diagnostic;
using Kamerton.Educational.Runner.Training;
using Kamerton.Educational.Tests.TrainingState;
using Xunit;

namespace Kamerton.Educational.Tests.Diagnostic;

/// <summary>Freezes the cross-endian numeric snapshot identity byte convention.</summary>
public sealed class DiagnosticSnapshotCaptureTests
{
    /// <summary>Proves counts, extents, and binary64 bits use explicit little endian.</summary>
    [Fact]
    public void ShouldMatchLittleEndianSnapshotDigestWhenSnapshotIsCaptured()
    {
        // Given: Signed-zero, finite-edge, and subnormal values with explicit matrix extents.
        DiagnosticNumericSeries series = new([
            Bits(0x3FF0000000000000UL),
            Bits(0x8000000000000000UL),
            Bits(0x7FEFFFFFFFFFFFFFUL),
        ]);
        DiagnosticNumericMatrix matrix = new(1, 2, [Bits(0x8010000000000000UL), Bits(0x0000000000000001UL)]);

        // When: Snapshot identity encodes counts, extents, and binary64 bits.
        string identity = DiagnosticEvidenceIdentity.Compute(
            "engine-snapshot",
            "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
            "generation-00000007",
            hash =>
            {
                DiagnosticEvidenceIdentity.AppendSeries(hash, "series:edge", series);
                DiagnosticEvidenceIdentity.AppendMatrix(hash, "matrix:edge", matrix);
            }
        );

        // Then: Independent little-endian bytes match and transposed extents do not.
        Assert.Equal("eab6101c25c6570612b5751b48c6d3a00945cf4ae09e838984ce373245b10b5d", identity);
        Assert.NotEqual(
            identity,
            DiagnosticEvidenceIdentity.Compute(
                "engine-snapshot",
                "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
                "generation-00000007",
                hash =>
                {
                    DiagnosticEvidenceIdentity.AppendSeries(hash, "series:edge", series);
                    DiagnosticEvidenceIdentity.AppendMatrix(
                        hash,
                        "matrix:edge",
                        new DiagnosticNumericMatrix(2, 1, [Bits(0x8010000000000000UL), Bits(0x0000000000000001UL)])
                    );
                }
            )
        );
    }

    private static double Bits(ulong value)
    {
        return BitConverter.UInt64BitsToDouble(value);
    }
}

/// <summary>Verifies native snapshot admission before assigning diagnostic identities.</summary>
public sealed class DiagnosticSnapshotAdmissionTests
{
    /// <summary>Proves even same-shaped source tensors cannot be labeled with a different configuration.</summary>
    /// <param name="changedField">The authenticated configuration field to change.</param>
    [Theory]
    [InlineData("optimizer", Label = "optimizer")]
    [InlineData("rms_epsilon", Label = "rms-epsilon")]
    [InlineData("batch", Label = "batch")]
    public void ShouldRefuseSourceConfigurationWhenNativeStateIsRelabeled(string changedField)
    {
        // Given: actual immutable state and a separately admitted but unrelated configuration
        TrainingStateFixture fixture = TrainingStateTestData.Create();
        AdmittedConfiguration original = fixture.Operation.Configuration;
        DiagnosticInspectionRequest before = EducationalDiagnosticSnapshotFactory.Capture(
            original,
            fixture.State.Snapshot
        );
        AdmittedConfiguration changed = ChangeConfiguration(original, changedField);

        // When: capture tries to assign the unrelated configuration identity to native source bytes
        DiagnosticException error = Assert.Throws<DiagnosticException>(() =>
            EducationalDiagnosticSnapshotFactory.Capture(changed, fixture.State.Snapshot)
        );

        // Then: the source mismatch refuses before any snapshot is published or state is adopted
        Assert.Contains("authenticated native configuration", error.Message, StringComparison.Ordinal);
        Assert.Equal(original.ConfigurationSha256, fixture.State.Snapshot.SourceConfigurationSha256);
        Assert.Equal(
            before.EngineSnapshot.SnapshotIdentitySha256,
            EducationalDiagnosticSnapshotFactory
                .Capture(original, fixture.State.Snapshot)
                .EngineSnapshot.SnapshotIdentitySha256
        );
    }

    /// <summary>Proves a well-formed SHA label alone cannot replace the complete primary inventory join.</summary>
    /// <param name="changedField">The model inventory field to change.</param>
    /// <param name="diagnostic">The expected full-inventory refusal.</param>
    [Theory]
    [InlineData("block_count", "complete native configuration", Label = "block-count")]
    [InlineData("output_width", "exact native order, names, shapes", Label = "output-width")]
    public void ShouldRefusePrimaryInventoryWhenSourceLabelClaimsAnotherModel(string changedField, string diagnostic)
    {
        // Given: a unit-fixture source label with valid digest syntax but the original actual inventory
        TrainingStateFixture fixture = TrainingStateTestData.Create();
        AdmittedConfiguration original = fixture.Operation.Configuration;
        AdmittedConfiguration changed = ChangeConfiguration(original, changedField);
        EducationalTrainingSnapshot source = fixture.State.Snapshot;
        EducationalTrainingSnapshot mislabeled = EducationalTrainingSnapshot.CreateAuthenticated(
            fixture.Operation.Plan,
            fixture.Operation.Optimizer,
            source.Parameters,
            source.OptimizerState,
            source.InitializationRecord,
            changed.ConfigurationSha256,
            source.GenerationLedger,
            source.GenerationLedgerPayload,
            source.GenerationLedgerSha256,
            source.LastResetEvent,
            source.LastResetEventPayload,
            source.LastResetEventSha256
        );

        // When: diagnostics joins the actual complete ordered inventory, not just the source label
        DiagnosticException error = Assert.Throws<DiagnosticException>(() =>
            EducationalDiagnosticSnapshotFactory.Capture(changed, mislabeled)
        );

        // Then: missing parameters or incompatible native shapes cannot become diagnostic evidence
        Assert.Contains(diagnostic, error.Message, StringComparison.Ordinal);
        Assert.Same(source, fixture.State.Snapshot);
    }

    private static AdmittedConfiguration ChangeConfiguration(AdmittedConfiguration original, string field)
    {
        ModelConfiguration basis = original.ModelConfiguration;
        ModelConfiguration model = new(
            basis.InputWidth,
            basis.ModelWidth,
            basis.IntermediateWidth,
            field == "block_count" ? basis.BlockCount + 1 : basis.BlockCount,
            field == "output_width" ? basis.OutputWidth + 1 : basis.OutputWidth,
            basis.OutputBias,
            field == "rms_epsilon" ? basis.RmsEpsilon * 2 : basis.RmsEpsilon
        );
        OptimizerConfiguration optimizer =
            field == "optimizer"
                ? new(OptimizerVariant.AdamW32, 0.02, 0.9, 0.999, 1e-8, 0.1, new OptimizerVariantPayload())
                : original.OptimizerConfiguration!;
        WorkloadConfiguration workload =
            field == "batch"
                ? new(original.WorkloadConfiguration!.BatchSize + 1, LossIdentity.MeanSquaredError)
                : original.WorkloadConfiguration!;
        byte[] bytes = ConfigurationCodec.Serialize(
            new ConfigurationRecord(
                AdmittedConfiguration.ContractId,
                model,
                workload,
                optimizer,
                original.ExecutionConfiguration
            )
        );
        return AdmittedConfiguration.Admit(bytes, bytes.Length, ConfigurationCodec.ComputeSha256(bytes));
    }
}
