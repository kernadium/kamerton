using System;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.Diagnostics;
using Kamerton.Optimized.Configuration;
using Kamerton.Optimized.Tests.Kernels;
using Kamerton.TestSupport.Diagnostic;
using Xunit;

namespace Kamerton.Optimized.Tests.Diagnostic;

/// <summary>The shared fixed-bit formula known answers, run against the optimized diagnostic registry.</summary>
public sealed class DiagnosticFormulaKnownAnswerTests : DiagnosticFormulaKnownAnswerSuite
{
    internal override IAdmittedConfiguration AdmitConfiguration(LossIdentity lossIdentity)
    {
        ConfigurationRecord record = OptimizedKernelTestContext.CreateTrainingConfiguration(
            DiagnosticKatSettings.Model(),
            DiagnosticKatSettings.Optimizer(),
            new WorkloadConfiguration(3, lossIdentity)
        );
        byte[] payload = ConfigurationCodec.Serialize(record);
        return AdmittedConfiguration.Admit(payload, payload.Length, ConfigurationCodec.ComputeSha256(payload));
    }

    // Snapshot identities independently bind the authored current configuration and NUL-delimited domain.
    internal override void AssertProvenance(DiagnosticInspection inspection, LossIdentity lossIdentity)
    {
        string expectedSnapshotIdentitySha256 = lossIdentity switch
        {
            LossIdentity.MeanSquaredError => "006c1602de3182e1ecb607d3750dca61cdd4e1b28e1c046ce0178ce7bfa43395",
            LossIdentity.SoftmaxCrossEntropy => "15de86069a98934fbc325895e8498c5767c78d334f8814948efe9b273cd466ee",
            _ => throw new InvalidOperationException("Unexpected loss identity."),
        };
        Assert.Equal(expectedSnapshotIdentitySha256, inspection.SnapshotIdentitySha256);
        AssertObservedProvenance(inspection, expectedSnapshotIdentitySha256);
    }

    private static void AssertObservedProvenance(DiagnosticInspection inspection, string expectedSnapshotIdentitySha256)
    {
        foreach (DiagnosticMetric metric in inspection.Metrics)
        {
            if (metric.Disposition != DiagnosticEvidenceDisposition.Observed)
            {
                Assert.Null(metric.Provenance);
                continue;
            }

            DiagnosticProvenance provenance = Assert.IsType<DiagnosticProvenance>(metric.Provenance);
            DiagnosticProvenanceClass expectedClass = ExpectedProvenanceClass(metric.Field.FieldId.Value);
            Assert.Equal(expectedClass, metric.Field.ProvenanceClass);
            Assert.Equal(expectedClass, provenance.ProvenanceClass);
            string expectedIdentity = expectedClass switch
            {
                DiagnosticProvenanceClass.EngineSnapshot => new string('a', 64),
                DiagnosticProvenanceClass.OptimizerSnapshot => new string('b', 64),
                DiagnosticProvenanceClass.EngineAndOptimizerSnapshots => expectedSnapshotIdentitySha256,
                _ => throw new InvalidOperationException("Unexpected diagnostic provenance."),
            };
            Assert.Equal(expectedIdentity, provenance.IdentitySha256);
        }
    }

    private static DiagnosticProvenanceClass ExpectedProvenanceClass(string fieldId)
    {
        return fieldId switch
        {
            "diagnostics.raw.v1.per_neuron.activation_statistics"
            or "diagnostics.raw.v1.per_neuron.gradient_statistics"
            or "diagnostics.raw.v1.per_neuron.zero_fraction"
            or "diagnostics.raw.v1.per_neuron.near_zero_fraction"
            or "diagnostics.raw.v1.per_neuron.contribution_score"
            or "diagnostics.raw.v1.per_neuron.error_correlation_score"
            or "diagnostics.raw.v1.per_neuron.gate_open_rate"
            or "diagnostics.raw.v1.per_weight_block.absolute_mean"
            or "diagnostics.raw.v1.per_weight_block.absolute_max"
            or "diagnostics.raw.v1.per_layer.activation_norm"
            or "diagnostics.raw.v1.per_layer.gradient_norm"
            or "diagnostics.raw.v1.per_layer.weight_norm"
            or "diagnostics.raw.v1.per_layer.dead_neuron_count"
            or "diagnostics.raw.v1.per_layer.high_error_neuron_count"
            or "diagnostics.raw.v1.per_layer.saturation_count" => DiagnosticProvenanceClass.EngineSnapshot,
            "diagnostics.raw.v1.per_weight_block.moment_norms" => DiagnosticProvenanceClass.OptimizerSnapshot,
            "diagnostics.raw.v1.per_weight_block.update_to_weight_ratio"
            or "diagnostics.raw.v1.per_weight_block.quantization_error"
            or "diagnostics.raw.v1.per_layer.update_norm" => DiagnosticProvenanceClass.EngineAndOptimizerSnapshots,
            _ => throw new InvalidOperationException($"Unexpected diagnostic field identity '{fieldId}'."),
        };
    }
}
