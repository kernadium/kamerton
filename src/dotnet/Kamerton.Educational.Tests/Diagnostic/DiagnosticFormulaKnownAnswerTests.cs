using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.Diagnostics;
using Kamerton.TestSupport.Diagnostic;
using Xunit;

namespace Kamerton.Educational.Tests.Diagnostic;

/// <summary>The shared fixed-bit formula known answers, run against the educational diagnostic registry.</summary>
public sealed class DiagnosticFormulaKnownAnswerTests : DiagnosticFormulaKnownAnswerSuite
{
    internal override IAdmittedConfiguration AdmitConfiguration(LossIdentity lossIdentity)
    {
        EngineNeutralExecutionConfiguration execution = new(
            "csharp_dotnet",
            "cpu_scalar",
            "managed",
            "diagnostic_formula_kat",
            "x86_64",
            "cpu",
            NumericDtype.Float32,
            NumericDtype.Float32,
            NumericDtype.Float32,
            NumericDtype.Float32,
            "none"
        );
        ConfigurationRecord record = new(
            AdmittedConfiguration.ContractId,
            DiagnosticKatSettings.Model(),
            new WorkloadConfiguration(3, lossIdentity),
            DiagnosticKatSettings.Optimizer(),
            execution
        );
        byte[] payload = ConfigurationCodec.Serialize(record);
        return AdmittedConfiguration.Admit(payload, payload.Length, ConfigurationCodec.ComputeSha256(payload));
    }

    internal override void AssertProvenance(DiagnosticInspection inspection, LossIdentity lossIdentity)
    {
        DiagnosticMetric absoluteMean = FirstWeightBlockMetric(inspection, "absolute_mean");
        DiagnosticMetric update = FirstWeightBlockMetric(inspection, "update_to_weight_ratio");
        DiagnosticMetric moments = FirstWeightBlockMetric(inspection, "moment_norms");
        DiagnosticMetric quantization = FirstWeightBlockMetric(inspection, "quantization_error");
        Assert.Equal(DiagnosticProvenanceClass.EngineSnapshot, absoluteMean.Provenance!.ProvenanceClass);
        Assert.Equal(new string('a', 64), absoluteMean.Provenance.IdentitySha256);
        Assert.Equal(DiagnosticProvenanceClass.OptimizerSnapshot, moments.Provenance!.ProvenanceClass);
        Assert.Equal(new string('b', 64), moments.Provenance.IdentitySha256);
        Assert.Equal(DiagnosticProvenanceClass.EngineAndOptimizerSnapshots, update.Provenance!.ProvenanceClass);
        Assert.Equal(inspection.SnapshotIdentitySha256, update.Provenance.IdentitySha256);
        Assert.Equal(DiagnosticProvenanceClass.EngineAndOptimizerSnapshots, quantization.Provenance!.ProvenanceClass);
        Assert.Equal(inspection.SnapshotIdentitySha256, quantization.Provenance.IdentitySha256);
    }

    private static DiagnosticMetric FirstWeightBlockMetric(DiagnosticInspection inspection, string fieldSuffix)
    {
        return DiagnosticFormulaKnownAnswerAssertions.Metric(
            inspection,
            DiagnosticFormulaKnownAnswerAssertions.FirstWeightBlock,
            fieldSuffix
        );
    }
}
