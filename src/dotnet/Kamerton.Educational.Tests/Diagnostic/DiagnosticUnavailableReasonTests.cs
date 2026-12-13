using System;
using System.Diagnostics.CodeAnalysis;
using System.Linq;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.Diagnostics;
using Kamerton.Diagnostics;
using Kamerton.Educational.Runner.Diagnostic;
using Kamerton.Educational.Runner.Training;
using Kamerton.Educational.Tests.Neurons.ResetOperations;
using Xunit;

namespace Kamerton.Educational.Tests.Diagnostic;

/// <summary>Verifies mandatory structured not-available evidence for loaded optimizer state.</summary>
public sealed class DiagnosticUnavailableReasonTests
{
    /// <summary>Proves q8 checkpoints never manufacture a zero quantization error.</summary>
    [Fact]
    public void ShouldReportTypedUnavailableReasonWhenLoadedQ8StateHasNoCandidateObservation()
    {
        // Given: An authenticated loaded q8 optimizer state without transient update candidates.
        NeuronResetOperationFixture fixture = NeuronResetOperationTestData.Create(
            OptimizerVariant.HybridBlockwiseAdamW8Bit,
            modelDim: 64,
            intermediateDim: 64,
            coordinates: [new NeuronCoordinate(0, 1)],
            seedPriorFirstGeneration: false
        );
        EducationalTrainingState state = DiagnosticOperationTestData.State(fixture);

        // When: The complete diagnostic registry is inspected from retained state only.
        DiagnosticInspection inspection = DiagnosticInspectionOperation.Inspect(
            EducationalDiagnosticSnapshotFactory.Capture(fixture.Configuration, state.Snapshot)
        );

        // Then: Every quantization cell is structured not_available with the mandated code.
        DiagnosticMetric[] quantization =
        [
            .. inspection.Metrics.Where(metric =>
                metric.Field.FieldId.Value.EndsWith(".quantization_error", StringComparison.Ordinal)
            ),
        ];
        Assert.NotEmpty(quantization);
        Assert.All(quantization, metric =>
        {
            Assert.Equal(DiagnosticEvidenceDisposition.NoEvidence, metric.Disposition);
            Assert.Null(metric.RawNumbers);
            Assert.Null(metric.Provenance);
            Assert.Equal("quantization_source_unavailable", metric.UnavailableReason!.ReasonCode);
            Assert.NotEmpty(metric.UnavailableReason.Message);
        });
    }

    /// <summary>Proves weight-block checks only refuse non-finite t+1 updates in the queried block.</summary>
    [Theory]
    [InlineData("diagnostics.raw.v1.per_weight_block.update_to_weight_ratio", Label = "update-to-weight-ratio")]
    [InlineData("diagnostics.raw.v1.per_weight_block.quantization_error", Label = "quantization-error")]
    public void ShouldRefuseOverflowedUpdateHypothesisOnlyWhenQueriedWeightBlockOverflows(string fieldId)
    {
        // Given: A multi-block parameter whose second block (index 256) overflows its t+1 update hypothesis.
        NeuronResetOperationFixture fixture = NeuronResetOperationTestData.Create(
            OptimizerVariant.HybridBlockwiseAdamW8Bit,
            modelDim: 64,
            intermediateDim: 64,
            coordinates: [new NeuronCoordinate(0, 1)],
            seedPriorFirstGeneration: false
        );
        EducationalTrainingSnapshot snapshot = DiagnosticOperationTestData.State(fixture).Snapshot;
        DiagnosticInspectionRequest captured = EducationalDiagnosticSnapshotFactory.Capture(
            fixture.Configuration,
            snapshot
        );
        IReadOnlyDiagnosticEngineSnapshot engineWithOverflow = new EngineSnapshotWithSecondBlockOverflow(
            captured.EngineSnapshot,
            checked((int)fixture.Plan[0].Shape.ElementCount)
        );
        IReadOnlyDiagnosticOptimizerSnapshot optimizerWithOverflow = new OptimizerSnapshotWithSecondBlockOverflow(
            captured.OptimizerSnapshot!
        );
        DiagnosticFieldDefinition field = Assert.Single(DiagnosticFieldRegistry.All, row =>
            string.Equals(row.FieldId.Value, fieldId, StringComparison.Ordinal)
        );
        DiagnosticFormulaRequest firstBlock = new(
            fixture.Configuration,
            fixture.Plan,
            new string('a', 64),
            engineWithOverflow,
            optimizerWithOverflow,
            new DiagnosticSubjectId(DiagnosticLevel.PerWeightBlock, 0, 0),
            field
        );
        DiagnosticFormulaRequest secondBlock = firstBlock with
        {
            SubjectId = new DiagnosticSubjectId(DiagnosticLevel.PerWeightBlock, 0, 1),
        };

        // When: The valid first block and overflowing second block are evaluated independently.
        DiagnosticFormulaEvaluation observed = WeightBlockDiagnosticFormulas.Evaluate(firstBlock);
        DiagnosticException error = Assert.Throws<DiagnosticException>(() =>
            WeightBlockDiagnosticFormulas.Evaluate(secondBlock)
        );

        // Then: The valid queried block succeeds while the overflowing queried block refuses.
        Assert.Equal(DiagnosticEvidenceDisposition.Observed, observed.Disposition);
        Assert.Contains("must be finite", error.Message, StringComparison.Ordinal);
    }

    private sealed class EngineSnapshotWithSecondBlockOverflow(
        IReadOnlyDiagnosticEngineSnapshot inner,
        int parameterZeroCount
    ) : IReadOnlyDiagnosticEngineSnapshot
    {
        private readonly DiagnosticNumericSeries overflowGradient = CreateSecondBlockMax(parameterZeroCount);

        public string ConfigurationSha256 => inner.ConfigurationSha256;
        public string ParameterGenerationId => inner.ParameterGenerationId;
        public string SnapshotIdentitySha256 => inner.SnapshotIdentitySha256;

        public bool TryGetLayerSignal(
            int layerOrdinal,
            DiagnosticLayerSignal signal,
            [NotNullWhen(true)] out DiagnosticNumericMatrix? values
        ) => inner.TryGetLayerSignal(layerOrdinal, signal, out values);

        public bool TryGetNeuronSignal(
            int blockNumber,
            DiagnosticNeuronSignal signal,
            [NotNullWhen(true)] out DiagnosticNumericMatrix? values
        ) => inner.TryGetNeuronSignal(blockNumber, signal, out values);

        public bool TryGetParameter(int parameterIndex, [NotNullWhen(true)] out DiagnosticNumericSeries? values) =>
            inner.TryGetParameter(parameterIndex, out values);

        public bool TryGetParameterGradient(int parameterIndex, [NotNullWhen(true)] out DiagnosticNumericSeries? values)
        {
            if (parameterIndex == 0)
            {
                values = overflowGradient;
                return true;
            }

            return inner.TryGetParameterGradient(parameterIndex, out values);
        }

        public bool TryGetPerSampleLosses([NotNullWhen(true)] out DiagnosticNumericSeries? values) =>
            inner.TryGetPerSampleLosses(out values);

        private static DiagnosticNumericSeries CreateSecondBlockMax(int elementCount)
        {
            double[] values = new double[elementCount];
            values[256] = double.MaxValue;
            return new DiagnosticNumericSeries(values);
        }
    }

    private sealed class OptimizerSnapshotWithSecondBlockOverflow(IReadOnlyDiagnosticOptimizerSnapshot inner)
        : IReadOnlyDiagnosticOptimizerSnapshot
    {
        public string ConfigurationSha256 => inner.ConfigurationSha256;
        public string OptimizerVariantId => inner.OptimizerVariantId;
        public string ParameterGenerationId => inner.ParameterGenerationId;
        public string SnapshotIdentitySha256 => inner.SnapshotIdentitySha256;

        public bool TryGetFirstMomentCodebook([NotNullWhen(true)] out DiagnosticNumericSeries? values) =>
            inner.TryGetFirstMomentCodebook(out values);

        public bool TryGetParameterState(
            int parameterIndex,
            [NotNullWhen(true)] out DiagnosticOptimizerParameterSnapshot? values
        )
        {
            if (!inner.TryGetParameterState(parameterIndex, out DiagnosticOptimizerParameterSnapshot? original))
            {
                values = null;
                return false;
            }

            if (parameterIndex != 0)
            {
                values = original;
                return true;
            }

            double[] firstMoment = [.. original.FirstMoment.Values];
            firstMoment[256] = double.MaxValue;
            values = new DiagnosticOptimizerParameterSnapshot(
                new DiagnosticNumericSeries(firstMoment),
                original.SecondMoment,
                original.FirstBetaProduct,
                original.SecondBetaProduct,
                original.UsesBlockwiseQ8
            );
            return true;
        }
    }
}
