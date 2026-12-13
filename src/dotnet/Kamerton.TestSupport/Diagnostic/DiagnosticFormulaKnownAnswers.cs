using System;
using System.Globalization;
using System.Linq;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.Diagnostics;
using Kamerton.Diagnostics;
using Xunit;

namespace Kamerton.TestSupport.Diagnostic;

/// <summary>
/// The fixed-bit formula known answers over both loss identities, written once as a test class: each engine's subclass
/// supplies its admitted configuration and its own provenance check.
/// </summary>
public abstract class DiagnosticFormulaKnownAnswerSuite
{
    /// <summary>Admits the engine's configuration for the known-answer model and selected loss identity.</summary>
    internal abstract IAdmittedConfiguration AdmitConfiguration(LossIdentity lossIdentity);

    /// <summary>Asserts the engine's provenance claims on an inspection over the frozen snapshots.</summary>
    internal abstract void AssertProvenance(DiagnosticInspection inspection, LossIdentity lossIdentity);

    /// <summary>Proves strict epsilon boundaries across single-column and interleaved row-major layouts.</summary>
    [Theory]
    [InlineData(1, 0, new double[] { 0.0, 5.0E-9, 1.0E-8, 5.0E-5, 1.0E-4 }, Label = "single-column-boundary")]
    [InlineData(
        2,
        1,
        new double[] { 9.0, 0.0, 9.0, 5.0E-9, 9.0, 1.0E-8, 9.0, 5.0E-5, 9.0, 1.0E-4 },
        Label = "interleaved-column-boundary"
    )]
    public void ShouldRetainExactStrictThresholdsWhenBoundaryValuesAreInspected(
        int columnCount,
        int columnIndex,
        double[] values
    )
    {
        // Given: Values immediately below, exactly at, and above both strict thresholds.
        DiagnosticNumericMatrix boundary = new(5, columnCount, values);

        // When: Strict zero and near-zero fractions are reduced in declared order.
        double zeroFraction = DiagnosticReductions.StrictAbsoluteFraction(
            boundary,
            columnIndex,
            DiagnosticReductions.ZeroAbsolute
        );
        double nearZeroFraction = DiagnosticReductions.StrictAbsoluteFraction(
            boundary,
            columnIndex,
            DiagnosticReductions.NearZeroAbsolute
        );

        // Then: Exact boundaries remain excluded and every frozen threshold is unchanged.
        DiagnosticFormulaKnownAnswerAssertions.AssertStrictBoundaryFractions(zeroFraction, nearZeroFraction);
        DiagnosticFormulaKnownAnswerAssertions.AssertFrozenThresholds(
            DiagnosticReductions.ZeroAbsolute,
            DiagnosticReductions.NearZeroAbsolute,
            DiagnosticReductions.DeadZeroFraction,
            DiagnosticReductions.HighErrorCorrelation,
            DiagnosticReductions.SaturatedOpenMean,
            DiagnosticReductions.SaturatedClosedMean
        );
    }

    /// <summary>Proves formulas and arithmetic order for both loss identities.</summary>
    [Theory]
    [InlineData(LossIdentity.MeanSquaredError, "3FE924924924924A", 1UL, Label = "mean-squared-error")]
    [InlineData(LossIdentity.SoftmaxCrossEntropy, "3FC2492492492493", 0UL, Label = "softmax-cross-entropy")]
    public void ShouldMatchIndependentFixedBitAnswersWhenEveryFormulaFamilyIsInspected(
        LossIdentity lossIdentity,
        string expectedCorrelationBits,
        ulong expectedHighErrorCount
    )
    {
        // Given: A 2-wide, one-block model over 2048 inputs and a batch of three, with hand-derived sparse parameter,
        // gradient, moment and activation values, under the loss identity of the row.
        // When: The one shared call below has the diagnostic inspection evaluate the frozen snapshots.
        // Then: The same call compares every formula family with independent fixed bits, then runs this engine's
        // provenance check.
        DiagnosticFormulaKnownAnswerAssertions.AssertFormulaAnswers(
            Inspect,
            AssertProvenance,
            lossIdentity,
            expectedCorrelationBits,
            expectedHighErrorCount
        );
    }

    private DiagnosticInspection Inspect(LossIdentity lossIdentity)
    {
        IAdmittedConfiguration configuration = AdmitConfiguration(lossIdentity);
        ParameterShapePlan plan = ParameterShapePlan.Create(configuration.ModelConfiguration);
        DiagnosticInspectionRequest request = new(
            configuration,
            DiagnosticKatEngineSnapshot.Create(configuration.ConfigurationSha256, plan, lossIdentity),
            DiagnosticKatOptimizerSnapshot.Create(configuration.ConfigurationSha256, plan)
        );
        return DiagnosticInspectionOperation.Inspect(request);
    }
}

/// <summary>
/// Fixed-bit independent known answers for every inspection formula family, written once: each engine's test calls
/// them with the inspection its own registry produced.
/// </summary>
internal static class DiagnosticFormulaKnownAnswerAssertions
{
    /// <summary>The first per-weight-block subject of the frozen model.</summary>
    internal static DiagnosticSubjectId FirstWeightBlock { get; } = new(DiagnosticLevel.PerWeightBlock, 0, 0);

    /// <summary>
    /// Inspects the frozen snapshots with the engine's registry, asserts every formula family against the fixed bits,
    /// then runs the engine's own provenance check on the same inspection.
    /// </summary>
    internal static void AssertFormulaAnswers(
        Func<LossIdentity, DiagnosticInspection> inspect,
        Action<DiagnosticInspection, LossIdentity> assertProvenance,
        LossIdentity lossIdentity,
        string expectedCorrelationBits,
        ulong expectedHighErrorCount
    )
    {
        DiagnosticSubjectId firstNeuron = new(DiagnosticLevel.PerNeuron, 0, 0);
        DiagnosticSubjectId secondNeuron = new(DiagnosticLevel.PerNeuron, 0, 1);
        DiagnosticSubjectId block = new(DiagnosticLevel.PerLayer, 0, null);
        DiagnosticSubjectId final = new(DiagnosticLevel.PerLayer, 1, null);
        DiagnosticInspection inspection = inspect(lossIdentity);
        AssertNeuronMetrics(inspection, firstNeuron, secondNeuron, expectedCorrelationBits);
        AssertWeightBlockMetrics(inspection, FirstWeightBlock);
        AssertLayerMetrics(inspection, block, final, expectedHighErrorCount);
        assertProvenance(inspection, lossIdentity);
    }

    /// <summary>Asserts the strict zero and near-zero fractions both engines reduce the boundary values to.</summary>
    internal static void AssertStrictBoundaryFractions(double zeroFraction, double nearZeroFraction)
    {
        Assert.Equal(Hex("3FD999999999999A"), zeroFraction);
        Assert.Equal(Hex("3FE999999999999A"), nearZeroFraction);
    }

    /// <summary>Asserts the frozen thresholds an engine's reductions use.</summary>
    internal static void AssertFrozenThresholds(
        double zeroAbsolute,
        double nearZeroAbsolute,
        double deadZeroFraction,
        double highErrorCorrelation,
        double saturatedOpenMean,
        double saturatedClosedMean
    )
    {
        Assert.Equal(1.0E-8, zeroAbsolute);
        Assert.Equal(1.0E-4, nearZeroAbsolute);
        Assert.Equal(0.99, deadZeroFraction);
        Assert.Equal(0.5, highErrorCorrelation);
        Assert.Equal(0.99, saturatedOpenMean);
        Assert.Equal(0.01, saturatedClosedMean);
    }

    private static void AssertNeuronMetrics(
        DiagnosticInspection inspection,
        DiagnosticSubjectId firstNeuron,
        DiagnosticSubjectId secondNeuron,
        string expectedCorrelationBits
    )
    {
        AssertNumberBits(
            Metric(inspection, firstNeuron, "activation_statistics"),
            "3FF5555555555555",
            "3FF3F49C0B9AD4DC",
            "0000000000000000",
            "4008000000000000"
        );
        AssertNumberBits(
            Metric(inspection, firstNeuron, "gradient_statistics"),
            "3FD5555555555555",
            "3FFB31DC7EC2EA9E",
            "4008000000000000"
        );
        AssertNumberBits(Metric(inspection, firstNeuron, "zero_fraction"), "3FD5555555555555");
        AssertNumberBits(Metric(inspection, firstNeuron, "near_zero_fraction"), "3FD5555555555555");
        AssertNumberBits(Metric(inspection, firstNeuron, "contribution_score"), "401AAAAAAAAAAAAA");
        AssertNumberBits(Metric(inspection, firstNeuron, "error_correlation_score"), expectedCorrelationBits);
        AssertNumberBits(Metric(inspection, firstNeuron, "gate_open_rate"), "3FF0000000000000", "3FEFFFA0CB346F89");
        AssertNumberBits(Metric(inspection, secondNeuron, "gate_open_rate"), "0000000000000000", "3F07CD32E41DD960");
        AssertNumberBits(Metric(inspection, secondNeuron, "error_correlation_score"), "0000000000000000");
    }

    private static void AssertWeightBlockMetrics(DiagnosticInspection inspection, DiagnosticSubjectId firstWeightBlock)
    {
        AssertNumberBits(Metric(inspection, firstWeightBlock, "absolute_mean"), "3F9C000000000000", "3F90000000000000");
        AssertNumberBits(Metric(inspection, firstWeightBlock, "absolute_max"), "4010000000000000", "4008000000000000");
        AssertNumberBits(
            Metric(inspection, firstWeightBlock, "update_to_weight_ratio"),
            "3F64000000000000",
            "3FB6DB6DB6D7D69D"
        );
        AssertNumberBits(Metric(inspection, firstWeightBlock, "moment_norms"), "4008000000000000", "4010000000000000");
        AssertNumberBits(Metric(inspection, firstWeightBlock, "quantization_error"), "3F01111555554F14");
    }

    private static void AssertLayerMetrics(
        DiagnosticInspection inspection,
        DiagnosticSubjectId block,
        DiagnosticSubjectId final,
        ulong expectedHighErrorCount
    )
    {
        AssertNumberBits(Metric(inspection, block, "activation_norm"), "4000547666079BA7");
        AssertNumberBits(Metric(inspection, block, "gradient_norm"), "4010547666079BA7");
        AssertNumberBits(Metric(inspection, block, "weight_norm"), "401C48C6001F0AC0");
        AssertNumberBits(Metric(inspection, block, "update_norm"), "3FD0000000000000");
        AssertCount(Metric(inspection, block, "dead_neuron_count"), 1);
        AssertCount(Metric(inspection, block, "high_error_neuron_count"), expectedHighErrorCount);
        AssertCount(Metric(inspection, block, "saturation_count"), 2);
        AssertNumberBits(Metric(inspection, final, "activation_norm"), "3FF0000000000000");
        AssertNumberBits(Metric(inspection, final, "gradient_norm"), "4000000000000000");
        AssertNumberBits(Metric(inspection, final, "weight_norm"), "4001E3779B97F4A8");
        AssertNumberBits(Metric(inspection, final, "update_norm"), "3FD0000000000000");
        AssertCount(Metric(inspection, final, "dead_neuron_count"), 0);
        AssertCount(Metric(inspection, final, "high_error_neuron_count"), 0);
        AssertCount(Metric(inspection, final, "saturation_count"), 0);
    }

    internal static DiagnosticMetric Metric(
        DiagnosticInspection inspection,
        DiagnosticSubjectId subject,
        string fieldSuffix
    )
    {
        return Assert.Single(inspection.Metrics, metric =>
            metric.SubjectId == subject
            && metric.Field.FieldId.Value.EndsWith("." + fieldSuffix, StringComparison.Ordinal)
        );
    }

    private static void AssertNumberBits(DiagnosticMetric metric, params string[] expectedBits)
    {
        Assert.Equal(DiagnosticEvidenceDisposition.Observed, metric.Disposition);
        Assert.Null(metric.UnavailableReason);
        DiagnosticRawNumbers actual = Assert.IsType<DiagnosticRawNumbers>(metric.RawNumbers);
        Assert.Equal(expectedBits.Length, actual.Values.Count);
        Assert.Equal(
            expectedBits.Select(ParseBits),
            actual.Values.Select(value =>
            {
                Assert.Equal(DiagnosticNumericKind.FiniteNumber, value.NumericKind);
                return BitConverter.DoubleToUInt64Bits(value.Number);
            })
        );
    }

    private static void AssertCount(DiagnosticMetric metric, ulong expected)
    {
        Assert.Equal(DiagnosticEvidenceDisposition.Observed, metric.Disposition);
        DiagnosticRawValue value = Assert.Single(metric.RawNumbers!.Values);
        Assert.Equal(DiagnosticNumericKind.UnsignedCount, value.NumericKind);
        Assert.Equal(expected, value.Count);
    }

    private static double Hex(string bits)
    {
        return BitConverter.UInt64BitsToDouble(ParseBits(bits));
    }

    private static ulong ParseBits(string bits)
    {
        return ulong.Parse(bits, NumberStyles.AllowHexSpecifier, CultureInfo.InvariantCulture);
    }
}
