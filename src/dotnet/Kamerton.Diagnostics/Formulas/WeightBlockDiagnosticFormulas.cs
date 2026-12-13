using System;
using System.Diagnostics.CodeAnalysis;
using Kamerton.Contracts.Configuration;
using Kamerton.Contracts.V1.Diagnostics;

namespace Kamerton.Diagnostics.Formulas;

/// <summary>Per-weight-block binary64 diagnostic formulas (magnitudes, update ratio, moment norms, q8 error).</summary>
internal static class WeightBlockDiagnosticFormulas
{
    internal static DiagnosticFormulaEvaluation Evaluate(DiagnosticFormulaRequest request)
    {
        string field = request.Field.FieldId.Value;
        return field switch
        {
            "diagnostics.raw.v1.per_weight_block.absolute_mean" => AbsoluteMean(request),
            "diagnostics.raw.v1.per_weight_block.absolute_max" => AbsoluteMaximum(request),
            "diagnostics.raw.v1.per_weight_block.update_to_weight_ratio" => UpdateToWeightRatio(request),
            "diagnostics.raw.v1.per_weight_block.moment_norms" => MomentNorms(request),
            "diagnostics.raw.v1.per_weight_block.quantization_error" => QuantizationError(request),
            _ => throw new DiagnosticException("Per-weight-block formula identity is outside the closed registry."),
        };
    }

    private static DiagnosticFormulaEvaluation AbsoluteMean(DiagnosticFormulaRequest request)
    {
        return TryGetParameterBlock(
            request,
            out DiagnosticNumericSeries? parameter,
            out DiagnosticNumericSeries? gradient,
            out int start,
            out int count,
            out DiagnosticUnavailableReasonCode reason
        )
            ? DiagnosticFormulaEngine.ObserveEngine(
                request,
                new DiagnosticRawNumbers(
                    request.Field,
                    [
                        DiagnosticRawValue.Finite(DiagnosticReductions.AbsoluteMean(parameter, start, count)),
                        DiagnosticRawValue.Finite(DiagnosticReductions.AbsoluteMean(gradient, start, count)),
                    ]
                )
            )
            : DiagnosticFormulaEvaluationFactory.NoEvidence(request, reason);
    }

    private static DiagnosticFormulaEvaluation AbsoluteMaximum(DiagnosticFormulaRequest request)
    {
        return TryGetParameterBlock(
            request,
            out DiagnosticNumericSeries? parameter,
            out DiagnosticNumericSeries? gradient,
            out int start,
            out int count,
            out DiagnosticUnavailableReasonCode reason
        )
            ? DiagnosticFormulaEngine.ObserveEngine(
                request,
                new DiagnosticRawNumbers(
                    request.Field,
                    [
                        DiagnosticRawValue.Finite(DiagnosticReductions.AbsoluteMaximum(parameter, start, count)),
                        DiagnosticRawValue.Finite(DiagnosticReductions.AbsoluteMaximum(gradient, start, count)),
                    ]
                )
            )
            : DiagnosticFormulaEvaluationFactory.NoEvidence(request, reason);
    }

    // Ratio: mean(|delta|) / (mean(|w|) + 1e-12).
    private static DiagnosticFormulaEvaluation UpdateToWeightRatio(DiagnosticFormulaRequest request)
    {
        if (
            !request.EngineSnapshot.TryGetParameter(
                request.SubjectId.PrimaryOrdinal,
                out DiagnosticNumericSeries? parameter
            ) || parameter is null
        )
        {
            return DiagnosticFormulaEvaluationFactory.NoEvidence(
                request,
                DiagnosticUnavailableReasonCode.ParameterSourceUnavailable
            );
        }

        WeightBlockUpdateHypothesis.RequireParameterExtent(request, request.SubjectId.PrimaryOrdinal, parameter);
        (int start, int count) = BlockRange(request);
        if (
            !WeightBlockUpdateHypothesis.TryCreateBlock(
                request,
                request.SubjectId.PrimaryOrdinal,
                start,
                count,
                out DiagnosticUpdateBlock? hypothesis
            )
        )
        {
            return DiagnosticFormulaEvaluationFactory.NoEvidence(
                request,
                DiagnosticUnavailableReasonCode.UpdateSourceUnavailable
            );
        }

        double weightAbsoluteMean = DiagnosticReductions.AbsoluteMean(parameter, start, count);
        double updateAbsoluteMean = DiagnosticReductions.AbsoluteMean(hypothesis.Updates, 0, count);
        double ratio = updateAbsoluteMean / (weightAbsoluteMean + DiagnosticReductions.WeightRatioEpsilon);
        return DiagnosticFormulaEngine.ObserveEngineAndOptimizer(
            request,
            new DiagnosticRawNumbers(
                request.Field,
                [DiagnosticRawValue.Finite(updateAbsoluteMean), DiagnosticRawValue.Finite(ratio)]
            )
        );
    }

    private static DiagnosticFormulaEvaluation MomentNorms(DiagnosticFormulaRequest request)
    {
        if (
            !WeightBlockUpdateHypothesis.TryGetOptimizerState(
                request,
                request.SubjectId.PrimaryOrdinal,
                out DiagnosticOptimizerParameterSnapshot? optimizerState
            )
        )
        {
            return DiagnosticFormulaEvaluationFactory.NoEvidence(
                request,
                DiagnosticUnavailableReasonCode.OptimizerMomentSourceUnavailable
            );
        }

        (int start, int count) = BlockRange(request);
        return DiagnosticFormulaEngine.ObserveOptimizer(
            request,
            new DiagnosticRawNumbers(
                request.Field,
                [
                    DiagnosticRawValue.Finite(DiagnosticReductions.L2Norm(optimizerState.FirstMoment, start, count)),
                    DiagnosticRawValue.Finite(DiagnosticReductions.L2Norm(optimizerState.SecondMoment, start, count)),
                ]
            )
        );
    }

    // Normalized q8 round-trip error: (mean_i |q_deq(m_i) - m_i|) / (scale + 1e-12) over next first moments.
    private static DiagnosticFormulaEvaluation QuantizationError(DiagnosticFormulaRequest request)
    {
        if (
            !WeightBlockUpdateHypothesis.TryGetOptimizerState(
                request,
                request.SubjectId.PrimaryOrdinal,
                out DiagnosticOptimizerParameterSnapshot? optimizerState
            )
            || !optimizerState.UsesBlockwiseQ8
            || request.OptimizerSnapshot is null
            || !request.OptimizerSnapshot.TryGetFirstMomentCodebook(out DiagnosticNumericSeries? codebook)
            || codebook is null
        )
        {
            return DiagnosticFormulaEvaluationFactory.NoEvidence(
                request,
                DiagnosticUnavailableReasonCode.QuantizationSourceUnavailable
            );
        }

        if (codebook.Count != 256)
        {
            throw new DiagnosticException("Diagnostic q8 codebook must contain one value per unsigned-byte code.");
        }

        (int start, int count) = BlockRange(request);
        if (
            !WeightBlockUpdateHypothesis.TryCreateBlock(
                request,
                request.SubjectId.PrimaryOrdinal,
                start,
                count,
                out DiagnosticUpdateBlock? hypothesis
            )
        )
        {
            return DiagnosticFormulaEvaluationFactory.NoEvidence(
                request,
                DiagnosticUnavailableReasonCode.QuantizationSourceUnavailable
            );
        }

        double normalizedError = NormalizedRoundTripError(hypothesis.NextFirstMoments, 0, count, codebook);
        return DiagnosticFormulaEngine.ObserveEngineAndOptimizer(
            request,
            new DiagnosticRawNumbers(request.Field, [DiagnosticRawValue.Finite(normalizedError)])
        );
    }

    private static double NormalizedRoundTripError(
        DiagnosticNumericSeries nextFirstMoments,
        int start,
        int count,
        DiagnosticNumericSeries codebook
    )
    {
        float[] logicalBlock = new float[count];
        float scale = 0.0F;
        for (int blockOffset = 0; blockOffset < count; blockOffset++)
        {
            float value = checked((float)nextFirstMoments[start + blockOffset]);
            if (!float.IsFinite(value))
            {
                throw new DiagnosticException("Diagnostic q8 candidate does not materialize as finite binary32.");
            }

            logicalBlock[blockOffset] = value;
            scale = Math.Max(scale, MathF.Abs(value));
        }

        if (scale == 0.0F)
        {
            return 0.0;
        }

        double absoluteErrorSum = 0.0;
        for (int blockOffset = 0; blockOffset < logicalBlock.Length; blockOffset++)
        {
            float normalized = logicalBlock[blockOffset] / scale;
            int nearestCode = NearestCode(normalized, codebook);
            float roundTrip = scale * (float)codebook[nearestCode];
            absoluteErrorSum += Math.Abs((double)roundTrip - logicalBlock[blockOffset]);
        }

        return absoluteErrorSum / count / (scale + DiagnosticReductions.WeightRatioEpsilon);
    }

    private static int NearestCode(float normalized, DiagnosticNumericSeries codebook)
    {
        int nearestCode = 0;
        double nearestDistance = Math.Abs(codebook[0] - normalized);
        for (int code = 1; code < codebook.Count; code++)
        {
            double distance = Math.Abs(codebook[code] - normalized);
            if (distance < nearestDistance)
            {
                nearestCode = code;
                nearestDistance = distance;
            }
        }

        return nearestCode;
    }

    private static bool TryGetParameterBlock(
        DiagnosticFormulaRequest request,
        [NotNullWhen(true)] out DiagnosticNumericSeries? parameter,
        [NotNullWhen(true)] out DiagnosticNumericSeries? gradient,
        out int start,
        out int count,
        out DiagnosticUnavailableReasonCode reason
    )
    {
        (start, count) = BlockRange(request);
        gradient = null;
        if (
            !request.EngineSnapshot.TryGetParameter(request.SubjectId.PrimaryOrdinal, out parameter)
            || parameter is null
        )
        {
            reason = DiagnosticUnavailableReasonCode.ParameterSourceUnavailable;
            return false;
        }

        WeightBlockUpdateHypothesis.RequireParameterExtent(request, request.SubjectId.PrimaryOrdinal, parameter);
        if (
            !request.EngineSnapshot.TryGetParameterGradient(request.SubjectId.PrimaryOrdinal, out gradient)
            || gradient is null
        )
        {
            reason = DiagnosticUnavailableReasonCode.GradientSourceUnavailable;
            return false;
        }

        WeightBlockUpdateHypothesis.RequireParameterExtent(request, request.SubjectId.PrimaryOrdinal, gradient);
        reason = default;
        return true;
    }

    private static WeightBlockRange BlockRange(DiagnosticFormulaRequest request)
    {
        ParameterShapeDescriptor descriptor = request.ParameterPlan[request.SubjectId.PrimaryOrdinal];
        return DiagnosticSubjectRegistry.GetWeightBlockRange(descriptor, request.SubjectId.MemberOrdinal!.Value);
    }
}
