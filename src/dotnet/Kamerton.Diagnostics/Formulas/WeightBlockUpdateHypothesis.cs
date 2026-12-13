using System;
using System.Diagnostics.CodeAnalysis;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.Diagnostics;

namespace Kamerton.Diagnostics.Formulas;

/// <summary>Hypothetical AdamW updates and next first moments for one diagnostic weight block.</summary>
internal sealed record DiagnosticUpdateBlock(DiagnosticNumericSeries Updates, DiagnosticNumericSeries NextFirstMoments);

/// <summary>Evaluates hypothetical t+1 AdamW updates over diagnostic snapshots without mutating state.</summary>
internal static class WeightBlockUpdateHypothesis
{
    internal static bool TryCreateBlock(
        DiagnosticFormulaRequest request,
        int parameterIndex,
        int start,
        int count,
        [NotNullWhen(true)] out DiagnosticUpdateBlock? hypothesis
    )
    {
        hypothesis = null;
        if (
            !TryGetValidatedInputs(
                request,
                parameterIndex,
                out OptimizerConfiguration? optimizerConfiguration,
                out DiagnosticNumericSeries? gradient,
                out DiagnosticOptimizerParameterSnapshot? optimizerState
            )
        )
        {
            return false;
        }

        RequireRange(gradient.Count, start, count);
        DiagnosticUpdateLaw updateLaw = DiagnosticUpdateLaw.Create(optimizerConfiguration);
        double[] updates = new double[count];
        double[] nextFirstMoments = new double[count];
        for (int blockOffset = 0; blockOffset < count; blockOffset++)
        {
            int elementIndex = start + blockOffset;
            EvaluateElement(updateLaw, gradient, optimizerState, elementIndex, out double update, out double nextFirst);
            updates[blockOffset] = update;
            nextFirstMoments[blockOffset] = nextFirst;
        }

        hypothesis = new DiagnosticUpdateBlock(
            new DiagnosticNumericSeries(updates),
            new DiagnosticNumericSeries(nextFirstMoments)
        );
        return true;
    }

    internal static bool TrySumUpdateSquares(DiagnosticFormulaRequest request, int parameterIndex, out double squareSum)
    {
        squareSum = 0.0;
        if (
            !TryGetValidatedInputs(
                request,
                parameterIndex,
                out OptimizerConfiguration? optimizerConfiguration,
                out DiagnosticNumericSeries? gradient,
                out DiagnosticOptimizerParameterSnapshot? optimizerState
            )
        )
        {
            return false;
        }

        DiagnosticUpdateLaw updateLaw = DiagnosticUpdateLaw.Create(optimizerConfiguration);
        for (int elementIndex = 0; elementIndex < gradient.Count; elementIndex++)
        {
            EvaluateElement(updateLaw, gradient, optimizerState, elementIndex, out double update, out _);
            squareSum += update * update;
        }

        return true;
    }

    internal static bool TryGetOptimizerState(
        DiagnosticFormulaRequest request,
        int parameterIndex,
        [NotNullWhen(true)] out DiagnosticOptimizerParameterSnapshot? optimizerState
    )
    {
        optimizerState = null;
        if (
            request.OptimizerSnapshot is null
            || !request.OptimizerSnapshot.TryGetParameterState(parameterIndex, out optimizerState)
            || optimizerState is null
        )
        {
            return false;
        }

        RequireOptimizerExtents(request, parameterIndex, optimizerState);
        return true;
    }

    internal static void RequireParameterExtent(
        DiagnosticFormulaRequest request,
        int parameterIndex,
        DiagnosticNumericSeries values
    )
    {
        int expectedCount = checked((int)request.ParameterPlan[parameterIndex].Shape.ElementCount);
        if (values.Count != expectedCount)
        {
            throw new DiagnosticException("Diagnostic parameter evidence disagrees with its graph shape.");
        }
    }

    private static bool TryGetValidatedInputs(
        DiagnosticFormulaRequest request,
        int parameterIndex,
        [NotNullWhen(true)] out OptimizerConfiguration? optimizerConfiguration,
        [NotNullWhen(true)] out DiagnosticNumericSeries? gradient,
        [NotNullWhen(true)] out DiagnosticOptimizerParameterSnapshot? optimizerState
    )
    {
        optimizerConfiguration = request.Configuration.OptimizerConfiguration;
        gradient = null;
        optimizerState = null;
        if (
            optimizerConfiguration is null
            || request.OptimizerSnapshot is null
            || !request.EngineSnapshot.TryGetParameterGradient(parameterIndex, out gradient)
            || gradient is null
            || !request.OptimizerSnapshot.TryGetParameterState(parameterIndex, out optimizerState)
            || optimizerState is null
        )
        {
            return false;
        }

        RequireParameterExtent(request, parameterIndex, gradient);
        RequireOptimizerExtents(request, parameterIndex, optimizerState);
        return true;
    }

    private static void RequireOptimizerExtents(
        DiagnosticFormulaRequest request,
        int parameterIndex,
        DiagnosticOptimizerParameterSnapshot optimizerState
    )
    {
        RequireParameterExtent(request, parameterIndex, optimizerState.FirstMoment);
        RequireParameterExtent(request, parameterIndex, optimizerState.SecondMoment);
        RequireParameterExtent(request, parameterIndex, optimizerState.FirstBetaProduct);
        RequireParameterExtent(request, parameterIndex, optimizerState.SecondBetaProduct);
    }

    // AdamW t+1 hypothesis:
    //   m_{t+1} = beta1 * m_t + (1 - beta1) * g
    //   v_{t+1} = beta2 * v_t + (1 - beta2) * g^2
    //   delta   = lr * (m_{t+1} / (1 - beta1^{t+1})) / (sqrt(v_{t+1} / (1 - beta2^{t+1})) + eps)
    private static void EvaluateElement(
        DiagnosticUpdateLaw updateLaw,
        DiagnosticNumericSeries gradient,
        DiagnosticOptimizerParameterSnapshot optimizerState,
        int elementIndex,
        out double update,
        out double nextFirst
    )
    {
        double gradientValue = gradient[elementIndex];
        nextFirst =
            (updateLaw.BetaOne * optimizerState.FirstMoment[elementIndex])
            + (updateLaw.OneMinusBetaOne * gradientValue);
        double nextSecond =
            (updateLaw.BetaTwo * optimizerState.SecondMoment[elementIndex])
            + (updateLaw.OneMinusBetaTwo * gradientValue * gradientValue);
        double nextFirstBetaProduct = optimizerState.FirstBetaProduct[elementIndex] * updateLaw.BetaOne;
        double nextSecondBetaProduct = optimizerState.SecondBetaProduct[elementIndex] * updateLaw.BetaTwo;
        double firstCorrection = 1.0 - nextFirstBetaProduct;
        double secondCorrection = 1.0 - nextSecondBetaProduct;
        if (firstCorrection <= 0.0 || secondCorrection <= 0.0 || nextSecond < 0.0)
        {
            throw new DiagnosticException("Diagnostic AdamW cohort inputs cannot form a t+1 bias correction.");
        }

        update =
            updateLaw.LearningRate
            * (nextFirst / firstCorrection)
            / (Math.Sqrt(nextSecond / secondCorrection) + updateLaw.OptimizerEpsilon);
    }

    private static void RequireRange(int elementCount, int start, int count)
    {
        if (start < 0 || count <= 0 || start > elementCount - count)
        {
            throw new DiagnosticException("Diagnostic update block is outside its parameter extent.");
        }
    }

    private readonly record struct DiagnosticUpdateLaw(
        double BetaOne,
        double BetaTwo,
        double OneMinusBetaOne,
        double OneMinusBetaTwo,
        double LearningRate,
        double OptimizerEpsilon
    )
    {
        internal static DiagnosticUpdateLaw Create(OptimizerConfiguration configuration)
        {
            double betaOne = configuration.BetaOne;
            double betaTwo = configuration.BetaTwo;
            return new DiagnosticUpdateLaw(
                betaOne,
                betaTwo,
                1.0 - betaOne,
                1.0 - betaTwo,
                configuration.LearningRate,
                configuration.OptimizerEpsilon
            );
        }
    }
}
