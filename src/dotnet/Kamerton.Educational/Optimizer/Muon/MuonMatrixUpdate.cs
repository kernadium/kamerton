using System;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.DataTypes;
using static Kamerton.DataTypes.Binary32Arithmetic;

namespace Kamerton.Educational.Optimizer.Muon;

/// <summary>Two-lerp EMA/Nesterov followed by FP32 NS5 and shared-rate decay/delta.</summary>
internal static class MuonMatrixUpdate
{
    internal static void Apply(
        Span<float> parameters,
        ReadOnlySpan<float> gradients,
        Span<float> momentum,
        ReadOnlySpan<bool> active,
        int rows,
        int columns,
        OptimizerConfiguration configuration
    )
    {
        float coefficient = RequireOperands(
            parameters.Length,
            gradients.Length,
            momentum.Length,
            active.Length,
            rows,
            columns,
            configuration
        );
        float[] direction = new float[parameters.Length];
        bool anyActive = false;
        float innovationFactor = Subtract(1.0F, coefficient, "Muon innovation factor");
        for (int element = 0; element < parameters.Length; element++)
        {
            DataTypeOperations.ValidateFinite(parameters[element], "Muon master");
            DataTypeOperations.ValidateFinite(gradients[element], "Muon gradient");
            DataTypeOperations.ValidateFinite(momentum[element], "Muon momentum");
            if (!active[element])
            {
                continue;
            }
            anyActive = true;
            // NUMERICS-001: m'=R32(R32(mu*m)+R32((1-mu)*g)); d=R32(innovation+R32(mu*m')).
            float retained = Multiply(coefficient, momentum[element], "Muon retained momentum");
            float innovation = Multiply(innovationFactor, gradients[element], "Muon innovation");
            float updated = Add(retained, innovation, "Muon new momentum");
            float nesterov = Multiply(coefficient, updated, "Muon Nesterov component");
            direction[element] = Add(innovation, nesterov, "Muon Nesterov direction");
            momentum[element] = updated;
        }
        if (!anyActive)
        {
            return;
        }
        float[] orthogonal = MuonMatrixMath.Orthogonalize(direction, rows, columns);
        // Contract: full original shape, match-RMS0.2; shape scaling applies ONLY to delta.
        float matchRootMeanSquare = BitConverter.Int32BitsToSingle(0x3e4ccccd);
        float extent = Math.Max(rows, columns);
        float shapeFactor = Multiply(matchRootMeanSquare, SquareRoot(extent, "Muon extent root"), "Muon shape factor");
        float adjustedRate = Multiply(configuration.LearningRate, shapeFactor, "Muon adjusted rate");
        float decayFraction = Multiply(configuration.LearningRate, configuration.WeightDecay, "Muon decay fraction");
        float multiplier = Subtract(1.0F, decayFraction, "Muon decay multiplier");
        for (int element = 0; element < parameters.Length; element++)
        {
            if (!active[element])
            {
                orthogonal[element] = 0.0F;
                continue;
            }
            float decayed = Multiply(parameters[element], multiplier, "Muon decayed master");
            float delta = Multiply(adjustedRate, orthogonal[element], "Muon matrix delta");
            parameters[element] = Subtract(decayed, delta, "Muon next master");
        }
    }

    private static float RequireOperands(
        int parameters,
        int gradients,
        int momentum,
        int active,
        int rows,
        int columns,
        OptimizerConfiguration configuration
    )
    {
        if (
            parameters != checked(rows * columns)
            || gradients != parameters
            || momentum != parameters
            || active != parameters
            || !OptimizerVariantContract.IsMuon(configuration.OptimizerVariant)
            || configuration.Momentum is not float coefficient
        )
        {
            throw new OptimizerException("Muon matrix operands or configuration differ.");
        }
        return coefficient;
    }
}
