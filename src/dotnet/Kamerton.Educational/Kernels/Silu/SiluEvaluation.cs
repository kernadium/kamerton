using System;

namespace Kamerton.Educational.Kernels.Silu;

/// <summary>Shared wide scalar algebra; only the calling logical operator stores its result.</summary>
internal static class SiluEvaluation
{
    internal static float Sigmoid(float gate)
    {
        // GRAPH-001/NUMERICS-001: sigmoid(gate) = 1/(1+exp(-gate)). The two sign branches
        // evaluate the same function without forming an overflowing exponential for a negative gate.
        float exponential = gate >= 0.0F ? MathF.Exp(-gate) : MathF.Exp(gate);
        return gate >= 0.0F ? 1.0F / (1.0F + exponential) : exponential / (1.0F + exponential);
    }

    internal static float Derivative(float gate, float sigmoid)
    {
        // GRAPH-001: dSiLU/dgate = sigmoid + gate*sigmoid*(1-sigmoid), in this fixed FP32 association.
        float correction = gate * sigmoid;
        correction *= 1.0F - sigmoid;
        return sigmoid + correction;
    }
}
