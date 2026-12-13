using System;
using System.Collections.Generic;
using System.Diagnostics.CodeAnalysis;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.Diagnostics;
using Kamerton.OptimizerSupport;

namespace Kamerton.TestSupport.Diagnostic;

/// <summary>Shared lookup backing for synthetic diagnostic engine snapshots in tests.</summary>
internal abstract class DiagnosticEngineSnapshotBase(
    string configurationSha256,
    Dictionary<(int Layer, DiagnosticLayerSignal Signal), DiagnosticNumericMatrix> layers,
    Dictionary<(int Block, DiagnosticNeuronSignal Signal), DiagnosticNumericMatrix> neurons,
    DiagnosticNumericSeries[] parameters,
    DiagnosticNumericSeries[] parameterGradients
) : IReadOnlyDiagnosticEngineSnapshot
{
    public string ConfigurationSha256 { get; } = configurationSha256;

    public abstract string ParameterGenerationId { get; }

    public abstract string SnapshotIdentitySha256 { get; }

    public bool TryGetLayerSignal(
        int layerOrdinal,
        DiagnosticLayerSignal signal,
        [NotNullWhen(true)] out DiagnosticNumericMatrix? values
    )
    {
        return layers.TryGetValue((layerOrdinal, signal), out values);
    }

    public bool TryGetNeuronSignal(
        int blockNumber,
        DiagnosticNeuronSignal signal,
        [NotNullWhen(true)] out DiagnosticNumericMatrix? values
    )
    {
        return neurons.TryGetValue((blockNumber, signal), out values);
    }

    public bool TryGetParameter(int parameterIndex, [NotNullWhen(true)] out DiagnosticNumericSeries? values)
    {
        return TryGet(parameters, parameterIndex, out values);
    }

    public bool TryGetParameterGradient(int parameterIndex, [NotNullWhen(true)] out DiagnosticNumericSeries? values)
    {
        return TryGet(parameterGradients, parameterIndex, out values);
    }

    public abstract bool TryGetPerSampleLosses([NotNullWhen(true)] out DiagnosticNumericSeries? values);

    private static bool TryGet(
        DiagnosticNumericSeries[] source,
        int index,
        [NotNullWhen(true)] out DiagnosticNumericSeries? values
    )
    {
        values = (uint)index < (uint)source.Length ? source[index] : null;
        return values is not null;
    }
}

/// <summary>Frozen engine-side inputs of the diagnostic formula known answers, shared by both engines.</summary>
internal sealed class DiagnosticKatEngineSnapshot : DiagnosticEngineSnapshotBase
{
    private readonly DiagnosticNumericSeries perSampleLosses;

    private DiagnosticKatEngineSnapshot(
        string configurationSha256,
        DiagnosticNumericSeries[] parameters,
        DiagnosticNumericSeries[] parameterGradients,
        DiagnosticNumericSeries perSampleLosses
    )
        : base(
            configurationSha256,
            new Dictionary<(int, DiagnosticLayerSignal), DiagnosticNumericMatrix>
            {
                [(0, DiagnosticLayerSignal.Activation)] = Matrix([3, 4, 0, 0, 0, 0]),
                [(0, DiagnosticLayerSignal.ActivationGradient)] = Matrix([0, 0, 6, 8, 0, 0]),
                [(1, DiagnosticLayerSignal.Activation)] = Matrix([1, 1, 1, 1, 1, 1]),
                [(1, DiagnosticLayerSignal.ActivationGradient)] = Matrix([2, 2, 2, 2, 2, 2]),
            },
            new Dictionary<(int, DiagnosticNeuronSignal), DiagnosticNumericMatrix>
            {
                [(0, DiagnosticNeuronSignal.Activation)] = Matrix([1, 0, 0, 0, 3, 0]),
                [(0, DiagnosticNeuronSignal.Gradient)] = Matrix([2, 1, -2, 0, 1, -1]),
                [(0, DiagnosticNeuronSignal.GatePreactivation)] = Matrix([10, -10, 10, -10, 10, -10]),
            },
            parameters,
            parameterGradients
        )
    {
        this.perSampleLosses = perSampleLosses;
    }

    public override string ParameterGenerationId => "diagnostic-formula-kat-generation";

    public override string SnapshotIdentitySha256 => new('a', 64);

    internal static DiagnosticKatEngineSnapshot Create(
        string configurationSha256,
        IReadOnlyList<IGraphParameterMetadata> plan,
        LossIdentity lossIdentity
    )
    {
        DiagnosticNumericSeries[] parameters = DiagnosticKatSeries.Zeros(plan);
        parameters[0] = DiagnosticKatSeries.Sparse(plan[0], (0, 3.0), (1, -4.0));
        parameters[2] = DiagnosticKatSeries.Sparse(plan[2], (0, 3.0), (1, 4.0));
        parameters[4] = DiagnosticKatSeries.Sparse(plan[4], (0, 3.0), (2, 4.0));
        parameters[5] = DiagnosticKatSeries.Sparse(plan[5], (0, 1.0), (1, 2.0));

        DiagnosticNumericSeries[] gradients = DiagnosticKatSeries.Zeros(plan);
        gradients[0] = DiagnosticKatSeries.Sparse(plan[0], (0, 1.0), (1, -3.0));
        gradients[2] = DiagnosticKatSeries.Sparse(plan[2], (0, 1.0));
        gradients[5] = DiagnosticKatSeries.Sparse(plan[5], (0, 1.0));

        DiagnosticNumericSeries losses =
            lossIdentity == LossIdentity.MeanSquaredError
                ? new DiagnosticNumericSeries([1, 2, 4])
                : new DiagnosticNumericSeries([4, 1, 2]);
        return new DiagnosticKatEngineSnapshot(configurationSha256, parameters, gradients, losses);
    }

    public override bool TryGetPerSampleLosses([NotNullWhen(true)] out DiagnosticNumericSeries? values)
    {
        values = perSampleLosses;
        return true;
    }

    private static DiagnosticNumericMatrix Matrix(double[] values)
    {
        return new DiagnosticNumericMatrix(3, 2, values);
    }
}

/// <summary>Frozen optimizer-side inputs of the diagnostic formula known answers, shared by both engines.</summary>
internal sealed class DiagnosticKatOptimizerSnapshot : IReadOnlyDiagnosticOptimizerSnapshot
{
    private readonly DiagnosticNumericSeries codebook;
    private readonly DiagnosticOptimizerParameterSnapshot[] states;

    private DiagnosticKatOptimizerSnapshot(
        string configurationSha256,
        DiagnosticOptimizerParameterSnapshot[] states,
        DiagnosticNumericSeries codebook
    )
    {
        ConfigurationSha256 = configurationSha256;
        this.states = states;
        this.codebook = codebook;
    }

    public string ConfigurationSha256 { get; }

    public string OptimizerVariantId => "hybrid_blockwise_adamw8bit";

    public string ParameterGenerationId => "diagnostic-formula-kat-generation";

    public string SnapshotIdentitySha256 => new('b', 64);

    internal static DiagnosticKatOptimizerSnapshot Create(
        string configurationSha256,
        IReadOnlyList<IGraphParameterMetadata> plan
    )
    {
        DiagnosticNumericSeries[] first = DiagnosticKatSeries.Zeros(plan);
        DiagnosticNumericSeries[] second = DiagnosticKatSeries.Zeros(plan);
        first[0] = DiagnosticKatSeries.Sparse(plan[0], (0, 1.0), (1, 2.0), (2, 2.0));
        second[0] = DiagnosticKatSeries.Sparse(plan[0], (0, 4.0));
        DiagnosticOptimizerParameterSnapshot[] states = new DiagnosticOptimizerParameterSnapshot[plan.Count];
        for (int parameterIndex = 0; parameterIndex < states.Length; parameterIndex++)
        {
            int elementCount = checked((int)plan[parameterIndex].Shape.ElementCount);
            double[] betaProducts = new double[elementCount];
            Array.Fill(betaProducts, 1.0);
            states[parameterIndex] = new DiagnosticOptimizerParameterSnapshot(
                first[parameterIndex],
                second[parameterIndex],
                new DiagnosticNumericSeries(betaProducts),
                new DiagnosticNumericSeries(betaProducts),
                usesBlockwiseQ8: parameterIndex == 0
            );
        }

        ReadOnlySpan<float> sourceCodebook = OptimizerQ8Codebooks.SignedFirstMomentTable;
        double[] capturedCodebook = new double[sourceCodebook.Length];
        for (int codeIndex = 0; codeIndex < sourceCodebook.Length; codeIndex++)
        {
            capturedCodebook[codeIndex] = sourceCodebook[codeIndex];
        }

        return new DiagnosticKatOptimizerSnapshot(
            configurationSha256,
            states,
            new DiagnosticNumericSeries(capturedCodebook)
        );
    }

    public bool TryGetFirstMomentCodebook([NotNullWhen(true)] out DiagnosticNumericSeries? values)
    {
        values = codebook;
        return true;
    }

    public bool TryGetParameterState(
        int parameterIndex,
        [NotNullWhen(true)] out DiagnosticOptimizerParameterSnapshot? values
    )
    {
        values = (uint)parameterIndex < (uint)states.Length ? states[parameterIndex] : null;
        return values is not null;
    }
}

/// <summary>Sparse and all-zero series sized by the model's parameter shapes.</summary>
internal static class DiagnosticKatSeries
{
    internal static DiagnosticNumericSeries Sparse(
        IGraphParameterMetadata descriptor,
        params (int Index, double Value)[] nonzero
    )
    {
        double[] values = new double[checked((int)descriptor.Shape.ElementCount)];
        foreach ((int index, double value) in nonzero)
        {
            values[index] = value;
        }

        return new DiagnosticNumericSeries(values);
    }

    internal static DiagnosticNumericSeries[] Zeros(IReadOnlyList<IGraphParameterMetadata> plan)
    {
        DiagnosticNumericSeries[] values = new DiagnosticNumericSeries[plan.Count];
        for (int index = 0; index < values.Length; index++)
        {
            values[index] = new DiagnosticNumericSeries(new double[checked((int)plan[index].Shape.ElementCount)]);
        }

        return values;
    }
}

/// <summary>The frozen model and optimizer settings every engine's known-answer configuration is built from.</summary>
internal static class DiagnosticKatSettings
{
    internal static ModelConfiguration Model()
    {
        return new ModelConfiguration(
            inputWidth: 2048,
            modelWidth: 2,
            intermediateWidth: 2,
            blockCount: 1,
            outputWidth: 2,
            outputBias: false,
            rmsEpsilon: 1.0E-6
        );
    }

    internal static OptimizerConfiguration Optimizer()
    {
        return new OptimizerConfiguration(
            OptimizerVariant.HybridBlockwiseAdamW8Bit,
            learningRate: 0.5,
            betaOne: 0.0,
            betaTwo: 0.0,
            optimizerEpsilon: 1.0,
            weightDecay: 0.0,
            new OptimizerVariantPayload()
        );
    }
}
