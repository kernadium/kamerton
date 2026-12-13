using System;
using System.Collections.Generic;
using System.Diagnostics.CodeAnalysis;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.Diagnostics;
using Kamerton.Diagnostics;
using Kamerton.Optimized.Configuration;
using Kamerton.Optimized.Tests.Kernels;
using Kamerton.OptimizerSupport;
using Kamerton.TestSupport.Diagnostic;

namespace Kamerton.Optimized.Tests.Diagnostic;

/// <summary>Complete immutable evidence for product-level diagnostic inspection tests.</summary>
internal static class CompleteDiagnosticEvidence
{
    private const string ParameterGeneration = "3333333333333333333333333333333333333333333333333333333333333333";

    internal static DiagnosticInspectionRequest CreateRequest()
    {
        AdmittedConfiguration configuration = Configuration();
        ParameterShapePlan parameterPlan = ParameterShapePlan.Create(configuration.ModelConfiguration);
        return new DiagnosticInspectionRequest(
            configuration,
            new CompleteEngineSnapshot(configuration, parameterPlan),
            new CompleteOptimizerSnapshot(configuration, parameterPlan)
        );
    }

    private static AdmittedConfiguration Configuration()
    {
        ModelConfiguration model = new(
            inputWidth: 2048,
            modelWidth: 2,
            intermediateWidth: 3,
            blockCount: 1,
            outputWidth: 2,
            outputBias: false,
            rmsEpsilon: 1.0E-6
        );
        OptimizerConfiguration optimizer = new(
            OptimizerVariant.HybridBlockwiseAdamW8Bit,
            learningRate: 0.01,
            betaOne: 0.9,
            betaTwo: 0.99,
            optimizerEpsilon: 1.0E-8,
            weightDecay: 0.1,
            new OptimizerVariantPayload()
        );
        ConfigurationRecord record = OptimizedKernelTestContext.CreateTrainingConfiguration(
            model,
            optimizer,
            new WorkloadConfiguration(2, LossIdentity.MeanSquaredError)
        );
        byte[] payload = ConfigurationCodec.Serialize(record);
        return AdmittedConfiguration.Admit(payload, payload.Length, ConfigurationCodec.ComputeSha256(payload));
    }

    private sealed class CompleteEngineSnapshot(AdmittedConfiguration configuration, ParameterShapePlan parameterPlan)
        : DiagnosticEngineSnapshotBase(
            configuration.ConfigurationSha256,
            new Dictionary<(int, DiagnosticLayerSignal), DiagnosticNumericMatrix>
            {
                [(0, DiagnosticLayerSignal.Activation)] = new DiagnosticNumericMatrix(2, 2, [3, 4, 5, 12]),
                [(0, DiagnosticLayerSignal.ActivationGradient)] = new DiagnosticNumericMatrix(2, 2, [1, 2, 3, 4]),
                [(1, DiagnosticLayerSignal.Activation)] = new DiagnosticNumericMatrix(2, 2, [2, 2, 2, 2]),
                [(1, DiagnosticLayerSignal.ActivationGradient)] = new DiagnosticNumericMatrix(2, 2, [4, 4, 4, 4]),
            },
            new Dictionary<(int, DiagnosticNeuronSignal), DiagnosticNumericMatrix>
            {
                [(0, DiagnosticNeuronSignal.Activation)] = new DiagnosticNumericMatrix(2, 3, [1, 2, 3, 4, 5, 6]),
                [(0, DiagnosticNeuronSignal.Gradient)] = new DiagnosticNumericMatrix(2, 3, [1, -1, 2, -2, 3, -3]),
                [(0, DiagnosticNeuronSignal.GatePreactivation)] = new DiagnosticNumericMatrix(
                    2,
                    3,
                    [10, -10, 0, 8, -8, 1]
                ),
            },
            ConstantSeries(parameterPlan, 1.0),
            ConstantSeries(parameterPlan, 0.25)
        )
    {
        public override string ParameterGenerationId => ParameterGeneration;

        public override string SnapshotIdentitySha256 => new('4', 64);

        public override bool TryGetPerSampleLosses([NotNullWhen(true)] out DiagnosticNumericSeries? values)
        {
            values = new DiagnosticNumericSeries([1, 3]);
            return true;
        }

        private static DiagnosticNumericSeries[] ConstantSeries(ParameterShapePlan parameterPlan, double value)
        {
            DiagnosticNumericSeries[] result = new DiagnosticNumericSeries[parameterPlan.Count];
            for (int parameterIndex = 0; parameterIndex < result.Length; parameterIndex++)
            {
                double[] values = new double[checked((int)parameterPlan[parameterIndex].Shape.ElementCount)];
                Array.Fill(values, value);
                result[parameterIndex] = new DiagnosticNumericSeries(values);
            }

            return result;
        }
    }

    private sealed class CompleteOptimizerSnapshot : IReadOnlyDiagnosticOptimizerSnapshot
    {
        private readonly DiagnosticNumericSeries codebook;
        private readonly DiagnosticOptimizerParameterSnapshot[] states;

        internal CompleteOptimizerSnapshot(AdmittedConfiguration configuration, ParameterShapePlan parameterPlan)
        {
            ConfigurationSha256 = configuration.ConfigurationSha256;
            states = new DiagnosticOptimizerParameterSnapshot[parameterPlan.Count];
            for (int parameterIndex = 0; parameterIndex < states.Length; parameterIndex++)
            {
                ParameterShapeDescriptor descriptor = parameterPlan[parameterIndex];
                int elementCount = checked((int)descriptor.Shape.ElementCount);
                states[parameterIndex] = new DiagnosticOptimizerParameterSnapshot(
                    Series(elementCount, 0.5),
                    Series(elementCount, 0.25),
                    Series(elementCount, 0.9),
                    Series(elementCount, 0.99),
                    OptimizerParameterSemantics.GetMomentStorageKind(
                        OptimizerVariant.HybridBlockwiseAdamW8Bit,
                        descriptor
                    ) == OptimizerMomentStorageKind.BlockwiseQ8
                );
            }

            ReadOnlySpan<float> source = OptimizerQ8Codebooks.SignedFirstMomentTable;
            double[] values = new double[source.Length];
            for (int index = 0; index < values.Length; index++)
            {
                values[index] = source[index];
            }

            codebook = new DiagnosticNumericSeries(values);
        }

        public string ConfigurationSha256 { get; }

        public string OptimizerVariantId => "hybrid_blockwise_adamw8bit";

        public string ParameterGenerationId => ParameterGeneration;

        public string SnapshotIdentitySha256 => new('5', 64);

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

        private static DiagnosticNumericSeries Series(int count, double value)
        {
            double[] values = new double[count];
            Array.Fill(values, value);
            return new DiagnosticNumericSeries(values);
        }
    }
}
