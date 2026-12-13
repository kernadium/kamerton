using System;
using System.Collections.Generic;
using System.Diagnostics.CodeAnalysis;
using System.Security.Cryptography;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.Diagnostics;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.Engine;
using Kamerton.Educational.Engine.ActivationCaches;
using Kamerton.Educational.Engine.Graph;
using Kamerton.Educational.Engine.Parameter;
using Kamerton.Educational.Runner.Training;

namespace Kamerton.Educational.Runner.Diagnostic;

internal sealed class EducationalDiagnosticEngineSnapshot : IReadOnlyDiagnosticEngineSnapshot
{
    private readonly string? batchIdentity;
    private readonly Dictionary<(int Block, DiagnosticNeuronSignal Signal), DiagnosticNumericMatrix> neuronSignals;
    private readonly Dictionary<(int Layer, DiagnosticLayerSignal Signal), DiagnosticNumericMatrix> layerSignals;
    private readonly DiagnosticNumericSeries?[] parameterGradients;
    private readonly DiagnosticNumericSeries[] parameters;
    private readonly DiagnosticNumericSeries? perSampleLosses;

    private EducationalDiagnosticEngineSnapshot(
        string configurationSha256,
        string parameterGenerationId,
        string? batchIdentity,
        DiagnosticNumericSeries[] parameters,
        DiagnosticNumericSeries?[] parameterGradients,
        DiagnosticNumericSeries? perSampleLosses,
        Dictionary<(int Block, DiagnosticNeuronSignal Signal), DiagnosticNumericMatrix> neuronSignals,
        Dictionary<(int Layer, DiagnosticLayerSignal Signal), DiagnosticNumericMatrix> layerSignals
    )
    {
        ConfigurationSha256 = configurationSha256;
        ParameterGenerationId = parameterGenerationId;
        this.batchIdentity = batchIdentity;
        this.parameters = parameters;
        this.parameterGradients = parameterGradients;
        this.perSampleLosses = perSampleLosses;
        this.neuronSignals = neuronSignals;
        this.layerSignals = layerSignals;
        SnapshotIdentitySha256 = DiagnosticEvidenceIdentity.Compute(
            "kamerton.educational-diagnostic-engine-snapshot/v1",
            configurationSha256,
            parameterGenerationId,
            AppendContent
        );
    }

    public string ConfigurationSha256 { get; }

    public string ParameterGenerationId { get; }

    public string SnapshotIdentitySha256 { get; }

    internal static EducationalDiagnosticEngineSnapshot Capture(
        AdmittedConfiguration configuration,
        EducationalTrainingSnapshot trainingSnapshot,
        EducationalDiagnosticRuntimeEvidence? evidence
    )
    {
        if (configuration.ConfigurationSha256 != trainingSnapshot.SourceConfigurationSha256)
        {
            throw new DiagnosticException(
                "Diagnostic primary inventory must join the authenticated native configuration."
            );
        }
        ParameterShapePlan plan = ParameterShapePlan.Create(configuration.ModelConfiguration);
        if (trainingSnapshot.Parameters.Count != plan.Count)
        {
            throw new DiagnosticException("Diagnostic primary inventory must cover the complete native configuration.");
        }
        DiagnosticNumericSeries[] parameters = new DiagnosticNumericSeries[plan.Count];
        for (int parameterIndex = 0; parameterIndex < plan.Count; parameterIndex++)
        {
            ParameterRegistryEntry entry = trainingSnapshot.Parameters[parameterIndex];
            if (
                entry.Name != plan[parameterIndex].Name
                || !entry.Tensor.Shape.Equals(plan[parameterIndex].Shape)
                || entry.Tensor.ElementDType != ElementDType.Binary32
            )
            {
                throw new DiagnosticException(
                    "Diagnostic primary inventory must retain exact native order, names, shapes and FP32 storage."
                );
            }
            parameters[parameterIndex] = DiagnosticSnapshotCapture.Series(entry.Tensor);
        }

        DiagnosticNumericSeries?[] gradients = EducationalDiagnosticEngineEvidenceCapture.CaptureParameterGradients(
            plan,
            trainingSnapshot,
            evidence
        );
        Dictionary<(int Block, DiagnosticNeuronSignal Signal), DiagnosticNumericMatrix> neurons = [];
        Dictionary<(int Layer, DiagnosticLayerSignal Signal), DiagnosticNumericMatrix> layers = [];
        (string? capturedBatchIdentity, DiagnosticNumericSeries? losses) =
            EducationalDiagnosticEngineEvidenceCapture.CaptureRuntimeEvidence(
                configuration,
                trainingSnapshot,
                evidence,
                neurons,
                layers
            );
        return new EducationalDiagnosticEngineSnapshot(
            configuration.ConfigurationSha256,
            trainingSnapshot.Parameters.ParameterGenerationId.Value,
            capturedBatchIdentity,
            parameters,
            gradients,
            losses,
            neurons,
            layers
        );
    }

    public bool TryGetParameterGradient(int parameterIndex, [NotNullWhen(true)] out DiagnosticNumericSeries? values)
    {
        values = (uint)parameterIndex < (uint)parameterGradients.Length ? parameterGradients[parameterIndex] : null;
        return values is not null;
    }

    public bool TryGetPerSampleLosses([NotNullWhen(true)] out DiagnosticNumericSeries? values)
    {
        values = perSampleLosses;
        return values is not null;
    }

    public bool TryGetLayerSignal(
        int layerOrdinal,
        DiagnosticLayerSignal signal,
        [NotNullWhen(true)] out DiagnosticNumericMatrix? values
    )
    {
        return layerSignals.TryGetValue((layerOrdinal, signal), out values);
    }

    public bool TryGetNeuronSignal(
        int blockNumber,
        DiagnosticNeuronSignal signal,
        [NotNullWhen(true)] out DiagnosticNumericMatrix? values
    )
    {
        return neuronSignals.TryGetValue((blockNumber, signal), out values);
    }

    public bool TryGetParameter(int parameterIndex, [NotNullWhen(true)] out DiagnosticNumericSeries? values)
    {
        values = (uint)parameterIndex < (uint)parameters.Length ? parameters[parameterIndex] : null;
        return values is not null;
    }

    private void AppendContent(IncrementalHash hash)
    {
        DiagnosticEvidenceIdentity.AppendText(hash, batchIdentity ?? "no_runtime_batch");
        for (int parameterIndex = 0; parameterIndex < parameters.Length; parameterIndex++)
        {
            DiagnosticEvidenceIdentity.AppendSeries(
                hash,
                string.Concat("parameter:", parameterIndex),
                parameters[parameterIndex]
            );
            if (parameterGradients[parameterIndex] is DiagnosticNumericSeries gradient)
            {
                DiagnosticEvidenceIdentity.AppendSeries(
                    hash,
                    string.Concat("parameter_gradient:", parameterIndex),
                    gradient
                );
            }
        }

        if (perSampleLosses is not null)
        {
            DiagnosticEvidenceIdentity.AppendSeries(hash, "per_sample_losses", perSampleLosses);
        }

        for (int blockNumber = 0; blockNumber < int.MaxValue && HasNeuronBlock(blockNumber); blockNumber++)
        {
            AppendNeuronSignal(hash, blockNumber, DiagnosticNeuronSignal.Activation);
            AppendNeuronSignal(hash, blockNumber, DiagnosticNeuronSignal.Gradient);
            AppendNeuronSignal(hash, blockNumber, DiagnosticNeuronSignal.GatePreactivation);
        }

        for (int layerOrdinal = 0; layerOrdinal < int.MaxValue && HasLayer(layerOrdinal); layerOrdinal++)
        {
            AppendLayerSignal(hash, layerOrdinal, DiagnosticLayerSignal.Activation);
            AppendLayerSignal(hash, layerOrdinal, DiagnosticLayerSignal.ActivationGradient);
        }
    }

    private bool HasNeuronBlock(int blockNumber)
    {
        return neuronSignals.ContainsKey((blockNumber, DiagnosticNeuronSignal.Activation));
    }

    private bool HasLayer(int layerOrdinal)
    {
        return layerSignals.ContainsKey((layerOrdinal, DiagnosticLayerSignal.Activation));
    }

    private void AppendNeuronSignal(IncrementalHash hash, int blockNumber, DiagnosticNeuronSignal signal)
    {
        if (neuronSignals.TryGetValue((blockNumber, signal), out DiagnosticNumericMatrix? values))
        {
            DiagnosticEvidenceIdentity.AppendMatrix(hash, string.Concat("neuron:", blockNumber, ":", signal), values);
        }
    }

    private void AppendLayerSignal(IncrementalHash hash, int layerOrdinal, DiagnosticLayerSignal signal)
    {
        if (layerSignals.TryGetValue((layerOrdinal, signal), out DiagnosticNumericMatrix? values))
        {
            DiagnosticEvidenceIdentity.AppendMatrix(hash, string.Concat("layer:", layerOrdinal, ":", signal), values);
        }
    }
}

internal static class EducationalDiagnosticEngineEvidenceCapture
{
    internal static DiagnosticNumericSeries?[] CaptureParameterGradients(
        ParameterShapePlan plan,
        EducationalTrainingSnapshot trainingSnapshot,
        EducationalDiagnosticRuntimeEvidence? evidence
    )
    {
        DiagnosticNumericSeries?[] gradients = new DiagnosticNumericSeries?[plan.Count];
        GradientRegistry? source = evidence?.ParameterGradients;
        if (source is null)
        {
            return gradients;
        }

        if (
            source.SourceParameterGenerationId != trainingSnapshot.Parameters.ParameterGenerationId
            || source.Count != plan.Count
        )
        {
            throw new DiagnosticException("Diagnostic parameter gradients belong to another graph generation.");
        }

        for (int parameterIndex = 0; parameterIndex < plan.Count; parameterIndex++)
        {
            GradientRegistryEntry sourceEntry = source[parameterIndex];
            ParameterShapeDescriptor descriptor = plan[parameterIndex];
            if (
                !string.Equals(sourceEntry.Name.CanonicalName, descriptor.Name.CanonicalName, StringComparison.Ordinal)
                || !sourceEntry.Tensor.Shape.Equals(descriptor.Shape)
            )
            {
                throw new DiagnosticException("Diagnostic parameter-gradient inventory disagrees with the graph plan.");
            }

            gradients[parameterIndex] = DiagnosticSnapshotCapture.Series(sourceEntry.Tensor);
        }

        return gradients;
    }

    internal static (string? BatchIdentity, DiagnosticNumericSeries? PerSampleLosses) CaptureRuntimeEvidence(
        AdmittedConfiguration configuration,
        EducationalTrainingSnapshot trainingSnapshot,
        EducationalDiagnosticRuntimeEvidence? evidence,
        Dictionary<(int Block, DiagnosticNeuronSignal Signal), DiagnosticNumericMatrix> neurons,
        Dictionary<(int Layer, DiagnosticLayerSignal Signal), DiagnosticNumericMatrix> layers
    )
    {
        if (evidence?.ActivationCache is null)
        {
            RequireNoOrphanedBackwardEvidence(evidence);

            return (null, null);
        }

        ActivationCache cache = evidence.ActivationCache;
        WorkloadConfiguration workload = configuration.WorkloadConfiguration
            ?? throw new DiagnosticException(
                "Runtime diagnostic evidence requires an explicit workload configuration."
            );
        cache.RequireStructure(configuration.ModelConfiguration, workload);
        string batchIdentity = RequireBatchIdentity(evidence, cache);

        if (
            cache.Profile != EducationalExecutionProfile.Fp32Diagnostic
            || cache.ParameterGenerationId != trainingSnapshot.Parameters.ParameterGenerationId
            || cache.Blocks.Count != configuration.ModelConfiguration.BlockCount
        )
        {
            throw new DiagnosticException("Diagnostic activation snapshot belongs to another graph execution.");
        }

        ModelConfiguration model = configuration.ModelConfiguration;
        for (int blockNumber = 0; blockNumber < cache.Blocks.Count; blockNumber++)
        {
            BlockActivationRecord block = cache.Blocks[blockNumber];
            DiagnosticNumericMatrix activation = DiagnosticSnapshotCapture.Matrix(block.GatedActivation);
            DiagnosticNumericMatrix gate = DiagnosticSnapshotCapture.Matrix(block.GateProjection);
            RequireShape(activation, workload.BatchSize, model.IntermediateWidth, "neuron activation");
            RequireShape(gate, workload.BatchSize, model.IntermediateWidth, "gate preactivation");
            neurons.Add((blockNumber, DiagnosticNeuronSignal.Activation), activation);
            neurons.Add((blockNumber, DiagnosticNeuronSignal.GatePreactivation), gate);

            DiagnosticNumericMatrix residual = DiagnosticSnapshotCapture.Matrix(block.NextResidualStream);
            RequireShape(residual, workload.BatchSize, model.ModelWidth, "block residual output");
            layers.Add((blockNumber, DiagnosticLayerSignal.Activation), residual);
        }

        DiagnosticNumericMatrix finalActivation = DiagnosticSnapshotCapture.Matrix(cache.FinalNormalization.Normalized);
        RequireShape(finalActivation, workload.BatchSize, model.ModelWidth, "final activation");
        layers.Add((cache.Blocks.Count, DiagnosticLayerSignal.Activation), finalActivation);
        CaptureGradients(evidence, model, workload, neurons, layers);
        DiagnosticNumericSeries? perSampleLosses = CapturePerSampleLosses(evidence, workload);
        return (batchIdentity, perSampleLosses);
    }

    private static string RequireBatchIdentity(EducationalDiagnosticRuntimeEvidence evidence, ActivationCache cache)
    {
        return evidence.BatchIdentity is not null && cache.BatchIdentity == evidence.BatchIdentity
            ? evidence.BatchIdentity.Value
            : throw new DiagnosticException("Diagnostic runtime evidence belongs to another dispatcher batch.");
    }

    private static void CaptureGradients(
        EducationalDiagnosticRuntimeEvidence evidence,
        ModelConfiguration configuration,
        WorkloadConfiguration workload,
        Dictionary<(int Block, DiagnosticNeuronSignal Signal), DiagnosticNumericMatrix> neurons,
        Dictionary<(int Layer, DiagnosticLayerSignal Signal), DiagnosticNumericMatrix> layers
    )
    {
        if (evidence.GatedActivationGradients is not null)
        {
            if (evidence.GatedActivationGradients.Count != configuration.BlockCount)
            {
                throw new DiagnosticException("Diagnostic neuron-gradient inventory is incomplete.");
            }

            for (int blockNumber = 0; blockNumber < configuration.BlockCount; blockNumber++)
            {
                DiagnosticNumericMatrix gradient = DiagnosticSnapshotCapture.Matrix(
                    evidence.GatedActivationGradients[blockNumber]
                );
                RequireShape(gradient, workload.BatchSize, configuration.IntermediateWidth, "neuron gradient");
                neurons.Add((blockNumber, DiagnosticNeuronSignal.Gradient), gradient);
            }
        }

        if (evidence.LayerActivationGradients is null)
        {
            return;
        }

        if (evidence.LayerActivationGradients.Count != configuration.BlockCount + 1)
        {
            throw new DiagnosticException("Diagnostic layer-gradient inventory is incomplete.");
        }

        for (int layerOrdinal = 0; layerOrdinal < evidence.LayerActivationGradients.Count; layerOrdinal++)
        {
            DiagnosticNumericMatrix gradient = DiagnosticSnapshotCapture.Matrix(
                evidence.LayerActivationGradients[layerOrdinal]
            );
            int expectedWidth =
                layerOrdinal == configuration.BlockCount ? configuration.OutputWidth : configuration.ModelWidth;
            RequireShape(gradient, workload.BatchSize, expectedWidth, "layer gradient");
            layers.Add((layerOrdinal, DiagnosticLayerSignal.ActivationGradient), gradient);
        }
    }

    private static void RequireNoOrphanedBackwardEvidence(EducationalDiagnosticRuntimeEvidence? evidence)
    {
        if (
            !(
                evidence?.GatedActivationGradients is null
                && evidence?.LayerActivationGradients is null
                && evidence?.NormalizationOutputGradients is null
                && evidence?.AlignedLayerActivationGradients is null
                && evidence?.OutputGradient is null
                && evidence?.ParameterGradients is null
                && evidence?.PerSampleLosses is null
            )
        )
        {
            throw new DiagnosticException("Diagnostic backward evidence requires its matching activation snapshot.");
        }
    }

    private static DiagnosticNumericSeries? CapturePerSampleLosses(
        EducationalDiagnosticRuntimeEvidence evidence,
        WorkloadConfiguration workload
    )
    {
        if (evidence.PerSampleLosses is null)
        {
            return null;
        }

        if (
            evidence.PerSampleLosses.Shape.Rank != 1
            || evidence.PerSampleLosses.Shape[0] != checked((ulong)workload.BatchSize)
        )
        {
            throw new DiagnosticException("Diagnostic per-sample losses disagree with the configured batch.");
        }

        return DiagnosticSnapshotCapture.Series(evidence.PerSampleLosses);
    }

    private static void RequireShape(DiagnosticNumericMatrix matrix, int expectedRows, int expectedColumns, string role)
    {
        if (matrix.RowCount != expectedRows || matrix.ColumnCount != expectedColumns)
        {
            throw new DiagnosticException(string.Concat("Diagnostic ", role, " shape disagrees with configuration."));
        }
    }
}
