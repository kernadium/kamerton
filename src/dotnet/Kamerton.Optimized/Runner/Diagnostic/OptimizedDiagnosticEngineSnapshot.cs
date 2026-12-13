using System;
using System.Diagnostics.CodeAnalysis;
using System.Linq;
using System.Numerics;
using System.Security.Cryptography;
using Kamerton.Contracts.V1.Diagnostics;
using Kamerton.Optimized.Configuration;
using Kamerton.Optimized.Engine.Parameter;
using Kamerton.Optimized.Runner.Training;

namespace Kamerton.Optimized.Runner.Diagnostic;

/// <summary>
/// Actual primary-parameter evidence; absent runtime signals are unavailable, never synthesized by inspect.
/// </summary>
internal sealed class OptimizedDiagnosticEngineSnapshot : IReadOnlyDiagnosticEngineSnapshot
{
    private readonly DiagnosticNumericSeries[] parameters;
    private readonly OptimizedDiagnosticRuntimeSnapshot? runtime;

    private OptimizedDiagnosticEngineSnapshot(
        string configurationSha256,
        string generationId,
        DiagnosticNumericSeries[] parameters,
        OptimizedDiagnosticRuntimeSnapshot? runtime
    )
    {
        ConfigurationSha256 = configurationSha256;
        ParameterGenerationId = generationId;
        this.parameters = parameters;
        this.runtime = runtime;
        SnapshotIdentitySha256 = DiagnosticEvidenceIdentity.Compute(
            "kamerton.optimized-diagnostic-engine-snapshot/v1",
            configurationSha256,
            generationId,
            AppendContent
        );
    }

    public string ConfigurationSha256 { get; }
    public string ParameterGenerationId { get; }
    public string SnapshotIdentitySha256 { get; }

    internal static OptimizedDiagnosticEngineSnapshot Capture<TStorage>(
        AdmittedConfiguration configuration,
        OptimizedTrainingSnapshot<TStorage> snapshot,
        OptimizedDiagnosticRuntimeSnapshot? runtime = null
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        ArgumentNullException.ThrowIfNull(configuration);
        ArgumentNullException.ThrowIfNull(snapshot);
        return configuration.ConfigurationSha256 == snapshot.SourceConfigurationSha256
            ? Capture(configuration, snapshot.Parameters, runtime)
            : throw new DiagnosticException(
                "Diagnostic primary inventory must join the authenticated native configuration."
            );
    }

    internal static OptimizedDiagnosticEngineSnapshot Capture(
        AdmittedConfiguration configuration,
        OptimizedParameterRegistry parameters,
        OptimizedDiagnosticRuntimeSnapshot? runtime = null
    )
    {
        ArgumentNullException.ThrowIfNull(configuration);
        ArgumentNullException.ThrowIfNull(parameters);
        ParameterShapePlan plan = ParameterShapePlan.Create(configuration.ModelConfiguration);
        if (parameters.Count != plan.Count)
        {
            throw new DiagnosticException("Diagnostic primary inventory must cover the complete native configuration.");
        }
        DiagnosticNumericSeries[] values = new DiagnosticNumericSeries[plan.Count];
        for (int index = 0; index < plan.Count; index++)
        {
            if (
                parameters[index].Name != plan[index].Name
                || !parameters[index].Tensor.Descriptor.Shape.Equals(plan[index].Shape)
            )
            {
                throw new DiagnosticException(
                    "Diagnostic primary inventory must retain exact native order, names and shapes."
                );
            }
            values[index] = DiagnosticNumericEvidence.Series(
                parameters[index].Tensor.BindDirectBinary32("Diagnostic primary parameter").Values
            );
        }
        return new(configuration.ConfigurationSha256, parameters.ParameterGenerationId.Value, values, runtime);
    }

    public bool TryGetParameter(int parameterIndex, [NotNullWhen(true)] out DiagnosticNumericSeries? values)
    {
        values = (uint)parameterIndex < (uint)parameters.Length ? parameters[parameterIndex] : null;
        return values is not null;
    }

    public bool TryGetParameterGradient(int parameterIndex, [NotNullWhen(true)] out DiagnosticNumericSeries? values)
    {
        values =
            runtime is not null && (uint)parameterIndex < (uint)runtime.ParameterGradients.Count
                ? runtime.ParameterGradients[parameterIndex]
                : null;
        return values is not null;
    }

    public bool TryGetPerSampleLosses([NotNullWhen(true)] out DiagnosticNumericSeries? values)
    {
        values = null;
        return false;
    }

    public bool TryGetLayerSignal(
        int layerOrdinal,
        DiagnosticLayerSignal signal,
        [NotNullWhen(true)] out DiagnosticNumericMatrix? values
    )
    {
        values = null;
        return runtime is not null && runtime.Layers.TryGetValue((layerOrdinal, signal), out values);
    }

    public bool TryGetNeuronSignal(
        int blockNumber,
        DiagnosticNeuronSignal signal,
        [NotNullWhen(true)] out DiagnosticNumericMatrix? values
    )
    {
        values = null;
        return runtime is not null && runtime.Neurons.TryGetValue((blockNumber, signal), out values);
    }

    private void AppendContent(IncrementalHash hash)
    {
        DiagnosticEvidenceIdentity.AppendText(hash, runtime?.BatchIdentity ?? "no_runtime_batch");
        for (int index = 0; index < parameters.Length; index++)
        {
            DiagnosticEvidenceIdentity.AppendSeries(hash, string.Concat("parameter:", index), parameters[index]);
            if (runtime?.ParameterGradients[index] is DiagnosticNumericSeries gradient)
            {
                DiagnosticEvidenceIdentity.AppendSeries(hash, string.Concat("parameter_gradient:", index), gradient);
            }
        }
        if (runtime is not null)
        {
            foreach (
                ((int block, DiagnosticNeuronSignal signal), DiagnosticNumericMatrix values) in runtime.Neurons.OrderBy(
                    pair => pair.Key
                )
            )
            {
                DiagnosticEvidenceIdentity.AppendMatrix(hash, string.Concat("neuron:", block, ":", signal), values);
            }
            foreach (
                ((int layer, DiagnosticLayerSignal signal), DiagnosticNumericMatrix values) in runtime.Layers.OrderBy(
                    pair => pair.Key
                )
            )
            {
                DiagnosticEvidenceIdentity.AppendMatrix(hash, string.Concat("layer:", layer, ":", signal), values);
            }
        }
    }
}
