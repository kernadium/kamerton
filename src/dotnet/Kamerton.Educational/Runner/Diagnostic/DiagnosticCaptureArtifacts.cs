using System;
using System.Collections.Generic;
using System.Globalization;
using System.Text;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Engine.ActivationCaches;
using Kamerton.Educational.Engine.Graph;
using Kamerton.Educational.Runner.Executions;
using Kamerton.Educational.Runner.Forward;
using Kamerton.TensorPack;

namespace Kamerton.Educational.Runner.Diagnostic;

/// <summary>
/// Serializes only selected same-run signals, preserving native storage and the exact consumed cache identity.
/// </summary>
internal static class DiagnosticCaptureArtifacts
{
    internal static TensorPackRecord[] Capture(
        AdmittedConfiguration configuration,
        ValidatedExecutionConfiguration execution,
        EducationalDiagnosticRuntimeEvidence evidence,
        GraphDiagnosticCapture selection,
        string cacheSha256
    )
    {
        ActivationCache cache = evidence.ActivationCache
            ?? throw new InvalidOperationException("Diagnostic capture requires the matching native cache.");
        cache.RequireStructure(configuration.ModelConfiguration, configuration.WorkloadConfiguration!);
        if (
            cache.Profile != execution.Profile
            || evidence.BatchIdentity != cache.BatchIdentity
            || evidence.ParameterGradients?.SourceParameterGenerationId != cache.ParameterGenerationId
        )
        {
            throw new InvalidOperationException(
                "Diagnostic signals do not match their cache generation, batch or profile."
            );
        }

        List<TensorPackRecord> records =
        [
            Text("metadata.batch_identity", cache.BatchIdentity.Value),
            // dotnet_educational captures no elementary/reduction numeric trace; signal selection never enables one.
            new("metadata.capture_numeric_trace", ElementDType.Unsigned8, [], [0]),
            Text("metadata.cache_integrity_digest", cacheSha256),
            Text("metadata.numeric_mode", ExecutionConfigurationMapper.ToProtocol(execution).ComputeDtype),
            Text("metadata.parameter_generation_id", cache.ParameterGenerationId.Value),
            Text("metadata.protocol_contract_id", ProtocolConstants.ContractId),
            Text("metadata.snapshot_type", "diagnostic_capture_v1"),
        ];
        ModelConfiguration model = configuration.ModelConfiguration;
        if (selection.HasFlag(GraphDiagnosticCapture.GatedActivationGradients))
        {
            AddGroup(
                records,
                evidence.GatedActivationGradients,
                model.BlockCount,
                "blocks",
                "gated_activation_gradient"
            );
        }

        if (selection.HasFlag(GraphDiagnosticCapture.LayerActivationGradients))
        {
            AddGroup(
                records,
                evidence.AlignedLayerActivationGradients,
                model.BlockCount + 1,
                "layers",
                "activation_gradient"
            );
        }

        if (selection.HasFlag(GraphDiagnosticCapture.OutputGradient))
        {
            records.Add(
                ForwardTensorArtifacts.Capture(
                    "output_gradient",
                    evidence.OutputGradient
                        ?? throw new InvalidOperationException("Selected output gradient was not retained.")
                )
            );
        }

        if (selection.HasFlag(GraphDiagnosticCapture.PerSampleLosses))
        {
            TensorView losses = evidence.PerSampleLosses
                ?? throw new InvalidOperationException("Selected per-sample losses were not retained.");
            if (
                losses.ElementDType != ElementDType.Binary32
                || !losses.Shape.Equals(new TensorShape([(ulong)configuration.WorkloadConfiguration!.BatchSize]))
            )
            {
                throw new InvalidOperationException("Per-sample losses do not match the configured FP32 batch vector.");
            }

            records.Add(ForwardTensorArtifacts.Capture("per_sample_loss", losses));
        }

        return [.. records];
    }

    private static void AddGroup(
        List<TensorPackRecord> records,
        IReadOnlyList<TensorView>? tensors,
        int count,
        string prefix,
        string suffix
    )
    {
        if (tensors is null || tensors.Count != count)
        {
            throw new InvalidOperationException("Selected diagnostic group was not retained completely.");
        }

        for (int ordinal = 0; ordinal < count; ordinal++)
        {
            string name = prefix + "." + ordinal.ToString("D8", CultureInfo.InvariantCulture) + "." + suffix;
            records.Add(ForwardTensorArtifacts.Capture(name, tensors[ordinal]));
        }
    }

    private static TensorPackRecord Text(string name, string value)
    {
        byte[] payload = Encoding.ASCII.GetBytes(value);
        return new TensorPackRecord(name, ElementDType.Unsigned8, [(ulong)payload.Length], payload);
    }
}
