using System;
using System.Collections.Generic;
using System.IO;
using System.Text;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Engine.ActivationCaches;
using Kamerton.Educational.Runner.Forward;
using Kamerton.TensorPack;

namespace Kamerton.Educational.Runner.ActivationCaches;

/// <summary>
/// Private dotnet_educational cache serialization; the ordinary producer-report snapshot join remains a separate
/// admission.
/// </summary>
internal static class ActivationCacheArtifacts
{
    internal static TensorPackRecord[] Capture(
        AdmittedConfiguration configuration,
        ValidatedExecutionConfiguration execution,
        ActivationCache cache
    )
    {
        cache.RequireStructure(configuration.ModelConfiguration, configuration.WorkloadConfiguration!);
        cache.RequireLiveGeneration(cache.ParameterGenerationId);
        if (cache.Profile != execution.Profile)
        {
            throw new ArgumentException("The native cache belongs to another execution profile.");
        }

        List<TensorPackRecord> records = [];
        foreach (
            (string name, string value) in ActivationCacheLayout.Metadata(
                configuration,
                execution,
                cache.ParameterGenerationId,
                cache.BatchIdentity
            )
        )
        {
            byte[] payload = Encoding.ASCII.GetBytes(value);
            records.Add(new TensorPackRecord(name, ElementDType.Unsigned8, [(ulong)payload.Length], payload));
        }

        records.Add(ForwardTensorArtifacts.Capture("input", cache.Input));
        records.Add(ForwardTensorArtifacts.Capture("output", cache.Output));
        foreach (BlockActivationRecord block in cache.Blocks)
        {
            string prefix = ActivationCacheLayout.BlockPrefix(block.BlockNumber);
            CaptureNormalization(
                records,
                prefix,
                block.ResidualStream,
                block.NormalizationScale,
                block.MeanSquare,
                block.InverseRootMeanSquare
            );
            records.Add(ForwardTensorArtifacts.Capture(prefix + ".normalized_residual_stream", block.Normalized));
            records.Add(ForwardTensorArtifacts.Capture(prefix + ".up_projection", block.UpProjection));
            records.Add(ForwardTensorArtifacts.Capture(prefix + ".gate_projection", block.GateProjection));
            records.Add(ForwardTensorArtifacts.Capture(prefix + ".gated_activation", block.GatedActivation));
            records.Add(ForwardTensorArtifacts.Capture(prefix + ".next_residual_stream", block.NextResidualStream));
        }

        FinalNormalizationActivationRecord final = cache.FinalNormalization;
        CaptureNormalization(
            records,
            "final_normalization",
            final.ResidualStream,
            final.NormalizationScale,
            final.MeanSquare,
            final.InverseRootMeanSquare
        );
        records.Add(ForwardTensorArtifacts.Capture("final_normalization.normalized_residual_stream", final.Normalized));
        return [.. records];
    }

    internal static ActivationCache Restore(
        AdmittedConfiguration configuration,
        ValidatedExecutionConfiguration execution,
        ParameterGenerationId generation,
        BatchIdentity batch,
        Stream source,
        ulong byteCount,
        string sha256
    )
    {
        Dictionary<string, TensorView> tensors = ForwardTensorInputs.Read(
            source,
            byteCount,
            sha256,
            ActivationCacheLayout.Records(configuration, execution, generation, batch)
        );
        foreach (
            (string name, string expected) in ActivationCacheLayout.Metadata(
                configuration,
                execution,
                generation,
                batch
            )
        )
        {
            if (!tensors[name].GetReadOnlyStorage<byte>().SequenceEqual(Encoding.ASCII.GetBytes(expected)))
            {
                throw new ArgumentException($"Activation-cache identity {name} does not match the consuming request.");
            }
        }

        ModelConfiguration model = configuration.ModelConfiguration;
        BlockActivationRecord[] blocks = new BlockActivationRecord[model.BlockCount];
        for (int block = 0; block < blocks.Length; block++)
        {
            string prefix = ActivationCacheLayout.BlockPrefix(block);
            blocks[block] = new BlockActivationRecord(
                block,
                tensors[prefix + ".residual_stream"],
                tensors[prefix + ".normalization_scale"],
                tensors[prefix + ".mean_square"],
                tensors[prefix + ".inverse_root_mean_square"],
                tensors[prefix + ".normalized_residual_stream"],
                tensors[prefix + ".up_projection"],
                tensors[prefix + ".gate_projection"],
                tensors[prefix + ".gated_activation"],
                tensors[prefix + ".next_residual_stream"]
            );
        }

        FinalNormalizationActivationRecord final = new(
            tensors["final_normalization.residual_stream"],
            tensors["final_normalization.normalization_scale"],
            tensors["final_normalization.mean_square"],
            tensors["final_normalization.inverse_root_mean_square"],
            tensors["final_normalization.normalized_residual_stream"]
        );
        ActivationCache cache = new(
            model,
            configuration.WorkloadConfiguration!,
            execution.Profile,
            generation,
            batch,
            tensors["input"],
            tensors["output"],
            blocks,
            final
        );
        cache.RequireStructure(model, configuration.WorkloadConfiguration!);
        return cache;
    }

    private static void CaptureNormalization(
        List<TensorPackRecord> records,
        string prefix,
        TensorView residual,
        TensorView scale,
        TensorView meanSquare,
        TensorView inverseRootMeanSquare
    )
    {
        records.Add(ForwardTensorArtifacts.Capture(prefix + ".residual_stream", residual));
        records.Add(ForwardTensorArtifacts.Capture(prefix + ".normalization_scale", scale));
        records.Add(ForwardTensorArtifacts.Capture(prefix + ".mean_square", meanSquare));
        records.Add(ForwardTensorArtifacts.Capture(prefix + ".inverse_root_mean_square", inverseRootMeanSquare));
    }
}
