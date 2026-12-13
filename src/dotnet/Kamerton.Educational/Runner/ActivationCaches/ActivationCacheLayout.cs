using System;
using System.Collections.Generic;
using System.Globalization;
using System.Text;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.Runner.Executions;
using Kamerton.Educational.Runner.Forward;

namespace Kamerton.Educational.Runner.ActivationCaches;

/// <summary>
/// dotnet_educational's complete native cache inventory, preserving FP32 statistics even on the BF16 route.
/// </summary>
internal static class ActivationCacheLayout
{
    internal static Dictionary<string, string> Metadata(
        AdmittedConfiguration configuration,
        ValidatedExecutionConfiguration execution,
        ParameterGenerationId generation,
        BatchIdentity batch
    )
    {
        return new Dictionary<string, string>(StringComparer.Ordinal)
        {
            ["metadata.batch_identity"] = batch.Value,
            ["metadata.configuration_sha256"] = configuration.ConfigurationSha256,
            ["metadata.numeric_mode"] = ExecutionConfigurationMapper.ToProtocol(execution).ComputeDtype,
            ["metadata.parameter_generation_id"] = generation.Value,
            ["metadata.protocol_contract_id"] = ProtocolConstants.ContractId,
            ["metadata.snapshot_type"] = "activation_cache_v1",
        };
    }

    internal static ForwardInputRecord[] Records(
        AdmittedConfiguration configuration,
        ValidatedExecutionConfiguration execution,
        ParameterGenerationId generation,
        BatchIdentity batch
    )
    {
        ModelConfiguration model = configuration.ModelConfiguration;
        WorkloadConfiguration workload = configuration.WorkloadConfiguration
            ?? throw new ArgumentException("Activation caches require an explicit workload.");
        ElementDType storage =
            execution.Profile == EducationalExecutionProfile.Fp32Diagnostic
                ? ElementDType.Binary32
                : ElementDType.BFloat16;
        List<ForwardInputRecord> records = [];
        foreach ((string name, string value) in Metadata(configuration, execution, generation, batch))
        {
            records.Add(
                new ForwardInputRecord(
                    name,
                    new TensorShape([(ulong)Encoding.ASCII.GetByteCount(value)]),
                    ElementDType.Unsigned8
                )
            );
        }

        TensorShape modelShape = new([(ulong)workload.BatchSize, (ulong)model.ModelWidth]);
        TensorShape intermediateShape = new([(ulong)workload.BatchSize, (ulong)model.IntermediateWidth]);
        TensorShape scaleShape = new([(ulong)model.ModelWidth]);
        TensorShape statisticShape = new([(ulong)workload.BatchSize]);
        records.Add(
            new ForwardInputRecord(
                "input",
                new TensorShape([(ulong)workload.BatchSize, (ulong)model.InputWidth]),
                storage
            )
        );
        records.Add(
            new ForwardInputRecord(
                "output",
                new TensorShape([(ulong)workload.BatchSize, (ulong)model.OutputWidth]),
                storage
            )
        );
        for (int block = 0; block < model.BlockCount; block++)
        {
            string prefix = BlockPrefix(block);
            AddNormalization(records, prefix, modelShape, scaleShape, statisticShape, storage);
            records.Add(new ForwardInputRecord(prefix + ".normalized_residual_stream", modelShape, storage));
            records.Add(new ForwardInputRecord(prefix + ".up_projection", intermediateShape, storage));
            records.Add(new ForwardInputRecord(prefix + ".gate_projection", intermediateShape, storage));
            records.Add(new ForwardInputRecord(prefix + ".gated_activation", intermediateShape, storage));
            records.Add(new ForwardInputRecord(prefix + ".next_residual_stream", modelShape, storage));
        }

        AddNormalization(records, "final_normalization", modelShape, scaleShape, statisticShape, storage);
        records.Add(new ForwardInputRecord("final_normalization.normalized_residual_stream", modelShape, storage));
        return [.. records];
    }

    internal static string BlockPrefix(int block)
    {
        return "blocks." + block.ToString("D8", CultureInfo.InvariantCulture);
    }

    private static void AddNormalization(
        List<ForwardInputRecord> records,
        string prefix,
        TensorShape modelShape,
        TensorShape scaleShape,
        TensorShape statisticShape,
        ElementDType storage
    )
    {
        records.Add(new ForwardInputRecord(prefix + ".residual_stream", modelShape, storage));
        records.Add(new ForwardInputRecord(prefix + ".normalization_scale", scaleShape, storage));
        records.Add(new ForwardInputRecord(prefix + ".mean_square", statisticShape, ElementDType.Binary32));
        records.Add(
            new ForwardInputRecord(prefix + ".inverse_root_mean_square", statisticShape, ElementDType.Binary32)
        );
    }
}
