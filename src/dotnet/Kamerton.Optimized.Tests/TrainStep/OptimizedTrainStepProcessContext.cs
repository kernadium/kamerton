using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Numerics;
using System.Security.Cryptography;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Threading.Tasks;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Optimized.Configuration;
using Kamerton.Optimized.Engine;
using Kamerton.Optimized.Kernels;
using Kamerton.Optimized.Optimizer;
using Kamerton.Optimized.Optimizer.Cohort;
using Kamerton.Optimized.Runner;
using Kamerton.Optimized.Runner.Executions;
using Kamerton.Optimized.Runner.Forward;
using Kamerton.Optimized.Runner.Training;
using Kamerton.Optimized.Tests.Executions;
using Kamerton.Optimized.Tests.Forward;
using Kamerton.Optimized.Tests.Kernels;
using Kamerton.Optimized.Tests.Optimizer;
using Kamerton.SnapshotArtifacts;
using Kamerton.TensorPack;
using Kamerton.TestSupport.Execution;

namespace Kamerton.Optimized.Tests.TrainStep;

/// <summary>Real initial state and process sources; orchestration supplies retained build/source facts.</summary>
internal sealed class OptimizedTrainStepProcessContext : IDisposable
{
    internal OptimizedTrainStepProcessContext(bool bfloat16 = false, bool hybrid = false, bool crossEntropy = false)
    {
        Process = new OptimizedForwardProcessContext(
            bfloat16,
            crossEntropy ? "softmax_cross_entropy" : "mean_squared_error",
            true
        );
        Model = hybrid ? new ModelConfiguration(2048, 2, 3, 1, 2, true, 1.0E-6) : Process.Model;
        Optimizer = hybrid ? OptimizerFacadeTestContext.HybridOptimizer() : OptimizerFacadeTestContext.Optimizer();
        Configuration = ConfigurationRecord.Create(Model, Process.Workload, Optimizer, Process.Execution);
        Source = OptimizedExecutionTestContext.InitializedTraining<float>(
            Model,
            ExecutionConfigurations.Float32Route,
            Optimizer
        );
        Request["verb"] = "train-step";
        Request["configuration"] = JsonNode.Parse(ConfigurationCodec.Serialize(Configuration));
        InputValues = new float[2 * Model.InputWidth];
        InputValues[0] = 0.5F;
        InputValues[1] = 1.0F;
        InputValues[Model.InputWidth] = -0.25F;
        InputValues[Model.InputWidth + 1] = 0.75F;
        WriteInput(InputValues);
        WriteState(Source);
        FreezeAll(false);
        Request["expected_outputs"] = new JsonArray();
        foreach (
            string name in new[]
            {
                "output",
                "backward_output",
                "gradient_snapshot",
                "next_parameters",
                "next_optimizer_state",
                "next_optimizer_state_tensorpack",
                "next_neuron_reset_ledger",
            }
        )
        {
            string contract = name is "next_optimizer_state" or "next_neuron_reset_ledger"
                ? "kamerton:optimizer_state:1.0"
                : OptimizedForwardRequest.TensorPackContract;
            Request["expected_outputs"]!
                .AsArray()
                .Add(
                    JsonSerializer.SerializeToNode(
                        new OutputDeclaration(
                            name,
                            contract,
                            contract == OptimizedForwardRequest.TensorPackContract
                                ? OptimizedForwardRequest.TensorPackMediaType
                                : "application/json",
                            "outputs/" + name
                        )
                    )
                );
        }
    }

    internal OptimizedForwardProcessContext Process { get; }
    internal JsonObject Request => Process.Request;
    internal ConfigurationRecord Configuration { get; }
    internal ModelConfiguration Model { get; }
    internal OptimizerConfiguration Optimizer { get; }
    internal OptimizedExecution<float> Source { get; }
    internal float[] InputValues { get; }
    internal EngineRequest ParsedRequest =>
        ProtocolJson.DeserializeRequest(ProtocolJson.Canonicalize(JsonSerializer.SerializeToUtf8Bytes(Request)));
    internal static Dictionary<string, string?> SourceEnvironment =>
        new()
        {
            [SnapshotSourceContext.CommitEnvironmentVariable] = Environment.GetEnvironmentVariable(
                SnapshotSourceContext.CommitEnvironmentVariable
            ) ?? new string('1', 40),
            [SnapshotSourceContext.TreeEnvironmentVariable] = Environment.GetEnvironmentVariable(
                SnapshotSourceContext.TreeEnvironmentVariable
            ) ?? new string('2', 40),
        };

    internal Task<int> Run(
        IReadOnlyDictionary<string, string?>? environment = null,
        bool disableHardwareIntrinsics = false
    )
    {
        return Process.Run(disableHardwareIntrinsics, environment: environment ?? SourceEnvironment);
    }

    internal void WriteInput(float[] values)
    {
        Process.WritePack(
            "input",
            [OptimizedForwardProcessContext.Floating("input", [2, (ulong)Model.InputWidth], values)]
        );
    }

    internal void FreezeAll(bool frozen)
    {
        int count = checked((int)OptimizerCohortLayout.Create(ParameterShapePlan.Create(Model)).CohortCount);
        string[] values = frozen
            ? [.. Enumerable.Range(0, count).Select(value => value.ToString(CultureInfo.InvariantCulture))]
            : [];
        WriteArtifact(
            "freeze_selection",
            ProtocolJson.Canonicalize(JsonSerializer.SerializeToUtf8Bytes(new { frozen_cohort_ordinals = values })),
            ProtocolConstants.ContractId
        );
    }

    internal void WriteState<TStorage>(OptimizedExecution<TStorage> native)
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        using OptimizedExecutionCheckpoint checkpoint = native.DumpState();
        WriteArtifact(
            "parameters",
            PersistedExecutionInputs.ReadMember(checkpoint.OpenParameters),
            OptimizedForwardRequest.TensorPackContract
        );
        WriteArtifact(
            "optimizer_state",
            PersistedExecutionInputs.ReadMember(checkpoint.OpenOptimizerDescriptor),
            "kamerton:optimizer_state:1.0"
        );
        WriteArtifact(
            "optimizer_state_tensorpack",
            PersistedExecutionInputs.ReadMember(checkpoint.OpenOptimizerState),
            OptimizedForwardRequest.TensorPackContract
        );
        WriteArtifact(
            "neuron_reset_ledger",
            PersistedExecutionInputs.ReadMember(checkpoint.OpenGenerationLedger),
            "kamerton:optimizer_state:1.0"
        );
        WriteArtifact(
            "initialization_record",
            InitializationRecordCodec.Encode(checkpoint.InitializationRecord),
            "kamerton:initialization:1.0"
        );
    }

    internal void WriteArtifact(string role, byte[] bytes, string contract)
    {
        File.WriteAllBytes(Path.Combine(Process.DirectoryPath, role), bytes);
        JsonArray inputs = Request["inputs"]!.AsArray();
        JsonNode? old = inputs.SingleOrDefault(input => input!["name"]!.GetValue<string>() == role);
        if (old is not null)
        {
            inputs.Remove(old);
        }

        inputs.Add(
            JsonSerializer.SerializeToNode(
                new ArtifactReference(
                    role,
                    contract,
                    contract == OptimizedForwardRequest.TensorPackContract
                        ? OptimizedForwardRequest.TensorPackMediaType
                        : "application/json",
                    role,
                    bytes.Length.ToString(CultureInfo.InvariantCulture),
                    Convert.ToHexStringLower(SHA256.HashData(bytes))
                )
            )
        );
    }

    internal void ContinueFrom(OptimizedForwardProcessContext prior, bool includeReport = true)
    {
        using JsonDocument report = JsonDocument.Parse(File.ReadAllBytes(prior.ReportPath));
        foreach (JsonElement artifact in report.RootElement.GetProperty("outputs").EnumerateArray())
        {
            string name = artifact.GetProperty("name").GetString()!;
            if (name.StartsWith("next_", StringComparison.Ordinal) || name == "neuron_reset_event")
            {
                WriteArtifact(
                    name == "neuron_reset_event" ? "last_reset_event" : name[5..],
                    File.ReadAllBytes(prior.OutputPath(name)),
                    artifact.GetProperty("contract_id").GetString()!
                );
            }
        }

        foreach (JsonNode? input in prior.Request["inputs"]!.AsArray())
        {
            string name = input!["name"]!.GetValue<string>();
            if (
                name == "initialization_record"
                || (name == "last_reset_event" && prior.Request["verb"]!.GetValue<string>() != "reset-neurons")
            )
            {
                WriteArtifact(
                    name,
                    File.ReadAllBytes(Path.Combine(prior.DirectoryPath, input["path"]!.GetValue<string>())),
                    input["contract_id"]!.GetValue<string>()
                );
            }
        }

        if (includeReport)
        {
            WriteArtifact("parameter_state_report", File.ReadAllBytes(prior.ReportPath), ProtocolConstants.ContractId);
        }
    }

    internal OptimizedTrainingState<TStorage> NativeOwner<TStorage>()
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        using OptimizedExecutionCheckpoint initial = Source.DumpState();
        return OptimizedExecutionTestContext.Owner(
            OptimizedExecutionPublicConsumer.Resume<TStorage>(initial, Model, Process.Execution, Optimizer)
        );
    }

    internal OptimizedPhaseIdentity Phase()
    {
        EngineRequest request = ParsedRequest;
        return new OptimizedPhaseIdentity(
            ConfigurationCodec.ComputeSha256(ConfigurationCodec.Serialize(Configuration)),
            request.Inputs.Single(input => input.Name == "input"),
            request.Inputs.Single(input => input.Name == "target"),
            request.Inputs.Single(input => input.Name == "freeze_selection")
        );
    }

    internal FreezeSelection Freeze()
    {
        return OptimizedTrainingInputs.ReadFreeze(
            Path.Combine(Process.DirectoryPath, "request.json"),
            Phase().Freeze,
            ParameterShapePlan.Create(Model)
        );
    }

    internal TensorViewBinding Input<TStorage>()
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        return OptimizedExecutionTestContext.View<TStorage>(InputValues, 2, (ulong)Model.InputWidth);
    }

    internal TensorViewBinding Target<TStorage>()
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        return Configuration.WorkloadConfiguration!.LossIdentity == LossIdentity.MeanSquaredError
            ? OptimizedExecutionTestContext.Target<TStorage>(false)
            : OptimizedKernelTestContext.ContiguousClassIndex([1U, 0U], [2]);
    }

    internal static TensorPackRecord Record<TStorage>(string name, FloatTensor<TStorage> tensor)
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        FloatingTensorRecordSource<TStorage> source = new(name, tensor);
        using Stream payload = source.OpenPayloadSource();
        using MemoryStream bytes = new();
        payload.CopyTo(bytes);
        return new TensorPackRecord(name, source.DType, source.Dimensions.Span, bytes.ToArray());
    }

    public void Dispose()
    {
        Process.Dispose();
    }
}
