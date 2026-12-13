using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Threading.Tasks;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Educational.Runner.Executions;
using Kamerton.Educational.Tests.Backward;
using Kamerton.Educational.Tests.Executions;
using Kamerton.Educational.Tests.Forward;
using Kamerton.Educational.Tests.Reset;
using Kamerton.Educational.Tests.Runner;
using Kamerton.TensorPack;
using Xunit;
using static Kamerton.Educational.Tests.Executions.EducationalExecutionTestContext;

namespace Kamerton.Educational.Tests.ApplyOptimizer;

/// <summary>
/// Actual backward/apply processes over a retained native initialization lineage; source IDs are UNIT-FIXTURE claims
/// only.
/// </summary>
internal sealed class ApplyOptimizerTestContext : IDisposable
{
    private bool resetBeforePreparation;

    internal ApplyOptimizerTestContext(bool bfloat16 = false, bool hybrid = false, bool reset = false)
    {
        Model = hybrid ? new(2, 64, 64, 1, 2, true, 1.0E-6) : EducationalExecutionTestContext.Model();
        OptimizerConfiguration optimizer = EducationalExecutionTestContext.Optimizer(hybrid);
        Native = InitializedTraining(Model, Execution(bfloat16), optimizer);
        resetBeforePreparation = reset;

        Backward = new(true, LossIdentity.MeanSquaredError, bfloat16);
        Apply = new(true, LossIdentity.MeanSquaredError, bfloat16);
        AdmittedConfiguration admitted = EducationalExecutionTestContext.Configuration(Model, optimizer, bfloat16);
        byte[] configuration = ConfigurationCodec.Serialize(
            new ConfigurationRecord(
                AdmittedConfiguration.ContractId,
                Model,
                new WorkloadConfiguration(2, LossIdentity.MeanSquaredError),
                optimizer,
                admitted.ExecutionConfiguration
            )
        );
        foreach (ForwardOperationTestContext context in new[] { Backward, Apply })
        {
            context.Request["configuration"] = JsonNode.Parse(configuration);
            context.Request["expected_outputs"] = new JsonArray();
        }

        Backward.Request["verb"] = "backward";
        Backward.DeclareOutput("backward_output");
        Backward.DeclareOutput("gradient_snapshot");
        Apply.Request["verb"] = "apply-optimizer";
        Apply.Request["inputs"] = new JsonArray();
        using EducationalExecutionCheckpoint checkpoint = Native.DumpState();
        SourceConfigurationSha256 = checkpoint.ConfigurationSha256;
        CopyCheckpoint(checkpoint);
        WriteFreeze([]);
    }

    private void CopyCheckpoint(EducationalExecutionCheckpoint checkpoint)
    {
        foreach (
            string role in new[]
            {
                "parameters",
                "optimizer_state",
                "optimizer_state_tensorpack",
                "neuron_reset_ledger",
            }
        )
        {
            using Stream stream = role switch
            {
                "parameters" => checkpoint.OpenParameters(),
                "optimizer_state" => checkpoint.OpenOptimizerDescriptor(),
                "optimizer_state_tensorpack" => checkpoint.OpenOptimizerState(),
                _ => checkpoint.OpenGenerationLedger(),
            };
            byte[] bytes = ReadAll(stream);
            bool tensorpack = role is "parameters" or "optimizer_state_tensorpack";
            string contract = tensorpack ? ForwardRequestContract.TensorPackContract : "kamerton:optimizer_state:1.0";
            string media = tensorpack ? ForwardRequestContract.TensorPackMediaType : "application/json";
            Apply.WriteArtifact(role, bytes, contract, media);
            Apply.Request["expected_outputs"]!
                .AsArray()
                .Add(
                    JsonSerializer.SerializeToNode(
                        new OutputDeclaration("next_" + role, contract, media, "outputs/next_" + role)
                    )
                );
            if (role == "parameters")
            {
                Backward.WriteArtifact(role, bytes, contract, media);
            }
        }

        Apply.WriteArtifact(
            "initialization_record",
            InitializationRecordCodec.Encode(checkpoint.InitializationRecord),
            "kamerton:initialization:1.0",
            "application/json"
        );
    }

    internal ModelConfiguration Model { get; }
    internal EducationalExecution Native { get; }
    internal ForwardOperationTestContext Backward { get; }
    internal ForwardOperationTestContext Apply { get; }
    internal string SourceConfigurationSha256 { get; private set; }

    internal async Task Prepare()
    {
        if (resetBeforePreparation)
        {
            using ResetOperationTestContext reset = new(this);
            BackwardCacheTestContext.RequireSuccess(reset.Context, await reset.Run());
            ContinueFromReset(reset.Context);
            resetBeforePreparation = false;
        }

        Backward.SaveRequest();
        BackwardCacheTestContext.RequireSuccess(
            Backward,
            await RunnerProcessParityTests.RunBuiltAppHost(
                Backward.DirectoryPath,
                "backward",
                BackwardCacheTestContext.FixtureEnvironment
            )
        );
        Apply.WriteArtifact(
            "gradient_snapshot",
            File.ReadAllBytes(Backward.OutputPath("gradient_snapshot")),
            ForwardRequestContract.TensorPackContract,
            ForwardRequestContract.TensorPackMediaType
        );
        Apply.WriteArtifact(
            "gradient_snapshot_report",
            File.ReadAllBytes(Backward.ReportPath),
            ProtocolConstants.ContractId,
            "application/json"
        );
    }

    internal void ContinueFrom(ApplyOptimizerTestContext prior, bool includeAuthority = true)
    {
        ReplaceStateFrom(prior.Apply);
        ArtifactReference record = prior.Input("initialization_record");
        Apply.WriteArtifact(
            record.Name,
            File.ReadAllBytes(Path.Combine(prior.Apply.DirectoryPath, record.Path)),
            record.ContractId,
            record.MediaType
        );
        ArtifactReference? reset = prior.Apply.Request["inputs"]!
            .AsArray()
            .Select(input => input!.Deserialize<ArtifactReference>()!)
            .SingleOrDefault(input => input.Name == "last_reset_event");
        if (reset is not null)
        {
            Apply.WriteArtifact(
                reset.Name,
                File.ReadAllBytes(Path.Combine(prior.Apply.DirectoryPath, reset.Path)),
                reset.ContractId,
                reset.MediaType
            );
        }

        if (includeAuthority)
        {
            Backward.WriteArtifact(
                "parameter_state_report",
                File.ReadAllBytes(prior.Apply.ReportPath),
                ProtocolConstants.ContractId,
                "application/json"
            );
        }
    }

    internal void ContinueFromReset(ForwardOperationTestContext reset)
    {
        ReplaceStateFrom(reset);
        byte[] resetBytes = File.ReadAllBytes(reset.OutputPath("neuron_reset_event"));
        Apply.WriteArtifact("last_reset_event", resetBytes, ProtocolConstants.ContractId, "application/json");
        Backward.WriteArtifact("last_reset_event", resetBytes, ProtocolConstants.ContractId, "application/json");
        Backward.WriteArtifact(
            "parameter_state_report",
            File.ReadAllBytes(reset.ReportPath),
            ProtocolConstants.ContractId,
            "application/json"
        );
    }

    private void ReplaceStateFrom(ForwardOperationTestContext prior)
    {
        foreach (
            string role in new[]
            {
                "parameters",
                "optimizer_state",
                "optimizer_state_tensorpack",
                "neuron_reset_ledger",
            }
        )
        {
            ArtifactReference original = Input(role);
            byte[] bytes = File.ReadAllBytes(prior.OutputPath("next_" + role));
            Apply.WriteArtifact(role, bytes, original.ContractId, original.MediaType);
            if (role == "parameters")
            {
                Backward.WriteArtifact(role, bytes, original.ContractId, original.MediaType);
            }
        }

        using JsonDocument descriptor = JsonDocument.Parse(File.ReadAllBytes(prior.OutputPath("next_optimizer_state")));
        SourceConfigurationSha256 = descriptor.RootElement.GetProperty("configuration_sha256").GetString()!;
    }

    internal void WriteFreeze(string[] frozen)
    {
        Apply.WriteArtifact(
            "freeze_selection",
            ProtocolJson.Canonicalize(JsonSerializer.SerializeToUtf8Bytes(new { frozen_cohort_ordinals = frozen })),
            ProtocolConstants.ContractId,
            "application/json"
        );
    }

    internal async Task<RunnerProcessParityTests.ProcessResult> Run()
    {
        Apply.SaveRequest();
        return await RunnerProcessParityTests.RunBuiltAppHost(Apply.DirectoryPath, "apply-optimizer");
    }

    internal Dictionary<string, TensorPackRecord> ReadPack(string name)
    {
        using JsonDocument report = JsonDocument.Parse(File.ReadAllBytes(Apply.ReportPath));
        JsonElement artifact = report
            .RootElement.GetProperty("outputs")
            .EnumerateArray()
            .Single(output => output.GetProperty("name").GetString() == name);
        byte[] bytes = File.ReadAllBytes(Apply.OutputPath(name));
        Assert.Equal(
            bytes.Length.ToString(CultureInfo.InvariantCulture),
            artifact.GetProperty("byte_count").GetString()
        );
        return TensorPackCodec
            .ReadTensorPack(
                bytes,
                artifact.GetProperty("sha256").GetString()!,
                new TensorPackResourceBudget((ulong)bytes.Length, (uint)bytes.Length, (ulong)bytes.Length)
            )
            .ToDictionary(record => record.Name, StringComparer.Ordinal);
    }

    internal void MutateJson(string role, Action<JsonObject> mutation)
    {
        JsonObject value = JsonNode.Parse(File.ReadAllBytes(Path.Combine(Apply.DirectoryPath, role)))!.AsObject();
        mutation(value);
        ArtifactReference artifact = Input(role);
        Apply.WriteArtifact(
            role,
            ProtocolJson.Canonicalize(Encoding.UTF8.GetBytes(value.ToJsonString())),
            artifact.ContractId,
            artifact.MediaType
        );
    }

    internal ArtifactReference Input(string role)
    {
        return Apply.Request["inputs"]!
            .AsArray()
            .Single(input => input!["name"]!.GetValue<string>() == role)!
            .Deserialize<ArtifactReference>()!;
    }

    internal static byte[] ReadAll(Stream source)
    {
        using MemoryStream copy = new();
        source.CopyTo(copy);
        return copy.ToArray();
    }

    public void Dispose()
    {
        Backward.Dispose();
        Apply.Dispose();
    }
}
