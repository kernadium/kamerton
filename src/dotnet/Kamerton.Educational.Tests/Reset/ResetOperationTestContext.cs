using System;
using System.IO;
using System.Linq;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Threading.Tasks;
using Kamerton.Contracts.V1;
using Kamerton.Educational.Tests.ApplyOptimizer;
using Kamerton.Educational.Tests.Forward;
using Kamerton.Educational.Tests.Runner;

namespace Kamerton.Educational.Tests.Reset;

/// <summary>
/// Existing actual-process fixture over explicit state; no reset event or producer report is fabricated.
/// </summary>
internal sealed class ResetOperationTestContext : IDisposable
{
    internal ResetOperationTestContext(ApplyOptimizerTestContext source)
    {
        Context = new();
        Context.AdoptRequestEnvelope(source.Apply, "reset-neurons", static name =>
            name
                is "parameters"
                    or "optimizer_state"
                    or "optimizer_state_tensorpack"
                    or "neuron_reset_ledger"
                    or "initialization_record"
                    or "last_reset_event"
        );
        Context.Request["configuration"]!["workload_configuration"] = null;

        JsonNode? report = source.Backward.Request["inputs"]!
            .AsArray()
            .SingleOrDefault(input => input!["name"]!.GetValue<string>() == "parameter_state_report");
        if (report is not null)
        {
            Context.CopyArtifactFrom(source.Backward, report.Deserialize<ArtifactReference>()!);
        }

        Context.Request["expected_outputs"]!
            .AsArray()
            .Add(
                JsonSerializer.SerializeToNode(
                    new OutputDeclaration(
                        "neuron_reset_event",
                        ProtocolConstants.ContractId,
                        "application/json",
                        "outputs/neuron_reset_event"
                    )
                )
            );
        WriteSelection("{\"selected_coordinates\":[{\"block_number\":\"0\",\"intermediate_index\":\"0\"}]}");
    }

    internal ForwardOperationTestContext Context { get; }

    internal void WriteSelection(string value)
    {
        Context.WriteArtifact(
            "reset_selection",
            ProtocolJson.Canonicalize(Encoding.UTF8.GetBytes(value)),
            ProtocolConstants.ContractId,
            "application/json"
        );
    }

    internal async Task<RunnerProcessParityTests.ProcessResult> Run()
    {
        Context.SaveRequest();
        return await RunnerProcessParityTests.RunBuiltAppHost(Context.DirectoryPath, "reset-neurons");
    }

    internal void MutateJson(string role, Action<JsonObject> mutation)
    {
        ArtifactReference input = Context.Request["inputs"]!
            .AsArray()
            .Single(node => node!["name"]!.GetValue<string>() == role)!
            .Deserialize<ArtifactReference>()!;
        JsonObject value = JsonNode
            .Parse(File.ReadAllBytes(Path.Combine(Context.DirectoryPath, input.Path)))!
            .AsObject();
        mutation(value);
        Context.WriteArtifact(
            role,
            ProtocolJson.Canonicalize(Encoding.UTF8.GetBytes(value.ToJsonString())),
            input.ContractId,
            input.MediaType
        );
    }

    public void Dispose()
    {
        Context.Dispose();
    }
}
