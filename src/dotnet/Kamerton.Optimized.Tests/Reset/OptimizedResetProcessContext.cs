using System;
using System.Linq;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Kamerton.Contracts.V1;
using Kamerton.Optimized.Tests.Forward;
using Kamerton.Optimized.Tests.TrainStep;

namespace Kamerton.Optimized.Tests.Reset;

/// <summary>Ordinary reset envelope over existing actual initialization/process fixtures.</summary>
internal sealed class OptimizedResetProcessContext : IDisposable
{
    internal OptimizedResetProcessContext(bool bfloat16 = false, bool hybrid = false)
    {
        State = new OptimizedTrainStepProcessContext(bfloat16, hybrid);
        Request["verb"] = "reset-neurons";
        Request["configuration"]!["workload_configuration"] = null;
        JsonArray inputs = Request["inputs"]!.AsArray();
        foreach (string role in new[] { "input", "target", "freeze_selection" })
        {
            inputs.Remove(inputs.Single(input => input!["name"]!.GetValue<string>() == role));
        }

        JsonArray outputs = Request["expected_outputs"]!.AsArray();
        foreach (string role in new[] { "output", "backward_output", "gradient_snapshot" })
        {
            outputs.Remove(outputs.Single(output => output!["name"]!.GetValue<string>() == role));
        }

        outputs.Add(
            JsonSerializer.SerializeToNode(
                new OutputDeclaration(
                    "neuron_reset_event",
                    ProtocolConstants.ContractId,
                    "application/json",
                    "outputs/neuron_reset_event"
                )
            )
        );
        Selection(
            "{\"selected_coordinates\":[{\"block_number\":\"0\",\"intermediate_index\":\"0\"},{\"block_number\":\"0\",\"intermediate_index\":\"1\"}]}"
        );
    }

    internal OptimizedTrainStepProcessContext State { get; }
    internal OptimizedForwardProcessContext Process => State.Process;
    internal JsonObject Request => State.Request;

    internal void Selection(string text)
    {
        State.WriteArtifact("reset_selection", Encoding.UTF8.GetBytes(text), ProtocolConstants.ContractId);
    }

    public void Dispose()
    {
        State.Dispose();
    }
}
