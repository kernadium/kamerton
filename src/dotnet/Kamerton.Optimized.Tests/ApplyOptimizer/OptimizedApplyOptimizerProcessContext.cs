using System;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Threading.Tasks;
using Kamerton.Contracts.V1;
using Kamerton.Optimized.Runner.Forward;
using Kamerton.Optimized.Tests.Backward;
using Kamerton.Optimized.Tests.TrainStep;

namespace Kamerton.Optimized.Tests.ApplyOptimizer;

/// <summary>
/// Real separately executed producer and consumer; apply has no source batch artifacts or graph invocation.
/// </summary>
internal sealed class OptimizedApplyOptimizerProcessContext : IDisposable
{
    internal OptimizedApplyOptimizerProcessContext(
        bool bfloat16 = false,
        bool hybrid = false,
        bool crossEntropy = false
    )
    {
        Producer = new(bfloat16, hybrid, crossEntropy);
        Consumer = new(bfloat16, hybrid, crossEntropy);
        Consumer.Request["verb"] = "apply-optimizer";
        foreach (string role in new[] { "input", "target" })
        {
            RemoveInput(role);
            File.Delete(Path.Combine(Consumer.Process.DirectoryPath, role));
        }

        Consumer.Request["expected_outputs"] = new JsonArray([
            .. Consumer.Request["expected_outputs"]!
                .AsArray()
                .Where(output => output!["name"]!.GetValue<string>().StartsWith("next_", StringComparison.Ordinal))
                .Select(output => output!.DeepClone()),
        ]);
    }

    internal OptimizedTrainStepProcessContext Producer { get; }
    internal OptimizedTrainStepProcessContext Consumer { get; }
    internal JsonObject Report { get; private set; } = null!;

    internal async Task<int> Produce(bool backward = false)
    {
        if (backward)
        {
            OptimizedBackwardProcessContext.Configure(Producer.Process);
            Producer.Request["inputs"] = new JsonArray([
                .. Producer.Request["inputs"]!
                    .AsArray()
                    .Where(input =>
                        input!["name"]!.GetValue<string>()
                            is "parameters"
                                or "input"
                                or "target"
                                or "parameter_state_report"
                                or "last_reset_event"
                    )
                    .Select(input => input!.DeepClone()),
            ]);
        }

        int exit = await Producer.Run();
        if (exit == 0)
        {
            Consumer.WriteArtifact(
                "gradient_snapshot",
                File.ReadAllBytes(Producer.Process.OutputPath("gradient_snapshot")),
                OptimizedForwardRequest.TensorPackContract
            );
            Report = JsonNode.Parse(File.ReadAllBytes(Producer.Process.ReportPath))!.AsObject();
            WriteReport();
        }

        return exit;
    }

    internal void WriteReport()
    {
        Consumer.WriteArtifact(
            "gradient_snapshot_report",
            ProtocolJson.Canonicalize(JsonSerializer.SerializeToUtf8Bytes(Report)),
            ProtocolConstants.ContractId
        );
    }

    internal void RemoveInput(string role)
    {
        JsonArray inputs = Consumer.Request["inputs"]!.AsArray();
        inputs.Remove(inputs.Single(input => input!["name"]!.GetValue<string>() == role));
    }

    public void Dispose()
    {
        Consumer.Dispose();
        Producer.Dispose();
    }
}
