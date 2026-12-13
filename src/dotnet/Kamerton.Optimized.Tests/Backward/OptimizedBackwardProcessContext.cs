using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Threading.Tasks;
using Kamerton.Contracts.V1;
using Kamerton.Optimized.Tests.Forward;
using Kamerton.Optimized.Tests.TrainStep;

namespace Kamerton.Optimized.Tests.Backward;

/// <summary>Ordinary backward fixtures reuse the real graph inputs and existing process/publication harness.</summary>
internal sealed class OptimizedBackwardProcessContext : IDisposable
{
    internal OptimizedBackwardProcessContext(bool bfloat16 = false, bool crossEntropy = false, bool optimizer = false)
    {
        Process = new(bfloat16, crossEntropy ? "softmax_cross_entropy" : "mean_squared_error", optimizer);
        Configure(Process);
    }

    internal OptimizedForwardProcessContext Process { get; }

    internal Task<int> Run() => Run(environment: null, disableHardwareIntrinsics: false);

    internal Task<int> Run(
        IReadOnlyDictionary<string, string?>? environment = null,
        bool disableHardwareIntrinsics = false
    )
    {
        return Process.Run(
            disableHardwareIntrinsics,
            environment: environment ?? OptimizedTrainStepProcessContext.SourceEnvironment
        );
    }

    internal static void Configure(OptimizedForwardProcessContext process)
    {
        process.Request["verb"] = "backward";
        process.Request["expected_outputs"] = new JsonArray();
        process.DeclareOutput("backward_output");
        process.DeclareOutput("gradient_snapshot");
    }

    internal void WriteJson(string role, byte[] bytes)
    {
        File.WriteAllBytes(Path.Combine(Process.DirectoryPath, role), bytes);
        Process.Request["inputs"]!
            .AsArray()
            .Add(
                JsonSerializer.SerializeToNode(
                    new ArtifactReference(
                        role,
                        ProtocolConstants.ContractId,
                        "application/json",
                        role,
                        bytes.Length.ToString(CultureInfo.InvariantCulture),
                        Convert.ToHexStringLower(System.Security.Cryptography.SHA256.HashData(bytes))
                    )
                )
            );
    }

    internal JsonNode Input(string role)
    {
        return Process.Request["inputs"]!.AsArray().Single(input => input!["name"]!.GetValue<string>() == role)!;
    }

    internal static JsonElement ReadSnapshot(OptimizedForwardProcessContext process)
    {
        using JsonDocument report = JsonDocument.Parse(File.ReadAllBytes(process.ReportPath));
        return report.RootElement.GetProperty("provenance").GetProperty("snapshots")[0].Clone();
    }

    public void Dispose()
    {
        Process.Dispose();
    }
}
