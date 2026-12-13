using System;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Threading.Tasks;
using Kamerton.Contracts.V1;
using Kamerton.Optimized.Runner;
using Kamerton.Optimized.Runner.Forward;
using Kamerton.Optimized.Tests.Forward;
using Kamerton.Optimized.Tests.TrainStep;
using Kamerton.RunnerSupport;
using Kamerton.RunnerSupport.Admission;

namespace Kamerton.Optimized.Tests.Train;

/// <summary>Finite ordinary train requests over the existing real initial-state process fixture.</summary>
internal sealed class OptimizedTrainProcessContext : IDisposable
{
    internal OptimizedTrainProcessContext(
        bool bfloat16 = false,
        bool hybrid = false,
        bool crossEntropy = false,
        int count = 1
    )
    {
        Step = new(bfloat16, hybrid, crossEntropy);
        Process.Request["verb"] = "train";
        JsonArray inputs = Process.Request["inputs"]!.AsArray();
        foreach (string role in new[] { "input", "target" })
        {
            JsonNode source = inputs.Single(input => input!["name"]!.GetValue<string>() == role)!;
            inputs.Remove(source);
            for (int ordinal = 0; ordinal < count; ordinal++)
            {
                string name = Role(ordinal, role);
                Step.WriteArtifact(
                    name,
                    File.ReadAllBytes(Path.Combine(Process.DirectoryPath, role)),
                    OptimizedForwardRequest.TensorPackContract
                );
            }
        }

        Process.Request["expected_outputs"] = new JsonArray([
            .. Process.Request["expected_outputs"]!
                .AsArray()
                .Where(output => output!["name"]!.GetValue<string>().StartsWith("next_", StringComparison.Ordinal))
                .Select(output => output!.DeepClone()),
        ]);
    }

    internal OptimizedTrainStepProcessContext Step { get; }
    internal OptimizedForwardProcessContext Process => Step.Process;

    internal Task<int> Run()
    {
        return Step.Run();
    }

    internal OptimizedRunnerDispatchRequest AdmitDispatch()
    {
        byte[] bytes = ProtocolJson.Canonicalize(JsonSerializer.SerializeToUtf8Bytes(Process.Request));
        string path = Path.Combine(Process.DirectoryPath, "request.json");
        File.WriteAllBytes(path, bytes);
        EngineRequest request = ProtocolJson.DeserializeRequest(bytes);
        ArtifactPath.AuthenticateInputs(path, request);
        return new(
            new RunnerInvocation("train", path, Process.ReportPath),
            request,
            ProtocolJson.CanonicalSha256(bytes),
            ArtifactPath.ResolveOutputPlan(path, Process.ReportPath, request),
            Process.Execution
        );
    }

    internal void SetTarget(int ordinal, float[] values)
    {
        Process.WritePack(Role(ordinal, "target"), [OptimizedForwardProcessContext.Floating("target", [2, 2], values)]);
    }

    internal OptimizedPhaseIdentity Phase(int ordinal)
    {
        return new(
            Kamerton.Optimized.Configuration.ConfigurationCodec.ComputeSha256(
                Kamerton.Optimized.Configuration.ConfigurationCodec.Serialize(Step.Configuration)
            ),
            Step.ParsedRequest.Inputs.Single(input => input.Name == Role(ordinal, "input")),
            Step.ParsedRequest.Inputs.Single(input => input.Name == Role(ordinal, "target")),
            Step.ParsedRequest.Inputs.Single(input => input.Name == "freeze_selection")
        );
    }

    internal static string Role(int ordinal, string role)
    {
        return "step_" + ordinal.ToString("D8", CultureInfo.InvariantCulture) + "_" + role;
    }

    public void Dispose()
    {
        Step.Dispose();
    }
}
