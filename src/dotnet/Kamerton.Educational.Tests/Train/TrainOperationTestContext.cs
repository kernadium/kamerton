using System;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Threading.Tasks;
using Kamerton.Contracts.V1;
using Kamerton.Educational.Runner;
using Kamerton.Educational.Runner.Executions;
using Kamerton.Educational.Tests.ApplyOptimizer;
using Kamerton.Educational.Tests.Forward;
using Kamerton.Educational.Tests.Runner;
using Kamerton.Educational.Tests.TrainStep;
using Kamerton.RunnerSupport;
using Kamerton.RunnerSupport.Admission;
using Kamerton.TensorPack;

namespace Kamerton.Educational.Tests.Train;

/// <summary>Train fixture using the existing native initialization, ordinary batch and executable harness.</summary>
internal sealed class TrainOperationTestContext : IDisposable
{
    private readonly TrainStepOperationTestContext single;

    internal TrainOperationTestContext(ApplyOptimizerTestContext source, int stepCount = 1)
    {
        single = new(source);
        Context.Request["verb"] = "train";
        JsonArray inputs = Context.Request["inputs"]!.AsArray();
        foreach (string role in new[] { "input", "target" })
        {
            ArtifactReference artifact = inputs
                .Single(input => input!["name"]!.GetValue<string>() == role)!
                .Deserialize<ArtifactReference>()!;
            inputs.Remove(inputs.Single(input => input!["name"]!.GetValue<string>() == role));
            byte[] bytes = File.ReadAllBytes(Path.Combine(Context.DirectoryPath, role));
            for (int ordinal = 0; ordinal < stepCount; ordinal++)
            {
                Context.WriteArtifact(Role(ordinal, role), bytes, artifact.ContractId, artifact.MediaType);
            }
        }

        JsonArray outputs = Context.Request["expected_outputs"]!.AsArray();
        foreach (
            JsonNode? output in outputs
                .Where(output => !output!["name"]!.GetValue<string>().StartsWith("next_", StringComparison.Ordinal))
                .ToArray()
        )
        {
            outputs.Remove(output);
        }
    }

    internal ForwardOperationTestContext Context => single.Context;

    internal void SetTarget(int ordinal, float[] values)
    {
        Context.WritePack(Role(ordinal, "target"), [ForwardOperationTestContext.Floating("target", [2, 2], values)]);
    }

    internal void ContinueFrom(ForwardOperationTestContext prior)
    {
        single.ContinueFrom(prior);
    }

    internal async Task<RunnerProcessParityTests.ProcessResult> Run()
    {
        Context.SaveRequest();
        return await RunnerProcessParityTests.RunBuiltAppHost(Context.DirectoryPath, "train");
    }

    internal RunnerDispatchRequest AdmitDispatch()
    {
        Context.SaveRequest();
        string path = Path.Combine(Context.DirectoryPath, "request.json");
        byte[] bytes = File.ReadAllBytes(path);
        EngineRequest request = RegisteredRunnerOperations.ParseRequest(new RunnerParseRequestInput(bytes));
        ArtifactPath.AuthenticateInputs(path, request);
        return new RunnerDispatchRequest(
            new RunnerInvocation("train", path, Context.ReportPath),
            request,
            ProtocolJson.CanonicalSha256(bytes),
            ArtifactPath.ResolveOutputPlan(path, Context.ReportPath, request),
            ExecutionConfigurationMapper.FromProtocol(request.RequestedExecution)
        );
    }

    internal static string Role(int ordinal, string role)
    {
        return "step_" + ordinal.ToString("D8", CultureInfo.InvariantCulture) + "_" + role;
    }

    internal static float ReadLoss(ForwardOperationTestContext step)
    {
        using JsonDocument report = JsonDocument.Parse(File.ReadAllBytes(step.ReportPath));
        JsonElement reference = report
            .RootElement.GetProperty("outputs")
            .EnumerateArray()
            .Single(output => output.GetProperty("name").GetString() == "backward_output");
        byte[] bytes = File.ReadAllBytes(step.OutputPath("backward_output"));
        TensorPackRecord loss = TensorPackCodec
            .ReadTensorPack(
                bytes,
                reference.GetProperty("sha256").GetString()!,
                new TensorPackResourceBudget((ulong)bytes.Length, 2, (ulong)bytes.Length)
            )
            .Single(record => record.Name == "loss");
        return Xunit.Assert.Single(ForwardOperationTestContext.Values(loss));
    }

    public void Dispose()
    {
        single.Dispose();
    }
}
