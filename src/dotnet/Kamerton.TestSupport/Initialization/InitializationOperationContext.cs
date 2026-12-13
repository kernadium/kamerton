using System;
using System.Globalization;
using System.IO;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Threading.Tasks;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.RunnerSupport.Initialization;
using Xunit;

namespace Kamerton.TestSupport.Initialization;

/// <summary>
/// One ordinary initialization request with its seed input, written to a fresh test folder. Written once; each engine's
/// subclass supplies its request template, its configuration, its entrypoints and its native initialization call.
/// </summary>
internal abstract class InitializationOperationContext : IDisposable
{
    private readonly JsonObject request;
    private readonly JsonObject initializationInput;
    private readonly bool training;

    /// <summary>Writes the request and the seed input into the engine's fresh folder.</summary>
    /// <param name="training">Whether the request declares the optimizer state outputs.</param>
    /// <param name="directoryPath">The fresh folder of this request.</param>
    /// <param name="reportPath">The path the report is written to.</param>
    /// <param name="requestJson">The engine's request template.</param>
    /// <param name="configurationJson">The serialized (UTF-8 JSON) configuration the request carries.</param>
    protected InitializationOperationContext(
        bool training,
        string directoryPath,
        string reportPath,
        string requestJson,
        byte[] configurationJson
    )
    {
        this.training = training;
        DirectoryPath = directoryPath;
        ReportPath = reportPath;
        request = JsonNode.Parse(requestJson)!.AsObject();
        request["verb"] = "init";
        request["configuration"] = JsonNode.Parse(configurationJson);
        initializationInput = JsonNode.Parse("{\"parameter_seed\":\"0x0000000000000123\"}")!.AsObject();
        JsonArray outputs = [];
        foreach (string name in InitializationRequestContract.OutputNames(training))
        {
            bool tensorpack = name is "initial_parameters" or "initial_optimizer_state_tensorpack";
            outputs.Add(
                JsonSerializer.SerializeToNode(
                    new OutputDeclaration(
                        name,
                        tensorpack ? "kamerton:tensorpack:1.0"
                            : name == "initialization_record" ? "kamerton:initialization:1.0"
                            : "kamerton:optimizer_state:1.0",
                        tensorpack ? "application/vnd.kamerton.tensorpack.v1" : "application/json",
                        $"outputs/{name}"
                    )
                )
            );
        }

        request["expected_outputs"] = outputs;
        WriteInputs();
    }

    internal string DirectoryPath { get; }

    internal string ReportPath { get; }

    internal string OutputPath(string name)
    {
        return Path.Combine(DirectoryPath, "outputs", name);
    }

    /// <summary>Runs the engine's initialization entrypoint in this process and returns its exit code.</summary>
    internal abstract int Run();

    /// <summary>Runs the engine's built initialization executable with a child-only temporary folder.</summary>
    internal abstract Task<(int ExitCode, string StandardOutput, string StandardError)> RunBuiltProcessAsync(
        string temporaryDirectory
    );

    /// <summary>Runs the engine's native initialization of this request's model and seed.</summary>
    protected abstract InitializationRecord InitializeNative(
        bool training,
        OutputDeclaration parameterOutput,
        Stream parameterDestination,
        OutputDeclaration stateOutput,
        Stream stateDestination
    );

    internal void Mutate(string mutation)
    {
        switch (mutation)
        {
            case "unknown-field":
                initializationInput["unknown"] = true;
                break;
            case "seed":
                initializationInput["parameter_seed"] = "291";
                break;
            case "configuration":
                request["configuration"]!["model_configuration"]!["parameter_seed"] = "0x0000000000000124";
                break;
            case "output-order":
                request["expected_outputs"]![0]!["name"] = "wrong_output";
                break;
            case "extent":
            case "digest":
                break;
            default:
                throw new ArgumentOutOfRangeException(nameof(mutation));
        }

        WriteInputs();
        if (mutation == "extent")
        {
            File.AppendAllText(Path.Combine(DirectoryPath, "input.json"), " ");
        }
        else if (mutation == "digest")
        {
            request["inputs"]![0]!["sha256"] = new string('0', 64);
            File.WriteAllBytes(Path.Combine(DirectoryPath, "request.json"), Canonical(request));
        }
    }

    internal void AssertNativeOutputs()
    {
        using JsonDocument report = JsonDocument.Parse(File.ReadAllBytes(ReportPath));
        Assert.Equal("success", report.RootElement.GetProperty("status").GetString());
        Runner.CapabilityReportAssertions.RequireCurrentProvenance(report.RootElement);
        Assert.Equal(training ? 5 : 2, report.RootElement.GetProperty("outputs").GetArrayLength());
        Assert.Equal(
            JsonValueKind.Null,
            report.RootElement.GetProperty("provenance").GetProperty("source_state_configuration_sha256").ValueKind
        );
        using MemoryStream parameters = new();
        using MemoryStream state = new();
        OutputDeclaration parameterOutput = new(
            "initial_parameters",
            "kamerton:tensorpack:1.0",
            "application/vnd.kamerton.tensorpack.v1",
            "outputs/initial_parameters"
        );
        OutputDeclaration stateOutput = new(
            "initial_optimizer_state_tensorpack",
            "kamerton:tensorpack:1.0",
            "application/vnd.kamerton.tensorpack.v1",
            "outputs/initial_optimizer_state_tensorpack"
        );
        InitializationRecord native = InitializeNative(training, parameterOutput, parameters, stateOutput, state);
        Assert.Equal(parameters.ToArray(), File.ReadAllBytes(OutputPath("initial_parameters")));
        Assert.Equal(InitializationRecordCodec.Encode(native), File.ReadAllBytes(OutputPath("initialization_record")));
        if (training)
        {
            Assert.Equal(state.ToArray(), File.ReadAllBytes(OutputPath("initial_optimizer_state_tensorpack")));
        }
    }

    public void Dispose()
    {
        Directory.Delete(DirectoryPath, recursive: true);
    }

    private void WriteInputs()
    {
        byte[] bytes = Canonical(initializationInput);
        File.WriteAllBytes(Path.Combine(DirectoryPath, "input.json"), bytes);
        request["inputs"] = new JsonArray(
            JsonSerializer.SerializeToNode(
                new
                {
                    name = "initialization_input",
                    contract_id = ProtocolConstants.ContractId,
                    media_type = "application/json",
                    path = "input.json",
                    byte_count = bytes.Length.ToString(CultureInfo.InvariantCulture),
                    sha256 = Convert.ToHexStringLower(SHA256.HashData(bytes)),
                }
            )
        );
        File.WriteAllBytes(Path.Combine(DirectoryPath, "request.json"), Canonical(request));
    }

    private static byte[] Canonical(JsonNode value)
    {
        return ProtocolJson.Canonicalize(Encoding.UTF8.GetBytes(value.ToJsonString()));
    }
}
