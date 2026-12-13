using System;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.ComponentModel;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Numerics;
using System.Runtime.InteropServices;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Threading.Tasks;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Optimized.Configuration;
using Kamerton.Optimized.Kernels;
using Kamerton.Optimized.Runner;
using Kamerton.Optimized.Runner.Executions;
using Kamerton.Optimized.Runner.Forward;
using Kamerton.Optimized.Tests.Capability;
using Kamerton.Optimized.Tests.Executions;
using Kamerton.Optimized.Tests.Graph;
using Kamerton.Optimized.Tests.Optimizer;
using Kamerton.TensorPack;
using Kamerton.TestSupport.ActivationCache;
using Xunit;

namespace Kamerton.Optimized.Tests.Forward;

/// <summary>
/// Real dotnet_optimized process fixture over existing independent native graph inputs and neutral codecs.
/// </summary>
internal sealed partial class OptimizedForwardProcessContext : IActivationCacheProcessContext
{
    internal OptimizedForwardProcessContext(
        bool bfloat16 = false,
        string? loss = "mean_squared_error",
        bool optimizer = false
    )
    {
        DirectoryPath = OptimizedRunnerTestContext.CreateDirectory();
        ReportPath = OptimizedRunnerTestContext.PrepareReport(DirectoryPath);
        Execution = bfloat16 ? ExecutionConfigurations.BFloat16Route : ExecutionConfigurations.Float32Route;
        Model = OptimizedExecutionTestContext.Model();
        Workload = new(
            2,
            loss is null ? null
                : loss == "mean_squared_error" ? LossIdentity.MeanSquaredError
                : LossIdentity.SoftmaxCrossEntropy
        );
        ConfigurationRecord configuration = ConfigurationRecord.Create(
            Model,
            Workload,
            optimizer ? OptimizerFacadeTestContext.Optimizer() : null,
            Execution
        );
        Request = JsonNode.Parse(OptimizedRunnerTestContext.RequestJson)!.AsObject();
        Request["verb"] = "forward";
        Request["requested_execution"] = JsonSerializer.SerializeToNode(Execution);
        Request["configuration"] = JsonNode.Parse(ConfigurationCodec.Serialize(configuration));
        WritePack(
            "parameters",
            [
                .. OptimizedExecutionTestContext
                    .Parameters(Model)
                    .OrderBy(pair => pair.Key, StringComparer.Ordinal)
                    .Select(pair =>
                        Floating(pair.Key, pair.Value.Shape.Dimensions.ToArray(), pair.Value.Values.ToArray())
                    ),
            ]
        );
        WritePack("input", [Floating("input", [2, 2], OptimizedGraphKnownAnswerData.Input)]);
        if (loss is not null)
        {
            WritePack(
                "target",
                [
                    loss == "mean_squared_error"
                        ? Floating("target", [2, 2], OptimizedGraphKnownAnswerData.MeanSquaredErrorTarget)
                        : Classes([1U, 0U]),
                ]
            );
        }

        DeclareOutput("output");
        if (loss is not null)
        {
            DeclareOutput("loss");
        }
    }

    public string DirectoryPath { get; }
    public string ReportPath { get; }
    public JsonObject Request { get; }
    internal ModelConfiguration Model { get; }
    internal WorkloadConfiguration Workload { get; }
    internal ExecutionConfiguration Execution { get; }

    // Linux fixture creation only: no subprocess or host PATH is required by the closed test child.
    [LibraryImport("libc", EntryPoint = "mkfifo", StringMarshalling = StringMarshalling.Utf8, SetLastError = true)]
    [DefaultDllImportSearchPaths(DllImportSearchPath.SafeDirectories)]
    private static partial int MakeFifo(string path, uint mode);

    internal static void CreateFifo(string path)
    {
        uint mode = (uint)(UnixFileMode.UserRead | UnixFileMode.UserWrite); // POSIX0600.
        if (MakeFifo(path, mode) != 0)
        {
            throw new Win32Exception(Marshal.GetLastPInvokeError(), "Linux FIFO fixture creation failed.");
        }
    }

    public string OutputPath(string name)
    {
        return Path.Combine(DirectoryPath, "outputs", name);
    }

    public void DeclareOutput(string name)
    {
        Request["expected_outputs"]!
            .AsArray()
            .Add(
                JsonSerializer.SerializeToNode(
                    new OutputDeclaration(
                        name,
                        OptimizedForwardRequest.TensorPackContract,
                        OptimizedForwardRequest.TensorPackMediaType,
                        "outputs/" + name
                    )
                )
            );
    }

    internal void WritePack(string role, TensorPackRecord[] records)
    {
        WriteArtifact(
            role,
            Pack(records),
            OptimizedForwardRequest.TensorPackContract,
            OptimizedForwardRequest.TensorPackMediaType
        );
    }

    public void WriteArtifact(string role, byte[] bytes, string contract, string media)
    {
        File.WriteAllBytes(Path.Combine(DirectoryPath, role), bytes);
        JsonArray inputs = Request["inputs"]!.AsArray();
        JsonNode? prior = inputs.SingleOrDefault(input => input!["name"]!.GetValue<string>() == role);
        if (prior is not null)
        {
            inputs.Remove(prior);
        }

        inputs.Add(
            JsonSerializer.SerializeToNode(
                new ArtifactReference(
                    role,
                    contract,
                    media,
                    role,
                    bytes.Length.ToString(CultureInfo.InvariantCulture),
                    TensorPackCodec.HashTensorPack(bytes)
                )
            )
        );
    }

    internal async Task<int> Run(
        bool disableHardwareIntrinsics = false,
        bool direct = false,
        IReadOnlyDictionary<string, string?>? environment = null
    )
    {
        string path = Path.Combine(DirectoryPath, "request.json");
        File.WriteAllBytes(path, ProtocolJson.Canonicalize(JsonSerializer.SerializeToUtf8Bytes(Request)));
        string[] arguments = [Request["verb"]!.GetValue<string>(), "--request", path, "--report", ReportPath];
        if (direct)
        {
            return OptimizedRunnerHost.Run(arguments);
        }

        ProcessStartInfo start = new(OptimizedCapabilityRun.CanonicalExecutable())
        {
            UseShellExecute = false,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            WorkingDirectory = DirectoryPath,
        };
        foreach (string argument in arguments)
        {
            start.ArgumentList.Add(argument);
        }

        if (disableHardwareIntrinsics)
        {
            start.Environment["DOTNET_EnableHWIntrinsic"] = "0";
        }

        if (environment is not null)
        {
            foreach ((string name, string? value) in environment)
            {
                start.Environment[name] = value;
            }
        }

        using Process process = Process.Start(start)
            ?? throw new InvalidOperationException("dotnet_optimized forward apphost did not start.");
        Task<string> stdout = process.StandardOutput.ReadToEndAsync(TestContext.Current.CancellationToken);
        Task<string> stderr = process.StandardError.ReadToEndAsync(TestContext.Current.CancellationToken);
        if (!process.WaitForExit(10_000))
        {
            process.Kill(entireProcessTree: true);
            if (!process.WaitForExit(5_000))
            {
                throw new TimeoutException("dotnet_optimized forward did not join after termination.");
            }
            throw new TimeoutException("dotnet_optimized forward exceeded ten seconds.");
        }

        Assert.Empty(await stdout);
        Assert.Empty(await stderr);
        return process.ExitCode;
    }

    internal Dictionary<string, byte[]> InputBytes()
    {
        return Directory
            .GetFiles(DirectoryPath)
            .Where(path => Path.GetFileName(path) != "request.json")
            .ToDictionary(path => path, File.ReadAllBytes, StringComparer.Ordinal);
    }

    internal static byte[] Pack(TensorPackRecord[] records)
    {
        return TensorPackCodec.WriteTensorPack(records);
    }

    internal static TensorPackRecord Floating(string name, ulong[] shape, float[] values)
    {
        byte[] bytes = new byte[values.Length * sizeof(float)];
        TensorPackRecordPayload.EncodeBinary32(values, bytes);
        return new(name, ElementDType.Binary32, shape, bytes);
    }

    internal static TensorPackRecord Classes(uint[] values)
    {
        byte[] bytes = new byte[values.Length * sizeof(uint)];
        for (int index = 0; index < values.Length; index++)
        {
            BinaryPrimitives.WriteUInt32LittleEndian(bytes.AsSpan(index * sizeof(uint), sizeof(uint)), values[index]);
        }

        return new("target", ElementDType.Unsigned32, [(ulong)values.Length], bytes);
    }

    internal byte[] ExpectedOutput<TStorage>(out float? loss, float[]? inputValues = null)
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        OptimizedExecution<TStorage> native = OptimizedExecution.CreateGraph<TStorage>(
            Model,
            Execution,
            OptimizedExecutionTestContext.Parameters(Model)
        );
        TensorViewBinding input = OptimizedExecutionTestContext.View<TStorage>(
            inputValues ?? OptimizedGraphKnownAnswerData.Input,
            2,
            2
        );
        TensorViewBinding? target = Workload.LossIdentity is null
            ? null
            : OptimizedExecutionTestContext.Target<TStorage>(Workload.LossIdentity == LossIdentity.SoftmaxCrossEntropy);
        OptimizedExecutionForwardResult<TStorage> result = native.Forward(
            Workload,
            input,
            "native-process-parity",
            target
        );
        Assert.False(result.HasActivationCache);
        loss = result.Loss;
        if ((object)result.Output is FloatTensor<float> fp32)
        {
            return Pack([Floating("output", [2, 2], fp32.Values.ToArray())]);
        }

        FloatTensor<BFloat16> bf16 = (FloatTensor<BFloat16>)(object)result.Output;
        byte[] bytes = new byte[bf16.Values.Length * sizeof(ushort)];
        TensorPackRecordPayload.WriteBFloat16(bf16.Values, 0, bytes);
        return Pack([new("output", ElementDType.BFloat16, [2, 2], bytes)]);
    }

    public void Dispose()
    {
        Directory.Delete(DirectoryPath, recursive: true);
    }
}
