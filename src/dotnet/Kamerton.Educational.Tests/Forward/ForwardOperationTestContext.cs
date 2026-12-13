using System;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Tests.Executions;
using Kamerton.Educational.Tests.Runner;
using Kamerton.TensorPack;
using Kamerton.TestSupport.ActivationCache;
using Xunit;

namespace Kamerton.Educational.Tests.Forward;

/// <summary>Ordinary protocol bytes with a spec-solvable zero-weight graph, never expected-output authority.</summary>
internal sealed class ForwardOperationTestContext : IActivationCacheProcessContext
{
    private readonly Dictionary<string, byte[]> sourceBytes = [with(StringComparer.Ordinal)];
    internal const float FirstBias = 0.5F;
    internal const float SecondBias = -0.25F;

    internal ForwardOperationTestContext(
        bool bias = true,
        LossIdentity? loss = null,
        bool bfloat16 = false,
        bool nonzeroWeights = false
    )
    {
        DirectoryPath = RunnerTestContext.CreateTestDirectory();
        ReportPath = RunnerTestContext.PrepareOutput(DirectoryPath);
        Request = JsonNode.Parse(RunnerTestContext.RequestJson)!.AsObject();
        Request["verb"] = "forward";
        ModelConfiguration model = new(2, 2, 2, 1, 2, bias, 1.0E-6);
        Model = model;
        AdmittedConfiguration admitted = EducationalExecutionTestContext.Configuration(
            model,
            EducationalExecutionTestContext.Optimizer(),
            bfloat16
        );
        ConfigurationRecord configuration = new(
            AdmittedConfiguration.ContractId,
            model,
            new WorkloadConfiguration(2, loss),
            null,
            admitted.ExecutionConfiguration
        );
        Request["configuration"] = JsonNode.Parse(ConfigurationCodec.Serialize(configuration));
        Request["requested_execution"] = JsonSerializer.SerializeToNode(
            EducationalExecutionTestContext.Execution(bfloat16)
        );
        Request["inputs"] = new JsonArray();
        Request["expected_outputs"] = new JsonArray();
        List<TensorPackRecord> parameters = [];
        foreach (ParameterShapeDescriptor descriptor in ParameterShapePlan.Create(model))
        {
            float[] values = new float[checked((int)descriptor.Shape.ElementCount)];
            if (descriptor.Name.CanonicalName.EndsWith("normalization_scale", StringComparison.Ordinal))
            {
                Array.Fill(values, 1.0F);
            }
            else if (descriptor.Name.CanonicalName == "output_projection.bias")
            {
                values = [FirstBias, SecondBias];
            }
            else if (nonzeroWeights)
            {
                for (int index = 0; index < values.Length; index++)
                {
                    values[index] = (index + 1) * 0.125F;
                }
            }

            parameters.Add(Floating(descriptor.Name.CanonicalName, descriptor.Shape.Dimensions, values));
            ParameterValues.Add(
                descriptor.Name.CanonicalName,
                TensorView.CopyFrom<float>(values, descriptor.Shape, ElementDType.Binary32)
            );
        }

        WritePack("parameters", parameters);
        WritePack("input", [Floating("input", [2, 2], [0.25F, -0.5F, 1.0F, 0.75F])]);
        DeclareOutput("output");
        if (loss is not null)
        {
            TensorPackRecord target =
                loss == LossIdentity.MeanSquaredError
                    ? Floating("target", [2, 2], [0.0F, 0.0F, 1.0F, 0.0F])
                    : new TensorPackRecord("target", ElementDType.Unsigned32, [2], new byte[2 * sizeof(uint)]);
            WritePack("target", [target]);
            DeclareOutput("loss");
        }

        SaveRequest();
    }

    public string DirectoryPath { get; }
    public string ReportPath { get; }
    public JsonObject Request { get; }
    internal ModelConfiguration Model { get; }
    internal Dictionary<string, TensorView> ParameterValues { get; } = [with(StringComparer.Ordinal)];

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
                        ForwardRequestContract.TensorPackContract,
                        ForwardRequestContract.TensorPackMediaType,
                        $"outputs/{name}"
                    )
                )
            );
    }

    internal void WritePack(string role, IEnumerable<TensorPackRecord> records)
    {
        WriteArtifact(
            role,
            TensorPackCodec.WriteTensorPack(records),
            ForwardRequestContract.TensorPackContract,
            ForwardRequestContract.TensorPackMediaType
        );
    }

    public void WriteArtifact(string role, byte[] bytes, string contractId, string mediaType)
    {
        sourceBytes[role] = bytes;
        File.WriteAllBytes(Path.Combine(DirectoryPath, role), bytes);
        JsonArray inputs = Request["inputs"]!.AsArray();
        JsonNode? prior = inputs.FirstOrDefault(value => value!["name"]!.GetValue<string>() == role);
        if (prior is not null)
        {
            inputs.Remove(prior);
        }

        inputs.Add(
            JsonSerializer.SerializeToNode(
                new ArtifactReference(
                    role,
                    contractId,
                    mediaType,
                    role,
                    bytes.Length.ToString(CultureInfo.InvariantCulture),
                    Convert.ToHexStringLower(SHA256.HashData(bytes))
                )
            )
        );
    }

    internal void AdoptRequestEnvelope(ForwardOperationTestContext source, string verb, Func<string, bool> includeInput)
    {
        Request["verb"] = verb;
        Request["configuration"] = source.Request["configuration"]!.DeepClone();
        Request["requested_execution"] = source.Request["requested_execution"]!.DeepClone();
        Request["inputs"] = new JsonArray();
        Request["expected_outputs"] = source.Request["expected_outputs"]!.DeepClone();
        CopyInputsFrom(source, includeInput);
    }

    internal void CopyInputsFrom(ForwardOperationTestContext source, Func<string, bool> includeInput)
    {
        foreach (JsonNode? node in source.Request["inputs"]!.AsArray())
        {
            ArtifactReference artifact = node!.Deserialize<ArtifactReference>()!;
            if (includeInput(artifact.Name))
            {
                CopyArtifactFrom(source, artifact);
            }
        }
    }

    internal void CopyArtifactFrom(ForwardOperationTestContext source, ArtifactReference artifact)
    {
        WriteArtifact(
            artifact.Name,
            File.ReadAllBytes(Path.Combine(source.DirectoryPath, artifact.Path)),
            artifact.ContractId,
            artifact.MediaType
        );
    }

    internal void SaveRequest()
    {
        File.WriteAllBytes(
            Path.Combine(DirectoryPath, "request.json"),
            ProtocolJson.Canonicalize(Encoding.UTF8.GetBytes(Request.ToJsonString()))
        );
    }

    internal void RequireUnchangedInputs()
    {
        foreach ((string name, byte[] bytes) in sourceBytes)
        {
            Assert.Equal(bytes, File.ReadAllBytes(Path.Combine(DirectoryPath, name)));
        }
    }

    internal TensorPackRecord ReadOutput(string name)
    {
        using JsonDocument report = JsonDocument.Parse(File.ReadAllBytes(ReportPath));
        JsonElement reference = report
            .RootElement.GetProperty("outputs")
            .EnumerateArray()
            .Single(value => value.GetProperty("name").GetString() == name);
        byte[] bytes = File.ReadAllBytes(OutputPath(name));
        Assert.Equal(
            bytes.Length.ToString(CultureInfo.InvariantCulture),
            reference.GetProperty("byte_count").GetString()
        );
        Assert.Equal(ForwardRequestContract.TensorPackContract, reference.GetProperty("contract_id").GetString());
        Assert.Equal(ForwardRequestContract.TensorPackMediaType, reference.GetProperty("media_type").GetString());
        TensorPackRecord[] records = TensorPackCodec.ReadTensorPack(
            bytes,
            reference.GetProperty("sha256").GetString()!,
            new TensorPackResourceBudget((ulong)bytes.Length, 1, (ulong)bytes.Length)
        );
        Assert.Single(records);
        Assert.Equal(name, records[0].Name);
        return records[0];
    }

    internal static TensorPackRecord Floating(string name, ReadOnlySpan<ulong> shape, ReadOnlySpan<float> values)
    {
        byte[] payload = new byte[values.Length * sizeof(float)];
        TensorPackRecordPayload.EncodeBinary32(values, payload);
        return new TensorPackRecord(name, ElementDType.Binary32, shape, payload);
    }

    internal static float[] Values(TensorPackRecord record)
    {
        float[] values = new float[checked((int)record.ElementCount)];
        if (record.DType == ElementDType.Binary32)
        {
            TensorPackRecordPayload.DecodeBinary32(record.Payload, values);
        }
        else
        {
            Assert.Equal(ElementDType.BFloat16, record.DType);
            for (int index = 0; index < values.Length; index++)
            {
                uint bits = (uint)BinaryPrimitives.ReadUInt16LittleEndian(record.Payload.Slice(index * 2, 2)) << 16;
                values[index] = BitConverter.UInt32BitsToSingle(bits);
            }
        }

        return values;
    }

    public void Dispose()
    {
        Directory.Delete(DirectoryPath, recursive: true);
    }
}
