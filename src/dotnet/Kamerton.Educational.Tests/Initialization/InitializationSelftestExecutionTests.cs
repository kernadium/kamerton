using System;
using System.Collections.Generic;
using System.Linq;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Diagnostics;
using Kamerton.Educational.Runner.Executions;
using Kamerton.Educational.Runner.Initialization;
using Kamerton.Educational.Tests.Selftest;
using Kamerton.SnapshotArtifacts.Selftest;
using Xunit;

namespace Kamerton.Educational.Tests.Initialization;

/// <summary>Executes the common initialization inputs retained by the shared selftest inventory.</summary>
public sealed class InitializationSelftestExecutionTests
{
    private static RetainedSelftestArtifact Wrapper =>
        SelftestFixtureInventory.Current.ReadCommonInput("initialization_kat");

    /// <summary>The exact master TensorPack is independent of the admitted compute dtype.</summary>
    /// <param name="bfloat16">Whether the selected ordinary route stores bf16 compute tensors.</param>
    [Theory]
    [InlineData(false, Label = "fp32")]
    [InlineData(true, Label = "bf16")]
    public void ShouldEmitRetainedMasterTensorPackWhenCommonInitializationExecutes(bool bfloat16)
    {
        // Given: the current common wrapper and its authenticated retained source bytes
        byte[] bytes = WrapperBytes();
        InitializationSelftestInputs fixture = InitializationSelftestInputs.Authenticate(
            bytes,
            Wrapper.ByteCount,
            Wrapper.Identity.Sha256,
            Read
        );
        ExecutionConfiguration route = bfloat16
            ? EducationalExecution.BFloat16Route
            : EducationalExecution.Float32Route;

        // When: this engine executes ordinary graph initialization and dumps actual master parameters
        byte[] observed = InitializationSelftestExecution.Execute(fixture, route);

        // Then: the complete TensorPack matches the retained independent initialization answer
        Assert.NotEmpty(observed);
        Assert.Equal(
            "33a4695b8b36d1f876c782232ae75c87e19ea02330282ccf6c7586d47a8c74d7",
            Convert.ToHexStringLower(SHA256.HashData(observed))
        );
        ArtifactReference identity = fixture.SourceRecord.ParameterTensorPack;
        Dictionary<string, ComparisonTensor> expectedValues = ComparisonTensorPacks.Read(
            new RetainedSelftestArtifact(identity, Read(identity.Sha256)),
            static name => name
        );
        Dictionary<string, ComparisonTensor> observedValues = ComparisonTensorPacks.Read(
            new RetainedSelftestArtifact(identity, observed),
            static name => name
        );
        Assert.Equal(expectedValues.Keys, observedValues.Keys);
        foreach (KeyValuePair<string, ComparisonTensor> tensor in expectedValues)
        {
            Assert.Equal(
                tensor.Value.Values.Select(BitConverter.DoubleToUInt64Bits),
                observedValues[tensor.Key].Values.Select(BitConverter.DoubleToUInt64Bits)
            );
        }
    }

    /// <summary>Authenticated wrapper mutations cannot reach initialization with mismatched source evidence.</summary>
    /// <param name="mutation">One concrete header, inventory, byte-identity or seed-lineage mismatch.</param>
    [Theory]
    [InlineData("unknown", Label = "unknown")]
    [InlineData("missing-case", Label = "missing-case")]
    [InlineData("duplicate-case", Label = "duplicate-case")]
    [InlineData("case-order", Label = "case-order")]
    [InlineData("foreign-case", Label = "foreign-case")]
    [InlineData("seed-lineage", Label = "seed-lineage")]
    [InlineData("corrupt-source", Label = "corrupt-source")]
    public void ShouldRejectWrapperWhenRetainedInitializationJoinIsInvalid(string mutation)
    {
        // Given: one adjacent mutation of the retained wrapper, never a new retained expected answer
        JsonObject wrapper = JsonNode.Parse(WrapperBytes())!.AsObject();
        JsonArray cases = wrapper["source_case_manifests"]!.AsArray();
        byte[]? changedSeed = null;
        switch (mutation)
        {
            case "unknown":
                wrapper["ignored"] = true;
                break;
            case "missing-case":
                cases.RemoveAt(1);
                break;
            case "duplicate-case":
                cases[1] = cases[0]!.DeepClone();
                break;
            case "case-order":
                JsonNode first = cases[0]!.DeepClone();
                cases[0] = cases[1]!.DeepClone();
                cases[1] = first;
                break;
            case "foreign-case":
                Substitute(
                    cases[1]!.AsObject(),
                    SelftestFixtureInventory.Current.ReadCaseManifest("2b", "fp32").Identity.Sha256,
                    Read
                );
                break;
            case "seed-lineage":
                changedSeed = Encoding.UTF8.GetBytes("""{"parameter_seed":"0x0000000000000124"}""");
                string digest = Convert.ToHexStringLower(SHA256.HashData(changedSeed));
                Substitute(wrapper["initialization_input"]!.AsObject(), digest, _ => changedSeed);
                break;
        }
        byte[] bytes = ProtocolJson.Canonicalize(Encoding.UTF8.GetBytes(wrapper.ToJsonString()));
        string sha256 = Convert.ToHexStringLower(SHA256.HashData(bytes));
        byte[] ReadCandidate(string digest)
        {
            if (changedSeed is not null && digest == Convert.ToHexStringLower(SHA256.HashData(changedSeed)))
            {
                return changedSeed;
            }
            byte[] source = Read(digest);
            if (mutation == "corrupt-source")
            {
                source[0] ^= 1;
            }
            return source;
        }

        // When: the ordinary operation receives the supplied control.
        // Then: malformed or foreign joins refuse before engine-owned initialization can execute
        Assert.Throws<JsonException>(() =>
            InitializationSelftestInputs.Authenticate(bytes, (ulong)bytes.Length, sha256, ReadCandidate)
        );
    }

    /// <summary>A different admitted model cannot borrow the retained common seed/lineage.</summary>
    [Fact]
    public void ShouldRejectModelWhenSourceInitializationLineageDiffers()
    {
        // Given: the exact common source and a different, independently valid model
        InitializationSelftestInputs fixture = InitializationSelftestInputs.Authenticate(
            WrapperBytes(),
            Wrapper.ByteCount,
            Wrapper.Identity.Sha256,
            Read
        );
        ModelConfiguration wrong = new(64, 64, 170, 2, 64, true, 9.999999974752427E-7);

        // When: the ordinary operation receives the supplied control.
        // Then: the wire join refuses rather than blessing another initialized parameter inventory
        Assert.Throws<JsonException>(() => fixture.RequireModel(wrong));
    }

    private static void Substitute(JsonObject descriptor, string digest, Func<string, byte[]> read)
    {
        descriptor["sha256"] = digest;
        descriptor["path"] = "objects/sha256/" + digest[..2] + "/" + digest;
        descriptor["byte_count"] = read(digest).Length.ToString(System.Globalization.CultureInfo.InvariantCulture);
    }

    private static byte[] WrapperBytes()
    {
        return Wrapper.CopyBytes();
    }

    private static byte[] Read(string digest)
    {
        return EducationalSelftestExecutionTestData.Read(digest);
    }
}
