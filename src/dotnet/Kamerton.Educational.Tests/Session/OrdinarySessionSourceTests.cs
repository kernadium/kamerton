using System;
using System.IO;
using System.Text.Json;
using System.Text.Json.Nodes;
using Kamerton.Contracts.V1;
using Kamerton.RunnerSupport.Session;
using Kamerton.SnapshotArtifacts;
using Kamerton.TestSupport.Runner;
using Xunit;

namespace Kamerton.Educational.Tests.Session;

/// <summary>Actual owned-file transport and the independently captured native carrier context.</summary>
public sealed class OrdinarySessionSourceTests
{
    /// <summary>The entire large projection travels through the existing bounded artifact reader.</summary>
    [Fact]
    public void ShouldRetainTheCompleteProjectionWhenItsFileExceedsTheEnvironmentLimit()
    {
        // Given: a real owned file whose full projection exceeds the Linux per-environment-string limit.
        using SessionSourceFixture fixture = new();
        // When: the small existing file record authenticates it and the native context admits its meanings.
        JsonElement projection = fixture.Read();
        JsonElement admitted = SnapshotSourceBinding.Validate(
            projection,
            SnapshotSourceContext.FromValues(null, SessionSourceFixture.Tree)
        );
        // Then: the complete original projection is retained unchanged, not truncated or reconstructed.
        Assert.True(fixture.Bytes.Length > 128 * 1024);
        Assert.True(fixture.Reference.Length < 1024);
        Assert.Equal(fixture.Bytes, ProtocolJson.Canonicalize(JsonSerializer.SerializeToUtf8Bytes(admitted)));
    }

    /// <summary>Neither arbitrary paths nor integrity failures can become READY source claims.</summary>
    /// <param name="corruption">The carrier file or reference violation under test.</param>
    [Theory]
    [InlineData("missing", Label = "missing-file")]
    [InlineData("hash", Label = "hash-mismatch")]
    [InlineData("count", Label = "count-mismatch")]
    [InlineData("absolute", Label = "absolute-path")]
    [InlineData("traversal", Label = "parent-traversal")]
    [InlineData("symlink", Label = "symlink")]
    [InlineData("canonical", Label = "noncanonical-file")]
    public void ShouldRefuseTheCarrierWhenFileAuthenticationFails(string corruption)
    {
        // Given: an otherwise valid file carrier with one exact admission violation.
        using SessionSourceFixture fixture = new();
        JsonObject reference = JsonNode.Parse(fixture.Reference)!.AsObject();
        switch (corruption)
        {
            case "missing":
                File.Delete(fixture.ArtifactPath);
                break;
            case "hash":
                reference["sha256"] = new string('f', 64);
                break;
            case "count":
                reference["byte_count"] = fixture.Bytes.Length + 1;
                break;
            case "absolute":
                reference["path"] = fixture.ArtifactPath;
                break;
            case "traversal":
                reference["path"] = "../source-binding.json";
                break;
            case "symlink":
                File.Move(fixture.ArtifactPath, fixture.ArtifactPath + ".target");
                File.CreateSymbolicLink(fixture.ArtifactPath, fixture.ArtifactPath + ".target");
                break;
            case "canonical":
                File.AppendAllText(fixture.ArtifactPath, "\n");
                byte[] changed = File.ReadAllBytes(fixture.ArtifactPath);
                reference["byte_count"] = changed.Length;
                reference["sha256"] = Convert.ToHexStringLower(System.Security.Cryptography.SHA256.HashData(changed));
                break;
        }
        string encoded = System.Text.Encoding.UTF8.GetString(SessionSourceFixture.Canonical(reference));
        // When: the existing nonsymlink exact-byte reader checks the private record.
        Exception? failure = Record.Exception(() => OrdinarySessionSourceArtifact.Read(fixture.RequestPath, encoded));
        // Then: no projection can be echoed as a successful READY carrier.
        Assert.NotNull(failure);
    }

    /// <summary>File authentication does not excuse incompatible native source or semantic context.</summary>
    /// <param name="mismatch">The captured source or semantic mismatch under test.</param>
    [Theory]
    [InlineData("tree", Label = "tree-mismatch")]
    [InlineData("commit", Label = "commit-mismatch")]
    [InlineData("meaning", Label = "meaning-mismatch")]
    [InlineData("unknown", Label = "unknown-field")]
    [InlineData("path", Label = "invalid-input-path")]
    public void ShouldRefuseTheCarrierWhenCapturedContextDiffers(string mismatch)
    {
        // Given: exact authenticated bytes that do not match the captured native source/meaning context.
        using SessionSourceFixture fixture = new();
        switch (mismatch)
        {
            case "tree":
                fixture.Projection["source_tree"] = new string('3', 40);
                break;
            case "commit":
                fixture.Projection["source_commit"] = new string('4', 40);
                break;
            case "meaning":
                fixture.Projection["file_format_versions"]!["optimizer_q8"] = "dynamic_blockwise_q8_moment_tensors_v2";
                break;
            case "unknown":
                fixture.Projection["unexpected"] = true;
                break;
            case "path":
                fixture.Projection["source_input_paths"] = new JsonArray("../outside");
                break;
        }
        fixture.Write();
        JsonElement projection = fixture.Read();
        // When: the common context checks the entire closed carrier once.
        Exception? failure = Record.Exception(() =>
            SnapshotSourceBinding.Validate(
                projection,
                SnapshotSourceContext.FromValues(null, SessionSourceFixture.Tree)
            )
        );
        // Then: valid file integrity cannot turn incompatible source claims into proof.
        Assert.NotNull(failure);
    }
}
