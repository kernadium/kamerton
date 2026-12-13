using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Kamerton.Contracts.V1;
using Kamerton.Diagnostics.Selftest;
using Kamerton.Educational.Runner;
using Kamerton.Educational.Runner.Executions;
using Kamerton.Educational.Runner.Selftest;
using Kamerton.Educational.Tests.Selftest;
using Kamerton.SnapshotArtifacts.Selftest;
using Kamerton.TestSupport.Selftest;
using Xunit;

namespace Kamerton.Educational.Tests;

/// <summary>Executes retained common PRNG inputs, never a full selftest or roster admission claim.</summary>
public sealed class PrngSelftestExecutionTests
{
    private static RetainedSelftestArtifact PermutationInput =>
        SelftestFixtureInventory.Current.ReadCommonInput("random_permutation_kat");
    private static RetainedSelftestArtifact NormalInput =>
        SelftestFixtureInventory.Current.ReadCommonInput("normal_random_numbers_kat");

    /// <summary>All three official permutations use the implementation this engine consumes.</summary>
    [Fact]
    public void ShouldEmitExactWordsWhenOfficialPermutationVectorsExecute()
    {
        // Given: the shared fixture owns the authenticated inputs and independent expected words.
        // When: this engine's consumed Philox implementation executes the complete fixture.
        // Then: the shared check compares every emitted word, retaining the exact vector count.
        PrngSelftestAssertions.RunPermutationKat(PrngSelftestExecution.ExecutePermutation);
    }

    /// <summary>All four retained word pairs pass the actual admitted normal provider.</summary>
    [Fact]
    public void ShouldEmitExactBinary32WordsWhenRetainedNormalVectorsExecute()
    {
        // Given: the shared fixture owns the retained pairs and independent binary32 KAT bytes.
        // When: this engine's admitted normal provider executes the complete fixture.
        // Then: the shared check compares every emitted word, retaining the exact vector count.
        PrngSelftestAssertions.RunNormalKat(PrngSelftestExecution.ExecuteNormal);
    }

    /// <summary>Declaration mutations cannot produce a partial or mislabeled executed fixture.</summary>
    /// <param name="mutation">The exact adjacent malformed-fixture case.</param>
    [Theory]
    [InlineData("empty", Label = "empty")]
    [InlineData("unknown_field", Label = "unknown_field")]
    [InlineData("word_width", Label = "word_width")]
    [InlineData("key_extent", Label = "key_extent")]
    [InlineData("encoding", Label = "encoding")]
    public void ShouldRejectFixtureWhenPermutationDeclarationIsMalformed(string mutation)
    {
        // Given: one malformed copy, authenticated to its own bytes to exercise shape admission
        JsonObject document = JsonNode.Parse(PermutationInput.CopyBytes())!.AsObject();
        switch (mutation)
        {
            case "empty":
                document["vectors"] = new JsonArray();
                break;
            case "unknown_field":
                document["ignored"] = true;
                break;
            case "word_width":
                document["vectors"]![0]!["counter_words"]![0] = "000000000";
                break;
            case "key_extent":
                document["vectors"]![0]!["key_words"] = new JsonArray("00000000");
                break;
            case "encoding":
                document["output_encoding"] = "native_endian";
                break;
        }
        byte[] bytes = ProtocolJson.Canonicalize(Encoding.UTF8.GetBytes(document.ToJsonString()));

        // When: the mutated input is decoded into typed execution values
        void Decode()
        {
            PrngSelftestInputs.ReadPermutation(bytes, ProtocolJson.CanonicalSha256(bytes));
        }

        // Then: no malformed declaration reaches numerical execution
        Assert.Throws<JsonException>(Decode);
    }

    /// <summary>Malformed normal inputs cannot reach the admitted conversion provider.</summary>
    /// <param name="mutation">The exact adjacent normal-fixture defect.</param>
    [Theory]
    [InlineData("empty", Label = "empty")]
    [InlineData("duplicate", Label = "duplicate")]
    [InlineData("word_case", Label = "word_case")]
    [InlineData("operation_order", Label = "operation_order")]
    [InlineData("source_bytes", Label = "source_bytes")]
    public void ShouldRejectFixtureWhenNormalDeclarationIsMalformed(string mutation)
    {
        // Given: one authenticated declaration mutation or corrupt strict-math source
        JsonObject document = JsonNode.Parse(NormalInput.CopyBytes())!.AsObject();
        using JsonDocument normal = JsonDocument.Parse(NormalInput.CopyBytes());
        byte[] strictMath = SelftestFixtureInventory.Current.ReadObject(
            normal.RootElement.GetProperty("strict_math_sha256").GetString()!
        );
        switch (mutation)
        {
            case "empty":
                document["vectors"] = new JsonArray();
                break;
            case "duplicate":
                document["vectors"]![1]!["case_id"] = document["vectors"]![0]!["case_id"]!.GetValue<string>();
                break;
            case "word_case":
                document["vectors"]![0]!["first_word_bits"] = "4E4C7310";
                break;
            case "operation_order":
                document["operation_order"]!["acceptance"] = "ignored";
                break;
            case "source_bytes":
                strictMath[0] ^= 1;
                break;
        }
        byte[] bytes = ProtocolJson.Canonicalize(Encoding.UTF8.GetBytes(document.ToJsonString()));

        // When: the declaration and its exact strict-math dependency are admitted
        void Decode()
        {
            PrngSelftestInputs.ReadNormal(bytes, ProtocolJson.CanonicalSha256(bytes), _ => strictMath);
        }

        // Then: malformed or contradictory metadata never reaches numerical execution
        Assert.Throws<JsonException>(Decode);
    }

    /// <summary>Changing an actual input changes executed output instead of reusing retained answers.</summary>
    [Fact]
    public void ShouldChangeObservedWordsWhenCounterInputChanges()
    {
        // Given: the official inputs with one counter coordinate changed
        IReadOnlyList<PermutationSelftestVector> retained = PrngSelftestInputs.ReadPermutation(
            PermutationInput.CopyBytes(),
            PermutationInput.Identity.Sha256
        );
        PermutationSelftestVector[] altered = [retained[0] with { CounterZero = 1 }, retained[1], retained[2]];

        // When: the same engine executor performs both complete vector inventories
        byte[] original = PrngSelftestExecution.ExecutePermutation(retained);
        byte[] changed = PrngSelftestExecution.ExecutePermutation(altered);

        // Then: only the changed input's four words differ; later vectors still execute normally
        Assert.False(original.AsSpan(0, 16).SequenceEqual(changed.AsSpan(0, 16)));
        Assert.Equal(original[16..], changed[16..]);
    }

    /// <summary>A rejected normal pair yields an exact row mismatch rather than aborting later row execution.</summary>
    [Fact]
    public void ShouldRetainMismatchWhenNormalPairIsRejected()
    {
        // Given: a well-formed retained wrapper with its first actual pair changed to a rejected polar sample.
        JsonObject input = JsonNode.Parse(NormalInput.CopyBytes())!.AsObject();
        input["vectors"]![0]!["first_word_bits"] = "00000000";
        input["vectors"]![0]!["second_word_bits"] = "00000000";
        byte[] bytes = ProtocolJson.Canonicalize(Encoding.UTF8.GetBytes(input.ToJsonString()));
        string digest = ProtocolJson.CanonicalSha256(bytes);
        DeclaredSelftestRoster original = EducationalSelftestExecutionTestData.Roster();
        DeclaredSelftestRow row = original.Fixtures.Single(item => item.FixtureId == "normal_random_numbers_kat") with
        {
            InputSha256 = digest,
        };
        byte[] ReadInput(string identity)
        {
            return identity == digest ? bytes : EducationalSelftestExecutionTestData.Read(identity);
        }
        // When: the actual admitted normal implementation rejects that pair.
        SelftestExecutionRowResult result = EducationalSelftestExecution.Engine.ExecuteCommonRow(
            row,
            EducationalExecution.Float32Route,
            ReadInput
        );
        // Then: the row remains a concrete mismatch, leaving the aggregate free to execute the following row.
        Assert.False(result.ExactBytesMatch);
        Assert.Equal("0", result.ObservedIdentities[0].ByteCount);
        JsonArray rows = JsonNode.Parse(original.Rows.GetRawText())!.AsArray();
        rows.Single(item => item!["fixture_id"]!.GetValue<string>() == row.FixtureId)!["input_sha256"] = digest;
        byte[] declaration = ProtocolJson.Canonicalize(Encoding.UTF8.GetBytes(rows.ToJsonString()));
        DeclaredSelftestRoster changed = DeclaredSelftestRoster.Authenticate(
            declaration,
            original.AdmittedRoutes,
            ReadInput
        );
        SelftestExecutionResult aggregate = EducationalSelftestExecution.Engine.ExecuteSelected(
            changed,
            EducationalExecution.Float32Route,
            ReadInput,
            _ => new([]),
            EducationalSelftestExecutionTestData.Catalog()
        );
        Assert.Equal(6, aggregate.Rows.Count);
        Assert.True(aggregate.Rows.Single(item => item.FixtureId == "random_permutation_kat").ExactBytesMatch);
        Assert.False(aggregate.Rows.Single(item => item.FixtureId == row.FixtureId).ExactBytesMatch);
    }

    /// <summary>Execution itself cannot turn a zero-vector plan into success.</summary>
    /// <param name="normal">Whether this independently addressed row invokes the normal implementation.</param>
    [Theory]
    [InlineData(false, Label = "empty-permutation")]
    [InlineData(true, Label = "empty-normal")]
    public void ShouldRejectExecutionWhenVectorInventoryIsEmpty(bool normal)
    {
        // Given: empty typed inventories without any retained execution work

        // When: the engine-owned executors receive the invalid inventories
        void Execute()
        {
            if (normal)
            {
                PrngSelftestExecution.ExecuteNormal([]);
            }
            else
            {
                PrngSelftestExecution.ExecutePermutation([]);
            }
        }

        // Then: this executor refuses instead of publishing an empty passing output.
        Assert.Throws<ArgumentException>(Execute);
    }
}
