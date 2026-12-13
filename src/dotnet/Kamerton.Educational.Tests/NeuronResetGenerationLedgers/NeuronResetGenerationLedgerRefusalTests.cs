using System;
using System.Collections.Generic;
using System.Text;
using Kamerton.Contracts.V1.Diagnostics;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Xunit;

namespace Kamerton.Educational.Tests.NeuronResetGenerationLedgers;

/// <summary>Verifies closed ledger-value, graph-bound, and transition refusals.</summary>
public sealed class NeuronResetGenerationLedgerRefusalTests
{
    /// <summary>Verifies every adjacent SHA-256 grammar violation refuses root creation.</summary>
    /// <param name="mutation">The identity mutation to apply.</param>
    [Theory]
    [InlineData("short", Label = "short")]
    [InlineData("long", Label = "long")]
    [InlineData("non-hexadecimal", Label = "non-hexadecimal")]
    [InlineData("uppercase", Label = "uppercase")]
    public void ShouldRefuseRootWhenInitializationIdentityIsInvalid(string mutation)
    {
        // Given: One initialization identity outside the exact lowercase SHA-256 grammar
        string identity = MutateInitializationIdentity(mutation);

        // When: An authenticated root is requested
        void CreateRoot()
        {
            _ = NeuronResetGenerationLedger.CreateRoot(identity);
        }

        // Then: No ledger value is created from the invalid lineage identity
        OptimizerException error = Assert.Throws<OptimizerException>(CreateRoot);
        Assert.Contains("64-character lowercase SHA-256", error.Message, StringComparison.Ordinal);
    }

    /// <summary>Verifies invalid entry scalars refuse immutable entry construction.</summary>
    /// <param name="blockNumber">The candidate block number.</param>
    /// <param name="intermediateIndex">The candidate intermediate index.</param>
    /// <param name="generation">The candidate committed generation.</param>
    /// <param name="expectedMessage">The expected refusal fragment.</param>
    [Theory]
    [InlineData(-1, 0, 1, "block_number", Label = "negative-block")]
    [InlineData(0, -1, 1, "intermediate_index", Label = "negative-intermediate")]
    [InlineData(0, 0, 0, "[1,30023997]", Label = "zero-generation")]
    [InlineData(0, 0, 30_023_998, "[1,30023997]", Label = "above-generation-ceiling")]
    public void ShouldRefuseEntryWhenScalarIsOutsideClosedDomain(
        int blockNumber,
        int intermediateIndex,
        int generation,
        string expectedMessage
    )
    {
        // Given: One entry with exactly one scalar outside its closed domain

        // When: The immutable entry is constructed
        void CreateEntry()
        {
            _ = new NeuronResetGenerationEntry(blockNumber, intermediateIndex, generation);
        }

        // Then: The invalid sparse authority value is refused
        OptimizerException error = Assert.Throws<OptimizerException>(CreateEntry);
        Assert.Contains(expectedMessage, error.Message, StringComparison.Ordinal);
    }

    /// <summary>Verifies structurally valid entries cannot escape the authenticated graph.</summary>
    /// <param name="blockNumber">The candidate block number.</param>
    /// <param name="intermediateIndex">The candidate intermediate index.</param>
    /// <param name="expectedMessage">The expected graph-bound refusal.</param>
    [Theory]
    [InlineData(2, 0, "block_number is outside", Label = "block-upper-bound")]
    [InlineData(0, 3, "intermediate_index is outside", Label = "intermediate-upper-bound")]
    public void ShouldRefuseLedgerWhenEntryIsOutsideAuthenticatedPlan(
        int blockNumber,
        int intermediateIndex,
        string expectedMessage
    )
    {
        // Given: A structurally valid sparse entry outside one plan dimension
        NeuronResetGenerationLedger ledger = new(
            NeuronResetGenerationLedgerTestContext.InitializationIdentity,
            [new NeuronResetGenerationEntry(blockNumber, intermediateIndex, 1)]
        );

        // When: The complete ledger is validated against the parameter plan
        void Validate()
        {
            ledger.Validate(NeuronResetGenerationLedgerTestContext.CreatePlan());
        }

        // Then: The foreign graph coordinate is refused before use
        OptimizerException error = Assert.Throws<OptimizerException>(Validate);
        Assert.Contains(expectedMessage, error.Message, StringComparison.Ordinal);
    }

    /// <summary>Verifies sparse authority entries must already be sorted and unique.</summary>
    /// <param name="mutation">The ordering mutation to apply.</param>
    [Theory]
    [InlineData("descending", Label = "descending")]
    [InlineData("duplicate", Label = "duplicate")]
    public void ShouldRefuseLedgerWhenSparseEntriesAreNotCanonical(string mutation)
    {
        // Given: Two complete entries that are descending or coordinate-duplicate
        NeuronResetGenerationEntry[] entries =
            mutation == "descending"
                ? [new NeuronResetGenerationEntry(1, 0, 1), new NeuronResetGenerationEntry(0, 2, 1)]
                : [new NeuronResetGenerationEntry(0, 2, 1), new NeuronResetGenerationEntry(0, 2, 2)];

        // When: The immutable ledger attempts to capture the sparse sequence
        void CreateLedger()
        {
            _ = new NeuronResetGenerationLedger(NeuronResetGenerationLedgerTestContext.InitializationIdentity, entries);
        }

        // Then: It refuses rather than silently sorting or replacing authority
        OptimizerException error = Assert.Throws<OptimizerException>(CreateLedger);
        Assert.Contains("sorted and unique", error.Message, StringComparison.Ordinal);
    }

    /// <summary>Verifies an invalid complete selection cannot derive any successor.</summary>
    /// <param name="mutation">The selection mutation to apply.</param>
    /// <param name="expectedMessage">The expected refusal fragment.</param>
    [Theory]
    [InlineData("empty", "nonempty", Label = "empty")]
    [InlineData("descending", "sorted and distinct", Label = "descending")]
    [InlineData("duplicate", "sorted and distinct", Label = "duplicate")]
    [InlineData("negative-block", "block_number", Label = "negative-block")]
    [InlineData("negative-intermediate", "intermediate_index", Label = "negative-intermediate")]
    [InlineData("block-bound", "block_number is outside", Label = "block-upper-bound")]
    [InlineData("intermediate-bound", "intermediate_index is outside", Label = "intermediate-upper-bound")]
    public void ShouldRefuseAdvanceWhenCompleteSelectionIsInvalid(string mutation, string expectedMessage)
    {
        // Given: An unchanged root and one invalid complete selection
        ParameterShapePlan plan = NeuronResetGenerationLedgerTestContext.CreatePlan();
        NeuronResetGenerationLedger root = NeuronResetGenerationLedger.CreateRoot(
            NeuronResetGenerationLedgerTestContext.InitializationIdentity
        );

        // When: The pure advance validates the entire selection
        void Advance()
        {
            _ = root.Advance(plan, InvalidSelection(mutation));
        }

        // Then: It refuses without populating or changing the input ledger
        OptimizerException error = Assert.Throws<OptimizerException>(Advance);
        Assert.Contains(expectedMessage, error.Message, StringComparison.Ordinal);
        Assert.Empty(root.NeuronResetGenerationEntries);
    }

    /// <summary>Verifies a late ceiling failure refuses the whole pure transition.</summary>
    [Fact]
    public void ShouldRefuseCompleteAdvanceWhenAnySelectionIsAtGenerationCeiling()
    {
        // Given: A sorted ledger whose later selected slice is at the PRNG-001 ceiling
        ParameterShapePlan plan = NeuronResetGenerationLedgerTestContext.CreatePlan();
        NeuronResetGenerationLedger ceiling = new(
            NeuronResetGenerationLedgerTestContext.InitializationIdentity,
            [new NeuronResetGenerationEntry(0, 1, 7), new NeuronResetGenerationEntry(1, 2, 30_023_997)]
        );

        // When: An earlier ordinary slice and the ceiling slice advance together
        void Advance()
        {
            _ = ceiling.Advance(plan, [new NeuronCoordinate(0, 1), new NeuronCoordinate(1, 2)]);
        }

        // Then: The whole action refuses and neither captured prior generation changes
        OptimizerException error = Assert.Throws<OptimizerException>(Advance);
        Assert.Contains("cannot exceed", error.Message, StringComparison.Ordinal);
        Assert.Equal(7, ceiling.NeuronResetGenerationEntries[0].NeuronResetGeneration);
        Assert.Equal(30_023_997, ceiling.NeuronResetGenerationEntries[1].NeuronResetGeneration);
    }

    private static string MutateInitializationIdentity(string mutation)
    {
        string identity = NeuronResetGenerationLedgerTestContext.InitializationIdentity;
        return mutation switch
        {
            "short" => identity[..^2],
            "long" => identity + "01",
            "non-hexadecimal" => new string('g', 64),
            "uppercase" => new string('A', 64),
            _ => throw new InvalidOperationException("Unknown identity mutation."),
        };
    }

    private static IReadOnlyList<NeuronCoordinate> InvalidSelection(string mutation)
    {
        return mutation switch
        {
            "empty" => [],
            "descending" => [new NeuronCoordinate(1, 0), new NeuronCoordinate(0, 1)],
            "duplicate" => [new NeuronCoordinate(0, 1), new NeuronCoordinate(0, 1)],
            "negative-block" => [NeuronCoordinateAdmission.Read(-1, 0)],
            "negative-intermediate" => [NeuronCoordinateAdmission.Read(0, -1)],
            "block-bound" => [new NeuronCoordinate(2, 0)],
            "intermediate-bound" => [new NeuronCoordinate(0, 3)],
            _ => throw new InvalidOperationException("Unknown selection mutation."),
        };
    }
}

/// <summary>Verifies the closed canonical ledger decoder refuses adjacent wire mutations.</summary>
public sealed class NeuronResetGenerationLedgerCodecRefusalTests
{
    /// <summary>Verifies malformed, open, and noncanonical payloads refuse completely.</summary>
    /// <param name="mutation">The exact wire mutation to apply.</param>
    /// <param name="expectedMessage">The expected refusal fragment.</param>
    [Theory]
    [InlineData("trailing-newline", "not canonical", Label = "trailing-newline")]
    [InlineData("property-order", "not canonical", Label = "noncanonical-property-order")]
    [InlineData("version", "schema is unsupported", Label = "unsupported-version")]
    [InlineData("unknown-field", "incomplete or unknown", Label = "unknown-root-field")]
    [InlineData("duplicate-field", "strict UTF-8 JSON", Label = "duplicate-root-field")]
    [InlineData("array-root", "JSON object", Label = "array-root")]
    [InlineData("invalid-utf8", "strict UTF-8 JSON", Label = "invalid-utf8")]
    [InlineData("numeric-block", "canonical unsigned-decimal", Label = "numeric-block")]
    [InlineData("leading-zero", "canonical unsigned-decimal", Label = "leading-zero")]
    [InlineData("boolean-generation", "must be an integer", Label = "boolean-generation")]
    [InlineData("zero-generation", "must be an integer", Label = "zero-generation")]
    [InlineData("float-generation", "must be an integer", Label = "float-generation")]
    [InlineData("entries-object", "must be a JSON array", Label = "entries-object")]
    [InlineData("entry-scalar", "JSON object", Label = "entry-scalar")]
    [InlineData("entry-field", "incomplete or unknown", Label = "unknown-entry-field")]
    public void ShouldRefusePayloadWhenWireFormIsInvalid(string mutation, string expectedMessage)
    {
        // Given: One adjacent malformed, open, or noncanonical v1 payload
        byte[] payload = MutateRootWire(mutation);

        // When: The strict RFC 8785 decoder reads the complete bytes
        void Decode()
        {
            _ = NeuronResetGenerationLedgerCodec.Decode(NeuronResetGenerationLedgerTestContext.CreatePlan(), payload);
        }

        // Then: It refuses instead of normalizing, defaulting, or partially decoding
        OptimizerException error = Assert.Throws<OptimizerException>(Decode);
        Assert.Contains(expectedMessage, error.Message, StringComparison.OrdinalIgnoreCase);
    }

    private static byte[] MutateRootWire(string mutation)
    {
        if (mutation == "invalid-utf8")
        {
            return [byte.MaxValue];
        }

        string root = Encoding.UTF8.GetString(NeuronResetGenerationLedgerTestContext.RootWire);
        string payload = mutation switch
        {
            "numeric-block"
            or "leading-zero"
            or "boolean-generation"
            or "zero-generation"
            or "float-generation"
            or "entry-scalar"
            or "entry-field" => MutateEntryWire(root, mutation),
            _ => MutateLedgerWire(root, mutation),
        };
        return Encoding.UTF8.GetBytes(payload);
    }

    private static string MutateLedgerWire(string root, string mutation)
    {
        return mutation switch
        {
            "trailing-newline" => root + "\n",
            "property-order" => "{\"schema\":\"kamerton.neuron-reset-generation-ledger/v1\","
                + "\"neuron_reset_generation_entries\":[],"
                + "\"initialization_event_identity_sha256\":\""
                + NeuronResetGenerationLedgerTestContext.InitializationIdentity
                + "\"}",
            "version" => root.Replace("/v1", "/v2", StringComparison.Ordinal),
            "unknown-field" => root.Replace(",\"schema\"", ",\"unknown\":0,\"schema\"", StringComparison.Ordinal),
            "duplicate-field" => "{\"schema\":\"first\",\"schema\":\"second\"}",
            "array-root" => "[]",
            "entries-object" => root.Replace("[]", "{}", StringComparison.Ordinal),
            _ => throw new InvalidOperationException("Unknown ledger-wire mutation."),
        };
    }

    private static string MutateEntryWire(string root, string mutation)
    {
        string validEntry = "{\"block_number\":\"0\",\"intermediate_index\":\"1\"," + "\"neuron_reset_generation\":1}";
        return mutation switch
        {
            "numeric-block" => root.Replace(
                "[]",
                "[" + validEntry.Replace("\"0\"", "0", StringComparison.Ordinal) + "]",
                StringComparison.Ordinal
            ),
            "leading-zero" => root.Replace(
                "[]",
                "[" + validEntry.Replace("\"0\"", "\"00\"", StringComparison.Ordinal) + "]",
                StringComparison.Ordinal
            ),
            "boolean-generation" => EntryMutation(root, validEntry, "1", "true"),
            "zero-generation" => EntryMutation(root, validEntry, "1", "0"),
            "float-generation" => EntryMutation(root, validEntry, "1", "1.5"),
            "entry-scalar" => root.Replace("[]", "[1]", StringComparison.Ordinal),
            "entry-field" => root.Replace("[]", "[{\"unknown\":0}]", StringComparison.Ordinal),
            _ => throw new InvalidOperationException("Unknown entry-wire mutation."),
        };
    }

    private static string EntryMutation(
        string root,
        string validEntry,
        string sourceGeneration,
        string replacementGeneration
    )
    {
        string mutatedEntry = validEntry.Replace(
            "neuron_reset_generation\":" + sourceGeneration,
            "neuron_reset_generation\":" + replacementGeneration,
            StringComparison.Ordinal
        );
        return root.Replace("[]", "[" + mutatedEntry + "]", StringComparison.Ordinal);
    }
}
