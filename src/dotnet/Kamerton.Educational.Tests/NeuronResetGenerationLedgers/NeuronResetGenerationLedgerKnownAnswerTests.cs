using System;
using System.Collections.Generic;
using System.Text;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.Diagnostics;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Xunit;

namespace Kamerton.Educational.Tests.NeuronResetGenerationLedgers;

/// <summary>Verifies immutable generation-ledger values and canonical known answers.</summary>
public sealed class NeuronResetGenerationLedgerKnownAnswerTests
{
    /// <summary>Verifies the sole empty root matches the canonical byte identity.</summary>
    [Fact]
    public void ShouldMatchExactKnownAnswerWhenAuthenticatedRootIsEncoded()
    {
        // Given: One authenticated initialization lineage and its lawful empty ledger root
        NeuronResetGenerationLedger root = NeuronResetGenerationLedger.CreateRoot(
            NeuronResetGenerationLedgerTestContext.InitializationIdentity
        );

        // When: The root is encoded and its exact payload identity is computed
        byte[] payload = NeuronResetGenerationLedgerCodec.Encode(
            NeuronResetGenerationLedgerTestContext.CreatePlan(),
            root
        );
        string identity = NeuronResetGenerationLedgerCodec.Hash(payload);

        // Then: The frozen canonical bytes, digest, and no-newline boundary all match
        Assert.Equal(NeuronResetGenerationLedgerTestContext.RootWire, payload);
        Assert.Equal("3f85cbdb387dbc3f847d1384e2332f9573a90ceda70a29d51b17581a8c47a576", identity);
        Assert.NotEqual((byte)'\n', payload[^1]);
    }

    /// <summary>Verifies two sparse coordinates match the independent canonical byte identity.</summary>
    [Fact]
    public void ShouldMatchExactKnownAnswerWhenMultipleCoordinatesAdvance()
    {
        // Given: An empty authenticated root and two numerically sorted slice coordinates
        ParameterShapePlan plan = NeuronResetGenerationLedgerTestContext.CreatePlan();
        NeuronResetGenerationLedger root = NeuronResetGenerationLedger.CreateRoot(
            NeuronResetGenerationLedgerTestContext.InitializationIdentity
        );

        // When: Both first generations are derived and encoded
        NeuronResetGenerationLedger candidate = root.Advance(
            plan,
            [new NeuronCoordinate(0, 2), new NeuronCoordinate(1, 0)]
        );
        byte[] payload = NeuronResetGenerationLedgerCodec.Encode(plan, candidate);

        // Then: The multi-entry wire form and exact SHA-256 match the canonical reference
        Assert.Equal(NeuronResetGenerationLedgerTestContext.MultiEntryWire, payload);
        Assert.Equal(
            "f4947a36c076d59ff42131e5a4da3eac507a290ccf8f78ffa0dc54f8ccdf12b4",
            NeuronResetGenerationLedgerCodec.Hash(payload)
        );
    }

    /// <summary>Verifies strict decoding reproduces both value and bytes.</summary>
    [Fact]
    public void ShouldRoundTripByteExactlyWhenCanonicalLedgerIsDecoded()
    {
        // Given: The exact canonical multi-entry known answer
        ParameterShapePlan plan = NeuronResetGenerationLedgerTestContext.CreatePlan();
        byte[] payload = [.. NeuronResetGenerationLedgerTestContext.MultiEntryWire];

        // When: The strict decoder admits and re-encodes the complete ledger
        NeuronResetGenerationLedger decoded = NeuronResetGenerationLedgerCodec.Decode(plan, payload);
        byte[] repeated = NeuronResetGenerationLedgerCodec.Encode(plan, decoded);

        // Then: The immutable semantic value and its first wire form do not drift
        NeuronResetGenerationLedger expected = NeuronResetGenerationLedger
            .CreateRoot(NeuronResetGenerationLedgerTestContext.InitializationIdentity)
            .Advance(plan, [new NeuronCoordinate(0, 2), new NeuronCoordinate(1, 0)]);
        Assert.Equal(expected, decoded);
        Assert.Equal(payload, repeated);
    }

    /// <summary>Verifies absent, repeated, and adjacent generations derive without mutation.</summary>
    [Fact]
    public void ShouldDeriveGenerationsPurelyWhenSelectedSlicesAdvance()
    {
        // Given: One authenticated empty root
        ParameterShapePlan plan = NeuronResetGenerationLedgerTestContext.CreatePlan();
        NeuronResetGenerationLedger root = NeuronResetGenerationLedger.CreateRoot(
            NeuronResetGenerationLedgerTestContext.InitializationIdentity
        );

        // When: One slice advances twice and then advances beside one new slice
        NeuronResetGenerationLedger first = root.Advance(plan, [new NeuronCoordinate(0, 1)]);
        NeuronResetGenerationLedger repeated = first.Advance(plan, [new NeuronCoordinate(0, 1)]);
        NeuronResetGenerationLedger multiple = repeated.Advance(
            plan,
            [new NeuronCoordinate(0, 1), new NeuronCoordinate(1, 2)]
        );

        // Then: Absent means zero only for derivation and every predecessor remains unchanged
        Assert.Empty(root.NeuronResetGenerationEntries);
        Assert.Equal(1, first.NeuronResetGenerationEntries[0].NeuronResetGeneration);
        Assert.Equal(2, repeated.NeuronResetGenerationEntries[0].NeuronResetGeneration);
        Assert.Collection(
            multiple.NeuronResetGenerationEntries,
            entry => AssertEntry(entry, 0, 1, 3),
            entry => AssertEntry(entry, 1, 2, 1)
        );
        Assert.Equal(2, repeated.NeuronResetGenerationEntries[0].NeuronResetGeneration);
    }

    /// <summary>Verifies ledger construction captures a caller-owned mutable entry sequence.</summary>
    [Fact]
    public void ShouldRetainCapturedEntryWhenCallerMutatesSourceArray()
    {
        // Given: A caller-owned array containing one valid sparse entry
        NeuronResetGenerationEntry original = new(0, 1, 2);
        NeuronResetGenerationEntry[] source = [original];
        NeuronResetGenerationLedger ledger = new(NeuronResetGenerationLedgerTestContext.InitializationIdentity, source);

        // When: The caller replaces its array member after ledger construction
        source[0] = new NeuronResetGenerationEntry(1, 2, 3);

        // Then: The ledger retains only its immutable captured entry
        Assert.Same(original, ledger.NeuronResetGenerationEntries[0]);
    }

    /// <summary>Verifies exposed sparse entries cannot mutate the captured ledger.</summary>
    [Fact]
    public void ShouldRefuseMutationWhenCapturedEntriesAreExposed()
    {
        // Given: One ledger exposing its captured entries through a read-only sequence
        NeuronResetGenerationLedger ledger = new(
            NeuronResetGenerationLedgerTestContext.InitializationIdentity,
            [new NeuronResetGenerationEntry(0, 1, 2)]
        );
        IList<NeuronResetGenerationEntry> exposed = Assert.IsAssignableFrom<IList<NeuronResetGenerationEntry>>(
            ledger.NeuronResetGenerationEntries
        );

        // When: A caller attempts to replace an exposed member
        void Mutate()
        {
            exposed[0] = new NeuronResetGenerationEntry(1, 2, 3);
        }

        // Then: The immutable collection refuses the mutation and retains its entry
        Assert.Throws<NotSupportedException>(Mutate);
        AssertEntry(ledger.NeuronResetGenerationEntries[0], 0, 1, 2);
    }

    private static void AssertEntry(
        NeuronResetGenerationEntry entry,
        int blockNumber,
        int intermediateIndex,
        int generation
    )
    {
        Assert.Equal(blockNumber, entry.BlockNumber);
        Assert.Equal(intermediateIndex, entry.IntermediateIndex);
        Assert.Equal(generation, entry.NeuronResetGeneration);
    }
}

internal static class NeuronResetGenerationLedgerTestContext
{
    internal const string InitializationIdentity = "0101010101010101010101010101010101010101010101010101010101010101";

    internal static readonly byte[] RootWire = Encoding.UTF8.GetBytes(
        "{\"initialization_event_identity_sha256\":\""
            + InitializationIdentity
            + "\",\"neuron_reset_generation_entries\":[],\"schema\":\"kamerton."
            + "neuron-reset-generation-ledger/v1\"}"
    );

    internal static readonly byte[] MultiEntryWire = Encoding.UTF8.GetBytes(
        "{\"initialization_event_identity_sha256\":\""
            + InitializationIdentity
            + "\",\"neuron_reset_generation_entries\":[{\"block_number\":\"0\","
            + "\"intermediate_index\":\"2\",\"neuron_reset_generation\":1},{\"block_number\":"
            + "\"1\",\"intermediate_index\":\"0\",\"neuron_reset_generation\":1}],"
            + "\"schema\":\"kamerton.neuron-reset-generation-ledger/v1\"}"
    );

    internal static ParameterShapePlan CreatePlan()
    {
        return ParameterShapePlan.Create(
            new ModelConfiguration(
                inputWidth: 2,
                modelWidth: 2,
                intermediateWidth: 3,
                blockCount: 2,
                outputWidth: 2,
                outputBias: false,
                rmsEpsilon: 1.0E-6
            )
        );
    }
}
