using System;
using System.Collections.Generic;
using Kamerton.Contracts.V1.Diagnostics;
using Xunit;

namespace Kamerton.Educational.Tests.CompletedReset;

/// <summary>Checks ownership and replay identity of shared reset snapshots, not reset numerics.</summary>
public sealed class CompletedResetSnapshotValueTests
{
    private static readonly string Identity = new('a', 64);
    private static readonly string OtherIdentity = new('b', 64);

    /// <summary>Caller edits cannot alter the captured sparse ledger or its canonical bytes.</summary>
    [Fact]
    public void ShouldKeepLedgerValueWhenCallerReplacesEntriesAndPayloadBytes()
    {
        // Given: a sparse ledger and an independently constructed equal snapshot.
        CompletedResetLedgerEntrySnapshot[] entries = [new(1, 3, 2), new(2, 4, 5)];
        byte[] payload = [1, 2, 3];
        CompletedResetLedgerSnapshot snapshot = new(Identity, entries, payload, Identity);
        CompletedResetLedgerSnapshot equivalent = new(Identity, [new(1, 3, 2), new(2, 4, 5)], [1, 2, 3], Identity);

        // When: the source arrays are replaced and the read-only views are offered mutation.
        entries[0] = new(9, 9, 9);
        payload[0] = 9;
        Assert.Throws<NotSupportedException>(() => ((IList<byte>)snapshot.CanonicalPayload)[0] = 8);
        Assert.Throws<NotSupportedException>(() =>
            ((IList<CompletedResetLedgerEntrySnapshot>)snapshot.Entries)[0] = entries[0]
        );

        // Then: both collections retain their independent value and equal values hash equally.
        Assert.Equal(equivalent, snapshot);
        Assert.Equal(equivalent.GetHashCode(), snapshot.GetHashCode());
        Assert.True(snapshot == equivalent);
        Assert.False(snapshot != equivalent);
        Assert.Equal(new CompletedResetLedgerEntrySnapshot(1, 3, 2), snapshot.Entries[0]);
        Assert.Equal<byte>([1, 2, 3], snapshot.CanonicalPayload);
    }

    /// <summary>All selected event slices and canonical bytes are captured before caller mutation.</summary>
    [Fact]
    public void ShouldKeepEventValueWhenCallerReplacesSelectionAndPayloadBytes()
    {
        // Given: a multi-slice event, with two separately allocated equal representations.
        CompletedResetEventSliceSnapshot[] selected = [Slice(1), Slice(3)];
        byte[] payload = [4, 5];
        CompletedResetEventSnapshot snapshot = Event(selected, payload);
        CompletedResetEventSnapshot equivalent = Event([Slice(1), Slice(3)], [4, 5]);

        // When: the caller changes both input buffers after capture.
        selected[0] = Slice(7);
        payload[0] = 9;
        Assert.Throws<NotSupportedException>(() => ((IList<byte>)snapshot.CanonicalPayload)[0] = 8);
        Assert.Throws<NotSupportedException>(() =>
            ((IList<CompletedResetEventSliceSnapshot>)snapshot.SelectedSlices)[0] = selected[0]
        );

        // Then: the event's replay state, equality, and hash remain independent of those buffers.
        Assert.Equal(equivalent, snapshot);
        Assert.Equal(equivalent.GetHashCode(), snapshot.GetHashCode());
        Assert.True(snapshot == equivalent);
        Assert.False(snapshot != equivalent);
        Assert.Equal(Slice(1), snapshot.SelectedSlices[0]);
        Assert.Equal<byte>([4, 5], snapshot.CanonicalPayload);
    }

    /// <summary>Equal digests alone cannot substitute a different ledger representation.</summary>
    /// <param name="mutation">One independent replay-identity difference.</param>
    [Theory]
    [InlineData("initialization", Label = "different-initialization-authority")]
    [InlineData("entries", Label = "different-sparse-generation")]
    [InlineData("order", Label = "different-entry-order")]
    [InlineData("payload", Label = "different-canonical-bytes")]
    [InlineData("digest", Label = "different-payload-digest")]
    public void ShouldDistinguishLedgerWhenAnyRetainedReplayValueDiffers(string mutation)
    {
        // Given: identical entries and bytes except for one independently addressed difference.
        CompletedResetLedgerEntrySnapshot first = new(0, 1, 2);
        CompletedResetLedgerEntrySnapshot second = new(0, 3, 4);
        CompletedResetLedgerSnapshot baseline = new(Identity, [first, second], [1, 2], Identity);
        CompletedResetLedgerSnapshot changed = mutation switch
        {
            "initialization" => new(OtherIdentity, [first, second], [1, 2], Identity),
            "entries" => new(Identity, [first with { ResetGeneration = 3 }, second], [1, 2], Identity),
            "order" => new(Identity, [second, first], [1, 2], Identity),
            "payload" => new(Identity, [first, second], [1, 3], Identity),
            "digest" => new(Identity, [first, second], [1, 2], OtherIdentity),
            _ => throw new ArgumentOutOfRangeException(nameof(mutation)),
        };

        // When: value equality compares the snapshots through object and typed operations.
        bool equal = baseline.Equals((object)changed);

        // Then: the changed representation cannot alias the original, even with matching other fields.
        Assert.False(equal);
        Assert.True(baseline != changed);
        Assert.False(baseline.Equals((object)"not-a-ledger"));
    }

    /// <summary>Event identity binds authority, generation, selection, and retained bytes.</summary>
    /// <param name="mutation">One independent event replay difference.</param>
    [Theory]
    [InlineData("action", Label = "different-action-authority")]
    [InlineData("policy", Label = "missing-policy-authority")]
    [InlineData("seed", Label = "different-parameter-seed")]
    [InlineData("generation", Label = "different-post-generation")]
    [InlineData("selection", Label = "different-selected-slice-order")]
    [InlineData("payload", Label = "different-event-payload")]
    public void ShouldDistinguishEventWhenRetainedReplayStateDiffers(string mutation)
    {
        // Given: one event and one adjacent authority/state mutation.
        CompletedResetEventSnapshot baseline = Event([Slice(1), Slice(3)], [4, 5]);
        CompletedResetEventSnapshot changed = mutation switch
        {
            "action" => Event([Slice(1), Slice(3)], [4, 5], action: OtherIdentity),
            "policy" => Event([Slice(1), Slice(3)], [4, 5], policy: null),
            "seed" => Event([Slice(1), Slice(3)], [4, 5], seed: "18"),
            "generation" => Event([Slice(1), Slice(3)], [4, 5], postGeneration: "generation-3"),
            "selection" => Event([Slice(3), Slice(1)], [4, 5]),
            "payload" => Event([Slice(1), Slice(3)], [4, 6]),
            _ => throw new ArgumentOutOfRangeException(nameof(mutation)),
        };

        // When: event value equality compares the retained copies.
        bool equal = baseline.Equals((object)changed);

        // Then: none of these differences can be hidden by the other matching identity fields.
        Assert.False(equal);
        Assert.True(baseline != changed);
        Assert.False(baseline.Equals((object)"not-an-event"));
    }

    /// <summary>A missing array entry is never a captured sparse reset entry or selected event slice.</summary>
    /// <param name="carrier">The existing snapshot constructor receiving the malformed collection.</param>
    [Theory]
    [InlineData("ledger", Label = "missing-ledger-entry")]
    [InlineData("event", Label = "missing-event-slice")]
    public void ShouldRefuseCaptureWhenSnapshotCollectionContainsMissingEntry(string carrier)
    {
        // Given: a collection whose first entry is absent rather than a real immutable value.
        void Capture()
        {
            if (carrier == "ledger")
            {
                _ = new CompletedResetLedgerSnapshot(Identity, [null!], [1], Identity);
            }
            else
            {
                _ = Event([null!], [1]);
            }
        }

        // When: the constructor captures the source collection.
        ArgumentException error = Assert.Throws<ArgumentException>(Capture);

        // Then: the refusal identifies the bad collection, not a later comparison or hash failure.
        Assert.Equal("source", error.ParamName);
    }

    private static CompletedResetEventSliceSnapshot Slice(int intermediateIndex)
    {
        return new(
            BlockNumber: 0,
            IntermediateIndex: intermediateIndex,
            UpdateCohortOrdinal: 1,
            ResetGeneration: 2,
            UpProjectionRowSha256: Identity,
            GateProjectionRowSha256: Identity,
            DownProjectionColumnSha256: Identity
        );
    }

    private static CompletedResetEventSnapshot Event(
        CompletedResetEventSliceSnapshot[] selected,
        byte[] payload,
        string? action = null,
        string? policy = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        string seed = "17",
        string postGeneration = "generation-2"
    )
    {
        return new(
            actionIdentitySha256: action ?? Identity,
            initializationIdentitySha256: Identity,
            policyIdentitySha256: policy,
            parameterSeed: seed,
            optimizerVariantId: "adamw32",
            selectedSlices: selected,
            preParameterGenerationId: "generation-1",
            postParameterGenerationId: postGeneration,
            preLedgerSha256: Identity,
            postLedgerSha256: OtherIdentity,
            canonicalPayload: payload,
            payloadSha256: Identity
        );
    }
}
