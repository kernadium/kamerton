using System.Collections;
using System.Collections.Generic;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Engine.Parameter;
using Xunit;
using static Kamerton.Educational.Tests.Parameter.Registry.ParameterRegistryTestData;

namespace Kamerton.Educational.Tests.Parameter.Registry;

/// <summary>Verifies candidate capture and fingerprint field separation.</summary>
public sealed class ParameterRegistrySnapshotTests
{
    /// <summary>Verifies shared read-only input storage becomes distinct owned parameter storage.</summary>
    [Fact]
    public void ShouldPublishDistinctOwnedCopiesWhenInputViewsShareStorage()
    {
        // Given: two candidate tensor views over distinct slices of one shared arena.
        ModelConfiguration configuration = ParameterRegistryTestData.Configuration(outputBias: true);
        CandidateFixture fixture = Candidates(configuration);
        float[] sharedArena = [5F, 6F, 7F, 8F, 9F, 10F, 11F, 12F, 13F, 14F, 15F, 16F];
        TensorShape sharedShape = fixture.Candidates[1].Tensor.Shape;
        TensorView upProjection = SharedArenaView(sharedArena, sharedShape, offset: 0);
        TensorView gateProjection = SharedArenaView(sharedArena, sharedShape, offset: 6);
        fixture.Candidates[1] = new InitialMatrixCandidate(fixture.Candidates[1].Name, upProjection);
        fixture.Candidates[2] = new InitialMatrixCandidate(fixture.Candidates[2].Name, gateProjection);

        // When: the initial registry snapshots the complete candidate collection.
        ParameterRegistry registry = ParameterRegistry.CreateInitial(configuration, fixture.Candidates);

        // Then: each parameter owns the correct values in distinct registry storage.
        Assert.Equal(upProjection.StorageIdentity, gateProjection.StorageIdentity);
        Assert.Equal([5F, 6F, 7F, 8F, 9F, 10F], Values(registry, "blocks.00000000.up_projection.weight"));
        Assert.Equal([11F, 12F, 13F, 14F, 15F, 16F], Values(registry, "blocks.00000000.gate_projection.weight"));
        AssertOwnedAndDistinct(registry, fixture);
    }

    /// <summary>Verifies a caller list cannot change candidate relationships after validation.</summary>
    [Fact]
    public void ShouldCaptureEachCandidateOnceWhenListChangesBetweenReads()
    {
        // Given: a candidate list that changes every entry after its first read.
        ModelConfiguration configuration = ParameterRegistryTestData.Configuration(outputBias: true);
        CandidateFixture fixture = Candidates(configuration);
        SwitchingCandidateList switching = new(fixture.Candidates);

        // When: the registry captures and validates the switching list.
        ParameterRegistry registry = ParameterRegistry.CreateInitial(configuration, switching);

        // Then: first-read values and identity are retained with one read per entry.
        Assert.Equal([5F, 6F, 7F, 8F, 9F, 10F], Values(registry, "blocks.00000000.up_projection.weight"));
        Assert.Equal([11F, 12F, 13F, 14F, 15F, 16F], Values(registry, "blocks.00000000.gate_projection.weight"));
        Assert.Equal(ExpectedFingerprint, registry.ParameterGenerationId.Value);
        Assert.All(switching.ReadCounts, count => Assert.Equal(1, count));
    }

    /// <summary>Verifies canonical parameter names are part of the generation identity.</summary>
    [Fact]
    public void ShouldChangeFingerprintWhenParameterNameChanges()
    {
        // Given: a complete entry sequence with a baseline fingerprint and one renamed entry.
        ParameterRegistryEntry[] entries = CompleteEntries();
        ParameterGenerationId baseline = ParameterRegistryFingerprint.Compute(entries);
        entries[0] = new ParameterRegistryEntry(new ParameterName("output_projection.weight"), entries[0].Tensor);

        // When: the renamed sequence is fingerprinted.
        ParameterGenerationId changed = ParameterRegistryFingerprint.Compute(entries);

        // Then: the parameter-name change produces a different generation identity.
        Assert.NotEqual(baseline, changed);
    }

    /// <summary>Verifies canonical parameter sequence is part of the generation identity.</summary>
    [Fact]
    public void ShouldChangeFingerprintWhenParameterOrderChanges()
    {
        // Given: a complete entry sequence with two entries reordered after fingerprinting.
        ParameterRegistryEntry[] entries = CompleteEntries();
        ParameterGenerationId baseline = ParameterRegistryFingerprint.Compute(entries);
        (entries[2], entries[3]) = (entries[3], entries[2]);

        // When: the reordered sequence is fingerprinted.
        ParameterGenerationId changed = ParameterRegistryFingerprint.Compute(entries);

        // Then: the sequence change produces a different generation identity.
        Assert.NotEqual(baseline, changed);
    }

    /// <summary>Verifies logical dimensions are part of the generation identity.</summary>
    [Fact]
    public void ShouldChangeFingerprintWhenParameterShapeChanges()
    {
        // Given: a complete entry sequence with one tensor reshaped over identical values.
        ParameterRegistryEntry[] entries = CompleteEntries();
        ParameterGenerationId baseline = ParameterRegistryFingerprint.Compute(entries);
        float[] sameValues = entries[0].Tensor.GetReadOnlyStorage<float>().ToArray();
        TensorView reshaped = TensorView.AdmitContiguous(sameValues, new TensorShape([1, 4]), ElementDType.Binary32);
        entries[0] = new ParameterRegistryEntry(entries[0].Name, reshaped);

        // When: the reshaped sequence is fingerprinted.
        ParameterGenerationId changed = ParameterRegistryFingerprint.Compute(entries);

        // Then: the logical-shape change produces a different generation identity.
        Assert.NotEqual(baseline, changed);
    }

    /// <summary>Verifies the fingerprint known answer across its value-batch boundary.</summary>
    [Fact]
    public void ShouldMatchKnownAnswerWhenFingerprintCrossesValueBatchBoundary()
    {
        // Given: a 1,025-value entry that crosses the fingerprint batching boundary.
        // Test boundary: 1,025 values exercise the second 1,024-value hash batch.
        const int ValueCount = 1025;
        float[] values = new float[ValueCount];
        for (int valueIndex = 0; valueIndex < values.Length; valueIndex++)
        {
            values[valueIndex] = valueIndex;
        }

        ParameterRegistryEntry[] entries =
        [
            new ParameterRegistryEntry(
                new ParameterName("final_normalization.normalization_scale"),
                TensorView.AdmitContiguous(values, new TensorShape([ValueCount]), ElementDType.Binary32)
            ),
        ];

        // When: the entry sequence is fingerprinted across both value batches.
        ParameterGenerationId actual = ParameterRegistryFingerprint.Compute(entries);

        // Then: the digest matches the independently computed boundary known answer.
        // Independently computed with Python hashlib and struct.pack("<f", value).
        Assert.Equal("c4ca80b5b09f5889299525f3639feda9dfb9d4378184534b96660f357abdc39f", actual.Value);
    }

    private static ParameterRegistryEntry[] CompleteEntries()
    {
        ModelConfiguration configuration = ParameterRegistryTestData.Configuration(outputBias: true);
        CandidateFixture fixture = Candidates(configuration);
        ParameterRegistry registry = ParameterRegistry.CreateInitial(configuration, fixture.Candidates);
        ParameterRegistryEntry[] entries = new ParameterRegistryEntry[registry.Count];
        for (int index = 0; index < entries.Length; index++)
        {
            entries[index] = registry[index];
        }

        return entries;
    }

    private static TensorView SharedArenaView(float[] sharedArena, TensorShape shape, ulong offset)
    {
        return TensorView.Admit(
            sharedArena,
            shape,
            [2, 1],
            offset,
            checked((ulong)sharedArena.LongLength),
            [0, 1],
            new NormalizedLayoutTransform([0, 1], [1, 1]),
            ElementDType.Binary32
        );
    }
}

internal sealed class SwitchingCandidateList : IReadOnlyList<InitialMatrixCandidate>
{
    private readonly InitialMatrixCandidate[] firstReads;
    private readonly InitialMatrixCandidate[] laterReads;
    private readonly int[] readCounts;

    internal SwitchingCandidateList(IReadOnlyList<InitialMatrixCandidate> candidates)
    {
        firstReads = new InitialMatrixCandidate[candidates.Count];
        for (int index = 0; index < firstReads.Length; index++)
        {
            firstReads[index] = candidates[index];
        }

        laterReads = (InitialMatrixCandidate[])firstReads.Clone();
        laterReads[1] = new InitialMatrixCandidate(firstReads[1].Name, firstReads[2].Tensor);
        laterReads[2] = new InitialMatrixCandidate(firstReads[2].Name, firstReads[1].Tensor);
        readCounts = new int[firstReads.Length];
    }

    public int Count => firstReads.Length;

    public InitialMatrixCandidate this[int index]
    {
        get
        {
            int readCount = readCounts[index]++;
            return readCount == 0 ? firstReads[index] : laterReads[index];
        }
    }

    internal IReadOnlyList<int> ReadCounts => readCounts;

    public IEnumerator<InitialMatrixCandidate> GetEnumerator()
    {
        for (int index = 0; index < Count; index++)
        {
            yield return this[index];
        }
    }

    IEnumerator IEnumerable.GetEnumerator()
    {
        return GetEnumerator();
    }
}
