using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.Diagnostics;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Educational.Runner.Artifact;
using Kamerton.Educational.Tests.Artifact.Publication;
using Kamerton.Educational.Tests.Optimizer.State;
using Kamerton.RunnerSupport;
using Kamerton.TestSupport.Streams;
using Xunit;

namespace Kamerton.Educational.Tests.Optimizer.Artifact;

/// <summary>Verifies the optimizer persists through bounded three-member stages.</summary>
public sealed class OptimizerArtifactStreamingTests
{
    /// <summary>Verifies streamed dump and load preserve either closed optimizer variant.</summary>
    /// <param name="optimizerVariantValue">The closed optimizer variant value.</param>
    [Theory]
    [InlineData((int)OptimizerVariant.AdamW32, Label = "adamw32")]
    [InlineData((int)OptimizerVariant.HybridBlockwiseAdamW8Bit, Label = "hybrid-blockwise-q8")]
    public void ShouldRoundTripWithoutWholePayloadAdaptersWhenFilesystemStageIsUsed(int optimizerVariantValue)
    {
        // Given: one live optimizer candidate and a runner-owned private filesystem stage
        OptimizerStateCodecTestContext context = OptimizerStateCodecTestContext.Create(
            (OptimizerVariant)optimizerVariantValue
        );
        OptimizerStateAndLedger candidate = new(
            context.Candidate.OptimizerState,
            context.Candidate.NeuronResetGenerationLedger.Advance(
                context.ParameterPlan,
                [new NeuronCoordinate(0, 0), new NeuronCoordinate(0, 1)]
            ),
            context.Candidate.SourceConfigurationSha256
        );
        using RunnerOptimizerArtifactStageSet stageSet = new();

        // When: the optimizer completes its exact set and reloads only bounded sources
        OptimizerStateArtifactSources sources = OptimizerStateCodec.Dump(context.Bindings, candidate, stageSet);
        OptimizerStateAndLedger loaded = OptimizerStateCodec.Load(
            context.Bindings,
            sources,
            sources.DescriptorSource.ByteCount,
            OptimizerStateArtifactCodec.Hash(sources.DescriptorBytes)
        );

        // Then: all three named extents remain reopenable and the semantic candidate is complete
        Assert.InRange(sources.DescriptorSource.ByteCount, 1UL, OptimizerStateArtifactCodec.MaximumDescriptorByteCount);
        Assert.True(sources.StateTensorPackSource.ByteCount > 0);
        Assert.True(sources.NeuronResetGenerationLedgerSource.ByteCount > 0);
        Assert.Equal((OptimizerVariant)optimizerVariantValue, loaded.OptimizerState.OptimizerVariant);
        Assert.Equal(candidate.NeuronResetGenerationLedger, loaded.NeuronResetGenerationLedger);
        Assert.False(Directory.Exists(stageSet.StagingDirectory));
    }

    /// <summary>Verifies the runner adopts exactly three outputs before report-last commit.</summary>
    [Fact]
    public void ShouldPublishExactSetWhenRunnerAdoptsCompletedOptimizerStage()
    {
        // Given: a completed private optimizer set and an exact three-output publication plan
        string directory = ArtifactPublicationTestContext.CreateTestDirectory();
        try
        {
            OptimizerStateCodecTestContext context = OptimizerStateCodecTestContext.Create(OptimizerVariant.AdamW32);
            using RunnerOptimizerArtifactStageSet stageSet = new();
            OptimizerStateArtifactSources sources = OptimizerStateCodec.Dump(
                context.Bindings,
                context.Candidate,
                stageSet
            );
            ArtifactPublicationPlan plan = ArtifactPublicationTestContext.CreatePlan(
                directory,
                "descriptor",
                "state_tensorpack",
                "neuron_reset_generation_ledger"
            );
            using ArtifactPublicationTransaction transaction =
                ArtifactPublicationTestContext.CreateFileSystemTransaction(plan);

            // When: the existing transaction stages the members and publishes its report last
            IReadOnlyList<ArtifactReference> references = OptimizerArtifactPublication.StageOutputs(
                transaction,
                sources
            );
            Assert.False(Directory.Exists(stageSet.StagingDirectory));
            transaction.Commit(ArtifactPublicationTestContext.CreateReport(references));

            // Then: the exact set and commit-marker report are the only published result members
            Assert.Equal(OptimizerArtifactMemberContract.MemberCount, references.Count);
            Assert.Equal(
                ["descriptor", "state_tensorpack", "neuron_reset_generation_ledger"],
                references.Select(reference => reference.Name)
            );
            Assert.All(references, reference =>
                Assert.True(File.Exists(Path.Combine(directory, reference.Name + ".bin")))
            );
            Assert.True(File.Exists(Path.Combine(directory, "report.json")));
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    /// <summary>Verifies a declaration missing one member aborts every staged output.</summary>
    [Fact]
    public void ShouldPublishNothingWhenRequestDeclaresOnlyTwoOptimizerMembers()
    {
        // Given: a complete optimizer set but a request plan omitting the ledger member
        string directory = ArtifactPublicationTestContext.CreateTestDirectory();
        try
        {
            OptimizerStateCodecTestContext context = OptimizerStateCodecTestContext.Create(OptimizerVariant.AdamW32);
            using RunnerOptimizerArtifactStageSet stageSet = new();
            OptimizerStateArtifactSources sources = OptimizerStateCodec.Dump(
                context.Bindings,
                context.Candidate,
                stageSet
            );
            ArtifactPublicationPlan plan = ArtifactPublicationTestContext.CreatePlan(
                directory,
                "descriptor",
                "state_tensorpack"
            );
            using ArtifactPublicationTransaction transaction =
                ArtifactPublicationTestContext.CreateFileSystemTransaction(plan);

            // When: closed-set adoption reaches the undeclared required third member
            _ = Assert.Throws<ArtifactWriteException>(() =>
                OptimizerArtifactPublication.StageOutputs(transaction, sources)
            );

            // Then: the transaction aborts all earlier private output stages and publishes no report
            Assert.False(File.Exists(Path.Combine(directory, "descriptor.bin")));
            Assert.False(File.Exists(Path.Combine(directory, "state_tensorpack.bin")));
            Assert.False(File.Exists(Path.Combine(directory, "report.json")));
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    /// <summary>Verifies descriptor extent refusal occurs before a hostile source is opened.</summary>
    [Fact]
    public void ShouldRefuseBeforeReadWhenDescriptorDeclaresMoreThanTheLargestVariantBound()
    {
        // Given: a descriptor source whose external extent exceeds the fixed resident cap
        CountingBoundedByteSource descriptor = new(
            OptimizerStateArtifactCodec.MaximumBufferedDescriptorByteCount + 1UL
        );
        OptimizerMemoryBoundedByteSource contained = new([1]);

        // When: the three-member source composite authenticates descriptor admission first
        _ = Assert.Throws<OptimizerException>(() =>
            OptimizerStateArtifactSources.Open(descriptor, contained, contained)
        );

        // Then: no read or allocation is attempted against the oversized descriptor source
        Assert.Equal(0, descriptor.OpenCount);
    }

    /// <summary>Verifies an exact filesystem member cannot be sealed after a short write.</summary>
    [Fact]
    public void ShouldRefuseWhenRunnerStageMemberIsUnderwritten()
    {
        // Given: an exact two-byte private descriptor destination
        using RunnerOptimizerArtifactStageSet stageSet = new();
        IOptimizerBoundedByteSink sink = stageSet.BeginExact(OptimizerArtifactMember.Descriptor, 2);
        Stream destination = sink.OpenDestination();

        // When: the producer closes after emitting only one byte
        destination.WriteByte(1);
        _ = Assert.Throws<IOException>(destination.Dispose);

        // Then: the member remains unsealable and the closed set cannot complete
        _ = Assert.Throws<InvalidOperationException>(() => stageSet.Seal(OptimizerArtifactMember.Descriptor));
        _ = Assert.Throws<InvalidOperationException>(stageSet.Complete);
    }

    /// <summary>Verifies large whole-byte in-memory input is refused before opening.</summary>
    [Fact]
    public void ShouldRefuseBeforeReadWhenTinyAdapterMemberExceedsSixteenMebibytes()
    {
        // Given: a valid admitted descriptor extent and an oversized state declaration
        OptimizerMemoryBoundedByteSource descriptor = new([1]);
        CountingBoundedByteSource oversizedState = new(OptimizerTinyArtifactStageSet.MaximumMemberByteCount + 1UL);
        OptimizerMemoryBoundedByteSource ledger = new([1]);
        OptimizerStateArtifactSources sources = OptimizerStateArtifactSources.Open(descriptor, oversizedState, ledger);

        // When: the bounded in-memory adapter attempts to capture its members
        _ = Assert.Throws<OptimizerException>(() => OptimizerStateArtifactPayloads.FromSources(sources));

        // Then: the oversized state source is rejected from its extent without being opened
        Assert.Equal(0, oversizedState.OpenCount);
    }

    /// <summary>Verifies runner adoption binds contained bytes to the descriptor identities.</summary>
    [Fact]
    public void ShouldAbortPublicationWhenContainedMemberDisagreesWithDescriptor()
    {
        // Given: valid tiny payloads with one same-length state byte changed after descriptor creation
        string directory = ArtifactPublicationTestContext.CreateTestDirectory();
        try
        {
            OptimizerStateCodecTestContext context = OptimizerStateCodecTestContext.Create(OptimizerVariant.AdamW32);
            OptimizerStateArtifactPayloads payloads = OptimizerStateCodec.Dump(context.Bindings, context.Candidate);
            byte[] changedState = payloads.StateTensorPackBytes.ToArray();
            changedState[^1] ^= 1;
            OptimizerStateArtifactSources sources = OptimizerStateArtifactSources.Open(
                new OptimizerMemoryBoundedByteSource(payloads.DescriptorBytes),
                new OptimizerMemoryBoundedByteSource(changedState),
                new OptimizerMemoryBoundedByteSource(payloads.NeuronResetGenerationLedgerBytes)
            );
            ArtifactPublicationPlan plan = ArtifactPublicationTestContext.CreatePlan(
                directory,
                "descriptor",
                "state_tensorpack",
                "neuron_reset_generation_ledger"
            );
            using ArtifactPublicationTransaction transaction =
                ArtifactPublicationTestContext.CreateFileSystemTransaction(plan);

            // When: publication stages the changed member and compares its observed identity
            ArtifactWriteException error = Assert.Throws<ArtifactWriteException>(() =>
                OptimizerArtifactPublication.StageOutputs(transaction, sources)
            );

            // Then: the existing transaction aborts every stage and publishes no partial result
            Assert.Equal(ArtifactWriteException.OutputSetMismatch, error.Code);
            Assert.Empty(Directory.EnumerateFiles(directory));
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    /// <summary>Verifies direct ledger parsing remains correct under one-byte fragmented reads.</summary>
    [Fact]
    public void ShouldParseCanonicalLedgerWhenBoundedSourceFragmentsEveryRead()
    {
        // Given: canonical root-ledger bytes and a nonseekable one-byte source
        OptimizerStateCodecTestContext context = OptimizerStateCodecTestContext.Create(OptimizerVariant.AdamW32);
        NeuronResetGenerationLedger expected = context.Candidate.NeuronResetGenerationLedger.Advance(
            context.ParameterPlan,
            [new NeuronCoordinate(0, 0), new NeuronCoordinate(0, 1)]
        );
        byte[] payload = NeuronResetGenerationLedgerCodec.Encode(context.ParameterPlan, expected);
        FragmentedReadStream source = new(payload, fragmentByteCount: 1);

        // When: the bounded streaming parser authenticates extent, grammar, and digest
        NeuronResetGenerationLedger observed = ResetLedgerStreamingCodec.Read(
            context.ParameterPlan,
            source,
            checked((ulong)payload.Length),
            NeuronResetGenerationLedgerCodec.Hash(payload)
        );

        // Then: the semantic ledger is exact and no unbounded read request occurred
        Assert.Equal(expected, observed);
        Assert.InRange(source.MaximumRequestedByteCount, 1, 64 * 1024);
    }

    private sealed class CountingBoundedByteSource(ulong byteCount) : IOptimizerBoundedByteSource
    {
        public ulong ByteCount { get; } = byteCount;

        internal int OpenCount { get; private set; }

        public Stream OpenSource()
        {
            OpenCount++;
            throw new IOException("Oversized descriptor source must not be opened.");
        }
    }
}
