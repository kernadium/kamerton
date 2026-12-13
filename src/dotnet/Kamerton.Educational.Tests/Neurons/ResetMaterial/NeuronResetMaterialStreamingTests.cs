using System;
using System.Collections.Generic;
using System.IO;
using System.Security.Cryptography;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.OptimizerSupport.Reset;
using Kamerton.TestSupport.Streams;
using Xunit;

namespace Kamerton.Educational.Tests.Neurons.ResetMaterial;

/// <summary>Verifies reset slices use stable bounded sources outside artifact publication.</summary>
public sealed class NeuronResetMaterialStreamingTests
{
    /// <summary>Verifies each fp32 slice is hashed and decoded through two fresh bounded readers.</summary>
    [Fact]
    public void ShouldDecodeThreePrimarySourcesWhenFreshBoundedPassesAreUsed()
    {
        // Given: three stable one-byte-fragmented sources in the exact reset-slice roles
        NeuronResetMaterialTestContext context = NeuronResetMaterialTestContext.Create();
        SequencedResetByteSource up = Stable([1.25F, -2.0F]);
        SequencedResetByteSource gate = Stable([3.0F, 4.0F]);
        SequencedResetByteSource down = Stable([-5.0F, 6.0F]);
        NeuronResetMaterialResult result = CreateResult(context, up, gate, down);

        // When: the optimizer authenticates identities, finiteness, and cross-pass stability
        IReadOnlyList<AuthenticatedNeuronResetSlice> decoded = ResetSliceAuthentication.AuthenticateAndDecodeResult(
            context.Plan,
            context.Generation,
            context.Request,
            result
        );

        // Then: all three sources were reopened twice and only bounded requests were made
        AuthenticatedNeuronResetSlice slice = Assert.Single(decoded);
        Assert.Equal([1.25F, -2.0F], slice.UpProjectionRow.ToArray());
        Assert.Equal([3.0F, 4.0F], slice.GateProjectionRow.ToArray());
        Assert.Equal([-5.0F, 6.0F], slice.DownProjectionColumn.ToArray());
        Assert.All([up, gate, down], source =>
        {
            Assert.Equal(2, source.OpenCount);
            Assert.All(source.OpenedStreams, stream => Assert.InRange(stream.MaximumRequestedByteCount, 1, 64 * 1024));
        });
    }

    /// <summary>Verifies changed bytes take precedence over the semantic validity of replacement values.</summary>
    [Theory]
    [InlineData(1.0F, 3.0F, Label = "finite-replacement")]
    [InlineData(float.PositiveInfinity, 2.0F, Label = "nonfinite-replacement")]
    public void ShouldRejectChangedBytesWhenResetMaterialIsReadAgain(float replacementFirst, float replacementSecond)
    {
        // Given: the up-projection returns the original pair once and the replacement on its second read
        NeuronResetMaterialTestContext context = NeuronResetMaterialTestContext.Create();
        byte[] first = NeuronResetMaterialTestContext.Encode([1.0F, 2.0F]);
        byte[] changed = NeuronResetMaterialTestContext.Encode([replacementFirst, replacementSecond]);
        SequencedResetByteSource up = new(first, changed);
        NeuronResetMaterialResult result = CreateResult(context, up, Stable([3.0F, 4.0F]), Stable([-5.0F, 6.0F]));

        // When: the decode pass reads a different pair of values than the hash pass
        OptimizerException error = Assert.Throws<OptimizerException>(() =>
            ResetSliceAuthentication.AuthenticateAndDecodeResult(
                context.Plan,
                context.Generation,
                context.Request,
                result
            )
        );

        // Then: both changes are refused as unstable bytes, even when the new value is nonfinite
        Assert.Contains("changed", error.Message, StringComparison.OrdinalIgnoreCase);
        Assert.Equal(2, up.OpenCount);
    }

    /// <summary>Verifies checksum refusal precedes nonfinite classification for tampered bytes.</summary>
    [Fact]
    public void ShouldRefuseBeforeNonfiniteClassificationWhenDigestIsWrong()
    {
        // Given: stable infinity bytes paired with a different expected payload identity
        NeuronResetMaterialTestContext context = NeuronResetMaterialTestContext.Create();
        SequencedResetByteSource up = Stable([float.PositiveInfinity, 0.0F]);
        NeuronResetMaterialResult result = CreateResult(
            context,
            up,
            Stable([3.0F, 4.0F]),
            Stable([-5.0F, 6.0F]),
            upPayloadSha256: new string('0', 64)
        );

        // When: the identity-only bounded pass authenticates before semantic decoding
        OptimizerException error = Assert.Throws<OptimizerException>(() =>
            ResetSliceAuthentication.AuthenticateAndDecodeResult(
                context.Plan,
                context.Generation,
                context.Request,
                result
            )
        );

        // Then: tampering remains a checksum refusal and no finite-classification pass opens
        Assert.Contains("SHA-256", error.Message, StringComparison.Ordinal);
        Assert.Equal(1, up.OpenCount);
    }

    /// <summary>Verifies the bounded in-memory reset DTO refuses more than 16 MiB.</summary>
    [Fact]
    public void ShouldRefuseWholeByteInputWhenResetPayloadIsOversized()
    {
        // Given: a caller-owned array one byte above the explicit tiny-adapter bound
        byte[] oversized = new byte[checked((int)NeuronResetTensorMaterial.TinyPayloadMaximumByteCount + 1)];

        // When: the bounded in-memory constructor attempts to capture it
        OptimizerException error = Assert.Throws<OptimizerException>(() =>
            new NeuronResetTensorMaterial(
                "blocks.0.up.weight",
                NeuronResetTensorAxis.Row,
                0,
                1,
                1,
                oversized,
                new string('0', 64)
            )
        );

        // Then: the bounded in-memory constructor names its explicit bound and admits no payload
        Assert.Contains("16 MiB", error.Message, StringComparison.Ordinal);
    }

    private static NeuronResetMaterialResult CreateResult(
        NeuronResetMaterialTestContext context,
        SequencedResetByteSource up,
        SequencedResetByteSource gate,
        SequencedResetByteSource down,
        string? upPayloadSha256 = null
    )
    {
        NeuronResetSelection selection = context.Selection;
        return new NeuronResetMaterialResult(
            context.Request,
            NeuronResetMaterialContract.ProviderIdentity,
            context.Request.ParameterSeedIdentity,
            NeuronResetMaterialContract.RouteIdentity,
            context.Request.InitializationLineageIdentitySha256,
            [
                new NeuronResetSliceMaterial(
                    selection,
                    Tensor(context.Up, NeuronResetTensorAxis.Row, selection, up, upPayloadSha256),
                    Tensor(context.Gate, NeuronResetTensorAxis.Row, selection, gate),
                    Tensor(context.Down, NeuronResetTensorAxis.Column, selection, down)
                ),
            ]
        );
    }

    private static NeuronResetTensorMaterial Tensor(
        ParameterShapeDescriptor descriptor,
        NeuronResetTensorAxis axis,
        NeuronResetSelection selection,
        SequencedResetByteSource source,
        string? payloadSha256 = null
    )
    {
        ulong extent = axis == NeuronResetTensorAxis.Row ? descriptor.Shape[1] : descriptor.Shape[0];
        return new NeuronResetTensorMaterial(
            descriptor.Name.CanonicalName,
            axis,
            selection.IntermediateIndex,
            extent,
            extent,
            source,
            payloadSha256 ?? Convert.ToHexStringLower(SHA256.HashData(source.FirstPayload))
        );
    }

    private static SequencedResetByteSource Stable(ReadOnlySpan<float> values)
    {
        byte[] payload = NeuronResetMaterialTestContext.Encode(values);
        return new SequencedResetByteSource(payload, payload);
    }
}

/// <summary>Test source returning one configured payload per fresh bounded reader.</summary>
internal sealed class SequencedResetByteSource(params byte[][] payloads) : IOptimizerBoundedByteSource
{
    private readonly List<FragmentedReadStream> openedStreams = [];

    public ulong ByteCount => checked((ulong)FirstPayload.LongLength);

    internal byte[] FirstPayload => payloads[0];

    internal int OpenCount { get; private set; }

    internal IReadOnlyList<FragmentedReadStream> OpenedStreams => openedStreams;

    public Stream OpenSource()
    {
        int payloadIndex = Math.Min(OpenCount, payloads.Length - 1);
        FragmentedReadStream stream = new(payloads[payloadIndex], fragmentByteCount: 1);
        openedStreams.Add(stream);
        OpenCount++;
        return stream;
    }
}
