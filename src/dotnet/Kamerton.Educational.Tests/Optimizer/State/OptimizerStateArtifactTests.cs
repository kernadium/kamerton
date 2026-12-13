using System;
using System.Text;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Xunit;

namespace Kamerton.Educational.Tests.Optimizer.State;

/// <summary>Verifies exact outer optimizer-state descriptor known answers.</summary>
public sealed class OptimizerStateArtifactKnownAnswerTests
{
    private const string ShaA = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    private const string ShaB = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
    private const string ShaC = "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc";
    private const string ShaD = "dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd";
    private const string ExpectedDescriptorSha256 = "be18a6e3aa8343191a2059bc4a3b617d2bf01b25b4ae211e70372c48c926c28d";

    /// <summary>Verifies the independent reference descriptor identity.</summary>
    [Fact]
    public void ShouldMatchCanonicalKnownAnswerWhenArtifactIsEncoded()
    {
        // Given: The frozen outer tag and exact state TensorPack and ledger identities
        OptimizerStateCompatibility compatibility = OptimizerStateArtifactTestData.MaximumCompatibility();
        string maximalDigest = new('f', 64);
        OptimizerStateArtifact artifact = new(
            maximalDigest,
            compatibility,
            OptimizerVariant.HybridBlockwiseAdamW8Bit,
            maximalDigest,
            new PayloadIdentity(ulong.MaxValue, maximalDigest),
            new PayloadIdentity(ulong.MaxValue, maximalDigest)
        );

        // When: The descriptor is encoded through the registered RFC 8785 route
        byte[] payload = OptimizerStateArtifactCodec.Encode(artifact);
        string text = Encoding.UTF8.GetString(payload);

        // Then: Its exact length, digest, contract, and intentionally narrow contents agree
        Assert.Equal(707, compatibility.Encode().Length);
        Assert.Equal(OptimizerStateArtifactTestData.MaximumCompatibilitySha256, compatibility.ComputeSha256());
        Assert.Equal(1404, payload.Length);
        Assert.Equal(1404UL, OptimizerStateArtifactCodec.MaximumDescriptorByteCount);
        Assert.Equal(OptimizerStateArtifactCodec.MaximumDescriptorByteCount, (ulong)payload.Length);
        Assert.Equal(ExpectedDescriptorSha256, OptimizerStateArtifactCodec.Hash(payload));
        Assert.StartsWith("{\"configuration_sha256\"", text, StringComparison.Ordinal);
        Assert.Contains("\"contract_id\":\"kamerton:optimizer_state:1.0\"", text, StringComparison.Ordinal);
        Assert.Contains("\"optimizer_state_compatibility\"", text, StringComparison.Ordinal);
        Assert.False(text.EndsWith('\n', StringComparison.Ordinal));
        Assert.Equal(artifact, Decode(payload));
        byte[] oversized = [.. payload, (byte)' '];
        Assert.Equal(1405, oversized.Length);
        OptimizerException error = Assert.Throws<OptimizerException>(() => Decode(oversized));
        Assert.Contains("in [1,1404]", error.Message, StringComparison.Ordinal);
    }

    /// <summary>Verifies both protected variant wire identifiers round-trip exactly.</summary>
    /// <param name="variantValue">The closed optimizer variant value.</param>
    /// <param name="wireId">The protected wire identifier.</param>
    [Theory]
    [InlineData((int)OptimizerVariant.AdamW32, "adamw32", Label = "adamw32")]
    [InlineData(
        (int)OptimizerVariant.HybridBlockwiseAdamW8Bit,
        "hybrid_blockwise_adamw8bit",
        Label = "hybrid-blockwise-adamw8bit"
    )]
    public void ShouldRoundTripExactBytesWhenVariantIsSupported(int variantValue, string wireId)
    {
        // Given: One immutable descriptor using a closed OPT-STATE-001 variant
        OptimizerStateArtifact artifact = CreateArtifact((OptimizerVariant)variantValue);
        byte[] payload = OptimizerStateArtifactCodec.Encode(artifact);

        // When: The externally authenticated descriptor is strictly decoded
        OptimizerStateArtifact decoded = Decode(payload);

        // Then: Typed values, variant spelling, and canonical bytes all remain exact
        Assert.Equal(artifact, decoded);
        Assert.Contains(
            $"\"optimizer_variant\":\"{wireId}\"",
            Encoding.UTF8.GetString(payload),
            StringComparison.Ordinal
        );
        Assert.Equal(payload, OptimizerStateArtifactCodec.Encode(decoded));
        Assert.Equal(payload, ProtocolJson.Canonicalize(payload));
    }

    /// <summary>Verifies one nonempty contained payload receives an immutable exact identity.</summary>
    [Fact]
    public void ShouldDeriveExactIdentityWhenContainedPayloadIsNonempty()
    {
        // Given: One caller-owned contained optimizer-state payload
        byte[] payload = Encoding.ASCII.GetBytes("OTHERTPK\0state");

        // When: Its value identity is captured before the caller mutates the source array
        PayloadIdentity identity = PayloadIdentity.Create(payload);
        payload[0] ^= byte.MaxValue;

        // Then: The captured count and independent SHA-256 still identify the original bytes
        Assert.Equal(14UL, identity.ByteCount);
        Assert.Equal("ac7f720945f3c7f1b3df8c15880245d2dc0d272f87bb947c5270e145014732a3", identity.Sha256);
    }

    private static OptimizerStateArtifact CreateArtifact(OptimizerVariant optimizerVariant)
    {
        return new OptimizerStateArtifact(
            ShaA,
            OptimizerStateArtifactTestData.Compatibility(
                optimizerVariant == (OptimizerVariant)int.MaxValue ? OptimizerVariant.AdamW32 : optimizerVariant
            ),
            optimizerVariant,
            ShaB,
            new PayloadIdentity(1234, ShaC),
            new PayloadIdentity(321, ShaD)
        );
    }

    private static OptimizerStateArtifact Decode(byte[] payload)
    {
        return OptimizerStateArtifactCodec.Decode(
            payload,
            (ulong)payload.Length,
            OptimizerStateArtifactCodec.Hash(payload)
        );
    }
}

/// <summary>Verifies strict construction, identity, and wire refusals.</summary>
public sealed class OptimizerStateArtifactRefusalTests
{
    private const string ShaA = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    private const string ShaB = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
    private const string ShaC = "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc";
    private const string ShaD = "dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd";

    /// <summary>Verifies construction refuses values outside the exact descriptor domain.</summary>
    /// <param name="mutation">The one invalid construction value.</param>
    [Theory]
    [InlineData("payload-zero", Label = "payload-zero")]
    [InlineData("payload-digest", Label = "payload-digest")]
    [InlineData("configuration", Label = "configuration-digest")]
    [InlineData("generation", Label = "generation-digest")]
    [InlineData("variant", Label = "unknown-variant")]
    [InlineData("state-null", Label = "state-null")]
    [InlineData("ledger-null", Label = "ledger-null")]
    public void ShouldRefuseInvalidValueWhenArtifactIsConstructed(string mutation)
    {
        // Given: One value outside the immutable artifact or payload-identity domain

        // When: Construction attempts to capture and validate that value
        void Act()
        {
            _ = CreateInvalidValue(mutation);
        }

        // Then: No partially valid descriptor or normalized digest escapes
        Assert.Throws<OptimizerException>(Act);
    }

    /// <summary>Verifies invalid values inside authenticated canonical JSON are not normalized.</summary>
    /// <param name="mutation">The one closed field mutation.</param>
    [Theory]
    [InlineData("contract", Label = "contract")]
    [InlineData("configuration", Label = "configuration")]
    [InlineData("variant", Label = "variant")]
    [InlineData("generation", Label = "generation")]
    [InlineData("leading-zero", Label = "leading-zero-count")]
    [InlineData("numeric-count", Label = "numeric-count")]
    [InlineData("state-digest", Label = "state-digest")]
    [InlineData("empty-ledger", Label = "empty-ledger")]
    public void ShouldRefuseInvalidFieldWhenDescriptorIsDecoded(string mutation)
    {
        // Given: Authenticated canonical bytes containing one invalid closed value
        byte[] payload = MutateField(mutation);

        // When: Strict descriptor decoding reaches the typed field boundary
        void Act()
        {
            _ = Decode(payload);
        }

        // Then: No contract, variant, digest, or byte count is inferred or normalized
        Assert.Throws<OptimizerException>(Act);
    }

    /// <summary>Verifies additions and omissions fail at every closed-object depth.</summary>
    /// <param name="mutation">The field-set mutation location.</param>
    [Theory]
    [InlineData("top-extra", Label = "top-extra")]
    [InlineData("top-missing", Label = "top-missing")]
    [InlineData("state-extra", Label = "state-extra")]
    [InlineData("ledger-missing", Label = "ledger-missing")]
    public void ShouldRefuseDescriptorWhenFieldSetIsOpenOrIncomplete(string mutation)
    {
        // Given: One field-set mutation in an otherwise canonical descriptor
        byte[] payload = MutateFieldSet(mutation);

        // When: The exact top-level or contained field denominator is validated
        OptimizerException error = Assert.Throws<OptimizerException>(() => Decode(payload));

        // Then: Both additions and omissions refuse through the closed-fields rule
        Assert.Contains("fields", error.Message, StringComparison.OrdinalIgnoreCase);
    }

    /// <summary>Verifies strict byte-level JSON rules reject every malformed representation.</summary>
    /// <param name="mutation">The malformed or noncanonical byte representation.</param>
    [Theory]
    [InlineData("duplicate", Label = "duplicate-field")]
    [InlineData("nonfinite", Label = "nonfinite-number")]
    [InlineData("bom", Label = "utf8-bom")]
    [InlineData("utf8", Label = "invalid-utf8")]
    [InlineData("newline", Label = "trailing-newline")]
    [InlineData("whitespace", Label = "leading-whitespace")]
    public void ShouldRefuseBytesWhenJsonIsMalformedOrNoncanonical(string mutation)
    {
        // Given: An external identity that accurately authenticates malformed descriptor bytes
        byte[] payload = MalformedPayload(mutation);

        // When: Strict decoding reaches the persisted representation boundary
        void Act()
        {
            _ = Decode(payload);
        }

        // Then: Duplicate, nonfinite, BOM, UTF-8, and RFC 8785 rules refuse the bytes
        Assert.Throws<OptimizerException>(Act);
    }

    /// <summary>Verifies count and digest checks precede all descriptor parsing.</summary>
    [Fact]
    public void ShouldAuthenticateExternalIdentityFirstWhenJsonIsMalformed()
    {
        // Given: Malformed JSON bytes presented with successively stronger outer identities
        byte[] payload = [(byte)'{'];

        // When: Byte count, digest, and finally JSON admission run in their required order
        OptimizerException countError = Assert.Throws<OptimizerException>(() =>
            OptimizerStateArtifactCodec.Decode(payload, 2, OptimizerStateArtifactCodec.Hash(payload))
        );
        OptimizerException digestError = Assert.Throws<OptimizerException>(() =>
            OptimizerStateArtifactCodec.Decode(payload, 1, ShaA)
        );
        OptimizerException jsonError = Assert.Throws<OptimizerException>(() =>
            OptimizerStateArtifactCodec.Decode(payload, 1, OptimizerStateArtifactCodec.Hash(payload))
        );

        // Then: Each earlier authentication refusal wins over the later parse failure
        Assert.Contains("byte count mismatch", countError.Message, StringComparison.OrdinalIgnoreCase);
        Assert.Contains("SHA-256 mismatch", digestError.Message, StringComparison.Ordinal);
        Assert.Contains("UTF-8 JSON", jsonError.Message, StringComparison.Ordinal);
    }

    /// <summary>Verifies malformed external identity metadata refuses before byte admission.</summary>
    /// <param name="expectedSha256">The malformed externally supplied digest.</param>
    [Theory]
    [InlineData("", Label = "empty")]
    [InlineData("AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA", Label = "uppercase")]
    [InlineData("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", Label = "short")]
    [InlineData("gggggggggggggggggggggggggggggggggggggggggggggggggggggggggggggggg", Label = "nonhex")]
    public void ShouldRefuseExternalDigestWhenShaGrammarIsInvalid(string expectedSha256)
    {
        // Given: Valid descriptor bytes and one malformed external digest string
        byte[] payload = CreatePayload();

        // When: External identity admission validates the digest grammar
        OptimizerException error = Assert.Throws<OptimizerException>(() =>
            OptimizerStateArtifactCodec.Decode(payload, (ulong)payload.Length, expectedSha256)
        );

        // Then: Parsing does not receive a digest outside lowercase SHA-256
        Assert.Contains("lowercase SHA-256", error.Message, StringComparison.Ordinal);
    }

    /// <summary>Verifies empty payload and null descriptor boundaries fail closed.</summary>
    [Fact]
    public void ShouldRefuseMissingValueWhenExactPayloadBoundaryIsInvoked()
    {
        // Given: An empty contained payload, a zero external count, and a missing descriptor

        // When: Each exact payload boundary is invoked
        OptimizerException payloadError = Assert.Throws<OptimizerException>(() => PayloadIdentity.Create([]));
        OptimizerException countError = Assert.Throws<OptimizerException>(() =>
            OptimizerStateArtifactCodec.Decode([], 0, ShaA)
        );
        OptimizerException artifactError = Assert.Throws<OptimizerException>(() =>
            OptimizerStateArtifactCodec.Encode(null)
        );

        // Then: No empty identity, parser call, or descriptor bytes are produced
        Assert.Contains("nonempty", payloadError.Message, StringComparison.Ordinal);
        Assert.Contains("positive", countError.Message, StringComparison.Ordinal);
        Assert.Contains("exact type", artifactError.Message, StringComparison.Ordinal);
    }

    private static OptimizerStateArtifact CreateArtifact(OptimizerVariant optimizerVariant)
    {
        return new OptimizerStateArtifact(
            ShaA,
            OptimizerStateArtifactTestData.Compatibility(
                optimizerVariant == (OptimizerVariant)int.MaxValue ? OptimizerVariant.AdamW32 : optimizerVariant
            ),
            optimizerVariant,
            ShaB,
            new PayloadIdentity(1234, ShaC),
            new PayloadIdentity(321, ShaD)
        );
    }

    private static byte[] CreatePayload()
    {
        return OptimizerStateArtifactCodec.Encode(CreateArtifact(OptimizerVariant.HybridBlockwiseAdamW8Bit));
    }

    private static OptimizerStateArtifact Decode(byte[] payload)
    {
        return OptimizerStateArtifactCodec.Decode(
            payload,
            (ulong)payload.Length,
            OptimizerStateArtifactCodec.Hash(payload)
        );
    }

    private static object CreateInvalidValue(string mutation)
    {
        return mutation switch
        {
            "payload-zero" => new PayloadIdentity(0, ShaA),
            "payload-digest" => new PayloadIdentity(1, ShaA.ToUpperInvariant()),
            "configuration" => new OptimizerStateArtifact(
                ShaA[..^1],
                OptimizerStateArtifactTestData.Compatibility(OptimizerVariant.AdamW32),
                OptimizerVariant.AdamW32,
                ShaB,
                new PayloadIdentity(1, ShaC),
                new PayloadIdentity(1, ShaD)
            ),
            "generation" => new OptimizerStateArtifact(
                ShaA,
                OptimizerStateArtifactTestData.Compatibility(OptimizerVariant.AdamW32),
                OptimizerVariant.AdamW32,
                ShaB.ToUpperInvariant(),
                new PayloadIdentity(1, ShaC),
                new PayloadIdentity(1, ShaD)
            ),
            "variant" => CreateArtifact((OptimizerVariant)int.MaxValue),
            "state-null" => new OptimizerStateArtifact(
                ShaA,
                OptimizerStateArtifactTestData.Compatibility(OptimizerVariant.AdamW32),
                OptimizerVariant.AdamW32,
                ShaB,
                null!,
                new PayloadIdentity(1, ShaD)
            ),
            "ledger-null" => new OptimizerStateArtifact(
                ShaA,
                OptimizerStateArtifactTestData.Compatibility(OptimizerVariant.AdamW32),
                OptimizerVariant.AdamW32,
                ShaB,
                new PayloadIdentity(1, ShaC),
                null!
            ),
            _ => throw new InvalidOperationException("Unknown construction mutation."),
        };
    }

    private static byte[] MutateField(string mutation)
    {
        string json = Encoding.UTF8.GetString(CreatePayload());
        string mutated = mutation switch
        {
            "contract" => json.Replace(
                OptimizerStateArtifactCodec.ContractId,
                "kamerton:optimizer_state:2.0",
                StringComparison.Ordinal
            ),
            "configuration" => json.Replace(ShaA, ShaA.ToUpperInvariant(), StringComparison.Ordinal),
            "variant" => json.Replace("hybrid_blockwise_adamw8bit", "adam", StringComparison.Ordinal),
            "generation" => json.Replace(ShaB, string.Empty, StringComparison.Ordinal),
            "leading-zero" => json.Replace(
                "\"byte_count\":\"1234\"",
                "\"byte_count\":\"01234\"",
                StringComparison.Ordinal
            ),
            "numeric-count" => json.Replace("\"byte_count\":\"1234\"", "\"byte_count\":1234", StringComparison.Ordinal),
            "state-digest" => json.Replace(ShaC, ShaC[..^1], StringComparison.Ordinal),
            "empty-ledger" => json.Replace("\"byte_count\":\"321\"", "\"byte_count\":\"0\"", StringComparison.Ordinal),
            _ => throw new InvalidOperationException("Unknown field mutation."),
        };
        return ProtocolJson.Canonicalize(Encoding.UTF8.GetBytes(mutated));
    }

    private static byte[] MutateFieldSet(string mutation)
    {
        string json = Encoding.UTF8.GetString(CreatePayload());
        string mutated = mutation switch
        {
            "top-extra" => json[..^1] + ",\"unknown\":null}",
            "top-missing" => json.Replace(
                ",\"optimizer_variant\":\"hybrid_blockwise_adamw8bit\"",
                string.Empty,
                StringComparison.Ordinal
            ),
            "state-extra" => json.Replace(
                $"\"sha256\":\"{ShaC}\"}}",
                $"\"sha256\":\"{ShaC}\",\"unknown\":null}}",
                StringComparison.Ordinal
            ),
            "ledger-missing" => json.Replace($",\"sha256\":\"{ShaD}\"", string.Empty, StringComparison.Ordinal),
            _ => throw new InvalidOperationException("Unknown field-set mutation."),
        };
        return ProtocolJson.Canonicalize(Encoding.UTF8.GetBytes(mutated));
    }

    private static byte[] MalformedPayload(string mutation)
    {
        return mutation switch
        {
            "duplicate" => Encoding.UTF8.GetBytes("{\"contract_id\":\"x\",\"contract_id\":\"y\"}"),
            "nonfinite" => Encoding.UTF8.GetBytes("{\"contract_id\":NaN}"),
            "bom" => [0xEF, 0xBB, 0xBF, .. Encoding.UTF8.GetBytes("{}")],
            "utf8" => [0xFF],
            "newline" => [.. CreatePayload(), (byte)'\n'],
            "whitespace" => [(byte)' ', .. CreatePayload()],
            _ => throw new InvalidOperationException("Unknown malformed-payload mutation."),
        };
    }
}
