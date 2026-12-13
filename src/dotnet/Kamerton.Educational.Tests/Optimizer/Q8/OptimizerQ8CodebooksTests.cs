using System;
using System.Buffers.Binary;
using System.Security.Cryptography;
using Kamerton.OptimizerSupport;
using Xunit;

namespace Kamerton.Educational.Tests.Optimizer.Q8;

/// <summary>Verifies the authenticated OPT-STATE-001 q8 codebook foundation.</summary>
public sealed class OptimizerQ8CodebooksTests
{
    /// <summary>Verifies each complete table is exposed only with its frozen payload.</summary>
    /// <param name="signedFirstMoment">Whether the row selects the signed table.</param>
    /// <param name="expectedSha256">The protected little-endian payload digest.</param>
    [Theory]
    [InlineData(
        true,
        "e732639a65f497b4ad684bb166a4467708255edd5207757de8b8f0c7e1fda89c",
        Label = "signed-first-moment"
    )]
    [InlineData(
        false,
        "284627ec834de2ed9ae7938ba0c678234eb451b01f5cb053274000998db5b821",
        Label = "unsigned-second-moment"
    )]
    public void ShouldExposeAuthenticatedPayloadWhenCodebookIsRequested(bool signedFirstMoment, string expectedSha256)
    {
        // Given: The frozen identity for one complete little-endian fp32 codebook
        OptimizerQ8Codebooks.EnsureAuthenticated();

        // When: Its read-only lookup table and retained payload are observed
        ReadOnlySpan<float> table = signedFirstMoment
            ? OptimizerQ8Codebooks.SignedFirstMomentTable
            : OptimizerQ8Codebooks.UnsignedSecondMomentTable;
        ReadOnlySpan<byte> payload = signedFirstMoment
            ? OptimizerQ8Codebooks.SignedFirstMomentPayload
            : OptimizerQ8Codebooks.UnsignedSecondMomentPayload;
        byte[] encodedTable = EncodeLittleEndian(table);
        string observedSha256 = Convert.ToHexStringLower(SHA256.HashData(payload));

        // Then: All 256 words, all 1024 bytes, and the protected digest agree
        Assert.Equal(OptimizerQ8Codebooks.EntryCount, table.Length);
        Assert.Equal(OptimizerQ8Codebooks.PayloadByteCount, payload.Length);
        Assert.True(payload.SequenceEqual(encodedTable));
        Assert.Equal(expectedSha256, observedSha256);
    }

    /// <summary>Verifies the frozen signed scale-one lookup words.</summary>
    /// <param name="momentCode">The signed first-moment byte code.</param>
    /// <param name="expectedBits">The exact binary32 lookup word.</param>
    [Theory]
    [InlineData(0, 0xBF7E_3333U, Label = "negative-endpoint")]
    [InlineData(35, 0xBF00_3333U, Label = "negative-half")]
    [InlineData(64, 0xBDC9_EB85U, Label = "negative-tenth")]
    [InlineData(96, 0xBC1F_3B64U, Label = "negative-hundredth")]
    [InlineData(120, 0xB8BA_1F4BU, Label = "negative-ten-thousandth")]
    [InlineData(127, 0x0000_0000U, Label = "sole-zero")]
    [InlineData(134, 0x38BA_1F4BU, Label = "positive-ten-thousandth")]
    [InlineData(158, 0x3C1F_3B64U, Label = "positive-hundredth")]
    [InlineData(190, 0x3DC9_EB85U, Label = "positive-tenth")]
    [InlineData(219, 0x3F00_3333U, Label = "positive-half")]
    [InlineData(254, 0x3F7E_3333U, Label = "positive-near-endpoint")]
    [InlineData(255, 0x3F80_0000U, Label = "positive-one")]
    public void ShouldPreserveScaleOneWordWhenSignedCodebookIsRead(int momentCode, uint expectedBits)
    {
        // Given: A published signed first-moment scale-one code and exact expected word
        ReadOnlySpan<float> table = OptimizerQ8Codebooks.SignedFirstMomentTable;

        // When: The authenticated lookup entry is read
        float value = table[momentCode];

        // Then: Its binary32 bits, including the sole zero, remain exact
        Assert.Equal(expectedBits, BitConverter.SingleToUInt32Bits(value));
    }

    /// <summary>Verifies the frozen unsigned scale-one lookup words.</summary>
    /// <param name="momentCode">The unsigned second-moment byte code.</param>
    /// <param name="expectedBits">The exact binary32 lookup word.</param>
    [Theory]
    [InlineData(0, 0x336C_3924U, Label = "positive-minimum")]
    [InlineData(2, 0x3550_0998U, Label = "one-millionth")]
    [InlineData(14, 0x38C5_EB31U, Label = "one-ten-thousandth")]
    [InlineData(62, 0x3C21_8937U, Label = "one-hundredth")]
    [InlineData(126, 0x3DCB_5C29U, Label = "one-tenth")]
    [InlineData(183, 0x3EFE_9999U, Label = "one-half")]
    [InlineData(254, 0x3F7F_199AU, Label = "near-one")]
    [InlineData(255, 0x3F80_0000U, Label = "one")]
    public void ShouldPreserveScaleOneWordWhenUnsignedCodebookIsRead(int momentCode, uint expectedBits)
    {
        // Given: A published unsigned second-moment scale-one code and expected word
        ReadOnlySpan<float> table = OptimizerQ8Codebooks.UnsignedSecondMomentTable;

        // When: The authenticated lookup entry is read
        float value = table[momentCode];

        // Then: Its exact binary32 bits remain unchanged
        Assert.Equal(expectedBits, BitConverter.SingleToUInt32Bits(value));
    }

    /// <summary>Verifies repeated authentication preserves the same complete bytes.</summary>
    [Fact]
    public void ShouldKeepPayloadsStableWhenAuthenticationRepeats()
    {
        // Given: Both payloads have completed their first authentication
        OptimizerQ8Codebooks.EnsureAuthenticated();
        byte[] signedBefore = OptimizerQ8Codebooks.SignedFirstMomentPayload.ToArray();
        byte[] unsignedBefore = OptimizerQ8Codebooks.UnsignedSecondMomentPayload.ToArray();

        // When: The authentication boundary is entered again
        OptimizerQ8Codebooks.EnsureAuthenticated();

        // Then: The idempotent operation retains both complete payloads byte-for-byte
        Assert.True(OptimizerQ8Codebooks.SignedFirstMomentPayload.SequenceEqual(signedBefore));
        Assert.True(OptimizerQ8Codebooks.UnsignedSecondMomentPayload.SequenceEqual(unsignedBefore));
    }

    private static byte[] EncodeLittleEndian(ReadOnlySpan<float> table)
    {
        byte[] payload = new byte[checked(table.Length * sizeof(float))];
        for (int momentCode = 0; momentCode < table.Length; momentCode++)
        {
            BinaryPrimitives.WriteUInt32LittleEndian(
                payload.AsSpan(momentCode * sizeof(float), sizeof(float)),
                BitConverter.SingleToUInt32Bits(table[momentCode])
            );
        }

        return payload;
    }
}
