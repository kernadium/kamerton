using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text.Json;
using Kamerton.OptimizerSupport;
using Xunit;

namespace Kamerton.TestSupport.Optimizer;

/// <summary>
/// The shared q8 moment-codec hard cases (float32 subnormals, blocks near the smallest normal, recorded near ties and
/// subnormal decode products) with the canonical codec's stored codes, scales and decoded words. Written once; each
/// engine supplies its own block encoder and decoder.
/// </summary>
public abstract class OptimizerQ8HardCaseSuite
{
    private const string FixtureName = "q8-hard-cases.json";

    /// <summary>Encodes one block with the engine's q8 block encoder.</summary>
    /// <param name="momentKind">Whether the block is a signed first moment or a second moment.</param>
    /// <param name="values">The block's logical values.</param>
    /// <param name="codes">Receives the block's codes.</param>
    /// <returns>The block's scale.</returns>
    internal abstract float EncodeBlock(OptimizerMomentKind momentKind, ReadOnlySpan<float> values, Span<byte> codes);

    /// <summary>Multiplies a scale by a codebook entry with the engine's binary32 arithmetic.</summary>
    /// <param name="scale">The block's scale.</param>
    /// <param name="entry">The codebook entry of one code.</param>
    /// <returns>The decoded value.</returns>
    internal abstract float Multiply(float scale, float entry);

    /// <summary>Verifies every stored hard-case block encodes to the stored codes and scale.</summary>
    [Fact]
    public void ShouldEncodeEveryStoredBlockToTheStoredCodesAndScaleWhenHardCasesAreEncoded()
    {
        // Given: The stored encode cases with their canonical codes and scale words.
        HardCase[] cases = [.. ReadCases().Where(hardCase => hardCase.IsEncode)];

        // When: The engine encodes each block.
        List<string> mismatches = [];
        foreach (HardCase hardCase in cases)
        {
            byte[] codes = new byte[hardCase.InputWords.Length];
            float scale = EncodeBlock(
                Kind(hardCase),
                [.. hardCase.InputWords.Select(BitConverter.UInt32BitsToSingle)],
                codes
            );
            if (
                !codes.SequenceEqual(hardCase.ExpectedCodes)
                || BitConverter.SingleToUInt32Bits(scale) != hardCase.ExpectedScaleWord
            )
            {
                mismatches.Add(hardCase.Id);
            }
        }

        // Then: No case differs by a single code or scale bit.
        Assert.Equal(18, cases.Length);
        Assert.Empty(mismatches);
    }

    /// <summary>Verifies every stored hard-case block decodes to the stored words.</summary>
    [Fact]
    public void ShouldDecodeEveryStoredBlockToTheStoredWordsWhenHardCasesAreDecoded()
    {
        // Given: Every stored case, each with its canonical codes, scale and decoded words.
        HardCase[] cases = ReadCases();

        // When: The engine decodes the stored codes and scale of each block.
        List<string> mismatches = [];
        foreach (HardCase hardCase in cases)
        {
            uint[] decoded = Decode(hardCase);
            if (!decoded.SequenceEqual(hardCase.ExpectedDecodedWords))
            {
                mismatches.Add(hardCase.Id);
            }
        }

        // Then: No decoded word differs by a single bit.
        Assert.Equal(24, cases.Length);
        Assert.Empty(mismatches);
    }

    private static OptimizerMomentKind Kind(HardCase hardCase)
    {
        return hardCase.SignedFirstMoment ? OptimizerMomentKind.First : OptimizerMomentKind.Second;
    }

    private uint[] Decode(HardCase hardCase)
    {
        ReadOnlySpan<float> codebook = OptimizerQ8MomentTraversal.Codebook(Kind(hardCase));
        float scale = BitConverter.UInt32BitsToSingle(hardCase.ExpectedScaleWord);
        uint[] decoded = new uint[hardCase.ExpectedCodes.Length];
        for (int index = 0; index < decoded.Length; index++)
        {
            decoded[index] = BitConverter.SingleToUInt32Bits(Multiply(scale, codebook[hardCase.ExpectedCodes[index]]));
        }

        return decoded;
    }

    private static HardCase[] ReadCases()
    {
        using JsonDocument document = JsonDocument.Parse(
            File.ReadAllBytes(Path.Combine(AppContext.BaseDirectory, "Fixtures", FixtureName))
        );
        return [.. document.RootElement.GetProperty("cases").EnumerateArray().Select(HardCase.Read)];
    }

    private sealed record HardCase(
        string Id,
        bool IsEncode,
        bool SignedFirstMoment,
        uint[] InputWords,
        byte[] ExpectedCodes,
        uint ExpectedScaleWord,
        uint[] ExpectedDecodedWords
    )
    {
        internal static HardCase Read(JsonElement element)
        {
            bool isEncode = element.GetProperty("operation").GetString() == "encode";
            bool signedFirst = element.GetProperty("kind").GetString() == "signed_first_moment";
            return new HardCase(
                element.GetProperty("id").GetString()!,
                isEncode,
                signedFirst,
                isEncode ? Words(element.GetProperty("input_words")) : [],
                Codes(element.GetProperty(isEncode ? "expected_codes" : "codes")),
                Word(element.GetProperty(isEncode ? "expected_scale_word" : "scale_word").GetString()!),
                Words(element.GetProperty("expected_decoded_words"))
            );
        }

        private static uint Word(string hex)
        {
            return uint.Parse(hex, NumberStyles.AllowHexSpecifier, CultureInfo.InvariantCulture);
        }

        private static uint[] Words(JsonElement array)
        {
            return [.. array.EnumerateArray().Select(word => Word(word.GetString()!))];
        }

        private static byte[] Codes(JsonElement array)
        {
            return [.. array.EnumerateArray().Select(code => checked((byte)code.GetInt32()))];
        }
    }
}
