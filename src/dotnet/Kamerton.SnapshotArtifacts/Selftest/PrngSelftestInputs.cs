using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Security.Cryptography;
using System.Text.Json;
using Kamerton.Contracts.V1;

namespace Kamerton.SnapshotArtifacts.Selftest;

/// <summary>Backend-free retained PRNG fixture decoding; contains no numerical execution or verdict.</summary>
internal static class PrngSelftestInputs
{
    internal static IReadOnlyList<PermutationSelftestVector> ReadPermutation(byte[] bytes, string sha256)
    {
        using JsonDocument document = Authenticate(bytes, sha256);
        JsonElement root = document.RootElement;
        SnapshotJson.RequireFields(root, "contract_id", "fixture_id", "output_encoding", "vectors");
        RequireHeader(root, "random_permutation_kat", "uint32_little_endian_vector_order");
        List<PermutationSelftestVector> vectors = [];
        foreach (JsonElement vector in NonemptyVectors(root))
        {
            SnapshotJson.RequireFields(vector, "counter_words", "key_words");
            uint[] counter = Words(vector.GetProperty("counter_words"), 4);
            uint[] key = Words(vector.GetProperty("key_words"), 2);
            vectors.Add(new PermutationSelftestVector(counter[0], counter[1], counter[2], counter[3], key[0], key[1]));
        }
        return vectors.AsReadOnly();
    }

    internal static IReadOnlyList<NormalSelftestVector> ReadNormal(
        byte[] bytes,
        string sha256,
        Func<string, byte[]> read
    )
    {
        using JsonDocument document = Authenticate(bytes, sha256);
        JsonElement root = document.RootElement;
        SnapshotJson.RequireFields(
            root,
            "contract_id",
            "fixture_id",
            "output_encoding",
            "strict_math_sha256",
            "operation_order",
            "vectors"
        );
        RequireHeader(root, "normal_random_numbers_kat", "binary32_little_endian_vector_order");
        SnapshotJson.RequireDigest(root.GetProperty("strict_math_sha256"));
        string sourceSha256 = root.GetProperty("strict_math_sha256").GetString()!;
        using JsonDocument source = Authenticate(read(sourceSha256), sourceSha256);
        RequireOperationOrder(root.GetProperty("operation_order"), source.RootElement);
        HashSet<string> identities = [with(StringComparer.Ordinal)];
        List<NormalSelftestVector> vectors = [];
        foreach (JsonElement vector in NonemptyVectors(root))
        {
            SnapshotJson.RequireFields(vector, "case_id", "first_word_bits", "second_word_bits");
            string identity = SelftestComparisonRecords.Identifier(vector.GetProperty("case_id"));
            if (!identities.Add(identity))
            {
                throw new JsonException("Normal selftest vector identities must be unique.");
            }
            vectors.Add(
                new NormalSelftestVector(
                    identity,
                    Word(vector.GetProperty("first_word_bits")),
                    Word(vector.GetProperty("second_word_bits"))
                )
            );
        }
        return vectors.AsReadOnly();
    }

    private static void RequireOperationOrder(JsonElement order, JsonElement source)
    {
        if (
            source.ValueKind != JsonValueKind.Object
            || !source.TryGetProperty("operation_order", out JsonElement retained)
        )
        {
            throw new JsonException("The retained normal selftest source has no operation-order record.");
        }
        try
        {
            SnapshotJson.RequireEqual(order, retained, "selftest normal operation order");
        }
        catch (ArgumentException error)
        {
            throw new JsonException(
                "Normal selftest operation order contradicts its retained strict-math source.",
                error
            );
        }
    }

    private static JsonDocument Authenticate(byte[] bytes, string sha256)
    {
        SnapshotJson.RequireDigest(sha256);
        return Convert.ToHexStringLower(SHA256.HashData(bytes)) == sha256
            ? JsonDocument.Parse(bytes)
            : throw new JsonException("PRNG selftest input differs from its retained identity.");
    }

    private static void RequireHeader(JsonElement root, string identity, string encoding)
    {
        SelftestComparisonRecords.RequireText(root.GetProperty("contract_id"), ProtocolConstants.ContractId);
        SelftestComparisonRecords.RequireText(root.GetProperty("fixture_id"), identity);
        SelftestComparisonRecords.RequireText(root.GetProperty("output_encoding"), encoding);
    }

    private static JsonElement.ArrayEnumerator NonemptyVectors(JsonElement root)
    {
        JsonElement vectors = root.GetProperty("vectors");
        SnapshotJson.RequireArray(vectors);
        return vectors.GetArrayLength() != 0
            ? vectors.EnumerateArray()
            : throw new JsonException("PRNG selftest must execute a nonempty retained vector inventory.");
    }

    private static uint[] Words(JsonElement words, int count)
    {
        SnapshotJson.RequireArray(words);
        return words.GetArrayLength() == count
            ? [.. words.EnumerateArray().Select(Word)]
            : throw new JsonException("PRNG selftest counter or key width differs from Philox4x32.");
    }

    private static uint Word(JsonElement value)
    {
        string text = SelftestComparisonRecords.Text(value);
        return text.Length == 8 && text.All(character => character is >= '0' and <= '9' or >= 'a' and <= 'f')
            ? uint.Parse(text, NumberStyles.AllowHexSpecifier, CultureInfo.InvariantCulture)
            : throw new JsonException("PRNG selftest words require exactly eight lowercase hexadecimal digits.");
    }
}

/// <summary>One immutable Philox input value; no mutable word arrays escape decoding.</summary>
internal readonly record struct PermutationSelftestVector(
    uint CounterZero,
    uint CounterOne,
    uint CounterTwo,
    uint CounterThree,
    uint KeyZero,
    uint KeyOne
);

/// <summary>One immutable accepted normal-conversion input value.</summary>
internal readonly record struct NormalSelftestVector(string CaseId, uint FirstWord, uint SecondWord);
