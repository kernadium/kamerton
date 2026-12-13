using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using System.Text.Json;
using Kamerton.Contracts.V1;

namespace Kamerton.RunnerSupport;

/// <summary>Backend-free bounded request parsing and exact-extent input mechanics.</summary>
internal static class RunnerRequestMechanics
{
    // PROTOCOL-001 implementation resource budget: requests are metadata envelopes, so 16 MiB is
    // the largest admitted request; changing this value changes .NET-family request admission.
    internal const int MaximumRequestByteCount = 16 * 1024 * 1024;

    // PROTOCOL-001 invocation grammar has exactly five shell-free arguments after the executable;
    // changing this value changes the process contract rather than an implementation detail.
    private const int InvocationArgumentCount = 5;
    private static readonly UTF8Encoding StrictUtf8 = new(false, true);

    /// <summary>
    /// Requires the PROTOCOL-001 invocation grammar, VERB --request REQUEST.json --report REPORT.json, with one of
    /// the engine's ordinary verbs.
    /// </summary>
    internal static void RequireInvocation(ReadOnlySpan<string> arguments, Func<string, bool> isOrdinaryVerb)
    {
        bool valid =
            arguments.Length == InvocationArgumentCount
            && isOrdinaryVerb(arguments[0])
            && string.Equals(arguments[1], "--request", StringComparison.Ordinal)
            && !string.IsNullOrWhiteSpace(arguments[2])
            && string.Equals(arguments[3], "--report", StringComparison.Ordinal)
            && !string.IsNullOrWhiteSpace(arguments[4]);
        if (!valid)
        {
            throw new ArgumentException("Usage: ENGINE VERB --request REQUEST.json --report REPORT.json");
        }
    }

    internal static EngineRequest ParseRequest(ReadOnlySpan<byte> utf8Json)
    {
        return ProtocolJson.DeserializeRequest(utf8Json);
    }

    internal static byte[] RequireCanonicalSelectionBytes(
        ReadOnlySpan<byte> payload,
        string invalidUtf8Message,
        string noncanonicalMessage
    )
    {
        try
        {
            _ = StrictUtf8.GetCharCount(payload);
        }
        catch (DecoderFallbackException error)
        {
            throw new JsonException(invalidUtf8Message, error);
        }

        byte[] canonical = ProtocolJson.Canonicalize(payload);
        return payload.SequenceEqual(canonical) ? canonical : throw new JsonException(noncanonicalMessage);
    }

    internal static string[] ReadFrozenCohortOrdinals(JsonElement root)
    {
        if (
            root.ValueKind != JsonValueKind.Object
            || root.EnumerateObject().Count() != 1
            || !root.TryGetProperty("frozen_cohort_ordinals", out JsonElement ordinals)
            || ordinals.ValueKind != JsonValueKind.Array
        )
        {
            throw new ArgumentException("Freeze selection requires exactly frozen_cohort_ordinals as an array.");
        }

        return
        [
            .. ordinals
                .EnumerateArray()
                .Select(value =>
                    value.ValueKind == JsonValueKind.String
                        ? value.GetString()!
                        : throw new ArgumentException("Frozen cohort ordinals must be strings.")
                ),
        ];
    }

    internal static byte[] ReadRequest(string requestPath)
    {
        using FileStream stream = new(
            requestPath,
            new FileStreamOptions
            {
                Access = FileAccess.Read,
                Mode = FileMode.Open,
                Options = FileOptions.SequentialScan,
                Share = FileShare.Read,
            }
        );
        return stream.Length <= MaximumRequestByteCount
            ? ReadDeclaredRequestBytes(stream, stream.Length)
            : throw new IOException("Request exceeds the implementation resource budget.");
    }

    internal static byte[] ReadDeclaredRequestBytes(Stream stream, long declaredLength)
    {
        ArgumentNullException.ThrowIfNull(stream);
        if (declaredLength is < 0 or > MaximumRequestByteCount)
        {
            throw new IOException("Request exceeds the implementation resource budget.");
        }

        byte[] requestBytes = new byte[checked((int)declaredLength)];
        stream.ReadExactly(requestBytes);
        return stream.ReadByte() == -1
            ? requestBytes
            : throw new IOException("Request contains bytes beyond its authenticated extent.");
    }

    internal static void ValidateEnvelope(string invocationVerb, EngineRequest request)
    {
        RequireEqual(request.ContractId, ProtocolConstants.ContractId, "contract_id");
        RequireEqual(request.Verb, invocationVerb, "verb");
        RequireRequestId(request.RequestId);
        RequireNonempty(request.OutputDirectory, "output_directory");
        if (
            request.Configuration.ValueKind != JsonValueKind.Object
            || request.Inputs is null
            || request.ExpectedOutputs is null
        )
        {
            throw new ArgumentException("Request payload shape is invalid.");
        }
    }

    internal static void ValidateUniqueInputNames(IReadOnlyList<ArtifactReference> inputs)
    {
        HashSet<string> names = [with(StringComparer.Ordinal)];
        foreach (ArtifactReference? input in inputs)
        {
            ArgumentNullException.ThrowIfNull(input);
            ArtifactPath.ValidateArtifactName(input.Name, "input name");
            if (!names.Add(input.Name))
            {
                throw new ArgumentException("Input names must be unique.");
            }
        }
    }

    internal static void ValidateEmptyConfiguration(EngineRequest request, string verb)
    {
        if (request.Configuration.EnumerateObject().MoveNext())
        {
            throw new ArgumentException($"{verb} configuration must be empty.");
        }
    }

    /// <summary>
    /// Requires the closed selftest request before any selftest work: the selftest verb, no route substitution, an
    /// empty configuration object, and no inputs or expected outputs.
    /// </summary>
    internal static void RequireClosedSelftestRequest(EngineRequest request)
    {
        if (
            request.Verb != "selftest"
            || request.AllowSubstitution
            || request.Configuration.ValueKind != JsonValueKind.Object
            || request.Configuration.EnumerateObject().MoveNext()
            || request.Inputs.Count != 0
            || request.ExpectedOutputs.Count != 0
        )
        {
            throw new ArgumentException("Selftest requires its closed empty request without route substitution.");
        }
    }

    private static void RequireEqual(string actual, string expected, string label)
    {
        if (!string.Equals(actual, expected, StringComparison.Ordinal))
        {
            throw new ArgumentException($"{label} is unsupported.");
        }
    }

    private static void RequireNonempty(string value, string label)
    {
        if (string.IsNullOrWhiteSpace(value))
        {
            throw new ArgumentException($"{label} must be nonempty.");
        }
    }

    private static void RequireRequestId(string value)
    {
        // The selected request grammar is retained by PROTOCOL-001. The 128-character
        // ceiling is a contract value; changing it alters request admission in every engine.
        ArgumentNullException.ThrowIfNull(value);
        bool valid = value.Length is >= 1 and <= 128 && IsLowerAsciiOrDigit(value[0]);
        for (int characterIndex = 1; valid && characterIndex < value.Length; characterIndex++)
        {
            char character = value[characterIndex];
            valid = IsLowerAsciiOrDigit(character) || character is '.' or '_' or '-';
        }

        if (!valid)
        {
            throw new ArgumentException("request_id is not canonical.");
        }
    }

    private static bool IsLowerAsciiOrDigit(char character)
    {
        return character is >= 'a' and <= 'z' or >= '0' and <= '9';
    }
}
