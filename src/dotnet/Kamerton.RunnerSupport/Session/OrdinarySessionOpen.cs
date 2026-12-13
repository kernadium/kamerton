using System;
using System.Security.Cryptography;
using System.Text.Json;

namespace Kamerton.RunnerSupport.Session;

/// <summary>
/// One immutable OPEN, retaining the received ordinary request byte slice rather than reserializing it.
/// </summary>
internal sealed class OrdinarySessionOpen
{
    // Contract: a fresh harness-generated nonce has at least 128 bits, represented as 32 lowercase hex characters.
    private const int SessionIdentifierLength = 32;
    private static readonly string[] Fields = ["kind", "request", "sequence", "session_id", "session_work_limit"];

    private OrdinarySessionOpen(string sessionId, int workLimit, byte[] request)
    {
        SessionId = sessionId;
        WorkLimit = workLimit;
        RequestBytes = request;
        RequestSha256 = Convert.ToHexStringLower(SHA256.HashData(request));
    }

    internal string SessionId { get; }
    internal int WorkLimit { get; }
    internal ReadOnlyMemory<byte> RequestBytes { get; }
    internal string RequestSha256 { get; }

    internal static OrdinarySessionOpen Read(byte[] payload)
    {
        JsonElement root = OrdinarySessionJson.Parse(payload);
        OrdinarySessionJson.RequireFields(root, Fields);
        if (
            root.GetProperty("kind").ValueKind != JsonValueKind.String
            || root.GetProperty("kind").GetString() != "open"
            || OrdinarySessionJson.Integer(root.GetProperty("sequence"), 0, 0) != 0
        )
        {
            throw new JsonException("The first ordinary session frame must be sequence-zero OPEN.");
        }
        string? nonce =
            root.GetProperty("session_id").ValueKind == JsonValueKind.String
                ? root.GetProperty("session_id").GetString()
                : null;
        if (
            nonce is null
            || nonce.Length != SessionIdentifierLength
            || !Kamerton.Contracts.V1.HexDigestFormat.IsLowerHex(nonce)
        )
        {
            throw new JsonException("OPEN requires its fresh harness nonce.");
        }
        int limit = checked((int)OrdinarySessionJson.Integer(root.GetProperty("session_work_limit"), 1, int.MaxValue));
        return new OrdinarySessionOpen(nonce, limit, ReceivedRequestSlice(payload));
    }

    private static byte[] ReceivedRequestSlice(ReadOnlySpan<byte> payload)
    {
        Utf8JsonReader reader = new(payload);
        while (reader.Read())
        {
            if (
                reader.TokenType != JsonTokenType.PropertyName
                || reader.CurrentDepth != 1
                || !reader.ValueTextEquals("request")
            )
            {
                continue;
            }
            if (!reader.Read() || reader.TokenType != JsonTokenType.StartObject)
            {
                throw new JsonException("OPEN request must be an ordinary object.");
            }
            int start = checked((int)reader.TokenStartIndex);
            reader.Skip();
            return payload[start..checked((int)reader.BytesConsumed)].ToArray();
        }
        throw new JsonException("OPEN omitted its ordinary request.");
    }
}
