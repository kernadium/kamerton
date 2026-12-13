using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using System.Text.Json;

namespace Kamerton.Contracts.V1.Configuration;

/// <summary>Immutable admitted semantic, file-format and protocol meanings.</summary>
public sealed class ConsumedVersions : IEquatable<ConsumedVersions>
{
    private ConsumedVersions(JsonElement specs, JsonElement formats, JsonElement protocols)
    {
        SpecVersions = specs.Clone();
        FileFormatVersions = formats.Clone();
        ProtocolVersions = protocols.Clone();
    }

    /// <summary>Gets the admitted semantic laws.</summary>
    public JsonElement SpecVersions { get; }

    /// <summary>Gets the admitted record and payload formats.</summary>
    public JsonElement FileFormatVersions { get; }

    /// <summary>Gets the admitted process protocol versions.</summary>
    public JsonElement ProtocolVersions { get; }

    /// <summary>Compares semantic map values, not JsonElement allocation identities.</summary>
    public bool Equals(ConsumedVersions? other)
    {
        return ReferenceEquals(this, other)
            || other is not null
                && Canonical(SpecVersions) == Canonical(other.SpecVersions)
                && Canonical(FileFormatVersions) == Canonical(other.FileFormatVersions)
                && Canonical(ProtocolVersions) == Canonical(other.ProtocolVersions);
    }

    /// <summary>Compares only another admitted semantic version value.</summary>
    public override bool Equals(object? obj)
    {
        return obj is ConsumedVersions other && Equals(other);
    }

    /// <summary>Compares admitted values with the same null semantics as structural equality.</summary>
    public static bool operator ==(ConsumedVersions? left, ConsumedVersions? right)
    {
        return ReferenceEquals(left, right) || left is not null && left.Equals(right);
    }

    /// <summary>Negates structural semantic equality.</summary>
    public static bool operator !=(ConsumedVersions? left, ConsumedVersions? right)
    {
        return !(left == right);
    }

    /// <summary>Hashes the same canonical map values used by semantic equality.</summary>
    public override int GetHashCode()
    {
        return HashCode.Combine(Canonical(SpecVersions), Canonical(FileFormatVersions), Canonical(ProtocolVersions));
    }

    private static string Canonical(JsonElement value)
    {
        return Encoding.UTF8.GetString(ProtocolJson.Canonicalize(JsonSerializer.SerializeToUtf8Bytes(value)));
    }

    internal static ConsumedVersions ReadCore()
    {
        using Stream stream = typeof(ConsumedVersions).Assembly.GetManifestResourceStream(
            "Kamerton.Contracts.ConsumedVersions"
        ) ?? throw new InvalidDataException("The source-owned consumed versions resource is missing.");
        using MemoryStream bytes = new();
        stream.CopyTo(bytes);
        return FromPayload(bytes.ToArray());
    }

    internal static ConsumedVersions FromPayload(byte[] payload)
    {
        if (!payload.AsSpan().SequenceEqual(ProtocolJson.Canonicalize(payload)))
        {
            throw new InvalidDataException("Consumed version declarations must be canonical JSON.");
        }
        using JsonDocument document = JsonDocument.Parse(payload);
        InitializationJson.RequireFields(
            document.RootElement,
            ["spec_versions", "file_format_versions", "protocol_versions"]
        );
        return FromRecord(document.RootElement);
    }

    internal static ConsumedVersions FromRecord(JsonElement record)
    {
        JsonElement specs = record.GetProperty("spec_versions");
        JsonElement formats = record.GetProperty("file_format_versions");
        JsonElement protocols = record.GetProperty("protocol_versions");
        RequireMap(specs);
        RequireMap(formats);
        RequireMap(protocols);
        return new ConsumedVersions(specs, formats, protocols);
    }

    internal ConsumedVersions Project(string[] specs, string[] formats, string[] protocols)
    {
        return new ConsumedVersions(
            ProjectMap(SpecVersions, specs),
            ProjectMap(FileFormatVersions, formats),
            ProjectMap(ProtocolVersions, protocols)
        );
    }

    private static JsonElement ProjectMap(JsonElement declaration, string[] keys)
    {
        return JsonSerializer.SerializeToElement(
            keys.ToDictionary(name => name, name => declaration.GetProperty(name).GetString())
        );
    }

    internal static ConsumedVersions InitializationRecord()
    {
        return ReadCore()
            .Project(
                ["graph", "initialization", "parameter_roles"],
                ["configuration", "initialization_record", "tensorpack"],
                ["engine"]
            );
    }

    internal static ConsumedVersions NeuronResetEvent(OptimizerVariant? variant = null)
    {
        if (variant is OptimizerVariant selected && OptimizerVariantContract.IsMuon(selected))
        {
            string codec = selected == OptimizerVariant.MuonHybrid32 ? "optimizer_muon_fp32" : "optimizer_muon_q8";
            return ReadMuon(selected)
                .Project(
                    [
                        "graph",
                        "initialization",
                        "optimizer_age",
                        "optimizer_algorithm",
                        "optimizer_role_assignment",
                        "parameter_roles",
                        "neuron_reset_prng",
                        "update_cohorts",
                    ],
                    [
                        "configuration",
                        "initialization_record",
                        "optimizer_fp32",
                        codec,
                        "optimizer_state",
                        "neuron_reset_event",
                        "neuron_reset_generation_ledger",
                        "tensorpack",
                    ],
                    ["engine"]
                );
        }
        return ReadCore()
            .Project(
                ["graph", "initialization", "optimizer_age", "parameter_roles", "neuron_reset_prng", "update_cohorts"],
                [
                    "configuration",
                    "initialization_record",
                    "optimizer_fp32",
                    "optimizer_q8",
                    "optimizer_state",
                    "neuron_reset_event",
                    "neuron_reset_generation_ledger",
                    "tensorpack",
                ],
                ["engine"]
            );
    }

    internal static ConsumedVersions ReadMuon(OptimizerVariant variant)
    {
        if (!OptimizerVariantContract.IsMuon(variant))
        {
            throw new ArgumentException("Muon semantic projection requires an exact Muon variant.", nameof(variant));
        }
        ConsumedVersions core = ReadCore();
        Dictionary<string, string> specs = core
            .SpecVersions.EnumerateObject()
            .ToDictionary(item => item.Name, item => item.Value.GetString()!);
        Dictionary<string, string> formats = core
            .FileFormatVersions.EnumerateObject()
            .ToDictionary(item => item.Name, item => item.Value.GetString()!);
        specs["optimizer_age"] = "muon_hybrid_cohort_products_freeze_reset_v1";
        specs["optimizer_algorithm"] =
            "muon_exponential_moving_average_nesterov_newton_schulz_five_fp32_adamw_remainder_v1";
        specs["optimizer_role_assignment"] = "residual_swiglu_mlp_muon_hybrid_parameter_roles_v1";
        formats.Remove("optimizer_q8");
        formats[variant == OptimizerVariant.MuonHybrid32 ? "optimizer_muon_fp32" : "optimizer_muon_q8"] =
            variant == OptimizerVariant.MuonHybrid32
                ? "muon_fp32_momentum_adamw_fp32_moments_v1"
                : "muon_cohort_linear_q8_momentum_adamw_fp32_v1";
        return new ConsumedVersions(
            JsonSerializer.SerializeToElement(specs),
            JsonSerializer.SerializeToElement(formats),
            core.ProtocolVersions
        );
    }

    internal void RequireExact(ConsumedVersions expected)
    {
        RequireEqual(SpecVersions, expected.SpecVersions);
        RequireEqual(FileFormatVersions, expected.FileFormatVersions);
        RequireEqual(ProtocolVersions, expected.ProtocolVersions);
    }

    internal void RequireConsumed(JsonElement record)
    {
        ConsumedVersions core =
            FileFormatVersions.TryGetProperty("optimizer_muon_fp32", out _) ? ReadMuon(OptimizerVariant.MuonHybrid32)
            : FileFormatVersions.TryGetProperty("optimizer_muon_q8", out _)
                ? ReadMuon(OptimizerVariant.MuonHybridBlockwise8Bit)
            : ReadCore();
        RequireCategory(record.GetProperty("spec_versions"), SpecVersions, core.SpecVersions);
        RequireCategory(record.GetProperty("file_format_versions"), FileFormatVersions, core.FileFormatVersions);
        RequireCategory(record.GetProperty("protocol_versions"), ProtocolVersions, core.ProtocolVersions);
    }

    private static void RequireCategory(JsonElement actual, JsonElement consumed, JsonElement known)
    {
        RequireMap(actual);
        foreach (JsonProperty meaning in actual.EnumerateObject())
        {
            if (!known.TryGetProperty(meaning.Name, out _))
            {
                throw new JsonException("Record declares an unknown semantic meaning.");
            }
        }
        foreach (JsonProperty meaning in consumed.EnumerateObject())
        {
            if (!actual.TryGetProperty(meaning.Name, out JsonElement value))
            {
                throw new JsonException("Record omits an actually consumed semantic meaning.");
            }
            RequireEqual(value, meaning.Value);
        }
        // Known unused producer provenance is never rewritten or normalized.
    }

    private static void RequireEqual(JsonElement actual, JsonElement expected)
    {
        if (
            actual.ValueKind == JsonValueKind.Object
            && expected.ValueKind == JsonValueKind.Object
            && !actual
                .EnumerateObject()
                .Select(item => item.Name)
                .Order(StringComparer.Ordinal)
                .SequenceEqual(expected.EnumerateObject().Select(item => item.Name).Order(StringComparer.Ordinal))
        )
        {
            throw new JsonException("Consumed semantic map has missing or unknown meanings.");
        }
        if (
            !ProtocolJson
                .Canonicalize(JsonSerializer.SerializeToUtf8Bytes(actual))
                .AsSpan()
                .SequenceEqual(ProtocolJson.Canonicalize(JsonSerializer.SerializeToUtf8Bytes(expected)))
        )
        {
            throw new ArgumentException("Consumed semantic, file format or protocol version differs.");
        }
    }

    internal void WriteTo(Utf8JsonWriter writer)
    {
        writer.WritePropertyName("spec_versions");
        SpecVersions.WriteTo(writer);
        writer.WritePropertyName("file_format_versions");
        FileFormatVersions.WriteTo(writer);
        writer.WritePropertyName("protocol_versions");
        ProtocolVersions.WriteTo(writer);
    }

    internal static void RequireMap(JsonElement map)
    {
        if (map.ValueKind != JsonValueKind.Object)
        {
            throw new JsonException("Consumed versions must be explicit objects.");
        }
        foreach (JsonProperty meaning in map.EnumerateObject())
        {
            string? value = meaning.Value.ValueKind == JsonValueKind.String ? meaning.Value.GetString() : null;
            if (
                !Visible(meaning.Name)
                || value is null
                || !Visible(value)
                || value.All(char.IsAsciiDigit)
                || value.Length is 40 or 64
                    && value.All(character => character is >= '0' and <= '9' or >= 'a' and <= 'f')
            )
            {
                throw new JsonException("Consumed meanings require semantic identifiers, not revisions or digests.");
            }
        }
    }

    private static bool Visible(string? value)
    {
        return !string.IsNullOrEmpty(value) && value.All(character => character is >= '!' and <= '~');
    }
}
