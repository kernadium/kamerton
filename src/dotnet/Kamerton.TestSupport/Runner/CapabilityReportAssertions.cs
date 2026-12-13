using System;
using System.Globalization;
using System.Linq;
using System.Security.Cryptography;
using System.Text.Json;
using Kamerton.Contracts.V1;
using Xunit;

namespace Kamerton.TestSupport.Runner;

/// <summary>Shared report envelope and empty-provenance assertions for capability and runner tests.</summary>
internal static class CapabilityReportAssertions
{
    internal static JsonElement AssertSingleSuccessOutputIdentity(JsonElement report, byte[] evidenceBytes)
    {
        Assert.Equal(ProtocolConstants.SuccessStatus, report.GetProperty("status").GetString());
        Assert.Equal(JsonValueKind.Null, report.GetProperty("error").ValueKind);
        Assert.Equal(JsonValueKind.Null, report.GetProperty("refusal").ValueKind);
        JsonElement output = Assert.Single(report.GetProperty("outputs").EnumerateArray());
        Assert.Equal(
            evidenceBytes.LongLength.ToString(CultureInfo.InvariantCulture),
            output.GetProperty("byte_count").GetString()
        );
        Assert.Equal(
            Convert.ToHexStringLower(SHA256.HashData(evidenceBytes)),
            output.GetProperty("sha256").GetString()
        );
        RequireCurrentProvenance(report);
        return output;
    }

    internal static void RequireCurrentProvenance(JsonElement report)
    {
        JsonElement provenance = report.GetProperty("provenance");
        Assert.Equal(
            ["selftest", "snapshots", "source_state_configuration_sha256", "train_steps", "update_evidence"],
            provenance.EnumerateObject().Select(property => property.Name).Order(StringComparer.Ordinal)
        );
        Assert.Empty(provenance.GetProperty("snapshots").EnumerateArray());
        Assert.Empty(provenance.GetProperty("train_steps").EnumerateArray());
        foreach (string field in new[] { "selftest", "update_evidence", "source_state_configuration_sha256" })
        {
            Assert.Equal(JsonValueKind.Null, provenance.GetProperty(field).ValueKind);
        }
    }
}
