using System.IO;
using System.Text.Json;
using Xunit;

namespace Kamerton.TestSupport.Optimizer;

/// <summary>Shared protocol provenance assertion over each engine's independent report and source descriptor.</summary>
internal static class OptimizerSourceConfigurationAssertions
{
    internal static void Require(string reportPath, string optimizerDescriptorPath, bool authenticated)
    {
        using JsonDocument report = JsonDocument.Parse(File.ReadAllBytes(reportPath));
        using JsonDocument descriptor = JsonDocument.Parse(File.ReadAllBytes(optimizerDescriptorPath));
        string? expected = authenticated
            ? descriptor.RootElement.GetProperty("configuration_sha256").GetString()
            : null;
        Assert.Equal(
            expected,
            report.RootElement.GetProperty("provenance").GetProperty("source_state_configuration_sha256").GetString()
        );
    }
}
