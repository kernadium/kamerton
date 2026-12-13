using System;
using System.IO;
using System.Text.Json;
using System.Text.Json.Nodes;
using Xunit;

namespace Kamerton.TestSupport.Runner;

/// <summary>
/// A refused report names operation_not_implemented at the expected reached route, and no expected output exists;
/// each engine test supplies its own route and output paths.
/// </summary>
internal static class NotImplementedRouteAssertions
{
    internal static void AssertRefusedWithoutOutputs(
        string reportPath,
        JsonArray expectedOutputs,
        Func<string, string> outputPath,
        string reachedRoute
    )
    {
        using JsonDocument report = JsonDocument.Parse(File.ReadAllBytes(reportPath));
        Assert.Equal(
            "operation_not_implemented",
            report.RootElement.GetProperty("error").GetProperty("reason_code").GetString()
        );
        Assert.Equal(reachedRoute, report.RootElement.GetProperty("error").GetProperty("reached_route").GetString());
        Assert.Empty(report.RootElement.GetProperty("outputs").EnumerateArray());
        Assert.All(expectedOutputs, output =>
            Assert.False(File.Exists(outputPath(output!["name"]!.GetValue<string>())))
        );
    }
}
