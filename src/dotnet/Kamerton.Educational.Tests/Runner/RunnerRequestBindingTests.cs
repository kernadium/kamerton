using System;
using System.IO;
using System.Text;
using Kamerton.Contracts.V1;
using Kamerton.Educational.Runner.Operation;
using Kamerton.RunnerSupport;
using Kamerton.RunnerSupport.Admission;
using Xunit;

namespace Kamerton.Educational.Tests.Runner;

/// <summary>Verifies shared invocation, report-path, and request-digest admission binding controls.</summary>
public sealed class RunnerRequestBindingTests
{
    private const string ValidLowerSha256 = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

    /// <summary>An admitted invocation matching the request verb, report path, and lowercase digest succeeds.</summary>
    [Fact]
    public void ShouldReturnDigestWhenInvocationMatchesRequestAndPublicationPlan()
    {
        // Given: an admitted selftest request, matching invocation, and lowercase SHA-256 digest.
        using BindingFixture fixture = BindingFixture.Create();

        // When: shared binding validation checks the dispatch inputs.
        string digest = RunnerRequestBinding.Validate(
            fixture.Invocation,
            ValidLowerSha256,
            fixture.Request,
            fixture.Plan,
            OperationRouteRegistry.Verbs
        );

        // Then: the exact lowercase SHA-256 digest is returned unchanged.
        Assert.Equal(ValidLowerSha256, digest);
    }

    /// <summary>
    /// Unregistered verbs, mismatched verbs, and mismatched report paths refuse with the exact message.
    /// </summary>
    [Theory]
    [InlineData("unregistered-verb", Label = "unregistered-verb")]
    [InlineData("mismatched-verb", Label = "mismatched-verb")]
    [InlineData("mismatched-report-path", Label = "mismatched-report-path")]
    public void ShouldRefuseInvocationWhenVerbOrReportPathDiffers(string mutation)
    {
        // Given: a valid dispatch fixture mutated on the invocation verb or report destination.
        using BindingFixture fixture = BindingFixture.Create();
        RunnerInvocation mutated = mutation switch
        {
            "unregistered-verb" => fixture.Invocation with { Verb = "unknown" },
            "mismatched-verb" => fixture.Invocation with { Verb = "forward" },
            "mismatched-report-path" => fixture.Invocation with
            {
                ReportPath = Path.Combine(Path.GetDirectoryName(fixture.Invocation.ReportPath)!, "other-report.json"),
            },
            _ => throw new ArgumentOutOfRangeException(nameof(mutation)),
        };

        // When: shared binding validation inspects the mutated invocation.
        ArgumentException error = Assert.Throws<ArgumentException>(() =>
            RunnerRequestBinding.Validate(
                mutated,
                ValidLowerSha256,
                fixture.Request,
                fixture.Plan,
                OperationRouteRegistry.Verbs
            )
        );

        // Then: the exact mismatch message and null parameter name are raised.
        Assert.Equal("Runner dispatch requires one matching admitted ordinary invocation.", error.Message);
        Assert.Null(error.ParamName);
    }

    /// <summary>Uppercase hex in the request SHA-256 refuses and names the requestSha256 parameter.</summary>
    [Fact]
    public void ShouldRefuseRequestDigestWhenSha256ContainsUppercaseHex()
    {
        // Given: a matching invocation paired with an uppercase SHA-256 digest.
        using BindingFixture fixture = BindingFixture.Create();
        string uppercaseDigest = ValidLowerSha256.ToUpperInvariant();

        // When: shared binding validation inspects the request digest.
        ArgumentException error = Assert.Throws<ArgumentException>(() =>
            RunnerRequestBinding.Validate(
                fixture.Invocation,
                uppercaseDigest,
                fixture.Request,
                fixture.Plan,
                OperationRouteRegistry.Verbs
            )
        );

        // Then: the refusal identifies the requestSha256 parameter and exact digest requirement.
        Assert.Equal("requestSha256", error.ParamName);
        Assert.StartsWith(
            "Runner dispatch request identity must be lowercase SHA-256.",
            error.Message,
            StringComparison.Ordinal
        );
    }

    private sealed class BindingFixture : IDisposable
    {
        private readonly string directoryPath;

        private BindingFixture(
            string directoryPath,
            RunnerInvocation invocation,
            EngineRequest request,
            ArtifactPublicationPlan plan
        )
        {
            this.directoryPath = directoryPath;
            Invocation = invocation;
            Request = request;
            Plan = plan;
        }

        internal RunnerInvocation Invocation { get; }
        internal EngineRequest Request { get; }
        internal ArtifactPublicationPlan Plan { get; }

        internal static BindingFixture Create()
        {
            string directory = RunnerTestContext.CreateTestDirectory();
            try
            {
                string requestPath = Path.Combine(directory, "request.json");
                string reportPath = RunnerTestContext.PrepareOutput(directory);
                EngineRequest request = ProtocolJson.DeserializeRequest(
                    Encoding.UTF8.GetBytes(RunnerTestContext.RequestJson)
                );
                ArtifactPublicationPlan plan = ArtifactPath.ResolveOutputPlan(requestPath, reportPath, request);
                RunnerInvocation invocation = new(Verb: request.Verb, RequestPath: requestPath, ReportPath: reportPath);
                return new BindingFixture(directory, invocation, request, plan);
            }
            catch
            {
                Directory.Delete(directory, recursive: true);
                throw;
            }
        }

        public void Dispose()
        {
            Directory.Delete(directoryPath, recursive: true);
        }
    }
}
