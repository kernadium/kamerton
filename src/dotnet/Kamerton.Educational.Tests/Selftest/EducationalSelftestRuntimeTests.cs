using System;
using System.IO;
using System.Text.Json;
using Kamerton.Contracts.V1;
using Kamerton.Educational.Engine.ScalarSemantics;
using Kamerton.Educational.Runner;
using Kamerton.Educational.Runner.Executions;
using Kamerton.Educational.Runner.Selftest;
using Kamerton.Educational.Tests.Runner;
using Kamerton.RunnerSupport;
using Kamerton.TestSupport.Selftest;

namespace Kamerton.Educational.Tests.Selftest;

/// <summary>Prepared runtime resources, report publication and closed failures without public dispatch.</summary>
public sealed class EducationalSelftestRuntimeTests : SelftestRuntimeSuite
{
    internal override string ExpectedRosterSha256 => EducationalSelftestExecutionTestData.Roster().Sha256;

    internal override string ExpectedStrictScalarPredicateId =>
        CapabilityRegistry.DotNetEducationalStrictScalarSemantics.PredicateId;

    internal override byte[] ReadNamedResource(string name)
    {
        return EducationalSelftestExecutionTestData.ReadNamedResource(name);
    }

    internal override Exception CreateFailedProviderException()
    {
        StrictScalarSemanticsAssessment assessment = StrictScalarSemantics.EvaluateProduction();
        StrictScalarWitnessResult[] witnesses = assessment.WitnessResults.ToArray();
        witnesses[0] = witnesses[0] with { ObservedBits = witnesses[0].ExpectedBits ^ 1 };
        return new StrictScalarSemanticsNotSupportedException(
            new(witnesses, assessment.BatteryRevision, assessment.ExecutedRuntimeIdentity, assessment.FixtureIdentity)
        );
    }

    internal override (int ExitCode, string ReportPath, IDisposable Cleanup) ExecuteProductionResources()
    {
        RuntimeFixture fixture = new();
        return (fixture.ExecuteProductionResources(), fixture.ReportPath, fixture);
    }

    internal override (int ExitCode, string ReportPath, IDisposable Cleanup) ExecuteAdmitted(
        Func<string, byte[]>? readResource
    )
    {
        RuntimeFixture fixture = new();
        return (fixture.ExecuteAdmitted(readResource), fixture.ReportPath, fixture);
    }

    internal override (int ExitCode, string ReportPath, IDisposable Cleanup) ExecuteRefusal(
        Func<string, byte[]> readResource
    )
    {
        return ExecuteAdmitted(readResource);
    }

    private sealed class RuntimeFixture : IDisposable
    {
        private readonly string directory = RunnerTestContext.CreateTestDirectory();

        internal RuntimeFixture()
        {
            ReportPath = RunnerTestContext.PrepareOutput(directory);
        }

        internal string ReportPath { get; }

        internal int ExecuteProductionResources()
        {
            (EngineRequest request, string requestPath) = CreateRequest();
            return EducationalSelftestOperation.Execute(
                request,
                new string('a', 64),
                ArtifactPath.ResolveOutputPlan(requestPath, ReportPath, request),
                ExecutionConfigurationMapper.FromProtocol(request.RequestedExecution)
            );
        }

        internal int ExecuteAdmitted(Func<string, byte[]>? readResource)
        {
            (EngineRequest request, string requestPath) = CreateRequest();
            return AdmittedRequestExecution.Execute(
                new("selftest", requestPath, ReportPath),
                request,
                new string('a', 64),
                ArtifactPath.ResolveOutputPlan(requestPath, ReportPath, request),
                ExecutionConfigurationMapper.FromProtocol(request.RequestedExecution),
                readResource
            );
        }

        private (EngineRequest Request, string RequestPath) CreateRequest()
        {
            EngineRequest request = new(
                ProtocolConstants.ContractId,
                "runtime-selftest",
                "selftest",
                "outputs",
                EducationalExecution.Float32Route,
                false,
                JsonSerializer.SerializeToElement(new { }),
                [],
                []
            );
            return (request, Path.Combine(directory, "request.json"));
        }

        public void Dispose()
        {
            Directory.Delete(directory, recursive: true);
        }
    }
}
