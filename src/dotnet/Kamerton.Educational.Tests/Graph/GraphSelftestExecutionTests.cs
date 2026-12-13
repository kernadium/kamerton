using System;
using Kamerton.Contracts.V1;
using Kamerton.Educational.Runner.Executions;
using Kamerton.Educational.Runner.Graph;
using Kamerton.SnapshotArtifacts;
using Kamerton.SnapshotArtifacts.Selftest;
using Kamerton.TestSupport.Selftest;

namespace Kamerton.Educational.Tests.Graph;

/// <summary>Source-focused execution checks; do not grant an ordinary selftest command verdict.</summary>
public sealed class GraphSelftestExecutionTests : GraphSelftestExecutionSuite
{
    internal override ExecutionConfiguration SelectRoute(bool bfloat16)
    {
        return bfloat16 ? EducationalExecution.BFloat16Route : EducationalExecution.Float32Route;
    }

    internal override (SnapshotArtifactSource Forward, SnapshotArtifactSource Backward) Execute(
        RetainedSelftestCase fixture,
        ExecutionConfiguration route,
        Action? numericalStarted = null
    )
    {
        return GraphSelftestExecution.Execute(fixture, route, numericalStarted);
    }
}
