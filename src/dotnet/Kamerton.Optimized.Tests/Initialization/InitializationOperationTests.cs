using System;
using System.Diagnostics;
using System.IO;
using System.Threading.Tasks;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Optimized.Configuration;
using Kamerton.Optimized.Runner;
using Kamerton.Optimized.Runner.Executions;
using Kamerton.Optimized.Tests.Capability;
using Kamerton.Optimized.Tests.Executions;
using Kamerton.Optimized.Tests.Optimizer;
using Kamerton.RunnerSupport.Initialization;
using Kamerton.TestSupport.Initialization;
using Xunit;

namespace Kamerton.Optimized.Tests.Initialization;

/// <summary>Exercises ordinary seed-input initialization without golden authority or output lookup.</summary>
public sealed class InitializationOperationTests : InitializationOperationSuite
{
    internal override InitializationOperationContext CreateContext(bool training = true, bool hybrid = false)
    {
        return new InitializationTestContext(training, hybrid);
    }

    /// <summary>Native categories retain exact protocol statuses, reasons and precedence.</summary>
    [Theory]
    [InlineData(
        true,
        false,
        false,
        "usage_or_configuration_error",
        2,
        "invalid_request_or_configuration",
        Label = "invalid-request"
    )]
    [InlineData(false, true, false, "non_finite", 3, "non_finite", Label = "numeric-failure")]
    [InlineData(false, false, true, "failed", 1, "initialization_failed_after_admission", Label = "execution-failure")]
    [InlineData(false, false, false, "io_or_format_error", 4, "invalid_initialization_input", Label = "input-format")]
    [InlineData(
        true,
        true,
        true,
        "usage_or_configuration_error",
        2,
        "invalid_request_or_configuration",
        Label = "invalid-request-precedence"
    )]
    [InlineData(false, true, true, "non_finite", 3, "non_finite", Label = "numeric-failure-precedence")]
    public void ShouldPreserveWireFailureAndPrecedenceWhenNativeInitializationCategoriesAreMapped(
        bool invalidRequest,
        bool nonFinite,
        bool executionFailed,
        string status,
        int code,
        string reason
    )
    {
        // Given: engine-owned categories, including the existing overlapping-type precedence.
        // When: the shared protocol boundary maps categories without inspecting native exceptions.
        (string Status, int Code, string Reason) actual = InitializationRequestContract.ClassifyFailure(
            invalidRequest,
            nonFinite,
            executionFailed
        );
        // Then: all existing wire fields and their priority remain exact.
        Assert.Equal((status, code, reason), actual);
    }
}

internal sealed class InitializationTestContext : InitializationOperationContext
{
    private readonly OptimizerConfiguration optimizer;

    internal InitializationTestContext(bool training = true, bool hybrid = false)
        : this(
            training,
            hybrid ? OptimizerFacadeTestContext.HybridOptimizer() : OptimizerFacadeTestContext.Optimizer(),
            OptimizedRunnerTestContext.CreateDirectory()
        ) { }

    private InitializationTestContext(bool training, OptimizerConfiguration optimizer, string directoryPath)
        : base(
            training,
            directoryPath,
            OptimizedRunnerTestContext.PrepareReport(directoryPath),
            OptimizedRunnerTestContext.RequestJson,
            ConfigurationCodec.Serialize(
                ConfigurationRecord.Create(
                    OptimizedExecutionTestContext.Model(),
                    null,
                    training ? optimizer : null,
                    ExecutionConfigurations.Float32Route
                )
            )
        )
    {
        this.optimizer = optimizer;
    }

    internal override int Run()
    {
        return OptimizedRunnerHost.Run([
            "init",
            "--request",
            Path.Combine(DirectoryPath, "request.json"),
            "--report",
            ReportPath,
        ]);
    }

    internal override async Task<(int ExitCode, string StandardOutput, string StandardError)> RunBuiltProcessAsync(
        string temporaryDirectory
    )
    {
        ProcessStartInfo start = new(OptimizedCapabilityRun.CanonicalExecutable())
        {
            UseShellExecute = false,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            WorkingDirectory = DirectoryPath,
        };
        foreach (
            string argument in new[]
            {
                "init",
                "--request",
                Path.Combine(DirectoryPath, "request.json"),
                "--report",
                ReportPath,
            }
        )
        {
            start.ArgumentList.Add(argument);
        }

        start.Environment["TMPDIR"] = temporaryDirectory;
        using Process executable = Process.Start(start)
            ?? throw new InvalidOperationException("dotnet_optimized apphost did not start.");
        Task<string> stdout = executable.StandardOutput.ReadToEndAsync(TestContext.Current.CancellationToken);
        Task<string> stderr = executable.StandardError.ReadToEndAsync(TestContext.Current.CancellationToken);
        if (!executable.WaitForExit(10_000))
        {
            executable.Kill(entireProcessTree: true);
            throw new TimeoutException("dotnet_optimized initialization exceeded ten seconds.");
        }

        return (executable.ExitCode, await stdout, await stderr);
    }

    protected override InitializationRecord InitializeNative(
        bool training,
        OutputDeclaration parameterOutput,
        Stream parameterDestination,
        OutputDeclaration stateOutput,
        Stream stateDestination
    )
    {
        OptimizedExecution<float> native = training
            ? OptimizedExecution.InitializeTraining<float>(
                OptimizedExecutionTestContext.Model(),
                ExecutionConfigurations.Float32Route,
                optimizer,
                OptimizedExecutionTestContext.InitializationInput(),
                parameterOutput,
                parameterDestination,
                stateOutput,
                stateDestination
            )
            : OptimizedExecution.InitializeGraph<float>(
                OptimizedExecutionTestContext.Model(),
                ExecutionConfigurations.Float32Route,
                OptimizedExecutionTestContext.InitializationInput(),
                parameterOutput,
                parameterDestination
            );
        return native.InitializationRecord!;
    }
}
