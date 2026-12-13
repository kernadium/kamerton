using System.Collections.Generic;
using System.IO;
using System.Threading.Tasks;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Educational.Runner;
using Kamerton.Educational.Runner.Executions;
using Kamerton.Educational.Tests.Executions;
using Kamerton.Educational.Tests.Runner;
using Kamerton.TestSupport.Initialization;

namespace Kamerton.Educational.Tests.Initialization;

/// <summary>Exercises ordinary seed-input initialization without golden authority or output lookup.</summary>
public sealed class InitializationOperationTests : InitializationOperationSuite
{
    internal override InitializationOperationContext CreateContext(bool training = true, bool hybrid = false)
    {
        return new InitializationTestContext(training, hybrid);
    }
}

internal sealed class InitializationTestContext : InitializationOperationContext
{
    private readonly OptimizerConfiguration optimizer;

    internal InitializationTestContext(bool training = true, bool hybrid = false)
        : this(training, EducationalExecutionTestContext.Optimizer(hybrid), RunnerTestContext.CreateTestDirectory()) { }

    private InitializationTestContext(bool training, OptimizerConfiguration optimizer, string directoryPath)
        : base(
            training,
            directoryPath,
            RunnerTestContext.PrepareOutput(directoryPath),
            RunnerTestContext.RequestJson,
            CreateConfigurationJson(training, optimizer)
        )
    {
        this.optimizer = optimizer;
    }

    internal override int Run()
    {
        return RunnerApplication.Run([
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
        RunnerProcessParityTests.ProcessResult result = await RunnerProcessParityTests.RunBuiltAppHost(
            DirectoryPath,
            "init",
            new Dictionary<string, string?> { ["TMPDIR"] = temporaryDirectory }
        );
        return (result.ExitCode, result.StandardOutput, result.StandardError);
    }

    protected override InitializationRecord InitializeNative(
        bool training,
        OutputDeclaration parameterOutput,
        Stream parameterDestination,
        OutputDeclaration stateOutput,
        Stream stateDestination
    )
    {
        EducationalExecution native = training
            ? EducationalExecution.InitializeTraining(
                EducationalExecutionTestContext.Model(),
                EducationalExecution.Float32Route,
                optimizer,
                EducationalExecutionTestContext.InitializationInput(),
                parameterOutput,
                parameterDestination,
                stateOutput,
                stateDestination
            )
            : EducationalExecution.InitializeGraph(
                EducationalExecutionTestContext.Model(),
                EducationalExecution.Float32Route,
                EducationalExecutionTestContext.InitializationInput(),
                parameterOutput,
                parameterDestination
            );
        return native.InitializationRecord!;
    }

    private static byte[] CreateConfigurationJson(bool training, OptimizerConfiguration optimizer)
    {
        AdmittedConfiguration admitted = EducationalExecutionTestContext.Configuration(
            EducationalExecutionTestContext.Model(),
            optimizer,
            false
        );
        return ConfigurationCodec.Serialize(
            new ConfigurationRecord(
                AdmittedConfiguration.ContractId,
                admitted.ModelConfiguration,
                null,
                training ? optimizer : null,
                admitted.ExecutionConfiguration
            )
        );
    }
}
