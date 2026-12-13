using System;
using System.IO;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Educational.Runner.Executions;
using Kamerton.Educational.Tests.Tensor.View;
using Kamerton.RunnerSupport.Initialization;
using Kamerton.TestSupport.Execution;
using Xunit;
using static Kamerton.Educational.Tests.Executions.EducationalExecutionTestContext;

namespace Kamerton.Educational.Tests.Executions;

/// <summary>
/// Ordinary native initialization and optional forward outputs enforce their public boundary contracts.
/// </summary>
public sealed class EducationalExecutionInitializationBoundaryTests
{
    /// <summary>Reference formatting retains declaration identity and the full invariant unsigned byte count.</summary>
    [Fact]
    public void ShouldPreserveDeclarationFieldsWhenInitializationReferenceIsCreated()
    {
        // Given: A valid output declaration and the largest unsigned byte count, without any payload claim.
        OutputDeclaration declaration = ParameterOutput with { Path = @"literal\parameters.tensorpack" };
        string sha256 = new('a', 64);
        // When: Publication mechanics formats the already-supplied reference fields.
        ArtifactReference reference = InitializationArtifactPublication.CreateTensorPackReference(
            declaration,
            ulong.MaxValue,
            sha256
        );
        // Then: Only the byte-count representation is produced; no declaration field is replaced.
        Assert.Equal(
            new ArtifactReference(
                declaration.Name,
                declaration.ContractId,
                declaration.MediaType,
                declaration.Path,
                "18446744073709551615",
                sha256
            ),
            reference
        );
    }

    /// <summary>Declaration guards keep null and path checks before output role, contract and media identity.</summary>
    [Theory]
    [InlineData("null", Label = "null-declaration")]
    [InlineData("path", Label = "invalid-path-before-role")]
    [InlineData("role", Label = "invalid-role")]
    [InlineData("contract", Label = "invalid-contract")]
    [InlineData("media", Label = "invalid-media-type")]
    public void ShouldPreserveDeclarationFailureOrderWhenInitializationOutputIsInvalid(string defect)
    {
        // Given: One invalid declaration, with both bad path and role in the precedence control.
        OutputDeclaration? declaration = defect switch
        {
            "null" => null,
            "path" => ParameterOutput with { Path = "../parameters", Name = "wrong_role" },
            "role" => ParameterOutput with { Name = "wrong_role" },
            "contract" => ParameterOutput with { ContractId = "wrong_contract" },
            "media" => ParameterOutput with { MediaType = "wrong_media_type" },
            _ => throw new ArgumentOutOfRangeException(nameof(defect)),
        };
        // When: The shared guard validates the original initial-parameters declaration boundary.
        Exception? error = Record.Exception(() =>
            InitializationArtifactPublication.RequireTensorPackOutput(declaration, "initial_parameters")
        );
        // Then: Failure type, parameter identity and the existing ordered explanation are retained.
        if (defect == "null")
        {
            Assert.Equal("declaration", Assert.IsType<ArgumentNullException>(error).ParamName);
        }
        else if (defect == "path")
        {
            Assert.Equal(
                "Artifact path must be canonical, relative, and traversal-free.",
                Assert.IsType<InitializationRecordException>(error).Message
            );
        }
        else
        {
            Assert.Equal(
                "initial_parameters output declaration has an invalid TensorPack identity.",
                Assert.IsType<ArgumentException>(error).Message
            );
        }
    }

    /// <summary>Null stream guards retain the caller's original parameter identity.</summary>
    [Theory]
    [InlineData("parameterDestination", Label = "parameter-stream")]
    [InlineData("optimizerStateDestination", Label = "optimizer-stream")]
    public void ShouldPreserveCallerParameterWhenInitializationDestinationIsAbsent(string parameterName)
    {
        // Given: No destination for one of the two existing caller-owned stream roles.
        // When: The common fresh-destination guard checks null before stream capabilities.
        ArgumentNullException error = Assert.Throws<ArgumentNullException>(() =>
            InitializationArtifactPublication.RequireFreshDestination(null, parameterName)
        );
        // Then: Extraction does not rename the public factory's failed argument to the helper parameter.
        Assert.Equal(parameterName, error.ParamName);
    }

    /// <summary>Successful copying disposes the source but leaves fresh seekable and nonseekable sinks open.</summary>
    [Theory]
    [InlineData(false, Label = "fresh-seekable-sink")]
    [InlineData(true, Label = "fresh-nonseekable-sink")]
    public void ShouldDisposeOnlySourceWhenInitializationBytesAreCopied(bool nonseekable)
    {
        // Given: An owned source and a fresh caller-owned sink with the selected seek capability.
        byte[] expected = [2, 3, 5];
        using MemoryStream source = new(expected, writable: false);
        using Stream destination = nonseekable ? new NonseekableSink() : new MemoryStream();
        InitializationArtifactPublication.RequireFreshDestination(destination, "parameterDestination");
        // When: The common initialization byte publication copies and flushes the destination.
        InitializationArtifactPublication.CopyAndDisposeSource(source, destination);
        // Then: Exact bytes survive, the source is closed, and only the caller can close the destination.
        byte[] actual = destination is MemoryStream memory
            ? memory.ToArray()
            : ((NonseekableSink)destination).ToArray();
        Assert.Equal(expected, actual);
        Assert.False(source.CanRead);
        Assert.True(destination.CanWrite);
    }

    /// <summary>CopyTo and Flush failures still dispose the source without closing the caller's partial sink.</summary>
    [Theory]
    [InlineData(false, Label = "copy-write-failure")]
    [InlineData(true, Label = "destination-flush-failure")]
    public void ShouldDisposeOnlySourceWhenInitializationCopyOrFlushFails(bool failFlush)
    {
        // Given: An owned source and the existing sink that fails while writing or flushing.
        using MemoryStream source = new([2, 3, 5], writable: false);
        using FailingSink destination = new(failFlush);
        // When: The shared byte publication reaches the actual injected stream failure.
        IOException error = Assert.Throws<IOException>(() =>
            InitializationArtifactPublication.CopyAndDisposeSource(source, destination)
        );
        // Then: The original failure propagates; source cleanup and caller destination ownership are unchanged.
        Assert.Equal(
            failFlush ? "Injected caller output flush failure." : "Injected caller output write failure.",
            error.Message
        );
        Assert.False(source.CanRead);
        Assert.True(destination.CanWrite);
        byte[] expected = failFlush ? [2, 3, 5] : [2];
        Assert.Equal(expected, destination.ToArray());
    }

    /// <summary>Loss computation and activation-cache retention are independent explicit choices.</summary>
    [Theory]
    [InlineData(false, false, Label = "prediction-only")]
    [InlineData(false, true, Label = "target-free-cache")]
    [InlineData(true, false, Label = "loss-without-cache")]
    [InlineData(true, true, Label = "loss-and-cache")]
    public void ShouldReturnOnlyRequestedOptionalValuesWhenForwardChoicesVary(bool loss, bool cache)
    {
        // Given: One graph-only owner with separately specified workload and cache-retention choices.
        EducationalExecution execution = InitializedGraph(Model(), Execution(false));
        WorkloadConfiguration workload = loss ? Workload() : PredictionWorkload();

        // When: Forward receives a target exactly when scalar loss was requested.
        EducationalExecutionForwardResult result = execution.Forward(
            workload,
            Input(),
            "optional",
            loss ? Target(false) : null,
            cache
        );

        // Then: Neither optional value is invented, and the prediction is independent of both choices.
        Assert.Equal(loss, result.Loss.HasValue);
        Assert.Equal(cache, result.HasActivationCache);
        TensorBitAssertions.Equal(execution.Predict(PredictionWorkload(), Input(), "prediction"), result.Output);
        if (loss && cache)
        {
            Assert.Equal(result.Loss, execution.Backward(workload, result, Target(false), "optional").Loss);
        }
    }
}

/// <summary>The educational engine's ordinary initialization behind the shared output-boundary tests.</summary>
public sealed class EducationalInitializationBoundarySuite : InitializationBoundarySuite
{
    internal override OutputDeclaration ParameterOutput => EducationalExecutionTestContext.ParameterOutput;

    internal override OutputDeclaration StateOutput => EducationalExecutionTestContext.StateOutput;

    internal override InitializationRecord InitializeTraining(
        OutputDeclaration parameterOutput,
        Stream parameterDestination,
        OutputDeclaration stateOutput,
        Stream stateDestination
    )
    {
        return EducationalExecution
            .InitializeTraining(
                Model(),
                Execution(false),
                EducationalExecutionTestContext.Optimizer(),
                InitializationInput(),
                parameterOutput,
                parameterDestination,
                stateOutput,
                stateDestination
            )
            .InitializationRecord!;
    }
}
