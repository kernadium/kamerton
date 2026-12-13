using System.Collections.Generic;
using System.IO;
using System.Text.Json;
using System.Threading.Tasks;
using Kamerton.Educational.Runner;
using Kamerton.Educational.Runner.Train;
using Kamerton.Educational.Tests.ApplyOptimizer;
using Kamerton.RunnerSupport;
using Xunit;

namespace Kamerton.Educational.Tests.Train;

/// <summary>Actual educational native owner continuation behind the shared ordinary control interface.</summary>
public sealed class PreparedOrdinarySessionTests
{
    /// <summary>
    /// One loaded educational owner preserves every update and publishes only after the complete prefix.
    /// </summary>
    [Fact]
    public async Task ShouldMatchOrdinaryTrainWhenEducationalWorkIsAdmittedIncrementally()
    {
        // Given: independent ordinary requests over the same actual BF16 initial native state.
        using ApplyOptimizerTestContext source = new(bfloat16: true);
        using TrainOperationTestContext whole = new(source, 2);
        using TrainOperationTestContext split = new(source, 2);
        RunnerDispatchRequest dispatch = split.AdmitDispatch();
        using IOrdinarySessionOperation operation = TrainOperation
            .PrepareSession(
                dispatch.Invocation,
                dispatch.Request,
                dispatch.RequestSha256,
                dispatch.PublicationPlan,
                dispatch.Execution,
                2
            )
            .Operation;
        // When: the same native lifetime performs two admitted units without publishing between them.
        operation.Run(1);
        Assert.False(File.Exists(split.Context.ReportPath));
        operation.Run(1);
        _ = operation.Finish();
        Assert.Equal(0, (await whole.Run()).ExitCode);
        // Then: all native checkpoint bytes and both actual step witnesses agree with ordinary whole execution.
        TrainOperationTests.RequireStateEquality(whole.Context, split.Context);
        using JsonDocument expected = JsonDocument.Parse(File.ReadAllBytes(whole.Context.ReportPath));
        using JsonDocument actual = JsonDocument.Parse(File.ReadAllBytes(split.Context.ReportPath));
        Assert.Equal(
            expected.RootElement.GetProperty("provenance").GetProperty("train_steps").GetRawText(),
            actual.RootElement.GetProperty("provenance").GetProperty("train_steps").GetRawText()
        );
    }

    /// <summary>The common range executor preserves input ordinal liveness across control boundaries.</summary>
    [Fact]
    public void ShouldRetainOperandPositionWhenAForwardRangeContinues()
    {
        // Given: three distinguishable operands and a single retained input-cycle owner.
        ForwardSequenceInput<int>[] inputs = [new(11, "first"), new(22, "second"), new(33, "third")];
        List<string> observed = [];
        int Predict(int value, string identity)
        {
            observed.Add(identity);
            return value;
        }
        // When: one unit and then four units are admitted at their actual cumulative offsets.
        _ = ForwardSequenceExecution.PredictRange(inputs, 0, 1, Predict);
        int final = ForwardSequenceExecution.PredictRange(inputs, 1, 4, Predict);
        // Then: no RUN restarts the cycle and the final prediction is the actual fifth operand.
        Assert.Equal(["first", "second", "third", "first", "second"], observed);
        Assert.Equal(22, final);
    }
}
