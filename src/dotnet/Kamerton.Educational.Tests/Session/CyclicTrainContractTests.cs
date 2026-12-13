using System;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Kamerton.Contracts.V1;
using Kamerton.Educational.Runner;
using Kamerton.Educational.Tests.ApplyOptimizer;
using Kamerton.Educational.Tests.Train;
using Kamerton.RunnerSupport.Session;
using Xunit;

namespace Kamerton.Educational.Tests.Session;

/// <summary>Contract, array-budget, control-loop and train_sequence_control admission rules.</summary>
public sealed class CyclicTrainContractTests
{
    private static readonly float[] PairTargetOne = [0.5F, -0.25F, 0.75F, 1.0F];
    private static readonly float[] PairInputTwo = [-0.75F, 0.5F, -0.25F, 0.25F];

    /// <summary>Ordinary session JSON admits 4099 array items for cyclic train and refuses 4100.</summary>
    [Fact]
    public void ShouldEnforce4099ArrayItemBudgetWhenSessionJsonIsParsed()
    {
        // Given: Canonical JSON arrays at the exact cyclic train budget (4099) and one item above it (4100).
        byte[] allowed = Encoding.UTF8.GetBytes("[" + string.Join(",", Enumerable.Repeat("0", 4099)) + "]");
        byte[] excessive = Encoding.UTF8.GetBytes("[" + string.Join(",", Enumerable.Repeat("0", 4100)) + "]");

        // When: The shared closed session JSON parser enforces its array item cap.
        JsonElement parsed = OrdinarySessionJson.Parse(allowed);
        JsonException failure = Assert.Throws<JsonException>(() => OrdinarySessionJson.Parse(excessive));

        // Then: Exactly 4099 items succeed and 4100 items refuse with the array budget error.
        Assert.Equal(4099, parsed.GetArrayLength());
        Assert.Contains("exceeds the request item budget", failure.Message, StringComparison.Ordinal);
    }

    /// <summary>
    /// Positive-prefix training sessions finish cleanly on 1..L while rejecting zero or unknown verbs.
    /// </summary>
    /// <param name="workLimit">The declared upper bound for the cyclic train session.</param>
    /// <param name="completed">The actual positive prefix completed before FINISH.</param>
    [Theory]
    [InlineData(5, 1, Label = "single-step-cyclic-prefix")]
    [InlineData(int.MaxValue, 3, Label = "maximum-open-with-three-completed-steps")]
    public void ShouldAcceptPositivePrefixTrainFinishWhenPolicyPermitsEarlyStop(int workLimit, int completed)
    {
        // Given: A control-only fixture configured with the positive-prefix completion policy for train.
        using SessionControlFixture operation = new(
            workLimit,
            OrdinarySessionCompletionPolicy.PositivePrefixWithinLimit
        );
        using MemoryStream input = SessionControlFixture.Commands(
            new
            {
                kind = "run",
                sequence = 1,
                work_count = completed,
            },
            new { kind = "finish", sequence = 2 }
        );
        using MemoryStream output = new();

        // When: FINISH closes the train session after a positive prefix below the declared maximum.
        SessionControlFixture.Serve(input, output, operation, "train");
        JsonElement[] frames = SessionControlFixture.Responses(output);

        // Then: READY keeps the declared maximum while FINISHED reports the actual completed prefix.
        Assert.Equal(workLimit, frames[0].GetProperty("session_work_limit").GetInt32());
        Assert.Equal(completed, frames[2].GetProperty("completed_total_work").GetInt32());
        Assert.Equal("finished", frames[2].GetProperty("kind").GetString());
        Assert.Equal(1, operation.Publications);
    }

    /// <summary>Zero-work cyclic train FINISH and unsupported session verbs remain refused.</summary>
    [Fact]
    public void ShouldRefuseZeroWorkCyclicFinishAndUnsupportedSessionVerbWhenAllowanceIsChecked()
    {
        // Given: A positive-prefix train fixture with zero completed work and an unsupported verb check.
        using SessionControlFixture operation = new(10, OrdinarySessionCompletionPolicy.PositivePrefixWithinLimit);
        using MemoryStream input = SessionControlFixture.Commands(new { kind = "finish", sequence = 1 });
        using MemoryStream output = new();

        // When: FINISH runs with zero steps and RequireAllowance checks an unsupported verb and mismatched bounds.
        ArgumentException zeroFinish = Assert.Throws<ArgumentException>(() =>
            SessionControlFixture.Serve(input, output, operation, "train")
        );
        ArgumentException badVerb = Assert.Throws<ArgumentException>(() =>
            OrdinarySessionExecution.RequireAllowance(
                "init",
                1,
                1,
                OrdinarySessionCompletionPolicy.PositivePrefixWithinLimit
            )
        );
        ArgumentException mismatch = Assert.Throws<ArgumentException>(() =>
            OrdinarySessionExecution.RequireAllowance(
                "train",
                5,
                6,
                OrdinarySessionCompletionPolicy.PositivePrefixWithinLimit
            )
        );

        // Then: Exact refusal messages fire and no final publication occurs on zero completed work.
        Assert.Contains("positive completed session work", zeroFinish.Message, StringComparison.Ordinal);
        Assert.Contains("support only train and forward", badVerb.Message, StringComparison.Ordinal);
        Assert.Contains("OPEN maximum must equal", mismatch.Message, StringComparison.Ordinal);
        Assert.Equal(0, operation.Publications);
    }

    /// <summary>
    /// Cyclic train admission enforces session-only mode, closed control identity and distinct (input, target) pairs.
    /// </summary>
    [Fact]
    public void ShouldAdmitDistinctPairsWhenSameInputOrTargetVariesAcrossSessionSteps()
    {
        // Given: Pair 0 and 1 share input with distinct targets; pair 0 and 2 share target with distinct inputs.
        using ApplyOptimizerTestContext source = new();
        using TrainOperationTestContext train = new(source, 3);
        train.SetTarget(1, PairTargetOne);
        train.Context.WritePack(
            TrainOperationTestContext.Role(2, "input"),
            [Forward.ForwardOperationTestContext.Floating("input", [2, 2], PairInputTwo)]
        );
        WriteControl(train, "{\"schema\":\"kamerton.train-sequence-control/v1\",\"step_count\":2147483647}");
        EngineRequest request = DeserializeRequest(train);

        // When: Admission checks ordinary-session mode versus one-shot mode.
        TrainRequestContract admitted = TrainRequestContract.Admit(request, TrainAdmissionMode.OrdinarySession);
        int limit = TrainSequenceContract.SessionWorkLimit(
            request,
            Path.Combine(train.Context.DirectoryPath, "request.json"),
            admitted.Steps.Count
        );
        ArgumentException oneShotError = Assert.Throws<ArgumentException>(() =>
            TrainRequestContract.Admit(request, TrainAdmissionMode.OneShot)
        );

        // Then: Ordinary-session mode admits the 3 distinct pairs and maximum limit while one-shot refuses.
        Assert.True(admitted.HasSequenceControl);
        Assert.Equal(3, admitted.Steps.Count);
        Assert.Equal(int.MaxValue, limit);
        Assert.Contains(
            "train_sequence_control is admitted only in ordinary train sessions",
            oneShotError.Message,
            StringComparison.Ordinal
        );
    }

    /// <summary>Malformed control role identities, duplicates and pair-count bounds refuse admission.</summary>
    /// <param name="defect">The specific admission defect under test.</param>
    /// <param name="expectedMessage">The exact expected refusal message substring.</param>
    [Theory]
    [InlineData(
        "duplicate-pair",
        "distinct (input, target) artifact pair identities",
        Label = "repeated-input-target-pair"
    )]
    [InlineData("bad-media", "train_sequence_control has an invalid artifact identity", Label = "wrong-control-media")]
    [InlineData(
        "bad-contract",
        "train_sequence_control has an invalid artifact identity",
        Label = "wrong-control-contract"
    )]
    [InlineData("duplicate-control", "Input names must be unique.", Label = "duplicate-control-role")]
    public void ShouldRefuseCyclicTrainAdmissionWhenRoleOrPairContractIsInvalid(string defect, string expectedMessage)
    {
        // Given: A two-step cyclic session request with one planted role or pair-distinctness violation.
        using ApplyOptimizerTestContext source = new();
        using TrainOperationTestContext train = new(source, 2);
        if (defect != "duplicate-pair")
        {
            train.SetTarget(1, PairTargetOne);
        }
        WriteControl(train, "{\"schema\":\"kamerton.train-sequence-control/v1\",\"step_count\":4}");
        JsonArray inputs = train.Context.Request["inputs"]!.AsArray();
        JsonNode control = inputs.Single(input =>
            input!["name"]!.GetValue<string>() == TrainSequenceContract.ControlRole
        )!;
        if (defect == "bad-media")
        {
            control["media_type"] = "text/plain";
        }
        else if (defect == "bad-contract")
        {
            control["contract_id"] = "kamerton:tensorpack:1.0";
        }
        else if (defect == "duplicate-control")
        {
            inputs.Add(control.DeepClone());
        }
        EngineRequest request = DeserializeRequest(train);

        // When: The real RunnerApplication.ValidateOperation doorway validates the mutated session request.
        ArgumentException error = Assert.Throws<ArgumentException>(() =>
            RunnerApplication.ValidateOperation(request, TrainAdmissionMode.OrdinarySession)
        );

        // Then: The exact expected refusal message blocks the invalid cyclic contract.
        Assert.Contains(expectedMessage, error.Message, StringComparison.Ordinal);
    }

    /// <summary>Empty step sequences and >2045 pair inventories refuse with exact domain errors.</summary>
    [Fact]
    public void ShouldRefuseCyclicPairCountWhenOutside1To2045Domain()
    {
        // Given: A zero-step train request and a 2046-element distinct-pair list.
        using ApplyOptimizerTestContext source = new();
        using TrainOperationTestContext emptySteps = new(source, 1);
        JsonArray inputs = emptySteps.Context.Request["inputs"]!.AsArray();
        for (int index = inputs.Count - 1; index >= 0; index--)
        {
            if (inputs[index]!["name"]!.GetValue<string>().StartsWith("step_", StringComparison.Ordinal))
            {
                inputs.RemoveAt(index);
            }
        }
        EngineRequest zeroRequest = DeserializeRequest(emptySteps);
        TrainInputPair[] oversized =
        [
            .. Enumerable
                .Range(0, 2046)
                .Select(index => new TrainInputPair(
                    index.ToString("D8", CultureInfo.InvariantCulture),
                    CyclicTrainProducerReportTests.SyntheticArtifact(
                        "step_" + index.ToString("D8", CultureInfo.InvariantCulture) + "_input",
                        index
                    ),
                    CyclicTrainProducerReportTests.SyntheticArtifact(
                        "step_" + index.ToString("D8", CultureInfo.InvariantCulture) + "_target",
                        index + 10000
                    )
                )),
        ];

        // When: TrainRequestContract rejects zero steps and TrainSequenceContract rejects 2046 pairs.
        ArgumentException zeroError = Assert.Throws<ArgumentException>(() =>
            TrainRequestContract.Admit(zeroRequest, TrainAdmissionMode.OrdinarySession)
        );
        ArgumentException oversizedError = Assert.Throws<ArgumentException>(() =>
            TrainSequenceContract.RequireDistinctPairs(oversized)
        );

        // Then: Both refuse with their exact domain-error messages.
        Assert.Contains("nonempty sequence", zeroError.Message, StringComparison.Ordinal);
        Assert.Contains("1..2045 resource domain", oversizedError.Message, StringComparison.Ordinal);
    }

    /// <summary>
    /// Authenticated train_sequence_control JSON refuses noncanonical, duplicate-key, malformed or out-of-range counts.
    /// </summary>
    /// <param name="payload">The raw UTF-8 control JSON payload under test.</param>
    /// <param name="expectedMessage">The exact expected refusal message substring.</param>
    [Theory]
    [InlineData(
        "{\"step_count\":2,\"schema\":\"kamerton.train-sequence-control/v1\"}",
        "integer K <= step_count <= 2147483647",
        Label = "wrong-key-order"
    )]
    [InlineData(
        "{ \"schema\":\"kamerton.train-sequence-control/v1\",\"step_count\":2}",
        "integer K <= step_count <= 2147483647",
        Label = "leading-whitespace"
    )]
    [InlineData(
        "{\"extra\":1,\"schema\":\"kamerton.train-sequence-control/v1\",\"step_count\":2}",
        "integer K <= step_count <= 2147483647",
        Label = "extra-field"
    )]
    [InlineData(
        "{\"schema\":\"kamerton.train-sequence-control/v1\",\"schema\":\"kamerton.train-sequence-control/v1\",\"step_count\":2}",
        "integer K <= step_count <= 2147483647",
        Label = "duplicate-schema-key"
    )]
    [InlineData(
        "{\"schema\":\"kamerton.train-sequence-control/v1\",\"step_count\":2,\"step_count\":2}",
        "integer K <= step_count <= 2147483647",
        Label = "duplicate-step-count-key"
    )]
    [InlineData(
        "{\"schema\":\"kamerton.forward-sequence-control/v1\",\"step_count\":2}",
        "integer K <= step_count <= 2147483647",
        Label = "wrong-schema"
    )]
    [InlineData(
        "{\"schema\":123,\"step_count\":2}",
        "integer K <= step_count <= 2147483647",
        Label = "non-string-schema"
    )]
    [InlineData(
        "{\"schema\":\"kamerton.train-sequence-control/v1\",\"step_count\":1}",
        "integer K <= step_count <= 2147483647",
        Label = "below-k"
    )]
    [InlineData(
        "{\"schema\":\"kamerton.train-sequence-control/v1\",\"step_count\":2147483648}",
        "integer K <= step_count <= 2147483647",
        Label = "above-max"
    )]
    [InlineData(
        "{\"schema\":\"kamerton.train-sequence-control/v1\",\"step_count\":true}",
        "integer K <= step_count <= 2147483647",
        Label = "boolean-count"
    )]
    [InlineData(
        "{\"schema\":\"kamerton.train-sequence-control/v1\",\"step_count\":2.0}",
        "integer K <= step_count <= 2147483647",
        Label = "float-count"
    )]
    [InlineData(
        "{\"schema\":\"kamerton.train-sequence-control/v1\"",
        "sequence control is not valid closed JSON",
        Label = "truncated-json"
    )]
    public void ShouldRefuseTrainSequenceControlWhenJsonPayloadIsInvalid(string payload, string expectedMessage)
    {
        // Given: A two-pair cyclic train request with one planted defect in train_sequence_control JSON.
        using ApplyOptimizerTestContext source = new();
        using TrainOperationTestContext train = new(source, 2);
        train.SetTarget(1, PairTargetOne);
        WriteControl(train, payload);
        EngineRequest request = DeserializeRequest(train);
        string requestPath = Path.Combine(train.Context.DirectoryPath, "request.json");

        // When: SessionWorkLimit reads and validates the authenticated control bytes.
        ArgumentException error = Assert.Throws<ArgumentException>(() =>
            TrainSequenceContract.SessionWorkLimit(request, requestPath, 2)
        );

        // Then: The exact expected control-validation error refuses the payload.
        Assert.Contains(expectedMessage, error.Message, StringComparison.Ordinal);
    }

    private static void WriteControl(TrainOperationTestContext train, string payload)
    {
        train.Context.WriteArtifact(
            TrainSequenceContract.ControlRole,
            Encoding.UTF8.GetBytes(payload),
            ProtocolConstants.ContractId,
            "application/json"
        );
    }

    private static EngineRequest DeserializeRequest(TrainOperationTestContext train)
    {
        train.Context.SaveRequest();
        return ProtocolJson.DeserializeRequest(
            File.ReadAllBytes(Path.Combine(train.Context.DirectoryPath, "request.json"))
        );
    }
}
