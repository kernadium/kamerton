using System;
using System.Collections;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Text.Json;
using Kamerton.Contracts.V1;
using Kamerton.Educational.Tests.Executions;
using Kamerton.Educational.Tests.Selftest;
using Kamerton.SnapshotArtifacts.Selftest;
using Xunit;

namespace Kamerton.Educational.Tests.Capability;

/// <summary>Verifies route-local unassessed metadata is not a capability refusal or a mode switch.</summary>
public sealed class WhenRepeatabilityIsUnassessed
{
    /// <summary>Checks both route views derive from one defensively captured denominator.</summary>
    [Fact]
    public void ShouldProjectEqualViewsWhenCallerRoutesChangeBetweenReads()
    {
        // Given: a valid capability control and distinct registered routes, not shipped hardware evidence.
        CapabilitiesResult template = CapabilityResultTestData.CreateResult();
        TrainingStateResidencyRow first = new(
            EducationalExecutionTestContext.Execution(false),
            TrainingStateResidencyRow.Implemented
        );
        TrainingStateResidencyRow second = new(
            EducationalExecutionTestContext.Execution(true),
            TrainingStateResidencyRow.Implemented
        );
        Assert.NotEqual(first.ResolvedExecution, second.ResolvedExecution);
        ChangingRoutes routes = new(first, second);

        // When: the actual envelope captures and projects the route rows.
        CapabilitiesResult result = new(
            template.DtypeDenominatorId,
            template.DeviceRows,
            template.PredicateRows,
            template.SelftestFixtureRosterSha256,
            routes
        );

        // Then: both views are immutable snapshots, without a second read of caller-owned storage.
        Assert.Equal(first.ResolvedExecution, Assert.Single(result.TrainingStateResidency).ResolvedExecution);
        Assert.Equal(
            result.TrainingStateResidency[0].ResolvedExecution,
            Assert.Single(result.Repeatability).ResolvedExecution
        );
        Assert.Equal(1, routes.ReadCount);
    }

    /// <summary>Checks the actual capability transaction retains success and complete route identities.</summary>
    [Fact]
    public void ShouldReportUnassessedRoutesWhenNoAssessmentHasBeenExecuted()
    {
        // Given: an authenticated test roster, not a claim about shipped selftest evidence.
        DeclaredSelftestRoster roster = DeclaredSelftestRosterTests.CreateAuthenticatedControl();
        using CapabilityQueryRun run = CapabilityQueryTestContext.RunPrepared(roster);

        // When: the actual success report is inspected.
        using JsonDocument report = run.ReadReport();
        JsonElement envelope = report.RootElement;
        JsonElement capabilities = envelope.GetProperty("capabilities");
        JsonElement.ArrayEnumerator assessments = capabilities.GetProperty("repeatability").EnumerateArray();

        // Then: no fact slot or refusal is fabricated, and every resolved route remains explicit.
        Assert.Equal(0, run.ExitCode);
        Assert.Equal("success", envelope.GetProperty("status").GetString());
        Assert.Equal(JsonValueKind.Null, envelope.GetProperty("refusal").ValueKind);
        Assert.Equal(roster.AdmittedRoutes.Count, assessments.Count());
        foreach (JsonElement row in assessments)
        {
            Assert.Equal("repeatable", row.GetProperty("declaration").GetString());
            Assert.Equal("not_assessed", row.GetProperty("status").GetString());
            Assert.False(row.GetProperty("resolved_execution").TryGetProperty("execution_mode", out _));
        }
    }

    /// <summary>Checks no request selector can activate a different implementation.</summary>
    /// <param name="member">The forbidden configuration selector.</param>
    /// <param name="value">The exact JSON selector value.</param>
    [Theory]
    [InlineData("execution_mode", "\"strict\"", Label = "strict-selector")]
    [InlineData("execution_mode", "\"performance\"", Label = "performance-selector")]
    [InlineData("repeatability", "true", Label = "repeatability-selector")]
    public void ShouldRejectASelectorWhenParsingTheActualRequest(string member, string value)
    {
        // Given: a selector added to a complete request without changing its other means.
        string request = CapabilityQueryTestContext.RequestJson.Replace(
            "\"target_id\":",
            $"\"{member}\":{value},\"target_id\":",
            StringComparison.Ordinal
        );

        // When: the production closed protocol parser reads it.
        void Parse()
        {
            _ = ProtocolJson.DeserializeRequest(Encoding.UTF8.GetBytes(request));
        }

        // Then: the selector is unknown, rather than an alternate configuration path.
        ArgumentException error = Assert.Throws<ArgumentException>(Parse);
        Assert.Equal("Engine request schema is invalid.", error.Message);
        Assert.Contains(member, Assert.IsType<JsonException>(error.InnerException).Message, StringComparison.Ordinal);
    }

    private sealed class ChangingRoutes(TrainingStateResidencyRow first, TrainingStateResidencyRow second)
        : IReadOnlyList<TrainingStateResidencyRow>
    {
        internal int ReadCount { get; private set; }

        public int Count => 1;

        public TrainingStateResidencyRow this[int index]
        {
            get
            {
                ArgumentOutOfRangeException.ThrowIfNotEqual(index, 0);
                return ++ReadCount == 1 ? first : second;
            }
        }

        public IEnumerator<TrainingStateResidencyRow> GetEnumerator()
        {
            yield return this[0];
        }

        IEnumerator IEnumerable.GetEnumerator()
        {
            return GetEnumerator();
        }
    }
}

/// <summary>Verifies assessment reads cannot silently replace an unsupported claim with a default.</summary>
public sealed class WhenRepeatabilityMetadataIsRead
{
    /// <summary>A positional null has one read-constructor meaning, not ambiguous optional array overloads.</summary>
    [Fact]
    public void ShouldRefuseMissingAssessmentsWhenTheReadConstructorReceivesPositionalNull()
    {
        // Given: an otherwise valid empty denominator and an explicitly absent required read array.
        CapabilitiesResult? result = null;
        // When: the sole six-argument read constructor is selected without a type cast.
        void Read()
        {
            result = new CapabilitiesResult(ProtocolConstants.ContractId, [], [], new string('0', 64), [], null!);
        }
        // Then: missing metadata refuses rather than selecting optional residency or synthesizing assessments.
        Assert.Throws<ArgumentNullException>(Read);
        Assert.Null(result);
    }

    /// <summary>Checks the actual row constructor preserves an admitted unassessed wire value.</summary>
    [Fact]
    public void ShouldRetainEveryFieldWhenAnUnassessedRowIsRead()
    {
        // Given: an unassessed route and its exact serialized row.
        RepeatabilityAssessmentRow row = new(EducationalExecutionTestContext.Execution(false));
        byte[] bytes = JsonSerializer.SerializeToUtf8Bytes(row);

        // When: the production DTO is deserialized through its annotated constructor.
        RepeatabilityAssessmentRow actual = JsonSerializer.Deserialize<RepeatabilityAssessmentRow>(bytes)!;

        // Then: every metadata field is retained rather than inferred from another object.
        Assert.Equal(row.ResolvedExecution, actual.ResolvedExecution);
        Assert.Equal(row.Declaration, actual.Declaration);
        Assert.Equal(row.Status, actual.Status);
    }

    /// <summary>Checks this unassessed-only producer never normalizes a recorded claim.</summary>
    /// <param name="declaration">The claim requiring separately authenticated evidence.</param>
    /// <param name="status">The recorded assessment status.</param>
    [Theory]
    [InlineData("repeatable", "matched", Label = "match-needs-evidence")]
    [InlineData("not_repeatable", "mismatched", Label = "exception-needs-evidence")]
    [InlineData("unsupported", "unsupported", Label = "unsupported-needs-evidence")]
    [InlineData("reproducible", "not_assessed", Label = "unknown-assessment-term")]
    public void ShouldRefuseNormalizationWhenAnAssessmentRequiresEvidence(string declaration, string status)
    {
        // Given: an actual DTO read with a claim this producer cannot authenticate.
        string route = JsonSerializer.Serialize(EducationalExecutionTestContext.Execution(false));
        string json = $"{{\"resolved_execution\":{route},\"declaration\":\"{declaration}\",\"status\":\"{status}\"}}";

        // When: the production annotated constructor receives the retained values.
        void Read()
        {
            _ = JsonSerializer.Deserialize<RepeatabilityAssessmentRow>(json);
        }

        // Then: it refuses rather than fabricating repeatable/not_assessed or a capability negative.
        ArgumentException error = Assert.Throws<ArgumentException>(Read);
        Assert.Equal(
            "An executed assessment requires retained evidence; this producer reports only unassessed routes.",
            error.Message
        );
    }

    /// <summary>Checks an explicit array cannot replace the actual captured route denominator.</summary>
    [Fact]
    public void ShouldRefuseAnAssessmentWhenItsRouteIsOutsideTheAdmittedDenominator()
    {
        // Given: no admitted routes but one supplied assessment row.
        RepeatabilityAssessmentRow row = new(EducationalExecutionTestContext.Execution(false));

        // When: the production read constructor captures the explicit metadata.
        void Read()
        {
            _ = new CapabilitiesResult(ProtocolConstants.ContractId, [], [], new string('0', 64), [], [row]);
        }

        // Then: no omitted/extra route is silently projected into a valid result.
        ArgumentException error = Assert.Throws<ArgumentException>(Read);
        Assert.Equal("Repeatability rows must equal the captured admitted-route denominator in order.", error.Message);
    }
}
