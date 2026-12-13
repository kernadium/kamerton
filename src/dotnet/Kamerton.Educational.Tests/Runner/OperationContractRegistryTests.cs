using System;
using System.Collections.Generic;
using System.Linq;
using Kamerton.Contracts.V1.Diagnostics;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.Engine;
using Kamerton.Educational.Engine.Capability;
using Kamerton.Educational.Engine.Parameter;
using Kamerton.Educational.Engine.State;
using Kamerton.Educational.Runner;
using Kamerton.Educational.Runner.Operation;
using Kamerton.Educational.Runner.Training;
using Xunit;

namespace Kamerton.Educational.Tests.Runner;

/// <summary>Verifies the exact set of typed operation contracts, each keyed by facade and operation.</summary>
public sealed class OperationContractRegistryTests
{
    /// <summary>Proves exactly the seven completed operations and the five binding rows are declared.</summary>
    [Fact]
    public void ShouldExposeExactlyTwelveCompoundContractsWhenRegistryIsEnumerated()
    {
        // Given: The implementation-owned typed operation registry.
        string[] expected =
        [
            "diagnostics.inspect",
            "diagnostics.propose_reset_plan",
            "diagnostics.validate_completed_reset",
            "engine.dump_state",
            "engine.initialize",
            "engine.load_state",
            "engine.query_capabilities",
            "runner.cancel",
            "runner.dispatch",
            "runner.parse_request",
            "runner.publish_artifacts",
            "runner.run_ordered_batch",
        ];

        // When: Contracts are projected only by their facade.operation compound identity.
        string[] actual =
        [
            .. EducationalOperationContractRegistry
                .All.Select(contract => contract.Key.Value)
                .Order(StringComparer.Ordinal),
        ];

        // Then: No inferred, withdrawn, bare, or duplicate operation is present.
        Assert.Equal(expected, actual);
        Assert.Equal(actual.Length, actual.Distinct(StringComparer.Ordinal).Count());
    }

    /// <summary>Proves the five binding rows bind their existing strongly typed implementations.</summary>
    [Fact]
    public void ShouldBindExactTypesWhenFiveBindingRowsAreResolved()
    {
        // Given: The exact five operations that bind an existing strongly typed implementation.
        (OperationContractKey Key, Type Request, Type Result)[] expected =
        [
            (new("engine", "initialize"), typeof(EngineInitializeRequest), typeof(ParameterRegistry)),
            (
                new("engine", "query_capabilities"),
                typeof(ValidatedExecutionConfiguration),
                typeof(EducationalCapabilitySnapshot)
            ),
            (
                new("runner", "parse_request"),
                typeof(RunnerParseRequestInput),
                typeof(Kamerton.Contracts.V1.EngineRequest)
            ),
            (new("runner", "dispatch"), typeof(RunnerDispatchRequest), typeof(int)),
            (
                new("runner", "publish_artifacts"),
                typeof(RunnerPublishArtifactsRequest),
                typeof(RunnerOperationCompletion)
            ),
        ];

        // When: Each binding row is looked up by both facade and operation.
        List<IOperationContract> contracts = [];
        for (int index = 0; index < expected.Length; index++)
        {
            contracts.Add(EducationalOperationContractRegistry.Get(expected[index].Key));
        }

        // Then: Every row retains its deliberate typed adapter boundary.
        for (int index = 0; index < expected.Length; index++)
        {
            Assert.Equal(expected[index].Request, contracts[index].RequestType);
            Assert.Equal(expected[index].Result, contracts[index].ResultType);
            Assert.NotEmpty(contracts[index].ErrorTypes);
        }
    }

    /// <summary>Proves a compound contract cannot be retrieved under forged CLR types.</summary>
    [Fact]
    public void ShouldRefuseLookupWhenRegisteredKeyUsesWrongTypes()
    {
        // Given: The exact engine.load_state compound key.
        OperationContractKey key = new("engine", "load_state");

        // When: A caller attempts to reinterpret it as an unrelated operation signature.
        InvalidOperationException error = Assert.Throws<InvalidOperationException>(() =>
            EducationalOperationContractRegistry.Get<string, string>(key)
        );

        // Then: The registry does not provide a bare-name or runtime-cast escape hatch.
        Assert.Contains("wrong CLR types", error.Message, StringComparison.Ordinal);
        Assert.Throws<ArgumentException>(() => new OperationContractKey("Engine", "load_state"));
    }

    /// <summary>Proves state persistence is bound to the whole-state coordinator.</summary>
    [Fact]
    public void ShouldBindStatePersistenceWhenWholeTrainingStateProjectionIsInspected()
    {
        // Given: The registered engine load and dump contracts.
        OperationContractKey loadKey = new("engine", "load_state");
        OperationContractKey dumpKey = new("engine", "dump_state");

        // When: Their erased request and result types are inspected.
        IOperationContract load = EducationalOperationContractRegistry.Get(loadKey);
        IOperationContract dump = EducationalOperationContractRegistry.Get(dumpKey);

        // Then: Neither registered surface exposes the parameter-only codec boundary.
        Assert.Equal(typeof(EducationalTrainingStateLoadRequest), load.RequestType);
        Assert.Equal(typeof(EducationalTrainingSnapshot), load.ResultType);
        Assert.Equal(typeof(EducationalTrainingStateDumpRequest), dump.RequestType);
        Assert.Equal(typeof(EducationalTrainingStateDumpResult), dump.ResultType);
        Assert.NotEqual(typeof(EngineStateLoadRequest), load.RequestType);
        Assert.NotEqual(typeof(EngineStateDumpRequest), dump.RequestType);
    }

    /// <summary>Proves completed-reset metadata publishes every stable typed refusal identity.</summary>
    [Fact]
    public void ShouldPublishCompletedResetRuleIdsWhenContractIsInspected()
    {
        // Given: The registered exact completed-reset validator.
        IOperationContract contract = EducationalOperationContractRegistry.Get(
            new OperationContractKey("diagnostics", "validate_completed_reset")
        );

        // When: Its operation-specific error identities are enumerated.
        string[] expected = [.. CompletedResetValidationRuleContract.AllIds];

        // Then: Every closed typed rule has one stable protocol identity in declaration order.
        Assert.Equal(expected, contract.ErrorIds);
        Assert.Equal(expected.Length, expected.Distinct(StringComparer.Ordinal).Count());
    }
}
