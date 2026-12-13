using System;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.Diagnostics;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Educational.Runner;
using Kamerton.Educational.Runner.Neurons;
using Kamerton.Educational.Runner.Strict;
using Kamerton.Educational.Runner.Training;
using Kamerton.Educational.Tests.Diagnostic;
using Kamerton.Educational.Tests.Neurons.ResetOperations;
using Xunit;

namespace Kamerton.Educational.Tests.TrainingState;

/// <summary>Adjacent mutations for the authenticated whole-training-state checkpoint binding.</summary>
public sealed class TrainingStateCompositeAuthenticationTests
{
    /// <summary>Proves parameter, optimizer, and reset evidence cannot cross composites.</summary>
    [Theory]
    [InlineData("parameter", Label = "parameter")]
    [InlineData("optimizer", Label = "optimizer")]
    [InlineData("event", Label = "event")]
    public void ShouldRefuseCheckpointWhenOneCompositeMemberIsSubstituted(string member)
    {
        // Given: One reset-bearing checkpoint and one independently valid substituted member.
        NeuronCoordinate[] coordinates = [new NeuronCoordinate(0, 1)];
        NeuronResetOperationFixture fixture = NeuronResetOperationTestData.Create(
            OptimizerVariant.AdamW32,
            modelDim: 2,
            intermediateDim: 3,
            coordinates,
            seedPriorFirstGeneration: false
        );
        EducationalTrainingState state = DiagnosticOperationTestData.State(fixture);
        _ = state.ResetNeurons(
            coordinates,
            NeuronResetOperationTestData.ActionIdentity,
            NeuronResetOperationTestData.PolicyIdentity,
            new NeuronResetMaterialProvider(
                fixture.Configuration,
                fixture.InitializationRecord,
                StrictNormalMathProviderAdmission.AssessExecutionEnvironment()
            )
        );
        EducationalTrainingSnapshot original = state.Snapshot;
        TrainingStateCheckpointFixture checkpoint = TrainingStateCheckpointTestData.Capture(state);
        EducationalTrainingStateArtifact substituted = Substitute(checkpoint.Artifact, member);

        // When: Whole-state load authenticates the outer member binding before decoding.
        EngineStateException error = Assert.Throws<EngineStateException>(() =>
            RegisteredTrainingStateOperations.LoadState(
                TrainingStateCheckpointTestData.LoadRequest(
                    state,
                    checkpoint.ParameterBytes,
                    checkpoint.OptimizerPayloads,
                    substituted
                )
            )
        );

        // Then: No cross-checkpoint mixture is adopted.
        Assert.Contains("composite SHA-256", error.Message, StringComparison.Ordinal);
        Assert.Same(original, state.Snapshot);
    }

    private static EducationalTrainingStateArtifact Substitute(EducationalTrainingStateArtifact source, string member)
    {
        EngineStateArtifact parameters = source.ParameterArtifact;
        PayloadIdentity optimizer = source.OptimizerDescriptor;
        NeuronResetEvent resetEvent = Assert.IsType<NeuronResetEvent>(source.LastResetEvent);
        byte[] eventPayload = source.LastResetEventPayload.ToArray();
        string eventSha256 = source.LastResetEventSha256!;
        if (member == "parameter")
        {
            parameters = parameters with { ByteCount = checked(parameters.ByteCount + 1) };
        }
        else if (member == "optimizer")
        {
            optimizer = new PayloadIdentity(optimizer.ByteCount, DifferentSha256(optimizer.Sha256));
        }
        else if (member == "event")
        {
            resetEvent = SubstituteAction(resetEvent);
            eventPayload = NeuronResetEventCodec.Encode(resetEvent);
            eventSha256 = NeuronResetEventCodec.Hash(eventPayload);
        }
        else
        {
            throw new ArgumentOutOfRangeException(nameof(member));
        }

        return new EducationalTrainingStateArtifact(
            parameters,
            optimizer,
            source.InitializationRecord,
            resetEvent,
            eventPayload,
            eventSha256,
            source.CompositeSha256
        );
    }

    private static NeuronResetEvent SubstituteAction(NeuronResetEvent source)
    {
        return new NeuronResetEvent(
            DifferentSha256(source.ActionIdentitySha256),
            source.InitializationEventIdentitySha256,
            source.PolicyIdentitySha256,
            source.ParameterSeed,
            source.OptimizerVariant,
            source.SelectedSlices,
            source.PreParameterGenerationId,
            source.PostParameterGenerationId,
            source.PreNeuronResetGenerationLedgerSha256,
            source.PostNeuronResetGenerationLedgerSha256
        );
    }

    private static string DifferentSha256(string source)
    {
        return source == new string('0', 64) ? new string('1', 64) : new string('0', 64);
    }
}
