using System;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.Diagnostics;
using Kamerton.Diagnostics.CompletedReset;
using Kamerton.Educational.Runner.CompletedReset;
using Kamerton.Educational.Runner.Neurons;
using Kamerton.Educational.Runner.Strict;
using Kamerton.Educational.Runner.Training;
using Kamerton.Educational.Tests.Diagnostic;
using Kamerton.Educational.Tests.Neurons.ResetOperations;
using static Kamerton.Educational.Tests.CompletedReset.CompletedResetMutationPrimitives;
using static Kamerton.TestSupport.CompletedReset.CompletedResetTestMutations;

namespace Kamerton.Educational.Tests.CompletedReset;

internal static class CompletedResetMutationTestData
{
    internal static CompletedResetValidationRequest CreateRequest(string mutation)
    {
        bool q8 = mutation.StartsWith("q8_", StringComparison.Ordinal);
        NeuronCoordinate[] coordinates = q8
            ? [new NeuronCoordinate(0, 0), new NeuronCoordinate(0, 5)]
            : [new NeuronCoordinate(0, 1)];
        NeuronResetOperationFixture fixture = NeuronResetOperationTestData.Create(
            q8 ? OptimizerVariant.HybridBlockwiseAdamW8Bit : OptimizerVariant.AdamW32,
            modelDim: q8 ? 64 : 2,
            intermediateDim: q8 ? 64 : 3,
            coordinates,
            seedPriorFirstGeneration: false,
            seedOffEncoderImageQ8Block: q8
        );
        EducationalTrainingState state = DiagnosticOperationTestData.State(fixture);
        EducationalTrainingSnapshot before = state.Snapshot;
        EducationalTrainingSnapshot after = state.ResetNeurons(
            coordinates,
            NeuronResetOperationTestData.ActionIdentity,
            NeuronResetOperationTestData.PolicyIdentity,
            new NeuronResetMaterialProvider(
                fixture.Configuration,
                fixture.InitializationRecord,
                StrictNormalMathProviderAdmission.AssessExecutionEnvironment()
            )
        );
        CompletedResetValidationRequest valid = EducationalCompletedResetValidation.CreateRequest(
            fixture.Configuration,
            DiagnosticOperationTestData.Plan(fixture, coordinates),
            NeuronResetOperationTestData.ActionIdentity,
            before,
            after
        );
        if (mutation == "valid")
        {
            return valid;
        }

        if (mutation == "event_action_identity")
        {
            return valid with { ExpectedActionIdentitySha256 = AlternateSha256(valid.ExpectedActionIdentitySha256) };
        }

        if (mutation == "q8_replay")
        {
            return valid with { Q8Replay = new MissingCompletedResetQ8Replay() };
        }

        CompletedResetStateSnapshot pre = valid.Before.CaptureAuthenticated();
        CompletedResetStateSnapshot post = valid.After.CaptureAuthenticated();
        CompletedResetStateSnapshot mutated = Mutate(fixture.Plan, pre, post, mutation);
        return valid with { After = new FixedCompletedResetMutationSnapshotSource(mutated) };
    }

    private static CompletedResetStateSnapshot Mutate(
        ParameterShapePlan plan,
        CompletedResetStateSnapshot before,
        CompletedResetStateSnapshot after,
        string mutation
    )
    {
        return mutation switch
        {
            "untouched_parameter" => MutateUntouchedParameter(plan, after),
            "selected_parameter_material" => MutateSelectedParameter(plan, after),
            var value when value.StartsWith("binary_", StringComparison.Ordinal) => MutateBinaryMoment(
                plan,
                before,
                after,
                value
            ),
            var value when value.StartsWith("q8_", StringComparison.Ordinal) => MutateQ8Moment(plan, after, value),
            var value when value.StartsWith("cohort_", StringComparison.Ordinal) || value == "update_count" =>
                MutateCohorts(before, after, value),
            _ => throw new ArgumentOutOfRangeException(nameof(mutation)),
        };
    }

    private static CompletedResetStateSnapshot MutateSelectedParameter(
        ParameterShapePlan plan,
        CompletedResetStateSnapshot after
    )
    {
        int parameterIndex = FindParameter(plan, GraphParameterRole.BlockUpProjectionWeight);
        CompletedResetParameterSnapshot parameter = after.Parameters[parameterIndex];
        int[] bits = Copy(parameter.Parameter.Bits);
        int selectedIndex = checked((int)plan[parameterIndex].Shape[1]);
        bits[selectedIndex] = AlternateUnitInterval(bits[selectedIndex]);
        CompletedResetParameterSnapshot replacement = new(
            parameter.CanonicalName,
            Copy(parameter.Dimensions),
            Binary32(bits),
            parameter.FirstMoment,
            parameter.SecondMoment
        );
        return ReplaceParameter(after, parameterIndex, replacement);
    }

    private static CompletedResetStateSnapshot MutateUntouchedParameter(
        ParameterShapePlan plan,
        CompletedResetStateSnapshot after
    )
    {
        int parameterIndex = FindParameter(plan, GraphParameterRole.BlockUpProjectionWeight);
        CompletedResetParameterSnapshot parameter = after.Parameters[parameterIndex];
        int[] bits = Copy(parameter.Parameter.Bits);
        bits[0] ^= 1;
        CompletedResetParameterSnapshot replacement = new(
            parameter.CanonicalName,
            Copy(parameter.Dimensions),
            Binary32(bits),
            parameter.FirstMoment,
            parameter.SecondMoment
        );
        return ReplaceParameter(after, parameterIndex, replacement);
    }

    private static CompletedResetStateSnapshot MutateBinaryMoment(
        ParameterShapePlan plan,
        CompletedResetStateSnapshot before,
        CompletedResetStateSnapshot after,
        string mutation
    )
    {
        int parameterIndex = FindParameter(plan, GraphParameterRole.BlockUpProjectionWeight);
        CompletedResetParameterSnapshot pre = before.Parameters[parameterIndex];
        CompletedResetParameterSnapshot post = after.Parameters[parameterIndex];
        bool first = mutation.EndsWith("first", StringComparison.Ordinal);
        bool selected =
            mutation.Contains("selected_", StringComparison.Ordinal)
            && !mutation.Contains("untouched", StringComparison.Ordinal);
        CompletedResetMomentSnapshot source = first ? post.FirstMoment : post.SecondMoment;
        CompletedResetMomentSnapshot prior = first ? pre.FirstMoment : pre.SecondMoment;
        int[] bits = Copy(source.Binary32!.Bits);
        int elementIndex = selected ? checked((int)plan[parameterIndex].Shape[1]) : 0;
        bits[elementIndex] = selected ? prior.Binary32!.Bits[elementIndex] : AlternateUnitInterval(bits[elementIndex]);
        CompletedResetMomentSnapshot moment = source with { Binary32 = Binary32(bits) };
        return ReplaceMoment(after, parameterIndex, post, moment, first);
    }

    private static CompletedResetStateSnapshot MutateQ8Moment(
        ParameterShapePlan plan,
        CompletedResetStateSnapshot after,
        string mutation
    )
    {
        int parameterIndex = FindParameter(plan, GraphParameterRole.BlockUpProjectionWeight);
        CompletedResetParameterSnapshot parameter = after.Parameters[parameterIndex];
        bool first = mutation.Contains("first", StringComparison.Ordinal);
        bool selected =
            mutation.Contains("selected_", StringComparison.Ordinal)
            && !mutation.Contains("untouched", StringComparison.Ordinal);
        CompletedResetMomentSnapshot source = first ? parameter.FirstMoment : parameter.SecondMoment;
        CompletedResetMomentSnapshot moment = mutation.EndsWith("code", StringComparison.Ordinal)
            ? MutateQ8Code(source, selected ? 0 : 512)
            : MutateQ8Scale(source, selected ? 0 : 2);
        return ReplaceMoment(after, parameterIndex, parameter, moment, first);
    }

    private static CompletedResetMomentSnapshot MutateQ8Code(CompletedResetMomentSnapshot source, int index)
    {
        byte[] codes = Copy(source.Codes!.Bytes);
        codes[index] ^= 1;
        return source with
        {
            Codes = new CompletedResetBytePayload(codes, CompletedResetValidationPrimitives.HashBytes(codes)),
        };
    }

    private static CompletedResetMomentSnapshot MutateQ8Scale(CompletedResetMomentSnapshot source, int index)
    {
        int[] scales = Copy(source.Scales!.Bits);
        scales[index] = AlternateUnitInterval(scales[index]);
        return source with { Scales = Binary32(scales) };
    }

    private static CompletedResetStateSnapshot MutateCohorts(
        CompletedResetStateSnapshot before,
        CompletedResetStateSnapshot after,
        string mutation
    )
    {
        if (mutation == "update_count")
        {
            return ReplaceCohorts(after, after.Cohorts with { UpdateCount = checked(after.Cohorts.UpdateCount + 1) });
        }

        bool first = mutation.EndsWith("first", StringComparison.Ordinal);
        bool selected =
            mutation.Contains("selected_", StringComparison.Ordinal)
            && !mutation.Contains("untouched", StringComparison.Ordinal);
        int index = selected ? checked((int)after.LastResetEvent!.SelectedSlices[0].UpdateCohortOrdinal) : 0;
        CompletedResetBinary32Payload source = first ? after.Cohorts.FirstBetaProduct : after.Cohorts.SecondBetaProduct;
        CompletedResetBinary32Payload prior = first
            ? before.Cohorts.FirstBetaProduct
            : before.Cohorts.SecondBetaProduct;
        int[] bits = Copy(source.Bits);
        bits[index] = selected ? prior.Bits[index] : AlternateUnitInterval(bits[index]);
        CompletedResetCohortSnapshot cohorts = first
            ? after.Cohorts with
            {
                FirstBetaProduct = Binary32(bits),
            }
            : after.Cohorts with
            {
                SecondBetaProduct = Binary32(bits),
            };
        return ReplaceCohorts(after, cohorts);
    }
}

internal static class CompletedResetMutationPrimitives
{
    internal static int FindParameter(ParameterShapePlan plan, GraphParameterRole role)
    {
        for (int index = 0; index < plan.Count; index++)
        {
            if (plan[index].GraphRole == role && plan[index].BlockOrdinal == 0)
            {
                return index;
            }
        }

        throw new InvalidOperationException("Reset mutation fixture has no matching parameter.");
    }
}

internal sealed class MissingCompletedResetQ8Replay : ICompletedResetQ8Replay
{
    public CompletedResetMomentSnapshot Replay(CompletedResetQ8ReplayRequest request)
    {
        ArgumentNullException.ThrowIfNull(request);
        return null!;
    }
}

internal sealed class FixedCompletedResetMutationSnapshotSource(CompletedResetStateSnapshot snapshot)
    : IReadOnlyCompletedResetSnapshotSource
{
    public CompletedResetStateSnapshot CaptureAuthenticated()
    {
        return snapshot;
    }
}
