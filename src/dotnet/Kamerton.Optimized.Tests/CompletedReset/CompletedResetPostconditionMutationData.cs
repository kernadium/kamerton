using System;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.Diagnostics;
using static Kamerton.Optimized.Tests.CompletedReset.CompletedResetMutationPrimitives;
using static Kamerton.TestSupport.CompletedReset.CompletedResetTestMutations;

namespace Kamerton.Optimized.Tests.CompletedReset;

internal static class CompletedResetPostconditionMutationData
{
    internal static CompletedResetValidationRequest CreateRequest(string mutation)
    {
        bool q8 = mutation.StartsWith("q8_", StringComparison.Ordinal);
        CompletedResetValidationRequest valid = CompletedResetValidationTestContext.Create(useHybridQ8: q8).Request;
        CompletedResetStateSnapshot after = valid.After.CaptureAuthenticated();
        ParameterShapePlan plan = ParameterShapePlan.Create(valid.Configuration.ModelConfiguration);
        CompletedResetStateSnapshot mutated = mutation switch
        {
            "unselected_parameter" => MutateParameter(plan, after, selected: false),
            "selected_parameter" => MutateParameter(plan, after, selected: true),
            "binary_selected_first" => MutateBinaryMoment(plan, after, first: true, selected: true),
            "binary_unselected_second" => MutateBinaryMoment(plan, after, first: false, selected: false),
            "q8_selected_first_code" => MutateQ8Code(plan, after),
            "q8_unselected_second_scale" => MutateQ8Scale(plan, after),
            "cohort_selected_first" => MutateCohort(after, first: true, selected: true),
            "cohort_unselected_second" => MutateCohort(after, first: false, selected: false),
            _ => throw new ArgumentOutOfRangeException(nameof(mutation)),
        };
        return valid with { After = new FixedCompletedResetSnapshotSource(mutated) };
    }

    private static CompletedResetStateSnapshot MutateParameter(
        ParameterShapePlan plan,
        CompletedResetStateSnapshot after,
        bool selected
    )
    {
        int parameterIndex = FindParameter(plan, GraphParameterRole.BlockUpProjectionWeight);
        CompletedResetParameterSnapshot parameter = after.Parameters[parameterIndex];
        int[] bits = Copy(parameter.Parameter.Bits);
        int index = selected ? 0 : checked((int)plan[parameterIndex].Shape[1]);
        bits[index] = AlternateUnitInterval(bits[index]);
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
        CompletedResetStateSnapshot after,
        bool first,
        bool selected
    )
    {
        int parameterIndex = FindParameter(plan, GraphParameterRole.BlockUpProjectionWeight);
        CompletedResetParameterSnapshot parameter = after.Parameters[parameterIndex];
        CompletedResetMomentSnapshot source = first ? parameter.FirstMoment : parameter.SecondMoment;
        int[] bits = Copy(source.Binary32!.Bits);
        int index = selected ? 0 : checked((int)plan[parameterIndex].Shape[1]);
        bits[index] = selected ? BitConverter.SingleToInt32Bits(0.5F) : AlternateUnitInterval(bits[index]);
        return ReplaceMoment(after, parameterIndex, parameter, source with { Binary32 = Binary32(bits) }, first);
    }

    private static CompletedResetStateSnapshot MutateQ8Code(ParameterShapePlan plan, CompletedResetStateSnapshot after)
    {
        int parameterIndex = FindParameter(plan, GraphParameterRole.BlockUpProjectionWeight);
        CompletedResetParameterSnapshot parameter = after.Parameters[parameterIndex];
        CompletedResetMomentSnapshot source = parameter.FirstMoment;
        byte[] codes = Copy(source.Codes!.Bytes);
        codes[0] ^= 1;
        CompletedResetMomentSnapshot moment = source with { Codes = Bytes(codes) };
        return ReplaceMoment(after, parameterIndex, parameter, moment, first: true);
    }

    private static CompletedResetStateSnapshot MutateQ8Scale(ParameterShapePlan plan, CompletedResetStateSnapshot after)
    {
        int parameterIndex = FindParameter(plan, GraphParameterRole.BlockUpProjectionWeight);
        CompletedResetParameterSnapshot parameter = after.Parameters[parameterIndex];
        CompletedResetMomentSnapshot source = parameter.SecondMoment;
        int[] scales = Copy(source.Scales!.Bits);
        scales[1] = AlternateUnitInterval(scales[1]);
        CompletedResetMomentSnapshot moment = source with { Scales = Binary32(scales) };
        return ReplaceMoment(after, parameterIndex, parameter, moment, first: false);
    }

    private static CompletedResetStateSnapshot MutateCohort(
        CompletedResetStateSnapshot after,
        bool first,
        bool selected
    )
    {
        int index = selected ? checked((int)after.LastResetEvent!.SelectedSlices[0].UpdateCohortOrdinal) : 0;
        CompletedResetBinary32Payload source = first ? after.Cohorts.FirstBetaProduct : after.Cohorts.SecondBetaProduct;
        int[] bits = Copy(source.Bits);
        bits[index] = AlternateUnitInterval(bits[index]);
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
