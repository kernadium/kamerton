using System;
using Kamerton.Contracts.V1.Configuration;

namespace Kamerton.Optimized.Engine.Parameter;

/// <summary>Constant-work checked LOWER BOUND, not transitive managed-heap accounting.</summary>
internal static class ParameterMaterializationBudget
{
    internal static ulong KnownInitializationBytes(ModelConfiguration model)
    {
        ulong scalars = KnownParameterScalars(model);
        ParameterShapePlan plan = ParameterShapePlan.Create(model);
        ulong primary = checked(scalars * sizeof(float));
        // Before cloning starts, the complete source candidate list owns its
        // payload, backing slots and each candidate's two reference fields.
        // Do not assume that caller locals stay GC-live throughout registry
        // construction, or sum metadata from different lifecycle peaks.
        ulong sourceSlots = checked((ulong)plan.Count * 3 * (ulong)IntPtr.Size);
        ulong sourcePeak = checked(primary + sourceSlots);
        // CaptureCandidates keeps every original until the final candidate is
        // fetched. Prior clones therefore coexist with that full source. Omit
        // the largest possible final clone: no GC/liveness assumption is needed
        // for a complete two-generation overlap at the very last allocation.
        ulong largest = 0;
        int terminal = checked(1 + (ParameterShapePlan.DescriptorsPerBlock * model.BlockCount));
        int[] prototypes = [0, 1, 2, 3, 4, terminal, terminal + 1];
        foreach (int index in prototypes)
        {
            largest = Math.Max(largest, checked(plan[index].Shape.ElementCount * sizeof(float)));
        }
        if (model.OutputBias)
        {
            largest = Math.Max(largest, checked(plan[terminal + 2].Shape.ElementCount * sizeof(float)));
        }
        ulong clonePeak = checked(primary + (primary - largest));
        return Math.Max(sourcePeak, clonePeak);
    }

    internal static ulong KnownParameterScalars(ModelConfiguration model)
    {
        ParameterShapePlan plan = ParameterShapePlan.Create(model);
        ulong blocks = checked((ulong)model.BlockCount);
        ulong scalars = checked(
            plan[0].Shape.ElementCount
            + (
                blocks
                * (
                    plan[1].Shape.ElementCount
                    + plan[2].Shape.ElementCount
                    + plan[3].Shape.ElementCount
                    + plan[4].Shape.ElementCount
                )
            )
        );
        int terminal = checked(1 + (ParameterShapePlan.DescriptorsPerBlock * model.BlockCount));
        scalars = checked(
            scalars
            + plan[terminal].Shape.ElementCount
            + plan[terminal + 1].Shape.ElementCount
            + (model.OutputBias ? plan[terminal + 2].Shape.ElementCount : 0)
        );
        return scalars;
    }

    internal static void RequireInitialization(ModelConfiguration model, MaterializationLimit? limit)
    {
        if (limit is null)
        {
            return;
        }
        ulong required = KnownInitializationBytes(model);
        RequireKnownBytes(required, limit, "Parameter");
    }

    internal static void RequireKnownBytes(ulong required, MaterializationLimit? limit, string role)
    {
        if (limit is not null && required > limit.ByteCount)
        {
            throw new MaterializationCapacityException(
                role
                    + " materialization known-byte lower bound "
                    + required
                    + " exceeds limit "
                    + limit.ByteCount
                    + " from "
                    + limit.Source
                    + "."
            );
        }
    }

    internal static void RequirePrediction(ModelConfiguration model, int computeWidth, MaterializationLimit? limit)
    {
        if (limit is null)
        {
            return;
        }
        RequireKnownBytes(KnownPredictionBytes(model, computeWidth), limit, "Resident prediction");
    }

    internal static ulong KnownPredictionBytes(ModelConfiguration model, int computeWidth)
    {
        // FP32 compute aliases its masters; BF16 owns a distinct materialized
        // copy. Dictionary entry key/value references are known slots only.
        ulong scalars = KnownParameterScalars(model);
        ulong copies = checked(scalars * (ulong)(sizeof(float) + computeWidth));
        ulong references = checked((ulong)ParameterShapePlan.Create(model).Count * 2 * (ulong)IntPtr.Size);
        return checked(copies + references);
    }
}
