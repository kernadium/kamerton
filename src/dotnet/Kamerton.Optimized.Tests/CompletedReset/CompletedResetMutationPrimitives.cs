using System;
using Kamerton.Contracts.V1.Configuration;

namespace Kamerton.Optimized.Tests.CompletedReset;

internal static class CompletedResetMutationPrimitives
{
    internal static int FindParameter(ParameterShapePlan plan, GraphParameterRole role, int blockNumber = 0)
    {
        for (int index = 0; index < plan.Count; index++)
        {
            if (plan[index].GraphRole == role && plan[index].BlockOrdinal == blockNumber)
            {
                return index;
            }
        }

        throw new InvalidOperationException("Reset mutation fixture has no matching parameter.");
    }
}
