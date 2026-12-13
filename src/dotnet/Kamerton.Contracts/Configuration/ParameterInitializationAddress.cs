using System;
using Kamerton.Contracts.V1.Configuration;

namespace Kamerton.Contracts.Configuration;

/// <summary>Validated fan-in width and optional depth block count for one random matrix.</summary>
internal readonly record struct ParameterInitializationScaleInputs(int FanInWidth, int? DownProjectionBlockCount);

internal static class ParameterInitializationAddress
{
    internal static ulong GetRandomMatrixOrdinal(
        ModelConfiguration modelConfiguration,
        ParameterShapeDescriptor descriptor
    )
    {
        ArgumentNullException.ThrowIfNull(modelConfiguration);
        ArgumentNullException.ThrowIfNull(descriptor);
        ParameterShapePlan plan = ParameterShapePlan.Create(modelConfiguration);
        return checked((ulong)plan.GetMatrixIndex(descriptor));
    }

    internal static ParameterInitializationScaleInputs ResolveScaleInputs(
        ModelConfiguration modelConfiguration,
        ParameterShapeDescriptor descriptor
    )
    {
        _ = GetRandomMatrixOrdinal(modelConfiguration, descriptor);
        int fanIn = GetFanInWidth(modelConfiguration, descriptor);
        int? blockCount =
            descriptor.GraphRole == GraphParameterRole.BlockDownProjectionWeight ? modelConfiguration.BlockCount : null;
        return new ParameterInitializationScaleInputs(fanIn, blockCount);
    }

    private static int GetFanInWidth(ModelConfiguration modelConfiguration, ParameterShapeDescriptor descriptor)
    {
        ArgumentNullException.ThrowIfNull(modelConfiguration);
        ArgumentNullException.ThrowIfNull(descriptor);
        return descriptor.GraphRole switch
        {
            GraphParameterRole.InputProjectionWeight => modelConfiguration.InputWidth,
            GraphParameterRole.BlockUpProjectionWeight
            or GraphParameterRole.BlockGateProjectionWeight
            or GraphParameterRole.OutputProjectionWeight => modelConfiguration.ModelWidth,
            GraphParameterRole.BlockDownProjectionWeight => modelConfiguration.IntermediateWidth,
            _ => throw new ModelConfigurationException(
                "Parameter descriptor has no PRNG-001 H_FANIN scale.",
                nameof(descriptor)
            ),
        };
    }
}
