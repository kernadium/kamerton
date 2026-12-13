using Kamerton.Contracts.Configuration;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.RandomNumberGeneration;

namespace Kamerton.Optimized.Engine.Parameter;

/// <summary>Resolves the frozen H_FANIN and down-only D1 scale for one dotnet_optimized matrix.</summary>
internal static class ParameterInitializationScale
{
    internal static float GetEffectiveScale(ModelConfiguration modelConfiguration, ParameterShapeDescriptor descriptor)
    {
        ParameterInitializationScaleInputs inputs = ParameterInitializationAddress.ResolveScaleInputs(
            modelConfiguration,
            descriptor
        );
        return ParameterInitializationScaleArithmetic.GetEffectiveScale(
            inputs.FanInWidth,
            inputs.DownProjectionBlockCount
        );
    }
}
