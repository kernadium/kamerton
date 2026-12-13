using Kamerton.Contracts.V1.Configuration;
using Kamerton.Educational.Optimizer.AdamW;

namespace Kamerton.Educational.Tests.Optimizer.AdamW;

/// <summary>
/// Exercises the configured production law with typed KAT inputs, never a second numerical implementation.
/// </summary>
internal static class AdamWTestUpdate
{
    internal static AdamWElementUpdate Apply(
        OptimizerConfiguration configuration,
        ParameterShapeDescriptor descriptor,
        AdamWElement element,
        BiasCorrection correction
    )
    {
        AdamWUpdateLaw law = new(configuration);
        return law.Update(element, correction, law.DecayMultiplierFor(descriptor));
    }
}
