using System;
using Kamerton.Contracts.V1.OptimizerArtifacts;

namespace Kamerton.OptimizerSupport.Reset;

/// <summary>
/// Authenticates one complete optimizer-derived reset-material request: the checks that are the same
/// in every engine, then the engine's own walk over the request's selections (TMaterial).
/// </summary>
/// <typeparam name="TPlan">The engine's parameter-shape plan.</typeparam>
/// <typeparam name="TLayout">The engine's admitted update-cohort layout.</typeparam>
/// <typeparam name="TMaterial">The engine's own reset-material rules.</typeparam>
internal static class NeuronResetMaterialRequestAuthentication<TPlan, TLayout, TMaterial>
    where TPlan : class
    where TLayout : class, IOptimizerEngineCohortLayout<TPlan, TLayout>
    where TMaterial : INeuronResetEngineMaterial<TPlan, TLayout>
{
    /// <summary>Authenticates one complete optimizer-derived reset-material request.</summary>
    internal static void Authenticate(
        TPlan parameterPlan,
        OptimizerParameterGenerationId currentParameterGenerationId,
        NeuronResetMaterialRequest request
    )
    {
        ArgumentNullException.ThrowIfNull(parameterPlan);
        ArgumentNullException.ThrowIfNull(currentParameterGenerationId);
        ArgumentNullException.ThrowIfNull(request);
        NeuronResetMaterialRequestAuthorityAuthentication.AuthenticateScalars(currentParameterGenerationId, request);
        if (request.Selections.Count == 0)
        {
            throw new OptimizerException("Reset selections must be nonempty.");
        }

        TMaterial.AuthenticateSelections(TLayout.Create(parameterPlan), request.Selections);
    }
}
