using System;
using System.Text.Json;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Educational.Optimizer;
using Kamerton.RunnerSupport;

namespace Kamerton.Educational.Runner.Optimizer;

/// <summary>Authenticates only the supplied frozen mask, with native ordinal and cohort admission.</summary>
internal static class OptimizerFreezeSelection
{
    internal static string[] Read(string requestPath, ArtifactReference artifact, ModelConfiguration model)
    {
        byte[] payload = ArtifactPath.ReadAuthenticatedMetadata(requestPath, artifact);
        return Read(payload, model);
    }

    internal static string[] Read(byte[] payload, ModelConfiguration model)
    {
        using JsonDocument document = JsonDocument.Parse(RequestSelectionJson.CanonicalBytes(payload));
        string[] values = RunnerRequestMechanics.ReadFrozenCohortOrdinals(document.RootElement);
        try
        {
            _ = FreezeSelection.Create(OptimizerCohortLayout.Create(ParameterShapePlan.Create(model)), values);
        }
        catch (OptimizerException error)
        {
            throw new ArgumentException("Freeze selection is invalid for the admitted parameter plan.", error);
        }

        return values;
    }
}
