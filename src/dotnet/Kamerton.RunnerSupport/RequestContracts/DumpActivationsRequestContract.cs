using System;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Configuration;

namespace Kamerton.RunnerSupport.RequestContracts;

/// <summary>Admits the closed PROTOCOL-001 dump-activations request roles and artifact identities.</summary>
internal static class DumpActivationsRequestContract
{
    internal static void RequireEnvelope(EngineRequest request, WorkloadConfiguration? workload)
    {
        if (workload is not null || request.Inputs.Count != 2 || request.ExpectedOutputs.Count != 1)
        {
            throw new ArgumentException(
                "dump-activations requires a null workload, cache and original forward report inputs, "
                    + "and one cache output."
            );
        }

        ArtifactReference? cache = null;
        ArtifactReference? report = null;
        foreach (ArtifactReference input in request.Inputs)
        {
            if (input.Name == "activation_cache" && cache is null)
            {
                ForwardRequestContract.RequireTensorPack(input.ContractId, input.MediaType);
                cache = input;
            }
            else if (input.Name == "activation_cache_report" && report is null)
            {
                RequireReportJsonIdentity(input);
                report = input;
            }
            else
            {
                throw new ArgumentException("dump-activations has an unknown or duplicate input role.");
            }
        }

        OutputDeclaration output = request.ExpectedOutputs[0];
        if (output.Name != "activation_cache")
        {
            throw new ArgumentException("dump-activations requires one activation_cache output.");
        }

        ForwardRequestContract.RequireTensorPack(output.ContractId, output.MediaType);
    }

    private static void RequireReportJsonIdentity(ArtifactReference artifact)
    {
        if (artifact.ContractId != ProtocolConstants.ContractId || artifact.MediaType != "application/json")
        {
            throw new ArgumentException("dump-activations activation_cache_report requires engine-protocol JSON.");
        }
    }
}
