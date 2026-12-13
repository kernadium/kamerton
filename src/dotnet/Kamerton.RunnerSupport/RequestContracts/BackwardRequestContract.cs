using System;
using System.Collections.Generic;
using Kamerton.Contracts.Configuration;
using Kamerton.Contracts.V1;

namespace Kamerton.RunnerSupport.RequestContracts;

/// <summary>
/// Closed backward roles: ordinary inputs or retained cache authority, with the same explicit loss and outputs.
/// </summary>
internal sealed class BackwardRequestContract
{
    private BackwardRequestContract(AdmittedConfiguration configuration, bool captureDiagnostics, bool fromCache)
    {
        Configuration = configuration;
        CaptureDiagnostics = captureDiagnostics;
        FromCache = fromCache;
    }

    internal AdmittedConfiguration Configuration { get; }
    internal bool CaptureDiagnostics { get; }
    internal bool FromCache { get; }

    internal static BackwardRequestContract Admit(EngineRequest request)
    {
        bool fromCache = request.Verb switch
        {
            "backward" => false,
            "backward-from-cache" => true,
            _ => throw new ArgumentException("The request is not an ordinary backward operation."),
        };
        AdmittedConfiguration configuration = ForwardRequestContract.AdmitConfiguration(request);
        if (configuration.WorkloadConfiguration?.LossIdentity is null)
        {
            throw new ArgumentException("Backward requires a nonnull workload and loss identity.");
        }

        bool diagnostics = RequireInputs(request, fromCache);
        HashSet<string> outputs = [with(StringComparer.Ordinal)];
        foreach (OutputDeclaration output in request.ExpectedOutputs)
        {
            ForwardRequestContract.RequireTensorPack(output.ContractId, output.MediaType);
            if (!outputs.Add(output.Name))
            {
                throw new ArgumentException("Backward has duplicate output roles.");
            }
        }

        return
            outputs.Remove("diagnostic_capture") == diagnostics
            && outputs.SetEquals(["backward_output", "gradient_snapshot"])
            ? new BackwardRequestContract(configuration, diagnostics, fromCache)
            : throw new ArgumentException(
                "Backward requires backward_output and gradient_snapshot, with capture exactly when selected."
            );
    }

    private static bool RequireInputs(EngineRequest request, bool fromCache)
    {
        HashSet<string> required = fromCache
            ? new(["activation_cache", "activation_cache_report", "parameters", "target"], StringComparer.Ordinal)
            : new(["input", "parameters", "target"], StringComparer.Ordinal);
        HashSet<string> inputs = [with(StringComparer.Ordinal)];
        foreach (ArtifactReference input in request.Inputs)
        {
            bool stateAuthority = !fromCache && input.Name is "parameter_state_report" or "last_reset_event";
            if (
                !inputs.Add(input.Name)
                || (!required.Contains(input.Name) && input.Name != "diagnostic_capture_selection" && !stateAuthority)
            )
            {
                throw new ArgumentException("Backward has an unknown or duplicate input role for its declared verb.");
            }

            if (
                input.Name
                is "activation_cache_report"
                    or "diagnostic_capture_selection"
                    or "parameter_state_report"
                    or "last_reset_event"
            )
            {
                RequireJson(input);
            }
            else
            {
                ForwardRequestContract.RequireTensorPack(input.ContractId, input.MediaType);
            }
        }

        bool diagnostics = inputs.Remove("diagnostic_capture_selection");
        bool stateReport = inputs.Remove("parameter_state_report");
        bool orphanReset = inputs.Remove("last_reset_event") && !stateReport;
        if (orphanReset)
        {
            throw new ArgumentException("last_reset_event requires its parameter state producer report.");
        }

        bool complete = inputs.SetEquals(required);
        return complete
            ? diagnostics
            : throw new ArgumentException("Backward is missing a required input role for its declared verb.");
    }

    private static void RequireJson(ArtifactReference artifact)
    {
        if (artifact.ContractId != ProtocolConstants.ContractId || artifact.MediaType != "application/json")
        {
            throw new ArgumentException("Producer reports and diagnostic selections require engine-protocol JSON.");
        }
    }
}
