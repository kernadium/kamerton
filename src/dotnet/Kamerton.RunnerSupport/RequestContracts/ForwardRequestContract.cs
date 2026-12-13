using System;
using System.Collections.Generic;
using System.Text;
using System.Text.Json;
using Kamerton.Contracts.Configuration;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Configuration;

namespace Kamerton.RunnerSupport.RequestContracts;

/// <summary>Admits the PROTOCOL-001 forward roles and the complete NAMESPACE-001 configuration.</summary>
internal sealed class ForwardRequestContract
{
    internal const string TensorPackContract = "kamerton:tensorpack:1.0";
    internal const string TensorPackMediaType = "application/vnd.kamerton.tensorpack.v1";

    private ForwardRequestContract(AdmittedConfiguration configuration, bool exportCache)
    {
        Configuration = configuration;
        ExportCache = exportCache;
    }

    internal AdmittedConfiguration Configuration { get; }
    internal bool ExportCache { get; }

    internal static ForwardRequestContract Admit(EngineRequest request)
    {
        AdmittedConfiguration configuration = AdmitConfiguration(request);
        WorkloadConfiguration workload = configuration.WorkloadConfiguration
            ?? throw new ArgumentException("forward requires a nonnull workload_configuration.");
        if (ForwardSequenceContract.IsSequence(request))
        {
            ForwardSequenceContract.RequireEnvelope(request);
            if (
                request.Verb != "forward"
                || configuration.OptimizerConfiguration is not null
                || workload.LossIdentity is not null
            )
            {
                throw new ArgumentException("forward sequence requires weights only and one final output.");
            }
            return new ForwardRequestContract(configuration, exportCache: false);
        }
        HashSet<string> outputs = RequireOutputs(request);
        bool loss = outputs.Contains("loss");
        if ((workload.LossIdentity is not null) != loss)
        {
            throw new ArgumentException("forward requires a nonnull loss identity exactly when loss is declared.");
        }

        RequireInputs(request, loss);
        return new ForwardRequestContract(configuration, outputs.Contains("activation_cache"));
    }

    internal static AdmittedConfiguration AdmitConfiguration(EngineRequest request)
    {
        byte[] bytes = ProtocolJson.Canonicalize(Encoding.UTF8.GetBytes(request.Configuration.GetRawText()));
        AdmittedConfiguration configuration = AdmittedConfiguration.Admit(
            bytes,
            bytes.Length,
            ConfigurationCodec.ComputeSha256(bytes)
        );
        byte[] configuredExecution = ProtocolJson.Canonicalize(
            Encoding.UTF8.GetBytes(request.Configuration.GetProperty("execution_configuration").GetRawText())
        );
        byte[] requestedExecution = ProtocolJson.Canonicalize(
            JsonSerializer.SerializeToUtf8Bytes(request.RequestedExecution)
        );
        return configuredExecution.AsSpan().SequenceEqual(requestedExecution)
            ? configuration
            : throw new ArgumentException("The complete configured and requested execution identities must agree.");
    }

    private static HashSet<string> RequireOutputs(EngineRequest request)
    {
        HashSet<string> outputs = [with(StringComparer.Ordinal)];
        foreach (OutputDeclaration output in request.ExpectedOutputs)
        {
            RequireTensorPack(output.ContractId, output.MediaType);
            if (output.Name is not ("output" or "loss" or "activation_cache") || !outputs.Add(output.Name))
            {
                throw new ArgumentException(
                    "forward declares output and independently optional loss and activation_cache only."
                );
            }
        }

        return outputs.Contains("output") ? outputs : throw new ArgumentException("forward requires output.");
    }

    private static void RequireInputs(EngineRequest request, bool loss)
    {
        HashSet<string> inputs = [with(StringComparer.Ordinal)];
        foreach (ArtifactReference input in request.Inputs)
        {
            if (input.Name is "parameter_state_report" or "last_reset_event")
            {
                RequireJsonIdentity(input);
            }
            else
            {
                RequireTensorPack(input.ContractId, input.MediaType);
            }

            if (
                input.Name
                    is not ("input" or "parameters" or "target" or "parameter_state_report" or "last_reset_event")
                || !inputs.Add(input.Name)
            )
            {
                throw new ArgumentException(
                    "forward admits exactly input, parameters, and target when loss is declared."
                );
            }
        }

        if (!inputs.Contains("input") || !inputs.Contains("parameters") || inputs.Contains("target") != loss)
        {
            throw new ArgumentException(
                "forward requires input and parameters, with target exactly when loss is declared."
            );
        }

        if (inputs.Contains("last_reset_event") && !inputs.Contains("parameter_state_report"))
        {
            throw new ArgumentException("last_reset_event requires its parameter state producer report.");
        }
    }

    internal static void RequireJsonIdentity(ArtifactReference artifact)
    {
        if (artifact.ContractId != ProtocolConstants.ContractId || artifact.MediaType != "application/json")
        {
            throw new ArgumentException(
                "Parameter producer reports and retained reset events require engine-protocol JSON."
            );
        }
    }

    internal static void RequireTensorPack(string contractId, string mediaType)
    {
        if (
            !string.Equals(contractId, TensorPackContract, StringComparison.Ordinal)
            || !string.Equals(mediaType, TensorPackMediaType, StringComparison.Ordinal)
        )
        {
            throw new ArgumentException("forward artifacts require the exact TensorPack contract and media type.");
        }
    }
}
