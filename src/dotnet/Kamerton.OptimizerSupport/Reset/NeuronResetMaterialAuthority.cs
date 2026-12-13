using System;
using System.Globalization;
using Kamerton.Contracts.Configuration;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;

namespace Kamerton.OptimizerSupport.Reset;

/// <summary>
/// Authenticated model, configuration-digest, and parameter-seed authority shared by reset-material providers.
/// </summary>
internal sealed record NeuronResetMaterialAuthority(
    ModelConfiguration ModelConfiguration,
    ParameterShapePlan ParameterPlan,
    string ConfigurationSha256,
    string SeedIdentity,
    ulong ParameterSeed
)
{
    internal static NeuronResetMaterialAuthority Create(
        ModelConfiguration modelConfiguration,
        OptimizerConfiguration? optimizerConfiguration,
        string configurationSha256,
        InitializationRecord initializationRecord
    )
    {
        ArgumentNullException.ThrowIfNull(modelConfiguration);
        ArgumentException.ThrowIfNullOrWhiteSpace(configurationSha256);
        if (optimizerConfiguration is null)
        {
            throw new OptimizerException("Reset provider requires an admitted training configuration.");
        }

        ArgumentNullException.ThrowIfNull(initializationRecord);
        ParameterShapePlan parameterPlan = ParameterShapePlan.Create(modelConfiguration);
        if (
            !string.Equals(
                initializationRecord.ModelSha256,
                ModelConfigurationIdentity.ComputeSha256(modelConfiguration),
                StringComparison.Ordinal
            )
        )
        {
            throw new OptimizerException("Reset provider initialization record differs from its model.");
        }

        string seedIdentity = initializationRecord.ParameterSeed;
        ulong parameterSeed = ulong.Parse(seedIdentity.AsSpan(2), NumberStyles.HexNumber, CultureInfo.InvariantCulture);
        return new NeuronResetMaterialAuthority(
            modelConfiguration,
            parameterPlan,
            configurationSha256,
            seedIdentity,
            parameterSeed
        );
    }

    internal void RequireBoundRequest(NeuronResetMaterialRequest request)
    {
        ArgumentNullException.ThrowIfNull(request);
        if (!string.Equals(request.ConfigurationSha256, ConfigurationSha256, StringComparison.Ordinal))
        {
            throw new OptimizerException("Reset provider configuration digest mismatch.");
        }

        if (!string.Equals(request.ParameterSeedIdentity, SeedIdentity, StringComparison.Ordinal))
        {
            throw new OptimizerException("Reset provider parameter-seed identity mismatch.");
        }
    }

    internal static NeuronResetTensorMaterial CreateTensor(
        string parameterName,
        NeuronResetTensorAxis axis,
        int fixedIndex,
        ReadOnlySpan<float> values
    )
    {
        NeuronResetBinary32ArraySource payload = new(values);
        return new NeuronResetTensorMaterial(
            parameterName,
            axis,
            fixedIndex,
            checked((ulong)values.Length),
            checked((ulong)values.Length),
            payload,
            NeuronResetBinary32SourceAuthentication.HashExact(payload)
        );
    }
}
