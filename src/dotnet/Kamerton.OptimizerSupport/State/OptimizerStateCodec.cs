using System;
using System.Collections.Generic;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;

namespace Kamerton.OptimizerSupport.State;

/// <summary>One complete nonpersisted optimizer-state adoption candidate.</summary>
internal sealed class OptimizerStateAndLedger<TPlan, TState, TPolicy>
    where TPlan : class
    where TState : class
    where TPolicy : struct, INeuronResetGenerationLedgerPolicy<TPlan>
{
    internal OptimizerStateAndLedger(
        TState optimizerState,
        NeuronResetGenerationLedger<TPlan, TPolicy> neuronResetGenerationLedger,
        string sourceConfigurationSha256
    )
    {
        OptimizerState = optimizerState ?? throw new OptimizerException("Optimizer state candidate is missing.");
        NeuronResetGenerationLedger = neuronResetGenerationLedger
            ?? throw new OptimizerException("Neuron reset generation ledger is missing.");
        SourceConfigurationSha256 = OptimizerStateArtifactCodec.RequireSha256(
            sourceConfigurationSha256,
            "Source configuration"
        );
    }

    internal TState OptimizerState { get; }

    internal string SourceConfigurationSha256 { get; }

    internal NeuronResetGenerationLedger<TPlan, TPolicy> NeuronResetGenerationLedger { get; }
}

/// <summary>
/// Live immutable authorities required by one optimizer-state codec operation. The composing
/// runner derives the plan, optimizer configuration, and digest from the same authenticated
/// configuration record.
/// </summary>
internal sealed class OptimizerStateBindings<TPlan, TDescriptor, TPayload, TState, TPolicy>
    where TPlan : class, IReadOnlyList<TDescriptor>
    where TDescriptor : class, IParameterShape
    where TPayload : class, IReadOnlyList<OptimizerParameterMomentState>
    where TState : class, IOptimizerStateContents<TPayload>
    where TPolicy : struct, IOptimizerStatePersistencePolicy<TPlan, TDescriptor, TPayload, TState>
{
    internal OptimizerStateBindings(
        TPlan parameterPlan,
        OptimizerConfiguration optimizerConfiguration,
        string configurationSha256,
        IOptimizerParameterSource parameterSource,
        string masterDtype
    )
    {
        ParameterPlan = parameterPlan ?? throw new OptimizerException("Optimizer parameter plan is missing.");
        OptimizerConfiguration = optimizerConfiguration
            ?? throw new OptimizerException("Optimizer configuration is missing.");
        ConfigurationSha256 = OptimizerStateArtifactCodec.RequireSha256(configurationSha256, "Configuration");
        ParameterSource = parameterSource ?? throw new OptimizerException("Optimizer parameter source is missing.");
        Compatibility = OptimizerStateCompatibility.Derive(
            TPolicy.DescribeModel(parameterPlan),
            optimizerConfiguration,
            masterDtype
        );
    }

    internal string ConfigurationSha256 { get; }

    internal OptimizerStateCompatibility Compatibility { get; }

    internal OptimizerConfiguration OptimizerConfiguration { get; }

    internal TPlan ParameterPlan { get; }

    internal IOptimizerParameterSource ParameterSource { get; }
}

/// <summary>Atomic authenticated persistence boundary for optimizer state and its ledger.</summary>
internal static class OptimizerStateCodec<TPlan, TDescriptor, TPayload, TState, TPolicy>
    where TPlan : class, IReadOnlyList<TDescriptor>
    where TDescriptor : class, IParameterShape
    where TPayload : class, IReadOnlyList<OptimizerParameterMomentState>
    where TState : class, IOptimizerStateContents<TPayload>
    where TPolicy : struct, IOptimizerStatePersistencePolicy<TPlan, TDescriptor, TPayload, TState>
{
    /// <summary>Primary bounded dump into a runner-provided private three-member stage.</summary>
    internal static OptimizerStateArtifactSources Dump(
        OptimizerStateBindings<TPlan, TDescriptor, TPayload, TState, TPolicy> bindings,
        OptimizerStateAndLedger<TPlan, TState, TPolicy> candidate,
        IOptimizerArtifactStageSet stageSet
    )
    {
        return OptimizerStateStreamingCodec<TPlan, TDescriptor, TPayload, TState, TPolicy>.Dump(
            bindings,
            candidate,
            stageSet
        );
    }

    /// <summary>Bounded in-memory adapter limited to 16 MiB per contained member.</summary>
    internal static OptimizerStateArtifactPayloads Dump(
        OptimizerStateBindings<TPlan, TDescriptor, TPayload, TState, TPolicy> bindings,
        OptimizerStateAndLedger<TPlan, TState, TPolicy> candidate
    )
    {
        using OptimizerTinyArtifactStageSet stageSet = new();
        using OptimizerStateArtifactSources sources = Dump(bindings, candidate, stageSet);
        return OptimizerStateArtifactPayloads.FromSources(sources);
    }

    /// <summary>Primary load from three independently reopenable bounded members.</summary>
    internal static OptimizerStateAndLedger<TPlan, TState, TPolicy> Load(
        OptimizerStateBindings<TPlan, TDescriptor, TPayload, TState, TPolicy> bindings,
        OptimizerStateArtifactSources sources,
        ulong descriptorByteCount,
        string descriptorSha256
    )
    {
        return OptimizerStateStreamingCodec<TPlan, TDescriptor, TPayload, TState, TPolicy>.Load(
            bindings,
            sources,
            descriptorByteCount,
            descriptorSha256
        );
    }

    /// <summary>Bounded in-memory adapter limited to 16 MiB per contained member.</summary>
    internal static OptimizerStateAndLedger<TPlan, TState, TPolicy> Load(
        OptimizerStateBindings<TPlan, TDescriptor, TPayload, TState, TPolicy> bindings,
        OptimizerStateArtifactPayloads payloads,
        ulong descriptorByteCount,
        string descriptorSha256
    )
    {
        ArgumentNullException.ThrowIfNull(payloads);
        return Load(bindings, payloads.AsSources(), descriptorByteCount, descriptorSha256);
    }
}
