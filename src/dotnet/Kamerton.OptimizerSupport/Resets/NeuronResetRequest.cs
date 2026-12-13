using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.OptimizerSupport.Reset;

namespace Kamerton.OptimizerSupport.Resets;

/// <summary>Complete current state and external authorities for one neuron-reset action.</summary>
internal sealed class ResetRequest<TState> : INeuronResetRequest<TState>
    where TState : class, IOptimizerStateAuthority
{
    internal ResetRequest(
        IOptimizerParameterSource parameterSource,
        TState optimizerState,
        ResetConfigurationInput configuration,
        ResetActionInput action,
        ResetLedgerInput ledger
    )
    {
        ParameterSource = parameterSource ?? throw new OptimizerException("Current parameter source is missing.");
        OptimizerState = optimizerState ?? throw new OptimizerException("Current optimizer state is missing.");
        Authority = new NeuronResetRequestAuthority(configuration, action, ledger);
    }

    internal NeuronResetRequestAuthority Authority { get; }

    internal TState OptimizerState { get; }

    internal IOptimizerParameterSource ParameterSource { get; }

    NeuronResetRequestAuthority INeuronResetRequest<TState>.Authority => Authority;

    TState INeuronResetRequest<TState>.OptimizerState => OptimizerState;

    IOptimizerParameterSource INeuronResetRequest<TState>.ParameterSource => ParameterSource;
}
