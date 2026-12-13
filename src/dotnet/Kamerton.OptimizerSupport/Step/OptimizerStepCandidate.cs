using System;
using Kamerton.Contracts.V1.OptimizerArtifacts;

namespace Kamerton.OptimizerSupport;

/// <summary>One immutable generation-bound optimizer apply request.</summary>
/// <typeparam name="TOptimizerState">The engine's optimizer state type.</typeparam>
/// <typeparam name="TFreezeSelection">The engine's freeze selection type.</typeparam>
internal class OptimizerStepRequest<TOptimizerState, TFreezeSelection>
    where TOptimizerState : class, IOptimizerStateAuthority
    where TFreezeSelection : class
{
    /// <summary>Initializes an optimizer apply request.</summary>
    /// <param name="parameterSource">The source parameters.</param>
    /// <param name="gradientSource">The source gradients.</param>
    /// <param name="optimizerState">The source optimizer state.</param>
    /// <param name="freezeSelection">The freeze selection.</param>
    internal OptimizerStepRequest(
        IOptimizerParameterSource parameterSource,
        IOptimizerGradientSource gradientSource,
        TOptimizerState optimizerState,
        TFreezeSelection freezeSelection
    )
    {
        ParameterSource = parameterSource ?? throw new ArgumentNullException(nameof(parameterSource));
        GradientSource = gradientSource ?? throw new ArgumentNullException(nameof(gradientSource));
        OptimizerState = optimizerState ?? throw new ArgumentNullException(nameof(optimizerState));
        FreezeSelection = freezeSelection ?? throw new ArgumentNullException(nameof(freezeSelection));
    }

    /// <summary>Gets the freeze selection.</summary>
    internal TFreezeSelection FreezeSelection { get; }

    /// <summary>Gets the gradient source.</summary>
    internal IOptimizerGradientSource GradientSource { get; }

    /// <summary>Gets the optimizer state.</summary>
    internal TOptimizerState OptimizerState { get; }

    /// <summary>Gets the parameter source.</summary>
    internal IOptimizerParameterSource ParameterSource { get; }
}

/// <summary>One complete private parameter-and-state result ready for a single adoption.</summary>
/// <typeparam name="TOptimizerState">The engine's optimizer state type.</typeparam>
internal class OptimizerStepCandidate<TOptimizerState>
    where TOptimizerState : class, IOptimizerStateAuthority
{
    /// <summary>Initializes a candidate result verifying matching parameter generation identities.</summary>
    /// <param name="parameterSource">The candidate parameters.</param>
    /// <param name="optimizerState">The candidate optimizer state.</param>
    internal OptimizerStepCandidate(IOptimizerParameterSource parameterSource, TOptimizerState optimizerState)
    {
        ParameterSource = parameterSource ?? throw new ArgumentNullException(nameof(parameterSource));
        OptimizerState = optimizerState ?? throw new ArgumentNullException(nameof(optimizerState));
        OptimizerParameterGenerationId generationId = parameterSource.GenerationId
            ?? throw new OptimizerException("Next parameter generation identity is missing.");
        if (!generationId.Equals(optimizerState.ParameterGenerationId))
        {
            throw new OptimizerException(
                "Next parameters and optimizer state must carry the same generation identity."
            );
        }
    }

    /// <summary>Gets the candidate optimizer state.</summary>
    internal TOptimizerState OptimizerState { get; }

    /// <summary>Gets the candidate parameter source.</summary>
    internal IOptimizerParameterSource ParameterSource { get; }
}
