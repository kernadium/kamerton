using Kamerton.Educational.Configuration;

namespace Kamerton.Educational.Engine;

/// <summary>One admitted generation and route; optional observations never choose the arithmetic.</summary>
internal sealed class ForwardPass(
    ComputeParameterRegistry parameters,
    ValidatedExecutionConfiguration execution,
    IForwardObserver observer
)
{
    internal ComputeParameterRegistry Parameters { get; } = parameters;
    internal ValidatedExecutionConfiguration Execution { get; } = execution;
    internal IForwardObserver Observer { get; } = observer;
}
