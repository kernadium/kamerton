using System;

namespace Kamerton.RandomNumberGeneration;

/// <summary>Raised when a PRNG normal attempt window is exhausted without finding an admitted sample.</summary>
internal sealed class NormalSamplerWindowExhaustedException : InvalidOperationException
{
    internal const string ReasonId = "normal_sampler_window_exhausted";

    internal NormalSamplerWindowExhaustedException()
        : base(ReasonId) { }
}
