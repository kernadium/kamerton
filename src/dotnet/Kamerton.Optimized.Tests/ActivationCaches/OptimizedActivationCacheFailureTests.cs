using Kamerton.TestSupport.ActivationCache;

namespace Kamerton.Optimized.Tests.ActivationCaches;

/// <summary>The shared failure tests, run against the optimized engine's real executable.</summary>
public sealed class OptimizedActivationCacheFailureTests : ActivationCacheFailureSuite
{
    internal override ActivationCacheEngine Engine => OptimizedActivationCacheEngine.Instance;
}
