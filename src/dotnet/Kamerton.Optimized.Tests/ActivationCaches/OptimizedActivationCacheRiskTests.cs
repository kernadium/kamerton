using Kamerton.TestSupport.ActivationCache;

namespace Kamerton.Optimized.Tests.ActivationCaches;

/// <summary>The shared risk tests, run against the optimized engine's real executable.</summary>
public sealed class OptimizedActivationCacheRiskTests : ActivationCacheRiskSuite
{
    internal override ActivationCacheEngine Engine => OptimizedActivationCacheEngine.Instance;
}
