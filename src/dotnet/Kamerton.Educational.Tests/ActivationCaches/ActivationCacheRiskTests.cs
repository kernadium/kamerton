using Kamerton.TestSupport.ActivationCache;

namespace Kamerton.Educational.Tests.ActivationCaches;

/// <summary>The shared risk tests, run against the educational engine's real executable.</summary>
public sealed class ActivationCacheRiskTests : ActivationCacheRiskSuite
{
    internal override ActivationCacheEngine Engine => EducationalActivationCacheEngine.Instance;
}
