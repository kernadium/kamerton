using Kamerton.TestSupport.ActivationCache;

namespace Kamerton.Educational.Tests.ActivationCaches;

/// <summary>The shared failure tests, run against the educational engine's real executable.</summary>
public sealed class ActivationCacheFailureTests : ActivationCacheFailureSuite
{
    internal override ActivationCacheEngine Engine => EducationalActivationCacheEngine.Instance;
}
