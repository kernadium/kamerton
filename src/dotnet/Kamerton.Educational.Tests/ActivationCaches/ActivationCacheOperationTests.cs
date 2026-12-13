using System.Threading.Tasks;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Educational.Tests.Forward;
using Kamerton.TestSupport.ActivationCache;

namespace Kamerton.Educational.Tests.ActivationCaches;

/// <summary>The shared cache lifecycle tests, run against the educational engine's real executable.</summary>
public sealed class ActivationCacheOperationTests : ActivationCacheOperationSuite
{
    internal override ActivationCacheEngine Engine => EducationalActivationCacheEngine.Instance;

    internal static ForwardOperationTestContext Create(bool bfloat16 = false, LossIdentity? loss = null)
    {
        return EducationalActivationCacheEngine.CreateContext(bfloat16, loss ?? LossIdentity.MeanSquaredError);
    }

    internal static void ConfigureDump(ForwardOperationTestContext context, ForwardOperationTestContext producer)
    {
        EducationalActivationCacheEngine.Instance.ConfigureDump(context, producer);
    }

    internal static void ConfigureCached(
        ForwardOperationTestContext context,
        ForwardOperationTestContext payload,
        ForwardOperationTestContext producer
    )
    {
        EducationalActivationCacheEngine.Instance.ConfigureCached(context, payload, producer);
    }

    internal static Task Run(ForwardOperationTestContext context)
    {
        return EducationalActivationCacheEngine.Instance.RunProducer(context);
    }
}
