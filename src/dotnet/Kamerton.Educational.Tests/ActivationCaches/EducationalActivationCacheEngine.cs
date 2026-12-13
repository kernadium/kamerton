using System.Threading.Tasks;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Educational.Tests.Backward;
using Kamerton.Educational.Tests.Forward;
using Kamerton.Educational.Tests.Runner;
using Kamerton.TestSupport.ActivationCache;

namespace Kamerton.Educational.Tests.ActivationCaches;

/// <summary>The educational engine's real process fixture behind the shared activation-cache tests.</summary>
internal sealed class EducationalActivationCacheEngine : ActivationCacheEngine
{
    internal static EducationalActivationCacheEngine Instance { get; } = new();

    internal override string EngineId => "dotnet_educational";

    internal override string TensorPackContract => ForwardRequestContract.TensorPackContract;

    internal override string TensorPackMediaType => ForwardRequestContract.TensorPackMediaType;

    internal override IActivationCacheProcessContext Create(bool bfloat16 = false, bool crossEntropy = false)
    {
        return CreateContext(bfloat16, crossEntropy ? LossIdentity.SoftmaxCrossEntropy : LossIdentity.MeanSquaredError);
    }

    internal static ForwardOperationTestContext CreateContext(bool bfloat16, LossIdentity loss)
    {
        ForwardOperationTestContext context = new(bfloat16: bfloat16, loss: loss);
        context.WritePack("parameters", BackwardOperationTests.NonzeroParameters());
        return context;
    }

    internal override IActivationCacheProcessContext CreateWithOtherParameters()
    {
        return new ForwardOperationTestContext(loss: LossIdentity.MeanSquaredError);
    }

    internal override async Task RunProducer(IActivationCacheProcessContext producer)
    {
        BackwardCacheTestContext.RequireSuccess((ForwardOperationTestContext)producer, await RunSavedRequest(producer));
    }

    internal override Task RunDump(IActivationCacheProcessContext dump)
    {
        return RunProducer(dump);
    }

    internal override async Task<int> RunConsumer(IActivationCacheProcessContext consumer)
    {
        return (await RunSavedRequest(consumer)).ExitCode;
    }

    internal override void ConfigureBackward(IActivationCacheProcessContext context)
    {
        BackwardOperationTests.ConfigureRequest((ForwardOperationTestContext)context);
    }

    internal override void WriteTarget(IActivationCacheProcessContext context, float[] values)
    {
        ((ForwardOperationTestContext)context).WritePack(
            "target",
            [ForwardOperationTestContext.Floating("target", [2, 2], values)]
        );
    }

    internal override IBatchDispatchFixture OpenBatchDispatch()
    {
        return BatchDispatchFixture.Selftest();
    }

    private static Task<RunnerProcessParityTests.ProcessResult> RunSavedRequest(IActivationCacheProcessContext context)
    {
        ForwardOperationTestContext forward = (ForwardOperationTestContext)context;
        forward.SaveRequest();
        return RunnerProcessParityTests.RunBuiltAppHost(
            forward.DirectoryPath,
            forward.Request["verb"]!.GetValue<string>(),
            BackwardCacheTestContext.FixtureEnvironment
        );
    }
}
