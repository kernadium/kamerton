using System;
using System.IO;
using System.Linq;
using System.Text.Json.Nodes;
using System.Threading.Tasks;
using Kamerton.Contracts.V1;

namespace Kamerton.TestSupport.ActivationCache;

/// <summary>One real-process request directory of an engine's activation-cache tests.</summary>
internal interface IActivationCacheProcessContext : IDisposable
{
    string DirectoryPath { get; }
    string ReportPath { get; }
    JsonObject Request { get; }
    string OutputPath(string name);
    void DeclareOutput(string name);
    void WriteArtifact(string role, byte[] bytes, string contract, string media);
}

/// <summary>
/// One engine's lawful resident-batch dispatch request, and the means to wrap other requests like it.
/// </summary>
internal interface IBatchDispatchFixture : IDisposable
{
    string ReportPath { get; }
    EngineRequest OriginalRequest { get; }

    /// <summary>
    /// Wraps a request for dispatch under the original request's files; the engine checks the pairing.
    /// </summary>
    EngineRequest Admit(string verb, EngineRequest request);
}

/// <summary>
/// What the shared cache tests need from an engine: its identity, its request fixtures and its real executable. The
/// request shapes of dump and backward-from-cache are the same for both engines and live here once.
/// </summary>
internal abstract class ActivationCacheEngine
{
    internal abstract string EngineId { get; }

    internal abstract string TensorPackContract { get; }

    internal abstract string TensorPackMediaType { get; }

    /// <summary>A forward request over the engine's nonzero source parameters.</summary>
    internal abstract IActivationCacheProcessContext Create(bool bfloat16 = false, bool crossEntropy = false);

    /// <summary>A forward request over legal source parameters different from those of <see cref="Create"/>.</summary>
    internal abstract IActivationCacheProcessContext CreateWithOtherParameters();

    /// <summary>Runs a forward producer that must succeed and publish its activation cache.</summary>
    internal abstract Task RunProducer(IActivationCacheProcessContext producer);

    /// <summary>Runs a configured dump request that must succeed.</summary>
    internal abstract Task RunDump(IActivationCacheProcessContext dump);

    /// <summary>Runs the saved request on the engine's real executable and returns its exit code.</summary>
    internal abstract Task<int> RunConsumer(IActivationCacheProcessContext consumer);

    /// <summary>Turns a forward request into the engine's ordinary backward request.</summary>
    internal abstract void ConfigureBackward(IActivationCacheProcessContext context);

    /// <summary>Replaces the request's target with one two-by-two float tensor.</summary>
    internal abstract void WriteTarget(IActivationCacheProcessContext context, float[] values);

    /// <summary>Builds a lawful resident-batch dispatch request of the engine's selftest verb.</summary>
    internal abstract IBatchDispatchFixture OpenBatchDispatch();

    internal void ConfigureDump(IActivationCacheProcessContext context, IActivationCacheProcessContext producer)
    {
        context.Request["verb"] = "dump-activations";
        context.Request["configuration"]!["workload_configuration"] = null;
        context.Request["inputs"] = new JsonArray();
        context.Request["expected_outputs"] = new JsonArray();
        context.DeclareOutput("activation_cache");
        AddCache(context, producer, producer);
    }

    internal void ConfigureCached(
        IActivationCacheProcessContext context,
        IActivationCacheProcessContext payload,
        IActivationCacheProcessContext producer
    )
    {
        ConfigureBackward(context);
        context.Request["verb"] = "backward-from-cache";
        JsonArray inputs = context.Request["inputs"]!.AsArray();
        foreach (JsonNode? input in inputs.ToArray())
        {
            if (input!["name"]!.GetValue<string>() is "input" or "parameter_state_report" or "last_reset_event")
            {
                inputs.Remove(input);
            }
        }
        AddCache(context, payload, producer);
    }

    private void AddCache(
        IActivationCacheProcessContext context,
        IActivationCacheProcessContext payload,
        IActivationCacheProcessContext producer
    )
    {
        context.WriteArtifact(
            "activation_cache",
            File.ReadAllBytes(payload.OutputPath("activation_cache")),
            TensorPackContract,
            TensorPackMediaType
        );
        context.WriteArtifact(
            "activation_cache_report",
            File.ReadAllBytes(producer.ReportPath),
            ProtocolConstants.ContractId,
            "application/json"
        );
    }
}
