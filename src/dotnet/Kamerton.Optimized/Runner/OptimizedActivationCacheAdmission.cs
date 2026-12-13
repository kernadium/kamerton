using System.Globalization;
using System.Linq;
using System.Numerics;
using System.Text.Json;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1;
using Kamerton.Optimized.Configuration;
using Kamerton.Optimized.Engine;
using Kamerton.Optimized.Engine.Cache;
using Kamerton.Optimized.Engine.Graph;
using Kamerton.Optimized.Engine.Parameter;
using Kamerton.Optimized.Kernels;
using Kamerton.Optimized.Runner.Gradient;
using Kamerton.RunnerSupport;
using Kamerton.RunnerSupport.Admission;
using Kamerton.SnapshotArtifacts;

namespace Kamerton.Optimized.Runner;

/// <summary>
/// Joins original forward provenance and retained bytes before restoring fresh native cache authority.
/// </summary>
internal static class OptimizedActivationCacheAdmission
{
    internal static (
        OptimizedGraphEngine<TStorage> Owner,
        OptimizedActivationCache<TStorage> Cache,
        ArtifactReference Input
    ) Read<TStorage>(
        OptimizedRunnerDispatchRequest dispatch,
        ConfigurationRecord configuration,
        OptimizedParameterRegistry parameters,
        JsonElement producer,
        SnapshotVersions versions
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        EngineRequest request = dispatch.Request;
        ActivationCacheSnapshot evidence = ActivationCacheProducerReport.Read(
            dispatch.Invocation.RequestPath,
            request.Inputs.Single(input => input.Name == "activation_cache_report"),
            request
        );
        EngineReport report = evidence.Report;
        JsonElement snapshot = report.Provenance.GetProperty("snapshots")[0];
        parameters = parameters.RestoreGeneration(
            ParameterGenerationId.Parse(snapshot.GetProperty("parameter_generation_id").GetString()!)
        );
        ArtifactReference artifact = request.Inputs.Single(input => input.Name == "activation_cache");
        ArtifactReference input = report.Inputs.Single(input => input.Name == "input");
        SnapshotJson.RequireEqual(
            OptimizedPhaseIdentity.Content(artifact),
            OptimizedPhaseIdentity.Content(report.Outputs.Single(output => output.Name == "activation_cache")),
            "producer cache output"
        );
        SnapshotJson.RequireEqual(
            OptimizedPhaseIdentity.Content(request.Inputs.Single(item => item.Name == "parameters")),
            OptimizedPhaseIdentity.Content(report.Inputs.Single(item => item.Name == "parameters")),
            "producer parameters"
        );
        ulong byteCount = ulong.Parse(artifact.ByteCount, CultureInfo.InvariantCulture);
        OptimizedCacheLayout layout = new(configuration, parameters, input.Sha256, FloatTensor<TStorage>.DataType);
        using SnapshotArtifactSource source = evidence.Authenticate(
            ArtifactPath.OpenRetainedInput(dispatch.Invocation.RequestPath, artifact),
            artifact,
            layout.Budget()
        );
        JsonElement expected = OptimizedGradientSnapshotBinding.Forward(
            dispatch,
            configuration,
            parameters,
            input,
            new SnapshotPayload(artifact, source.Inventory),
            producer,
            versions
        );
        SnapshotJson.RequireProducerIdentity(snapshot.GetProperty("producer_identity"), producer);
        foreach (JsonProperty property in expected.EnumerateObject())
        {
            if (property.Name != "producer_identity")
            {
                SnapshotJson.RequireEqual(snapshot.GetProperty(property.Name), property.Value, property.Name);
            }
        }

        // Retain the authenticated handle; restoration rechecks its complete bytes without running forward.
        source.Source.Position = 0;
        OptimizedGraphEngine<TStorage> owner = new(configuration, parameters);
        OptimizedActivationCache<TStorage> cache = owner.RestoreActivationCache(
            configuration.WorkloadConfiguration!,
            source.Source,
            byteCount,
            artifact.Sha256,
            input.Sha256
        );
        return (owner, cache, input);
    }
}
