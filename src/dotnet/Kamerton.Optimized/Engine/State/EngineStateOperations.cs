using System;
using System.IO;
using System.Text;
using Kamerton.Optimized.Configuration;
using Kamerton.Optimized.Engine.Parameter;
using Kamerton.SnapshotArtifacts.EngineState;
using Kamerton.TensorPack;

namespace Kamerton.Optimized.Engine.State;

/// <summary>Typed input for the inverse authenticated engine-state projection.</summary>
internal sealed record EngineStateLoadRequest(
    ConfigurationRecord Configuration,
    Stream Source,
    EngineStateArtifact Artifact
);

/// <summary>Typed input for one privately staged engine-state projection.</summary>
internal sealed record EngineStateDumpRequest(
    ConfigurationRecord Configuration,
    OptimizedParameterRegistry Parameters,
    ITensorPackStagedDestination Destination
);

/// <summary>Complete private engine candidate and its independently authenticated artifact.</summary>
internal sealed record EngineStateLoadResult(OptimizedParameterRegistry Parameters, EngineStateArtifact Artifact);

/// <summary>
/// Projects only the engine-owned OptimizedParameterRegistry. Runner code coordinates this candidate with
/// separately staged optimizer and ledger state before adopting one complete training snapshot.
/// </summary>
internal static class EngineStateOperations
{
    internal static EngineStateArtifact DumpState(EngineStateDumpRequest request)
    {
        ArgumentNullException.ThrowIfNull(request);
        ArgumentNullException.ThrowIfNull(request.Configuration);
        ArgumentNullException.ThrowIfNull(request.Parameters);
        ArgumentNullException.ThrowIfNull(request.Destination);
        ParameterShapePlan parameterPlan = ParameterShapePlan.Create(request.Configuration.ModelConfiguration);
        request.Parameters.RequireBinding(request.Configuration);
        EngineStateProjection.RequireInventory(parameterPlan, request.Parameters.Count, parameterIndex =>
        {
            OptimizedParameterEntry actual = request.Parameters[parameterIndex];
            return new EngineStateEntryDescriptor(
                actual.Name,
                actual.Tensor.Descriptor.Shape,
                actual.Tensor.Descriptor.ElementDType
            );
        });
        return EngineStateProjection.DumpState(
            request.Destination,
            ParameterRegistryRecordSources.Create(request.Parameters),
            EngineStateResourceBudget.For(parameterPlan),
            request.Parameters.ParameterGenerationId
        );
    }

    internal static EngineStateLoadResult LoadState(EngineStateLoadRequest request)
    {
        ArgumentNullException.ThrowIfNull(request);
        ArgumentNullException.ThrowIfNull(request.Configuration);
        ArgumentNullException.ThrowIfNull(request.Source);
        ArgumentNullException.ThrowIfNull(request.Artifact);
        ParameterMaterializationBudget.RequireInitialization(
            request.Configuration.ModelConfiguration,
            MaterializationCapacity.HostLimit()
        );
        ParameterShapePlan parameterPlan = ParameterShapePlan.Create(request.Configuration.ModelConfiguration);
        // The authenticated persisted generation is not the content fingerprint. The runner joins
        // this private candidate with optimizer descriptor authority before adopting live state.
        OptimizedParameterRegistry candidate = EngineStateProjection.LoadState(
            request.Source,
            request.Artifact,
            EngineStateResourceBudget.For(parameterPlan),
            new EngineStateStagedRecordSink(request.Configuration, parameterPlan),
            sink => sink.CreateCandidate().RestoreGeneration(request.Artifact.ParameterGenerationId),
            static sink => sink.ReleaseCandidate()
        );
        return new EngineStateLoadResult(candidate, request.Artifact);
    }
}

/// <summary>
/// Derives finite physical byte/count bounds while leaving exact inventory validation to the model owner.
/// </summary>
internal static class EngineStateResourceBudget
{
    internal static TensorPackResourceBudget For(ParameterShapePlan parameterPlan)
    {
        ArgumentNullException.ThrowIfNull(parameterPlan);
        try
        {
            ulong payloadByteCount = 0;
            ulong fileByteCount = TensorPackFormat.FileHeaderByteCount;
            void Append(ParameterShapeDescriptor descriptor, ulong copies)
            {
                ulong recordPayloadByteCount = checked(descriptor.Shape.ElementCount * sizeof(float));
                payloadByteCount = checked(payloadByteCount + (recordPayloadByteCount * copies));
                fileByteCount = checked(
                    fileByteCount
                    + (
                        (
                            TensorPackFormat.TensorRecordHeaderByteCount
                            + checked((ulong)descriptor.Shape.Rank * sizeof(ulong))
                            + checked((ulong)Encoding.UTF8.GetByteCount(descriptor.Name.CanonicalName))
                            + (TensorPackFormat.PayloadAlignmentByteCount - 1)
                            + recordPayloadByteCount
                        ) * copies
                    )
                );
            }
            // Exactly eight-digit block names for every legal GRAPH-001 model;
            // role prototypes preserve the old per-record alignment bound.
            Append(parameterPlan[0], 1);
            for (int role = 1; role <= ParameterShapePlan.DescriptorsPerBlock; role++)
            {
                Append(parameterPlan[role], checked((ulong)parameterPlan.ModelConfiguration.BlockCount));
            }
            int terminal = checked(
                1 + (ParameterShapePlan.DescriptorsPerBlock * parameterPlan.ModelConfiguration.BlockCount)
            );
            Append(parameterPlan[terminal], 1);
            Append(parameterPlan[terminal + 1], 1);
            if (parameterPlan.ModelConfiguration.OutputBias)
            {
                Append(parameterPlan[terminal + 2], 1);
            }

            // Every record needs at least its fixed header; model inventory is checked after authentication.
            uint maximumTensorCount = checked(
                (uint)
                    Math.Min(
                        uint.MaxValue,
                        (fileByteCount - TensorPackFormat.FileHeaderByteCount)
                            / TensorPackFormat.TensorRecordHeaderByteCount
                    )
            );
            return new TensorPackResourceBudget(fileByteCount, maximumTensorCount, payloadByteCount);
        }
        catch (OverflowException error)
        {
            throw new EngineStateException(
                "Engine-state resource budget overflows its checked unsigned domain.",
                error
            );
        }
    }
}
