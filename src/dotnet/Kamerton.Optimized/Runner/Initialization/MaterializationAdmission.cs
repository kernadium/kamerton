using System;
using System.Collections.Generic;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Optimized.Configuration;
using Kamerton.Optimized.Engine.Parameter;
using Kamerton.Optimized.Engine.State;
using Kamerton.Optimized.Kernels;
using Kamerton.Optimized.Kernels.Simd;
using Kamerton.Optimized.Runner.Forward;
using Kamerton.RunnerSupport;

namespace Kamerton.Optimized.Runner.Initialization;

/// <summary>Known-byte capacity admission at startup and when blocked-GEMM worker capacity grows.</summary>
internal static class MaterializationAdmission
{
    internal static void RequireForwardInputBytes(
        string requestPath,
        ConfigurationRecord configuration,
        IReadOnlyList<ArtifactReference> inputs,
        Func<MaterializationLimit?>? queryLimit = null
    )
    {
        MaterializationLimit? limit = (queryLimit ?? (() => MaterializationCapacity.HostLimit()))();
        ulong known = 0;
        foreach (ArtifactReference input in inputs)
        {
            if (input.Name == "parameters" || input.Name.StartsWith("step_", StringComparison.Ordinal))
            {
                ulong count = ArtifactPath.ValidateInputExtent(
                    requestPath,
                    input,
                    ForwardInputLimit(configuration, input)
                );
                try
                {
                    known = checked(known + count);
                }
                catch (OverflowException error)
                {
                    throw new ArgumentException("Ordinary forward input-byte sum overflows uint64.", error);
                }
            }
        }
        ParameterMaterializationBudget.RequireKnownBytes(known, limit, "Ordinary forward input files");
    }

    private static ulong ForwardInputLimit(ConfigurationRecord configuration, ArtifactReference input)
    {
        if (input.Name == "parameters")
        {
            return EngineStateResourceBudget
                .For(ParameterShapePlan.Create(configuration.ModelConfiguration))
                .MaximumFileByteCount;
        }
        TensorShape shape = new([
            (ulong)configuration.WorkloadConfiguration!.BatchSize,
            (ulong)configuration.ModelConfiguration.InputWidth,
        ]);
        return OptimizedForwardOutputs
            .Budget("input", shape, checked(shape.ElementCount * sizeof(float)))
            .MaximumFileByteCount;
    }

    internal static void RequireInitialization(
        ConfigurationRecord configuration,
        Func<MaterializationLimit?>? queryLimit = null
    )
    {
        MaterializationLimit? limit = (queryLimit ?? (() => MaterializationCapacity.HostLimit()))();
        if (limit is null)
        {
            return;
        }
        ulong known = ParameterMaterializationBudget.KnownInitializationBytes(configuration.ModelConfiguration);
        // Refuse impossible primary/clone storage before even bounded optimizer-layout work.
        ParameterMaterializationBudget.RequireKnownBytes(known, limit, "Ordinary initialization");
        if (configuration.OptimizerConfiguration is not null)
        {
            // Streaming artifact stages are disk-backed, not invented full heap copies.
            ulong retained = checked(
                ParameterBytes(configuration) + MomentBytes(configuration) + RegistryReferenceBytes(configuration)
            );
            if (retained > known)
            {
                ParameterMaterializationBudget.RequireKnownBytes(retained, limit, "Ordinary initialization state");
            }
        }
    }

    internal static void RequireTraining(
        ConfigurationRecord configuration,
        Func<MaterializationLimit?>? queryLimit = null
    )
    {
        RequireTrainingForWorkload(configuration, configuration.WorkloadConfiguration, queryLimit);
    }

    internal static void RequireTrainingForWorkload(
        ConfigurationRecord configuration,
        WorkloadConfiguration? workload,
        Func<MaterializationLimit?>? queryLimit = null
    )
    {
        MaterializationLimit? limit = (queryLimit ?? (() => MaterializationCapacity.HostLimit()))();
        if (limit is null)
        {
            return;
        }
        ulong primary = ParameterBytes(configuration);
        // Current/next FP32 masters and full FP32 gradients coexist with
        // current/next moments; BF16 compute weights are separate from masters.
        ulong compute = configuration.ExecutionConfiguration.StorageDtype == "bf16" ? primary / 2 : 0;
        ulong known = checked((3 * primary) + compute + RegistryReferenceBytes(configuration));
        // Reject impossible primary storage before even bounded optimizer-layout work.
        ParameterMaterializationBudget.RequireKnownBytes(known, limit, "Ordinary training");
        ulong moments = MomentBytes(configuration);
        ulong gemmWorkspace = SimdGemmWorkspace.KnownRetainedBytes(
            TrainingGemmWorkers(configuration.ModelConfiguration, workload)
        );
        known = checked(known + (2 * moments) + gemmWorkspace);
        ParameterMaterializationBudget.RequireKnownBytes(known, limit, "Ordinary training");
    }

    internal static int TrainingGemmWorkers(ModelConfiguration model, WorkloadConfiguration? workload)
    {
        if (workload is null || workload.BatchSize < SimdGemmTileSizes.BlockedBatchThreshold)
        {
            return 0;
        }

        int maxBlockedRows = Math.Max(
            workload.BatchSize,
            Math.Max(model.ModelWidth, Math.Max(model.IntermediateWidth, model.OutputWidth))
        );
        return ParallelRowExecution.EffectiveDegree(maxBlockedRows, maximumDegree: 0);
    }

    private static ulong ParameterBytes(ConfigurationRecord configuration)
    {
        return checked(
            ParameterMaterializationBudget.KnownParameterScalars(configuration.ModelConfiguration) * sizeof(float)
        );
    }

    private static ulong MomentBytes(ConfigurationRecord configuration)
    {
        OptimizerConfiguration optimizer = configuration.OptimizerConfiguration
            ?? throw new ArgumentException("Coordinated training materialization requires optimizer configuration.");
        return OptimizerStateResourceBudget
            .Derive(ParameterShapePlan.Create(configuration.ModelConfiguration), optimizer.OptimizerVariant)
            .MaximumTotalPayloadByteCount;
    }

    private static ulong RegistryReferenceBytes(ConfigurationRecord configuration)
    {
        // Known current-registry entry's two fields plus its backing-array slot;
        // no assumed GC headers or dictionary/load-factor constants.
        return checked(
            (ulong)ParameterShapePlan.Create(configuration.ModelConfiguration).Count * 3 * (ulong)IntPtr.Size
        );
    }
}
