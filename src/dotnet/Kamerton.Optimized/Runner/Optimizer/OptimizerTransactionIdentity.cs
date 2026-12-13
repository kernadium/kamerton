using System.Collections.Generic;
using System.Globalization;
using System.Numerics;
using System.Text.Json;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1;
using Kamerton.Optimized.Engine;
using Kamerton.Optimized.Optimizer;
using Kamerton.Optimized.Optimizer.Cohort;
using Kamerton.Optimized.Runner.Training;

namespace Kamerton.Optimized.Runner.Optimizer;

/// <summary>Native optimizer authority for generation freshness; not a phase receipt or new wire artifact.</summary>
internal static class OptimizerTransactionIdentity
{
    internal static string Apply<TStorage>(
        string configurationSha256,
        ParameterShapePlan plan,
        OptimizedTrainingSnapshot<TStorage> source,
        OptimizedGradientRegistry gradients,
        FreezeSelection freeze
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        OptimizerCohortLayout layout = OptimizerCohortLayout.Create(plan);
        freeze.RequireLayout(layout);
        using ParameterGenerationFingerprint fingerprint = new();
        foreach (OptimizedGradientEntry gradient in gradients)
        {
            fingerprint.Append(gradient.Name.CanonicalName, gradient.Tensor.Shape, gradient.Tensor.Values);
        }

        List<string> frozen = [];
        for (ulong ordinal = 0; ordinal < layout.CohortCount; ordinal++)
        {
            if (freeze.IsFrozen(ordinal))
            {
                frozen.Add(ordinal.ToString(CultureInfo.InvariantCulture));
            }
        }

        return ProtocolJson.CanonicalSha256(
            JsonSerializer.SerializeToUtf8Bytes(
                new
                {
                    kind = "native-optimizer-update",
                    configuration_sha256 = configurationSha256,
                    ledger_sha256 = NeuronResetGenerationLedgerCodec.Hash(
                        NeuronResetGenerationLedgerCodec.Encode(plan, source.GenerationLedger)
                    ),
                    gradient_fingerprint_sha256 = fingerprint.Complete(gradients.Count).Value,
                    frozen_cohort_ordinals = frozen,
                }
            )
        );
    }
}
