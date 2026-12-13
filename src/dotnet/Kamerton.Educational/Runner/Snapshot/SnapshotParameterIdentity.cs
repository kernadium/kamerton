using System;
using System.Collections.Generic;
using Kamerton.Contracts.Configuration;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Educational.DataType;

namespace Kamerton.Educational.Runner.Snapshot;

/// <summary>
/// Independent closed parameter-inventory and exact-primary fingerprints; generation remains a separate native
/// identity.
/// </summary>
internal sealed record SnapshotParameterIdentity(string InventorySha256, string FingerprintSha256)
{
    internal static SnapshotParameterIdentity Create(
        ModelConfiguration model,
        IReadOnlyDictionary<string, TensorView> parameters
    )
    {
        ParameterShapePlan plan = ParameterShapePlan.Create(model);
        if (parameters.Count != plan.Count)
        {
            throw new ArgumentException("Snapshot parameters must match the complete model inventory.");
        }

        using ParameterGenerationFingerprint fingerprint = new();
        foreach (ParameterShapeDescriptor descriptor in plan)
        {
            if (
                !parameters.TryGetValue(descriptor.Name.CanonicalName, out TensorView? tensor)
                || tensor.Shape != descriptor.Shape
                || tensor.ElementDType != ElementDType.Binary32
            )
            {
                throw new ArgumentException("Snapshot parameters must preserve each configured FP32 key and shape.");
            }

            fingerprint.Append(descriptor.Name.CanonicalName, tensor.Shape, tensor.GetReadOnlyStorage<float>());
        }

        return new SnapshotParameterIdentity(
            ParameterInventoryDigest.ComputeSha256(model),
            fingerprint.Complete(plan.Count).Value
        );
    }
}
