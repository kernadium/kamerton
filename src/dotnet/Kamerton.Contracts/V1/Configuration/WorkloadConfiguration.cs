using System;

namespace Kamerton.Contracts.V1.Configuration;

/// <summary>Immutable batch and optional loss selection for one execution request.</summary>
public sealed record class WorkloadConfiguration
{
    /// <summary>Creates a workload without inferring a batch size or loss selection.</summary>
    /// <param name="batchSize">Positive signed-32-bit batch size.</param>
    /// <param name="lossIdentity">A registered loss, or null for prediction without loss.</param>
    public WorkloadConfiguration(int batchSize, LossIdentity? lossIdentity)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(batchSize);
        if (lossIdentity is not null)
        {
            _ = LossIdentityContract.GetId(lossIdentity.Value);
        }

        BatchSize = batchSize;
        LossIdentity = lossIdentity;
    }

    /// <summary>Gets the positive batch size for this request.</summary>
    public int BatchSize { get; }

    /// <summary>Gets the selected loss, or null for prediction without loss.</summary>
    public LossIdentity? LossIdentity { get; }
}
