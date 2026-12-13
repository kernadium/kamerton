using System;
using System.Collections.Generic;
using System.Numerics;
using Kamerton.Contracts.Semantics;
using Kamerton.Optimized.Engine;
using Kamerton.Optimized.Engine.Parameter;
using Kamerton.Optimized.Optimizer.Q8;
using Kamerton.Optimized.Runner.Training;
using Kamerton.OptimizerSupport;
using Kamerton.SnapshotArtifacts;
using Kamerton.SnapshotArtifacts.Selftest;
using Kamerton.TensorPack;
using FloatTensor = Kamerton.Optimized.Kernels.FloatTensor<float>;

namespace Kamerton.Optimized.Runner.Optimizer;

/// <summary>Captures actual stored and reconstructed optimizer values without another update or a verdict.</summary>
internal static class OptimizerSelftestCapture
{
    internal static OptimizerSelftestObservation Capture<TStorage>(
        uint applyIndex,
        ParameterShapePlan plan,
        OptimizedTrainingSnapshot<TStorage> snapshot
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        List<ITensorPackRecordSource> records = [];
        foreach (OptimizedParameterEntry parameter in snapshot.Parameters)
        {
            records.Add(
                new FloatingTensorRecordSource<float>(
                    parameter.Name.CanonicalName + ".master_parameter",
                    parameter.Tensor.BindDirectBinary32("Optimizer selftest master parameter")
                )
            );
        }
        foreach (OptimizerParameterMomentState moments in snapshot.OptimizerState.Payload)
        {
            records.Add(CaptureMoment(moments.Name.CanonicalName + ".first_moment", moments.FirstMoment));
            records.Add(CaptureMoment(moments.Name.CanonicalName + ".second_moment", moments.SecondMoment));
        }
        UpdateCohortAgeState ages = snapshot.OptimizerState.CohortAges;
        TensorShape ageShape = new([(ulong)ages.FirstBetaProduct.Length]);
        records.Add(
            new FloatingTensorRecordSource<float>(
                "optimizer_state.first_beta_product",
                FloatTensor.TakeOwnership(ages.FirstBetaProduct.ToArray(), ageShape, "selftest first beta product")
            )
        );
        records.Add(
            new FloatingTensorRecordSource<float>(
                "optimizer_state.second_beta_product",
                FloatTensor.TakeOwnership(ages.SecondBetaProduct.ToArray(), ageShape, "selftest second beta product")
            )
        );
        SnapshotArtifactSource numerical = SnapshotTensorArtifacts.Prepare(records);
        try
        {
            SnapshotArtifactSource stored = SnapshotTensorArtifacts.Prepare(
                OptimizerStateRecordSources.Create(plan, snapshot.OptimizerState)
            );
            try
            {
                List<ITensorPackRecordSource> parameters = [];
                foreach (OptimizedParameterEntry parameter in snapshot.Parameters)
                {
                    parameters.Add(
                        new FloatingTensorRecordSource<float>(
                            parameter.Name.CanonicalName,
                            parameter.Tensor.BindDirectBinary32("Optimizer selftest parameter output")
                        )
                    );
                }
                return new OptimizerSelftestObservation(
                    applyIndex,
                    ages.UpdateCount,
                    numerical,
                    stored,
                    SnapshotTensorArtifacts.Prepare(parameters)
                );
            }
            catch
            {
                stored.Dispose();
                throw;
            }
        }
        catch
        {
            numerical.Dispose();
            throw;
        }
    }

    private static FloatingTensorRecordSource<float> CaptureMoment(string name, OptimizerMomentStorage storage)
    {
        float[] values = storage switch
        {
            Binary32MomentStorage binary32 => binary32.Values.ToArray(),
            BlockwiseQ8MomentStorage q8 => OptimizerQ8MomentTraversal.Decode<OptimizerQ8Binary32Arithmetic>(q8),
            _ => throw new InvalidOperationException(
                "Optimizer observation requires the admitted fp32 or q8 moment storage."
            ),
        };
        return new FloatingTensorRecordSource<float>(name, FloatTensor.TakeOwnership(values, storage.Shape, name));
    }
}
