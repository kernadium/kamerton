using System;
using System.Collections.Generic;
using System.Linq;
using Kamerton.Contracts.Semantics;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Engine.Parameter;
using Kamerton.Educational.Optimizer.Moments;
using Kamerton.Educational.Runner.Forward;
using Kamerton.Educational.Runner.Training;
using Kamerton.OptimizerSupport;
using Kamerton.SnapshotArtifacts;
using Kamerton.SnapshotArtifacts.Selftest;
using Kamerton.TensorPack;

namespace Kamerton.Educational.Runner.Executions;

public sealed partial class EducationalExecution
{
    /// <summary>
    /// Captures actual stored and reconstructed optimizer values without another update or a verdict.
    /// </summary>
    internal OptimizerSelftestObservation CaptureOptimizerSelftestObservation(uint applyIndex)
    {
        lock (operationLock)
        {
            EducationalTrainingSnapshot snapshot = training?.Snapshot
                ?? throw new InvalidOperationException("Optimizer selftest observation requires training state.");
            List<TensorPackRecord> records = [];
            foreach (ParameterRegistryEntry parameter in snapshot.Parameters)
            {
                records.Add(
                    ForwardTensorArtifacts.Capture(parameter.Name.CanonicalName + ".master_parameter", parameter.Tensor)
                );
            }
            foreach (OptimizerParameterMomentState moments in snapshot.OptimizerState.Payload)
            {
                if (!moments.HasSecondMoment)
                {
                    records.Add(CaptureMoment(moments.Name.CanonicalName + ".muon_momentum", moments.FirstMoment));
                    continue;
                }
                records.Add(CaptureMoment(moments.Name.CanonicalName + ".first_moment", moments.FirstMoment));
                records.Add(CaptureMoment(moments.Name.CanonicalName + ".second_moment", moments.SecondMoment));
            }
            UpdateCohortAgeState ages = snapshot.OptimizerState.CohortAges;
            TensorShape ageShape = new([(ulong)ages.FirstBetaProduct.Length]);
            records.Add(
                ForwardTensorArtifacts.Capture(
                    "optimizer_state.first_beta_product",
                    TensorView.AdmitContiguous(ages.FirstBetaProduct.ToArray(), ageShape, ElementDType.Binary32)
                )
            );
            records.Add(
                ForwardTensorArtifacts.Capture(
                    "optimizer_state.second_beta_product",
                    TensorView.AdmitContiguous(ages.SecondBetaProduct.ToArray(), ageShape, ElementDType.Binary32)
                )
            );
            SnapshotArtifactSource numerical = SnapshotTensorArtifacts.Prepare(records);
            try
            {
                SnapshotArtifactSource stored = SnapshotTensorArtifacts.Prepare(
                    OptimizerStateRecordSources.Create(
                        ParameterShapePlan.Create(ModelConfiguration),
                        snapshot.OptimizerState
                    )
                );
                try
                {
                    SnapshotArtifactSource parameters = SnapshotTensorArtifacts.Prepare([
                        .. snapshot.Parameters.Select(parameter =>
                            ForwardTensorArtifacts.Capture(parameter.Name.CanonicalName, parameter.Tensor)
                        ),
                    ]);
                    return new OptimizerSelftestObservation(
                        applyIndex,
                        ages.UpdateCount,
                        numerical,
                        stored,
                        parameters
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
    }

    private static TensorPackRecord CaptureMoment(string name, OptimizerMomentStorage storage)
    {
        if (!ParameterMoments.TryToBinary32(storage, out float[]? values))
        {
            throw new InvalidOperationException(
                "Optimizer observation requires the admitted fp32 or q8 moment storage."
            );
        }
        return ForwardTensorArtifacts.Capture(
            name,
            TensorView.AdmitContiguous(values, storage.Shape, ElementDType.Binary32)
        );
    }
}
