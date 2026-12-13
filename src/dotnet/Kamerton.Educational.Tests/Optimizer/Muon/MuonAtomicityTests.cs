using System;
using System.Collections.Generic;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.DataTypes;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Engine;
using Kamerton.Educational.Engine.Parameter;
using Kamerton.Educational.Runner.Training;
using Xunit;

namespace Kamerton.Educational.Tests.Optimizer.Muon;

/// <summary>Failures after admitted finite inputs cannot publish partial master/state generations.</summary>
public sealed class MuonAtomicityTests
{
    /// <summary>An NS norm overflow leaves the entire source snapshot and payload bytes unchanged.</summary>
    [Theory]
    [InlineData((int)OptimizerVariant.MuonHybrid32, Label = "muon32-overflow")]
    [InlineData((int)OptimizerVariant.MuonHybridBlockwise8Bit, Label = "muon8-overflow")]
    public void ShouldRetainCompleteSnapshotWhenFiniteMuonGradientsOverflowTheNorm(int variant)
    {
        // Given: valid complete finite gradients, with enormous matrix entries but finite remainder entries.
        (_, EducationalTrainingState owner) = MuonTestContext.Training((OptimizerVariant)variant);
        EducationalTrainingSnapshot before = owner.Snapshot;
        List<GradientRegistryCandidate> candidates = [];
        foreach (ParameterRegistryEntry parameter in before.Parameters)
        {
            float[] values = new float[checked((int)parameter.Tensor.Shape.ElementCount)];
            Array.Fill(
                values,
                parameter.Name.CanonicalName.Contains("gate_projection", StringComparison.Ordinal)
                    ? float.MaxValue
                    : 0.25F
            );
            candidates.Add(
                new GradientRegistryCandidate(
                    parameter.Name,
                    TensorView.AdmitContiguous(values, parameter.Tensor.Shape, ElementDType.Binary32)
                )
            );
        }
        GradientRegistry gradients = GradientRegistry.Create(before.Parameters, candidates);
        byte[] retained = Kamerton.TensorPack.TensorPackCodec.WriteTensorPack(
            OptimizerStateRecords.CreateRecords(MuonTestContext.Plan(), before.OptimizerState)
        );
        // When: a real private transaction reaches the nonfinite norm intermediate.
        Assert.Throws<NonFiniteException>(() =>
            owner.ApplyOptimizer(gradients, MuonTestContext.Active(MuonTestContext.Plan()))
        );
        // Then: no partially updated remainder, momentum, count or generation is adopted.
        Assert.Same(before, owner.Snapshot);
        Assert.Equal(
            retained,
            Kamerton.TensorPack.TensorPackCodec.WriteTensorPack(
                OptimizerStateRecords.CreateRecords(MuonTestContext.Plan(), owner.Snapshot.OptimizerState)
            )
        );
        Assert.Equal(0UL, owner.Snapshot.OptimizerState.CohortAges.UpdateCount);
    }
}
