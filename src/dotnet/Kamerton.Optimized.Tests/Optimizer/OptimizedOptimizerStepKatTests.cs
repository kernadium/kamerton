using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Optimized.Optimizer;
using Kamerton.Optimized.Optimizer.Cohort;
using Kamerton.Optimized.Optimizer.State;
using Kamerton.OptimizerSupport;
using Kamerton.TensorPack;
using Kamerton.TestSupport.Optimizer;
using Xunit;

namespace Kamerton.Optimized.Tests.Optimizer;

/// <summary>The shared optimizer-step known answers, applied by the optimized engine's optimizer.</summary>
public sealed class OptimizedOptimizerStepKatTests : OptimizerStepKatSuite
{
    internal override StepDigests[] ApplySteps(
        ModelConfiguration model,
        OptimizerConfiguration optimizer,
        string[][] frozenCohorts
    )
    {
        StepDigests[] multiWorker = ApplyStepsWithWorkerCount(model, optimizer, frozenCohorts, workerCount: 4);
        StepDigests[] singleWorker = ApplyStepsWithWorkerCount(model, optimizer, frozenCohorts, workerCount: 1);
        AssertIdentical(singleWorker, multiWorker);
        return multiWorker;
    }

    private static StepDigests[] ApplyStepsWithWorkerCount(
        ModelConfiguration model,
        OptimizerConfiguration optimizer,
        string[][] frozenCohorts,
        int workerCount
    )
    {
        ParameterShapePlan plan = ParameterShapePlan.Create(model);
        float[][] initial = new float[plan.Count][];
        for (int index = 0; index < initial.Length; index++)
        {
            initial[index] = StepInputs.Initial(plan[index].Shape.ElementCount);
        }

        OptimizerTestParameterSource source = new(plan, new string('1', 64), initial);
        OptimizerState state = OptimizerStateFactory.Create(optimizer, plan, source);
        StepDigests[] digests = new StepDigests[frozenCohorts.Length];
        for (int step = 0; step < digests.Length; step++)
        {
            OptimizerStepCandidate candidate = OptimizerStep.Apply(
                plan,
                optimizer,
                new OptimizerStepRequest(
                    source,
                    new StepGradientSource(plan, source.GenerationId, step),
                    state,
                    FreezeSelection.Create(OptimizerCohortLayout.Create(plan), frozenCohorts[step])
                ),
                new StepTransaction(plan, source, new string((char)('2' + step), 64)),
                workerCount: workerCount
            );
            source = (OptimizerTestParameterSource)candidate.ParameterSource;
            state = candidate.OptimizerState;
            digests[step] = new StepDigests(ParameterDigests(plan, source), StateRecordDigests(plan, state));
        }

        return digests;
    }

    private static void AssertIdentical(StepDigests[] expected, StepDigests[] actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int step = 0; step < expected.Length; step++)
        {
            Assert.Equal(expected[step].Parameters, actual[step].Parameters);
            Assert.Equal(expected[step].StateRecords, actual[step].StateRecords);
        }
    }

    private static Dictionary<string, string> ParameterDigests(
        ParameterShapePlan plan,
        OptimizerTestParameterSource source
    )
    {
        Dictionary<string, string> digests = [];
        float[][] values = source.Snapshot();
        for (int index = 0; index < values.Length; index++)
        {
            digests[plan[index].Name.CanonicalName] = Digest(MemoryMarshal.AsBytes(values[index].AsSpan()));
        }

        return digests;
    }

    private static Dictionary<string, string> StateRecordDigests(ParameterShapePlan plan, OptimizerState state)
    {
        Dictionary<string, string> digests = [];
        foreach (TensorPackRecord record in OptimizerStateRecords.CreateRecords(plan, state))
        {
            digests[record.Name] = Digest(record.Payload);
        }

        return digests;
    }

    private sealed class StepGradientSource(
        ParameterShapePlan plan,
        OptimizerParameterGenerationId sourceGeneration,
        int step
    ) : IOptimizerGradientSource
    {
        public int Count => plan.Count;

        public OptimizerParameterGenerationId SourceParameterGenerationId => sourceGeneration;

        public OptimizerRegistryEntryDescriptor GetDescriptor(int index)
        {
            ParameterShapeDescriptor descriptor = plan[index];
            return new OptimizerRegistryEntryDescriptor(descriptor.Name, descriptor.Shape);
        }

        public void CopyGradientBlock(int index, ulong elementOffset, Span<float> destination)
        {
            StepInputs
                .Gradient(plan[index].Shape.ElementCount, step)
                .AsSpan(checked((int)elementOffset), destination.Length)
                .CopyTo(destination);
        }
    }

    private sealed class StepTransaction : IOptimizerParameterUpdateTransaction
    {
        private readonly ParameterShapePlan plan;
        private readonly float[][] candidateValues;
        private readonly string nextGeneration;

        internal StepTransaction(ParameterShapePlan plan, OptimizerTestParameterSource source, string nextGeneration)
        {
            this.plan = plan;
            this.nextGeneration = nextGeneration;
            SourceParameterGenerationId = source.GenerationId;
            candidateValues = source.Snapshot();
        }

        public OptimizerParameterGenerationId SourceParameterGenerationId { get; }

        public void WriteParameterBlock(int parameterIndex, ulong elementOffset, ReadOnlySpan<float> values)
        {
            values.CopyTo(candidateValues[parameterIndex].AsSpan(checked((int)elementOffset), values.Length));
        }

        public IOptimizerParameterSource Complete(OptimizerParameterGenerationId? resetGeneration = null)
        {
            return new OptimizerTestParameterSource(plan, resetGeneration?.Value ?? nextGeneration, candidateValues);
        }
    }
}
