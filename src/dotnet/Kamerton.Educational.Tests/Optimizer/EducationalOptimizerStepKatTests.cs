using System.Collections.Generic;
using System.Runtime.InteropServices;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Engine;
using Kamerton.Educational.Engine.Parameter;
using Kamerton.Educational.Optimizer;
using Kamerton.Educational.Optimizer.State;
using Kamerton.Educational.Runner.Optimizer;
using Kamerton.TensorPack;
using Kamerton.TestSupport.Optimizer;

namespace Kamerton.Educational.Tests.Optimizer;

/// <summary>The shared optimizer-step known answers, applied by the educational engine's optimizer.</summary>
public sealed class EducationalOptimizerStepKatTests : OptimizerStepKatSuite
{
    internal override StepDigests[] ApplySteps(
        ModelConfiguration model,
        OptimizerConfiguration optimizer,
        string[][] frozenCohorts
    )
    {
        ParameterShapePlan plan = ParameterShapePlan.Create(model);
        ParameterRegistry parameters = InitialRegistry(plan);
        OptimizerState state = OptimizerStateFactory.Create(
            optimizer,
            plan,
            new OptimizerParameterSourceAdapter(parameters)
        );
        EducationalOptimizer engine = new(optimizer, plan);
        StepDigests[] digests = new StepDigests[frozenCohorts.Length];
        for (int step = 0; step < digests.Length; step++)
        {
            OptimizerStepCandidate candidate = engine.Step(
                new(
                    new OptimizerParameterSourceAdapter(parameters),
                    new OptimizerGradientSourceAdapter(GradientRegistry.Create(parameters, Gradients(plan, step))),
                    state,
                    FreezeSelection.Create(OptimizerCohortLayout.Create(plan), frozenCohorts[step])
                ),
                new OptimizerParameterUpdateTransactionAdapter(parameters)
            );
            parameters = ((OptimizerParameterSourceAdapter)candidate.ParameterSource).Registry;
            state = candidate.OptimizerState;
            digests[step] = new StepDigests(ParameterDigests(parameters), StateRecordDigests(plan, state));
        }

        return digests;
    }

    private static ParameterRegistry InitialRegistry(ParameterShapePlan plan)
    {
        ParameterRegistryEntry[] entries = new ParameterRegistryEntry[plan.Count];
        for (int index = 0; index < entries.Length; index++)
        {
            ParameterShapeDescriptor descriptor = plan[index];
            entries[index] = new ParameterRegistryEntry(
                descriptor.Name,
                TensorView.AdmitContiguous(
                    StepInputs.Initial(descriptor.Shape.ElementCount),
                    descriptor.Shape,
                    ElementDType.Binary32
                )
            );
        }

        return ParameterRegistry.CreateUpdated(entries);
    }

    private static List<GradientRegistryCandidate> Gradients(ParameterShapePlan plan, int step)
    {
        List<GradientRegistryCandidate> candidates = [with(plan.Count)];
        for (int index = 0; index < plan.Count; index++)
        {
            ParameterShapeDescriptor descriptor = plan[index];
            candidates.Add(
                new GradientRegistryCandidate(
                    descriptor.Name,
                    TensorView.AdmitContiguous(
                        StepInputs.Gradient(descriptor.Shape.ElementCount, step),
                        descriptor.Shape,
                        ElementDType.Binary32
                    )
                )
            );
        }

        return candidates;
    }

    private static Dictionary<string, string> ParameterDigests(ParameterRegistry parameters)
    {
        Dictionary<string, string> digests = [];
        foreach (ParameterRegistryEntry entry in parameters)
        {
            digests[entry.Name.CanonicalName] = Digest(MemoryMarshal.AsBytes(entry.Tensor.GetReadOnlyStorage<float>()));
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
}
