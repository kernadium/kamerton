using System;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Runner.Executions;
using Kamerton.RunnerSupport;

namespace Kamerton.Educational.Runner.Capability;

/// <summary>Observes actual first and repeated predictions through the public educational model owner.</summary>
internal static class ResidentForwardObservation
{
    internal static bool Observe(ExecutionConfiguration route)
    {
        return Observe(route, static (owner, workload, input, identity) => owner.Predict(workload, input, identity));
    }

    internal static bool Observe(
        ExecutionConfiguration route,
        Func<EducationalExecution, WorkloadConfiguration, TensorView, string, TensorView> predict
    )
    {
        // Derived probe fixture: a small nontrivial neuron graph and exactly
        // representable inputs; it is neither a golden nor numerical qualification.
        EducationalExecution owner = EducationalExecution.CreateGraph(
            modelConfiguration: ResidentForwardProbe.Model,
            executionConfiguration: route,
            parameters: ResidentForwardProbe.Parameters(
                static (values, dimensions) =>
                    TensorView.CopyFrom<float>(values, new TensorShape(dimensions), ElementDType.Binary32)
            )
        );
        TensorView[] inputs = ResidentForwardProbe.Inputs(
            static (values, dimensions) =>
                TensorView.CopyFrom<float>(values, new TensorShape(dimensions), ElementDType.Binary32)
        );
        WorkloadConfiguration workload = new(1, null);
        TensorView first = predict(owner, workload, inputs[0], "resident-first");
        TensorView second = predict(owner, workload, inputs[1], "resident-second");
        TensorView repeatedFirst = predict(owner, workload, inputs[0], "resident-repeat-first");
        TensorView repeatedSecond = predict(owner, workload, inputs[1], "resident-repeat-second");
        if (ReferenceEquals(first, repeatedFirst) || ReferenceEquals(second, repeatedSecond))
        {
            throw new InvalidOperationException(
                "Resident prediction returned a prior result instead of executing the graph."
            );
        }
        return true;
    }
}
