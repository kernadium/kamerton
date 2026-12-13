using System;
using System.Collections.Generic;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.Diagnostics;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Engine;
using Kamerton.Educational.Engine.ActivationCaches;
using Kamerton.Educational.Engine.Graph;
using Kamerton.Educational.Runner.Training;
using Kamerton.Educational.Tests.Neurons.ResetOperations;
using Kamerton.Educational.Tests.TrainingState;

namespace Kamerton.Educational.Tests.Diagnostic;

internal static class DiagnosticOperationTestData
{
    internal static EducationalDiagnosticRuntimeEvidence RuntimeEvidence(TrainingStateFixture fixture)
    {
        ModelConfiguration configuration = fixture.Operation.Configuration.ModelConfiguration;
        EducationalTrainingSnapshot snapshot = fixture.State.Snapshot;
        ValidatedExecutionConfiguration execution = new(EducationalExecutionProfile.Fp32Diagnostic);
        ActivationCache cache = GraphForward
            .Execute(
                configuration,
                fixture.Operation.Configuration.WorkloadConfiguration!,
                ComputeParameterRegistry.Create(
                    configuration,
                    snapshot.Parameters,
                    execution,
                    new Model(configuration, execution.Profile)
                ),
                Matrix(
                    fixture.Operation.Configuration.WorkloadConfiguration!.BatchSize,
                    configuration.InputWidth,
                    0.25F
                ),
                "diagnostic-batch",
                execution
            )
            .ActivationCache;
        TensorView[] neuronGradients =
        [
            Matrix(
                fixture.Operation.Configuration.WorkloadConfiguration!.BatchSize,
                configuration.IntermediateWidth,
                0.5F
            ),
        ];
        TensorView[] layerGradients = new TensorView[configuration.BlockCount + 1];
        for (int layerOrdinal = 0; layerOrdinal < layerGradients.Length; layerOrdinal++)
        {
            int width = layerOrdinal == configuration.BlockCount ? configuration.OutputWidth : configuration.ModelWidth;
            layerGradients[layerOrdinal] = Matrix(
                fixture.Operation.Configuration.WorkloadConfiguration!.BatchSize,
                width,
                0.125F
            );
        }

        return new EducationalDiagnosticRuntimeEvidence(
            cache.BatchIdentity,
            cache,
            neuronGradients,
            layerGradients,
            TrainingStateTestData.CreateGradients(snapshot.Parameters),
            Vector(fixture.Operation.Configuration.WorkloadConfiguration!.BatchSize, 1.0F),
            NormalizationOutputGradients: null
        );
    }

    internal static EducationalTrainingState State(NeuronResetOperationFixture fixture)
    {
        NeuronResetGenerationLedger ledger = NeuronResetGenerationLedgerCodec.Decode(
            fixture.Plan,
            fixture.InitialLedgerPayload
        );
        return new EducationalTrainingState(
            fixture.Configuration,
            fixture.Parameters,
            fixture.State,
            ledger,
            fixture.InitializationRecord
        );
    }

    internal static DiagnosticResetPlan Plan(NeuronResetOperationFixture fixture, NeuronCoordinate[] coordinates)
    {
        NeuronCoordinate[] selections = new NeuronCoordinate[coordinates.Length];
        for (int index = 0; index < selections.Length; index++)
        {
            selections[index] = new NeuronCoordinate(
                coordinates[index].BlockNumber,
                coordinates[index].IntermediateIndex
            );
        }

        return new DiagnosticResetPlan(
            fixture.Configuration.ConfigurationSha256,
            new string('e', 64),
            NeuronResetOperationTestData.PolicyIdentity,
            selections
        );
    }

    private static TensorView Matrix(int rows, int columns, float value)
    {
        float[] values = new float[checked(rows * columns)];
        Array.Fill(values, value);
        return TensorView.AdmitContiguous(
            values,
            new TensorShape([(ulong)rows, (ulong)columns]),
            ElementDType.Binary32
        );
    }

    private static TensorView Vector(int elementCount, float value)
    {
        float[] values = new float[elementCount];
        Array.Fill(values, value);
        return TensorView.AdmitContiguous(values, new TensorShape([(ulong)elementCount]), ElementDType.Binary32);
    }
}

internal sealed class FixedDiagnosticResetPolicy(IReadOnlyList<NeuronCoordinate> selections) : IDiagnosticResetPolicy
{
    public string PolicyIdentitySha256 => NeuronResetOperationTestData.PolicyIdentity;

    public IReadOnlyList<NeuronCoordinate> Select(DiagnosticInspection inspection)
    {
        ArgumentNullException.ThrowIfNull(inspection);
        return selections;
    }
}
