using System;
using System.Diagnostics.CodeAnalysis;
using System.Numerics;
using System.Security.Cryptography;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.Diagnostics;
using Kamerton.Optimized.Configuration;
using Kamerton.Optimized.Optimizer.Cohort;
using Kamerton.Optimized.Optimizer.Q8;
using Kamerton.Optimized.Runner.Training;
using Kamerton.OptimizerSupport;

namespace Kamerton.Optimized.Runner.Diagnostic;

/// <summary>Detached logical moments from the actual native physical codec and exact cohort products.</summary>
internal sealed class OptimizedDiagnosticOptimizerSnapshot : IReadOnlyDiagnosticOptimizerSnapshot
{
    private readonly DiagnosticOptimizerParameterSnapshot[] parameterStates;
    private readonly DiagnosticNumericSeries? firstMomentCodebook;

    private OptimizedDiagnosticOptimizerSnapshot(
        string configurationSha256,
        string generationId,
        string variant,
        DiagnosticOptimizerParameterSnapshot[] states,
        DiagnosticNumericSeries? codebook
    )
    {
        ConfigurationSha256 = configurationSha256;
        ParameterGenerationId = generationId;
        OptimizerVariantId = variant;
        parameterStates = states;
        firstMomentCodebook = codebook;
        SnapshotIdentitySha256 = DiagnosticEvidenceIdentity.Compute(
            "kamerton.optimized-diagnostic-optimizer-snapshot/v1",
            configurationSha256,
            generationId,
            AppendContent
        );
    }

    public string ConfigurationSha256 { get; }
    public string ParameterGenerationId { get; }
    public string OptimizerVariantId { get; }
    public string SnapshotIdentitySha256 { get; }

    internal static OptimizedDiagnosticOptimizerSnapshot Capture<TStorage>(
        AdmittedConfiguration configuration,
        OptimizedTrainingSnapshot<TStorage> snapshot
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        ArgumentNullException.ThrowIfNull(configuration);
        ArgumentNullException.ThrowIfNull(snapshot);
        OptimizerConfiguration optimizer = configuration.OptimizerConfiguration
            ?? throw new DiagnosticException(
                "Diagnostic optimizer snapshot requires an admitted optimizer configuration."
            );
        ParameterShapePlan plan = ParameterShapePlan.Create(configuration.ModelConfiguration);
        RequireSnapshot(configuration, snapshot, optimizer, plan);
        OptimizerCohortLayout layout = OptimizerCohortLayout.Create(plan);
        ReadOnlySpan<float> first = snapshot.OptimizerState.CohortAges.FirstBetaProduct;
        ReadOnlySpan<float> second = snapshot.OptimizerState.CohortAges.SecondBetaProduct;
        if ((ulong)first.Length != layout.CohortCount || first.Length != second.Length)
        {
            throw new DiagnosticException(
                "Diagnostic optimizer cohort inventory must match the native parameter plan."
            );
        }
        DiagnosticOptimizerParameterSnapshot[] states = new DiagnosticOptimizerParameterSnapshot[plan.Count];
        bool anyQ8 = false;
        for (int index = 0; index < plan.Count; index++)
        {
            OptimizerParameterMomentState moments = snapshot.OptimizerState.Payload[index];
            bool q8 = RequireMomentPair(moments, plan[index]);
            anyQ8 |= q8;
            int parameterIndex = index;
            (DiagnosticNumericSeries firstBeta, DiagnosticNumericSeries secondBeta) =
                DiagnosticNumericEvidence.Products(
                    checked((int)plan[index].Shape.ElementCount),
                    first,
                    second,
                    element => layout.GetCohortOrdinal(parameterIndex, element)
                );
            states[index] = new(
                CaptureMoment(moments.FirstMoment),
                CaptureMoment(moments.SecondMoment),
                firstBeta,
                secondBeta,
                q8
            );
        }
        DiagnosticNumericSeries? codebook = anyQ8
            ? DiagnosticNumericEvidence.Series(OptimizerQ8Codebooks.SignedFirstMomentTable)
            : null;
        return new(
            configuration.ConfigurationSha256,
            snapshot.Parameters.ParameterGenerationId.Value,
            OptimizerVariantContract.GetId(optimizer.OptimizerVariant),
            states,
            codebook
        );
    }

    public bool TryGetFirstMomentCodebook([NotNullWhen(true)] out DiagnosticNumericSeries? values) =>
        DiagnosticNumericEvidence.TryGet(firstMomentCodebook, out values);

    public bool TryGetParameterState(
        int parameterIndex,
        [NotNullWhen(true)] out DiagnosticOptimizerParameterSnapshot? values
    ) => DiagnosticNumericEvidence.TryGet(parameterStates, parameterIndex, out values);

    private static void RequireSnapshot<TStorage>(
        AdmittedConfiguration configuration,
        OptimizedTrainingSnapshot<TStorage> snapshot,
        OptimizerConfiguration optimizer,
        ParameterShapePlan plan
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        if (
            configuration.ConfigurationSha256 != snapshot.SourceConfigurationSha256
            || snapshot.OptimizerState.Payload.Count != plan.Count
            || snapshot.Parameters.Count != plan.Count
            || snapshot.OptimizerState.ParameterGenerationId.Value != snapshot.Parameters.ParameterGenerationId.Value
            || snapshot.OptimizerState.OptimizerVariant != optimizer.OptimizerVariant
        )
        {
            throw new DiagnosticException(
                "Diagnostic optimizer evidence must join exact native configuration, generation and variant."
            );
        }
    }

    private static bool RequireMomentPair(OptimizerParameterMomentState moments, ParameterShapeDescriptor descriptor)
    {
        bool firstQ8 = moments.FirstMoment is BlockwiseQ8MomentStorage;
        bool secondQ8 = moments.SecondMoment is BlockwiseQ8MomentStorage;
        return
            firstQ8 != secondQ8
            || moments.Name != descriptor.Name
            || !moments.FirstMoment.Shape.Equals(descriptor.Shape)
            ? throw new DiagnosticException(
                "Diagnostic optimizer names, shapes and physical moment pair must match the native plan."
            )
            : firstQ8;
    }

    private static DiagnosticNumericSeries CaptureMoment(OptimizerMomentStorage storage)
    {
        float[] logical = storage switch
        {
            Binary32MomentStorage binary32 => binary32.Values.ToArray(),
            BlockwiseQ8MomentStorage q8 => OptimizerQ8MomentTraversal.Decode<OptimizerQ8Binary32Arithmetic>(q8),
            _ => throw new DiagnosticException(
                "Diagnostic optimizer storage must use its admitted fp32 or q8 representation."
            ),
        };
        return DiagnosticNumericEvidence.Series(logical);
    }

    private void AppendContent(IncrementalHash hash)
    {
        DiagnosticEvidenceIdentity.AppendText(hash, OptimizerVariantId);
        if (firstMomentCodebook is not null)
        {
            DiagnosticEvidenceIdentity.AppendSeries(hash, "signed_first_moment_codebook", firstMomentCodebook);
        }
        for (int index = 0; index < parameterStates.Length; index++)
        {
            DiagnosticOptimizerParameterSnapshot state = parameterStates[index];
            DiagnosticEvidenceIdentity.AppendText(hash, state.UsesBlockwiseQ8 ? "blockwise_q8" : "binary32");
            DiagnosticEvidenceIdentity.AppendSeries(hash, string.Concat("first:", index), state.FirstMoment);
            DiagnosticEvidenceIdentity.AppendSeries(hash, string.Concat("second:", index), state.SecondMoment);
            DiagnosticEvidenceIdentity.AppendSeries(
                hash,
                string.Concat("first_beta_product:", index),
                state.FirstBetaProduct
            );
            DiagnosticEvidenceIdentity.AppendSeries(
                hash,
                string.Concat("second_beta_product:", index),
                state.SecondBetaProduct
            );
        }
    }
}
