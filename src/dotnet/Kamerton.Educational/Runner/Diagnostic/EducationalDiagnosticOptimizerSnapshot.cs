using System;
using System.Diagnostics.CodeAnalysis;
using System.Security.Cryptography;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.Diagnostics;
using Kamerton.Educational.Optimizer;
using Kamerton.Educational.Optimizer.Moments;
using Kamerton.Educational.Optimizer.Muon;
using Kamerton.Educational.Runner.Training;
using Kamerton.OptimizerSupport;

namespace Kamerton.Educational.Runner.Diagnostic;

internal sealed class EducationalDiagnosticOptimizerSnapshot : IReadOnlyDiagnosticOptimizerSnapshot
{
    private readonly DiagnosticNumericSeries? firstMomentCodebook;
    private readonly DiagnosticOptimizerParameterSnapshot?[] parameterStates;
    private readonly string? muonMomentumIdentity;

    private EducationalDiagnosticOptimizerSnapshot(
        string configurationSha256,
        string parameterGenerationId,
        string optimizerVariantId,
        DiagnosticOptimizerParameterSnapshot?[] parameterStates,
        DiagnosticNumericSeries? firstMomentCodebook,
        string? muonMomentumIdentity
    )
    {
        ConfigurationSha256 = configurationSha256;
        ParameterGenerationId = parameterGenerationId;
        OptimizerVariantId = optimizerVariantId;
        this.parameterStates = parameterStates;
        this.firstMomentCodebook = firstMomentCodebook;
        this.muonMomentumIdentity = muonMomentumIdentity;
        SnapshotIdentitySha256 = DiagnosticEvidenceIdentity.Compute(
            "kamerton.educational-diagnostic-optimizer-snapshot/v1",
            configurationSha256,
            parameterGenerationId,
            AppendContent
        );
    }

    public string ConfigurationSha256 { get; }

    public string OptimizerVariantId { get; }

    public string ParameterGenerationId { get; }

    public string SnapshotIdentitySha256 { get; }

    internal static EducationalDiagnosticOptimizerSnapshot Capture(
        AdmittedConfiguration configuration,
        EducationalTrainingSnapshot trainingSnapshot
    )
    {
        OptimizerConfiguration optimizerConfiguration = configuration.OptimizerConfiguration
            ?? throw new DiagnosticException("Diagnostic optimizer snapshot requires a training configuration.");
        ParameterShapePlan plan = ParameterShapePlan.Create(configuration.ModelConfiguration);
        if (
            trainingSnapshot.OptimizerState.Payload.Count != plan.Count
            || trainingSnapshot.OptimizerState.ParameterGenerationId.Value
                != trainingSnapshot.Parameters.ParameterGenerationId.Value
            || trainingSnapshot.OptimizerState.OptimizerVariant != optimizerConfiguration.OptimizerVariant
        )
        {
            throw new DiagnosticException("Diagnostic optimizer inventory disagrees with the graph generation.");
        }

        OptimizerCohortLayout cohortLayout = OptimizerCohortLayout.Create(plan);
        ReadOnlySpan<float> firstProducts = trainingSnapshot.OptimizerState.CohortAges.FirstBetaProduct;
        ReadOnlySpan<float> secondProducts = trainingSnapshot.OptimizerState.CohortAges.SecondBetaProduct;
        if (
            checked((ulong)firstProducts.Length) != cohortLayout.CohortCount
            || secondProducts.Length != firstProducts.Length
        )
        {
            throw new DiagnosticException("Diagnostic optimizer cohort inventory disagrees with the graph plan.");
        }

        DiagnosticOptimizerParameterSnapshot?[] states = new DiagnosticOptimizerParameterSnapshot?[plan.Count];
        bool anyQ8 = false;
        for (int parameterIndex = 0; parameterIndex < plan.Count; parameterIndex++)
        {
            OptimizerParameterMomentState moments = trainingSnapshot.OptimizerState.Payload[parameterIndex];
            if (!moments.HasSecondMoment)
            {
                // Existing registered raw fields describe AdamW moments and hypothetical AdamW updates.
                // Missing those fields is NoEvidence, never a fabricated Muon second moment or AdamW law.
                continue;
            }
            bool firstUsesQ8 = moments.FirstMoment is BlockwiseQ8MomentStorage;
            bool secondUsesQ8 = moments.SecondMoment is BlockwiseQ8MomentStorage;
            if (firstUsesQ8 != secondUsesQ8)
            {
                throw new DiagnosticException("Diagnostic optimizer moment representations are inconsistent.");
            }

            bool usesQ8 = firstUsesQ8;
            anyQ8 |= usesQ8;
            (DiagnosticNumericSeries firstBeta, DiagnosticNumericSeries secondBeta) = CaptureProducts(
                cohortLayout,
                parameterIndex,
                checked((int)plan[parameterIndex].Shape.ElementCount),
                firstProducts,
                secondProducts
            );
            states[parameterIndex] = new DiagnosticOptimizerParameterSnapshot(
                CaptureMoment(moments.FirstMoment),
                CaptureMoment(moments.SecondMoment),
                firstBeta,
                secondBeta,
                usesQ8
            );
        }

        DiagnosticNumericSeries? codebook = anyQ8 ? CaptureCodebook() : null;
        return new EducationalDiagnosticOptimizerSnapshot(
            configuration.ConfigurationSha256,
            trainingSnapshot.Parameters.ParameterGenerationId.Value,
            OptimizerVariantContract.GetId(optimizerConfiguration.OptimizerVariant),
            states,
            codebook,
            OptimizerVariantContract.IsMuon(optimizerConfiguration.OptimizerVariant)
                ? MuonMomentumIdentity.Capture(plan, trainingSnapshot.OptimizerState)
                : null
        );
    }

    public bool TryGetFirstMomentCodebook([NotNullWhen(true)] out DiagnosticNumericSeries? values) =>
        DiagnosticNumericEvidence.TryGet(firstMomentCodebook, out values);

    public bool TryGetParameterState(
        int parameterIndex,
        [NotNullWhen(true)] out DiagnosticOptimizerParameterSnapshot? values
    ) => DiagnosticNumericEvidence.TryGet(parameterStates, parameterIndex, out values);

    private static (
        DiagnosticNumericSeries FirstBetaProduct,
        DiagnosticNumericSeries SecondBetaProduct
    ) CaptureProducts(
        OptimizerCohortLayout cohortLayout,
        int parameterIndex,
        int elementCount,
        ReadOnlySpan<float> firstProducts,
        ReadOnlySpan<float> secondProducts
    )
    {
        return DiagnosticNumericEvidence.Products(elementCount, firstProducts, secondProducts, elementIndex =>
            cohortLayout.GetCohortOrdinal(parameterIndex, elementIndex)
        );
    }

    private static DiagnosticNumericSeries CaptureMoment(OptimizerMomentStorage storage)
    {
        if (!ParameterMoments.TryToBinary32(storage, out float[]? logical))
        {
            throw new DiagnosticException("Diagnostic optimizer storage is outside the closed state registry.");
        }
        return DiagnosticNumericEvidence.Series(logical);
    }

    private static DiagnosticNumericSeries CaptureCodebook()
    {
        return DiagnosticNumericEvidence.Series(OptimizerQ8Codebooks.SignedFirstMomentTable);
    }

    private void AppendContent(IncrementalHash hash)
    {
        DiagnosticEvidenceIdentity.AppendText(hash, OptimizerVariantId);
        if (muonMomentumIdentity is not null)
        {
            DiagnosticEvidenceIdentity.AppendText(hash, muonMomentumIdentity);
        }
        if (firstMomentCodebook is not null)
        {
            DiagnosticEvidenceIdentity.AppendSeries(hash, "signed_first_moment_codebook", firstMomentCodebook);
        }

        for (int parameterIndex = 0; parameterIndex < parameterStates.Length; parameterIndex++)
        {
            DiagnosticOptimizerParameterSnapshot? state = parameterStates[parameterIndex];
            if (state is null)
            {
                DiagnosticEvidenceIdentity.AppendText(hash, "muon_momentum_not_adamw_moments");
                continue;
            }
            DiagnosticEvidenceIdentity.AppendText(hash, state.UsesBlockwiseQ8 ? "blockwise_q8" : "binary32");
            DiagnosticEvidenceIdentity.AppendSeries(hash, string.Concat("first:", parameterIndex), state.FirstMoment);
            DiagnosticEvidenceIdentity.AppendSeries(hash, string.Concat("second:", parameterIndex), state.SecondMoment);
            DiagnosticEvidenceIdentity.AppendSeries(
                hash,
                string.Concat("first_beta_product:", parameterIndex),
                state.FirstBetaProduct
            );
            DiagnosticEvidenceIdentity.AppendSeries(
                hash,
                string.Concat("second_beta_product:", parameterIndex),
                state.SecondBetaProduct
            );
        }
    }
}
