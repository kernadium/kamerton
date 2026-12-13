using System;
using System.Collections.Generic;
using Kamerton.Contracts.V1.OptimizerArtifacts;

namespace Kamerton.OptimizerSupport.Reset;

/// <summary>
/// One privately owned decoded slice whose construction proves the complete reset-material
/// boundary was authenticated.
/// </summary>
internal sealed class AuthenticatedNeuronResetSlice
{
    private readonly float[] downProjectionColumn;
    private readonly float[] gateProjectionRow;
    private readonly float[] upProjectionRow;

    private AuthenticatedNeuronResetSlice(
        NeuronResetSelection selection,
        float[] upProjectionRow,
        float[] gateProjectionRow,
        float[] downProjectionColumn
    )
    {
        Selection = selection;
        this.upProjectionRow = upProjectionRow;
        this.gateProjectionRow = gateProjectionRow;
        this.downProjectionColumn = downProjectionColumn;
    }

    internal ReadOnlySpan<float> DownProjectionColumn => downProjectionColumn;

    internal ReadOnlySpan<float> GateProjectionRow => gateProjectionRow;

    internal NeuronResetSelection Selection { get; }

    internal ReadOnlySpan<float> UpProjectionRow => upProjectionRow;

    /// <summary>
    /// The result checks that are the same in every engine: the request's own authentication, then
    /// the provider result's echo, identity, inventory and selection-binding checks around the
    /// decoding. Each engine supplies, through TMaterial, its decoding of one slice's tensors against
    /// its own parameter plan. Nested here, it is the only code that can construct an authenticated
    /// slice.
    /// </summary>
    /// <typeparam name="TPlan">The engine's parameter-shape plan.</typeparam>
    /// <typeparam name="TLayout">The engine's admitted update-cohort layout.</typeparam>
    /// <typeparam name="TMaterial">The engine's own reset-material rules.</typeparam>
    internal static class Authentication<TPlan, TLayout, TMaterial>
        where TPlan : class
        where TLayout : class, IOptimizerEngineCohortLayout<TPlan, TLayout>
        where TMaterial : INeuronResetEngineMaterial<TPlan, TLayout>
    {
        /// <summary>
        /// Authenticates the provider's result against its request and decodes every slice, in request
        /// order, through the engine's decoder.
        /// </summary>
        internal static IReadOnlyList<AuthenticatedNeuronResetSlice> AuthenticateAndDecodeResult(
            TPlan parameterPlan,
            OptimizerParameterGenerationId currentParameterGenerationId,
            NeuronResetMaterialRequest request,
            NeuronResetMaterialResult result
        )
        {
            NeuronResetMaterialRequestAuthentication<TPlan, TLayout, TMaterial>.Authenticate(
                parameterPlan,
                currentParameterGenerationId,
                request
            );
            ArgumentNullException.ThrowIfNull(result);
            if (!result.Request.Equals(request))
            {
                throw new OptimizerException("Reset provider did not echo the exact request.");
            }

            RequireResultIdentities(request, result);
            if (result.Slices.Count != request.Selections.Count)
            {
                throw new OptimizerException("Reset provider slice inventory mismatch.");
            }

            INeuronResetSliceDecoder decoder = TMaterial.CreateSliceDecoder(parameterPlan);
            AuthenticatedNeuronResetSlice[] decoded = new AuthenticatedNeuronResetSlice[result.Slices.Count];
            for (int index = 0; index < decoded.Length; index++)
            {
                NeuronResetSelection expectedSelection = request.Selections[index];
                NeuronResetSliceMaterial material = result.Slices[index];
                if (material.Selection != expectedSelection)
                {
                    throw new OptimizerException("Reset provider selection binding mismatch.");
                }

                DecodedNeuronResetTensors tensors = decoder.Decode(expectedSelection, material);
                decoded[index] = new AuthenticatedNeuronResetSlice(
                    expectedSelection,
                    tensors.UpProjectionRow,
                    tensors.GateProjectionRow,
                    tensors.DownProjectionColumn
                );
            }

            return Array.AsReadOnly(decoded);
        }

        private static void RequireResultIdentities(
            NeuronResetMaterialRequest request,
            NeuronResetMaterialResult result
        )
        {
            if (
                !string.Equals(
                    result.ProviderIdentity,
                    NeuronResetMaterialContract.ProviderIdentity,
                    StringComparison.Ordinal
                )
            )
            {
                throw new OptimizerException("Reset provider identity mismatch.");
            }

            if (!string.Equals(result.SeedIdentity, request.ParameterSeedIdentity, StringComparison.Ordinal))
            {
                throw new OptimizerException("Reset provider seed identity mismatch.");
            }

            if (
                !string.Equals(
                    result.RouteIdentity,
                    NeuronResetMaterialContract.RouteIdentity,
                    StringComparison.Ordinal
                )
            )
            {
                throw new OptimizerException("Reset provider route identity mismatch.");
            }

            string lineage = OptimizerStateArtifactCodec.RequireSha256(
                result.InitializationLineageIdentitySha256,
                "Reset provider initialization lineage"
            );
            if (!string.Equals(lineage, request.InitializationLineageIdentitySha256, StringComparison.Ordinal))
            {
                throw new OptimizerException("Reset provider initialization lineage mismatch.");
            }
        }
    }
}
