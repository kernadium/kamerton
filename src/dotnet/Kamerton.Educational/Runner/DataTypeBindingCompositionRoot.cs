using System;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Runner.Executions;

namespace Kamerton.Educational.Runner;

/// <summary>Composes authenticated runner authority behind the data-type-owned port.</summary>
internal sealed class DataTypeBindingCompositionRoot : IDataTypeBindingPort
{
    internal const string ConversionTupleUnsupported = "conversion_tuple_unsupported";
    internal const string MaterializationNotPermitted = "layout_materialization_not_permitted";
    internal const string StableCapabilityFalse = "implementation_capability_false";

    private readonly bool conversionCapability;
    private readonly ElementDType destinationDType;
    private readonly string? authenticatedMaterializationPermissionBinding;
    private readonly TensorMaterializationRequest? authenticatedMaterializationRequest;
    private readonly string providerIdentity;

    private DataTypeBindingCompositionRoot(
        string providerIdentity,
        ElementDType destinationDType,
        bool conversionCapability,
        TensorMaterializationRequest? authenticatedMaterializationRequest,
        string? authenticatedMaterializationPermissionBinding
    )
    {
        this.providerIdentity = providerIdentity;
        this.destinationDType = destinationDType;
        this.conversionCapability = conversionCapability;
        this.authenticatedMaterializationRequest = authenticatedMaterializationRequest;
        this.authenticatedMaterializationPermissionBinding = authenticatedMaterializationPermissionBinding;
    }

    internal static DataTypeBindingCompositionRoot CreateProduction(ValidatedExecutionConfiguration execution)
    {
        return FromCapabilitiesForComposition(execution, conversionCapability: true);
    }

    internal static DataTypeBindingCompositionRoot FromCapabilitiesForComposition(
        ValidatedExecutionConfiguration execution,
        bool conversionCapability
    )
    {
        return Compose(execution, conversionCapability, null, null);
    }

    internal static DataTypeBindingCompositionRoot FromCapabilitiesWithMaterializationGrantForComposition(
        ValidatedExecutionConfiguration execution,
        bool conversionCapability,
        TensorMaterializationRequest authenticatedMaterializationRequest,
        string authenticatedMaterializationPermissionBinding
    )
    {
        ArgumentNullException.ThrowIfNull(authenticatedMaterializationRequest);
        return Compose(
            execution,
            conversionCapability,
            authenticatedMaterializationRequest,
            TensorMaterializationContract.RequireToken(
                authenticatedMaterializationPermissionBinding,
                nameof(authenticatedMaterializationPermissionBinding)
            )
        );
    }

    private static DataTypeBindingCompositionRoot Compose(
        ValidatedExecutionConfiguration execution,
        bool conversionCapability,
        TensorMaterializationRequest? authenticatedMaterializationRequest,
        string? authenticatedMaterializationPermissionBinding
    )
    {
        ArgumentNullException.ThrowIfNull(execution);
        ExecutionConfiguration resolved = ExecutionConfigurationMapper.ToProtocol(execution);
        _ = ScalarConversionKatFixture.Identity;
        return new DataTypeBindingCompositionRoot(
            DataTypeBindingTokens.RequireRegistryIdentity(resolved.ProviderId, "Provider identity"),
            DataTypeBindingTokens.RequireDType(resolved.ComputeDtype),
            conversionCapability,
            authenticatedMaterializationRequest,
            authenticatedMaterializationPermissionBinding
        );
    }

    internal DataTypeBindingResolution<ConversionBindingResult> ResolveConfiguredConversion()
    {
        return ResolveDerivedConversion(ElementDType.Binary64);
    }

    internal DataTypeBindingResolution<ConversionBindingResult> ResolveTensorConversion(TensorView source)
    {
        ArgumentNullException.ThrowIfNull(source);
        return ResolveDerivedConversion(source.ElementDType);
    }

    internal DataTypeBindingResolution<MaterializationAuthorizationCapability> ResolveMaterializationAuthorization(
        TensorMaterializationRequest request
    )
    {
        ArgumentNullException.ThrowIfNull(request);
        TensorMaterializationRequest? expectedRequest = authenticatedMaterializationRequest;
        string? permissionBinding = authenticatedMaterializationPermissionBinding;
        if (expectedRequest is null || permissionBinding is null)
        {
            return DataTypeBindingResolution<MaterializationAuthorizationCapability>.CapabilityRefused(
                MaterializationNotPermitted,
                TensorMaterializationContract.PermissionRuleReference
            );
        }

        MaterializationAuthorizationCapability capability = MaterializationAuthorizationCapability.AdmitRunnerGrant(
            expectedRequest,
            request,
            providerIdentity,
            providerIdentity,
            permissionBinding
        );
        return DataTypeBindingResolution<MaterializationAuthorizationCapability>.Supported(capability);
    }

    DataTypeBindingResolution<ConversionBindingResult> IDataTypeBindingPort.ResolveConversion(
        ConversionBindingRequest request
    )
    {
        ConversionBindingRequest authenticated = request
            ?? throw new DataTypeBindingAuthenticationException("Conversion binding request is missing.");
        if (authenticated.DestinationDType != destinationDType)
        {
            throw DataTypeBindingTokens.AuthenticationFailure(
                "Conversion request does not match the authenticated execution configuration."
            );
        }

        if (!TryResolveRoute(authenticated, out ResolvedConversionRouteIdentity resolvedIdentity))
        {
            return DataTypeBindingResolution<ConversionBindingResult>.CapabilityRefused(ConversionTupleUnsupported);
        }

        if (!conversionCapability)
        {
            return DataTypeBindingResolution<ConversionBindingResult>.CapabilityRefused(StableCapabilityFalse);
        }

        ConversionBindingResult result = ConversionBinding.AdmitResult(
            authenticated,
            authenticated,
            providerIdentity,
            providerIdentity,
            resolvedIdentity
        );
        return DataTypeBindingResolution<ConversionBindingResult>.Supported(result);
    }

    private DataTypeBindingResolution<ConversionBindingResult> ResolveDerivedConversion(ElementDType sourceDType)
    {
        ConversionBindingRequest request = ConversionBindingRequest.FromAuthenticatedTokens(
            ElementDTypeContract.GetId(sourceDType),
            ElementDTypeContract.GetId(destinationDType)
        );
        return ((IDataTypeBindingPort)this).ResolveConversion(request);
    }

    private static bool TryResolveRoute(ConversionBindingRequest request, out ResolvedConversionRouteIdentity identity)
    {
        ScalarConversionKatRouteIdentity? route = (request.SourceDType, request.DestinationDType) switch
        {
            (ElementDType.Binary64, ElementDType.Binary32) => ScalarConversionKatFixture.Binary32RouteIdentity,
            (ElementDType.Binary64, ElementDType.BFloat16) => ScalarConversionKatFixture.BFloat16RouteIdentity,
            _ => null,
        };
        identity = route is ScalarConversionKatRouteIdentity value
            ? new ResolvedConversionRouteIdentity(ScalarConversionKatFixture.Identity, value)
            : default;
        return route.HasValue;
    }
}
