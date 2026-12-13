using Kamerton.Contracts.Semantics;

namespace Kamerton.Educational.DataType;

/// <summary>Immutable authenticated request for one scalar-conversion route.</summary>
internal sealed record ConversionBindingRequest
{
    private ConversionBindingRequest(ElementDType sourceDType, ElementDType destinationDType)
    {
        SourceDType = sourceDType;
        DestinationDType = destinationDType;
    }

    internal ElementDType DestinationDType { get; }

    internal ElementDType SourceDType { get; }

    internal static ConversionBindingRequest FromAuthenticatedTokens(
        string sourceDtypeToken,
        string destinationDtypeToken
    )
    {
        return new ConversionBindingRequest(
            DataTypeBindingTokens.RequireDType(sourceDtypeToken),
            DataTypeBindingTokens.RequireDType(destinationDtypeToken)
        );
    }
}

/// <summary>Complete authenticated asset and direct-route identity.</summary>
internal readonly record struct ResolvedConversionRouteIdentity(
    ScalarConversionKatIdentity AssetIdentity,
    ScalarConversionKatRouteIdentity RouteIdentity
);

/// <summary>Fully admitted provider result; its opaque binding is minted only after validation.</summary>
internal sealed class ConversionBindingResult
{
    internal ConversionBindingResult(
        ConversionBindingRequest exactRequestEcho,
        string providerIdentity,
        ResolvedConversionRouteIdentity resolvedRouteIdentity,
        ConversionBinding binding
    )
    {
        ExactRequestEcho = exactRequestEcho;
        ProviderIdentity = providerIdentity;
        ResolvedRouteIdentity = resolvedRouteIdentity;
        Binding = binding;
    }

    internal ConversionBinding Binding { get; }

    internal ConversionBindingRequest ExactRequestEcho { get; }

    internal string ProviderIdentity { get; }

    internal ResolvedConversionRouteIdentity ResolvedRouteIdentity { get; }
}

/// <summary>Opaque authenticated capability selecting one exact direct conversion.</summary>
internal sealed class ConversionBinding
{
    private readonly ResolvedConversionRouteIdentity resolvedIdentity;

    private ConversionBinding(ResolvedConversionRouteIdentity resolvedIdentity)
    {
        this.resolvedIdentity = resolvedIdentity;
    }

    internal static ConversionBindingResult AdmitResult(
        ConversionBindingRequest expectedRequest,
        ConversionBindingRequest exactRequestEcho,
        string expectedProviderIdentity,
        string actualProviderIdentity,
        ResolvedConversionRouteIdentity resolvedRouteIdentity
    )
    {
        ConversionBindingRequest authenticatedExpected = expectedRequest
            ?? throw DataTypeBindingTokens.AuthenticationFailure("Conversion binding request is missing.");
        ConversionBindingRequest authenticatedEcho = exactRequestEcho
            ?? throw DataTypeBindingTokens.AuthenticationFailure("Conversion binding request echo is missing.");
        DataTypeBindingTokens.RequireRegistryIdentity(expectedProviderIdentity, "Expected provider identity");
        DataTypeBindingTokens.RequireRegistryIdentity(actualProviderIdentity, "Actual provider identity");
        RequireExactRequestEcho(authenticatedExpected, authenticatedEcho);
        DataTypeBindingTokens.RequireEqual(expectedProviderIdentity, actualProviderIdentity, "provider identity");

        RequireResolvedIdentity(authenticatedExpected, resolvedRouteIdentity);
        ConversionBinding binding = new(resolvedRouteIdentity);
        return new ConversionBindingResult(authenticatedEcho, actualProviderIdentity, resolvedRouteIdentity, binding);
    }

    internal ResolvedConversionRouteIdentity CreateExecutedRouteDisclosure()
    {
        return resolvedIdentity;
    }

    internal bool IsBinary64ToBinary32()
    {
        return resolvedIdentity.RouteIdentity == ScalarConversionKatFixture.Binary32RouteIdentity;
    }

    internal void RequireBinary64ToBFloat16()
    {
        if (resolvedIdentity.RouteIdentity != ScalarConversionKatFixture.BFloat16RouteIdentity)
        {
            throw DataTypeBindingTokens.AuthenticationFailure("Conversion binding does not authorize fp64-to-bf16.");
        }
    }

    internal void RequireBinary64ToBinary32()
    {
        if (resolvedIdentity.RouteIdentity != ScalarConversionKatFixture.Binary32RouteIdentity)
        {
            throw DataTypeBindingTokens.AuthenticationFailure("Conversion binding does not authorize fp64-to-fp32.");
        }
    }

    private static void RequireResolvedIdentity(
        ConversionBindingRequest request,
        ResolvedConversionRouteIdentity actual
    )
    {
        ResolvedConversionRouteIdentity expected = request.DestinationDType switch
        {
            ElementDType.Binary32 => new ResolvedConversionRouteIdentity(
                ScalarConversionKatFixture.Identity,
                ScalarConversionKatFixture.Binary32RouteIdentity
            ),
            ElementDType.BFloat16 => new ResolvedConversionRouteIdentity(
                ScalarConversionKatFixture.Identity,
                ScalarConversionKatFixture.BFloat16RouteIdentity
            ),
            _ => throw DataTypeBindingTokens.AuthenticationFailure(
                "An unadmitted conversion tuple returned a successful route."
            ),
        };
        if (!(request.SourceDType == ElementDType.Binary64 && actual == expected))
        {
            throw DataTypeBindingTokens.AuthenticationFailure(
                "Resolved conversion asset or route identity is not exact."
            );
        }
    }

    private static void RequireExactRequestEcho(ConversionBindingRequest expected, ConversionBindingRequest actual)
    {
        if (!expected.Equals(actual))
        {
            throw DataTypeBindingTokens.AuthenticationFailure("Conversion binding request echo mismatch.");
        }
    }
}
