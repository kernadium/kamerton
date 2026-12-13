using System;

namespace Kamerton.Educational.DataType;

/// <summary>
/// Opaque request-scoped grant minted only after the runner authenticates its complete request.
/// </summary>
internal sealed class MaterializationAuthorizationCapability
{
    private readonly string permissionBinding;
    private readonly TensorMaterializationRequest request;

    private MaterializationAuthorizationCapability(TensorMaterializationRequest request, string permissionBinding)
    {
        this.request = request;
        this.permissionBinding = permissionBinding;
    }

    internal static MaterializationAuthorizationCapability AdmitRunnerGrant(
        TensorMaterializationRequest expectedRequest,
        TensorMaterializationRequest exactRequestEcho,
        string expectedProviderIdentity,
        string actualProviderIdentity,
        string permissionBinding
    )
    {
        ArgumentNullException.ThrowIfNull(expectedRequest);
        ArgumentNullException.ThrowIfNull(exactRequestEcho);
        string expectedProvider = DataTypeBindingTokens.RequireRegistryIdentity(
            expectedProviderIdentity,
            "Expected materialization provider identity"
        );
        string actualProvider = DataTypeBindingTokens.RequireRegistryIdentity(
            actualProviderIdentity,
            "Actual materialization provider identity"
        );
        DataTypeBindingTokens.RequireEqual(expectedProvider, actualProvider, "materialization provider identity");
        if (expectedRequest != exactRequestEcho)
        {
            throw DataTypeBindingTokens.AuthenticationFailure(
                "Materialization authorization request echo does not match."
            );
        }

        return new MaterializationAuthorizationCapability(
            expectedRequest,
            TensorMaterializationContract.RequireToken(permissionBinding, nameof(permissionBinding))
        );
    }

    internal string Authenticate(TensorMaterializationRequest candidate)
    {
        ArgumentNullException.ThrowIfNull(candidate);
        if (request != candidate)
        {
            throw DataTypeBindingTokens.AuthenticationFailure(
                "Materialization authorization is bound to another request."
            );
        }

        return TensorMaterializationContract.RequireToken(permissionBinding, "permission binding");
    }
}
