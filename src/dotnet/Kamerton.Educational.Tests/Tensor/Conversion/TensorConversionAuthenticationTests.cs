using Kamerton.Contracts.Semantics;
using Kamerton.Educational.DataType;
using Xunit;

namespace Kamerton.Educational.Tests.Tensor.Conversion;

/// <summary>Verifies direct tensor conversion authenticates its exact route binding.</summary>
public sealed class WhenTensorConversionAuthorityIsAuthenticated
{
    /// <summary>Verifies missing route authority fails before source traversal.</summary>
    [Fact]
    public void ShouldRejectBeforeTraversalWhenConversionBindingIsMissing()
    {
        // Given: a non-finite fp64 scalar and no conversion binding
        TensorView source = TensorView.AdmitContiguous([double.NaN], new TensorShape([]), ElementDType.Binary64);

        // When: conversion is attempted without route authority
        void Convert()
        {
            _ = TensorConversion.ConvertTensor(source, null!);
        }

        // Then: binding authentication fails before source traversal
        Assert.Throws<DataTypeBindingAuthenticationException>(Convert);
    }

    /// <summary>Verifies the authenticated fp64 route cannot consume another source dtype.</summary>
    [Fact]
    public void ShouldRejectBeforeAllocationWhenSourceDTypeDoesNotMatchBinding()
    {
        // Given: a binary32 source and a binding authenticated for an fp64 source
        TensorView source = TensorView.AdmitContiguous([1.0F], new TensorShape([]), ElementDType.Binary32);
        TensorConversionAuthorities authorities = TensorConversionTestContext.ResolveAuthorities(ElementDType.Binary32);

        // When: conversion is attempted with the source-incompatible binding
        void Convert()
        {
            _ = TensorConversion.ConvertTensor(source, authorities.Binding);
        }

        // Then: binding authentication rejects the mismatched source dtype
        Assert.Throws<DataTypeBindingAuthenticationException>(Convert);
    }
}
