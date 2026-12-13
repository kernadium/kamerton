using System;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1.Configuration;

namespace Kamerton.OptimizerSupport;

/// <summary>One bounded read from an authenticated parameter inventory.</summary>
internal interface IOptimizerParameterBlockReader
{
    void CopyParameterBlock(int parameterIndex, ulong elementOffset, Span<float> destination);
}

/// <summary>One bounded read from an authenticated gradient inventory.</summary>
internal interface IOptimizerGradientBlockReader
{
    void CopyGradientBlock(int parameterIndex, ulong elementOffset, Span<float> destination);
}

/// <summary>One bounded write into the engine's private transaction.</summary>
internal interface IOptimizerParameterBlockWriter
{
    void WriteParameterBlock(int parameterIndex, ulong elementOffset, ReadOnlySpan<float> values);
}

/// <summary>Shared block IO only; active-element traversal and numerical updates remain engine-owned.</summary>
internal abstract class OptimizerParameterBlockTransfer(
    int parameterIndex,
    IParameterShape descriptor,
    IOptimizerParameterBlockReader parameters,
    IOptimizerGradientBlockReader gradients,
    IOptimizerParameterBlockWriter transaction
) : IOptimizerParameterUpdateContext
{
    private readonly int parameterIndex = parameterIndex;
    private readonly IParameterShape descriptor = descriptor;
    private readonly IOptimizerParameterBlockReader parameters = parameters;
    private readonly IOptimizerGradientBlockReader gradients = gradients;
    private readonly IOptimizerParameterBlockWriter transaction = transaction;

    public ParameterName Name => descriptor.Name;
    public TensorShape Shape => descriptor.Shape;

    public void CopyParameterBlock(ulong elementOffset, Span<float> destination)
    {
        parameters.CopyParameterBlock(parameterIndex, elementOffset, destination);
    }

    public void CopyGradientBlock(ulong elementOffset, Span<float> destination)
    {
        gradients.CopyGradientBlock(parameterIndex, elementOffset, destination);
    }

    public void WriteParameterBlock(ulong elementOffset, ReadOnlySpan<float> parameterValues)
    {
        transaction.WriteParameterBlock(parameterIndex, elementOffset, parameterValues);
    }

    public abstract bool HasActiveElement(ulong elementOffset, int elementCount);
    public abstract void UpdateActiveElements(
        ulong elementOffset,
        Span<float> parameterValues,
        ReadOnlySpan<float> gradients,
        Span<float> firstMoment,
        Span<float> secondMoment
    );
}
