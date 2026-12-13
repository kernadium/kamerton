using System;
using System.Collections.Generic;
using Kamerton.Contracts.Semantics;
using Kamerton.Optimized.Kernels;
using Kamerton.Optimized.Kernels.Kernel;
using Xunit;
using static Kamerton.Optimized.Tests.Kernels.OptimizedKernelTestContext;
using DenseBackwardResult = Kamerton.Optimized.Kernels.DenseBackwardResult<float>;
using DenseForwardCache = Kamerton.Optimized.Kernels.KernelSet.DenseForwardCache<float>;
using FloatTensor = Kamerton.Optimized.Kernels.FloatTensor<float>;
using MeanSquaredErrorForwardCache = Kamerton.Optimized.Kernels.KernelSet.MeanSquaredErrorForwardCache<float>;
using OptimizedKernelSet = Kamerton.Optimized.Kernels.KernelSet.OptimizedKernelSet<float>;
using ResidualBackwardResult = Kamerton.Optimized.Kernels.ResidualBackwardResult<float>;
using RmsNormBackwardResult = Kamerton.Optimized.Kernels.RmsNormBackwardResult<float>;
using RmsNormForwardCache = Kamerton.Optimized.Kernels.KernelSet.RmsNormForwardCache<float>;
using SiluForwardCache = Kamerton.Optimized.Kernels.KernelSet.SiluForwardCache<float>;
using SwiGluBackwardResult = Kamerton.Optimized.Kernels.SwiGluBackwardResult<float>;
using SwiGluForwardCache = Kamerton.Optimized.Kernels.KernelSet.SwiGluForwardCache<float>;

namespace Kamerton.Optimized.Tests.Kernels;

/// <summary>Verifies the typed ARCH/NUMERICS/LAYOUT seam around dotnet_optimized leaf kernels.</summary>
public sealed class OptimizedKernelSetTests
{
    /// <summary>Verifies receipt view classifications cannot be mutated through a downcast.</summary>
    [Fact]
    public void ShouldRejectMutationWhenReceiptViewClassesAreCastToMutableInterface()
    {
        // Given: A completed operation receipt exposed as the public read-only interface.
        KernelExecutionReceipt receipt = CreateKernelSet()
            .ResidualForward(ContiguousView([1], [1, 1]), ContiguousView([2], [1, 1]), Scope())
            .Receipt;
        IReadOnlyList<TensorViewClass> viewClasses = receipt.InputViewClasses;

        // When: A caller downcasts the wrapper and attempts element replacement.
        void Mutate()
        {
            ((IList<TensorViewClass>)viewClasses)[0] = TensorViewClass.StridedNoncontiguous;
        }

        // Then: The read-only wrapper refuses and the receipt remains unchanged.
        Assert.Throws<NotSupportedException>(Mutate);
        Assert.Equal(TensorViewClass.ContiguousZeroOffsetRowMajor, receipt.InputViewClasses[0]);
    }

    /// <summary>Verifies the five structured kernel operations have exact ARCH identifiers.</summary>
    [Fact]
    public void ShouldRouteFiveStructuredOperationIdsWhenKernelTrancheExecutes()
    {
        // Given: Direct matrix, affine, and RMSNorm operands under one execution scope.
        OptimizedKernelSet kernels = CreateKernelSet();
        KernelExecutionScope scope = Scope();
        TensorViewBinding matrix = ContiguousView([1], [1, 1]);
        TensorViewBinding vector = ContiguousView([1], [1]);

        // When: All five structured operations execute through their typed cache seams.
        KernelExecution<FloatTensor> matrixResult = kernels.MatrixMultiplication(matrix, matrix, scope);
        KernelForwardExecution<FloatTensor, DenseForwardCache> dense = kernels.DenseForward(
            matrix,
            matrix,
            vector,
            scope
        );
        KernelExecution<DenseBackwardResult> denseBackward = kernels.DenseBackward(dense.Cache, matrix, scope);
        KernelForwardExecution<FloatTensor, RmsNormForwardCache> rmsNorm = kernels.RmsNormForward(
            matrix,
            vector,
            1.0,
            scope
        );
        KernelExecution<RmsNormBackwardResult> rmsNormBackward = kernels.RmsNormBackward(rmsNorm.Cache, matrix, scope);

        // Then: Each receipt binds one exact ARCH-001 operation identifier.
        Assert.Equal(
            ["matrix_multiplication", "dense_forward", "dense_backward", "rms_norm_forward", "rms_norm_backward"],
            [
                matrixResult.Receipt.OperationId,
                dense.Receipt.OperationId,
                denseBackward.Receipt.OperationId,
                rmsNorm.Receipt.OperationId,
                rmsNormBackward.Receipt.OperationId,
            ]
        );
    }

    /// <summary>Verifies all nine settled operations are independently routed and receipted.</summary>
    [Fact]
    public void ShouldRouteNineExactOperationIdsWhenKernelTrancheExecutes()
    {
        // Given: One authenticated SIMD route and canonical fp32 inputs.
        OptimizedKernelSet kernels = CreateKernelSet();
        KernelExecutionScope scope = Scope();
        TensorViewBinding vector = ContiguousView([0.0F, 1.0F], [2]);
        TensorViewBinding matrixA = ContiguousView([1.0F, 2.0F], [1, 2]);
        TensorViewBinding matrixB = ContiguousView([3.0F, 4.0F], [1, 2]);
        TensorViewBinding upstream = ContiguousView([1.0F, 1.0F], [1, 2]);
        TensorViewBinding lossGradient = ContiguousView([1.0F], []);

        // When: Every operation in the settled tranche executes through the typed seam.
        KernelExecution<FloatTensor> conversion = kernels.ConvertDType(vector, ElementDType.Binary32, scope);
        KernelForwardExecution<FloatTensor, SiluForwardCache> silu = kernels.SiluForward(vector, scope);
        KernelExecution<FloatTensor> siluBackward = kernels.SiluBackward(
            silu.Cache,
            ContiguousView([1.0F, 1.0F], [2]),
            scope
        );
        KernelForwardExecution<FloatTensor, SwiGluForwardCache> swiglu = kernels.SwiGluForward(matrixA, matrixB, scope);
        KernelExecution<SwiGluBackwardResult> swigluBackward = kernels.SwiGluBackward(swiglu.Cache, upstream, scope);
        KernelExecution<FloatTensor> residual = kernels.ResidualForward(matrixA, matrixB, scope);
        KernelExecution<ResidualBackwardResult> residualBackward = kernels.ResidualBackward(upstream, scope);
        KernelForwardExecution<FloatTensor, MeanSquaredErrorForwardCache> mse = kernels.MeanSquaredErrorForward(
            matrixA,
            matrixB,
            scope
        );
        KernelExecution<FloatTensor> mseBackward = kernels.MeanSquaredErrorBackward(mse.Cache, lossGradient, scope);

        // Then: The receipts bind the exact ARCH-001 identifiers with no hidden copies.
        string[] operationIds =
        [
            conversion.Receipt.OperationId,
            silu.Receipt.OperationId,
            siluBackward.Receipt.OperationId,
            swiglu.Receipt.OperationId,
            swigluBackward.Receipt.OperationId,
            residual.Receipt.OperationId,
            residualBackward.Receipt.OperationId,
            mse.Receipt.OperationId,
            mseBackward.Receipt.OperationId,
        ];
        Assert.Equal(
            [
                "dtype_conversion",
                "silu_forward",
                "silu_backward",
                "swiglu_forward",
                "swiglu_backward",
                "residual_forward",
                "residual_backward",
                "mean_squared_error_forward",
                "mean_squared_error_backward",
            ],
            operationIds
        );
        AssertDirectReceipts([
            conversion.Receipt,
            silu.Receipt,
            siluBackward.Receipt,
            swiglu.Receipt,
            swigluBackward.Receipt,
            residual.Receipt,
            residualBackward.Receipt,
            mse.Receipt,
            mseBackward.Receipt,
        ]);
    }

    private static void AssertDirectReceipts(IEnumerable<KernelExecutionReceipt> receipts)
    {
        Assert.All(receipts, receipt =>
        {
            Assert.Equal("direct_execution", receipt.ExecutionDisposition);
            Assert.Equal(0, receipt.MaterializationRecordCount);
            Assert.All(receipt.InputViewClasses, viewClass =>
                Assert.Equal(TensorViewClass.ContiguousZeroOffsetRowMajor, viewClass)
            );
        });
    }
}
