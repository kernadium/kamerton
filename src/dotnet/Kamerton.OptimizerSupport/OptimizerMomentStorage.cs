using System;
using System.Diagnostics;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;

namespace Kamerton.OptimizerSupport;

internal enum OptimizerMomentStorageKind
{
    Binary32,
    BlockwiseQ8,

    /// <summary>
    /// A representation whose records, codec and checks the engine owns. An engine's policy
    /// returns it from GetMomentStorageKind for a parameter whose saved state it claims; the
    /// shared code then reaches that state only through the policy's owned-state members.
    /// </summary>
    EngineOwned,
}

/// <summary>Closed logical Adam moment roles.</summary>
internal enum OptimizerMomentKind
{
    First,
    Second,
}

/// <summary>Base for one immutable between-step moment representation.</summary>
internal abstract class OptimizerMomentStorage
{
    private protected OptimizerMomentStorage(TensorShape shape, OptimizerMomentStorageKind storageKind)
    {
        Shape = shape ?? throw new ArgumentNullException(nameof(shape));
        StorageKind = storageKind;
    }

    /// <summary>
    /// Base for an engine-owned representation. It takes no kind, so an engine's own storage class
    /// always reports EngineOwned and can never pass for one of the shared representations.
    /// </summary>
    protected OptimizerMomentStorage(TensorShape shape)
        : this(shape, OptimizerMomentStorageKind.EngineOwned) { }

    internal TensorShape Shape { get; }

    internal OptimizerMomentStorageKind StorageKind { get; }
}

/// <summary>Owned immutable fp32 moment tensor.</summary>
internal sealed partial class Binary32MomentStorage : OptimizerMomentStorage
{
    private readonly float[] values;

    private Binary32MomentStorage(TensorShape shape, float[] values)
        : base(shape, OptimizerMomentStorageKind.Binary32)
    {
        this.values = values;
    }

    internal ReadOnlySpan<float> Values => values;

    internal static Binary32MomentStorage CreateFresh(TensorShape shape)
    {
        ArgumentNullException.ThrowIfNull(shape);
        return new Binary32MomentStorage(
            shape,
            OptimizerArrayAllocation.Allocate<float>(shape.ElementCount, "moment tensor")
        );
    }
}

/// <summary>Owned immutable tensor-local q8 codes and fp32 block scales.</summary>
internal sealed partial class BlockwiseQ8MomentStorage : OptimizerMomentStorage
{
    private readonly byte[] codes;
    private readonly float[] scales;

    private BlockwiseQ8MomentStorage(TensorShape shape, OptimizerMomentKind momentKind, byte[] codes, float[] scales)
        : base(shape, OptimizerMomentStorageKind.BlockwiseQ8)
    {
        MomentKind = momentKind;
        this.codes = codes;
        this.scales = scales;
    }

    internal ReadOnlySpan<byte> Codes => codes;

    internal OptimizerMomentKind MomentKind { get; }

    internal ReadOnlySpan<float> Scales => scales;

    internal static BlockwiseQ8MomentStorage CreateFresh(IParameterShape descriptor, OptimizerMomentKind momentKind)
    {
        ArgumentNullException.ThrowIfNull(descriptor);
        byte[] codes = OptimizerArrayAllocation.Allocate<byte>(descriptor.Shape.ElementCount, "moment code");
        float[] scales = OptimizerArrayAllocation.Allocate<float>(
            OptimizerMomentShape.GetScaleCount(descriptor.Shape),
            "moment scale"
        );
        if (momentKind == OptimizerMomentKind.First)
        {
            Array.Fill(codes, OptimizerQ8Codebooks.SignedZeroCode);
        }
        else if (momentKind != OptimizerMomentKind.Second)
        {
            throw new OptimizerException("Moment kind is outside the closed Adam registry.");
        }

        return new BlockwiseQ8MomentStorage(descriptor.Shape, momentKind, codes, scales);
    }
}

/// <summary>
/// The saved moments of one parameter: an AdamW first and second moment, or the one engine-owned
/// moment of a parameter whose state the engine claims (for example Muon's momentum).
/// </summary>
[DebuggerDisplay("{DebuggerDescription,nq}")]
[DebuggerTypeProxy(typeof(OptimizerParameterMomentStateDebugView))]
internal sealed class OptimizerParameterMomentState
{
    private readonly OptimizerMomentStorage? secondMoment;

    internal OptimizerParameterMomentState(
        ParameterName name,
        OptimizerMomentStorage firstMoment,
        OptimizerMomentStorage secondMoment
    )
    {
        Name = name ?? throw new ArgumentNullException(nameof(name));
        FirstMoment = firstMoment ?? throw new ArgumentNullException(nameof(firstMoment));
        this.secondMoment = secondMoment ?? throw new ArgumentNullException(nameof(secondMoment));
        if (ReferenceEquals(firstMoment, secondMoment) || !firstMoment.Shape.Equals(secondMoment.Shape))
        {
            throw new OptimizerException("First and second moments must be distinct and have the same logical shape.");
        }
    }

    /// <summary>One engine-owned moment; there is no second moment to read.</summary>
    internal OptimizerParameterMomentState(ParameterName name, OptimizerMomentStorage onlyMoment)
    {
        Name = name ?? throw new ArgumentNullException(nameof(name));
        FirstMoment = onlyMoment ?? throw new ArgumentNullException(nameof(onlyMoment));
        if (onlyMoment.StorageKind != OptimizerMomentStorageKind.EngineOwned)
        {
            throw new OptimizerException("A one-moment parameter state must hold an engine-owned representation.");
        }
    }

    internal OptimizerMomentStorage FirstMoment { get; }

    /// <summary>False for the one-moment form, whose SecondMoment refuses to be read.</summary>
    internal bool HasSecondMoment => secondMoment is not null;

    internal ParameterName Name { get; }

    internal OptimizerMomentStorage SecondMoment =>
        secondMoment ?? throw new OptimizerException("This parameter state has one moment and no second moment.");

    private string DebuggerDescription => $"{Name.CanonicalName}: {(HasSecondMoment ? "two moments" : "one moment")}";
}

/// <summary>What the debugger shows for a parameter state; no member throws for the one-moment form.</summary>
internal sealed class OptimizerParameterMomentStateDebugView(OptimizerParameterMomentState state)
{
    public string Name => state.Name.CanonicalName;

    public OptimizerMomentStorage FirstMoment => state.FirstMoment;

    public bool HasSecondMoment => state.HasSecondMoment;

    public OptimizerMomentStorage? SecondMoment => state.HasSecondMoment ? state.SecondMoment : null;
}

/// <summary>Dense per-cohort beta products and the non-correction update receipt.</summary>
internal sealed partial class UpdateCohortAgeState
{
    private readonly float[] firstBetaProduct;
    private readonly float[] secondBetaProduct;

    // The engine transfers its private post-step arrays; no capture or arithmetic occurs here.
    internal UpdateCohortAgeState(float[] firstBetaProduct, float[] secondBetaProduct, ulong updateCount)
    {
        this.firstBetaProduct = firstBetaProduct;
        this.secondBetaProduct = secondBetaProduct;
        UpdateCount = updateCount;
    }

    internal ReadOnlySpan<float> FirstBetaProduct => firstBetaProduct;

    internal ReadOnlySpan<float> SecondBetaProduct => secondBetaProduct;

    internal ulong UpdateCount { get; }

    internal static UpdateCohortAgeState CreateFresh(ulong cohortCount)
    {
        float[] first = OptimizerArrayAllocation.Allocate<float>(cohortCount, "first-beta product");
        float[] second = OptimizerArrayAllocation.Allocate<float>(cohortCount, "second-beta product");
        Array.Fill(first, 1.0F);
        Array.Fill(second, 1.0F);
        return new UpdateCohortAgeState(first, second, updateCount: 0);
    }
}
