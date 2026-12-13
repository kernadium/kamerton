using System;
using System.Buffers;
using System.Globalization;
using System.Text;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1;

namespace Kamerton.Educational.DataType;

/// <summary>The closed LAYOUT-001 reasons for a separately reported copy.</summary>
internal enum TensorMaterializationReason
{
    DirectKernelRequiresContiguousRowMajor,
    DirectKernelRequiresAxisPermutation,
    DirectKernelRejectsPositiveStepStriding,
}

internal static class TensorMaterializationReasonContract
{
    internal static string GetId(TensorMaterializationReason value)
    {
        return value switch
        {
            TensorMaterializationReason.DirectKernelRequiresContiguousRowMajor =>
                "direct_kernel_requires_contiguous_row_major",
            TensorMaterializationReason.DirectKernelRequiresAxisPermutation =>
                "direct_kernel_requires_axis_permutation",
            TensorMaterializationReason.DirectKernelRejectsPositiveStepStriding =>
                "direct_kernel_rejects_positive_step_striding",
            _ => throw new DataTypeException("Materialization reason is outside the closed LAYOUT-001 set."),
        };
    }
}

/// <summary>Complete immutable request for one explicit pre-operator copy.</summary>
internal sealed record TensorMaterializationRequest
{
    internal TensorMaterializationRequest(
        string materializationId,
        ulong sequence,
        string requestIdentity,
        string operatorId,
        string inputRole,
        TensorMaterializationReason reasonId,
        TensorViewClass requestedLayoutClass,
        string phaseIdentity
    )
    {
        MaterializationId = TensorMaterializationContract.RequireToken(materializationId, nameof(materializationId));
        Sequence = sequence;
        RequestIdentity = TensorMaterializationContract.RequireToken(requestIdentity, nameof(requestIdentity));
        OperatorId = TensorMaterializationContract.RequireToken(operatorId, nameof(operatorId));
        InputRole = TensorMaterializationContract.RequireToken(inputRole, nameof(inputRole));
        _ = TensorMaterializationReasonContract.GetId(reasonId);
        ReasonId = reasonId;
        TensorViewClassAdmission.RequireRegistered(requestedLayoutClass);
        if (requestedLayoutClass != TensorViewClass.ContiguousZeroOffsetRowMajor)
        {
            throw new DataTypeException("Materialization supports only canonical row-major destination requests.");
        }

        RequestedLayoutClass = requestedLayoutClass;
        PhaseIdentity = TensorMaterializationContract.RequireToken(phaseIdentity, nameof(phaseIdentity));
    }

    internal string InputRole { get; }

    internal string MaterializationId { get; }

    internal string OperatorId { get; }

    internal string PhaseIdentity { get; }

    internal TensorMaterializationReason ReasonId { get; }

    internal string RequestIdentity { get; }

    internal TensorViewClass RequestedLayoutClass { get; }

    internal ulong Sequence { get; }
}

internal static class TensorMaterializationContract
{
    internal const string PermissionRuleReference =
        "layout_001_rev1#/normative_value/materialization_contract/permission_rule";

    internal static string RequireLowerSha256(string value, string role)
    {
        if (!HexDigestFormat.IsLowerSha256(value))
        {
            throw new DataTypeException($"{role} must be an exact lowercase SHA-256 digest.");
        }

        return value;
    }

    internal static string? RequireOptionalLowerSha256(string? value, string role)
    {
        return value is null ? null : RequireLowerSha256(value, role);
    }

    internal static string RequireToken(string value, string role)
    {
        return IsNonemptyPrintableToken(value)
            ? value
            : throw new DataTypeException($"{role} must be a nonempty printable token.");
    }

    internal static bool IsNonemptyPrintableToken(string? value)
    {
        if (string.IsNullOrEmpty(value))
        {
            return false;
        }

        ReadOnlySpan<char> remaining = value.AsSpan();
        while (!remaining.IsEmpty)
        {
            OperationStatus status = Rune.DecodeFromUtf16(remaining, out Rune scalar, out int consumed);
            if (status != OperationStatus.Done)
            {
                return false;
            }

            UnicodeCategory category = Rune.GetUnicodeCategory(scalar);
            if (
                category
                is UnicodeCategory.SpaceSeparator
                    or UnicodeCategory.LineSeparator
                    or UnicodeCategory.ParagraphSeparator
                    or UnicodeCategory.Control
                    or UnicodeCategory.Format
                    or UnicodeCategory.PrivateUse
                    or UnicodeCategory.OtherNotAssigned
            )
            {
                return false;
            }

            remaining = remaining[consumed..];
        }

        return true;
    }
}
