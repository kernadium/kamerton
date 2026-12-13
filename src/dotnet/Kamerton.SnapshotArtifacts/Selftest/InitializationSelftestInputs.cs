using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Text.Json;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Configuration;

namespace Kamerton.SnapshotArtifacts.Selftest;

/// <summary>
/// Authenticates the existing common-row wrapper and its source joins; contains no initializer execution.
/// </summary>
internal sealed class InitializationSelftestInputs
{
    private static readonly string[] SourceModes = ["bf16", "fp32"];

    private InitializationSelftestInputs(
        RetainedSelftestArtifact configuration,
        AuthenticatedInitializationInput input,
        InitializationRecord sourceRecord
    )
    {
        Configuration = configuration;
        Input = input;
        SourceRecord = sourceRecord;
    }

    internal RetainedSelftestArtifact Configuration { get; }
    internal AuthenticatedInitializationInput Input { get; }
    internal InitializationRecord SourceRecord { get; }

    internal static InitializationSelftestInputs Authenticate(
        byte[] bytes,
        ulong byteCount,
        string sha256,
        Func<string, byte[]> read
    )
    {
        RetainedSelftestArtifact wrapper = new(
            new ArtifactReference(
                "initialization_kat",
                ProtocolConstants.ContractId,
                "application/json",
                "initialization-kat.json",
                byteCount.ToString(CultureInfo.InvariantCulture),
                sha256
            ),
            bytes
        );
        if (!bytes.AsSpan().SequenceEqual(ProtocolJson.Canonicalize(wrapper.CopyBytes())))
        {
            throw new JsonException("Common initialization wrapper must retain its exact canonical bytes.");
        }
        using JsonDocument document = JsonDocument.Parse(wrapper.CopyBytes());
        JsonElement root = document.RootElement;
        SnapshotJson.RequireFields(
            root,
            "contract_id",
            "fixture_id",
            "configuration",
            "initialization_input",
            "source_case_manifests",
            "source_initialization_record"
        );
        SelftestComparisonRecords.RequireText(root.GetProperty("contract_id"), ProtocolConstants.ContractId);
        SelftestComparisonRecords.RequireText(root.GetProperty("fixture_id"), "initialization_kat");
        RetainedSelftestArtifact configuration = Read(
            root.GetProperty("configuration"),
            "configuration",
            "kamerton:configuration:1.0",
            read
        );
        RetainedSelftestArtifact seed = Read(
            root.GetProperty("initialization_input"),
            "selftest_initialization_input",
            InitializationRecord.ContractId,
            read
        );
        AuthenticatedInitializationInput input = AuthenticatedInitializationInput.Parse(
            seed.CopyBytes(),
            checked((int)seed.ByteCount),
            seed.Identity.Sha256
        );
        RetainedSelftestArtifact lineage = Read(
            root.GetProperty("source_initialization_record"),
            "initialization_record",
            InitializationRecord.ContractId,
            read
        );
        InitializationRecord record = InitializationRecordCodec.Parse(
            lineage.CopyBytes(),
            checked((int)lineage.ByteCount),
            lineage.Identity.Sha256
        );
        if (record.ParameterSeed != "0x" + input.ParameterSeed.ToString("x16", CultureInfo.InvariantCulture))
        {
            throw new JsonException("Common initialization seed must join its authenticated source lineage.");
        }
        RequireSourceCases(root.GetProperty("source_case_manifests"), configuration, lineage, record, read);
        return new InitializationSelftestInputs(configuration, input, record);
    }

    internal void RequireModel(ModelConfiguration model)
    {
        if (SourceRecord.ModelSha256 != ModelConfigurationIdentity.ComputeSha256(model))
        {
            throw new JsonException("Common initialization model must join its authenticated source lineage.");
        }
    }

    private static RetainedSelftestArtifact Read(
        JsonElement value,
        string role,
        string contractId,
        Func<string, byte[]> read
    )
    {
        SelftestComparisonRecords.Artifact(value, read);
        SelftestComparisonRecords.RequireText(value.GetProperty("role"), role);
        SelftestComparisonRecords.RequireText(value.GetProperty("contract_id"), contractId);
        SelftestComparisonRecords.RequireText(value.GetProperty("media_type"), "application/json");
        ArtifactReference identity = new(
            role,
            contractId,
            "application/json",
            SelftestComparisonRecords.Text(value.GetProperty("path")),
            SelftestComparisonRecords.Text(value.GetProperty("byte_count")),
            SelftestComparisonRecords.Text(value.GetProperty("sha256"))
        );
        return new RetainedSelftestArtifact(identity, read(identity.Sha256));
    }

    private static void RequireSourceCases(
        JsonElement manifests,
        RetainedSelftestArtifact configuration,
        RetainedSelftestArtifact lineage,
        InitializationRecord record,
        Func<string, byte[]> read
    )
    {
        SnapshotJson.RequireArray(manifests);
        List<string> modes = [];
        foreach (JsonElement manifest in manifests.EnumerateArray())
        {
            RetainedSelftestArtifact artifact = Read(manifest, "case_manifest", "kamerton:case_manifest:1.0", read);
            RetainedSelftestCase source = RetainedSelftestCase.Authenticate(
                artifact.CopyBytes(),
                artifact.ByteCount,
                artifact.Identity.Sha256,
                read
            );
            modes.Add(source.NumericMode);
            RetainedSelftestArtifact sourceConfiguration = source.ReadArtifact(
                "configuration",
                "kamerton:configuration:1.0",
                "application/json"
            );
            RetainedSelftestArtifact sourceLineage = source.ReadArtifact(
                "initialization_record",
                InitializationRecord.ContractId,
                "application/json"
            );
            RetainedSelftestArtifact parameters = source.ReadTensorPack("initial_parameters");
            if (
                source.CaseId != "adamw32_four_apply_v1"
                || source.VariantId != "adamw32_mse_biasless"
                || !SameModel(sourceConfiguration, configuration, source.NumericMode)
                || sourceLineage.Identity != lineage.Identity
                || !SameContent(parameters.Identity, record.ParameterTensorPack)
            )
            {
                throw new JsonException(
                    "Common initialization wrapper must join its retained AdamW source configuration, lineage and parameters."
                );
            }
        }
        if (!modes.SequenceEqual(SourceModes))
        {
            throw new JsonException(
                "Common initialization wrapper must retain both source cases exactly once in mode order."
            );
        }
    }

    private static bool SameContent(ArtifactReference left, ArtifactReference right)
    {
        return left.Name == right.Name
            && left.ContractId == right.ContractId
            && left.MediaType == right.MediaType
            && left.ByteCount == right.ByteCount
            && left.Sha256 == right.Sha256;
    }

    private static bool SameModel(RetainedSelftestArtifact source, RetainedSelftestArtifact common, string mode)
    {
        // The two source configurations legitimately differ in execution dtype. Common master initialization
        // joins the exact model projection, seed and primary bytes, never relabels one route as another.
        byte[] sourceBytes = source.CopyBytes();
        if (!sourceBytes.AsSpan().SequenceEqual(ProtocolJson.Canonicalize(sourceBytes)))
        {
            throw new JsonException("Initialization source configuration must retain exact canonical bytes.");
        }
        using JsonDocument sourceDocument = JsonDocument.Parse(sourceBytes);
        using JsonDocument commonDocument = JsonDocument.Parse(common.CopyBytes());
        JsonElement root = sourceDocument.RootElement;
        SnapshotJson.RequireFields(
            root,
            "contract_id",
            "model_configuration",
            "workload_configuration",
            "optimizer_configuration",
            "execution_configuration"
        );
        SelftestComparisonRecords.RequireText(root.GetProperty("contract_id"), "kamerton:configuration:1.0");
        return root.GetProperty("model_configuration").GetRawText()
                == commonDocument.RootElement.GetProperty("model_configuration").GetRawText()
            && root.GetProperty("execution_configuration").GetProperty("compute_dtype").GetString() == mode;
    }
}
