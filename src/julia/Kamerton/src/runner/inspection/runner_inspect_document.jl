"""Source-only PROTOCOL inspect projection; this does not activate a namespace registration."""
# source-exception: rules=SOURCE_COMPLEXITY; reason=Map all registered diagnostic formula suffixes to their consumed evidence groups in one closed table; owner=Julia Family
function _runner_inspect_metric_evidence(metric, admitted)
    field = metric.field.field_id
    suffix = replace(field, "diagnostics.raw.v1." => "")
    # These are the actual reads in the existing finite diagnostic formulas,
    # not every artifact that happens to participate in the snapshot identity.
    parameter = ("parameters",)
    cache, gradient, optimizer, capture = _RUNNER_INSPECT_GROUPS
    groups =
        if suffix in (
            "per_neuron.activation_statistics",
            "per_neuron.zero_fraction",
            "per_neuron.near_zero_fraction",
            "per_neuron.gate_open_rate",
            "per_layer.activation_norm",
            "per_layer.dead_neuron_count",
            "per_layer.saturation_count",
        )
            cache
        elseif suffix == "per_neuron.contribution_score"
            (parameter..., cache...)
        elseif suffix in
               ("per_neuron.error_correlation_score", "per_layer.high_error_neuron_count")
            (cache..., capture...)
        elseif suffix in ("per_neuron.gradient_statistics", "per_layer.gradient_norm")
            capture
        elseif suffix in ("per_weight_block.absolute_mean", "per_weight_block.absolute_max")
            (parameter..., gradient...)
        elseif suffix == "per_weight_block.update_to_weight_ratio"
            (parameter..., gradient..., optimizer...)
        elseif suffix == "per_weight_block.moment_norms"
            optimizer
        elseif suffix in ("per_weight_block.quantization_error", "per_layer.update_norm")
            (gradient..., optimizer...)
        elseif suffix == "per_layer.weight_norm"
            parameter
        else
            throw(
                DiagnosticError(
                    :invalid_formula,
                    "inspect provenance field is outside the registry",
                ),
            )
        end
    final_constant =
        metric.subject_id.level === :per_layer &&
        metric.subject_id.primary_ordinal ==
        admitted.configuration.model_configuration.block_count &&
        suffix in (
            "per_layer.dead_neuron_count",
            "per_layer.high_error_neuron_count",
            "per_layer.saturation_count",
        )
    return final_constant ? Any[] :
           filter(identity -> identity["name"] in groups, admitted.identities)
end

function _runner_inspect_document(inspection::DiagnosticInspection, admitted)
    _diagnostic_authenticate_inspection(inspection)
    metrics = Any[]
    for metric in inspection.metrics
        raw, provenance, unavailable =
            metric.raw_numbers, metric.provenance, metric.unavailable_reason
        values =
            raw === nothing ? nothing :
            [
                Dict(
                    "component_id" => component.identity,
                    "numeric_kind" => String(value.numeric_kind),
                    "value" =>
                        value.numeric_kind === :unsigned_count ? string(value.count) :
                        value.number,
                ) for (component, value) in zip(metric.field.components, raw.values)
            ]
        push!(
            metrics,
            Dict{String,Any}(
                "subject_id" => metric.subject_id.canonical_identity,
                "field_id" => metric.field.field_id,
                "formula_id" => metric.field.formula_id,
                "disposition" => _diagnostic_disposition_text(metric.disposition),
                "values" => values,
                "provenance" =>
                    provenance === nothing ? nothing :
                    Dict(
                        "provenance_class" => String(provenance.provenance_class),
                        "identity_sha256" => provenance.identity_sha256,
                        "evidence_artifact_identities" =>
                            _runner_inspect_metric_evidence(metric, admitted),
                    ),
                "unavailable_reason" =>
                    unavailable === nothing ? nothing :
                    Dict(
                        "reason_id" => String(unavailable.reason_code),
                        "message" => unavailable.message,
                    ),
                "evaluation_identity_sha256" => metric.evaluation_identity_sha256,
            ),
        )
    end
    return _canonical_json(
        Dict{String,Any}(
            "registry_contract_id" => inspection.registry_version,
            "configuration_sha256" => inspection.configuration_sha256,
            "parameter_generation_id" => admitted.parameters.parameter_generation_id.value,
            "snapshot_identity_sha256" => inspection.snapshot_identity_sha256,
            "inspection_identity_sha256" => inspection.inspection_identity_sha256,
            "evidence_artifact_identities" => admitted.identities,
            "metrics" => metrics,
        ),
    )
end
