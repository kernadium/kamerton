struct _DiagnosticFormulaContext
    configuration::ConfigurationRecord
    configuration_sha256::String
    parameter_plan::ParameterShapePlan
    snapshot_identity_sha256::String
    engine_snapshot::AbstractDiagnosticEngineSnapshot
    optimizer_snapshot::Union{Nothing,AbstractDiagnosticOptimizerSnapshot}
    subject::DiagnosticSubjectId
    field::DiagnosticFieldDefinition
end

function _diagnostic_require_sha256(value, role)
    value isa AbstractString ||
        throw(DiagnosticError(:invalid_identity, "$role must be SHA-256"))
    identity = String(value)
    _diagnostic_is_sha256(identity) ||
        throw(DiagnosticError(:invalid_identity, "$role must be lowercase SHA-256"))
    return identity
end

function _diagnostic_observe(context, provenance_class::Symbol, raw_values)
    provenance_class === context.field.provenance_class || throw(
        DiagnosticError(
            :invalid_formula_result,
            "diagnostic provenance disagrees with the field registry",
        ),
    )
    identity = if provenance_class === :engine_snapshot
        diagnostic_snapshot_identity(context.engine_snapshot)
    elseif provenance_class === :optimizer_snapshot
        optimizer = context.optimizer_snapshot
        optimizer === nothing && throw(
            DiagnosticError(:invalid_formula_result, "optimizer evidence is not present"),
        )
        diagnostic_snapshot_identity(optimizer)
    elseif provenance_class === :engine_and_optimizer_snapshots
        context.optimizer_snapshot === nothing && throw(
            DiagnosticError(:invalid_formula_result, "optimizer evidence is not present"),
        )
        context.snapshot_identity_sha256
    else
        throw(
            DiagnosticError(
                :invalid_formula_result,
                "diagnostic provenance class is invalid",
            ),
        )
    end
    provenance = DiagnosticProvenance(
        provenance_class,
        _diagnostic_require_sha256(identity, "diagnostic provenance"),
    )
    raw_numbers = DiagnosticRawNumbers(context.field, raw_values)
    evaluation_identity = _diagnostic_evaluation_identity(
        context.configuration_sha256,
        context.snapshot_identity_sha256,
        context.subject,
        context.field,
        :observed,
        raw_numbers,
        provenance,
        nothing,
    )
    return DiagnosticMetric(
        context.subject,
        context.field,
        :observed,
        raw_numbers,
        provenance,
        nothing,
        evaluation_identity,
    )
end

function _diagnostic_no_evidence(context, reason::Symbol)
    unavailable = _diagnostic_unavailable(reason)
    evaluation_identity = _diagnostic_evaluation_identity(
        context.configuration_sha256,
        context.snapshot_identity_sha256,
        context.subject,
        context.field,
        :no_evidence,
        nothing,
        nothing,
        unavailable,
    )
    return DiagnosticMetric(
        context.subject,
        context.field,
        :no_evidence,
        nothing,
        nothing,
        unavailable,
        evaluation_identity,
    )
end

function _diagnostic_evaluate(context)
    context.subject.level === :per_neuron && return _diagnostic_neuron_formula(context)
    context.subject.level === :per_weight_block &&
        return _diagnostic_weight_formula(context)
    context.subject.level === :per_layer && return _diagnostic_layer_formula(context)
    throw(
        DiagnosticError(
            :invalid_formula,
            "diagnostic subject level is outside the registry",
        ),
    )
end

function _diagnostic_authenticate_snapshots(request, configuration_sha)
    engine = request.engine_snapshot
    engine_identity = _diagnostic_require_sha256(
        diagnostic_snapshot_identity(engine),
        "diagnostic engine snapshot",
    )
    diagnostic_configuration_sha256(engine) == configuration_sha || throw(
        DiagnosticError(
            :snapshot_mismatch,
            "diagnostic engine snapshot belongs to another configuration",
        ),
    )
    optimizer = request.optimizer_snapshot
    optimizer === nothing && return engine_identity, nothing
    optimizer_configuration = request.configuration.optimizer_configuration
    optimizer_configuration === nothing && throw(
        DiagnosticError(
            :snapshot_mismatch,
            "diagnostic optimizer evidence requires a training configuration",
        ),
    )
    optimizer_identity = _diagnostic_require_sha256(
        diagnostic_snapshot_identity(optimizer),
        "diagnostic optimizer snapshot",
    )
    diagnostic_configuration_sha256(optimizer) == configuration_sha &&
    diagnostic_parameter_generation_id(optimizer) ==
    diagnostic_parameter_generation_id(engine) &&
    diagnostic_optimizer_variant(optimizer) === optimizer_configuration.optimizer_variant ||
        throw(
            DiagnosticError(
                :snapshot_mismatch,
                "diagnostic engine and optimizer snapshots do not share one generation and variant",
            ),
        )
    return engine_identity, optimizer_identity
end

"""Inspect authenticated engine and optional optimizer evidence without mutating either source."""
function inspect(request::DiagnosticInspectionRequest)
    configuration_sha = configuration_sha256(serialize_configuration(request.configuration))
    engine_identity, optimizer_identity =
        _diagnostic_authenticate_snapshots(request, configuration_sha)
    snapshot_identity = _diagnostic_snapshot_identity(
        configuration_sha,
        engine_identity,
        optimizer_identity,
    )
    subjects, parameter_plan =
        _diagnostic_subjects(request.configuration.model_configuration)
    metrics = DiagnosticMetric[]
    sizehint!(
        metrics,
        sum(length(_diagnostic_fields(subject.level)) for subject in subjects),
    )
    for subject in subjects
        for field in _diagnostic_fields(subject.level)
            context = _DiagnosticFormulaContext(
                request.configuration,
                configuration_sha,
                parameter_plan,
                snapshot_identity,
                request.engine_snapshot,
                request.optimizer_snapshot,
                subject,
                field,
            )
            metric = _diagnostic_evaluate(context)
            expected_identity = _diagnostic_evaluation_identity(
                configuration_sha,
                snapshot_identity,
                subject,
                field,
                metric.disposition,
                metric.raw_numbers,
                metric.provenance,
                metric.unavailable_reason,
            )
            metric.subject_id == subject &&
            metric.field == field &&
            metric.evaluation_identity_sha256 == expected_identity &&
            (
                metric.provenance === nothing ||
                metric.provenance.provenance_class === field.provenance_class
            ) || throw(
                DiagnosticError(
                    :invalid_formula_result,
                    "diagnostic formula output failed provenance or digest authentication",
                ),
            )
            push!(metrics, metric)
        end
    end
    owned_metrics = Tuple(metrics)
    inspection = DiagnosticInspection(
        _DIAGNOSTIC_FIELD_CONTRACT_ID,
        configuration_sha,
        snapshot_identity,
        owned_metrics,
        _diagnostic_inspection_identity(
            configuration_sha,
            snapshot_identity,
            owned_metrics,
        ),
    )
    _diagnostic_authenticate_inspection(inspection)
    return inspection
end
