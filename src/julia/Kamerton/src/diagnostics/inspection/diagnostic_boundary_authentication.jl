function _diagnostic_authenticate_metric_value(metric, expected_field)
    if metric.disposition === :observed
        _diagnostic_authenticate_raw_numbers(expected_field, metric.raw_numbers)
        provenance = metric.provenance
        provenance isa DiagnosticProvenance &&
        metric.unavailable_reason === nothing &&
        provenance.provenance_class === expected_field.provenance_class &&
        _diagnostic_is_sha256(provenance.identity_sha256) || throw(
            DiagnosticError(
                :invalid_inspection,
                "diagnostic observed metric lacks canonical provenance",
            ),
        )
    elseif metric.disposition === :no_evidence
        metric.raw_numbers === nothing && metric.provenance === nothing || throw(
            DiagnosticError(
                :invalid_inspection,
                "diagnostic no-evidence metric contains fabricated numeric evidence",
            ),
        )
        _diagnostic_authenticate_unavailable_reason(metric.unavailable_reason)
    else
        throw(
            DiagnosticError(
                :invalid_inspection,
                "diagnostic metric disposition is outside the closed registry",
            ),
        )
    end
end

function _diagnostic_authenticate_inspection_authority(inspection)
    inspection.registry_version == _DIAGNOSTIC_FIELD_CONTRACT_ID &&
    _diagnostic_is_sha256(inspection.configuration_sha256) &&
    _diagnostic_is_sha256(inspection.snapshot_identity_sha256) &&
    _diagnostic_is_sha256(inspection.inspection_identity_sha256) &&
    !isempty(inspection.metrics) || throw(
        DiagnosticError(
            :invalid_inspection,
            "diagnostic inspection authority, registry, or metric roster is invalid",
        ),
    )
end

function _diagnostic_authenticate_metric_roster(inspection, expected_subjects)
    metric_index = 1
    subject_index = 1
    prior_subject_key = nothing
    while metric_index <= length(inspection.metrics)
        subject = inspection.metrics[metric_index].subject_id
        _diagnostic_authenticate_subject(subject)
        if expected_subjects !== nothing
            subject_index <= length(expected_subjects) &&
            subject == expected_subjects[subject_index] || throw(
                DiagnosticError(
                    :invalid_inspection,
                    "diagnostic inspection subject roster disagrees with its configuration",
                ),
            )
            subject_index += 1
        end
        subject_key = _diagnostic_subject_order_key(subject)
        (prior_subject_key === nothing || prior_subject_key < subject_key) || throw(
            DiagnosticError(
                :invalid_inspection,
                "diagnostic inspection subjects must be canonical, sorted, and distinct",
            ),
        )
        fields = _diagnostic_fields(subject.level)
        for field in fields
            metric_index <= length(inspection.metrics) || throw(
                DiagnosticError(
                    :invalid_inspection,
                    "diagnostic subject is missing a registered metric",
                ),
            )
            metric = inspection.metrics[metric_index]
            metric.subject_id == subject || throw(
                DiagnosticError(
                    :invalid_inspection,
                    "diagnostic subject metrics are not one complete contiguous registry group",
                ),
            )
            _diagnostic_authenticate_metric(
                metric,
                inspection.configuration_sha256,
                inspection.snapshot_identity_sha256,
                field,
            )
            metric_index += 1
        end
        prior_subject_key = subject_key
    end
    return subject_index
end

function _diagnostic_authenticate_reset_authority(plan)
    plan.advisory_only === true &&
    _diagnostic_is_sha256(plan.configuration_sha256) &&
    _diagnostic_is_sha256(plan.inspection_identity_sha256) &&
    _diagnostic_is_sha256(plan.policy_identity_sha256) &&
    !isempty(plan.selections) || throw(
        DiagnosticError(
            :invalid_reset_plan,
            "diagnostic reset plan authority or nonempty selection roster is invalid",
        ),
    )
end

function _diagnostic_same_component(left, right)
    return left isa DiagnosticComponentDefinition &&
           left.identity == right.identity &&
           left.numeric_kind === right.numeric_kind
end

function _diagnostic_same_field(left, right)
    left isa DiagnosticFieldDefinition &&
    left.field_id == right.field_id &&
    left.level === right.level &&
    left.formula_id == right.formula_id &&
    left.provenance_class === right.provenance_class &&
    length(left.components) == length(right.components) || return false
    return all(eachindex(right.components)) do index
        _diagnostic_same_component(left.components[index], right.components[index])
    end
end

function _diagnostic_subject_order_key(subject)
    level_ordinal =
        subject.level === :per_neuron ? 0 :
        subject.level === :per_weight_block ? 1 : subject.level === :per_layer ? 2 : -1
    level_ordinal >= 0 || throw(
        DiagnosticError(
            :invalid_inspection,
            "diagnostic inspection contains an unregistered subject level",
        ),
    )
    return (level_ordinal, subject.primary_ordinal, something(subject.member_ordinal, -1))
end

function _diagnostic_authenticate_subject(subject)
    subject isa DiagnosticSubjectId || throw(
        DiagnosticError(
            :invalid_inspection,
            "diagnostic inspection contains an invalid subject",
        ),
    )
    canonical =
        DiagnosticSubjectId(subject.level, subject.primary_ordinal, subject.member_ordinal)
    canonical.canonical_identity == subject.canonical_identity || throw(
        DiagnosticError(
            :invalid_inspection,
            "diagnostic subject identity disagrees with its coordinates",
        ),
    )
    return nothing
end

function _diagnostic_authenticate_raw_numbers(field, raw_numbers)
    raw_numbers isa DiagnosticRawNumbers &&
    length(raw_numbers.values) == length(field.components) || throw(
        DiagnosticError(
            :invalid_inspection,
            "diagnostic observed numbers disagree with the field registry",
        ),
    )
    for index in eachindex(field.components)
        value = raw_numbers.values[index]
        component = field.components[index]
        value.numeric_kind === component.numeric_kind || throw(
            DiagnosticError(
                :invalid_inspection,
                "diagnostic observed number kind disagrees with the field registry",
            ),
        )
        if value.numeric_kind === :finite_number
            isfinite(value.number) && value.count == 0 || throw(
                DiagnosticError(
                    :invalid_inspection,
                    "diagnostic observed finite number is not canonical",
                ),
            )
        else
            reinterpret(UInt64, value.number) == UInt64(0) || throw(
                DiagnosticError(
                    :invalid_inspection,
                    "diagnostic observed count has a noncanonical number payload",
                ),
            )
        end
    end
    return nothing
end

function _diagnostic_authenticate_unavailable_reason(unavailable)
    unavailable isa DiagnosticUnavailableReason || throw(
        DiagnosticError(
            :invalid_inspection,
            "diagnostic no-evidence metric lacks a registered reason",
        ),
    )
    expected = nothing
    for reason in values(_DIAGNOSTIC_UNAVAILABLE_REASONS)
        reason.reason_code == unavailable.reason_code || continue
        expected = reason
        break
    end
    expected === nothing && throw(
        DiagnosticError(
            :invalid_inspection,
            "diagnostic unavailable reason is outside the closed registry",
        ),
    )
    expected.message == unavailable.message || throw(
        DiagnosticError(
            :invalid_inspection,
            "diagnostic unavailable reason text disagrees with the closed registry",
        ),
    )
    return nothing
end

function _diagnostic_authenticate_metric(
    metric,
    configuration_sha,
    snapshot_sha,
    expected_field,
)
    metric isa DiagnosticMetric || throw(
        DiagnosticError(
            :invalid_inspection,
            "diagnostic inspection contains an invalid metric",
        ),
    )
    _diagnostic_authenticate_subject(metric.subject_id)
    _diagnostic_same_field(metric.field, expected_field) || throw(
        DiagnosticError(
            :invalid_inspection,
            "diagnostic metric field disagrees with the closed registry",
        ),
    )
    _diagnostic_authenticate_metric_value(metric, expected_field)
    expected_identity = _diagnostic_evaluation_identity(
        configuration_sha,
        snapshot_sha,
        metric.subject_id,
        expected_field,
        metric.disposition,
        metric.raw_numbers,
        metric.provenance,
        metric.unavailable_reason,
    )
    _diagnostic_is_sha256(metric.evaluation_identity_sha256) &&
    metric.evaluation_identity_sha256 == expected_identity || throw(
        DiagnosticError(
            :invalid_inspection,
            "diagnostic metric evaluation identity failed authentication",
        ),
    )
    return nothing
end

function _diagnostic_authenticate_inspection(inspection, expected_subjects = nothing)
    _diagnostic_authenticate_inspection_authority(inspection)
    subject_index = _diagnostic_authenticate_metric_roster(inspection, expected_subjects)
    expected_subjects === nothing ||
        subject_index == length(expected_subjects) + 1 ||
        throw(
            DiagnosticError(
                :invalid_inspection,
                "diagnostic inspection subject roster disagrees with its configuration",
            ),
        )
    expected_identity = _diagnostic_inspection_identity(
        inspection.configuration_sha256,
        inspection.snapshot_identity_sha256,
        inspection.metrics,
    )
    inspection.inspection_identity_sha256 == expected_identity || throw(
        DiagnosticError(
            :invalid_inspection,
            "diagnostic inspection identity failed authentication",
        ),
    )
    return nothing
end

function _diagnostic_authenticate_reset_plan(plan, model = nothing)
    _diagnostic_authenticate_reset_authority(plan)
    prior = nothing
    for coordinate in plan.selections
        coordinate isa DiagnosticNeuronCoordinate || throw(
            DiagnosticError(
                :invalid_reset_plan,
                "diagnostic reset plan contains an invalid coordinate",
            ),
        )
        canonical = DiagnosticNeuronCoordinate(
            coordinate.block_number,
            coordinate.intermediate_index,
        )
        prior === nothing ||
            isless(prior, canonical) ||
            throw(
                DiagnosticError(
                    :invalid_reset_plan,
                    "diagnostic reset selections must be canonical, sorted, and distinct",
                ),
            )
        if model !== nothing
            canonical.block_number < model.block_count &&
            canonical.intermediate_index < model.intermediate_width || throw(
                DiagnosticError(
                    :invalid_reset_plan,
                    "diagnostic reset selection is outside the configured cohort roster",
                ),
            )
        end
        prior = canonical
    end
    return nothing
end
