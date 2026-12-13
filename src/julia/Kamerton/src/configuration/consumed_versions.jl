"""Closed meanings supplied by the one source-owned semantic declaration."""
const _CONSUMED_VERSION_KEYS = (
    spec_versions = (
        "graph",
        "initialization",
        "neuron_reset_prng",
        "optimizer_age",
        "parameter_roles",
        "update_cohorts",
    ),
    file_format_versions = (
        "activation_cache",
        "case_manifest",
        "configuration",
        "diagnostic_capture",
        "gradient_snapshot",
        "initialization_record",
        "neuron_reset_event",
        "neuron_reset_generation_ledger",
        "optimizer_fp32",
        "optimizer_q8",
        "optimizer_state",
        "suite_manifest",
        "tensorpack",
    ),
    protocol_versions = ("engine",),
)
const _INITIALIZATION_VERSION_KEYS = (
    spec_versions = ("graph", "initialization", "parameter_roles"),
    file_format_versions = ("configuration", "initialization_record", "tensorpack"),
    protocol_versions = ("engine",),
)
const _NEURON_RESET_VERSION_KEYS = (
    spec_versions = (
        "graph",
        "initialization",
        "neuron_reset_prng",
        "optimizer_age",
        "parameter_roles",
        "update_cohorts",
    ),
    file_format_versions = (
        "configuration",
        "initialization_record",
        "neuron_reset_event",
        "neuron_reset_generation_ledger",
        "optimizer_fp32",
        "optimizer_q8",
        "optimizer_state",
        "tensorpack",
    ),
    protocol_versions = ("engine",),
)

function _consumed_version_maps(value)
    categories = String.(keys(_CONSUMED_VERSION_KEYS))
    document = _closed_object(value, Tuple(categories), "consumed versions")
    result = Dict{String,Any}()
    for category in categories
        mapping = document[category]
        mapping isa _JsonObject ||
            throw(ConfigurationError("consumed version category is not an object"))
        members = Dict(mapping.members)
        for (name, version) in members
            valid_identifier(text) =
                text isa String &&
                !isempty(text) &&
                all(character -> '!' <= character <= '~', text)
            valid_identifier(name) &&
            valid_identifier(version) &&
            !occursin(r"^[0-9]+\z", version) &&
            !occursin(r"^(?:[0-9a-f]{40}|[0-9a-f]{64})\z", version) ||
                throw(ConfigurationError("consumed versions require semantic identifiers"))
        end
        result[category] = members
    end
    return result
end

function _consumed_versions()
    path = normpath(joinpath(@__DIR__, "../../../../../spec/assets/consumed-versions.json"))
    islink(path) && throw(ConfigurationError("consumed version declaration is a symlink"))
    bytes = read(path)
    value = _parse_json(bytes)
    _canonical_json(value) == bytes ||
        throw(ConfigurationError("consumed version declaration is not canonical"))
    versions = _consumed_version_maps(value)
    for category in keys(_CONSUMED_VERSION_KEYS)
        Set(keys(versions[String(category)])) ==
        Set(getfield(_CONSUMED_VERSION_KEYS, category)) ||
            throw(ConfigurationError("consumed version meaning names differ"))
    end
    return versions
end

function _consumed_version_projection(version_keys)
    versions = _consumed_versions()
    return Dict{String,Any}(
        String(category) => Dict{String,Any}(
            name => versions[String(category)][name] for
            name in getfield(version_keys, category)
        ) for category in keys(_CONSUMED_VERSION_KEYS)
    )
end

function _require_consumed_version_maps(
    value;
    expected = _consumed_versions(),
    exact = true,
)
    versions = _consumed_version_maps(value)
    known = _consumed_versions()
    for category in keys(known)
        observed = versions[category]
        all(name -> haskey(known[category], name), keys(observed)) ||
            throw(ConfigurationError("unknown consumed version meaning"))
        required = expected[category]
        all(pair -> get(observed, first(pair), nothing) == last(pair), required) ||
            throw(ConfigurationError("consumed semantic version differs or is missing"))
        !exact ||
            Set(keys(observed)) == Set(keys(required)) ||
            throw(ConfigurationError("snapshot has unconsumed version meanings"))
    end
    return nothing
end

function _require_record_versions(document, version_keys)
    value = _JsonObject(
        Pair{String,Any}[
            String(category) => document[String(category)] for
            category in keys(version_keys)
        ],
    )
    return _require_consumed_version_maps(
        value;
        expected = _consumed_version_projection(version_keys),
    )
end
