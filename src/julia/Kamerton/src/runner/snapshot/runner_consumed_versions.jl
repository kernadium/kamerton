"""Meanings actually interpreted by shared Julia producers, codecs and selftests."""
const _RUNNER_CONSUMED_VERSION_KEYS = _CONSUMED_VERSION_KEYS

function _runner_version_maps(value)
    return _runner_snapshot_fact("consumed versions") do
        _consumed_version_maps(value)
    end
end

function _runner_consumed_versions()
    return _runner_snapshot_fact("consumed version declaration") do
        _consumed_version_projection(_RUNNER_CONSUMED_VERSION_KEYS)
    end
end

"""Validate actual meanings; known unconsumed generation meanings remain opaque."""
function _runner_require_version_maps(
    value;
    expected = _runner_consumed_versions(),
    exact = true,
)
    return _runner_snapshot_fact("consumed versions") do
        _require_consumed_version_maps(value; expected, exact)
    end
end

function _runner_require_snapshot_versions(snapshot)
    expected = _runner_consumed_versions()
    try
        return _runner_require_version_maps(
            _JsonObject(
                Pair{String,Any}[
                    String(category) => get(snapshot, String(category), nothing) for
                    category in keys(_RUNNER_CONSUMED_VERSION_KEYS)
                ],
            );
            expected,
        )
    catch error
        error isa RunnerError || rethrow()
        throw(_runner_producer_mismatch("snapshot semantic versions differ"))
    end
end
