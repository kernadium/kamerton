struct RunnerArtifactWrite
    destination::String
    bytes::String
    is_report::Bool

    function RunnerArtifactWrite(
        destination::AbstractString,
        bytes::AbstractVector{UInt8},
        is_report::Bool,
    )
        isempty(destination) &&
            throw(RunnerError(:output_commit_failed, "artifact destination is empty"))
        return new(String(destination), _runner_owned_bytes(bytes), is_report)
    end
end

struct RunnerArtifactWriteReceipt
    destination::String
    byte_count::UInt64
    sha256::String

    function RunnerArtifactWriteReceipt(destination, byte_count, sha256_value)
        destination isa AbstractString && !isempty(destination) || throw(
            RunnerError(:output_commit_failed, "publication receipt destination is empty"),
        )
        count =
            byte_count isa UInt64 ? byte_count :
            try
                UInt64(byte_count)
            catch
                throw(
                    RunnerError(
                        :output_commit_failed,
                        "publication receipt byte count is invalid",
                    ),
                )
            end
        return new(
            String(destination),
            count,
            _runner_sha256(sha256_value, "publication receipt sha256"),
        )
    end
end

struct RunnerPublicationReceipt
    artifacts::Tuple

    function RunnerPublicationReceipt(artifacts)
        captured = Tuple(artifacts)
        all(item -> item isa RunnerArtifactWriteReceipt, captured) || throw(
            RunnerError(
                :output_commit_failed,
                "publication receipt contains an invalid row",
            ),
        )
        return new(captured)
    end
end

abstract type AbstractRunnerArtifactWriter end
abstract type AbstractRunnerExecutor end

# Backend-neutral dispatch ports. Concrete route admission and products stay engine-owned.
function _runner_native_training_products(
    executor::AbstractRunnerExecutor,
    request::RunnerRequest,
    configuration::ConfigurationRecord,
    sources::NamedTuple,
)
    throw(
        MethodError(
            _runner_native_training_products,
            (executor, request, configuration, sources),
        ),
    )
end
function _runner_cached_forward_products end
function _runner_cached_backward_products end
function _runner_reset_execution_candidate end
function _runner_train_step_execution_products end
function _runner_train_execution_steps end
function _runner_inspect_route end
function _runner_selftest_graph_products end
function _runner_selftest_apply_candidate end
function _runner_apply_execution_candidate end
function _runner_admit_forward_execution end
function _runner_admit_backward_execution end
function _runner_admit_train_step_execution end
function _runner_admit_apply_execution end
function _runner_admit_reset_execution end
function _runner_admit_initialization_execution end
function _runner_admit_selftest_execution end
function _runner_backward_route end
function _runner_backward_numerics end
function _runner_backward_numerics_failure end
function _runner_capability_failure end
function _runner_capability_entry end
function _runner_execute_capabilities end
function _runner_initialization_parameters end
function _execute_runner_request end

"""Writer-support query; adapters must answer against the same create-once namespace."""
function artifact_exists(::AbstractRunnerArtifactWriter, ::AbstractString)
    throw(
        RunnerError(
            :writer_contract_missing,
            "artifact writer does not implement existence",
        ),
    )
end

"""
Writer-support bulk commit. Adapters must recheck containment and links under the supplied root,
then publish all entries create-once or none and return exact receipts in the same order.
"""
function publish_create_once!(::AbstractRunnerArtifactWriter, ::AbstractString, ::Tuple)
    throw(
        RunnerError(
            :writer_contract_missing,
            "artifact writer does not implement publication",
        ),
    )
end

function _execute_runner_request(::AbstractRunnerExecutor, ::RunnerRequest, ::Tuple)
    throw(RunnerError(:executor_contract_missing, "runner executor is not implemented"))
end
