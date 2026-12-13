# Shared authenticated value/initialization fixtures; no backend numerical execution.

const INITIALIZATION_REPOSITORY_ROOT = normpath(joinpath(@__DIR__, "../../../../.."))
const INITIALIZATION_GOLDEN_SEED = 0x0000000000000123
const INITIALIZATION_GRAPH_PARAMETER_PATH = "out/initial_parameters.tensorpack"
const INITIALIZATION_CANONICAL_GRAPH_RECORDS = Dict(
    "1a" => (
        "69bb3bf34e84edb04438e63a78bd11cb15342fd7233f5b0cedd061c57685c506",
        "18681c8d8133dd32241d5a30c354a19290ccecd2cf7d96340311934dbad5ed13",
    ),
    "1b" => (
        "56f34b007195545be94ecd6b4018d4f6bbece44bd7b80d9cc0c3e308b5fbfbb0",
        "631e01ac928d1942c86cddae51a60e003ecb59346da9e4f8bb092e2b612b7d60",
    ),
)
const INITIALIZATION_PROTOCOL_JSON = ("kamerton:engine_protocol:1.0", "application/json")
const INITIALIZATION_OUTPUT_IDENTITIES = Dict(
    "initial_parameters" =>
        ("kamerton:tensorpack:1.0", "application/vnd.kamerton.tensorpack.v1"),
    "initial_optimizer_state_tensorpack" =>
        ("kamerton:tensorpack:1.0", "application/vnd.kamerton.tensorpack.v1"),
    "initialization_record" => ("kamerton:initialization:1.0", "application/json"),
    "initial_neuron_reset_ledger" =>
        ("kamerton:optimizer_state:1.0", "application/json"),
    "initial_optimizer_state" => ("kamerton:optimizer_state:1.0", "application/json"),
)

initialization_members(value) = Dict(value.members)
initialization_json(bytes) = Kamerton._parse_json(Vector{UInt8}(bytes))

function initialization_authenticated_read(base_directory, relative_path, expected_sha256)
    bytes = read(joinpath(base_directory, relative_path))
    bytes2hex(Kamerton.sha256(bytes)) == expected_sha256 ||
        error("retained golden object does not authenticate: $relative_path")
    return bytes
end

initialization_authenticated_read(relative_path, expected_sha256) =
    initialization_authenticated_read(
        INITIALIZATION_REPOSITORY_ROOT,
        relative_path,
        expected_sha256,
    )

function authenticated_golden_case_artifacts(
    roster_id,
    numeric_mode;
    expected_case_id = nothing,
    case_error_message = nothing,
)
    status = initialization_members(
        initialization_json(
            read(
                joinpath(
                    INITIALIZATION_REPOSITORY_ROOT,
                    "spec",
                    "canonical-reference-status.json",
                ),
            ),
        ),
    )
    locator = initialization_members(status["suite_manifest"])
    logical_root = dirname(dirname(dirname(dirname(locator["path"]))))
    suite_root = Kamerton._runner_answer_directory(
        logical_root;
        source_root = INITIALIZATION_REPOSITORY_ROOT,
    )
    suite_manifest_path = replace(locator["path"], logical_root * "/" => ""; count = 1)
    suite = initialization_members(
        initialization_json(
            initialization_authenticated_read(
                suite_root,
                suite_manifest_path,
                locator["sha256"],
            ),
        ),
    )
    for entry in suite["cases"]
        entry_members = initialization_members(entry)
        reference = initialization_members(entry_members["manifest"])
        manifest = initialization_members(
            initialization_json(
                initialization_authenticated_read(
                    suite_root,
                    reference["path"],
                    reference["sha256"],
                ),
            ),
        )
        entry_members["roster_id"] == roster_id &&
        entry_members["numeric_mode"] == numeric_mode || continue
        if expected_case_id !== nothing && manifest["case_id"] != expected_case_id
            error(
                case_error_message === nothing ?
                "golden roster $roster_id is not case $expected_case_id" :
                case_error_message,
            )
        end
        return Dict(
            initialization_members(artifact)["role"] => (
                initialization_authenticated_read(
                    suite_root,
                    initialization_members(artifact)["path"],
                    initialization_members(artifact)["sha256"],
                ),
                initialization_members(artifact),
            ) for artifact in manifest["artifacts"]
        )
    end
    error("golden roster $roster_id/$numeric_mode is absent")
end

"""Role => (bytes, manifest artifact) for one golden case, authenticated from the status locator."""
function initialization_golden_case(roster_id, case_id, numeric_mode)
    return authenticated_golden_case_artifacts(
        roster_id,
        numeric_mode;
        expected_case_id = case_id,
    )
end

"""Role => bytes for one golden case, authenticated from the canonical status locator."""
function authenticated_golden_case_bytes(
    roster_id,
    numeric_mode;
    expected_case_id = nothing,
    case_error_message = nothing,
)
    artifacts = authenticated_golden_case_artifacts(
        roster_id,
        numeric_mode;
        expected_case_id = expected_case_id,
        case_error_message = case_error_message,
    )
    return Dict(role => payload[1] for (role, payload) in artifacts)
end
# Adapt authenticated golden graph inputs without adding a second configuration decoder.
function golden_graph_request_sources(golden, execution)
    record = authenticated_configuration_fixture(golden["configuration"])
    configuration = ConfigurationRecord(
        contract_id = CONFIGURATION_CONTRACT_ID,
        model_configuration = record.model_configuration,
        workload_configuration = record.workload_configuration,
        optimizer_configuration = nothing,
        execution_configuration = execution,
    )
    sources = golden_tensorpack_sources(
        golden,
        (
            ("parameters", "initial_parameters"),
            ("input", "logical_input"),
            ("target", "logical_target"),
        ),
    )
    return configuration, sources
end

const GOLDEN_CONFIGURATION_ROSTERS = (
    ("1a", "case1_benign_graph_v1"),
    ("1b", "case1_benign_graph_v1"),
    ("1-adv", "case1_adversarial_single_apply_v1"),
    ("2a", "adamw32_four_apply_v1"),
    ("2b", "adamw32_four_apply_v1"),
    ("3", "hybrid_q8_four_apply_v1"),
)

function golden_configuration_member(bytes, name)
    return String(
        Kamerton._canonical_json(
            initialization_members(Kamerton._parse_json(Vector{UInt8}(bytes)))[name],
        ),
    )
end
