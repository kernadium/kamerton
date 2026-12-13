"""Runtime BDD tests for closed Mojo configuration validation."""

from std.testing import assert_equal, TestSuite

from kamerton_mojo.configuration import (
    ConfigurationError,
    ConfigurationRecord,
    LossIdentity,
    NumericDataType,
    OptimizerVariant,
    ExecutionConfiguration,
    ModelConfiguration,
    OptimizerConfiguration,
    WorkloadConfiguration,
)
from kamerton_mojo.configuration.validation import (
    _validate_configuration_records,
)
from kamerton_mojo.cryptography import (
    _bytes_equal,
    _digest_matches,
    _is_lowercase_sha256,
)


def _validate_admitted(
    model: ModelConfiguration,
    optimizer: Optional[OptimizerConfiguration],
    var execution: ExecutionConfiguration,
) raises -> ConfigurationRecord:
    try:
        var workload = WorkloadConfiguration(
            3, LossIdentity.from_identifier("mean_squared_error")
        )
        return _validate_configuration_records(
            "kamerton:configuration:1.0",
            model,
            workload,
            optimizer,
            execution^,
        )
    except error:
        raise Error("unexpected_configuration_refusal:" + error.identifier())


def _valid_model() raises -> ModelConfiguration:
    try:
        return ModelConfiguration(
            8,
            16,
            32,
            2,
            4,
            False,
            0.000001,
        )
    except error:
        raise Error("unexpected_model_refusal:" + error.identifier())


def _valid_optimizer() raises -> OptimizerConfiguration:
    try:
        return OptimizerConfiguration(
            OptimizerVariant.from_identifier("adamw32"),
            0.001,
            0.9,
            0.95,
            0.00000001,
            0.1,
        )
    except error:
        raise Error("unexpected_optimizer_refusal:" + error.identifier())


def _valid_execution() raises -> ExecutionConfiguration:
    try:
        var fp32 = NumericDataType.from_identifier("fp32")
        return ExecutionConfiguration(
            "mojo_cpu",
            "host",
            "mojo",
            "fp32",
            "x86_64",
            "cpu_0",
            fp32,
            fp32,
            fp32,
            fp32,
            "deny",
        )
    except error:
        raise Error("unexpected_execution_refusal:" + error.identifier())


def _optimizer_admitted(
    configuration: ConfigurationRecord,
) raises -> OptimizerConfiguration:
    try:
        return configuration.optimizer_configuration()
    except error:
        raise Error("unexpected_optimizer_access_refusal:" + error.identifier())


def _execution_admitted(
    configuration: ConfigurationRecord,
) raises -> ExecutionConfiguration:
    try:
        return configuration.execution_configuration()
    except error:
        raise Error("unexpected_execution_access_refusal:" + error.identifier())


def _assert_configuration_refusal(
    case_id: String, observed: ConfigurationError, expected: ConfigurationError
) raises:
    if observed != expected:
        raise Error(case_id + ":wrong_error:" + observed.identifier())
    assert_equal(observed.identifier(), expected.identifier())


def test_should_bind_validated_records_when_runtime_configuration_is_valid() raises:
    # Given: Runtime model, optimizer, and execution values admitted by closed registries.
    var model = _valid_model()
    var optimizer: Optional[OptimizerConfiguration] = _valid_optimizer()
    var execution = _valid_execution()
    # When: The exact configuration facade operation binds the records.
    var configuration = _validate_admitted(model, optimizer, execution^)
    # Then: The validated identities and values remain available without defaults.
    assert_equal(configuration.model_configuration().model_width(), Int32(16))
    assert_equal(configuration.has_optimizer_configuration(), True)
    assert_equal(
        _optimizer_admitted(configuration).optimizer_variant().identifier(),
        "adamw32",
    )
    assert_equal(ConfigurationError.semantic.identifier(), "semantic")


def test_should_refuse_runtime_configuration_when_values_are_invalid() raises:
    # Given: Invalid dimension, epsilon, optimizer, and execution dtype values.
    var optimizer: OptimizerVariant
    var fp32: NumericDataType
    var fp64: NumericDataType
    try:
        optimizer = OptimizerVariant.from_identifier("adamw32")
        fp32 = NumericDataType.from_identifier("fp32")
        fp64 = NumericDataType.from_identifier("fp64")
    except error:
        raise Error("unexpected_registry_refusal:" + error.identifier())
    # When: Each invalid value reaches its owning configuration constructor.
    # Then: Each constructor refuses before a ConfigurationRecord exists.
    var refusal_count = 0
    try:
        _ = ModelConfiguration(0, 16, 32, 2, 4, False, 0.000001)
    except error:
        refusal_count += 1
        _assert_configuration_refusal(
            "CONFIG_MODEL_DIMENSION", error, ConfigurationError.semantic
        )
    try:
        _ = ModelConfiguration(8, 16, 32, 2, 4, False, 0.0)
    except error:
        refusal_count += 1
        _assert_configuration_refusal(
            "CONFIG_RMS_EPSILON", error, ConfigurationError.semantic
        )
    try:
        _ = OptimizerConfiguration(optimizer, 0.0, 0.9, 0.95, 0.00000001, 0.1)
    except error:
        refusal_count += 1
        _assert_configuration_refusal(
            "CONFIG_LEARNING_RATE", error, ConfigurationError.semantic
        )
    try:
        _ = ExecutionConfiguration(
            "mojo_cpu",
            "host",
            "mojo",
            "strict_fp64",
            "x86_64",
            "cpu_0",
            fp32,
            fp64,
            fp32,
            fp64,
            "deny",
        )
    except error:
        refusal_count += 1
        _assert_configuration_refusal(
            "CONFIG_COMPUTE_STORAGE_DTYPE", error, ConfigurationError.semantic
        )
    assert_equal(refusal_count, 4)


def test_should_expose_stable_syntax_when_registry_identifier_is_unknown() raises:
    # Given: One identifier outside every closed configuration registry.
    var refusal_count = 0
    # When: Each public registry parser receives that unknown identifier.
    try:
        _ = LossIdentity.from_identifier("unknown")
    except error:
        refusal_count += 1
        _assert_configuration_refusal(
            "CONFIG_LOSS_IDENTITY", error, ConfigurationError.syntax
        )
    try:
        _ = OptimizerVariant.from_identifier("unknown")
    except error:
        refusal_count += 1
        _assert_configuration_refusal(
            "CONFIG_OPTIMIZER_VARIANT", error, ConfigurationError.syntax
        )
    try:
        _ = NumericDataType.from_identifier("unknown")
    except error:
        refusal_count += 1
        _assert_configuration_refusal(
            "CONFIG_NUMERIC_DTYPE", error, ConfigurationError.syntax
        )
    # Then: No parser leaks a generic Error or asks callers to parse text.
    assert_equal(refusal_count, 3)


def test_should_preserve_absent_sections_when_configuration_has_no_batch() raises:
    # Given: A model-only initialization configuration has no workload or optimizer.
    var execution = _valid_execution()
    var model = _valid_model()
    var configuration: ConfigurationRecord
    try:
        configuration = _validate_configuration_records(
            "kamerton:configuration:1.0",
            model,
            Optional[WorkloadConfiguration](),
            Optional[OptimizerConfiguration](),
            execution^,
        )
    except error:
        raise Error("unexpected_no_batch_refusal:" + error.identifier())
    # When: The admitted record exposes its section-presence discriminants.
    var has_workload = configuration.has_workload_configuration()
    var has_optimizer = configuration.has_optimizer_configuration()
    # Then: Neither absent section is synthesized from model values.
    assert_equal(has_workload, False)
    assert_equal(has_optimizer, False)
    var refused = False
    try:
        _ = configuration.workload_configuration()
    except error:
        refused = error == ConfigurationError.semantic
    assert_equal(refused, True)


def test_should_preserve_absent_loss_when_prediction_workload_is_admitted() raises:
    # Given: Prediction-only and loss-bearing workloads share the same batch size.
    var prediction: WorkloadConfiguration
    var training: WorkloadConfiguration
    var copied: WorkloadConfiguration
    try:
        prediction = WorkloadConfiguration(3, Optional[LossIdentity]())
        training = WorkloadConfiguration(
            3, LossIdentity.from_identifier("mean_squared_error")
        )
        # When: Copy and matching inspect the explicit optional loss identity.
        copied = prediction.validated_copy()
    except error:
        raise Error("unexpected_prediction_refusal:" + error.identifier())
    # Then: Absence stays distinct from either registered loss value.
    assert_equal(copied.batch_size(), Int32(3))
    assert_equal(copied.has_loss_identity(), False)
    assert_equal(copied.matches(prediction), True)
    assert_equal(copied.matches(training), False)
    assert_equal(copied.matches_loss_identity("mean_squared_error"), False)
    var refused = False
    try:
        _ = copied.loss_identity()
    except error:
        refused = error == ConfigurationError.semantic
    assert_equal(refused, True)


def test_should_refuse_workload_when_batch_is_outside_its_exact_domain() raises:
    # Given: Both adjacent invalid bounds of the positive signed-32-bit domain.
    var batches: List[Int64] = [0, 2147483648]
    var refused = 0
    # When: The owning workload constructor receives each invalid batch.
    for batch in batches:
        try:
            _ = WorkloadConfiguration(batch, Optional[LossIdentity]())
        except error:
            _assert_configuration_refusal(
                "CONFIG_WORKLOAD_BATCH", error, ConfigurationError.semantic
            )
            refused += 1
    # Then: Neither out-of-domain value is narrowed or moved into the model.
    assert_equal(refused, 2)


def test_should_refuse_forged_workload_when_validated_copy_is_requested() raises:
    # Given: Forged adjacent batch and loss values bypass the public constructor.
    var candidates = List[WorkloadConfiguration]()
    try:
        var batch = WorkloadConfiguration(1, Optional[LossIdentity]())
        batch._batch_size = 0
        candidates.append(batch)
        var loss = LossIdentity.from_identifier("mean_squared_error")
        var identity = WorkloadConfiguration(1, loss)
        loss._code = 2
        identity._loss_identity = loss
        candidates.append(identity)
    except error:
        raise Error("unexpected_workload_fixture_refusal:" + error.identifier())
    # When: The same validating copy used by graph consumers receives each value.
    var expected: List[String] = ["semantic", "syntax"]
    var refused = 0
    for index in range(len(candidates)):
        try:
            _ = candidates[index].validated_copy()
        except error:
            assert_equal(error.identifier(), expected[index])
            refused += 1
    # Then: Neither implicit-copy synthesis nor overload resolution bypasses validation.
    assert_equal(refused, 2)


def test_should_validate_lowercase_sha256_when_digest_grammar_is_checked() raises:
    # Given: Exact 64-byte lowercase hex and adjacent length/case/symbol faults.
    var valid = (
        "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
    )
    var uppercase = (
        "0123456789ABCDEF0123456789abcdef0123456789abcdef0123456789abcdef"
    )
    var non_hex = (
        "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdeg"
    )
    var short = "0123456789abcdef"
    # When: Shared cryptography SHA-256 grammar admission inspects each text.
    # Then: Only the exact 64-byte lowercase hexadecimal digest is accepted.
    assert_equal(_is_lowercase_sha256(valid), True)
    assert_equal(_is_lowercase_sha256(uppercase), False)
    assert_equal(_is_lowercase_sha256(non_hex), False)
    assert_equal(_is_lowercase_sha256(short), False)


def test_should_match_only_equal_length_inputs_when_digests_are_compared() raises:
    # Given: Equal, differing-byte, and unequal-length digest and byte inputs.
    var baseline = (
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    )
    var differing = (
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b854"
    )
    var left_bytes: List[UInt8] = [1, 2, 3, 4]
    var right_bytes: List[UInt8] = [1, 2, 3, 5]
    var short_bytes: List[UInt8] = [1, 2, 3]
    # When: Shared equal-length digest and byte comparators inspect each pair.
    # Then: Equal inputs match while differing bytes or unequal lengths fail.
    assert_equal(_digest_matches(baseline, baseline), True)
    assert_equal(_digest_matches(baseline, differing), False)
    assert_equal(_digest_matches(baseline, "e3b0c442"), False)
    assert_equal(_bytes_equal(left_bytes, left_bytes), True)
    assert_equal(_bytes_equal(left_bytes, right_bytes), False)
    assert_equal(_bytes_equal(left_bytes, short_bytes), False)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
