"""Authenticate acquisition-to-native-report joins before measured-rung selection."""

from pathlib import Path
from typing import Literal, cast

from ..jsonio import JsonObject, load_json, require_object
from ..supervision.process_supervision import CLEAN_DESCENDANTS_STATUS
from .context import context_binding, power_policy_sha256
from .errors import ConfigurationError
from .probe_reports.cpu_roof_probe_report import load_verified_cpu_roof_probe_report
from .probe_reports.native_source import verified_probe_source
from .probe_reports.roof_probe_report import load_verified_roof_probe_report
from .work_model.ladder import MeasuredRung, rung_from_verified_report


def load_acquired_rung(
    target: Literal["cpu", "gpu"], report_path: Path, receipt_path: Path, root: Path
) -> MeasuredRung:
    """Sentinel-only reports and schema-only assertions are never accepted."""
    if target not in {"cpu", "gpu"}:
        raise ConfigurationError("native report target is outside the closed CPU/GPU set")
    receipt = load_json(receipt_path, "standalone acquisition receipt")
    if (
        receipt.get("exit_code") != 0
        or receipt.get("status") != "success"
        or type(receipt.get("exit_code")) is not int
        or receipt.get("cleanup") != CLEAN_DESCENDANTS_STATUS
        or receipt.get("publication_eligible") is not False
    ):
        raise ConfigurationError(
            "native acquisition receipt does not establish a clean successful invocation"
        )
    verify = (
        load_verified_cpu_roof_probe_report if target == "cpu" else load_verified_roof_probe_report
    )
    verified = verify(report_path, repository_root=root)
    binding = cast(JsonObject, verified.artifact.document["execution_binding"])
    source = verified_probe_source(root, binding["source"], "cpu" if target == "cpu" else "rocm")
    if any(key not in receipt or receipt[key] != value for key, value in source.items()):
        raise ConfigurationError("native acquisition source differs from the executed probe")
    context = require_object(receipt["context"], "actual measured context")
    expected = context_binding(
        verified.artifact,
        require_object(context["before"], "power before"),
        require_object(context["after"], "power after"),
        require_object(context["execution_environment"], "actual execution environment"),
    )
    if any(
        context.get(name) != expected[name]
        for name in ("identity", "report_sha256", "machine_toolchain_power_sha256")
    ):
        raise ConfigurationError("acquisition/report/power-policy context binding differs")
    arguments = receipt.get("argv")
    if (
        not isinstance(arguments, list)
        or not arguments
        or any(not isinstance(argument, str) for argument in arguments)
    ):
        raise ConfigurationError("native receipt lacks its actual argv")
    binding = cast(JsonObject, verified.artifact.document["execution_binding"])
    executable = cast(JsonObject, binding["executable"])
    expected_executable = root / str(executable["executed_repository_relative_path"])
    if (
        arguments[0] != str(expected_executable)
        or arguments.count("--report") != 1
        or arguments.count("--repository-root") != 1
    ):
        raise ConfigurationError("native argv differs from its captured executable/root/report")
    if max(arguments.index("--report"), arguments.index("--repository-root")) + 1 >= len(arguments):
        raise ConfigurationError("native argv lacks its controlled root/report value")
    if arguments[arguments.index("--report") + 1] != str(report_path) or arguments[
        arguments.index("--repository-root") + 1
    ] != str(root):
        raise ConfigurationError("native receipt points to another root or report")
    policy = require_object(
        require_object(expected["identity"], "context identity")["power_policy"], "power policy"
    )
    power_obs = require_object(policy["power_profile"], "power profile")
    profile_value = power_obs.get("value")
    if (
        power_obs.get("status") != "observed"
        or not isinstance(profile_value, str)
        or not profile_value.strip()
    ):
        raise ConfigurationError("native receipt lacks an observed power profile")
    return rung_from_verified_report(
        verified,
        str(expected["machine_toolchain_power_sha256"]),
        power_profile=profile_value.strip(),
        power_policy_sha256=power_policy_sha256(policy),
    )
