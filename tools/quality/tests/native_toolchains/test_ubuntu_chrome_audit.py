"""In-image installed tool verification and Ubuntu Chrome apt/GPG/policy audits."""

from __future__ import annotations

import json
import os
import re
import stat
import subprocess
import sys
from pathlib import Path

import pytest
from kamerton_build.prerequisites import container_installed_tools, container_pins

from tools.quality.tests.build_frontdoor.build_frontdoor_support import ROOT


def _matching_installed_responses(
    pins: container_pins.RepositoryToolPins,
) -> tuple[dict[tuple[str, ...], tuple[bool, str]], dict[str, str]]:
    args = pins.args
    responses: dict[tuple[str, ...], tuple[bool, str]] = {
        (f"python{args['PYTHON_MINOR']}", "--version"): (True, f"Python {args['PYTHON_VERSION']}"),
        ("node", "--version"): (True, f"v{args['NODE_VERSION']}"),
        ("dotnet", "--version"): (True, args["DOTNET_SDK_VERSION"]),
        ("rustc", f"+{args['RUST_VERSION']}", "--version"): (
            True,
            f"rustc {args['RUST_VERSION']} (deadbeef 2026-12-01)",
        ),
        ("julia", "--version"): (True, f"julia version {args['JULIA_VERSION']}"),
        ("mojo", "--version"): (True, args["MOJO_BUILD_VERSION"]),
        ("mblack", "--version"): (True, f"mblack, {args['MBLACK_CLI_VERSION']}"),
        ("rustup", "component", "list", "--installed", "--toolchain", args["RUST_VERSION"]): (
            True,
            "\n".join(f"{name}-x86_64-unknown-linux-gnu" for name in pins.rust_components),
        ),
        ("rustup", "target", "list", "--installed", "--toolchain", args["RUST_VERSION"]): (
            True,
            "\n".join(pins.rust_targets),
        ),
        ("chromium-browser", "--version"): (True, f"Chromium {pins.browser_min_major}.0.0.1"),
    }
    packages = {
        "max": args["MAX_VERSION"],
        "max-mojo-libs": args["MAX_VERSION"],
        "max-core": args["MAX_VERSION"],
        "mblack": args["MBLACK_VERSION"],
    }
    return responses, packages


def test_should_reject_installed_version_drift_when_probing_container_tools() -> None:
    # Given: actual probe responses matching every live repository pin.
    pins = container_pins.read_repository_pins(ROOT)
    good_responses, good_packages = _matching_installed_responses(pins)
    # When: verify_installed_tools checks matching outputs vs one planted wrong installed version.
    assert (
        container_installed_tools.verify_installed_tools(
            ROOT, lambda argv: good_responses[argv], max_packages=good_packages
        )
        == []
    )
    wrong_python = {
        **good_responses,
        (f"python{pins.args['PYTHON_MINOR']}", "--version"): (True, "Python 3.14.11"),
    }
    wrong_node = {**good_responses, ("node", "--version"): (True, "v26.13.0")}
    wrong_browser = {
        **good_responses,
        ("chromium-browser", "--version"): (True, "Chromium 120.0.0.1"),
    }
    wrong_max = {**good_packages, "max": "26.6.0"}
    launched_headless: list[tuple[str, ...]] = []

    def recording_probe(
        table: dict[tuple[str, ...], tuple[bool, str]], argv: tuple[str, ...]
    ) -> tuple[bool, str]:
        if "--headless" in argv:
            launched_headless.append(argv)
            return True, "<html><head></head><body></body></html>"
        if argv[0] == "/opt/venvs/mojo/bin/python":
            return True, json.dumps(good_packages)
        return table[argv]

    # Then: every planted installed-version mismatch is rejected with no override path,
    # and a below-floor browser is never launched with --headless even when DOM check is requested.
    assert any(
        "installed python" in item
        for item in container_installed_tools.verify_installed_tools(
            ROOT, lambda argv: wrong_python[argv], max_packages=good_packages
        )
    )
    assert any(
        "installed node" in item
        for item in container_installed_tools.verify_installed_tools(
            ROOT, lambda argv: wrong_node[argv], max_packages=good_packages
        )
    )
    assert any(
        "installed browser" in item
        for item in container_installed_tools.verify_installed_tools(
            ROOT,
            lambda argv: recording_probe(wrong_browser, argv),
            max_packages=good_packages,
            check_headless_browser=True,
        )
    )
    assert launched_headless == []
    assert any(
        "installed package max=" in item
        for item in container_installed_tools.verify_installed_tools(
            ROOT, lambda argv: good_responses[argv], max_packages=wrong_max
        )
    )
    assert (
        container_installed_tools.main(
            [
                "--repository-root",
                str(ROOT),
                "--browser",
                "chromium-browser",
                "--check-headless-browser",
                "--json",
            ],
            probe=lambda argv: recording_probe(good_responses, argv),
        )
        == 0
    )
    assert len(launched_headless) == 1


def _stage_ubuntu_chrome_fixture(
    tmp_path: Path,
) -> tuple[Path, Path, Path, Path]:
    policy_path = tmp_path / "kamerton-no-telemetry.json"
    policy_path.write_text(
        json.dumps(container_installed_tools._REQUIRED_CHROME_POLICY), encoding="utf-8"
    )
    apt_root = tmp_path / "apt"
    (apt_root / "sources.list.d").mkdir(parents=True)
    (apt_root / "trusted.gpg.d").mkdir(parents=True)
    (apt_root / "keyrings").mkdir(parents=True)
    scoped_keyring = apt_root / "keyrings/google-chrome.gpg"
    return (
        policy_path,
        tmp_path / "absent-cron",
        apt_root,
        scoped_keyring,
    )


def _extract_embedded_chrome_audit_script(containerfile: Path) -> str:
    text = containerfile.read_text(encoding="utf-8")
    match = re.search(
        r"&& printf '%s\\n' \\\n(.*?)\n\s*> \"\$\{tmpdir\}/audit_chrome_apt\.py\"",
        text,
        re.DOTALL,
    )
    assert match is not None, "embedded audit_chrome_apt.py block not found in Containerfile"
    lines: list[str] = []
    for raw in match.group(1).splitlines():
        stripped = raw.strip()
        if stripped.endswith("\\"):
            stripped = stripped[:-1].strip()
        assert stripped.startswith("'") and stripped.endswith("'"), f"unexpected line: {raw!r}"
        lines.append(stripped[1:-1])
    return "\n".join(lines) + "\n"


def test_should_audit_ubuntu_chrome_apt_scope_and_gpg_when_installed_tools_checks(
    tmp_path: Path,
) -> None:
    # Given: a clean post-install Ubuntu apt/policy tree (no Google sources or build-time keyring)
    # plus negative controls for leftover postinst .sources, .list, custom dl.google.com source,
    # leftover build-time keyring, system-wide Google key, and failed GPG inspection.
    policy_path, cron_path, apt_root, scoped_keyring = _stage_ubuntu_chrome_fixture(tmp_path)
    pinned = container_pins.GOOGLE_CHROME_KEY_FPR
    google_colons = (
        "pub:-:4096:1:7721F63BD38B4796:1460448000:::-:::scSC:::::::\n"
        f"fpr:::::::::{pinned}:\n"
        "uid:-::::1460448000::0::Google Inc. (Linux Packages Signing Authority):\n"
    )
    unrelated_colons = (
        "pub:-:4096:1:0:1::::::scSC:\nfpr:::::::::1111111111111111111111111111111111111111:\n"
    )

    def gpg_probe(argv: tuple[str, ...]) -> tuple[bool, str]:
        if argv[-1].endswith("broken.gpg"):
            return False, "gpg: no valid OpenPGP data found"
        if argv[-1].endswith("google.gpg"):
            return True, google_colons
        return True, unrelated_colons

    def run_audit() -> list[str]:
        return container_installed_tools.audit_ubuntu_chrome_policy(
            policy_path=policy_path,
            cron_path=cron_path,
            apt_sources_root=apt_root,
            scoped_keyring=scoped_keyring,
            probe=gpg_probe,
        )

    # When: auditing clean state, then each planted leftover Google apt source or key defect.
    clean_errors = run_audit()
    postinst_source = apt_root / "sources.list.d/google-chrome.sources"
    postinst_source.write_text(
        "X-Repolib-Name: Google Chrome\n"
        "Types: deb\n"
        "URIs: https://dl.google.com/linux/chrome-stable/deb/\n"
        "Suites: stable\n"
        "Components: main\n"
        "Signed-By: /usr/share/keyrings/google-chrome.gpg\n",
        encoding="utf-8",
    )
    postinst_source_errors = run_audit()
    postinst_source.unlink()
    extra_list = apt_root / "sources.list.d/google-chrome.list"
    extra_list.write_text(
        "deb [arch=amd64] https://dl.google.com/linux/chrome/deb/ stable main\n", encoding="utf-8"
    )
    extra_list_errors = run_audit()
    extra_list.unlink()
    custom_source = apt_root / "sources.list.d/custom-mirror.sources"
    custom_source.write_text(
        "Types: deb\nURIs: https://dl.google.com/linux/chrome-stable/deb/\n", encoding="utf-8"
    )
    custom_source_errors = run_audit()
    custom_source.unlink()
    scoped_keyring.write_bytes(b"leftover-keyring")
    leftover_keyring_errors = run_audit()
    scoped_keyring.unlink()
    leaked_trusted = apt_root / "trusted.gpg.d/google.gpg"
    leaked_trusted.write_bytes(b"leaked-key")
    leaked_trusted_errors = run_audit()
    leaked_trusted.unlink()
    (apt_root / "trusted.gpg.d/broken.gpg").write_bytes(b"corrupt")
    failed_gpg_errors = run_audit()
    # Then: clean passes and every planted Google source, keyring, or GPG defect fails closed.
    assert clean_errors == []
    assert any("leftover Google apt source file" in item for item in postinst_source_errors)
    assert any("leftover Google apt source file" in item for item in extra_list_errors)
    assert any("leftover Google apt source entry" in item for item in custom_source_errors)
    assert any("leftover build-time Google apt keyring" in item for item in leftover_keyring_errors)
    assert any("system-wide Google apt key" in item for item in leaked_trusted_errors)
    assert any("failed to inspect global apt keyring" in item for item in failed_gpg_errors)


def _write_stub_gpg(bin_dir: Path, pinned: str, subkey_fpr: str) -> None:
    bin_dir.mkdir(exist_ok=True)
    other_fpr = "1" * 40
    wrong_fpr = "2" * 40
    gpg_stub = bin_dir / "gpg"
    gpg_stub.write_text(
        "#!/bin/sh\n"
        'case "$3" in\n'
        "  *google-chrome.gpg)\n"
        '    IFS= read -r mode < "$3" || :\n'
        '    if [ "$mode" = "wrong-primary" ]; then\n'
        f'      printf "pub:-:4096:1:1111111111111111:1::::::scSC:\\nfpr:::::::::{wrong_fpr}:\\n"\n'
        '    elif [ "$mode" = "extra-primary" ]; then\n'
        f'      printf "pub:-:4096:1:7721F63BD38B4796:1::::::scSC:\\nfpr:::::::::{pinned}:\\n'
        f'pub:-:4096:1:1111111111111111:1::::::scSC:\\nfpr:::::::::{wrong_fpr}:\\n"\n'
        "    else\n"
        f'      printf "pub:-:4096:1:7721F63BD38B4796:1::::::scSC:\\nfpr:::::::::{pinned}:\\n'
        f'sub:-:4096:1:32EE5355A6BC6E42:1::::::s:\\nfpr:::::::::{subkey_fpr}:\\n"\n'
        "    fi\n"
        "    ;;\n"
        "  *leaked-subkey.gpg)\n"
        f'    printf "pub:-:4096:1:0:1::::::scSC:\\nfpr:::::::::{subkey_fpr}:\\n"\n'
        "    ;;\n"
        "  *)\n"
        f'    printf "pub:-:4096:1:0:1::::::scSC:\\nfpr:::::::::{other_fpr}:\\n"\n'
        "    ;;\n"
        "esac\n",
        encoding="utf-8",
    )
    gpg_stub.chmod(gpg_stub.stat().st_mode | stat.S_IXUSR)


def _stage_embedded_chrome_audit(
    tmp_path: Path,
) -> tuple[Path, Path, Path, Path, str, dict[str, str]]:
    script_path = tmp_path / "audit_chrome_apt.py"
    script_path.write_text(
        _extract_embedded_chrome_audit_script(ROOT / "containers/ubuntu-24.04-cpu.Containerfile"),
        encoding="utf-8",
    )
    apt_root = tmp_path / "apt"
    for subdir in ("keyrings", "sources.list.d", "trusted.gpg.d"):
        (apt_root / subdir).mkdir(parents=True)
    keyring = apt_root / "keyrings/google-chrome.gpg"
    keyring.write_text("pinned-keyring", encoding="utf-8")
    source_path = apt_root / "sources.list.d/google-chrome.sources"
    stanza = (
        "Types: deb\nURIs: https://dl.google.com/linux/chrome/deb/\n"
        f"Suites: stable\nComponents: main\nArchitectures: amd64\nSigned-By: {keyring}\n"
    )
    source_path.write_text(stanza, encoding="utf-8")
    pinned = container_pins.GOOGLE_CHROME_KEY_FPR
    bin_dir = tmp_path / "bin"
    _write_stub_gpg(bin_dir, pinned, "A" * 40)
    env = {**os.environ, "PATH": f"{bin_dir}:{os.environ.get('PATH', '')}"}
    return script_path, apt_root, keyring, source_path, stanza, env


def _invoke_embedded_chrome_audit(
    script_path: Path,
    mode: str,
    apt_root: Path,
    env: dict[str, str],
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            str(script_path),
            mode,
            container_pins.GOOGLE_CHROME_KEY_FPR,
            str(apt_root),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )


def test_should_refuse_pre_apt_keyring_and_stanza_defects_when_embedded_chrome_audit_runs(
    tmp_path: Path,
) -> None:
    # Given: the extracted Containerfile audit script staged with valid pre-apt inputs,
    # plus mutations for missing/mixed/disabled stanzas and wrong/extra primary keys.
    script_path, apt_root, keyring, source_path, stanza, env = _stage_embedded_chrome_audit(
        tmp_path
    )
    # When: each pre-apt defect is planted and audited with --pre-apt, then clean inputs restored.
    source_path.unlink()
    missing_source = _invoke_embedded_chrome_audit(script_path, "--pre-apt", apt_root, env)
    source_path.write_text(
        stanza + "\nTypes: deb\nURIs: https://dl.google.com/linux/chrome/deb/\nSuites: beta\n",
        encoding="utf-8",
    )
    mixed_stanzas = _invoke_embedded_chrome_audit(script_path, "--pre-apt", apt_root, env)
    source_path.write_text(stanza + "Enabled: no\n", encoding="utf-8")
    disabled_stanza = _invoke_embedded_chrome_audit(script_path, "--pre-apt", apt_root, env)
    source_path.write_text(stanza, encoding="utf-8")
    keyring.write_text("wrong-primary", encoding="utf-8")
    wrong_primary = _invoke_embedded_chrome_audit(script_path, "--pre-apt", apt_root, env)
    keyring.write_text("extra-primary", encoding="utf-8")
    extra_primary = _invoke_embedded_chrome_audit(script_path, "--pre-apt", apt_root, env)
    keyring.write_text("pinned-keyring", encoding="utf-8")
    clean_pre_apt = _invoke_embedded_chrome_audit(script_path, "--pre-apt", apt_root, env)
    # Then: every planted pre-apt stanza or primary-key defect fails closed and clean passes.
    assert (
        missing_source.returncode != 0 and "missing google-chrome.sources" in missing_source.stderr
    )
    assert mixed_stanzas.returncode != 0 and "expected single stanza" in mixed_stanzas.stderr
    assert (
        disabled_stanza.returncode != 0
        and "unexpected google-chrome.sources stanza" in disabled_stanza.stderr
    )
    assert wrong_primary.returncode != 0 and "scoped keyring primaries" in wrong_primary.stderr
    assert extra_primary.returncode != 0 and "scoped keyring primaries" in extra_primary.stderr
    assert clean_pre_apt.returncode == 0, clean_pre_apt.stderr


def test_should_execute_embedded_containerfile_chrome_audit_when_simulating_postinst_cleanup(
    tmp_path: Path,
) -> None:
    # Given: the real audit_chrome_apt.py extracted from containers/ubuntu-24.04-cpu.Containerfile,
    # a stub gpg on PATH, and a staged pre-apt tree matching the Containerfile setup.
    script_path, apt_root, keyring, source_path, _stanza, env = _stage_embedded_chrome_audit(
        tmp_path
    )
    # When: --pre-apt runs, then postinst rewrites google-chrome.sources, then cleanup removes
    # Google apt sources and build-time keyring, with negative controls for leftover state.
    pre_apt = _invoke_embedded_chrome_audit(script_path, "--pre-apt", apt_root, env)
    source_path.write_text(
        "X-Repolib-Name: Google Chrome\nTypes: deb\n"
        "URIs: https://dl.google.com/linux/chrome-stable/deb/\n"
        "Suites: stable\nComponents: main\nSigned-By: /usr/share/keyrings/google-chrome.gpg\n",
        encoding="utf-8",
    )
    leftover_keyring = _invoke_embedded_chrome_audit(script_path, "--post-apt", apt_root, env)
    keyring.unlink()
    leftover_postinst_source = _invoke_embedded_chrome_audit(
        script_path, "--post-apt", apt_root, env
    )
    source_path.unlink()
    leaked_subkey = apt_root / "trusted.gpg.d/leaked-subkey.gpg"
    leaked_subkey.write_bytes(b"leaked")
    leftover_subkey = _invoke_embedded_chrome_audit(script_path, "--post-apt", apt_root, env)
    leaked_subkey.unlink()
    clean_post_apt = _invoke_embedded_chrome_audit(script_path, "--post-apt", apt_root, env)
    # Then: pre-apt passes, every leftover defect fails post-apt, and clean post-apt passes.
    assert pre_apt.returncode == 0, pre_apt.stderr
    assert leftover_keyring.returncode != 0 and "leftover build-time" in leftover_keyring.stderr
    assert (
        leftover_postinst_source.returncode != 0
        and "leftover Google apt source" in leftover_postinst_source.stderr
    )
    assert leftover_subkey.returncode != 0 and "system-wide Google key" in leftover_subkey.stderr
    assert clean_post_apt.returncode == 0, clean_post_apt.stderr


def test_should_enforce_ubuntu_policy_when_chrome_aliases_or_unknown_browsers_are_probed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Given: a fake Ubuntu os-release file, matching probe outputs, and a spy Ubuntu audit.
    ubuntu_release = tmp_path / "os-release"
    ubuntu_release.write_text('ID=ubuntu\nVERSION_ID="24.04"\n', encoding="utf-8")
    fedora_release = tmp_path / "fedora-release"
    fedora_release.write_text("ID=fedora\n", encoding="utf-8")
    pins = container_pins.read_repository_pins(ROOT)
    responses, packages = _matching_installed_responses(pins)
    audit_calls: list[str] = []

    def spy_audit(**_kwargs: object) -> list[str]:
        audit_calls.append("audited")
        return []

    monkeypatch.setattr(container_installed_tools, "audit_ubuntu_chrome_policy", spy_audit)

    def probe(argv: tuple[str, ...]) -> tuple[bool, str]:
        if "--headless" in argv:
            return True, "<html><body></body></html>"
        if argv[0] == "/opt/venvs/mojo/bin/python":
            return True, json.dumps(packages)
        if argv[1:] == ("--version",) and Path(argv[0]).name in {
            "google-chrome",
            "google-chrome-stable",
            "chromium-browser",
        }:
            return True, f"Google Chrome {pins.browser_min_major}.0.0.1"
        return responses[argv]

    # When: running with absolute Chrome path, google-chrome-stable, Ubuntu OS, and unknown browser.
    audited_cases = (
        ("/usr/bin/google-chrome", fedora_release),
        ("google-chrome-stable", fedora_release),
        ("chromium-browser", ubuntu_release),
    )
    for browser, os_file in audited_cases:
        rc = container_installed_tools.main(
            ["--repository-root", str(ROOT), "--browser", browser, "--json"],
            probe=probe,
            os_release_path=os_file,
        )
        assert rc == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["ubuntu_chrome_policy_checked"] is True
    bad_rc = container_installed_tools.main(
        ["--repository-root", str(ROOT), "--browser", "firefox", "--json"],
        probe=probe,
        os_release_path=fedora_release,
    )
    bad_payload = json.loads(capsys.readouterr().out)

    def failing_headless_probe(argv: tuple[str, ...]) -> tuple[bool, str]:
        if "--headless" in argv:
            return False, "crash"
        return probe(argv)

    failed_dom_rc = container_installed_tools.main(
        ["--repository-root", str(ROOT), "--browser", "chromium-browser", "--json"],
        probe=failing_headless_probe,
        os_release_path=fedora_release,
    )
    failed_dom_payload = json.loads(capsys.readouterr().out)
    # Then: Chrome aliases and Ubuntu OS run the audit; bad browser and failed DOM report clearly.
    assert len(audit_calls) == len(audited_cases)
    assert bad_rc == 1
    assert bad_payload["headless_checked"] is False and bad_payload["headless_passed"] is None
    assert any("unsupported browser selector" in item for item in bad_payload["errors"])
    assert failed_dom_rc == 1
    assert failed_dom_payload["headless_checked"] is True
    assert failed_dom_payload["headless_passed"] is False


def test_should_reject_bad_chrome_policy_types_and_cron_when_installed_tools_checks(
    tmp_path: Path,
) -> None:
    # Given: a clean Ubuntu fixture mutated with integer 0 for False, non-object JSON, and cron.
    policy_path, cron_path, apt_root, scoped_keyring = _stage_ubuntu_chrome_fixture(tmp_path)

    def gpg_probe(_argv: tuple[str, ...]) -> tuple[bool, str]:
        return True, ""

    # When: policy JSON uses 0 instead of False, then non-dict [], and a cron file is planted.
    policy_path.write_text(
        json.dumps(
            {
                **container_installed_tools._REQUIRED_CHROME_POLICY,
                "MetricsReportingEnabled": 0,
            }
        ),
        encoding="utf-8",
    )
    cron_path.write_text("#!/bin/sh\n", encoding="utf-8")
    int_bool_errors = container_installed_tools.audit_ubuntu_chrome_policy(
        policy_path=policy_path,
        cron_path=cron_path,
        apt_sources_root=apt_root,
        scoped_keyring=scoped_keyring,
        probe=gpg_probe,
    )
    policy_path.write_text("[]", encoding="utf-8")
    non_object_errors = container_installed_tools.audit_ubuntu_chrome_policy(
        policy_path=policy_path,
        cron_path=cron_path,
        apt_sources_root=apt_root,
        scoped_keyring=scoped_keyring,
        probe=gpg_probe,
    )
    # Then: integer 0, non-object JSON, and leaked cron job all fail closed.
    assert any("MetricsReportingEnabled=0" in item for item in int_bool_errors)
    assert any("cron job" in item for item in int_bool_errors)
    assert any("JSON object" in item for item in non_object_errors)
