"""The generated inventory's sole named alias cannot weaken CAS custody."""

import hashlib
from pathlib import Path

import pytest

from kamerton_canonical.runner.artifacts.content_store import (
    BundleError,
    check_bundle,
    object_path_for_sha256,
    publish_bundle,
)


def test_should_publish_exact_alias_when_full_inventory_is_also_in_cas(tmp_path: Path) -> None:
    # Given: one generated inventory represented by its actual CAS identity and stable alias.
    payload = b'{"artifact_set_kind":"selftest_fixture_inventory"}'
    target = object_path_for_sha256(hashlib.sha256(payload).hexdigest())
    files = {target: payload, "manifest.json": payload}
    destination = tmp_path / "inventory"
    # When: the ordinary atomic bundle mechanism publishes and independently checks the image.
    publish_bundle(destination, files, manifest_alias=target)
    check_bundle(destination, files, manifest_alias=target)
    # Then: both entry points expose exactly the same bytes, never a second inventory.
    assert (destination / "manifest.json").read_bytes() == (destination / target).read_bytes()
    with pytest.raises(BundleError):
        check_bundle(destination, files)


@pytest.mark.parametrize(
    "defect",
    ("different-bytes", "absent-target", "foreign-target", "unsafe-target", "other-alias"),
    ids=(
        "different-alias-bytes",
        "missing-cas-object",
        "foreign-cas-object",
        "unsafe-cas-path",
        "unrecognised-alias",
    ),
)
def test_should_refuse_alias_before_publication_when_its_cas_binding_differs(
    tmp_path: Path, defect: str
) -> None:
    # Given: an otherwise valid image with one concrete alias/custody defect.
    payload = b'{"artifact_set_kind":"selftest_fixture_inventory"}'
    target = object_path_for_sha256(hashlib.sha256(payload).hexdigest())
    files = {target: payload, "manifest.json": payload}
    alias = target
    if defect == "different-bytes":
        files["manifest.json"] = b'{"artifact_set_kind":"different_inventory"}'
    elif defect == "absent-target":
        del files[target]
    elif defect == "foreign-target":
        alias = object_path_for_sha256("f" * 64)
    elif defect == "unsafe-target":
        alias = "../manifest.json"
    else:
        files["other.json"] = files.pop("manifest.json")
    destination = tmp_path / "inventory"
    # When: the same publication boundary validates the full declared closure.
    # Then: refusal precedes filesystem mutation; no arbitrary named path is admitted.
    with pytest.raises(BundleError):
        publish_bundle(destination, files, manifest_alias=alias)
    assert not destination.exists()
