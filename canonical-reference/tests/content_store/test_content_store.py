"""Focused tests for the generated bundle's content-addressed storage seam."""

import hashlib
import os
from collections.abc import Mapping
from pathlib import Path, PurePosixPath
from typing import cast
from unittest.mock import patch

import pytest

from kamerton_canonical.runner.artifacts import content_store
from kamerton_canonical.runner.artifacts.content_store import (
    BundleClosureError,
    BundleCollisionError,
    BundleError,
    ContentAddressedBundle,
    check_bundle,
    object_path_for_sha256,
    publish_bundle,
)
from kamerton_canonical.runner.protocol.artifact_identity import ArtifactProvenance

_PAYLOAD = b'{"contract":"kamerton:fixture:1.0"}\n'
_OTHER_PAYLOAD = b'{"contract":"kamerton:other_fixture:1.0"}\n'
_PRODUCER_REVISION = "b" * 64


def _payload_path(payload: bytes) -> str:
    digest = hashlib.sha256(payload).hexdigest()
    return f"objects/sha256/{digest[:2]}/{digest}"


def _provenance() -> ArtifactProvenance:
    return ArtifactProvenance(
        producer_id="canonical_golden_generator_v1",
        input_sha256=("a" * 64,),
        input_files=("spec/assets/consumed-versions.json",),
    )


class WhenContentObjectsAreStaged:
    def should_derive_sharded_object_path_when_payload_is_added(self) -> None:
        # Given: an empty in-memory generated bundle
        bundle = ContentAddressedBundle()

        # When: one immutable payload is staged
        identity = bundle.add_object(_PAYLOAD)

        # Then: its path is derived solely from its complete SHA-256 identity
        assert identity.path == _payload_path(_PAYLOAD)
        assert identity.sha256 == hashlib.sha256(_PAYLOAD).hexdigest()
        assert object_path_for_sha256(identity.sha256) == identity.path

    def should_deduplicate_object_when_identical_bytes_are_added_twice(self) -> None:
        # Given: one payload already staged in the bundle
        bundle = ContentAddressedBundle()
        first_identity = bundle.add_object(_PAYLOAD)

        # When: exactly the same bytes are staged again
        second_identity = bundle.add_object(_PAYLOAD)

        # Then: both calls identify one stored object and one mapping entry
        assert second_identity == first_identity
        assert bundle.snapshot() == {first_identity.path: _PAYLOAD}

    def should_refuse_collision_when_distinct_bytes_resolve_to_one_hash_path(self) -> None:
        # Given: a controlled digest seam that models a cryptographic hash collision
        bundle = ContentAddressedBundle()
        forced_digest = "c" * 64

        # When: two distinct payloads resolve to that same digest
        # Then: the second payload is refused instead of replacing the first
        with patch(
            "kamerton_canonical.runner.artifacts.content_store._payload_sha256",
            return_value=forced_digest,
        ):
            first_identity = bundle.add_object(_PAYLOAD)
            with pytest.raises(BundleCollisionError, match="distinct payloads collided"):
                bundle.add_object(_OTHER_PAYLOAD)
        assert bundle.snapshot() == {first_identity.path: _PAYLOAD}

    def should_return_authenticated_reference_when_artifact_is_added(self) -> None:
        # Given: producer provenance and one canonical JSON artifact
        bundle = ContentAddressedBundle()
        provenance = _provenance()

        # When: the payload is added through the shared artifact boundary
        reference = bundle.add_artifact(
            _PAYLOAD,
            role="config",
            contract_id="kamerton:configuration:1.0",
            media_type="application/json",
            provenance=provenance,
        )

        # Then: the reference authenticates the same content-addressed object
        assert reference.path == _payload_path(_PAYLOAD)
        assert reference.byte_count == str(len(_PAYLOAD))
        assert reference.sha256 == hashlib.sha256(_PAYLOAD).hexdigest()
        assert reference.provenance is provenance


class WhenBundleImageIsInvalid:
    def should_refuse_empty_image_when_publish_or_check_is_requested(self, tmp_path: Path) -> None:
        # Given: an empty expected mapping that could make closure vacuous
        empty_image: dict[str, bytes] = {}

        # When: publication or checking is requested
        # Then: both operations refuse the zero-object denominator
        with pytest.raises(BundleError, match="nonempty mapping"):
            publish_bundle(tmp_path / "publish", empty_image)
        with pytest.raises(BundleError, match="nonempty mapping"):
            check_bundle(tmp_path / "check", empty_image)

    def should_refuse_path_when_it_disagrees_with_payload_hash(self, tmp_path: Path) -> None:
        # Given: valid bytes deliberately placed under another canonical-looking digest path
        wrong_path = object_path_for_sha256("d" * 64)

        # When: the mapping crosses the publication boundary
        # Then: the path/hash disagreement is refused before disk mutation
        with pytest.raises(BundleCollisionError, match="path/hash mismatch"):
            publish_bundle(tmp_path / "bundle", {wrong_path: _PAYLOAD})
        assert not (tmp_path / "bundle").exists()

    def should_refuse_mutable_or_empty_payload_when_object_is_added(self) -> None:
        # Given: payload values that cannot form a positive immutable artifact
        bundle = ContentAddressedBundle()

        # When: either value is staged
        # Then: neither enters the in-memory object set
        with pytest.raises(BundleError, match="nonempty immutable bytes"):
            bundle.add_object(b"")
        with pytest.raises(BundleError, match="nonempty immutable bytes"):
            bundle.add_object(cast(bytes, bytearray(_PAYLOAD)))
        assert bundle.snapshot() == {}

    def should_refuse_nonmapping_image_or_nonstring_path_when_requested(
        self, tmp_path: Path
    ) -> None:
        # Given: values outside the mapping and canonical string-path boundary
        nonmapping = cast(Mapping[str, bytes], object())
        nonstring_path = cast(str, 7)

        # When: either malformed image reaches check mode
        # Then: it refuses without interpreting arbitrary objects as filesystem paths
        with pytest.raises(BundleError, match="nonempty mapping"):
            check_bundle(tmp_path / "nonmapping", nonmapping)
        with pytest.raises(BundleError, match="path must be a string"):
            check_bundle(tmp_path / "nonstring", {nonstring_path: _PAYLOAD})


class WhenBundleIsPublished:
    def should_create_each_object_once_when_destination_is_new(self, tmp_path: Path) -> None:
        # Given: two objects staged in memory and a missing destination root
        bundle = ContentAddressedBundle()
        first_identity = bundle.add_object(_PAYLOAD)
        second_identity = bundle.add_object(_OTHER_PAYLOAD)
        destination = tmp_path / "bundle"

        # When: the complete bundle is published
        bundle.publish(destination)

        # Then: both derived paths contain exactly their staged bytes
        assert (destination / first_identity.path).read_bytes() == _PAYLOAD
        assert (destination / second_identity.path).read_bytes() == _OTHER_PAYLOAD
        bundle.check(destination)

    def should_leave_existing_bytes_untouched_when_publication_is_repeated(
        self, tmp_path: Path
    ) -> None:
        # Given: one already-published create-once object
        bundle = ContentAddressedBundle()
        identity = bundle.add_object(_PAYLOAD)
        destination = tmp_path / "bundle"
        bundle.publish(destination)
        object_file = destination / identity.path
        original_stat = object_file.stat()

        # When: the identical bundle is published again
        bundle.publish(destination)

        # Then: no replacement or rewrite changed the file identity or metadata
        repeated_stat = object_file.stat()
        assert repeated_stat.st_ino == original_stat.st_ino
        assert repeated_stat.st_mtime_ns == original_stat.st_mtime_ns

    def should_refuse_existing_mismatch_without_overwriting_it(self, tmp_path: Path) -> None:
        # Given: a destination object path containing bytes for the wrong payload
        bundle = ContentAddressedBundle()
        identity = bundle.add_object(_PAYLOAD)
        destination = tmp_path / "bundle"
        object_file = destination / identity.path
        object_file.parent.mkdir(parents=True)
        object_file.write_bytes(_OTHER_PAYLOAD)

        # When: create-once publication encounters the occupied path
        # Then: it refuses and preserves the prior bytes exactly
        with pytest.raises(BundleCollisionError, match="changed"):
            bundle.publish(destination)
        assert object_file.read_bytes() == _OTHER_PAYLOAD

    def should_refuse_extra_file_before_writing_missing_objects(self, tmp_path: Path) -> None:
        # Given: a dirty destination with an unrelated file and one expected missing object
        bundle = ContentAddressedBundle()
        identity = bundle.add_object(_PAYLOAD)
        destination = tmp_path / "bundle"
        destination.mkdir()
        (destination / "unexpected.txt").write_bytes(b"unexpected")

        # When: publication preflights the destination closure
        # Then: it refuses without adding the expected object
        with pytest.raises(BundleClosureError, match="extra"):
            bundle.publish(destination)
        assert not (destination / identity.path).exists()

    def should_accept_same_bytes_when_another_writer_wins_create_once_race(
        self, tmp_path: Path
    ) -> None:
        # Given: a missing expected object and a hook modeling another create-once writer
        bundle = ContentAddressedBundle()
        identity = bundle.add_object(_PAYLOAD)
        destination = tmp_path / "bundle"
        original_ensure = content_store._ensure_parent_directories

        def occupy_with_same_bytes(root: Path, relative_parent: PurePosixPath) -> None:
            original_ensure(root, relative_parent)
            (root / identity.path).write_bytes(_PAYLOAD)

        # When: the other writer creates identical bytes after preflight
        with patch.object(
            content_store,
            "_ensure_parent_directories",
            side_effect=occupy_with_same_bytes,
        ):
            bundle.publish(destination)

        # Then: publication accepts the identical winner and closure remains exact
        bundle.check(destination)

    def should_refuse_different_bytes_when_another_writer_wins_create_once_race(
        self, tmp_path: Path
    ) -> None:
        # Given: a missing expected object and a racing writer with different bytes
        bundle = ContentAddressedBundle()
        identity = bundle.add_object(_PAYLOAD)
        destination = tmp_path / "bundle"
        original_ensure = content_store._ensure_parent_directories

        def occupy_with_other_bytes(root: Path, relative_parent: PurePosixPath) -> None:
            original_ensure(root, relative_parent)
            (root / identity.path).write_bytes(_OTHER_PAYLOAD)

        # When: the conflicting writer creates the destination after preflight
        # Then: publication refuses without replacing its bytes
        with (
            patch.object(
                content_store,
                "_ensure_parent_directories",
                side_effect=occupy_with_other_bytes,
            ),
            pytest.raises(BundleCollisionError, match="different bytes"),
        ):
            bundle.publish(destination)
        assert (destination / identity.path).read_bytes() == _OTHER_PAYLOAD

    def should_refuse_nonregular_path_when_another_writer_wins_create_once_race(
        self, tmp_path: Path
    ) -> None:
        # Given: a missing expected object and a racing writer that creates a directory there
        bundle = ContentAddressedBundle()
        identity = bundle.add_object(_PAYLOAD)
        destination = tmp_path / "bundle"
        original_ensure = content_store._ensure_parent_directories

        def occupy_with_directory(root: Path, relative_parent: PurePosixPath) -> None:
            original_ensure(root, relative_parent)
            (root / identity.path).mkdir()

        # When: create-once publication reaches the occupied destination
        # Then: it refuses the non-regular entry
        with (
            patch.object(
                content_store,
                "_ensure_parent_directories",
                side_effect=occupy_with_directory,
            ),
            pytest.raises(BundleCollisionError, match="not a regular file"),
        ):
            bundle.publish(destination)


class WhenPublishedBundleIsChecked:
    def should_accept_exact_expected_file_closure_when_bytes_are_unchanged(
        self, tmp_path: Path
    ) -> None:
        # Given: one exact published in-memory image
        bundle = ContentAddressedBundle()
        bundle.add_object(_PAYLOAD)
        destination = tmp_path / "bundle"
        bundle.publish(destination)

        # When: check mode compares every expected and actual file
        bundle.check(destination)

        # Then: the successful return is the exact-closure verdict
        assert destination.is_dir()

    def should_report_missing_path_when_expected_object_is_absent(self, tmp_path: Path) -> None:
        # Given: a nonempty expected image and no destination directory
        bundle = ContentAddressedBundle()
        identity = bundle.add_object(_PAYLOAD)

        # When: check mode reads the absent destination
        # Then: the exact missing path is reported
        with pytest.raises(BundleClosureError, match=f"missing=.*{identity.sha256}"):
            bundle.check(tmp_path / "missing")

    def should_report_changed_path_when_expected_object_bytes_differ(self, tmp_path: Path) -> None:
        # Given: a published object whose payload is subsequently changed
        bundle = ContentAddressedBundle()
        identity = bundle.add_object(_PAYLOAD)
        destination = tmp_path / "bundle"
        bundle.publish(destination)
        (destination / identity.path).write_bytes(_OTHER_PAYLOAD)

        # When: check mode authenticates the expected path
        # Then: it reports the path as changed
        with pytest.raises(BundleClosureError, match=f"changed=.*{identity.sha256}"):
            bundle.check(destination)

    def should_report_extra_path_when_unexpected_file_exists(self, tmp_path: Path) -> None:
        # Given: an exact published object plus one unregistered file
        bundle = ContentAddressedBundle()
        bundle.add_object(_PAYLOAD)
        destination = tmp_path / "bundle"
        bundle.publish(destination)
        (destination / "extra.bin").write_bytes(b"extra")

        # When: check mode enumerates the complete regular-file closure
        # Then: it reports the unregistered path as extra
        with pytest.raises(BundleClosureError, match=r"extra=.*extra\.bin"):
            bundle.check(destination)

    def should_replay_same_mapping_into_independent_scratch_root(self, tmp_path: Path) -> None:
        # Given: one detached snapshot containing two staged objects
        bundle = ContentAddressedBundle()
        bundle.add_object(_PAYLOAD)
        bundle.add_object(_OTHER_PAYLOAD)
        scratch_image = bundle.snapshot()
        first_root = tmp_path / "first"
        replay_root = tmp_path / "replay"

        # When: the same in-memory mapping publishes to two scratch roots
        publish_bundle(first_root, scratch_image)
        publish_bundle(replay_root, scratch_image)

        # Then: both roots verify independently against the identical expected image
        check_bundle(first_root, scratch_image)
        check_bundle(replay_root, scratch_image)
        assert bundle.snapshot() == scratch_image

    def should_refuse_root_when_it_is_file_or_symbolic_link(self, tmp_path: Path) -> None:
        # Given: one regular file and one directory symlink in place of bundle roots
        bundle = ContentAddressedBundle()
        bundle.add_object(_PAYLOAD)
        file_root = tmp_path / "file-root"
        file_root.write_bytes(b"occupied")
        real_root = tmp_path / "real-root"
        real_root.mkdir()
        linked_root = tmp_path / "linked-root"
        linked_root.symlink_to(real_root, target_is_directory=True)

        # When: check mode is asked to trust either root
        # Then: both unsafe root identities are refused
        with pytest.raises(BundleCollisionError, match="must be a directory"):
            bundle.check(file_root)
        with pytest.raises(BundleCollisionError, match="must not be a symbolic link"):
            bundle.check(linked_root)

    def should_refuse_symbolic_link_inside_bundle_closure(self, tmp_path: Path) -> None:
        # Given: an exact published image plus an unregistered symbolic link
        bundle = ContentAddressedBundle()
        identity = bundle.add_object(_PAYLOAD)
        destination = tmp_path / "bundle"
        bundle.publish(destination)
        (destination / "linked-object").symlink_to(destination / identity.path)

        # When: check mode enumerates the actual closure
        # Then: it refuses rather than following the link
        with pytest.raises(BundleClosureError, match="unsafe symbolic link"):
            bundle.check(destination)

    def should_refuse_nonregular_entry_inside_bundle_closure(self, tmp_path: Path) -> None:
        # Given: an exact published image plus an unregistered named pipe
        bundle = ContentAddressedBundle()
        bundle.add_object(_PAYLOAD)
        destination = tmp_path / "bundle"
        bundle.publish(destination)
        os.mkfifo(destination / "unexpected-pipe")

        # When: check mode enumerates the actual closure
        # Then: it refuses without opening the non-regular entry
        with pytest.raises(BundleClosureError, match="non-regular entry"):
            bundle.check(destination)

    @pytest.mark.parametrize(
        "unsafe_kind",
        (
            pytest.param("file", id="regular-file"),
            pytest.param("link", id="symbolic-link"),
        ),
    )
    def should_refuse_file_or_link_in_destination_parent_chain(
        self, tmp_path: Path, unsafe_kind: str
    ) -> None:
        # Given: a clean preflight result followed by unsafe parent creation races
        bundle = ContentAddressedBundle()
        bundle.add_object(_PAYLOAD)
        real_parent = tmp_path / "real-parent"
        real_parent.mkdir()

        # When: a file or link occupies the first derived parent after preflight
        # Then: publication refuses both without traversing either path
        destination = tmp_path / unsafe_kind
        destination.mkdir()
        unsafe_parent = destination / "objects"
        if unsafe_kind == "file":
            unsafe_parent.write_bytes(b"occupied")
        else:
            unsafe_parent.symlink_to(real_parent, target_is_directory=True)
        with (
            patch.object(content_store, "_read_actual_files", return_value={}),
            pytest.raises(BundleCollisionError, match="destination parent"),
        ):
            bundle.publish(destination)
