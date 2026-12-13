"""Ownership, authentication, and refusal controls for the Hybrid-q8 codec."""

import math
from typing import Literal, cast

import numpy as np
import pytest

from kamerton_canonical.engine import ParameterSpec
from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.optimizer.state_persistence import codec as optimizer_codec
from kamerton_canonical.optimizer.state_persistence.codec import (
    SIGNED_FIRST_MOMENT_CODEBOOK,
    UNSIGNED_SECOND_MOMENT_CODEBOOK,
    BlockwiseMomentEncoding,
    MomentKind,
    decode_moment,
    encode_first_moment,
    encode_second_moment,
    is_q8_eligible,
    verify_codebook,
)

type FloatTensor = np.ndarray[tuple[int, ...], np.dtype[np.float32]]
type TableIdentity = Literal["signed_first_moment", "unsigned_second_moment"]


class WhenAUsedCodebookIsCorrupted:
    @pytest.mark.parametrize(
        ("kind", "published"),
        (
            ("signed_first_moment", SIGNED_FIRST_MOMENT_CODEBOOK),
            ("unsigned_second_moment", UNSIGNED_SECOND_MOMENT_CODEBOOK),
        ),
        ids=("signed", "unsigned"),
    )
    def should_refuse_before_encoding(self, kind: TableIdentity, published: FloatTensor) -> None:
        # Given: one changed fp32 payload word in an otherwise complete table
        corrupted = published.copy()
        corrupted.view(np.uint32)[42] ^= np.uint32(1)

        # When: table authentication runs at the consuming boundary
        # Then: the complete frozen digest mismatch is refused
        with pytest.raises(CanonicalReferenceError, match="codebook SHA-256 mismatch"):
            verify_codebook(corrupted, kind)


class WhenAnActiveCodebookIsCorrupted:
    @pytest.mark.parametrize(
        ("binding", "published", "kind"),
        (
            (
                "SIGNED_FIRST_MOMENT_CODEBOOK",
                SIGNED_FIRST_MOMENT_CODEBOOK,
                "signed_first_moment",
            ),
            (
                "UNSIGNED_SECOND_MOMENT_CODEBOOK",
                UNSIGNED_SECOND_MOMENT_CODEBOOK,
                "unsigned_second_moment",
            ),
        ),
        ids=("signed", "unsigned"),
    )
    def should_make_the_active_encoder_refuse_a_replaced_table(
        self,
        monkeypatch: pytest.MonkeyPatch,
        binding: str,
        published: FloatTensor,
        kind: TableIdentity,
    ) -> None:
        # Given: one changed word in the active table binding
        corrupted = published.copy()
        corrupted.view(np.uint32)[42] ^= np.uint32(1)
        monkeypatch.setattr(optimizer_codec, binding, corrupted)

        # When: an encoder asks for its authenticated table
        # Then: it refuses before emitting any encoding
        with pytest.raises(CanonicalReferenceError, match="codebook SHA-256 mismatch"):
            if kind == "signed_first_moment":
                encode_first_moment(np.asarray([1.0], dtype=np.float32))
            else:
                encode_second_moment(np.asarray([1.0], dtype=np.float32))

    def should_make_the_decoder_refuse_a_replaced_table(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: a valid encoding followed by one changed word in its active table
        encoded = encode_first_moment(np.asarray([1.0], dtype=np.float32))
        corrupted = SIGNED_FIRST_MOMENT_CODEBOOK.copy()
        corrupted.view(np.uint32)[42] ^= np.uint32(1)
        monkeypatch.setattr(optimizer_codec, "SIGNED_FIRST_MOMENT_CODEBOOK", corrupted)

        # When: decoding authenticates the table it is about to consume
        # Then: it refuses before publishing any decoded tensor
        with pytest.raises(CanonicalReferenceError, match="codebook SHA-256 mismatch"):
            decode_moment(encoded)


class WhenCodecResultsArePublished:
    def should_own_permanently_read_only_nonaliasing_arrays(self) -> None:
        # Given: a mutable moment whose source bytes are captured before encoding
        moment = np.asarray([[1.0, -0.0, 0.25]], dtype=np.float32)
        encoded = encode_first_moment(moment)
        decoded = decode_moment(encoded)
        published = (
            encoded.moment_code,
            encoded.moment_scale,
            decoded,
            SIGNED_FIRST_MOMENT_CODEBOOK,
            UNSIGNED_SECOND_MOMENT_CODEBOOK,
        )
        before = tuple(value.tobytes(order="C") for value in published)

        # When: the caller mutates its source and attempts to make each result writable
        moment[:] = np.float32(7.0)

        # Then: published bytes do not alias and immutable-byte bases cannot be reopened
        assert tuple(value.tobytes(order="C") for value in published) == before
        for value in published:
            assert value.flags.writeable is False
            with pytest.raises(ValueError, match="cannot set WRITEABLE flag"):
                value.setflags(write=True)

    def should_capture_constructor_and_verifier_inputs_without_aliasing(self) -> None:
        # Given: caller-owned valid code, scale, and codebook arrays
        codes = np.asarray([255], dtype=np.uint8)
        scales = np.asarray([1.0], dtype=np.float32)
        table = SIGNED_FIRST_MOMENT_CODEBOOK.copy()
        encoded = BlockwiseMomentEncoding(
            kind="signed_first_moment", moment_code=codes, moment_scale=scales
        )
        verified = verify_codebook(table, "signed_first_moment")

        # When: every caller-owned source is changed after admission
        codes[0] = np.uint8(0)
        scales[0] = np.float32(2.0)
        table[0] = np.float32(0.0)

        # Then: admitted records retain their exact independently owned bytes
        assert encoded.moment_code.tolist() == [255]
        assert encoded.moment_scale.tolist() == [1.0]
        assert (
            verified.view(np.uint32).tolist()
            == SIGNED_FIRST_MOMENT_CODEBOOK.view(np.uint32).tolist()
        )


class WhenInvalidMomentDataReachesTheCodec:
    @pytest.mark.parametrize(
        "values",
        (
            np.asarray([], dtype=np.float32),
            np.asarray([1.0], dtype=np.float64),
            np.asarray([math.nan], dtype=np.float32),
            np.asarray([math.inf], dtype=np.float32),
        ),
        ids=("empty", "wrong-dtype", "nan", "infinity"),
    )
    def should_refuse_an_invalid_first_moment(
        self, values: np.ndarray[tuple[int, ...], np.dtype[np.generic]]
    ) -> None:
        # Given: empty, non-fp32, or nonfinite first-moment data
        # When: it reaches the signed encoder
        # Then: no partial encoding is returned
        with pytest.raises(CanonicalReferenceError):
            encode_first_moment(cast(FloatTensor, values))

    def should_refuse_a_negative_second_moment(self) -> None:
        # Given: one finite negative second-moment value
        values = np.asarray([0.0, -1.0], dtype=np.float32)

        # When: it reaches the unsigned encoder
        # Then: the malformed logical state is refused
        with pytest.raises(CanonicalReferenceError, match=r"second moment.*nonnegative"):
            encode_second_moment(values)


class WhenMalformedEncodingDataReachesTheCodec:
    @pytest.mark.parametrize(
        ("kind", "noncanonical_code"),
        (("signed_first_moment", 128), ("unsigned_second_moment", 1)),
        ids=("signed", "unsigned"),
    )
    def should_refuse_a_noncanonical_zero_scale_encoding(
        self, kind: MomentKind, noncanonical_code: int
    ) -> None:
        # Given: a zero scale paired with a noncanonical code for either moment kind
        # When: the persisted encoding record validates itself
        # Then: the noncanonical zero-block representation is refused
        with pytest.raises(CanonicalReferenceError, match=r"zero-scale block.*canonical zero code"):
            BlockwiseMomentEncoding(
                kind=kind,
                moment_code=np.asarray([noncanonical_code], dtype=np.uint8),
                moment_scale=np.asarray([0.0], dtype=np.float32),
            )

    @pytest.mark.parametrize(
        ("codes", "scales", "match"),
        (
            (
                np.asarray([127], dtype=np.float32),
                np.asarray([1.0], dtype=np.float32),
                "dtype uint8",
            ),
            (np.asarray([], dtype=np.uint8), np.asarray([], dtype=np.float32), "at least one"),
            (
                np.asarray([127], dtype=np.uint8),
                np.asarray([1.0], dtype=np.float64),
                "dtype float32",
            ),
            (np.full(257, 127, dtype=np.uint8), np.asarray([1.0], dtype=np.float32), "block count"),
            (
                np.asarray([127], dtype=np.uint8),
                np.asarray([-1.0], dtype=np.float32),
                "nonnegative",
            ),
            (
                np.asarray([127], dtype=np.uint8),
                np.asarray([-0.0], dtype=np.float32),
                "negative zero",
            ),
            (
                np.asarray([127], dtype=np.uint8),
                np.asarray([math.nan], dtype=np.float32),
                "finite",
            ),
        ),
        ids=(
            "code-dtype",
            "code-empty",
            "scale-dtype",
            "scale-count",
            "scale-negative",
            "scale-negative-zero",
            "scale-nonfinite",
        ),
    )
    def should_refuse_a_malformed_encoding_record(
        self,
        codes: np.ndarray[tuple[int, ...], np.dtype[np.generic]],
        scales: np.ndarray[tuple[int, ...], np.dtype[np.generic]],
        match: str,
    ) -> None:
        # Given: one malformed code or scale field
        # When: the persisted record validates as a complete unit
        # Then: no partially accepted encoding is published
        with pytest.raises(CanonicalReferenceError, match=match):
            BlockwiseMomentEncoding(
                kind="signed_first_moment",
                moment_code=cast(np.ndarray[tuple[int, ...], np.dtype[np.uint8]], codes),
                moment_scale=cast(FloatTensor, scales),
            )


class WhenANonzeroPersistedBlockHasNoEndpoint:
    @pytest.mark.parametrize(
        ("kind", "nonendpoint_code", "element_count"),
        (
            ("signed_first_moment", 220, 1),
            ("signed_first_moment", 220, 256),
            ("unsigned_second_moment", 183, 1),
            ("unsigned_second_moment", 183, 256),
        ),
        ids=("signed-partial", "signed-full", "unsigned-partial", "unsigned-full"),
    )
    def should_refuse_the_noncanonical_scale_and_code_pair(
        self, kind: MomentKind, nonendpoint_code: int, element_count: int
    ) -> None:
        # Given: a positive scale whose block contains no normalized magnitude of one
        codes = np.full(element_count, nonendpoint_code, dtype=np.uint8)

        # When: the persisted block is admitted
        # Then: it is refused because canonical encoding always emits an endpoint at its maximum
        with pytest.raises(CanonicalReferenceError, match="endpoint code"):
            BlockwiseMomentEncoding(
                kind=kind,
                moment_code=codes,
                moment_scale=np.asarray([1.0], dtype=np.float32),
            )


class WhenAParameterSpecIsNotCanonical:
    @pytest.mark.parametrize(
        ("shape", "role"),
        (
            ((4096,), "input_projection_weight"),
            ((-64, -64), "input_projection_weight"),
            ((16, 16, 16), "input_projection_weight"),
            ((64, 64), "block_normalization_scale"),
            ((True, 4096), "input_projection_weight"),
            (cast(tuple[int, ...], (64.0, 64.0)), "input_projection_weight"),
        ),
        ids=(
            "one-dimensional",
            "negative",
            "rank-three",
            "role-mismatch",
            "boolean",
            "noninteger",
        ),
    )
    def should_refuse_forged_matrix_metadata(
        self,
        shape: tuple[int, ...],
        role: Literal["input_projection_weight", "block_normalization_scale"],
    ) -> None:
        # Given: a value of the right Python record type with non-GRAPH matrix metadata
        forged = ParameterSpec("forged", shape, "matrix_weight", role, None)

        # When: storage eligibility is requested
        # Then: shape size alone cannot authenticate the matrix role
        with pytest.raises(CanonicalReferenceError, match="canonical GRAPH-001 role and shape"):
            is_q8_eligible(forged)


class WhenInvalidIdentityDataReachesTheCodec:
    @pytest.mark.parametrize(
        "table",
        (
            np.zeros(256, dtype=np.float64),
            np.zeros(255, dtype=np.float32),
            np.full(256, np.nan, dtype=np.float32),
        ),
        ids=("dtype", "count", "nonfinite"),
    )
    def should_refuse_a_malformed_codebook(
        self, table: np.ndarray[tuple[int, ...], np.dtype[np.generic]]
    ) -> None:
        # Given: a table with the wrong dtype, count, or finiteness
        # When: complete payload authentication begins
        # Then: it refuses before digest admission
        with pytest.raises(CanonicalReferenceError):
            verify_codebook(cast(FloatTensor, table), "signed_first_moment")

    def should_refuse_unknown_kinds_or_container_types(self) -> None:
        # Given: identities and containers outside the closed codec records
        unknown_kind = cast(MomentKind, "invented_moment")

        # When: they reach their consuming boundaries
        # Then: neither a table, encoding, nor eligibility result is admitted
        with pytest.raises(CanonicalReferenceError, match="moment kind"):
            verify_codebook(SIGNED_FIRST_MOMENT_CODEBOOK, unknown_kind)
        with pytest.raises(CanonicalReferenceError, match="BlockwiseMomentEncoding"):
            decode_moment(cast(BlockwiseMomentEncoding, object()))
        with pytest.raises(CanonicalReferenceError, match="optimizer-owned parameter metadata"):
            is_q8_eligible(cast(ParameterSpec, object()))
