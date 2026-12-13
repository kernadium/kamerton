"""The OPT-AGE-001 activity a step builds once per freeze selection, on the host."""

import contextlib
from typing import cast

import pytest
from kamerton_python_shared.optimizer.program.input_signatures import require_cohort_activity
from kamerton_python_shared.optimizer.state.custody import CohortActivity, cohort_activity


class WhenCohortActivityIsBuilt:
    @pytest.mark.parametrize(
        "bits",
        (
            pytest.param(b"\x01\x02", id="a-byte-other-than-zero-or-one"),
            pytest.param(bytearray(b"\x01\x00"), id="mutable-bytes"),
            pytest.param((1, 0), id="a-tuple-of-integers"),
        ),
    )
    def should_refuse_anything_but_immutable_zero_and_one_bytes(self, bits: object) -> None:
        # Given: a candidate activity that is not immutable 0 and 1 bytes
        candidate = cast(bytes, bits)

        # When: the activity is built
        with pytest.raises(ValueError, match="one 0 or 1 byte per cohort") as refused:
            CohortActivity(candidate)

        # Then: it is refused when built, so no request can carry it
        assert refused.type is ValueError

    def should_clear_the_frozen_ordinals_and_ignore_ordinals_past_the_count(self) -> None:
        # Given: four cohorts, cohorts 1 and 3 frozen, and an ordinal past the last cohort
        frozen = frozenset({1, 3, 9})

        # When: the step's activity is built
        activity = cohort_activity(4, frozen)

        # Then: one byte per cohort, 0 for each frozen one
        assert activity.bits == b"\x01\x00\x01\x00"
        assert len(activity) == 4

    def should_reuse_one_activity_per_selection_and_build_a_new_one_when_it_changes(
        self,
    ) -> None:
        # Given: one selection, the same selection as another set object, and a changed one
        first = cohort_activity(5, frozenset({2}))

        # When: the step asks for the activity again, then for the changed selection
        again = cohort_activity(5, frozenset([2]))
        changed = cohort_activity(5, frozenset({2, 4}))

        # Then: equal selections share one activity; the changed selection gets its own
        assert again is first
        assert changed is not first
        assert changed.bits == b"\x01\x01\x00\x01\x00"


class WhenARequestCarriesCohortActivity:
    @pytest.mark.parametrize(
        ("activity", "refused"),
        (
            pytest.param(CohortActivity(b"\x01\x00\x01"), False, id="activity-of-the-count"),
            pytest.param(CohortActivity(b"\x01\x00"), True, id="activity-of-another-count"),
            pytest.param((1, 0, 1), True, id="a-tuple-of-integers"),
        ),
    )
    def should_admit_only_the_activity_type_at_a_permitted_count(
        self, activity: object, refused: bool
    ) -> None:
        # Given: a request whose program permits three cohorts
        refusals: list[str] = []

        def refuse(message: str) -> Exception:
            refusals.append(message)
            return ValueError(message)

        # When: the request's activity is admitted
        with contextlib.suppress(ValueError):
            require_cohort_activity(
                cast(CohortActivity, activity), (3,), refusal=refuse, message="activity refused"
            )

        # Then: only an activity of the permitted count passes, with no look at its bytes
        assert refusals == (["activity refused"] if refused else [])
