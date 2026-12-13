"""Model-local prepared-function ownership, without compiler or device execution."""

import pytest

from kamerton_jax.engine.program_owner import ProgramOwner, owned_program


def test_should_reuse_program_when_the_same_loaded_model_repeats_its_shape() -> None:
    # Given: an owned preparation factory and one explicit loaded-model lifetime.
    calls: list[int] = []

    @owned_program
    def prepare(width: int) -> object:
        calls.append(width)
        return object()

    owner = ProgramOwner()
    # When: one model repeats a shape, then adopts a different shape.
    with owner:
        selected = prepare.for_owner(owner)
        first = selected(2)
        repeated = selected(2)
        different = selected(3)
    # Then: resources are prepared once per shape within this model, not per call.
    assert repeated is first and different is not first
    assert calls == [2, 3]


def test_should_keep_programs_disjoint_when_two_loaded_models_share_a_shape() -> None:
    # Given: a single project factory used by two independently loaded models.
    @owned_program
    def prepare() -> object:
        return object()

    outer, inner = ProgramOwner(), ProgramOwner()
    # When: both models use the same shape through nested invocation scopes.
    with outer:
        first = prepare.for_owner(outer)()
        with inner:
            second = prepare.for_owner(inner)()
        repeated = prepare.for_owner(outer)()
    # Then: explicit ownership is disjoint; the original standalone shape cache still works.
    assert first is repeated and second is not first
    assert prepare() is prepare()
    assert prepare() is not first


def test_should_refuse_execution_when_loaded_model_programs_are_closed() -> None:
    # Given: a loaded model that has released all prepared resources.
    owner = ProgramOwner()
    owner.close()
    # When: a later operation tries to use that model's lifetime.
    with pytest.raises(RuntimeError, match="closed") as refused, owner:
        pytest.fail("closed model activated")
    # Then: the explicit closed-owner refusal prevents any program dispatch.
    assert refused.type is RuntimeError


def test_should_refuse_retained_binding_when_its_model_lifetime_has_closed() -> None:
    # Given: a typed model-bound factory whose caller retains the binding itself.
    @owned_program
    def prepare() -> object:
        return object()

    owner = ProgramOwner()
    selected = prepare.for_owner(owner)
    first = selected()
    # When: the model closes, releasing its compiled-code cache before later calls.
    owner.close()
    owner.close()
    # Then: neither an existing binding nor a new binding can resurrect that owner.
    with pytest.raises(RuntimeError, match="closed"):
        selected()
    with pytest.raises(RuntimeError, match="closed"):
        prepare.for_owner(owner)
    assert prepare() is not first
