"""Reference-counted release and one-use custody checks for Triton OneUseCacheCustody."""

from __future__ import annotations

import gc
import weakref
from typing import Never

import pytest

from kamerton_triton.kernels.cache import OneUseCacheCustody


def _refuse_stale() -> Never:
    raise ValueError("stale or consumed cache")


class _StubCustody(OneUseCacheCustody[int, str]):
    __slots__ = ()
    _binding_sealed_message = "stub custody is already bound"
    _stale_cache_failure = staticmethod(_refuse_stale)

    def _matches(self, cache: object, scope: str, retained: tuple[int, ...]) -> bool:
        return self._cache is cache and scope == "valid" and retained == (1,)


class _StubCache:
    __slots__ = ("__weakref__", "_binding")

    def __init__(self, binding: _StubCustody) -> None:
        self._binding = binding


class WhenOneUseCacheCustodyBindsACache:
    def should_release_bound_cache_by_refcount_when_cyclic_gc_is_disabled(self) -> None:
        # Given: a cache holding a OneUseCacheCustody bound back to that cache under disabled GC.
        was_enabled = gc.isenabled()
        gc.disable()
        try:
            binding = _StubCustody()
            cache: _StubCache | None = _StubCache(binding)
            binding.bind(cache)
            assert binding._cache is cache
            cache_ref = weakref.ref(cache)

            # When: the cache is claimed and all local strong references are dropped.
            binding.validate(cache, "valid", (1,))
            binding.claim(cache, "valid", (1,))
            with pytest.raises(ValueError, match="stale"):
                binding.claim(cache, "valid", (1,))
            cache = None
            del binding

            # Then: refcounting reclaims the cache immediately without waiting for cyclic GC.
            assert cache_ref() is None
        finally:
            if was_enabled:
                gc.enable()

    def should_refuse_rebinding_when_custody_was_already_bound(self) -> None:
        # Given: a custody binding already bound to a cache object.
        binding = _StubCustody()
        cache = _StubCache(binding)
        binding.bind(cache)

        # When: attempting to bind a second cache object to the bound custody
        with pytest.raises(RuntimeError, match="already bound") as exc_info:
            binding.bind(_StubCache(binding))

        # Then: rebinding fails closed.
        assert exc_info.value is not None
