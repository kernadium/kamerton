"""Actual CPU descriptor provenance classification; not physical device admission."""

from dataclasses import replace

import numpy as np

from kamerton_jax._internal import jax_backend
from kamerton_jax.data_type import NormalizedLayoutTransform, TensorViewClass


class WhenTheDataTypeFacadeIsObserved:
    def should_classify_positive_step_provenance_as_strided_without_claiming_a_permutation(
        self,
    ) -> None:
        # Given: actual CPU storage and a descriptor with stepping but no axis permutation.
        view = jax_backend.admit_host_array(np.ones((2, 2), dtype=np.float32))
        descriptor = replace(
            view.descriptor,
            strides_elements=(4, 2),
            storage_extent_elements=7,
            transform=NormalizedLayoutTransform((0, 1), (1, 2)),
        )
        # When: the metadata-only LAYOUT-001 classifier reads that descriptor.
        classification = descriptor.view_class
        # Then: positive stepping is the strided class, not a transposed/permuted class.
        assert descriptor.transform.is_identity is False
        assert descriptor.transform.has_nonidentity_permutation is False
        assert classification is TensorViewClass.STRIDED_NONCONTIGUOUS
