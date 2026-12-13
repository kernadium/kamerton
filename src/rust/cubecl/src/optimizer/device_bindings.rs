//! Concrete optimizer-selected raw buffer bindings; no runtime ownership or formula evaluation.

use kamerton_configuration::{
    GraphParameterRole, ModelConfiguration, ParameterShapeDescriptor, ParameterShapePlan,
};
use kamerton_host_optimizer::resident::{CohortLayout, ResidentLayoutError};

// Wire discriminants mirrored in device_program across the host/device isolation boundary;
// step_launch verifies exact parity at compile time.
pub(crate) const COHORT_STRIDE_IDENTITY: u32 = 0;
pub(crate) const COHORT_STRIDE_ROW: u32 = 1;
pub(crate) const COHORT_STRIDE_COLUMN: u32 = 2;

/// Compact device scalar mapping from parameter element index to its OPT-AGE-001 cohort ordinal.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct ParameterCohortMapping {
    pub(crate) base_cohort: u64,
    pub(crate) stride_mode: u32,
    pub(crate) stride_divisor: u64,
}

fn stride_for_descriptor(
    descriptor: &ParameterShapeDescriptor,
) -> Result<(u32, u64), ResidentLayoutError> {
    let dimensions = descriptor.shape().dimensions();
    match descriptor.graph_role() {
        GraphParameterRole::BlockNormalizationScale
        | GraphParameterRole::FinalNormalizationScale
        | GraphParameterRole::OutputProjectionBias => Ok((COHORT_STRIDE_IDENTITY, 1)),
        GraphParameterRole::InputProjectionWeight
        | GraphParameterRole::BlockUpProjectionWeight
        | GraphParameterRole::BlockGateProjectionWeight
        | GraphParameterRole::OutputProjectionWeight => {
            let width = *dimensions
                .get(1)
                .filter(|&&value| value > 0)
                .ok_or(ResidentLayoutError::ParameterPlanMismatch)?;
            Ok((COHORT_STRIDE_ROW, width))
        }
        GraphParameterRole::BlockDownProjectionWeight => {
            let width = *dimensions
                .get(1)
                .filter(|&&value| value > 0)
                .ok_or(ResidentLayoutError::ParameterPlanMismatch)?;
            Ok((COHORT_STRIDE_COLUMN, width))
        }
    }
}

impl ParameterCohortMapping {
    /// Derives the exact O(1) cohort-index parameters for `descriptor` from `layout`.
    pub(crate) fn for_parameter(
        layout: CohortLayout,
        descriptor: &ParameterShapeDescriptor,
    ) -> Result<Self, ResidentLayoutError> {
        let element_count = descriptor.shape().element_count();
        if element_count == 0 {
            return Err(ResidentLayoutError::ParameterPlanMismatch);
        }
        let base_cohort = layout.cohort_ordinal(descriptor, 0)?;
        let (stride_mode, stride_divisor) = stride_for_descriptor(descriptor)?;
        let mapping = Self {
            base_cohort,
            stride_mode,
            stride_divisor,
        };
        for element in 0..element_count {
            if mapping.ordinal_for_element(element)?
                != layout.cohort_ordinal(descriptor, element)?
            {
                return Err(ResidentLayoutError::ParameterPlanMismatch);
            }
        }
        Ok(mapping)
    }

    /// Derives and verifies compact cohort mappings once on the host for every model parameter.
    pub(crate) fn for_model(
        plan: &ParameterShapePlan,
        model: &ModelConfiguration,
    ) -> Result<Box<[Self]>, ResidentLayoutError> {
        let layout = CohortLayout::derive_from_model(model)?;
        let count = usize::try_from(plan.parameter_count())
            .map_err(|_| ResidentLayoutError::ExtentUnrepresentable)?;
        let mut mappings = Vec::new();
        mappings
            .try_reserve_exact(count)
            .map_err(|_| ResidentLayoutError::AllocationFailed)?;
        for index in 0..plan.parameter_count() {
            let descriptor = plan
                .descriptor(index)
                .map_err(|_| ResidentLayoutError::ParameterPlanMismatch)?;
            mappings.push(Self::for_parameter(layout, &descriptor)?);
        }
        Ok(mappings.into_boxed_slice())
    }

    #[cfg(test)]
    pub(crate) const fn constant(cohort: u64) -> Self {
        // Any valid element index (< u64::MAX) divides to 0 under COHORT_STRIDE_ROW, yielding `cohort`.
        Self {
            base_cohort: cohort,
            stride_mode: COHORT_STRIDE_ROW,
            stride_divisor: u64::MAX,
        }
    }

    pub(crate) const fn ordinal_for_element(
        self,
        element: u64,
    ) -> Result<u64, ResidentLayoutError> {
        let offset = match self.stride_mode {
            COHORT_STRIDE_IDENTITY => element,
            COHORT_STRIDE_ROW if self.stride_divisor > 0 => element / self.stride_divisor,
            COHORT_STRIDE_COLUMN if self.stride_divisor > 0 => element % self.stride_divisor,
            _ => return Err(ResidentLayoutError::ParameterPlanMismatch),
        };
        Ok(self.base_cohort + offset)
    }
}

pub(crate) struct AgeTensors<'tensor, Buffer> {
    pub(crate) current_first: &'tensor Buffer,
    pub(crate) current_second: &'tensor Buffer,
    pub(crate) current_update_count: &'tensor Buffer,
    pub(crate) active_cohorts: &'tensor Buffer,
    pub(crate) next_first: &'tensor Buffer,
    pub(crate) next_second: &'tensor Buffer,
    pub(crate) next_update_count: &'tensor Buffer,
}

pub(crate) struct ParameterTensors<'tensor, Buffer> {
    pub(crate) parameter: &'tensor Buffer,
    pub(crate) gradient: &'tensor Buffer,
    pub(crate) cohort_mapping: ParameterCohortMapping,
    pub(crate) active_cohorts: &'tensor Buffer,
    pub(crate) next_first_products: &'tensor Buffer,
    pub(crate) next_second_products: &'tensor Buffer,
    pub(crate) next_parameter: &'tensor Buffer,
}

pub(crate) struct BinaryMomentTensors<'tensor, Buffer> {
    pub(crate) current_first: &'tensor Buffer,
    pub(crate) current_second: &'tensor Buffer,
    pub(crate) next_first: &'tensor Buffer,
    pub(crate) next_second: &'tensor Buffer,
}

pub(crate) struct Q8MomentTensors<'tensor, Buffer> {
    pub(crate) current_first_codes: &'tensor Buffer,
    pub(crate) current_first_scales: &'tensor Buffer,
    pub(crate) current_second_codes: &'tensor Buffer,
    pub(crate) current_second_scales: &'tensor Buffer,
    pub(crate) next_first_codes: &'tensor Buffer,
    pub(crate) next_first_scales: &'tensor Buffer,
    pub(crate) next_second_codes: &'tensor Buffer,
    pub(crate) next_second_scales: &'tensor Buffer,
    pub(crate) decoded_first: &'tensor Buffer,
    pub(crate) decoded_second: &'tensor Buffer,
    pub(crate) next_first: &'tensor Buffer,
    pub(crate) next_second: &'tensor Buffer,
    pub(crate) changed_blocks: &'tensor Buffer,
}

pub(crate) struct CodebookTensors<Buffer> {
    pub(crate) signed: Buffer,
    pub(crate) unsigned: Buffer,
}

pub(crate) struct ResetAgeTensors<'tensor, Buffer> {
    pub(crate) current_first: &'tensor Buffer,
    pub(crate) current_second: &'tensor Buffer,
    pub(crate) current_update_count: &'tensor Buffer,
    pub(crate) selected_cohorts: &'tensor Buffer,
    pub(crate) next_first: &'tensor Buffer,
    pub(crate) next_second: &'tensor Buffer,
    pub(crate) next_update_count: &'tensor Buffer,
}

pub(crate) struct ResetParameterTensors<'tensor, Buffer> {
    pub(crate) current_parameter: &'tensor Buffer,
    pub(crate) replacement_mask: &'tensor Buffer,
    pub(crate) replacement_values: &'tensor Buffer,
    pub(crate) next_parameter: &'tensor Buffer,
}

pub(crate) struct ResetBinaryMomentTensors<'tensor, Buffer> {
    pub(crate) current_first: &'tensor Buffer,
    pub(crate) current_second: &'tensor Buffer,
    pub(crate) next_first: &'tensor Buffer,
    pub(crate) next_second: &'tensor Buffer,
}

pub(crate) struct ResetQ8MomentTensors<'tensor, Buffer> {
    pub(crate) current_first_codes: &'tensor Buffer,
    pub(crate) current_first_scales: &'tensor Buffer,
    pub(crate) current_second_codes: &'tensor Buffer,
    pub(crate) current_second_scales: &'tensor Buffer,
    pub(crate) cohort_mapping: ParameterCohortMapping,
    pub(crate) selected_cohorts: &'tensor Buffer,
    pub(crate) decoded_first: &'tensor Buffer,
    pub(crate) decoded_second: &'tensor Buffer,
    pub(crate) next_first: &'tensor Buffer,
    pub(crate) next_second: &'tensor Buffer,
    pub(crate) changed_blocks: &'tensor Buffer,
    pub(crate) next_first_codes: &'tensor Buffer,
    pub(crate) next_first_scales: &'tensor Buffer,
    pub(crate) next_second_codes: &'tensor Buffer,
    pub(crate) next_second_scales: &'tensor Buffer,
}

#[cfg(test)]
mod when_cohort_mapping_is_derived_tests {
    use super::*;
    use kamerton_configuration::{
        ModelConfiguration, ModelConfigurationValues, ParameterShapePlan,
    };

    #[test]
    fn should_match_cohort_layout_when_mapping_every_element_and_parameter_role()
    -> Result<(), Box<dyn std::error::Error>> {
        // Given: multi-block biased and biasless models covering all seven parameter roles.
        for output_bias in [true, false] {
            let model = ModelConfiguration::new(ModelConfigurationValues {
                input_width: 5,
                model_width: 7,
                intermediate_width: 11,
                block_count: 3,
                output_width: 4,
                output_bias,
                rms_epsilon: 1e-5,
            })?;
            let plan = ParameterShapePlan::new(&model);
            let layout = CohortLayout::derive_from_model(&model)?;

            // When: each parameter's compact cohort mapping is derived and evaluated per element.
            for parameter_index in 0..plan.parameter_count() {
                let descriptor = plan.descriptor(parameter_index)?;
                let mapping = ParameterCohortMapping::for_parameter(layout, &descriptor)?;

                // Then: every element's mapped cohort matches CohortLayout::cohort_ordinal exactly.
                for element in 0..descriptor.shape().element_count() {
                    assert_eq!(
                        mapping.ordinal_for_element(element)?,
                        layout.cohort_ordinal(&descriptor, element)?,
                        "mismatch for {} element {element}",
                        descriptor.canonical_name()
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn should_refuse_unknown_stride_mode_and_zero_divisor_on_host_mapping() {
        // Given: malformed cohort mappings with unknown stride modes or zero stride divisors.
        let invalid = [
            ParameterCohortMapping {
                base_cohort: 0,
                stride_mode: 3,
                stride_divisor: 1,
            },
            ParameterCohortMapping {
                base_cohort: 0,
                stride_mode: 99,
                stride_divisor: 4,
            },
            ParameterCohortMapping {
                base_cohort: 0,
                stride_mode: COHORT_STRIDE_ROW,
                stride_divisor: 0,
            },
            ParameterCohortMapping {
                base_cohort: 0,
                stride_mode: COHORT_STRIDE_COLUMN,
                stride_divisor: 0,
            },
        ];
        // When: each malformed mapping evaluates an element index on the host.
        let outcomes = invalid.map(|mapping| mapping.ordinal_for_element(0));
        // Then: every invalid mode or zero divisor refuses with ParameterPlanMismatch.
        assert_eq!(
            outcomes,
            [Err(ResidentLayoutError::ParameterPlanMismatch); 4]
        );
    }
}
