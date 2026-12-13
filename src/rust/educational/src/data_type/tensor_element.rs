//! Sealed compile-time element-type identities for tensor descriptors.

use super::{BFloat16, ElementDataType};

/// One Rust storage type with an exact element-data-type identity.
///
/// The trait is sealed so a caller cannot construct a [`super::Tensor`] or
/// [`super::TensorView`] whose compile-time element type has no descriptor identity. IEEE
/// binary16 deliberately has no implementation because this crate has no binary16 storage type.
pub trait TensorElement: private::Sealed {
    /// Exact NUMERICS-001/TENSORPACK-001 identity implied by the Rust storage type.
    const ELEMENT_DATA_TYPE: ElementDataType;
}

impl TensorElement for f32 {
    const ELEMENT_DATA_TYPE: ElementDataType = ElementDataType::Binary32;
}

impl TensorElement for f64 {
    const ELEMENT_DATA_TYPE: ElementDataType = ElementDataType::Binary64;
}

impl TensorElement for BFloat16 {
    const ELEMENT_DATA_TYPE: ElementDataType = ElementDataType::BFloat16;
}

impl TensorElement for u8 {
    const ELEMENT_DATA_TYPE: ElementDataType = ElementDataType::Unsigned8;
}

impl TensorElement for i8 {
    const ELEMENT_DATA_TYPE: ElementDataType = ElementDataType::Signed8;
}

impl TensorElement for u32 {
    const ELEMENT_DATA_TYPE: ElementDataType = ElementDataType::Unsigned32;
}

impl TensorElement for u64 {
    const ELEMENT_DATA_TYPE: ElementDataType = ElementDataType::Unsigned64;
}

mod private {
    pub trait Sealed {}

    impl Sealed for f32 {}
    impl Sealed for f64 {}
    impl Sealed for super::BFloat16 {}
    impl Sealed for u8 {}
    impl Sealed for i8 {}
    impl Sealed for u32 {}
    impl Sealed for u64 {}
}

#[cfg(test)]
mod when_tensor_element_type_is_inspected {
    use std::error::Error;

    use super::TensorElement;
    use crate::data_type::{BFloat16, ElementDataType, Tensor};
    use kamerton_contracts::v1::TensorShape;

    #[test]
    fn should_expose_exact_identity_when_supported_element_type_is_used()
    -> Result<(), Box<dyn Error>> {
        // Given: every Rust primitive or project-owned scalar with a storage identity.
        let observed = [
            element_data_type(0.0_f32)?,
            element_data_type(0.0_f64)?,
            element_data_type(BFloat16::from_bits(0))?,
            element_data_type(0_u8)?,
            element_data_type(0_i8)?,
            element_data_type(0_u32)?,
            element_data_type(0_u64)?,
        ];

        // When: compile-time mappings supply the mandatory descriptor slot.
        let expected = [
            ElementDataType::Binary32,
            ElementDataType::Binary64,
            ElementDataType::BFloat16,
            ElementDataType::Unsigned8,
            ElementDataType::Signed8,
            ElementDataType::Unsigned32,
            ElementDataType::Unsigned64,
        ];

        // Then: every representable closed type is exact and unsupported binary16 is absent.
        assert_eq!(observed, expected);
        assert!(!observed.contains(&ElementDataType::Binary16));
        Ok(())
    }

    fn element_data_type<Element: TensorElement + Copy>(
        value: Element,
    ) -> Result<ElementDataType, Box<dyn Error>> {
        let tensor = Tensor::new(vec![value], TensorShape::new(&[1])?)?;
        assert_eq!(
            tensor.element_data_type(),
            tensor.view()?.element_data_type()
        );
        Ok(tensor.element_data_type())
    }
}
