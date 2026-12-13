//! TensorPack version-one wire-code mapping for shared semantic element data types.

use kamerton_contracts::v1::ElementDataType;

use super::TensorPackError;

pub(super) const fn element_data_type_code(data_type: ElementDataType) -> u8 {
    match data_type {
        ElementDataType::Binary32 => 1,
        ElementDataType::Binary64 => 2,
        ElementDataType::Binary16 => 3,
        ElementDataType::BFloat16 => 4,
        ElementDataType::Unsigned8 => 5,
        ElementDataType::Signed8 => 6,
        ElementDataType::Unsigned32 => 7,
        ElementDataType::Unsigned64 => 8,
    }
}

pub(super) const fn parse_element_data_type(code: u8) -> Result<ElementDataType, TensorPackError> {
    match code {
        1 => Ok(ElementDataType::Binary32),
        2 => Ok(ElementDataType::Binary64),
        3 => Ok(ElementDataType::Binary16),
        4 => Ok(ElementDataType::BFloat16),
        5 => Ok(ElementDataType::Unsigned8),
        6 => Ok(ElementDataType::Signed8),
        7 => Ok(ElementDataType::Unsigned32),
        8 => Ok(ElementDataType::Unsigned64),
        unknown_code => Err(TensorPackError::UnknownElementDataTypeCode { unknown_code }),
    }
}

#[cfg(test)]
mod when_an_element_data_type_wire_code_is_processed {
    use kamerton_contracts::v1::ElementDataType;
    use rstest::rstest;

    use super::{element_data_type_code, parse_element_data_type};

    #[rstest]
    #[case::binary32(ElementDataType::Binary32, 1)]
    #[case::binary64(ElementDataType::Binary64, 2)]
    #[case::binary16(ElementDataType::Binary16, 3)]
    #[case::bfloat16(ElementDataType::BFloat16, 4)]
    #[case::unsigned8(ElementDataType::Unsigned8, 5)]
    #[case::signed8(ElementDataType::Signed8, 6)]
    #[case::unsigned32(ElementDataType::Unsigned32, 7)]
    #[case::unsigned64(ElementDataType::Unsigned64, 8)]
    fn should_match_frozen_wire_code_when_data_type_is_processed(
        #[case] data_type: ElementDataType,
        #[case] code: u8,
    ) {
        // Given: one row from the closed TENSORPACK-001 wire-code table.

        // When: its TensorPack code is encoded and parsed.
        let observed_from_code = parse_element_data_type(code);

        // Then: both TensorPack-owned directions match the frozen row exactly.
        assert_eq!(element_data_type_code(data_type), code);
        assert_eq!(observed_from_code, Ok(data_type));
    }
}

#[cfg(test)]
mod when_an_unknown_element_data_type_wire_code_is_parsed {
    use super::{TensorPackError, parse_element_data_type};

    #[test]
    fn should_refuse_unknown_code_when_wire_code_is_outside_closed_table() {
        // Given: a wire code outside the closed TENSORPACK-001 data-type table.
        let unknown_code = 9;

        // When: the TensorPack wire code is parsed into the shared semantic type.
        let observed = parse_element_data_type(unknown_code);

        // Then: TensorPack returns its typed unknown-code refusal.
        assert_eq!(
            observed,
            Err(TensorPackError::UnknownElementDataTypeCode { unknown_code })
        );
    }
}
