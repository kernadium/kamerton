//! Family-owned closed ordinary request admission; engine dispatch remains local.

pub(in crate::runner) use kamerton_host_runner::request_roles::reset_request::admit;
#[cfg(test)]
pub(in crate::runner) use kamerton_host_runner::request_roles::reset_request::{
    INPUTS, OUTPUTS, input_role, output_role,
};
