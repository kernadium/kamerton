//! Family-owned closed ordinary request admission; engine dispatch remains local.

#[cfg(test)]
pub(in crate::runner) use kamerton_host_runner::request_roles::train_request::FINAL_OUTPUTS;
pub(in crate::runner) use kamerton_host_runner::request_roles::train_request::{
    TrainInputPair, admit,
};
