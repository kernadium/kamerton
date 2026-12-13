//! Closed shell-free command-line invocation for one ordinary request.

use std::{
    ffi::OsString,
    path::{Component, Path, PathBuf},
};

use super::{SourceContext, artifact_publication_path};

/// One parsed shell-free ordinary request invocation with captured source context.
pub struct RunnerInvocation {
    verb: Box<str>,
    request_path: PathBuf,
    report_path: PathBuf,
    source_context: Option<SourceContext>,
}

impl RunnerInvocation {
    /// Parses exactly five arguments using the engine's closed ordinary-verb admission.
    ///
    /// # Errors
    /// Refuses invalid UTF-8, argument counts/flags, unknown verbs or empty/NUL paths.
    pub fn parse(
        arguments: impl IntoIterator<Item = OsString>,
        is_ordinary_verb: fn(&str) -> bool,
    ) -> Result<Self, InvocationError> {
        let mut arguments = arguments.into_iter();
        let verb = utf8(arguments.next())?;
        let request_flag = utf8(arguments.next())?;
        let request_path = utf8(arguments.next())?;
        let report_flag = utf8(arguments.next())?;
        let report_path = utf8(arguments.next())?;
        if request_flag != "--request"
            || report_flag != "--report"
            || arguments.next().is_some()
            || !is_ordinary_verb(&verb)
            || invalid_argument(&request_path)
            || invalid_argument(&report_path)
        {
            return Err(InvocationError);
        }
        Ok(Self {
            verb: verb.into_boxed_str(),
            request_path: request_path.into(),
            report_path: report_path.into(),
            source_context: None,
        })
    }

    /// Attaches only source facts supplied by the executable's compiled entry point.
    #[must_use]
    pub fn with_source_context(mut self, source: Option<SourceContext>) -> Self {
        self.source_context = source;
        self
    }

    /// Returns the selected ordinary verb.
    #[must_use]
    pub fn verb(&self) -> &str {
        &self.verb
    }

    /// Returns the exact request path.
    #[must_use]
    pub fn request_path(&self) -> &Path {
        &self.request_path
    }

    /// Returns the exact report path.
    #[must_use]
    pub fn report_path(&self) -> &Path {
        &self.report_path
    }

    /// Returns the optional external source identity captured at invocation.
    #[must_use]
    pub fn source_context(&self) -> Option<&SourceContext> {
        self.source_context.as_ref()
    }

    /// Constructs the shell-free producer argv with request-relative paths and the engine's name.
    ///
    /// # Errors
    /// Refuses paths that cannot be represented as canonical relative UTF-8 arguments.
    pub fn producer_argv(&self, executable_name: &str) -> Result<Box<[Box<str>]>, InvocationError> {
        let request_path = absolute(&self.request_path)?;
        let report_path = absolute(&self.report_path)?;
        let request_directory = request_path.parent().ok_or(InvocationError)?;
        let request_relative = relative_path(request_directory, &request_path)?;
        let report_relative = relative_path(request_directory, &report_path)?;
        Ok(vec![
            executable_name.into(),
            self.verb.clone(),
            "--request".into(),
            path_text(&request_relative)?.into(),
            "--report".into(),
            path_text(&report_relative)?.into(),
        ]
        .into_boxed_slice())
    }
}

/// The invocation is outside the closed shell-free command shape.
#[derive(Clone, Copy, Debug)]
pub struct InvocationError;

/// Pre-report process failures with the existing protocol usage/I/O classification.
#[derive(Clone, Copy, Debug)]
pub enum ProcessFailure {
    /// Invocation or request shape refused before a report plan could bind it.
    Usage,
    /// Request, input or publication bytes could not be read, authenticated or committed.
    IoOrFormat,
}

impl ProcessFailure {
    /// Returns the unchanged protocol exit code: usage is 2 and I/O or format is 4.
    #[must_use]
    pub const fn exit_code(self) -> u8 {
        match self {
            Self::Usage => 2,
            Self::IoOrFormat => 4,
        }
    }
}

/// Projects the engine-owned invocation and result into the unchanged process exit taxonomy.
/// The callback retains every engine admission, route and operation choice.
#[must_use]
pub fn process_invocation_exit<Invocation>(
    invocation: Result<Invocation, InvocationError>,
    execute: impl FnOnce(&Invocation) -> Result<i32, ProcessFailure>,
) -> u8 {
    let Ok(invocation) = invocation else {
        return 2;
    };
    match execute(&invocation) {
        Ok(code) => u8::try_from(code).unwrap_or(4),
        Err(failure) => failure.exit_code(),
    }
}

#[cfg(test)]
mod when_process_classification_is_projected_tests;

fn utf8(value: Option<OsString>) -> Result<String, InvocationError> {
    value
        .ok_or(InvocationError)?
        .into_string()
        .map_err(|_| InvocationError)
}

fn invalid_argument(value: &str) -> bool {
    value.trim().is_empty() || value.contains('\0')
}

fn absolute(path: &Path) -> Result<PathBuf, InvocationError> {
    artifact_publication_path::absolute_path(path).map_err(|_| InvocationError)
}

fn relative_path(base: &Path, target: &Path) -> Result<PathBuf, InvocationError> {
    let base = base.components().collect::<Vec<_>>();
    let target = target.components().collect::<Vec<_>>();
    let shared = base
        .iter()
        .zip(&target)
        .take_while(|(left, right)| left == right)
        .count();
    let mut relative = PathBuf::new();
    for component in &base[shared..] {
        if !matches!(component, Component::Normal(_)) {
            return Err(InvocationError);
        }
        relative.push("..");
    }
    for component in &target[shared..] {
        relative.push(component.as_os_str());
    }
    Ok(relative)
}

fn path_text(path: &Path) -> Result<&str, InvocationError> {
    path.to_str()
        .filter(|value| !value.is_empty())
        .ok_or(InvocationError)
}
