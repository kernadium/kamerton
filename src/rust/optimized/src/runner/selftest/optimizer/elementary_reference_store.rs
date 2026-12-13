//! Run-owned canonical elementary verdicts: the reference judges each exact question once per run.
//!
//! The canonical reference stores no per-operation divide or square-root answers, so the strict
//! witness must judge each observation. The Debug and Release builds of one run observe the same
//! bytes, so the second build reads the verdict the first build's judge call kept. A verdict is
//! kept under the identity of its whole question (judge script, manifest, mode, apply and the
//! observation's SHA-256), so a build whose observation differs by one bit asks the live judge.

use crate::runner::canonical_comparison;
use kamerton_contracts::v1::{ProtocolJsonValue, canonicalize_protocol_json, parse_json};
use std::{
    io::ErrorKind,
    path::{Path, PathBuf},
};

/// Run-scratch-relative home of the kept verdicts, shared by the run's Debug and Release builds.
#[cfg(feature = "qualification")]
const RUN_STORE: &str = "build/rust_optimized-qualification/reference/elementary";

/// One elementary judge question: the declared manifest, mode, apply and observed bytes.
pub(super) struct ElementaryQuestion<'question> {
    pub(super) manifest_reference: &'question ProtocolJsonValue,
    pub(super) numeric_mode: &'question str,
    pub(super) apply_number: u64,
    pub(super) observations: &'question [u8],
}

pub(super) struct ElementaryReferenceStore {
    directory: PathBuf,
}

impl ElementaryReferenceStore {
    /// Opens this run's store under the run scratch directory named by `TMPDIR`.
    #[cfg(feature = "qualification")]
    pub(super) fn for_this_run() -> Result<Self, String> {
        Self::open(super::qualification_setup::run_owned_retention_path(
            Some(RUN_STORE.into()),
            std::env::var_os("TMPDIR"),
        )?)
    }

    pub(super) fn open(directory: PathBuf) -> Result<Self, String> {
        std::fs::create_dir_all(&directory).map_err(|error| error.to_string())?;
        Ok(Self { directory })
    }

    /// Returns the verdict kept for this exact question, or asks the live judge and keeps its
    /// verdict. Every judge verdict is kept, a mismatch included, so its diagnosis stays readable.
    pub(super) fn verdict(
        &self,
        question: &ElementaryQuestion<'_>,
        interpreter: &Path,
    ) -> Result<ProtocolJsonValue, String> {
        let identity = identity(question)?;
        let path = self.directory.join(format!("{identity}.json"));
        match std::fs::read(&path) {
            Ok(kept) => return parse_json(&kept).map_err(|error| error.to_string()),
            Err(error) if error.kind() == ErrorKind::NotFound => {}
            Err(error) => return Err(error.to_string()),
        }
        let verdict = canonical_comparison::compare_optimizer_elementary_with_interpreter(
            question.manifest_reference,
            question.numeric_mode,
            question.apply_number,
            question.observations,
            interpreter,
        )?;
        self.keep(&identity, &verdict)?;
        Ok(verdict)
    }

    /// Judges every question as `verdict` does, asking the live judge for uncovered questions
    /// side by side: one judge process per CPU this test may use (each judge process is
    /// single-threaded), so the questions cost about one judge call each in wall time rather
    /// than their sum. Results return in question order. Only the qualification tests call it.
    #[cfg(feature = "qualification")]
    pub(super) fn verdicts(
        &self,
        questions: &[ElementaryQuestion<'_>],
        interpreter: &Path,
    ) -> Vec<Result<ProtocolJsonValue, String>> {
        use std::num::NonZeroUsize;
        use std::sync::atomic::{AtomicUsize, Ordering};
        let workers = std::thread::available_parallelism()
            .map_or(1, NonZeroUsize::get)
            .min(questions.len());
        let next = AtomicUsize::new(0);
        let mut verdicts: Vec<Option<Result<ProtocolJsonValue, String>>> =
            questions.iter().map(|_| None).collect();
        std::thread::scope(|scope| {
            let workers: Vec<_> = (0..workers)
                .map(|_| {
                    scope.spawn(|| {
                        let mut judged = Vec::new();
                        loop {
                            let index = next.fetch_add(1, Ordering::Relaxed);
                            let Some(question) = questions.get(index) else {
                                return judged;
                            };
                            judged.push((index, self.verdict(question, interpreter)));
                        }
                    })
                })
                .collect();
            for worker in workers {
                if let Ok(judged) = worker.join() {
                    for (index, verdict) in judged {
                        verdicts[index] = Some(verdict);
                    }
                }
            }
        });
        verdicts
            .into_iter()
            .map(|verdict| verdict.unwrap_or_else(|| Err("elementary judge worker failed".into())))
            .collect()
    }

    /// Keeps one judge verdict under its question's identity.
    pub(super) fn keep(&self, identity: &str, verdict: &ProtocolJsonValue) -> Result<(), String> {
        // Write aside, then rename: a concurrent reader sees either no verdict or a whole one.
        let partial = self
            .directory
            .join(format!("{identity}.json.partial-{}", std::process::id()));
        std::fs::write(
            &partial,
            canonicalize_protocol_json(verdict).map_err(|error| error.to_string())?,
        )
        .map_err(|error| error.to_string())?;
        std::fs::rename(&partial, self.directory.join(format!("{identity}.json")))
            .map_err(|error| error.to_string())
    }
}

/// Identifies one question; equal identities ask the same judge the same question.
pub(super) fn identity(question: &ElementaryQuestion<'_>) -> Result<String, String> {
    canonical_comparison::optimizer_elementary_request_sha256(
        question.manifest_reference,
        question.numeric_mode,
        question.apply_number,
        question.observations,
    )
}
