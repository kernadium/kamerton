//! Build-embedded source facts; runtime environment values are never source proof.
use kamerton_contracts::v1::{
    ProtocolJsonValue, canonicalize_protocol_json, parse_json,
    snapshot_json::{array, field, object, string},
};

#[cfg(test)]
mod when_compiled_source_is_admitted_tests;

/// Source identity embedded in the binary after configured compiler-input discovery.
pub struct SourceContext {
    commit: Option<String>,
    tree: String,
    paths: Box<[Box<str>]>,
}

impl SourceContext {
    /// Returns an optional public commit, never an internal build commit.
    #[must_use]
    pub fn commit(&self) -> Option<&str> {
        self.commit.as_deref()
    }
    /// Returns the verified configured consumed-input tree.
    #[must_use]
    pub fn tree(&self) -> &str {
        &self.tree
    }
    /// Returns the exact build-consumed input paths, not a folder ownership union.
    #[must_use]
    pub fn roots(&self) -> Vec<&str> {
        self.paths.iter().map(AsRef::as_ref).collect()
    }
    /// Projects compiled facts in the existing producer-source carrier.
    #[must_use]
    pub fn record(&self) -> ProtocolJsonValue {
        object(vec![
            (
                "commit",
                self.commit().map_or(ProtocolJsonValue::Null, string),
            ),
            ("tree", string(self.tree())),
            ("roots", array(self.roots().into_iter().map(string))),
        ])
    }
    /// Decodes the build-owned embedded projection; a development placeholder is unbound.
    #[must_use]
    pub fn from_embedded(bytes: &[u8]) -> Option<Self> {
        let value = parse_json(bytes).ok()?;
        if canonicalize_protocol_json(&value).ok()? != bytes {
            return None;
        }
        let fields = [
            "source_commit",
            "source_tree",
            "source_object_format",
            "source_input_paths",
            "spec_versions",
            "file_format_versions",
            "protocol_versions",
        ];
        if value.object_members()?.len() != fields.len()
            || fields.iter().any(|name| field(&value, name).is_none())
        {
            return None;
        }
        let ProtocolJsonValue::String(tree) = field(&value, "source_tree")? else {
            return None;
        };
        let commit = match field(&value, "source_commit")? {
            ProtocolJsonValue::Null => None,
            ProtocolJsonValue::String(commit) => Some(commit.to_string()),
            _ => return None,
        };
        let paths = admitted_source_paths(field(&value, "source_input_paths")?)?;
        if field(&value, "source_object_format")?
            != string(if tree.len() == 40 { "sha1" } else { "sha256" })
        {
            return None;
        }
        kamerton_contracts::v1::consumed_versions::validate_categories(&value).ok()?;
        let mut result = Self::admit_optional(commit, tree.to_string())?;
        result.paths = paths;
        Some(result)
    }
    /// Admits explicitly supplied fixture facts; production reads only embedded build bytes.
    #[must_use]
    pub fn admit(commit: String, tree: String) -> Option<Self> {
        Self::admit_optional(Some(commit), tree)
    }
    fn admit_optional(commit: Option<String>, tree: String) -> Option<Self> {
        (commit.as_deref().is_none_or(is_git_source_identity) && is_git_source_identity(&tree))
            .then_some(Self {
                commit,
                tree,
                paths: Box::default(),
            })
    }
}

fn admitted_source_paths(value: ProtocolJsonValue) -> Option<Box<[Box<str>]>> {
    let ProtocolJsonValue::Array(paths) = value else {
        return None;
    };
    let paths = paths
        .iter()
        .map(|value| match value {
            ProtocolJsonValue::String(path) => Some(path.clone()),
            _ => None,
        })
        .collect::<Option<Box<[_]>>>()?;
    is_source_input_paths(&paths).then_some(paths)
}

/// Validates a nonempty canonical sorted input-path roster without discovering source.
#[must_use]
pub fn is_source_input_paths(paths: &[Box<str>]) -> bool {
    !paths.is_empty()
        && paths.windows(2).all(|pair| pair[0] < pair[1])
        && paths.iter().all(|path| {
            !path.is_empty()
                && !path.starts_with('/')
                && !path.contains(['\\', '\0', '\r', '\n'])
                && path.split('/').all(|part| !matches!(part, "" | "." | ".."))
        })
}

/// Checks the closed producer-source representation without adopting its authority.
#[must_use]
pub fn is_source_record(value: &ProtocolJsonValue) -> bool {
    let commit_valid = match field(value, "commit") {
        Some(ProtocolJsonValue::Null) => true,
        Some(ProtocolJsonValue::String(commit)) => is_git_source_identity(&commit),
        _ => false,
    };
    if value.object_members().map(<[_]>::len) != Some(3)
        || !matches!(field(value, "tree"), Some(ProtocolJsonValue::String(tree)) if is_git_source_identity(&tree))
        || !commit_valid
    {
        return false;
    }
    field(value, "roots")
        .and_then(admitted_source_paths)
        .is_some()
}

/// Returns whether a value is a canonical nonzero SHA-1 or SHA-256 Git identity.
#[must_use]
pub fn is_git_source_identity(value: &str) -> bool {
    matches!(value.len(), 40 | 64)
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
        && value.bytes().any(|byte| byte != b'0')
}
