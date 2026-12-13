//! Native path containment behind runner-owned artifact publication.

use std::{
    fs, io,
    path::{Path, PathBuf},
};

use super::artifact_publication::{ArtifactPublicationError, ArtifactPublicationErrorCode};

type PublicationResult<T> = Result<T, ArtifactPublicationError>;

pub(super) fn admit_output_directory(path: &Path) -> PublicationResult<PathBuf> {
    let absolute = absolute_path(path)?;
    reject_symlink_ancestors(&absolute)?;
    let metadata = fs::symlink_metadata(&absolute)
        .map_err(|_| path_error("output directory does not exist"))?;
    if metadata.file_type().is_symlink() || !metadata.is_dir() {
        return Err(path_error(
            "output directory must be a nonsymlink directory",
        ));
    }
    fs::canonicalize(absolute)
        .map_err(|_| path_error("output directory could not be canonicalized"))
}

pub(super) fn absolute_path(path: &Path) -> PublicationResult<PathBuf> {
    let absolute = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .map_err(|_| path_error("current directory could not be resolved"))?
            .join(path)
    };
    lexical_absolute(&absolute)
}

pub(super) fn request_directory(request_path: &Path) -> PublicationResult<PathBuf> {
    let request_path = absolute_path(request_path)?;
    request_path
        .parent()
        .map(Path::to_path_buf)
        .ok_or_else(|| request_path_error("request path has no parent directory"))
}

pub(super) fn resolve_declared_path(
    request_directory: &Path,
    declared_path: &str,
) -> PublicationResult<PathBuf> {
    if !super::artifact_publication_plan::is_declared_path(declared_path) {
        return Err(request_path_error(
            "declared artifact path must be nonempty",
        ));
    }
    let candidate = Path::new(declared_path);
    let joined = if candidate.is_absolute() {
        candidate.to_path_buf()
    } else {
        request_directory.join(candidate)
    };
    lexical_absolute(&joined)
}

pub(super) fn contained_relative_path(
    root: &Path,
    destination: &Path,
    escape_message: &'static str,
) -> PublicationResult<PathBuf> {
    let root = lexical_absolute(root)?;
    let destination = lexical_absolute(destination)?;
    let relative = destination
        .strip_prefix(&root)
        .map_err(|_| request_path_error(escape_message))?;
    if relative.as_os_str().is_empty() || relative.to_str().is_none() {
        return Err(request_path_error(escape_message));
    }
    reject_symlink_ancestors(destination.parent().unwrap_or(&root))?;
    Ok(relative.to_path_buf())
}

pub(super) fn ensure_safe_parent(root: &Path, relative_path: &Path) -> PublicationResult<()> {
    let mut current = root.to_path_buf();
    let parent = relative_path
        .parent()
        .ok_or_else(|| path_error("artifact destination has no parent"))?;
    for component in parent.components() {
        current.push(component.as_os_str());
        match fs::symlink_metadata(&current) {
            Ok(metadata) if metadata.file_type().is_symlink() || !metadata.is_dir() => {
                return Err(path_error("artifact parent is not a safe directory"));
            }
            Ok(_) => {}
            Err(error) if error.kind() == io::ErrorKind::NotFound => {
                create_safe_directory(&current)?;
            }
            Err(_) => return Err(path_error("artifact parent could not be inspected")),
        }
    }
    Ok(())
}

pub(super) fn reject_symlink_ancestors(path: &Path) -> PublicationResult<()> {
    let mut current = Some(path);
    while let Some(candidate) = current {
        match fs::symlink_metadata(candidate) {
            Ok(metadata) if metadata.file_type().is_symlink() => {
                return Err(path_error("artifact path traverses a symbolic link"));
            }
            Ok(_) => {}
            Err(error) if error.kind() == io::ErrorKind::NotFound => {}
            Err(_) => {
                return Err(path_error("artifact path ancestry could not be inspected"));
            }
        }
        current = candidate.parent();
    }
    Ok(())
}

pub(super) fn path_error(message: &'static str) -> ArtifactPublicationError {
    ArtifactPublicationError::new(ArtifactPublicationErrorCode::PathEscape, message)
}

fn request_path_error(message: &'static str) -> ArtifactPublicationError {
    path_error(message).for_invalid_request()
}

fn create_safe_directory(path: &Path) -> PublicationResult<()> {
    match fs::create_dir(path) {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {
            let metadata = fs::symlink_metadata(path)
                .map_err(|_| path_error("artifact parent could not be inspected"))?;
            if metadata.file_type().is_symlink() || !metadata.is_dir() {
                Err(path_error("artifact parent is not a safe directory"))
            } else {
                Ok(())
            }
        }
        Err(_) => Err(path_error("artifact parent could not be created")),
    }
}

fn lexical_absolute(path: &Path) -> PublicationResult<PathBuf> {
    use std::path::Component;

    let mut result = PathBuf::new();
    for component in path.components() {
        match component {
            Component::Prefix(prefix) => result.push(prefix.as_os_str()),
            Component::RootDir => result.push(Path::new(std::path::MAIN_SEPARATOR_STR)),
            Component::CurDir => {}
            Component::ParentDir => {
                if !result.pop() {
                    return Err(request_path_error(
                        "artifact path escapes its filesystem root",
                    ));
                }
            }
            Component::Normal(value) => result.push(value),
        }
    }
    if !result.is_absolute() {
        return Err(request_path_error(
            "artifact path could not be made absolute",
        ));
    }
    Ok(result)
}
