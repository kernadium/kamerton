//! Framed observed header identities, with no ambient include-root fallback.

use kamerton_cryptography::Sha256;
use std::{fs, io::Read, path::Path};

pub(super) fn file_identity(path: &Path) -> Result<(String, String, u64), String> {
    let mut hash = Sha256::new();
    let count = hash_file(path, &mut hash)?;
    Ok((
        path.to_string_lossy().into_owned(),
        hash.finalize_hex(),
        count,
    ))
}

fn hash_file(path: &Path, hash: &mut Sha256) -> Result<u64, String> {
    let mut file = fs::File::open(path).map_err(|error| error.to_string())?;
    let mut count = 0_u64;
    let mut buffer = [0_u8; 65536];
    loop {
        let read = file.read(&mut buffer).map_err(|error| error.to_string())?;
        if read == 0 {
            break;
        }
        count += read as u64;
        hash.update(&buffer[..read]);
    }
    Ok(count)
}

pub(super) fn observe(include: &Path, sdk: &Path) -> Result<(String, u64, u64), String> {
    let mut files = Vec::new();
    collect(include, sdk, &mut files)?;
    files.sort_by(|left, right| left.0.cmp(&right.0));
    if files.is_empty() {
        return Err("HIP compiler include tree is empty".into());
    }
    let mut hash = Sha256::new();
    let mut bytes = 0_u64;
    for (path, length) in &files {
        let relative = path
            .strip_prefix(include)
            .map_err(|error| error.to_string())?;
        let name = relative
            .to_str()
            .ok_or("HIP header path is not UTF-8")?
            .as_bytes();
        hash.update(&(name.len() as u64).to_le_bytes());
        hash.update(name);
        hash.update(&length.to_le_bytes());
        let read = hash_file(path, &mut hash)?;
        if read != *length {
            return Err("HIP header changed during observation".into());
        }
        bytes += read;
    }
    Ok((hash.finalize_hex(), files.len() as u64, bytes))
}

fn collect(
    directory: &Path,
    sdk: &Path,
    files: &mut Vec<(std::path::PathBuf, u64)>,
) -> Result<(), String> {
    for entry in fs::read_dir(directory).map_err(|error| error.to_string())? {
        let path = entry.map_err(|error| error.to_string())?.path();
        let metadata = path.symlink_metadata().map_err(|error| error.to_string())?;
        let kind = metadata.file_type();
        if kind.is_symlink() {
            let resolved = path.canonicalize().map_err(|error| error.to_string())?;
            if !resolved.starts_with(sdk) {
                return Err("HIP header escapes the selected SDK".into());
            }
            let target = resolved.metadata().map_err(|error| error.to_string())?;
            if target.is_file() {
                files.push((path, target.len()));
            } else {
                return Err("HIP header tree contains a non-file or directory symlink".into());
            }
        } else if kind.is_dir() {
            collect(&path, sdk, files)?;
        } else if kind.is_file() {
            files.push((path, metadata.len()));
        } else {
            return Err("HIP header tree contains a non-file or directory symlink".into());
        }
    }
    Ok(())
}
