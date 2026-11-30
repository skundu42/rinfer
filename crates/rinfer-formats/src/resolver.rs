use rinfer_core::{Result, RinferError};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone)]
pub enum ResolvedModel {
    SafetensorsDir(PathBuf),
    GgufFile(PathBuf),
}

impl ResolvedModel {
    pub fn root_dir(&self) -> &Path {
        match self {
            ResolvedModel::SafetensorsDir(p) => p.as_path(),
            ResolvedModel::GgufFile(p) => p.parent().unwrap_or_else(|| Path::new(".")),
        }
    }
}

/// Resolves a model argument: local `.gguf` file, local HuggingFace directory,
/// or a HuggingFace repo ID (`org/name`) inside `~/.cache/huggingface/hub`.
pub fn resolve_model_path(spec: &str) -> Result<ResolvedModel> {
    let p = PathBuf::from(spec);
    if p.exists() {
        if p.is_file() {
            if p.extension().and_then(|s| s.to_str()) == Some("gguf") {
                return Ok(ResolvedModel::GgufFile(p));
            }
            if p.extension().and_then(|s| s.to_str()) == Some("safetensors") {
                return Ok(ResolvedModel::SafetensorsDir(
                    p.parent().unwrap_or_else(|| Path::new(".")).to_path_buf(),
                ));
            }
        } else if p.is_dir() {
            return Ok(ResolvedModel::SafetensorsDir(p));
        }
    }

    // Lookup in HuggingFace local cache: ~/.cache/huggingface/hub/models--org--repo/snapshots/<rev>
    let hf_home = std::env::var("HF_HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            let home = std::env::var("HOME").unwrap_or_else(|_| ".".into());
            PathBuf::from(home).join(".cache").join("huggingface")
        });
    let hub_dir = hf_home.join("hub");
    let repo_dir_name = format!("models--{}", spec.replace('/', "--"));
    let snapshots_dir = hub_dir.join(repo_dir_name).join("snapshots");
    if snapshots_dir.is_dir() {
        let mut candidates: Vec<PathBuf> = std::fs::read_dir(&snapshots_dir)?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|d| d.is_dir())
            .collect();
        // Prefer snapshot containing both config.json and safetensors/gguf
        candidates.sort_by_key(|d| {
            let has_cfg = d.join("config.json").exists();
            let has_st = d.join("model.safetensors").exists()
                || d.join("model.safetensors.index.json").exists();
            let mtime = std::fs::metadata(d)
                .and_then(|m| m.modified())
                .unwrap_or(std::time::SystemTime::UNIX_EPOCH);
            (has_cfg && has_st, mtime)
        });
        if let Some(best) = candidates.pop() {
            // Check if it's a GGUF snapshot
            if let Ok(rd) = std::fs::read_dir(&best) {
                for ent in rd.flatten() {
                    if ent.path().extension().and_then(|s| s.to_str()) == Some("gguf") {
                        return Ok(ResolvedModel::GgufFile(ent.path()));
                    }
                }
            }
            return Ok(ResolvedModel::SafetensorsDir(best));
        }
    }

    Err(RinferError::FormatError(format!(
        "could not resolve model '{spec}' as a local path or cached HuggingFace repo in {}",
        snapshots_dir.display()
    )))
}
