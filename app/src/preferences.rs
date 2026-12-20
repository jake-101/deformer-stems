//! Persistent user preferences and model-cache helpers for DeFormer Studio.
//!
//! Preferences live in `~/Library/Application Support/DeFormer Studio/preferences.json`.
//! Missing or corrupt files fall back to sensible defaults without ever failing app launch.

use crate::backend::{ModelPreset, OutputFormat, OverlapPreset};
use serde::{Deserialize, Serialize};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};

pub const APP_NAME: &str = "DeFormer Studio";
pub const APP_VERSION: &str = "0.1.0";
pub const DEFAULT_MLX_HF_REPO: &str = "jasperketon3/DeFormer-MLX";
pub const SILENCE_DB_CHOICES: [f64; 4] = [-50.0, -55.0, -60.0, -65.0];

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Preferences {
    /// Default model preset: `"s"` (DeFormer-S, Fast) or `"m"` (DeFormer-M, High Quality).
    pub default_model: String,
    /// Default window overlap: `0.25`, `0.5`, or `0.0`.
    pub default_overlap: f64,
    /// Default output format: `"wav"`, `"flac"`, or `"mp3"`.
    pub default_format: String,
    /// Optional fixed output folder (blank = folder next to the input file).
    pub default_output_folder: Option<String>,
    /// Automatically skip silent stems.
    pub auto_skip_silent: bool,
    /// RMS dBFS silence threshold used when `auto_skip_silent` is on.
    pub silence_db: f64,
    /// Hugging Face repo hosting the pre-converted MLX fp16 weights.
    pub mlx_hf_repo: String,
    /// Explicit user opt-in before downloading model weights from Hugging Face.
    pub download_opt_in: bool,
}

impl Default for Preferences {
    fn default() -> Self {
        Self {
            default_model: "s".into(),
            default_overlap: 0.25,
            default_format: "wav".into(),
            default_output_folder: None,
            auto_skip_silent: true,
            silence_db: -55.0,
            mlx_hf_repo: DEFAULT_MLX_HF_REPO.into(),
            download_opt_in: false,
        }
    }
}

impl Preferences {
    /// Clamp/normalize every field to a valid supported value, falling back per-field.
    pub fn sanitized(mut self) -> Self {
        let model = self.default_model.trim().to_ascii_lowercase();
        self.default_model = match model.as_str() {
            "s" | "deformer-s" | "fast" => "s".into(),
            "m" | "deformer-m" | "high_quality" | "high-quality" => "m".into(),
            _ => "s".into(),
        };

        self.default_overlap = if (self.default_overlap - 0.5).abs() < 1e-6 {
            0.5
        } else if (self.default_overlap - 0.25).abs() < 1e-6 {
            0.25
        } else if self.default_overlap.abs() < 1e-6 {
            0.0
        } else {
            0.25
        };

        let format = self.default_format.trim().to_ascii_lowercase();
        self.default_format = match format.as_str() {
            "wav" => "wav".into(),
            "flac" => "flac".into(),
            "mp3" => "mp3".into(),
            _ => "wav".into(),
        };

        self.default_output_folder = self
            .default_output_folder
            .as_deref()
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .map(|value| value.to_string());

        self.silence_db = SILENCE_DB_CHOICES
            .iter()
            .copied()
            .find(|candidate| (self.silence_db - candidate).abs() < 0.01)
            .unwrap_or(-55.0);

        let repo = self
            .mlx_hf_repo
            .trim()
            .trim_start_matches("https://huggingface.co/")
            .trim_matches('/')
            .to_string();
        self.mlx_hf_repo = if repo.is_empty() {
            DEFAULT_MLX_HF_REPO.into()
        } else {
            repo
        };
        self
    }

    pub fn model_preset(&self) -> ModelPreset {
        if self.default_model == "m" {
            ModelPreset::HighQuality
        } else {
            ModelPreset::Fast
        }
    }

    pub fn overlap_preset(&self) -> OverlapPreset {
        if (self.default_overlap - 0.5).abs() < 1e-6 {
            OverlapPreset::Balanced
        } else if self.default_overlap.abs() < 1e-6 {
            OverlapPreset::Draft
        } else {
            OverlapPreset::Fast
        }
    }

    pub fn format_preset(&self) -> OutputFormat {
        match self.default_format.as_str() {
            "flac" => OutputFormat::Flac,
            "mp3" => OutputFormat::Mp3,
            _ => OutputFormat::Wav,
        }
    }
}

pub fn current_home() -> Option<PathBuf> {
    env::var_os("HOME").map(PathBuf::from)
}

/// `~/Library/Application Support/DeFormer Studio`.
pub fn app_support_dir(home: &Path) -> PathBuf {
    home.join("Library")
        .join("Application Support")
        .join(APP_NAME)
}

/// `~/Library/Application Support/DeFormer Studio/preferences.json`.
pub fn preferences_path(home: &Path) -> PathBuf {
    app_support_dir(home).join("preferences.json")
}

/// `~/Library/Application Support/DeFormer Studio/venv` (bundled MLX Python runtime).
pub fn bundled_venv_path(home: &Path) -> PathBuf {
    app_support_dir(home).join("venv")
}

/// Load preferences from an explicit path, falling back to defaults on missing/corrupt JSON.
pub fn load_from_path(path: &Path) -> Preferences {
    match fs::read_to_string(path) {
        Ok(raw) => serde_json::from_str::<Preferences>(&raw)
            .map(Preferences::sanitized)
            .unwrap_or_default(),
        Err(_) => Preferences::default(),
    }
}

/// Atomically persist preferences as pretty-printed JSON.
pub fn save_to_path(path: &Path, prefs: &Preferences) -> Result<(), String> {
    let sanitized = prefs.clone().sanitized();
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|err| {
            format!(
                "Could not create preferences folder {}: {err}",
                parent.display()
            )
        })?;
    }
    let json = serde_json::to_string_pretty(&sanitized)
        .map_err(|err| format!("Could not serialize preferences: {err}"))?;
    let part = path.with_extension(format!("json.{}.part", std::process::id()));
    fs::write(&part, format!("{json}\n"))
        .map_err(|err| format!("Could not write preferences {}: {err}", part.display()))?;
    fs::rename(&part, path).map_err(|err| {
        let _ = fs::remove_file(&part);
        format!("Could not save preferences {}: {err}", path.display())
    })
}

/// Load the preferences for the current user, or defaults when unavailable.
pub fn load_preferences() -> Preferences {
    match current_home() {
        Some(home) => load_from_path(&preferences_path(&home)),
        None => Preferences::default(),
    }
}

/// Persist preferences for the current user.
pub fn save_preferences(prefs: &Preferences) -> Result<PathBuf, String> {
    let home = current_home().ok_or_else(|| "HOME is not set".to_string())?;
    let path = preferences_path(&home);
    save_to_path(&path, prefs)?;
    Ok(path)
}

/// `~/.cache/deformer-stems/mlx/` (respects `DEFORMER_STEMS_CACHE_DIR`).
pub fn mlx_cache_dir() -> Option<PathBuf> {
    if let Ok(raw) = env::var("DEFORMER_STEMS_CACHE_DIR") {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            return Some(PathBuf::from(trimmed).join("mlx"));
        }
    }
    current_home().map(|home| home.join(".cache").join("deformer-stems").join("mlx"))
}

/// Recursive size of a directory in bytes (missing paths report 0).
pub fn dir_size_bytes(path: &Path) -> u64 {
    let Ok(entries) = fs::read_dir(path) else {
        return 0;
    };
    let mut total = 0_u64;
    for entry in entries.flatten() {
        let Ok(file_type) = entry.file_type() else {
            continue;
        };
        if file_type.is_symlink() {
            continue;
        }
        if file_type.is_dir() {
            total = total.saturating_add(dir_size_bytes(&entry.path()));
        } else if let Ok(meta) = entry.metadata() {
            total = total.saturating_add(meta.len());
        }
    }
    total
}

pub fn format_bytes(bytes: u64) -> String {
    const UNITS: [&str; 5] = ["B", "KB", "MB", "GB", "TB"];
    if bytes < 1024 {
        return format!("{bytes} B");
    }
    let mut value = bytes as f64;
    let mut unit = 0_usize;
    while value >= 1024.0 && unit < UNITS.len() - 1 {
        value /= 1024.0;
        unit += 1;
    }
    format!("{value:.1} {}", UNITS[unit])
}

/// Delete every entry inside a cache directory (keeps the directory itself).
pub fn clear_directory(path: &Path) -> Result<usize, String> {
    let entries = match fs::read_dir(path) {
        Ok(entries) => entries,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(0),
        Err(err) => return Err(format!("Could not read {}: {err}", path.display())),
    };
    let mut removed = 0_usize;
    for entry in entries {
        let entry = entry.map_err(|err| format!("Could not read cache entry: {err}"))?;
        let entry_path = entry.path();
        let result = if entry.file_type().map(|t| t.is_dir()).unwrap_or(false) {
            fs::remove_dir_all(&entry_path)
        } else {
            fs::remove_file(&entry_path)
        };
        result.map_err(|err| format!("Could not remove {}: {err}", entry_path.display()))?;
        removed += 1;
    }
    Ok(removed)
}

/// Display size label used in first-run setup and pre-flight confirmation prompts.
pub fn model_download_size_label(model: &str) -> &'static str {
    match model {
        "s" => "~88 MB",
        "m" => "~291 MB",
        _ => "~379 MB",
    }
}

/// True when `cache_dir` contains any non-empty `.safetensors` MLX model file.
pub fn has_any_cached_mlx_model(cache_dir: &Path) -> bool {
    let Ok(entries) = fs::read_dir(cache_dir) else {
        return false;
    };
    entries.flatten().any(|entry| {
        let path = entry.path();
        if path.extension().and_then(|ext| ext.to_str()) != Some("safetensors") {
            return false;
        }
        entry.metadata().map(|meta| meta.is_file() && meta.len() > 0).unwrap_or(false)
    })
}

/// True when the direct Hugging Face MLX bundle for `model` is fully cached locally.
pub fn is_model_cached_mlx(cache_dir: &Path, model: &str) -> bool {
    let weights = cache_dir.join(format!("deformer_{model}_fp16.safetensors"));
    let config = cache_dir.join(format!("deformer_{model}.config.json"));
    let weights_ok = weights
        .metadata()
        .map(|meta| meta.is_file() && meta.len() > 0)
        .unwrap_or(false);
    let config_ok = config
        .metadata()
        .map(|meta| meta.is_file() && meta.len() > 0)
        .unwrap_or(false);
    weights_ok && config_ok
}

/// Show the first-run opt-in screen only when the user has not opted in and no MLX weights exist.
pub fn should_show_first_run_setup(prefs: &Preferences, cache_dir: Option<&Path>) -> bool {
    if prefs.download_opt_in {
        return false;
    }
    !cache_dir.map(has_any_cached_mlx_model).unwrap_or(false)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_preferences_serialize_expected_json() {
        let prefs = Preferences::default();
        let value = serde_json::to_value(&prefs).unwrap();
        assert_eq!(value["default_model"], "s");
        assert_eq!(value["default_overlap"], 0.25);
        assert_eq!(value["default_format"], "wav");
        assert!(value["default_output_folder"].is_null());
        assert_eq!(value["auto_skip_silent"], true);
        assert_eq!(value["silence_db"], -55.0);
        assert_eq!(value["mlx_hf_repo"], "jasperketon3/DeFormer-MLX");
        assert_eq!(value["download_opt_in"], false);
        assert_eq!(prefs.model_preset(), ModelPreset::Fast);
        assert_eq!(prefs.overlap_preset(), OverlapPreset::Fast);
        assert_eq!(prefs.format_preset(), OutputFormat::Wav);
    }

    #[test]
    fn default_roundtrip_through_json() {
        let raw = serde_json::to_string_pretty(&Preferences::default()).unwrap();
        let parsed: Preferences = serde_json::from_str(&raw).unwrap();
        assert_eq!(parsed, Preferences::default());
        assert_eq!(parsed.sanitized(), Preferences::default());
    }

    #[test]
    fn partial_json_fills_defaults_and_sanitizes_invalid_fields() {
        let raw = r#"{
            "default_model": "m",
            "default_overlap": 0.5,
            "default_format": "mp3",
            "default_output_folder": "  ~/Music/Stems  ",
            "auto_skip_silent": false,
            "silence_db": -60,
            "mlx_hf_repo": "https://huggingface.co/jake/DeFormer-MLX/",
            "download_opt_in": true
        }"#;
        let prefs: Preferences = serde_json::from_str(raw).unwrap();
        let prefs = prefs.sanitized();
        assert_eq!(prefs.default_model, "m");
        assert_eq!(prefs.default_overlap, 0.5);
        assert_eq!(prefs.default_format, "mp3");
        assert_eq!(prefs.default_output_folder.as_deref(), Some("~/Music/Stems"));
        assert!(!prefs.auto_skip_silent);
        assert_eq!(prefs.silence_db, -60.0);
        assert_eq!(prefs.mlx_hf_repo, "jake/DeFormer-MLX");
        assert!(prefs.download_opt_in);
        assert_eq!(prefs.model_preset(), ModelPreset::HighQuality);
        assert_eq!(prefs.overlap_preset(), OverlapPreset::Balanced);
        assert_eq!(prefs.format_preset(), OutputFormat::Mp3);

        let bad = serde_json::json!({
            "default_model": "banana",
            "default_overlap": 0.75,
            "default_format": "ogg",
            "default_output_folder": "   ",
            "silence_db": -12,
            "mlx_hf_repo": "   "
        });
        let prefs: Preferences = serde_json::from_value(bad).unwrap();
        let prefs = prefs.sanitized();
        assert_eq!(prefs, Preferences::default());
    }

    #[test]
    fn missing_and_corrupt_files_fall_back_to_defaults() {
        let base = env::temp_dir().join(format!("deformer-prefs-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let path = preferences_path(&base);
        assert_eq!(load_from_path(&path), Preferences::default());

        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(&path, "{ this is not valid json").unwrap();
        assert_eq!(load_from_path(&path), Preferences::default());
        fs::write(&path, "{\"auto_skip_silent\": \"yes\"}").unwrap();
        assert_eq!(load_from_path(&path), Preferences::default());
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn save_and_load_roundtrip_creates_parent_dirs() {
        let base = env::temp_dir().join(format!("deformer-prefs-save-{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let path = preferences_path(&base);
        let prefs = Preferences {
            default_model: "m".into(),
            default_overlap: 0.0,
            default_format: "flac".into(),
            default_output_folder: Some("/tmp/stems".into()),
            auto_skip_silent: false,
            silence_db: -65.0,
            mlx_hf_repo: "someone/DeFormer-MLX".into(),
            download_opt_in: true,
        };
        save_to_path(&path, &prefs).unwrap();
        assert!(path.is_file());
        assert_eq!(load_from_path(&path), prefs.sanitized());
        assert_eq!(load_from_path(&path).model_preset(), ModelPreset::HighQuality);
        assert_eq!(load_from_path(&path).overlap_preset(), OverlapPreset::Draft);
        assert_eq!(load_from_path(&path).format_preset(), OutputFormat::Flac);
        let raw = fs::read_to_string(&path).unwrap();
        assert!(raw.ends_with('\n'));
        assert!(raw.contains("\"mlx_hf_repo\": \"someone/DeFormer-MLX\""));
        assert!(raw.contains("\"download_opt_in\": true"));
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn first_run_opt_in_and_model_cache_logic() {
        let base = env::temp_dir().join(format!("deformer-opt-in-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let cache = base.join("mlx");
        fs::create_dir_all(&cache).unwrap();

        let mut prefs = Preferences::default();
        assert!(!prefs.download_opt_in);
        assert!(should_show_first_run_setup(&prefs, Some(&cache)));
        assert!(!has_any_cached_mlx_model(&cache));
        assert!(!is_model_cached_mlx(&cache, "s"));
        assert_eq!(model_download_size_label("s"), "~88 MB");
        assert_eq!(model_download_size_label("m"), "~291 MB");

        // Partial file is not a cache hit; both weights + config are required.
        fs::write(cache.join("deformer_s_fp16.safetensors"), b"weights").unwrap();
        assert!(has_any_cached_mlx_model(&cache));
        assert!(!is_model_cached_mlx(&cache, "s"));
        assert!(!should_show_first_run_setup(&prefs, Some(&cache)));

        fs::write(cache.join("deformer_s.config.json"), b"{}").unwrap();
        assert!(is_model_cached_mlx(&cache, "s"));
        assert!(!is_model_cached_mlx(&cache, "m"));

        // Explicit opt-in suppresses the first-run modal even with an empty cache.
        prefs.download_opt_in = true;
        let empty = base.join("empty");
        fs::create_dir_all(&empty).unwrap();
        assert!(!should_show_first_run_setup(&prefs, Some(&empty)));
        assert!(should_show_first_run_setup(&Preferences::default(), Some(&empty)));

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn cache_helpers_size_format_and_clear() {
        let base = env::temp_dir().join(format!("deformer-cache-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let nested = base.join("mlx").join("nested");
        fs::create_dir_all(&nested).unwrap();
        fs::write(base.join("mlx/a.bin"), vec![0_u8; 1536]).unwrap();
        fs::write(nested.join("b.bin"), vec![0_u8; 512]).unwrap();
        assert_eq!(dir_size_bytes(&base.join("mlx")), 2048);
        assert_eq!(format_bytes(0), "0 B");
        assert_eq!(format_bytes(512), "512 B");
        assert_eq!(format_bytes(1536), "1.5 KB");
        assert_eq!(format_bytes(2 * 1024 * 1024), "2.0 MB");
        clear_directory(&base.join("mlx")).unwrap();
        assert_eq!(dir_size_bytes(&base.join("mlx")), 0);
        assert!(base.join("mlx").is_dir());
        assert_eq!(clear_directory(&base.join("missing")).unwrap(), 0);
        let _ = fs::remove_dir_all(&base);
    }
}
