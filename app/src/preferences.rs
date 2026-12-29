//! Persistent user preferences and model-cache helpers for StemLab.
//!
//! Preferences live in `~/Library/Application Support/StemLab/preferences.json`.
//! On first launch after upgrading from DeFormer Studio, an existing
//! `~/Library/Application Support/DeFormer Studio/preferences.json` is migrated
//! transparently. Missing or corrupt files fall back to sensible defaults without
//! ever failing app launch.

use crate::backend::{
    FissionQuality, ModelId, OutputFormat, OverlapPreset, DEFAULT_DEFORMER_MLX_HF_REPO,
    DEFAULT_STEM_FISSION_MLX_HF_REPO,
};
use serde::{Deserialize, Serialize};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};

pub const APP_NAME: &str = "StemLab";
pub const APP_VERSION: &str = "0.2.0";
pub const LEGACY_APP_NAME: &str = "DeFormer Studio";
pub const DEFAULT_MLX_HF_REPO: &str = DEFAULT_DEFORMER_MLX_HF_REPO;
pub const DEFAULT_FISSION_MLX_HF_REPO: &str = DEFAULT_STEM_FISSION_MLX_HF_REPO;
pub const SILENCE_DB_CHOICES: [f64; 4] = [-50.0, -55.0, -60.0, -65.0];

// ---------------------------------------------------------------------------
// Appearance preference
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AppearancePref {
    System,
    Light,
    Dark,
}

impl AppearancePref {
    pub const ALL: [AppearancePref; 3] = [
        AppearancePref::System,
        AppearancePref::Light,
        AppearancePref::Dark,
    ];

    pub fn cli_value(self) -> &'static str {
        match self {
            AppearancePref::System => "system",
            AppearancePref::Light => "light",
            AppearancePref::Dark => "dark",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            AppearancePref::System => "System",
            AppearancePref::Light => "Light",
            AppearancePref::Dark => "Dark",
        }
    }

    pub fn from_cli_value(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "system" | "auto" => Some(AppearancePref::System),
            "light" => Some(AppearancePref::Light),
            "dark" => Some(AppearancePref::Dark),
            _ => None,
        }
    }
}

// ---------------------------------------------------------------------------
// Preferences
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Preferences {
    /// Appearance override: `"system"`, `"light"`, or `"dark"`.
    pub appearance: String,
    /// Default unified model id: any of the five CLI model ids.
    pub default_model: String,
    /// Default Stem Fission quality: `"medium"`, `"high"`, or `"highest"`.
    pub default_fission_quality: String,
    /// Default DeFormer window overlap: `0.25`, `0.5`, or `0.0`.
    pub default_overlap: f64,
    /// Default output format: `"wav"`, `"flac"`, or `"mp3"`.
    pub default_format: String,
    /// Optional fixed output folder (blank = folder next to the input file).
    pub default_output_folder: Option<String>,
    /// Automatically skip silent stems.
    pub auto_skip_silent: bool,
    /// RMS dBFS silence threshold used when `auto_skip_silent` is on.
    pub silence_db: f64,
    /// Hugging Face repo hosting Stem Fission MLX weights.
    pub fission_hf_repo: String,
    /// Hugging Face repo hosting DeFormer MLX weights.
    pub mlx_hf_repo: String,
    /// Explicit user opt-in before downloading model weights from Hugging Face.
    pub download_opt_in: bool,
}

impl Default for Preferences {
    fn default() -> Self {
        Self {
            appearance: "system".into(),
            default_model: "fission-small".into(),
            default_fission_quality: "medium".into(),
            default_overlap: 0.25,
            default_format: "wav".into(),
            default_output_folder: None,
            auto_skip_silent: true,
            silence_db: -55.0,
            fission_hf_repo: DEFAULT_FISSION_MLX_HF_REPO.into(),
            mlx_hf_repo: DEFAULT_MLX_HF_REPO.into(),
            download_opt_in: false,
        }
    }
}

fn normalize_repo(raw: &str, fallback: &str) -> String {
    let repo = raw
        .trim()
        .trim_start_matches("https://huggingface.co/")
        .trim_end_matches('/')
        .trim()
        .to_string();
    if repo.is_empty() {
        fallback.to_string()
    } else {
        repo
    }
}

impl Preferences {
    /// Clamp/normalize every field to a valid supported value, falling back per-field.
    pub fn sanitized(mut self) -> Self {
        let model = ModelId::from_cli_value(&self.default_model).unwrap_or(ModelId::FissionSmall);
        self.default_model = model.cli_value().into();

        let quality = FissionQuality::from_cli_value(&self.default_fission_quality)
            .unwrap_or(FissionQuality::Medium);
        self.default_fission_quality = quality.cli_value().into();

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

        self.appearance = AppearancePref::from_cli_value(&self.appearance)
            .unwrap_or(AppearancePref::System)
            .cli_value()
            .into();

        self.fission_hf_repo = normalize_repo(&self.fission_hf_repo, DEFAULT_FISSION_MLX_HF_REPO);
        self.mlx_hf_repo = normalize_repo(&self.mlx_hf_repo, DEFAULT_MLX_HF_REPO);
        self
    }

    pub fn model_id(&self) -> ModelId {
        ModelId::from_cli_value(&self.default_model).unwrap_or(ModelId::FissionSmall)
    }

    pub fn quality_preset(&self) -> FissionQuality {
        FissionQuality::from_cli_value(&self.default_fission_quality)
            .unwrap_or(FissionQuality::Medium)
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

    pub fn appearance_pref(&self) -> AppearancePref {
        AppearancePref::from_cli_value(&self.appearance).unwrap_or(AppearancePref::System)
    }
}

pub fn current_home() -> Option<PathBuf> {
    env::var_os("HOME").map(PathBuf::from)
}

/// `~/Library/Application Support/StemLab`.
pub fn app_support_dir(home: &Path) -> PathBuf {
    home.join("Library")
        .join("Application Support")
        .join(APP_NAME)
}

/// `~/Library/Application Support/StemLab/preferences.json`.
pub fn preferences_path(home: &Path) -> PathBuf {
    app_support_dir(home).join("preferences.json")
}

/// `~/Library/Application Support/DeFormer Studio` (legacy pre-rebrand folder).
pub fn legacy_app_support_dir(home: &Path) -> PathBuf {
    home.join("Library")
        .join("Application Support")
        .join(LEGACY_APP_NAME)
}

/// `~/Library/Application Support/DeFormer Studio/preferences.json`.
pub fn legacy_preferences_path(home: &Path) -> PathBuf {
    legacy_app_support_dir(home).join("preferences.json")
}

/// `~/Library/Application Support/StemLab/venv` (bundled MLX Python runtime).
pub fn bundled_venv_path(home: &Path) -> PathBuf {
    app_support_dir(home).join("venv")
}

fn load_parsed(path: &Path) -> Option<Preferences> {
    let raw = fs::read_to_string(path).ok()?;
    serde_json::from_str::<Preferences>(&raw)
        .ok()
        .map(Preferences::sanitized)
}

/// Load preferences from an explicit path, falling back to defaults on missing/corrupt JSON.
#[allow(dead_code)]
pub fn load_from_path(path: &Path) -> Preferences {
    load_parsed(path).unwrap_or_default()
}

/// Load preferences for `home`, migrating a legacy DeFormer Studio preferences file
/// into the new StemLab folder when needed.
pub fn load_preferences_for_home(home: &Path) -> Preferences {
    let path = preferences_path(home);
    if let Some(prefs) = load_parsed(&path) {
        return prefs;
    }
    if !path.exists() {
        let legacy = legacy_preferences_path(home);
        if let Some(prefs) = load_parsed(&legacy) {
            let _ = save_to_path(&path, &prefs);
            return prefs;
        }
    }
    Preferences::default()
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
        Some(home) => load_preferences_for_home(&home),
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

// ---------------------------------------------------------------------------
// Model cache presence (exact file lists shared with the Python backend)
// ---------------------------------------------------------------------------

const CACHE_FILES_FISSION_SMALL: [&str; 3] = [
    "stem_fission_v1_small_encoder.safetensors",
    "stem_fission_v1_small_separator.safetensors",
    "stem_fission_v1_small.config.json",
];
const CACHE_FILES_FISSION_LARGE: [&str; 5] = [
    "stem_fission_v1_large_encoder.safetensors",
    "stem_fission_v1_large_vocals.safetensors",
    "stem_fission_v1_large_drums.safetensors",
    "stem_fission_v1_large_bass.safetensors",
    "stem_fission_v1_large.config.json",
];
const CACHE_FILES_FISSION_DEREVERB: [&str; 3] = [
    "stem_fission_dereverb_v1_large_encoder.safetensors",
    "stem_fission_dereverb_v1_large_separator.safetensors",
    "stem_fission_dereverb_v1_large.config.json",
];
const CACHE_FILES_DEFORMER_S: [&str; 2] = ["deformer_s_fp16.safetensors", "deformer_s.config.json"];
const CACHE_FILES_DEFORMER_M: [&str; 2] = ["deformer_m_fp16.safetensors", "deformer_m.config.json"];

/// Exact files that must all be present (and non-empty) for a model to count as cached.
pub fn model_cache_files(model: &str) -> Option<&'static [&'static str]> {
    match ModelId::from_cli_value(model)? {
        ModelId::FissionSmall => Some(&CACHE_FILES_FISSION_SMALL),
        ModelId::FissionLarge => Some(&CACHE_FILES_FISSION_LARGE),
        ModelId::FissionDereverb => Some(&CACHE_FILES_FISSION_DEREVERB),
        ModelId::DeformerS => Some(&CACHE_FILES_DEFORMER_S),
        ModelId::DeformerM => Some(&CACHE_FILES_DEFORMER_M),
    }
}

/// Display size label used in first-run setup and pre-flight confirmation prompts.
#[allow(dead_code)]
pub fn model_download_size_label(model: &str) -> &'static str {
    ModelId::from_cli_value(model)
        .map(ModelId::download_size_label)
        .unwrap_or("~379 MB")
}

/// True when `cache_dir` contains a complete cache for at least one of the five models.
pub fn has_any_cached_mlx_model(cache_dir: &Path) -> bool {
    ModelId::ALL
        .iter()
        .any(|model| is_model_cached_mlx(cache_dir, model.cli_value()))
}

/// True when every exact cache file for `model` exists and is non-empty.
pub fn is_model_cached_mlx(cache_dir: &Path, model: &str) -> bool {
    let Some(files) = model_cache_files(model) else {
        return false;
    };
    files.iter().all(|name| {
        let path = cache_dir.join(name);
        path.metadata()
            .map(|meta| meta.is_file() && meta.len() > 0)
            .unwrap_or(false)
    })
}

/// Count how many of the five unified models are fully cached.
pub fn cached_model_count(cache_dir: &Path) -> usize {
    ModelId::ALL
        .iter()
        .filter(|model| is_model_cached_mlx(cache_dir, model.cli_value()))
        .count()
}

/// Show the first-run opt-in sheet only when the user has not opted in and none of
/// the five models are fully cached.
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
        assert_eq!(value["appearance"], "system");
        assert_eq!(value["default_model"], "fission-small");
        assert_eq!(value["default_fission_quality"], "medium");
        assert_eq!(value["default_overlap"], 0.25);
        assert_eq!(value["default_format"], "wav");
        assert!(value["default_output_folder"].is_null());
        assert_eq!(value["auto_skip_silent"], true);
        assert_eq!(value["silence_db"], -55.0);
        assert_eq!(value["fission_hf_repo"], "jasperketon3/stem-fission-mlx");
        assert_eq!(value["mlx_hf_repo"], "jasperketon3/DeFormer-MLX");
        assert_eq!(value["download_opt_in"], false);
        assert_eq!(prefs.model_id(), ModelId::FissionSmall);
        assert_eq!(prefs.quality_preset(), FissionQuality::Medium);
        assert_eq!(prefs.overlap_preset(), OverlapPreset::Fast);
        assert_eq!(prefs.format_preset(), OutputFormat::Wav);
        assert_eq!(prefs.appearance_pref(), AppearancePref::System);
        assert_eq!(APP_NAME, "StemLab");
        assert_eq!(APP_VERSION, "0.2.0");
    }

    #[test]
    fn default_roundtrip_through_json() {
        let raw = serde_json::to_string_pretty(&Preferences::default()).unwrap();
        let parsed: Preferences = serde_json::from_str(&raw).unwrap();
        assert_eq!(parsed, Preferences::default());
        assert_eq!(parsed.sanitized(), Preferences::default());
        assert_eq!(load_parsed_text(&raw), Preferences::default());
    }

    fn load_parsed_text(raw: &str) -> Preferences {
        serde_json::from_str::<Preferences>(raw)
            .unwrap()
            .sanitized()
    }

    #[test]
    fn partial_json_fills_defaults_and_sanitizes_invalid_fields() {
        let raw = r#"{
            "appearance": "Dark",
            "default_model": "fission-large",
            "default_fission_quality": "highest",
            "default_overlap": 0.5,
            "default_format": "mp3",
            "default_output_folder": "  ~/Music/Stems  ",
            "auto_skip_silent": false,
            "silence_db": -60,
            "fission_hf_repo": "https://huggingface.co/jake/stem-fission-mlx/",
            "mlx_hf_repo": "https://huggingface.co/jake/DeFormer-MLX/",
            "download_opt_in": true
        }"#;
        let prefs = load_parsed_text(raw);
        assert_eq!(prefs.appearance, "dark");
        assert_eq!(prefs.default_model, "fission-large");
        assert_eq!(prefs.default_fission_quality, "highest");
        assert_eq!(prefs.default_overlap, 0.5);
        assert_eq!(prefs.default_format, "mp3");
        assert_eq!(prefs.default_output_folder.as_deref(), Some("~/Music/Stems"));
        assert!(!prefs.auto_skip_silent);
        assert_eq!(prefs.silence_db, -60.0);
        assert_eq!(prefs.fission_hf_repo, "jake/stem-fission-mlx");
        assert_eq!(prefs.mlx_hf_repo, "jake/DeFormer-MLX");
        assert!(prefs.download_opt_in);
        assert_eq!(prefs.model_id(), ModelId::FissionLarge);
        assert_eq!(prefs.quality_preset(), FissionQuality::Highest);
        assert_eq!(prefs.overlap_preset(), OverlapPreset::Balanced);
        assert_eq!(prefs.format_preset(), OutputFormat::Mp3);
        assert_eq!(prefs.appearance_pref(), AppearancePref::Dark);

        let bad = serde_json::json!({
            "appearance": "neon",
            "default_model": "banana",
            "default_fission_quality": "ultra",
            "default_overlap": 0.75,
            "default_format": "ogg",
            "default_output_folder": "   ",
            "silence_db": -12,
            "fission_hf_repo": "   ",
            "mlx_hf_repo": "   "
        });
        let prefs: Preferences = serde_json::from_value(bad).unwrap();
        let prefs = prefs.sanitized();
        assert_eq!(prefs, Preferences::default());

        // All five unified model ids survive sanitization.
        for model in ModelId::ALL {
            let prefs = Preferences {
                default_model: model.cli_value().into(),
                default_fission_quality: model.default_quality().cli_value().into(),
                appearance: AppearancePref::Light.cli_value().into(),
                ..Preferences::default()
            }
            .sanitized();
            assert_eq!(prefs.model_id(), model);
            assert_eq!(prefs.quality_preset(), model.default_quality());
            assert_eq!(prefs.appearance_pref(), AppearancePref::Light);
        }
        // Legacy DeFormer aliases still resolve.
        assert_eq!(
            Preferences { default_model: "deformer-s".into(), ..Preferences::default() }
                .sanitized()
                .default_model,
            "s"
        );
        assert_eq!(
            Preferences { default_model: "high-quality".into(), ..Preferences::default() }
                .sanitized()
                .default_model,
            "m"
        );
    }

    #[test]
    fn appearance_choices_sanitize_all_three_values() {
        for pref in AppearancePref::ALL {
            let prefs = Preferences {
                appearance: pref.cli_value().into(),
                ..Preferences::default()
            }
            .sanitized();
            assert_eq!(prefs.appearance_pref(), pref);
            assert_eq!(prefs.appearance, pref.cli_value());
        }
        assert_eq!(AppearancePref::from_cli_value("SYSTEM"), Some(AppearancePref::System));
        assert_eq!(AppearancePref::from_cli_value("light"), Some(AppearancePref::Light));
        assert_eq!(AppearancePref::from_cli_value("dark"), Some(AppearancePref::Dark));
        assert_eq!(AppearancePref::from_cli_value("dim"), None);
    }

    #[test]
    fn missing_and_corrupt_files_fall_back_to_defaults() {
        let base = env::temp_dir().join(format!("stemlab-prefs-test-{}", std::process::id()));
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
        let base = env::temp_dir().join(format!("stemlab-prefs-save-{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let path = preferences_path(&base);
        let prefs = Preferences {
            appearance: "dark".into(),
            default_model: "m".into(),
            default_fission_quality: "highest".into(),
            default_overlap: 0.0,
            default_format: "flac".into(),
            default_output_folder: Some("/tmp/stems".into()),
            auto_skip_silent: false,
            silence_db: -65.0,
            fission_hf_repo: "someone/stem-fission-mlx".into(),
            mlx_hf_repo: "someone/DeFormer-MLX".into(),
            download_opt_in: true,
        };
        save_to_path(&path, &prefs).unwrap();
        assert!(path.is_file());
        assert_eq!(load_from_path(&path), prefs.sanitized());
        assert_eq!(load_from_path(&path).model_id(), ModelId::DeformerM);
        assert_eq!(load_from_path(&path).overlap_preset(), OverlapPreset::Draft);
        assert_eq!(load_from_path(&path).format_preset(), OutputFormat::Flac);
        assert_eq!(load_from_path(&path).appearance_pref(), AppearancePref::Dark);
        assert_eq!(load_from_path(&path).quality_preset(), FissionQuality::Highest);
        let raw = fs::read_to_string(&path).unwrap();
        assert!(raw.ends_with('\n'));
        assert!(raw.contains("\"appearance\": \"dark\""));
        assert!(raw.contains("\"default_fission_quality\": \"highest\""));
        assert!(raw.contains("\"fission_hf_repo\": \"someone/stem-fission-mlx\""));
        assert!(raw.contains("\"mlx_hf_repo\": \"someone/DeFormer-MLX\""));
        assert!(raw.contains("\"download_opt_in\": true"));
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn migrates_legacy_deformer_studio_preferences() {
        let base = env::temp_dir().join(format!("stemlab-prefs-migrate-{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let legacy = legacy_preferences_path(&base);
        fs::create_dir_all(legacy.parent().unwrap()).unwrap();
        // Legacy v0.1.0 preferences did not have appearance / fission fields.
        fs::write(
            &legacy,
            r#"{
                "default_model": "m",
                "default_overlap": 0.5,
                "default_format": "flac",
                "auto_skip_silent": true,
                "silence_db": -60.0,
                "mlx_hf_repo": "jasperketon3/DeFormer-MLX",
                "download_opt_in": true
            }"#,
        )
        .unwrap();

        let prefs = load_preferences_for_home(&base);
        assert_eq!(prefs.default_model, "m");
        assert_eq!(prefs.default_overlap, 0.5);
        assert_eq!(prefs.default_format, "flac");
        assert_eq!(prefs.silence_db, -60.0);
        assert!(prefs.download_opt_in);
        // New v0.2.0 defaults fill missing fields.
        assert_eq!(prefs.appearance, "system");
        assert_eq!(prefs.default_fission_quality, "medium");
        assert_eq!(prefs.fission_hf_repo, "jasperketon3/stem-fission-mlx");
        // Migrated copy is persisted in the new StemLab location.
        let new_path = preferences_path(&base);
        assert!(new_path.is_file());
        assert_eq!(load_from_path(&new_path), prefs);

        // New preferences take precedence over the legacy file.
        let newer = Preferences { default_model: "fission-large".into(), ..prefs.clone() };
        save_to_path(&new_path, &newer).unwrap();
        assert_eq!(
            load_preferences_for_home(&base).model_id(),
            ModelId::FissionLarge
        );
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn first_run_opt_in_and_model_cache_logic() {
        let base = env::temp_dir().join(format!("stemlab-opt-in-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let cache = base.join("mlx");
        fs::create_dir_all(&cache).unwrap();

        let mut prefs = Preferences::default();
        assert!(!prefs.download_opt_in);
        assert!(should_show_first_run_setup(&prefs, Some(&cache)));
        assert!(!has_any_cached_mlx_model(&cache));
        assert_eq!(cached_model_count(&cache), 0);
        assert_eq!(model_download_size_label("s"), "~88 MB");
        assert_eq!(model_download_size_label("m"), "~291 MB");
        assert_eq!(model_download_size_label("fission-small"), "~1.8 GB");

        // Partial file is not a cache hit; every exact file is required.
        fs::write(cache.join("deformer_s_fp16.safetensors"), b"weights").unwrap();
        assert!(!has_any_cached_mlx_model(&cache));
        assert!(!is_model_cached_mlx(&cache, "s"));
        assert!(should_show_first_run_setup(&prefs, Some(&cache)));

        fs::write(cache.join("deformer_s.config.json"), b"{}").unwrap();
        assert!(is_model_cached_mlx(&cache, "s"));
        assert!(has_any_cached_mlx_model(&cache));
        assert_eq!(cached_model_count(&cache), 1);
        assert!(!is_model_cached_mlx(&cache, "m"));
        assert!(!should_show_first_run_setup(&prefs, Some(&cache)));

        // Explicit opt-in suppresses the first-run sheet even with an empty cache.
        prefs.download_opt_in = true;
        let empty = base.join("empty");
        fs::create_dir_all(&empty).unwrap();
        assert!(!should_show_first_run_setup(&prefs, Some(&empty)));
        assert!(should_show_first_run_setup(&Preferences::default(), Some(&empty)));
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn exact_cache_presence_for_all_five_models() {
        let base = env::temp_dir().join(format!("stemlab-cache-exact-{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let cache = base.join("mlx");
        fs::create_dir_all(&cache).unwrap();

        let expected: [(&str, &[&str]); 5] = [
            (
                "fission-small",
                &[
                    "stem_fission_v1_small_encoder.safetensors",
                    "stem_fission_v1_small_separator.safetensors",
                    "stem_fission_v1_small.config.json",
                ],
            ),
            (
                "fission-large",
                &[
                    "stem_fission_v1_large_encoder.safetensors",
                    "stem_fission_v1_large_vocals.safetensors",
                    "stem_fission_v1_large_drums.safetensors",
                    "stem_fission_v1_large_bass.safetensors",
                    "stem_fission_v1_large.config.json",
                ],
            ),
            (
                "fission-dereverb",
                &[
                    "stem_fission_dereverb_v1_large_encoder.safetensors",
                    "stem_fission_dereverb_v1_large_separator.safetensors",
                    "stem_fission_dereverb_v1_large.config.json",
                ],
            ),
            ("s", &["deformer_s_fp16.safetensors", "deformer_s.config.json"]),
            ("m", &["deformer_m_fp16.safetensors", "deformer_m.config.json"]),
        ];

        for (model, files) in expected {
            assert_eq!(model_cache_files(model), Some(files));
            assert!(!is_model_cached_mlx(&cache, model), "{model} should start uncached");
            // Missing one file (and even empty files) must not count as cached.
            for (idx, file) in files.iter().enumerate() {
                fs::write(cache.join(file), b"x").unwrap();
                if idx + 1 < files.len() {
                    assert!(!is_model_cached_mlx(&cache, model), "{model} partial {idx}");
                }
            }
            assert!(is_model_cached_mlx(&cache, model), "{model} complete");
            // Empty required file resets readiness.
            let first = cache.join(files[0]);
            fs::write(&first, b"").unwrap();
            assert!(!is_model_cached_mlx(&cache, model), "{model} empty file");
            fs::write(&first, b"x").unwrap();
        }
        assert_eq!(cached_model_count(&cache), 5);
        assert_eq!(model_cache_files("banana"), None);
        assert!(!is_model_cached_mlx(&cache, "banana"));
        // Extra unrelated .safetensors file does not make any model cached.
        let empty = base.join("empty");
        fs::create_dir_all(&empty).unwrap();
        fs::write(empty.join("stray.safetensors"), b"x").unwrap();
        assert!(!has_any_cached_mlx_model(&empty));
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn cache_helpers_size_format_and_clear() {
        let base = env::temp_dir().join(format!("stemlab-cache-test-{}", std::process::id()));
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

    #[test]
    fn app_support_paths_use_stemlab_and_new_venv_location() {
        let home = Path::new("/Users/tester");
        assert_eq!(
            app_support_dir(home),
            PathBuf::from("/Users/tester/Library/Application Support/StemLab")
        );
        assert_eq!(
            preferences_path(home),
            PathBuf::from("/Users/tester/Library/Application Support/StemLab/preferences.json")
        );
        assert_eq!(
            bundled_venv_path(home),
            PathBuf::from("/Users/tester/Library/Application Support/StemLab/venv")
        );
        assert_eq!(
            legacy_preferences_path(home),
            PathBuf::from("/Users/tester/Library/Application Support/DeFormer Studio/preferences.json")
        );
    }
}
