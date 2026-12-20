//! Pure backend helpers + MLX CLI process plumbing for the DeFormer GPUI app.
//!
//! Everything in the top half of this module is deterministic and unit-tested so the
//! UI layer in `main.rs` stays a thin renderer.

use serde::Deserialize;
use std::collections::HashSet;
use std::env;
use std::fs;
use std::io::{BufRead, BufReader};
use std::os::unix::fs::PermissionsExt;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::{self, Receiver};
use std::thread;

// ---------------------------------------------------------------------------
// Stems & presets
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StemSpec {
    pub cli_name: &'static str,
    pub label: &'static str,
    pub color: u32,
    pub core: bool,
}

/// Display order used across chips, result rows, and the `--stems` argument.
pub const STEM_SPECS: [StemSpec; 12] = [
    StemSpec { cli_name: "drums", label: "Drums", color: 0xF59E0B, core: true },
    StemSpec { cli_name: "bass", label: "Bass", color: 0xA78BFA, core: true },
    StemSpec { cli_name: "vocals", label: "Vocals", color: 0xF472B6, core: true },
    StemSpec { cli_name: "keys", label: "Keys", color: 0x38BDF8, core: true },
    StemSpec { cli_name: "piano", label: "Piano", color: 0x60A5FA, core: false },
    StemSpec { cli_name: "ac_guitar", label: "Ac. Guitar", color: 0x34D399, core: false },
    StemSpec { cli_name: "e_guitar", label: "E. Guitar", color: 0xFB923C, core: false },
    StemSpec { cli_name: "strings", label: "Strings", color: 0xC084FC, core: false },
    StemSpec { cli_name: "wind", label: "Wind", color: 0x2DD4BF, core: false },
    StemSpec { cli_name: "pitched_perc", label: "Pitched Perc", color: 0xFBBF24, core: false },
    StemSpec { cli_name: "sitar", label: "Sitar", color: 0xFB7185, core: false },
    StemSpec { cli_name: "sfx", label: "SFX", color: 0x94A3B8, core: false },
];

pub const STEM_COUNT: usize = STEM_SPECS.len();
#[allow(dead_code)]
pub const SILENCE_DB: f64 = -55.0;

pub fn stem_spec(cli_name: &str) -> Option<StemSpec> {
    STEM_SPECS.iter().copied().find(|s| s.cli_name == cli_name)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModelPreset {
    Fast,
    HighQuality,
}

impl ModelPreset {
    pub fn cli_value(self) -> &'static str {
        match self {
            ModelPreset::Fast => "s",
            ModelPreset::HighQuality => "m",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            ModelPreset::Fast => "DeFormer-S",
            ModelPreset::HighQuality => "DeFormer-M",
        }
    }

    pub fn detail(self) -> &'static str {
        match self {
            ModelPreset::Fast => "Fast · 46M",
            ModelPreset::HighQuality => "High Quality · 153M",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OverlapPreset {
    Fast,
    Balanced,
    Draft,
}

impl OverlapPreset {
    pub fn cli_value(self) -> &'static str {
        match self {
            OverlapPreset::Fast => "0.25",
            OverlapPreset::Balanced => "0.5",
            OverlapPreset::Draft => "0.0",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            OverlapPreset::Fast => "0.25",
            OverlapPreset::Balanced => "0.50",
            OverlapPreset::Draft => "0.0",
        }
    }

    pub fn detail(self) -> &'static str {
        match self {
            OverlapPreset::Fast => "Fast",
            OverlapPreset::Balanced => "Higher Quality",
            OverlapPreset::Draft => "Draft",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutputFormat {
    Wav,
    Flac,
    Mp3,
}

impl OutputFormat {
    pub fn cli_value(self) -> &'static str {
        match self {
            OutputFormat::Wav => "wav",
            OutputFormat::Flac => "flac",
            OutputFormat::Mp3 => "mp3",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            OutputFormat::Wav => "WAV",
            OutputFormat::Flac => "FLAC",
            OutputFormat::Mp3 => "MP3",
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct SeparateOptions {
    pub input: PathBuf,
    pub out_dir: PathBuf,
    pub model: ModelPreset,
    pub overlap: OverlapPreset,
    pub format: OutputFormat,
    pub stems: Vec<String>,
    pub skip_silent: bool,
    pub silence_db: f64,
    pub mlx_hf_repo: Option<String>,
}

/// Default output folder: `<input_parent>/<track_stem> - deformer stems`.
pub fn default_output_dir(input: &Path) -> PathBuf {
    let parent = input.parent().unwrap_or_else(|| Path::new(""));
    let stem = input
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "track".to_string());
    parent.join(format!("{stem} - deformer stems"))
}

/// Arguments passed to `uv` (the binary itself is resolved separately).
pub fn build_cli_args(opts: &SeparateOptions, project_root: &Path) -> Vec<String> {
    let mut args: Vec<String> = vec![
        "run".into(),
        "--project".into(),
        project_root.to_string_lossy().into_owned(),
        "deformer-stems".into(),
        "--backend".into(),
        "mlx".into(),
        "--dtype".into(),
        "fp16".into(),
        "--model".into(),
        opts.model.cli_value().into(),
        "--overlap".into(),
        opts.overlap.cli_value().into(),
        "--format".into(),
        opts.format.cli_value().into(),
        "--stems".into(),
        opts.stems.join(","),
        "--json-progress".into(),
        "-o".into(),
        opts.out_dir.to_string_lossy().into_owned(),
    ];
    if opts.skip_silent {
        args.push("--skip-silent".into());
        args.push("--silence-db".into());
        args.push(format!("{}", opts.silence_db));
    }
    if let Some(repo) = opts
        .mlx_hf_repo
        .as_deref()
        .map(str::trim)
        .filter(|repo| !repo.is_empty())
    {
        args.push("--mlx-hf-repo".into());
        args.push(repo.to_string());
    }
    args.push(opts.input.to_string_lossy().into_owned());
    args
}

/// Arguments passed to `uv` for the opt-in model download/prefetch command.
pub fn build_download_args(
    models: &[String],
    project_root: &Path,
    mlx_hf_repo: Option<&str>,
) -> Vec<String> {
    let mut args: Vec<String> = vec![
        "run".into(),
        "--project".into(),
        project_root.to_string_lossy().into_owned(),
        "deformer-stems".into(),
        "--download-only".into(),
        "--models".into(),
        models.join(","),
        "--json-progress".into(),
    ];
    if let Some(repo) = mlx_hf_repo.map(str::trim).filter(|repo| !repo.is_empty()) {
        args.push("--mlx-hf-repo".into());
        args.push(repo.to_string());
    }
    args
}

// ---------------------------------------------------------------------------
// JSON progress protocol
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum BackendEvent {
    Stage {
        stage: String,
        message: String,
    },
    Progress {
        window: usize,
        total_windows: usize,
        elapsed_s: f64,
    },
    Download {
        model: String,
        filename: String,
        bytes_downloaded: u64,
        #[serde(default)]
        bytes_total: Option<u64>,
        #[serde(default)]
        percent: Option<f64>,
        #[serde(default)]
        file_index: usize,
        #[serde(default)]
        file_count: usize,
    },
    Stem {
        name: String,
        #[serde(default)]
        path: Option<String>,
        #[serde(default)]
        rms_db: Option<f64>,
        #[serde(default)]
        peak_db: Option<f64>,
        #[serde(default)]
        skipped: bool,
    },
    Done {
        out_dir: String,
        elapsed_s: f64,
        written: usize,
        skipped: usize,
    },
    Error {
        message: String,
    },
}

/// Parse one stdout line of `--json-progress` output, ignoring blank/garbage lines.
pub fn parse_progress_line(line: &str) -> Option<BackendEvent> {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return None;
    }
    serde_json::from_str::<BackendEvent>(trimmed).ok()
}

/// Fraction in `[0, 1]` for the progress bar during separation windows.
pub fn progress_fraction(window: usize, total_windows: usize) -> f32 {
    if total_windows == 0 {
        return 0.0;
    }
    (window as f32 / total_windows as f32).clamp(0.0, 1.0)
}

/// Show a small stage-weighted baseline before the first `progress` event arrives.
pub fn staged_fraction(stage: &str, window: usize, total_windows: usize) -> f32 {
    if total_windows > 0 {
        return progress_fraction(window, total_windows).max(0.02);
    }
    match stage {
        "downloading" => 0.015,
        "converting" => 0.025,
        "loading" => 0.035,
        "decoding" => 0.045,
        "separating" => 0.055,
        "writing" => 0.98,
        "done" => 1.0,
        _ => 0.0,
    }
}

/// Estimated seconds remaining from the latest `(elapsed_s, window, total_windows)` sample.
pub fn compute_eta(elapsed_s: f64, window: usize, total_windows: usize) -> Option<f64> {
    if window == 0 || total_windows == 0 || !elapsed_s.is_finite() {
        return None;
    }
    if window >= total_windows {
        return Some(0.0);
    }
    let remaining = (elapsed_s.max(0.0) / window as f64) * (total_windows - window) as f64;
    Some(remaining)
}

/// Format seconds as `m:ss` (or `h:mm:ss` past an hour).
pub fn format_clock(seconds: f64) -> String {
    if !seconds.is_finite() || seconds <= 0.0 {
        return "0:00".to_string();
    }
    let total = seconds.floor() as u64;
    let h = total / 3600;
    let m = (total % 3600) / 60;
    let s = total % 60;
    if h > 0 {
        format!("{h}:{m:02}:{s:02}")
    } else {
        format!("{m}:{s:02}")
    }
}

/// Human-readable dBFS readout for a stem level.
pub fn format_db_level(value: Option<f64>) -> String {
    match value {
        Some(v) if v.is_finite() => format!("{v:.1} dBFS"),
        _ => "— dBFS".to_string(),
    }
}

/// Map an RMS dBFS value in `[-60, 0]` to a level-meter fraction.
pub fn level_fraction(rms_db: Option<f64>) -> f32 {
    match rms_db {
        Some(v) if v.is_finite() => (((v.clamp(-60.0, 0.0) + 60.0) / 60.0) as f32).clamp(0.04, 1.0),
        _ => 0.0,
    }
}

pub fn is_supported_audio(path: &Path) -> bool {
    matches!(
        path.extension()
            .and_then(|e| e.to_str())
            .map(|e| e.to_ascii_lowercase())
            .as_deref(),
        Some("mp3")
            | Some("wav")
            | Some("flac")
            | Some("m4a")
            | Some("aac")
            | Some("aiff")
            | Some("caf")
            | Some("ogg")
    )
}

pub fn format_audio_extensions() -> &'static str {
    "MP3 · WAV · FLAC · M4A · AAC · AIFF · CAF · OGG"
}

// ---------------------------------------------------------------------------
// Hugging Face MLX weights repo configuration
// ---------------------------------------------------------------------------

/// Environment variable passed to the Python backend to select a direct MLX
/// Hugging Face repo (defaults to `DEFAULT_MLX_HF_REPO` below).
pub const MLX_HF_REPO_ENV: &str = "DEFORMER_MLX_HF_REPO";

/// Single default hook for the uploaded MLX weights repo. Callers can still
/// override it at runtime via `DEFORMER_MLX_HF_REPO`.
pub const DEFAULT_MLX_HF_REPO: Option<&str> = Some("jasperketon3/DeFormer-MLX");

/// Resolve the effective MLX HF repo id from an explicit env value, then default.
pub fn resolve_mlx_hf_repo(
    env_value: Option<&str>,
    default_repo: Option<&str>,
) -> Option<String> {
    for candidate in [env_value, default_repo] {
        if let Some(raw) = candidate {
            let trimmed = raw.trim().trim_matches('/');
            if !trimmed.is_empty() {
                return Some(trimmed.to_string());
            }
        }
    }
    None
}

// ---------------------------------------------------------------------------
// Project root / PATH resolution
// ---------------------------------------------------------------------------

pub fn is_valid_project_root(path: &Path) -> bool {
    path.join("pyproject.toml").is_file() && path.join("src/deformer_stems/cli.py").is_file()
}

fn canonical(path: &Path) -> PathBuf {
    path.canonicalize().unwrap_or_else(|_| path.to_path_buf())
}

/// Executable regular file check (mirrors the PATH lookup used for `uv`).
pub fn is_executable_file(path: &Path) -> bool {
    match fs::metadata(path) {
        Ok(meta) => meta.is_file() && meta.permissions().mode() & 0o111 != 0,
        Err(_) => false,
    }
}

/// `Contents/Resources` directory for `.../DeFormer.app/Contents/MacOS/deformer-app`.
pub fn bundle_resources_dir(exe_path: &Path) -> Option<PathBuf> {
    let macos_dir = exe_path.parent()?;
    let contents_dir = macos_dir.parent()?;
    if contents_dir.file_name().and_then(|n| n.to_str()) != Some("Contents") {
        return None;
    }
    let resources = contents_dir.join("Resources");
    if resources.join("backend").is_dir() || resources.join("bin").is_dir() {
        Some(resources)
    } else {
        None
    }
}

/// Bundled `Contents/Resources/backend` project root inside a packaged `.app`.
pub fn bundled_backend_root(exe_path: &Path) -> Option<PathBuf> {
    let backend = bundle_resources_dir(exe_path)?.join("backend");
    if is_valid_project_root(&backend) {
        Some(canonical(&backend))
    } else {
        None
    }
}

/// Bundled `Contents/Resources/bin/uv` inside a packaged `.app`.
pub fn bundled_uv_path(exe_path: &Path) -> Option<PathBuf> {
    let uv = bundle_resources_dir(exe_path)?.join("bin").join("uv");
    if is_executable_file(&uv) {
        Some(uv)
    } else {
        None
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct BackendLaunch {
    pub root: PathBuf,
    pub uv_path: PathBuf,
    pub bundled: bool,
}

/// Resolve backend project root + `uv` binary.
///
/// Priority:
/// 1. `DEFORMER_STEMS_ROOT` env override (local checkout)
/// 2. Bundled `DeFormer.app/Contents/Resources/backend` + `Resources/bin/uv`
/// 3. Local dev checkout fallback (`cargo run` from source) + `uv` on PATH
pub fn resolve_backend_launch(
    env_override: Option<&str>,
    exe_path: &Path,
    manifest_dir: Option<&Path>,
    home: Option<&Path>,
    path_env: &str,
) -> Option<BackendLaunch> {
    if let Some(raw) = env_override {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            let candidate = PathBuf::from(trimmed);
            if is_valid_project_root(&candidate) {
                let uv_path = bundled_uv_path(exe_path)
                    .or_else(|| find_in_path("uv", path_env))?;
                return Some(BackendLaunch {
                    root: canonical(&candidate),
                    uv_path,
                    bundled: false,
                });
            }
        }
    }

    if let (Some(root), Some(uv_path)) = (bundled_backend_root(exe_path), bundled_uv_path(exe_path)) {
        return Some(BackendLaunch {
            root,
            uv_path,
            bundled: true,
        });
    }

    let root = resolve_backend_root(None, exe_path, manifest_dir, home)?;
    let uv_path = find_in_path("uv", path_env)?;
    Some(BackendLaunch {
        root,
        uv_path,
        bundled: false,
    })
}

/// Resolve the `deformer-stems` repo root.
///
/// Order:
/// 1. `DEFORMER_STEMS_ROOT` env override (when it points at a valid checkout)
/// 2. compiled default (`manifest_dir` = `<repo>/app`, so its parent is the repo)
/// 3. ancestors of the running executable (covers `app/target/release` and
///    `<repo>/dist/DeFormer.app/Contents/MacOS` when the bundle stays beside the repo)
/// 4. `~/Projects/deformer-stems` convenience fallback
pub fn resolve_backend_root(
    env_override: Option<&str>,
    exe_path: &Path,
    manifest_dir: Option<&Path>,
    home: Option<&Path>,
) -> Option<PathBuf> {
    if let Some(raw) = env_override {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            let candidate = PathBuf::from(trimmed);
            if is_valid_project_root(&candidate) {
                return Some(canonical(&candidate));
            }
        }
    }

    if let Some(manifest) = manifest_dir {
        for ancestor in manifest.ancestors() {
            if is_valid_project_root(ancestor) {
                return Some(canonical(ancestor));
            }
        }
    }

    for ancestor in exe_path.ancestors() {
        if is_valid_project_root(ancestor) {
            return Some(canonical(ancestor));
        }
    }

    if let Some(home) = home {
        let fallback = home.join("Projects/deformer-stems");
        if is_valid_project_root(&fallback) {
            return Some(canonical(&fallback));
        }
    }
    None
}

/// Build a PATH that works when launched from Finder (minimal launchd PATH).
pub fn augmented_path(existing: Option<&str>, home: Option<&Path>) -> String {
    let mut entries: Vec<String> = Vec::new();
    entries.push("/opt/homebrew/bin".to_string());
    if let Some(home) = home {
        entries.push(home.join(".local/bin").to_string_lossy().into_owned());
    }
    entries.push("/usr/local/bin".to_string());
    if let Some(home) = home {
        entries.push(home.join(".cargo/bin").to_string_lossy().into_owned());
    }
    if let Some(existing) = existing {
        for part in existing.split(':') {
            let part = part.trim();
            if !part.is_empty() {
                entries.push(part.to_string());
            }
        }
    }
    for system in ["/usr/bin", "/bin", "/usr/sbin", "/sbin"] {
        entries.push(system.to_string());
    }

    let mut seen = HashSet::new();
    let mut unique = Vec::new();
    for entry in entries {
        if seen.insert(entry.clone()) {
            unique.push(entry);
        }
    }
    unique.join(":")
}

/// Find an executable on a colon-separated PATH string.
pub fn find_in_path(program: &str, path_env: &str) -> Option<PathBuf> {
    for dir in path_env.split(':') {
        if dir.is_empty() {
            continue;
        }
        let candidate = Path::new(dir).join(program);
        if let Ok(meta) = fs::metadata(&candidate) {
            if meta.is_file() && meta.permissions().mode() & 0o111 != 0 {
                return Some(candidate);
            }
        }
    }
    None
}

// ---------------------------------------------------------------------------
// Child process management
// ---------------------------------------------------------------------------

#[derive(Debug)]
pub enum BackendMsg {
    Line(String),
    Stderr(String),
    Exited { success: bool, code: Option<i32> },
}

pub struct RunningBackend {
    pub pid: i32,
    pub rx: Receiver<BackendMsg>,
}

/// Signal a whole process group (negative pid) started with `process_group(0)`.
pub fn signal_process_group(pgid: i32, signal: i32) {
    unsafe {
        libc::kill(-pgid, signal);
    }
}

/// Spawn `uv run ... deformer-stems --json-progress` in its own process group.
///
/// stdout lines, stderr lines, and the final exit status are forwarded through one
/// channel; the exit notification is only sent after both reader threads finish so
/// no JSON event can be lost behind the exit message.
pub fn spawn_backend(
    uv_path: &Path,
    opts: &SeparateOptions,
    project_root: &Path,
    path_env: &str,
    project_env: Option<&Path>,
) -> Result<RunningBackend, String> {
    let args = build_cli_args(opts, project_root);
    spawn_uv_process(
        uv_path,
        &args,
        project_root,
        path_env,
        project_env,
        opts.mlx_hf_repo.as_deref(),
    )
}

/// Spawn `uv run --project <root> deformer-stems --download-only ... --json-progress`.
pub fn spawn_download(
    uv_path: &Path,
    models: &[String],
    project_root: &Path,
    path_env: &str,
    project_env: Option<&Path>,
    mlx_hf_repo: Option<&str>,
) -> Result<RunningBackend, String> {
    let args = build_download_args(models, project_root, mlx_hf_repo);
    spawn_uv_process(
        uv_path,
        &args,
        project_root,
        path_env,
        project_env,
        mlx_hf_repo,
    )
}

fn spawn_uv_process(
    uv_path: &Path,
    args: &[String],
    project_root: &Path,
    path_env: &str,
    project_env: Option<&Path>,
    explicit_repo: Option<&str>,
) -> Result<RunningBackend, String> {
    if let Some(project_env) = project_env {
        if let Some(parent) = project_env.parent() {
            fs::create_dir_all(parent).map_err(|err| {
                format!(
                    "Could not create app support folder {}: {err}",
                    parent.display()
                )
            })?;
        }
    }

    let mut cmd = Command::new(uv_path);
    cmd.args(args);
    cmd.current_dir(project_root);
    cmd.env("PATH", path_env);
    cmd.env("PYTHONUNBUFFERED", "1");
    cmd.env_remove("PYTHONHOME");
    if let Some(project_env) = project_env {
        // Bundled `.app` mode: keep the app bundle immutable and install the tiny
        // Python + MLX runtime into ~/Library/Application Support/DeFormer Studio/venv.
        cmd.env("UV_PROJECT_ENVIRONMENT", project_env);
        cmd.env("UV_NO_PROGRESS", "1");
        if project_root.join("uv.lock").is_file() {
            cmd.env("UV_FROZEN", "1");
        }
    }
    let stored_repo = env::var(MLX_HF_REPO_ENV).ok();
    let fallback_repo = explicit_repo
        .map(str::trim)
        .filter(|repo| !repo.is_empty())
        .or(DEFAULT_MLX_HF_REPO);
    if let Some(repo) = resolve_mlx_hf_repo(stored_repo.as_deref(), fallback_repo) {
        cmd.env(MLX_HF_REPO_ENV, repo);
    }
    cmd.stdin(Stdio::null());
    cmd.stdout(Stdio::piped());
    cmd.stderr(Stdio::piped());
    cmd.process_group(0);

    let mut child = cmd.spawn().map_err(|err| {
        format!(
            "Failed to launch {}: {err}. Install uv or set PATH to include it.",
            uv_path.display()
        )
    })?;
    let pid = child.id() as i32;

    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| "Backend stdout pipe was not created".to_string())?;
    let stderr = child
        .stderr
        .take()
        .ok_or_else(|| "Backend stderr pipe was not created".to_string())?;
    let (tx, rx) = mpsc::channel::<BackendMsg>();

    let tx_out = tx.clone();
    let out_thread = thread::spawn(move || {
        let reader = BufReader::new(stdout);
        for line in reader.lines() {
            match line {
                Ok(l) => {
                    if tx_out.send(BackendMsg::Line(l)).is_err() {
                        break;
                    }
                }
                Err(_) => break,
            }
        }
    });

    let tx_err = tx.clone();
    let err_thread = thread::spawn(move || {
        let reader = BufReader::new(stderr);
        for line in reader.lines() {
            match line {
                Ok(l) => {
                    if tx_err.send(BackendMsg::Stderr(l)).is_err() {
                        break;
                    }
                }
                Err(_) => break,
            }
        }
    });

    // Wait thread owns the Child and reports the exit only after pipes are drained.
    thread::spawn(move || {
        let status = child.wait();
        let _ = out_thread.join();
        let _ = err_thread.join();
        let (success, code) = match status {
            Ok(s) => (s.success(), s.code()),
            Err(_) => (false, None),
        };
        let _ = tx.send(BackendMsg::Exited { success, code });
    });

    Ok(RunningBackend { pid, rx })
}

/// Kill a child process and reap it (used for `afplay` auditioning).
pub fn stop_child(child: &mut Child) {
    let _ = child.kill();
    let _ = child.wait();
}

#[allow(dead_code)]
pub fn current_home() -> Option<PathBuf> {
    env::var_os("HOME").map(PathBuf::from)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_options() -> SeparateOptions {
        SeparateOptions {
            input: PathBuf::from("/music/My Track.mp3"),
            out_dir: PathBuf::from("/music/My Track - deformer stems"),
            model: ModelPreset::Fast,
            overlap: OverlapPreset::Fast,
            format: OutputFormat::Wav,
            stems: vec!["drums".into(), "bass".into(), "vocals".into(), "keys".into()],
            skip_silent: true,
            silence_db: SILENCE_DB,
            mlx_hf_repo: Some("jasperketon3/DeFormer-MLX".into()),
        }
    }

    #[test]
    fn stem_table_matches_expected_order_and_core_four() {
        let names: Vec<&str> = STEM_SPECS.iter().map(|s| s.cli_name).collect();
        assert_eq!(
            names,
            vec![
                "drums", "bass", "vocals", "keys", "piano", "ac_guitar", "e_guitar", "strings",
                "wind", "pitched_perc", "sitar", "sfx"
            ]
        );
        let core: Vec<&str> = STEM_SPECS
            .iter()
            .filter(|s| s.core)
            .map(|s| s.cli_name)
            .collect();
        assert_eq!(core, vec!["drums", "bass", "vocals", "keys"]);
        for spec in STEM_SPECS {
            assert_eq!(stem_spec(spec.cli_name), Some(spec));
        }
        assert_eq!(stem_spec("theremin"), None);
    }

    #[test]
    fn default_output_dir_uses_deformer_stems_suffix() {
        assert_eq!(
            default_output_dir(Path::new("/Music/Album/Track 01.flac")),
            PathBuf::from("/Music/Album/Track 01 - deformer stems")
        );
        assert_eq!(
            default_output_dir(Path::new("local.wav")),
            PathBuf::from("local - deformer stems")
        );
    }

    #[test]
    fn mlx_hf_repo_resolution_prefers_env_then_default() {
        assert_eq!(
            DEFAULT_MLX_HF_REPO,
            Some("jasperketon3/DeFormer-MLX")
        );
        assert_eq!(
            resolve_mlx_hf_repo(Some(" jake/DeFormer-MLX "), Some("fallback/DeFormer-MLX")),
            Some("jake/DeFormer-MLX".into())
        );
        assert_eq!(
            resolve_mlx_hf_repo(None, DEFAULT_MLX_HF_REPO),
            Some("jasperketon3/DeFormer-MLX".into())
        );
        assert_eq!(resolve_mlx_hf_repo(Some("  "), Some("/x/y/")), Some("x/y".into()));
        assert_eq!(resolve_mlx_hf_repo(None, None), None);
        assert_eq!(resolve_mlx_hf_repo(Some(""), None), None);
    }

    #[test]
    fn cli_args_use_mlx_fp16_json_progress_and_skip_silent() {
        let opts = sample_options();
        let args = build_cli_args(&opts, Path::new("/repo"));
        let expected_prefix = vec![
            "run", "--project", "/repo", "deformer-stems", "--backend", "mlx", "--dtype", "fp16",
            "--model", "s", "--overlap", "0.25", "--format", "wav", "--stems",
            "drums,bass,vocals,keys", "--json-progress", "-o",
            "/music/My Track - deformer stems", "--skip-silent", "--silence-db", "-55",
            "--mlx-hf-repo", "jasperketon3/DeFormer-MLX",
            "/music/My Track.mp3",
        ];
        assert_eq!(args, expected_prefix);
    }

    #[test]
    fn cli_args_omits_skip_silent_when_disabled_and_supports_m_flac() {
        let mut opts = sample_options();
        opts.model = ModelPreset::HighQuality;
        opts.overlap = OverlapPreset::Balanced;
        opts.format = OutputFormat::Flac;
        opts.skip_silent = false;
        opts.stems = vec!["sitar".into()];
        let args = build_cli_args(&opts, Path::new("/repo"));
        assert!(args.windows(2).any(|w| w == ["--model", "m"]));
        assert!(args.windows(2).any(|w| w == ["--overlap", "0.5"]));
        assert!(args.windows(2).any(|w| w == ["--format", "flac"]));
        assert!(args.windows(2).any(|w| w == ["--stems", "sitar"]));
        assert!(!args.iter().any(|a| a == "--skip-silent"));
        assert_eq!(args.last().map(String::as_str), Some("/music/My Track.mp3"));
    }

    #[test]
    fn download_args_request_models_repo_and_json_progress() {
        let args = build_download_args(
            &["s".into(), "m".into()],
            Path::new("/repo"),
            Some("jasperketon3/DeFormer-MLX"),
        );
        assert_eq!(
            args,
            vec![
                "run",
                "--project",
                "/repo",
                "deformer-stems",
                "--download-only",
                "--models",
                "s,m",
                "--json-progress",
                "--mlx-hf-repo",
                "jasperketon3/DeFormer-MLX",
            ]
        );
        let minimal = build_download_args(&["s".into()], Path::new("/repo"), None);
        assert!(!minimal.iter().any(|arg| arg == "--mlx-hf-repo"));
    }

    #[test]
    fn overlap_and_format_values() {
        assert_eq!(OverlapPreset::Fast.cli_value(), "0.25");
        assert_eq!(OverlapPreset::Balanced.cli_value(), "0.5");
        assert_eq!(OverlapPreset::Draft.cli_value(), "0.0");
        assert_eq!(OutputFormat::Wav.cli_value(), "wav");
        assert_eq!(OutputFormat::Flac.cli_value(), "flac");
        assert_eq!(OutputFormat::Mp3.cli_value(), "mp3");
        assert_eq!(ModelPreset::Fast.cli_value(), "s");
        assert_eq!(ModelPreset::HighQuality.cli_value(), "m");
    }

    #[test]
    fn parse_progress_line_handles_every_event_kind() {
        let stage = parse_progress_line(
            r#"{"event":"stage","stage":"converting","message":"Converting weights..."}"#,
        );
        assert_eq!(
            stage,
            Some(BackendEvent::Stage {
                stage: "converting".into(),
                message: "Converting weights...".into()
            })
        );

        let progress = parse_progress_line(
            r#"{"event":"progress","window":14,"total_windows":70,"elapsed_s":31.2}"#,
        );
        assert_eq!(
            progress,
            Some(BackendEvent::Progress {
                window: 14,
                total_windows: 70,
                elapsed_s: 31.2
            })
        );

        let stem = parse_progress_line(
            r#"{"event":"stem","name":"drums","path":"/out/drums.wav","rms_db":-12.4,"peak_db":-1.2,"skipped":false}"#,
        );
        assert_eq!(
            stem,
            Some(BackendEvent::Stem {
                name: "drums".into(),
                path: Some("/out/drums.wav".into()),
                rms_db: Some(-12.4),
                peak_db: Some(-1.2),
                skipped: false
            })
        );

        let skipped = parse_progress_line(
            r#"{"event":"stem","name":"sitar","path":null,"rms_db":null,"peak_db":null,"skipped":true}"#,
        );
        assert_eq!(
            skipped,
            Some(BackendEvent::Stem {
                name: "sitar".into(),
                path: None,
                rms_db: None,
                peak_db: None,
                skipped: true
            })
        );

        let done = parse_progress_line(
            r#"{"event":"done","out_dir":"/out","elapsed_s":88.5,"written":9,"skipped":3}"#,
        );
        assert_eq!(
            done,
            Some(BackendEvent::Done {
                out_dir: "/out".into(),
                elapsed_s: 88.5,
                written: 9,
                skipped: 3
            })
        );

        let download = parse_progress_line(
            r#"{"event":"download","model":"s","filename":"deformer_s_fp16.safetensors","bytes_downloaded":48863616,"bytes_total":92061312,"percent":53.08,"file_index":1,"file_count":2}"#,
        );
        assert_eq!(
            download,
            Some(BackendEvent::Download {
                model: "s".into(),
                filename: "deformer_s_fp16.safetensors".into(),
                bytes_downloaded: 48863616,
                bytes_total: Some(92061312),
                percent: Some(53.08),
                file_index: 1,
                file_count: 2,
            })
        );

        let err = parse_progress_line(r#"{"event":"error","message":"Cancelled"}"#);
        assert_eq!(
            err,
            Some(BackendEvent::Error {
                message: "Cancelled".into()
            })
        );
    }

    #[test]
    fn parse_progress_line_ignores_blank_garbage_and_unknown_events() {
        assert_eq!(parse_progress_line(""), None);
        assert_eq!(parse_progress_line("   "), None);
        assert_eq!(parse_progress_line("not json at all"), None);
        assert_eq!(parse_progress_line(r#"{"event":"mystery","x":1}"#), None);
        assert_eq!(parse_progress_line(r#"{"event":"progress"}"#), None);
    }

    #[test]
    fn progress_fraction_and_eta() {
        assert_eq!(progress_fraction(14, 70), 0.2);
        assert_eq!(progress_fraction(70, 70), 1.0);
        assert_eq!(progress_fraction(0, 0), 0.0);
        assert_eq!(progress_fraction(99, 70), 1.0);
        let eta = compute_eta(30.0, 10, 40).unwrap();
        assert!((eta - 90.0).abs() < 1e-9);
        assert_eq!(compute_eta(30.0, 40, 40), Some(0.0));
        assert_eq!(compute_eta(30.0, 0, 40), None);
        assert_eq!(compute_eta(30.0, 10, 0), None);
        assert_eq!(compute_eta(f64::NAN, 10, 40), None);
        assert_eq!(staged_fraction("writing", 0, 0), 0.98);
        assert_eq!(staged_fraction("done", 0, 0), 1.0);
        assert_eq!(staged_fraction("separating", 0, 0), 0.055);
        assert!(staged_fraction("separating", 14, 70) >= 0.2);
    }

    #[test]
    fn clock_formatting() {
        assert_eq!(format_clock(0.0), "0:00");
        assert_eq!(format_clock(-3.0), "0:00");
        assert_eq!(format_clock(f64::NAN), "0:00");
        assert_eq!(format_clock(5.9), "0:05");
        assert_eq!(format_clock(65.0), "1:05");
        assert_eq!(format_clock(3661.0), "1:01:01");
    }

    #[test]
    fn db_formatting_and_level_fraction() {
        assert_eq!(format_db_level(Some(-12.34)), "-12.3 dBFS");
        assert_eq!(format_db_level(None), "— dBFS");
        assert_eq!(format_db_level(Some(f64::NEG_INFINITY)), "— dBFS");
        assert_eq!(level_fraction(Some(0.0)), 1.0);
        assert_eq!(level_fraction(Some(-60.0)), 0.04);
        assert_eq!(level_fraction(None), 0.0);
        let mid = level_fraction(Some(-30.0));
        assert!((mid - 0.5).abs() < 1e-6);
    }

    #[test]
    fn supported_audio_extensions() {
        for name in [
            "a.mp3", "b.WAV", "c.flac", "d.m4a", "e.aac", "f.aiff", "g.caf", "h.ogg",
        ] {
            assert!(is_supported_audio(Path::new(name)), "{name}");
        }
        assert!(!is_supported_audio(Path::new("notes.txt")));
        assert!(!is_supported_audio(Path::new("noext")));
    }

    #[test]
    fn augmented_path_includes_homebrew_and_local_bin_without_duplicates() {
        let home = Path::new("/Users/tester");
        let path = augmented_path(Some("/usr/bin:/bin"), Some(home));
        let parts: Vec<&str> = path.split(':').collect();
        assert_eq!(parts.iter().filter(|p| **p == "/opt/homebrew/bin").count(), 1);
        assert_eq!(parts.iter().filter(|p| **p == "/usr/bin").count(), 1);
        assert!(parts.contains(&"/Users/tester/.local/bin"));
        assert!(parts.contains(&"/bin"));
        assert_eq!(parts[0], "/opt/homebrew/bin");
        assert!(!augmented_path(None, None).contains('~'));
    }

    #[test]
    fn find_in_path_finds_executable() {
        let base = env::temp_dir().join(format!("deformer-path-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let bin = base.join("bin");
        fs::create_dir_all(&bin).unwrap();
        let tool = bin.join("uv");
        fs::write(&tool, b"#!/bin/sh\n").unwrap();
        let mut perms = fs::metadata(&tool).unwrap().permissions();
        perms.set_mode(0o755);
        fs::set_permissions(&tool, perms).unwrap();

        let path_env = format!("{}:/usr/bin", bin.display());
        assert_eq!(find_in_path("uv", &path_env), Some(tool.clone()));
        assert_eq!(find_in_path("definitely-not-here", &path_env), None);
        let _ = fs::remove_dir_all(&base);
    }

    fn fake_checkout(base: &Path) -> PathBuf {
        let repo = base.join("deformer-stems");
        fs::create_dir_all(repo.join("src/deformer_stems")).unwrap();
        fs::write(repo.join("pyproject.toml"), "[project]\nname='x'\n").unwrap();
        fs::write(repo.join("src/deformer_stems/cli.py"), "# stub\n").unwrap();
        repo
    }

    #[test]
    fn resolve_root_prefers_env_override() {
        let base = env::temp_dir().join(format!("deformer-root-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let env_repo = fake_checkout(&base.join("env"));
        let manifest_repo = fake_checkout(&base.join("manifest"));
        let manifest_dir = manifest_repo.join("app");

        let resolved = resolve_backend_root(
            Some(env_repo.to_str().unwrap()),
            Path::new("/nonexistent/deformer-app"),
            Some(&manifest_dir),
            None,
        )
        .unwrap();
        assert_eq!(resolved, canonical(&env_repo));
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn resolve_root_falls_back_to_compiled_manifest_and_exe_ancestors() {
        let base = env::temp_dir().join(format!("deformer-root-test2-{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let manifest_repo = fake_checkout(&base.join("manifest"));
        let manifest_dir = manifest_repo.join("app");
        let resolved = resolve_backend_root(
            Some("/does/not/exist"),
            Path::new("/nope/deformer-app"),
            Some(&manifest_dir),
            None,
        )
        .unwrap();
        assert_eq!(resolved, canonical(&manifest_repo));

        let bundle_repo = fake_checkout(&base.join("bundle"));
        let exe = bundle_repo
            .join("dist/DeFormer.app/Contents/MacOS/deformer-app");
        let resolved = resolve_backend_root(None, &exe, None, None).unwrap();
        assert_eq!(resolved, canonical(&bundle_repo));

        assert_eq!(
            resolve_backend_root(None, Path::new("/nope/deformer-app"), None, None),
            None
        );
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn resolve_launch_prefers_env_then_bundle_then_dev() {
        let base = env::temp_dir().join(format!("deformer-launch-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);

        // Fake app bundle: DeFormer.app/Contents/{MacOS,Resources/{backend,bin}}
        let app = base.join("DeFormer.app");
        let macos = app.join("Contents/MacOS");
        let resources = app.join("Contents/Resources");
        let backend = resources.join("backend");
        fs::create_dir_all(&macos).unwrap();
        fs::create_dir_all(backend.join("src/deformer_stems")).unwrap();
        fs::create_dir_all(resources.join("bin")).unwrap();
        fs::write(backend.join("pyproject.toml"), "[project]\nname='x'\n").unwrap();
        fs::write(backend.join("src/deformer_stems/cli.py"), "# stub\n").unwrap();
        let bundled_uv = resources.join("bin/uv");
        fs::write(&bundled_uv, b"#!/bin/sh\n").unwrap();
        let mut perms = fs::metadata(&bundled_uv).unwrap().permissions();
        perms.set_mode(0o755);
        fs::set_permissions(&bundled_uv, perms).unwrap();
        let exe = macos.join("deformer-app");

        let launched = resolve_backend_launch(None, &exe, Some(Path::new("/nonexistent/app")), None, "/usr/bin:/bin").unwrap();
        assert_eq!(launched.root, canonical(&backend));
        assert_eq!(launched.uv_path, bundled_uv);
        assert!(launched.bundled);

        let env_repo = fake_checkout(&base.join("env"));
        let launched_env = resolve_backend_launch(
            Some(env_repo.to_str().unwrap()),
            &exe,
            None,
            None,
            "/usr/bin:/bin",
        )
        .unwrap();
        assert_eq!(launched_env.root, canonical(&env_repo));
        assert!(!launched_env.bundled);

        // Dev fallback: no bundle, manifest checkout present, uv resolved from PATH.
        let dev_repo = fake_checkout(&base.join("dev"));
        let dev_bin = base.join("dev-bin");
        fs::create_dir_all(&dev_bin).unwrap();
        let path_uv = write_script(&dev_bin, "uv", "#!/bin/sh\n");
        let path_env = format!("{}:/usr/bin:/bin", dev_bin.display());
        let launched_dev = resolve_backend_launch(
            None,
            Path::new("/nonexistent/deformer-app"),
            Some(&dev_repo.join("app")),
            None,
            &path_env,
        )
        .unwrap();
        assert_eq!(launched_dev.root, canonical(&dev_repo));
        assert_eq!(launched_dev.uv_path, path_uv);
        assert!(!launched_dev.bundled);

        let _ = fs::remove_dir_all(&base);
    }

    #[cfg(unix)]
    fn write_script(dir: &Path, name: &str, body: &str) -> PathBuf {
        use std::os::unix::fs::PermissionsExt;
        let path = dir.join(name);
        fs::write(&path, body).unwrap();
        let mut perms = fs::metadata(&path).unwrap().permissions();
        perms.set_mode(0o755);
        fs::set_permissions(&path, perms).unwrap();
        path
    }

    #[test]
    fn spawn_backend_streams_json_events_before_exit() {
        let base = env::temp_dir().join(format!(
            "deformer-spawn-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&base).unwrap();
        let script = write_script(
            &base,
            "fake-uv",
            r#"#!/bin/sh
echo '{"event":"stage","stage":"loading","message":"Loading cached MLX weights..."}'
echo '{"event":"progress","window":7,"total_windows":70,"elapsed_s":12.5}'
echo '{"event":"done","out_dir":"/tmp/out","elapsed_s":99.5,"written":9,"skipped":3}'
exit 0
"#,
        );

        let running = spawn_backend(&script, &sample_options(), &base, "/usr/bin:/bin", None).unwrap();
        assert!(running.pid > 0);

        let mut events = Vec::new();
        let mut stderr_lines = Vec::new();
        let mut exit_status = None;
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while std::time::Instant::now() < deadline {
            match running.rx.recv_timeout(std::time::Duration::from_millis(250)) {
                Ok(BackendMsg::Line(line)) => {
                    if let Some(ev) = parse_progress_line(&line) {
                        events.push(ev);
                    }
                }
                Ok(BackendMsg::Stderr(line)) => stderr_lines.push(line),
                Ok(BackendMsg::Exited { success, code }) => {
                    exit_status = Some((success, code));
                    break;
                }
                Err(_) => continue,
            }
        }

        assert_eq!(exit_status, Some((true, Some(0))), "stderr: {stderr_lines:?}");
        assert_eq!(events.len(), 3);
        assert!(matches!(&events[0], BackendEvent::Stage { stage, .. } if stage == "loading"));
        assert!(matches!(
            &events[1],
            BackendEvent::Progress { window: 7, total_windows: 70, .. }
        ));
        assert!(matches!(
            &events[2],
            BackendEvent::Done { written: 9, skipped: 3, .. }
        ));
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn spawn_backend_reports_nonzero_exit_and_stderr() {
        let base = env::temp_dir().join(format!(
            "deformer-spawn-fail-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&base).unwrap();
        let script = write_script(
            &base,
            "fake-uv",
            r#"#!/bin/sh
echo '{"event":"error","message":"boom"}'
echo 'backend diagnostic' >&2
exit 3
"#,
        );

        let running = spawn_backend(&script, &sample_options(), &base, "/usr/bin:/bin", None).unwrap();
        let mut lines = Vec::new();
        let mut stderr_lines = Vec::new();
        let mut exit_status = None;
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while std::time::Instant::now() < deadline {
            match running.rx.recv_timeout(std::time::Duration::from_millis(250)) {
                Ok(BackendMsg::Line(line)) => lines.push(line),
                Ok(BackendMsg::Stderr(line)) => stderr_lines.push(line),
                Ok(BackendMsg::Exited { success, code }) => {
                    exit_status = Some((success, code));
                    break;
                }
                Err(_) => continue,
            }
        }
        assert_eq!(exit_status, Some((false, Some(3))));
        assert_eq!(
            lines.iter().filter_map(|l| parse_progress_line(l)).collect::<Vec<_>>(),
            vec![BackendEvent::Error { message: "boom".into() }]
        );
        assert!(stderr_lines.iter().any(|l| l.contains("backend diagnostic")));
        let _ = fs::remove_dir_all(&base);
    }

}
