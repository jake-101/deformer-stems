mod backend;
mod preferences;

use backend::{
    augmented_path, compute_eta, default_output_dir, format_audio_extensions, format_clock,
    format_db_level, is_supported_audio, level_fraction, parse_progress_line,
    resolve_backend_launch, signal_process_group, spawn_backend, spawn_download,
    staged_fraction, stem_spec, stop_child, BackendEvent, BackendMsg, ModelPreset, OutputFormat,
    OverlapPreset, RunningBackend, SeparateOptions, StemSpec, STEM_COUNT, STEM_SPECS,
};
use gpui::{
    div, prelude::*, px, relative, rgb, rgba, size, AnyElement, App, Application, Bounds,
    ClickEvent, Context, Div, ExternalPaths, FocusHandle, FontWeight, KeyDownEvent, ParentElement,
    PathPromptOptions, Render, ScrollHandle, SharedString, StatefulInteractiveElement, Styled,
    Subscription, Task, Window, WindowBounds, WindowOptions,
};
use preferences::{
    bundled_venv_path, clear_directory, current_home, dir_size_bytes, format_bytes,
    is_model_cached_mlx, load_preferences, mlx_cache_dir, model_download_size_label,
    save_preferences, should_show_first_run_setup, Preferences, APP_NAME, APP_VERSION,
    DEFAULT_MLX_HF_REPO, SILENCE_DB_CHOICES,
};
use std::cell::RefCell;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::rc::Rc;
use std::sync::mpsc::{Receiver, TryRecvError};
use std::time::{Duration, Instant};

// ---------------------------------------------------------------------------
// Studio dark theme
// ---------------------------------------------------------------------------

const BG_ROOT: u32 = 0x0A0D11;
const BG_PANEL: u32 = 0x11161D;
const BG_WELL: u32 = 0x0D1117;
const BG_BUTTON: u32 = 0x1B2330;
const BG_BUTTON_HOVER: u32 = 0x253040;
const BORDER: u32 = 0x212A36;
const BORDER_STRONG: u32 = 0x313D4E;
const TEXT_PRIMARY: u32 = 0xF1F5F9;
const TEXT_SECONDARY: u32 = 0x9AA7B8;
const TEXT_MUTED: u32 = 0x647184;
const TEXT_FAINT: u32 = 0x445063;
const ACCENT: u32 = 0xF7B955;
const ACCENT_HOVER: u32 = 0xFFCB74;
const ACCENT_ACTIVE: u32 = 0xDDA23F;
const ACCENT_TEXT: u32 = 0x1A1305;
const TEAL: u32 = 0x2DD4BF;
const TEAL_BG: u32 = 0x11302D;
const TEAL_BORDER: u32 = 0x1F5C55;
const SUCCESS: u32 = 0x34D399;
const DANGER: u32 = 0xFB7185;
const DANGER_TEXT: u32 = 0xFECDD3;
const DANGER_BG: u32 = 0x2A171E;
const DANGER_BORDER: u32 = 0x5E2C3A;
const SEG_ACTIVE: u32 = 0x273243;
const SEG_ACTIVE_BORDER: u32 = 0x40516A;
const SEG_HOVER: u32 = 0x1E2836;

const POLL_INTERVAL_MS: u64 = 50;
const CANCEL_FORCE_KILL_AFTER: Duration = Duration::from_millis(2500);

// ---------------------------------------------------------------------------
// Process registry (shared with the app-quit hook)
// ---------------------------------------------------------------------------

#[derive(Default)]
struct Processes {
    backend_pgid: Option<i32>,
    afplay: Option<(PathBuf, Child)>,
}

impl Processes {
    fn kill_all(&mut self) {
        if let Some(pgid) = self.backend_pgid.take() {
            signal_process_group(pgid, libc::SIGTERM);
            std::thread::sleep(Duration::from_millis(80));
            signal_process_group(pgid, libc::SIGKILL);
        }
        if let Some((_, mut child)) = self.afplay.take() {
            stop_child(&mut child);
        }
    }
}

// ---------------------------------------------------------------------------
// App state
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RunPhase {
    Idle,
    Running,
    Cancelling,
    Completed,
    Failed,
    Cancelled,
}

#[derive(Clone)]
struct StemEntry {
    name: String,
    label: String,
    color: u32,
    path: Option<PathBuf>,
    rms_db: Option<f64>,
    peak_db: Option<f64>,
    skipped: bool,
}

#[derive(Clone)]
struct DoneSummary {
    out_dir: PathBuf,
    elapsed_s: f64,
    written: usize,
    skipped: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Modal {
    None,
    Preferences,
    About,
    FirstRunSetup,
}

#[derive(Clone, Debug)]
struct FirstRunDownload {
    bytes_downloaded: u64,
    bytes_total: Option<u64>,
    percent: Option<f64>,
    file_index: usize,
    file_count: usize,
    filename: Option<String>,
    message: String,
}

struct DeFormerApp {
    input_path: Option<PathBuf>,
    custom_out_dir: Option<PathBuf>,
    model: ModelPreset,
    overlap: OverlapPreset,
    format: OutputFormat,
    skip_silent: bool,
    silence_db: f64,
    mlx_hf_repo: String,
    selected: [bool; STEM_COUNT],

    modal: Modal,
    prefs: Preferences,
    draft: Preferences,
    prefs_error: Option<String>,
    cache_path: Option<PathBuf>,
    cache_bytes: u64,
    editing_hf_repo: bool,
    focus_handle: FocusHandle,
    project_env: Option<PathBuf>,

    download_active: bool,
    download_state: Option<FirstRunDownload>,
    download_error: Option<String>,
    pending_download_model: Option<ModelPreset>,

    phase: RunPhase,
    stage: String,
    stage_message: String,
    window: usize,
    total_windows: usize,
    progress_elapsed_s: f64,
    start_instant: Option<Instant>,
    cancel_instant: Option<Instant>,
    force_killed: bool,
    backend_rx: Option<Receiver<BackendMsg>>,
    stderr_tail: Vec<String>,
    results: Vec<StemEntry>,
    done_summary: Option<DoneSummary>,
    error_message: Option<String>,
    backend_error: Option<String>,

    root_path: Option<PathBuf>,
    uv_path: Option<PathBuf>,
    path_env: String,
    processes: Rc<RefCell<Processes>>,
    scroll_handle: ScrollHandle,

    _poll_task: Task<()>,
    _subscriptions: Vec<Subscription>,
}

impl DeFormerApp {
    fn new(window: &mut Window, cx: &mut Context<Self>) -> Self {
        let home = current_home();
        let exe = std::env::current_exe().unwrap_or_default();
        let env_root = std::env::var("DEFORMER_STEMS_ROOT").ok();
        let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
        let path_env = augmented_path(std::env::var("PATH").ok().as_deref(), home.as_deref());
        let launch = resolve_backend_launch(
            env_root.as_deref(),
            &exe,
            Some(manifest_dir),
            home.as_deref(),
            &path_env,
        );
        let (root_path, uv_path, is_bundled) = match launch {
            Some(launch) => (Some(launch.root), Some(launch.uv_path), launch.bundled),
            None => (None, None, false),
        };
        let project_env = if is_bundled {
            home.as_deref().map(bundled_venv_path)
        } else {
            None
        };
        let prefs = load_preferences();
        let cache_path = mlx_cache_dir();
        let cache_bytes = cache_path
            .as_deref()
            .map(dir_size_bytes)
            .unwrap_or(0);
        let first_run_modal = if should_show_first_run_setup(&prefs, cache_path.as_deref()) {
            Modal::FirstRunSetup
        } else {
            Modal::None
        };
        let focus_handle = cx.focus_handle();
        if first_run_modal != Modal::None {
            window.focus(&focus_handle);
        }

        let processes = Rc::new(RefCell::new(Processes::default()));

        let quit_registry = processes.clone();
        let quit_sub = cx.on_app_quit(move |_, _| {
            let registry = quit_registry.clone();
            async move {
                registry.borrow_mut().kill_all();
            }
        });

        let poll_task = cx.spawn_in(window, async move |this, cx| loop {
            cx.background_executor().timer(Duration::from_millis(POLL_INTERVAL_MS)).await;
            let result = this.update(cx, |this, cx| {
                let changed = this.tick();
                if changed || this.needs_animation() {
                    cx.notify();
                }
            });
            if result.is_err() {
                break;
            }
        });

        Self {
            input_path: None,
            custom_out_dir: None,
            model: prefs.model_preset(),
            overlap: prefs.overlap_preset(),
            format: prefs.format_preset(),
            skip_silent: prefs.auto_skip_silent,
            silence_db: prefs.silence_db,
            mlx_hf_repo: prefs.mlx_hf_repo.clone(),
            selected: [true; STEM_COUNT],
            modal: first_run_modal,
            draft: prefs.clone(),
            prefs_error: None,
            cache_path,
            cache_bytes,
            editing_hf_repo: false,
            focus_handle,
            project_env,
            download_active: false,
            download_state: None,
            download_error: None,
            pending_download_model: None,
            prefs,
            phase: RunPhase::Idle,
            stage: "ready".into(),
            stage_message: "Choose a track to begin.".into(),
            window: 0,
            total_windows: 0,
            progress_elapsed_s: 0.0,
            start_instant: None,
            cancel_instant: None,
            force_killed: false,
            backend_rx: None,
            stderr_tail: Vec::new(),
            results: Vec::new(),
            done_summary: None,
            error_message: None,
            backend_error: None,
            root_path,
            uv_path,
            path_env,
            processes,
            scroll_handle: ScrollHandle::new(),
            _poll_task: poll_task,
            _subscriptions: vec![quit_sub],
        }
    }

    fn is_busy(&self) -> bool {
        matches!(self.phase, RunPhase::Running | RunPhase::Cancelling)
    }

    fn needs_animation(&self) -> bool {
        self.is_busy() || self.download_active || self.processes.borrow().afplay.is_some()
    }

    fn is_model_cached(&self, model: ModelPreset) -> bool {
        let Some(dir) = mlx_cache_dir() else {
            return false;
        };
        is_model_cached_mlx(&dir, model.cli_value())
    }

    fn effective_out_dir(&self) -> Option<PathBuf> {
        let input = self.input_path.as_ref()?;
        if let Some(custom) = &self.custom_out_dir {
            return Some(custom.clone());
        }
        if let Some(folder) = &self.prefs.default_output_folder {
            return Some(expand_tilde(folder));
        }
        Some(default_output_dir(input))
    }

    fn selected_stems(&self) -> Vec<String> {
        STEM_SPECS
            .iter()
            .enumerate()
            .filter(|(i, _)| self.selected[*i])
            .map(|(_, s)| s.cli_name.to_string())
            .collect()
    }

    // -- Event polling ----------------------------------------------------

    fn tick(&mut self) -> bool {
        let mut changed = false;
        let mut keep_receiver = true;

        if let Some(rx) = self.backend_rx.take() {
            let mut batch = Vec::new();
            let mut disconnected = false;
            for _ in 0..512 {
                match rx.try_recv() {
                    Ok(msg) => batch.push(msg),
                    Err(TryRecvError::Empty) => break,
                    Err(TryRecvError::Disconnected) => {
                        disconnected = true;
                        break;
                    }
                }
            }

            for msg in batch {
                match msg {
                    BackendMsg::Line(line) => {
                        if let Some(event) = parse_progress_line(&line) {
                            if self.apply_event(event) {
                                changed = true;
                            }
                        }
                    }
                    BackendMsg::Stderr(line) => {
                        let trimmed = line.trim();
                        if !trimmed.is_empty() {
                            self.stderr_tail.push(trimmed.to_string());
                            if self.stderr_tail.len() > 12 {
                                self.stderr_tail.remove(0);
                            }
                        }
                    }
                    BackendMsg::Exited { success, code } => {
                        keep_receiver = false;
                        self.processes.borrow_mut().backend_pgid = None;
                        self.on_backend_exit(success, code);
                        changed = true;
                    }
                }
            }

            if disconnected && keep_receiver {
                keep_receiver = false;
                if self.is_busy() || self.download_active {
                    self.on_backend_exit(false, None);
                    changed = true;
                }
            }
            if keep_receiver {
                self.backend_rx = Some(rx);
            }
        }

        if self.phase == RunPhase::Cancelling && !self.force_killed {
            if let Some(started) = self.cancel_instant {
                if started.elapsed() >= CANCEL_FORCE_KILL_AFTER {
                    self.force_killed = true;
                    if let Some(pgid) = self.processes.borrow().backend_pgid {
                        signal_process_group(pgid, libc::SIGKILL);
                    }
                    changed = true;
                }
            }
        }

        let afplay_finished = {
            let mut registry = self.processes.borrow_mut();
            match registry.afplay.as_mut() {
                Some((_, child)) => match child.try_wait() {
                    Ok(Some(_)) => {
                        registry.afplay = None;
                        true
                    }
                    _ => false,
                },
                None => false,
            }
        };
        if afplay_finished {
            changed = true;
        }

        changed
    }

    fn apply_event(&mut self, event: BackendEvent) -> bool {
        if self.download_active {
            match event {
                BackendEvent::Stage { stage: _, message } => {
                    if let Some(state) = &mut self.download_state {
                        state.message = message;
                    }
                }
                BackendEvent::Download {
                    model,
                    filename,
                    bytes_downloaded,
                    bytes_total,
                    percent,
                    file_index,
                    file_count,
                } => {
                    if let Some(state) = &mut self.download_state {
                        state.bytes_downloaded = bytes_downloaded;
                        state.bytes_total = bytes_total;
                        state.percent = percent;
                        state.file_index = file_index;
                        state.file_count = file_count;
                        state.filename = Some(filename.clone());
                        state.message = match percent {
                            Some(pct) => format!(
                                "Downloading DeFormer-{} · {filename} — {pct:.0}%",
                                model.to_uppercase()
                            ),
                            None => format!("Downloading DeFormer-{} · {filename}...", model.to_uppercase()),
                        };
                    }
                }
                BackendEvent::Error { message } => {
                    self.download_error = Some(message.clone());
                    self.backend_error = Some(message);
                }
                _ => {}
            }
            return true;
        }
        match event {
            BackendEvent::Stage { stage, message } => {
                if self.phase == RunPhase::Running {
                    self.stage = stage;
                    self.stage_message = message;
                }
            }
            BackendEvent::Progress {
                window,
                total_windows,
                elapsed_s,
            } => {
                self.window = window;
                self.total_windows = total_windows;
                self.progress_elapsed_s = elapsed_s;
            }
            BackendEvent::Stem {
                name,
                path,
                rms_db,
                peak_db,
                skipped,
            } => {
                let (label, color) = match stem_spec(&name) {
                    Some(spec) => (spec.label.to_string(), spec.color),
                    None => (name.clone(), TEXT_SECONDARY),
                };
                self.results.push(StemEntry {
                    name,
                    label,
                    color,
                    path: path.map(PathBuf::from),
                    rms_db,
                    peak_db,
                    skipped,
                });
            }
            BackendEvent::Done {
                out_dir,
                elapsed_s,
                written,
                skipped,
            } => {
                self.done_summary = Some(DoneSummary {
                    out_dir: PathBuf::from(out_dir),
                    elapsed_s,
                    written,
                    skipped,
                });
            }
            BackendEvent::Download { .. } => {}
            BackendEvent::Error { message } => {
                self.backend_error = Some(message);
            }
        }
        true
    }

    fn on_backend_exit(&mut self, success: bool, code: Option<i32>) {
        if self.download_active {
            self.finish_download(success, code);
            return;
        }
        match self.phase {
            RunPhase::Cancelling => {
                self.phase = RunPhase::Cancelled;
                self.stage = "cancelled".into();
                self.stage_message = "Cancelled".into();
            }
            RunPhase::Running => {
                if self.cancel_instant.is_some() {
                    self.phase = RunPhase::Cancelled;
                    self.stage = "cancelled".into();
                    self.stage_message = "Cancelled".into();
                } else if success {
                    if let Some((written, skipped)) = self
                        .done_summary
                        .as_ref()
                        .map(|summary| (summary.written, summary.skipped))
                    {
                        self.phase = RunPhase::Completed;
                        self.stage = "done".into();
                        self.stage_message = format!(
                            "{written} stems written, {skipped} silent skipped"
                        );
                        self.scroll_handle.scroll_to_bottom();
                    } else {
                        self.phase = RunPhase::Failed;
                        self.error_message =
                            Some("The MLX backend exited without finishing a separation.".into());
                    }
                } else {
                    self.phase = RunPhase::Failed;
                    self.error_message = Some(self.failure_message(code));
                }
            }
            _ => {}
        }
    }

    fn failure_message(&self, code: Option<i32>) -> String {
        if let Some(message) = &self.backend_error {
            let trimmed = message.trim();
            if !trimmed.is_empty() && !trimmed.eq_ignore_ascii_case("cancelled") {
                return trimmed.to_string();
            }
        }
        if let Some(last) = self
            .stderr_tail
            .iter()
            .rev()
            .find(|line| !line.trim().is_empty())
        {
            return last.clone();
        }
        match code {
            Some(c) => format!("MLX backend exited unexpectedly (exit code {c})."),
            None => "MLX backend was terminated by a signal.".into(),
        }
    }

    fn finish_download(&mut self, success: bool, code: Option<i32>) {
        self.download_active = false;
        self.processes.borrow_mut().backend_pgid = None;
        if success && self.download_error.is_none() {
            self.prefs.download_opt_in = true;
            let save_err = save_preferences(&self.prefs).err();
            self.modal = Modal::None;
            self.download_state = None;
            self.download_error = None;
            self.backend_error = None;
            self.done_summary = None;
            self.error_message = None;
            self.refresh_cache_info();
            self.stage = "ready".into();
            self.stage_message = "Model weights ready — drop a track to begin.".into();
            if let Some(err) = save_err {
                self.error_message = Some(format!(
                    "Weights downloaded, but preferences could not be saved: {err}"
                ));
            }
        } else {
            let message = self
                .download_error
                .clone()
                .unwrap_or_else(|| self.failure_message(code));
            self.download_error = Some(message);
            self.download_state = None;
            self.backend_error = None;
        }
    }

    // -- Actions ----------------------------------------------------------

    fn set_input(&mut self, path: PathBuf) {
        if self.is_busy() {
            return;
        }
        if !path.is_file() {
            self.error_message = Some(format!("File not found: {}", path.display()));
            return;
        }
        if !is_supported_audio(&path) {
            let name = path
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_else(|| path.display().to_string());
            self.error_message = Some(format!(
                "Unsupported audio file “{name}”. Choose {}.",
                format_audio_extensions()
            ));
            return;
        }
        self.stop_playback();
        self.input_path = Some(path);
        self.custom_out_dir = None;
        self.results.clear();
        self.done_summary = None;
        self.error_message = None;
        self.backend_error = None;
        self.stderr_tail.clear();
        self.phase = RunPhase::Idle;
        self.stage = "ready".into();
        self.stage_message = "Ready — press Separate to run MLX on-device.".into();
        self.window = 0;
        self.total_windows = 0;
        self.progress_elapsed_s = 0.0;
        self.start_instant = None;
        self.cancel_instant = None;
        self.force_killed = false;
        self.pending_download_model = None;
    }

    fn handle_drop(&mut self, paths: &ExternalPaths) {
        if self.is_busy() {
            return;
        }
        let dropped: Vec<PathBuf> = paths.paths().to_vec();
        if dropped.is_empty() {
            return;
        }
        for path in dropped {
            if path.is_dir() {
                continue;
            }
            self.set_input(path);
            break;
        }
    }

    fn choose_input(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.is_busy() {
            return;
        }
        let rx = cx.prompt_for_paths(PathPromptOptions {
            files: true,
            directories: false,
            multiple: false,
            prompt: Some(SharedString::from("Choose Audio Track")),
        });
        cx.spawn_in(window, async move |this, cx| {
            if let Ok(Ok(Some(paths))) = rx.await {
                if let Some(path) = paths.into_iter().next() {
                    let _ = this.update(cx, |this, cx| {
                        this.set_input(path);
                        cx.notify();
                    });
                }
            }
        })
        .detach();
    }

    fn choose_output_dir(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.is_busy() {
            return;
        }
        let rx = cx.prompt_for_paths(PathPromptOptions {
            files: false,
            directories: true,
            multiple: false,
            prompt: Some(SharedString::from("Choose Output Folder")),
        });
        cx.spawn_in(window, async move |this, cx| {
            if let Ok(Ok(Some(paths))) = rx.await {
                if let Some(dir) = paths.into_iter().next() {
                    let _ = this.update(cx, |this, cx| {
                        if !this.is_busy() {
                            this.custom_out_dir = Some(dir);
                            this.error_message = None;
                            cx.notify();
                        }
                    });
                }
            }
        })
        .detach();
    }

    fn reset_output_dir(&mut self, cx: &mut Context<Self>) {
        if self.is_busy() {
            return;
        }
        self.custom_out_dir = None;
        cx.notify();
    }

    fn start_run(&mut self, cx: &mut Context<Self>) {
        self.start_run_impl(cx, false);
    }

    fn confirm_download_and_separate(&mut self, cx: &mut Context<Self>) {
        if let Some(model) = self.pending_download_model.take() {
            self.model = model;
        }
        self.start_run_impl(cx, true);
    }

    fn cancel_pending_download(&mut self, cx: &mut Context<Self>) {
        self.pending_download_model = None;
        cx.notify();
    }

    fn start_run_impl(&mut self, cx: &mut Context<Self>, allow_download: bool) {
        if self.is_busy() {
            return;
        }
        let Some(input) = self.input_path.clone() else {
            self.error_message = Some("Choose an audio file first.".into());
            cx.notify();
            return;
        };
        let stems = self.selected_stems();
        if stems.is_empty() {
            self.error_message = Some("Select at least one stem to separate.".into());
            cx.notify();
            return;
        }

        if !allow_download && !self.is_model_cached(self.model) {
            self.pending_download_model = Some(self.model);
            self.error_message = None;
            cx.notify();
            return;
        }
        if allow_download {
            self.prefs.download_opt_in = true;
            let _ = save_preferences(&self.prefs);
            self.pending_download_model = None;
        } else {
            self.pending_download_model = None;
        }

        self.stop_playback();
        self.results.clear();
        self.done_summary = None;
        self.error_message = None;
        self.backend_error = None;
        self.stderr_tail.clear();
        self.window = 0;
        self.total_windows = 0;
        self.progress_elapsed_s = 0.0;
        self.start_instant = Some(Instant::now());
        self.cancel_instant = None;
        self.force_killed = false;
        self.stage = "starting".into();
        self.stage_message = "Launching Apple MLX backend…".into();
        let first_run_setup = self
            .project_env
            .as_ref()
            .map(|venv| !venv.exists())
            .unwrap_or(false);
        if first_run_setup {
            self.stage = "preparing".into();
            self.stage_message = "Preparing Apple MLX runtime (first run only)...".into();
        }

        let Some(root) = self.root_path.clone() else {
            self.phase = RunPhase::Failed;
            self.error_message = Some(
                "Could not locate the deformer-stems repository. Set DEFORMER_STEMS_ROOT to the checkout path and relaunch."
                    .into(),
            );
            cx.notify();
            return;
        };
        let Some(uv) = self.uv_path.clone() else {
            self.phase = RunPhase::Failed;
            self.error_message = Some(
                "Could not find `uv` on PATH. Install uv (https://docs.astral.sh/uv/) or add it to /opt/homebrew/bin."
                    .into(),
            );
            cx.notify();
            return;
        };

        let out_dir = self
            .effective_out_dir()
            .unwrap_or_else(|| default_output_dir(&input));
        let opts = SeparateOptions {
            input,
            out_dir,
            model: self.model,
            overlap: self.overlap,
            format: self.format,
            stems,
            skip_silent: self.skip_silent,
            silence_db: self.silence_db,
            mlx_hf_repo: Some(self.mlx_hf_repo.clone()),
        };

        match spawn_backend(
            &uv,
            &opts,
            &root,
            &self.path_env,
            self.project_env.as_deref(),
        ) {
            Ok(RunningBackend { pid, rx }) => {
                self.processes.borrow_mut().backend_pgid = Some(pid);
                self.backend_rx = Some(rx);
                self.phase = RunPhase::Running;
            }
            Err(message) => {
                self.phase = RunPhase::Failed;
                self.error_message = Some(message);
            }
        }
        cx.notify();
    }

    fn cancel_run(&mut self, cx: &mut Context<Self>) {
        match self.phase {
            RunPhase::Running => {
                self.phase = RunPhase::Cancelling;
                self.cancel_instant = Some(Instant::now());
                self.stage = "cancelling".into();
                self.stage_message = "Stopping the MLX process…".into();
                if let Some(pgid) = self.processes.borrow().backend_pgid {
                    signal_process_group(pgid, libc::SIGTERM);
                }
            }
            RunPhase::Cancelling => {
                if !self.force_killed {
                    self.force_killed = true;
                    if let Some(pgid) = self.processes.borrow().backend_pgid {
                        signal_process_group(pgid, libc::SIGKILL);
                    }
                }
            }
            _ => {}
        }
        cx.notify();
    }

    fn toggle_play(&mut self, index: usize) {
        let Some(entry) = self.results.get(index).cloned() else {
            return;
        };
        if entry.skipped {
            return;
        }
        let Some(path) = entry.path else {
            return;
        };
        let already_playing = self.is_path_playing(&path);
        self.stop_playback();
        if already_playing {
            return;
        }
        match Command::new("afplay")
            .arg(&path)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
        {
            Ok(child) => {
                self.processes.borrow_mut().afplay = Some((path, child));
                self.error_message = None;
            }
            Err(err) => {
                self.error_message = Some(format!("Could not start afplay: {err}"));
            }
        }
    }

    fn is_path_playing(&self, path: &Path) -> bool {
        matches!(self.processes.borrow().afplay.as_ref(), Some((p, _)) if p == path)
    }

    fn stop_playback(&mut self) {
        if let Some((_, mut child)) = self.processes.borrow_mut().afplay.take() {
            stop_child(&mut child);
        }
    }

    fn reveal_path(&mut self, path: &Path) {
        match Command::new("open")
            .arg("-R")
            .arg(path)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
        {
            Ok(mut child) => {
                std::thread::spawn(move || {
                    let _ = child.wait();
                });
            }
            Err(err) => self.error_message = Some(format!("Could not reveal in Finder: {err}")),
        }
    }

    fn open_folder(&mut self, dir: &Path) {
        if !dir.exists() {
            self.error_message = Some(format!("Folder does not exist yet: {}", dir.display()));
            return;
        }
        match Command::new("open")
            .arg(dir)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
        {
            Ok(mut child) => {
                std::thread::spawn(move || {
                    let _ = child.wait();
                });
            }
            Err(err) => self.error_message = Some(format!("Could not open folder: {err}")),
        }
    }

    fn open_url(&mut self, url: &str) {
        match Command::new("open")
            .arg(url)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
        {
            Ok(mut child) => {
                std::thread::spawn(move || {
                    let _ = child.wait();
                });
            }
            Err(err) => self.error_message = Some(format!("Could not open link: {err}")),
        }
    }

    // -- Preferences / About modal ---------------------------------------

    fn refresh_cache_info(&mut self) {
        self.cache_path = mlx_cache_dir();
        self.cache_bytes = self
            .cache_path
            .as_deref()
            .map(dir_size_bytes)
            .unwrap_or(0);
    }

    fn skip_first_run(&mut self, cx: &mut Context<Self>) {
        self.modal = Modal::None;
        self.download_error = None;
        self.stage = "ready".into();
        self.stage_message =
            "Ready — choose a track when you are set. No model weights were downloaded.".into();
        cx.notify();
    }

    fn start_first_run_download(&mut self, models: Vec<String>, cx: &mut Context<Self>) {
        if self.is_busy() || self.download_active {
            return;
        }
        let Some(root) = self.root_path.clone() else {
            self.download_error = Some(
                "Could not locate the deformer-stems backend. Set DEFORMER_STEMS_ROOT and relaunch."
                    .into(),
            );
            cx.notify();
            return;
        };
        let Some(uv) = self.uv_path.clone() else {
            self.download_error =
                Some("Could not find uv for the bundled MLX backend.".into());
            cx.notify();
            return;
        };
        let labels = models
            .iter()
            .map(|model| format!("DeFormer-{}", model.to_uppercase()))
            .collect::<Vec<_>>()
            .join(" + ");
        self.download_error = None;
        self.backend_error = None;
        self.stderr_tail.clear();
        self.done_summary = None;
        self.error_message = None;
        self.download_state = Some(FirstRunDownload {
            bytes_downloaded: 0,
            bytes_total: None,
            percent: None,
            file_index: 0,
            file_count: 0,
            filename: None,
            message: format!(
                "Preparing to download {labels} from {}...",
                self.mlx_hf_repo
            ),
        });
        self.download_active = true;
        match spawn_download(
            &uv,
            &models,
            &root,
            &self.path_env,
            self.project_env.as_deref(),
            Some(&self.mlx_hf_repo),
        ) {
            Ok(RunningBackend { pid, rx }) => {
                self.processes.borrow_mut().backend_pgid = Some(pid);
                self.backend_rx = Some(rx);
            }
            Err(message) => {
                self.download_active = false;
                self.download_state = None;
                self.download_error = Some(message);
            }
        }
        cx.notify();
    }

    fn open_preferences(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.is_busy() || self.download_active {
            return;
        }
        self.draft = self.prefs.clone();
        self.prefs_error = None;
        self.editing_hf_repo = false;
        self.refresh_cache_info();
        self.modal = Modal::Preferences;
        window.focus(&self.focus_handle);
        cx.notify();
    }

    fn open_about(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.download_active {
            return;
        }
        self.editing_hf_repo = false;
        self.modal = Modal::About;
        window.focus(&self.focus_handle);
        cx.notify();
    }

    fn close_modal(&mut self, cx: &mut Context<Self>) {
        self.modal = Modal::None;
        self.editing_hf_repo = false;
        self.prefs_error = None;
        cx.notify();
    }

    fn handle_key_down(&mut self, event: &KeyDownEvent, cx: &mut Context<Self>) {
        if self.modal == Modal::None {
            return;
        }
        let key = event.keystroke.key.as_str();
        if key == "escape" {
            if self.modal == Modal::FirstRunSetup {
                if !self.download_active {
                    self.modal = Modal::None;
                    self.download_error = None;
                    cx.notify();
                }
                return;
            }
            self.modal = Modal::None;
            self.editing_hf_repo = false;
            self.prefs_error = None;
            cx.notify();
            return;
        }
        if self.modal != Modal::Preferences || !self.editing_hf_repo {
            return;
        }
        match key {
            "backspace" => {
                self.draft.mlx_hf_repo.pop();
                cx.notify();
                return;
            }
            "enter" | "return" | "tab" => {
                self.editing_hf_repo = false;
                cx.notify();
                return;
            }
            _ => {}
        }
        if event.keystroke.modifiers.control
            || event.keystroke.modifiers.platform
            || event.keystroke.modifiers.alt
        {
            return;
        }
        if let Some(ch) = event.keystroke.key_char.as_deref() {
            if !ch.is_empty()
                && ch.chars().all(|c| !c.is_control())
                && self.draft.mlx_hf_repo.len() < 160
            {
                self.draft.mlx_hf_repo.push_str(ch);
                cx.notify();
            }
        }
    }

    fn choose_default_output_folder(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let rx = cx.prompt_for_paths(PathPromptOptions {
            files: false,
            directories: true,
            multiple: false,
            prompt: Some(SharedString::from("Choose Default Output Folder")),
        });
        cx.spawn_in(window, async move |this, cx| {
            if let Ok(Ok(Some(paths))) = rx.await {
                if let Some(dir) = paths.into_iter().next() {
                    let _ = this.update(cx, |this, cx| {
                        this.draft.default_output_folder =
                            Some(dir.to_string_lossy().into_owned());
                        cx.notify();
                    });
                }
            }
        })
        .detach();
    }

    fn open_cache_folder(&mut self, cx: &mut Context<Self>) {
        let Some(path) = self.cache_path.clone() else {
            self.prefs_error = Some("Could not determine the model cache folder.".into());
            cx.notify();
            return;
        };
        if !path.exists() {
            if let Err(err) = fs::create_dir_all(&path) {
                self.prefs_error =
                    Some(format!("Could not create {}: {err}", path.display()));
                cx.notify();
                return;
            }
        }
        self.open_folder(&path);
        cx.notify();
    }

    fn clear_model_cache(&mut self, cx: &mut Context<Self>) {
        if self.is_busy() {
            return;
        }
        let Some(path) = self.cache_path.clone() else {
            return;
        };
        match clear_directory(&path) {
            Ok(_) => {
                self.prefs_error = None;
                self.refresh_cache_info();
            }
            Err(err) => self.prefs_error = Some(err),
        }
        cx.notify();
    }

    fn apply_preferences(&mut self) {
        self.model = self.prefs.model_preset();
        self.overlap = self.prefs.overlap_preset();
        self.format = self.prefs.format_preset();
        self.skip_silent = self.prefs.auto_skip_silent;
        self.silence_db = self.prefs.silence_db;
        self.mlx_hf_repo = self.prefs.mlx_hf_repo.clone();
        self.custom_out_dir = None;
    }

    fn save_prefs_draft(&mut self, cx: &mut Context<Self>) {
        let next = self.draft.clone().sanitized();
        match save_preferences(&next) {
            Ok(_) => {
                self.prefs = next;
                self.apply_preferences();
                self.draft = self.prefs.clone();
                self.modal = Modal::None;
                self.editing_hf_repo = false;
                self.prefs_error = None;
                self.error_message = None;
            }
            Err(err) => {
                self.prefs_error = Some(err);
            }
        }
        cx.notify();
    }
}

impl gpui::Focusable for DeFormerApp {
    fn focus_handle(&self, _cx: &App) -> FocusHandle {
        self.focus_handle.clone()
    }
}

// ---------------------------------------------------------------------------
// Small UI helpers
// ---------------------------------------------------------------------------

fn card() -> Div {
    div()
        .w_full()
        .flex()
        .flex_col()
        .bg(rgb(BG_PANEL))
        .border_1()
        .border_color(rgb(BORDER))
        .rounded(px(14.))
}

fn divider() -> Div {
    div().w_full().h(px(1.)).bg(rgb(BORDER))
}

fn preferences_file_path() -> PathBuf {
    match current_home() {
        Some(home) => preferences::preferences_path(&home),
        None => PathBuf::from("preferences.json"),
    }
}

fn expand_tilde(raw: &str) -> PathBuf {
    if raw == "~" {
        return current_home().unwrap_or_else(|| PathBuf::from(raw));
    }
    if let Some(rest) = raw.strip_prefix("~/") {
        if let Some(home) = current_home() {
            return home.join(rest);
        }
    }
    PathBuf::from(raw)
}

fn pretty_path(path: &Path) -> String {
    if let Some(home) = std::env::var_os("HOME") {
        let home = PathBuf::from(home);
        if let Ok(rest) = path.strip_prefix(&home) {
            let rest_display = rest.display().to_string();
            if rest_display.is_empty() {
                return "~".to_string();
            }
            return format!("~/{rest_display}");
        }
    }
    path.display().to_string()
}

fn logo_mark(size_px: f32) -> Div {
    let bars = [0.36_f32, 0.74, 0.52, 0.92, 0.44];
    div()
        .size(px(size_px))
        .rounded(px(size_px * 0.28))
        .bg(rgb(ACCENT))
        .flex()
        .flex_row()
        .items_center()
        .justify_center()
        .gap(px(2.))
        .children(bars.into_iter().map(move |frac| {
            div()
                .w(px(2.5))
                .h(px(size_px * frac * 0.52))
                .rounded(px(2.))
                .bg(rgb(ACCENT_TEXT))
        }))
}

fn waveform_icon(width: f32, height: f32, color: u32) -> Div {
    let bars = [0.32_f32, 0.82, 0.52, 1.0, 0.62, 0.88, 0.38];
    let bar_w = (width / (bars.len() as f32 * 1.75)).clamp(2.0, 3.0);
    div()
        .flex()
        .flex_row()
        .items_center()
        .justify_center()
        .gap(px((bar_w * 0.7).max(1.5)))
        .children(bars.into_iter().map(move |frac| {
            div()
                .w(px(bar_w))
                .h(px(height * frac))
                .rounded(px(bar_w))
                .bg(rgb(color))
        }))
}

fn segment_button(
    id: (&'static str, usize),
    active: bool,
    title: impl Into<SharedString>,
    subtitle: Option<&'static str>,
    width: Option<f32>,
    on_click: impl Fn(&ClickEvent, &mut Window, &mut App) + 'static,
) -> impl IntoElement {
    let title: SharedString = title.into();
    div()
        .id(id)
        .flex()
        .flex_col()
        .items_start()
        .justify_center()
        .gap(px(1.))
        .when_some(width, |el, w| el.w(px(w)).px(px(10.)))
        .when(width.is_none(), |el| el.px(px(14.)))
        .py(px(6.))
        .rounded(px(8.))
        .border_1()
        .when(active, |el| {
            el.bg(rgb(SEG_ACTIVE)).border_color(rgb(SEG_ACTIVE_BORDER))
        })
        .when(!active, |el| el.bg(rgb(BG_WELL)).border_color(rgb(BG_WELL)))
        .cursor_pointer()
        .hover(|s| s.bg(rgb(SEG_HOVER)).border_color(rgb(BORDER_STRONG)))
        .on_click(on_click)
        .child(
            div()
                .text_size(px(12.))
                .font_weight(if active {
                    FontWeight::SEMIBOLD
                } else {
                    FontWeight::MEDIUM
                })
                .text_color(rgb(if active { TEXT_PRIMARY } else { TEXT_SECONDARY }))
                .child(title),
        )
        .when_some(subtitle, |el, sub| {
            el.child(
                div()
                    .text_size(px(9.5))
                    .font_weight(FontWeight::MEDIUM)
                    .text_color(rgb(if active { ACCENT } else { TEXT_MUTED }))
                    .child(sub),
            )
        })
}

fn toggle_switch(
    id: (&'static str, usize),
    on: bool,
    on_click: impl Fn(&ClickEvent, &mut Window, &mut App) + 'static,
) -> impl IntoElement {
    div()
        .id(id)
        .w(px(38.))
        .h(px(22.))
        .px(px(3.))
        .rounded_full()
        .flex()
        .flex_row()
        .items_center()
        .when(on, |el| el.bg(rgb(ACCENT)).justify_end())
        .when(!on, |el| el.bg(rgb(0x2A3444)).justify_start())
        .cursor_pointer()
        .on_click(on_click)
        .child(
            div()
                .size(px(16.))
                .rounded_full()
                .bg(rgb(if on { ACCENT_TEXT } else { 0xB6C2D2 })),
        )
}

fn subtle_button(
    id: (&'static str, usize),
    label: impl Into<SharedString>,
    enabled: bool,
    on_click: impl Fn(&ClickEvent, &mut Window, &mut App) + 'static,
) -> impl IntoElement {
    let label: SharedString = label.into();
    div()
        .id(id)
        .flex()
        .flex_row()
        .items_center()
        .justify_center()
        .gap(px(5.))
        .h(px(30.))
        .px(px(11.))
        .rounded(px(8.))
        .bg(rgb(BG_BUTTON))
        .border_1()
        .border_color(rgb(BORDER_STRONG))
        .when(enabled, |el| {
            el.cursor_pointer()
                .hover(|s| s.bg(rgb(BG_BUTTON_HOVER)).border_color(rgb(0x44546B)))
                .active(|s| s.bg(rgb(0x151C27)))
                .on_click(on_click)
        })
        .child(
            div()
                .text_size(px(11.5))
                .font_weight(FontWeight::MEDIUM)
                .text_color(rgb(if enabled { TEXT_PRIMARY } else { TEXT_FAINT }))
                .child(label),
        )
}

fn primary_button(
    id: (&'static str, usize),
    label: impl Into<SharedString>,
    on_click: impl Fn(&ClickEvent, &mut Window, &mut App) + 'static,
) -> impl IntoElement {
    let label: SharedString = label.into();
    div()
        .id(id)
        .flex()
        .flex_row()
        .items_center()
        .justify_center()
        .h(px(32.))
        .px(px(15.))
        .rounded(px(9.))
        .bg(rgb(ACCENT))
        .border_1()
        .border_color(rgb(ACCENT))
        .cursor_pointer()
        .hover(|s| s.bg(rgb(ACCENT_HOVER)))
        .active(|s| s.bg(rgb(ACCENT_ACTIVE)))
        .on_click(on_click)
        .child(
            div()
                .text_size(px(11.5))
                .font_weight(FontWeight::BOLD)
                .text_color(rgb(ACCENT_TEXT))
                .child(label),
        )
}

fn setting_row(label: &'static str, hint: &'static str, control: impl IntoElement) -> impl IntoElement {
    div()
        .flex()
        .flex_row()
        .items_center()
        .justify_between()
        .gap(px(16.))
        .child(
            div()
                .flex()
                .flex_col()
                .gap(px(1.))
                .child(
                    div()
                        .text_size(px(12.5))
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_color(rgb(TEXT_PRIMARY))
                        .child(label),
                )
                .child(
                    div()
                        .text_size(px(10.5))
                        .text_color(rgb(TEXT_MUTED))
                        .child(hint),
                ),
        )
        .child(control)
}

fn stage_label(stage: &str, phase: RunPhase) -> String {
    match phase {
        RunPhase::Idle => "Ready".to_string(),
        RunPhase::Completed => "Separation complete".to_string(),
        RunPhase::Failed => "Separation failed".to_string(),
        RunPhase::Cancelled => "Cancelled".to_string(),
        RunPhase::Running | RunPhase::Cancelling => match stage {
            "starting" => "Launching MLX engine".to_string(),
            "preparing" => "Preparing Apple MLX runtime".to_string(),
            "downloading" => "Downloading checkpoint".to_string(),
            "converting" => "Converting weights to MLX".to_string(),
            "loading" => "Loading MLX model".to_string(),
            "decoding" => "Decoding audio".to_string(),
            "separating" => "Separating stems".to_string(),
            "writing" => "Writing stems".to_string(),
            "cancelling" => "Cancelling".to_string(),
            "done" => "Finishing up".to_string(),
            _ => "Working".to_string(),
        },
    }
}

// ---------------------------------------------------------------------------
// Rendering
// ---------------------------------------------------------------------------

impl Render for DeFormerApp {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let modal_overlay = if self.modal != Modal::None {
            Some(self.render_modal(cx))
        } else {
            None
        };
        div()
            .relative()
            .size_full()
            .flex()
            .flex_col()
            .bg(rgb(BG_ROOT))
            .text_color(rgb(TEXT_PRIMARY))
            .font_family(".SystemUIFont")
            .track_focus(&self.focus_handle)
            .on_key_down(cx.listener(|this, event: &KeyDownEvent, _window, cx| {
                this.handle_key_down(event, cx);
            }))
            .on_drop(cx.listener(|this, paths: &ExternalPaths, _window, cx| {
                this.handle_drop(paths);
                cx.notify();
            }))
            .child(self.render_header(cx))
            .child(
                div()
                    .id("content-scroll")
                    .flex_1()
                    .min_h_0()
                    .w_full()
                    .overflow_y_scroll()
                    .track_scroll(&self.scroll_handle)
                    .child(
                        div()
                            .w_full()
                            .flex()
                            .flex_col()
                            .gap(px(12.))
                            .px(px(20.))
                            .pt(px(12.))
                            .pb(px(16.))
                            .child(self.render_input_card(cx))
                            .child(self.render_settings_card(cx))
                            .when(
                                !self.results.is_empty() || self.done_summary.is_some(),
                                |el| el.child(self.render_results_card(cx)),
                            )
                            .child(self.render_footer()),
                    ),
            )
            // Pinned transport dock: Separate / Cancel + live progress stay visible while scrolling.
            .child(
                div()
                    .w_full()
                    .flex_shrink_0()
                    .px(px(20.))
                    .pt(px(10.))
                    .pb(px(14.))
                    .bg(rgb(0x0C1016))
                    .border_t_1()
                    .border_color(rgb(0x1B2431))
                    .child(self.render_action_card(cx)),
            )
            .when_some(modal_overlay, |el, overlay| el.child(overlay))
    }
}

impl DeFormerApp {
    fn render_header(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let backend_ok = self.root_path.is_some() && self.uv_path.is_some();
        let busy = self.is_busy();
        div()
            .w_full()
            .flex()
            .flex_row()
            .items_center()
            .justify_between()
            .px(px(20.))
            .pt(px(18.))
            .pb(px(12.))
            .child(
                div()
                    .flex()
                    .flex_row()
                    .items_center()
                    .gap(px(11.))
                    .child(logo_mark(34.))
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap(px(1.))
                            .child(
                                div()
                                    .text_size(px(18.))
                                    .font_weight(FontWeight::BOLD)
                                    .text_color(rgb(TEXT_PRIMARY))
                                    .child("DeFormer Studio"),
                            )
                            .child(
                                div()
                                    .text_size(px(11.))
                                    .text_color(rgb(TEXT_MUTED))
                                    .child(format!(
                                        "v{APP_VERSION} · 12-stem source separation · Apple MLX on-device"
                                    )),
                            ),
                    ),
            )
            .child(
                div()
                    .flex()
                    .flex_row()
                    .items_center()
                    .gap(px(7.))
                    .child(subtle_button(
                        ("open-prefs", 0),
                        "Preferences",
                        !busy,
                        cx.listener(|this, _: &ClickEvent, window, cx| {
                            this.open_preferences(window, cx);
                        }),
                    ))
                    .child(subtle_button(
                        ("open-about", 1),
                        "About",
                        true,
                        cx.listener(|this, _: &ClickEvent, window, cx| {
                            this.open_about(window, cx);
                        }),
                    ))
                    .child(
                        div()
                            .flex()
                            .flex_row()
                            .items_center()
                            .gap(px(6.))
                            .px(px(10.))
                            .py(px(5.))
                            .rounded_full()
                            .bg(rgb(0x101B1C))
                            .border_1()
                            .border_color(rgb(0x1E3C38))
                            .child(div().size(px(6.)).rounded_full().bg(rgb(if backend_ok { SUCCESS } else { DANGER })))
                            .child(
                                div()
                                    .text_size(px(10.5))
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(rgb(if backend_ok { 0x86E6CC } else { DANGER_TEXT }))
                                    .child(if backend_ok { "MLX · fp16" } else { "Backend missing" }),
                            ),
                    ),
            )
    }

    fn render_modal(&self, cx: &mut Context<Self>) -> AnyElement {
        let panel: Div = match self.modal {
            Modal::Preferences => self.render_preferences_modal(cx),
            Modal::About => self.render_about_modal(cx),
            Modal::FirstRunSetup => self.render_first_run_modal(cx),
            Modal::None => return div().into_any_element(),
        };
        div()
            .id("modal-backdrop")
            .absolute()
            .top_0()
            .left_0()
            .size_full()
            .flex()
            .items_center()
            .justify_center()
            .bg(rgba(0x04070BDB))
            .occlude()
            .child(panel)
            .into_any_element()
    }

    fn first_run_download_option(
        &self,
        index: usize,
        title: &'static str,
        detail: &'static str,
        size: &'static str,
        featured: bool,
        models: Vec<String>,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        div()
            .id(("first-run-option", index))
            .flex()
            .flex_row()
            .items_center()
            .justify_between()
            .gap(px(12.))
            .px(px(14.))
            .py(px(10.))
            .rounded(px(11.))
            .bg(rgb(if featured { 0x1A2637 } else { BG_WELL }))
            .border_1()
            .border_color(rgb(if featured { 0x40516A } else { BORDER }))
            .cursor_pointer()
            .hover(|s| s.bg(rgb(0x1E2A3C)).border_color(rgb(0x4A6285)))
            .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                this.start_first_run_download(models.clone(), cx);
            }))
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(2.))
                    .min_w_0()
                    .child(
                        div()
                            .flex()
                            .flex_row()
                            .items_center()
                            .gap(px(7.))
                            .child(
                                div()
                                    .text_size(px(12.5))
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(rgb(TEXT_PRIMARY))
                                    .child(title),
                            )
                            .when(featured, |el| {
                                el.child(
                                    div()
                                        .px(px(6.))
                                        .py(px(1.))
                                        .rounded(px(4.))
                                        .bg(rgb(0x11302D))
                                        .border_1()
                                        .border_color(rgb(0x1F5C55))
                                        .text_size(px(8.5))
                                        .font_weight(FontWeight::BOLD)
                                        .text_color(rgb(TEAL))
                                        .child("RECOMMENDED"),
                                )
                            }),
                    )
                    .child(
                        div()
                            .text_size(px(10.))
                            .text_color(rgb(TEXT_MUTED))
                            .child(detail),
                    ),
            )
            .child(
                div()
                    .flex()
                    .flex_row()
                    .items_center()
                    .gap(px(10.))
                    .child(
                        div()
                            .font_family("Menlo")
                            .text_size(px(10.5))
                            .text_color(rgb(TEXT_SECONDARY))
                            .child(size),
                    )
                    .child(
                        div()
                            .px(px(10.))
                            .py(px(5.))
                            .rounded(px(7.))
                            .bg(rgb(ACCENT))
                            .text_size(px(10.5))
                            .font_weight(FontWeight::BOLD)
                            .text_color(rgb(ACCENT_TEXT))
                            .child("Download"),
                    ),
            )
    }

    fn render_first_run_modal(&self, cx: &mut Context<Self>) -> Div {
        let body: Div = if self.download_active {
            let state = self.download_state.as_ref();
            let (message, overall_fraction, pct_label, bytes_line, file_line) = match state {
                Some(state) => {
                    let overall = if state.file_count > 0 {
                        let pct = state.percent.unwrap_or(0.0).clamp(0.0, 100.0);
                        ((state.file_index.saturating_sub(1) as f64 + pct / 100.0)
                            / state.file_count as f64)
                            .clamp(0.0, 1.0)
                    } else if let Some(total) = state.bytes_total.filter(|total| *total > 0) {
                        (state.bytes_downloaded as f64 / total as f64).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    let bytes = match state.bytes_total {
                        Some(total) if total > 0 => format!(
                            "{} / {}",
                            format_bytes(state.bytes_downloaded),
                            format_bytes(total)
                        ),
                        _ => format!("{} downloaded", format_bytes(state.bytes_downloaded)),
                    };
                    let file = match (&state.filename, state.file_count) {
                        (Some(name), count) if count > 0 => format!(
                            "{} · File {} of {}",
                            name, state.file_index, count
                        ),
                        (Some(name), _) => name.clone(),
                        _ => format!("Repository: {}", self.mlx_hf_repo),
                    };
                    (
                        state.message.clone(),
                        overall as f32,
                        format!("{}%", (overall * 100.0).round() as u32),
                        bytes,
                        file,
                    )
                }
                None => (
                    "Preparing download...".to_string(),
                    0.0,
                    "0%".to_string(),
                    "0 B downloaded".to_string(),
                    format!("Repository: {}", self.mlx_hf_repo),
                ),
            };

            div()
                .flex()
                .flex_col()
                .gap(px(12.))
                .child(
                    div()
                        .text_size(px(11.5))
                        .text_color(rgb(TEXT_SECONDARY))
                        .child("Downloading pre-converted Apple MLX fp16 weights from Hugging Face. This one-time download is stored locally, and the workspace unlocks automatically when it finishes."),
                )
                .child(
                    div()
                        .flex()
                        .flex_col()
                        .gap(px(8.))
                        .p(px(12.))
                        .rounded(px(11.))
                        .bg(rgb(BG_WELL))
                        .border_1()
                        .border_color(rgb(0x1B2430))
                        .child(
                            div()
                                .flex()
                                .flex_row()
                                .items_center()
                                .gap(px(8.))
                                .child(div().size(px(7.)).rounded_full().bg(rgb(ACCENT)))
                                .child(
                                    div()
                                        .flex_1()
                                        .min_w_0()
                                        .truncate()
                                        .text_size(px(11.5))
                                        .font_weight(FontWeight::SEMIBOLD)
                                        .text_color(rgb(TEXT_PRIMARY))
                                        .child(message),
                                )
                                .child(
                                    div()
                                        .font_family("Menlo")
                                        .text_size(px(10.5))
                                        .font_weight(FontWeight::SEMIBOLD)
                                        .text_color(rgb(ACCENT))
                                        .child(pct_label),
                                ),
                        )
                        .child(
                            div()
                                .w_full()
                                .h(px(7.))
                                .rounded_full()
                                .bg(rgb(0x19222E))
                                .overflow_hidden()
                                .child(
                                    div()
                                        .h_full()
                                        .rounded_full()
                                        .bg(rgb(ACCENT))
                                        .w(relative(overall_fraction.max(0.015))),
                                ),
                        )
                        .child(
                            div()
                                .flex()
                                .flex_row()
                                .items_center()
                                .justify_between()
                                .gap(px(8.))
                                .child(
                                    div()
                                        .font_family("Menlo")
                                        .text_size(px(10.))
                                        .text_color(rgb(TEXT_SECONDARY))
                                        .child(bytes_line),
                                )
                                .child(
                                    div()
                                        .font_family("Menlo")
                                        .text_size(px(10.))
                                        .text_color(rgb(TEXT_MUTED))
                                        .child(file_line),
                                ),
                        ),
                )
                .child(
                    div()
                        .text_size(px(10.))
                        .text_color(rgb(TEXT_FAINT))
                        .child(format!(
                            "Saving to ~/.cache/deformer-stems/mlx/ · Repository: {}",
                            self.mlx_hf_repo
                        )),
                )
        } else {
            let mut options = div().flex().flex_col().gap(px(8.));
            if let Some(error) = &self.download_error {
                options = options.child(
                    div()
                        .px(px(10.))
                        .py(px(8.))
                        .rounded(px(8.))
                        .bg(rgb(DANGER_BG))
                        .border_1()
                        .border_color(rgb(DANGER_BORDER))
                        .text_size(px(10.5))
                        .text_color(rgb(DANGER_TEXT))
                        .child(error.clone()),
                );
            }
            options
                .child(self.first_run_download_option(
                    0,
                    "Download DeFormer-S",
                    "Fast · 46M parameters · 12 stems",
                    model_download_size_label("s"),
                    true,
                    vec!["s".into()],
                    cx,
                ))
                .child(self.first_run_download_option(
                    1,
                    "Download DeFormer-M",
                    "High Quality · 152.5M parameters · 12 stems",
                    model_download_size_label("m"),
                    false,
                    vec!["m".into()],
                    cx,
                ))
                .child(self.first_run_download_option(
                    2,
                    "Download Both",
                    "DeFormer-S + DeFormer-M saved for offline use",
                    "~379 MB",
                    false,
                    vec!["s".into(), "m".into()],
                    cx,
                ))
                .child(
                    div()
                        .pt(px(2.))
                        .text_size(px(9.5))
                        .text_color(rgb(TEXT_FAINT))
                        .child("Not sure yet? Skip for now — nothing is downloaded automatically. You can choose later, and we will always ask before downloading a missing model."),
                )
        };

        let mut panel = div()
            .w(px(632.))
            .flex()
            .flex_col()
            .bg(rgb(0x121821))
            .border_1()
            .border_color(rgb(0x334155))
            .rounded(px(16.))
            .overflow_hidden()
            .child(
                div()
                    .flex()
                    .flex_row()
                    .items_center()
                    .gap(px(12.))
                    .px(px(20.))
                    .py(px(16.))
                    .bg(rgb(0x151D28))
                    .border_b_1()
                    .border_color(rgb(BORDER))
                    .child(logo_mark(42.))
                    .child(
                        div()
                            .flex_1()
                            .flex()
                            .flex_col()
                            .gap(px(2.))
                            .child(
                                div()
                                    .flex()
                                    .flex_row()
                                    .items_center()
                                    .gap(px(8.))
                                    .child(
                                        div()
                                            .text_size(px(17.))
                                            .font_weight(FontWeight::BOLD)
                                            .text_color(rgb(TEXT_PRIMARY))
                                            .child("Welcome to DeFormer Studio"),
                                    )
                                    .child(
                                        div()
                                            .px(px(7.))
                                            .py(px(1.5))
                                            .rounded(px(5.))
                                            .bg(rgb(0x273243))
                                            .border_1()
                                            .border_color(rgb(0x40516A))
                                            .text_size(px(9.5))
                                            .font_weight(FontWeight::SEMIBOLD)
                                            .text_color(rgb(ACCENT))
                                            .child("FIRST-RUN SETUP"),
                                    ),
                            )
                            .child(
                                div()
                                    .text_size(px(10.5))
                                    .text_color(rgb(TEXT_MUTED))
                                    .child("Choose which Apple MLX model weights to download from Hugging Face"),
                            ),
                    ),
            )
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(12.))
                    .px(px(20.))
                    .py(px(16.))
                    .child(
                        div()
                            .text_size(px(11.5))
                            .text_color(rgb(TEXT_SECONDARY))
                            .child(format!(
                                "DeFormer Studio runs Meta FAIR's DeFormer locally on Apple Silicon using pre-converted Apple MLX fp16 weights from Hugging Face ({}). The model weights are licensed CC-BY-NC-4.0 for non-commercial / personal use.",
                                DEFAULT_MLX_HF_REPO
                            )),
                    )
                    .child(body),
            );

        if let Some(error) = &self.download_error {
            if self.download_active {
                panel = panel.child(
                    div()
                        .mx(px(20.))
                        .mb(px(8.))
                        .px(px(10.))
                        .py(px(7.))
                        .rounded(px(8.))
                        .bg(rgb(DANGER_BG))
                        .border_1()
                        .border_color(rgb(DANGER_BORDER))
                        .text_size(px(10.5))
                        .text_color(rgb(DANGER_TEXT))
                        .child(error.clone()),
                );
            }
        }

        panel.child(
            div()
                .flex()
                .flex_row()
                .items_center()
                .gap(px(10.))
                .px(px(20.))
                .py(px(12.))
                .border_t_1()
                .border_color(rgb(BORDER))
                .child(
                    div()
                        .flex_1()
                        .text_size(px(9.5))
                        .text_color(rgb(TEXT_FAINT))
                        .child(if self.download_active {
                            "Keep DeFormer Studio open while the weights finish downloading."
                        } else {
                            "Explicit opt-in · no automatic downloads · cached in ~/.cache/deformer-stems/mlx/"
                        }),
                )
                .child(subtle_button(
                    ("first-run-skip", 0),
                    "Skip for now",
                    !self.download_active,
                    cx.listener(|this, _: &ClickEvent, _, cx| {
                        this.skip_first_run(cx);
                    }),
                )),
        )
    }

    fn render_about_modal(&self, cx: &mut Context<Self>) -> Div {
        let links: [(&str, &str, &str); 4] = [
            (
                "GitHub",
                "github.com/jake-101/deformer-stems",
                "https://github.com/jake-101/deformer-stems",
            ),
            (
                "MLX Weights",
                "huggingface.co/jasperketon3/DeFormer-MLX",
                "https://huggingface.co/jasperketon3/DeFormer-MLX",
            ),
            (
                "Upstream DeFormer",
                "github.com/facebookresearch/DeFormer",
                "https://github.com/facebookresearch/DeFormer",
            ),
            (
                "Paper",
                "arxiv.org/pdf/2612.27220",
                "https://arxiv.org/pdf/2612.27220",
            ),
        ];

        div()
            .w(px(568.))
            .flex()
            .flex_col()
            .bg(rgb(0x121821))
            .border_1()
            .border_color(rgb(0x334155))
            .rounded(px(16.))
            .overflow_hidden()
            .child(
                div()
                    .flex()
                    .flex_row()
                    .items_center()
                    .gap(px(12.))
                    .px(px(20.))
                    .py(px(16.))
                    .bg(rgb(0x151D28))
                    .border_b_1()
                    .border_color(rgb(BORDER))
                    .child(logo_mark(42.))
                    .child(
                        div()
                            .flex_1()
                            .flex()
                            .flex_col()
                            .gap(px(2.))
                            .child(
                                div()
                                    .flex()
                                    .flex_row()
                                    .items_center()
                                    .gap(px(8.))
                                    .child(
                                        div()
                                            .text_size(px(18.))
                                            .font_weight(FontWeight::BOLD)
                                            .text_color(rgb(TEXT_PRIMARY))
                                            .child(APP_NAME),
                                    )
                                    .child(
                                        div()
                                            .px(px(7.))
                                            .py(px(1.5))
                                            .rounded(px(5.))
                                            .bg(rgb(0x273243))
                                            .border_1()
                                            .border_color(rgb(0x40516A))
                                            .font_family("Menlo")
                                            .text_size(px(10.))
                                            .font_weight(FontWeight::SEMIBOLD)
                                            .text_color(rgb(ACCENT))
                                            .child(format!("v{APP_VERSION}")),
                                    ),
                            )
                            .child(
                                div()
                                    .text_size(px(11.))
                                    .text_color(rgb(TEXT_MUTED))
                                    .child("Apple Silicon MLX on-device 12-stem source separation"),
                            ),
                    )
                    .child(subtle_button(
                        ("about-close", 0),
                        "Close",
                        true,
                        cx.listener(|this, _: &ClickEvent, _, cx| {
                            this.close_modal(cx);
                        }),
                    )),
            )
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(12.))
                    .px(px(20.))
                    .py(px(16.))
                    .child(
                        div()
                            .text_size(px(11.5))
                            .text_color(rgb(TEXT_SECONDARY))
                            .child(
                                "Runs Meta FAIR's DeFormer natively on Apple Silicon with Apple MLX fp16 — no PyTorch, no Homebrew, and your audio never leaves this Mac.",
                            ),
                    )
                    .child(
                        div()
                            .text_size(px(9.5))
                            .font_weight(FontWeight::BOLD)
                            .text_color(rgb(TEXT_MUTED))
                            .child("LINKS"),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap(px(6.))
                            .children(links.into_iter().enumerate().map(|(idx, (label, shown, url))| {
                                div()
                                    .id(("about-link", idx))
                                    .flex()
                                    .flex_row()
                                    .items_center()
                                    .justify_between()
                                    .gap(px(10.))
                                    .px(px(11.))
                                    .py(px(8.))
                                    .rounded(px(9.))
                                    .bg(rgb(BG_WELL))
                                    .border_1()
                                    .border_color(rgb(BORDER))
                                    .cursor_pointer()
                                    .hover(|s| s.bg(rgb(0x16202C)).border_color(rgb(0x44546B)))
                                    .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                                        this.open_url(url);
                                        cx.notify();
                                    }))
                                    .child(
                                        div()
                                            .text_size(px(11.5))
                                            .font_weight(FontWeight::SEMIBOLD)
                                            .text_color(rgb(TEXT_PRIMARY))
                                            .child(label),
                                    )
                                    .child(
                                        div()
                                            .font_family("Menlo")
                                            .text_size(px(10.))
                                            .text_color(rgb(ACCENT))
                                            .child(format!("{shown} ↗")),
                                    )
                            })),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap(px(5.))
                            .px(px(12.))
                            .py(px(10.))
                            .rounded(px(10.))
                            .bg(rgb(0x1B160C))
                            .border_1()
                            .border_color(rgb(0x4B3B1C))
                            .child(
                                div()
                                    .text_size(px(10.5))
                                    .font_weight(FontWeight::BOLD)
                                    .text_color(rgb(ACCENT))
                                    .child("CC-BY-NC-4.0 · Non-commercial attribution"),
                            )
                            .child(
                                div()
                                    .text_size(px(10.))
                                    .text_color(rgb(TEXT_SECONDARY))
                                    .child(
                                        "DeFormer model architecture and research by Or Tal and Yossi Adi (Meta FAIR). The Apple MLX port, converted MLX weights, and DeFormer Studio are adapted from Meta FAIR's DeFormer and licensed under Creative Commons Attribution-NonCommercial 4.0 International (CC-BY-NC-4.0). Non-commercial use only.",
                                    ),
                            ),
                    ),
            )
            .child(
                div()
                    .flex()
                    .flex_row()
                    .items_center()
                    .justify_between()
                    .gap(px(10.))
                    .px(px(20.))
                    .py(px(12.))
                    .border_t_1()
                    .border_color(rgb(BORDER))
                    .child(
                        div()
                            .font_family("Menlo")
                            .text_size(px(9.5))
                            .text_color(rgb(TEXT_FAINT))
                            .child(format!("DeFormer Studio v{APP_VERSION} · macOS · Apple Silicon")),
                    )
                    .child(primary_button(
                        ("about-done", 1),
                        "Close",
                        cx.listener(|this, _: &ClickEvent, _, cx| {
                            this.close_modal(cx);
                        }),
                    )),
            )
    }

    fn render_preferences_modal(&self, cx: &mut Context<Self>) -> Div {
        let draft = &self.draft;

        let model_control = div()
            .flex()
            .flex_row()
            .gap(px(4.))
            .p(px(3.))
            .rounded(px(11.))
            .bg(rgb(BG_WELL))
            .border_1()
            .border_color(rgb(BORDER))
            .children([ModelPreset::Fast, ModelPreset::HighQuality].into_iter().map(|preset| {
                let value = preset.cli_value();
                let active = draft.default_model == value;
                let idx = if preset == ModelPreset::Fast { 0 } else { 1 };
                segment_button(
                    ("pref-model", idx),
                    active,
                    preset.label(),
                    Some(preset.detail()),
                    Some(146.),
                    cx.listener(move |this, _: &ClickEvent, _, cx| {
                        this.draft.default_model = value.to_string();
                        cx.notify();
                    }),
                )
            }));

        let overlap_control = div()
            .flex()
            .flex_row()
            .gap(px(4.))
            .p(px(3.))
            .rounded(px(11.))
            .bg(rgb(BG_WELL))
            .border_1()
            .border_color(rgb(BORDER))
            .children(
                [OverlapPreset::Fast, OverlapPreset::Balanced, OverlapPreset::Draft]
                    .into_iter()
                    .enumerate()
                    .map(|(idx, preset)| {
                        let value = preset.cli_value().parse::<f64>().unwrap_or(0.25);
                        let active = (draft.default_overlap - value).abs() < 1e-6;
                        segment_button(
                            ("pref-overlap", idx),
                            active,
                            preset.label(),
                            Some(preset.detail()),
                            Some(98.),
                            cx.listener(move |this, _: &ClickEvent, _, cx| {
                                this.draft.default_overlap = value;
                                cx.notify();
                            }),
                        )
                    }),
            );

        let format_control = div()
            .flex()
            .flex_row()
            .gap(px(4.))
            .p(px(3.))
            .rounded(px(11.))
            .bg(rgb(BG_WELL))
            .border_1()
            .border_color(rgb(BORDER))
            .children(
                [OutputFormat::Wav, OutputFormat::Flac, OutputFormat::Mp3]
                    .into_iter()
                    .enumerate()
                    .map(|(idx, format)| {
                        let value = format.cli_value();
                        let active = draft.default_format == value;
                        segment_button(
                            ("pref-format", idx),
                            active,
                            format.label(),
                            None,
                            Some(62.),
                            cx.listener(move |this, _: &ClickEvent, _, cx| {
                                this.draft.default_format = value.to_string();
                                cx.notify();
                            }),
                        )
                    }),
            );

        let out_folder_label = draft
            .default_output_folder
            .as_deref()
            .map(|raw| pretty_path(&expand_tilde(raw)))
            .unwrap_or_else(|| "Next to input file".to_string());
        let out_folder_control = div()
            .flex()
            .flex_row()
            .items_center()
            .gap(px(6.))
            .child(
                div()
                    .w(px(176.))
                    .truncate()
                    .text_size(px(10.5))
                    .font_family("Menlo")
                    .text_color(rgb(if draft.default_output_folder.is_some() {
                        TEXT_PRIMARY
                    } else {
                        TEXT_MUTED
                    }))
                    .child(out_folder_label),
            )
            .child(subtle_button(
                ("pref-out-choose", 0),
                "Choose…",
                true,
                cx.listener(|this, _: &ClickEvent, window, cx| {
                    this.choose_default_output_folder(window, cx);
                }),
            ))
            .child(subtle_button(
                ("pref-out-reset", 1),
                "Reset",
                draft.default_output_folder.is_some(),
                cx.listener(|this, _: &ClickEvent, _, cx| {
                    this.draft.default_output_folder = None;
                    cx.notify();
                }),
            ));

        let silence_control = div()
            .flex()
            .flex_col()
            .items_end()
            .gap(px(5.))
            .child(
                div()
                    .flex()
                    .flex_row()
                    .items_center()
                    .gap(px(7.))
                    .child(
                        div()
                            .text_size(px(10.))
                            .font_weight(FontWeight::MEDIUM)
                            .text_color(rgb(if draft.auto_skip_silent { ACCENT } else { TEXT_MUTED }))
                            .child(if draft.auto_skip_silent { "On" } else { "Off" }),
                    )
                    .child(toggle_switch(
                        ("pref-skip", 0),
                        draft.auto_skip_silent,
                        cx.listener(|this, _: &ClickEvent, _, cx| {
                            this.draft.auto_skip_silent = !this.draft.auto_skip_silent;
                            cx.notify();
                        }),
                    )),
            )
            .child(
                div()
                    .flex()
                    .flex_row()
                    .gap(px(4.))
                    .p(px(3.))
                    .rounded(px(10.))
                    .bg(rgb(BG_WELL))
                    .border_1()
                    .border_color(rgb(BORDER))
                    .children(SILENCE_DB_CHOICES.into_iter().enumerate().map(|(idx, db)| {
                        let active = (draft.silence_db - db).abs() < 0.01;
                        segment_button(
                            ("pref-silence", idx),
                            active,
                            format!("{db:.0} dBFS"),
                            None,
                            Some(80.),
                            cx.listener(move |this, _: &ClickEvent, _, cx| {
                                this.draft.silence_db = db;
                                cx.notify();
                            }),
                        )
                    })),
            );

        let hf_repo_display = if draft.mlx_hf_repo.is_empty() {
            " ".to_string()
        } else {
            draft.mlx_hf_repo.clone()
        };
        let hf_control = div()
            .flex()
            .flex_col()
            .items_end()
            .gap(px(4.))
            .child(
                div()
                    .flex()
                    .flex_row()
                    .items_center()
                    .gap(px(6.))
                    .child(
                        div()
                            .id(("pref-hf-field", 0usize))
                            .w(px(238.))
                            .px(px(9.))
                            .py(px(6.))
                            .rounded(px(8.))
                            .bg(rgb(BG_WELL))
                            .border_1()
                            .border_color(rgb(if self.editing_hf_repo {
                                ACCENT
                            } else {
                                BORDER_STRONG
                            }))
                            .font_family("Menlo")
                            .text_size(px(10.))
                            .text_color(rgb(TEXT_PRIMARY))
                            .truncate()
                            .cursor_pointer()
                            .hover(|s| s.border_color(rgb(0x4C6180)))
                            .on_click(cx.listener(|this, _: &ClickEvent, window, cx| {
                                this.editing_hf_repo = true;
                                window.focus(&this.focus_handle);
                                cx.notify();
                            }))
                            .child(format!(
                                "{}{}",
                                hf_repo_display,
                                if self.editing_hf_repo { "▏" } else { "" }
                            )),
                    )
                    .child(subtle_button(
                        ("pref-hf-reset", 0),
                        "Reset",
                        true,
                        cx.listener(|this, _: &ClickEvent, _, cx| {
                            this.draft.mlx_hf_repo = DEFAULT_MLX_HF_REPO.to_string();
                            this.editing_hf_repo = false;
                            cx.notify();
                        }),
                    )),
            )
            .child(
                div()
                    .text_size(px(9.))
                    .text_color(rgb(if self.editing_hf_repo { ACCENT } else { TEXT_FAINT }))
                    .child(if self.editing_hf_repo {
                        "Type to edit · Enter to finish"
                    } else {
                        "Click field to edit · passed via --mlx-hf-repo / DEFORMER_MLX_HF_REPO"
                    }),
            );

        let cache_present = self
            .cache_path
            .as_ref()
            .map(|path| path.exists())
            .unwrap_or(false);
        let cache_control = div()
            .flex()
            .flex_row()
            .items_center()
            .gap(px(6.))
            .child(
                div()
                    .font_family("Menlo")
                    .text_size(px(10.5))
                    .text_color(rgb(if self.cache_bytes > 0 {
                        TEXT_SECONDARY
                    } else {
                        TEXT_MUTED
                    }))
                    .child(format_bytes(self.cache_bytes)),
            )
            .child(subtle_button(
                ("pref-cache-open", 0),
                "Open Cache Folder",
                true,
                cx.listener(|this, _: &ClickEvent, _, cx| {
                    this.open_cache_folder(cx);
                }),
            ))
            .child(subtle_button(
                ("pref-cache-clear", 1),
                "Clear Cache",
                cache_present || self.cache_bytes > 0,
                cx.listener(|this, _: &ClickEvent, _, cx| {
                    this.clear_model_cache(cx);
                }),
            ));

        let mut panel = div()
            .w(px(612.))
            .flex()
            .flex_col()
            .bg(rgb(0x121821))
            .border_1()
            .border_color(rgb(0x334155))
            .rounded(px(16.))
            .overflow_hidden()
            .child(
                div()
                    .flex()
                    .flex_row()
                    .items_center()
                    .gap(px(10.))
                    .px(px(20.))
                    .py(px(14.))
                    .bg(rgb(0x151D28))
                    .border_b_1()
                    .border_color(rgb(BORDER))
                    .child(
                        div()
                            .flex_1()
                            .flex()
                            .flex_col()
                            .gap(px(1.))
                            .child(
                                div()
                                    .text_size(px(15.5))
                                    .font_weight(FontWeight::BOLD)
                                    .text_color(rgb(TEXT_PRIMARY))
                                    .child("Preferences"),
                            )
                            .child(
                                div()
                                    .text_size(px(10.5))
                                    .text_color(rgb(TEXT_MUTED))
                                    .child(format!(
                                        "Active defaults · persisted in {}",
                                        pretty_path(&preferences_file_path())
                                    )),
                            ),
                    )
                    .child(subtle_button(
                        ("pref-close", 0),
                        "Close",
                        true,
                        cx.listener(|this, _: &ClickEvent, _, cx| {
                            this.close_modal(cx);
                        }),
                    )),
            )
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(9.))
                    .px(px(18.))
                    .py(px(12.))
                    .child(setting_row(
                        "Default Model",
                        "DeFormer-S (Fast) or DeFormer-M (High Quality)",
                        model_control,
                    ))
                    .child(divider())
                    .child(setting_row(
                        "Default Overlap",
                        "Window overlap — lower is faster",
                        overlap_control,
                    ))
                    .child(divider())
                    .child(setting_row(
                        "Default Format",
                        "Output file encoding",
                        format_control,
                    ))
                    .child(divider())
                    .child(setting_row(
                        "Default Output Folder",
                        "Fixed directory · blank = next to input file",
                        out_folder_control,
                    ))
                    .child(divider())
                    .child(setting_row(
                        "Auto-Skip Silent Stems",
                        "Skip stems below the chosen RMS threshold",
                        silence_control,
                    ))
                    .child(divider())
                    .child(setting_row(
                        "Hugging Face MLX Repo",
                        "Pre-converted fp16 MLX weights source",
                        hf_control,
                    ))
                    .child(divider())
                    .child(setting_row(
                        "Model Cache",
                        "~/.cache/deformer-stems/mlx/",
                        cache_control,
                    )),
            );

        if let Some(err) = &self.prefs_error {
            panel = panel.child(
                div()
                    .mx(px(18.))
                    .mb(px(8.))
                    .px(px(10.))
                    .py(px(7.))
                    .rounded(px(8.))
                    .bg(rgb(DANGER_BG))
                    .border_1()
                    .border_color(rgb(DANGER_BORDER))
                    .text_size(px(10.5))
                    .text_color(rgb(DANGER_TEXT))
                    .child(err.clone()),
            );
        }

        panel.child(
            div()
                .flex()
                .flex_row()
                .items_center()
                .gap(px(8.))
                .px(px(18.))
                .py(px(12.))
                .border_t_1()
                .border_color(rgb(BORDER))
                .child(
                    div()
                        .flex_1()
                        .text_size(px(9.5))
                        .text_color(rgb(TEXT_FAINT))
                        .child("Saving applies these defaults immediately and keeps them across restarts."),
                )
                .child(subtle_button(
                    ("pref-cancel", 0),
                    "Cancel",
                    true,
                    cx.listener(|this, _: &ClickEvent, _, cx| {
                        this.close_modal(cx);
                    }),
                ))
                .child(primary_button(
                    ("pref-save", 1),
                    "Save Preferences",
                    cx.listener(|this, _: &ClickEvent, _, cx| {
                        this.save_prefs_draft(cx);
                    }),
                )),
        )
    }

    fn render_input_card(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let busy = self.is_busy();
        if let Some(input) = self.input_path.clone() {
            let file_name = input
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_else(|| input.display().to_string());
            let ext = input
                .extension()
                .and_then(|e| e.to_str())
                .map(|e| e.to_ascii_uppercase())
                .unwrap_or_default();
            let out_dir = self
                .effective_out_dir()
                .unwrap_or_else(|| default_output_dir(&input));
            let has_custom = self.custom_out_dir.is_some();
            let is_custom = has_custom || self.prefs.default_output_folder.is_some();

            card()
                .p(px(14.))
                .gap(px(11.))
                .child(
                    div()
                        .flex()
                        .flex_row()
                        .items_center()
                        .gap(px(12.))
                        .child(
                            div()
                                .size(px(40.))
                                .flex_shrink_0()
                                .rounded(px(10.))
                                .bg(rgb(0x18212D))
                                .border_1()
                                .border_color(rgb(0x263345))
                                .flex()
                                .items_center()
                                .justify_center()
                                .child(waveform_icon(20., 20., ACCENT)),
                        )
                        .child(
                            div()
                                .flex_1()
                                .min_w_0()
                                .flex()
                                .flex_col()
                                .gap(px(2.))
                                .child(
                                    div()
                                        .flex()
                                        .flex_row()
                                        .items_center()
                                        .gap(px(7.))
                                        .child(
                                            div()
                                                .min_w_0()
                                                .text_size(px(13.5))
                                                .font_weight(FontWeight::SEMIBOLD)
                                                .text_color(rgb(TEXT_PRIMARY))
                                                .truncate()
                                                .child(file_name),
                                        )
                                        .when(!ext.is_empty(), |el| {
                                            el.child(
                                                div()
                                                    .flex_shrink_0()
                                                    .px(px(5.))
                                                    .py(px(1.))
                                                    .rounded(px(4.))
                                                    .bg(rgb(0x1A2330))
                                                    .border_1()
                                                    .border_color(rgb(0x283446))
                                                    .text_size(px(8.5))
                                                    .font_weight(FontWeight::BOLD)
                                                    .text_color(rgb(TEXT_SECONDARY))
                                                    .child(ext),
                                            )
                                        }),
                                )
                                .child(
                                    div()
                                        .text_size(px(11.))
                                        .text_color(rgb(TEXT_MUTED))
                                        .truncate()
                                        .child(pretty_path(input.parent().unwrap_or_else(|| Path::new(".")))),
                                ),
                        )
                        .child(subtle_button(
                            ("change-file", 0),
                            "Change File",
                            !busy,
                            cx.listener(|this, _: &ClickEvent, window, cx| {
                                this.choose_input(window, cx);
                            }),
                        )),
                )
                .child(divider())
                .child(
                    div()
                        .flex()
                        .flex_row()
                        .items_center()
                        .gap(px(10.))
                        .child(
                            div()
                                .w(px(46.))
                                .text_size(px(9.5))
                                .font_weight(FontWeight::BOLD)
                                .text_color(rgb(TEXT_MUTED))
                                .child("OUTPUT"),
                        )
                        .child(
                            div()
                                .flex_1()
                                .min_w_0()
                                .flex()
                                .flex_row()
                                .items_center()
                                .gap(px(7.))
                                .child(
                                    div()
                                        .size(px(6.))
                                        .flex_shrink_0()
                                        .rounded(px(2.))
                                        .bg(rgb(if is_custom { ACCENT } else { 0x4A5A70 })),
                                )
                                .child(
                                    div()
                                        .flex_1()
                                        .min_w_0()
                                        .text_size(px(11.5))
                                        .text_color(rgb(TEXT_SECONDARY))
                                        .truncate()
                                        .child(pretty_path(&out_dir)),
                                )
                                .when(has_custom, |el| {
                                    el.child(
                                        div()
                                            .id(("reset-out", 0usize))
                                            .flex_shrink_0()
                                            .px(px(6.))
                                            .py(px(2.))
                                            .rounded(px(5.))
                                            .text_size(px(10.))
                                            .font_weight(FontWeight::MEDIUM)
                                            .text_color(rgb(TEXT_MUTED))
                                            .cursor_pointer()
                                            .hover(|s| s.text_color(rgb(TEXT_PRIMARY)).bg(rgb(BG_BUTTON)))
                                            .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                                                this.reset_output_dir(cx);
                                            }))
                                            .child("Use default"),
                                    )
                                }),
                        )
                        .child(subtle_button(
                            ("choose-output", 1),
                            "Choose Folder",
                            !busy,
                            cx.listener(|this, _: &ClickEvent, window, cx| {
                                this.choose_output_dir(window, cx);
                            }),
                        )),
                )
                .when_some(parent_hint(&input), |el, hint| {
                    el.child(
                        div()
                            .text_size(px(10.))
                            .text_color(rgb(TEXT_FAINT))
                            .child(hint),
                    )
                })
                .into_any_element()
        } else {
            let base = card()
                .id("input-drop-zone")
                .border_dashed()
                .border_color(rgb(0x2A3646))
                .bg(rgb(0x0D1218));
            base.py(px(22.))
                .px(px(18.))
                .items_center()
                .gap(px(7.))
                .when(!busy, |el| {
                    el.cursor_pointer()
                        .hover(|s| {
                            s.bg(rgb(0x121A24))
                                .border_color(rgb(0x4C6180))
                        })
                        .on_click(cx.listener(|this, _: &ClickEvent, window, cx| {
                            this.choose_input(window, cx);
                        }))
                })
                .child(
                    div()
                        .size(px(42.))
                        .rounded(px(12.))
                        .bg(rgb(0x172030))
                        .border_1()
                        .border_color(rgb(0x283548))
                        .flex()
                        .items_center()
                        .justify_center()
                        .child(waveform_icon(22., 18., ACCENT)),
                )
                .child(
                    div()
                        .text_size(px(13.5))
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_color(rgb(TEXT_PRIMARY))
                        .child("Drop an audio track here"),
                )
                .child(
                    div()
                        .text_size(px(11.))
                        .text_color(rgb(TEXT_MUTED))
                        .child(format!(
                            "or click to browse · {}",
                            format_audio_extensions()
                        )),
                )
                .into_any_element()
        }
    }

    fn render_settings_card(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let busy = self.is_busy();
        let selected_count = self.selected.iter().filter(|s| **s).count();

        let model_control = div()
            .flex()
            .flex_row()
            .gap(px(4.))
            .p(px(3.))
            .rounded(px(11.))
            .bg(rgb(BG_WELL))
            .border_1()
            .border_color(rgb(BORDER))
            .children([ModelPreset::Fast, ModelPreset::HighQuality].into_iter().map(|preset| {
                let active = self.model == preset;
                let idx = if preset == ModelPreset::Fast { 0 } else { 1 };
                segment_button(
                    ("model", idx),
                    active,
                    preset.label(),
                    Some(preset.detail()),
                    Some(146.),
                    cx.listener(move |this, _: &ClickEvent, _, cx| {
                        if !this.is_busy() {
                            this.model = preset;
                            this.error_message = None;
                            cx.notify();
                        }
                    }),
                )
            }));

        let overlap_control = div()
            .flex()
            .flex_row()
            .gap(px(4.))
            .p(px(3.))
            .rounded(px(11.))
            .bg(rgb(BG_WELL))
            .border_1()
            .border_color(rgb(BORDER))
            .children(
                [OverlapPreset::Fast, OverlapPreset::Balanced, OverlapPreset::Draft]
                    .into_iter()
                    .enumerate()
                    .map(|(idx, preset)| {
                        let active = self.overlap == preset;
                        segment_button(
                            ("overlap", idx),
                            active,
                            preset.label(),
                            Some(preset.detail()),
                            Some(98.),
                            cx.listener(move |this, _: &ClickEvent, _, cx| {
                                if !this.is_busy() {
                                    this.overlap = preset;
                                    cx.notify();
                                }
                            }),
                        )
                    }),
            );

        let format_control = div()
            .flex()
            .flex_row()
            .gap(px(4.))
            .p(px(3.))
            .rounded(px(11.))
            .bg(rgb(BG_WELL))
            .border_1()
            .border_color(rgb(BORDER))
            .children(
                [OutputFormat::Wav, OutputFormat::Flac, OutputFormat::Mp3]
                    .into_iter()
                    .enumerate()
                    .map(|(idx, format)| {
                        let active = self.format == format;
                        segment_button(
                            ("format", idx),
                            active,
                            format.label(),
                            None,
                            Some(62.),
                            cx.listener(move |this, _: &ClickEvent, _, cx| {
                                if !this.is_busy() {
                                    this.format = format;
                                    cx.notify();
                                }
                            }),
                        )
                    }),
            );

        let silent_control = div()
            .flex()
            .flex_row()
            .items_center()
            .gap(px(9.))
            .child(
                div()
                    .text_size(px(10.5))
                    .font_weight(FontWeight::MEDIUM)
                    .text_color(rgb(if self.skip_silent { ACCENT } else { TEXT_MUTED }))
                    .child(format!("skip < {:.0} dBFS", self.silence_db)),
            )
            .child(toggle_switch(
                ("skip-silent", 0),
                self.skip_silent,
                cx.listener(|this, _: &ClickEvent, _, cx| {
                    if !this.is_busy() {
                        this.skip_silent = !this.skip_silent;
                        cx.notify();
                    }
                }),
            ));

        let stem_specs: Vec<(usize, StemSpec)> = STEM_SPECS
            .iter()
            .copied()
            .enumerate()
            .collect();

        card()
            .p(px(14.))
            .gap(px(12.))
            .child(setting_row("Model", "Apple MLX fp16 checkpoint", model_control))
            .child(divider())
            .child(setting_row(
                "Overlap",
                "Window overlap — lower is faster",
                overlap_control,
            ))
            .child(divider())
            .child(setting_row("Format", "Output file encoding", format_control))
            .child(divider())
            .child(setting_row(
                "Silent stems",
                "Auto-skip nearly silent stems",
                silent_control,
            ))
            .child(divider())
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(9.))
                    .child(
                        div()
                            .flex()
                            .flex_row()
                            .items_center()
                            .gap(px(8.))
                            .child(
                                div()
                                    .text_size(px(12.5))
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(rgb(TEXT_PRIMARY))
                                    .child("Stems"),
                            )
                            .child(
                                div()
                                    .text_size(px(10.5))
                                    .text_color(rgb(TEXT_MUTED))
                                    .child(format!("{selected_count} of {STEM_COUNT} selected")),
                            )
                            .child(div().flex_1())
                            .child(subtle_button(
                                ("preset-all", 0),
                                "All",
                                !busy,
                                cx.listener(|this, _: &ClickEvent, _, cx| {
                                    if !this.is_busy() {
                                        this.selected = [true; STEM_COUNT];
                                        cx.notify();
                                    }
                                }),
                            ))
                            .child(subtle_button(
                                ("preset-core4", 1),
                                "Core 4",
                                !busy,
                                cx.listener(|this, _: &ClickEvent, _, cx| {
                                    if !this.is_busy() {
                                        this.selected = [false; STEM_COUNT];
                                        for (i, spec) in STEM_SPECS.iter().enumerate() {
                                            this.selected[i] = spec.core;
                                        }
                                        cx.notify();
                                    }
                                }),
                            )),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_row()
                            .flex_wrap()
                            .gap(px(7.))
                            .children(stem_specs.into_iter().map(|(index, spec)| {
                                let active = self.selected[index];
                                let enabled = !busy;
                                div()
                                    .id(("stem", index))
                                    .flex()
                                    .flex_row()
                                    .items_center()
                                    .gap(px(6.))
                                    .px(px(10.))
                                    .py(px(6.))
                                    .rounded_full()
                                    .border_1()
                                    .when(active, |el| {
                                        el.bg(rgb(0x1A2637)).border_color(rgb(0x384B64))
                                    })
                                    .when(!active, |el| {
                                        el.bg(rgb(BG_WELL)).border_color(rgb(0x1A222D))
                                    })
                                    .when(enabled, |el| {
                                        el.cursor_pointer().hover(|s| {
                                            s.border_color(rgb(0x4A6285)).bg(rgb(0x1D2A3C))
                                        })
                                    })
                                    .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                                        if !this.is_busy() {
                                            this.selected[index] = !this.selected[index];
                                            this.error_message = None;
                                            cx.notify();
                                        }
                                    }))
                                    .child(
                                        div()
                                            .size(px(7.))
                                            .rounded_full()
                                            .bg(rgb(if active { spec.color } else { 0x3A4759 })),
                                    )
                                    .child(
                                        div()
                                            .text_size(px(11.5))
                                            .font_weight(if active {
                                                FontWeight::SEMIBOLD
                                            } else {
                                                FontWeight::MEDIUM
                                            })
                                            .text_color(rgb(if active {
                                                TEXT_PRIMARY
                                            } else {
                                                TEXT_MUTED
                                            }))
                                            .child(spec.label),
                                    )
                            })),
                    )
                    .when(selected_count == 0, |el| {
                        el.child(
                            div()
                                .text_size(px(10.5))
                                .text_color(rgb(DANGER))
                                .child("Select at least one stem to enable Separate."),
                        )
                    }),
            )
    }

    fn render_action_card(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let busy = self.is_busy();
        let input_ready = self.input_path.is_some();
        let any_stems = self.selected.iter().any(|s| *s);
        let can_separate = !busy
            && input_ready
            && any_stems
            && self.root_path.is_some()
            && self.uv_path.is_some();
        let can_cancel = busy;
        let cancelling = self.phase == RunPhase::Cancelling;

        let separate_button = div()
            .id("separate-button")
            .flex()
            .flex_row()
            .items_center()
            .justify_center()
            .gap(px(8.))
            .h(px(42.))
            .px(px(22.))
            .rounded(px(11.))
            .bg(rgb(if can_separate { ACCENT } else { 0x1F2733 }))
            .border_1()
            .border_color(rgb(if can_separate { ACCENT } else { 0x2B3544 }))
            .when(can_separate, |el| {
                el.cursor_pointer()
                    .hover(|s| s.bg(rgb(ACCENT_HOVER)))
                    .active(|s| s.bg(rgb(ACCENT_ACTIVE)))
                    .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                        this.start_run(cx);
                    }))
            })
            .child(
                div()
                    .flex()
                    .flex_row()
                    .items_center()
                    .gap(px(2.))
                    .child(
                        div()
                            .w(px(2.5))
                            .h(px(7.))
                            .rounded(px(2.))
                            .bg(rgb(if can_separate { ACCENT_TEXT } else { TEXT_FAINT })),
                    )
                    .child(
                        div()
                            .w(px(2.5))
                            .h(px(13.))
                            .rounded(px(2.))
                            .bg(rgb(if can_separate { ACCENT_TEXT } else { TEXT_FAINT })),
                    )
                    .child(
                        div()
                            .w(px(2.5))
                            .h(px(9.))
                            .rounded(px(2.))
                            .bg(rgb(if can_separate { ACCENT_TEXT } else { TEXT_FAINT })),
                    ),
            )
            .child(
                div()
                    .text_size(px(13.))
                    .font_weight(FontWeight::BOLD)
                    .text_color(rgb(if can_separate { ACCENT_TEXT } else { TEXT_FAINT }))
                    .child(if busy { "Separating…" } else { "Separate" }),
            );

        let cancel_button = div()
            .id("cancel-button")
            .flex()
            .flex_row()
            .items_center()
            .justify_center()
            .h(px(42.))
            .px(px(17.))
            .rounded(px(11.))
            .border_1()
            .when(can_cancel, |el| {
                el.bg(rgb(DANGER_BG))
                    .border_color(rgb(DANGER_BORDER))
                    .cursor_pointer()
                    .hover(|s| s.bg(rgb(0x3A1E29)).border_color(rgb(0x7E3A4B)))
                    .active(|s| s.bg(rgb(0x211219)))
                    .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                        this.cancel_run(cx);
                    }))
            })
            .when(!can_cancel, |el| {
                el.bg(rgb(0x121720)).border_color(rgb(0x1D2632))
            })
            .child(
                div()
                    .text_size(px(12.5))
                    .font_weight(FontWeight::SEMIBOLD)
                    .text_color(rgb(if can_cancel { 0xFFA3B3 } else { TEXT_FAINT }))
                    .child(if cancelling { "Force Stop" } else { "Cancel" }),
            );

        let status_right = match self.phase {
            RunPhase::Running | RunPhase::Cancelling => {
                let secs = self
                    .start_instant
                    .map(|i| i.elapsed().as_secs_f64())
                    .unwrap_or(0.0);
                format!("Elapsed {}", format_clock(secs))
            }
            RunPhase::Completed => self
                .done_summary
                .as_ref()
                .map(|s| format!("Finished in {:.1}s", s.elapsed_s))
                .unwrap_or_else(|| "Finished".to_string()),
            RunPhase::Failed => "See error below".to_string(),
            RunPhase::Cancelled => "Process stopped".to_string(),
            RunPhase::Idle => "Local · no audio leaves your Mac".to_string(),
        };

        let pending_prompt = self.pending_download_model.map(|pending| {
            let prompt = format!(
                "{} ({}) is not downloaded yet. Download from {} and separate?",
                pending.label(),
                model_download_size_label(pending.cli_value()),
                self.mlx_hf_repo
            );
            div()
                .w_full()
                .flex()
                .flex_col()
                .gap(px(9.))
                .px(px(12.))
                .py(px(10.))
                .rounded(px(10.))
                .bg(rgb(0x1B160C))
                .border_1()
                .border_color(rgb(0x4B3B1C))
                .child(
                    div()
                        .text_size(px(11.5))
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_color(rgb(ACCENT))
                        .child(prompt),
                )
                .child(
                    div()
                        .flex()
                        .flex_row()
                        .items_center()
                        .justify_end()
                        .gap(px(7.))
                        .child(subtle_button(
                            ("pending-cancel", 0),
                            "Cancel",
                            !busy,
                            cx.listener(|this, _: &ClickEvent, _, cx| {
                                this.cancel_pending_download(cx);
                            }),
                        ))
                        .child(primary_button(
                            ("pending-download-separate", 1),
                            "Download & Separate",
                            cx.listener(|this, _: &ClickEvent, _, cx| {
                                this.confirm_download_and_separate(cx);
                            }),
                        )),
                )
                .into_any_element()
        });

        card()
            .p(px(12.))
            .gap(px(10.))
            .child(
                div()
                    .flex()
                    .flex_row()
                    .items_center()
                    .gap(px(9.))
                    .child(separate_button)
                    .child(cancel_button)
                    .child(div().flex_1())
                    .child(
                        div()
                            .text_size(px(10.5))
                            .text_color(rgb(TEXT_MUTED))
                            .child(status_right),
                    ),
            )
            .child(self.render_progress_block())
            .when_some(pending_prompt, |el, prompt| el.child(prompt))
            .when_some(self.error_message.clone(), |el, message| {
                el.child(
                    div()
                        .w_full()
                        .flex()
                        .flex_row()
                        .items_start()
                        .gap(px(9.))
                        .px(px(12.))
                        .py(px(9.))
                        .rounded(px(10.))
                        .bg(rgb(DANGER_BG))
                        .border_1()
                        .border_color(rgb(DANGER_BORDER))
                        .child(
                            div()
                                .mt(px(4.))
                                .size(px(6.))
                                .flex_shrink_0()
                                .rounded_full()
                                .bg(rgb(DANGER)),
                        )
                        .child(
                            div()
                                .flex_1()
                                .min_w_0()
                                .text_size(px(11.5))
                                .text_color(rgb(DANGER_TEXT))
                                .child(message),
                        ),
                )
            })
    }

    fn render_progress_block(&self) -> impl IntoElement {
        let (title, fraction, window_chip, eta_text, caption, fill_color) = match self.phase {
            RunPhase::Idle => (
                "Ready".to_string(),
                0.0_f32,
                "No active job".to_string(),
                "ETA —".to_string(),
                self.stage_message.clone(),
                ACCENT,
            ),
            RunPhase::Running => {
                let fraction = staged_fraction(&self.stage, self.window, self.total_windows);
                let window_chip = if self.total_windows > 0 {
                    format!("Window {} / {}", self.window, self.total_windows)
                } else {
                    "Preparing engine…".to_string()
                };
                let eta = match compute_eta(
                    self.progress_elapsed_s,
                    self.window,
                    self.total_windows,
                ) {
                    Some(v) => format!("ETA {}", format_clock(v)),
                    None => "ETA —".to_string(),
                };
                (
                    stage_label(&self.stage, self.phase),
                    fraction,
                    window_chip,
                    eta,
                    self.stage_message.clone(),
                    ACCENT,
                )
            }
            RunPhase::Cancelling => {
                let fraction = staged_fraction(&self.stage, self.window, self.total_windows);
                let window_chip = if self.total_windows > 0 {
                    format!("Window {} / {}", self.window, self.total_windows)
                } else {
                    "Stopping…".to_string()
                };
                (
                    "Cancelling".to_string(),
                    fraction,
                    window_chip,
                    "ETA —".to_string(),
                    self.stage_message.clone(),
                    DANGER,
                )
            }
            RunPhase::Completed => {
                let summary = self.done_summary.clone();
                let caption = match &summary {
                    Some(s) => format!(
                        "{} stems written · {} silent skipped · {:.1}s",
                        s.written, s.skipped, s.elapsed_s
                    ),
                    None => "Stems written to the output folder.".to_string(),
                };
                let chip = match &summary {
                    Some(s) => format!("{} written · {} skipped", s.written, s.skipped),
                    None => "Complete".to_string(),
                };
                (
                    "Separation complete".to_string(),
                    1.0,
                    chip,
                    "ETA 0:00".to_string(),
                    caption,
                    SUCCESS,
                )
            }
            RunPhase::Failed => {
                let fraction = staged_fraction(&self.stage, self.window, self.total_windows);
                let chip = if self.total_windows > 0 {
                    format!("Window {} / {}", self.window, self.total_windows)
                } else {
                    "Stopped".to_string()
                };
                (
                    "Separation failed".to_string(),
                    fraction,
                    chip,
                    "ETA —".to_string(),
                    self.stage_message.clone(),
                    DANGER,
                )
            }
            RunPhase::Cancelled => (
                "Cancelled".to_string(),
                0.0_f32,
                "Process stopped".to_string(),
                "ETA —".to_string(),
                "The MLX process was terminated.".to_string(),
                TEXT_MUTED,
            ),
        };

        let is_active = self.is_busy();
        let elapsed_secs = match self.phase {
            RunPhase::Running | RunPhase::Cancelling => self
                .start_instant
                .map(|i| i.elapsed().as_secs_f64())
                .unwrap_or(0.0),
            RunPhase::Completed => self
                .done_summary
                .as_ref()
                .map(|s| s.elapsed_s)
                .unwrap_or(0.0),
            _ => self
                .start_instant
                .map(|i| i.elapsed().as_secs_f64())
                .unwrap_or(0.0),
        };
        let pct = (fraction * 100.0).round().clamp(0.0, 100.0) as u32;
        let display_fraction = if is_active {
            fraction.max(0.015)
        } else {
            fraction
        };
        let title_color = match self.phase {
            RunPhase::Failed => DANGER,
            RunPhase::Completed => SUCCESS,
            RunPhase::Running | RunPhase::Cancelling => TEXT_PRIMARY,
            _ => TEXT_SECONDARY,
        };

        div()
            .flex()
            .flex_col()
            .gap(px(7.))
            .px(px(12.))
            .py(px(9.))
            .rounded(px(11.))
            .bg(rgb(BG_WELL))
            .border_1()
            .border_color(rgb(0x1B2430))
            .child(
                div()
                    .flex()
                    .flex_row()
                    .items_center()
                    .gap(px(8.))
                    .child(
                        div()
                            .size(px(7.))
                            .rounded_full()
                            .bg(rgb(match self.phase {
                                RunPhase::Running => ACCENT,
                                RunPhase::Cancelling => DANGER,
                                RunPhase::Completed => SUCCESS,
                                RunPhase::Failed => DANGER,
                                _ => TEXT_FAINT,
                            })),
                    )
                    .child(
                        div()
                            .text_size(px(12.5))
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(rgb(title_color))
                            .child(title),
                    )
                    .child(
                        div()
                            .px(px(7.))
                            .py(px(2.))
                            .rounded(px(5.))
                            .bg(rgb(0x141C27))
                            .border_1()
                            .border_color(rgb(0x202B3A))
                            .font_family("Menlo")
                            .text_size(px(10.))
                            .text_color(rgb(TEXT_SECONDARY))
                            .child(window_chip),
                    )
                    .child(div().flex_1())
                    .child(
                        div()
                            .font_family("Menlo")
                            .text_size(px(10.5))
                            .text_color(rgb(TEXT_SECONDARY))
                            .child(format!("Elapsed {}", format_clock(elapsed_secs))),
                    )
                    .child(
                        div()
                            .font_family("Menlo")
                            .text_size(px(10.5))
                            .text_color(rgb(TEXT_MUTED))
                            .child(eta_text),
                    ),
            )
            .child(
                div()
                    .w_full()
                    .h(px(6.))
                    .rounded_full()
                    .bg(rgb(0x19222E))
                    .overflow_hidden()
                    .child(
                        div()
                            .h_full()
                            .rounded_full()
                            .bg(rgb(fill_color))
                            .w(relative(display_fraction)),
                    ),
            )
            .child(
                div()
                    .flex()
                    .flex_row()
                    .items_center()
                    .gap(px(8.))
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .text_size(px(10.5))
                            .text_color(rgb(TEXT_MUTED))
                            .truncate()
                            .child(caption),
                    )
                    .child(
                        div()
                            .font_family("Menlo")
                            .text_size(px(10.5))
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(rgb(match self.phase {
                                RunPhase::Completed => SUCCESS,
                                RunPhase::Failed => DANGER,
                                RunPhase::Running | RunPhase::Cancelling => ACCENT,
                                _ => TEXT_FAINT,
                            }))
                            .child(format!("{pct}%")),
                    ),
            )
    }

    fn render_results_card(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let busy = self.is_busy();
        let written: Vec<(usize, &StemEntry)> = self
            .results
            .iter()
            .enumerate()
            .filter(|(_, e)| !e.skipped)
            .collect();
        let skipped: Vec<&StemEntry> = self.results.iter().filter(|e| e.skipped).collect();
        let out_dir = self
            .done_summary
            .as_ref()
            .map(|s| s.out_dir.clone())
            .or_else(|| self.effective_out_dir())
            .unwrap_or_else(|| PathBuf::from("."));
        let header_meta = match &self.done_summary {
            Some(s) => format!(
                "{} written · {} skipped · {:.1}s",
                s.written, s.skipped, s.elapsed_s
            ),
            None => format!("{} stems received", written.len()),
        };

        card()
            .p(px(14.))
            .gap(px(10.))
            .child(
                div()
                    .flex()
                    .flex_row()
                    .items_center()
                    .gap(px(10.))
                    .child(
                        div()
                            .text_size(px(13.5))
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(rgb(TEXT_PRIMARY))
                            .child("Results"),
                    )
                    .child(
                        div()
                            .text_size(px(10.5))
                            .text_color(rgb(TEXT_MUTED))
                            .child(header_meta),
                    )
                    .child(div().flex_1())
                    .child(subtle_button(
                        ("open-folder", 0),
                        "Open Folder",
                        !busy && self.done_summary.is_some(),
                        cx.listener({
                            let out_dir = out_dir.clone();
                            move |this, _: &ClickEvent, _, _| {
                                this.open_folder(&out_dir);
                            }
                        }),
                    )),
            )
            .child(divider())
            .when(written.is_empty() && !skipped.is_empty(), |el| {
                el.child(
                    div()
                        .py(px(4.))
                        .text_size(px(11.5))
                        .text_color(rgb(TEXT_MUTED))
                        .child("All selected stems were silent and skipped."),
                )
            })
            .child(
                div()
                    .flex()
                    .flex_col()
                    .children(written.into_iter().map(|(index, entry)| {
                        self.render_stem_row(index, entry, cx)
                    })),
            )
            .when(!skipped.is_empty(), |el| {
                let names: Vec<&str> = skipped.iter().map(|e| e.label.as_str()).collect();
                el.child(
                    div()
                        .w_full()
                        .flex()
                        .flex_row()
                        .items_center()
                        .gap(px(8.))
                        .px(px(10.))
                        .py(px(8.))
                        .rounded(px(9.))
                        .bg(rgb(0x0D1218))
                        .border_1()
                        .border_color(rgb(0x1B2430))
                        .child(
                            div()
                                .flex_shrink_0()
                                .px(px(5.))
                                .py(px(1.))
                                .rounded(px(4.))
                                .bg(rgb(0x1A2330))
                                .font_family("Menlo")
                                .text_size(px(9.5))
                                .font_weight(FontWeight::SEMIBOLD)
                                .text_color(rgb(TEXT_SECONDARY))
                                .child(format!("{} skipped", skipped.len())),
                        )
                        .child(
                            div()
                                .flex_1()
                                .min_w_0()
                                .text_size(px(10.5))
                                .text_color(rgb(TEXT_MUTED))
                                .child(format!(
                                    "Silent below −55 dBFS RMS: {}",
                                    names.join(", ")
                                )),
                        ),
                )
            })
    }

    fn render_stem_row(
        &self,
        index: usize,
        entry: &StemEntry,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let playing = entry
            .path
            .as_ref()
            .map(|p| self.is_path_playing(p))
            .unwrap_or(false);
        let ext = entry
            .path
            .as_ref()
            .and_then(|p| p.extension())
            .and_then(|e| e.to_str())
            .map(|e| e.to_ascii_uppercase())
            .unwrap_or_else(|| self.format.label().to_string());
        let path_for_play = entry.path.clone();
        let path_for_reveal = entry.path.clone();
        let can_play = path_for_play.is_some();
        let rms_text = format_db_level(entry.rms_db);
        let peak_text = format_db_level(entry.peak_db);
        let fraction = level_fraction(entry.rms_db);

        div()
            .id(("result-row", index))
            .flex()
            .flex_row()
            .items_center()
            .gap(px(12.))
            .py(px(8.))
            .child(
                div()
                    .w(px(3.))
                    .h(px(28.))
                    .rounded_full()
                    .bg(rgb(entry.color)),
            )
            .child(
                div()
                    .w(px(118.))
                    .flex_shrink_0()
                    .flex()
                    .flex_col()
                    .gap(px(1.))
                    .child(
                        div()
                            .text_size(px(12.5))
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(rgb(TEXT_PRIMARY))
                            .child(entry.label.clone()),
                    )
                    .child(
                        div()
                            .text_size(px(9.5))
                            .font_family("Menlo")
                            .text_color(rgb(TEXT_MUTED))
                            .child(format!("{}.{}", entry.name, ext.to_ascii_lowercase())),
                    ),
            )
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .flex()
                    .flex_col()
                    .gap(px(5.))
                    .child(
                        div()
                            .flex()
                            .flex_row()
                            .items_center()
                            .justify_between()
                            .gap(px(8.))
                            .child(
                                div()
                                    .font_family("Menlo")
                                    .text_size(px(10.))
                                    .text_color(rgb(TEXT_SECONDARY))
                                    .child(format!("RMS {rms_text}")),
                            )
                            .child(
                                div()
                                    .font_family("Menlo")
                                    .text_size(px(10.))
                                    .text_color(rgb(TEXT_MUTED))
                                    .child(format!("Peak {peak_text}")),
                            ),
                    )
                    .child(
                        div()
                            .w_full()
                            .h(px(4.))
                            .rounded_full()
                            .bg(rgb(0x1A222D))
                            .overflow_hidden()
                            .child(
                                div()
                                    .h_full()
                                    .rounded_full()
                                    .bg(rgb(entry.color))
                                    .w(relative(fraction)),
                            ),
                    ),
            )
            .child(
                div()
                    .id(("play", index))
                    .flex()
                    .flex_row()
                    .items_center()
                    .justify_center()
                    .gap(px(5.))
                    .h(px(30.))
                    .px(px(13.))
                    .rounded_full()
                    .border_1()
                    .when(playing, |el| {
                        el.bg(rgb(TEAL_BG)).border_color(rgb(TEAL_BORDER))
                    })
                    .when(!playing, |el| {
                        el.bg(rgb(BG_BUTTON)).border_color(rgb(BORDER_STRONG))
                    })
                    .when(can_play, |el| {
                        el.cursor_pointer().on_click(cx.listener(
                            move |this, _: &ClickEvent, _, cx| {
                                this.toggle_play(index);
                                cx.notify();
                            },
                        ))
                    })
                    .child(
                        div()
                            .size(px(6.))
                            .rounded(px(1.5))
                            .bg(rgb(if playing { TEAL } else { TEXT_SECONDARY })),
                    )
                    .child(
                        div()
                            .text_size(px(11.))
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(rgb(if playing { TEAL } else { TEXT_PRIMARY }))
                            .child(if playing { "Stop" } else { "Play" }),
                    ),
            )
            .child(subtle_button(
                ("reveal", index),
                "Reveal",
                path_for_reveal.is_some(),
                cx.listener(move |this, _: &ClickEvent, _, cx| {
                    if let Some(path) = &path_for_reveal {
                        this.reveal_path(path);
                    }
                    cx.notify();
                }),
            ))
    }

    fn render_footer(&self) -> impl IntoElement {
        let (engine_text, engine_color) = match &self.root_path {
            Some(root) => (format!("Engine root: {}", pretty_path(root)), TEXT_FAINT),
            None => (
                "Engine root not found — set DEFORMER_STEMS_ROOT to your deformer-stems checkout."
                    .to_string(),
                DANGER,
            ),
        };
        div()
            .w_full()
            .flex()
            .flex_col()
            .items_center()
            .gap(px(4.))
            .pt(px(4.))
            .child(
                div()
                    .text_size(px(10.))
                    .text_color(rgb(TEXT_FAINT))
                    .child(format!(
                        "DeFormer Studio v{APP_VERSION} · Audio is processed locally with Apple MLX fp16 · nothing is uploaded"
                    )),
            )
            .child(
                div()
                    .text_size(px(9.5))
                    .font_family("Menlo")
                    .text_color(rgb(engine_color))
                    .truncate()
                    .child(engine_text),
            )
    }
}

/// A small contextual hint under the input card when the output location is custom.
fn parent_hint(input: &Path) -> Option<String> {
    let stem = input.file_stem()?.to_string_lossy().into_owned();
    Some(format!(
        "Default naming: <input folder>/{stem} - deformer stems/ — choose any folder to override."
    ))
}

// ---------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------

fn main() {
    Application::new().run(|cx: &mut App| {
        let bounds = Bounds::centered(None, size(px(760.), px(680.)), cx);
        cx.on_window_closed(|cx| {
            if cx.windows().is_empty() {
                cx.quit();
            }
        })
        .detach();

        cx.open_window(
            WindowOptions {
                window_bounds: Some(WindowBounds::Windowed(bounds)),
                window_min_size: Some(size(px(640.), px(520.))),
                titlebar: Some(gpui::TitlebarOptions {
                    title: Some(SharedString::from("DeFormer Studio")),
                    ..Default::default()
                }),
                ..Default::default()
            },
            |window, cx| cx.new(|cx| DeFormerApp::new(window, cx)),
        )
        .expect("failed to open DeFormer Studio window");
        cx.activate(true);
    });
}
