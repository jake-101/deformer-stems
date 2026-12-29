mod backend;
mod preferences;

use backend::{
    augmented_path, compute_eta, default_output_dir, format_audio_extensions, format_clock,
    format_db_level, is_supported_audio, level_fraction, parse_progress_line,
    resolve_backend_launch, signal_process_group, spawn_backend, spawn_download, staged_fraction,
    stem_spec, stop_child, BackendEvent, BackendMsg, FissionQuality, ModelId, OutputFormat,
    OverlapPreset, RunningBackend, SeparateOptions, StemSpec,
};
use gpui::{
    div, img, point, prelude::*, px, relative, rgb, rgba, size, AnyElement, App, Application,
    Bounds, ClickEvent, Context, Div, ExternalPaths, FocusHandle, FontWeight, Image, ImageFormat,
    KeyDownEvent, ParentElement, PathPromptOptions, Render, ScrollHandle, SharedString,
    StatefulInteractiveElement, Styled, Subscription, Task, Window, WindowAppearance, WindowBounds,
    WindowOptions,
};
use preferences::{
    bundled_venv_path, cached_model_count, clear_directory, current_home, dir_size_bytes,
    format_bytes, is_model_cached_mlx, load_preferences, mlx_cache_dir, save_preferences,
    should_show_first_run_setup, AppearancePref, Preferences, APP_NAME, APP_VERSION,
    DEFAULT_FISSION_MLX_HF_REPO, DEFAULT_MLX_HF_REPO, SILENCE_DB_CHOICES,
};
use std::cell::RefCell;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::rc::Rc;
use std::sync::mpsc::{Receiver, TryRecvError};
use std::sync::Arc;
use std::time::{Duration, Instant};

const APP_ICON_256: &[u8] = include_bytes!("../assets/AppIcon-256.png");

// ---------------------------------------------------------------------------
// HIG palette (Apple macOS Light & Dark semantic colors)
// ---------------------------------------------------------------------------

const POLL_INTERVAL_MS: u64 = 50;
const CANCEL_FORCE_KILL_AFTER: Duration = Duration::from_millis(2500);

#[derive(Clone, Copy)]
struct Theme {
    sidebar_bg: u32,
    canvas_bg: u32,
    card_bg: u32,
    card_border: u32,
    inset_bg: u32,
    button_bg: u32,
    button_hover: u32,
    button_border: u32,
    control_bg: u32,
    control_selected: u32,
    hover_fill: u32,
    text_primary: u32,
    text_secondary: u32,
    text_tertiary: u32,
    accent: u32,
    accent_hover: u32,
    accent_active: u32,
    accent_tint: u32,
    accent_border: u32,
    accent_text: u32,
    success: u32,
    danger: u32,
    danger_tint: u32,
    danger_border: u32,
    divider: u32,
    track_bg: u32,
    switch_off: u32,
    backdrop: u32,
    sheet_bg: u32,
    sheet_border: u32,
    scrollbar_thumb: u32,
}

impl Theme {
    fn light() -> Self {
        Self {
            sidebar_bg: 0xF3F3F5,
            canvas_bg: 0xFFFFFF,
            card_bg: 0xF5F5F7,
            card_border: 0x00000014,
            inset_bg: 0xFFFFFF,
            button_bg: 0xFFFFFF,
            button_hover: 0xF0F0F2,
            button_border: 0x0000001A,
            control_bg: 0xE9E9EE,
            control_selected: 0xFFFFFF,
            hover_fill: 0x0000000A,
            text_primary: 0x1D1D1F,
            text_secondary: 0x6E6E73,
            text_tertiary: 0x8E8E93,
            accent: 0x007AFF,
            accent_hover: 0x0066D6,
            accent_active: 0x0055B8,
            accent_tint: 0x007AFF1F,
            accent_border: 0x007AFF4D,
            accent_text: 0xFFFFFF,
            success: 0x28CD41,
            danger: 0xFF3B30,
            danger_tint: 0xFF3B301A,
            danger_border: 0xFF3B3040,
            divider: 0x00000014,
            track_bg: 0xE5E5EA,
            switch_off: 0xC7C7CC,
            backdrop: 0x00000040,
            sheet_bg: 0xFFFFFF,
            sheet_border: 0x0000001F,
            scrollbar_thumb: 0x0000004D,
        }
    }

    fn dark() -> Self {
        Self {
            sidebar_bg: 0x232326,
            canvas_bg: 0x1C1C1E,
            card_bg: 0x262629,
            card_border: 0xFFFFFF17,
            inset_bg: 0x1E1E21,
            button_bg: 0x333336,
            button_hover: 0x3D3D41,
            button_border: 0xFFFFFF17,
            control_bg: 0x1B1B1E,
            control_selected: 0x4A4A4E,
            hover_fill: 0xFFFFFF0F,
            text_primary: 0xF5F5F7,
            text_secondary: 0x98989D,
            text_tertiary: 0x636366,
            accent: 0x0A84FF,
            accent_hover: 0x409CFF,
            accent_active: 0x0A6FDE,
            accent_tint: 0x0A84FF2E,
            accent_border: 0x0A84FF73,
            accent_text: 0xFFFFFF,
            success: 0x30D158,
            danger: 0xFF453A,
            danger_tint: 0xFF453A26,
            danger_border: 0xFF453A55,
            divider: 0xFFFFFF17,
            track_bg: 0x3A3A3C,
            switch_off: 0x4A4A4E,
            backdrop: 0x00000073,
            sheet_bg: 0x2C2C2E,
            sheet_border: 0xFFFFFF1F,
            scrollbar_thumb: 0xFFFFFF59,
        }
    }

    fn for_dark(dark: bool) -> Self {
        if dark {
            Self::dark()
        } else {
            Self::light()
        }
    }
}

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
    Settings,
    About,
    FirstRunSetup,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SettingsTab {
    General,
    ModelsCache,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RepoField {
    Fission,
    Deformer,
}

#[derive(Clone, Debug)]
struct DownloadProgress {
    bytes_downloaded: u64,
    bytes_total: Option<u64>,
    percent: Option<f64>,
    file_index: usize,
    file_count: usize,
    filename: Option<String>,
    message: String,
    model_label: String,
    repository: String,
}

impl DownloadProgress {
    fn overall_fraction(&self) -> f32 {
        if self.file_count > 0 {
            let pct = self.percent.unwrap_or(0.0).clamp(0.0, 100.0);
            ((self.file_index.saturating_sub(1) as f64 + pct / 100.0) / self.file_count as f64)
                .clamp(0.0, 1.0) as f32
        } else if let Some(total) = self.bytes_total.filter(|total| *total > 0) {
            (self.bytes_downloaded as f64 / total as f64).clamp(0.0, 1.0) as f32
        } else {
            0.0
        }
    }

    fn percent_label(&self) -> String {
        format!("{}%", (self.overall_fraction() * 100.0).round() as u32)
    }

    fn bytes_label(&self) -> String {
        match self.bytes_total {
            Some(total) if total > 0 => format!(
                "{} / {}",
                format_bytes(self.bytes_downloaded),
                format_bytes(total)
            ),
            _ => format!("{} downloaded", format_bytes(self.bytes_downloaded)),
        }
    }
}

struct StemLabApp {
    input_path: Option<PathBuf>,
    custom_out_dir: Option<PathBuf>,
    model: ModelId,
    quality: FissionQuality,
    overlap: OverlapPreset,
    format: OutputFormat,
    skip_silent: bool,
    save_ir: bool,
    silence_db: f64,
    fission_hf_repo: String,
    mlx_hf_repo: String,
    selected_stems: [Vec<String>; 5],

    modal: Modal,
    prefs: Preferences,
    draft: Preferences,
    prefs_error: Option<String>,
    cache_path: Option<PathBuf>,
    cache_bytes: u64,
    cached_models: [bool; 5],
    editing_repo: Option<RepoField>,
    settings_tab: SettingsTab,
    os_appearance: WindowAppearance,
    focus_handle: FocusHandle,
    app_icon: Arc<Image>,
    project_env: Option<PathBuf>,

    download_active: bool,
    download_state: Option<DownloadProgress>,
    download_error: Option<String>,
    pending_download_model: Option<ModelId>,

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
    settings_scroll: ScrollHandle,
    last_main_scroll: (f32, f32),
    last_settings_scroll: (f32, f32),

    _poll_task: Task<()>,
    _subscriptions: Vec<Subscription>,
}

fn all_stems_for(model: ModelId) -> Vec<String> {
    model
        .available_stems()
        .iter()
        .map(|spec| spec.cli_name.to_string())
        .collect()
}

fn cached_flags(cache_dir: Option<&Path>) -> [bool; 5] {
    let mut flags = [false; 5];
    if let Some(dir) = cache_dir {
        for model in ModelId::ALL {
            flags[model.index()] = is_model_cached_mlx(dir, model.cli_value());
        }
    }
    flags
}

impl StemLabApp {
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
        let cache_bytes = cache_path.as_deref().map(dir_size_bytes).unwrap_or(0);
        let cached_models = cached_flags(cache_path.as_deref());
        let first_run_modal = if should_show_first_run_setup(&prefs, cache_path.as_deref()) {
            Modal::FirstRunSetup
        } else {
            Modal::None
        };
        let focus_handle = cx.focus_handle();
        if first_run_modal != Modal::None {
            window.focus(&focus_handle);
        }
        let os_appearance = window.appearance();
        let app_icon = Arc::new(Image::from_bytes(
            ImageFormat::Png,
            APP_ICON_256.to_vec(),
        ));

        let processes = Rc::new(RefCell::new(Processes::default()));
        let quit_registry = processes.clone();
        let quit_sub = cx.on_app_quit(move |_, _| {
            let registry = quit_registry.clone();
            async move {
                registry.borrow_mut().kill_all();
            }
        });

        let this_for_appearance = cx.entity().downgrade();
        let appearance_sub = window.observe_window_appearance(move |window, cx| {
            let next = window.appearance();
            let _ = this_for_appearance.update(cx, |app, cx| {
                if app.os_appearance != next {
                    app.os_appearance = next;
                    cx.notify();
                }
            });
        });

        let poll_task = cx.spawn_in(window, async move |this, cx| loop {
            cx.background_executor()
                .timer(Duration::from_millis(POLL_INTERVAL_MS))
                .await;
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

        let selected_stems = [
            all_stems_for(ModelId::FissionSmall),
            all_stems_for(ModelId::FissionLarge),
            all_stems_for(ModelId::FissionDereverb),
            all_stems_for(ModelId::DeformerS),
            all_stems_for(ModelId::DeformerM),
        ];

        Self {
            input_path: None,
            custom_out_dir: None,
            model: prefs.model_id(),
            quality: prefs.quality_preset(),
            overlap: prefs.overlap_preset(),
            format: prefs.format_preset(),
            skip_silent: prefs.auto_skip_silent,
            save_ir: false,
            silence_db: prefs.silence_db,
            fission_hf_repo: prefs.fission_hf_repo.clone(),
            mlx_hf_repo: prefs.mlx_hf_repo.clone(),
            selected_stems,
            modal: first_run_modal,
            draft: prefs.clone(),
            prefs_error: None,
            cache_path,
            cache_bytes,
            cached_models,
            editing_repo: None,
            settings_tab: SettingsTab::General,
            os_appearance,
            focus_handle,
            app_icon,
            project_env,
            download_active: false,
            download_state: None,
            download_error: None,
            pending_download_model: None,
            prefs,
            phase: RunPhase::Idle,
            stage: "ready".into(),
            stage_message: "Choose an audio file to begin.".into(),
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
            settings_scroll: ScrollHandle::new(),
            last_main_scroll: (0.0, 0.0),
            last_settings_scroll: (0.0, 0.0),
            _poll_task: poll_task,
            _subscriptions: vec![quit_sub, appearance_sub],
        }
    }

    fn is_busy(&self) -> bool {
        matches!(self.phase, RunPhase::Running | RunPhase::Cancelling)
    }

    fn is_locked(&self) -> bool {
        self.is_busy() || self.download_active
    }

    fn needs_animation(&self) -> bool {
        self.is_busy() || self.download_active || self.processes.borrow().afplay.is_some()
    }

    fn effective_appearance(&self) -> AppearancePref {
        if self.modal == Modal::Settings {
            self.draft.appearance_pref()
        } else {
            self.prefs.appearance_pref()
        }
    }

    fn is_dark(&self) -> bool {
        match self.effective_appearance() {
            AppearancePref::Light => false,
            AppearancePref::Dark => true,
            AppearancePref::System => matches!(
                self.os_appearance,
                WindowAppearance::Dark | WindowAppearance::VibrantDark
            ),
        }
    }

    fn is_model_cached(&self, model: ModelId) -> bool {
        self.cached_models[model.index()]
    }

    fn refresh_cache_info(&mut self) {
        self.cache_path = mlx_cache_dir();
        self.cache_bytes = self.cache_path.as_deref().map(dir_size_bytes).unwrap_or(0);
        self.cached_models = cached_flags(self.cache_path.as_deref());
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

    fn is_stem_selected(&self, model: ModelId, cli_name: &str) -> bool {
        self.selected_stems[model.index()]
            .iter()
            .any(|name| name == cli_name)
    }

    fn selected_stems_for(&self, model: ModelId) -> Vec<String> {
        let selected = &self.selected_stems[model.index()];
        model
            .available_stems()
            .iter()
            .filter(|spec| selected.iter().any(|name| name == spec.cli_name))
            .map(|spec| spec.cli_name.to_string())
            .collect()
    }

    fn toggle_stem(&mut self, model: ModelId, cli_name: &str) {
        let list = &mut self.selected_stems[model.index()];
        if let Some(pos) = list.iter().position(|name| name == cli_name) {
            list.remove(pos);
        } else {
            list.push(cli_name.to_string());
        }
    }

    fn select_all_stems(&mut self, model: ModelId) {
        self.selected_stems[model.index()] = all_stems_for(model);
    }

    fn select_core_stems(&mut self, model: ModelId) {
        self.selected_stems[model.index()] = model
            .available_stems()
            .iter()
            .filter(|spec| spec.core)
            .map(|spec| spec.cli_name.to_string())
            .collect();
    }

    fn select_model(&mut self, model: ModelId, cx: &mut Context<Self>) {
        if self.is_locked() || self.model == model {
            return;
        }
        self.stop_playback();
        self.model = model;
        self.quality = model.default_quality();
        self.pending_download_model = None;
        self.error_message = None;
        self.backend_error = None;
        self.results.clear();
        self.done_summary = None;
        self.phase = RunPhase::Idle;
        self.stage = "ready".into();
        self.stage_message = "Choose an audio file to begin.".into();
        cx.notify();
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

        if Self::scroll_metrics_changed(&self.scroll_handle, &mut self.last_main_scroll) {
            changed = true;
        }
        if self.modal == Modal::Settings
            && Self::scroll_metrics_changed(&self.settings_scroll, &mut self.last_settings_scroll)
        {
            changed = true;
        }

        changed
    }

    fn scroll_metrics_changed(handle: &ScrollHandle, last: &mut (f32, f32)) -> bool {
        let y: f32 = handle.offset().y.into();
        let max: f32 = handle.max_offset().height.into();
        if (y - last.0).abs() > 0.05 || (max - last.1).abs() > 0.05 {
            *last = (y, max);
            true
        } else {
            false
        }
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
                        let label = ModelId::from_cli_value(&model)
                            .map(|m| m.download_label().to_string())
                            .unwrap_or_else(|| model.clone());
                        state.model_label = label.clone();
                        state.message = match percent {
                            Some(pct) => format!("Downloading {label} · {filename} — {pct:.0}%"),
                            None => format!("Downloading {label} · {filename}…"),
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
                let label = if name == "ir" {
                    "IR".to_string()
                } else {
                    match stem_spec(&name) {
                        Some(spec) => spec.label.to_string(),
                        None => name.clone(),
                    }
                };
                self.results.push(StemEntry {
                    name,
                    label,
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
            if self.modal == Modal::FirstRunSetup {
                self.modal = Modal::None;
            }
            self.download_state = None;
            self.download_error = None;
            self.backend_error = None;
            self.done_summary = None;
            self.error_message = None;
            self.refresh_cache_info();
            self.stage = "ready".into();
            self.stage_message = "Model weights ready — drop an audio file to begin.".into();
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
            self.download_error = Some(message.clone());
            self.download_state = None;
            self.backend_error = None;
            if self.modal != Modal::FirstRunSetup {
                self.error_message = Some(message);
            }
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
        self.stage_message = "Ready — press Separate to run Apple MLX on-device.".into();
        self.window = 0;
        self.total_windows = 0;
        self.progress_elapsed_s = 0.0;
        self.start_instant = None;
        self.cancel_instant = None;
        self.force_killed = false;
        self.pending_download_model = None;
    }

    fn handle_drop(&mut self, paths: &ExternalPaths) {
        if self.is_busy() || self.download_active {
            return;
        }
        let dropped: Vec<PathBuf> = paths.paths().to_vec();
        for path in dropped {
            if path.is_dir() {
                continue;
            }
            self.set_input(path);
            break;
        }
    }

    fn choose_input(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.is_locked() {
            return;
        }
        let rx = cx.prompt_for_paths(PathPromptOptions {
            files: true,
            directories: false,
            multiple: false,
            prompt: Some(SharedString::from("Choose Audio File")),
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
        if self.is_locked() {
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
                        if !this.is_locked() {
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
        if self.is_locked() {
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
        if self.is_locked() {
            return;
        }
        let Some(input) = self.input_path.clone() else {
            self.error_message = Some("Choose an audio file first.".into());
            cx.notify();
            return;
        };
        let stems = self.selected_stems_for(self.model);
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
            self.stage_message = "Preparing Apple MLX runtime (first run only)…".into();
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
            quality: self.quality,
            overlap: self.overlap,
            format: self.format,
            stems,
            save_ir: self.save_ir,
            skip_silent: self.skip_silent,
            silence_db: self.silence_db,
            fission_hf_repo: Some(self.fission_hf_repo.clone()),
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

    // -- Sheets / downloads ----------------------------------------------

    fn skip_first_run(&mut self, cx: &mut Context<Self>) {
        if self.download_active {
            return;
        }
        self.modal = Modal::None;
        self.download_error = None;
        self.stage = "ready".into();
        self.stage_message =
            "Ready — choose an audio file when you are set. No model weights were downloaded."
                .into();
        cx.notify();
    }

    fn start_model_download(&mut self, model: ModelId, cx: &mut Context<Self>) {
        if self.is_locked() {
            return;
        }
        self.start_first_run_download(vec![model.cli_value().to_string()], cx);
    }

    fn start_first_run_download(&mut self, models: Vec<String>, cx: &mut Context<Self>) {
        if self.is_locked() {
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
            .map(|model| {
                ModelId::from_cli_value(model)
                    .map(|m| m.download_label().to_string())
                    .unwrap_or_else(|| model.clone())
            })
            .collect::<Vec<_>>()
            .join(" + ");
        let parsed: Vec<ModelId> = models
            .iter()
            .filter_map(|model| ModelId::from_cli_value(model))
            .collect();
        let has_fission = parsed.iter().any(|m| m.is_fission());
        let has_deformer = parsed.iter().any(|m| m.is_deformer());
        let repository = match (has_fission, has_deformer) {
            (true, true) => format!("{} + {}", self.fission_hf_repo, self.mlx_hf_repo),
            (true, false) => self.fission_hf_repo.clone(),
            (false, true) => self.mlx_hf_repo.clone(),
            _ => self.fission_hf_repo.clone(),
        };
        self.download_error = None;
        self.backend_error = None;
        self.stderr_tail.clear();
        self.done_summary = None;
        self.error_message = None;
        self.download_state = Some(DownloadProgress {
            bytes_downloaded: 0,
            bytes_total: None,
            percent: None,
            file_index: 0,
            file_count: 0,
            filename: None,
            message: format!("Preparing to download {labels} from {repository}…"),
            model_label: labels.clone(),
            repository,
        });
        self.download_active = true;
        match spawn_download(
            &uv,
            &models,
            &root,
            &self.path_env,
            self.project_env.as_deref(),
            Some(&self.fission_hf_repo),
            Some(&self.mlx_hf_repo),
        ) {
            Ok(RunningBackend { pid, rx }) => {
                self.processes.borrow_mut().backend_pgid = Some(pid);
                self.backend_rx = Some(rx);
            }
            Err(message) => {
                self.download_active = false;
                self.download_state = None;
                self.download_error = Some(message.clone());
                if self.modal != Modal::FirstRunSetup {
                    self.error_message = Some(message);
                }
            }
        }
        cx.notify();
    }

    fn open_preferences(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.is_locked() {
            return;
        }
        self.draft = self.prefs.clone();
        self.prefs_error = None;
        self.editing_repo = None;
        self.settings_tab = SettingsTab::General;
        self.settings_scroll.set_offset(point(px(0.), px(0.)));
        self.last_settings_scroll = (0.0, 0.0);
        self.refresh_cache_info();
        self.modal = Modal::Settings;
        window.focus(&self.focus_handle);
        cx.notify();
    }

    fn open_about(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.download_active {
            return;
        }
        self.editing_repo = None;
        self.modal = Modal::About;
        window.focus(&self.focus_handle);
        cx.notify();
    }

    fn close_modal(&mut self, cx: &mut Context<Self>) {
        self.modal = Modal::None;
        self.editing_repo = None;
        self.prefs_error = None;
        cx.notify();
    }

    fn handle_key_down(&mut self, event: &KeyDownEvent, cx: &mut Context<Self>) {
        if self.modal == Modal::None {
            return;
        }
        let key = event.keystroke.key.as_str();
        if key == "escape" {
            if self.editing_repo.is_some() {
                self.editing_repo = None;
                cx.notify();
                return;
            }
            if self.modal == Modal::FirstRunSetup {
                if !self.download_active {
                    self.modal = Modal::None;
                    self.download_error = None;
                    cx.notify();
                }
                return;
            }
            self.modal = Modal::None;
            self.prefs_error = None;
            cx.notify();
            return;
        }
        if self.modal != Modal::Settings || self.editing_repo.is_none() {
            return;
        }
        match key {
            "backspace" => {
                let field = match self.editing_repo {
                    Some(RepoField::Fission) => &mut self.draft.fission_hf_repo,
                    Some(RepoField::Deformer) => &mut self.draft.mlx_hf_repo,
                    None => return,
                };
                field.pop();
                cx.notify();
                return;
            }
            "enter" | "return" | "tab" => {
                self.editing_repo = None;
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
            if !ch.is_empty() && ch.chars().all(|c| !c.is_control()) {
                let field = match self.editing_repo {
                    Some(RepoField::Fission) => &mut self.draft.fission_hf_repo,
                    Some(RepoField::Deformer) => &mut self.draft.mlx_hf_repo,
                    None => return,
                };
                if field.len() < 160 {
                    field.push_str(ch);
                    cx.notify();
                }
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
                self.prefs_error = Some(format!("Could not create {}: {err}", path.display()));
                cx.notify();
                return;
            }
        }
        self.open_folder(&path);
        cx.notify();
    }

    fn clear_model_cache(&mut self, cx: &mut Context<Self>) {
        if self.is_locked() {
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
        self.model = self.prefs.model_id();
        self.quality = self.prefs.quality_preset();
        self.overlap = self.prefs.overlap_preset();
        self.format = self.prefs.format_preset();
        self.skip_silent = self.prefs.auto_skip_silent;
        self.silence_db = self.prefs.silence_db;
        self.fission_hf_repo = self.prefs.fission_hf_repo.clone();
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
                self.editing_repo = None;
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

impl gpui::Focusable for StemLabApp {
    fn focus_handle(&self, _cx: &App) -> FocusHandle {
        self.focus_handle.clone()
    }
}

// ---------------------------------------------------------------------------
// Small UI helpers
// ---------------------------------------------------------------------------

fn txt(
    content: impl Into<SharedString>,
    size_px: f32,
    weight: FontWeight,
    color: u32,
) -> Div {
    let content: SharedString = content.into();
    div()
        .text_size(px(size_px))
        .font_weight(weight)
        .text_color(rgb(color))
        .child(content)
}

fn mono_txt(
    content: impl Into<SharedString>,
    size_px: f32,
    weight: FontWeight,
    color: u32,
) -> Div {
    let content: SharedString = content.into();
    div()
        .font_family("Menlo")
        .text_size(px(size_px))
        .font_weight(weight)
        .text_color(rgb(color))
        .child(content)
}

fn hairline(th: &Theme) -> Div {
    div().w_full().h(px(1.)).bg(rgba(th.divider))
}

fn grouped_card(th: &Theme) -> Div {
    div()
        .w_full()
        .flex()
        .flex_col()
        .bg(rgb(th.card_bg))
        .border_1()
        .border_color(rgba(th.card_border))
        .rounded(px(10.))
        .overflow_hidden()
}

fn scroll_thumb_metrics(handle: &ScrollHandle) -> Option<(f32, f32, f32)> {
    let viewport: f32 = handle.bounds().size.height.into();
    let max_scroll: f32 = handle.max_offset().height.into();
    if viewport <= 1.0 || max_scroll <= 0.5 {
        return None;
    }
    let offset_y: f32 = handle.offset().y.into();
    let offset = (-offset_y).clamp(0.0, max_scroll);
    let content = viewport + max_scroll;
    let track_h = (viewport - 8.0).max(0.0);
    if track_h <= 1.0 {
        return None;
    }
    let min_thumb = 36.0_f32.min(track_h);
    let thumb_h = (track_h * (viewport / content)).clamp(min_thumb, track_h);
    let max_top = (track_h - thumb_h).max(0.0);
    let top = 4.0 + (offset / max_scroll) * max_top;
    Some((top, thumb_h, viewport))
}

fn render_scrollbar(handle: &ScrollHandle, th: &Theme) -> Option<AnyElement> {
    let (top, thumb_h, viewport) = scroll_thumb_metrics(handle)?;
    Some(
        div()
            .absolute()
            .top_0()
            .right(px(1.))
            .w(px(8.))
            .h(px(viewport))
            .child(
                div()
                    .absolute()
                    .top(px(top))
                    .right(px(1.))
                    .w(px(5.))
                    .h(px(thumb_h))
                    .rounded_full()
                    .bg(rgba(th.scrollbar_thumb)),
            )
            .into_any_element(),
    )
}

fn segment_track(th: &Theme) -> Div {
    div()
        .flex()
        .flex_row()
        .items_center()
        .gap(px(2.))
        .p(px(2.))
        .rounded(px(8.))
        .bg(rgb(th.control_bg))
}

fn segment_button(
    id: (&'static str, usize),
    label: impl Into<SharedString>,
    active: bool,
    enabled: bool,
    th: &Theme,
    on_click: impl Fn(&ClickEvent, &mut Window, &mut App) + 'static,
) -> impl IntoElement {
    let label: SharedString = label.into();
    let base = div()
        .id(id)
        .flex()
        .flex_row()
        .items_center()
        .justify_center()
        .h(px(24.))
        .px(px(12.))
        .rounded(px(6.))
        .text_size(px(12.))
        .font_weight(if active {
            FontWeight::SEMIBOLD
        } else {
            FontWeight::MEDIUM
        })
        .text_color(rgb(if active {
            th.text_primary
        } else if enabled {
            th.text_secondary
        } else {
            th.text_tertiary
        }))
        .child(label);
    if active {
        base.bg(rgb(th.control_selected))
    } else if enabled {
        base.cursor_pointer()
            .hover(|s| s.bg(rgb(th.button_hover)))
            .on_click(on_click)
    } else {
        base
    }
}

fn secondary_button(
    id: (&'static str, usize),
    label: impl Into<SharedString>,
    enabled: bool,
    th: &Theme,
    on_click: impl Fn(&ClickEvent, &mut Window, &mut App) + 'static,
) -> impl IntoElement {
    let label: SharedString = label.into();
    let base = div()
        .id(id)
        .flex()
        .flex_row()
        .items_center()
        .justify_center()
        .gap(px(5.))
        .h(px(28.))
        .px(px(12.))
        .rounded(px(7.))
        .bg(rgb(th.button_bg))
        .border_1()
        .border_color(rgba(th.button_border))
        .text_size(px(12.5))
        .font_weight(FontWeight::MEDIUM)
        .text_color(rgb(if enabled {
            th.text_primary
        } else {
            th.text_tertiary
        }))
        .child(label);
    if enabled {
        base.cursor_pointer()
            .hover(|s| s.bg(rgb(th.button_hover)))
            .on_click(on_click)
    } else {
        base
    }
}

fn destructive_button(
    id: (&'static str, usize),
    label: impl Into<SharedString>,
    enabled: bool,
    th: &Theme,
    on_click: impl Fn(&ClickEvent, &mut Window, &mut App) + 'static,
) -> impl IntoElement {
    let label: SharedString = label.into();
    let base = div()
        .id(id)
        .flex()
        .flex_row()
        .items_center()
        .justify_center()
        .h(px(30.))
        .px(px(14.))
        .rounded(px(7.))
        .bg(rgb(th.button_bg))
        .border_1()
        .border_color(rgba(th.danger_border))
        .text_size(px(13.))
        .font_weight(FontWeight::MEDIUM)
        .text_color(rgb(if enabled { th.danger } else { th.text_tertiary }))
        .child(label);
    if enabled {
        base.cursor_pointer()
            .hover(|s| s.bg(rgba(th.danger_tint)))
            .on_click(on_click)
    } else {
        base
    }
}

fn primary_button(
    id: (&'static str, usize),
    label: impl Into<SharedString>,
    enabled: bool,
    th: &Theme,
    on_click: impl Fn(&ClickEvent, &mut Window, &mut App) + 'static,
) -> impl IntoElement {
    let label: SharedString = label.into();
    let base = div()
        .id(id)
        .flex()
        .flex_row()
        .items_center()
        .justify_center()
        .h(px(30.))
        .px(px(18.))
        .rounded(px(7.))
        .bg(rgb(if enabled { th.accent } else { th.control_bg }))
        .text_size(px(13.))
        .font_weight(FontWeight::SEMIBOLD)
        .text_color(rgb(if enabled {
            th.accent_text
        } else {
            th.text_tertiary
        }))
        .child(label);
    if enabled {
        base.cursor_pointer()
            .hover(|s| s.bg(rgb(th.accent_hover)))
            .active(|s| s.bg(rgb(th.accent_active)))
            .on_click(on_click)
    } else {
        base
    }
}

fn toggle_switch(
    id: (&'static str, usize),
    on: bool,
    enabled: bool,
    th: &Theme,
    on_click: impl Fn(&ClickEvent, &mut Window, &mut App) + 'static,
) -> impl IntoElement {
    let base = div()
        .id(id)
        .w(px(36.))
        .h(px(20.))
        .p(px(2.))
        .rounded_full()
        .flex()
        .flex_row()
        .items_center()
        .when(on, |el| el.bg(rgb(th.accent)).justify_end())
        .when(!on, |el| el.bg(rgb(th.switch_off)).justify_start())
        .child(div().size(px(16.)).rounded_full().bg(rgb(0xFFFFFF)));
    if enabled {
        base.cursor_pointer().on_click(on_click)
    } else {
        base
    }
}

fn stem_pill(
    id: (&'static str, usize),
    label: &'static str,
    active: bool,
    enabled: bool,
    th: &Theme,
    on_click: impl Fn(&ClickEvent, &mut Window, &mut App) + 'static,
) -> impl IntoElement {
    let base = div()
        .id(id)
        .flex()
        .flex_row()
        .items_center()
        .justify_center()
        .h(px(26.))
        .px(px(11.))
        .rounded_full()
        .border_1()
        .when(active, |el| {
            el.bg(rgba(th.accent_tint))
                .border_color(rgba(th.accent_border))
        })
        .when(!active, |el| {
            el.bg(rgb(th.button_bg))
                .border_color(rgba(th.card_border))
        })
        .text_size(px(12.))
        .font_weight(if active {
            FontWeight::SEMIBOLD
        } else {
            FontWeight::MEDIUM
        })
        .text_color(rgb(if active {
            th.text_primary
        } else {
            th.text_secondary
        }))
        .child(label);
    if enabled {
        base.cursor_pointer()
            .hover(|s| s.border_color(rgba(th.accent_border)))
            .on_click(on_click)
    } else {
        base
    }
}

fn form_row(
    label: &'static str,
    hint: Option<SharedString>,
    control: impl IntoElement,
    th: &Theme,
) -> impl IntoElement {
    div()
        .flex()
        .flex_row()
        .items_center()
        .justify_between()
        .gap(px(20.))
        .px(px(16.))
        .py(px(11.))
        .child(
            div()
                .flex()
                .flex_col()
                .gap(px(2.))
                .min_w(px(150.))
                .child(txt(label, 13., FontWeight::MEDIUM, th.text_primary))
                .when_some(hint, |el, hint| {
                    el.child(txt(hint, 11., FontWeight::NORMAL, th.text_secondary))
                }),
        )
        .child(control)
}

fn form_block(
    label: &'static str,
    hint: Option<SharedString>,
    control: impl IntoElement,
    th: &Theme,
) -> impl IntoElement {
    div()
        .flex()
        .flex_col()
        .gap(px(9.))
        .px(px(16.))
        .py(px(11.))
        .child(
            div()
                .flex()
                .flex_col()
                .gap(px(2.))
                .child(txt(label, 13., FontWeight::MEDIUM, th.text_primary))
                .when_some(hint, |el, hint| {
                    el.child(txt(hint, 11., FontWeight::NORMAL, th.text_secondary))
                }),
        )
        .child(control)
}

fn waveform_mark(width: f32, height: f32, color: u32) -> Div {
    let bars = [0.34_f32, 0.80, 0.54, 1.0, 0.62, 0.86, 0.38];
    let bar_w = (width / (bars.len() as f32 * 1.85)).clamp(2.0, 3.0);
    div()
        .flex()
        .flex_row()
        .items_center()
        .justify_center()
        .gap(px((bar_w * 0.75).max(1.5)))
        .children(bars.into_iter().map(move |frac| {
            div()
                .w(px(bar_w))
                .h(px(height * frac))
                .rounded(px(bar_w))
                .bg(rgb(color))
        }))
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

fn stage_title(stage: &str, phase: RunPhase) -> String {
    match phase {
        RunPhase::Idle => "Ready".to_string(),
        RunPhase::Completed => "Separation complete".to_string(),
        RunPhase::Failed => "Separation failed".to_string(),
        RunPhase::Cancelled => "Cancelled".to_string(),
        RunPhase::Running | RunPhase::Cancelling => match stage {
            "starting" => "Starting".to_string(),
            "preparing" => "Preparing runtime".to_string(),
            "downloading" => "Downloading model".to_string(),
            "converting" => "Preparing weights".to_string(),
            "loading" => "Loading model".to_string(),
            "decoding" => "Decoding audio".to_string(),
            "separating" => "Separating".to_string(),
            "writing" => "Writing stems".to_string(),
            "cancelling" => "Cancelling".to_string(),
            "done" => "Finishing up".to_string(),
            _ => "Working".to_string(),
        },
    }
}

fn format_eta_remaining(eta_s: f64) -> String {
    if !eta_s.is_finite() || eta_s <= 0.0 {
        return "finishing".to_string();
    }
    let secs = eta_s.round() as u64;
    if secs >= 60 {
        format!("~{}m {:02}s remaining", secs / 60, secs % 60)
    } else {
        format!("~{secs}s remaining")
    }
}

// ---------------------------------------------------------------------------
// Rendering
// ---------------------------------------------------------------------------

impl Render for StemLabApp {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let th = Theme::for_dark(self.is_dark());
        let modal_overlay = if self.modal != Modal::None {
            Some(self.render_modal(&th, cx))
        } else {
            None
        };
        div()
            .relative()
            .size_full()
            .flex()
            .flex_col()
            .bg(rgb(th.canvas_bg))
            .text_color(rgb(th.text_primary))
            .font_family(".SystemUIFont")
            .track_focus(&self.focus_handle)
            .on_key_down(cx.listener(|this, event: &KeyDownEvent, _window, cx| {
                this.handle_key_down(event, cx);
            }))
            .on_drop(cx.listener(|this, paths: &ExternalPaths, _window, cx| {
                this.handle_drop(paths);
                cx.notify();
            }))
            .child(
                div()
                    .flex()
                    .flex_row()
                    .flex_1()
                    .min_h_0()
                    .w_full()
                    .child(self.render_sidebar(&th, cx))
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .h_full()
                            .flex()
                            .flex_col()
                            .bg(rgb(th.canvas_bg))
                            .child(self.render_workspace_header(&th, cx))
                            .child(
                                div()
                                    .relative()
                                    .flex_1()
                                    .min_h_0()
                                    .w_full()
                                    .child(
                                        div()
                                            .id("content-scroll")
                                            .size_full()
                                            .overflow_y_scroll()
                                            .track_scroll(&self.scroll_handle)
                                            .child(
                                                div()
                                                    .w_full()
                                                    .flex()
                                                    .flex_col()
                                                    .gap(px(18.))
                                                    .px(px(24.))
                                                    .pt(px(4.))
                                                    .pb(px(24.))
                                                    .child(self.render_io_card(&th, cx))
                                                    .child(self.render_options_card(&th, cx))
                                                    .when(
                                                        self.download_active
                                                            && self.modal != Modal::FirstRunSetup,
                                                        |el| el.child(self.render_download_card(&th)),
                                                    )
                                                    .when(self.phase != RunPhase::Idle, |el| {
                                                        el.child(self.render_progress_card(&th))
                                                    })
                                                    .when(
                                                        !self.results.is_empty()
                                                            || self.done_summary.is_some(),
                                                        |el| {
                                                            el.child(
                                                                self.render_results_card(&th, cx),
                                                            )
                                                        },
                                                    ),
                                            ),
                                    )
                                    .when_some(render_scrollbar(&self.scroll_handle, &th), |el, bar| {
                                        el.child(bar)
                                    }),
                            )
                            .child(self.render_footer(&th, cx)),
                    ),
            )
            .when_some(modal_overlay, |el, overlay| el.child(overlay))
    }
}

impl StemLabApp {
    // -- Sidebar ----------------------------------------------------------

    fn render_sidebar(&self, th: &Theme, cx: &mut Context<Self>) -> impl IntoElement {
        let interactive = !self.is_locked();
        div()
            .w(px(232.))
            .h_full()
            .flex_shrink_0()
            .flex()
            .flex_col()
            .bg(rgb(th.sidebar_bg))
            .border_r_1()
            .border_color(rgba(th.divider))
            // Clean 52px traffic-light zone; no title cluttering the sidebar header.
            .child(div().h(px(52.)).w_full().flex_shrink_0())
            .child(
                div()
                    .id("sidebar-scroll")
                    .flex_1()
                    .min_h_0()
                    .overflow_y_scroll()
                    .px(px(10.))
                    .pb(px(10.))
                    .flex()
                    .flex_col()
                    .child(section_header("STEM FISSION", th))
                    .children(
                        ModelId::FISSION_MODELS
                            .into_iter()
                            .map(|model| self.render_sidebar_row(model, th, interactive, cx)),
                    )
                    .child(section_header("DEFORMER", th))
                    .children(
                        ModelId::DEFORMER_MODELS
                            .into_iter()
                            .map(|model| self.render_sidebar_row(model, th, interactive, cx)),
                    ),
            )
            .child(
                div()
                    .flex_shrink_0()
                    .border_t_1()
                    .border_color(rgba(th.divider))
                    .px(px(10.))
                    .py(px(8.))
                    .flex()
                    .flex_col()
                    .gap(px(1.))
                    .child(
                        div()
                            .id("open-settings")
                            .flex()
                            .flex_row()
                            .items_center()
                            .gap(px(8.))
                            .px(px(10.))
                            .py(px(7.))
                            .rounded(px(6.))
                            .text_size(px(13.))
                            .font_weight(FontWeight::MEDIUM)
                            .text_color(rgb(if interactive {
                                th.text_primary
                            } else {
                                th.text_tertiary
                            }))
                            .when(interactive, |el| {
                                el.cursor_pointer()
                                    .hover(|s| s.bg(rgba(th.hover_fill)))
                                    .on_click(cx.listener(
                                        |this, _: &ClickEvent, window, cx| {
                                            this.open_preferences(window, cx);
                                        },
                                    ))
                            })
                            .child("Settings…"),
                    )
                    .child(
                        div()
                            .id("open-about")
                            .flex()
                            .flex_row()
                            .items_center()
                            .gap(px(8.))
                            .px(px(10.))
                            .py(px(7.))
                            .rounded(px(6.))
                            .text_size(px(13.))
                            .font_weight(FontWeight::MEDIUM)
                            .text_color(rgb(if !self.download_active {
                                th.text_primary
                            } else {
                                th.text_tertiary
                            }))
                            .when(!self.download_active, |el| {
                                el.cursor_pointer()
                                    .hover(|s| s.bg(rgba(th.hover_fill)))
                                    .on_click(cx.listener(
                                        |this, _: &ClickEvent, window, cx| {
                                            this.open_about(window, cx);
                                        },
                                    ))
                            })
                            .child("About StemLab"),
                    ),
            )
    }

    fn render_sidebar_row(
        &self,
        model: ModelId,
        th: &Theme,
        interactive: bool,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let selected = self.model == model;
        let cached = self.is_model_cached(model);
        let base = div()
            .id(("sidebar-model", model.index()))
            .flex()
            .flex_row()
            .items_center()
            .gap(px(8.))
            .w_full()
            .px(px(10.))
            .py(px(7.))
            .rounded(px(6.))
            .when(selected, |el| el.bg(rgba(th.accent_tint)))
            .when(selected && interactive, |el| el.cursor_pointer())
            .when(!selected && interactive, |el| {
                el.cursor_pointer().hover(|s| s.bg(rgba(th.hover_fill)))
            })
            .when(interactive, |el| {
                el.on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                    this.select_model(model, cx);
                }))
            })
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .flex()
                    .flex_col()
                    .gap(px(1.))
                    .child(txt(
                        model.display_name(),
                        13.,
                        if selected {
                            FontWeight::SEMIBOLD
                        } else {
                            FontWeight::MEDIUM
                        },
                        th.text_primary,
                    ))
                    .child(txt(
                        model.sidebar_detail(),
                        11.,
                        FontWeight::NORMAL,
                        th.text_secondary,
                    )),
            )
            .child(
                div()
                    .size(px(7.))
                    .flex_shrink_0()
                    .rounded_full()
                    .bg(rgb(if cached { th.success } else { th.text_tertiary })),
            );
        base
    }

    // -- Workspace toolbar / header --------------------------------------

    fn render_workspace_header(&self, th: &Theme, cx: &mut Context<Self>) -> impl IntoElement {
        let model = self.model;
        let cached = self.is_model_cached(model);
        let locked = self.is_locked();
        let right: AnyElement = if cached {
            div()
                .flex()
                .flex_row()
                .items_center()
                .gap(px(6.))
                .px(px(10.))
                .py(px(5.))
                .rounded_full()
                .bg(rgb(th.card_bg))
                .border_1()
                .border_color(rgba(th.card_border))
                .child(div().size(px(7.)).rounded_full().bg(rgb(th.success)))
                .child(txt("Ready", 12., FontWeight::MEDIUM, th.text_primary))
                .into_any_element()
        } else if self.download_active {
            let pct = self
                .download_state
                .as_ref()
                .map(|state| state.percent_label())
                .unwrap_or_else(|| "…".to_string());
            div()
                .flex()
                .flex_row()
                .items_center()
                .gap(px(6.))
                .px(px(10.))
                .py(px(5.))
                .rounded_full()
                .bg(rgba(th.accent_tint))
                .border_1()
                .border_color(rgba(th.accent_border))
                .child(txt(
                    format!("Downloading {pct}"),
                    12.,
                    FontWeight::MEDIUM,
                    th.text_primary,
                ))
                .into_any_element()
        } else {
            secondary_button(
                ("header-download", model.index()),
                format!("Download ({})", model.download_size_label()),
                !locked,
                th,
                cx.listener(move |this, _: &ClickEvent, _, cx| {
                    this.start_model_download(model, cx);
                }),
            )
            .into_any_element()
        };
        div()
            .w_full()
            .h(px(52.))
            .flex_shrink_0()
            .flex()
            .flex_row()
            .items_center()
            .justify_between()
            .gap(px(16.))
            .px(px(24.))
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(1.))
                    .min_w_0()
                    .child(txt(
                        model.full_name(),
                        17.,
                        FontWeight::SEMIBOLD,
                        th.text_primary,
                    ))
                    .child(txt(
                        model.header_subtitle(),
                        12.,
                        FontWeight::NORMAL,
                        th.text_secondary,
                    )),
            )
            .child(right)
    }

    // -- Sheet overlay ----------------------------------------------------

    fn render_modal(&self, th: &Theme, cx: &mut Context<Self>) -> AnyElement {
        let panel: Div = match self.modal {
            Modal::Settings => self.render_settings_sheet(th, cx),
            Modal::About => self.render_about_sheet(th, cx),
            Modal::FirstRunSetup => self.render_first_run_sheet(th, cx),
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
            .bg(rgba(th.backdrop))
            .occlude()
            .child(panel)
            .into_any_element()
    }

    // -- First-run setup sheet -------------------------------------------

    fn first_run_option(
        &self,
        index: usize,
        title: &'static str,
        badge: Option<&'static str>,
        detail: &'static str,
        size_label: &'static str,
        models: Vec<String>,
        featured: bool,
        th: &Theme,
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
            .py(px(11.))
            .rounded(px(9.))
            .bg(rgb(th.card_bg))
            .border_1()
            .border_color(rgba(if featured {
                th.accent_border
            } else {
                th.card_border
            }))
            .cursor_pointer()
            .hover(|s| s.bg(rgb(th.button_hover)))
            .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                this.start_first_run_download(models.clone(), cx);
            }))
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(3.))
                    .min_w_0()
                    .child(
                        div()
                            .flex()
                            .flex_row()
                            .items_center()
                            .gap(px(8.))
                            .child(txt(title, 13.5, FontWeight::SEMIBOLD, th.text_primary))
                            .when_some(badge, |el, badge| {
                                el.child(
                                    div()
                                        .px(px(7.))
                                        .py(px(1.5))
                                        .rounded(px(4.))
                                        .bg(rgba(th.accent_tint))
                                        .text_size(px(10.5))
                                        .font_weight(FontWeight::SEMIBOLD)
                                        .text_color(rgb(th.accent))
                                        .child(badge),
                                )
                            }),
                    )
                    .child(txt(detail, 11.5, FontWeight::NORMAL, th.text_secondary)),
            )
            .child(
                div()
                    .flex()
                    .flex_row()
                    .items_center()
                    .gap(px(12.))
                    .child(mono_txt(size_label, 11., FontWeight::NORMAL, th.text_secondary))
                    .child(
                        div()
                            .px(px(12.))
                            .py(px(6.))
                            .rounded(px(7.))
                            .bg(rgb(th.accent))
                            .text_size(px(12.))
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(rgb(th.accent_text))
                            .child("Download"),
                    ),
            )
    }

    fn render_first_run_sheet(&self, th: &Theme, cx: &mut Context<Self>) -> Div {
        let body: Div = if self.download_active {
            let (
                message,
                overall_fraction,
                pct_label,
                bytes_line,
                file_line,
            ) = match &self.download_state {
                Some(state) => (
                    state.message.clone(),
                    state.overall_fraction(),
                    state.percent_label(),
                    state.bytes_label(),
                    match (&state.filename, state.file_count) {
                        (Some(name), count) if count > 0 => {
                            format!("{} · File {} of {}", name, state.file_index, count)
                        }
                        (Some(name), _) => name.clone(),
                        _ => format!("Repository: {}", state.repository),
                    },
                ),
                None => (
                    "Preparing download…".to_string(),
                    0.0,
                    "0%".to_string(),
                    "0 B downloaded".to_string(),
                    "Waiting for Hugging Face…".to_string(),
                ),
            };
            div()
                .flex()
                .flex_col()
                .gap(px(12.))
                .child(
                    div()
                        .text_size(px(12.5))
                        .text_color(rgb(th.text_secondary))
                        .child(
                            "Downloading pre-converted Apple MLX weights from Hugging Face. This one-time download is stored locally, and the workspace unlocks automatically when it finishes.",
                        ),
                )
                .child(
                    div()
                        .flex()
                        .flex_col()
                        .gap(px(8.))
                        .p(px(12.))
                        .rounded(px(9.))
                        .bg(rgb(th.card_bg))
                        .border_1()
                        .border_color(rgba(th.card_border))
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
                                        .truncate()
                                        .text_size(px(12.5))
                                        .font_weight(FontWeight::MEDIUM)
                                        .text_color(rgb(th.text_primary))
                                        .child(message),
                                )
                                .child(mono_txt(
                                    pct_label,
                                    11.,
                                    FontWeight::SEMIBOLD,
                                    th.accent,
                                )),
                        )
                        .child(
                            div()
                                .w_full()
                                .h(px(6.))
                                .rounded_full()
                                .bg(rgb(th.track_bg))
                                .overflow_hidden()
                                .child(
                                    div()
                                        .h_full()
                                        .rounded_full()
                                        .bg(rgb(th.accent))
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
                                .child(mono_txt(
                                    bytes_line,
                                    10.5,
                                    FontWeight::NORMAL,
                                    th.text_secondary,
                                ))
                                .child(
                                    div()
                                        .text_size(px(10.5))
                                        .text_color(rgb(th.text_secondary))
                                        .truncate()
                                        .child(file_line),
                                ),
                        ),
                )
                .child(
                    div()
                        .text_size(px(10.5))
                        .text_color(rgb(th.text_tertiary))
                        .child(format!(
                            "Saving to ~/.cache/deformer-stems/mlx/ · {}",
                            self.download_state
                                .as_ref()
                                .map(|state| state.repository.as_str())
                                .unwrap_or(self.fission_hf_repo.as_str())
                        )),
                )
        } else {
            let mut options = div().flex().flex_col().gap(px(8.));
            if let Some(error) = &self.download_error {
                options = options.child(
                    div()
                        .px(px(11.))
                        .py(px(8.))
                        .rounded(px(8.))
                        .bg(rgba(th.danger_tint))
                        .border_1()
                        .border_color(rgba(th.danger_border))
                        .text_size(px(11.5))
                        .text_color(rgb(th.danger))
                        .child(error.clone()),
                );
            }
            options
                .child(self.first_run_option(
                    0,
                    "Stem Fission v1-Small",
                    Some("Recommended"),
                    "Fast 4-stem · MIT · ~4 GB unified memory",
                    "~1.8 GB",
                    vec!["fission-small".into()],
                    true,
                    th,
                    cx,
                ))
                .child(self.first_run_option(
                    1,
                    "Stem Fission v1-Large",
                    None,
                    "Studio 4-stem · MIT · ~7 GB unified memory",
                    "~5.4 GB",
                    vec!["fission-large".into()],
                    false,
                    th,
                    cx,
                ))
                .child(self.first_run_option(
                    2,
                    "DeFormer-S",
                    None,
                    "Fast 12-stem · CC-BY-NC-4.0 · 16 GB+ unified memory",
                    "~88 MB",
                    vec!["s".into()],
                    false,
                    th,
                    cx,
                ))
                .child(
                    div()
                        .pt(px(2.))
                        .text_size(px(11.))
                        .text_color(rgb(th.text_tertiary))
                        .child(
                            "Not sure yet? Skip for now — nothing is downloaded automatically. StemLab always asks before downloading a missing model.",
                        ),
                )
        };

        let mut panel = div()
            .w(px(600.))
            .flex()
            .flex_col()
            .bg(rgb(th.sheet_bg))
            .border_1()
            .border_color(rgba(th.sheet_border))
            .rounded(px(12.))
            .shadow_xl()
            .overflow_hidden()
            .child(
                div()
                    .flex()
                    .flex_row()
                    .items_center()
                    .gap(px(12.))
                    .px(px(22.))
                    .pt(px(20.))
                    .pb(px(8.))
                    .child(
                        img(self.app_icon.clone())
                            .size(px(56.))
                            .flex_shrink_0(),
                    )
                    .child(
                        div()
                            .flex_1()
                            .flex()
                            .flex_col()
                            .gap(px(2.))
                            .child(txt(
                                "Welcome to StemLab",
                                19.,
                                FontWeight::SEMIBOLD,
                                th.text_primary,
                            ))
                            .child(txt(
                                "Choose a model to set up on-device stem separation",
                                12.,
                                FontWeight::NORMAL,
                                th.text_secondary,
                            )),
                    ),
            )
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(14.))
                    .px(px(22.))
                    .pt(px(6.))
                    .pb(px(16.))
                    .child(
                        div()
                            .text_size(px(12.5))
                            .text_color(rgb(th.text_secondary))
                            .child(
                                "StemLab runs Stem Fission and DeFormer locally on Apple Silicon with Apple MLX. Nothing downloads silently — pick a model to fetch weights from Hugging Face, or skip for now.",
                            ),
                    )
                    .child(body),
            );

        if let Some(error) = &self.download_error {
            if self.download_active {
                panel = panel.child(
                    div()
                        .mx(px(22.))
                        .mb(px(8.))
                        .px(px(11.))
                        .py(px(8.))
                        .rounded(px(8.))
                        .bg(rgba(th.danger_tint))
                        .border_1()
                        .border_color(rgba(th.danger_border))
                        .text_size(px(11.5))
                        .text_color(rgb(th.danger))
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
                .px(px(22.))
                .py(px(12.))
                .border_t_1()
                .border_color(rgba(th.divider))
                .child(
                    div()
                        .flex_1()
                        .text_size(px(11.))
                        .text_color(rgb(th.text_tertiary))
                        .child(if self.download_active {
                            "Keep StemLab open while the weights finish downloading."
                        } else {
                            "Explicit opt-in · cached in ~/.cache/deformer-stems/mlx/"
                        }),
                )
                .child(secondary_button(
                    ("first-run-skip", 0),
                    "Skip for now",
                    !self.download_active,
                    th,
                    cx.listener(|this, _: &ClickEvent, _, cx| {
                        this.skip_first_run(cx);
                    }),
                )),
        )
    }

    // -- About sheet ------------------------------------------------------

    fn render_about_sheet(&self, th: &Theme, cx: &mut Context<Self>) -> Div {
        let links: [(&str, &str, &str); 5] = [
            (
                "GitHub",
                "github.com/jake-101/deformer-stems",
                "https://github.com/jake-101/deformer-stems",
            ),
            (
                "Stem Fission MLX Weights",
                "huggingface.co/jasperketon3/stem-fission-mlx",
                "https://huggingface.co/jasperketon3/stem-fission-mlx",
            ),
            (
                "DeFormer MLX Weights",
                "huggingface.co/jasperketon3/DeFormer-MLX",
                "https://huggingface.co/jasperketon3/DeFormer-MLX",
            ),
            (
                "Meta FAIR Stem Fission",
                "github.com/facebookresearch/stem-fission",
                "https://github.com/facebookresearch/stem-fission",
            ),
            (
                "Meta FAIR DeFormer",
                "github.com/facebookresearch/DeFormer",
                "https://github.com/facebookresearch/DeFormer",
            ),
        ];
        div()
            .w(px(560.))
            .flex()
            .flex_col()
            .bg(rgb(th.sheet_bg))
            .border_1()
            .border_color(rgba(th.sheet_border))
            .rounded(px(12.))
            .shadow_xl()
            .overflow_hidden()
            .child(
                div()
                    .flex()
                    .flex_row()
                    .items_center()
                    .gap(px(12.))
                    .px(px(22.))
                    .py(px(18.))
                    .child(
                        img(self.app_icon.clone())
                            .size(px(64.))
                            .flex_shrink_0(),
                    )
                    .child(
                        div()
                            .flex_1()
                            .flex()
                            .flex_col()
                            .gap(px(2.))
                            .child(txt(APP_NAME, 20., FontWeight::SEMIBOLD, th.text_primary))
                            .child(txt(
                                format!("v{} · Apple Silicon MLX Stem Separation", APP_VERSION),
                                12.,
                                FontWeight::NORMAL,
                                th.text_secondary,
                            )),
                    )
                    .child(secondary_button(
                        ("about-close", 0),
                        "Close",
                        true,
                        th,
                        cx.listener(|this, _: &ClickEvent, _, cx| {
                            this.close_modal(cx);
                        }),
                    )),
            )
            .child(hairline(th))
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(12.))
                    .px(px(22.))
                    .py(px(16.))
                    .child(
                        div()
                            .text_size(px(12.5))
                            .text_color(rgb(th.text_secondary))
                            .child(
                                "Runs Stem Fission and DeFormer natively on Apple Silicon with Apple MLX — no PyTorch, no Homebrew, and your audio never leaves this Mac.",
                            ),
                    )
                    .child(
                        div()
                            .text_size(px(11.))
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(rgb(th.text_tertiary))
                            .child("LINKS"),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .rounded(px(8.))
                            .border_1()
                            .border_color(rgba(th.card_border))
                            .bg(rgb(th.card_bg))
                            .overflow_hidden()
                            .children(links.into_iter().enumerate().map(
                                |(idx, (label, shown, url))| {
                                    div()
                                        .id(("about-link", idx))
                                        .flex()
                                        .flex_row()
                                        .items_center()
                                        .justify_between()
                                        .gap(px(12.))
                                        .px(px(12.))
                                        .py(px(8.))
                                        .when(idx > 0, |el| {
                                            el.border_t_1().border_color(rgba(th.divider))
                                        })
                                        .cursor_pointer()
                                        .hover(|s| s.bg(rgb(th.button_hover)))
                                        .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                                            this.open_url(url);
                                            cx.notify();
                                        }))
                                        .child(txt(
                                            label,
                                            12.5,
                                            FontWeight::MEDIUM,
                                            th.text_primary,
                                        ))
                                        .child(txt(
                                            shown,
                                            11.,
                                            FontWeight::NORMAL,
                                            th.text_secondary,
                                        ))
                                },
                            )),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap(px(8.))
                            .px(px(12.))
                            .py(px(10.))
                            .rounded(px(8.))
                            .bg(rgb(th.card_bg))
                            .border_1()
                            .border_color(rgba(th.card_border))
                            .child(
                                div()
                                    .text_size(px(11.5))
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(rgb(th.text_primary))
                                    .child("Stem Fission · MIT License"),
                            )
                            .child(
                                div()
                                    .text_size(px(11.))
                                    .text_color(rgb(th.text_secondary))
                                    .child(
                                        "Stem Fission model architecture, MLX port, and converted MLX weights are provided under the MIT License (PupuM2D).",
                                    ),
                            )
                            .child(
                                div()
                                    .mt(px(2.))
                                    .text_size(px(11.5))
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(rgb(th.text_primary))
                                    .child("DeFormer · CC-BY-NC-4.0"),
                            )
                            .child(
                                div()
                                    .text_size(px(11.))
                                    .text_color(rgb(th.text_secondary))
                                    .child(
                                        "DeFormer model architecture, MLX port, and MLX weights are licensed under Creative Commons Attribution-NonCommercial 4.0 International (CC-BY-NC-4.0). Non-commercial use only.",
                                    ),
                            ),
                    ),
            )
            .child(hairline(th))
            .child(
                div()
                    .flex()
                    .flex_row()
                    .items_center()
                    .justify_between()
                    .gap(px(10.))
                    .px(px(22.))
                    .py(px(12.))
                    .child(txt(
                        format!("{} v{} · macOS · Apple Silicon", APP_NAME, APP_VERSION),
                        11.,
                        FontWeight::NORMAL,
                        th.text_tertiary,
                    ))
                    .child(primary_button(
                        ("about-done", 1),
                        "Done",
                        true,
                        th,
                        cx.listener(|this, _: &ClickEvent, _, cx| {
                            this.close_modal(cx);
                        }),
                    )),
            )
    }

    // -- Settings sheet ---------------------------------------------------

    fn render_settings_sheet(&self, th: &Theme, cx: &mut Context<Self>) -> Div {
        let draft = &self.draft;

        let tabs_control = segment_track(th).children(
            [
                (SettingsTab::General, "General"),
                (SettingsTab::ModelsCache, "Models & Cache"),
            ]
            .into_iter()
            .enumerate()
            .map(|(idx, (tab, label))| {
                let active = self.settings_tab == tab;
                segment_button(
                    ("pref-tab", idx),
                    label,
                    active,
                    true,
                    th,
                    cx.listener(move |this, _: &ClickEvent, _, cx| {
                        this.settings_tab = tab;
                        this.editing_repo = None;
                        this.settings_scroll.set_offset(point(px(0.), px(0.)));
                        this.last_settings_scroll = (0.0, 0.0);
                        cx.notify();
                    }),
                )
            }),
        );

        let appearance_control = segment_track(th).children(
            AppearancePref::ALL
                .into_iter()
                .enumerate()
                .map(|(idx, pref)| {
                    let active = draft.appearance_pref() == pref;
                    segment_button(
                        ("pref-appearance", idx),
                        pref.label(),
                        active,
                        true,
                        th,
                        cx.listener(move |this, _: &ClickEvent, _, cx| {
                            this.draft.appearance = pref.cli_value().to_string();
                            cx.notify();
                        }),
                    )
                }),
        );

        let model_control = segment_track(th).children(
            ModelId::ALL
                .into_iter()
                .enumerate()
                .map(|(idx, model)| {
                    let active = draft.model_id() == model;
                    segment_button(
                        ("pref-model", idx),
                        model.display_name(),
                        active,
                        true,
                        th,
                        cx.listener(move |this, _: &ClickEvent, _, cx| {
                            this.draft.default_model = model.cli_value().to_string();
                            if model.is_fission() {
                                this.draft.default_fission_quality =
                                    model.default_quality().cli_value().to_string();
                            }
                            cx.notify();
                        }),
                    )
                }),
        );

        let quality_control = segment_track(th).children(
            [FissionQuality::Medium, FissionQuality::High, FissionQuality::Highest]
                .into_iter()
                .enumerate()
                .map(|(idx, quality)| {
                    let active = draft.quality_preset() == quality;
                    segment_button(
                        ("pref-quality", idx),
                        quality.label(),
                        active,
                        true,
                        th,
                        cx.listener(move |this, _: &ClickEvent, _, cx| {
                            this.draft.default_fission_quality = quality.cli_value().to_string();
                            cx.notify();
                        }),
                    )
                }),
        );

        let overlap_control = segment_track(th).children(
            [OverlapPreset::Fast, OverlapPreset::Balanced, OverlapPreset::Draft]
                .into_iter()
                .enumerate()
                .map(|(idx, preset)| {
                    let value = preset.cli_value().parse::<f64>().unwrap_or(0.25);
                    let active = (draft.default_overlap - value).abs() < 1e-6;
                    segment_button(
                        ("pref-overlap", idx),
                        preset.label(),
                        active,
                        true,
                        th,
                        cx.listener(move |this, _: &ClickEvent, _, cx| {
                            this.draft.default_overlap = value;
                            cx.notify();
                        }),
                    )
                }),
        );

        let format_control = segment_track(th).children(
            [OutputFormat::Wav, OutputFormat::Flac, OutputFormat::Mp3]
                .into_iter()
                .enumerate()
                .map(|(idx, format)| {
                    let active = draft.format_preset() == format;
                    segment_button(
                        ("pref-format", idx),
                        format.label(),
                        active,
                        true,
                        th,
                        cx.listener(move |this, _: &ClickEvent, _, cx| {
                            this.draft.default_format = format.cli_value().to_string();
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
                    .w(px(190.))
                    .min_w_0()
                    .truncate()
                    .text_size(px(12.))
                    .text_color(rgb(if draft.default_output_folder.is_some() {
                        th.text_primary
                    } else {
                        th.text_secondary
                    }))
                    .child(out_folder_label),
            )
            .child(secondary_button(
                ("pref-out-choose", 0),
                "Choose…",
                true,
                th,
                cx.listener(|this, _: &ClickEvent, window, cx| {
                    this.choose_default_output_folder(window, cx);
                }),
            ))
            .child(secondary_button(
                ("pref-out-reset", 1),
                "Reset",
                draft.default_output_folder.is_some(),
                th,
                cx.listener(|this, _: &ClickEvent, _, cx| {
                    this.draft.default_output_folder = None;
                    cx.notify();
                }),
            ));

        let silence_control = div()
            .flex()
            .flex_col()
            .items_end()
            .gap(px(7.))
            .child(toggle_switch(
                ("pref-skip", 0),
                draft.auto_skip_silent,
                true,
                th,
                cx.listener(|this, _: &ClickEvent, _, cx| {
                    this.draft.auto_skip_silent = !this.draft.auto_skip_silent;
                    cx.notify();
                }),
            ))
            .child(segment_track(th).children(
                SILENCE_DB_CHOICES.into_iter().enumerate().map(|(idx, db)| {
                    let active = (draft.silence_db - db).abs() < 0.01;
                    segment_button(
                        ("pref-silence", idx),
                        format!("{db:.0} dBFS"),
                        active,
                        true,
                        th,
                        cx.listener(move |this, _: &ClickEvent, _, cx| {
                            this.draft.silence_db = db;
                            cx.notify();
                        }),
                    )
                }),
            ));

        let repo_row = |label: &'static str,
                        hint: &'static str,
                        field: RepoField,
                        value: String,
                        default_value: &'static str,
                        cx: &mut Context<Self>| {
            let editing = self.editing_repo == Some(field);
            let display = if value.is_empty() { " ".to_string() } else { value };
            let field_id = match field {
                RepoField::Fission => ("pref-hf-field", 0usize),
                RepoField::Deformer => ("pref-hf-field", 1usize),
            };
            let reset_id = match field {
                RepoField::Fission => ("pref-hf-reset", 0usize),
                RepoField::Deformer => ("pref-hf-reset", 1usize),
            };
            let hint_text: SharedString = if editing {
                "Type to edit · Press Return to finish".into()
            } else {
                hint.into()
            };
            form_block(
                label,
                Some(hint_text),
                div()
                    .flex()
                    .flex_row()
                    .items_center()
                    .gap(px(8.))
                    .child(
                        div()
                            .id(field_id)
                            .flex_1()
                            .min_w_0()
                            .px(px(10.))
                            .py(px(7.))
                            .rounded(px(7.))
                            .bg(rgb(th.inset_bg))
                            .border_1()
                            .border_color(if editing {
                                rgba(th.accent)
                            } else {
                                rgba(th.card_border)
                            })
                            .text_size(px(12.))
                            .text_color(rgb(th.text_primary))
                            .truncate()
                            .cursor_pointer()
                            .hover(|s| s.border_color(rgba(th.accent_border)))
                            .on_click(cx.listener(move |this, _: &ClickEvent, window, cx| {
                                this.editing_repo = Some(field);
                                window.focus(&this.focus_handle);
                                cx.notify();
                            }))
                            .child(format!(
                                "{}{}",
                                display,
                                if editing { "▏" } else { "" }
                            )),
                    )
                    .child(secondary_button(
                        reset_id,
                        "Reset",
                        true,
                        th,
                        cx.listener(move |this, _: &ClickEvent, _, cx| {
                            match field {
                                RepoField::Fission => {
                                    this.draft.fission_hf_repo = default_value.to_string();
                                }
                                RepoField::Deformer => {
                                    this.draft.mlx_hf_repo = default_value.to_string();
                                }
                            }
                            this.editing_repo = None;
                            cx.notify();
                        }),
                    )),
                th,
            )
        };

        let cached_here = self
            .cache_path
            .as_deref()
            .map(cached_model_count)
            .unwrap_or(0);
        let cache_path_label = self
            .cache_path
            .as_deref()
            .map(pretty_path)
            .unwrap_or_else(|| "~/.cache/deformer-stems/mlx".to_string());
        let cache_control = div()
            .flex()
            .flex_row()
            .items_center()
            .justify_between()
            .gap(px(10.))
            .child(txt(
                format!(
                    "{cached_here} of 5 models cached · {}",
                    format_bytes(self.cache_bytes)
                ),
                12.,
                FontWeight::NORMAL,
                th.text_secondary,
            ))
            .child(
                div()
                    .flex()
                    .flex_row()
                    .items_center()
                    .gap(px(6.))
                    .child(secondary_button(
                        ("pref-cache-open", 0),
                        "Open Cache Folder",
                        true,
                        th,
                        cx.listener(|this, _: &ClickEvent, _, cx| {
                            this.open_cache_folder(cx);
                        }),
                    ))
                    .child(secondary_button(
                        ("pref-cache-clear", 1),
                        "Clear Cache",
                        self.cache_bytes > 0 || cached_here > 0,
                        th,
                        cx.listener(|this, _: &ClickEvent, _, cx| {
                            this.clear_model_cache(cx);
                        }),
                    )),
            );

        let mut body_content = div()
            .flex_shrink_0()
            .px(px(22.))
            .py(px(14.))
            .flex()
            .flex_col()
            .gap(px(14.));

        match self.settings_tab {
            SettingsTab::General => {
                body_content = body_content
                    .child(
                        grouped_card(th).child(form_row(
                            "Appearance",
                            Some("Follow macOS or force Light / Dark".into()),
                            appearance_control,
                            th,
                        )),
                    )
                    .child(
                        grouped_card(th)
                            .child(form_block(
                                "Default Model",
                                Some("Used when StemLab opens".into()),
                                model_control,
                                th,
                            ))
                            .child(hairline(th))
                            .child(form_row(
                                "Stem Fission Quality",
                                Some("Default for Stem Fission models".into()),
                                quality_control,
                                th,
                            ))
                            .child(hairline(th))
                            .child(form_row(
                                "DeFormer Overlap",
                                Some("Window overlap — lower is faster".into()),
                                overlap_control,
                                th,
                            ))
                            .child(hairline(th))
                            .child(form_row(
                                "Default Format",
                                Some("Output file encoding".into()),
                                format_control,
                                th,
                            ))
                            .child(hairline(th))
                            .child(form_row(
                                "Default Output Folder",
                                Some("Blank = next to the input file".into()),
                                out_folder_control,
                                th,
                            ))
                            .child(hairline(th))
                            .child(form_row(
                                "Skip Silent Stems",
                                Some("Skip stems below the chosen RMS threshold".into()),
                                silence_control,
                                th,
                            )),
                    );
            }
            SettingsTab::ModelsCache => {
                body_content = body_content
                    .child(
                        grouped_card(th)
                            .child(repo_row(
                                "Stem Fission MLX Repo",
                                "Hugging Face repo for Stem Fission MLX weights",
                                RepoField::Fission,
                                draft.fission_hf_repo.clone(),
                                DEFAULT_FISSION_MLX_HF_REPO,
                                cx,
                            ))
                            .child(hairline(th))
                            .child(repo_row(
                                "DeFormer MLX Repo",
                                "Hugging Face repo for DeFormer MLX weights",
                                RepoField::Deformer,
                                draft.mlx_hf_repo.clone(),
                                DEFAULT_MLX_HF_REPO,
                                cx,
                            )),
                    )
                    .child(
                        grouped_card(th).child(form_block(
                            "Model Cache",
                            Some(format!("Stored in {cache_path_label}").into()),
                            cache_control,
                            th,
                        )),
                    );
            }
        }

        let mut panel = div()
            .w(px(656.))
            .max_h(px(596.))
            .flex()
            .flex_col()
            .bg(rgb(th.sheet_bg))
            .border_1()
            .border_color(rgba(th.sheet_border))
            .rounded(px(12.))
            .shadow_xl()
            .overflow_hidden()
            .child(
                div()
                    .flex()
                    .flex_row()
                    .items_center()
                    .justify_between()
                    .gap(px(12.))
                    .px(px(22.))
                    .pt(px(16.))
                    .pb(px(12.))
                    .child(txt("Settings", 18., FontWeight::SEMIBOLD, th.text_primary))
                    .child(tabs_control),
            )
            .child(hairline(th))
            .child(
                div()
                    .relative()
                    .flex_1()
                    .min_h_0()
                    .child(
                        div()
                            .id("settings-scroll")
                            .size_full()
                            .overflow_y_scroll()
                            .track_scroll(&self.settings_scroll)
                            .child(body_content),
                    )
                    .when_some(render_scrollbar(&self.settings_scroll, th), |el, bar| {
                        el.child(bar)
                    }),
            );

        if let Some(err) = &self.prefs_error {
            panel = panel.child(
                div()
                    .mx(px(22.))
                    .mb(px(8.))
                    .px(px(11.))
                    .py(px(8.))
                    .rounded(px(8.))
                    .bg(rgba(th.danger_tint))
                    .border_1()
                    .border_color(rgba(th.danger_border))
                    .text_size(px(11.5))
                    .text_color(rgb(th.danger))
                    .child(err.clone()),
            );
        }

        panel.child(hairline(th)).child(
            div()
                .flex()
                .flex_row()
                .items_center()
                .gap(px(8.))
                .px(px(22.))
                .py(px(12.))
                .child(
                    div()
                        .flex_1()
                        .text_size(px(11.))
                        .text_color(rgb(th.text_tertiary))
                        .child("Saving applies these defaults immediately."),
                )
                .child(secondary_button(
                    ("pref-cancel", 0),
                    "Cancel",
                    true,
                    th,
                    cx.listener(|this, _: &ClickEvent, _, cx| {
                        this.close_modal(cx);
                    }),
                ))
                .child(primary_button(
                    ("pref-save", 1),
                    "Save",
                    true,
                    th,
                    cx.listener(|this, _: &ClickEvent, _, cx| {
                        this.save_prefs_draft(cx);
                    }),
                )),
        )
    }

    // -- Audio Input & Output --------------------------------------------

    fn render_io_card(&self, th: &Theme, cx: &mut Context<Self>) -> AnyElement {
        let locked = self.is_locked();
        let has_custom = self.custom_out_dir.is_some();
        let has_default_folder = self.prefs.default_output_folder.is_some();
        let output_display = if let Some(dir) = self.effective_out_dir_from_state() {
            pretty_path(&dir)
        } else if let Some(custom) = &self.custom_out_dir {
            pretty_path(custom)
        } else if let Some(folder) = &self.prefs.default_output_folder {
            pretty_path(&expand_tilde(folder))
        } else {
            "Same folder as input".to_string()
        };
        let is_custom_output = has_custom || has_default_folder;

        let output_row = div()
            .flex()
            .flex_row()
            .items_center()
            .gap(px(10.))
            .px(px(16.))
            .py(px(10.))
            .child(txt(
                "Output Folder",
                13.,
                FontWeight::MEDIUM,
                th.text_primary,
            ))
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .truncate()
                    .text_size(px(12.))
                    .text_color(rgb(if is_custom_output {
                        th.text_secondary
                    } else {
                        th.text_tertiary
                    }))
                    .child(output_display),
            )
            .when(has_custom, |el| {
                el.child(secondary_button(
                    ("reset-out", 0),
                    "Reset",
                    !locked,
                    th,
                    cx.listener(|this, _: &ClickEvent, _, cx| {
                        this.reset_output_dir(cx);
                    }),
                ))
            })
            .child(secondary_button(
                ("choose-output", 1),
                "Choose…",
                !locked,
                th,
                cx.listener(|this, _: &ClickEvent, window, cx| {
                    this.choose_output_dir(window, cx);
                }),
            ));

        if let Some(input) = self.input_path.clone() {
            let file_name = input
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_else(|| input.display().to_string());
            let parent = input
                .parent()
                .map(pretty_path)
                .unwrap_or_else(|| ".".to_string());
            grouped_card(th)
                .child(
                    div()
                        .flex()
                        .flex_row()
                        .items_center()
                        .gap(px(12.))
                        .px(px(16.))
                        .py(px(14.))
                        .child(
                            div()
                                .size(px(40.))
                                .flex_shrink_0()
                                .rounded(px(8.))
                                .bg(rgba(th.accent_tint))
                                .flex()
                                .items_center()
                                .justify_center()
                                .child(waveform_mark(20., 18., th.accent)),
                        )
                        .child(
                            div()
                                .flex_1()
                                .min_w_0()
                                .flex()
                                .flex_col()
                                .gap(px(2.))
                                .child(txt(
                                    file_name,
                                    13.5,
                                    FontWeight::SEMIBOLD,
                                    th.text_primary,
                                ))
                                .child(
                                    div()
                                        .text_size(px(11.5))
                                        .text_color(rgb(th.text_secondary))
                                        .truncate()
                                        .child(parent),
                                ),
                        )
                        .child(secondary_button(
                            ("change-file", 0),
                            "Change…",
                            !locked,
                            th,
                            cx.listener(|this, _: &ClickEvent, window, cx| {
                                this.choose_input(window, cx);
                            }),
                        )),
                )
                .child(hairline(th))
                .child(output_row)
                .into_any_element()
        } else {
            let drop_zone = div()
                .id("input-drop-zone")
                .m(px(8.))
                .flex()
                .flex_col()
                .items_center()
                .justify_center()
                .gap(px(7.))
                .py(px(26.))
                .px(px(18.))
                .rounded(px(8.))
                .border_1()
                .border_dashed()
                .border_color(if locked {
                    rgba(th.card_border)
                } else {
                    rgba(th.accent_border)
                })
                .bg(rgb(th.inset_bg))
                .when(!locked, |el| {
                    el.cursor_pointer()
                        .hover(|s| s.bg(rgb(th.button_hover)))
                        .on_click(cx.listener(|this, _: &ClickEvent, window, cx| {
                            this.choose_input(window, cx);
                        }))
                })
                .child(
                    div()
                        .size(px(38.))
                        .rounded(px(9.))
                        .bg(rgba(th.accent_tint))
                        .flex()
                        .items_center()
                        .justify_center()
                        .child(waveform_mark(20., 17., th.accent)),
                )
                .child(txt(
                    "Drop an audio file here, or Choose File…",
                    13.,
                    FontWeight::MEDIUM,
                    th.text_primary,
                ))
                .child(txt(
                    format_audio_extensions(),
                    11.,
                    FontWeight::NORMAL,
                    th.text_tertiary,
                ));
            grouped_card(th)
                .child(drop_zone)
                .child(hairline(th))
                .child(output_row)
                .into_any_element()
        }
    }

    fn effective_out_dir_from_state(&self) -> Option<PathBuf> {
        self.effective_out_dir()
    }

    // -- Options ----------------------------------------------------------

    fn render_options_card(&self, th: &Theme, cx: &mut Context<Self>) -> impl IntoElement {
        let locked = self.is_locked();
        let model = self.model;

        let format_control = segment_track(th).children(
            [OutputFormat::Wav, OutputFormat::Flac, OutputFormat::Mp3]
                .into_iter()
                .enumerate()
                .map(|(idx, format)| {
                    let active = self.format == format;
                    segment_button(
                        ("format", idx),
                        format.label(),
                        active,
                        !locked,
                        th,
                        cx.listener(move |this, _: &ClickEvent, _, cx| {
                            if !this.is_locked() {
                                this.format = format;
                                cx.notify();
                            }
                        }),
                    )
                }),
        );

        let skip_control = div()
            .flex()
            .flex_row()
            .items_center()
            .gap(px(8.))
            .child(mono_txt(
                format!("{:.0} dBFS", self.silence_db),
                11.,
                FontWeight::NORMAL,
                th.text_secondary,
            ))
            .child(toggle_switch(
                ("skip-silent", 0),
                self.skip_silent,
                !locked,
                th,
                cx.listener(|this, _: &ClickEvent, _, cx| {
                    if !this.is_locked() {
                        this.skip_silent = !this.skip_silent;
                        cx.notify();
                    }
                }),
            ));

        let mut card = grouped_card(th);

        if model.is_fission() {
            let quality_control = segment_track(th).children(
                [FissionQuality::Medium, FissionQuality::High, FissionQuality::Highest]
                    .into_iter()
                    .enumerate()
                    .map(|(idx, quality)| {
                        let active = self.quality == quality;
                        segment_button(
                            ("quality", idx),
                            quality.label(),
                            active,
                            !locked,
                            th,
                            cx.listener(move |this, _: &ClickEvent, _, cx| {
                                if !this.is_locked() {
                                    this.quality = quality;
                                    cx.notify();
                                }
                            }),
                        )
                    }),
            );
            card = card
                .child(form_row(
                    "Quality",
                    Some("Inference quality for Stem Fission".into()),
                    quality_control,
                    th,
                ))
                .child(hairline(th))
                .child(form_row(
                    "Format",
                    Some("Output file encoding".into()),
                    format_control,
                    th,
                ))
                .child(hairline(th))
                .child(self.render_stems_block(th, cx, locked))
                .when(model == ModelId::FissionDereverb, |el| {
                    el.child(hairline(th)).child(form_row(
                        "Save Convolution IR",
                        Some("Extract deconvolved ir.wav for DAW convolution reverb".into()),
                        toggle_switch(
                            ("save-ir", 0),
                            self.save_ir,
                            !locked,
                            th,
                            cx.listener(|this, _: &ClickEvent, _, cx| {
                                if !this.is_locked() {
                                    this.save_ir = !this.save_ir;
                                    cx.notify();
                                }
                            }),
                        ),
                        th,
                    ))
                })
                .child(hairline(th))
                .child(form_row(
                    "Skip silent stems",
                    Some("Skip silent stems below threshold".into()),
                    skip_control,
                    th,
                ));
        } else {
            let overlap_control = segment_track(th).children(
                [OverlapPreset::Fast, OverlapPreset::Balanced, OverlapPreset::Draft]
                    .into_iter()
                    .enumerate()
                    .map(|(idx, preset)| {
                        let active = self.overlap == preset;
                        segment_button(
                            ("overlap", idx),
                            preset.label(),
                            active,
                            !locked,
                            th,
                            cx.listener(move |this, _: &ClickEvent, _, cx| {
                                if !this.is_locked() {
                                    this.overlap = preset;
                                    cx.notify();
                                }
                            }),
                        )
                    }),
            );
            card = card
                .child(form_row(
                    "Overlap",
                    Some("Window overlap — lower is faster".into()),
                    overlap_control,
                    th,
                ))
                .child(hairline(th))
                .child(form_row(
                    "Format",
                    Some("Output file encoding".into()),
                    format_control,
                    th,
                ))
                .child(hairline(th))
                .child(self.render_stems_block(th, cx, locked))
                .child(hairline(th))
                .child(form_row(
                    "Skip silent stems",
                    Some("Skip silent stems below threshold".into()),
                    skip_control,
                    th,
                ));
        }
        card
    }

    fn render_stems_block(
        &self,
        th: &Theme,
        cx: &mut Context<Self>,
        locked: bool,
    ) -> impl IntoElement {
        let model = self.model;
        let available: &[StemSpec] = model.available_stems();
        let selected_count = self.selected_stems_for(model).len();
        let total = available.len();

        let mut header = div()
            .flex()
            .flex_row()
            .items_center()
            .gap(px(8.))
            .child(txt("Stems", 13., FontWeight::MEDIUM, th.text_primary))
            .child(txt(
                format!("{selected_count} of {total} selected"),
                11.,
                FontWeight::NORMAL,
                th.text_secondary,
            ))
            .child(div().flex_1());
        if model.is_deformer() {
            header = header
                .child(secondary_button(
                    ("preset-all", 0),
                    "All",
                    !locked,
                    th,
                    cx.listener(|this, _: &ClickEvent, _, cx| {
                        if !this.is_locked() {
                            let model = this.model;
                            this.select_all_stems(model);
                            this.error_message = None;
                            cx.notify();
                        }
                    }),
                ))
                .child(secondary_button(
                    ("preset-core4", 1),
                    "Core 4",
                    !locked,
                    th,
                    cx.listener(|this, _: &ClickEvent, _, cx| {
                        if !this.is_locked() {
                            let model = this.model;
                            this.select_core_stems(model);
                            this.error_message = None;
                            cx.notify();
                        }
                    }),
                ));
        }

        div()
            .flex()
            .flex_col()
            .gap(px(10.))
            .px(px(16.))
            .py(px(11.))
            .child(header)
            .child(
                div()
                    .flex()
                    .flex_row()
                    .flex_wrap()
                    .gap(px(6.))
                    .children(available.iter().enumerate().map(|(idx, spec)| {
                        let active = self.is_stem_selected(model, spec.cli_name);
                        let cli_name = spec.cli_name;
                        stem_pill(
                            ("stem", model.index() * 32 + idx),
                            spec.label,
                            active,
                            !locked,
                            th,
                            cx.listener(move |this, _: &ClickEvent, _, cx| {
                                if !this.is_locked() {
                                    let current = this.model;
                                    this.toggle_stem(current, cli_name);
                                    this.error_message = None;
                                    cx.notify();
                                }
                            }),
                        )
                    })),
            )
            .when(selected_count == 0, |el| {
                el.child(txt(
                    "Select at least one stem to enable Separate.",
                    11.,
                    FontWeight::NORMAL,
                    th.danger,
                ))
            })
    }

    // -- Progress & download cards ---------------------------------------

    fn render_download_card(&self, th: &Theme) -> impl IntoElement {
        let (message, fraction, pct, bytes, file) = match &self.download_state {
            Some(state) => (
                state.message.clone(),
                state.overall_fraction(),
                state.percent_label(),
                state.bytes_label(),
                match (&state.filename, state.file_count) {
                    (Some(name), count) if count > 0 => {
                        format!("{} · File {} of {}", name, state.file_index, count)
                    }
                    (Some(name), _) => name.clone(),
                    _ => "Preparing download…".to_string(),
                },
            ),
            None => (
                "Preparing download…".to_string(),
                0.0,
                "0%".to_string(),
                "0 B downloaded".to_string(),
                String::new(),
            ),
        };
        grouped_card(th)
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(8.))
                    .px(px(16.))
                    .py(px(12.))
                    .child(
                        div()
                            .flex()
                            .flex_row()
                            .items_center()
                            .justify_between()
                            .gap(px(12.))
                            .child(txt(
                                message,
                                13.,
                                FontWeight::MEDIUM,
                                th.text_primary,
                            ))
                            .child(mono_txt(pct, 11.5, FontWeight::SEMIBOLD, th.accent)),
                    )
                    .child(
                        div()
                            .w_full()
                            .h(px(6.))
                            .rounded_full()
                            .bg(rgb(th.track_bg))
                            .overflow_hidden()
                            .child(
                                div()
                                    .h_full()
                                    .rounded_full()
                                    .bg(rgb(th.accent))
                                    .w(relative(fraction.max(0.015))),
                            ),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_row()
                            .items_center()
                            .justify_between()
                            .gap(px(12.))
                            .child(mono_txt(bytes, 10.5, FontWeight::NORMAL, th.text_secondary))
                            .child(
                                div()
                                    .text_size(px(10.5))
                                    .text_color(rgb(th.text_secondary))
                                    .truncate()
                                    .child(file),
                            ),
                    ),
            )
    }

    fn render_progress_card(&self, th: &Theme) -> impl IntoElement {
        let fraction = match self.phase {
            RunPhase::Completed => 1.0,
            RunPhase::Cancelled => 0.0,
            _ => staged_fraction(&self.stage, self.window, self.total_windows),
        };
        let pct = (fraction * 100.0).round().clamp(0.0, 100.0) as u32;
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

        let (status_line, caption, fill_color) = match self.phase {
            RunPhase::Running => {
                let title = stage_title(&self.stage, self.phase);
                let eta = compute_eta(self.progress_elapsed_s, self.window, self.total_windows);
                let status = if self.total_windows > 0 {
                    let eta_text = eta
                        .map(format_eta_remaining)
                        .unwrap_or_else(|| "estimating time".to_string());
                    format!(
                        "{} · Chunk {} of {} · {}% · {}",
                        title, self.window, self.total_windows, pct, eta_text
                    )
                } else {
                    format!("{} · {}%", title, pct)
                };
                (status, self.stage_message.clone(), th.accent)
            }
            RunPhase::Cancelling => (
                format!("Cancelling · {}%", pct),
                self.stage_message.clone(),
                th.danger,
            ),
            RunPhase::Completed => {
                let status = match &self.done_summary {
                    Some(s) => format!(
                        "Separation complete · {} stems written · {} skipped · {:.1}s",
                        s.written, s.skipped, s.elapsed_s
                    ),
                    None => "Separation complete".to_string(),
                };
                (
                    status,
                    "Stems are ready in the output folder.".to_string(),
                    th.success,
                )
            }
            RunPhase::Failed => (
                "Separation failed".to_string(),
                self.stage_message.clone(),
                th.danger,
            ),
            RunPhase::Cancelled => (
                "Cancelled".to_string(),
                "The MLX process was stopped.".to_string(),
                th.text_tertiary,
            ),
            RunPhase::Idle => (
                "Ready".to_string(),
                self.stage_message.clone(),
                th.accent,
            ),
        };

        grouped_card(th).child(
            div()
                .flex()
                .flex_col()
                .gap(px(8.))
                .px(px(16.))
                .py(px(12.))
                .child(
                    div()
                        .flex()
                        .flex_row()
                        .items_center()
                        .justify_between()
                        .gap(px(12.))
                        .child(txt(
                            status_line,
                            13.,
                            FontWeight::MEDIUM,
                            th.text_primary,
                        ))
                        .child(mono_txt(
                            format!("Elapsed {}", format_clock(elapsed_secs)),
                            11.,
                            FontWeight::NORMAL,
                            th.text_secondary,
                        )),
                )
                .child(
                    div()
                        .w_full()
                        .h(px(6.))
                        .rounded_full()
                        .bg(rgb(th.track_bg))
                        .overflow_hidden()
                        .child(
                            div()
                                .h_full()
                                .rounded_full()
                                .bg(rgb(fill_color))
                                .w(relative(fraction.max(if self.is_busy() { 0.015 } else { 0.0 }))),
                        ),
                )
                .child(
                    div()
                        .flex()
                        .flex_row()
                        .items_center()
                        .justify_between()
                        .gap(px(12.))
                        .child(
                            div()
                                .flex_1()
                                .min_w_0()
                                .truncate()
                                .text_size(px(11.5))
                                .text_color(rgb(th.text_secondary))
                                .child(caption),
                        )
                        .child(mono_txt(
                            format!("{pct}%"),
                            11.,
                            FontWeight::SEMIBOLD,
                            th.text_secondary,
                        )),
                ),
        )
    }

    // -- Results ----------------------------------------------------------

    fn render_results_card(&self, th: &Theme, cx: &mut Context<Self>) -> impl IntoElement {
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

        grouped_card(th)
            .child(
                div()
                    .flex()
                    .flex_row()
                    .items_center()
                    .gap(px(10.))
                    .px(px(16.))
                    .py(px(12.))
                    .child(txt(
                        "Output Stems",
                        13.,
                        FontWeight::SEMIBOLD,
                        th.text_primary,
                    ))
                    .child(txt(
                        header_meta,
                        11.,
                        FontWeight::NORMAL,
                        th.text_secondary,
                    ))
                    .child(div().flex_1())
                    .when(self.done_summary.is_some(), |el| {
                        el.child(secondary_button(
                            ("open-folder", 0),
                            "Open Folder",
                            !busy,
                            th,
                            cx.listener({
                                let out_dir = out_dir.clone();
                                move |this, _: &ClickEvent, _, _| {
                                    this.open_folder(&out_dir);
                                }
                            }),
                        ))
                    }),
            )
            .child(hairline(th))
            .child(
                div().p(px(10.)).when(written.is_empty() && !skipped.is_empty(), |el| {
                    el.child(
                        div()
                            .py(px(4.))
                            .px(px(4.))
                            .text_size(px(12.))
                            .text_color(rgb(th.text_secondary))
                            .child("All selected stems were silent and skipped."),
                    )
                })
                .when(!written.is_empty(), |el| {
                    el.child(
                        div()
                            .w_full()
                            .flex()
                            .flex_col()
                            .bg(rgb(th.inset_bg))
                            .border_1()
                            .border_color(rgba(th.card_border))
                            .rounded(px(8.))
                            .overflow_hidden()
                            .children(written.into_iter().enumerate().map(
                                |(row_idx, (index, entry))| {
                                    self.render_stem_row(index, entry, row_idx > 0, th, cx)
                                },
                            )),
                    )
                }),
            )
            .when(!skipped.is_empty(), |el| {
                let names: Vec<&str> = skipped.iter().map(|e| e.label.as_str()).collect();
                el.child(
                    div()
                        .px(px(16.))
                        .pb(px(12.))
                        .pt(px(2.))
                        .text_size(px(11.))
                        .text_color(rgb(th.text_tertiary))
                        .child(format!(
                            "{} silent {} skipped below {:.0} dBFS: {}",
                            skipped.len(),
                            if skipped.len() == 1 { "stem" } else { "stems" },
                            self.silence_db,
                            names.join(", ")
                        )),
                )
            })
    }

    fn render_stem_row(
        &self,
        index: usize,
        entry: &StemEntry,
        show_top_border: bool,
        th: &Theme,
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
            .px(px(12.))
            .py(px(9.))
            .when(show_top_border, |el| {
                el.border_t_1().border_color(rgba(th.divider))
            })
            .child(
                div()
                    .w(px(120.))
                    .flex_shrink_0()
                    .flex()
                    .flex_col()
                    .gap(px(1.))
                    .child(txt(entry.label.clone(), 13., FontWeight::MEDIUM, th.text_primary))
                    .child(txt(
                        format!("{}.{}", entry.name, ext.to_ascii_lowercase()),
                        11.,
                        FontWeight::NORMAL,
                        th.text_secondary,
                    )),
            )
            .child(
                div()
                    .flex_1()
                    .min_w(px(120.))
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
                            .child(mono_txt(
                                rms_text,
                                11.,
                                FontWeight::NORMAL,
                                th.text_secondary,
                            ))
                            .child(mono_txt(
                                format!("Peak {peak_text}"),
                                10.,
                                FontWeight::NORMAL,
                                th.text_tertiary,
                            )),
                    )
                    .child(
                        div()
                            .w_full()
                            .h(px(4.))
                            .rounded_full()
                            .bg(rgb(th.track_bg))
                            .overflow_hidden()
                            .child(
                                div()
                                    .h_full()
                                    .rounded_full()
                                    .bg(rgb(th.accent))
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
                    .h(px(26.))
                    .px(px(11.))
                    .rounded(px(6.))
                    .border_1()
                    .when(playing, |el| {
                        el.bg(rgba(th.accent_tint))
                            .border_color(rgba(th.accent_border))
                    })
                    .when(!playing, |el| {
                        el.bg(rgb(th.button_bg))
                            .border_color(rgba(th.button_border))
                    })
                    .when(can_play, |el| {
                        el.cursor_pointer().on_click(cx.listener(
                            move |this, _: &ClickEvent, _, cx| {
                                this.toggle_play(index);
                                cx.notify();
                            },
                        ))
                    })
                    .child(txt(
                        if playing { "Stop" } else { "Play" },
                        12.,
                        FontWeight::MEDIUM,
                        if playing { th.accent } else { th.text_primary },
                    )),
            )
            .child(secondary_button(
                ("reveal", index),
                "Reveal",
                path_for_reveal.is_some(),
                th,
                cx.listener(move |this, _: &ClickEvent, _, cx| {
                    if let Some(path) = &path_for_reveal {
                        this.reveal_path(path);
                    }
                    cx.notify();
                }),
            ))
    }

    // -- Footer action bar ------------------------------------------------

    fn render_footer(&self, th: &Theme, cx: &mut Context<Self>) -> impl IntoElement {
        let busy = self.is_busy();
        let locked = self.is_locked();
        let any_stems = !self.selected_stems_for(self.model).is_empty();
        let can_separate = !locked
            && self.input_path.is_some()
            && any_stems
            && self.root_path.is_some()
            && self.uv_path.is_some();
        let cancelling = self.phase == RunPhase::Cancelling;

        let status_left = match self.phase {
            RunPhase::Running | RunPhase::Cancelling => {
                let secs = self
                    .start_instant
                    .map(|i| i.elapsed().as_secs_f64())
                    .unwrap_or(0.0);
                format!(
                    "{} · Elapsed {}",
                    stage_title(&self.stage, self.phase),
                    format_clock(secs)
                )
            }
            RunPhase::Completed => self
                .done_summary
                .as_ref()
                .map(|s| format!("Finished in {:.1}s", s.elapsed_s))
                .unwrap_or_else(|| "Finished".to_string()),
            RunPhase::Failed => "Separation failed".to_string(),
            RunPhase::Cancelled => "Cancelled".to_string(),
            RunPhase::Idle => {
                if self.is_model_cached(self.model) {
                    format!("{} ready", self.model.download_label())
                } else {
                    format!("{} not downloaded", self.model.download_label())
                }
            }
        };

        let pending_prompt = self.pending_download_model.map(|pending| {
            div()
                .w_full()
                .flex()
                .flex_row()
                .items_center()
                .gap(px(10.))
                .px(px(12.))
                .py(px(9.))
                .rounded(px(8.))
                .bg(rgb(th.card_bg))
                .border_1()
                .border_color(rgba(th.card_border))
                .child(
                    div()
                        .flex_1()
                        .min_w_0()
                        .text_size(px(12.5))
                        .font_weight(FontWeight::MEDIUM)
                        .text_color(rgb(th.text_primary))
                        .child(format!(
                            "{} ({}) is not downloaded yet. Download and separate?",
                            pending.download_label(),
                            pending.download_size_label()
                        )),
                )
                .child(secondary_button(
                    ("pending-cancel", 0),
                    "Cancel",
                    !busy && !self.download_active,
                    th,
                    cx.listener(|this, _: &ClickEvent, _, cx| {
                        this.cancel_pending_download(cx);
                    }),
                ))
                .child(primary_button(
                    ("pending-download", 1),
                    "Download & Separate",
                    !busy && !self.download_active,
                    th,
                    cx.listener(|this, _: &ClickEvent, _, cx| {
                        this.confirm_download_and_separate(cx);
                    }),
                ))
                .into_any_element()
        });

        let error_banner = self.error_message.clone().map(|message| {
            div()
                .w_full()
                .flex()
                .flex_row()
                .items_center()
                .gap(px(8.))
                .px(px(12.))
                .py(px(8.))
                .rounded(px(8.))
                .bg(rgba(th.danger_tint))
                .border_1()
                .border_color(rgba(th.danger_border))
                .child(div().size(px(6.)).flex_shrink_0().rounded_full().bg(rgb(th.danger)))
                .child(
                    div()
                        .flex_1()
                        .min_w_0()
                        .text_size(px(12.))
                        .text_color(rgb(th.danger))
                        .child(message),
                )
                .into_any_element()
        });

        div()
            .w_full()
            .flex_shrink_0()
            .bg(rgb(th.canvas_bg))
            .border_t_1()
            .border_color(rgba(th.divider))
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(10.))
                    .px(px(24.))
                    .py(px(12.))
                    .when_some(pending_prompt, |el, prompt| el.child(prompt))
                    .when_some(error_banner, |el, banner| el.child(banner))
                    .child(
                        div()
                            .flex()
                            .flex_row()
                            .items_center()
                            .justify_between()
                            .gap(px(12.))
                            .child(txt(
                                status_left,
                                12.,
                                FontWeight::NORMAL,
                                th.text_secondary,
                            ))
                            .child(
                                div()
                                    .flex()
                                    .flex_row()
                                    .items_center()
                                    .gap(px(8.))
                                    .when(busy, |el| {
                                        el.child(destructive_button(
                                            ("cancel-button", 0),
                                            if cancelling { "Force Stop" } else { "Cancel" },
                                            true,
                                            th,
                                            cx.listener(|this, _: &ClickEvent, _, cx| {
                                                this.cancel_run(cx);
                                            }),
                                        ))
                                    })
                                    .when(!busy, |el| {
                                        el.child(primary_button(
                                            ("separate-button", 0),
                                            "Separate",
                                            can_separate,
                                            th,
                                            cx.listener(|this, _: &ClickEvent, _, cx| {
                                                this.start_run(cx);
                                            }),
                                        ))
                                    }),
                            ),
                    ),
            )
    }
}

fn section_header(label: &'static str, th: &Theme) -> Div {
    div()
        .px(px(10.))
        .pt(px(12.))
        .pb(px(6.))
        .text_size(px(11.))
        .font_weight(FontWeight::SEMIBOLD)
        .text_color(rgb(th.text_tertiary))
        .child(label)
}

// ---------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------

fn main() {
    Application::new().run(|cx: &mut App| {
        let bounds = Bounds::centered(None, size(px(860.), px(640.)), cx);
        cx.on_window_closed(|cx| {
            if cx.windows().is_empty() {
                cx.quit();
            }
        })
        .detach();

        cx.open_window(
            WindowOptions {
                window_bounds: Some(WindowBounds::Windowed(bounds)),
                window_min_size: Some(size(px(760.), px(560.))),
                titlebar: Some(gpui::TitlebarOptions {
                    title: Some(SharedString::from("StemLab")),
                    appears_transparent: true,
                    traffic_light_position: Some(point(px(18.), px(19.))),
                }),
                ..Default::default()
            },
            |window, cx| cx.new(|cx| StemLabApp::new(window, cx)),
        )
        .expect("failed to open StemLab window");
        cx.activate(true);
    });
}

