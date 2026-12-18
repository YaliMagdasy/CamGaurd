use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use crossbeam_channel::{select, unbounded, Receiver};
use eframe::egui;
use global_hotkey::{GlobalHotKeyEvent, HotKeyState};
use raw_window_handle::{HasWindowHandle, RawWindowHandle};
use sysinfo::{Pid, ProcessRefreshKind, ProcessesToUpdate, System};
use tray_icon::menu::MenuEvent;
use tray_icon::{MouseButton, MouseButtonState, TrayIconEvent};

use camguard_core::config::{AppConfig, ComputeDevice, Intensity, PerformancePreset};
use camguard_core::defenses::DefenseId;
use camguard_core::roi::RoiKind;
use camguard_core::telemetry::{SharedTelemetry, TelemetrySnapshot};

use crate::capture::{self, CameraDescriptor};
use crate::runtime::{RuntimeCommand, RuntimeHandle};
use crate::ui::hotkey::HotkeyHandle;
use crate::ui::tray::{TrayHandle, TrayMenuIds};
use crate::ui::WindowController;

const MAX_CONTENT_WIDTH: f32 = 760.0;
const PRIORITY_COL_W: f32 = 96.0;

enum UiCommand {
    SyncState,
    Quit,
}

/// Lightweight `egui` control panel hosted in `eframe`.
pub struct CamGuardApp {
    config: AppConfig,
    config_path: PathBuf,
    config_dirty: bool,
    last_config_save: Instant,

    runtime: RuntimeHandle,
    cameras: Vec<CameraDescriptor>,
    preview_texture: Option<egui::TextureHandle>,
    last_preview_seq: u64,
    preview_open: bool,

    window: WindowController,
    should_quit: Arc<AtomicBool>,
    ui_rx: Receiver<UiCommand>,
    tray: Option<TrayHandle>,
    _hotkey: Option<HotkeyHandle>,
    last_synced_paused: bool,

    sys: System,
    pid: Option<Pid>,
    last_sys_refresh: Instant,
    cpu_pct: f32,
    gpu_monitor: Option<crate::ui::gpu_stats::ProcessGpuMonitor>,
    gpu_pct: Option<f32>,
    ram_mb: u64,
    status_toast: Option<String>,
    #[cfg(target_os = "windows")]
    camguard_vcam_installed: bool,
    #[cfg(target_os = "windows")]
    vcam_busy: bool,
    #[cfg(target_os = "windows")]
    vcam_action_rx: Option<Receiver<Result<String, String>>>,
}

impl CamGuardApp {
    pub fn new(
        cc: &eframe::CreationContext<'_>,
        config: AppConfig,
        config_path: PathBuf,
    ) -> Self {
        apply_dark_theme(&cc.egui_ctx);

        let hwnd_raw = extract_win32_hwnd(cc);
        let window = WindowController::new(cc.egui_ctx.clone(), hwnd_raw);

        let cameras = capture::enumerate_cameras();
        let runtime = RuntimeHandle::spawn(config.clone(), None);

        let tray = match TrayHandle::new(config.paused) {
            Ok(t) => Some(t),
            Err(err) => {
                tracing::warn!(error = %err, "System tray initialization failed");
                None
            }
        };

        let (hotkey, hotkey_id) = match HotkeyHandle::register_default_pause() {
            Ok(hk) => {
                let id = hk.toggle_pause_id;
                runtime.telemetry().set_hotkey_status(true, None);
                (Some(hk), Some(id))
            }
            Err(err) => {
                let note = format!("Hotkey Ctrl+Shift+P unavailable ({err})");
                tracing::warn!("{note}");
                runtime.telemetry().set_hotkey_status(false, Some(note));
                (None, None)
            }
        };

        let (ui_tx, ui_rx) = unbounded();
        let should_quit = Arc::new(AtomicBool::new(false));
        let tray_ids = tray.as_ref().map(|t| t.ids.clone());

        spawn_event_bridge(
            tray_ids,
            hotkey_id,
            window.clone(),
            runtime.paused_arc(),
            Arc::clone(runtime.telemetry()),
            Arc::clone(&should_quit),
            ui_tx,
            cc.egui_ctx.clone(),
        );

        let pid = sysinfo::get_current_pid().ok();
        let mut sys = System::new();
        if let Some(p) = pid {
            sys.refresh_processes_specifics(
                ProcessesToUpdate::Some(&[p]),
                true,
                ProcessRefreshKind::nothing().with_cpu().with_memory(),
            );
        }

        let gpu_monitor = crate::ui::gpu_stats::ProcessGpuMonitor::new_for_current_process();
        let initial_gpu_pct = gpu_monitor.as_ref().map(|_| 0.0);

        let last_synced_paused = config.paused;
        Self {
            config,
            config_path,
            config_dirty: false,
            last_config_save: Instant::now(),
            runtime,
            cameras,
            preview_texture: None,
            last_preview_seq: 0,
            preview_open: false,
            window,
            should_quit,
            ui_rx,
            tray,
            _hotkey: hotkey,
            last_synced_paused,
            sys,
            pid,
            last_sys_refresh: Instant::now(),
            cpu_pct: 0.0,
            gpu_monitor,
            gpu_pct: initial_gpu_pct,
            ram_mb: 0,
            status_toast: None,
            #[cfg(target_os = "windows")]
            camguard_vcam_installed: crate::output::win_shm::is_registered(
                crate::output::win_shm::WinVirtualCamKind::CamGuard,
            ),
            #[cfg(target_os = "windows")]
            vcam_busy: false,
            #[cfg(target_os = "windows")]
            vcam_action_rx: None,
        }
    }

    #[cfg(test)]
    fn new_for_test(ctx: &egui::Context) -> Self {
        apply_dark_theme(ctx);
        let mut config = AppConfig::default();
        config.output.enabled = false;
        let runtime = RuntimeHandle::spawn_with_opener(config.clone(), Some(1), |_| {
            Err(crate::capture::CaptureError::NoCamera)
        });
        let (_ui_tx, ui_rx) = unbounded();
        Self {
            last_synced_paused: config.paused,
            config,
            config_path: PathBuf::from("camguard_test_unused.toml"),
            config_dirty: false,
            last_config_save: Instant::now(),
            runtime,
            cameras: Vec::new(),
            preview_texture: None,
            last_preview_seq: 0,
            preview_open: false,
            window: WindowController::new(ctx.clone(), 0),
            should_quit: Arc::new(AtomicBool::new(false)),
            ui_rx,
            tray: None,
            _hotkey: None,
            sys: System::new(),
            pid: None,
            last_sys_refresh: Instant::now(),
            cpu_pct: 0.0,
            gpu_monitor: None,
            gpu_pct: Some(0.0),
            ram_mb: 0,
            status_toast: None,
            #[cfg(target_os = "windows")]
            camguard_vcam_installed: false,
            #[cfg(target_os = "windows")]
            vcam_busy: false,
            #[cfg(target_os = "windows")]
            vcam_action_rx: None,
        }
    }

    fn flush_config_if_dirty(&mut self, force: bool) {
        if !self.config_dirty {
            return;
        }
        if !force && self.last_config_save.elapsed() < Duration::from_millis(300) {
            return;
        }
        match self.config.save(&self.config_path) {
            Ok(()) => {
                self.config_dirty = false;
                self.last_config_save = Instant::now();
            }
            Err(err) => {
                tracing::warn!(error = %err, "Failed to save config");
                self.status_toast = Some(format!("Config save failed: {err}"));
            }
        }
    }

    fn refresh_process_stats(&mut self) {
        if self.last_sys_refresh.elapsed() < Duration::from_secs(1) {
            return;
        }
        self.last_sys_refresh = Instant::now();
        if let Some(mon) = &mut self.gpu_monitor {
            self.gpu_pct = Some(mon.sample_pct());
        }
        if let Some(p) = self.pid {
            self.sys.refresh_processes_specifics(
                ProcessesToUpdate::Some(&[p]),
                true,
                ProcessRefreshKind::nothing().with_cpu().with_memory(),
            );
            if let Some(proc_info) = self.sys.process(p) {
                let ncpus = self.sys.cpus().len().max(1) as f32;
                self.cpu_pct = proc_info.cpu_usage() / ncpus;
                self.ram_mb = proc_info.memory() / (1024 * 1024);
                self.runtime.telemetry().set_resource_usage(
                    self.cpu_pct,
                    self.gpu_pct,
                    self.ram_mb as u32,
                );
            }
        }
    }

    fn selected_camera_label(&self) -> String {
        if self.cameras.is_empty() {
            return "No camera detected".to_owned();
        }
        self.cameras
            .iter()
            .find(|c| c.id == self.config.camera.source)
            .map(|c| c.name.clone())
            .unwrap_or_else(|| {
                if self.config.camera.source == capture::AUTO_CAMERA_ID {
                    "Auto (Default Webcam)".to_owned()
                } else {
                    format!("{} (disconnected)", self.config.camera.source)
                }
            })
    }

    fn update_preview_texture(&mut self, ctx: &egui::Context, camera_connected: bool) {
        if !camera_connected {
            self.preview_texture = None;
            return;
        }
        if !self.window.is_visible() || !self.preview_open {
            return;
        }
        let updated = self
            .runtime
            .preview()
            .read_if_newer(self.last_preview_seq, |buf| {
                let img = egui::ColorImage::from_rgba_unmultiplied(
                    [buf.width as usize, buf.height as usize],
                    &buf.rgba,
                );
                (buf.sequence, img)
            });

        if let Some((seq, img)) = updated {
            self.last_preview_seq = seq;
            match &mut self.preview_texture {
                Some(handle) => handle.set(img, egui::TextureOptions::LINEAR),
                None => {
                    self.preview_texture = Some(ctx.load_texture(
                        "camguard_preview",
                        img,
                        egui::TextureOptions::LINEAR,
                    ));
                }
            }
        }
    }

    #[cfg(target_os = "windows")]
    fn poll_vcam_action(&mut self) {
        let Some(rx) = &self.vcam_action_rx else {
            return;
        };
        match rx.try_recv() {
            Ok(Ok(msg)) => {
                self.vcam_busy = false;
                self.vcam_action_rx = None;
                self.status_toast = Some(msg);
                self.camguard_vcam_installed = crate::output::win_shm::is_registered(
                    crate::output::win_shm::WinVirtualCamKind::CamGuard,
                );
                self.runtime.send(RuntimeCommand::ReconnectSink);
            }
            Ok(Err(err)) => {
                self.vcam_busy = false;
                self.vcam_action_rx = None;
                self.status_toast = Some(err);
            }
            Err(crossbeam_channel::TryRecvError::Empty) => {}
            Err(crossbeam_channel::TryRecvError::Disconnected) => {
                self.vcam_busy = false;
                self.vcam_action_rx = None;
            }
        }
    }

    #[cfg(target_os = "windows")]
    fn render_vcam_driver_button(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        let installed = self.camguard_vcam_installed;
        let label = if self.vcam_busy {
            "Working..."
        } else if installed {
            "Uninstall Driver"
        } else {
            "Install Driver"
        };

        let btn = if !installed && !self.vcam_busy {
            egui::Button::new(
                egui::RichText::new(label)
                    .small()
                    .color(egui::Color32::from_rgb(236, 253, 245)),
            )
            .fill(egui::Color32::from_rgb(6, 95, 70))
        } else {
            egui::Button::new(egui::RichText::new(label).small())
        };

        if ui.add_enabled(!self.vcam_busy, btn).clicked() {
            let Some(dll) = crate::output::vcam_reg::find_vcam_dll() else {
                self.status_toast =
                    Some("camguard_vcam.dll not found next to camguard.exe".to_owned());
                return;
            };
            self.vcam_busy = true;
            self.status_toast = None;
            let (tx, rx) = unbounded();
            self.vcam_action_rx = Some(rx);
            let ctx_clone = ctx.clone();

            thread::Builder::new()
                .name("camguard-vcam-reg".to_owned())
                .spawn(move || {
                    let res = if installed {
                        crate::output::vcam_reg::uninstall_vcam_elevated(&dll)
                            .map(|()| "CamGuard Virtual Camera driver uninstalled.".to_owned())
                    } else {
                        crate::output::vcam_reg::install_vcam_elevated(&dll)
                            .map(|()| "CamGuard Virtual Camera driver installed.".to_owned())
                    };
                    let _ = tx.send(res);
                    ctx_clone.request_repaint();
                })
                .ok();
        }
    }

    fn draw_ui(&mut self, ctx: &egui::Context, snap: &TelemetrySnapshot, current_paused: bool) {
        let is_initializing = !snap.camera_connected && snap.source_label == "Initializing...";
        let no_camera_detected = !is_initializing
            && (self.cameras.is_empty()
                || (!snap.camera_connected && snap.source_label == "No camera detected"));

        // 1. Fixed Header Bar
        egui::TopBottomPanel::top("camguard_header")
            .resizable(false)
            .show_separator_line(true)
            .frame(
                egui::Frame::NONE
                    .fill(egui::Color32::from_rgb(14, 19, 25))
                    .inner_margin(egui::Margin::symmetric(14, 10)),
            )
            .show(ctx, |ui| {
                centered_column(ui, MAX_CONTENT_WIDTH, |ui| {
                    split_row(
                        ui,
                        28.0,
                        |ui| {
                            let quit_btn = egui::Button::new(
                                egui::RichText::new("Quit")
                                    .small()
                                    .color(egui::Color32::from_rgb(254, 226, 226)),
                            )
                            .fill(egui::Color32::from_rgb(127, 29, 29));
                            if ui
                                .add(quit_btn)
                                .on_hover_cursor(egui::CursorIcon::PointingHand)
                                .on_hover_text("Exit CamGuard completely")
                                .clicked()
                            {
                                self.should_quit.store(true, Ordering::SeqCst);
                                ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                            }

                            if ui
                                .small_button("Hide")
                                .on_hover_cursor(egui::CursorIcon::PointingHand)
                                .on_hover_text("Hide window to system tray")
                                .clicked()
                            {
                                self.window.hide();
                            }
                        },
                        |ui| {
                            let (dot_color, dot_tip) = if !snap.camera_connected && !is_initializing
                            {
                                (
                                    egui::Color32::from_rgb(239, 68, 68),
                                    "No physical camera connected",
                                )
                            } else if is_initializing {
                                (
                                    egui::Color32::from_rgb(100, 116, 139),
                                    "Initializing camera...",
                                )
                            } else if current_paused {
                                (
                                    egui::Color32::from_rgb(245, 158, 11),
                                    "Protection paused (raw passthrough)",
                                )
                            } else {
                                (
                                    egui::Color32::from_rgb(16, 185, 129),
                                    "Protection active",
                                )
                            };
                            let (rect, dot_resp) =
                                ui.allocate_exact_size(egui::vec2(10.0, 10.0), egui::Sense::hover());
                            ui.painter().circle_filled(rect.center(), 4.5, dot_color);
                            dot_resp.on_hover_text(dot_tip);

                            ui.label(
                                egui::RichText::new("CamGuard")
                                    .strong()
                                    .size(19.0)
                                    .color(egui::Color32::WHITE),
                            );
                            ui.label(
                                egui::RichText::new(format!("v{}", env!("CARGO_PKG_VERSION")))
                                    .small()
                                    .color(egui::Color32::from_rgb(130, 145, 165)),
                            );
                        },
                    );
                });
            });

        // 2. Fixed Footer Telemetry
        egui::TopBottomPanel::bottom("camguard_footer")
            .resizable(false)
            .show_separator_line(true)
            .frame(
                egui::Frame::NONE
                    .fill(egui::Color32::from_rgb(14, 19, 25))
                    .inner_margin(egui::Margin::symmetric(14, 8)),
            )
            .show(ctx, |ui| {
                centered_column(ui, MAX_CONTENT_WIDTH, |ui| {
                    let footer_text = match self.gpu_pct {
                        Some(gpu) => format!(
                            "{:.1} FPS · {:.2} ms · CPU {:.1}% · GPU {:.1}% · {} MB · dropped {}",
                            snap.fps,
                            snap.frame_time_ms,
                            self.cpu_pct,
                            gpu,
                            self.ram_mb,
                            snap.frames_dropped
                        ),
                        None => format!(
                            "{:.1} FPS · {:.2} ms · CPU {:.1}% · {} MB · dropped {}",
                            snap.fps,
                            snap.frame_time_ms,
                            self.cpu_pct,
                            self.ram_mb,
                            snap.frames_dropped
                        ),
                    };
                    ui.add(
                        egui::Label::new(
                            egui::RichText::new(&footer_text)
                                .small()
                                .color(egui::Color32::from_rgb(148, 163, 184)),
                        )
                        .truncate(),
                    )
                    .on_hover_text(footer_text);
                });
            });

        // 3. Scrollable Responsive Central Content
        egui::CentralPanel::default()
            .frame(
                egui::Frame::central_panel(&ctx.style())
                    .inner_margin(egui::Margin::ZERO)
                    .fill(egui::Color32::from_rgb(17, 22, 29)),
            )
            .show(ctx, |ui| {
                egui::ScrollArea::vertical()
                    .id_salt("camguard_scroll")
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        egui::Frame::NONE
                            .inner_margin(egui::Margin::symmetric(14, 12))
                            .show(ui, |ui| {
                                centered_column(ui, MAX_CONTENT_WIDTH, |ui| {
                                    // Compact Master Pause / Resume Row
                                    let (btn_fill, btn_text_color, btn_label) = if current_paused {
                                        (
                                            egui::Color32::from_rgb(146, 64, 14),
                                            egui::Color32::from_rgb(254, 243, 199),
                                            "Paused · Resume",
                                        )
                                    } else {
                                        (
                                            egui::Color32::from_rgb(6, 95, 70),
                                            egui::Color32::from_rgb(236, 253, 245),
                                            "Protection Active",
                                        )
                                    };

                                    let mut toggle_pause_clicked = false;
                                    split_row(
                                        ui,
                                        32.0,
                                        |ui| {
                                            let master_btn = egui::Button::new(
                                                egui::RichText::new(btn_label)
                                                    .strong()
                                                    .size(13.5)
                                                    .color(btn_text_color),
                                            )
                                            .fill(btn_fill)
                                            .corner_radius(6.0)
                                            .min_size(egui::vec2(148.0, 28.0));

                                            if ui
                                                .add(master_btn)
                                                .on_hover_cursor(egui::CursorIcon::PointingHand)
                                                .clicked()
                                            {
                                                toggle_pause_clicked = true;
                                            }
                                        },
                                        |ui| {
                                            ui.label(
                                                egui::RichText::new("Protection")
                                                    .strong()
                                                    .size(15.5)
                                                    .color(egui::Color32::WHITE),
                                            );
                                            ui.add(
                                                egui::Label::new(
                                                    egui::RichText::new("Ctrl+Shift+P")
                                                        .small()
                                                        .color(egui::Color32::from_rgb(
                                                            148, 163, 184,
                                                        )),
                                                )
                                                .truncate(),
                                            );
                                        },
                                    );

                                    if toggle_pause_clicked {
                                        let now_paused = self.runtime.toggle_pause();
                                        self.last_synced_paused = now_paused;
                                        self.config.paused = now_paused;
                                        self.config_dirty = true;
                                        if let Some(tray) = &self.tray {
                                            tray.set_paused(now_paused);
                                        }
                                    }

                                    let warning_text = if no_camera_detected {
                                        Some("No camera detected - connect a webcam and click Refresh.")
                                    } else if !snap.camera_connected && !is_initializing {
                                        Some(
                                            snap.camera_note
                                                .as_deref()
                                                .unwrap_or(snap.source_label.as_str()),
                                        )
                                    } else {
                                        snap.hotkey_note.as_deref()
                                    };
                                    if let Some(warn) = warning_text {
                                        ui.add_space(4.0);
                                        ui.add(
                                            egui::Label::new(
                                                egui::RichText::new(warn)
                                                    .small()
                                                    .color(egui::Color32::from_rgb(245, 158, 11)),
                                            )
                                            .wrap(),
                                        );
                                    }

                                    ui.add_space(8.0);

                                    // Performance Mode Card
                                    card_frame(ui, |ui| {
                                        let card_w = ui.available_width();
                                        split_row(
                                            ui,
                                            22.0,
                                            |ui| {
                                                let (iw, ih) = self.config.preset.inference_size();
                                                let stride = self.config.preset.inference_stride();
                                                let scan_text = if card_w < 340.0 {
                                                    format!("1/{stride} frames · {iw}x{ih}")
                                                } else {
                                                    format!("AI scan: 1/{stride} frames · {iw}x{ih}")
                                                };
                                                ui.add(
                                                    egui::Label::new(
                                                        egui::RichText::new(scan_text)
                                                            .small()
                                                            .color(egui::Color32::from_rgb(
                                                                148, 163, 184,
                                                            )),
                                                    )
                                                    .truncate(),
                                                )
                                                .on_hover_text(
                                                    "Background AI detection frequency and downscaled model input resolution. Does not change your camera's output resolution.",
                                                );
                                            },
                                            |ui| {
                                                ui.label(
                                                    egui::RichText::new("Mode")
                                                        .strong()
                                                        .size(15.0),
                                                );
                                            },
                                        );
                                        ui.add_space(6.0);
                                        ui.horizontal_wrapped(|ui| {
                                            let avail = ui.available_width().max(1.0);
                                            let spacing = ui.spacing().item_spacing.x;
                                            let btn_w =
                                                ((avail - spacing * 2.0) / 3.0).floor().max(96.0);
                                            for preset in PerformancePreset::ALL {
                                                let selected = self.config.preset == preset;
                                                let (fill, stroke, text_col) = if selected {
                                                    (
                                                        egui::Color32::from_rgb(16, 185, 129),
                                                        egui::Stroke::new(
                                                            1.0,
                                                            egui::Color32::from_rgb(52, 211, 153),
                                                        ),
                                                        egui::Color32::from_rgb(10, 20, 16),
                                                    )
                                                } else {
                                                    (
                                                        egui::Color32::from_rgb(31, 41, 55),
                                                        egui::Stroke::new(
                                                            1.0,
                                                            egui::Color32::from_rgb(51, 65, 85),
                                                        ),
                                                        egui::Color32::from_rgb(203, 213, 225),
                                                    )
                                                };
                                                let btn = egui::Button::new(
                                                    egui::RichText::new(preset.label())
                                                        .size(13.0)
                                                        .strong()
                                                        .color(text_col),
                                                )
                                                .fill(fill)
                                                .stroke(stroke)
                                                .corner_radius(6.0)
                                                .min_size(egui::vec2(btn_w, 32.0))
                                                .truncate();
                                                if ui
                                                    .add(btn)
                                                    .on_hover_cursor(egui::CursorIcon::PointingHand)
                                                    .clicked()
                                                    && !selected
                                                {
                                                    self.config.preset = preset;
                                                    self.config_dirty = true;
                                                    self.runtime
                                                        .send(RuntimeCommand::SetPreset(preset));
                                                }
                                            }
                                        });

                                        ui.add_space(8.0);
                                        split_row(
                                            ui,
                                            26.0,
                                            |ui| {
                                                ui.spacing_mut().item_spacing.x = 4.0;
                                                let gpu_supported = cfg!(target_os = "windows");
                                                for dev in [ComputeDevice::Gpu, ComputeDevice::Cpu]
                                                {
                                                    let selected = self.config.compute_device == dev;
                                                    let enabled = dev == ComputeDevice::Cpu
                                                        || gpu_supported;
                                                    let (label, tip) = match dev {
                                                        ComputeDevice::Cpu => (
                                                            "CPU",
                                                            "Run face detection on CPU (low power, no spin-wait)",
                                                        ),
                                                        ComputeDevice::Gpu => {
                                                            if gpu_supported {
                                                                (
                                                                    "GPU",
                                                                    "Offload face detection to GPU via DirectML (Windows DX12)",
                                                                )
                                                            } else {
                                                                (
                                                                    "GPU",
                                                                    "DirectML GPU offloading is available on Windows",
                                                                )
                                                            }
                                                        }
                                                    };
                                                    let (fill, stroke, text_col) = if selected {
                                                        (
                                                            egui::Color32::from_rgb(16, 185, 129),
                                                            egui::Stroke::new(
                                                                1.0,
                                                                egui::Color32::from_rgb(
                                                                    52, 211, 153,
                                                                ),
                                                            ),
                                                            egui::Color32::from_rgb(10, 20, 16),
                                                        )
                                                    } else {
                                                        (
                                                            egui::Color32::from_rgb(31, 41, 55),
                                                            egui::Stroke::new(
                                                                1.0,
                                                                egui::Color32::from_rgb(
                                                                    51, 65, 85,
                                                                ),
                                                            ),
                                                            egui::Color32::from_rgb(203, 213, 225),
                                                        )
                                                    };
                                                    let btn = egui::Button::new(
                                                        egui::RichText::new(label)
                                                            .size(12.5)
                                                            .strong()
                                                            .color(text_col),
                                                    )
                                                    .fill(fill)
                                                    .stroke(stroke)
                                                    .corner_radius(5.0)
                                                    .min_size(egui::vec2(52.0, 24.0));
                                                    if ui
                                                        .add_enabled(enabled, btn)
                                                        .on_hover_cursor(
                                                            egui::CursorIcon::PointingHand,
                                                        )
                                                        .on_hover_text(tip)
                                                        .clicked()
                                                        && !selected
                                                    {
                                                        self.config.compute_device = dev;
                                                        self.config_dirty = true;
                                                        self.runtime.send(
                                                            RuntimeCommand::SetComputeDevice(dev),
                                                        );
                                                    }
                                                }
                                            },
                                            |ui| {
                                                ui.label(
                                                    egui::RichText::new("AI Engine")
                                                        .strong()
                                                        .size(13.5),
                                                );
                                                if !snap.ml_status.is_empty() {
                                                    ui.add(
                                                        egui::Label::new(
                                                            egui::RichText::new(&snap.ml_status)
                                                                .small()
                                                                .color(egui::Color32::from_rgb(
                                                                    148, 163, 184,
                                                                )),
                                                        )
                                                        .truncate(),
                                                    )
                                                    .on_hover_text(&snap.ml_status);
                                                }
                                            },
                                        );
                                    });

                                    ui.add_space(8.0);

                                    // Defense Modules Card
                                    card_frame(ui, |ui| {
                                        ui.label(
                                            egui::RichText::new("Defense Modules")
                                                .strong()
                                                .size(15.0),
                                        );

                                        ui.add_space(6.0);

                                        split_row(
                                            ui,
                                            22.0,
                                            |ui| {
                                                ui.allocate_ui_with_layout(
                                                    egui::vec2(PRIORITY_COL_W, 22.0),
                                                    egui::Layout::centered_and_justified(
                                                        egui::Direction::LeftToRight,
                                                    ),
                                                    |ui| {
                                                        ui.label(
                                                            egui::RichText::new("Priority")
                                                                .size(13.0)
                                                                .strong()
                                                                .color(egui::Color32::from_rgb(
                                                                    148, 163, 184,
                                                                )),
                                                        );
                                                    },
                                                );
                                            },
                                            |ui| {
                                                ui.label(
                                                    egui::RichText::new("Module")
                                                        .size(13.0)
                                                        .strong()
                                                        .color(egui::Color32::from_rgb(
                                                            148, 163, 184,
                                                        )),
                                                );
                                            },
                                        );

                                        let sep_y = ui.cursor().top() + 2.0;
                                        let sep_left = ui.max_rect().left();
                                        let sep_right = sep_left + ui.available_width();
                                        ui.painter().hline(
                                            sep_left..=sep_right,
                                            sep_y,
                                            egui::Stroke::new(
                                                1.0,
                                                egui::Color32::from_rgb(38, 49, 64),
                                            ),
                                        );
                                        ui.add_space(6.0);

                                        let mut defenses_changed = false;
                                        for id in DefenseId::ALL {
                                            let setting = self.config.defenses.get_mut(id);
                                            let was_enabled = setting.enabled;
                                            let mut row_enabled = was_enabled;
                                            let mut row_intensity = setting.intensity;

                                            split_row(
                                                ui,
                                                30.0,
                                                |ui| {
                                                    priority_selector(
                                                        ui,
                                                        &mut row_intensity,
                                                        was_enabled,
                                                    );
                                                },
                                                |ui| {
                                                    toggle_switch(ui, &mut row_enabled);

                                                    let label_color = if row_enabled {
                                                        egui::Color32::from_rgb(226, 232, 240)
                                                    } else {
                                                        egui::Color32::from_rgb(130, 145, 165)
                                                    };

                                                    let lbl_resp = ui
                                                        .add(
                                                            egui::Label::new(
                                                                egui::RichText::new(id.label())
                                                                    .size(14.5)
                                                                    .color(label_color),
                                                            )
                                                            .truncate()
                                                            .sense(egui::Sense::click()),
                                                        )
                                                        .on_hover_cursor(
                                                            egui::CursorIcon::PointingHand,
                                                        )
                                                        .on_hover_text(id.description());
                                                    if lbl_resp.clicked() {
                                                        row_enabled = !row_enabled;
                                                    }
                                                },
                                            );

                                            if row_enabled != setting.enabled
                                                || row_intensity != setting.intensity
                                            {
                                                setting.enabled = row_enabled;
                                                setting.intensity = row_intensity;
                                                defenses_changed = true;
                                            }
                                        }

                                        ui.add_space(4.0);
                                        ui.add(
                                            egui::Label::new(
                                                egui::RichText::new(
                                                    "Note: More priority = more resources",
                                                )
                                                .small()
                                                .color(egui::Color32::from_rgb(130, 145, 165)),
                                            )
                                            .wrap(),
                                        );

                                        if defenses_changed {
                                            self.config_dirty = true;
                                            self.runtime.send(RuntimeCommand::UpdateDefenses(
                                                self.config.defenses.clone(),
                                            ));
                                        }
                                    });

                                    ui.add_space(8.0);

                                    // Devices Card
                                    card_frame(ui, |ui| {
                                        ui.label(
                                            egui::RichText::new("Devices")
                                                .strong()
                                                .size(15.0),
                                        );
                                        ui.add_space(6.0);

                                        let mut refresh_clicked = false;
                                        split_row(
                                            ui,
                                            28.0,
                                            |ui| {
                                                refresh_clicked =
                                                    ui.small_button("Refresh").clicked();
                                            },
                                            |ui| {
                                                ui.label("Camera:");
                                                let combo_w = (ui.available_width() - 4.0).max(40.0);
                                                let current_label = self.selected_camera_label();
                                                let selected_text = if no_camera_detected {
                                                    egui::RichText::new(&current_label).color(
                                                        egui::Color32::from_rgb(245, 158, 11),
                                                    )
                                                } else {
                                                    egui::RichText::new(&current_label)
                                                };
                                                let mut new_source: Option<String> = None;
                                                egui::ComboBox::from_id_salt("camera_select")
                                                    .width(combo_w)
                                                    .truncate()
                                                    .selected_text(selected_text)
                                                    .show_ui(ui, |ui| {
                                                        if self.cameras.is_empty() {
                                                            ui.label(
                                                                egui::RichText::new(
                                                                    "No camera detected",
                                                                )
                                                                .italics()
                                                                .color(egui::Color32::from_rgb(
                                                                    245, 158, 11,
                                                                )),
                                                            );
                                                        } else {
                                                            if ui
                                                                .selectable_label(
                                                                    self.config.camera.source
                                                                        == capture::AUTO_CAMERA_ID,
                                                                    "Auto (Default Webcam)",
                                                                )
                                                                .clicked()
                                                            {
                                                                new_source = Some(
                                                                    capture::AUTO_CAMERA_ID
                                                                        .to_owned(),
                                                                );
                                                            }
                                                            for cam in &self.cameras {
                                                                let sel = self.config.camera.source
                                                                    == cam.id;
                                                                if ui
                                                                    .selectable_label(
                                                                        sel, &cam.name,
                                                                    )
                                                                    .clicked()
                                                                {
                                                                    new_source =
                                                                        Some(cam.id.clone());
                                                                }
                                                            }
                                                        }
                                                    });

                                                if let Some(src) = new_source {
                                                    self.config.camera.source = src.clone();
                                                    self.config_dirty = true;
                                                    self.preview_texture = None;
                                                    self.runtime
                                                        .send(RuntimeCommand::SetCameraSource(src));
                                                }
                                            },
                                        );

                                        if refresh_clicked {
                                            self.cameras = capture::enumerate_cameras();
                                            if !self.cameras.is_empty() {
                                                let selected_missing = self.config.camera.source
                                                    != capture::AUTO_CAMERA_ID
                                                    && !self.cameras.iter().any(|c| {
                                                        c.id == self.config.camera.source
                                                    });
                                                if selected_missing {
                                                    self.config.camera.source =
                                                        capture::AUTO_CAMERA_ID.to_owned();
                                                    self.config_dirty = true;
                                                }
                                                if !snap.camera_connected || selected_missing {
                                                    self.preview_texture = None;
                                                    self.runtime.send(
                                                        RuntimeCommand::SetCameraSource(
                                                            self.config.camera.source.clone(),
                                                        ),
                                                    );
                                                }
                                            } else if snap.camera_connected {
                                                self.preview_texture = None;
                                                self.runtime.send(
                                                    RuntimeCommand::SetCameraSource(
                                                        self.config.camera.source.clone(),
                                                    ),
                                                );
                                            }
                                        }

                                        if no_camera_detected {
                                            ui.add_space(3.0);
                                            ui.add(
                                                egui::Label::new(
                                                    egui::RichText::new(
                                                        "No camera detected. Connect a webcam and click Refresh.",
                                                    )
                                                    .small()
                                                    .color(egui::Color32::from_rgb(245, 158, 11)),
                                                )
                                                .wrap(),
                                            );
                                        } else if let Some(note) = &snap.camera_note {
                                            ui.add_space(3.0);
                                            ui.add(
                                                egui::Label::new(
                                                    egui::RichText::new(note)
                                                        .small()
                                                        .color(egui::Color32::from_rgb(
                                                            245, 158, 11,
                                                        )),
                                                )
                                                .wrap(),
                                            );
                                        }

                                        ui.add_space(6.0);

                                        let out_color = if snap.sink_connected {
                                            egui::Color32::from_rgb(16, 185, 129)
                                        } else {
                                            egui::Color32::from_rgb(245, 158, 11)
                                        };
                                        let card_w = ui.available_width();

                                        if card_w >= 560.0 {
                                            split_row(
                                                ui,
                                                28.0,
                                                |ui| {
                                                    if ui.small_button("Retry").clicked() {
                                                        #[cfg(target_os = "windows")]
                                                        {
                                                            self.camguard_vcam_installed =
                                                                crate::output::win_shm::is_registered(
                                                                    crate::output::win_shm::WinVirtualCamKind::CamGuard,
                                                                );
                                                        }
                                                        self.runtime
                                                            .send(RuntimeCommand::ReconnectSink);
                                                    }
                                                    #[cfg(target_os = "windows")]
                                                    self.render_vcam_driver_button(ui, ctx);

                                                    let lbl = ui
                                                        .add(
                                                            egui::Label::new(
                                                                egui::RichText::new("Active")
                                                                    .small(),
                                                            )
                                                            .sense(egui::Sense::click()),
                                                        )
                                                        .on_hover_cursor(
                                                            egui::CursorIcon::PointingHand,
                                                        );
                                                    let sw = toggle_switch(
                                                        ui,
                                                        &mut self.config.output.enabled,
                                                    );
                                                    if lbl.clicked() {
                                                        self.config.output.enabled =
                                                            !self.config.output.enabled;
                                                    }
                                                    if lbl.clicked() || sw.changed() {
                                                        self.config_dirty = true;
                                                        self.runtime.send(
                                                            RuntimeCommand::SetOutputEnabled(
                                                                self.config.output.enabled,
                                                            ),
                                                        );
                                                    }
                                                },
                                                |ui| {
                                                    ui.label("Output:");
                                                    ui.add(
                                                        egui::Label::new(
                                                            egui::RichText::new(&snap.sink_label)
                                                                .color(out_color),
                                                        )
                                                        .truncate(),
                                                    )
                                                    .on_hover_text(&snap.sink_label);
                                                },
                                            );
                                        } else {
                                            split_row(
                                                ui,
                                                28.0,
                                                |ui| {
                                                    let lbl = ui
                                                        .add(
                                                            egui::Label::new(
                                                                egui::RichText::new("Active")
                                                                    .small(),
                                                            )
                                                            .sense(egui::Sense::click()),
                                                        )
                                                        .on_hover_cursor(
                                                            egui::CursorIcon::PointingHand,
                                                        );
                                                    let sw = toggle_switch(
                                                        ui,
                                                        &mut self.config.output.enabled,
                                                    );
                                                    if lbl.clicked() {
                                                        self.config.output.enabled =
                                                            !self.config.output.enabled;
                                                    }
                                                    if lbl.clicked() || sw.changed() {
                                                        self.config_dirty = true;
                                                        self.runtime.send(
                                                            RuntimeCommand::SetOutputEnabled(
                                                                self.config.output.enabled,
                                                            ),
                                                        );
                                                    }
                                                },
                                                |ui| {
                                                    ui.label("Output:");
                                                    ui.add(
                                                        egui::Label::new(
                                                            egui::RichText::new(&snap.sink_label)
                                                                .color(out_color),
                                                        )
                                                        .truncate(),
                                                    )
                                                    .on_hover_text(&snap.sink_label);
                                                },
                                            );
                                            ui.add_space(4.0);
                                            ui.horizontal_wrapped(|ui| {
                                                #[cfg(target_os = "windows")]
                                                self.render_vcam_driver_button(ui, ctx);
                                                if ui.small_button("Retry").clicked() {
                                                    #[cfg(target_os = "windows")]
                                                    {
                                                        self.camguard_vcam_installed =
                                                            crate::output::win_shm::is_registered(
                                                                crate::output::win_shm::WinVirtualCamKind::CamGuard,
                                                            );
                                                    }
                                                    self.runtime
                                                        .send(RuntimeCommand::ReconnectSink);
                                                }
                                            });
                                        }

                                        if let Some(hint) = &snap.sink_hint {
                                            ui.add_space(4.0);
                                            ui.add(
                                                egui::Label::new(
                                                    egui::RichText::new(hint)
                                                        .small()
                                                        .color(egui::Color32::from_rgb(
                                                            251, 191, 36,
                                                        )),
                                                )
                                                .wrap(),
                                            );
                                        }
                                    });

                                    ui.add_space(8.0);

                                    // Collapsible Live Preview Card
                                    card_frame(ui, |ui| {
                                        let card_w = ui.available_width();
                                        let preview_was_open = self.preview_open;
                                        let mut debug_overlay = self.config.ui.debug_overlay;
                                        let mut toggle_preview_clicked = false;
                                        split_row(
                                            ui,
                                            28.0,
                                            |ui| {
                                                if preview_was_open {
                                                    let lbl = ui
                                                        .add(
                                                            egui::Label::new(
                                                                egui::RichText::new(
                                                                    "Debug overlay",
                                                                )
                                                                .small(),
                                                            )
                                                            .sense(egui::Sense::click()),
                                                        )
                                                        .on_hover_cursor(
                                                            egui::CursorIcon::PointingHand,
                                                        );
                                                    toggle_switch(ui, &mut debug_overlay);
                                                    if lbl.clicked() {
                                                        debug_overlay = !debug_overlay;
                                                    }
                                                }
                                            },
                                            |ui| {
                                                let toggle_label = if preview_was_open {
                                                    "- Live Preview"
                                                } else if card_w < 340.0 {
                                                    "+ Live Preview"
                                                } else {
                                                    "+ Live Preview (collapsed to save CPU)"
                                                };
                                                let btn = egui::Button::selectable(
                                                    preview_was_open,
                                                    egui::RichText::new(toggle_label)
                                                        .strong()
                                                        .size(15.0),
                                                )
                                                .truncate();
                                                if ui
                                                    .add(btn)
                                                    .on_hover_cursor(egui::CursorIcon::PointingHand)
                                                    .clicked()
                                                {
                                                    toggle_preview_clicked = true;
                                                }
                                            },
                                        );
                                        if debug_overlay != self.config.ui.debug_overlay {
                                            self.config.ui.debug_overlay = debug_overlay;
                                            self.config_dirty = true;
                                        }
                                        if toggle_preview_clicked {
                                            self.preview_open = !self.preview_open;
                                        }

                                        if self.preview_open {
                                            ui.add_space(6.0);
                                            let avail_w = ui.available_width().max(1.0);
                                            let viewport_h =
                                                ctx.input(|i| i.content_rect().height());
                                            let box_h = if snap.camera_connected {
                                                (viewport_h * 0.45).clamp(150.0, 480.0)
                                            } else {
                                                (viewport_h * 0.30).clamp(120.0, 220.0)
                                            };

                                            let (rect, _) = ui.allocate_exact_size(
                                                egui::vec2(avail_w, box_h),
                                                egui::Sense::hover(),
                                            );
                                            ui.painter().rect_filled(
                                                rect,
                                                6.0,
                                                egui::Color32::from_rgb(12, 16, 22),
                                            );

                                            let mut preview_draw_rect: Option<egui::Rect> = None;
                                            if snap.camera_connected {
                                                if let Some(tex) = &self.preview_texture {
                                                    let [tw, th] = tex.size();
                                                    let src_w = if snap.width > 0 {
                                                        snap.width
                                                    } else {
                                                        tw as u32
                                                    };
                                                    let src_h = if snap.height > 0 {
                                                        snap.height
                                                    } else {
                                                        th as u32
                                                    };
                                                    let draw_rect =
                                                        fit_aspect_rect(rect, src_w, src_h);
                                                    preview_draw_rect = Some(draw_rect);
                                                    ui.painter().image(
                                                        tex.id(),
                                                        draw_rect,
                                                        egui::Rect::from_min_max(
                                                            egui::pos2(0.0, 0.0),
                                                            egui::pos2(1.0, 1.0),
                                                        ),
                                                        egui::Color32::WHITE,
                                                    );
                                                } else {
                                                    ui.painter().text(
                                                        rect.center(),
                                                        egui::Align2::CENTER_CENTER,
                                                        "Waiting for frame...",
                                                        egui::FontId::proportional(14.5),
                                                        egui::Color32::from_rgb(148, 163, 184),
                                                    );
                                                }
                                            } else if is_initializing {
                                                ui.painter().text(
                                                    rect.center(),
                                                    egui::Align2::CENTER_CENTER,
                                                    "Initializing camera...",
                                                    egui::FontId::proportional(14.5),
                                                    egui::Color32::from_rgb(148, 163, 184),
                                                );
                                            } else {
                                                let msg_painter = ui.painter().with_clip_rect(rect);
                                                let title_text = if snap.source_label
                                                    == "Camera unavailable"
                                                {
                                                    snap.source_label.as_str()
                                                } else {
                                                    "No camera detected"
                                                };
                                                let wrap_w = (rect.width() - 24.0).max(40.0);
                                                let title_galley = msg_painter.layout(
                                                    title_text.to_owned(),
                                                    egui::FontId::proportional(16.0),
                                                    egui::Color32::from_rgb(245, 158, 11),
                                                    wrap_w,
                                                );
                                                let sub_galley = msg_painter.layout(
                                                    "Connect a webcam and click Refresh".to_owned(),
                                                    egui::FontId::proportional(13.5),
                                                    egui::Color32::from_rgb(148, 163, 184),
                                                    wrap_w,
                                                );
                                                let total_h = title_galley.size().y
                                                    + 4.0
                                                    + sub_galley.size().y;
                                                let start_y = rect.center().y - total_h * 0.5;
                                                msg_painter.galley(
                                                    egui::pos2(
                                                        rect.center().x
                                                            - title_galley.size().x * 0.5,
                                                        start_y,
                                                    ),
                                                    title_galley.clone(),
                                                    egui::Color32::from_rgb(245, 158, 11),
                                                );
                                                msg_painter.galley(
                                                    egui::pos2(
                                                        rect.center().x
                                                            - sub_galley.size().x * 0.5,
                                                        start_y + title_galley.size().y + 4.0,
                                                    ),
                                                    sub_galley,
                                                    egui::Color32::from_rgb(148, 163, 184),
                                                );
                                            }

                                            if self.config.ui.debug_overlay {
                                                let rois = self.runtime.latest_rois();
                                                if let Some(draw_rect) = preview_draw_rect {
                                                    let roi_painter =
                                                        ui.painter().with_clip_rect(draw_rect);
                                                    for roi in &rois.rois {
                                                        let box_rect = egui::Rect::from_min_size(
                                                            egui::pos2(
                                                                draw_rect.left()
                                                                    + roi.rect.x
                                                                        * draw_rect.width(),
                                                                draw_rect.top()
                                                                    + roi.rect.y
                                                                        * draw_rect.height(),
                                                            ),
                                                            egui::vec2(
                                                                roi.rect.w * draw_rect.width(),
                                                                roi.rect.h * draw_rect.height(),
                                                            ),
                                                        );
                                                        let (color, tag) = match roi.kind {
                                                            RoiKind::Glasses => (
                                                                egui::Color32::from_rgb(
                                                                    34, 211, 238,
                                                                ),
                                                                "Glasses",
                                                            ),
                                                            RoiKind::LeftEye => (
                                                                egui::Color32::from_rgb(
                                                                    16, 185, 129,
                                                                ),
                                                                "L Eye",
                                                            ),
                                                            RoiKind::RightEye => (
                                                                egui::Color32::from_rgb(
                                                                    16, 185, 129,
                                                                ),
                                                                "R Eye",
                                                            ),
                                                            RoiKind::Mouth => (
                                                                egui::Color32::from_rgb(
                                                                    245, 158, 11,
                                                                ),
                                                                "Mouth",
                                                            ),
                                                            RoiKind::Hand => (
                                                                egui::Color32::from_rgb(
                                                                    168, 85, 247,
                                                                ),
                                                                "Hand",
                                                            ),
                                                            RoiKind::Keyboard => (
                                                                egui::Color32::from_rgb(
                                                                    168, 85, 247,
                                                                ),
                                                                "Keyboard",
                                                            ),
                                                            RoiKind::PenTip => (
                                                                egui::Color32::from_rgb(
                                                                    236, 72, 153,
                                                                ),
                                                                "Pen",
                                                            ),
                                                            RoiKind::TextBlock => (
                                                                egui::Color32::from_rgb(
                                                                    248, 113, 113,
                                                                ),
                                                                "Text",
                                                            ),
                                                            RoiKind::Screen => (
                                                                egui::Color32::from_rgb(
                                                                    96, 165, 250,
                                                                ),
                                                                "Screen",
                                                            ),
                                                            RoiKind::Whiteboard => (
                                                                egui::Color32::from_rgb(
                                                                    96, 165, 250,
                                                                ),
                                                                "Board",
                                                            ),
                                                        };
                                                        roi_painter.rect_stroke(
                                                            box_rect,
                                                            2.0,
                                                            egui::Stroke::new(1.5, color),
                                                            egui::StrokeKind::Inside,
                                                        );
                                                        roi_painter.text(
                                                            box_rect.min + egui::vec2(2.0, -2.0),
                                                            egui::Align2::LEFT_BOTTOM,
                                                            tag,
                                                            egui::FontId::monospace(10.5),
                                                            color,
                                                        );
                                                    }
                                                }

                                                let state_tag =
                                                    if !snap.camera_connected && !is_initializing {
                                                        "NO CAMERA"
                                                    } else if current_paused {
                                                        "PAUSED"
                                                    } else {
                                                        "ACTIVE"
                                                    };
                                                let ml_suffix = if snap.ml_status.is_empty() {
                                                    String::new()
                                                } else {
                                                    format!(" | {}", snap.ml_status)
                                                };
                                                let gpu_suffix = match self.gpu_pct {
                                                    Some(gpu) => format!(" | GPU {gpu:.1}%"),
                                                    None => String::new(),
                                                };
                                                let hud_text = format!(
                                                    "{state_tag} | {}x{} | {:.1} FPS ({:.2} ms) | CPU {:.1}%{gpu_suffix} | RAM {} MB | ROIs: {}{ml_suffix}",
                                                    snap.width,
                                                    snap.height,
                                                    snap.fps,
                                                    snap.frame_time_ms,
                                                    self.cpu_pct,
                                                    self.ram_mb,
                                                    rois.rois.len(),
                                                );
                                                let max_hud = rect.shrink(6.0);
                                                if max_hud.width() > 24.0 && max_hud.height() > 16.0
                                                {
                                                    let wrap_w = (max_hud.width() - 16.0).max(20.0);
                                                    let hud_galley = ui.painter().layout(
                                                        hud_text,
                                                        egui::FontId::monospace(12.5),
                                                        egui::Color32::from_rgb(167, 243, 208),
                                                        wrap_w,
                                                    );
                                                    let hud_h = (hud_galley.size().y + 10.0)
                                                        .min(max_hud.height());
                                                    let hud_rect = egui::Rect::from_min_size(
                                                        max_hud.min,
                                                        egui::vec2(max_hud.width(), hud_h),
                                                    );
                                                    let hud_painter =
                                                        ui.painter().with_clip_rect(hud_rect);
                                                    hud_painter.rect_filled(
                                                        hud_rect,
                                                        4.0,
                                                        egui::Color32::from_rgba_unmultiplied(
                                                            10, 14, 20, 200,
                                                        ),
                                                    );
                                                    hud_painter.galley(
                                                        hud_rect.min + egui::vec2(8.0, 5.0),
                                                        hud_galley,
                                                        egui::Color32::from_rgb(167, 243, 208),
                                                    );
                                                }
                                            }
                                        }
                                    });

                                    if let Some(toast) = &self.status_toast {
                                        ui.add_space(6.0);
                                        ui.add(
                                            egui::Label::new(
                                                egui::RichText::new(toast)
                                                    .small()
                                                    .color(egui::Color32::from_rgb(248, 113, 113)),
                                            )
                                            .wrap(),
                                        );
                                    }
                                });
                            });
                    });
            });
    }
}

impl eframe::App for CamGuardApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        while let Ok(cmd) = self.ui_rx.try_recv() {
            match cmd {
                UiCommand::SyncState => {}
                UiCommand::Quit => {
                    self.should_quit.store(true, Ordering::SeqCst);
                    ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                }
            }
        }

        #[cfg(target_os = "windows")]
        self.poll_vcam_action();

        if ctx.input(|i| i.viewport().close_requested()) && !self.should_quit.load(Ordering::SeqCst)
        {
            ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
            self.window.hide();
        }

        let current_paused = self.runtime.is_paused();
        if current_paused != self.last_synced_paused {
            self.last_synced_paused = current_paused;
            self.config.paused = current_paused;
            self.config_dirty = true;
            if let Some(tray) = &self.tray {
                tray.set_paused(current_paused);
            }
        }

        self.flush_config_if_dirty(false);

        let is_visible = self.window.is_visible();
        let snap = self.runtime.telemetry().snapshot();
        self.runtime
            .preview()
            .set_enabled(is_visible && self.preview_open && snap.camera_connected);

        if !is_visible {
            return;
        }

        self.refresh_process_stats();
        self.update_preview_texture(ctx, snap.camera_connected);
        self.draw_ui(ctx, &snap, current_paused);

        if self.preview_open && snap.camera_connected {
            ctx.request_repaint_after(Duration::from_millis(33));
        } else {
            ctx.request_repaint_after(Duration::from_millis(500));
        }
    }

    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        self.flush_config_if_dirty(true);
        self.runtime.shutdown();
    }
}

fn lerp_color(a: egui::Color32, b: egui::Color32, t: f32) -> egui::Color32 {
    let t = t.clamp(0.0, 1.0);
    egui::Color32::from_rgba_premultiplied(
        egui::lerp(a.r() as f32..=b.r() as f32, t).round() as u8,
        egui::lerp(a.g() as f32..=b.g() as f32, t).round() as u8,
        egui::lerp(a.b() as f32..=b.b() as f32, t).round() as u8,
        egui::lerp(a.a() as f32..=b.a() as f32, t).round() as u8,
    )
}

fn toggle_switch(ui: &mut egui::Ui, on: &mut bool) -> egui::Response {
    let desired_size = egui::vec2(36.0, 20.0);
    let (rect, mut response) = ui.allocate_exact_size(desired_size, egui::Sense::click());
    if response.clicked() {
        *on = !*on;
        response.mark_changed();
    }
    response.widget_info(|| {
        egui::WidgetInfo::selected(egui::WidgetType::Checkbox, ui.is_enabled(), *on, "")
    });

    if ui.is_rect_visible(rect) {
        let how_on = ui.ctx().animate_bool_responsive(response.id, *on);
        let radius = 0.5 * rect.height();
        let off_track = if response.hovered() {
            egui::Color32::from_rgb(63, 78, 100)
        } else {
            egui::Color32::from_rgb(47, 59, 77)
        };
        let on_track = if response.hovered() {
            egui::Color32::from_rgb(32, 201, 145)
        } else {
            egui::Color32::from_rgb(16, 185, 129)
        };
        let track_color = lerp_color(off_track, on_track, how_on);
        let stroke_color = lerp_color(
            egui::Color32::from_rgb(71, 85, 105),
            egui::Color32::from_rgb(52, 211, 153),
            how_on,
        );

        ui.painter().rect(
            rect,
            radius,
            track_color,
            egui::Stroke::new(1.0, stroke_color),
            egui::StrokeKind::Inside,
        );

        let circle_x = egui::lerp((rect.left() + radius)..=(rect.right() - radius), how_on);
        let center = egui::pos2(circle_x, rect.center().y);
        ui.painter()
            .circle_filled(center, 0.72 * radius, egui::Color32::from_rgb(241, 245, 249));
    }

    response.on_hover_cursor(egui::CursorIcon::PointingHand)
}

fn priority_selector(ui: &mut egui::Ui, intensity: &mut Intensity, module_enabled: bool) -> bool {
    let mut changed = false;
    ui.allocate_ui_with_layout(
        egui::vec2(PRIORITY_COL_W, 26.0),
        egui::Layout::left_to_right(egui::Align::Center),
        |ui| {
            ui.spacing_mut().item_spacing.x = 3.0;
            for lvl in Intensity::ALL {
                let active = *intensity == lvl;
                let (fill, stroke, text_col) = match (active, module_enabled, lvl) {
                    (true, true, Intensity::Low) => (
                        egui::Color32::from_rgb(16, 185, 129),
                        egui::Stroke::new(1.0, egui::Color32::from_rgb(52, 211, 153)),
                        egui::Color32::from_rgb(10, 20, 16),
                    ),
                    (true, true, Intensity::Medium) => (
                        egui::Color32::from_rgb(234, 179, 8),
                        egui::Stroke::new(1.0, egui::Color32::from_rgb(250, 204, 21)),
                        egui::Color32::from_rgb(24, 18, 4),
                    ),
                    (true, true, Intensity::High) => (
                        egui::Color32::from_rgb(239, 68, 68),
                        egui::Stroke::new(1.0, egui::Color32::from_rgb(248, 113, 113)),
                        egui::Color32::from_rgb(254, 242, 242),
                    ),
                    (true, false, Intensity::Low) => (
                        egui::Color32::from_rgb(20, 83, 65),
                        egui::Stroke::new(1.0, egui::Color32::from_rgb(40, 110, 88)),
                        egui::Color32::from_rgb(180, 210, 198),
                    ),
                    (true, false, Intensity::Medium) => (
                        egui::Color32::from_rgb(113, 86, 12),
                        egui::Stroke::new(1.0, egui::Color32::from_rgb(145, 114, 24)),
                        egui::Color32::from_rgb(235, 220, 170),
                    ),
                    (true, false, Intensity::High) => (
                        egui::Color32::from_rgb(127, 29, 29),
                        egui::Stroke::new(1.0, egui::Color32::from_rgb(160, 50, 50)),
                        egui::Color32::from_rgb(235, 190, 190),
                    ),
                    (false, _, _) => (
                        egui::Color32::from_rgb(31, 41, 55),
                        egui::Stroke::new(1.0, egui::Color32::from_rgb(51, 65, 85)),
                        egui::Color32::from_rgb(148, 163, 184),
                    ),
                };

                let btn = egui::Button::new(
                    egui::RichText::new(lvl.priority_label())
                        .size(13.5)
                        .strong()
                        .color(text_col),
                )
                .fill(fill)
                .stroke(stroke)
                .corner_radius(4.0)
                .min_size(egui::vec2(29.0, 24.0));

                if ui
                    .add(btn)
                    .on_hover_cursor(egui::CursorIcon::PointingHand)
                    .on_hover_text(lvl.priority_tooltip())
                    .clicked()
                    && !active
                {
                    *intensity = lvl;
                    changed = true;
                }
            }
        },
    );
    changed
}

fn centered_column(ui: &mut egui::Ui, max_width: f32, add_contents: impl FnOnce(&mut egui::Ui)) {
    let avail_w = ui.available_width().max(1.0);
    let content_w = avail_w.min(max_width);
    let side_pad = ((avail_w - content_w) * 0.5).max(0.0);
    let rect = ui.available_rect_before_wrap();
    let col_rect = egui::Rect::from_min_max(
        egui::pos2(rect.left() + side_pad, rect.top()),
        egui::pos2(rect.left() + side_pad + content_w, rect.bottom()),
    );
    let mut child = ui.new_child(
        egui::UiBuilder::new()
            .max_rect(col_rect)
            .layout(egui::Layout::top_down(egui::Align::Min)),
    );
    child.set_width(content_w);
    add_contents(&mut child);
    let bottom = child.min_rect().bottom().max(rect.top());
    ui.advance_cursor_after_rect(egui::Rect::from_min_max(
        rect.min,
        egui::pos2(rect.left() + avail_w, bottom),
    ));
}

fn split_row(
    ui: &mut egui::Ui,
    height: f32,
    right: impl FnOnce(&mut egui::Ui),
    left: impl FnOnce(&mut egui::Ui),
) {
    let total_w = ui.available_width().max(1.0);
    ui.allocate_ui_with_layout(
        egui::vec2(total_w, height),
        egui::Layout::right_to_left(egui::Align::Center),
        |ui| {
            right(ui);
            let rem_w = ui.available_width().max(1.0);
            ui.allocate_ui_with_layout(
                egui::vec2(rem_w, height),
                egui::Layout::left_to_right(egui::Align::Center),
                |ui| {
                    ui.set_width(rem_w);
                    let clip = ui.clip_rect().intersect(ui.max_rect());
                    ui.set_clip_rect(clip);
                    left(ui);
                },
            );
        },
    );
}

fn card_frame(ui: &mut egui::Ui, add_contents: impl FnOnce(&mut egui::Ui)) {
    let outer_w = ui.available_width().max(1.0);
    egui::Frame::NONE
        .fill(egui::Color32::from_rgb(24, 31, 41))
        .stroke(egui::Stroke::new(1.0, egui::Color32::from_rgb(38, 49, 64)))
        .corner_radius(8.0)
        .inner_margin(egui::Margin::symmetric(12, 10))
        .show(ui, |ui| {
            ui.set_width((outer_w - 24.0).max(1.0));
            add_contents(ui);
        });
}

fn fit_aspect_rect(container: egui::Rect, src_w: u32, src_h: u32) -> egui::Rect {
    let target_aspect = if src_w > 0 && src_h > 0 {
        src_w as f32 / src_h as f32
    } else {
        16.0 / 9.0
    };
    let cw = container.width().max(1.0);
    let ch = container.height().max(1.0);
    let container_aspect = cw / ch;

    let (w, h) = if container_aspect > target_aspect {
        (ch * target_aspect, ch)
    } else {
        (cw, cw / target_aspect)
    };
    egui::Rect::from_center_size(container.center(), egui::vec2(w, h))
}

#[allow(clippy::too_many_arguments)]
fn spawn_event_bridge(
    tray_ids: Option<TrayMenuIds>,
    hotkey_id: Option<u32>,
    window: WindowController,
    paused_flag: Arc<AtomicBool>,
    telemetry: Arc<SharedTelemetry>,
    should_quit: Arc<AtomicBool>,
    ui_tx: crossbeam_channel::Sender<UiCommand>,
    ctx: egui::Context,
) {
    thread::Builder::new()
        .name("camguard-events".to_owned())
        .spawn(move || {
            let tray_rx = TrayIconEvent::receiver();
            let menu_rx = MenuEvent::receiver();
            let hotkey_rx = GlobalHotKeyEvent::receiver();

            loop {
                select! {
                    recv(tray_rx) -> msg => {
                        let Ok(event) = msg else { break };
                        if let TrayIconEvent::Click {
                            button: MouseButton::Left,
                            button_state: MouseButtonState::Up,
                            ..
                        } = event
                        {
                            window.toggle();
                        }
                    }
                    recv(menu_rx) -> msg => {
                        let Ok(event) = msg else { break };
                        if let Some(ids) = &tray_ids {
                            if event.id == ids.toggle_window {
                                window.toggle();
                            } else if event.id == ids.toggle_pause {
                                let prev = paused_flag.fetch_xor(true, Ordering::Relaxed);
                                telemetry.set_paused(!prev);
                                let _ = ui_tx.send(UiCommand::SyncState);
                                ctx.request_repaint();
                            } else if event.id == ids.quit {
                                should_quit.store(true, Ordering::SeqCst);
                                window.show();
                                let _ = ui_tx.send(UiCommand::Quit);
                                ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                                ctx.request_repaint();
                                break;
                            }
                        }
                    }
                    recv(hotkey_rx) -> msg => {
                        let Ok(event) = msg else { break };
                        if Some(event.id) == hotkey_id && event.state == HotKeyState::Pressed {
                            let prev = paused_flag.fetch_xor(true, Ordering::Relaxed);
                            telemetry.set_paused(!prev);
                            let _ = ui_tx.send(UiCommand::SyncState);
                            ctx.request_repaint();
                        }
                    }
                }
            }
        })
        .expect("failed to spawn camguard-events thread");
}

fn extract_win32_hwnd(cc: &eframe::CreationContext<'_>) -> isize {
    #[cfg(target_os = "windows")]
    {
        if let Ok(handle) = cc.window_handle() {
            if let RawWindowHandle::Win32(win32) = handle.as_raw() {
                return win32.hwnd.get();
            }
        }
        0
    }
    #[cfg(not(target_os = "windows"))]
    {
        let _ = cc;
        0
    }
}

fn apply_dark_theme(ctx: &egui::Context) {
    let mut visuals = egui::Visuals::dark();
    visuals.window_fill = egui::Color32::from_rgb(17, 22, 29);
    visuals.panel_fill = egui::Color32::from_rgb(17, 22, 29);
    visuals.faint_bg_color = egui::Color32::from_rgb(24, 31, 41);
    visuals.extreme_bg_color = egui::Color32::from_rgb(12, 16, 22);
    visuals.widgets.inactive.bg_fill = egui::Color32::from_rgb(31, 41, 55);
    visuals.widgets.hovered.bg_fill = egui::Color32::from_rgb(42, 54, 72);
    visuals.selection.bg_fill = egui::Color32::from_rgb(16, 185, 129);
    visuals.selection.stroke = egui::Stroke::new(1.0, egui::Color32::from_rgb(236, 253, 245));
    ctx.set_visuals(visuals);
    ctx.style_mut(|style| {
        style
            .text_styles
            .insert(egui::TextStyle::Small, egui::FontId::proportional(12.5));
        style
            .text_styles
            .insert(egui::TextStyle::Body, egui::FontId::proportional(14.5));
        style
            .text_styles
            .insert(egui::TextStyle::Button, egui::FontId::proportional(14.0));
        style
            .text_styles
            .insert(egui::TextStyle::Monospace, egui::FontId::monospace(13.5));
        style
            .text_styles
            .insert(egui::TextStyle::Heading, egui::FontId::proportional(20.0));
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fit_aspect_rect_preserves_ratio() {
        let wide = egui::Rect::from_min_size(egui::pos2(0.0, 0.0), egui::vec2(800.0, 200.0));
        let fitted_wide = fit_aspect_rect(wide, 1280, 720);
        assert!(wide.contains_rect(fitted_wide));
        assert!(((fitted_wide.width() / fitted_wide.height()) - (16.0 / 9.0)).abs() < 0.01);

        let tall = egui::Rect::from_min_size(egui::pos2(0.0, 0.0), egui::vec2(200.0, 800.0));
        let fitted_tall = fit_aspect_rect(tall, 1280, 720);
        assert!(tall.contains_rect(fitted_tall));
        assert!(((fitted_tall.width() / fitted_tall.height()) - (16.0 / 9.0)).abs() < 0.01);

        let exact = egui::Rect::from_min_size(egui::pos2(10.0, 20.0), egui::vec2(320.0, 180.0));
        let fitted_exact = fit_aspect_rect(exact, 1280, 720);
        assert!((fitted_exact.width() - 320.0).abs() < 0.01);
        assert!((fitted_exact.height() - 180.0).abs() < 0.01);

        let four_three = fit_aspect_rect(wide, 640, 480);
        assert!(wide.contains_rect(four_three));
        assert!(((four_three.width() / four_three.height()) - (4.0 / 3.0)).abs() < 0.01);
    }

    #[test]
    fn selected_camera_label_reports_no_camera_when_empty() {
        let ctx = egui::Context::default();
        let mut app = CamGuardApp::new_for_test(&ctx);
        assert_eq!(app.selected_camera_label(), "No camera detected");

        app.cameras = vec![CameraDescriptor {
            id: "index:0".to_owned(),
            name: "[0] Integrated Webcam".to_owned(),
        }];
        assert_eq!(app.selected_camera_label(), "Auto (Default Webcam)");

        app.config.camera.source = "index:0".to_owned();
        assert_eq!(app.selected_camera_label(), "[0] Integrated Webcam");
    }

    #[test]
    fn ui_layout_fits_across_resolutions_without_horizontal_overflow() {
        let ctx = egui::Context::default();
        let mut app = CamGuardApp::new_for_test(&ctx);

        let sizes = [
            (480.0_f32, 680.0_f32),
            (380.0, 420.0),
            (1920.0, 1080.0),
            (380.0, 420.0),
            (900.0, 500.0),
        ];

        let configs = [(false, false, false), (true, true, true)];

        for (preview_open, debug_overlay, camera_connected) in configs {
            app.preview_open = preview_open;
            app.config.ui.debug_overlay = debug_overlay;
            let mut snap = app.runtime.telemetry().snapshot();
            snap.camera_connected = camera_connected;
            if camera_connected {
                snap.source_label = "Test Cam (1280x720@30)".to_owned();
                snap.width = 1280;
                snap.height = 720;
                snap.fps = 30.0;
            } else {
                snap.source_label = "No camera detected".to_owned();
            }

            for &(w, h) in &sizes {
                for _ in 0..3 {
                    let raw_input = egui::RawInput {
                        screen_rect: Some(egui::Rect::from_min_size(
                            egui::pos2(0.0, 0.0),
                            egui::vec2(w, h),
                        )),
                        ..Default::default()
                    };
                    let _ = ctx.run(raw_input, |ctx| {
                        app.draw_ui(ctx, &snap, false);
                    });
                }
                let used = ctx.used_rect();
                assert!(
                    used.left() >= -1.0 && used.right() <= w + 1.0,
                    "horizontal overflow at {w}x{h} (preview={preview_open}, hud={debug_overlay}, cam={camera_connected}): used_rect={used:?}"
                );
            }
        }
    }
}
