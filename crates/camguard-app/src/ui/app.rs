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

use camguard_core::config::{AppConfig, Intensity, PerformancePreset};
use camguard_core::defenses::DefenseId;
use camguard_core::telemetry::SharedTelemetry;

use crate::capture::{self, CameraDescriptor};
use crate::runtime::{RuntimeCommand, RuntimeHandle};
use crate::ui::hotkey::HotkeyHandle;
use crate::ui::tray::{TrayHandle, TrayMenuIds};
use crate::ui::WindowController;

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
        force_test_pattern: bool,
        start_minimized_override: bool,
    ) -> Self {
        apply_dark_theme(&cc.egui_ctx);

        let initial_minimized = start_minimized_override || config.ui.start_minimized;
        let hwnd_raw = extract_win32_hwnd(cc);
        let window = WindowController::new(cc.egui_ctx.clone(), !initial_minimized, hwnd_raw);
        if initial_minimized {
            window.hide();
        }

        let cameras = capture::enumerate_cameras();
        let runtime = RuntimeHandle::spawn(config.clone(), force_test_pattern, None);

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
                self.runtime
                    .telemetry()
                    .set_resource_usage(self.cpu_pct, self.ram_mb as u32);
            }
        }
    }

    fn selected_camera_label(&self) -> String {
        self.cameras
            .iter()
            .find(|c| c.id == self.config.camera.source)
            .map(|c| c.name.clone())
            .unwrap_or_else(|| {
                if self.config.camera.source == capture::AUTO_CAMERA_ID {
                    "Auto (Default Webcam)".to_owned()
                } else {
                    self.config.camera.source.clone()
                }
            })
    }

    fn update_preview_texture(&mut self, ctx: &egui::Context) {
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
                self.status_toast = Some(
                    "camguard_vcam.dll not found next to camguard.exe".to_owned(),
                );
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
        self.runtime
            .preview()
            .set_enabled(is_visible && self.preview_open);

        if !is_visible {
            return;
        }

        self.refresh_process_stats();
        self.update_preview_texture(ctx);
        let snap = self.runtime.telemetry().snapshot();

        egui::CentralPanel::default()
            .frame(
                egui::Frame::central_panel(&ctx.style())
                    .inner_margin(egui::Margin::same(12))
                    .fill(egui::Color32::from_rgb(17, 22, 29)),
            )
            .show(ctx, |ui| {
                // 1. Header bar
                ui.horizontal(|ui| {
                    let dot_color = if current_paused {
                        egui::Color32::from_rgb(245, 158, 11)
                    } else {
                        egui::Color32::from_rgb(16, 185, 129)
                    };
                    let (rect, _) =
                        ui.allocate_exact_size(egui::vec2(10.0, 10.0), egui::Sense::hover());
                    ui.painter().circle_filled(rect.center(), 4.5, dot_color);

                    ui.label(
                        egui::RichText::new("CamGuard")
                            .strong()
                            .size(16.0)
                            .color(egui::Color32::WHITE),
                    );
                    ui.label(
                        egui::RichText::new("v0.1.0")
                            .small()
                            .color(egui::Color32::from_rgb(130, 145, 165)),
                    );

                    egui::Frame::NONE
                        .fill(egui::Color32::from_rgb(24, 38, 48))
                        .corner_radius(4.0)
                        .inner_margin(egui::Margin::symmetric(6, 2))
                        .show(ui, |ui| {
                            ui.label(
                                egui::RichText::new("Phase 1 · Passthrough")
                                    .small()
                                    .color(egui::Color32::from_rgb(94, 234, 212)),
                            );
                        });

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.small_button("Hide").clicked() {
                            self.window.hide();
                        }
                    });
                });

                ui.add_space(8.0);

                // 2. Master Pause / Resume Button
                let (btn_fill, btn_text_color, title, subtitle) = if current_paused {
                    (
                        egui::Color32::from_rgb(146, 64, 14),
                        egui::Color32::from_rgb(254, 243, 199),
                        "PAUSED — Raw Passthrough",
                        "Click or press Ctrl+Shift+P to resume privacy protection",
                    )
                } else {
                    (
                        egui::Color32::from_rgb(6, 95, 70),
                        egui::Color32::from_rgb(236, 253, 245),
                        "Protection Active",
                        "Hotkey: Ctrl+Shift+P to instant-pause",
                    )
                };

                let master_btn = egui::Button::new(
                    egui::RichText::new(title)
                        .strong()
                        .size(14.0)
                        .color(btn_text_color),
                )
                .fill(btn_fill)
                .corner_radius(6.0)
                .min_size(egui::vec2(ui.available_width(), 36.0));

                if ui.add(master_btn).clicked() {
                    let now_paused = self.runtime.toggle_pause();
                    self.last_synced_paused = now_paused;
                    self.config.paused = now_paused;
                    self.config_dirty = true;
                    if let Some(tray) = &self.tray {
                        tray.set_paused(now_paused);
                    }
                }
                ui.horizontal(|ui| {
                    let sub_text = snap.hotkey_note.as_deref().unwrap_or(subtitle);
                    let sub_color = if snap.hotkey_ok {
                        egui::Color32::from_rgb(148, 163, 184)
                    } else {
                        egui::Color32::from_rgb(251, 191, 36)
                    };
                    ui.label(egui::RichText::new(sub_text).small().color(sub_color));
                });

                ui.add_space(8.0);

                // 3. Performance Preset row
                card_frame(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(egui::RichText::new("Preset").strong().size(12.5));
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            let (iw, ih) = self.config.preset.inference_size();
                            ui.label(
                                egui::RichText::new(format!(
                                    "1/{} frames · {iw}x{ih}",
                                    self.config.preset.inference_stride()
                                ))
                                .small()
                                .color(egui::Color32::from_rgb(148, 163, 184)),
                            );
                        });
                    });
                    ui.add_space(4.0);
                    ui.horizontal(|ui| {
                        for preset in PerformancePreset::ALL {
                            let selected = self.config.preset == preset;
                            if ui.selectable_label(selected, preset.label()).clicked() && !selected {
                                self.config.preset = preset;
                                self.config_dirty = true;
                                self.runtime.send(RuntimeCommand::SetPreset(preset));
                            }
                        }
                    });
                });

                ui.add_space(6.0);

                // 4. Defense Modules card
                card_frame(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(egui::RichText::new("Defense Modules").strong().size(12.5));
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            ui.label(
                                egui::RichText::new("Filters activate in Phases 2–3")
                                    .small()
                                    .color(egui::Color32::from_rgb(130, 145, 165)),
                            );
                        });
                    });
                    ui.add_space(4.0);

                    let mut defenses_changed = false;
                    for id in DefenseId::ALL {
                        let setting = self.config.defenses.get_mut(id);
                        ui.horizontal(|ui| {
                            if ui.checkbox(&mut setting.enabled, id.label()).changed() {
                                defenses_changed = true;
                            }
                            ui.label(
                                egui::RichText::new(id.phase_tag())
                                    .small()
                                    .color(egui::Color32::from_rgb(100, 116, 139)),
                            );

                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    for lvl in Intensity::ALL.into_iter().rev() {
                                        let active = setting.intensity == lvl;
                                        if ui
                                            .selectable_label(
                                                active,
                                                egui::RichText::new(lvl.short_label()).small(),
                                            )
                                            .clicked()
                                            && !active
                                        {
                                            setting.intensity = lvl;
                                            defenses_changed = true;
                                        }
                                    }
                                },
                            );
                        })
                        .response
                        .on_hover_text(id.description());
                    }

                    if defenses_changed {
                        self.config_dirty = true;
                        self.runtime
                            .send(RuntimeCommand::UpdateDefenses(self.config.defenses.clone()));
                    }
                });

                ui.add_space(6.0);

                // 5. Devices card
                card_frame(ui, |ui| {
                    ui.label(egui::RichText::new("Devices").strong().size(12.5));
                    ui.add_space(4.0);

                    ui.horizontal(|ui| {
                        ui.label("Camera:");
                        let current_label = self.selected_camera_label();
                        let mut new_source: Option<String> = None;
                        egui::ComboBox::from_id_salt("camera_select")
                            .width(ui.available_width() - 72.0)
                            .selected_text(current_label)
                            .show_ui(ui, |ui| {
                                if ui
                                    .selectable_label(
                                        self.config.camera.source == capture::AUTO_CAMERA_ID,
                                        "Auto (Default Webcam)",
                                    )
                                    .clicked()
                                {
                                    new_source = Some(capture::AUTO_CAMERA_ID.to_owned());
                                }
                                for cam in &self.cameras {
                                    let sel = self.config.camera.source == cam.id;
                                    if ui.selectable_label(sel, &cam.name).clicked() {
                                        new_source = Some(cam.id.clone());
                                    }
                                }
                            });

                        if let Some(src) = new_source {
                            self.config.camera.source = src.clone();
                            self.config_dirty = true;
                            self.runtime.send(RuntimeCommand::SetCameraSource(src));
                        }

                        if ui.small_button("Refresh").clicked() {
                            self.cameras = capture::enumerate_cameras();
                        }
                    });

                    ui.horizontal(|ui| {
                        ui.label("Output:");
                        let color = if snap.sink_connected {
                            egui::Color32::from_rgb(16, 185, 129)
                        } else {
                            egui::Color32::from_rgb(245, 158, 11)
                        };
                        ui.label(egui::RichText::new(&snap.sink_label).color(color));
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui.small_button("Retry").clicked() {
                                #[cfg(target_os = "windows")]
                                {
                                    self.camguard_vcam_installed =
                                        crate::output::win_shm::is_registered(
                                            crate::output::win_shm::WinVirtualCamKind::CamGuard,
                                        );
                                }
                                self.runtime.send(RuntimeCommand::ReconnectSink);
                            }
                            #[cfg(target_os = "windows")]
                            self.render_vcam_driver_button(ui, ctx);
                            if ui
                                .checkbox(&mut self.config.output.enabled, "Active")
                                .changed()
                            {
                                self.config_dirty = true;
                                self.runtime.send(RuntimeCommand::SetOutputEnabled(
                                    self.config.output.enabled,
                                ));
                            }
                        });
                    });

                    if let Some(hint) = &snap.sink_hint {
                        ui.label(
                            egui::RichText::new(hint)
                                .small()
                                .color(egui::Color32::from_rgb(251, 191, 36)),
                        );
                    }
                });

                ui.add_space(6.0);

                // 6. Collapsible Live Preview
                card_frame(ui, |ui| {
                    ui.horizontal(|ui| {
                        let toggle_label = if self.preview_open {
                            "▼ Live Preview"
                        } else {
                            "▶ Live Preview (collapsed to save CPU)"
                        };
                        if ui
                            .selectable_label(
                                self.preview_open,
                                egui::RichText::new(toggle_label).strong().size(12.5),
                            )
                            .clicked()
                        {
                            self.preview_open = !self.preview_open;
                        }

                        if self.preview_open {
                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    if ui
                                        .checkbox(&mut self.config.ui.debug_overlay, "Debug overlay")
                                        .changed()
                                    {
                                        self.config_dirty = true;
                                    }
                                },
                            );
                        }
                    });

                    if self.preview_open {
                        ui.add_space(6.0);
                        let avail_w = ui.available_width();
                        let aspect = if snap.width > 0 && snap.height > 0 {
                            snap.height as f32 / snap.width as f32
                        } else {
                            9.0 / 16.0
                        };
                        let preview_h = (avail_w * aspect).clamp(120.0, 220.0);
                        let size = egui::vec2(avail_w, preview_h);

                        let (rect, _) = ui.allocate_exact_size(size, egui::Sense::hover());
                        if let Some(tex) = &self.preview_texture {
                            ui.painter().image(
                                tex.id(),
                                rect,
                                egui::Rect::from_min_max(
                                    egui::pos2(0.0, 0.0),
                                    egui::pos2(1.0, 1.0),
                                ),
                                egui::Color32::WHITE,
                            );
                        } else {
                            ui.painter().rect_filled(
                                rect,
                                4.0,
                                egui::Color32::from_rgb(12, 16, 22),
                            );
                            ui.painter().text(
                                rect.center(),
                                egui::Align2::CENTER_CENTER,
                                "Waiting for frame...",
                                egui::FontId::proportional(12.0),
                                egui::Color32::from_rgb(148, 163, 184),
                            );
                        }

                        if self.config.ui.debug_overlay {
                            let hud_rect = egui::Rect::from_min_size(
                                rect.min + egui::vec2(6.0, 6.0),
                                egui::vec2((rect.width() - 12.0).max(80.0), 34.0),
                            );
                            ui.painter().rect_filled(
                                hud_rect,
                                4.0,
                                egui::Color32::from_rgba_unmultiplied(10, 14, 20, 190),
                            );
                            let state_tag = if current_paused { "PAUSED" } else { "ACTIVE" };
                            let hud_text = format!(
                                "{state_tag} | {}x{} | {:.1} FPS ({:.2} ms) | CPU {:.1}% | RAM {} MB | ROIs: 0 (Phase 2+)",
                                snap.width,
                                snap.height,
                                snap.fps,
                                snap.frame_time_ms,
                                self.cpu_pct,
                                self.ram_mb,
                            );
                            ui.painter().text(
                                hud_rect.min + egui::vec2(8.0, 17.0),
                                egui::Align2::LEFT_CENTER,
                                hud_text,
                                egui::FontId::monospace(10.5),
                                egui::Color32::from_rgb(167, 243, 208),
                            );
                        }
                    }
                });

                ui.add_space(6.0);

                if let Some(toast) = &self.status_toast {
                    ui.label(
                        egui::RichText::new(toast)
                            .small()
                            .color(egui::Color32::from_rgb(248, 113, 113)),
                    );
                }

                // 7. Footer telemetry + Quit
                ui.horizontal(|ui| {
                    ui.label(
                        egui::RichText::new(format!(
                            "{:.1} FPS · {:.2} ms · CPU {:.1}% · {} MB · dropped {}",
                            snap.fps,
                            snap.frame_time_ms,
                            self.cpu_pct,
                            self.ram_mb,
                            snap.frames_dropped
                        ))
                        .small()
                        .color(egui::Color32::from_rgb(148, 163, 184)),
                    );

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.small_button("Quit").clicked() {
                            self.should_quit.store(true, Ordering::SeqCst);
                            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                        }
                        if ui
                            .checkbox(&mut self.config.ui.start_minimized, "Start hidden")
                            .changed()
                        {
                            self.config_dirty = true;
                        }
                    });
                });
            });

        if self.preview_open {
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

fn card_frame(ui: &mut egui::Ui, add_contents: impl FnOnce(&mut egui::Ui)) {
    egui::Frame::NONE
        .fill(egui::Color32::from_rgb(24, 31, 41))
        .stroke(egui::Stroke::new(1.0, egui::Color32::from_rgb(38, 49, 64)))
        .corner_radius(6.0)
        .inner_margin(egui::Margin::same(8))
        .show(ui, add_contents);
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
}
