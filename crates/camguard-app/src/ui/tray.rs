use tray_icon::menu::MenuId;

/// Menu item IDs emitted on `tray_icon::menu::MenuEvent::receiver()`.
#[derive(Debug, Clone)]
pub struct TrayMenuIds {
    pub toggle_window: MenuId,
    pub toggle_pause: MenuId,
    pub quit: MenuId,
}

#[cfg(target_os = "windows")]
mod platform {
    use tray_icon::menu::{Menu, MenuItem, PredefinedMenuItem};
    use tray_icon::{TrayIcon, TrayIconBuilder};

    use crate::ui::icon;
    use crate::ui::tray::TrayMenuIds;

    pub struct TrayHandle {
        tray: TrayIcon,
        pause_item: MenuItem,
        pub ids: TrayMenuIds,
    }

    impl TrayHandle {
        pub fn new(initial_paused: bool) -> Result<Self, String> {
            let menu = Menu::new();
            let toggle_window = MenuItem::new("Show / Hide CamGuard", true, None);
            let pause_label = if initial_paused {
                "Resume Protection (Ctrl+Shift+P)"
            } else {
                "Pause Protection (Ctrl+Shift+P)"
            };
            let pause_item = MenuItem::new(pause_label, true, None);
            let quit = MenuItem::new("Quit CamGuard", true, None);

            menu.append_items(&[
                &toggle_window,
                &pause_item,
                &PredefinedMenuItem::separator(),
                &quit,
            ])
            .map_err(|e| e.to_string())?;

            let tray_ic = icon::tray_icon(initial_paused).map_err(|e| e.to_string())?;
            let tooltip = if initial_paused {
                "CamGuard — PAUSED (Raw Passthrough)"
            } else {
                "CamGuard — Protection Active"
            };

            let tray = TrayIconBuilder::new()
                .with_menu(Box::new(menu))
                .with_tooltip(tooltip)
                .with_icon(tray_ic)
                .with_menu_on_left_click(false)
                .build()
                .map_err(|e| e.to_string())?;

            let ids = TrayMenuIds {
                toggle_window: toggle_window.id().clone(),
                toggle_pause: pause_item.id().clone(),
                quit: quit.id().clone(),
            };

            Ok(Self {
                tray,
                pause_item,
                ids,
            })
        }

        pub fn set_paused(&self, paused: bool) {
            if let Ok(ic) = icon::tray_icon(paused) {
                let _ = self.tray.set_icon(Some(ic));
            }
            let tooltip = if paused {
                "CamGuard — PAUSED (Raw Passthrough)"
            } else {
                "CamGuard — Protection Active"
            };
            let _ = self.tray.set_tooltip(Some(tooltip));
            let label = if paused {
                "Resume Protection (Ctrl+Shift+P)"
            } else {
                "Pause Protection (Ctrl+Shift+P)"
            };
            self.pause_item.set_text(label);
        }
    }
}

#[cfg(target_os = "linux")]
mod platform {
    use std::sync::mpsc;
    use std::thread;

    use tray_icon::menu::{Menu, MenuItem, PredefinedMenuItem};
    use tray_icon::TrayIconBuilder;

    use crate::ui::icon;
    use crate::ui::tray::TrayMenuIds;

    pub struct TrayHandle {
        pub ids: TrayMenuIds,
    }

    impl TrayHandle {
        pub fn new(initial_paused: bool) -> Result<Self, String> {
            let (tx, rx) = mpsc::sync_channel::<Result<TrayMenuIds, String>>(1);

            thread::Builder::new()
                .name("camguard-gtk-tray".to_owned())
                .spawn(move || {
                    if let Err(err) = gtk::init() {
                        let _ = tx.send(Err(format!("gtk::init failed: {err}")));
                        return;
                    }

                    let menu = Menu::new();
                    let toggle_window = MenuItem::new("Show / Hide CamGuard", true, None);
                    let pause_item = MenuItem::new("Pause / Resume (Ctrl+Shift+P)", true, None);
                    let quit = MenuItem::new("Quit CamGuard", true, None);

                    if let Err(err) = menu.append_items(&[
                        &toggle_window,
                        &pause_item,
                        &PredefinedMenuItem::separator(),
                        &quit,
                    ]) {
                        let _ = tx.send(Err(err.to_string()));
                        return;
                    }

                    let tray_ic = match icon::tray_icon(initial_paused) {
                        Ok(ic) => ic,
                        Err(err) => {
                            let _ = tx.send(Err(err.to_string()));
                            return;
                        }
                    };

                    let _tray = match TrayIconBuilder::new()
                        .with_menu(Box::new(menu))
                        .with_tooltip("CamGuard Privacy Virtual Camera")
                        .with_icon(tray_ic)
                        .build()
                    {
                        Ok(t) => t,
                        Err(err) => {
                            let _ = tx.send(Err(err.to_string()));
                            return;
                        }
                    };

                    let ids = TrayMenuIds {
                        toggle_window: toggle_window.id().clone(),
                        toggle_pause: pause_item.id().clone(),
                        quit: quit.id().clone(),
                    };
                    let _ = tx.send(Ok(ids));
                    gtk::main();
                })
                .map_err(|e| e.to_string())?;

            let ids = rx
                .recv()
                .map_err(|e| format!("tray thread terminated before init: {e}"))??;
            Ok(Self { ids })
        }

        pub fn set_paused(&self, _paused: bool) {
            // Dynamic GTK icon updates are deferred cleanly to Phase 2.
        }
    }
}

#[cfg(not(any(target_os = "windows", target_os = "linux")))]
mod platform {
    use crate::ui::tray::TrayMenuIds;

    pub struct TrayHandle {
        pub ids: TrayMenuIds,
    }

    impl TrayHandle {
        pub fn new(_initial_paused: bool) -> Result<Self, String> {
            Err("System tray is not supported on this OS".to_owned())
        }

        pub fn set_paused(&self, _paused: bool) {}
    }
}

pub use platform::TrayHandle;
