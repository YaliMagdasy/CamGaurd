pub mod app;
pub mod hotkey;
pub mod icon;
pub mod tray;

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use eframe::egui;

#[cfg(target_os = "windows")]
use std::sync::atomic::AtomicIsize;

/// Cross-thread handle to show or hide the CamGuard control popover window.
#[derive(Clone)]
pub struct WindowController {
    ctx: egui::Context,
    visible: Arc<AtomicBool>,
    #[cfg(target_os = "windows")]
    hwnd: Arc<AtomicIsize>,
}

impl WindowController {
    pub fn new(ctx: egui::Context, initially_visible: bool, hwnd_raw: isize) -> Self {
        #[cfg(not(target_os = "windows"))]
        let _ = hwnd_raw;

        Self {
            ctx,
            visible: Arc::new(AtomicBool::new(initially_visible)),
            #[cfg(target_os = "windows")]
            hwnd: Arc::new(AtomicIsize::new(hwnd_raw)),
        }
    }

    pub fn is_visible(&self) -> bool {
        self.visible.load(Ordering::Relaxed)
    }

    pub fn show(&self) {
        self.visible.store(true, Ordering::Relaxed);
        #[cfg(target_os = "windows")]
        {
            let h = self.hwnd.load(Ordering::Relaxed);
            if h != 0 {
                unsafe {
                    use windows_sys::Win32::UI::WindowsAndMessaging::{
                        SetForegroundWindow, ShowWindow, SW_SHOW,
                    };
                    let hwnd = h as windows_sys::Win32::Foundation::HWND;
                    ShowWindow(hwnd, SW_SHOW);
                    SetForegroundWindow(hwnd);
                }
            }
        }
        self.ctx.send_viewport_cmd(egui::ViewportCommand::Visible(true));
        self.ctx.request_repaint();
    }

    pub fn hide(&self) {
        self.visible.store(false, Ordering::Relaxed);
        #[cfg(target_os = "windows")]
        {
            let h = self.hwnd.load(Ordering::Relaxed);
            if h != 0 {
                unsafe {
                    use windows_sys::Win32::UI::WindowsAndMessaging::{ShowWindow, SW_HIDE};
                    let hwnd = h as windows_sys::Win32::Foundation::HWND;
                    ShowWindow(hwnd, SW_HIDE);
                }
            }
        }
        #[cfg(not(target_os = "windows"))]
        {
            self.ctx.send_viewport_cmd(egui::ViewportCommand::Visible(false));
        }
    }

    pub fn toggle(&self) {
        if self.is_visible() {
            self.hide();
        } else {
            self.show();
        }
    }
}
