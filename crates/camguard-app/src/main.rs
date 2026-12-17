#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod capture;
mod output;
mod runtime;
mod ui;

use std::path::PathBuf;

use anyhow::{bail, Context, Result};
use eframe::egui;
use tracing_subscriber::EnvFilter;

use camguard_core::config::AppConfig;

use crate::runtime::RuntimeHandle;
use crate::ui::app::CamGuardApp;
use crate::ui::icon;

struct CliArgs {
    config_path: PathBuf,
    force_test_pattern: bool,
    start_minimized: bool,
    headless_frames: Option<u64>,
    install_vcam: bool,
    uninstall_vcam: bool,
    show_help: bool,
}

fn parse_args() -> Result<CliArgs> {
    let mut out = CliArgs {
        config_path: PathBuf::from("config.toml"),
        force_test_pattern: false,
        start_minimized: false,
        headless_frames: None,
        install_vcam: false,
        uninstall_vcam: false,
        show_help: false,
    };

    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--config" => {
                let val = args.next().context("--config requires a file path")?;
                out.config_path = PathBuf::from(val);
            }
            "--test-pattern" => {
                out.force_test_pattern = true;
            }
            "--start-minimized" => {
                out.start_minimized = true;
            }
            "--headless-frames" => {
                let val = args
                    .next()
                    .context("--headless-frames requires an integer count")?;
                let n: u64 = val
                    .parse()
                    .with_context(|| format!("invalid --headless-frames value '{val}'"))?;
                if n == 0 {
                    bail!("--headless-frames must be >= 1");
                }
                out.headless_frames = Some(n);
            }
            "--install-vcam" => {
                out.install_vcam = true;
            }
            "--uninstall-vcam" => {
                out.uninstall_vcam = true;
            }
            "-h" | "--help" => {
                out.show_help = true;
            }
            other => {
                bail!("unknown flag '{other}' (run with --help for usage)");
            }
        }
    }

    Ok(out)
}

fn print_help() {
    println!(
        "CamGuard v{} — Real-Time Anti-Side-Channel Privacy Virtual Camera\n\n\
         USAGE:\n\
         \tcamguard [OPTIONS]\n\n\
         OPTIONS:\n\
         \t--config <PATH>            Path to config.toml (default: config.toml)\n\
         \t--test-pattern             Force synthetic 720p color-bar source\n\
         \t--start-minimized          Start hidden in the system tray\n\
         \t--headless-frames <N>      Run N frames without GUI and print telemetry\n\
         \t--install-vcam             Register standalone CamGuard Virtual Camera (Windows UAC)\n\
         \t--uninstall-vcam           Unregister standalone CamGuard Virtual Camera (Windows UAC)\n\
         \t-h, --help                 Show this help message",
        env!("CARGO_PKG_VERSION")
    );
}

fn main() -> Result<()> {
    let filter = EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| EnvFilter::new("camguard=info,camguard_app=info,warn"));
    tracing_subscriber::fmt().with_env_filter(filter).init();

    let cli = parse_args()?;
    if cli.show_help {
        print_help();
        return Ok(());
    }

    if cli.install_vcam || cli.uninstall_vcam {
        #[cfg(target_os = "windows")]
        {
            let dll = crate::output::vcam_reg::find_vcam_dll().context(
                "camguard_vcam.dll not found next to camguard.exe or in working directory",
            )?;
            if cli.install_vcam {
                crate::output::vcam_reg::install_vcam_elevated(&dll)
                    .map_err(|e| anyhow::anyhow!("{e}"))?;
                println!("CamGuard Virtual Camera registered successfully from {}", dll.display());
            } else {
                crate::output::vcam_reg::uninstall_vcam_elevated(&dll)
                    .map_err(|e| anyhow::anyhow!("{e}"))?;
                println!("CamGuard Virtual Camera unregistered successfully.");
            }
            return Ok(());
        }
        #[cfg(not(target_os = "windows"))]
        {
            bail!("--install-vcam / --uninstall-vcam are Windows-only; on Linux use v4l2loopback");
        }
    }

    let config = AppConfig::load_or_default(&cli.config_path)
        .with_context(|| format!("failed to load config from {}", cli.config_path.display()))?;

    if let Some(frame_limit) = cli.headless_frames {
        let mut rt = RuntimeHandle::spawn(config, cli.force_test_pattern, Some(frame_limit));
        rt.wait();
        let snap = rt.telemetry().snapshot();
        println!(
            "frames={} resolution={}x{} fps={:.1} avg_ms={:.3} source=\"{}\" sink=\"{}\" sink_connected={}",
            snap.frames_total,
            snap.width,
            snap.height,
            snap.fps,
            snap.frame_time_ms,
            snap.source_label,
            snap.sink_label,
            snap.sink_connected
        );
        return Ok(());
    }

    let viewport = egui::ViewportBuilder::default()
        .with_title("CamGuard — Privacy Virtual Camera")
        .with_inner_size([430.0, 640.0])
        .with_min_inner_size([380.0, 480.0])
        .with_icon(icon::window_icon_data());

    let native_options = eframe::NativeOptions {
        viewport,
        ..Default::default()
    };

    let config_path = cli.config_path;
    let force_test_pattern = cli.force_test_pattern;
    let start_minimized = cli.start_minimized;

    eframe::run_native(
        "CamGuard",
        native_options,
        Box::new(move |cc| {
            Ok(Box::new(CamGuardApp::new(
                cc,
                config,
                config_path,
                force_test_pattern,
                start_minimized,
            )))
        }),
    )
    .map_err(|e| anyhow::anyhow!("eframe error: {e}"))?;

    Ok(())
}
