#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

mod app;
mod detector;
mod ffmpeg;
mod logger;
mod model;
mod tracking;
mod worker;

use eframe::egui;

fn install_panic_hook() {
    std::panic::set_hook(Box::new(|info| {
        let location = info
            .location()
            .map(|l| format!("{}:{}:{}", l.file(), l.line(), l.column()))
            .unwrap_or_else(|| "unknown location".to_string());
        let payload = if let Some(s) = info.payload().downcast_ref::<&str>() {
            (*s).to_string()
        } else if let Some(s) = info.payload().downcast_ref::<String>() {
            s.clone()
        } else {
            "Unexpected panic".to_string()
        };
        let msg = format!("Application panicked at {location}: {payload}");
        logger::show_fatal_error_dialog("Face Track — Fatal Error", &msg);
    }));
}

fn main() {
    let log_path = logger::init_logger();
    install_panic_hook();
    logger::info("Panic hook installed.");

    match ffmpeg::check_ffmpeg_available() {
        Ok(ver) => logger::info(&format!("FFmpeg detected: {ver}")),
        Err(err) => logger::warn(&format!("FFmpeg check warning: {err}")),
    }

    // Smoke-check embedded model bytes are intact at startup without blocking window open.
    logger::info(&format!(
        "Embedded YuNet ONNX bytes: {}",
        detector::YUNET_ONNX_BYTES.len()
    ));

    let native_options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("Face Track")
            .with_inner_size([1360.0, 820.0])
            .with_min_inner_size([1020.0, 640.0])
            .with_drag_and_drop(true),
        renderer: eframe::Renderer::Glow,
        // Disable MSAA for maximum startup reliability on hybrid Intel + NVIDIA laptops.
        multisampling: 0,
        ..Default::default()
    };

    logger::info("Launching eframe window (Glow renderer, multisampling=0)...");
    let result = eframe::run_native(
        "Face Track",
        native_options,
        Box::new(|cc| {
            logger::info("eframe CreationContext ready, initializing FaceTrackApp UI.");
            Ok(Box::new(app::FaceTrackApp::new(cc)))
        }),
    );

    if let Err(err) = result {
        let cause = format!(
            "Could not create the Face Track window or graphics context.\n\nDetails: {err}\n\nLog file: {}",
            log_path.display()
        );
        logger::show_fatal_error_dialog("Face Track — Startup Failed", &cause);
        std::process::exit(1);
    }

    logger::info("=== Face Track exited cleanly ===");
}
