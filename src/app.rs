use crate::ffmpeg::probe_video;
use crate::logger;
use crate::model::{
    AppSettings, EncodeFailure, ItemStatus, OutputPreset, PreviewFrame, Quality, QueueItem,
    QueueItemStart, TrackingMode, WorkerEvent,
};
use crate::worker::spawn_item_worker;
use eframe::egui::{
    self, Align, Color32, ColorImage, CornerRadius, FontId, Layout, Margin, Pos2, Rect, RichText,
    Stroke, StrokeKind, TextureHandle, TextureOptions, Vec2,
};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::Arc;

// Topaz-inspired dark studio palette
const BG_APP: Color32 = Color32::from_rgb(16, 18, 23);
const BG_PANEL: Color32 = Color32::from_rgb(23, 26, 33);
const BG_CARD: Color32 = Color32::from_rgb(30, 34, 43);
const BG_CARD_ALT: Color32 = Color32::from_rgb(36, 41, 52);
const BORDER_SUBTLE: Color32 = Color32::from_rgb(50, 56, 70);
const TEXT_PRIMARY: Color32 = Color32::from_rgb(236, 240, 246);
const TEXT_MUTED: Color32 = Color32::from_rgb(150, 160, 178);
const ACCENT_BLUE: Color32 = Color32::from_rgb(47, 155, 255);
const ACCENT_GREEN: Color32 = Color32::from_rgb(54, 212, 117);
const ACCENT_YELLOW: Color32 = Color32::from_rgb(255, 218, 54);
const ACCENT_AMBER: Color32 = Color32::from_rgb(245, 166, 35);
const ACCENT_RED: Color32 = Color32::from_rgb(239, 78, 86);

const VIDEO_EXTS: &[&str] = &[
    "mp4", "mov", "mkv", "avi", "m4v", "webm", "mts", "m2ts", "wmv", "flv", "ts", "mpg", "mpeg",
];

pub struct FaceTrackApp {
    settings: AppSettings,
    queue: Vec<QueueItem>,
    next_id: u64,

    queue_running: bool,
    current_item_id: Option<u64>,
    cancel_flag: Arc<AtomicBool>,
    worker_handle: Option<std::thread::JoinHandle<()>>,
    tx: Sender<WorkerEvent>,
    rx: Receiver<WorkerEvent>,

    // Batch progress counters for "Processing X of Y"
    batch_total: usize,
    batch_completed: usize,

    // Live preview state
    preview_texture: Option<TextureHandle>,
    preview_meta: Option<PreviewMeta>,

    // Error modal state
    active_error: Option<EncodeFailure>,
    copied_toast_frames: u32,
}

#[derive(Clone)]
struct PreviewMeta {
    source_width: u32,
    source_height: u32,
    active_rect: crate::model::RectU32,
    face_box: Option<crate::model::RectF32>,
    track_point: Option<(f32, f32)>,
    landmarks: Option<[(f32, f32); 5]>,
    crop_rect: crate::model::RectF32,
    face_found: bool,
    shot_cut: bool,
    stage_text: String,
    frame_index: u64,
    total_frames: u64,
}

impl FaceTrackApp {
    pub fn new(cc: &eframe::CreationContext<'_>) -> Self {
        apply_studio_theme(&cc.egui_ctx);
        let (tx, rx) = mpsc::channel();
        Self {
            settings: AppSettings::default(),
            queue: Vec::new(),
            next_id: 1,
            queue_running: false,
            current_item_id: None,
            cancel_flag: Arc::new(AtomicBool::new(false)),
            worker_handle: None,
            tx,
            rx,
            batch_total: 0,
            batch_completed: 0,
            preview_texture: None,
            preview_meta: None,
            active_error: None,
            copied_toast_frames: 0,
        }
    }

    fn enqueue_paths(&mut self, paths: Vec<PathBuf>, ctx: &egui::Context) {
        for path in paths {
            if !is_video_path(&path) {
                continue;
            }
            let id = self.next_id;
            self.next_id += 1;
            let display_name = path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("video")
                .to_string();
            let output_path = self.settings.output_path_for(&path);
            self.queue.push(QueueItem {
                id,
                input_path: path.clone(),
                display_name,
                meta: None,
                output_path,
                status: ItemStatus::Queued,
                progress: 0.0,
                stage_text: "Queued".to_string(),
                error: None,
            });

            if self.queue_running {
                self.batch_total += 1;
            }

            // Probe metadata asynchronously so the UI never freezes on drag-and-drop.
            let tx = self.tx.clone();
            let ctx_clone = ctx.clone();
            std::thread::spawn(move || {
                if let Ok(meta) = probe_video(&path) {
                    let _ = tx.send(WorkerEvent::ItemMeta { id, meta });
                    ctx_clone.request_repaint();
                }
            });
        }
        self.refresh_queued_output_paths();
    }

    fn refresh_queued_output_paths(&mut self) {
        for item in &mut self.queue {
            if item.status == ItemStatus::Queued {
                item.output_path = self.settings.output_path_for(&item.input_path);
            }
        }
    }

    fn start_queue(&mut self, ctx: &egui::Context) {
        let queued_count = self
            .queue
            .iter()
            .filter(|i| i.status == ItemStatus::Queued)
            .count();
        if queued_count == 0 {
            return;
        }
        self.queue_running = true;
        if self.current_item_id.is_none() {
            self.batch_total = queued_count;
            self.batch_completed = 0;
            self.launch_next_item(ctx);
        }
    }

    fn stop_queue(&mut self) {
        self.queue_running = false;
        if self.current_item_id.is_some() {
            self.cancel_flag.store(true, Ordering::Relaxed);
        }
    }

    fn cancel_current(&mut self) {
        if self.current_item_id.is_some() {
            self.cancel_flag.store(true, Ordering::Relaxed);
        }
    }

    fn launch_next_item(&mut self, ctx: &egui::Context) {
        if self.current_item_id.is_some() || !self.queue_running {
            return;
        }

        let Some(pos) = self
            .queue
            .iter()
            .position(|i| i.status == ItemStatus::Queued)
        else {
            self.queue_running = false;
            logger::info("Queue finished all items.");
            return;
        };

        // Snapshot current settings at the moment this item starts so mid-queue edits apply to unstarted items.
        let settings_snapshot = self.settings.clone();
        let output_path = settings_snapshot.output_path_for(&self.queue[pos].input_path);
        let item = &mut self.queue[pos];
        item.output_path = output_path;
        item.status = ItemStatus::Analyzing;
        item.progress = 0.0;
        item.stage_text = "Starting...".to_string();
        item.error = None;

        let job = QueueItemStart {
            id: item.id,
            input_path: item.input_path.clone(),
            display_name: item.display_name.clone(),
            meta: item.meta.clone(),
            settings: settings_snapshot,
        };

        self.current_item_id = Some(job.id);
        self.cancel_flag = Arc::new(AtomicBool::new(false));
        self.worker_handle = Some(spawn_item_worker(
            job,
            self.tx.clone(),
            Arc::clone(&self.cancel_flag),
            ctx.clone(),
        ));
    }

    fn retry_failed_item(&mut self, item_id: u64, ctx: &egui::Context) {
        if let Some(item) = self.queue.iter_mut().find(|i| i.id == item_id) {
            item.status = ItemStatus::Queued;
            item.progress = 0.0;
            item.stage_text = "Queued for retry".to_string();
            item.error = None;
            item.output_path = self.settings.output_path_for(&item.input_path);
        }
        self.active_error = None;
        if !self.queue_running {
            self.start_queue(ctx);
        }
    }

    fn process_worker_events(&mut self, ctx: &egui::Context) {
        let mut should_launch_next = false;
        while let Ok(evt) = self.rx.try_recv() {
            match evt {
                WorkerEvent::ItemMeta { id, meta } => {
                    if let Some(item) = self.queue.iter_mut().find(|i| i.id == id) {
                        item.meta = Some(meta);
                    }
                }
                WorkerEvent::ItemStatus {
                    id,
                    status,
                    progress,
                    stage_text,
                    output_path,
                } => {
                    if let Some(item) = self.queue.iter_mut().find(|i| i.id == id) {
                        item.status = status;
                        item.progress = progress.clamp(0.0, 1.0);
                        item.stage_text = stage_text;
                        if let Some(p) = output_path {
                            item.output_path = p;
                        }
                    }
                }
                WorkerEvent::Preview(frame) => {
                    self.update_preview_texture(ctx, frame);
                }
                WorkerEvent::ItemDone { id, output_path } => {
                    if let Some(item) = self.queue.iter_mut().find(|i| i.id == id) {
                        item.status = ItemStatus::Done;
                        item.progress = 1.0;
                        item.stage_text = "Done".to_string();
                        item.output_path = output_path;
                    }
                    self.batch_completed += 1;
                }
                WorkerEvent::ItemCanceled { id } => {
                    if let Some(item) = self.queue.iter_mut().find(|i| i.id == id) {
                        item.status = ItemStatus::Queued;
                        item.progress = 0.0;
                        item.stage_text = "Canceled".to_string();
                    }
                }
                WorkerEvent::ItemFailed(failure) => {
                    if let Some(item) = self.queue.iter_mut().find(|i| i.id == failure.item_id) {
                        item.status = ItemStatus::Failed;
                        item.stage_text = failure.cause.clone();
                        item.error = Some(failure.clone());
                    }
                    // Pause the queue on NVENC/FFmpeg failure and show error dialog.
                    self.queue_running = false;
                    self.active_error = Some(failure);
                }
                WorkerEvent::QueueIdle => {
                    if let Some(handle) = self.worker_handle.take() {
                        let _ = handle.join();
                    }
                    self.current_item_id = None;
                    if self.queue_running {
                        should_launch_next = true;
                    }
                }
            }
        }
        if should_launch_next {
            self.launch_next_item(ctx);
        }
    }

    fn update_preview_texture(&mut self, ctx: &egui::Context, frame: PreviewFrame) {
        let image = ColorImage::from_rgba_unmultiplied(
            [frame.width as usize, frame.height as usize],
            &frame.rgba,
        );
        if let Some(tex) = &mut self.preview_texture {
            tex.set(image, TextureOptions::LINEAR);
        } else {
            self.preview_texture =
                Some(ctx.load_texture("face_track_preview", image, TextureOptions::LINEAR));
        }

        self.preview_meta = Some(PreviewMeta {
            source_width: frame.source_width,
            source_height: frame.source_height,
            active_rect: frame.active_rect,
            face_box: frame.face_box,
            track_point: frame.track_point,
            landmarks: frame.landmarks,
            crop_rect: frame.crop_rect,
            face_found: frame.face_found,
            shot_cut: frame.shot_cut,
            stage_text: frame.stage_text,
            frame_index: frame.frame_index,
            total_frames: frame.total_frames,
        });
    }

    fn draw_top_bar(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        egui::Panel::top("top_toolbar")
            .exact_size(58.0)
            .frame(
                egui::Frame::new()
                    .fill(BG_PANEL)
                    .inner_margin(Margin::symmetric(14, 10))
                    .stroke(Stroke::new(1.0, BORDER_SUBTLE)),
            )
            .show(ui, |ui| {
                ui.horizontal_centered(|ui| {
                    // Brand
                    ui.label(
                        RichText::new("FACE TRACK")
                            .font(FontId::proportional(19.0))
                            .strong()
                            .color(TEXT_PRIMARY),
                    );
                    draw_badge(ui, "NVENC · YuNet MIT", ACCENT_BLUE);

                    ui.add_space(16.0);
                    ui.separator();
                    ui.add_space(8.0);

                    if ui
                        .add(
                            egui::Button::new(RichText::new("+ Add Videos").strong())
                                .min_size(Vec2::new(108.0, 32.0)),
                        )
                        .clicked()
                    {
                        if let Some(files) = rfd::FileDialog::new()
                            .add_filter("Video files", VIDEO_EXTS)
                            .pick_files()
                        {
                            self.enqueue_paths(files, ctx);
                        }
                    }

                    let has_queued = self.queue.iter().any(|i| i.status == ItemStatus::Queued);
                    let start_enabled = has_queued && !self.queue_running;
                    if ui
                        .add_enabled(
                            start_enabled,
                            egui::Button::new(
                                RichText::new("Start Queue")
                                    .strong()
                                    .color(if start_enabled { Color32::WHITE } else { TEXT_MUTED }),
                            )
                            .fill(if start_enabled {
                                Color32::from_rgb(33, 128, 224)
                            } else {
                                BG_CARD
                            })
                            .min_size(Vec2::new(104.0, 32.0)),
                        )
                        .clicked()
                    {
                        self.start_queue(ctx);
                    }

                    let is_busy = self.current_item_id.is_some();
                    if ui
                        .add_enabled(
                            is_busy,
                            egui::Button::new("Cancel Current").min_size(Vec2::new(104.0, 32.0)),
                        )
                        .clicked()
                    {
                        self.cancel_current();
                    }

                    if ui
                        .add_enabled(
                            self.queue_running || is_busy,
                            egui::Button::new("Stop Queue").min_size(Vec2::new(92.0, 32.0)),
                        )
                        .clicked()
                    {
                        self.stop_queue();
                    }

                    let has_finished = self.queue.iter().any(|i| i.status.is_finished());
                    if ui
                        .add_enabled(
                            has_finished,
                            egui::Button::new("Clear Finished").min_size(Vec2::new(102.0, 32.0)),
                        )
                        .clicked()
                    {
                        self.queue.retain(|i| !i.status.is_finished());
                    }

                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        let status_text = if self.queue_running || is_busy {
                            let cur = (self.batch_completed + 1).min(self.batch_total.max(1));
                            format!("Processing {} of {}", cur, self.batch_total.max(1))
                        } else if !self.queue.is_empty() {
                            format!("{} item(s) in queue", self.queue.len())
                        } else {
                            "Ready".to_string()
                        };

                        ui.label(
                            RichText::new(status_text)
                                .strong()
                                .color(if is_busy { ACCENT_BLUE } else { TEXT_MUTED }),
                        );
                    });
                });
            });
    }

    fn draw_settings_panel(&mut self, ui: &mut egui::Ui) {
        let prev_settings = self.settings.clone();

        egui::Panel::right("settings_panel")
            .exact_size(320.0)
            .resizable(false)
            .frame(
                egui::Frame::new()
                    .fill(BG_PANEL)
                    .inner_margin(Margin::same(14))
                    .stroke(Stroke::new(1.0, BORDER_SUBTLE)),
            )
            .show(ui, |ui| {
                egui::ScrollArea::vertical()
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        ui.label(
                            RichText::new("SETTINGS")
                                .font(FontId::proportional(14.0))
                                .strong()
                                .color(TEXT_MUTED),
                        );
                        ui.label(
                            RichText::new("Edits mid-queue apply to items not yet started.")
                                .small()
                                .color(TEXT_MUTED),
                        );
                        ui.add_space(10.0);

                        // --- Tracking mode ---
                        section_card(ui, "Tracking Mode", |ui| {
                            ui.horizontal(|ui| {
                                for mode in [TrackingMode::XOnly, TrackingMode::YOnly, TrackingMode::XY] {
                                    let selected = self.settings.tracking_mode == mode;
                                    if ui
                                        .add(
                                            egui::Button::new(
                                                RichText::new(mode.label())
                                                    .strong()
                                                    .color(if selected { Color32::WHITE } else { TEXT_MUTED }),
                                            )
                                            .fill(if selected { ACCENT_BLUE } else { BG_CARD_ALT })
                                            .min_size(Vec2::new(82.0, 28.0)),
                                        )
                                        .clicked()
                                    {
                                        self.settings.tracking_mode = mode;
                                    }
                                }
                            });
                            ui.add_space(4.0);
                            let desc = match self.settings.tracking_mode {
                                TrackingMode::XOnly => "Full active height, slides left/right only.",
                                TrackingMode::YOnly => "Horizontal center locked, slides up/down.",
                                TrackingMode::XY => "Follows face on both axes.",
                            };
                            ui.label(RichText::new(desc).small().color(TEXT_MUTED));
                        });

                        ui.add_space(10.0);

                        // --- Zoom & Smoothing ---
                        section_card(ui, "Motion", |ui| {
                            let zoom_enabled = self.settings.tracking_mode.allows_zoom();
                            ui.horizontal(|ui| {
                                ui.label(
                                    RichText::new("Zoom").color(if zoom_enabled {
                                        TEXT_PRIMARY
                                    } else {
                                        TEXT_MUTED
                                    }),
                                );
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    let label = if zoom_enabled {
                                        format!("{:.0}%", self.settings.zoom_percent)
                                    } else {
                                        "Disabled (X only)".to_string()
                                    };
                                    ui.label(RichText::new(label).small().color(TEXT_MUTED));
                                });
                            });
                            ui.add_enabled(
                                zoom_enabled,
                                egui::Slider::new(&mut self.settings.zoom_percent, 100.0..=200.0)
                                    .step_by(1.0)
                                    .show_value(false)
                                    .suffix("%"),
                            );

                            ui.add_space(8.0);

                            ui.horizontal(|ui| {
                                ui.label("Smoothing");
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    ui.label(
                                        RichText::new(format!("{:.0}%", self.settings.smoothing * 100.0))
                                            .small()
                                            .color(TEXT_MUTED),
                                    );
                                });
                            });
                            ui.add(
                                egui::Slider::new(&mut self.settings.smoothing, 0.0..=1.0)
                                    .show_value(false),
                            );
                        });

                        ui.add_space(10.0);

                        // --- Output Size ---
                        section_card(ui, "Output Size", |ui| {
                            egui::ComboBox::from_id_salt("output_preset_combo")
                                .selected_text(self.settings.output_preset.label())
                                .width(ui.available_width())
                                .show_ui(ui, |ui| {
                                    for preset in OutputPreset::ALL {
                                        ui.selectable_value(
                                            &mut self.settings.output_preset,
                                            preset,
                                            preset.label(),
                                        );
                                    }
                                });

                            if self.settings.output_preset == OutputPreset::Custom {
                                ui.add_space(6.0);
                                ui.horizontal(|ui| {
                                    ui.label("Width:");
                                    ui.add(
                                        egui::DragValue::new(&mut self.settings.custom_width)
                                            .range(64..=7680)
                                            .speed(2.0),
                                    );
                                    ui.add_space(8.0);
                                    ui.label("Height:");
                                    ui.add(
                                        egui::DragValue::new(&mut self.settings.custom_height)
                                            .range(64..=7680)
                                            .speed(2.0),
                                    );
                                });
                            }

                            let (ow, oh) = self.settings.output_dimensions();
                            ui.add_space(6.0);
                            ui.label(
                                RichText::new(format!("Final output: {ow} x {oh}"))
                                    .strong()
                                    .color(ACCENT_BLUE),
                            );
                        });

                        ui.add_space(10.0);

                        // --- Quality & Audio ---
                        section_card(ui, "Encoding (NVENC Only)", |ui| {
                            ui.horizontal(|ui| {
                                ui.radio_value(
                                    &mut self.settings.quality,
                                    Quality::High,
                                    Quality::High.label(),
                                );
                                ui.radio_value(
                                    &mut self.settings.quality,
                                    Quality::Balanced,
                                    Quality::Balanced.label(),
                                );
                            });
                            ui.add_space(4.0);
                            ui.label(
                                RichText::new("h264_nvenc · preset p6 · lookahead 20 · spatial AQ\nNo CPU fallback.")
                                    .small()
                                    .color(TEXT_MUTED),
                            );
                            ui.add_space(6.0);
                            ui.checkbox(&mut self.settings.keep_audio, "Keep audio");
                        });

                        ui.add_space(10.0);

                        // --- Output Folder ---
                        section_card(ui, "Output Folder", |ui| {
                            ui.radio_value(
                                &mut self.settings.output_same_as_source,
                                true,
                                "Same as video",
                            );
                            ui.radio_value(
                                &mut self.settings.output_same_as_source,
                                false,
                                "Custom folder",
                            );

                            if !self.settings.output_same_as_source {
                                ui.add_space(4.0);
                                let folder_label = self
                                    .settings
                                    .custom_output_dir
                                    .as_deref()
                                    .map(|p| p.display().to_string())
                                    .unwrap_or_else(|| "Not selected".to_string());
                                ui.label(RichText::new(folder_label).small().color(TEXT_MUTED));
                                if ui.button("Choose Folder...").clicked() {
                                    if let Some(dir) = rfd::FileDialog::new().pick_folder() {
                                        self.settings.custom_output_dir = Some(dir);
                                    }
                                }
                            }
                        });

                        ui.add_space(10.0);
                        ui.label(
                            RichText::new(format!("Startup log: {}", logger::log_path().display()))
                                .small()
                                .color(TEXT_MUTED),
                        );
                    });
            });

        if self.settings != prev_settings {
            self.refresh_queued_output_paths();
        }
    }

    fn draw_center_workspace(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        egui::CentralPanel::default()
            .frame(egui::Frame::new().fill(BG_APP).inner_margin(Margin::same(12)))
            .show(ui, |ui| {
                let total_h = ui.available_height();
                let preview_h = (total_h * 0.57).max(240.0);

                // --- Live Preview Area ---
                egui::Frame::new()
                    .fill(Color32::from_rgb(10, 12, 16))
                    .corner_radius(CornerRadius::same(8))
                    .stroke(Stroke::new(1.0, BORDER_SUBTLE))
                    .inner_margin(Margin::same(10))
                    .show(ui, |ui| {
                        ui.set_min_height(preview_h);
                        ui.set_max_height(preview_h);
                        self.draw_preview_canvas(ui, ctx);
                    });

                ui.add_space(10.0);

                // --- Queue List Area ---
                egui::Frame::new()
                    .fill(BG_PANEL)
                    .corner_radius(CornerRadius::same(8))
                    .stroke(Stroke::new(1.0, BORDER_SUBTLE))
                    .inner_margin(Margin::same(10))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.label(
                                RichText::new("QUEUE")
                                    .font(FontId::proportional(13.0))
                                    .strong()
                                    .color(TEXT_MUTED),
                            );
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                let done = self.queue.iter().filter(|i| i.status == ItemStatus::Done).count();
                                let failed = self.queue.iter().filter(|i| i.status == ItemStatus::Failed).count();
                                ui.label(
                                    RichText::new(format!("{} done · {} failed", done, failed))
                                        .small()
                                        .color(TEXT_MUTED),
                                );
                            });
                        });
                        ui.add_space(6.0);
                        self.draw_queue_list(ui);
                    });
            });
    }

    fn draw_preview_canvas(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        let avail = ui.available_size();
        let (outer_rect, _resp) = ui.allocate_exact_size(avail, egui::Sense::hover());
        let painter = ui.painter_at(outer_rect);

        let (Some(tex), Some(meta)) = (&self.preview_texture, &self.preview_meta) else {
            // Empty idle state with drop prompt.
            painter.text(
                outer_rect.center() - Vec2::new(0.0, 12.0),
                egui::Align2::CENTER_CENTER,
                "Drop videos here or click + Add Videos",
                FontId::proportional(19.0),
                TEXT_PRIMARY,
            );
            let (ow, oh) = self.settings.output_dimensions();
            painter.text(
                outer_rect.center() + Vec2::new(0.0, 16.0),
                egui::Align2::CENTER_CENTER,
                format!(
                    "Mode: {}  ·  Output: {}x{}  ·  NVENC h264_nvenc (no CPU fallback)",
                    self.settings.tracking_mode.label(),
                    ow,
                    oh
                ),
                FontId::proportional(13.0),
                TEXT_MUTED,
            );
            return;
        };

        // Fit source frame inside preview canvas preserving exact aspect ratio.
        let src_w = meta.source_width.max(1) as f32;
        let src_h = meta.source_height.max(1) as f32;
        let top_pad = 30.0;
        let bot_pad = 26.0;
        let usable = Rect::from_min_max(
            Pos2::new(outer_rect.min.x, outer_rect.min.y + top_pad),
            Pos2::new(outer_rect.max.x, (outer_rect.max.y - bot_pad).max(outer_rect.min.y + top_pad + 40.0)),
        );
        let scale = (usable.width() / src_w).min(usable.height() / src_h).max(0.01);
        let disp_size = Vec2::new(src_w * scale, src_h * scale);
        let img_rect = Rect::from_center_size(usable.center(), disp_size);

        painter.image(
            tex.id(),
            img_rect,
            Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
            Color32::WHITE,
        );

        let to_screen = |x: f32, y: f32| -> Pos2 {
            Pos2::new(img_rect.min.x + x * scale, img_rect.min.y + y * scale)
        };

        // Crop rectangle in screen space.
        let crop_min = to_screen(meta.crop_rect.x, meta.crop_rect.y);
        let crop_max = to_screen(
            meta.crop_rect.x + meta.crop_rect.w,
            meta.crop_rect.y + meta.crop_rect.h,
        );
        let crop_rect = Rect::from_two_pos(crop_min, crop_max).intersect(img_rect);

        // Dim area outside the blue crop rectangle (4 regions).
        let dim = Color32::from_rgba_unmultiplied(0, 0, 0, 155);
        if crop_rect.min.y > img_rect.min.y {
            painter.rect_filled(
                Rect::from_min_max(img_rect.min, Pos2::new(img_rect.max.x, crop_rect.min.y)),
                0.0,
                dim,
            );
        }
        if crop_rect.max.y < img_rect.max.y {
            painter.rect_filled(
                Rect::from_min_max(Pos2::new(img_rect.min.x, crop_rect.max.y), img_rect.max),
                0.0,
                dim,
            );
        }
        if crop_rect.min.x > img_rect.min.x {
            painter.rect_filled(
                Rect::from_min_max(
                    Pos2::new(img_rect.min.x, crop_rect.min.y),
                    Pos2::new(crop_rect.min.x, crop_rect.max.y),
                ),
                0.0,
                dim,
            );
        }
        if crop_rect.max.x < img_rect.max.x {
            painter.rect_filled(
                Rect::from_min_max(
                    Pos2::new(crop_rect.max.x, crop_rect.min.y),
                    Pos2::new(img_rect.max.x, crop_rect.max.y),
                ),
                0.0,
                dim,
            );
        }

        // Subtle active picture border if black bars were removed.
        if meta.active_rect.x > 0
            || meta.active_rect.y > 0
            || meta.active_rect.w < meta.source_width
            || meta.active_rect.h < meta.source_height
        {
            let ar = Rect::from_two_pos(
                to_screen(meta.active_rect.x as f32, meta.active_rect.y as f32),
                to_screen(
                    (meta.active_rect.x + meta.active_rect.w) as f32,
                    (meta.active_rect.y + meta.active_rect.h) as f32,
                ),
            );
            painter.rect_stroke(
                ar,
                0.0,
                Stroke::new(1.0, Color32::from_rgba_unmultiplied(255, 255, 255, 90)),
                StrokeKind::Inside,
            );
        }

        // Center line inside crop rectangle.
        let cx = crop_rect.center().x;
        let cy = crop_rect.center().y;
        let guide = Color32::from_rgba_unmultiplied(120, 200, 255, 175);
        painter.line_segment(
            [Pos2::new(cx, crop_rect.min.y), Pos2::new(cx, crop_rect.max.y)],
            Stroke::new(1.0, guide),
        );
        painter.line_segment(
            [Pos2::new(cx - 10.0, cy), Pos2::new(cx + 10.0, cy)],
            Stroke::new(1.0, guide),
        );

        // Blue crop rectangle.
        painter.rect_stroke(
            crop_rect,
            0.0,
            Stroke::new(2.2, ACCENT_BLUE),
            StrokeKind::Middle,
        );

        // Green face bounding box.
        if let Some(fb) = meta.face_box {
            let fr = Rect::from_two_pos(
                to_screen(fb.x, fb.y),
                to_screen(fb.x + fb.w, fb.y + fb.h),
            );
            painter.rect_stroke(fr, 2.0, Stroke::new(2.0, ACCENT_GREEN), StrokeKind::Middle);
        }

        // Subtle YuNet 5 landmark dots.
        if let Some(lms) = meta.landmarks {
            for (lx, ly) in lms {
                painter.circle_filled(
                    to_screen(lx, ly),
                    2.5,
                    Color32::from_rgba_unmultiplied(255, 255, 255, 180),
                );
            }
        }

        // Yellow track point (eye midpoint blended with nose).
        if let Some((tx, ty)) = meta.track_point {
            let p = to_screen(tx, ty);
            painter.circle_filled(p, 5.0, ACCENT_YELLOW);
            painter.circle_stroke(p, 7.5, Stroke::new(1.5, Color32::BLACK));
        }

        // Top HUD badges.
        let status_color = if meta.face_found { ACCENT_GREEN } else { ACCENT_AMBER };
        let status_label = if meta.face_found { "FACE FOUND" } else { "FACE LOST" };
        let pill_rect = Rect::from_min_size(outer_rect.min + Vec2::new(2.0, 2.0), Vec2::new(104.0, 22.0));
        painter.rect_filled(pill_rect, CornerRadius::same(4), status_color.gamma_multiply(0.2));
        painter.rect_stroke(pill_rect, CornerRadius::same(4), Stroke::new(1.0, status_color), StrokeKind::Inside);
        painter.text(
            pill_rect.center(),
            egui::Align2::CENTER_CENTER,
            status_label,
            FontId::proportional(11.5),
            status_color,
        );

        if meta.shot_cut {
            let cut_rect = Rect::from_min_size(outer_rect.min + Vec2::new(112.0, 2.0), Vec2::new(82.0, 22.0));
            painter.rect_filled(cut_rect, CornerRadius::same(4), ACCENT_RED.gamma_multiply(0.25));
            painter.text(
                cut_rect.center(),
                egui::Align2::CENTER_CENTER,
                "SHOT CUT",
                FontId::proportional(11.5),
                ACCENT_RED,
            );
        }

        let right_info = format!(
            "Frame {} / {}   ·   Crop {}x{}",
            meta.frame_index,
            meta.total_frames,
            meta.crop_rect.w.round() as u32,
            meta.crop_rect.h.round() as u32
        );
        painter.text(
            Pos2::new(outer_rect.max.x - 4.0, outer_rect.min.y + 13.0),
            egui::Align2::RIGHT_CENTER,
            right_info,
            FontId::proportional(12.0),
            TEXT_MUTED,
        );

        // Bottom stage readout.
        painter.text(
            Pos2::new(outer_rect.min.x + 4.0, outer_rect.max.y - 11.0),
            egui::Align2::LEFT_CENTER,
            &meta.stage_text,
            FontId::proportional(12.5),
            TEXT_PRIMARY,
        );

        if self.current_item_id.is_some() {
            ctx.request_repaint_after(std::time::Duration::from_millis(50));
        }
    }

    fn draw_queue_list(&mut self, ui: &mut egui::Ui) {
        if self.queue.is_empty() {
            ui.centered_and_justified(|ui| {
                ui.label(
                    RichText::new("No videos queued yet. Drag & drop movie clips anywhere in this window.")
                        .color(TEXT_MUTED),
                );
            });
            return;
        }

        let mut remove_id: Option<u64> = None;
        let current_id = self.current_item_id;

        egui::ScrollArea::vertical()
            .auto_shrink([false, false])
            .show(ui, |ui| {
                for item in &self.queue {
                    let is_active = Some(item.id) == current_id;
                    let card_fill = if is_active { BG_CARD_ALT } else { BG_CARD };
                    let card_stroke = if is_active {
                        Stroke::new(1.2, ACCENT_BLUE)
                    } else {
                        Stroke::new(1.0, BORDER_SUBTLE)
                    };

                    egui::Frame::new()
                        .fill(card_fill)
                        .corner_radius(CornerRadius::same(6))
                        .stroke(card_stroke)
                        .inner_margin(Margin::symmetric(12, 8))
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.label(
                                    RichText::new(&item.display_name)
                                        .strong()
                                        .color(TEXT_PRIMARY),
                                );

                                if let Some(m) = &item.meta {
                                    ui.label(
                                        RichText::new(format!(
                                            "{}x{} · {:.2} fps · {}",
                                            m.width,
                                            m.height,
                                            m.fps(),
                                            m.format_duration()
                                        ))
                                        .small()
                                        .color(TEXT_MUTED),
                                    );
                                }

                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    let can_remove = !is_active;
                                    if ui
                                        .add_enabled(can_remove, egui::Button::new("Remove").small())
                                        .clicked()
                                    {
                                        remove_id = Some(item.id);
                                    }
                                    draw_badge(ui, item.status.label(), status_color(item.status));
                                });
                            });

                            ui.add_space(4.0);

                            let pct = (item.progress * 100.0).clamp(0.0, 100.0);
                            let bar = egui::ProgressBar::new(item.progress.clamp(0.0, 1.0))
                                .text(format!("{pct:.0}%  —  {}", item.stage_text))
                                .fill(match item.status {
                                    ItemStatus::Done => ACCENT_GREEN,
                                    ItemStatus::Failed => ACCENT_RED,
                                    ItemStatus::Rendering => ACCENT_BLUE,
                                    _ => Color32::from_rgb(56, 128, 224),
                                });
                            ui.add(bar);

                            ui.add_space(2.0);
                            ui.label(
                                RichText::new(format!("Output: {}", item.output_path.display()))
                                    .small()
                                    .color(TEXT_MUTED),
                            );
                        });
                    ui.add_space(6.0);
                }
            });

        if let Some(id) = remove_id {
            self.queue.retain(|i| i.id != id);
        }
    }

    fn draw_error_modal(&mut self, ctx: &egui::Context) {
        let Some(err) = self.active_error.clone() else {
            return;
        };

        let mut close_clicked = false;
        let mut retry_clicked = false;

        egui::Window::new("Encoding Failed — Queue Paused")
            .collapsible(false)
            .resizable(true)
            .anchor(egui::Align2::CENTER_CENTER, Vec2::ZERO)
            .default_width(600.0)
            .show(ctx, |ui| {
                ui.label(
                    RichText::new(&err.cause)
                        .strong()
                        .color(ACCENT_RED),
                );
                ui.add_space(6.0);
                ui.label(format!("File: {}", err.file_name));
                let code_str = err
                    .exit_code
                    .map(|c| c.to_string())
                    .unwrap_or_else(|| "N/A".to_string());
                ui.label(format!("FFmpeg Exit Code: {code_str}"));
                ui.label(
                    RichText::new("Partial output file has been deleted. No CPU fallback was used.")
                        .small()
                        .color(TEXT_MUTED),
                );

                ui.add_space(8.0);
                ui.label(RichText::new("Last Error Lines:").strong());
                let mut log_text = err.stderr_tail.clone();
                egui::ScrollArea::vertical()
                    .max_height(180.0)
                    .show(ui, |ui| {
                        ui.add(
                            egui::TextEdit::multiline(&mut log_text)
                                .font(egui::TextStyle::Monospace)
                                .desired_width(f32::INFINITY)
                                .desired_rows(8),
                        );
                    });

                ui.add_space(10.0);
                ui.horizontal(|ui| {
                    if ui.button("Copy Error").clicked() {
                        ctx.copy_text(err.format_clipboard_text());
                        self.copied_toast_frames = 90;
                    }
                    if self.copied_toast_frames > 0 {
                        self.copied_toast_frames -= 1;
                        ui.label(RichText::new("Copied!").small().color(ACCENT_GREEN));
                    }

                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if ui.button("Close").clicked() {
                            close_clicked = true;
                        }
                        if ui
                            .add(
                                egui::Button::new(RichText::new("Retry").strong().color(Color32::WHITE))
                                    .fill(ACCENT_BLUE),
                            )
                            .clicked()
                        {
                            retry_clicked = true;
                        }
                    });
                });
            });

        if retry_clicked {
            self.retry_failed_item(err.item_id, ctx);
        } else if close_clicked {
            self.active_error = None;
        }
    }

    fn handle_drag_and_drop(&mut self, ctx: &egui::Context) {
        let dropped: Vec<PathBuf> = ctx.input(|i| {
            i.raw
                .dropped_files
                .iter()
                .map(|f| f.path().to_path_buf())
                .collect()
        });
        if !dropped.is_empty() {
            self.enqueue_paths(dropped, ctx);
        }

        let hovering = ctx.input(|i| !i.raw.hovered_files.is_empty());
        if hovering {
            let rect = ctx.content_rect();
            let painter = ctx.layer_painter(egui::LayerId::new(
                egui::Order::Foreground,
                egui::Id::unique("drop_overlay"),
            ));
            painter.rect_filled(
                rect,
                0.0,
                Color32::from_rgba_unmultiplied(47, 155, 255, 38),
            );
            painter.rect_stroke(
                rect.shrink(10.0),
                CornerRadius::same(12),
                Stroke::new(3.0, ACCENT_BLUE),
                StrokeKind::Inside,
            );
            painter.text(
                rect.center(),
                egui::Align2::CENTER_CENTER,
                "Drop videos to add to Face Track queue",
                FontId::proportional(24.0),
                Color32::WHITE,
            );
        }
    }
}

impl eframe::App for FaceTrackApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.process_worker_events(&ctx);
        self.handle_drag_and_drop(&ctx);

        self.draw_top_bar(ui, &ctx);
        self.draw_settings_panel(ui);
        self.draw_center_workspace(ui, &ctx);
        self.draw_error_modal(&ctx);
    }
}

fn section_card(ui: &mut egui::Ui, title: &str, add_contents: impl FnOnce(&mut egui::Ui)) {
    egui::Frame::new()
        .fill(BG_CARD)
        .corner_radius(CornerRadius::same(8))
        .stroke(Stroke::new(1.0, BORDER_SUBTLE))
        .inner_margin(Margin::same(12))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.label(
                RichText::new(title)
                    .font(FontId::proportional(13.0))
                    .strong()
                    .color(TEXT_PRIMARY),
            );
            ui.add_space(6.0);
            add_contents(ui);
        });
}

fn draw_badge(ui: &mut egui::Ui, text: &str, color: Color32) {
    egui::Frame::new()
        .fill(color.gamma_multiply(0.18))
        .corner_radius(CornerRadius::same(4))
        .stroke(Stroke::new(1.0, color.gamma_multiply(0.75)))
        .inner_margin(Margin::symmetric(7, 2))
        .show(ui, |ui| {
            ui.label(RichText::new(text).small().strong().color(color));
        });
}

fn status_color(status: ItemStatus) -> Color32 {
    match status {
        ItemStatus::Queued => TEXT_MUTED,
        ItemStatus::Analyzing => ACCENT_YELLOW,
        ItemStatus::Rendering => ACCENT_BLUE,
        ItemStatus::Done => ACCENT_GREEN,
        ItemStatus::Failed => ACCENT_RED,
    }
}

fn is_video_path(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .map(|ext| {
            let lower = ext.to_ascii_lowercase();
            VIDEO_EXTS.contains(&lower.as_str())
        })
        .unwrap_or(false)
}

fn apply_studio_theme(ctx: &egui::Context) {
    let mut visuals = egui::Visuals::dark();
    visuals.window_fill = BG_PANEL;
    visuals.panel_fill = BG_APP;
    visuals.extreme_bg_color = BG_APP;
    visuals.widgets.noninteractive.bg_fill = BG_CARD;
    visuals.widgets.inactive.bg_fill = BG_CARD_ALT;
    visuals.widgets.hovered.bg_fill = Color32::from_rgb(50, 58, 74);
    visuals.widgets.active.bg_fill = ACCENT_BLUE;
    visuals.selection.bg_fill = ACCENT_BLUE.gamma_multiply(0.5);
    visuals.widgets.noninteractive.fg_stroke = Stroke::new(1.0, TEXT_PRIMARY);
    ctx.set_visuals(visuals);
}
