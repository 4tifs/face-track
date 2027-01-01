use crate::detector::YuNetDetector;
use crate::ffmpeg::{probe_video, render_with_nvenc, RawFrameReader};
use crate::logger;
use crate::model::{
    EncodeFailure, ItemStatus, PreviewFrame, QueueItemStart, RectF32, RectU32, WorkerEvent,
};
use crate::tracking::{
    build_smoothed_crop_path, detect_black_bars_bgr, CropGeometry, CropSmoother, FaceSelector,
    FrameObservation, ShotCutDetector,
};
use eframe::egui;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Sender;
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Runs a single queued video item (black-bar detect -> face analysis + live preview -> smoothing -> NVENC render).
/// Runs on a background thread so the UI remains completely responsive.
pub fn spawn_item_worker(
    job: QueueItemStart,
    tx: Sender<WorkerEvent>,
    cancel_flag: Arc<AtomicBool>,
    egui_ctx: egui::Context,
) -> std::thread::JoinHandle<()> {
    std::thread::spawn(move || {
        let send = |evt: WorkerEvent| {
            let _ = tx.send(evt);
            egui_ctx.request_repaint();
        };

        logger::info(&format!(
            "Worker started item={} file={:?} mode={:?} zoom={:.0}% out={:?}",
            job.id,
            job.input_path,
            job.settings.tracking_mode,
            job.settings.zoom_percent,
            job.settings.output_dimensions()
        ));

        let output_path = job.settings.output_path_for(&job.input_path);
        send(WorkerEvent::ItemStatus {
            id: job.id,
            status: ItemStatus::Analyzing,
            progress: 0.0,
            stage_text: "Probing video metadata...".to_string(),
            output_path: Some(output_path.clone()),
        });

        let meta = match job.meta.clone() {
            Some(m) => m,
            None => match probe_video(&job.input_path) {
                Ok(m) => {
                    send(WorkerEvent::ItemMeta {
                        id: job.id,
                        meta: m.clone(),
                    });
                    m
                }
                Err(err) => {
                    logger::error(&format!("Probe failed for {:?}: {err}", job.input_path));
                    send(WorkerEvent::ItemFailed(EncodeFailure {
                        item_id: job.id,
                        file_name: job.display_name.clone(),
                        cause: format!("Could not read video metadata: {err}"),
                        exit_code: None,
                        stderr_tail: err,
                        command_line: format!("ffprobe {:?}", job.input_path),
                    }));
                    send(WorkerEvent::QueueIdle);
                    return;
                }
            },
        };

        if cancel_flag.load(Ordering::Relaxed) {
            send(WorkerEvent::ItemCanceled { id: job.id });
            send(WorkerEvent::QueueIdle);
            return;
        }

        // Compute analysis decode resolution preserving aspect ratio (max side 640px for fast real-time YuNet).
        let (ana_w, ana_h) = compute_analysis_size(meta.width, meta.height, 640);
        let scale_to_src_x = meta.width as f32 / ana_w as f32;
        let scale_to_src_y = meta.height as f32 / ana_h as f32;

        // Pass 1: Sample early frames for robust letterbox/pillarbox black-bar detection.
        send(WorkerEvent::ItemStatus {
            id: job.id,
            status: ItemStatus::Analyzing,
            progress: 0.02,
            stage_text: "Detecting black bars...".to_string(),
            output_path: Some(output_path.clone()),
        });

        let active_src = match detect_active_picture_sampled(&job, &meta, ana_w, ana_h, &cancel_flag) {
            Ok(rect) => rect,
            Err(canceled) => {
                if canceled {
                    send(WorkerEvent::ItemCanceled { id: job.id });
                } else {
                    send(WorkerEvent::ItemFailed(EncodeFailure {
                        item_id: job.id,
                        file_name: job.display_name.clone(),
                        cause: "Failed while decoding frames for black-bar detection.".to_string(),
                        exit_code: None,
                        stderr_tail: "Check that ffmpeg.exe is on PATH and the input video is readable.".to_string(),
                        command_line: format!("ffmpeg -i {:?}", job.input_path),
                    }));
                }
                send(WorkerEvent::QueueIdle);
                return;
            }
        };

        if cancel_flag.load(Ordering::Relaxed) {
            send(WorkerEvent::ItemCanceled { id: job.id });
            send(WorkerEvent::QueueIdle);
            return;
        }

        let active_ana = RectU32 {
            x: ((active_src.x as f32 / scale_to_src_x).round() as u32).min(ana_w.saturating_sub(2)),
            y: ((active_src.y as f32 / scale_to_src_y).round() as u32).min(ana_h.saturating_sub(2)),
            w: ((active_src.w as f32 / scale_to_src_x).round() as u32)
                .clamp(2, ana_w),
            h: ((active_src.h as f32 / scale_to_src_y).round() as u32)
                .clamp(2, ana_h),
        };
        let active_ana = RectU32 {
            x: active_ana.x,
            y: active_ana.y,
            w: active_ana.w.min(ana_w.saturating_sub(active_ana.x)).max(2),
            h: active_ana.h.min(ana_h.saturating_sub(active_ana.y)).max(2),
        };

        logger::info(&format!(
            "Active picture for {}: source={}x{} -> active=({}, {}, {}x{})",
            job.display_name, meta.width, meta.height, active_src.x, active_src.y, active_src.w, active_src.h
        ));

        // Load embedded MIT-licensed YuNet detector.
        send(WorkerEvent::ItemStatus {
            id: job.id,
            status: ItemStatus::Analyzing,
            progress: 0.04,
            stage_text: "Loading embedded YuNet face detector...".to_string(),
            output_path: Some(output_path.clone()),
        });

        let mut detector = match YuNetDetector::load_embedded(0.50, 0.30) {
            Ok(d) => d,
            Err(err) => {
                logger::error(&format!("YuNet init failed: {err}"));
                send(WorkerEvent::ItemFailed(EncodeFailure {
                    item_id: job.id,
                    file_name: job.display_name.clone(),
                    cause: format!("Embedded YuNet face detector failed to initialize: {err}"),
                    exit_code: None,
                    stderr_tail: err,
                    command_line: "internal: tract-onnx YuNet".to_string(),
                }));
                send(WorkerEvent::QueueIdle);
                return;
            }
        };

        let (out_w, out_h) = job.settings.output_dimensions();
        let geom = CropGeometry::compute(
            active_src,
            out_w,
            out_h,
            job.settings.tracking_mode,
            job.settings.effective_zoom(),
        );

        // Pass 2: Stream all frames through FFmpeg rawvideo for analysis + live preview.
        let mut reader = match RawFrameReader::spawn(&job.input_path, ana_w, ana_h, None) {
            Ok(r) => r,
            Err(err) => {
                logger::error(&format!("Decoder spawn failed: {err}"));
                send(WorkerEvent::ItemFailed(EncodeFailure {
                    item_id: job.id,
                    file_name: job.display_name.clone(),
                    cause: format!("Could not start FFmpeg frame decoder: {err}"),
                    exit_code: None,
                    stderr_tail: err,
                    command_line: format!("ffmpeg -i {:?}", job.input_path),
                }));
                send(WorkerEvent::QueueIdle);
                return;
            }
        };

        let mut bgr_buf = vec![0u8; (ana_w * ana_h * 3) as usize];
        let mut shot_detector = ShotCutDetector::new();
        let mut face_selector = FaceSelector::new();
        let mut live_smoother = CropSmoother::from_settings(job.settings.smoothing, active_src);

        let est_total = meta.total_frames_est().max(1);
        let dt = (1.0 / meta.fps().max(1.0)) as f32;
        let mut observations: Vec<FrameObservation> = Vec::with_capacity(est_total as usize);
        let mut last_valid_pt: Option<(f32, f32)> = None;
        let mut last_preview_time = Instant::now() - Duration::from_secs(1);
        let mut frame_idx = 0u64;

        // Run YuNet on every frame for short clips, or reuse every 2nd frame for ultra-fast preview on high-fps clips.
        // We keep exact per-frame observations for smooth crop trajectories.
        let detect_stride = if meta.fps() > 45.0 { 2 } else { 1 };
        let mut last_det_box: Option<RectF32> = None;
        let mut last_det_pt: Option<(f32, f32)> = None;
        let mut last_det_lms: Option<[(f32, f32); 5]> = None;

        loop {
            if cancel_flag.load(Ordering::Relaxed) {
                reader.kill_and_wait();
                send(WorkerEvent::ItemCanceled { id: job.id });
                send(WorkerEvent::QueueIdle);
                return;
            }

            match reader.read_frame(&mut bgr_buf) {
                Ok(true) => {}
                Ok(false) => break,
                Err(err) => {
                    reader.kill_and_wait();
                    logger::error(&format!("Frame read error: {err}"));
                    send(WorkerEvent::ItemFailed(EncodeFailure {
                        item_id: job.id,
                        file_name: job.display_name.clone(),
                        cause: format!("FFmpeg frame reading failed: {err}"),
                        exit_code: None,
                        stderr_tail: err,
                        command_line: format!("ffmpeg -i {:?}", job.input_path),
                    }));
                    send(WorkerEvent::QueueIdle);
                    return;
                }
            }

            let is_cut = shot_detector.update_bgr(&bgr_buf, ana_w, ana_h, active_ana);
            if is_cut {
                face_selector.reset();
                live_smoother.reset();
                last_valid_pt = None;
                last_det_box = None;
                last_det_pt = None;
                last_det_lms = None;
            }

            let should_detect = is_cut || frame_idx % detect_stride == 0;
            let (face_box, track_pt, landmarks, face_found) = if should_detect {
                let raw_dets = detector.detect_bgr(&bgr_buf, ana_w, ana_h).unwrap_or_default();
                // Map detections back into source-frame pixel coordinates.
                let src_dets: Vec<_> = raw_dets
                    .into_iter()
                    .map(|mut d| {
                        d.bbox.x *= scale_to_src_x;
                        d.bbox.y *= scale_to_src_y;
                        d.bbox.w *= scale_to_src_x;
                        d.bbox.h *= scale_to_src_y;
                        for lm in &mut d.landmarks {
                            lm.0 *= scale_to_src_x;
                            lm.1 *= scale_to_src_y;
                        }
                        d
                    })
                    .collect();

                if let Some(chosen) = face_selector.select(&src_dets, active_src) {
                    let pt = chosen.track_point();
                    last_valid_pt = Some(pt);
                    last_det_box = Some(chosen.bbox);
                    last_det_pt = Some(pt);
                    last_det_lms = Some(chosen.landmarks);
                    (Some(chosen.bbox), Some(pt), Some(chosen.landmarks), true)
                } else {
                    last_det_box = None;
                    last_det_pt = None;
                    last_det_lms = None;
                    (None, None, None, false)
                }
            } else {
                (last_det_box, last_det_pt, last_det_lms, last_det_pt.is_some())
            };

            observations.push(FrameObservation {
                frame_index: frame_idx,
                shot_cut: is_cut,
                track_point: track_pt,
            });

            // Live smoothed crop preview.
            let target_origin = match last_valid_pt {
                Some((px, py)) => geom.target_origin(px, py),
                None => geom.center_origin(),
            };
            let (crop_x, crop_y) = if frame_idx == 0 || is_cut {
                live_smoother.snap(&geom, target_origin.0, target_origin.1)
            } else {
                live_smoother.update(&geom, target_origin.0, target_origin.1, dt)
            };

            frame_idx += 1;

            // Emit progress + throttled preview (~15 fps max) so the UI stays silky responsive.
            if last_preview_time.elapsed() >= Duration::from_millis(65) || frame_idx == 1 {
                let ana_frac = (frame_idx as f32 / est_total as f32).clamp(0.0, 1.0);
                // Analysis represents 0%..50% of per-item progress bar; NVENC render is 50%..100%.
                let overall_frac = 0.04 + ana_frac * 0.46;
                let stage_text = format!(
                    "Analyzing frame {} / {} ({})",
                    frame_idx,
                    est_total.max(frame_idx),
                    if face_found { "face locked" } else { "face lost" }
                );

                send(WorkerEvent::ItemStatus {
                    id: job.id,
                    status: ItemStatus::Analyzing,
                    progress: overall_frac,
                    stage_text: stage_text.clone(),
                    output_path: Some(output_path.clone()),
                });

                send(WorkerEvent::Preview(PreviewFrame {
                    width: ana_w,
                    height: ana_h,
                    rgba: bgr_to_rgba(&bgr_buf),
                    source_width: meta.width,
                    source_height: meta.height,
                    active_rect: active_src,
                    face_box,
                    track_point: track_pt,
                    landmarks,
                    crop_rect: RectF32 {
                        x: crop_x,
                        y: crop_y,
                        w: geom.crop_w as f32,
                        h: geom.crop_h as f32,
                    },
                    face_found,
                    shot_cut: is_cut,
                    stage_text,
                    frame_index: frame_idx,
                    total_frames: est_total.max(frame_idx),
                }));

                last_preview_time = Instant::now();
            }
        }

        let (decode_exit, decode_stderr) = reader.finish();

        if observations.is_empty() {
            send(WorkerEvent::ItemFailed(EncodeFailure {
                item_id: job.id,
                file_name: job.display_name.clone(),
                cause: "No video frames could be decoded from the input file.".to_string(),
                exit_code: decode_exit,
                stderr_tail: if decode_stderr.trim().is_empty() {
                    "FFmpeg produced no error output. Check that the file is a valid video supported by FFmpeg.".to_string()
                } else {
                    decode_stderr
                        .lines()
                        .rev()
                        .take(12)
                        .collect::<Vec<_>>()
                        .into_iter()
                        .rev()
                        .collect::<Vec<_>>()
                        .join("\n")
                },
                command_line: reader.command_line.clone(),
            }));
            send(WorkerEvent::QueueIdle);
            return;
        }

        // Pass 3: Offline gap interpolation within each shot + One Euro smoothing + deadzone + max pan speed.
        send(WorkerEvent::ItemStatus {
            id: job.id,
            status: ItemStatus::Analyzing,
            progress: 0.50,
            stage_text: "Smoothing track path...".to_string(),
            output_path: Some(output_path.clone()),
        });

        let crop_path = build_smoothed_crop_path(&observations, &geom, job.settings.smoothing, meta.fps());

        if cancel_flag.load(Ordering::Relaxed) {
            send(WorkerEvent::ItemCanceled { id: job.id });
            send(WorkerEvent::QueueIdle);
            return;
        }

        // Pass 4: NVENC-only render (NO CPU fallback).
        send(WorkerEvent::ItemStatus {
            id: job.id,
            status: ItemStatus::Rendering,
            progress: 0.50,
            stage_text: "Starting NVENC encoder (h264_nvenc, preset p6)...".to_string(),
            output_path: Some(output_path.clone()),
        });

        let render_result = render_with_nvenc(
            job.id,
            &job.display_name,
            &job.input_path,
            &output_path,
            &meta,
            &geom,
            &crop_path,
            job.settings.quality,
            job.settings.keep_audio,
            &cancel_flag,
            |frac, stage| {
                send(WorkerEvent::ItemStatus {
                    id: job.id,
                    status: ItemStatus::Rendering,
                    progress: 0.50 + frac * 0.50,
                    stage_text: stage.to_string(),
                    output_path: Some(output_path.clone()),
                });
            },
        );

        match render_result {
            Ok(()) => {
                logger::info(&format!(
                    "Finished item={} -> {:?}",
                    job.id, output_path
                ));
                send(WorkerEvent::ItemDone {
                    id: job.id,
                    output_path,
                });
            }
            Err(failure) => {
                if cancel_flag.load(Ordering::Relaxed) {
                    logger::info(&format!("Canceled item={}", job.id));
                    send(WorkerEvent::ItemCanceled { id: job.id });
                } else {
                    logger::error(&format!(
                        "NVENC render failed item={}: {} (exit={:?})",
                        job.id, failure.cause, failure.exit_code
                    ));
                    send(WorkerEvent::ItemFailed(failure));
                }
            }
        }

        send(WorkerEvent::QueueIdle);
    })
}

/// Samples up to 24 frames (skipping initial fade-in if duration allows) to detect black bars.
fn detect_active_picture_sampled(
    job: &QueueItemStart,
    meta: &crate::model::VideoMeta,
    ana_w: u32,
    ana_h: u32,
    cancel_flag: &Arc<AtomicBool>,
) -> Result<RectU32, bool> {
    let sample_limit = 60u64;
    let mut reader = RawFrameReader::spawn(&job.input_path, ana_w, ana_h, Some(sample_limit))
        .map_err(|_| false)?;

    let frame_len = (ana_w * ana_h * 3) as usize;
    let mut samples: Vec<Vec<u8>> = Vec::with_capacity(20);
    let mut temp = vec![0u8; frame_len];
    let mut idx = 0u64;

    while samples.len() < 20 {
        if cancel_flag.load(Ordering::Relaxed) {
            reader.kill_and_wait();
            return Err(true);
        }
        match reader.read_frame(&mut temp) {
            Ok(true) => {
                // Take every 3rd frame to span further across the opening seconds.
                if idx % 3 == 0 {
                    samples.push(temp.clone());
                }
                idx += 1;
            }
            Ok(false) => break,
            Err(_) => break,
        }
    }
    reader.kill_and_wait();

    if samples.is_empty() {
        return Ok(RectU32 {
            x: 0,
            y: 0,
            w: (meta.width / 2) * 2,
            h: (meta.height / 2) * 2,
        });
    }

    let refs: Vec<&[u8]> = samples.iter().map(|v| v.as_slice()).collect();
    let ana_active = detect_black_bars_bgr(&refs, ana_w, ana_h);

    let sx = meta.width as f32 / ana_w as f32;
    let sy = meta.height as f32 / ana_h as f32;

    // Convert back inward and even-align so zero black-bar edge leaks into source crop.
    let x = (((ana_active.x as f32 * sx).ceil() as u32 + 1) / 2) * 2;
    let y = (((ana_active.y as f32 * sy).ceil() as u32 + 1) / 2) * 2;
    let right = (((ana_active.x + ana_active.w) as f32 * sx).floor() as u32 / 2) * 2;
    let bottom = (((ana_active.y + ana_active.h) as f32 * sy).floor() as u32 / 2) * 2;

    let full_w = (meta.width / 2) * 2;
    let full_h = (meta.height / 2) * 2;

    if right <= x + 64 || bottom <= y + 64 {
        return Ok(RectU32 {
            x: 0,
            y: 0,
            w: full_w,
            h: full_h,
        });
    }

    // If detected trim is negligible (<10px on source), keep full frame untouched.
    let final_x = if x < 10 { 0 } else { x };
    let final_y = if y < 10 { 0 } else { y };
    let final_right = if full_w.saturating_sub(right) < 10 {
        full_w
    } else {
        right.min(full_w)
    };
    let final_bottom = if full_h.saturating_sub(bottom) < 10 {
        full_h
    } else {
        bottom.min(full_h)
    };

    Ok(RectU32 {
        x: final_x,
        y: final_y,
        w: final_right.saturating_sub(final_x).max(2),
        h: final_bottom.saturating_sub(final_y).max(2),
    })
}

fn compute_analysis_size(src_w: u32, src_h: u32, max_side: u32) -> (u32, u32) {
    let sw = src_w.max(2) as f32;
    let sh = src_h.max(2) as f32;
    let scale = (max_side as f32 / sw.max(sh)).min(1.0);
    let w = (((sw * scale).round() as u32).max(64) / 2) * 2;
    let h = (((sh * scale).round() as u32).max(64) / 2) * 2;
    (w, h)
}

fn bgr_to_rgba(bgr: &[u8]) -> Vec<u8> {
    let pixels = bgr.len() / 3;
    let mut rgba = Vec::with_capacity(pixels * 4);
    for chunk in bgr.chunks_exact(3) {
        rgba.push(chunk[2]); // R
        rgba.push(chunk[1]); // G
        rgba.push(chunk[0]); // B
        rgba.push(255); // A
    }
    rgba
}
