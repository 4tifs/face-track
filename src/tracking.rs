use crate::model::{clamp_even, FaceDetection, RectF32, RectU32, TrackingMode};

/// Computes the active picture rectangle by detecting solid black letterbox / pillarbox bars
/// across a set of sampled BGR24 frames (all having dimensions `frame_w x frame_h`).
///
/// Conservative thresholds ensure dark movie scenes are preserved while genuine bars are removed.
pub fn detect_black_bars_bgr(frames: &[&[u8]], frame_w: u32, frame_h: u32) -> RectU32 {
    let full = RectU32 {
        x: 0,
        y: 0,
        w: clamp_even(frame_w, 2, frame_w.max(2)),
        h: clamp_even(frame_h, 2, frame_h.max(2)),
    };
    if frames.is_empty() || frame_w < 64 || frame_h < 64 {
        return full;
    }

    let w = frame_w as usize;
    let h = frame_h as usize;
    let expected_len = w * h * 3;
    let valid_frames: Vec<&[u8]> = frames
        .iter()
        .copied()
        .filter(|f| f.len() >= expected_len)
        .collect();
    if valid_frames.is_empty() {
        return full;
    }

    // Track the brightest pixel seen per row and per column across all sampled frames.
    // A genuine letterbox/pillarbox row stays nearly black across every sampled frame.
    let mut row_max = vec![0u8; h];
    let mut col_max = vec![0u8; w];
    let mut row_sum = vec![0u64; h];
    let mut col_sum = vec![0u64; w];

    // Subsample step inside rows/cols for speed while catching small bright subtitles/details.
    let sx = (w / 160).max(1);
    let sy = (h / 90).max(1);
    let mut row_counts = vec![0u64; h];
    let mut col_counts = vec![0u64; w];

    for frame in &valid_frames {
        for y in 0..h {
            let row_off = y * w * 3;
            let mut x = 0;
            while x < w {
                let idx = row_off + x * 3;
                let b = frame[idx] as u32;
                let g = frame[idx + 1] as u32;
                let r = frame[idx + 2] as u32;
                // Integer BT.601 luma
                let y_luma = ((299 * r + 587 * g + 114 * b) / 1000) as u8;
                if y_luma > row_max[y] {
                    row_max[y] = y_luma;
                }
                row_sum[y] += y_luma as u64;
                row_counts[y] += 1;
                x += sx;
            }
        }

        for x in 0..w {
            let mut y = 0;
            while y < h {
                let idx = (y * w + x) * 3;
                let b = frame[idx] as u32;
                let g = frame[idx + 1] as u32;
                let r = frame[idx + 2] as u32;
                let y_luma = ((299 * r + 587 * g + 114 * b) / 1000) as u8;
                if y_luma > col_max[x] {
                    col_max[x] = y_luma;
                }
                col_sum[x] += y_luma as u64;
                col_counts[x] += 1;
                y += sy;
            }
        }
    }

    let is_bar_row = |y: usize| -> bool {
        let count = row_counts[y].max(1) as f32;
        let mean = row_sum[y] as f32 / count;
        mean <= 14.0 && row_max[y] <= 28
    };

    let is_bar_col = |x: usize| -> bool {
        let count = col_counts[x].max(1) as f32;
        let mean = col_sum[x] as f32 / count;
        mean <= 14.0 && col_max[x] <= 28
    };

    let max_crop_y = (h * 35) / 100;
    let max_crop_x = (w * 35) / 100;

    let mut top = 0usize;
    while top < max_crop_y && is_bar_row(top) {
        top += 1;
    }
    let mut bottom = h;
    while h - bottom < max_crop_y && bottom > top + 32 && is_bar_row(bottom - 1) {
        bottom -= 1;
    }

    let mut left = 0usize;
    while left < max_crop_x && is_bar_col(left) {
        left += 1;
    }
    let mut right = w;
    while w - right < max_crop_x && right > left + 32 && is_bar_col(right - 1) {
        right -= 1;
    }

    // Ignore tiny 1-4px edge noise so we don't needlessly trim non-letterboxed footage.
    if top < 8 {
        top = 0;
    }
    if h - bottom < 8 {
        bottom = h;
    }
    if left < 8 {
        left = 0;
    }
    if w - right < 8 {
        right = w;
    }

    // Safety check: active picture must remain at least 40% of source dimensions.
    if bottom - top < (h * 4) / 10 || right - left < (w * 4) / 10 {
        return full;
    }

    // Add 2px inward margin if a bar was actually detected to kill ringing/compression fringe.
    if top > 0 && bottom - top > 16 {
        top += 2;
    }
    if bottom < h && bottom - top > 16 {
        bottom -= 2;
    }
    if left > 0 && right - left > 16 {
        left += 2;
    }
    if right < w && right - left > 16 {
        right -= 2;
    }

    // Even-align coordinates (inward so no black fringe leaks back in).
    let x = ((left as u32 + 1) / 2) * 2;
    let y = ((top as u32 + 1) / 2) * 2;
    let right_even = (right as u32 / 2) * 2;
    let bottom_even = (bottom as u32 / 2) * 2;

    if right_even <= x + 32 || bottom_even <= y + 32 {
        return full;
    }

    RectU32 {
        x,
        y,
        w: right_even - x,
        h: bottom_even - y,
    }
}

/// Fast shot-cut detector comparing normalized luma histograms and mean absolute difference
/// on a downsampled thumbnail of the active picture.
pub struct ShotCutDetector {
    prev_hist: Option<[f32; 32]>,
    prev_thumb: Option<Vec<u8>>,
}

impl ShotCutDetector {
    pub fn new() -> Self {
        Self {
            prev_hist: None,
            prev_thumb: None,
        }
    }

    /// Returns true if the current frame appears to start a new shot.
    pub fn update_bgr(&mut self, bgr: &[u8], w: u32, h: u32, active: RectU32) -> bool {
        let thumb_w = 32usize;
        let thumb_h = 18usize;
        let mut hist = [0f32; 32];
        let mut thumb = Vec::with_capacity(thumb_w * thumb_h);

        let fw = w as usize;
        if bgr.len() < fw * (h as usize) * 3 || active.w < 4 || active.h < 4 {
            return false;
        }

        for ty in 0..thumb_h {
            let sy = active.y as usize + (ty * active.h as usize) / thumb_h;
            for tx in 0..thumb_w {
                let sx = active.x as usize + (tx * active.w as usize) / thumb_w;
                let idx = (sy * fw + sx) * 3;
                let b = bgr[idx] as u32;
                let g = bgr[idx + 1] as u32;
                let r = bgr[idx + 2] as u32;
                let luma = ((299 * r + 587 * g + 114 * b) / 1000) as u8;
                thumb.push(luma);
                hist[(luma as usize) / 8] += 1.0;
            }
        }

        let total = (thumb_w * thumb_h) as f32;
        for bin in &mut hist {
            *bin /= total;
        }

        let is_cut = match (&self.prev_hist, &self.prev_thumb) {
            (Some(ph), Some(pt)) => {
                // Histogram L1 distance in [0, 2]
                let hist_diff: f32 = hist
                    .iter()
                    .zip(ph.iter())
                    .map(|(a, b)| (a - b).abs())
                    .sum();
                // Mean absolute pixel difference normalized to [0, 1]
                let mad: f32 = thumb
                    .iter()
                    .zip(pt.iter())
                    .map(|(a, b)| (*a as f32 - *b as f32).abs())
                    .sum::<f32>()
                    / (total * 255.0);

                hist_diff > 0.65 && mad > 0.16 || hist_diff > 0.95 || mad > 0.34
            }
            _ => false,
        };

        self.prev_hist = Some(hist);
        self.prev_thumb = Some(thumb);
        is_cut
    }
}

/// Selects the main face (largest, most frontal, confident) with continuity bias toward the
/// previous tracked face so tracking does not jump between people mid-shot.
pub struct FaceSelector {
    last_point: Option<(f32, f32)>,
    last_box: Option<RectF32>,
    lost_frames: u32,
}

impl FaceSelector {
    pub fn new() -> Self {
        Self {
            last_point: None,
            last_box: None,
            lost_frames: 0,
        }
    }

    pub fn reset(&mut self) {
        self.last_point = None;
        self.last_box = None;
        self.lost_frames = 0;
    }

    pub fn select<'a>(
        &mut self,
        detections: &'a [FaceDetection],
        active: RectU32,
    ) -> Option<&'a FaceDetection> {
        if detections.is_empty() {
            self.lost_frames = self.lost_frames.saturating_add(1);
            return None;
        }

        let active_area = (active.w as f32 * active.h as f32).max(1.0);
        let active_diag = ((active.w as f32).powi(2) + (active.h as f32).powi(2))
            .sqrt()
            .max(1.0);

        let mut best_idx = None;
        let mut best_score = f32::NEG_INFINITY;

        for (i, det) in detections.iter().enumerate() {
            let (tx, ty) = det.track_point();
            // Reject detections clearly outside the active picture area.
            if tx < active.x as f32
                || tx > (active.x + active.w) as f32
                || ty < active.y as f32
                || ty > (active.y + active.h) as f32
            {
                continue;
            }

            let area_norm = ((det.bbox.w * det.bbox.h) / active_area).sqrt().clamp(0.0, 1.0);
            let frontality = det.frontality();
            let base = area_norm * 2.2 + frontality * 0.8 + det.score * 0.6;

            let continuity = if let (Some((lx, ly)), Some(lb)) = (self.last_point, self.last_box) {
                let dist = ((tx - lx).powi(2) + (ty - ly).powi(2)).sqrt() / active_diag;
                let prox = (1.0 - dist * 3.0).clamp(0.0, 1.0);
                let iou = rect_iou(det.bbox, lb);
                let fade = (1.0 - self.lost_frames as f32 / 45.0).clamp(0.25, 1.0);
                fade * (prox * 1.1 + iou * 1.4)
            } else {
                // Slight center preference on fresh shot acquisition.
                let cx = active.x as f32 + active.w as f32 * 0.5;
                let cy = active.y as f32 + active.h as f32 * 0.5;
                let dist = ((tx - cx).powi(2) + (ty - cy).powi(2)).sqrt() / active_diag;
                (1.0 - dist).clamp(0.0, 1.0) * 0.35
            };

            let total = base + continuity;
            if total > best_score {
                best_score = total;
                best_idx = Some(i);
            }
        }

        if let Some(idx) = best_idx {
            let det = &detections[idx];
            self.last_point = Some(det.track_point());
            self.last_box = Some(det.bbox);
            self.lost_frames = 0;
            Some(det)
        } else {
            self.lost_frames = self.lost_frames.saturating_add(1);
            None
        }
    }
}

pub fn rect_iou(a: RectF32, b: RectF32) -> f32 {
    let ax2 = a.x + a.w;
    let ay2 = a.y + a.h;
    let bx2 = b.x + b.w;
    let by2 = b.y + b.h;
    let ix1 = a.x.max(b.x);
    let iy1 = a.y.max(b.y);
    let ix2 = ax2.min(bx2);
    let iy2 = ay2.min(by2);
    let iw = (ix2 - ix1).max(0.0);
    let ih = (iy2 - iy1).max(0.0);
    let inter = iw * ih;
    let union = (a.w * a.h + b.w * b.h - inter).max(1e-5);
    (inter / union).clamp(0.0, 1.0)
}

/// Crop geometry inside the active picture rectangle, guaranteeing no stretching.
#[derive(Debug, Clone, Copy)]
pub struct CropGeometry {
    pub active: RectU32,
    pub crop_w: u32,
    pub crop_h: u32,
    pub out_w: u32,
    pub out_h: u32,
    /// When true, active picture is narrower than output aspect, so render must fit inside and pad.
    pub fit_and_pad: bool,
    pub mode: TrackingMode,
}

impl CropGeometry {
    pub fn compute(
        active: RectU32,
        out_w: u32,
        out_h: u32,
        mode: TrackingMode,
        zoom: f32,
    ) -> Self {
        let aw = active.w.max(2);
        let ah = active.h.max(2);
        let active_aspect = aw as f64 / ah as f64;
        let out_aspect = out_w.max(2) as f64 / out_h.max(2) as f64;
        let eff_zoom = if mode.allows_zoom() {
            zoom.clamp(1.0, 2.0) as f64
        } else {
            1.0
        };

        if active_aspect < out_aspect - 0.002 {
            // Source is narrower than the output aspect: fit inside and pad, never stretch.
            let crop_w = clamp_even((aw as f64 / eff_zoom).round() as u32, 2, aw);
            let crop_h = clamp_even((ah as f64 / eff_zoom).round() as u32, 2, ah);
            Self {
                active,
                crop_w,
                crop_h,
                out_w,
                out_h,
                fit_and_pad: true,
                mode,
            }
        } else {
            // Source is at least as wide as output aspect: fill output cleanly with exact aspect.
            let base_h = ah as f64;
            let base_w = (base_h * out_aspect).min(aw as f64);
            let crop_h = clamp_even((base_h / eff_zoom).round() as u32, 2, ah);
            let crop_w = clamp_even((base_w / eff_zoom).round() as u32, 2, aw);
            Self {
                active,
                crop_w,
                crop_h,
                out_w,
                out_h,
                fit_and_pad: false,
                mode,
            }
        }
    }

    /// Computes a clamped top-left crop position that centers the enabled axes on `(fx, fy)`.
    pub fn target_origin(&self, fx: f32, fy: f32) -> (f32, f32) {
        let min_x = self.active.x as f32;
        let max_x = (self.active.x + self.active.w.saturating_sub(self.crop_w)) as f32;
        let min_y = self.active.y as f32;
        let max_y = (self.active.y + self.active.h.saturating_sub(self.crop_h)) as f32;

        let center_x = self.active.x as f32 + (self.active.w as f32 - self.crop_w as f32) * 0.5;
        let center_y = self.active.y as f32 + (self.active.h as f32 - self.crop_h as f32) * 0.5;

        let x = match self.mode {
            TrackingMode::XOnly | TrackingMode::XY => {
                (fx - self.crop_w as f32 * 0.5).clamp(min_x, max_x)
            }
            TrackingMode::YOnly => center_x.clamp(min_x, max_x),
        };

        let y = match self.mode {
            TrackingMode::YOnly | TrackingMode::XY => {
                (fy - self.crop_h as f32 * 0.5).clamp(min_y, max_y)
            }
            TrackingMode::XOnly => {
                if self.fit_and_pad {
                    center_y.clamp(min_y, max_y)
                } else {
                    min_y
                }
            }
        };

        (x, y)
    }

    pub fn center_origin(&self) -> (f32, f32) {
        let cx = self.active.x as f32 + self.active.w as f32 * 0.5;
        let cy = self.active.y as f32 + self.active.h as f32 * 0.5;
        self.target_origin(cx, cy)
    }

    pub fn clamp_origin(&self, x: f32, y: f32) -> (f32, f32) {
        let min_x = self.active.x as f32;
        let max_x = (self.active.x + self.active.w.saturating_sub(self.crop_w)) as f32;
        let min_y = self.active.y as f32;
        let max_y = (self.active.y + self.active.h.saturating_sub(self.crop_h)) as f32;
        let center_x = self.active.x as f32 + (self.active.w as f32 - self.crop_w as f32) * 0.5;

        let cx = match self.mode {
            TrackingMode::XOnly | TrackingMode::XY => x.clamp(min_x, max_x),
            TrackingMode::YOnly => center_x.clamp(min_x, max_x),
        };
        let cy = match self.mode {
            TrackingMode::YOnly | TrackingMode::XY => y.clamp(min_y, max_y),
            TrackingMode::XOnly => min_y,
        };
        (cx, cy)
    }
}

/// 1D One Euro filter (Casiez et al., CHI 2012) for low-jitter, low-lag tracking.
#[derive(Debug, Clone)]
pub struct OneEuroFilter {
    min_cutoff: f32,
    beta: f32,
    d_cutoff: f32,
    x_prev: Option<f32>,
    dx_prev: f32,
}

impl OneEuroFilter {
    pub fn new(min_cutoff: f32, beta: f32, d_cutoff: f32) -> Self {
        Self {
            min_cutoff: min_cutoff.max(0.05),
            beta: beta.max(0.0),
            d_cutoff: d_cutoff.max(0.05),
            x_prev: None,
            dx_prev: 0.0,
        }
    }

    pub fn reset(&mut self) {
        self.x_prev = None;
        self.dx_prev = 0.0;
    }

    fn alpha(cutoff: f32, dt: f32) -> f32 {
        let tau = 1.0 / (2.0 * std::f32::consts::PI * cutoff.max(1e-4));
        1.0 / (1.0 + tau / dt.max(1e-4))
    }

    pub fn filter(&mut self, value: f32, dt: f32) -> f32 {
        let Some(prev) = self.x_prev else {
            self.x_prev = Some(value);
            self.dx_prev = 0.0;
            return value;
        };

        let dt = dt.max(1e-4);
        let dx = (value - prev) / dt;
        let a_d = Self::alpha(self.d_cutoff, dt);
        let dx_hat = a_d * dx + (1.0 - a_d) * self.dx_prev;

        let cutoff = self.min_cutoff + self.beta * dx_hat.abs();
        let a = Self::alpha(cutoff, dt);
        let x_hat = a * value + (1.0 - a) * prev;

        self.x_prev = Some(x_hat);
        self.dx_prev = dx_hat;
        x_hat
    }
}

/// Combined smoother: One Euro filter + deadzone + max pan speed + axis locking + active clamping.
pub struct CropSmoother {
    fx: OneEuroFilter,
    fy: OneEuroFilter,
    deadzone_px: f32,
    max_speed_px_s: f32,
    current: Option<(f32, f32)>,
}

impl CropSmoother {
    /// Builds smoothing parameters from UI `smoothing` in `0.0..=1.0` and active picture size.
    pub fn from_settings(smoothing: f32, active: RectU32) -> Self {
        let s = smoothing.clamp(0.0, 1.0);
        // More smoothing => lower min_cutoff, lower beta, slightly larger deadzone, calmer max speed.
        let min_cutoff = 2.8 - s * 2.35; // 2.8 Hz (snappy) -> 0.45 Hz (cinematic)
        let beta = 0.035 - s * 0.029; // 0.035 -> 0.006
        let ref_dim = active.w.max(active.h) as f32;
        let deadzone_px = ref_dim * (0.002 + s * 0.008); // ~2px..10px at 1080p
        let max_speed_px_s = ref_dim * (1.2 - s * 0.78); // 1.2x/s -> 0.42x/s

        Self {
            fx: OneEuroFilter::new(min_cutoff, beta, 1.0),
            fy: OneEuroFilter::new(min_cutoff, beta, 1.0),
            deadzone_px,
            max_speed_px_s,
            current: None,
        }
    }

    pub fn reset(&mut self) {
        self.fx.reset();
        self.fy.reset();
        self.current = None;
    }

    /// Snaps immediately (used on first frame or shot cut).
    pub fn snap(&mut self, geom: &CropGeometry, raw_x: f32, raw_y: f32) -> (f32, f32) {
        let (tx, ty) = geom.clamp_origin(raw_x, raw_y);
        self.fx.reset();
        self.fy.reset();
        let _ = self.fx.filter(tx, 1.0 / 30.0);
        let _ = self.fy.filter(ty, 1.0 / 30.0);
        self.current = Some((tx, ty));
        (tx, ty)
    }

    pub fn update(
        &mut self,
        geom: &CropGeometry,
        target_x: f32,
        target_y: f32,
        dt: f32,
    ) -> (f32, f32) {
        let (tx, ty) = geom.clamp_origin(target_x, target_y);
        let Some((cur_x, cur_y)) = self.current else {
            return self.snap(geom, tx, ty);
        };

        let dt = dt.max(1e-4);
        let max_step = self.max_speed_px_s * dt;

        let next_x = match geom.mode {
            TrackingMode::XOnly | TrackingMode::XY => {
                let effective = if (tx - cur_x).abs() < self.deadzone_px {
                    cur_x
                } else {
                    tx
                };
                let filtered = self.fx.filter(effective, dt);
                let delta = (filtered - cur_x).clamp(-max_step, max_step);
                cur_x + delta
            }
            TrackingMode::YOnly => tx,
        };

        let next_y = match geom.mode {
            TrackingMode::YOnly | TrackingMode::XY => {
                let effective = if (ty - cur_y).abs() < self.deadzone_px {
                    cur_y
                } else {
                    ty
                };
                let filtered = self.fy.filter(effective, dt);
                let delta = (filtered - cur_y).clamp(-max_step, max_step);
                cur_y + delta
            }
            TrackingMode::XOnly => ty,
        };

        let clamped = geom.clamp_origin(next_x, next_y);
        self.current = Some(clamped);
        clamped
    }
}

#[derive(Debug, Clone, Copy)]
pub struct FrameObservation {
    #[allow(dead_code)]
    pub frame_index: u64,
    pub shot_cut: bool,
    pub track_point: Option<(f32, f32)>,
}

/// Offline second pass: interpolates lost gaps within each shot (holds at shot boundaries),
/// then applies One Euro + deadzone + max pan speed + active-picture clamping.
pub fn build_smoothed_crop_path(
    observations: &[FrameObservation],
    geom: &CropGeometry,
    smoothing: f32,
    fps: f64,
) -> Vec<(u32, u32)> {
    if observations.is_empty() {
        return Vec::new();
    }

    let n = observations.len();
    let mut filled_targets: Vec<(f32, f32)> = vec![geom.center_origin(); n];

    // Partition by shot cuts so we never interpolate across hard cuts.
    let mut seg_start = 0usize;
    while seg_start < n {
        let mut seg_end = seg_start + 1;
        while seg_end < n && !observations[seg_end].shot_cut {
            seg_end += 1;
        }

        let valid_indices: Vec<usize> = (seg_start..seg_end)
            .filter(|&i| observations[i].track_point.is_some())
            .collect();

        if let Some(&first_valid) = valid_indices.first() {
            // Backfill leading lost frames in the shot with the first detected face.
            let first_pt = observations[first_valid].track_point.unwrap();
            let first_origin = geom.target_origin(first_pt.0, first_pt.1);
            for slot in &mut filled_targets[seg_start..first_valid] {
                *slot = first_origin;
            }

            // Linearly interpolate between consecutive valid detections inside this shot.
            for pair in valid_indices.windows(2) {
                let a = pair[0];
                let b = pair[1];
                let pa = observations[a].track_point.unwrap();
                let pb = observations[b].track_point.unwrap();
                let oa = geom.target_origin(pa.0, pa.1);
                let ob = geom.target_origin(pb.0, pb.1);
                let span = (b - a) as f32;
                for i in a..=b {
                    let t = (i - a) as f32 / span;
                    filled_targets[i] = (oa.0 + (ob.0 - oa.0) * t, oa.1 + (ob.1 - oa.1) * t);
                }
            }

            // Hold trailing lost frames at the last valid position.
            let last_valid = *valid_indices.last().unwrap();
            let last_pt = observations[last_valid].track_point.unwrap();
            let last_origin = geom.target_origin(last_pt.0, last_pt.1);
            for slot in &mut filled_targets[last_valid..seg_end] {
                *slot = last_origin;
            }
        }
        // If no face at all in this shot, filled_targets keeps center_origin().

        seg_start = seg_end;
    }

    let dt = (1.0 / fps.max(1.0)) as f32;
    let mut smoother = CropSmoother::from_settings(smoothing, geom.active);
    let mut out = Vec::with_capacity(n);

    for (i, obs) in observations.iter().enumerate() {
        let (tx, ty) = filled_targets[i];
        let (sx, sy) = if i == 0 || obs.shot_cut {
            smoother.snap(geom, tx, ty)
        } else {
            smoother.update(geom, tx, ty, dt)
        };

        let max_x = geom.active.x + geom.active.w.saturating_sub(geom.crop_w);
        let max_y = geom.active.y + geom.active.h.saturating_sub(geom.crop_h);
        let ix = (sx.round() as i64).clamp(geom.active.x as i64, max_x as i64) as u32;
        let iy = (sy.round() as i64).clamp(geom.active.y as i64, max_y as i64) as u32;
        out.push((ix, iy));
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn black_bars_letterbox_detected() {
        let w = 160u32;
        let h = 120u32;
        let mut frame = vec![0u8; (w * h * 3) as usize];
        // Fill rows 20..100 with bright scene.
        for y in 20..100 {
            for x in 0..w {
                let idx = ((y * w + x) * 3) as usize;
                frame[idx] = 120;
                frame[idx + 1] = 150;
                frame[idx + 2] = 180;
            }
        }
        let rect = detect_black_bars_bgr(&[&frame], w, h);
        assert!(rect.y >= 20 && rect.y <= 24, "top bar mismatch: {:?}", rect);
        assert!(rect.y + rect.h >= 96 && rect.y + rect.h <= 100, "bottom bar mismatch: {:?}", rect);
        assert_eq!(rect.x, 0);
        assert_eq!(rect.w, w);
        assert_eq!(rect.w % 2, 0);
        assert_eq!(rect.h % 2, 0);
    }

    #[test]
    fn black_bars_none_on_full_frame() {
        let w = 160u32;
        let h = 90u32;
        let frame = vec![100u8; (w * h * 3) as usize];
        let rect = detect_black_bars_bgr(&[&frame], w, h);
        assert_eq!(rect, RectU32 { x: 0, y: 0, w, h });
    }

    #[test]
    fn x_only_locks_full_height_and_y() {
        let active = RectU32 { x: 0, y: 140, w: 1920, h: 800 };
        let geom = CropGeometry::compute(active, 1080, 1920, TrackingMode::XOnly, 1.5);
        assert!(!geom.fit_and_pad);
        assert_eq!(geom.crop_h, 800);
        assert_eq!(geom.crop_w, 450); // 800 * 9/16 = 450
        let (x, y) = geom.target_origin(1200.0, 200.0);
        assert_eq!(y, 140.0);
        assert!((x - 975.0).abs() < 1.0);
    }

    #[test]
    fn narrow_source_fits_and_pads_without_stretch() {
        let active = RectU32 { x: 0, y: 0, w: 1080, h: 1920 };
        let geom = CropGeometry::compute(active, 1920, 1080, TrackingMode::XOnly, 1.0);
        assert!(geom.fit_and_pad);
        assert_eq!(geom.crop_w, 1080);
        assert_eq!(geom.crop_h, 1920);
    }

    #[test]
    fn y_only_locks_x_and_uses_zoom_headroom() {
        let active = RectU32 { x: 0, y: 0, w: 1920, h: 1080 };
        let geom = CropGeometry::compute(active, 1080, 1920, TrackingMode::YOnly, 1.25);
        assert!(!geom.fit_and_pad);
        assert!(geom.crop_h < 1080);
        let (x1, y1) = geom.target_origin(100.0, 100.0);
        let (x2, y2) = geom.target_origin(1800.0, 950.0);
        assert_eq!(x1, x2, "YOnly must keep X fixed");
        assert!(y2 > y1, "YOnly must move Y toward face");
    }

    #[test]
    fn gap_interpolation_resets_at_shot_cut() {
        let active = RectU32 { x: 0, y: 0, w: 1920, h: 1080 };
        let geom = CropGeometry::compute(active, 1080, 1920, TrackingMode::XOnly, 1.0);
        let obs = vec![
            FrameObservation { frame_index: 0, shot_cut: false, track_point: Some((400.0, 540.0)) },
            FrameObservation { frame_index: 1, shot_cut: false, track_point: None },
            FrameObservation { frame_index: 2, shot_cut: false, track_point: Some((600.0, 540.0)) },
            FrameObservation { frame_index: 3, shot_cut: true,  track_point: Some((1500.0, 540.0)) },
        ];
        let path = build_smoothed_crop_path(&obs, &geom, 0.6, 30.0);
        assert_eq!(path.len(), 4);
        // Hard cut should snap immediately to near (1500 - crop_w/2).
        let expected = (1500.0 - geom.crop_w as f32 * 0.5) as i32;
        assert!((path[3].0 as i32 - expected).abs() <= 2);
        // Frame 1 should be between frame 0 and frame 2.
        assert!(path[1].0 >= path[0].0 && path[1].0 <= path[2].0);
    }

    #[test]
    fn track_point_blends_eyes_and_nose() {
        let det = FaceDetection {
            bbox: RectF32 { x: 100.0, y: 100.0, w: 100.0, h: 120.0 },
            score: 0.9,
            landmarks: [
                (130.0, 140.0), // right eye
                (170.0, 140.0), // left eye
                (150.0, 160.0), // nose
                (135.0, 185.0),
                (165.0, 185.0),
            ],
        };
        let (tx, ty) = det.track_point();
        assert!((tx - 150.0).abs() < 0.01);
        assert!((ty - 147.0).abs() < 0.01); // 0.65*140 + 0.35*160 = 147
        assert!(det.frontality() > 0.95);
    }
}
