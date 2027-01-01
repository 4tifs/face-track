use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::{SystemTime, UNIX_EPOCH};

struct LogState {
    path: PathBuf,
    file: Option<File>,
}

static LOGGER: OnceLock<Mutex<LogState>> = OnceLock::new();

fn format_timestamp() -> String {
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    let total_secs = now.as_secs();
    let millis = now.subsec_millis();

    let days = total_secs / 86_400;
    let sod = total_secs % 86_400;
    let hour = sod / 3600;
    let min = (sod % 3600) / 60;
    let sec = sod % 60;

    // Civil date conversion (Howard Hinnant's algorithm)
    let z = days as i64 + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };

    format!("{y:04}-{m:02}-{d:02} {hour:02}:{min:02}:{sec:02}.{millis:03}Z")
}

fn open_log_file(path: &Path) -> Option<File> {
    OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .ok()
}

/// Initializes `face-track.log` next to the executable, falling back to the OS temp directory.
pub fn init_logger() -> PathBuf {
    let preferred = std::env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(|dir| dir.join("face-track.log")));

    let fallback = std::env::temp_dir().join("face-track.log");

    let (chosen_path, file) = if let Some(p) = preferred {
        if let Some(f) = open_log_file(&p) {
            (p, Some(f))
        } else {
            let f = open_log_file(&fallback);
            (fallback, f)
        }
    } else {
        let f = open_log_file(&fallback);
        (fallback, f)
    };

    let state = LOGGER.get_or_init(|| {
        Mutex::new(LogState {
            path: chosen_path.clone(),
            file,
        })
    });

    let path = state
        .lock()
        .map(|s| s.path.clone())
        .unwrap_or(chosen_path);

    log_line("INFO", "=== Face Track starting ===");
    log_line(
        "INFO",
        &format!(
            "version={} os={} arch={} exe={:?} log={:?}",
            env!("CARGO_PKG_VERSION"),
            std::env::consts::OS,
            std::env::consts::ARCH,
            std::env::current_exe().ok(),
            path
        ),
    );
    path
}

pub fn log_path() -> PathBuf {
    LOGGER
        .get()
        .and_then(|m| m.lock().ok().map(|s| s.path.clone()))
        .unwrap_or_else(|| std::env::temp_dir().join("face-track.log"))
}

pub fn log_line(level: &str, message: &str) {
    let line = format!("[{}] [{}] {}\n", format_timestamp(), level, message);
    #[cfg(debug_assertions)]
    eprint!("{line}");

    if let Some(mutex) = LOGGER.get() {
        if let Ok(mut state) = mutex.lock() {
            if let Some(file) = state.file.as_mut() {
                let _ = file.write_all(line.as_bytes());
                let _ = file.flush();
            }
        }
    }
}

pub fn info(message: &str) {
    log_line("INFO", message);
}

pub fn warn(message: &str) {
    log_line("WARN", message);
}

pub fn error(message: &str) {
    log_line("ERROR", message);
}

/// Shows a native Windows error dialog on Windows, or prints to stderr on other platforms.
pub fn show_fatal_error_dialog(title: &str, cause: &str) {
    let path = log_path();
    let full_message = format!(
        "{cause}\n\nStartup log:\n{}",
        path.display()
    );
    error(&format!("FATAL: {title}: {cause}"));

    #[cfg(windows)]
    {
        use std::ffi::OsStr;
        use std::os::windows::ffi::OsStrExt;
        use windows_sys::Win32::UI::WindowsAndMessaging::{MessageBoxW, MB_ICONERROR, MB_OK};

        let title_w: Vec<u16> = OsStr::new(title)
            .encode_wide()
            .chain(std::iter::once(0))
            .collect();
        let body_w: Vec<u16> = OsStr::new(&full_message)
            .encode_wide()
            .chain(std::iter::once(0))
            .collect();
        unsafe {
            MessageBoxW(
                std::ptr::null_mut(),
                body_w.as_ptr(),
                title_w.as_ptr(),
                MB_OK | MB_ICONERROR,
            );
        }
    }

    #[cfg(not(windows))]
    {
        eprintln!("=== {title} ===\n{full_message}");
    }
}
