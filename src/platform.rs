use anyhow::{Context, Result};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;

/// Lower the current process's OS CPU scheduling priority so rendering never starves RuneLite
/// or other foreground apps on a desktop PC (or sibling services on a shared VPS).
///
/// - Windows: sets `BELOW_NORMAL_PRIORITY_CLASS` via `kernel32!SetPriorityClass`.
/// - macOS / Linux: sets POSIX `nice` to `+15` via `setpriority(PRIO_PROCESS, 0, 15)`.
///
/// Returns `true` if the OS call succeeded.
pub fn apply_low_process_priority() -> bool {
    #[cfg(windows)]
    {
        const BELOW_NORMAL_PRIORITY_CLASS: u32 = 0x0000_4000;
        extern "system" {
            fn GetCurrentProcess() -> *mut core::ffi::c_void;
            fn SetPriorityClass(h_process: *mut core::ffi::c_void, dw_priority_class: u32) -> i32;
        }
        unsafe { SetPriorityClass(GetCurrentProcess(), BELOW_NORMAL_PRIORITY_CLASS) != 0 }
    }
    #[cfg(unix)]
    {
        const PRIO_PROCESS: i32 = 0;
        extern "C" {
            fn setpriority(which: i32, who: u32, prio: i32) -> i32;
        }
        unsafe { setpriority(PRIO_PROCESS, 0, 15) == 0 }
    }
    #[cfg(not(any(windows, unix)))]
    {
        false
    }
}

/// Returns `true` when this process is the sole owner of its Windows console window
/// (i.e., double-clicked directly in Windows Explorer rather than run from an existing shell
/// or spawned detached/hidden). Used to pause on fatal errors so the window stays readable.
pub fn launched_in_own_console() -> bool {
    #[cfg(windows)]
    {
        extern "system" {
            fn GetConsoleProcessList(lpdw_process_list: *mut u32, dw_process_count: u32) -> u32;
        }
        let mut pids = [0u32; 2];
        unsafe { GetConsoleProcessList(pids.as_mut_ptr(), pids.len() as u32) == 1 }
    }
    #[cfg(not(windows))]
    {
        false
    }
}

/// Environment variable set on the re-spawned windowless child when `quickstart --background`
/// detaches from a Windows console or Windows Terminal host so it never loops.
pub const DETACHED_BG_ENV: &str = "E4D_RENDER_DETACHED";

/// Detach from any attached Windows console / Windows Terminal window when running
/// `quickstart --background`.
///
/// Under Windows 11's default Windows Terminal, `ShowWindow(GetConsoleWindow(), SW_HIDE)` only
/// hides the internal ConPTY pseudo-console and leaves a blank Windows Terminal window open on
/// screen. Re-spawning ourselves with `CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP` and
/// `Stdio::null()` closes every ConPTY handle and exits the parent with code 0 so Windows
/// Terminal closes immediately while the relay continues running invisibly.
pub fn detach_background_console_if_needed() {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        use std::process::Stdio;

        if std::env::var_os(DETACHED_BG_ENV).is_some() {
            return;
        }
        #[link(name = "kernel32")]
        extern "system" {
            fn GetConsoleWindow() -> *mut core::ffi::c_void;
        }
        let has_console = unsafe { !GetConsoleWindow().is_null() };
        if !has_console {
            return;
        }

        if let Ok(exe) = std::env::current_exe() {
            const CREATE_NEW_PROCESS_GROUP: u32 = 0x0000_0200;
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            let orig_args: Vec<std::ffi::OsString> = std::env::args_os().skip(1).collect();
            let mut cmd = Command::new(exe);
            cmd.args(&orig_args)
                .env(DETACHED_BG_ENV, "1")
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .creation_flags(CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP);
            if cmd.spawn().is_ok() {
                std::process::exit(0);
            }
        }
        // Fallback for classic conhost if spawning failed for any reason.
        hide_own_console_window();
    }
}

/// Hide the console window on Windows when launched directly at login (`quickstart --background`)
/// in its own dedicated console window. Does nothing when invoked from an existing parent shell
/// (PowerShell / cmd / Windows Terminal) or on non-Windows platforms.
pub fn hide_own_console_window() {
    #[cfg(windows)]
    {
        if !launched_in_own_console() {
            return;
        }
        #[link(name = "kernel32")]
        extern "system" {
            fn GetConsoleWindow() -> *mut core::ffi::c_void;
        }
        #[link(name = "user32")]
        extern "system" {
            fn ShowWindow(hwnd: *mut core::ffi::c_void, cmd_show: i32) -> i32;
        }
        const SW_HIDE: i32 = 0;
        unsafe {
            let hwnd = GetConsoleWindow();
            if !hwnd.is_null() {
                ShowWindow(hwnd, SW_HIDE);
            }
        }
    }
}

/// Configure an external child process (`ffmpeg`) for quiet desktop execution:
/// - On Windows, always hides console popups (`CREATE_NO_WINDOW`) and optionally sets
///   `BELOW_NORMAL_PRIORITY_CLASS`.
/// - On Unix, child processes automatically inherit our lowered nice value.
pub fn configure_child_command(cmd: &mut Command, low_priority: bool) {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const BELOW_NORMAL_PRIORITY_CLASS: u32 = 0x0000_4000;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        let mut flags = CREATE_NO_WINDOW;
        if low_priority {
            flags |= BELOW_NORMAL_PRIORITY_CLASS;
        }
        cmd.creation_flags(flags);
    }
    #[cfg(not(windows))]
    {
        let _ = (cmd, low_priority);
    }
}

/// Return the user's home directory from standard environment variables.
pub fn user_home_dir() -> Option<PathBuf> {
    #[cfg(windows)]
    {
        std::env::var_os("USERPROFILE")
            .map(PathBuf::from)
            .or_else(|| {
                let drive = std::env::var_os("HOMEDRIVE")?;
                let path = std::env::var_os("HOMEPATH")?;
                let mut combined = PathBuf::from(drive);
                combined.push(path);
                Some(combined)
            })
            .or_else(|| std::env::var_os("HOME").map(PathBuf::from))
    }
    #[cfg(not(windows))]
    {
        std::env::var_os("HOME").map(PathBuf::from)
    }
}

/// Default per-user configuration and cache directory for local desktop quickstart:
/// - Windows: `%APPDATA%\e4d-render`
/// - macOS:   `~/Library/Application Support/e4d-render`
/// - Linux:   `$XDG_CONFIG_HOME/e4d-render` or `~/.config/e4d-render`
pub fn default_desktop_data_dir() -> PathBuf {
    #[cfg(windows)]
    {
        if let Some(appdata) = std::env::var_os("APPDATA") {
            return PathBuf::from(appdata).join("e4d-render");
        }
        if let Some(home) = user_home_dir() {
            return home.join(".e4d-render");
        }
        PathBuf::from("e4d-render-data")
    }
    #[cfg(target_os = "macos")]
    {
        if let Some(home) = user_home_dir() {
            return home
                .join("Library")
                .join("Application Support")
                .join("e4d-render");
        }
        PathBuf::from("e4d-render-data")
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        if let Some(xdg) = std::env::var_os("XDG_CONFIG_HOME") {
            if !xdg.is_empty() {
                return PathBuf::from(xdg).join("e4d-render");
            }
        }
        if let Some(home) = user_home_dir() {
            return home.join(".config").join("e4d-render");
        }
        PathBuf::from("e4d-render-data")
    }
}

/// Default directory where RuneLite's `3d-recorder` (Embertide) plugin saves `.e4d` clips:
/// `~/.runelite/plugin-data/3d-recorder` (or `%USERPROFILE%\.runelite\plugin-data\3d-recorder`).
pub fn default_runelite_clips_dir() -> Option<PathBuf> {
    user_home_dir().map(|home| {
        home.join(".runelite")
            .join("plugin-data")
            .join("3d-recorder")
    })
}

/// Resolve the `ffmpeg` binary path when `configured` is `"ffmpeg"` (or empty):
/// 1. Look for a bundled `ffmpeg(.exe)` alongside the `e4d-render` binary (or in `bin/` next to it).
/// 2. On macOS, check standard Homebrew locations (`/opt/homebrew/bin/ffmpeg`, `/usr/local/bin/ffmpeg`)
///    in case a double-clicked `.command` launcher doesn't inherit Homebrew's PATH.
/// 3. Fall back to `configured` (resolved via `PATH`).
pub fn discover_ffmpeg_binary(configured: &str) -> String {
    let trimmed = configured.trim();
    let is_default = trimmed.is_empty()
        || trimmed.eq_ignore_ascii_case("ffmpeg")
        || trimmed.eq_ignore_ascii_case("ffmpeg.exe");
    if !is_default {
        return trimmed.to_string();
    }

    let bin_name = if cfg!(windows) {
        "ffmpeg.exe"
    } else {
        "ffmpeg"
    };

    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let candidates = [dir.join(bin_name), dir.join("bin").join(bin_name)];
            for cand in candidates {
                if cand.is_file() {
                    return cand.to_string_lossy().to_string();
                }
            }
        }
    }

    #[cfg(target_os = "macos")]
    {
        for cand in ["/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg"] {
            if Path::new(cand).is_file() {
                return cand.to_string();
            }
        }
    }

    if trimmed.is_empty() {
        "ffmpeg".to_string()
    } else {
        trimmed.to_string()
    }
}

/// Platform-appropriate one-line hint for installing FFmpeg.
pub fn ffmpeg_install_hint() -> &'static str {
    #[cfg(windows)]
    {
        "Install FFmpeg via `winget install Gyan.FFmpeg` (then reopen this window), or place `ffmpeg.exe` in the same folder as `e4d-render.exe`."
    }
    #[cfg(target_os = "macos")]
    {
        "Install FFmpeg via `brew install ffmpeg`, or place the `ffmpeg` binary in the same folder as `e4d-render`."
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        "Install FFmpeg via your package manager (e.g. `sudo apt install ffmpeg`), or place `ffmpeg` in the same folder as `e4d-render`."
    }
}

/// Write a private UTF-8 text file (mode `0600` on Unix) creating parent directories as needed.
pub fn write_private_text_file(path: &Path, content: &str) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .with_context(|| format!("creating directory {}", parent.display()))?;
        }
    }
    let mut opts = OpenOptions::new();
    opts.write(true).create(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let mut file = opts
        .open(path)
        .with_context(|| format!("writing private file {}", path.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = file.set_permissions(fs::Permissions::from_mode(0o600));
    }
    file.write_all(content.as_bytes())?;
    file.sync_all()?;
    Ok(())
}
