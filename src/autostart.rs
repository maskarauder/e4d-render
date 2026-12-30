use anyhow::{bail, Context, Result};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AutostartStatus {
    pub enabled: bool,
    pub target: Option<String>,
    pub location: String,
}

/// Validate that a path contains no control characters or double quotes before embedding
/// it into an OS startup entry.
fn validate_startup_path(path: &Path) -> Result<String> {
    let s = path
        .to_str()
        .ok_or_else(|| anyhow::anyhow!("path '{}' is not valid UTF-8", path.display()))?;
    if s.is_empty() || s.chars().any(|c| c.is_control() || c == '"') {
        bail!("path '{}' contains unsupported characters for autostart", s);
    }
    Ok(s.to_string())
}

/// Build the Windows `HKCU\...\Run` command line for silent background startup.
pub fn build_windows_run_command(exe_path: &Path, config_path: Option<&Path>) -> Result<String> {
    let exe = validate_startup_path(exe_path)?;
    match config_path {
        Some(cfg) => {
            let cfg_s = validate_startup_path(cfg)?;
            Ok(format!(
                "\"{}\" quickstart --background --config \"{}\"",
                exe, cfg_s
            ))
        }
        None => Ok(format!("\"{}\" quickstart --background", exe)),
    }
}

fn xml_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            _ => out.push(ch),
        }
    }
    out
}

/// Render a macOS user LaunchAgent plist (`~/Library/LaunchAgents/io.github.maskarauder.e4d-render.plist`).
pub fn render_macos_launch_agent_plist(
    exe_path: &Path,
    config_path: Option<&Path>,
    log_path: &Path,
) -> Result<String> {
    let exe = validate_startup_path(exe_path)?;
    let log = validate_startup_path(log_path)?;
    let mut args = vec![
        exe,
        "quickstart".to_string(),
        "--background".to_string(),
    ];
    if let Some(cfg) = config_path {
        args.push("--config".to_string());
        args.push(validate_startup_path(cfg)?);
    }

    let mut arg_xml = String::new();
    for arg in &args {
        arg_xml.push_str(&format!("        <string>{}</string>\n", xml_escape(arg)));
    }

    Ok(format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key>
    <string>io.github.maskarauder.e4d-render</string>
    <key>ProgramArguments</key>
    <array>
{arg_xml}    </array>
    <key>EnvironmentVariables</key>
    <dict>
        <key>PATH</key>
        <string>/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin</string>
    </dict>
    <key>RunAtLoad</key>
    <true/>
    <key>KeepAlive</key>
    <dict>
        <key>SuccessfulExit</key>
        <false/>
    </dict>
    <key>ProcessType</key>
    <string>Background</string>
    <key>StandardOutPath</key>
    <string>{log}</string>
    <key>StandardErrorPath</key>
    <string>{log}</string>
</dict>
</plist>
"#,
        arg_xml = arg_xml,
        log = xml_escape(&log),
    ))
}

fn systemd_quote(s: &str) -> String {
    format!("\"{}\"", s.replace('\\', "\\\\").replace('"', "\\\""))
}

/// Render a Linux `systemd --user` service unit for login autostart.
pub fn render_linux_systemd_user_unit(exe_path: &Path, config_path: Option<&Path>) -> Result<String> {
    let exe = validate_startup_path(exe_path)?;
    let exec_start = match config_path {
        Some(cfg) => format!(
            "{} quickstart --background --config {}",
            systemd_quote(&exe),
            systemd_quote(&validate_startup_path(cfg)?)
        ),
        None => format!("{} quickstart --background", systemd_quote(&exe)),
    };
    Ok(format!(
        r#"[Unit]
Description=e4d-render Local RuneLite Dink Webhook Relay
After=network-online.target

[Service]
Type=simple
ExecStart={exec_start}
Restart=on-failure
RestartSec=5
Nice=15

[Install]
WantedBy=default.target
"#,
        exec_start = exec_start,
    ))
}

/// Render an XDG desktop autostart entry (`~/.config/autostart/e4d-render.desktop`) for Linux desktops.
pub fn render_linux_desktop_entry(exe_path: &Path, config_path: Option<&Path>) -> Result<String> {
    let exec_line = build_windows_run_command(exe_path, config_path)?;
    Ok(format!(
        r#"[Desktop Entry]
Type=Application
Version=1.0
Name=e4d-render
Comment=Headless OSRS 3D replay renderer and local Dink webhook relay
Exec={exec_line}
Terminal=false
Categories=Game;Utility;
X-GNOME-Autostart-enabled=true
"#,
        exec_line = exec_line,
    ))
}

/// Enable OS-native per-user login autostart pointing to `exe_path`.
pub fn enable_autostart(exe_path: &Path, config_path: Option<&Path>) -> Result<AutostartStatus> {
    let canonical_exe = std::fs::canonicalize(exe_path).unwrap_or_else(|_| exe_path.to_path_buf());
    let clean_exe = strip_windows_verbatim_prefix(&canonical_exe);
    let clean_cfg = config_path.map(|p| {
        let c = std::fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf());
        strip_windows_verbatim_prefix(&c)
    });
    enable_autostart_impl(&clean_exe, clean_cfg.as_deref())
}

/// Disable OS-native per-user login autostart (idempotent; succeeds even if already disabled).
pub fn disable_autostart() -> Result<()> {
    disable_autostart_impl()
}

/// Inspect current OS-native per-user login autostart registration.
pub fn autostart_status() -> Result<AutostartStatus> {
    autostart_status_impl()
}

/// Strip Windows `\\?\` extended-length prefix produced by `fs::canonicalize` so Explorer/Run
/// entries stay clean and readable.
fn strip_windows_verbatim_prefix(path: &Path) -> PathBuf {
    #[cfg(windows)]
    {
        if let Some(s) = path.to_str() {
            if let Some(stripped) = s.strip_prefix(r"\\?\UNC\") {
                return PathBuf::from(format!(r"\\{}", stripped));
            }
            if let Some(stripped) = s.strip_prefix(r"\\?\") {
                return PathBuf::from(stripped);
            }
        }
    }
    path.to_path_buf()
}

// ---------------------------------------------------------------------------
// Windows implementation: HKCU\Software\Microsoft\Windows\CurrentVersion\Run
// ---------------------------------------------------------------------------

#[cfg(windows)]
mod imp {
    use super::*;

    const HKEY_CURRENT_USER: isize = (0x8000_0001u32 as i32) as isize;
    const KEY_READ: u32 = 0x0002_0019;
    const KEY_SET_VALUE: u32 = 0x0000_0002;
    const REG_SZ: u32 = 1;
    const ERROR_SUCCESS: i32 = 0;
    const ERROR_FILE_NOT_FOUND: i32 = 2;

    const RUN_SUBKEY: &str = r"Software\Microsoft\Windows\CurrentVersion\Run";
    const VALUE_NAME: &str = "e4d-render";
    const DISPLAY_LOCATION: &str = r"HKCU\Software\Microsoft\Windows\CurrentVersion\Run\e4d-render";

    #[link(name = "advapi32")]
    extern "system" {
        fn RegCreateKeyExW(
            hkey: isize,
            sub_key: *const u16,
            reserved: u32,
            class: *const u16,
            options: u32,
            sam_desired: u32,
            security_attributes: *const core::ffi::c_void,
            result: *mut isize,
            disposition: *mut u32,
        ) -> i32;
        fn RegOpenKeyExW(
            hkey: isize,
            sub_key: *const u16,
            options: u32,
            sam_desired: u32,
            result: *mut isize,
        ) -> i32;
        fn RegSetValueExW(
            hkey: isize,
            value_name: *const u16,
            reserved: u32,
            value_type: u32,
            data: *const u8,
            data_len: u32,
        ) -> i32;
        fn RegQueryValueExW(
            hkey: isize,
            value_name: *const u16,
            reserved: *mut u32,
            value_type: *mut u32,
            data: *mut u8,
            data_len: *mut u32,
        ) -> i32;
        fn RegDeleteValueW(hkey: isize, value_name: *const u16) -> i32;
        fn RegCloseKey(hkey: isize) -> i32;
    }

    struct RegKeyGuard(isize);
    impl Drop for RegKeyGuard {
        fn drop(&mut self) {
            if self.0 != 0 {
                unsafe {
                    RegCloseKey(self.0);
                }
            }
        }
    }

    fn to_wide_null(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    pub fn enable(exe_path: &Path, config_path: Option<&Path>) -> Result<AutostartStatus> {
        let cmd = build_windows_run_command(exe_path, config_path)?;
        let subkey_w = to_wide_null(RUN_SUBKEY);
        let name_w = to_wide_null(VALUE_NAME);
        let cmd_w = to_wide_null(&cmd);

        let mut raw_key: isize = 0;
        let rc = unsafe {
            RegCreateKeyExW(
                HKEY_CURRENT_USER,
                subkey_w.as_ptr(),
                0,
                std::ptr::null(),
                0,
                KEY_SET_VALUE,
                std::ptr::null(),
                &mut raw_key,
                std::ptr::null_mut(),
            )
        };
        if rc != ERROR_SUCCESS {
            bail!(
                "failed opening Windows Run registry key (Win32 error {})",
                rc
            );
        }
        let _guard = RegKeyGuard(raw_key);

        let byte_len = u32::try_from(cmd_w.len() * std::mem::size_of::<u16>())
            .context("registry value too large")?;
        let rc = unsafe {
            RegSetValueExW(
                raw_key,
                name_w.as_ptr(),
                0,
                REG_SZ,
                cmd_w.as_ptr() as *const u8,
                byte_len,
            )
        };
        if rc != ERROR_SUCCESS {
            bail!(
                "failed writing Windows Run registry value (Win32 error {})",
                rc
            );
        }

        Ok(AutostartStatus {
            enabled: true,
            target: Some(cmd),
            location: DISPLAY_LOCATION.to_string(),
        })
    }

    pub fn disable() -> Result<()> {
        let subkey_w = to_wide_null(RUN_SUBKEY);
        let name_w = to_wide_null(VALUE_NAME);

        let mut raw_key: isize = 0;
        let rc = unsafe {
            RegOpenKeyExW(
                HKEY_CURRENT_USER,
                subkey_w.as_ptr(),
                0,
                KEY_SET_VALUE,
                &mut raw_key,
            )
        };
        if rc == ERROR_FILE_NOT_FOUND {
            return Ok(());
        }
        if rc != ERROR_SUCCESS {
            bail!(
                "failed opening Windows Run registry key (Win32 error {})",
                rc
            );
        }
        let _guard = RegKeyGuard(raw_key);

        let rc = unsafe { RegDeleteValueW(raw_key, name_w.as_ptr()) };
        if rc != ERROR_SUCCESS && rc != ERROR_FILE_NOT_FOUND {
            bail!(
                "failed deleting Windows Run registry value (Win32 error {})",
                rc
            );
        }
        Ok(())
    }

    pub fn status() -> Result<AutostartStatus> {
        let subkey_w = to_wide_null(RUN_SUBKEY);
        let name_w = to_wide_null(VALUE_NAME);

        let mut raw_key: isize = 0;
        let rc = unsafe {
            RegOpenKeyExW(
                HKEY_CURRENT_USER,
                subkey_w.as_ptr(),
                0,
                KEY_READ,
                &mut raw_key,
            )
        };
        if rc == ERROR_FILE_NOT_FOUND {
            return Ok(AutostartStatus {
                enabled: false,
                target: None,
                location: DISPLAY_LOCATION.to_string(),
            });
        }
        if rc != ERROR_SUCCESS {
            bail!(
                "failed opening Windows Run registry key (Win32 error {})",
                rc
            );
        }
        let _guard = RegKeyGuard(raw_key);

        let mut val_type: u32 = 0;
        let mut data_len: u32 = 0;
        let rc = unsafe {
            RegQueryValueExW(
                raw_key,
                name_w.as_ptr(),
                std::ptr::null_mut(),
                &mut val_type,
                std::ptr::null_mut(),
                &mut data_len,
            )
        };
        if rc == ERROR_FILE_NOT_FOUND {
            return Ok(AutostartStatus {
                enabled: false,
                target: None,
                location: DISPLAY_LOCATION.to_string(),
            });
        }
        if rc != ERROR_SUCCESS || data_len == 0 || data_len > 65_536 {
            return Ok(AutostartStatus {
                enabled: false,
                target: None,
                location: DISPLAY_LOCATION.to_string(),
            });
        }

        let mut buf = vec![0u16; (data_len as usize).div_ceil(2)];
        let mut actual_len = (buf.len() * 2) as u32;
        let rc = unsafe {
            RegQueryValueExW(
                raw_key,
                name_w.as_ptr(),
                std::ptr::null_mut(),
                &mut val_type,
                buf.as_mut_ptr() as *mut u8,
                &mut actual_len,
            )
        };
        if rc != ERROR_SUCCESS {
            return Ok(AutostartStatus {
                enabled: false,
                target: None,
                location: DISPLAY_LOCATION.to_string(),
            });
        }

        let u16_len = (actual_len as usize / 2).min(buf.len());
        let slice = &buf[..u16_len];
        let trimmed = match slice.iter().position(|&c| c == 0) {
            Some(pos) => &slice[..pos],
            None => slice,
        };
        let value = String::from_utf16_lossy(trimmed);

        Ok(AutostartStatus {
            enabled: !value.trim().is_empty(),
            target: if value.trim().is_empty() {
                None
            } else {
                Some(value)
            },
            location: DISPLAY_LOCATION.to_string(),
        })
    }
}

// ---------------------------------------------------------------------------
// macOS implementation: ~/Library/LaunchAgents/io.github.maskarauder.e4d-render.plist
// ---------------------------------------------------------------------------

#[cfg(target_os = "macos")]
mod imp {
    use super::*;
    use std::fs;
    use std::process::Command;

    const PLIST_NAME: &str = "io.github.maskarauder.e4d-render.plist";

    fn plist_path() -> Result<PathBuf> {
        let home = crate::platform::user_home_dir()
            .ok_or_else(|| anyhow::anyhow!("could not resolve user HOME directory"))?;
        Ok(home.join("Library").join("LaunchAgents").join(PLIST_NAME))
    }

    fn log_path() -> Result<PathBuf> {
        let home = crate::platform::user_home_dir()
            .ok_or_else(|| anyhow::anyhow!("could not resolve user HOME directory"))?;
        Ok(home.join("Library").join("Logs").join("e4d-render.log"))
    }

    pub fn enable(exe_path: &Path, config_path: Option<&Path>) -> Result<AutostartStatus> {
        let path = plist_path()?;
        let log = log_path()?;
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)
                .with_context(|| format!("creating {}", parent.display()))?;
        }
        if let Some(parent) = log.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let plist = render_macos_launch_agent_plist(exe_path, config_path, &log)?;
        fs::write(&path, &plist).with_context(|| format!("writing {}", path.display()))?;
        Ok(AutostartStatus {
            enabled: true,
            target: Some(exe_path.display().to_string()),
            location: path.display().to_string(),
        })
    }

    pub fn disable() -> Result<()> {
        let path = plist_path()?;
        if path.exists() {
            let _ = Command::new("launchctl")
                .args(["unload", "-w"])
                .arg(&path)
                .output();
            fs::remove_file(&path).with_context(|| format!("removing {}", path.display()))?;
        }
        Ok(())
    }

    pub fn status() -> Result<AutostartStatus> {
        let path = plist_path()?;
        let enabled = path.is_file();
        Ok(AutostartStatus {
            enabled,
            target: enabled.then(|| path.display().to_string()),
            location: path.display().to_string(),
        })
    }
}

// ---------------------------------------------------------------------------
// Linux implementation: systemd --user (preferred) or XDG autostart .desktop
// ---------------------------------------------------------------------------

#[cfg(all(unix, not(target_os = "macos")))]
mod imp {
    use super::*;
    use std::fs;
    use std::process::Command;

    fn xdg_config_home() -> Result<PathBuf> {
        if let Some(xdg) = std::env::var_os("XDG_CONFIG_HOME") {
            if !xdg.is_empty() {
                return Ok(PathBuf::from(xdg));
            }
        }
        let home = crate::platform::user_home_dir()
            .ok_or_else(|| anyhow::anyhow!("could not resolve user HOME directory"))?;
        Ok(home.join(".config"))
    }

    fn systemd_unit_path() -> Result<PathBuf> {
        Ok(xdg_config_home()?
            .join("systemd")
            .join("user")
            .join("e4d-render.service"))
    }

    fn desktop_entry_path() -> Result<PathBuf> {
        Ok(xdg_config_home()?
            .join("autostart")
            .join("e4d-render.desktop"))
    }

    fn has_systemd_user() -> bool {
        Command::new("systemctl")
            .args(["--user", "show-environment"])
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false)
    }

    pub fn enable(exe_path: &Path, config_path: Option<&Path>) -> Result<AutostartStatus> {
        if has_systemd_user() {
            let unit_path = systemd_unit_path()?;
            if let Some(parent) = unit_path.parent() {
                fs::create_dir_all(parent)
                    .with_context(|| format!("creating {}", parent.display()))?;
            }
            let unit = render_linux_systemd_user_unit(exe_path, config_path)?;
            fs::write(&unit_path, &unit)
                .with_context(|| format!("writing {}", unit_path.display()))?;
            let _ = Command::new("systemctl")
                .args(["--user", "daemon-reload"])
                .output();
            let enable_out = Command::new("systemctl")
                .args(["--user", "enable", "e4d-render.service"])
                .output()
                .context("running systemctl --user enable")?;
            if !enable_out.status.success() {
                let err = String::from_utf8_lossy(&enable_out.stderr);
                bail!("systemctl --user enable failed: {}", err.trim());
            }
            // Remove any stale XDG .desktop entry to prevent duplicate launches.
            if let Ok(desktop) = desktop_entry_path() {
                let _ = fs::remove_file(desktop);
            }
            return Ok(AutostartStatus {
                enabled: true,
                target: Some(exe_path.display().to_string()),
                location: unit_path.display().to_string(),
            });
        }

        let desktop_path = desktop_entry_path()?;
        if let Some(parent) = desktop_path.parent() {
            fs::create_dir_all(parent)
                .with_context(|| format!("creating {}", parent.display()))?;
        }
        let desktop = render_linux_desktop_entry(exe_path, config_path)?;
        fs::write(&desktop_path, &desktop)
            .with_context(|| format!("writing {}", desktop_path.display()))?;
        Ok(AutostartStatus {
            enabled: true,
            target: Some(exe_path.display().to_string()),
            location: desktop_path.display().to_string(),
        })
    }

    pub fn disable() -> Result<()> {
        if let Ok(unit_path) = systemd_unit_path() {
            if unit_path.exists() {
                let _ = Command::new("systemctl")
                    .args(["--user", "disable", "--now", "e4d-render.service"])
                    .output();
                let _ = fs::remove_file(&unit_path);
                let _ = Command::new("systemctl")
                    .args(["--user", "daemon-reload"])
                    .output();
            }
        }
        if let Ok(desktop_path) = desktop_entry_path() {
            if desktop_path.exists() {
                fs::remove_file(&desktop_path)
                    .with_context(|| format!("removing {}", desktop_path.display()))?;
            }
        }
        Ok(())
    }

    pub fn status() -> Result<AutostartStatus> {
        let unit_path = systemd_unit_path()?;
        if unit_path.is_file() {
            let enabled = Command::new("systemctl")
                .args(["--user", "is-enabled", "e4d-render.service"])
                .output()
                .map(|o| o.status.success())
                .unwrap_or(true);
            return Ok(AutostartStatus {
                enabled,
                target: enabled.then(|| unit_path.display().to_string()),
                location: unit_path.display().to_string(),
            });
        }
        let desktop_path = desktop_entry_path()?;
        let enabled = desktop_path.is_file();
        Ok(AutostartStatus {
            enabled,
            target: enabled.then(|| desktop_path.display().to_string()),
            location: desktop_path.display().to_string(),
        })
    }
}

#[cfg(not(any(windows, unix)))]
mod imp {
    use super::*;

    pub fn enable(_exe_path: &Path, _config_path: Option<&Path>) -> Result<AutostartStatus> {
        bail!("login autostart is not supported on this operating system");
    }

    pub fn disable() -> Result<()> {
        Ok(())
    }

    pub fn status() -> Result<AutostartStatus> {
        Ok(AutostartStatus {
            enabled: false,
            target: None,
            location: "unsupported".to_string(),
        })
    }
}

fn enable_autostart_impl(exe_path: &Path, config_path: Option<&Path>) -> Result<AutostartStatus> {
    imp::enable(exe_path, config_path)
}

fn disable_autostart_impl() -> Result<()> {
    imp::disable()
}

fn autostart_status_impl() -> Result<AutostartStatus> {
    imp::status()
}
