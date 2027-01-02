//! Optional RuneLite GPU & 117 HD visual rendering engine (Tier 1 + Tier 2).
//!
//! Reads the user's local RuneLite profile (`~/.runelite/profiles2/`) when opted in, and renders:
//! - **Tier 1 (GPU Plugin):** configurable draw distance, smooth distance fog, bright textures,
//!   and optional 3D skybox meshes (`osrs.skybox`).
//! - **Tier 2 (117 HD):** per-area atmospheric lighting & fog (`areas`/`environments`),
//!   astronomical day/night cycle (real-time from clip UTC timestamp + lat/lon or fixed presets:
//!   Dawn/Sunrise/Day/Sunset/Dusk/Night), procedural sky dome with sun glow, moon disk & starfield,
//!   ground fog, seasonal themes (`Automatic`/`Summer`/`Autumn`/`Winter` + hemisphere + foliage),
//!   and post-processing saturation/contrast/color-filter/optional colorblind compensation.
//!
//! Environment data, astronomical formulas, sky gradients, and fog/color curves are adapted from
//! the BSD 2-Clause `117HD/RLHD` and `runelite/runelite` projects (see `THIRD-PARTY-NOTICES.md`).

use flate2::read::GzDecoder;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::{SystemTime, UNIX_EPOCH};

const HD117_ENVS_GZ: &[u8] = include_bytes!("data/hd117_envs.json.gz");
const MAX_PROPERTIES_BYTES: u64 = 4 * 1024 * 1024;
const DAY_MS: f64 = 86_400_000.0;
const J1970: f64 = 2_440_588.0;
const J2000: f64 = 2_451_545.0;
const OBLIQUITY_RAD: f64 = 23.4397_f64 * std::f64::consts::PI / 180.0;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GraphicsMode {
    /// Detect active RuneLite plugin (`117 HD` -> `GPU` -> `Vanilla`) from the user's profile.
    #[default]
    Auto,
    /// Classic OSRS software look (default when graphics integration is opted out).
    Vanilla,
    /// RuneLite GPU plugin look (extended draw distance, smooth fog, bright textures).
    Gpu,
    /// 117 HD atmospheric lighting, day/night cycle, sky dome, ground fog, and seasonal themes.
    #[serde(alias = "117hd", alias = "hd")]
    Hd117,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ActiveRenderer {
    #[default]
    Vanilla,
    Gpu,
    Hd117,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SeasonalTheme {
    #[default]
    Automatic,
    Summer,
    Autumn,
    Winter,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SeasonalHemisphere {
    #[default]
    Northern,
    Southern,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DaylightCycleMode {
    Off,
    #[default]
    Default,
    RealTime,
    Dawn,
    Sunrise,
    Day,
    Sunset,
    Dusk,
    Night,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FogDepthMode {
    None,
    #[default]
    Dynamic,
    Static,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ColorBlindMode {
    #[default]
    None,
    Protanope,
    Deuteranope,
    Tritanope,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ColorFilterMode {
    #[default]
    None,
    Greyscale,
    Sepia,
    HighContrast,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StarMode {
    Off,
    Classic,
    #[default]
    Realistic,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RoofMode {
    /// Mirror the local OSRS client (`preferences.dat` `roofsHidden`) and RuneLite `Roof Removal` plugin settings.
    #[default]
    Auto,
    /// Always hide roofs and upper floors above the player's plane (OSRS "Always hide roofs").
    Hide,
    /// Selectively hide roofs when the player is indoors or a roof blocks the camera-to-player view.
    Selective,
    /// Always show upper floors and roofs.
    Show,
}

/// Concrete roof visibility rules resolved from `RoofMode`, OSRS `preferences.dat`, and RuneLite's `Roof Removal` plugin.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResolvedRoofSettings {
    /// Always hide upper-plane scenery above `player_plane` (except `TILE_FLAG_LINK_BELOW` tall structures).
    pub hide_all: bool,
    /// Hide roofs when the player stands beneath a ceiling/roof (`ROOF_FLAG_POSITION` / OSRS indoor removal).
    pub remove_above_player: bool,
    /// Hide roofs lying between the camera and the player (`ROOF_FLAG_BETWEEN` / OSRS camera occlusion).
    pub remove_between_camera: bool,
}

impl Default for ResolvedRoofSettings {
    fn default() -> Self {
        Self {
            hide_all: false,
            remove_above_player: true,
            remove_between_camera: true,
        }
    }
}

/// Persisted user preference in `config.json` (and optional CLI overrides).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct GraphicsConfig {
    /// Opt-in preference for applying RuneLite GPU / 117 HD settings (`Some(true)` = enabled;
    /// `None` / `Some(false)` = classic OSRS vanilla software rendering).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub enabled: Option<bool>,
    /// Override renderer selection (`auto` inspects active RuneLite profile plugins).
    pub mode: GraphicsMode,
    /// Optional path to `.runelite` directory (defaults to `~/.runelite`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub runelite_dir: Option<String>,
    /// Optional specific RuneLite profile name (defaults to the active profile in `profiles.json`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub profile_name: Option<String>,
    /// Optional seasonal theme override (`summer`, `autumn`, `winter`, `automatic`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub season: Option<SeasonalTheme>,
    /// Optional daylight cycle override (`off`, `default`, `real_time`, `dawn`, `sunrise`, `day`, `sunset`, `dusk`, `night`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub daylight_cycle: Option<DaylightCycleMode>,
    /// Optional fog depth override (`0..=100`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fog_depth: Option<u32>,
    /// Optional draw distance override in tiles (`25..=184`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub draw_distance: Option<u32>,
    /// Whether to apply RuneLite's colorblind Daltonization filter to rendered Discord clips
    /// (defaults to `false` so personal accessibility filters aren't unexpectedly baked into shared clips).
    #[serde(default)]
    pub apply_colorblind: bool,
    /// Explicit colorblind compensation override (applied even if `apply_colorblind` is false).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub colorblind_override: Option<ColorBlindMode>,
    /// Roof visibility behavior (`auto` mirrors local OSRS `preferences.dat` + RuneLite `Roof Removal`).
    #[serde(default)]
    pub roofs: RoofMode,
}

impl GraphicsConfig {
    pub fn is_active(&self) -> bool {
        self.enabled == Some(true)
            || self.mode != GraphicsMode::Auto
            || self.season.is_some()
            || self.daylight_cycle.is_some()
            || self.fog_depth.is_some()
            || self.draw_distance.is_some()
            || self.colorblind_override.is_some()
    }
}

/// Fully resolved graphics parameters for rendering a single recording.
#[derive(Debug, Clone)]
pub struct ResolvedGraphicsProfile {
    pub renderer: ActiveRenderer,
    pub profile_label: String,
    pub draw_distance_tiles: f32,
    pub fog_depth_mode: FogDepthMode,
    pub fog_depth: f32,
    pub ground_fog: bool,
    pub atmospheric_lighting: bool,
    pub bright_textures: bool,
    /// 117 HD brightness slider (`0..=50`, default `20` => neutral exposure `1.0`).
    pub brightness_level: f32,
    pub saturation: f32,
    pub contrast: f32,
    pub color_filter: ColorFilterMode,
    pub colorblind_mode: ColorBlindMode,
    pub colorblind_intensity: f32,
    /// Resolved concrete season (`Summer`, `Autumn`, or `Winter`).
    pub seasonal_theme: SeasonalTheme,
    pub seasonal_foliage: bool,
    pub daylight_cycle: DaylightCycleMode,
    pub latitude: f32,
    pub longitude: f32,
    /// `0.0..=2.0`, default `1.0` (`hd.nightBrightness` / 100.0).
    pub night_brightness: f32,
    pub stars: StarMode,
    pub default_sky_rgb: Option<[u8; 3]>,
    pub override_sky: bool,
    /// Recording UTC epoch milliseconds used for real-time sun/moon & automatic season calculation.
    pub timestamp_utc_ms: i64,
    /// Resolved roof visibility settings (always copied from OSRS/RuneLite even in Vanilla mode).
    pub roofs: ResolvedRoofSettings,
    pub roof_label: String,
}

impl Default for ResolvedGraphicsProfile {
    fn default() -> Self {
        Self::vanilla()
    }
}

impl ResolvedGraphicsProfile {
    pub fn vanilla() -> Self {
        Self {
            renderer: ActiveRenderer::Vanilla,
            profile_label: "Vanilla".into(),
            draw_distance_tiles: 45.0,
            fog_depth_mode: FogDepthMode::Static,
            fog_depth: 0.0,
            ground_fog: false,
            atmospheric_lighting: false,
            bright_textures: false,
            brightness_level: 20.0,
            saturation: 1.0,
            contrast: 1.0,
            color_filter: ColorFilterMode::None,
            colorblind_mode: ColorBlindMode::None,
            colorblind_intensity: 1.0,
            seasonal_theme: SeasonalTheme::Summer,
            seasonal_foliage: false,
            daylight_cycle: DaylightCycleMode::Off,
            latitude: 40.7128,
            longitude: -74.0060,
            night_brightness: 1.0,
            stars: StarMode::Off,
            default_sky_rgb: None,
            override_sky: false,
            timestamp_utc_ms: current_utc_millis(),
            roofs: ResolvedRoofSettings::default(),
            roof_label: "Selective".into(),
        }
    }

    pub fn is_vanilla(&self) -> bool {
        self.renderer == ActiveRenderer::Vanilla
            && self.colorblind_mode == ColorBlindMode::None
            && self.color_filter == ColorFilterMode::None
    }

    pub fn is_hd117(&self) -> bool {
        self.renderer == ActiveRenderer::Hd117
    }

    pub fn has_post_processing(&self) -> bool {
        (self.saturation - 1.0).abs() > 0.005
            || (self.contrast - 1.0).abs() > 0.005
            || self.color_filter != ColorFilterMode::None
            || (self.colorblind_mode != ColorBlindMode::None && self.colorblind_intensity > 0.005)
    }

    pub fn exposure_scale(&self) -> f32 {
        // Map 117 HD brightness2 (0..50, default 20) so default 20 = 1.00x (matching real 117 HD),
        // spanning ~0.78..1.33.
        (0.78 + (self.brightness_level.clamp(0.0, 50.0) / 50.0) * 0.55).clamp(0.72, 1.40)
    }

    /// Resolve a `GraphicsConfig` against the user's local RuneLite profile and a recording timestamp.
    pub fn resolve(cfg: &GraphicsConfig, recording_utc_ms: Option<i64>) -> Self {
        let ts_ms = recording_utc_ms.unwrap_or_else(current_utc_millis);
        let rl_dir_override = cfg.runelite_dir.as_deref().map(Path::new);
        let rl = load_runelite_profile_properties(rl_dir_override, cfg.profile_name.as_deref());
        let props = rl.as_ref().map(|(_, m)| m);
        let (roofs, roof_label) = resolve_roof_settings(cfg.roofs, rl_dir_override, props);

        if !cfg.is_active() || cfg.mode == GraphicsMode::Vanilla {
            let mut v = Self::vanilla();
            v.timestamp_utc_ms = ts_ms;
            v.roofs = roofs;
            v.roof_label = roof_label;
            if let Some(cb) = cfg.colorblind_override {
                v.colorblind_mode = cb;
            }
            return v;
        }

        let profile_name = rl
            .as_ref()
            .map(|(n, _)| n.as_str())
            .unwrap_or("defaults");

        let hd_enabled = props
            .and_then(|p| parse_bool_prop(p, "runelite.hdplugin"))
            .unwrap_or(false);
        let gpu_enabled = props
            .and_then(|p| parse_bool_prop(p, "runelite.gpuplugin"))
            .unwrap_or(false);

        let renderer = match cfg.mode {
            GraphicsMode::Vanilla => ActiveRenderer::Vanilla,
            GraphicsMode::Gpu => ActiveRenderer::Gpu,
            GraphicsMode::Hd117 => ActiveRenderer::Hd117,
            GraphicsMode::Auto => {
                if hd_enabled {
                    ActiveRenderer::Hd117
                } else if gpu_enabled {
                    ActiveRenderer::Gpu
                } else if cfg.season.is_some() || cfg.daylight_cycle.is_some() {
                    ActiveRenderer::Hd117
                } else if cfg.fog_depth.is_some() || cfg.draw_distance.is_some() {
                    ActiveRenderer::Gpu
                } else {
                    // Fallback: if profile has hd.* keys even without explicit runelite.hdplugin flag,
                    // prefer Vanilla unless enabled; if user explicitly enabled graphics settings and has
                    // neither GPU nor HD enabled, stay Vanilla cleanly.
                    ActiveRenderer::Vanilla
                }
            }
        };

        let mut out = Self::vanilla();
        out.renderer = renderer;
        out.timestamp_utc_ms = ts_ms;
        out.roofs = roofs;
        out.roof_label = roof_label;

        match renderer {
            ActiveRenderer::Vanilla => {
                out.profile_label = format!("Vanilla ({})", profile_name);
            }
            ActiveRenderer::Gpu => {
                out.draw_distance_tiles = props
                    .and_then(|p| parse_f32_prop(p, "gpu.drawDistance"))
                    .unwrap_or(50.0)
                    .clamp(25.0, 90.0);
                out.fog_depth = props
                    .and_then(|p| parse_f32_prop(p, "gpu.fogDepth"))
                    .unwrap_or(0.0)
                    .clamp(0.0, 100.0);
                out.fog_depth_mode = if out.fog_depth > 0.0 {
                    FogDepthMode::Static
                } else {
                    FogDepthMode::None
                };
                out.bright_textures = props
                    .and_then(|p| parse_bool_prop(p, "gpu.brightTextures"))
                    .unwrap_or(false);
                if cfg.apply_colorblind {
                    out.colorblind_mode = props
                        .and_then(|p| p.get("gpu.colorBlindMode"))
                        .map(|s| parse_colorblind_mode(s))
                        .unwrap_or(ColorBlindMode::None);
                    out.colorblind_intensity = props
                        .and_then(|p| parse_f32_prop(p, "gpu.colorBlindIntensity"))
                        .unwrap_or(100.0)
                        .clamp(0.0, 100.0)
                        / 100.0;
                }
                out.profile_label = format!(
                    "GPU ({}, draw={}, fog={})",
                    profile_name, out.draw_distance_tiles as i32, out.fog_depth as i32
                );
            }
            ActiveRenderer::Hd117 => {
                out.draw_distance_tiles = props
                    .and_then(|p| parse_f32_prop(p, "hd.drawDistance"))
                    .unwrap_or(50.0)
                    .clamp(25.0, 184.0);
                out.fog_depth_mode = props
                    .and_then(|p| p.get("hd.fogDepthMode"))
                    .map(|s| parse_fog_depth_mode(s))
                    .unwrap_or(FogDepthMode::Dynamic);
                out.fog_depth = props
                    .and_then(|p| parse_f32_prop(p, "hd.fogDepth"))
                    .unwrap_or(5.0)
                    .clamp(0.0, 100.0);
                out.ground_fog = props
                    .and_then(|p| parse_bool_prop(p, "hd.groundFog"))
                    .unwrap_or(true);
                out.atmospheric_lighting = props
                    .and_then(|p| parse_bool_prop(p, "hd.atmosphericLighting"))
                    .unwrap_or(true);
                out.brightness_level = props
                    .and_then(|p| parse_f32_prop(p, "hd.brightness2"))
                    .unwrap_or(20.0)
                    .clamp(0.0, 50.0);
                out.saturation = props
                    .and_then(|p| p.get("hd.saturation"))
                    .map(|s| parse_saturation(s))
                    .unwrap_or(1.0);
                out.contrast = props
                    .and_then(|p| p.get("hd.contrast"))
                    .map(|s| parse_contrast(s))
                    .unwrap_or(1.0);
                out.color_filter = props
                    .and_then(|p| p.get("hd.colorFilter"))
                    .map(|s| parse_color_filter(s))
                    .unwrap_or(ColorFilterMode::None);
                if cfg.apply_colorblind {
                    out.colorblind_mode = props
                        .and_then(|p| p.get("hd.colorBlindMode"))
                        .map(|s| parse_colorblind_mode(s))
                        .unwrap_or(ColorBlindMode::None);
                    out.colorblind_intensity = props
                        .and_then(|p| parse_f32_prop(p, "hd.colorBlindnessIntensity"))
                        .unwrap_or(100.0)
                        .clamp(0.0, 100.0)
                        / 100.0;
                }
                let raw_season = props
                    .and_then(|p| p.get("hd.seasonalTheme"))
                    .map(|s| parse_seasonal_theme(s))
                    .unwrap_or(SeasonalTheme::Automatic);
                let hemisphere = props
                    .and_then(|p| p.get("hd.seasonalHemisphere"))
                    .map(|s| parse_hemisphere(s))
                    .unwrap_or(SeasonalHemisphere::Northern);
                out.seasonal_theme = resolve_season(raw_season, hemisphere, ts_ms);
                out.seasonal_foliage = props
                    .and_then(|p| parse_bool_prop(p, "hd.seasonalFoliage"))
                    .unwrap_or(true);
                out.daylight_cycle = props
                    .and_then(|p| p.get("hd.daylightCycle"))
                    .map(|s| parse_daylight_cycle(s))
                    .unwrap_or(DaylightCycleMode::Default);
                out.latitude = props
                    .and_then(|p| parse_f32_prop(p, "hd.latitudeDegrees"))
                    .unwrap_or(40.7128)
                    .clamp(-89.5, 89.5);
                out.longitude = props
                    .and_then(|p| parse_f32_prop(p, "hd.longitudeDegrees"))
                    .unwrap_or(-74.0060)
                    .clamp(-180.0, 180.0);
                out.night_brightness = props
                    .and_then(|p| parse_f32_prop(p, "hd.nightBrightness"))
                    .unwrap_or(100.0)
                    .clamp(0.0, 200.0)
                    / 100.0;
                out.stars = props
                    .and_then(|p| p.get("hd.stars"))
                    .map(|s| parse_star_mode(s))
                    .unwrap_or(StarMode::Realistic);
                out.override_sky = props
                    .and_then(|p| parse_bool_prop(p, "hd.overrideSky"))
                    .unwrap_or(false);
                out.default_sky_rgb = props
                    .and_then(|p| p.get("hd.defaultSkyColor"))
                    .and_then(|s| parse_default_sky_color(s));
            }
        }

        // Apply explicit overrides from config/CLI on top of RuneLite profile settings.
        if let Some(s) = cfg.season {
            let hemisphere = props
                .and_then(|p| p.get("hd.seasonalHemisphere"))
                .map(|v| parse_hemisphere(v))
                .unwrap_or(SeasonalHemisphere::Northern);
            out.seasonal_theme = resolve_season(s, hemisphere, ts_ms);
        }
        if let Some(dc) = cfg.daylight_cycle {
            out.daylight_cycle = dc;
        }
        if let Some(fd) = cfg.fog_depth {
            out.fog_depth = (fd as f32).clamp(0.0, 100.0);
            out.fog_depth_mode = if fd == 0 {
                FogDepthMode::None
            } else {
                FogDepthMode::Static
            };
        }
        if let Some(dd) = cfg.draw_distance {
            out.draw_distance_tiles = (dd as f32).clamp(25.0, 184.0);
        }
        if let Some(cb) = cfg.colorblind_override {
            out.colorblind_mode = cb;
            out.colorblind_intensity = 1.0;
        }

        if out.renderer == ActiveRenderer::Hd117 {
            out.profile_label = format!(
                "117 HD ({}, season={:?}, daylight={:?}, draw={})",
                profile_name,
                out.seasonal_theme,
                out.daylight_cycle,
                out.draw_distance_tiles as i32
            );
        }

        out
    }
}

/// Summarize what RuneLite graphics plugin & settings are detected on this PC (for `quickstart` UI).
pub fn describe_detected_runelite_graphics(cfg: &GraphicsConfig) -> String {
    let probe = GraphicsConfig {
        enabled: Some(true),
        ..cfg.clone()
    };
    let resolved = ResolvedGraphicsProfile::resolve(&probe, None);
    resolved.profile_label
}

// ---------------------------------------------------------------------------
// RuneLite profiles2 & Java .properties loader
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
struct ProfilesIndex {
    #[serde(default)]
    profiles: Vec<ProfileEntry>,
}

#[derive(Debug, Deserialize)]
struct ProfileEntry {
    id: i64,
    name: String,
    #[serde(default)]
    active: bool,
}

pub fn default_runelite_dir() -> Option<PathBuf> {
    crate::platform::user_home_dir().map(|h| h.join(".runelite"))
}

/// Parse OSRS `ClientPreferences` binary (`preferences.dat`) and return `roofsHidden`.
///
/// Format across OSRS client versions 2..=24:
/// - `byte[0]`: preference format version (live OSRS currently uses `13`)
/// - `byte[1]`: `roofsHidden` boolean (`1` = always hide roofs, `0` = selective roofs)
pub fn parse_osrs_preferences_roofs_hidden(bytes: &[u8]) -> Option<bool> {
    if bytes.len() < 2 {
        return None;
    }
    let version = bytes[0];
    if !(2..=24).contains(&version) {
        return None;
    }
    match bytes[1] {
        0 => Some(false),
        1 => Some(true),
        _ => None,
    }
}

/// Locate and read the user's OSRS `preferences.dat` `roofsHidden` setting from RuneLite's
/// jagexcache (`~/.runelite/jagexcache/oldschool/LIVE/preferences.dat`) or the standard home
/// jagexcache (`~/jagexcache/oldschool/LIVE/preferences.dat`), preferring the newest copy.
pub fn read_osrs_preferences_roofs_hidden(runelite_dir_override: Option<&Path>) -> Option<bool> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Some(rl_dir) = runelite_dir_override
        .map(Path::to_path_buf)
        .or_else(default_runelite_dir)
    {
        candidates.push(rl_dir.join("jagexcache").join("oldschool").join("LIVE").join("preferences.dat"));
    }
    if runelite_dir_override.is_none() {
        if let Some(home) = crate::platform::user_home_dir() {
            candidates.push(home.join("jagexcache").join("oldschool").join("LIVE").join("preferences.dat"));
        }
    }

    let mut existing: Vec<(SystemTime, PathBuf)> = candidates
        .into_iter()
        .filter(|p| p.is_file())
        .map(|p| {
            let mtime = fs::metadata(&p)
                .and_then(|m| m.modified())
                .unwrap_or(UNIX_EPOCH);
            (mtime, p)
        })
        .collect();
    existing.sort_by_key(|a| std::cmp::Reverse(a.0));

    for (_, path) in existing {
        if let Ok(mut f) = fs::File::open(&path) {
            let mut buf = Vec::new();
            if f.by_ref().take(65_536).read_to_end(&mut buf).is_ok() {
                if let Some(hidden) = parse_osrs_preferences_roofs_hidden(&buf) {
                    return Some(hidden);
                }
            }
        }
    }
    None
}

/// Resolve roof visibility settings from `RoofMode`, local OSRS `preferences.dat`, and
/// RuneLite's `Roof Removal` plugin properties.
pub fn resolve_roof_settings(
    mode: RoofMode,
    runelite_dir_override: Option<&Path>,
    props: Option<&HashMap<String, String>>,
) -> (ResolvedRoofSettings, String) {
    match mode {
        RoofMode::Hide => (
            ResolvedRoofSettings {
                hide_all: true,
                remove_above_player: true,
                remove_between_camera: true,
            },
            "Hide (forced)".into(),
        ),
        RoofMode::Selective => (
            ResolvedRoofSettings {
                hide_all: false,
                remove_above_player: true,
                remove_between_camera: true,
            },
            "Selective (forced)".into(),
        ),
        RoofMode::Show => (
            ResolvedRoofSettings {
                hide_all: false,
                remove_above_player: false,
                remove_between_camera: false,
            },
            "Show (forced)".into(),
        ),
        RoofMode::Auto => {
            if read_osrs_preferences_roofs_hidden(runelite_dir_override) == Some(true) {
                return (
                    ResolvedRoofSettings {
                        hide_all: true,
                        remove_above_player: true,
                        remove_between_camera: true,
                    },
                    "Hide (OSRS in-game)".into(),
                );
            }
            let roof_plugin = props
                .and_then(|p| parse_bool_prop(p, "runelite.roofremovalplugin"))
                .unwrap_or(false);
            if roof_plugin {
                let remove_above_player = props
                    .and_then(|p| parse_bool_prop(p, "roofremoval.removePosition"))
                    .unwrap_or(true);
                let remove_between_camera = props
                    .and_then(|p| parse_bool_prop(p, "roofremoval.removeBetween"))
                    .unwrap_or(true);
                return (
                    ResolvedRoofSettings {
                        hide_all: false,
                        remove_above_player,
                        remove_between_camera,
                    },
                    "Selective (RuneLite Roof Removal)".into(),
                );
            }
            (
                ResolvedRoofSettings {
                    hide_all: false,
                    remove_above_player: true,
                    remove_between_camera: true,
                },
                "Selective (OSRS default)".into(),
            )
        }
    }
}

fn load_runelite_profile_properties(
    runelite_dir_override: Option<&Path>,
    profile_name_override: Option<&str>,
) -> Option<(String, HashMap<String, String>)> {
    let rl_dir = runelite_dir_override
        .map(Path::to_path_buf)
        .or_else(default_runelite_dir)?;
    let profiles2 = rl_dir.join("profiles2");

    if profiles2.is_dir() {
        // 1. Consult profiles.json for the active (or requested) profile.
        let index_path = profiles2.join("profiles.json");
        if let Ok(raw) = fs::read_to_string(&index_path) {
            if let Ok(idx) = serde_json::from_str::<ProfilesIndex>(&raw) {
                let chosen = if let Some(wanted) = profile_name_override {
                    idx.profiles
                        .iter()
                        .find(|p| p.name.eq_ignore_ascii_case(wanted))
                } else {
                    idx.profiles
                        .iter()
                        .find(|p| p.active && p.name != "$rsprofile")
                        .or_else(|| idx.profiles.iter().find(|p| p.name != "$rsprofile"))
                };
                if let Some(entry) = chosen {
                    let fname = format!("{}-{}.properties", entry.name, entry.id);
                    let prop_path = profiles2.join(&fname);
                    if let Ok(map) = parse_properties_file(&prop_path) {
                        return Some((entry.name.clone(), map));
                    }
                }
            }
        }

        // 2. Fallback: pick most recently modified non-$rsprofile `.properties` file.
        let mut candidates: Vec<(SystemTime, PathBuf)> = Vec::new();
        if let Ok(rd) = fs::read_dir(&profiles2) {
            for ent in rd.flatten() {
                let p = ent.path();
                if p.extension().and_then(|e| e.to_str()) != Some("properties") {
                    continue;
                }
                let fname = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
                if fname.starts_with("$rsprofile") {
                    continue;
                }
                if let Some(wanted) = profile_name_override {
                    if !fname
                        .to_ascii_lowercase()
                        .starts_with(&wanted.to_ascii_lowercase())
                    {
                        continue;
                    }
                }
                let mtime = ent
                    .metadata()
                    .and_then(|m| m.modified())
                    .unwrap_or(UNIX_EPOCH);
                candidates.push((mtime, p));
            }
        }
        candidates.sort_by_key(|a| std::cmp::Reverse(a.0));
        for (_, p) in candidates {
            if let Ok(map) = parse_properties_file(&p) {
                let label = p
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("profile")
                    .to_string();
                return Some((label, map));
            }
        }
    }

    // 3. Legacy RuneLite settings.properties fallback.
    let legacy = rl_dir.join("settings.properties");
    if legacy.is_file() {
        if let Ok(map) = parse_properties_file(&legacy) {
            return Some(("settings".into(), map));
        }
    }
    None
}

pub fn parse_properties_file(path: &Path) -> std::io::Result<HashMap<String, String>> {
    let f = fs::File::open(path)?;
    let mut raw = String::new();
    f.take(MAX_PROPERTIES_BYTES).read_to_string(&mut raw)?;
    Ok(parse_properties_str(&raw))
}

pub fn parse_properties_str(raw: &str) -> HashMap<String, String> {
    let mut map = HashMap::new();
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') || trimmed.starts_with('!') {
            continue;
        }
        if let Some((k, v)) = split_java_property(trimmed) {
            map.insert(unescape_java_prop(k.trim()), unescape_java_prop(v.trim()));
        }
    }
    map
}

fn split_java_property(line: &str) -> Option<(&str, &str)> {
    let bytes = line.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'\\' {
            i += 2;
            continue;
        }
        if bytes[i] == b'=' || bytes[i] == b':' {
            return Some((&line[..i], &line[i + 1..]));
        }
        i += 1;
    }
    None
}

fn unescape_java_prop(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            if let Some(next) = chars.next() {
                match next {
                    'n' => out.push('\n'),
                    'r' => out.push('\r'),
                    't' => out.push('\t'),
                    other => out.push(other),
                }
            }
        } else {
            out.push(c);
        }
    }
    out
}

fn parse_bool_prop(map: &HashMap<String, String>, key: &str) -> Option<bool> {
    match map.get(key)?.trim().to_ascii_lowercase().as_str() {
        "true" | "1" | "yes" | "on" => Some(true),
        "false" | "0" | "no" | "off" => Some(false),
        _ => None,
    }
}

fn parse_f32_prop(map: &HashMap<String, String>, key: &str) -> Option<f32> {
    map.get(key)?
        .trim()
        .parse::<f32>()
        .ok()
        .filter(|v| v.is_finite())
}

fn parse_fog_depth_mode(s: &str) -> FogDepthMode {
    match s.trim().to_ascii_uppercase().as_str() {
        "NONE" | "OFF" => FogDepthMode::None,
        "USER_DEFINED" | "STATIC" => FogDepthMode::Static,
        _ => FogDepthMode::Dynamic,
    }
}

fn parse_saturation(s: &str) -> f32 {
    match s.trim().to_ascii_uppercase().as_str() {
        "HIGHEST" => 1.2,
        "HIGHER" => 1.1,
        "LOWER" => 0.9,
        "LOWEST" => 0.8,
        "NONE" => 0.0,
        _ => 1.0,
    }
}

fn parse_contrast(s: &str) -> f32 {
    match s.trim().to_ascii_uppercase().as_str() {
        "HIGHER" => 1.1,
        "HIGHEST" => 1.05,
        "LOWER" => 0.95,
        "LOWEST" => 0.9,
        _ => 1.0,
    }
}

fn parse_color_filter(s: &str) -> ColorFilterMode {
    match s.trim().to_ascii_uppercase().as_str() {
        "GREYSCALE" | "GRAYSCALE" => ColorFilterMode::Greyscale,
        "SEPIA" => ColorFilterMode::Sepia,
        "HIGH_CONTRAST" => ColorFilterMode::HighContrast,
        _ => ColorFilterMode::None,
    }
}

fn parse_colorblind_mode(s: &str) -> ColorBlindMode {
    match s.trim().to_ascii_uppercase().as_str() {
        "PROTANOPE" | "PROTAN" => ColorBlindMode::Protanope,
        "DEUTERANOPE" | "DEUTERAN" => ColorBlindMode::Deuteranope,
        "TRITANOPE" | "TRITAN" => ColorBlindMode::Tritanope,
        _ => ColorBlindMode::None,
    }
}

fn parse_seasonal_theme(s: &str) -> SeasonalTheme {
    match s.trim().to_ascii_uppercase().as_str() {
        "SUMMER" => SeasonalTheme::Summer,
        "AUTUMN" | "FALL" => SeasonalTheme::Autumn,
        "WINTER" => SeasonalTheme::Winter,
        _ => SeasonalTheme::Automatic,
    }
}

fn parse_hemisphere(s: &str) -> SeasonalHemisphere {
    match s.trim().to_ascii_uppercase().as_str() {
        "SOUTHERN" | "SOUTH" => SeasonalHemisphere::Southern,
        _ => SeasonalHemisphere::Northern,
    }
}

fn parse_daylight_cycle(s: &str) -> DaylightCycleMode {
    match s.trim().to_ascii_uppercase().as_str() {
        "OFF" => DaylightCycleMode::Off,
        "REAL_TIME" | "REALTIME" | "REAL-TIME" => DaylightCycleMode::RealTime,
        "DAWN" => DaylightCycleMode::Dawn,
        "SUNRISE" => DaylightCycleMode::Sunrise,
        "DAY" => DaylightCycleMode::Day,
        "SUNSET" => DaylightCycleMode::Sunset,
        "DUSK" => DaylightCycleMode::Dusk,
        "NIGHT" => DaylightCycleMode::Night,
        _ => DaylightCycleMode::Default,
    }
}

fn parse_star_mode(s: &str) -> StarMode {
    match s.trim().to_ascii_uppercase().as_str() {
        "OFF" | "NONE" => StarMode::Off,
        "CLASSIC" => StarMode::Classic,
        _ => StarMode::Realistic,
    }
}

fn parse_default_sky_color(s: &str) -> Option<[u8; 3]> {
    match s.trim().to_ascii_uppercase().as_str() {
        "DEFAULT" => Some([184, 214, 255]),
        "CAVERN" | "BLACK" => Some([0, 0, 0]),
        "RUNELITE" | "OSRS" => None,
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Timestamp & seasonal calendar helpers (zero external dependencies)
// ---------------------------------------------------------------------------

pub fn current_utc_millis() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(1_735_689_600_000)
}

/// Parse an RFC-3339 / ISO-8601 UTC timestamp like `"2026-12-30T00:09:26.123Z"` to Unix epoch ms.
pub fn parse_iso8601_utc_ms(raw: &str) -> Option<i64> {
    let s = raw.trim();
    if s.len() < 19 {
        return None;
    }
    let year: i64 = s.get(0..4)?.parse().ok()?;
    let month: u32 = s.get(5..7)?.parse().ok()?;
    let day: u32 = s.get(8..10)?.parse().ok()?;
    let hour: u32 = s.get(11..13)?.parse().ok()?;
    let min: u32 = s.get(14..16)?.parse().ok()?;
    let sec: u32 = s.get(17..19)?.parse().ok()?;
    if !(1..=12).contains(&month) || !(1..=31).contains(&day) || hour > 23 || min > 59 || sec > 60 {
        return None;
    }

    let mut ms: i64 = 0;
    let rest = &s[19..];
    let tz_part = if let Some(after_dot) = rest.strip_prefix('.') {
        let digits: String = after_dot.chars().take_while(|c| c.is_ascii_digit()).collect();
        if !digits.is_empty() {
            let padded = format!("{:0<3}", &digits[..digits.len().min(3)]);
            ms = padded.parse::<i64>().ok()?;
        }
        &after_dot[digits.len()..]
    } else {
        rest
    };

    let tz_offset_secs: i64 = if tz_part.is_empty() || tz_part == "Z" || tz_part == "z" {
        0
    } else if tz_part.len() >= 6 && (tz_part.starts_with('+') || tz_part.starts_with('-')) {
        let sign = if tz_part.starts_with('-') { -1 } else { 1 };
        let th: i64 = tz_part.get(1..3)?.parse().ok()?;
        let tm: i64 = tz_part.get(4..6)?.parse().ok()?;
        sign * (th * 3600 + tm * 60)
    } else {
        0
    };

    let days = days_from_civil(year, month, day);
    let secs = days * 86_400 + (hour as i64) * 3600 + (min as i64) * 60 + (sec as i64) - tz_offset_secs;
    Some(secs * 1000 + ms)
}

/// Howard Hinnant's civil-from-days / days-from-civil algorithm (days since 1970-01-01).
fn days_from_civil(y: i64, m: u32, d: u32) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let mp = if m > 2 { m as i64 - 3 } else { m as i64 + 9 };
    let doy = (153 * mp + 2) / 5 + d as i64 - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

/// Return UTC calendar month (`1..=12`) from Unix epoch milliseconds.
pub fn utc_month_from_ms(ms: i64) -> u32 {
    let z = ms.div_euclid(86_400_000) + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    m.clamp(1, 12) as u32
}

/// Resolve `SeasonalTheme::Automatic` to concrete `Summer` / `Autumn` / `Winter` matching `HdPlugin.java`.
pub fn resolve_season(
    theme: SeasonalTheme,
    hemisphere: SeasonalHemisphere,
    utc_ms: i64,
) -> SeasonalTheme {
    if theme != SeasonalTheme::Automatic {
        return theme;
    }
    let month = utc_month_from_ms(utc_ms);
    match hemisphere {
        SeasonalHemisphere::Northern => match month {
            9..=11 => SeasonalTheme::Autumn,
            12 | 1 | 2 => SeasonalTheme::Winter,
            _ => SeasonalTheme::Summer,
        },
        SeasonalHemisphere::Southern => match month {
            3..=5 => SeasonalTheme::Autumn,
            6..=8 => SeasonalTheme::Winter,
            _ => SeasonalTheme::Summer,
        },
    }
}

// ---------------------------------------------------------------------------
// Embedded 117 HD BSD-2-Clause environments, areas & sky presets
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
struct Hd117Bundle {
    #[serde(default)]
    overworld_boxes: Vec<[i32; 6]>,
    #[serde(default)]
    snowless_boxes: Vec<[i32; 6]>,
    #[serde(default)]
    sky_presets: Vec<SkyPresetDef>,
    #[serde(default)]
    environments: Vec<EnvDef>,
}

#[derive(Debug, Clone, Deserialize)]
struct SkyStop {
    altitude: f32,
    color: String,
}

#[derive(Debug, Clone, Deserialize)]
struct SkyProfileDef {
    #[serde(default)]
    zenith: Vec<SkyStop>,
    #[serde(default)]
    horizon: Vec<SkyStop>,
    #[serde(default, rename = "sunGlow")]
    sun_glow: Vec<SkyStop>,
}

#[derive(Debug, Clone, Deserialize)]
struct SkyPresetDef {
    name: String,
    #[serde(default)]
    parent: Option<String>,
    #[serde(default, rename = "sunAngles")]
    sun_angles: Option<[f32; 2]>,
    #[serde(default, rename = "moonAngles")]
    moon_angles: Option<[f32; 2]>,
    #[serde(default, rename = "nightAmbientColor")]
    night_ambient_color: Option<String>,
    #[serde(default, rename = "nightHorizonColor")]
    night_horizon_color: Option<String>,
    #[serde(default, rename = "moonDiskColor")]
    moon_disk_color: Option<String>,
    #[serde(default, rename = "moonDirectionalColor")]
    moon_directional_color: Option<String>,
    #[serde(default, rename = "hideMoon")]
    hide_moon: Option<bool>,
    #[serde(default)]
    profile: Option<SkyProfileDef>,
}

#[derive(Debug, Clone, Deserialize)]
struct EnvDef {
    key: String,
    #[serde(default)]
    ow: bool,
    #[serde(default)]
    boxes: Vec<[i32; 6]>,
    #[serde(default)]
    amb_col: Option<[f32; 3]>,
    #[serde(default)]
    amb_str: Option<f32>,
    #[serde(default)]
    dir_col: Option<[f32; 3]>,
    #[serde(default)]
    dir_str: Option<f32>,
    #[serde(default)]
    fog_col: Option<[f32; 3]>,
    #[serde(default)]
    fog_depth: Option<f32>,
    #[serde(default)]
    gf_op: Option<f32>,
    #[serde(default)]
    gf_start: Option<f32>,
    #[serde(default)]
    gf_end: Option<f32>,
    #[serde(default)]
    sun: Option<[f32; 2]>,
    #[serde(default)]
    night_exp: Option<f32>,
    #[serde(default)]
    no_sky_ovr: bool,
    #[serde(default)]
    hide_skybox: bool,
    #[serde(default)]
    underwater: bool,
    #[serde(default)]
    sky: Option<String>,
}

struct Hd117Database {
    overworld_boxes: Vec<[i32; 6]>,
    snowless_boxes: Vec<[i32; 6]>,
    sky_presets: HashMap<String, SkyPresetDef>,
    environments: Vec<EnvDef>,
    overworld: Option<EnvDef>,
    autumn: Option<EnvDef>,
    winter: Option<EnvDef>,
}

static HD117_DB: OnceLock<Hd117Database> = OnceLock::new();

fn hd117_db() -> &'static Hd117Database {
    HD117_DB.get_or_init(|| {
        let mut gz = GzDecoder::new(HD117_ENVS_GZ);
        let mut raw = Vec::new();
        let _ = gz.read_to_end(&mut raw);
        let bundle: Hd117Bundle = serde_json::from_slice(&raw).unwrap_or(Hd117Bundle {
            overworld_boxes: Vec::new(),
            snowless_boxes: Vec::new(),
            sky_presets: Vec::new(),
            environments: Vec::new(),
        });
        let sky_presets = bundle
            .sky_presets
            .into_iter()
            .map(|p| (p.name.to_ascii_uppercase(), p))
            .collect();
        let overworld = bundle
            .environments
            .iter()
            .find(|e| e.key == "OVERWORLD")
            .cloned();
        let autumn = bundle
            .environments
            .iter()
            .find(|e| e.key == "AUTUMN")
            .cloned();
        let winter = bundle
            .environments
            .iter()
            .find(|e| e.key == "WINTER")
            .cloned();
        Hd117Database {
            overworld_boxes: bundle.overworld_boxes,
            snowless_boxes: bundle.snowless_boxes,
            sky_presets,
            environments: bundle.environments,
            overworld,
            autumn,
            winter,
        }
    })
}

fn boxes_contain(boxes: &[[i32; 6]], wx: i32, wy: i32, plane: i32) -> bool {
    boxes.iter().any(|b| {
        wx >= b[0] && wx <= b[3] && wy >= b[1] && wy <= b[4] && plane >= b[2] && plane <= b[5]
    })
}

// ---------------------------------------------------------------------------
// Resolved per-scene environment, sky dome, lighting & seasonal color rules
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct ResolvedSceneGraphics {
    pub renderer: ActiveRenderer,
    pub env_key: String,
    pub is_overworld: bool,
    pub is_underwater: bool,
    pub hide_vanilla_skybox: bool,
    pub allow_seasonal_snow: bool,
    pub allow_seasonal_foliage: bool,
    pub seasonal_theme: SeasonalTheme,
    pub fog_rgb: [u8; 3],
    /// Dedicated ground-fog color (preserves moody dark swamp/cave fog like Morytania `#1E314B`
    /// even when a bright daytime sky dome is active overhead).
    pub ground_fog_rgb: [u8; 3],
    pub fog_start: f32,
    pub fog_end: f32,
    pub fog_density: f32,
    pub ground_fog_opacity: f32,
    pub ground_fog_start: f32,
    pub ground_fog_end: f32,
    pub bright_textures: bool,
    /// Active atmospheric + directional lighting (present in 117 HD mode when enabled).
    pub lighting: Option<SceneLighting>,
    /// Active procedural sky dome (present in 117 HD overworld when daylight cycle is active).
    pub sky_dome: Option<SkyDome>,
    /// Post-processing grading settings (applied to 3D scene before HUD).
    pub post: PostProcessSettings,
}

#[derive(Debug, Clone, Copy)]
pub struct PostProcessSettings {
    pub saturation: f32,
    pub contrast: f32,
    pub color_filter: ColorFilterMode,
    pub colorblind_mode: ColorBlindMode,
    pub colorblind_intensity: f32,
    pub dither: bool,
}

impl Default for PostProcessSettings {
    fn default() -> Self {
        Self {
            saturation: 1.0,
            contrast: 1.0,
            color_filter: ColorFilterMode::None,
            colorblind_mode: ColorBlindMode::None,
            colorblind_intensity: 0.0,
            dither: false,
        }
    }
}

impl PostProcessSettings {
    pub fn is_noop(&self) -> bool {
        !self.dither
            && (self.saturation - 1.0).abs() <= 0.005
            && (self.contrast - 1.0).abs() <= 0.005
            && self.color_filter == ColorFilterMode::None
            && (self.colorblind_mode == ColorBlindMode::None || self.colorblind_intensity <= 0.005)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct SceneLighting {
    /// Linear sRGB ambient irradiance (already normalized relative to midday Overworld = ~1.0).
    pub ambient_lin: [f32; 3],
    /// Linear sRGB directional sun/moon irradiance.
    pub directional_lin: [f32; 3],
    /// Linear sRGB upward sky hemisphere bounce.
    pub sky_bounce_lin: [f32; 3],
    /// Normalized world-space direction TOWARD the directional light (`-Y` is up in OSRS).
    pub light_dir: [f32; 3],
    /// Exposure multiplier combining brightness slider and night exposure.
    pub exposure: f32,
}

impl SceneLighting {
    /// Apply calibrated linear-space atmospheric + directional lighting to an OSRS vertex sRGB color.
    #[inline]
    pub fn shade_srgb(&self, srgb: [u8; 3], world_normal: [f32; 3]) -> [u8; 3] {
        let al = [
            srgb_u8_to_linear(srgb[0]),
            srgb_u8_to_linear(srgb[1]),
            srgb_u8_to_linear(srgb[2]),
        ];
        // Smooth half-Lambert directional response so shadowed faces stay rich instead of crushing flat black.
        let ndotl = (world_normal[0] * self.light_dir[0]
            + world_normal[1] * self.light_dir[1]
            + world_normal[2] * self.light_dir[2])
            .clamp(-1.0, 1.0);
        let diff = (ndotl * 0.55 + 0.45).clamp(0.08, 1.0);
        let sky_up = (-world_normal[1]).clamp(0.0, 1.0);

        let mut out = [0u8; 3];
        for i in 0..3 {
            let irr = self.ambient_lin[i]
                + self.directional_lin[i] * diff
                + self.sky_bounce_lin[i] * sky_up;
            let lit = (al[i] * irr * self.exposure).max(0.0);
            // Soft highlight rolloff (Reinhard-extended) preserves snow & sunset color without harsh clipping.
            let mapped = soft_filmic(lit);
            out[i] = linear_to_srgb_u8(mapped);
        }
        out
    }

    /// Shade an RGB texture tint (`0..=255` per channel) from vertex luminance + directional/ambient RGB light.
    #[inline]
    pub fn shade_texture_rgb(&self, luma: u8, world_normal: [f32; 3]) -> [u8; 3] {
        let al = srgb_u8_to_linear(luma);
        let ndotl = (world_normal[0] * self.light_dir[0]
            + world_normal[1] * self.light_dir[1]
            + world_normal[2] * self.light_dir[2])
            .clamp(-1.0, 1.0);
        let diff = (ndotl * 0.55 + 0.45).clamp(0.08, 1.0);
        let sky_up = (-world_normal[1]).clamp(0.0, 1.0);
        let mut out = [0u8; 3];
        for (i, o) in out.iter_mut().enumerate() {
            let irr = self.ambient_lin[i]
                + self.directional_lin[i] * diff
                + self.sky_bounce_lin[i] * sky_up;
            *o = linear_to_srgb_u8(soft_filmic((al * irr * self.exposure).max(0.0)));
        }
        out
    }
}

/// Procedural 117 HD sky dome parameters (evaluated per sky pixel & per distant fogged vertex).
#[derive(Debug, Clone)]
pub struct SkyDome {
    /// Unit vector pointing toward the sun in OSRS world space (`-Y` is up).
    pub sun_dir: [f32; 3],
    pub sun_alt_deg: f32,
    /// Unit vector pointing toward the moon in OSRS world space (`-Y` is up).
    pub moon_dir: [f32; 3],
    pub moon_alt_deg: f32,
    pub moon_illum: f32,
    pub hide_moon: bool,
    pub zenith_lin: [f32; 3],
    pub horizon_lin: [f32; 3],
    pub sun_glow_lin: [f32; 3],
    pub night_horizon_lin: [f32; 3],
    pub night_ambient_lin: [f32; 3],
    pub moon_disk_lin: [f32; 3],
    pub moon_dir_lin: [f32; 3],
    pub stars: StarMode,
}

impl SkyDome {
    /// Evaluate 117 HD sky color along normalized OSRS world view ray `view_dir` (`-Y` is up).
    #[inline]
    pub fn sample_srgb(&self, view_dir: [f32; 3], include_celestials: bool) -> [u8; 3] {
        let lin = self.sample_linear(view_dir, include_celestials);
        [
            linear_to_srgb_u8(soft_filmic(lin[0])),
            linear_to_srgb_u8(soft_filmic(lin[1])),
            linear_to_srgb_u8(soft_filmic(lin[2])),
        ]
    }

    #[inline]
    pub fn sample_linear(&self, view_dir: [f32; 3], include_celestials: bool) -> [f32; 3] {
        // In OSRS world coords, -Y is up.
        let up = (-view_dir[1]).clamp(-1.0, 1.0);
        let sun_up = (-self.sun_dir[1]).clamp(-1.0, 1.0);

        let vh_len = (view_dir[0] * view_dir[0] + view_dir[2] * view_dir[2]).sqrt();
        let sh_len = (self.sun_dir[0] * self.sun_dir[0] + self.sun_dir[2] * self.sun_dir[2]).sqrt();
        let sun_facing = if vh_len > 1e-4 && sh_len > 1e-4 {
            ((view_dir[0] * self.sun_dir[0] + view_dir[2] * self.sun_dir[2]) / (vh_len * sh_len))
                * smoothstep(0.0, 0.35, vh_len)
        } else {
            0.0
        };
        let sun_side = smoothstep(0.0, 1.0, (sun_facing + 1.0) * 0.5);
        let zenith_blend = smoothstep(-0.1, 0.72, up);

        let sun_alt_pos = sun_up.max(0.0);
        let daytime = smoothstep(0.0, 0.64, sun_alt_pos);
        let dark_dim = mix_f32(0.7, 1.0, smoothstep(0.0, 0.34, sun_alt_pos));
        let night_fade = smoothstep(-18.0, 0.0, self.sun_alt_deg);

        let mut col = [0.0f32; 3];
        for (i, c) in col.iter_mut().enumerate() {
            let dark_side = mix_f32(self.zenith_lin[i] * dark_dim, self.horizon_lin[i], daytime);
            let mut horizon = mix_f32(dark_side, self.horizon_lin[i], sun_side);
            horizon = mix_f32(self.zenith_lin[i] + self.night_horizon_lin[i], horizon, night_fade);
            *c = mix_f32(horizon, self.zenith_lin[i], zenith_blend);
        }

        // Solar atmospheric scatter / sunset glow along horizon
        let glow_y = -sun_alt_pos;
        let glow_len =
            (self.sun_dir[0] * self.sun_dir[0] + glow_y * glow_y + self.sun_dir[2] * self.sun_dir[2])
                .sqrt()
                .max(1e-4);
        let glow_dir = [
            self.sun_dir[0] / glow_len,
            glow_y / glow_len,
            self.sun_dir[2] / glow_len,
        ];
        let sun_dot = (view_dir[0] * glow_dir[0]
            + view_dir[1] * glow_dir[1]
            + view_dir[2] * glow_dir[2])
            .max(0.0);
        if sun_dot > 0.0 {
            let s2 = sun_dot * sun_dot;
            let s4 = s2 * s2;
            let s8 = s4 * s4;
            let s32 = s8 * s8 * s8 * s8;
            let s128 = s32 * s32 * s32 * s32;
            let glow_k = s128 * 0.40 + s32 * 0.25 + s8 * 0.15 + s2 * sun_dot * sun_dot.sqrt() * 0.08;
            for (c, &g) in col.iter_mut().zip(self.sun_glow_lin.iter()) {
                *c += g * glow_k;
            }
        }

        if include_celestials {
            // Crisp sun disk when above horizon
            if self.sun_alt_deg > -1.0 {
                let d = view_dir[0] * self.sun_dir[0]
                    + view_dir[1] * self.sun_dir[1]
                    + view_dir[2] * self.sun_dir[2];
                let disk = smoothstep(0.9990, 0.99945, d) * smoothstep(-1.0, 1.5, self.sun_alt_deg);
                if disk > 0.0 {
                    for (c, &g) in col.iter_mut().zip(self.sun_glow_lin.iter()) {
                        *c += g * (disk * 2.2);
                    }
                }
            }

            // Starfield at twilight/night (deterministic spatial hash on celestial dome)
            let star_vis = (1.0 - smoothstep(-12.0, -2.0, self.sun_alt_deg))
                * smoothstep(0.02, 0.22, up);
            if star_vis > 0.01 && self.stars != StarMode::Off {
                let density = if self.stars == StarMode::Classic {
                    140.0
                } else {
                    210.0
                };
                let gx = (view_dir[0] * density).floor() as i32;
                let gy = (view_dir[1] * density).floor() as i32;
                let gz = (view_dir[2] * density).floor() as i32;
                let h = hash_i32_3(gx, gy, gz);
                let threshold = if self.stars == StarMode::Classic {
                    0.9965
                } else {
                    0.9945
                };
                let hf = (h & 0xFFFF) as f32 / 65535.0;
                if hf > threshold {
                    let bright = ((hf - threshold) / (1.0 - threshold)).powi(2) * star_vis * 0.85;
                    let tint = ((h >> 16) & 0xFF) as f32 / 255.0;
                    // Subtle warm-to-blue star color variation
                    col[0] += bright * mix_f32(0.82, 1.0, tint);
                    col[1] += bright * 0.94;
                    col[2] += bright * mix_f32(1.0, 0.80, tint);
                }
            }

            // Moon disk & soft moonlight halo
            if !self.hide_moon && self.moon_alt_deg > -2.0 {
                let md = view_dir[0] * self.moon_dir[0]
                    + view_dir[1] * self.moon_dir[1]
                    + view_dir[2] * self.moon_dir[2];
                let moon_vis = smoothstep(-2.0, 2.5, self.moon_alt_deg)
                    * mix_f32(1.0, 0.25, smoothstep(-2.0, 12.0, self.sun_alt_deg));
                if md > 0.96 && moon_vis > 0.01 {
                    let halo = ((md - 0.96) / 0.04).powi(4) * 0.14 * self.moon_illum * moon_vis;
                    let disk = smoothstep(0.9992, 0.99955, md) * (0.35 + 0.65 * self.moon_illum) * moon_vis;
                    for (c, &m) in col.iter_mut().zip(self.moon_disk_lin.iter()) {
                        *c += m * (halo + disk * 1.15);
                    }
                }
            }
        }

        col
    }
}

/// Resolve complete per-scene visual settings for a recording scene at world position `(wx, wy, plane)`.
pub fn resolve_scene_graphics(
    profile: &ResolvedGraphicsProfile,
    world_x: i32,
    world_y: i32,
    plane: i32,
    is_instance: bool,
    recorded_sky_color: u32,
    place_id: &str,
) -> ResolvedSceneGraphics {
    let base_sky = if recorded_sky_color != 0 {
        [
            ((recorded_sky_color >> 16) & 0xFF) as u8,
            ((recorded_sky_color >> 8) & 0xFF) as u8,
            (recorded_sky_color & 0xFF) as u8,
        ]
    } else if is_instance || place_id.contains("instance") {
        [14, 10, 12]
    } else {
        [132, 166, 206]
    };

    let post = PostProcessSettings {
        saturation: profile.saturation,
        contrast: profile.contrast,
        color_filter: profile.color_filter,
        colorblind_mode: profile.colorblind_mode,
        colorblind_intensity: profile.colorblind_intensity,
        dither: profile.renderer == ActiveRenderer::Hd117,
    };

    if profile.renderer == ActiveRenderer::Vanilla {
        return ResolvedSceneGraphics {
            renderer: ActiveRenderer::Vanilla,
            env_key: "VANILLA".into(),
            is_overworld: !is_instance,
            is_underwater: false,
            hide_vanilla_skybox: false,
            allow_seasonal_snow: false,
            allow_seasonal_foliage: false,
            seasonal_theme: SeasonalTheme::Summer,
            fog_rgb: base_sky,
            ground_fog_rgb: base_sky,
            fog_start: 2800.0,
            fog_end: 5800.0,
            fog_density: 0.0,
            ground_fog_opacity: 0.0,
            ground_fog_start: -200.0,
            ground_fog_end: -500.0,
            bright_textures: false,
            lighting: None,
            sky_dome: None,
            post,
        };
    }

    if profile.renderer == ActiveRenderer::Gpu {
        let draw_world = (profile.draw_distance_tiles.clamp(25.0, 90.0)) * 128.0;
        let (fog_start, fog_end, fog_density) = if profile.fog_depth <= 0.0 {
            (draw_world * 0.90, draw_world, 0.0)
        } else {
            let depth_world = (profile.fog_depth.clamp(1.0, 100.0) * 128.0).min(draw_world * 0.92);
            ((draw_world - depth_world).max(600.0), draw_world, 0.0)
        };
        return ResolvedSceneGraphics {
            renderer: ActiveRenderer::Gpu,
            env_key: "GPU".into(),
            is_overworld: !is_instance,
            is_underwater: false,
            hide_vanilla_skybox: false,
            allow_seasonal_snow: false,
            allow_seasonal_foliage: false,
            seasonal_theme: SeasonalTheme::Summer,
            fog_rgb: base_sky,
            ground_fog_rgb: base_sky,
            fog_start,
            fog_end,
            fog_density,
            ground_fog_opacity: 0.0,
            ground_fog_start: -200.0,
            ground_fog_end: -500.0,
            bright_textures: profile.bright_textures,
            lighting: None,
            sky_dome: None,
            post,
        };
    }

    // 117 HD resolution
    let db = hd117_db();
    let matched = db
        .environments
        .iter()
        .find(|e| !e.boxes.is_empty() && boxes_contain(&e.boxes, world_x, world_y, plane));

    let is_ow_coord = !is_instance && boxes_contain(&db.overworld_boxes, world_x, world_y, plane);
    let in_snowless = boxes_contain(&db.snowless_boxes, world_x, world_y, plane);

    // Resolve `OVERWORLD` to active seasonal environment (`WINTER` / `AUTUMN` / `OVERWORLD`).
    let seasonal_env = match profile.seasonal_theme {
        SeasonalTheme::Winter => db.winter.as_ref().or(db.overworld.as_ref()),
        SeasonalTheme::Autumn => db.autumn.as_ref().or(db.overworld.as_ref()),
        _ => db.overworld.as_ref(),
    };

    let env: Option<&EnvDef> = match matched {
        Some(e) if e.key == "OVERWORLD" => seasonal_env,
        Some(e) => Some(e),
        None if is_ow_coord => seasonal_env,
        None => None,
    };

    let is_overworld = env.map(|e| e.ow).unwrap_or(is_ow_coord) && !is_instance;
    let is_underwater = env.map(|e| e.underwater).unwrap_or(false);
    let hide_vanilla_skybox = env.map(|e| e.hide_skybox).unwrap_or(false);
    let env_key = env
        .map(|e| e.key.clone())
        .unwrap_or_else(|| if is_overworld { "OVERWORLD".into() } else { "DEFAULT".into() });

    let allow_seasonal_snow = is_overworld
        && !in_snowless
        && !is_underwater
        && matches!(
            env_key.as_str(),
            "OVERWORLD" | "WINTER" | "AUTUMN" | "VARROCK" | "LUMBRIDGE" | "FALADOR" | "KOUREND"
        );
    let allow_seasonal_foliage =
        profile.seasonal_foliage && is_overworld && !in_snowless && !is_underwater;

    // Resolve fog color (preserve explicit regional fog colors like Morytania/Wilderness/TzHaar!)
    let has_regional_fog = env.and_then(|e| e.fog_col).is_some()
        && !matches!(env_key.as_str(), "OVERWORLD" | "WINTER" | "AUTUMN");
    let mut fog_rgb = if let Some(fc) = env.and_then(|e| e.fog_col) {
        if profile.override_sky && !env.map(|e| e.no_sky_ovr).unwrap_or(false) {
            profile.default_sky_rgb.unwrap_or(base_sky)
        } else {
            srgb_f32_to_u8(fc)
        }
    } else if is_overworld {
        profile.default_sky_rgb.unwrap_or(base_sky)
    } else {
        base_sky
    };
    let mut ground_fog_rgb = fog_rgb;

    // Resolve fog distances (117 HD `fog.glsl`)
    let draw_world = profile.draw_distance_tiles.clamp(25.0, 64.0) * 128.0;
    let eff_fog_depth = match profile.fog_depth_mode {
        FogDepthMode::None => 0.0,
        FogDepthMode::Static => profile.fog_depth * 10.0,
        FogDepthMode::Dynamic => {
            if profile.atmospheric_lighting {
                env.and_then(|e| e.fog_depth).unwrap_or(if is_overworld { 6.5 } else { 25.0 })
            } else {
                profile.fog_depth * 10.0
            }
        }
    };
    let (fog_start, fog_end, fog_density) = if eff_fog_depth <= 0.01 {
        (draw_world * 0.90, draw_world, 0.0)
    } else {
        let clamped_draw = draw_world.min(64.0 * 128.0);
        let mult = (eff_fog_depth / 1000.0).clamp(0.0, 1.0);
        let start = (0.35 - mult * 0.30) * clamped_draw;
        (start, draw_world, (eff_fog_depth / 100.0).clamp(0.02, 2.0))
    };

    let (ground_fog_opacity, ground_fog_start, ground_fog_end) =
        if profile.ground_fog && profile.atmospheric_lighting && !is_underwater {
            (
                env.and_then(|e| e.gf_op).unwrap_or(0.0).clamp(0.0, 0.75),
                env.and_then(|e| e.gf_start).unwrap_or(-200.0),
                env.and_then(|e| e.gf_end).unwrap_or(-500.0),
            )
        } else {
            (0.0, -200.0, -500.0)
        };

    // Resolve daylight cycle & procedural sky dome (active on Overworld surfaces when cycle != Off)
    let cycle_active = is_overworld
        && !is_underwater
        && profile.daylight_cycle != DaylightCycleMode::Off;

    let sky_dome = if cycle_active {
        let preset_name = env
            .and_then(|e| e.sky.as_deref())
            .unwrap_or("GIELINOR");
        Some(build_sky_dome(db, preset_name, profile, env))
    } else {
        None
    };

    if let Some(ref dome) = sky_dome {
        // Sync fallback horizon fog RGB with the sky dome unless the region has a distinct dark
        // atmospheric fog color (like Morytania swamp or Wilderness).
        let horiz_ray = [dome.sun_dir[0], 0.0, dome.sun_dir[2]];
        let hl = (horiz_ray[0] * horiz_ray[0] + horiz_ray[2] * horiz_ray[2]).sqrt();
        let ray = if hl > 1e-4 {
            [horiz_ray[0] / hl, -0.05, horiz_ray[2] / hl]
        } else {
            [0.0, -0.05, 1.0]
        };
        let sky_horiz = dome.sample_srgb(ray, false);
        if !has_regional_fog {
            fog_rgb = sky_horiz;
            ground_fog_rgb = sky_horiz;
        } else {
            // Gently tint regional swamp/wilderness fog darker at night while preserving its mood.
            let night_k = 1.0 - smoothstep(-14.0, 6.0, dome.sun_alt_deg);
            for c in &mut ground_fog_rgb {
                *c = ((*c as f32) * mix_f32(1.0, 0.55, night_k)) as u8;
            }
            for (f, (&gf, &sh)) in fog_rgb
                .iter_mut()
                .zip(ground_fog_rgb.iter().zip(sky_horiz.iter()))
            {
                *f = mix_f32(gf as f32, sh as f32, 0.35) as u8;
            }
        }
    }

    // Resolve atmospheric + directional scene lighting
    let lighting = if profile.atmospheric_lighting || sky_dome.is_some() {
        Some(build_scene_lighting(profile, env, sky_dome.as_ref(), fog_rgb))
    } else {
        None
    };

    ResolvedSceneGraphics {
        renderer: ActiveRenderer::Hd117,
        env_key,
        is_overworld,
        is_underwater,
        hide_vanilla_skybox,
        allow_seasonal_snow,
        allow_seasonal_foliage,
        seasonal_theme: profile.seasonal_theme,
        fog_rgb,
        ground_fog_rgb,
        fog_start,
        fog_end,
        fog_density,
        ground_fog_opacity,
        ground_fog_start,
        ground_fog_end,
        bright_textures: false,
        lighting,
        sky_dome,
        post,
    }
}

fn build_sky_dome(
    db: &Hd117Database,
    env_preset_name: &str,
    profile: &ResolvedGraphicsProfile,
    env: Option<&EnvDef>,
) -> SkyDome {
    let base_preset = db
        .sky_presets
        .get(&env_preset_name.to_ascii_uppercase())
        .or_else(|| db.sky_presets.get("GIELINOR"));
    let gielinor = db.sky_presets.get("GIELINOR");

    let fixed_preset_name = match profile.daylight_cycle {
        DaylightCycleMode::Dawn => Some("DAWN"),
        DaylightCycleMode::Sunrise => Some("SUNRISE"),
        DaylightCycleMode::Day => Some("DAY"),
        DaylightCycleMode::Sunset => Some("SUNSET"),
        DaylightCycleMode::Dusk => Some("DUSK"),
        DaylightCycleMode::Night => Some("NIGHT"),
        _ => None,
    };

    let (sun_alt_deg, sun_az_deg) = if let Some(name) = fixed_preset_name {
        db.sky_presets
            .get(name)
            .and_then(|p| p.sun_angles)
            .map(|a| (a[0], a[1]))
            .unwrap_or((52.0, 235.0))
    } else if profile.daylight_cycle == DaylightCycleMode::RealTime {
        let (alt, az) = sun_position_rad(
            profile.timestamp_utc_ms,
            profile.latitude as f64,
            profile.longitude as f64,
        );
        (alt.to_degrees() as f32, az.to_degrees() as f32)
    } else if let Some(a) = base_preset.and_then(|p| p.sun_angles) {
        (a[0], a[1])
    } else if let Some(a) = env.and_then(|e| e.sun) {
        (a[0], a[1])
    } else {
        (52.0, 235.0)
    };

    let (moon_alt_deg, moon_az_deg, moon_illum) = if let Some(ma) =
        base_preset.and_then(|p| p.moon_angles)
    {
        (ma[0], ma[1], 1.0)
    } else if profile.daylight_cycle == DaylightCycleMode::RealTime {
        let (malt, maz) = moon_position_rad(
            profile.timestamp_utc_ms,
            profile.latitude as f64,
            profile.longitude as f64,
        );
        let illum = moon_illumination_fraction(profile.timestamp_utc_ms);
        (malt.to_degrees() as f32, maz.to_degrees() as f32, illum)
    } else {
        // Default scenic moon position opposite the sun during fixed night/dusk presets.
        let alt = if sun_alt_deg < 0.0 { 32.0 } else { -30.0 };
        (alt, (sun_az_deg + 165.0).rem_euclid(360.0), 0.85)
    };

    let sky_profile = base_preset
        .and_then(|p| p.profile.as_ref())
        .or_else(|| {
            base_preset
                .and_then(|p| p.parent.as_deref())
                .and_then(|par| db.sky_presets.get(&par.to_ascii_uppercase()))
                .and_then(|p| p.profile.as_ref())
        })
        .or_else(|| gielinor.and_then(|p| p.profile.as_ref()));

    let zenith_lin = sky_profile
        .map(|sp| sample_sky_curve_linear(&sp.zenith, sun_alt_deg))
        .unwrap_or([0.10, 0.25, 0.55]);
    let horizon_lin = sky_profile
        .map(|sp| sample_sky_curve_linear(&sp.horizon, sun_alt_deg))
        .unwrap_or([0.30, 0.38, 0.52]);
    let sun_glow_lin = sky_profile
        .map(|sp| sample_sky_curve_linear(&sp.sun_glow, sun_alt_deg))
        .unwrap_or([1.0, 0.96, 0.85]);

    let night_horizon_hex = base_preset
        .and_then(|p| p.night_horizon_color.as_deref())
        .or_else(|| gielinor.and_then(|p| p.night_horizon_color.as_deref()))
        .unwrap_or("#548DFF");
    let nh_base = hex_to_linear(night_horizon_hex);
    let night_horizon_lin = [nh_base[0] * 0.035, nh_base[1] * 0.035, nh_base[2] * 0.035];

    let night_ambient_hex = base_preset
        .and_then(|p| p.night_ambient_color.as_deref())
        .or_else(|| gielinor.and_then(|p| p.night_ambient_color.as_deref()))
        .unwrap_or("#94B8FF");
    let night_ambient_lin = hex_to_linear(night_ambient_hex);

    let moon_disk_hex = base_preset
        .and_then(|p| p.moon_disk_color.as_deref())
        .or_else(|| gielinor.and_then(|p| p.moon_disk_color.as_deref()))
        .unwrap_or("#C8D8FF");
    let moon_disk_lin = hex_to_linear(moon_disk_hex);

    let moon_dir_hex = base_preset
        .and_then(|p| p.moon_directional_color.as_deref())
        .or_else(|| gielinor.and_then(|p| p.moon_directional_color.as_deref()))
        .unwrap_or(moon_disk_hex);
    let moon_dir_lin = hex_to_linear(moon_dir_hex);

    SkyDome {
        sun_dir: alt_az_to_world_dir(sun_alt_deg, sun_az_deg),
        sun_alt_deg,
        moon_dir: alt_az_to_world_dir(moon_alt_deg, moon_az_deg),
        moon_alt_deg,
        moon_illum,
        hide_moon: base_preset.and_then(|p| p.hide_moon).unwrap_or(false),
        zenith_lin,
        horizon_lin,
        sun_glow_lin,
        night_horizon_lin,
        night_ambient_lin,
        moon_disk_lin,
        moon_dir_lin,
        stars: profile.stars,
    }
}

fn build_scene_lighting(
    profile: &ResolvedGraphicsProfile,
    env: Option<&EnvDef>,
    dome: Option<&SkyDome>,
    fog_rgb: [u8; 3],
) -> SceneLighting {
    // Base environment ambient/directional color tints.
    // 117 HD stores artistic RGB tints (e.g. Winter [143, 202, 255] or Autumn HDR [296, 246, 177]).
    // Passing them raw through `pow(2.4)` crushes warm channels (Red -> 0.27) and makes daytime snow
    // and wooden/earth textures look dreary and dark. Normalize tint luminance to 1.0 and blend gently
    // toward neutral white so environments keep their color character without darkening warm hues.
    let norm_tint = |raw: [f32; 3], chroma_strength: f32| -> [f32; 3] {
        let max_c = raw[0].max(raw[1]).max(raw[2]).max(1.0);
        let n = [
            (raw[0] / max_c).clamp(0.0, 1.0),
            (raw[1] / max_c).clamp(0.0, 1.0),
            (raw[2] / max_c).clamp(0.0, 1.0),
        ];
        let tinted = [
            mix_f32(1.0, n[0], chroma_strength),
            mix_f32(1.0, n[1], chroma_strength),
            mix_f32(1.0, n[2], chroma_strength),
        ];
        let lum = (0.2126 * tinted[0] + 0.7152 * tinted[1] + 0.0722 * tinted[2]).max(0.2);
        [tinted[0] / lum, tinted[1] / lum, tinted[2] / lum]
    };

    let raw_amb_col = env
        .and_then(|e| e.amb_col)
        .map(|c| norm_tint(c, 0.45))
        .unwrap_or([0.92, 0.98, 1.08]);
    let raw_amb_str = env.and_then(|e| e.amb_str).unwrap_or(1.0).max(0.0);
    let raw_dir_col = env
        .and_then(|e| e.dir_col)
        .map(|c| norm_tint(c, 0.55))
        .unwrap_or([1.02, 1.00, 0.97]);
    let raw_dir_str = env.and_then(|e| e.dir_str).unwrap_or(2.0).max(0.0);
    let night_exp = env.and_then(|e| e.night_exp).unwrap_or(1.0).clamp(0.5, 2.5);
    let is_ow_seasonal = env
        .map(|e| matches!(e.key.as_str(), "OVERWORLD" | "WINTER" | "AUTUMN"))
        .unwrap_or(false);

    // Calibrate ambient/directional balance:
    // - Overworld seasonal presets (OVERWORLD 1+4, WINTER 3.5+1.5, AUTUMN 0.3+1.7) preserve each
    //   season's ambient-vs-sun contrast while anchoring midday total irradiance cleanly at ~1.25
    //   (so Winter snow & Autumn fields stay bright like real 117 HD instead of going dim grey).
    // - Underground / moody regional environments keep their native darker ratio.
    let (amb_scale, dir_scale) = if is_ow_seasonal {
        let total = (raw_amb_str + raw_dir_str).max(0.1);
        let amb_frac = (raw_amb_str / total).clamp(0.32, 0.68);
        let dir_frac = 1.0 - amb_frac;
        (1.06 * amb_frac, 1.06 * dir_frac)
    } else {
        (
            (raw_amb_str / 2.6).clamp(0.16, 1.25),
            (raw_dir_str / 3.6).clamp(0.0, 1.25),
        )
    };

    let mut ambient_lin = [
        raw_amb_col[0] * amb_scale,
        raw_amb_col[1] * amb_scale,
        raw_amb_col[2] * amb_scale,
    ];
    let mut directional_lin = [
        raw_dir_col[0] * dir_scale,
        raw_dir_col[1] * dir_scale,
        raw_dir_col[2] * dir_scale,
    ];
    let mut sky_bounce_lin = [
        srgb_u8_to_linear(fog_rgb[0]) * 0.22,
        srgb_u8_to_linear(fog_rgb[1]) * 0.22,
        srgb_u8_to_linear(fog_rgb[2]) * 0.22,
    ];

    let mut light_dir = env
        .and_then(|e| e.sun)
        .map(|a| alt_az_to_world_dir(a[0], a[1]))
        .unwrap_or_else(|| alt_az_to_world_dir(52.0, 235.0));

    let mut exposure = profile.exposure_scale();

    if let Some(d) = dome {
        let day_factor = smoothstep(-8.0, 16.0, d.sun_alt_deg);
        let twilight = smoothstep(-14.0, 2.0, d.sun_alt_deg) * (1.0 - smoothstep(2.0, 20.0, d.sun_alt_deg));
        let night_factor = 1.0 - smoothstep(-16.0, 4.0, d.sun_alt_deg);

        // Blend directional light between sun (day/sunset) and cool moon (night).
        if d.sun_alt_deg >= -4.0 {
            light_dir = d.sun_dir;
            let sun_fade = smoothstep(-4.0, 8.0, d.sun_alt_deg);
            for (i, dl) in directional_lin.iter_mut().enumerate() {
                // Sunset/sunrise pulls directional color warmly toward the sky's sunGlow curve.
                let sun_tinted = mix_f32(raw_dir_col[i], d.sun_glow_lin[i], (twilight * 0.85 + 0.15).min(1.0));
                *dl = sun_tinted * dir_scale * sun_fade;
            }
        } else {
            light_dir = if d.moon_alt_deg > 4.0 {
                d.moon_dir
            } else {
                alt_az_to_world_dir(38.0, 210.0)
            };
            let moon_str = (0.16 + 0.22 * d.moon_illum) * (0.45 + 0.55 * profile.night_brightness);
            for (dl, &mc) in directional_lin.iter_mut().zip(d.moon_dir_lin.iter()) {
                *dl = mc * moon_str;
            }
        }

        // Shift ambient smoothly into deep night indigo while preserving playability via nightBrightness.
        let night_floor = (0.18 + 0.26 * profile.night_brightness) * night_exp.sqrt();
        for i in 0..3 {
            let night_amb = d.night_ambient_lin[i] * night_floor;
            let dusk_amb = mix_f32(ambient_lin[i], d.horizon_lin[i] * 0.85, twilight * 0.50);
            ambient_lin[i] = mix_f32(night_amb, dusk_amb, day_factor);
            sky_bounce_lin[i] = mix_f32(
                d.zenith_lin[i] * 0.28 + [0.04, 0.06, 0.12][i] * profile.night_brightness,
                d.horizon_lin[i] * 0.28,
                day_factor,
            );
        }

        // Keep dark nights gently boosted so compressed Discord MP4s never turn unreadable black.
        exposure *= mix_f32(1.0, (0.82 + 0.38 * profile.night_brightness).clamp(0.60, 1.38), night_factor);
    }

    // Ensure total irradiance never goes pitch-black on dark caves/underground defaults.
    let avg_irr = (ambient_lin[0] + ambient_lin[1] + ambient_lin[2]) / 3.0
        + (directional_lin[0] + directional_lin[1] + directional_lin[2]) / 3.0;
    if avg_irr < 0.26 {
        let boost = 0.26 / avg_irr.max(0.05);
        for i in 0..3 {
            ambient_lin[i] *= boost;
            directional_lin[i] *= boost;
        }
    }

    SceneLighting {
        ambient_lin,
        directional_lin,
        sky_bounce_lin,
        light_dir,
        exposure,
    }
}

// ---------------------------------------------------------------------------
// Seasonal ground tile & foliage HSL transforms (117 HD Winter / Autumn)
// ---------------------------------------------------------------------------

/// OSRS Index 9 texture IDs corresponding to tree/bush foliage (`117HD` `materials.json`).
const FOLIAGE_TEXTURE_IDS: &[i16] = &[8, 30, 33, 41, 60, 89, 90, 211, 212, 213, 214];

/// Transform a Jagex 16-bit HSL terrain vertex color for 117 HD Winter snow / Autumn meadows.
#[inline]
pub fn apply_seasonal_tile_hsl(
    hsl: u16,
    tex_id: i32,
    scene_gfx: &ResolvedSceneGraphics,
) -> u16 {
    if !scene_gfx.allow_seasonal_snow || tex_id >= 0 {
        return hsl;
    }
    let h = ((hsl >> 10) & 0x3F) as i32;
    let s = ((hsl >> 7) & 0x7) as i32;
    let l = (hsl & 0x7F) as i32;

    match scene_gfx.seasonal_theme {
        SeasonalTheme::Winter => {
            // 117 HD `WINTER_GRASS` / `WINTER_DIRT` / `WINTER_GRUNGE` rule:
            // Cover green/olive grass broadly (`h = 10..=26, l = 3..=96`) so shaded grass never
            // punches dark holes into snow hills, and gently snow-cover lighter earth (`h = 6..=9, l >= 14`).
            let is_grass = (10..=26).contains(&h) && s >= 2 && (3..=96).contains(&l);
            let is_earth = (6..=9).contains(&h) && s >= 2 && (14..=96).contains(&l);
            if is_grass || is_earth {
                let snow_l = (82 + ((l - 3).max(0) * 32) / 93).clamp(82, 114);
                // Cool subtle ice-white hue (38, sat 1 for shaded slopes, 0 for bright snow)
                let snow_s = if snow_l < 98 { 1 } else { 0 };
                let snow_h = if snow_s > 0 { 38 } else { 0 };
                ((snow_h as u16) << 10) | ((snow_s as u16) << 7) | (snow_l as u16)
            } else {
                hsl
            }
        }
        SeasonalTheme::Autumn => {
            // Warm autumn grass shift: pull lush greens (hue 14..=25) gently toward olive-gold.
            if (14..=25).contains(&h) && s >= 2 && (16..=92).contains(&l) {
                let new_h = (h - 4).clamp(8, 22) as u16;
                let new_s = s.min(6) as u16;
                let new_l = (l - 2).max(12) as u16;
                (new_h << 10) | (new_s << 7) | new_l
            } else {
                hsl
            }
        }
        _ => hsl,
    }
}

/// Returns `true` if an OSRS `ObjectDef.name` represents a tree, bush, or hedge affected by seasonal foliage.
pub fn is_foliage_object_name(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    const KEYWORDS: &[&str] = &[
        "tree",
        "oak",
        "willow",
        "maple",
        "yew",
        "magic",
        "bush",
        "hedge",
        "plant",
        "shrub",
        "fern",
        "vine",
        "ivy",
        "leaves",
        "foliage",
        "sapling",
        "evergreen",
        "pine",
        "teak",
        "mahogany",
        "redwood",
        "celastrus",
        "blisterwood",
        "flower",
    ];
    KEYWORDS.iter().any(|k| lower.contains(k))
}

/// Returns `true` if an OSRS Index 9 texture ID is a foliage/leaf texture (`117HD` `materials.json`).
#[inline]
pub fn is_foliage_texture_id(tex_id: i16) -> bool {
    FOLIAGE_TEXTURE_IDS.contains(&tex_id)
}

/// Apply 117 HD Winter/Autumn seasonal tinting to a decoded foliage texture's RGBA pixels.
pub fn tint_seasonal_foliage_texture(
    src_pixels: &[[u8; 4]],
    scene_gfx: &ResolvedSceneGraphics,
) -> Vec<[u8; 4]> {
    let mut out = Vec::with_capacity(src_pixels.len());
    for &[r, g, b, a] in src_pixels {
        if a == 0 {
            out.push([r, g, b, 0]);
            continue;
        }
        let (h, s, v) = srgb_to_hsv(r as f32 / 255.0, g as f32 / 255.0, b as f32 / 255.0);
        // Only transform leafy green/yellow-green texels (hue 0.14..0.44, sat >= 0.15).
        let is_leaf = (0.14..=0.44).contains(&h) && s >= 0.15;
        if !is_leaf {
            out.push([r, g, b, a]);
            continue;
        }
        match scene_gfx.seasonal_theme {
            SeasonalTheme::Autumn => {
                // Shift green leaves into rich warm golden-orange autumn tones.
                let new_h = (0.04 + (h - 0.14) * 0.25).clamp(0.03, 0.12);
                let new_s = (s * 1.15).clamp(0.35, 0.92);
                let new_v = (v * 1.08).clamp(0.0, 1.0);
                let (nr, ng, nb) = hsv_to_srgb(new_h, new_s, new_v);
                out.push([
                    (nr * 255.0) as u8,
                    (ng * 255.0) as u8,
                    (nb * 255.0) as u8,
                    a,
                ]);
            }
            SeasonalTheme::Winter => {
                // Soft frost-dusted snowy leaves: lift dark shadows slightly and blend smoothly
                // into cool winter snow so zoomed-out tree canopies look cohesive instead of speckled.
                let snow_mix = smoothstep(0.20, 0.62, v);
                let fr = mix_f32(r as f32 * 0.82 + 24.0, 218.0, snow_mix);
                let fg = mix_f32(g as f32 * 0.88 + 28.0, 228.0, snow_mix);
                let fb = mix_f32(b as f32 * 1.00 + 38.0, 242.0, snow_mix);
                out.push([
                    fr.clamp(0.0, 255.0) as u8,
                    fg.clamp(0.0, 255.0) as u8,
                    fb.clamp(0.0, 255.0) as u8,
                    a,
                ]);
            }
            _ => out.push([r, g, b, a]),
        }
    }
    out
}

/// Apply 117 HD Winter/Autumn seasonal foliage recoloring to an UNTEXTURED scenery model's face HSL values.
pub fn apply_seasonal_foliage_to_model(
    face_colors: &mut [i16],
    face_textures: Option<&[i16]>,
    obj_name: &str,
    variant_seed: u32,
    scene_gfx: &ResolvedSceneGraphics,
) {
    if !scene_gfx.allow_seasonal_foliage {
        return;
    }
    if !matches!(
        scene_gfx.seasonal_theme,
        SeasonalTheme::Autumn | SeasonalTheme::Winter
    ) {
        return;
    }
    if !is_foliage_object_name(obj_name) {
        return;
    }
    let is_evergreen = {
        let lower = obj_name.to_ascii_lowercase();
        lower.contains("evergreen") || lower.contains("pine")
    };

    for (idx, fc) in face_colors.iter_mut().enumerate() {
        // Never overwrite textured faces' HSL (textured faces carry grayscale luminance, and foliage
        // textures are tinted directly in RGB via `tint_seasonal_foliage_texture`).
        if face_textures
            .and_then(|t| t.get(idx))
            .map(|&tid| tid >= 0)
            .unwrap_or(false)
        {
            continue;
        }
        let hsl = *fc as u16;
        let h = ((hsl >> 10) & 0x3F) as i32;
        let s = ((hsl >> 7) & 0x7) as i32;
        let l = (hsl & 0x7F) as i32;

        // Only recolor lush leafy green untextured faces (h=16..=26, s>=3 leaves brown/olive swamp tree trunks untouched!).
        if !(16..=26).contains(&h) || s < 3 {
            continue;
        }

        match scene_gfx.seasonal_theme {
            SeasonalTheme::Autumn => {
                if is_evergreen {
                    continue;
                }
                // Deterministic varied autumn canopy palette (gold, amber, orange, crimson).
                let target_h = match variant_seed % 4 {
                    0 => 9, // warm golden yellow
                    1 => 6, // rich amber-orange
                    2 => 4, // vibrant burnt orange
                    _ => 2, // deep autumn crimson
                };
                let new_s = (s + 1).clamp(3, 7) as u16;
                let new_l = (l + 2).clamp(18, 92) as u16;
                *fc = (((target_h as u16) << 10) | (new_s << 7) | new_l) as i16;
            }
            SeasonalTheme::Winter => {
                if is_evergreen {
                    // Frost-dusted pine needles
                    let new_s = (s - 1).max(1) as u16;
                    let new_l = (l + 18).min(104) as u16;
                    *fc = (((h as u16) << 10) | (new_s << 7) | new_l) as i16;
                } else {
                    // Snow-covered winter canopy (crisp frosty white preserving shading variation)
                    let new_l = (88 + ((l - 14).max(0) * 26) / 76).clamp(88, 114) as u16;
                    let new_s = if new_l < 100 { 1 } else { 0 };
                    let new_h = if new_s > 0 { 38 } else { 0 };
                    *fc = (((new_h as u16) << 10) | (new_s << 7) | new_l) as i16;
                }
            }
            _ => {}
        }
    }
}

// ---------------------------------------------------------------------------
// Post-processing color grading (117 HD output_transform.glsl + color_blindness.glsl)
// ---------------------------------------------------------------------------

pub fn apply_post_processing_rgb(rgb: &mut [u8], width: usize, height: usize, post: PostProcessSettings) {
    if post.is_noop() {
        return;
    }
    let do_sat_con =
        (post.saturation - 1.0).abs() > 0.005 || (post.contrast - 1.0).abs() > 0.005;
    let do_cb = post.colorblind_mode != ColorBlindMode::None && post.colorblind_intensity > 0.005;

    for y in 0..height {
        let row = y * width;
        for x in 0..width {
            let p3 = (row + x) * 3;
            let mut r = rgb[p3] as f32 * (1.0 / 255.0);
            let mut g = rgb[p3 + 1] as f32 * (1.0 / 255.0);
            let mut b = rgb[p3 + 2] as f32 * (1.0 / 255.0);

            if do_sat_con {
                let (h, mut s, mut v) = srgb_to_hsv(r, g, b);
                s = (s * post.saturation).clamp(0.0, 1.0);
                v = (0.5 + (v - 0.5) * post.contrast).clamp(0.0, 1.0);
                let (nr, ng, nb) = hsv_to_srgb(h, s, v);
                r = nr;
                g = ng;
                b = nb;
            }

            if do_cb {
                let (nr, ng, nb) =
                    daltonize_srgb(r, g, b, post.colorblind_mode, post.colorblind_intensity);
                r = nr;
                g = ng;
                b = nb;
            }

            match post.color_filter {
                ColorFilterMode::None => {}
                ColorFilterMode::Greyscale => {
                    let yv = 0.299 * r + 0.587 * g + 0.114 * b;
                    r = yv;
                    g = yv;
                    b = yv;
                }
                ColorFilterMode::Sepia => {
                    let nr = (r * 0.393 + g * 0.769 + b * 0.189).min(1.0);
                    let ng = (r * 0.349 + g * 0.686 + b * 0.168).min(1.0);
                    let nb = (r * 0.272 + g * 0.534 + b * 0.131).min(1.0);
                    r = nr;
                    g = ng;
                    b = nb;
                }
                ColorFilterMode::HighContrast => {
                    r = smoothstep(0.06, 0.94, r);
                    g = smoothstep(0.06, 0.94, g);
                    b = smoothstep(0.06, 0.94, b);
                }
            }

            if post.dither {
                let n = ((hash_i32_3(x as i32, y as i32, 17) & 0xFF) as f32 / 255.0 - 0.5) / 255.0;
                r += n;
                g += n;
                b += n;
            }

            rgb[p3] = (r.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            rgb[p3 + 1] = (g.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            rgb[p3 + 2] = (b.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
        }
    }
}

/// Exact Stanford / 117 HD Daltonization compensation (`color_blindness.glsl`).
fn daltonize_srgb(
    r: f32,
    g: f32,
    b: f32,
    mode: ColorBlindMode,
    intensity: f32,
) -> (f32, f32, f32) {
    // RGB -> LMS (column-major GLSL `color * rgb2lms` => dot product with each column)
    let l = r * 17.8824 + g * 43.5161 + b * 4.11935;
    let m = r * 3.45565 + g * 27.1554 + b * 3.86714;
    let s = r * 0.0299566 + g * 0.184309 + b * 1.46709;

    let (ls, ms, ss) = match mode {
        ColorBlindMode::Protanope => (2.02344 * m - 2.52581 * s, m, s),
        ColorBlindMode::Deuteranope => (l, 0.494207 * l + 1.24827 * s, s),
        ColorBlindMode::Tritanope => (l, m, -0.395913 * l + 0.801109 * m),
        ColorBlindMode::None => return (r, g, b),
    };

    // Inverse of rgb2lms
    let sr = ls * 0.080_944_45 - ms * 0.130_504_41 + ss * 0.116_721_07;
    let sg = -ls * 0.010_248_53 + ms * 0.054_019_33 - ss * 0.113_614_71;
    let sb = -ls * 0.000_365_30 - ms * 0.004_121_61 + ss * 0.693_511_4;

    let er = r - sr;
    let eg = g - sg;
    let eb = b - sb;

    let cr = 0.0;
    let cg = 0.7 * er + eg;
    let cb = 0.7 * er + eb;

    (
        (r + cr * intensity).clamp(0.0, 1.0),
        (g + cg * intensity).clamp(0.0, 1.0),
        (b + cb * intensity).clamp(0.0, 1.0),
    )
}

// ---------------------------------------------------------------------------
// Astronomical sun & moon position (117HD `AstronomyUtils.java` / suncalc)
// ---------------------------------------------------------------------------

/// Compute solar `(altitude_rad, azimuth_rad_clockwise_from_north)` from UTC epoch ms & lat/lon.
pub fn sun_position_rad(utc_ms: i64, lat_deg: f64, lon_deg: f64) -> (f64, f64) {
    let phi = lat_deg.to_radians();
    let lw = (-lon_deg).to_radians();
    let d = (utc_ms as f64 / DAY_MS) - 0.5 + J1970 - J2000;

    let m = (357.5291 + 0.98560028 * d).to_radians();
    let c = (1.9148 * m.sin() + 0.02 * (2.0 * m).sin() + 0.0003 * (3.0 * m).sin()).to_radians();
    let p = 102.9372_f64.to_radians();
    let l = m + c + p + std::f64::consts::PI;

    let dec = (OBLIQUITY_RAD.sin() * l.sin()).asin();
    let ra = (l.sin() * OBLIQUITY_RAD.cos()).atan2(l.cos());
    let h = ((280.16 + 360.9856235 * d).to_radians() - lw) - ra;

    let alt = (phi.sin() * dec.sin() + phi.cos() * dec.cos() * h.cos()).asin();
    let az = h.sin().atan2(h.cos() * phi.sin() - dec.tan() * phi.cos()) + std::f64::consts::PI;
    (alt + astro_refraction(alt), az.rem_euclid(std::f64::consts::TAU))
}

/// Compute lunar `(altitude_rad, azimuth_rad_clockwise_from_north)` from UTC epoch ms & lat/lon.
pub fn moon_position_rad(utc_ms: i64, lat_deg: f64, lon_deg: f64) -> (f64, f64) {
    let phi = lat_deg.to_radians();
    let lw = (-lon_deg).to_radians();
    let d = (utc_ms as f64 / DAY_MS) - 0.5 + J1970 - J2000;

    let big_l = (218.316 + 13.176396 * d).to_radians();
    let m = (134.963 + 13.064993 * d).to_radians();
    let f = (93.272 + 13.229350 * d).to_radians();
    let l = big_l + 6.289_f64.to_radians() * m.sin();
    let b = 5.128_f64.to_radians() * f.sin();

    let dec = (b.sin() * OBLIQUITY_RAD.cos() + b.cos() * OBLIQUITY_RAD.sin() * l.sin()).asin();
    let ra = (l.sin() * OBLIQUITY_RAD.cos() - b.tan() * OBLIQUITY_RAD.sin()).atan2(l.cos());
    let h = ((280.16 + 360.9856235 * d).to_radians() - lw) - ra;

    let alt = (phi.sin() * dec.sin() + phi.cos() * dec.cos() * h.cos()).asin();
    let az = h.sin().atan2(h.cos() * phi.sin() - dec.tan() * phi.cos()) + std::f64::consts::PI;
    (alt + astro_refraction(alt), az.rem_euclid(std::f64::consts::TAU))
}

/// Compute moon illumination fraction (`0.0` = new moon .. `1.0` = full moon).
pub fn moon_illumination_fraction(utc_ms: i64) -> f32 {
    let d = (utc_ms as f64 / DAY_MS) - 0.5 + J1970 - J2000;
    let sun_m = (357.5291 + 0.98560028 * d).to_radians();
    let c =
        (1.9148 * sun_m.sin() + 0.02 * (2.0 * sun_m).sin() + 0.0003 * (3.0 * sun_m).sin()).to_radians();
    let sun_l = sun_m + c + 102.9372_f64.to_radians() + std::f64::consts::PI;
    let sdec = (OBLIQUITY_RAD.sin() * sun_l.sin()).asin();
    let sra = (sun_l.sin() * OBLIQUITY_RAD.cos()).atan2(sun_l.cos());

    let moon_l0 = (218.316 + 13.176396 * d).to_radians();
    let moon_m = (134.963 + 13.064993 * d).to_radians();
    let moon_f = (93.272 + 13.229350 * d).to_radians();
    let ml = moon_l0 + 6.289_f64.to_radians() * moon_m.sin();
    let mb = 5.128_f64.to_radians() * moon_f.sin();
    let mdec = (mb.sin() * OBLIQUITY_RAD.cos() + mb.cos() * OBLIQUITY_RAD.sin() * ml.sin()).asin();
    let mra = (ml.sin() * OBLIQUITY_RAD.cos() - mb.tan() * OBLIQUITY_RAD.sin()).atan2(ml.cos());
    let mdist = 385_001.0 - 20_905.0 * moon_m.cos();

    let sdist = 149_598_000.0;
    let cos_phi = (sdec.sin() * mdec.sin() + sdec.cos() * mdec.cos() * (sra - mra).cos()).clamp(-1.0, 1.0);
    let phi = cos_phi.acos();
    let inc = (sdist * phi.sin()).atan2(mdist - sdist * phi.cos());
    (((1.0 + inc.cos()) * 0.5) as f32).clamp(0.0, 1.0)
}

fn astro_refraction(h: f64) -> f64 {
    let h = h.max(-std::f64::consts::PI / 180.0);
    0.0002967 / (h + 0.00312536 / (h + 0.08901179)).tan()
}

/// Convert celestial `(altitude_deg, azimuth_deg_cw_from_north)` to normalized OSRS world direction
/// (`+X` east, `-Y` up, `+Z` north).
#[inline]
pub fn alt_az_to_world_dir(alt_deg: f32, az_deg: f32) -> [f32; 3] {
    let alt = alt_deg.to_radians();
    let az = az_deg.to_radians();
    let cos_alt = alt.cos();
    [az.sin() * cos_alt, -alt.sin(), az.cos() * cos_alt]
}

// ---------------------------------------------------------------------------
// Color space & math utilities
// ---------------------------------------------------------------------------

fn sample_sky_curve_linear(stops: &[SkyStop], alt_deg: f32) -> [f32; 3] {
    if stops.is_empty() {
        return [0.2, 0.35, 0.6];
    }
    if alt_deg <= stops[0].altitude {
        return hex_to_linear(&stops[0].color);
    }
    for w in stops.windows(2) {
        if alt_deg <= w[1].altitude {
            let span = (w[1].altitude - w[0].altitude).max(1e-4);
            let t = ((alt_deg - w[0].altitude) / span).clamp(0.0, 1.0);
            let a = hex_to_linear(&w[0].color);
            let b = hex_to_linear(&w[1].color);
            return [
                mix_f32(a[0], b[0], t),
                mix_f32(a[1], b[1], t),
                mix_f32(a[2], b[2], t),
            ];
        }
    }
    hex_to_linear(&stops[stops.len() - 1].color)
}

fn hex_to_linear(hex: &str) -> [f32; 3] {
    let s = hex.trim().trim_start_matches('#');
    if s.len() == 6 {
        let r = u8::from_str_radix(&s[0..2], 16).unwrap_or(128);
        let g = u8::from_str_radix(&s[2..4], 16).unwrap_or(128);
        let b = u8::from_str_radix(&s[4..6], 16).unwrap_or(128);
        return [
            srgb_u8_to_linear(r),
            srgb_u8_to_linear(g),
            srgb_u8_to_linear(b),
        ];
    }
    [0.2, 0.3, 0.5]
}

#[inline]
fn srgb_f32_to_u8(c: [f32; 3]) -> [u8; 3] {
    [
        c[0].clamp(0.0, 255.0) as u8,
        c[1].clamp(0.0, 255.0) as u8,
        c[2].clamp(0.0, 255.0) as u8,
    ]
}

static SRGB_TO_LIN_LUT: OnceLock<[f32; 256]> = OnceLock::new();
static LIN_TO_SRGB_LUT: OnceLock<[u8; 4096]> = OnceLock::new();

#[inline]
fn srgb_u8_to_linear(v: u8) -> f32 {
    let lut = SRGB_TO_LIN_LUT.get_or_init(|| {
        let mut t = [0.0f32; 256];
        for (i, slot) in t.iter_mut().enumerate() {
            let n = i as f32 * (1.0 / 255.0);
            *slot = if n <= 0.04045 {
                n / 12.92
            } else {
                ((n + 0.055) / 1.055).powf(2.4)
            };
        }
        t
    });
    lut[v as usize]
}

#[inline]
fn linear_to_srgb_u8(v: f32) -> u8 {
    let lut = LIN_TO_SRGB_LUT.get_or_init(|| {
        let mut t = [0u8; 4096];
        for (i, slot) in t.iter_mut().enumerate() {
            let c = i as f32 * (1.0 / 4095.0);
            let s = if c <= 0.0031308 {
                c * 12.92
            } else {
                1.055 * c.powf(1.0 / 2.4) - 0.055
            };
            *slot = (s.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
        }
        t
    });
    let idx = (v.clamp(0.0, 1.0) * 4095.0 + 0.5) as usize;
    lut[idx.min(4095)]
}

/// Soft highlight rolloff: linear up to ~0.80, then smoothly compresses highlights into [0.80, 1.0].
#[inline]
fn soft_filmic(x: f32) -> f32 {
    if x <= 0.80 {
        x.max(0.0)
    } else {
        let excess = x - 0.80;
        0.80 + 0.20 * (excess / (excess + 0.20))
    }
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn mix_f32(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

#[inline]
fn hash_i32_3(x: i32, y: i32, z: i32) -> u32 {
    let mut h = (x as u32).wrapping_mul(374_761_393)
        ^ (y as u32).wrapping_mul(668_265_263)
        ^ (z as u32).wrapping_mul(2_147_483_647);
    h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
    h ^ (h >> 16)
}

fn srgb_to_hsv(r: f32, g: f32, b: f32) -> (f32, f32, f32) {
    let max = r.max(g).max(b);
    let min = r.min(g).min(b);
    let d = max - min;
    let h = if d < 1e-6 {
        0.0
    } else if (max - r).abs() < 1e-6 {
        ((g - b) / d).rem_euclid(6.0) / 6.0
    } else if (max - g).abs() < 1e-6 {
        ((b - r) / d + 2.0) / 6.0
    } else {
        ((r - g) / d + 4.0) / 6.0
    };
    let s = if max < 1e-6 { 0.0 } else { d / max };
    (h, s, max)
}

fn hsv_to_srgb(h: f32, s: f32, v: f32) -> (f32, f32, f32) {
    let h6 = h.rem_euclid(1.0) * 6.0;
    let i = h6.floor() as i32;
    let f = h6 - i as f32;
    let p = v * (1.0 - s);
    let q = v * (1.0 - f * s);
    let t = v * (1.0 - (1.0 - f) * s);
    match i.rem_euclid(6) {
        0 => (v, t, p),
        1 => (q, v, p),
        2 => (p, v, t),
        3 => (p, q, v),
        4 => (t, p, v),
        _ => (v, p, q),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_osrs_preferences_roofs_hidden_validates_version_and_flag() {
        // Real OSRS v13 preferences.dat with roofsHidden = true
        let hidden = [13u8, 1, 1, 2, 0, 0, 0, 80, 0, 100];
        assert_eq!(parse_osrs_preferences_roofs_hidden(&hidden), Some(true));

        // OSRS v13 preferences.dat with roofsHidden = false
        let shown = [13u8, 0, 1, 2, 0, 0, 0, 80, 0, 100];
        assert_eq!(parse_osrs_preferences_roofs_hidden(&shown), Some(false));

        // Legacy v5 still uses byte[1]
        assert_eq!(parse_osrs_preferences_roofs_hidden(&[5u8, 1]), Some(true));

        // Truncated or out-of-range version/flag rejected cleanly
        assert_eq!(parse_osrs_preferences_roofs_hidden(&[13u8]), None);
        assert_eq!(parse_osrs_preferences_roofs_hidden(&[0u8, 1]), None);
        assert_eq!(parse_osrs_preferences_roofs_hidden(&[99u8, 1]), None);
        assert_eq!(parse_osrs_preferences_roofs_hidden(&[13u8, 7]), None);
    }

    #[test]
    fn resolve_roof_settings_honors_preferences_dat_and_runelite_roof_removal() {
        let tmp = std::env::temp_dir().join(format!("e4d-roof-test-{}", std::process::id()));
        let live_dir = tmp.join("jagexcache").join("oldschool").join("LIVE");
        fs::create_dir_all(&live_dir).unwrap();
        let pref_path = live_dir.join("preferences.dat");

        // 1. OSRS native `roofsHidden = true` always hides all roofs
        fs::write(&pref_path, [13u8, 1, 1, 2, 0]).unwrap();
        let (s, _) = resolve_roof_settings(RoofMode::Auto, Some(&tmp), None);
        assert!(s.hide_all);

        // 2. OSRS `roofsHidden = false` + RuneLite Roof Removal plugin respects sub-toggles
        fs::write(&pref_path, [13u8, 0, 1, 2, 0]).unwrap();
        let mut props = HashMap::new();
        props.insert("runelite.roofremovalplugin".into(), "true".into());
        props.insert("roofremoval.removePosition".into(), "true".into());
        props.insert("roofremoval.removeBetween".into(), "false".into());
        let (s2, _) = resolve_roof_settings(RoofMode::Auto, Some(&tmp), Some(&props));
        assert!(!s2.hide_all);
        assert!(s2.remove_above_player);
        assert!(!s2.remove_between_camera);

        // 3. Explicit overrides take precedence over local files
        fs::write(&pref_path, [13u8, 1, 1, 2, 0]).unwrap();
        let (s_show, _) = resolve_roof_settings(RoofMode::Show, Some(&tmp), Some(&props));
        assert!(!s_show.hide_all && !s_show.remove_above_player && !s_show.remove_between_camera);

        let _ = fs::remove_dir_all(&tmp);
    }
}
