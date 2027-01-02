use anyhow::{bail, Context, Result};
use base64::Engine as _;
use flate2::read::GzDecoder;
use serde_json::Value;
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{self, BufRead, BufReader, Cursor, Read};
use std::path::Path;

pub const E4D_V1_MAGIC: &[u8; 4] = b"E4D\x01";
const MAX_ROWS: usize = 250_000;
const MAX_FRAME_BYTES: usize = 2 * 1024 * 1024;
const MAX_BINARY_ACTORS: usize = 65_536;
const MAX_BINARY_SAMPLES_PER_ROW: usize = 16_384;
const MAX_VOICE_BYTES: usize = 64 * 1024 * 1024;
const MAX_RECORDING_DURATION_S: f64 = 86_400.0;
pub const VOICE_SAMPLE_RATE: u32 = 16_000;

struct StrictLimitReader<R> {
    inner: R,
    remaining: u64,
    limit: u64,
}

impl<R: Read> StrictLimitReader<R> {
    fn new(inner: R, limit: u64) -> Self {
        Self {
            inner,
            remaining: limit,
            limit,
        }
    }
}

impl<R: Read> Read for StrictLimitReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        let max_read = (self.remaining.saturating_add(1)).min(buf.len() as u64) as usize;
        let n = self.inner.read(&mut buf[..max_read])?;
        if n as u64 > self.remaining {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "decompressed .e4d stream exceeds limit of {} bytes",
                    self.limit
                ),
            ));
        }
        self.remaining -= n as u64;
        Ok(n)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MotionMode {
    Absolute,
    DeltaMilli,
    BinaryV1,
    RawE4dV1,
}

#[derive(Debug, Clone)]
pub struct Recording {
    pub revision: i32,
    pub duration: f64,
    pub place_id: String,
    pub player_name: String,
    pub clip_title: Option<String>,
    pub clip_reason: Option<String>,
    pub clip_at_s: Option<f64>,
    /// Recording start timestamp in Unix UTC milliseconds (from `mccr.header.started_at`).
    pub started_at_utc_ms: Option<i64>,
    pub sky_color: u32,
    pub sky_colors: Vec<(f64, u32)>,
    pub delta_motion: bool,
    pub base_x: i32,
    pub base_y: i32,
    /// Per-scene spatial timelines separated by `mccr.scene` transitions (always non-empty).
    pub scenes: Vec<SceneData>,
    /// Player appearances keyed by actor ID (spans across scene transitions).
    pub appearances: HashMap<String, Vec<Appearance>>,
    pub cameras: Vec<CameraSample>,
    pub audio_settings: AudioSettings,
    pub sounds: Vec<SoundEvent>,
    /// Recorded microphone chunks (`osrs.microphone`, 16 kHz mono PCM16LE).
    pub voice_chunks: Vec<VoiceChunk>,
    pub widget_events: Vec<WidgetEvent>,
    pub clicks: Vec<ClickEvent>,
    pub boss_hp: Vec<BossHpEvent>,
    pub chatbox: Vec<ChatboxLine>,
}

#[derive(Debug, Clone, Default)]
pub struct SceneData {
    pub start_t: f64,
    pub dimension: String,
    pub base_x: i32,
    pub base_y: i32,
    pub instance: bool,
    pub terrain: TerrainData,
    /// Sailing boats by boat ID; each ID may respawn with new dimensions after `scope: "gone"`.
    pub boats: HashMap<String, Vec<BoatData>>,
    pub objects: HashMap<String, Vec<SceneryEvent>>,
    pub actors: HashMap<String, ActorTrack>,
    pub projectiles: Vec<ProjectileEvent>,
    /// Stationary world/floor spotanims (`osrs.graphics`).
    pub graphics: Vec<GroundGraphicEvent>,
    /// Floor loot piles (`osrs.ground_items`).
    pub ground_items: Vec<GroundItemEvent>,
    pub hits: Vec<HitEvent>,
    pub head_icons: HashMap<String, Vec<HeadIconSample>>,
    /// Optional 3D skybox meshes captured by `3d-recorder` (`osrs.skybox`).
    pub skyboxes: Vec<(f64, Option<SkyboxMesh>)>,
}

#[derive(Debug, Clone)]
pub struct SkyboxMesh {
    pub positions: Vec<[f32; 3]>,
    pub indices: Vec<[usize; 3]>,
    /// Per-face Jagex HSL vertex colors `[c1, c2, c3]`.
    pub face_hsl: Vec<[i32; 3]>,
    pub face_alphas: Vec<u8>,
}

#[derive(Debug, Clone, Copy)]
pub struct AudioSettings {
    pub master: u8,
    pub sounds: u8,
    pub area_sounds: u8,
}

impl Default for AudioSettings {
    fn default() -> Self {
        Self {
            master: 100,
            sounds: 100,
            area_sounds: 100,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct SoundEvent {
    pub t: f64,
    pub sound_id: u32,
    /// Delay in 20 ms OSRS client cycles.
    pub delay: u16,
}

#[derive(Debug, Clone)]
pub struct VoiceChunk {
    /// Recording timestamp in seconds where this PCM chunk begins.
    pub start_s: f64,
    /// Signed 16-bit mono PCM samples at `VOICE_SAMPLE_RATE` (16 kHz).
    pub pcm: Vec<i16>,
}

#[derive(Debug, Clone, Copy)]
pub struct ClickEvent {
    pub t: f64,
    /// Normalized canvas coordinates in `[0.0, 1.0]`.
    pub norm_x: f32,
    pub norm_y: f32,
    /// Raw RuneLite canvas coordinates & canvas dimensions at click time (for aspect-exact mapping).
    pub raw_x: f32,
    pub raw_y: f32,
    pub canvas_w: i32,
    pub canvas_h: i32,
    /// Optional OSRS widget interface group clicked (e.g. `149` inventory, `153` quest scroll).
    pub group: Option<u32>,
    /// True for entity/action interactions (red cross), false for ground walk (yellow cross).
    pub is_action: bool,
}

#[derive(Debug, Clone)]
pub struct BossHpEvent {
    pub t: f64,
    pub shown: bool,
    pub npc_id: i32,
    pub hp: i32,
    pub max_hp: i32,
    pub is_boss: bool,
    pub actor: Option<String>,
}

#[derive(Debug, Clone)]
pub struct ChatboxLine {
    pub t: f64,
    pub kind: String,
    pub text: String,
}

#[derive(Debug, Clone)]
pub enum WidgetEvent {
    Canvas {
        t: f64,
        width: i32,
        height: i32,
        resizable: bool,
    },
    GroupUpdate {
        t: f64,
        group: u32,
        whole: bool,
        withheld: bool,
        parent: Option<i32>,
        comps: Vec<WidgetCompPatch>,
    },
}

#[derive(Debug, Clone, Default)]
pub struct WidgetCompPatch {
    pub k: u32,
    pub d: Option<u32>,
    pub gone: bool,
    pub comp_type: Option<u8>,
    pub parent: Option<i32>,
    pub hidden: Option<bool>,
    pub at: Option<[i32; 4]>,
    pub sprite: Option<i32>,
    pub tile: Option<bool>,
    pub flip: Option<u8>,
    pub alpha: Option<u8>,
    pub color: Option<i32>,
    pub filled: Option<bool>,
    pub text: Option<String>,
    pub font: Option<i32>,
    pub align: Option<[u8; 3]>,
    pub shadow: Option<bool>,
    pub item: Option<(u32, i32, u8)>,
    /// 3D widget model (`type == 6`): `(model_id, model_type)` where `1` = raw Index 7 model.
    pub model: Option<(i32, u8)>,
    pub model_zoom: Option<i32>,
    /// 3D widget rotation `[xan, zan, yan]` in OSRS 0..2048 units.
    pub model_rot: Option<[i32; 3]>,
    pub model_anim: Option<i32>,
    pub scroll: Option<[i32; 2]>,
}

#[derive(Debug, Clone, Default)]
pub struct TerrainData {
    /// `(x, y, physical_plane)` -> raw tile entry (`Paint` or `Shaped`)
    pub tiles: HashMap<(i32, i32, i32), TileEntry>,
    /// `(x, y, physical_plane)` -> corner height in OSRS local units (negative is up)
    pub heights: HashMap<(i32, i32, i32), i32>,
    /// `(x, y)` scene world tiles where physical plane 1 forms a bridge deck over plane 0
    pub bridges: HashSet<(i32, i32)>,
}

impl TerrainData {
    /// Map a logical tile plane to its physical OSRS height/tile plane (shifting bridges up by 1).
    #[inline]
    pub fn tile_plane(&self, tx: i32, ty: i32, logical_plane: i32) -> i32 {
        if logical_plane < 3 && self.bridges.contains(&(tx, ty)) {
            logical_plane + 1
        } else {
            logical_plane
        }
    }

    #[inline]
    pub fn is_bridge(&self, tx: i32, ty: i32) -> bool {
        self.bridges.contains(&(tx, ty))
    }

    /// Corner height on a specific **physical** plane (no per-corner bridge shifting, matching
    /// RuneLite / `3d-recorder` `Terrain.height` so bridge planks stay level with their deck).
    pub fn physical_corner_height(&self, wx: i32, wy: i32, physical_plane: i32) -> f32 {
        if let Some(&h) = self.heights.get(&(wx, wy, physical_plane)) {
            return h as f32;
        }
        if physical_plane > 0 {
            if let Some(&h) = self.heights.get(&(wx, wy, physical_plane - 1)) {
                return h as f32;
            }
        }
        if let Some(&h) = self.heights.get(&(wx, wy, 0)) {
            return h as f32;
        }
        0.0
    }

    /// Bilinear terrain height on a specific physical plane at fractional world tile `(x, y)`.
    pub fn physical_surface_height(&self, x: f64, y: f64, physical_plane: i32) -> f32 {
        let tx = x.floor() as i32;
        let ty = y.floor() as i32;
        let fx = (x - tx as f64).clamp(0.0, 1.0) as f32;
        let fy = (y - ty as f64).clamp(0.0, 1.0) as f32;
        let h00 = self.physical_corner_height(tx, ty, physical_plane);
        let h10 = self.physical_corner_height(tx + 1, ty, physical_plane);
        let h11 = self.physical_corner_height(tx + 1, ty + 1, physical_plane);
        let h01 = self.physical_corner_height(tx, ty + 1, physical_plane);
        let h0 = h00 + (h10 - h00) * fx;
        let h1 = h01 + (h11 - h01) * fx;
        h0 + (h1 - h0) * fy
    }

    /// Bilinear terrain height at fractional world tile `(x, y)` on a logical `plane`.
    /// On bridge tiles, all 4 corners are read from physical plane `plane + 1` so edges never slant into water.
    pub fn surface_height(&self, x: f64, y: f64, logical_plane: i32) -> f32 {
        let tx = x.floor() as i32;
        let ty = y.floor() as i32;
        let phys = self.tile_plane(tx, ty, logical_plane);
        self.physical_surface_height(x, y, phys)
    }
}

#[derive(Debug, Clone)]
pub enum TileEntry {
    Paint {
        sw: i32,
        se: i32,
        ne: i32,
        nw: i32,
        texture: i32,
    },
    Shaped {
        shape: usize,
        rotation: usize,
        /// Per face: `(c_a, c_b, c_c, texture)`
        faces: Vec<(i32, i32, i32, i32)>,
    },
}

#[derive(Debug, Clone)]
pub struct SceneryEvent {
    pub t: f64,
    pub x: i32,
    pub y: i32,
    pub plane: i32,
    pub id: u32,
    pub obj_type: i32,
    pub orientation: i32,
    pub animation: i32,
    pub present: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct BoatPose {
    pub t: f64,
    pub x: f64,
    pub y: f64,
    pub plane: i32,
    pub heading: f64,
}

#[derive(Debug, Clone)]
pub struct BoatLook {
    pub t: f64,
    pub objects: Vec<SceneryEvent>,
    pub min_x: i32,
    pub min_y: i32,
    pub max_x: i32,
    pub max_y: i32,
}

#[derive(Debug, Clone)]
pub struct BoatData {
    pub id: String,
    pub start_t: f64,
    pub until_t: f64,
    pub width: i32,
    pub length: i32,
    pub terrain: TerrainData,
    /// Lowest plane > 0 that contains deck tiles, or -1 if none.
    pub deck_plane: i32,
    pub looks: Vec<BoatLook>,
    pub poses: Vec<BoatPose>,
}

impl Default for BoatData {
    fn default() -> Self {
        Self {
            id: String::new(),
            start_t: 0.0,
            until_t: f64::INFINITY,
            width: 8,
            length: 16,
            terrain: TerrainData::default(),
            deck_plane: -1,
            looks: Vec::new(),
            poses: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct BoatPlacement {
    pub pose: BoatPose,
    pub sin: f64,
    pub cos: f64,
    pub base_y: f32,
    pub yaw_2048: i32,
    pub width: f64,
    pub length: f64,
    pub deck_plane: i32,
    pub min_x: f64,
    pub min_y: f64,
    pub max_x: f64,
    pub max_y: f64,
}

impl BoatData {
    /// Bilinearly sample boat-local elevation (OSRS negative-up units) on `plane`.
    pub fn local_height(&self, lx: f64, ly: f64, plane: i32) -> f32 {
        let w = self.width.max(1);
        let l = self.length.max(1);
        let cx = lx.clamp(0.0, w as f64);
        let cy = ly.clamp(0.0, l as f64);
        let ix = (cx.floor() as i32).min(w - 1).max(0);
        let iy = (cy.floor() as i32).min(l - 1).max(0);
        let fx = (cx - ix as f64).clamp(0.0, 1.0) as f32;
        let fy = (cy - iy as f64).clamp(0.0, 1.0) as f32;
        let h = |x: i32, y: i32| -> f32 {
            self.terrain
                .heights
                .get(&(x, y, plane))
                .copied()
                .unwrap_or(0) as f32
        };
        let h00 = h(ix, iy);
        let h10 = h(ix + 1, iy);
        let h11 = h(ix + 1, iy + 1);
        let h01 = h(ix, iy + 1);
        let h0 = h00 + (h10 - h00) * fx;
        let h1 = h01 + (h11 - h01) * fx;
        h0 + (h1 - h0) * fy
    }

    pub fn look_at(&self, t: f64) -> Option<&BoatLook> {
        if self.looks.is_empty() || t < self.start_t || t >= self.until_t {
            return None;
        }
        let idx = self.looks.partition_point(|l| l.t <= t);
        Some(&self.looks[idx.saturating_sub(1)])
    }

    pub fn sample_pose(&self, t: f64) -> Option<BoatPose> {
        if t < self.start_t || t >= self.until_t || self.poses.is_empty() {
            return None;
        }
        const MAX_GAP: f64 = 1.2;
        let idx = self.poses.partition_point(|p| p.t <= t);
        if idx == 0 {
            let p = self.poses[0];
            return if (p.t - t) <= MAX_GAP { Some(p) } else { None };
        }
        if idx >= self.poses.len() {
            // Anchored / stationary boats emit a single pose until they move again or despawn.
            return Some(*self.poses.last().unwrap());
        }
        let a = self.poses[idx - 1];
        let b = self.poses[idx];
        let dt = b.t - a.t;
        if dt <= 1e-6 || dt > MAX_GAP || a.plane != b.plane {
            return Some(a);
        }
        let frac = ((t - a.t) / dt).clamp(0.0, 1.0);
        let mut d_head = (b.heading - a.heading) % std::f64::consts::TAU;
        if d_head > std::f64::consts::PI {
            d_head -= std::f64::consts::TAU;
        } else if d_head < -std::f64::consts::PI {
            d_head += std::f64::consts::TAU;
        }
        Some(BoatPose {
            t,
            x: a.x + (b.x - a.x) * frac,
            y: a.y + (b.y - a.y) * frac,
            plane: a.plane,
            heading: a.heading + d_head * frac,
        })
    }

    pub fn placement_at(&self, t: f64, world_terrain: &TerrainData) -> Option<BoatPlacement> {
        let pose = self.sample_pose(t)?;
        let look = self.look_at(t);
        let sin = pose.heading.sin();
        let cos = pose.heading.cos();
        let w = self.width.max(1) as f64;
        let l = self.length.max(1) as f64;
        let water_y = world_terrain.surface_height(pose.x, pose.y, pose.plane);
        let boat_ref_y = self.local_height(w * 0.5, l * 0.5, 0);
        let base_y = water_y - boat_ref_y;
        let yaw_2048 = ((-pose.heading / (std::f64::consts::TAU / 2048.0)).round() as i32) & 2047;
        let (min_x, min_y, max_x, max_y) = look
            .filter(|lk| lk.max_x > lk.min_x && lk.max_y > lk.min_y)
            .map(|lk| (lk.min_x as f64, lk.min_y as f64, lk.max_x as f64, lk.max_y as f64))
            .unwrap_or((0.0, 0.0, w, l));
        Some(BoatPlacement {
            pose,
            sin,
            cos,
            base_y,
            yaw_2048,
            width: w,
            length: l,
            deck_plane: self.deck_plane,
            min_x,
            min_y,
            max_x,
            max_y,
        })
    }
}

impl BoatPlacement {
    #[inline]
    pub fn local_to_world(&self, lx: f64, ly: f64) -> (f64, f64) {
        let dx = lx - self.width * 0.5;
        let dy = ly - self.length * 0.5;
        (
            self.pose.x + self.cos * dx - self.sin * dy,
            self.pose.y + self.sin * dx + self.cos * dy,
        )
    }

    #[inline]
    pub fn world_to_local(&self, wx: f64, wy: f64) -> (f64, f64) {
        let dx = wx - self.pose.x;
        let dy = wy - self.pose.y;
        (
            self.width * 0.5 + self.cos * dx + self.sin * dy,
            self.length * 0.5 - self.sin * dx + self.cos * dy,
        )
    }

    #[inline]
    pub fn elevation(&self, boat: &BoatData, lx: f64, ly: f64, plane: i32) -> f32 {
        self.base_y + boat.local_height(lx, ly, plane)
    }

    /// If world position `(wx, wy)` lies on this boat's deck, return the deck standing height (OSRS negative-up).
    pub fn deck_height(&self, boat: &BoatData, wx: f64, wy: f64) -> Option<f32> {
        if self.deck_plane < 0 {
            return None;
        }
        let (lx, ly) = self.world_to_local(wx, wy);
        if lx < self.min_x || ly < self.min_y || lx >= self.max_x || ly >= self.max_y {
            return None;
        }
        Some(self.elevation(boat, lx, ly, self.deck_plane))
    }
}

#[derive(Debug, Clone, Copy)]
pub struct ActorGraphic {
    pub id: u32,
    pub height: i32,
    pub start_t: f64,
    pub end_t: f64,
}

#[derive(Debug, Clone, Default)]
pub struct ActorTrack {
    pub id: String,
    pub npc_id: i32,
    /// Dynamic NPC variant overrides (`osrs.npc_variant` / `presence.shown_npc_id`).
    pub variants: Vec<(f64, i32)>,
    pub poses: Vec<ActorSample>,
    pub motion: Vec<ActorSample>,
    pub lifecycle: Vec<(f64, bool)>,
    /// SpotAnims attached to this actor (e.g., level-up fireworks, Vengeance, teleports).
    pub graphics: Vec<ActorGraphic>,
}

impl ActorTrack {
    /// Resolve the active NPC definition ID at time `t`, honoring `osrs.npc_variant` switches.
    pub fn effective_npc_id(&self, sample: &ActorSample, t: f64) -> i32 {
        if !self.variants.is_empty() {
            let idx = self.variants.partition_point(|&(vt, _)| vt <= t);
            if idx > 0 {
                let vid = self.variants[idx - 1].1;
                if vid >= 0 {
                    return vid;
                }
            }
        }
        if sample.npc_id >= 0 {
            sample.npc_id
        } else {
            self.npc_id
        }
    }

    /// Return the currently active spotanim attached to this actor at time `t`, if any.
    pub fn active_graphic(&self, t: f64) -> Option<ActorGraphic> {
        if self.graphics.is_empty() {
            return None;
        }
        let idx = self.graphics.partition_point(|g| g.start_t <= t);
        if idx == 0 {
            return None;
        }
        let g = self.graphics[idx - 1];
        if t < g.end_t {
            Some(g)
        } else {
            None
        }
    }
}

#[derive(Debug, Clone)]
pub struct ActorSample {
    pub t: f64,
    /// Timestamp when the current `(animation, frame)` started (preserved across continuous samples).
    pub anim_t: f64,
    /// Timestamp when the current `pose_animation` started (preserved across continuous samples).
    pub pose_t: f64,
    pub x: f64,
    pub y: f64,
    pub plane: i32,
    pub orientation: i32,
    pub animation: i32,
    pub frame: i32,
    pub pose_animation: i32,
    pub npc_id: i32,
}

#[derive(Debug, Clone)]
pub struct Appearance {
    pub t: f64,
    pub equipment: Vec<i32>,
    pub colors: Vec<i32>,
    pub female: bool,
    pub transformed_npc_id: i32,
}

#[derive(Debug, Clone, Copy)]
pub struct CameraSample {
    pub t: f64,
    pub x: f64,
    pub y: f64,
    pub height: f64,
    pub yaw: f64,
    pub pitch: f64,
    pub scale: f64,
    pub viewport_w: f64,
    pub viewport_h: f64,
}

#[derive(Debug, Clone)]
pub struct ProjectileEvent {
    pub t: f64,
    pub graphic: u32,
    pub source: Option<String>,
    pub target: Option<String>,
    pub from: [f64; 3],
    pub to: [f64; 3],
    pub start_in: f64,
    pub end_in: f64,
    pub start_height: f64,
    pub end_height: f64,
    pub slope: f64,
    pub start_pos: f64,
}

#[derive(Debug, Clone, Copy)]
pub struct GroundGraphicEvent {
    pub key: u32,
    pub id: u32,
    pub start_t: f64,
    pub end_t: f64,
    pub x: f64,
    pub y: f64,
    pub plane: i32,
    /// OSRS local elevation offset (positive = above ground, matching `GraphicsObject.height` / `ReplayWorldEffects`).
    pub height: f64,
    pub frame: i32,
    pub elapsed: f64,
}

#[derive(Debug, Clone, Copy)]
pub struct GroundItemEvent {
    pub start_t: f64,
    pub end_t: f64,
    pub x: i32,
    pub y: i32,
    pub plane: i32,
    pub item_id: u32,
    pub quantity: i32,
}

#[derive(Debug, Clone)]
pub struct HitEvent {
    pub t: f64,
    pub target: String,
    pub amount: i32,
    pub hitsplat_type: i32,
    pub remaining: f64,
}

#[derive(Debug, Clone)]
pub struct HeadIconSample {
    pub t: f64,
    pub prayer: i32,
    pub skull: i32,
}

/// Stateful decoder for `3d-recorder` binary motion packets (shared across both raw `E4D\x01`
/// frames and legacy JSON Lines `motion_xy = "binary-v1"` rows; preserved across `mccr.scene`).
#[derive(Default)]
struct BinaryMotionDecoder {
    actors: Vec<BinaryActorState>,
    names: HashSet<String>,
}

struct BinaryActorState {
    id: String,
    values: [i32; 7],
    x: i32,
    y: i32,
}

type DecodedMotionSample = (String, f64, f64, i32, i32, i32, i32, i32);

impl BinaryMotionDecoder {
    fn decode_packet(&mut self, bytes: &[u8]) -> Result<Vec<DecodedMotionSample>> {
        let mut cur = 0usize;
        let count = read_leb128_u32_slice(bytes, &mut cur)? as usize;
        if count > MAX_BINARY_SAMPLES_PER_ROW {
            bail!("binary motion sample count {} exceeds limit", count);
        }
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            let index = read_leb128_u32_slice(bytes, &mut cur)? as usize;
            if index > self.actors.len() {
                bail!("binary motion references unknown actor index {}", index);
            }
            let actor_idx = if index == 0 {
                let len = read_leb128_u32_slice(bytes, &mut cur)? as usize;
                let end = cur.checked_add(len);
                if len == 0
                    || len > 128
                    || end.is_none_or(|e| e > bytes.len())
                    || self.actors.len() >= MAX_BINARY_ACTORS
                {
                    bail!("invalid binary motion actor definition (len={})", len);
                }
                let id = std::str::from_utf8(&bytes[cur..cur + len])
                    .context("invalid UTF-8 in binary motion actor ID")?
                    .to_string();
                cur += len;
                if !self.names.insert(id.clone()) {
                    bail!("duplicate binary motion actor ID {:?}", id);
                }
                self.actors.push(BinaryActorState {
                    id,
                    values: [0; 7],
                    x: 0,
                    y: 0,
                });
                self.actors.len() - 1
            } else {
                index - 1
            };

            if cur >= bytes.len() {
                bail!("truncated binary motion mask");
            }
            let mask = bytes[cur];
            cur += 1;
            if mask >= 128 {
                bail!("invalid binary motion mask 0x{:02x}", mask);
            }

            let actor = &mut self.actors[actor_idx];
            for (j, slot) in actor.values.iter_mut().enumerate() {
                if (mask & (1 << j)) != 0 {
                    let bits = read_leb128_u32_slice(bytes, &mut cur)?;
                    let delta = zigzag_decode_i32(bits);
                    *slot = slot
                        .checked_add(delta)
                        .ok_or_else(|| anyhow::anyhow!("binary motion field overflow"))?;
                }
            }
            actor.x = actor
                .x
                .checked_add(actor.values[0])
                .ok_or_else(|| anyhow::anyhow!("binary motion x overflow"))?;
            actor.y = actor
                .y
                .checked_add(actor.values[1])
                .ok_or_else(|| anyhow::anyhow!("binary motion y overflow"))?;
            out.push((
                actor.id.clone(),
                actor.x as f64 / 1000.0,
                actor.y as f64 / 1000.0,
                actor.values[2],
                actor.values[3],
                actor.values[4],
                actor.values[5],
                actor.values[6],
            ));
        }
        if cur != bytes.len() {
            bail!(
                "trailing {} bytes in binary motion packet",
                bytes.len() - cur
            );
        }
        Ok(out)
    }
}

#[inline]
fn zigzag_decode_i32(bits: u32) -> i32 {
    ((bits >> 1) as i32) ^ -((bits & 1) as i32)
}

fn read_leb128_u32_slice(bytes: &[u8], cur: &mut usize) -> Result<u32> {
    let mut value = 0u32;
    for shift in (0..=28).step_by(7) {
        if *cur >= bytes.len() {
            bail!("unexpected EOF in LEB128 integer");
        }
        let next = bytes[*cur];
        *cur += 1;
        if (shift == 28 && next > 15) || (shift != 0 && next == 0) {
            bail!("non-canonical or overflowing LEB128 integer");
        }
        value |= ((next & 0x7F) as u32) << shift;
        if next < 0x80 {
            return Ok(value);
        }
    }
    bail!("unterminated LEB128 integer");
}

fn read_leb128_u32_reader<R: Read>(r: &mut R) -> Result<u32> {
    let mut value = 0u32;
    let mut b = [0u8; 1];
    for shift in (0..=28).step_by(7) {
        r.read_exact(&mut b)?;
        let next = b[0];
        if (shift == 28 && next > 15) || (shift != 0 && next == 0) {
            bail!("non-canonical or overflowing LEB128 integer");
        }
        value |= ((next & 0x7F) as u32) << shift;
        if next < 0x80 {
            return Ok(value);
        }
    }
    bail!("unterminated LEB128 integer");
}

struct ParseState {
    mode: MotionMode,
    motion_acc: HashMap<String, (i64, i64)>,
    binary_motion: BinaryMotionDecoder,
    /// Per-scene active boat index into `scene.boats[id]`.
    active_boats: HashMap<String, usize>,
    /// Per-scene currently-present non-player actors seen in the latest `osrs.poses`.
    crowd: HashSet<String>,
    /// Per-scene active ground graphics keyed by `GraphicsObject` key -> index in `scene.graphics`.
    active_graphics: HashMap<u32, usize>,
    /// Latest recorded canvas dimensions `(w, h)` for click coordinate normalization.
    canvas_w: i32,
    canvas_h: i32,
    viewport_w: i32,
    viewport_h: i32,
    voice_bytes: usize,
    row_count: usize,
}

impl Default for ParseState {
    fn default() -> Self {
        Self {
            mode: MotionMode::Absolute,
            motion_acc: HashMap::new(),
            binary_motion: BinaryMotionDecoder::default(),
            active_boats: HashMap::new(),
            crowd: HashSet::new(),
            active_graphics: HashMap::new(),
            canvas_w: 0,
            canvas_h: 0,
            viewport_w: 0,
            viewport_h: 0,
            voice_bytes: 0,
            row_count: 0,
        }
    }
}

impl Recording {
    pub const DEFAULT_MAX_DECOMPRESSED_BYTES: u64 = 128 * 1024 * 1024;

    pub fn load(path: &Path) -> Result<Self> {
        Self::load_with_limit(path, Self::DEFAULT_MAX_DECOMPRESSED_BYTES)
    }

    pub fn load_with_limit(path: &Path, max_decompressed_bytes: u64) -> Result<Self> {
        let mut file = File::open(path)
            .with_context(|| format!("opening e4d file {}", path.display()))?;
        let mut magic = [0u8; 2];
        let n = file.read(&mut magic)?;
        let file = File::open(path)?;
        let reader: Box<dyn Read> = if n == 2 && magic == [0x1f, 0x8b] {
            Box::new(StrictLimitReader::new(
                GzDecoder::new(file),
                max_decompressed_bytes,
            ))
        } else {
            Box::new(StrictLimitReader::new(file, max_decompressed_bytes))
        };
        Self::parse_reader(BufReader::new(reader))
    }

    pub fn load_from_bytes(bytes: &[u8], max_decompressed_bytes: u64) -> Result<Self> {
        if bytes.is_empty() {
            bail!("empty .e4d payload");
        }
        let reader: Box<dyn Read> = if bytes.len() >= 2 && bytes[0] == 0x1f && bytes[1] == 0x8b {
            Box::new(StrictLimitReader::new(
                GzDecoder::new(Cursor::new(bytes)),
                max_decompressed_bytes,
            ))
        } else {
            Box::new(StrictLimitReader::new(
                Cursor::new(bytes),
                max_decompressed_bytes,
            ))
        };
        Self::parse_reader(BufReader::new(reader))
    }

    fn new_empty() -> Self {
        Self {
            revision: 242,
            duration: 0.0,
            place_id: String::new(),
            player_name: "Player".into(),
            clip_title: None,
            clip_reason: None,
            clip_at_s: None,
            started_at_utc_ms: None,
            sky_color: 0x000000,
            sky_colors: Vec::new(),
            delta_motion: false,
            base_x: 0,
            base_y: 0,
            scenes: vec![SceneData {
                start_t: 0.0,
                dimension: "osrs:surface".to_string(),
                ..Default::default()
            }],
            appearances: HashMap::new(),
            cameras: Vec::new(),
            audio_settings: AudioSettings::default(),
            sounds: Vec::new(),
            voice_chunks: Vec::new(),
            widget_events: Vec::new(),
            clicks: Vec::new(),
            boss_hp: Vec::new(),
            chatbox: Vec::new(),
        }
    }

    fn parse_reader<R: BufRead>(mut buf: R) -> Result<Self> {
        // Peek first 4 bytes to auto-detect raw E4D v1 binary container vs UTF-8 JSON Lines.
        let mut head = [0u8; 4];
        let mut head_len = 0usize;
        while head_len < 4 {
            let n = buf.read(&mut head[head_len..])?;
            if n == 0 {
                break;
            }
            head_len += n;
        }
        if head_len == 0 {
            bail!("empty decompressed .e4d stream");
        }

        let mut rec = Self::new_empty();
        let mut state = ParseState::default();

        if head_len == 4 && &head[..3] == b"E4D" {
            if head[3] != 1 {
                bail!("unsupported E4D binary container version {}", head[3]);
            }
            state.mode = MotionMode::RawE4dV1;
            Self::parse_raw_e4d_v1(&mut rec, &mut state, buf)?;
        } else {
            let chained = Cursor::new(head[..head_len].to_vec()).chain(buf);
            let line_reader = BufReader::new(chained);
            for (line_no, line_res) in line_reader.lines().enumerate() {
                let line = line_res.with_context(|| format!("reading line {}", line_no + 1))?;
                if line.trim().is_empty() {
                    continue;
                }
                state.row_count += 1;
                if state.row_count > MAX_ROWS {
                    bail!("recording exceeds maximum row limit ({})", MAX_ROWS);
                }
                let v: Value = serde_json::from_str(&line)
                    .with_context(|| format!("parsing JSON on line {}", line_no + 1))?;
                Self::ingest_row(&mut rec, &mut state, &v)?;
            }
        }

        // Propagate npc_id discovered in poses/presence into motion samples across all scenes.
        for scene in &mut rec.scenes {
            for actor in scene.actors.values_mut() {
                if actor.npc_id >= 0 {
                    for m in &mut actor.motion {
                        if m.npc_id < 0 {
                            m.npc_id = actor.npc_id;
                        }
                    }
                }
            }
        }

        Ok(rec)
    }

    fn parse_raw_e4d_v1<R: Read>(rec: &mut Self, state: &mut ParseState, mut r: R) -> Result<()> {
        let mut tag_buf = [0u8; 1];
        let mut frame_no = 0usize;
        let mut ticks: i64 = 0;
        let mut have_anchor = false;

        loop {
            if r.read(&mut tag_buf)? == 0 {
                if frame_no == 0 {
                    bail!("empty E4D v1 container (no header frame)");
                }
                break;
            }
            let tag = tag_buf[0];
            frame_no += 1;
            if frame_no > MAX_ROWS {
                bail!("E4D v1 frame count exceeds limit ({})", MAX_ROWS);
            }
            let kind = tag & !4;
            if tag != 0 && (frame_no == 1 || (kind != 1 && kind != 2)) {
                bail!("unexpected E4D v1 tag {} at frame {}", tag, frame_no);
            }

            let body_len = read_leb128_u32_reader(&mut r)? as usize;
            if body_len == 0 || body_len > MAX_FRAME_BYTES {
                bail!("invalid E4D v1 frame length {} at frame {}", body_len, frame_no);
            }
            let mut body = vec![0u8; body_len];
            r.read_exact(&mut body)
                .with_context(|| format!("truncated E4D v1 frame {}", frame_no))?;

            if tag == 0 {
                let v: Value = serde_json::from_slice(&body)
                    .with_context(|| format!("invalid JSON in E4D v1 frame {}", frame_no))?;
                Self::ingest_row(rec, state, &v)?;
                continue;
            }

            let mut cur = 0usize;
            if kind == 1 {
                // Anchor frame: length-prefixed motion template JSON
                let tpl_len = read_leb128_u32_slice(&body, &mut cur)? as usize;
                let Some(tpl_end) = cur.checked_add(tpl_len) else {
                    bail!("E4D v1 anchor template length overflow at frame {}", frame_no);
                };
                if tpl_len == 0 || tpl_end > body.len() {
                    bail!("invalid E4D v1 anchor template length at frame {}", frame_no);
                }
                let tpl: Value = serde_json::from_slice(&body[cur..tpl_end])
                    .with_context(|| format!("invalid E4D v1 anchor JSON at frame {}", frame_no))?;
                cur = tpl_end;
                let t = tpl
                    .get("elapsed_s")
                    .and_then(|x| x.as_f64())
                    .filter(|x| x.is_finite() && *x >= 0.0)
                    .unwrap_or(0.0)
                    .min(MAX_RECORDING_DURATION_S);
                ticks = (t * 10_000.0).round() as i64;
                have_anchor = true;
            } else {
                // Delta frame: serial_inc, delta_ticks, zigzag utc_correction
                if !have_anchor {
                    bail!("E4D v1 delta frame {} before anchor", frame_no);
                }
                let _serial_inc = read_leb128_u32_slice(&body, &mut cur)?;
                let delta_ticks = read_leb128_u32_slice(&body, &mut cur)?;
                let _utc_corr = read_leb128_u32_slice(&body, &mut cur)?;
                ticks = ticks
                    .checked_add(delta_ticks as i64)
                    .ok_or_else(|| anyhow::anyhow!("E4D v1 tick counter overflow"))?;
            }

            let t = (ticks as f64 / 10_000.0).clamp(0.0, MAX_RECORDING_DURATION_S);
            if t > rec.duration {
                rec.duration = t;
            }

            if (tag & 4) != 0 {
                let boats_len = read_leb128_u32_slice(&body, &mut cur)? as usize;
                let Some(boats_end) = cur.checked_add(boats_len) else {
                    bail!("E4D v1 boats array length overflow at frame {}", frame_no);
                };
                if boats_len == 0 || boats_end > body.len() {
                    bail!("invalid E4D v1 boats array length at frame {}", frame_no);
                }
                let boats_val: Value = serde_json::from_slice(&body[cur..boats_end])
                    .with_context(|| format!("invalid E4D v1 boats JSON at frame {}", frame_no))?;
                cur = boats_end;
                if let Some(arr) = boats_val.as_array() {
                    let scene = rec.scenes.last_mut().unwrap();
                    ingest_boat_poses(t, arr, scene, &state.active_boats);
                }
            }

            let samples = state
                .binary_motion
                .decode_packet(&body[cur..])
                .with_context(|| format!("decoding binary motion in E4D v1 frame {}", frame_no))?;
            let scene = rec.scenes.last_mut().unwrap();
            push_decoded_motion_samples(t, samples, scene);
        }
        Ok(())
    }

    fn ingest_row(rec: &mut Self, state: &mut ParseState, v: &Value) -> Result<()> {
        let rtype = v.get("type").and_then(|s| s.as_str()).unwrap_or("");
        let t = v
            .get("elapsed_s")
            .and_then(|x| x.as_f64())
            .filter(|x| x.is_finite() && *x >= 0.0)
            .unwrap_or(0.0)
            .min(MAX_RECORDING_DURATION_S);
        if t > rec.duration {
            rec.duration = t;
        }

        if rtype == "mccr.header" {
            rec.place_id = v
                .get("place_id")
                .and_then(|s| s.as_str())
                .unwrap_or("")
                .to_string();
            if let Some(rev) = v
                .pointer("/osrs/cache_revision")
                .or_else(|| v.pointer("/world/revision"))
                .and_then(|x| x.as_i64())
            {
                rec.revision = rev as i32;
            }
            if state.mode != MotionMode::RawE4dV1 {
                match v.pointer("/osrs/motion_xy").and_then(|s| s.as_str()) {
                    Some("delta-milli") => {
                        state.mode = MotionMode::DeltaMilli;
                        rec.delta_motion = true;
                    }
                    Some("binary-v1") => {
                        state.mode = MotionMode::BinaryV1;
                        rec.delta_motion = true;
                    }
                    _ => {}
                }
            }
            if let Some(dim) = v.pointer("/spatial/dimension").and_then(|s| s.as_str()) {
                rec.scenes[0].dimension = dim.to_string();
                rec.scenes[0].instance = dim.starts_with("osrs:instance");
            }
            if v.pointer("/osrs/instance").and_then(|b| b.as_bool()) == Some(true) {
                rec.scenes[0].instance = true;
            }
            if let Some(actors) = v.get("actors").and_then(|a| a.as_array()) {
                for a in actors {
                    if a.get("id").and_then(|s| s.as_str()) == Some("player") {
                        if let Some(name) = a.get("name").and_then(|s| s.as_str()) {
                            rec.player_name = name.to_string();
                        }
                    }
                }
            }
            if let Some(started) = v
                .get("started_at")
                .or_else(|| v.get("ts"))
                .and_then(|s| s.as_str())
            {
                if let Some(ms) = crate::graphics::parse_iso8601_utc_ms(started) {
                    rec.started_at_utc_ms = Some(ms);
                }
            }
            if let Some(clip) = v.get("clip") {
                rec.clip_title = clip.get("title").and_then(|s| s.as_str()).map(String::from);
                rec.clip_reason = clip.get("reason").and_then(|s| s.as_str()).map(String::from);
                rec.clip_at_s = clip.get("at_s").and_then(|x| x.as_f64());
            }
            return Ok(());
        }

        let Some(payload) = v.get("payload") else {
            return Ok(());
        };
        let user_id = v.get("user_id").and_then(|s| s.as_str()).unwrap_or("player");

        match rtype {
            "mccr.scene" => {
                if rec.scenes.len() < 128 {
                    let prev_dim = rec
                        .scenes
                        .last()
                        .map(|s| s.dimension.clone())
                        .unwrap_or_else(|| "osrs:surface".to_string());
                    let dim = payload
                        .get("dimension")
                        .and_then(|s| s.as_str())
                        .map(String::from)
                        .unwrap_or(prev_dim);
                    let instance = dim.starts_with("osrs:instance");
                    rec.scenes.push(SceneData {
                        start_t: t,
                        dimension: dim,
                        instance,
                        ..Default::default()
                    });
                    state.active_boats.clear();
                    state.crowd.clear();
                    state.active_graphics.clear();
                }
            }
            "osrs.region" => {
                let is_first = rec.scenes.len() == 1;
                let scene = rec.scenes.last_mut().unwrap();
                if let Some(bx) = payload.get("base_x").and_then(|x| x.as_i64()) {
                    scene.base_x = bx as i32;
                    if is_first {
                        rec.base_x = bx as i32;
                    }
                }
                if let Some(by) = payload.get("base_y").and_then(|x| x.as_i64()) {
                    scene.base_y = by as i32;
                    if is_first {
                        rec.base_y = by as i32;
                    }
                }
                if let Some(inst) = payload.get("instance").and_then(|b| b.as_bool()) {
                    scene.instance = inst;
                }
            }
            "osrs.environment" => {
                if let Some(sky) = payload.get("sky_color").and_then(|x| x.as_u64()) {
                    let sky_u32 = (sky as u32) & 0x00FF_FFFF;
                    if rec.sky_color == 0 && sky_u32 != 0 {
                        rec.sky_color = sky_u32;
                    }
                    rec.sky_colors.push((t, sky_u32));
                }
            }
            "osrs.skybox" => {
                let scene = rec.scenes.last_mut().unwrap();
                if scene.skyboxes.len() < 2000 {
                    scene.skyboxes.push((t, parse_skybox_mesh(payload)));
                }
            }
            "osrs.ground" => {
                let scene = rec.scenes.last_mut().unwrap();
                parse_ground(payload, &mut scene.terrain, true);
            }
            "osrs.boat" => {
                let scene = rec.scenes.last_mut().unwrap();
                parse_boat(t, payload, scene, &mut state.active_boats);
            }
            "osrs.instance_heights" => {
                let scene = rec.scenes.last_mut().unwrap();
                parse_instance_heights(payload, &mut scene.terrain);
            }
            "osrs.object" => {
                let scene = rec.scenes.last_mut().unwrap();
                parse_objects(t, scene.start_t, payload, &mut scene.objects);
            }
            "osrs.ground_items" => {
                let scene = rec.scenes.last_mut().unwrap();
                parse_ground_items(t, payload, &mut scene.ground_items);
            }
            "osrs.graphics" => {
                let scene = rec.scenes.last_mut().unwrap();
                parse_ground_graphics(t, payload, &mut scene.graphics, &mut state.active_graphics);
            }
            "presence" => {
                let scene = rec.scenes.last_mut().unwrap();
                let actor = scene
                    .actors
                    .entry(user_id.to_string())
                    .or_insert_with(|| ActorTrack {
                        id: user_id.to_string(),
                        npc_id: -1,
                        ..Default::default()
                    });
                if let Some(nid) = payload.get("npc_id").and_then(|x| x.as_i64()) {
                    if nid >= 0 {
                        actor.npc_id = nid as i32;
                    }
                }
                if let Some(shown) = payload.get("shown_npc_id").and_then(|x| x.as_i64()) {
                    if shown >= 0 {
                        actor.variants.push((t, shown as i32));
                    }
                }
            }
            "osrs.npc_variant" => {
                if let Some(shown) = payload.get("shown_npc_id").and_then(|x| x.as_i64()) {
                    let scene = rec.scenes.last_mut().unwrap();
                    let actor = scene
                        .actors
                        .entry(user_id.to_string())
                        .or_insert_with(|| ActorTrack {
                            id: user_id.to_string(),
                            npc_id: -1,
                            ..Default::default()
                        });
                    actor.variants.push((t, shown as i32));
                }
            }
            "osrs.appearance" => {
                let eq = payload
                    .get("equipment_ids")
                    .and_then(|a| a.as_array())
                    .map(|arr| {
                        arr.iter()
                            .map(|x| x.as_i64().unwrap_or(0) as i32)
                            .collect::<Vec<_>>()
                    })
                    .unwrap_or_default();
                let colors = payload
                    .get("colors")
                    .and_then(|a| a.as_array())
                    .map(|arr| {
                        arr.iter()
                            .map(|x| x.as_i64().unwrap_or(0) as i32)
                            .collect::<Vec<_>>()
                    })
                    .unwrap_or_default();
                let female = payload.get("female").and_then(|b| b.as_bool()).unwrap_or(false);
                let transformed_npc_id = payload
                    .get("transformed_npc_id")
                    .and_then(|x| x.as_i64())
                    .unwrap_or(-1) as i32;
                rec.appearances
                    .entry(user_id.to_string())
                    .or_default()
                    .push(Appearance {
                        t,
                        equipment: eq,
                        colors,
                        female,
                        transformed_npc_id,
                    });
            }
            "mccr.actor_lifecycle" => {
                let state_str = payload
                    .get("state")
                    .or_else(|| payload.get("event"))
                    .and_then(|s| s.as_str())
                    .unwrap_or("");
                let present = !matches!(state_str, "left" | "leave" | "despawn" | "despawned");
                let aid = payload
                    .get("actor_id")
                    .and_then(|s| s.as_str())
                    .unwrap_or(user_id);
                let scene = rec.scenes.last_mut().unwrap();
                let actor = scene
                    .actors
                    .entry(aid.to_string())
                    .or_insert_with(|| ActorTrack {
                        id: aid.to_string(),
                        npc_id: -1,
                        ..Default::default()
                    });
                actor.lifecycle.push((t, present));
            }
            "player.position" => {
                let osrs = payload.get("osrs");
                let (x, y, plane) = if let Some(wx) =
                    osrs.and_then(|o| o.get("world_x")).and_then(|n| n.as_f64())
                {
                    let wy = osrs
                        .and_then(|o| o.get("world_y"))
                        .and_then(|n| n.as_f64())
                        .unwrap_or(0.0);
                    let pl = payload
                        .get("plane")
                        .or_else(|| payload.pointer("/coords/plane"))
                        .and_then(|n| n.as_i64())
                        .unwrap_or(0) as i32;
                    (wx, wy, pl)
                } else if let Some(coords) = payload.get("coords") {
                    let cx = coords.get("x").and_then(|n| n.as_f64()).unwrap_or(0.0);
                    let cy = coords.get("y").and_then(|n| n.as_f64()).unwrap_or(0.0);
                    let pl = coords.get("plane").and_then(|n| n.as_i64()).unwrap_or(0) as i32;
                    (cx, cy, pl)
                } else {
                    return Ok(());
                };
                let ori = osrs
                    .and_then(|o| o.get("orientation"))
                    .and_then(|n| n.as_i64())
                    .unwrap_or(0) as i32;
                let anim = osrs
                    .and_then(|o| o.get("animation"))
                    .and_then(|n| n.as_i64())
                    .unwrap_or(-1) as i32;
                let frame = osrs
                    .and_then(|o| o.get("animation_frame"))
                    .and_then(|n| n.as_i64())
                    .unwrap_or(0) as i32;
                let pose = osrs
                    .and_then(|o| o.get("pose_animation"))
                    .and_then(|n| n.as_i64())
                    .unwrap_or(-1) as i32;
                let npc_id = osrs
                    .and_then(|o| o.get("npc_id"))
                    .and_then(|n| n.as_i64())
                    .unwrap_or(-1) as i32;
                let graphic_id = osrs
                    .and_then(|o| o.get("graphic"))
                    .and_then(|n| n.as_i64())
                    .unwrap_or(-1) as i32;
                let graphic_height = osrs
                    .and_then(|o| o.get("graphic_height"))
                    .and_then(|n| n.as_i64())
                    .unwrap_or(0) as i32;

                let scene = rec.scenes.last_mut().unwrap();
                let actor = scene
                    .actors
                    .entry(user_id.to_string())
                    .or_insert_with(|| ActorTrack {
                        id: user_id.to_string(),
                        npc_id: -1,
                        ..Default::default()
                    });
                if npc_id >= 0 {
                    actor.npc_id = npc_id;
                }
                record_actor_graphic(actor, t, graphic_id, graphic_height);
                let (anim_t, pose_t) = carry_animation_starts(actor.poses.last(), t, plane, anim, frame, pose);
                actor.poses.push(ActorSample {
                    t,
                    anim_t,
                    pose_t,
                    x: x + 0.5,
                    y: y + 0.5,
                    plane,
                    orientation: ori,
                    animation: anim,
                    frame,
                    pose_animation: pose,
                    npc_id,
                });
            }
            "osrs.poses" => {
                if let Some(arr) = payload.get("poses").and_then(|a| a.as_array()) {
                    let scene = rec.scenes.last_mut().unwrap();
                    let mut here: HashSet<String> = HashSet::with_capacity(arr.len());
                    for row in arr {
                        let Some(cols) = row.as_array() else { continue };
                        if cols.len() < 11 {
                            continue;
                        }
                        let Some(aid) = cols[0].as_str() else { continue };
                        let x = cols[1].as_f64().unwrap_or(0.0) + 0.5;
                        let y = cols[2].as_f64().unwrap_or(0.0) + 0.5;
                        let plane = cols[3].as_i64().unwrap_or(0) as i32;
                        let ori = cols[5].as_i64().unwrap_or(0) as i32;
                        let anim = cols[6].as_i64().unwrap_or(-1) as i32;
                        let pose = cols[7].as_i64().unwrap_or(-1) as i32;
                        let frame = cols[8].as_i64().unwrap_or(0) as i32;
                        let graphic_id = cols[9].as_i64().unwrap_or(-1) as i32;
                        let npc_id = cols[10].as_i64().unwrap_or(-1) as i32;
                        let graphic_height =
                            cols.get(11).and_then(|v| v.as_i64()).unwrap_or(0) as i32;

                        let actor = scene
                            .actors
                            .entry(aid.to_string())
                            .or_insert_with(|| ActorTrack {
                                id: aid.to_string(),
                                npc_id: -1,
                                ..Default::default()
                            });
                        if aid != "player" {
                            here.insert(aid.to_string());
                            if !state.crowd.contains(aid) {
                                actor.lifecycle.push((t, true));
                            }
                        }
                        if npc_id >= 0 {
                            actor.npc_id = npc_id;
                        }
                        record_actor_graphic(actor, t, graphic_id, graphic_height);
                        let (anim_t, pose_t) = carry_animation_starts(actor.poses.last(), t, plane, anim, frame, pose);
                        actor.poses.push(ActorSample {
                            t,
                            anim_t,
                            pose_t,
                            x,
                            y,
                            plane,
                            orientation: ori,
                            animation: anim,
                            frame,
                            pose_animation: pose,
                            npc_id,
                        });
                    }
                    for prev in &state.crowd {
                        if !here.contains(prev) {
                            if let Some(actor) = scene.actors.get_mut(prev) {
                                actor.lifecycle.push((t, false));
                            }
                        }
                    }
                    state.crowd = here;
                }
            }
            "osrs.motion" => {
                let scene = rec.scenes.last_mut().unwrap();
                if let Some(samples_val) = payload.get("samples") {
                    if let Some(b64) = samples_val.as_str() {
                        // Legacy `motion_xy = "binary-v1"` Base64 packet
                        let raw = base64::engine::general_purpose::STANDARD_NO_PAD
                            .decode(b64)
                            .or_else(|_| base64::engine::general_purpose::STANDARD.decode(b64))
                            .context("decoding base64 binary-v1 motion samples")?;
                        let decoded = state.binary_motion.decode_packet(&raw)?;
                        push_decoded_motion_samples(t, decoded, scene);
                    } else if let Some(arr) = samples_val.as_array() {
                        // In `DeltaMilli` or `BinaryV1` array-fallback rows, use delta-milli accumulator;
                        // in `Absolute` or `RawE4dV1` tag-0 rows, coordinates are already absolute.
                        let use_delta =
                            matches!(state.mode, MotionMode::DeltaMilli | MotionMode::BinaryV1);
                        for row in arr {
                            let Some(cols) = row.as_array() else { continue };
                            if cols.len() < 8 {
                                continue;
                            }
                            let Some(aid) = cols[0].as_str() else { continue };
                            let raw_x = cols[1].as_f64().unwrap_or(0.0);
                            let raw_y = cols[2].as_f64().unwrap_or(0.0);
                            let (x, y) = if use_delta {
                                let acc = state.motion_acc.entry(aid.to_string()).or_insert((0, 0));
                                acc.0 += raw_x.round() as i64;
                                acc.1 += raw_y.round() as i64;
                                (acc.0 as f64 / 1000.0, acc.1 as f64 / 1000.0)
                            } else {
                                (raw_x, raw_y)
                            };
                            let plane = cols[3].as_i64().unwrap_or(0) as i32;
                            let ori = cols[4].as_i64().unwrap_or(0) as i32;
                            let anim = cols[5].as_i64().unwrap_or(-1) as i32;
                            let frame = cols[6].as_i64().unwrap_or(0) as i32;
                            let pose = cols[7].as_i64().unwrap_or(-1) as i32;
                            push_single_motion_sample(
                                scene, aid, t, x, y, plane, ori, anim, frame, pose,
                            );
                        }
                    }
                }
                if let Some(boats_arr) = payload.get("boats").and_then(|a| a.as_array()) {
                    ingest_boat_poses(t, boats_arr, scene, &state.active_boats);
                }
            }
            "osrs.camera" => {
                if let Some(c) = payload.get("camera").and_then(|a| a.as_array()) {
                    if c.len() >= 8 {
                        let vw = c[6].as_f64().unwrap_or(765.0);
                        let vh = c[7].as_f64().unwrap_or(503.0);
                        state.viewport_w = vw.round() as i32;
                        state.viewport_h = vh.round() as i32;
                        rec.cameras.push(CameraSample {
                            t,
                            x: c[0].as_f64().unwrap_or(0.0),
                            y: c[1].as_f64().unwrap_or(0.0),
                            height: c[2].as_f64().unwrap_or(800.0),
                            yaw: c[3].as_f64().unwrap_or(0.0),
                            pitch: c[4].as_f64().unwrap_or(256.0),
                            scale: c[5].as_f64().unwrap_or(512.0),
                            viewport_w: vw,
                            viewport_h: vh,
                        });
                    }
                }
            }
            "osrs.projectile" => {
                let graphic = payload.get("graphic").and_then(|x| x.as_u64()).unwrap_or(0) as u32;
                let from = parse_vec3(payload.get("from"));
                let to = parse_vec3(payload.get("to"));
                let start_in = payload.get("start_in").and_then(|x| x.as_f64()).unwrap_or(0.0);
                let end_in = payload.get("end_in").and_then(|x| x.as_f64()).unwrap_or(0.6);
                let start_height = payload
                    .get("start_height")
                    .and_then(|x| x.as_f64())
                    .unwrap_or(128.0);
                let end_height = payload
                    .get("end_height")
                    .and_then(|x| x.as_f64())
                    .unwrap_or(128.0);
                let slope = payload.get("slope").and_then(|x| x.as_f64()).unwrap_or(16.0);
                let start_pos = payload
                    .get("start_pos")
                    .and_then(|x| x.as_f64())
                    .unwrap_or(0.0);
                let source = payload
                    .get("source")
                    .and_then(|s| s.as_str())
                    .map(String::from);
                let target = payload
                    .get("target")
                    .and_then(|s| s.as_str())
                    .map(String::from);
                rec.scenes.last_mut().unwrap().projectiles.push(ProjectileEvent {
                    t,
                    graphic,
                    source,
                    target,
                    from,
                    to,
                    start_in,
                    end_in,
                    start_height,
                    end_height,
                    slope,
                    start_pos,
                });
            }
            "osrs.hit" => {
                let target = payload
                    .get("target")
                    .and_then(|s| s.as_str())
                    .unwrap_or(user_id)
                    .to_string();
                let amount = payload.get("amount").and_then(|x| x.as_i64()).unwrap_or(0) as i32;
                let hitsplat_type = payload
                    .get("hitsplat_type")
                    .and_then(|x| x.as_i64())
                    .unwrap_or(16) as i32;
                let remaining = payload
                    .get("hitsplat_remaining")
                    .and_then(|x| x.as_f64())
                    .unwrap_or(1.0);
                rec.scenes.last_mut().unwrap().hits.push(HitEvent {
                    t,
                    target,
                    amount,
                    hitsplat_type,
                    remaining,
                });
            }
            "osrs.head_icons" => {
                if let Some(icons) = payload.get("icons").and_then(|a| a.as_array()) {
                    let scene = rec.scenes.last_mut().unwrap();
                    for row in icons {
                        let Some(cols) = row.as_array() else { continue };
                        if cols.len() >= 3 {
                            if let Some(aid) = cols[0].as_str() {
                                scene.head_icons.entry(aid.to_string()).or_default().push(
                                    HeadIconSample {
                                        t,
                                        prayer: cols[1].as_i64().unwrap_or(-1) as i32,
                                        skull: cols[2].as_i64().unwrap_or(-1) as i32,
                                    },
                                );
                            }
                        }
                    }
                }
            }
            "osrs.audio" => {
                if let Some(m) = payload.get("master").and_then(|x| x.as_u64()) {
                    rec.audio_settings.master = m.min(100) as u8;
                }
                if let Some(s) = payload.get("sounds").and_then(|x| x.as_u64()) {
                    rec.audio_settings.sounds = s.min(100) as u8;
                }
                if let Some(a) = payload.get("area_sounds").and_then(|x| x.as_u64()) {
                    rec.audio_settings.area_sounds = a.min(100) as u8;
                }
            }
            "osrs.sound" => {
                if let Some(sound_id) = payload.get("sound").and_then(|x| x.as_u64()) {
                    let delay = payload.get("delay").and_then(|x| x.as_u64()).unwrap_or(0) as u16;
                    rec.sounds.push(SoundEvent {
                        t,
                        sound_id: sound_id as u32,
                        delay,
                    });
                }
            }
            "osrs.microphone" => {
                parse_microphone_chunk(t, payload, &mut rec.voice_chunks, &mut state.voice_bytes);
            }
            "osrs.widgets" => {
                if let Some(ev) = parse_widget_event(t, payload) {
                    if let WidgetEvent::Canvas { width, height, .. } = ev {
                        if width > 0 && height > 0 {
                            state.canvas_w = width;
                            state.canvas_h = height;
                        }
                    }
                    rec.widget_events.push(ev);
                }
            }
            "osrs.click" => {
                parse_click_event(t, payload, state, &mut rec.clicks);
            }
            "osrs.boss_hp" => {
                let shown = payload.get("shown").and_then(|b| b.as_bool()).unwrap_or(false);
                let npc_id = payload.get("npc_id").and_then(|x| x.as_i64()).unwrap_or(-1) as i32;
                let hp = payload.get("hp").and_then(|x| x.as_i64()).unwrap_or(0) as i32;
                let max_hp = payload.get("max").and_then(|x| x.as_i64()).unwrap_or(0) as i32;
                let is_boss = payload.get("boss").and_then(|b| b.as_bool()).unwrap_or(true);
                let actor = payload
                    .get("actor")
                    .and_then(|s| s.as_str())
                    .map(String::from);
                rec.boss_hp.push(BossHpEvent {
                    t,
                    shown,
                    npc_id,
                    hp,
                    max_hp,
                    is_boss,
                    actor,
                });
            }
            "osrs.chatbox" => {
                if let Some(text) = payload.get("text").and_then(|s| s.as_str()) {
                    if !text.trim().is_empty() && rec.chatbox.len() < 4_000 {
                        let kind = payload
                            .get("kind")
                            .or_else(|| payload.get("type"))
                            .and_then(|s| s.as_str())
                            .unwrap_or("game")
                            .to_string();
                        rec.chatbox.push(ChatboxLine {
                            t,
                            kind,
                            text: text.to_string(),
                        });
                    }
                }
            }
            _ => {}
        }
        Ok(())
    }

    /// Return the index of the active scene at timestamp `t`.
    pub fn scene_index_at(&self, t: f64) -> usize {
        if self.scenes.len() <= 1 {
            return 0;
        }
        let idx = self.scenes.partition_point(|s| s.start_t <= t);
        idx.saturating_sub(1).min(self.scenes.len() - 1)
    }

    /// Return the active `SceneData` at timestamp `t`.
    pub fn scene_at(&self, t: f64) -> &SceneData {
        &self.scenes[self.scene_index_at(t)]
    }

    /// Return the active sky color at timestamp `t`, suppressing brief black transition flashes
    /// (matching `3d-recorder` `Recording.skyAt`).
    pub fn sky_color_at(&self, t: f64) -> u32 {
        if self.sky_colors.is_empty() {
            return self.sky_color;
        }
        let idx = self.sky_colors.partition_point(|&(st, _)| st <= t);
        if idx == 0 {
            return self.sky_colors[0].1;
        }
        let i = idx - 1;
        let (kt, col) = self.sky_colors[i];
        if col == 0 && i + 1 < self.sky_colors.len() && self.sky_colors[i + 1].1 != 0 {
            if i == 0 && kt < 0.05 && self.sky_colors[1].0 <= 0.6 {
                return self.sky_colors[1].1;
            }
            if i > 0 && self.sky_colors[i + 1].0 - kt <= 0.2 {
                return self.sky_colors[i - 1].1;
            }
        }
        col
    }

    pub fn sample_actor(&self, actor: &ActorTrack, t: f64) -> Option<ActorSample> {
        sample_actor_track(actor, t)
    }

    pub fn sample_camera(&self, t: f64) -> Option<CameraSample> {
        if self.cameras.is_empty() {
            return None;
        }
        let idx = self.cameras.partition_point(|c| c.t <= t);
        if idx == 0 {
            return Some(self.cameras[0]);
        }
        if idx >= self.cameras.len() {
            return Some(*self.cameras.last().unwrap());
        }
        let a = self.cameras[idx - 1];
        let b = self.cameras[idx];
        let dt = b.t - a.t;
        if dt <= 1e-6 || dt > 2.0 {
            return Some(a);
        }
        // Do not interpolate camera across a scene jump or teleport
        if (b.x - a.x).hypot(b.y - a.y) > 20.0 {
            return Some(a);
        }
        let alpha = ((t - a.t) / dt).clamp(0.0, 1.0);
        Some(CameraSample {
            t,
            x: a.x + (b.x - a.x) * alpha,
            y: a.y + (b.y - a.y) * alpha,
            height: a.height + (b.height - a.height) * alpha,
            yaw: lerp_angle_2048(a.yaw, b.yaw, alpha),
            pitch: a.pitch + (b.pitch - a.pitch) * alpha,
            scale: a.scale + (b.scale - a.scale) * alpha,
            viewport_w: a.viewport_w,
            viewport_h: a.viewport_h,
        })
    }

    pub fn appearance_at(&self, actor_id: &str, t: f64) -> Option<&Appearance> {
        let list = self.appearances.get(actor_id)?;
        if list.is_empty() {
            return None;
        }
        let idx = list.partition_point(|a| a.t <= t);
        Some(&list[idx.saturating_sub(1)])
    }
}

pub fn sample_actor_track(actor: &ActorTrack, t: f64) -> Option<ActorSample> {
    if !actor.lifecycle.is_empty() {
        let mut present = actor.lifecycle[0].1;
        if t < actor.lifecycle[0].0 && !present {
            present = true;
        } else if t < actor.lifecycle[0].0 && present {
            return None;
        } else {
            for &(lt, p) in &actor.lifecycle {
                if lt <= t {
                    present = p;
                } else {
                    break;
                }
            }
        }
        if !present {
            return None;
        }
    }

    let list = if !actor.motion.is_empty() {
        &actor.motion
    } else {
        &actor.poses
    };
    if list.is_empty() {
        return None;
    }
    let first_t = list[0]
        .t
        .min(actor.poses.first().map(|p| p.t).unwrap_or(f64::INFINITY));
    let last_t = list
        .last()
        .unwrap()
        .t
        .max(actor.poses.last().map(|p| p.t).unwrap_or(0.0));
    if actor.id != "player" {
        if t < first_t - 0.1 {
            return None;
        }
        if actor.lifecycle.is_empty() && t > last_t + 2.0 {
            return None;
        }
    }

    let idx = list.partition_point(|s| s.t <= t);
    let mut out = if idx == 0 {
        list[0].clone()
    } else if idx >= list.len() {
        list.last().unwrap().clone()
    } else {
        let a = &list[idx - 1];
        let b = &list[idx];
        let dt = b.t - a.t;
        if dt <= 1e-6 || dt > 1.5 || a.plane != b.plane || (b.x - a.x).hypot(b.y - a.y) > 8.0 {
            a.clone()
        } else {
            let alpha = ((t - a.t) / dt).clamp(0.0, 1.0);
            let ori =
                lerp_angle_2048(a.orientation as f64, b.orientation as f64, alpha).round() as i32;
            ActorSample {
                t,
                anim_t: a.anim_t,
                pose_t: a.pose_t,
                x: a.x + (b.x - a.x) * alpha,
                y: a.y + (b.y - a.y) * alpha,
                plane: a.plane,
                orientation: ori & 2047,
                animation: a.animation,
                frame: a.frame,
                pose_animation: a.pose_animation,
                npc_id: if a.npc_id >= 0 { a.npc_id } else { actor.npc_id },
            }
        }
    };

    if !actor.poses.is_empty() {
        let pidx = actor.poses.partition_point(|p| p.t <= t);
        if pidx > 0 {
            let p = &actor.poses[pidx - 1];
            let last_motion_t = actor.motion.last().map(|m| m.t).unwrap_or(-1.0);
            if !actor.motion.is_empty() && p.t > last_motion_t + 0.05 {
                // Actor stopped emitting motion packets while standing still; keep action/pose
                // animations in sync with tick-level `osrs.poses` / `player.position` updates.
                if p.animation != out.animation {
                    out.animation = p.animation;
                    out.frame = p.frame;
                    out.anim_t = p.anim_t;
                } else if p.t > out.anim_t && p.frame >= 0 && p.frame != out.frame {
                    out.frame = p.frame;
                    out.anim_t = p.anim_t;
                }
                if p.pose_animation != out.pose_animation {
                    out.pose_animation = p.pose_animation;
                    out.pose_t = p.pose_t;
                }
            } else if p.t > out.anim_t && p.animation == out.animation && p.frame >= 0 && p.frame != out.frame {
                out.frame = p.frame;
                out.anim_t = p.anim_t;
            }
        }
    }
    Some(out)
}

#[inline]
fn carry_animation_starts(
    prev: Option<&ActorSample>,
    t: f64,
    plane: i32,
    anim: i32,
    frame: i32,
    pose: i32,
) -> (f64, f64) {
    if let Some(p) = prev {
        let dt = t - p.t;
        if (0.0..=1.25).contains(&dt) && p.plane == plane {
            let anim_t = if p.animation == anim && p.frame == frame {
                p.anim_t
            } else {
                t
            };
            let pose_t = if p.pose_animation == pose {
                p.pose_t
            } else {
                t
            };
            return (anim_t, pose_t);
        }
    }
    (t, t)
}

fn push_decoded_motion_samples(t: f64, samples: Vec<DecodedMotionSample>, scene: &mut SceneData) {
    for (aid, x, y, plane, ori, anim, frame, pose) in samples {
        push_single_motion_sample(scene, &aid, t, x, y, plane, ori, anim, frame, pose);
    }
}

#[allow(clippy::too_many_arguments)]
fn push_single_motion_sample(
    scene: &mut SceneData,
    aid: &str,
    t: f64,
    x: f64,
    y: f64,
    plane: i32,
    ori: i32,
    anim: i32,
    frame: i32,
    pose: i32,
) {
    let actor = scene
        .actors
        .entry(aid.to_string())
        .or_insert_with(|| ActorTrack {
            id: aid.to_string(),
            npc_id: -1,
            ..Default::default()
        });
    let plane = plane.clamp(0, 3);
    let (anim_t, pose_t) = carry_animation_starts(actor.motion.last(), t, plane, anim, frame, pose);
    actor.motion.push(ActorSample {
        t,
        anim_t,
        pose_t,
        x,
        y,
        plane,
        orientation: ori & 2047,
        animation: anim,
        frame,
        pose_animation: pose,
        npc_id: actor.npc_id,
    });
}

fn ingest_boat_poses(
    t: f64,
    boats_arr: &[Value],
    scene: &mut SceneData,
    active_boats: &HashMap<String, usize>,
) {
    for row in boats_arr {
        let Some(cols) = row.as_array() else { continue };
        if cols.len() < 6 {
            continue;
        }
        let Some(bid) = cols[0].as_str() else { continue };
        let x = cols[1].as_f64().unwrap_or(0.0);
        let y = cols[2].as_f64().unwrap_or(0.0);
        let plane = cols[3].as_i64().unwrap_or(0).clamp(0, 3) as i32;
        let dx = cols[4].as_f64().unwrap_or(0.0);
        let dy = cols[5].as_f64().unwrap_or(0.0);
        if x.abs() > 100_000.0 || y.abs() > 100_000.0 || dx.hypot(dy) < 0.5 {
            continue;
        }
        let heading = dy.atan2(dx);
        let list = scene.boats.entry(bid.to_string()).or_default();
        let target_idx = active_boats.get(bid).copied().or_else(|| {
            if list.is_empty() {
                list.push(BoatData {
                    id: bid.to_string(),
                    start_t: scene.start_t,
                    ..Default::default()
                });
            }
            Some(list.len() - 1)
        });
        if let Some(idx) = target_idx {
            if let Some(boat) = list.get_mut(idx) {
                boat.poses.push(BoatPose {
                    t,
                    x,
                    y,
                    plane,
                    heading,
                });
            }
        }
    }
}

fn record_actor_graphic(actor: &mut ActorTrack, t: f64, graphic_id: i32, graphic_height: i32) {
    if !(0..=65535).contains(&graphic_id) {
        if let Some(last) = actor.graphics.last_mut() {
            if last.end_t.is_infinite() {
                last.end_t = t;
            }
        }
        return;
    }
    let gid = graphic_id as u32;
    if let Some(last) = actor.graphics.last_mut() {
        if last.end_t.is_infinite() && last.id == gid && t - last.start_t < 10.0 {
            last.height = graphic_height;
            return;
        }
        if last.end_t.is_infinite() {
            last.end_t = t;
        }
    }
    actor.graphics.push(ActorGraphic {
        id: gid,
        height: graphic_height,
        start_t: t,
        end_t: f64::INFINITY,
    });
}

pub fn lerp_angle_2048(a: f64, b: f64, t: f64) -> f64 {
    let mut diff = (b - a) % 2048.0;
    if diff > 1024.0 {
        diff -= 2048.0;
    } else if diff < -1024.0 {
        diff += 2048.0;
    }
    (a + diff * t).rem_euclid(2048.0)
}

fn parse_vec3(v: Option<&Value>) -> [f64; 3] {
    if let Some(arr) = v.and_then(|a| a.as_array()) {
        [
            arr.first().and_then(|x| x.as_f64()).unwrap_or(0.0),
            arr.get(1).and_then(|x| x.as_f64()).unwrap_or(0.0),
            arr.get(2).and_then(|x| x.as_f64()).unwrap_or(0.0),
        ]
    } else {
        [0.0, 0.0, 0.0]
    }
}

fn parse_ground(payload: &Value, terrain: &mut TerrainData, use_base_coords: bool) {
    let base_x = if use_base_coords {
        payload.get("base_x").and_then(|x| x.as_i64()).unwrap_or(0) as i32
    } else {
        0
    };
    let base_y = if use_base_coords {
        payload.get("base_y").and_then(|x| x.as_i64()).unwrap_or(0) as i32
    } else {
        0
    };
    let plane = payload.get("plane").and_then(|x| x.as_i64()).unwrap_or(0) as i32;
    let x_start = payload.get("x").and_then(|x| x.as_i64()).unwrap_or(0) as i32;

    if let Some(bridges) = payload.get("bridges").and_then(|a| a.as_array()) {
        let mut i = 0;
        while i + 1 < bridges.len() {
            let bx = bridges[i].as_i64().unwrap_or(0) as i32;
            let by = bridges[i + 1].as_i64().unwrap_or(0) as i32;
            terrain.bridges.insert((base_x + bx, base_y + by));
            i += 2;
        }
    }

    if let Some(heights) = payload.get("heights").and_then(|a| a.as_array()) {
        for (col_idx, col_val) in heights.iter().enumerate() {
            let Some(col) = col_val.as_array() else { continue };
            let wx = base_x + x_start + col_idx as i32;
            let mut acc = 0i32;
            for (sy, d) in col.iter().enumerate() {
                acc += d.as_i64().unwrap_or(0) as i32;
                terrain.heights.insert((wx, base_y + sy as i32, plane), acc);
            }
        }
    }

    if let Some(tiles) = payload.get("tiles").and_then(|a| a.as_array()) {
        for (col_idx, col_val) in tiles.iter().enumerate() {
            let Some(col) = col_val.as_array() else { continue };
            let wx = base_x + x_start + col_idx as i32;
            for (sy, cell) in col.iter().enumerate() {
                let Some(arr) = cell.as_array() else { continue };
                if arr.is_empty() {
                    continue;
                }
                let first = arr[0].as_i64().unwrap_or(0) as i32;
                if first < 0 {
                    let shape = (-first) as usize;
                    let rotation = arr.get(1).and_then(|x| x.as_i64()).unwrap_or(0) as usize;
                    let mut faces = Vec::new();
                    let mut i = 2;
                    while i + 3 < arr.len() {
                        let ca = arr[i].as_i64().unwrap_or(12345678) as i32;
                        let db = arr[i + 1].as_i64().unwrap_or(0) as i32;
                        let dc = arr[i + 2].as_i64().unwrap_or(0) as i32;
                        let tex = arr[i + 3].as_i64().unwrap_or(-1) as i32;
                        let cb = if ca == 12345678 { 12345678 } else { ca + db };
                        let cc = if ca == 12345678 { 12345678 } else { ca + dc };
                        faces.push((ca, cb, cc, tex));
                        i += 4;
                    }
                    terrain.tiles.insert(
                        (wx, base_y + sy as i32, plane),
                        TileEntry::Shaped {
                            shape,
                            rotation,
                            faces,
                        },
                    );
                } else if arr.len() >= 4 {
                    let sw = first;
                    let dse = arr[1].as_i64().unwrap_or(0) as i32;
                    let dne = arr[2].as_i64().unwrap_or(0) as i32;
                    let dnw = arr[3].as_i64().unwrap_or(0) as i32;
                    let tex = arr.get(4).and_then(|x| x.as_i64()).unwrap_or(-1) as i32;
                    let se = if sw == 12345678 { 12345678 } else { sw + dse };
                    let ne = if sw == 12345678 { 12345678 } else { sw + dne };
                    let nw = if sw == 12345678 { 12345678 } else { sw + dnw };
                    terrain.tiles.insert(
                        (wx, base_y + sy as i32, plane),
                        TileEntry::Paint {
                            sw,
                            se,
                            ne,
                            nw,
                            texture: tex,
                        },
                    );
                }
            }
        }
    }
}

fn parse_instance_heights(payload: &Value, terrain: &mut TerrainData) {
    let base_x = payload.get("base_x").and_then(|x| x.as_i64()).unwrap_or(0) as i32;
    let base_y = payload.get("base_y").and_then(|x| x.as_i64()).unwrap_or(0) as i32;
    let plane = payload.get("plane").and_then(|x| x.as_i64()).unwrap_or(0) as i32;
    if let Some(grid) = payload.get("heights").and_then(|a| a.as_array()) {
        for (sx, col_val) in grid.iter().enumerate() {
            let Some(col) = col_val.as_array() else { continue };
            for (sy, hv) in col.iter().enumerate() {
                if let Some(h) = hv.as_i64() {
                    terrain
                        .heights
                        .entry((base_x + sx as i32, base_y + sy as i32, plane))
                        .or_insert(h as i32);
                }
            }
        }
    }
}

fn parse_objects(
    t: f64,
    scene_start: f64,
    payload: &Value,
    out: &mut HashMap<String, Vec<SceneryEvent>>,
) {
    let scope = payload
        .get("scope")
        .and_then(|s| s.as_str())
        .unwrap_or("baseline");
    let is_baseline = scope == "baseline";
    let push_obj = |o: &Value, present: bool, out: &mut HashMap<String, Vec<SceneryEvent>>| {
        let x = o
            .get("anchor_x")
            .or_else(|| o.get("x"))
            .and_then(|v| v.as_i64())
            .unwrap_or(0) as i32;
        let y = o
            .get("anchor_y")
            .or_else(|| o.get("y"))
            .and_then(|v| v.as_i64())
            .unwrap_or(0) as i32;
        let plane = o.get("plane").and_then(|v| v.as_i64()).unwrap_or(0) as i32;
        let raw_id = o.get("id").and_then(|v| v.as_i64()).unwrap_or(0) as u32;
        let id = o
            .get("impostor_id")
            .and_then(|v| v.as_i64())
            .filter(|&v| v >= 0)
            .map(|v| v as u32)
            .unwrap_or(raw_id);
        let obj_type = o.get("type").and_then(|v| v.as_i64()).unwrap_or(10) as i32;
        let orientation = o.get("orientation").and_then(|v| v.as_i64()).unwrap_or(0) as i32;
        let animation = o.get("animation").and_then(|v| v.as_i64()).unwrap_or(-1) as i32;
        // Key by base `raw_id` so impostor/variant transforms replace the previous state cleanly.
        let key = format!("{}:{}:{}:{}:{}", x, y, plane, obj_type, raw_id);
        let track = out.entry(key).or_default();
        let ev_t = if is_baseline && track.is_empty() {
            scene_start
        } else {
            t
        };
        if is_baseline {
            if let Some(prev) = track.last() {
                if prev.present && prev.id == id && prev.animation == animation {
                    return;
                }
            }
        }
        track.push(SceneryEvent {
            t: ev_t,
            x,
            y,
            plane,
            id,
            obj_type,
            orientation,
            animation,
            present,
        });
    };

    if let Some(arr) = payload.get("objects").and_then(|a| a.as_array()) {
        let present = scope != "despawned" && scope != "removed" && scope != "remove";
        for o in arr {
            push_obj(o, present, out);
        }
    } else if payload.get("id").is_some() {
        let action = payload
            .get("action")
            .and_then(|s| s.as_str())
            .unwrap_or(scope);
        let present = action != "despawn" && action != "despawned" && action != "removed" && action != "remove";
        push_obj(payload, present, out);
    }
}

fn parse_boat(
    t: f64,
    payload: &Value,
    scene: &mut SceneData,
    active_boats: &mut HashMap<String, usize>,
) {
    let Some(bid) = payload.get("boat").and_then(|s| s.as_str()) else {
        return;
    };
    let scope = payload.get("scope").and_then(|s| s.as_str()).unwrap_or("");
    let eff_t = if (t - scene.start_t).abs() < 0.05 {
        scene.start_t
    } else {
        t
    };

    match scope {
        "gone" => {
            if let Some(idx) = active_boats.remove(bid) {
                if let Some(list) = scene.boats.get_mut(bid) {
                    if let Some(boat) = list.get_mut(idx) {
                        boat.until_t = eff_t;
                    }
                }
            }
        }
        "scene" => {
            let sx = payload.get("size_x").and_then(|v| v.as_i64()).unwrap_or(0) as i32;
            let sy = payload.get("size_y").and_then(|v| v.as_i64()).unwrap_or(0) as i32;
            let list = scene.boats.entry(bid.to_string()).or_default();
            let need_new = match active_boats.get(bid).and_then(|&i| list.get(i)) {
                None => true,
                Some(b) => (sx > 0 && sx != b.width) || (sy > 0 && sy != b.length),
            };
            let idx = if need_new {
                if let Some(&old_i) = active_boats.get(bid) {
                    if let Some(old_b) = list.get_mut(old_i) {
                        old_b.until_t = eff_t;
                    }
                }
                list.push(BoatData {
                    id: bid.to_string(),
                    start_t: eff_t,
                    until_t: f64::INFINITY,
                    width: if sx > 0 { sx } else { 8 },
                    length: if sy > 0 { sy } else { 16 },
                    ..Default::default()
                });
                let new_i = list.len() - 1;
                active_boats.insert(bid.to_string(), new_i);
                new_i
            } else {
                active_boats[bid]
            };
            let boat = &mut list[idx];
            if let Some(arr) = payload.get("objects").and_then(|a| a.as_array()) {
                let mut objs = Vec::with_capacity(arr.len());
                let mut min_x = i32::MAX;
                let mut min_y = i32::MAX;
                let mut max_x = i32::MIN;
                let mut max_y = i32::MIN;
                for o in arr {
                    let x = o
                        .get("anchor_x")
                        .or_else(|| o.get("x"))
                        .and_then(|v| v.as_i64())
                        .unwrap_or(0) as i32;
                    let y = o
                        .get("anchor_y")
                        .or_else(|| o.get("y"))
                        .and_then(|v| v.as_i64())
                        .unwrap_or(0) as i32;
                    let plane = o.get("plane").and_then(|v| v.as_i64()).unwrap_or(0) as i32;
                    let id = o
                        .get("impostor_id")
                        .and_then(|v| v.as_i64())
                        .filter(|&v| v >= 0)
                        .or_else(|| o.get("id").and_then(|v| v.as_i64()))
                        .unwrap_or(0) as u32;
                    let obj_type = o.get("type").and_then(|v| v.as_i64()).unwrap_or(10) as i32;
                    let orientation = o.get("orientation").and_then(|v| v.as_i64()).unwrap_or(0) as i32;
                    let animation = o.get("animation").and_then(|v| v.as_i64()).unwrap_or(-1) as i32;
                    min_x = min_x.min(x);
                    min_y = min_y.min(y);
                    max_x = max_x.max(x + 1);
                    max_y = max_y.max(y + 1);
                    objs.push(SceneryEvent {
                        t: eff_t,
                        x,
                        y,
                        plane,
                        id,
                        obj_type,
                        orientation,
                        animation,
                        present: true,
                    });
                }
                boat.looks.push(BoatLook {
                    t: eff_t,
                    objects: objs,
                    min_x,
                    min_y,
                    max_x,
                    max_y,
                });
            }
        }
        "ground" => {
            if let Some(&idx) = active_boats.get(bid) {
                if let Some(boat) = scene.boats.get_mut(bid).and_then(|l| l.get_mut(idx)) {
                    parse_ground(payload, &mut boat.terrain, false);
                    for &(_, _, p) in boat.terrain.tiles.keys() {
                        if p > 0 && (boat.deck_plane < 0 || p < boat.deck_plane) {
                            boat.deck_plane = p;
                        }
                    }
                }
            }
        }
        _ => {}
    }
}

fn parse_ground_graphics(
    t: f64,
    payload: &Value,
    out: &mut Vec<GroundGraphicEvent>,
    active: &mut HashMap<u32, usize>,
) {
    let ran = payload.get("ran").and_then(|a| a.as_array());
    if let Some(spawn) = payload.get("spawn").and_then(|a| a.as_array()) {
        for (i, item) in spawn.iter().enumerate() {
            if out.len() >= 10_000 {
                break;
            }
            let Some(vals) = item.as_array() else { continue };
            if vals.len() < 7 {
                continue;
            }
            let key = vals[0].as_u64().unwrap_or(0) as u32;
            let id = vals[1].as_u64().unwrap_or(0) as u32;
            let x = vals[2].as_f64().unwrap_or(0.0);
            let y = vals[3].as_f64().unwrap_or(0.0);
            let plane = vals[4].as_i64().unwrap_or(0).clamp(0, 3) as i32;
            let height = vals[5].as_f64().unwrap_or(0.0);
            let frame = vals[6].as_i64().unwrap_or(0) as i32;
            let elapsed = ran
                .and_then(|r| r.get(i))
                .and_then(|v| v.as_f64())
                .unwrap_or(0.0)
                .clamp(0.0, 10_800.0);
            if key == 0 || active.contains_key(&key) {
                continue;
            }
            let idx = out.len();
            out.push(GroundGraphicEvent {
                key,
                id,
                start_t: t,
                end_t: f64::INFINITY,
                x,
                y,
                plane,
                height,
                frame,
                elapsed,
            });
            active.insert(key, idx);
        }
    }
    if let Some(end) = payload.get("end").and_then(|a| a.as_array()) {
        for k in end {
            let key = k.as_u64().unwrap_or(0) as u32;
            if let Some(idx) = active.remove(&key) {
                if let Some(ev) = out.get_mut(idx) {
                    ev.end_t = ev.end_t.min(t);
                }
            }
        }
    }
}

fn parse_ground_items(t: f64, payload: &Value, out: &mut Vec<GroundItemEvent>) {
    let scope = payload.get("scope").and_then(|s| s.as_str()).unwrap_or("");
    let remove = scope == "despawned" || scope == "removed";
    if scope == "scene" {
        let bx = payload.get("base_x").and_then(|v| v.as_i64()).unwrap_or(-1) as i32;
        let by = payload.get("base_y").and_then(|v| v.as_i64()).unwrap_or(-1) as i32;
        let size = payload.get("size").and_then(|v| v.as_i64()).unwrap_or(0) as i32;
        if bx < 0 || by < 0 || size <= 0 || size > 256 {
            return;
        }
        for d in out.iter_mut() {
            if d.end_t > t && d.x >= bx && d.x - bx < size && d.y >= by && d.y - by < size {
                d.end_t = t;
            }
        }
    } else if !remove && scope != "baseline" && scope != "spawned" {
        return;
    }

    let Some(items) = payload.get("items").and_then(|a| a.as_array()) else {
        return;
    };
    for item in items {
        let Some(a) = item.as_array() else { continue };
        if a.len() < 5 {
            continue;
        }
        let x = a[0].as_i64().unwrap_or(-1) as i32;
        let y = a[1].as_i64().unwrap_or(-1) as i32;
        let plane = a[2].as_i64().unwrap_or(-1) as i32;
        let item_id = a[3].as_i64().unwrap_or(-1);
        let quantity = a[4].as_i64().unwrap_or(0) as i32;
        if x < 0 || y < 0 || !(0..=3).contains(&plane) || item_id < 0 || quantity <= 0 {
            continue;
        }
        if remove {
            if let Some(d) = out.iter_mut().rev().find(|d| {
                d.end_t > t
                    && d.x == x
                    && d.y == y
                    && d.plane == plane
                    && d.item_id == item_id as u32
                    && d.quantity == quantity
            }) {
                d.end_t = t;
            }
            continue;
        }
        if out.len() < 50_000 {
            out.push(GroundItemEvent {
                start_t: t,
                end_t: f64::INFINITY,
                x,
                y,
                plane,
                item_id: item_id as u32,
                quantity,
            });
        }
    }
}

fn parse_microphone_chunk(
    elapsed: f64,
    payload: &Value,
    out: &mut Vec<VoiceChunk>,
    total_bytes: &mut usize,
) {
    if out.len() >= 72_000 || *total_bytes >= MAX_VOICE_BYTES {
        return;
    }
    let Some(start_s) = payload.get("start_s").and_then(|v| v.as_f64()) else {
        return;
    };
    let Some(b64) = payload.get("pcm16le").and_then(|v| v.as_str()) else {
        return;
    };
    let timing_s = payload
        .get("timing_ms")
        .and_then(|v| v.as_f64())
        .unwrap_or(0.0)
        / 1000.0;
    if !start_s.is_finite()
        || !timing_s.is_finite()
        || timing_s.abs() > 1.0
        || start_s < 0.0
        || start_s > elapsed + timing_s.max(0.0) + 0.01
    {
        return;
    }
    let Ok(raw) = base64::engine::general_purpose::STANDARD
        .decode(b64)
        .or_else(|_| base64::engine::general_purpose::STANDARD_NO_PAD.decode(b64))
    else {
        return;
    };
    if raw.is_empty() || raw.len() % 2 != 0 || raw.len() > 64_000 || *total_bytes + raw.len() > MAX_VOICE_BYTES {
        return;
    }
    let mut pcm = Vec::with_capacity(raw.len() / 2);
    for &pair in raw.as_chunks::<2>().0 {
        pcm.push(i16::from_le_bytes(pair));
    }
    *total_bytes += raw.len();
    out.push(VoiceChunk { start_s, pcm });
}

fn parse_click_event(
    t: f64,
    payload: &Value,
    state: &ParseState,
    out: &mut Vec<ClickEvent>,
) {
    if out.len() >= 20_000 {
        return;
    }
    let Some(xy) = payload.get("at").and_then(|a| a.as_array()) else {
        return;
    };
    if xy.len() < 2 {
        return;
    }
    let x = xy[0].as_f64().unwrap_or(-1.0);
    let y = xy[1].as_f64().unwrap_or(-1.0);
    if x < 0.0 || y < 0.0 {
        return;
    }
    let (cw, ch) = payload
        .get("canvas")
        .and_then(|a| a.as_array())
        .filter(|a| a.len() >= 2)
        .map(|a| {
            (
                a[0].as_i64().unwrap_or(0) as i32,
                a[1].as_i64().unwrap_or(0) as i32,
            )
        })
        .filter(|&(w, h)| w > 0 && h > 0)
        .unwrap_or_else(|| {
            if state.canvas_w > 0 && state.canvas_h > 0 {
                (state.canvas_w, state.canvas_h)
            } else {
                (state.viewport_w.max(765), state.viewport_h.max(503))
            }
        });
    if x >= cw as f64 || y >= ch as f64 {
        return;
    }
    let kind = payload
        .get("kind")
        .or_else(|| payload.get("action"))
        .and_then(|s| s.as_str())
        .unwrap_or("");
    let group = payload
        .get("group")
        .and_then(|v| v.as_u64())
        .map(|g| g as u32);
    let is_action = !matches!(kind, "" | "walk" | "WALK")
        && (payload.get("target").is_some() || !kind.is_empty());
    out.push(ClickEvent {
        t,
        norm_x: (x / cw as f64) as f32,
        norm_y: (y / ch as f64) as f32,
        raw_x: x as f32,
        raw_y: y as f32,
        canvas_w: cw,
        canvas_h: ch,
        group,
        is_action,
    });
}

fn parse_widget_event(t: f64, payload: &Value) -> Option<WidgetEvent> {
    if let Some(canvas) = payload.get("canvas").and_then(|a| a.as_array()) {
        if canvas.len() >= 2 {
            let width = canvas[0].as_i64().unwrap_or(765) as i32;
            let height = canvas[1].as_i64().unwrap_or(503) as i32;
            let resizable = payload
                .get("resizable")
                .and_then(|b| b.as_bool())
                .unwrap_or(true);
            return Some(WidgetEvent::Canvas {
                t,
                width,
                height,
                resizable,
            });
        }
    }

    let group = payload.get("group").and_then(|x| x.as_u64())? as u32;
    let closed = payload
        .get("closed")
        .and_then(|b| b.as_bool())
        .unwrap_or(false);
    let whole = closed
        || payload
            .get("whole")
            .and_then(|b| b.as_bool())
            .unwrap_or(false);
    let withheld = closed
        || payload
            .get("withheld")
            .and_then(|b| b.as_bool())
            .unwrap_or(false);
    let parent = payload
        .get("parent")
        .and_then(|x| x.as_i64())
        .map(|x| x as i32);

    let mut comps = Vec::new();
    if let Some(arr) = payload.get("c").and_then(|a| a.as_array()) {
        comps.reserve(arr.len());
        for entry in arr {
            let Some(obj) = entry.as_object() else { continue };
            let Some(k) = obj.get("k").and_then(|x| x.as_u64()) else { continue };
            let mut p = WidgetCompPatch {
                k: k as u32,
                d: obj.get("d").and_then(|x| x.as_u64()).map(|x| x as u32),
                gone: obj.get("gone").and_then(|b| b.as_bool()).unwrap_or(false),
                comp_type: obj
                    .get("type")
                    .or_else(|| obj.get("t"))
                    .and_then(|x| x.as_u64())
                    .map(|x| x as u8),
                parent: obj
                    .get("parent")
                    .or_else(|| obj.get("p"))
                    .and_then(|x| x.as_i64())
                    .map(|x| x as i32),
                hidden: obj
                    .get("hidden")
                    .or_else(|| obj.get("h"))
                    .and_then(|b| b.as_bool()),
                sprite: obj
                    .get("sprite")
                    .or_else(|| obj.get("sp"))
                    .and_then(|x| x.as_i64())
                    .map(|x| x as i32),
                tile: obj
                    .get("tile")
                    .or_else(|| obj.get("tl"))
                    .and_then(|b| b.as_bool()),
                flip: obj.get("flip").or_else(|| obj.get("fl")).and_then(|v| {
                    if let Some(arr) = v.as_array() {
                        let fv = arr.first().and_then(|x| x.as_u64()).unwrap_or(0) != 0;
                        let fh = arr.get(1).and_then(|x| x.as_u64()).unwrap_or(0) != 0;
                        Some((fv as u8) | ((fh as u8) << 1))
                    } else {
                        v.as_u64().map(|x| x as u8)
                    }
                }),
                alpha: obj
                    .get("alpha")
                    .or_else(|| obj.get("op"))
                    .and_then(|x| x.as_u64())
                    .map(|x| x.min(255) as u8),
                color: obj
                    .get("color")
                    .or_else(|| obj.get("co"))
                    .and_then(|x| x.as_i64())
                    .map(|x| x as i32),
                filled: obj
                    .get("filled")
                    .or_else(|| obj.get("fi"))
                    .and_then(|b| b.as_bool()),
                text: obj
                    .get("text")
                    .or_else(|| obj.get("tx"))
                    .and_then(|s| s.as_str())
                    .map(String::from),
                font: obj
                    .get("font")
                    .or_else(|| obj.get("fn"))
                    .and_then(|x| x.as_i64())
                    .map(|x| x as i32),
                shadow: obj
                    .get("shadow")
                    .or_else(|| obj.get("sh"))
                    .and_then(|b| b.as_bool()),
                ..Default::default()
            };
            if let Some(at) = obj.get("at").and_then(|a| a.as_array()) {
                if at.len() >= 4 {
                    p.at = Some([
                        at[0].as_i64().unwrap_or(0) as i32,
                        at[1].as_i64().unwrap_or(0) as i32,
                        at[2].as_i64().unwrap_or(0) as i32,
                        at[3].as_i64().unwrap_or(0) as i32,
                    ]);
                }
            }
            if let Some(al) = obj
                .get("align")
                .or_else(|| obj.get("al"))
                .and_then(|a| a.as_array())
            {
                if al.len() >= 3 {
                    p.align = Some([
                        al[0].as_u64().unwrap_or(0) as u8,
                        al[1].as_u64().unwrap_or(0) as u8,
                        al[2].as_u64().unwrap_or(0) as u8,
                    ]);
                }
            }
            if let Some(it) = obj
                .get("item")
                .or_else(|| obj.get("it"))
                .and_then(|a| a.as_array())
            {
                if it.len() >= 2 {
                    let id = it[0].as_i64().unwrap_or(-1);
                    let qty = it[1].as_i64().unwrap_or(1) as i32;
                    let mode = it.get(2).and_then(|x| x.as_u64()).unwrap_or(0) as u8;
                    if id >= 0 {
                        p.item = Some((id as u32, qty, mode));
                    }
                }
            }
            if let Some(m) = obj
                .get("model")
                .or_else(|| obj.get("md"))
                .and_then(|a| a.as_array())
            {
                if !m.is_empty() {
                    let mid = m[0].as_i64().unwrap_or(-1) as i32;
                    let mty = m.get(1).and_then(|x| x.as_u64()).unwrap_or(1) as u8;
                    p.model = Some((mid, mty));
                }
            }
            if let Some(z) = obj
                .get("zoom")
                .or_else(|| obj.get("zm"))
                .and_then(|x| x.as_i64())
            {
                p.model_zoom = Some(z as i32);
            }
            if let Some(r) = obj
                .get("rot")
                .or_else(|| obj.get("rt"))
                .and_then(|a| a.as_array())
            {
                if r.len() >= 3 {
                    p.model_rot = Some([
                        r[0].as_i64().unwrap_or(0) as i32,
                        r[1].as_i64().unwrap_or(0) as i32,
                        r[2].as_i64().unwrap_or(0) as i32,
                    ]);
                }
            }
            if let Some(an) = obj
                .get("anim")
                .or_else(|| obj.get("an"))
                .and_then(|x| x.as_i64())
            {
                p.model_anim = Some(an as i32);
            }
            if let Some(sc) = obj
                .get("scroll")
                .or_else(|| obj.get("sc"))
                .and_then(|a| a.as_array())
            {
                if sc.len() >= 2 {
                    p.scroll = Some([
                        sc[0].as_i64().unwrap_or(0) as i32,
                        sc[1].as_i64().unwrap_or(0) as i32,
                    ]);
                }
            }
            comps.push(p);
        }
    }

    Some(WidgetEvent::GroupUpdate {
        t,
        group,
        whole,
        withheld,
        parent,
        comps,
    })
}

fn parse_skybox_mesh(payload: &Value) -> Option<SkyboxMesh> {
    if payload.get("present").and_then(|b| b.as_bool()) == Some(false) {
        return None;
    }
    let pos_arr = payload.get("positions").and_then(|a| a.as_array())?;
    let idx_arr = payload.get("indices").and_then(|a| a.as_array())?;
    let col_arr = payload.get("colors").and_then(|a| a.as_array())?;
    let v_count = pos_arr.len() / 3;
    let f_count = idx_arr.len() / 3;
    if v_count == 0 || f_count == 0 || v_count > 16_384 || f_count > 16_384 || col_arr.len() < f_count * 3 {
        return None;
    }
    let mut positions = Vec::with_capacity(v_count);
    for i in 0..v_count {
        let x = pos_arr[i * 3].as_f64()? as f32;
        let y = pos_arr[i * 3 + 1].as_f64()? as f32;
        let z = pos_arr[i * 3 + 2].as_f64()? as f32;
        if !x.is_finite() || !y.is_finite() || !z.is_finite() {
            return None;
        }
        positions.push([x, y, z]);
    }
    let alphas = payload.get("alphas").and_then(|a| a.as_array());
    let mut indices = Vec::with_capacity(f_count);
    let mut face_hsl = Vec::with_capacity(f_count);
    let mut face_alphas = Vec::with_capacity(f_count);
    for f in 0..f_count {
        let a = idx_arr[f * 3].as_u64()? as usize;
        let b = idx_arr[f * 3 + 1].as_u64()? as usize;
        let c = idx_arr[f * 3 + 2].as_u64()? as usize;
        if a >= v_count || b >= v_count || c >= v_count {
            return None;
        }
        indices.push([a, b, c]);
        face_hsl.push([
            col_arr[f * 3].as_i64().unwrap_or(0) as i32,
            col_arr[f * 3 + 1].as_i64().unwrap_or(0) as i32,
            col_arr[f * 3 + 2].as_i64().unwrap_or(0) as i32,
        ]);
        let al = alphas
            .and_then(|arr| arr.get(f))
            .and_then(|v| v.as_u64())
            .unwrap_or(0)
            .min(255) as u8;
        face_alphas.push(al);
    }
    Some(SkyboxMesh {
        positions,
        indices,
        face_hsl,
        face_alphas,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn continuous_motion_samples_preserve_anim_t_and_pose_t_and_sync_post_motion_poses() {
        let mut scene = SceneData::default();
        // 50Hz turning samples holding the same action anim=8951, frame=0, pose=823
        push_single_motion_sample(&mut scene, "player", 1.80, 10.5, 10.5, 0, 32, 8951, 0, 823);
        push_single_motion_sample(&mut scene, "player", 1.82, 10.5, 10.5, 0, 64, 8951, 0, 823);
        push_single_motion_sample(&mut scene, "player", 1.84, 10.5, 10.5, 0, 96, 8951, 0, 823);
        // Frame advances to 1 while pose remains 823
        push_single_motion_sample(&mut scene, "player", 2.06, 10.5, 10.5, 0, 512, 8951, 1, 823);

        let actor = scene.actors.get_mut("player").unwrap();
        assert!((actor.motion[2].anim_t - 1.80).abs() < 1e-6);
        assert!((actor.motion[2].pose_t - 1.80).abs() < 1e-6);
        assert!((actor.motion[3].anim_t - 2.06).abs() < 1e-6);
        assert!((actor.motion[3].pose_t - 1.80).abs() < 1e-6);

        // After motion stops at 2.06s, tick-level pose reports anim ended (-1) and idle pose 808
        actor.poses.push(ActorSample {
            t: 3.00,
            anim_t: 3.00,
            pose_t: 3.00,
            x: 10.5,
            y: 10.5,
            plane: 0,
            orientation: 512,
            animation: -1,
            frame: -1,
            pose_animation: 808,
            npc_id: -1,
        });

        let s = sample_actor_track(actor, 3.20).expect("sampled player");
        assert_eq!(s.animation, -1, "post-motion pose should clear finished animation");
        assert_eq!(s.pose_animation, 808);
        assert!((s.pose_t - 3.00).abs() < 1e-6);
    }
}
