use rayon::prelude::*;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::{Arc, Mutex};

use crate::cache::defs::{build_hsl_palette, ObjectDef};
use crate::cache::model::{trig_tables, LitFace, LitModel, ModelData};
use crate::cache::{AssetStore, TexturePixels};
use crate::e4d::{
    Appearance, BoatData, BoatPlacement, Recording, SceneData, SceneryEvent, TerrainData, TileEntry,
};
use crate::graphics::{
    apply_seasonal_foliage_to_model, apply_seasonal_tile_hsl, is_foliage_object_name,
    resolve_scene_graphics, tint_seasonal_foliage_texture, ActiveRenderer, ResolvedGraphicsProfile,
    ResolvedRoofSettings, ResolvedSceneGraphics, SceneLighting, SeasonalTheme,
};
use crate::hud::HudRenderer;
use crate::raster::{Camera, FrameBuffer, OverlayBadge, WorldTri};

/// Exact OSRS tile-shape lookup tables (from RuneLite `SceneTileModel` / `3d-recorder` `TileGeometry`, BSD 2-Clause).
pub(crate) const TILE_VERTICES: [&[usize]; 13] = [
    &[1, 3, 5, 7],
    &[1, 3, 5, 7],
    &[1, 3, 5, 7],
    &[1, 3, 5, 7, 6],
    &[1, 3, 5, 7, 6],
    &[1, 3, 5, 7, 6],
    &[1, 3, 5, 7, 6],
    &[1, 3, 5, 7, 2, 6],
    &[1, 3, 5, 7, 2, 8],
    &[1, 3, 5, 7, 2, 8],
    &[1, 3, 5, 7, 11, 12],
    &[1, 3, 5, 7, 11, 12],
    &[1, 3, 5, 7, 13, 14],
];

pub(crate) const TILE_FACES: [&[usize]; 13] = [
    &[0, 1, 2, 3, 0, 0, 1, 3],
    &[1, 1, 2, 3, 1, 0, 1, 3],
    &[0, 1, 2, 3, 1, 0, 1, 3],
    &[0, 0, 1, 2, 0, 0, 2, 4, 1, 0, 4, 3],
    &[0, 0, 1, 4, 0, 0, 4, 3, 1, 1, 2, 4],
    &[0, 0, 4, 3, 1, 0, 1, 2, 1, 0, 2, 4],
    &[0, 1, 2, 4, 1, 0, 1, 4, 1, 0, 4, 3],
    &[0, 4, 1, 2, 0, 4, 2, 5, 1, 0, 4, 5, 1, 0, 5, 3],
    &[0, 4, 1, 2, 0, 4, 2, 3, 0, 4, 3, 5, 1, 0, 4, 5],
    &[0, 0, 4, 5, 1, 4, 1, 2, 1, 4, 2, 3, 1, 4, 3, 5],
    &[0, 0, 1, 5, 0, 1, 4, 5, 0, 1, 2, 4, 1, 0, 5, 3, 1, 5, 4, 3, 1, 4, 2, 3],
    &[1, 0, 1, 5, 1, 1, 4, 5, 1, 1, 2, 4, 0, 0, 5, 3, 0, 5, 4, 3, 0, 4, 2, 3],
    &[1, 0, 5, 4, 1, 0, 1, 5, 0, 0, 4, 3, 0, 4, 5, 3, 0, 5, 2, 3, 0, 1, 2, 5],
];

pub(crate) const TILE_POINTS: [[f32; 2]; 16] = [
    [0.0, 0.0],
    [64.0, 0.0],
    [128.0, 0.0],
    [128.0, 64.0],
    [128.0, 128.0],
    [64.0, 128.0],
    [0.0, 128.0],
    [0.0, 64.0],
    [64.0, 32.0],
    [96.0, 64.0],
    [64.0, 96.0],
    [32.0, 64.0],
    [32.0, 32.0],
    [96.0, 32.0],
    [96.0, 96.0],
    [32.0, 96.0],
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CameraMode {
    Recorded,
    Follow,
    Orbit,
    Isometric,
}

#[derive(Debug, Clone)]
pub struct CameraConfig {
    pub mode: CameraMode,
    pub yaw_deg: f32,
    pub pitch_deg: f32,
    pub distance_tiles: f32,
    pub fov_deg: f32,
    pub orbit_deg_per_sec: f32,
}

impl Default for CameraConfig {
    fn default() -> Self {
        Self {
            mode: CameraMode::Recorded,
            yaw_deg: 215.0,
            pitch_deg: 36.0,
            distance_tiles: 13.0,
            fov_deg: 50.0,
            orbit_deg_per_sec: 12.0,
        }
    }
}

type SceneryMeshCache = Mutex<HashMap<(usize, u32, i32, i32, u8), Option<Arc<LitModel>>>>;
type AnimSceneryMeshCache =
    Mutex<HashMap<(usize, u32, i32, i32, i32, i32, u8), Option<Arc<LitModel>>>>;
type NpcBaseCache = Mutex<HashMap<u32, Option<Arc<(ModelData, i32, i32)>>>>;
type SpotAnimMeshCache = Mutex<HashMap<(u32, i32), Option<Arc<LitModel>>>>;
type FrameTextureMap = HashMap<i16, Option<(Arc<TexturePixels>, f32, f32)>>;

/// 8x8-tile spatial chunk of pre-built terrain triangles with a conservative bounding sphere.
struct TerrainChunk {
    cx: f32,
    cy: f32,
    cz: f32,
    radius: f32,
    tris: Vec<WorldTri>,
}

/// Lock-free pre-baked static scenery placement (never changes within its scene).
struct StaticSceneryInstance {
    lit: Arc<LitModel>,
    wx: f32,
    wy: f32,
    wz: f32,
    /// Tight world-space bounding sphere center & radius (accounts for prebaked contouring).
    cx: f32,
    cy: f32,
    cz: f32,
    radius: f32,
    base_z_bias: f32,
    link_below: bool,
    /// Pre-computed per-vertex world Y coordinates ONLY for `contoured_ground >= 0` on non-flat tiles.
    prebaked_world_y: Option<Vec<f32>>,
}

/// 8x8-tile spatial chunk of static scenery on a single logical plane.
struct SceneryChunk {
    cx: f32,
    cy: f32,
    cz: f32,
    radius: f32,
    has_link_below: bool,
    instances: Vec<StaticSceneryInstance>,
}

/// Per-scene pre-baked static scenery split by logical plane plus under-bridge placements.
struct SceneStaticScenery {
    by_plane: [Vec<SceneryChunk>; 4],
    under_bridge: Vec<StaticSceneryInstance>,
}

pub struct SceneRenderer<'a> {
    pub rec: &'a Recording,
    pub assets: &'a AssetStore,
    pub palette: Vec<[u8; 3]>,
    terrain_by_scene: Vec<[Vec<TerrainChunk>; 4]>,
    /// Per-scene resolved GPU / 117 HD environment, sky dome, lighting, fog, and seasonal settings.
    scene_graphics: Vec<ResolvedSceneGraphics>,
    /// Per-scene pre-tinted seasonal foliage textures (`tex_id -> TexturePixels`, built once per scene).
    seasonal_textures: Vec<HashMap<i16, Arc<TexturePixels>>>,
    /// `(scene_idx, obj_id, obj_type, orientation, foliage_variant)` -> pre-lit static scenery mesh
    scenery_cache: SceneryMeshCache,
    /// `(scene_idx, obj_id, obj_type, orientation, anim_id, frame_key, foliage_variant)` -> pre-lit animated scenery mesh
    anim_scenery_cache: AnimSceneryMeshCache,
    /// Pre-baked, spatially chunked, lock-free static scenery per scene.
    static_scenery_by_scene: Vec<SceneStaticScenery>,
    /// Dynamic / animated / mid-scene-spawning scenery tracks per scene.
    dynamic_scenery_by_scene: Vec<Vec<Vec<SceneryEvent>>>,
    /// Per-scene tiles occupied by roof scenery (`obj_type` `12..=21` on `plane >= 1`) for selective roof fallback
    roof_obj_tiles_by_scene: Vec<HashSet<(i32, i32, i32)>>,
    /// Base un-animated NPC models by `npc_id`
    npc_base_cache: NpcBaseCache,
    /// Base un-animated player models by appearance key
    player_base_cache: Mutex<HashMap<String, Option<Arc<ModelData>>>>,
    /// Lit spotanim models by `(graphic_id, frame_key)`
    spotanim_cache: SpotAnimMeshCache,
    /// Lit ground item models by `item_id`
    ground_item_cache: Mutex<HashMap<u32, Option<Arc<LitModel>>>>,
    pub roofs: ResolvedRoofSettings,
    pub sky_rgb: [u8; 3],
    pub fog_start: f32,
    pub fog_end: f32,
    pub show_hud: bool,
    hud: HudRenderer,
}

#[derive(Clone, Copy)]
enum SceneryAnim {
    Classic(u32),
    Maya(u32, i32),
}

impl<'a> SceneRenderer<'a> {
    pub fn build(rec: &'a Recording, assets: &'a AssetStore, show_hud: bool) -> Self {
        Self::build_with_graphics(rec, assets, show_hud, ResolvedGraphicsProfile::vanilla())
    }

    pub fn build_with_graphics(
        rec: &'a Recording,
        assets: &'a AssetStore,
        show_hud: bool,
        graphics: ResolvedGraphicsProfile,
    ) -> Self {
        let palette = build_hsl_palette(0.75);
        let roofs = graphics.roofs;
        let mut terrain_by_scene = Vec::with_capacity(rec.scenes.len());
        let mut static_scenery_by_scene = Vec::with_capacity(rec.scenes.len());
        let mut dynamic_scenery_by_scene = Vec::with_capacity(rec.scenes.len());
        let mut roof_obj_tiles_by_scene = Vec::with_capacity(rec.scenes.len());
        let mut scene_graphics = Vec::with_capacity(rec.scenes.len());
        let mut seasonal_textures = Vec::with_capacity(rec.scenes.len());
        for scene in &rec.scenes {
            let (wx, wy, plane) = scene
                .actors
                .get("player")
                .and_then(|tr| tr.motion.first().or_else(|| tr.poses.first()))
                .map(|s| (s.x.floor() as i32, s.y.floor() as i32, s.plane))
                .unwrap_or((scene.base_x + 52, scene.base_y + 52, 0));
            let sgfx = resolve_scene_graphics(
                &graphics,
                wx,
                wy,
                plane,
                scene.instance,
                rec.sky_color,
                &rec.place_id,
            );
            terrain_by_scene.push(build_terrain_mesh(&scene.terrain, &palette, assets, &sgfx));

            let mut tracks: Vec<Vec<SceneryEvent>> = scene.objects.values().cloned().collect();
            let mut roof_tiles: HashSet<(i32, i32, i32)> = HashSet::new();
            let mut static_events: Vec<(SceneryEvent, Arc<ObjectDef>, u8)> = Vec::new();
            let mut dynamic_tracks: Vec<Vec<SceneryEvent>> = Vec::new();
            let mut unique_static_keys: HashSet<(u32, i32, i32, u8)> = HashSet::new();
            let mut static_defs: HashMap<u32, Arc<ObjectDef>> = HashMap::new();

            for mut track in tracks.drain(..) {
                track.sort_by(|a, b| a.t.partial_cmp(&b.t).unwrap_or(std::cmp::Ordering::Equal));
                for ev in track.iter() {
                    if ev.present && ev.plane > 0 && (12..=21).contains(&ev.obj_type) {
                        roof_tiles.insert((ev.x, ev.y, ev.plane));
                    }
                }
                let is_static_candidate = track.len() == 1
                    && track[0].present
                    && track[0].t <= scene.start_t + 1e-6
                    && track[0].animation < 0;
                if is_static_candidate {
                    let ev = &track[0];
                    if let Some(def) = assets.object(ev.id) {
                        if def.animation_id < 0 {
                            let foliage_variant = if sgfx.allow_seasonal_foliage
                                && is_foliage_object_name(&def.name)
                            {
                                (((ev.x.wrapping_mul(73_856_093))
                                    ^ (ev.y.wrapping_mul(19_349_663)))
                                    & 3) as u8
                            } else {
                                0
                            };
                            unique_static_keys.insert((
                                ev.id,
                                ev.obj_type,
                                ev.orientation,
                                foliage_variant,
                            ));
                            static_defs.entry(ev.id).or_insert_with(|| Arc::clone(&def));
                            static_events.push((track.pop().unwrap(), def, foliage_variant));
                            continue;
                        }
                    } else {
                        // Unknown object definition never renders; skip completely.
                        continue;
                    }
                }
                dynamic_tracks.push(track);
            }

            // Build all unique static scenery `LitModel`s in parallel once per scene.
            let unique_keys_vec: Vec<(u32, i32, i32, u8)> =
                unique_static_keys.into_iter().collect();
            let built_models: HashMap<(u32, i32, i32, u8), Option<Arc<LitModel>>> = unique_keys_vec
                .par_iter()
                .map(|&(id, obj_type, orientation, foliage_variant)| {
                    let built = static_defs.get(&id).and_then(|def| {
                        build_scenery_model_with_assets(
                            assets,
                            &palette,
                            def,
                            obj_type,
                            orientation,
                            None,
                            Some(&sgfx),
                            foliage_variant as u32,
                        )
                        .map(Arc::new)
                    });
                    ((id, obj_type, orientation, foliage_variant), built)
                })
                .collect();

            // Pack static placements into 8x8-tile spatial chunks with tight bounding spheres
            // and pre-baked contoured world-Y (only for objects on sloped tiles).
            let mut plane_maps: [BTreeMap<(i32, i32), ChunkAccum>; 4] = [
                BTreeMap::new(),
                BTreeMap::new(),
                BTreeMap::new(),
                BTreeMap::new(),
            ];
            let mut under_bridge_static: Vec<StaticSceneryInstance> = Vec::new();

            for (ev, def, foliage_variant) in static_events {
                let Some(Some(lit)) =
                    built_models.get(&(ev.id, ev.obj_type, ev.orientation, foliage_variant))
                else {
                    continue;
                };
                if lit.vx.is_empty() || lit.faces.is_empty() {
                    continue;
                }
                let (sx, sy) = if (ev.orientation & 1) == 1 {
                    (def.size_y, def.size_x)
                } else {
                    (def.size_x, def.size_y)
                };
                let cx_tile = ev.x as f64 + sx as f64 * 0.5;
                let cy_tile = ev.y as f64 + sy as f64 * 0.5;
                let wx = (cx_tile * 128.0) as f32;
                let wz = (cy_tile * 128.0) as f32;
                let under_bridge = ev.plane == 3 && scene.terrain.is_bridge(ev.x, ev.y);
                let center_ground = if under_bridge {
                    scene.terrain.physical_surface_height(cx_tile, cy_tile, 0)
                } else {
                    scene.terrain.surface_height(cx_tile, cy_tile, ev.plane)
                };
                let wy = center_ground - (def.raise as f32);
                let link_below = !under_bridge && !scene.instance && ev.plane > 0 && {
                    let phys = scene.terrain.tile_plane(ev.x, ev.y, ev.plane);
                    (assets.map_tile_flags(ev.x, ev.y, phys) & 0x08) != 0
                };

                let prebaked_world_y = if def.contoured_ground >= 0 {
                    let max_tx = ev.x + sx.max(1) - 1;
                    let max_ty = ev.y + sy.max(1) - 1;
                    if footprint_is_flat(
                        &scene.terrain,
                        ev.x,
                        ev.y,
                        max_tx,
                        max_ty,
                        ev.plane,
                        under_bridge,
                        center_ground,
                    ) {
                        None
                    } else {
                        let cs = ContourSpec {
                            terrain: &scene.terrain,
                            min_tx: ev.x,
                            min_ty: ev.y,
                            max_tx,
                            max_ty,
                            logical_plane: ev.plane,
                            under_bridge,
                            cx_tile,
                            cy_tile,
                            center_ground,
                            raise: def.raise as f32,
                            contoured_ground: def.contoured_ground,
                        };
                        let ys: Vec<f32> = (0..lit.vx.len())
                            .map(|vi| cs.vertex_world_y(lit.vx[vi], lit.vy[vi], lit.vz[vi]))
                            .collect();
                        Some(ys)
                    }
                } else {
                    None
                };

                let mut min_x = f32::INFINITY;
                let mut max_x = f32::NEG_INFINITY;
                let mut min_y = f32::INFINITY;
                let mut max_y = f32::NEG_INFINITY;
                let mut min_z = f32::INFINITY;
                let mut max_z = f32::NEG_INFINITY;
                if let Some(ref ys) = prebaked_world_y {
                    for (vi, &py) in ys.iter().enumerate().take(lit.vx.len()) {
                        let px = lit.vx[vi] + wx;
                        let pz = lit.vz[vi] + wz;
                        min_x = min_x.min(px);
                        max_x = max_x.max(px);
                        min_y = min_y.min(py);
                        max_y = max_y.max(py);
                        min_z = min_z.min(pz);
                        max_z = max_z.max(pz);
                    }
                } else {
                    for vi in 0..lit.vx.len() {
                        let px = lit.vx[vi] + wx;
                        let py = lit.vy[vi] + wy;
                        let pz = lit.vz[vi] + wz;
                        min_x = min_x.min(px);
                        max_x = max_x.max(px);
                        min_y = min_y.min(py);
                        max_y = max_y.max(py);
                        min_z = min_z.min(pz);
                        max_z = max_z.max(pz);
                    }
                }
                let icx = 0.5 * (min_x + max_x);
                let icy = 0.5 * (min_y + max_y);
                let icz = 0.5 * (min_z + max_z);
                let dx = max_x - icx;
                let dy = max_y - icy;
                let dz = max_z - icz;
                let iradius = (dx * dx + dy * dy + dz * dz).sqrt();
                let base_z_bias = if ev.obj_type == 22 { 2.5 } else { 0.0 };

                let inst = StaticSceneryInstance {
                    lit: Arc::clone(lit),
                    wx,
                    wy,
                    wz,
                    cx: icx,
                    cy: icy,
                    cz: icz,
                    radius: iradius,
                    base_z_bias,
                    link_below,
                    prebaked_world_y,
                };
                if under_bridge {
                    under_bridge_static.push(inst);
                } else {
                    let p_idx = ev.plane.clamp(0, 3) as usize;
                    let key = (ev.x.div_euclid(8), ev.y.div_euclid(8));
                    let acc = plane_maps[p_idx].entry(key).or_default();
                    acc.min_x = acc.min_x.min(min_x);
                    acc.max_x = acc.max_x.max(max_x);
                    acc.min_y = acc.min_y.min(min_y);
                    acc.max_y = acc.max_y.max(max_y);
                    acc.min_z = acc.min_z.min(min_z);
                    acc.max_z = acc.max_z.max(max_z);
                    acc.has_link_below |= link_below;
                    acc.instances.push(inst);
                }
            }

            let by_plane: [Vec<SceneryChunk>; 4] = std::array::from_fn(|p_idx| {
                std::mem::take(&mut plane_maps[p_idx])
                    .into_values()
                    .map(|acc| {
                        let cx = 0.5 * (acc.min_x + acc.max_x);
                        let cy = 0.5 * (acc.min_y + acc.max_y);
                        let cz = 0.5 * (acc.min_z + acc.max_z);
                        let dx = acc.max_x - cx;
                        let dy = acc.max_y - cy;
                        let dz = acc.max_z - cz;
                        SceneryChunk {
                            cx,
                            cy,
                            cz,
                            radius: (dx * dx + dy * dy + dz * dz).sqrt(),
                            has_link_below: acc.has_link_below,
                            instances: acc.instances,
                        }
                    })
                    .collect()
            });

            static_scenery_by_scene.push(SceneStaticScenery {
                by_plane,
                under_bridge: under_bridge_static,
            });
            dynamic_scenery_by_scene.push(dynamic_tracks);
            roof_obj_tiles_by_scene.push(roof_tiles);

            // Pre-tint seasonal foliage textures once per scene (zero per-frame overhead).
            let mut stex = HashMap::new();
            if sgfx.allow_seasonal_foliage
                && matches!(sgfx.seasonal_theme, SeasonalTheme::Autumn | SeasonalTheme::Winter)
            {
                for &tid in &[8i16, 30, 33, 41, 60, 89, 90, 211, 212, 213, 214] {
                    if let Some(tp) = assets.texture_pixels(tid as u32) {
                        stex.insert(
                            tid,
                            Arc::new(TexturePixels::from_rgba_128(
                                tint_seasonal_foliage_texture(&tp.pixels, &sgfx),
                                tp.anim_direction,
                                tp.anim_speed,
                            )),
                        );
                    }
                }
            }
            seasonal_textures.push(stex);
            scene_graphics.push(sgfx);
        }

        let sky_rgb = resolve_sky_rgb(rec.sky_color, &rec.place_id, rec.scenes[0].instance);
        let default_fog_start = scene_graphics.first().map(|g| g.fog_start).unwrap_or(2800.0);
        let default_fog_end = scene_graphics.first().map(|g| g.fog_end).unwrap_or(5800.0);

        let hud = if show_hud {
            HudRenderer::build(rec, &palette, Some(assets))
        } else {
            HudRenderer::empty()
        };

        Self {
            rec,
            assets,
            palette,
            terrain_by_scene,
            scene_graphics,
            seasonal_textures,
            scenery_cache: Mutex::new(HashMap::new()),
            anim_scenery_cache: Mutex::new(HashMap::new()),
            static_scenery_by_scene,
            dynamic_scenery_by_scene,
            roof_obj_tiles_by_scene,
            npc_base_cache: Mutex::new(HashMap::new()),
            player_base_cache: Mutex::new(HashMap::new()),
            spotanim_cache: Mutex::new(HashMap::new()),
            ground_item_cache: Mutex::new(HashMap::new()),
            roofs,
            sky_rgb,
            fog_start: default_fog_start,
            fog_end: default_fog_end,
            show_hud,
            hud,
        }
    }

    fn sky_rgb_at(&self, t: f64, scene: &SceneData) -> [u8; 3] {
        let col = self.rec.sky_color_at(t);
        if col != 0 {
            resolve_sky_rgb(col, &self.rec.place_id, scene.instance)
        } else if scene.instance {
            [14, 10, 12]
        } else {
            self.sky_rgb
        }
    }

    /// Scan recording across all scenes and prefetch all referenced models, animations (classic + Maya),
    /// framemaps, textures, sprites, and fonts in parallel.
    pub fn prefetch_all_assets(rec: &Recording, assets: &AssetStore) {
        let _ = assets.warm_configs();

        let mut model_ids: HashSet<u32> = HashSet::new();
        let mut seq_ids: HashSet<u32> = HashSet::new();
        let mut obj_ids: HashSet<u32> = HashSet::new();
        let mut npc_ids: HashSet<u32> = HashSet::new();
        let mut spotanim_ids: HashSet<u32> = HashSet::new();
        let mut ground_item_ids: HashSet<u32> = HashSet::new();
        let mut hit_types: HashSet<u32> = HashSet::new();
        let mut tex_ids: HashSet<u32> = HashSet::new();
        let mut map_regions: HashSet<u32> = HashSet::new();
        let mut has_head_icons = false;

        let collect_terrain_textures = |terrain: &TerrainData, out: &mut HashSet<u32>| {
            for entry in terrain.tiles.values() {
                match entry {
                    TileEntry::Paint { texture, .. } if *texture >= 0 => {
                        out.insert(*texture as u32);
                    }
                    TileEntry::Shaped { faces, .. } => {
                        for &(_, _, _, tex) in faces {
                            if tex >= 0 {
                                out.insert(tex as u32);
                            }
                        }
                    }
                    _ => {}
                }
            }
        };

        for scene in &rec.scenes {
            // 1. Objects (world scenery + Sailing boats)
            for evs in scene.objects.values() {
                for e in evs {
                    obj_ids.insert(e.id);
                    if e.animation >= 0 {
                        seq_ids.insert(e.animation as u32);
                    }
                }
            }
            for boat_list in scene.boats.values() {
                for boat in boat_list {
                    collect_terrain_textures(&boat.terrain, &mut tex_ids);
                    for look in &boat.looks {
                        for e in &look.objects {
                            obj_ids.insert(e.id);
                            if e.animation >= 0 {
                                seq_ids.insert(e.animation as u32);
                            }
                        }
                    }
                }
            }

            // 2. NPCs & actor-attached spotanims
            for actor in scene.actors.values() {
                if actor.npc_id >= 0 {
                    npc_ids.insert(actor.npc_id as u32);
                }
                for &(_, vid) in &actor.variants {
                    if vid >= 0 {
                        npc_ids.insert(vid as u32);
                    }
                }
                for g in &actor.graphics {
                    spotanim_ids.insert(g.id);
                }
                for s in actor.motion.iter().chain(actor.poses.iter()) {
                    if s.npc_id >= 0 {
                        npc_ids.insert(s.npc_id as u32);
                    }
                    if s.animation >= 0 {
                        seq_ids.insert(s.animation as u32);
                    }
                    if s.pose_animation >= 0 {
                        seq_ids.insert(s.pose_animation as u32);
                    }
                }
            }

            // 3. Projectiles, ground graphics, ground items, head icons, hitsplats, terrain textures
            for p in &scene.projectiles {
                spotanim_ids.insert(p.graphic);
            }
            for g in &scene.graphics {
                spotanim_ids.insert(g.id);
            }
            for gi in &scene.ground_items {
                ground_item_ids.insert(gi.item_id);
            }
            if !scene.head_icons.is_empty() {
                has_head_icons = true;
            }
            for hit in &scene.hits {
                if hit.hitsplat_type >= 0 {
                    hit_types.insert(hit.hitsplat_type as u32);
                }
            }
            collect_terrain_textures(&scene.terrain, &mut tex_ids);
            if !scene.instance {
                for &(wx, wy, _) in scene.terrain.tiles.keys() {
                    if wx >= 0 && wy >= 0 {
                        let rid = (((wx >> 6) as u32) << 8) | ((wy >> 6) as u32);
                        map_regions.insert(rid);
                    }
                }
            }
        }

        for id in obj_ids {
            if let Some(def) = assets.object(id) {
                for &m in &def.object_models {
                    model_ids.insert(m);
                }
                if def.animation_id >= 0 {
                    seq_ids.insert(def.animation_id as u32);
                }
            }
        }

        for app_list in rec.appearances.values() {
            for app in app_list {
                if app.transformed_npc_id >= 0 {
                    npc_ids.insert(app.transformed_npc_id as u32);
                }
                for &eq in &app.equipment {
                    if eq >= 2048 {
                        if let Some(item) = assets.item((eq - 2048) as u32) {
                            let ms = if app.female {
                                [item.female_model0, item.female_model1, item.female_model2]
                            } else {
                                [item.male_model0, item.male_model1, item.male_model2]
                            };
                            for m in ms {
                                if m >= 0 {
                                    model_ids.insert(m as u32);
                                }
                            }
                        }
                    } else if eq >= 256 {
                        if let Some(kit) = assets.kit((eq - 256) as u32) {
                            for &m in &kit.models {
                                model_ids.insert(m);
                            }
                        }
                    }
                }
            }
        }

        for id in npc_ids {
            if let Some(npc) = assets.npc(id) {
                for &m in &npc.models {
                    model_ids.insert(m);
                }
                if npc.standing_anim >= 0 {
                    seq_ids.insert(npc.standing_anim as u32);
                }
                if npc.walking_anim >= 0 {
                    seq_ids.insert(npc.walking_anim as u32);
                }
            }
        }

        for gid in spotanim_ids {
            if let Some(sa) = assets.spotanim(gid) {
                if sa.model_id >= 0 {
                    model_ids.insert(sa.model_id as u32);
                }
                if sa.animation_id >= 0 {
                    seq_ids.insert(sa.animation_id as u32);
                }
            }
        }

        for iid in ground_item_ids {
            if let Some(item) = assets.item(iid) {
                if item.inventory_model >= 0 {
                    model_ids.insert(item.inventory_model as u32);
                }
            }
        }

        // 4. Animation frame groups (classic Index 0 + Maya Index 22) + hand-item overrides + UI sprites
        let mut frame_groups: HashSet<u32> = HashSet::new();
        let mut maya_groups: HashSet<u32> = HashSet::new();
        for sid in seq_ids {
            if let Some(seq) = assets.sequence(sid) {
                for &fid in &seq.frame_ids {
                    frame_groups.insert(fid >> 16);
                }
                if seq.anim_maya_id >= 0 {
                    maya_groups.insert((seq.anim_maya_id as u32) >> 16);
                }
                for raw in [seq.left_hand_item, seq.right_hand_item] {
                    if let Some(eq) = seq_hand_override(raw) {
                        if eq >= 2048 {
                            if let Some(item) = assets.item((eq - 2048) as u32) {
                                for m in [
                                    item.male_model0,
                                    item.male_model1,
                                    item.male_model2,
                                    item.female_model0,
                                    item.female_model1,
                                    item.female_model2,
                                ] {
                                    if m >= 0 {
                                        model_ids.insert(m as u32);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        let mut sprite_groups: HashSet<u32> = HashSet::new();
        let mut font_groups: HashSet<u32> = HashSet::new();
        if has_head_icons {
            sprite_groups.insert(439); // HEADICONS_PK
            sprite_groups.insert(440); // HEADICONS_PRAYER
        }
        for ht in hit_types {
            if let Some(hs) = assets.hitsplat(ht) {
                for sid in [
                    hs.left_sprite,
                    hs.left_sprite2,
                    hs.background_sprite,
                    hs.right_sprite,
                ] {
                    if sid >= 0 {
                        sprite_groups.insert(sid as u32);
                    }
                }
                let fid = if hs.font_id >= 0 { hs.font_id as u32 } else { 494 };
                sprite_groups.insert(fid);
                font_groups.insert(fid);
            }
        }

        for tid in tex_ids {
            if let Some(tdef) = assets.texture(tid) {
                sprite_groups.insert(tdef.sprite_id as u32);
            }
        }

        let mut batch: Vec<(u8, u32)> = Vec::with_capacity(
            model_ids.len()
                + frame_groups.len()
                + maya_groups.len()
                + sprite_groups.len()
                + font_groups.len()
                + 1,
        );
        for m in &model_ids {
            batch.push((7, *m));
        }
        for fg in &frame_groups {
            batch.push((0, *fg));
        }
        if !maya_groups.is_empty() {
            batch.push((255, 22));
            for mg in &maya_groups {
                batch.push((22, *mg));
            }
        }
        for sg in sprite_groups {
            batch.push((8, sg));
        }
        for fnt in font_groups {
            batch.push((13, fnt));
        }
        if !map_regions.is_empty() {
            // Check Index 5 reference table before queuing region groups so non-existent
            // ocean/void regions never fire repeated 404 HTTP requests to OpenRS2.
            assets.raw.prefetch_groups(&[(255, 5)]);
            if let Ok(table) = assets.raw.get_reference_table(5) {
                for rid in map_regions {
                    if table.groups.contains_key(&rid) {
                        batch.push((5, rid));
                    } else {
                        let rx = rid >> 8;
                        let ry = rid & 0xFF;
                        let hash = crate::cache::js5::js5_name_hash(&format!("m{}_{}", rx, ry));
                        if let Some(&gid) = table.names.get(&hash) {
                            batch.push((5, gid));
                        }
                    }
                }
            }
        }
        assets.raw.prefetch_groups(&batch);

        // 4c. Decode models in parallel and prefetch Index 8 sprites referenced by textured 3D models.
        let model_id_vec: Vec<u32> = model_ids.into_iter().collect();
        let model_tex_ids: HashSet<u32> = model_id_vec
            .par_iter()
            .fold(HashSet::new, |mut acc, &m| {
                if let Some(md) = assets.model(m) {
                    if let Some(ref ftex) = md.face_textures {
                        for &tid in ftex {
                            if tid >= 0 {
                                acc.insert(tid as u32);
                            }
                        }
                    }
                }
                acc
            })
            .reduce(HashSet::new, |mut a, b| {
                a.extend(b);
                a
            });
        let mut model_tex_sprites: HashSet<u32> = HashSet::new();
        for tid in model_tex_ids {
            if let Some(tdef) = assets.texture(tid) {
                model_tex_sprites.insert(tdef.sprite_id as u32);
            }
        }
        if !model_tex_sprites.is_empty() {
            let tbatch: Vec<(u8, u32)> = model_tex_sprites.into_iter().map(|s| (8, s)).collect();
            assets.raw.prefetch_groups(&tbatch);
        }

        // 5. Inspect fetched classic & Maya frame groups to prefetch their framemaps (Index 1)
        let mut fm_ids: HashSet<u32> = HashSet::new();
        for &grp in &frame_groups {
            if let Ok(files) = assets.raw.get_group_files(0, grp) {
                for bytes in files.values() {
                    if bytes.len() >= 2 {
                        fm_ids.insert(u16::from_be_bytes([bytes[0], bytes[1]]) as u32);
                    }
                }
            }
        }
        for &grp in &maya_groups {
            if let Ok(files) = assets.raw.get_group_files(22, grp) {
                for bytes in files.values() {
                    if bytes.len() >= 3 {
                        fm_ids.insert(u16::from_be_bytes([bytes[1], bytes[2]]) as u32);
                    }
                }
            } else if let Ok(bytes) = assets.raw.get_group_decompressed(22, grp) {
                if bytes.len() >= 3 {
                    fm_ids.insert(u16::from_be_bytes([bytes[1], bytes[2]]) as u32);
                }
            }
        }
        let fm_batch: Vec<(u8, u32)> = fm_ids.into_iter().map(|id| (1, id)).collect();
        assets.raw.prefetch_groups(&fm_batch);

        // 6. Prefetch OSRS HUD widget sprites, fonts, and inventory item models
        HudRenderer::prefetch_all(rec, assets);
    }

    pub fn texture_avg_hsl(&self, tex_id: i16) -> u16 {
        if tex_id < 0 {
            return 0;
        }
        self.assets
            .texture(tex_id as u32)
            .map(|t| t.average_hsl)
            .unwrap_or(64)
    }

    pub fn camera_at(&self, t: f64, width: usize, height: usize, cfg: &CameraConfig) -> Camera {
        let scene = self.rec.scene_at(t);
        let player_sample = scene
            .actors
            .get("player")
            .and_then(|a| self.rec.sample_actor(a, t));
        let (px, py, pplane) = player_sample
            .as_ref()
            .map(|s| (s.x, s.y, s.plane))
            .unwrap_or((scene.base_x as f64 + 52.0, scene.base_y as f64 + 52.0, 0));
        let ground_y = scene.terrain.surface_height(px, py, pplane);
        let target_x = (px * 128.0) as f32;
        let target_z = (py * 128.0) as f32;
        let target_y = ground_y - 100.0; // aim at player chest height

        // Use recorded camera only if requested AND recording has camera samples with sensible scale
        if cfg.mode == CameraMode::Recorded {
            if let Some(c) = self.rec.sample_camera(t) {
                if c.scale > 50.0 && c.viewport_h > 50.0 {
                    let focal = (c.scale * (height as f64 / c.viewport_h)) as f32;
                    return Camera::from_osrs(
                        (c.x * 128.0) as f32,
                        -(c.height as f32),
                        (c.y * 128.0) as f32,
                        c.yaw as f32,
                        c.pitch as f32,
                        focal,
                        width,
                        height,
                    );
                }
            }
        }

        // Synthetic camera modes (Follow, Orbit, Isometric)
        let (yaw_deg, pitch_deg, dist_tiles, fov_deg) = match cfg.mode {
            CameraMode::Orbit => (
                cfg.yaw_deg + (t as f32) * cfg.orbit_deg_per_sec,
                cfg.pitch_deg,
                cfg.distance_tiles,
                cfg.fov_deg,
            ),
            CameraMode::Isometric => (225.0, 42.0, cfg.distance_tiles * 1.15, 42.0),
            CameraMode::Follow | CameraMode::Recorded => (
                cfg.yaw_deg,
                cfg.pitch_deg,
                cfg.distance_tiles,
                cfg.fov_deg,
            ),
        };

        let yaw_osrs = (yaw_deg.rem_euclid(360.0) / 360.0) * 2048.0;
        let pitch_osrs = (pitch_deg.clamp(5.0, 82.0) / 360.0) * 2048.0;
        let yaw_rad = yaw_osrs * (std::f32::consts::TAU / 2048.0);
        let pitch_rad = pitch_osrs * (std::f32::consts::TAU / 2048.0);

        let dist = dist_tiles * 128.0;
        let horiz = dist * pitch_rad.cos();
        let vert = dist * pitch_rad.sin();

        // Forward vector in OSRS world space for (yaw, pitch):
        // forward = (-sin(yaw)*cos(pitch), +sin(pitch), +cos(yaw)*cos(pitch))
        let fwd_x = -yaw_rad.sin();
        let fwd_z = yaw_rad.cos();
        let cam_x = target_x - fwd_x * horiz;
        let cam_z = target_z - fwd_z * horiz;
        let cam_y = target_y - vert; // negative Y is up!

        let focal = (height as f32 * 0.5) / (fov_deg.to_radians() * 0.5).tan();
        Camera::from_osrs(cam_x, cam_y, cam_z, yaw_osrs, pitch_osrs, focal, width, height)
    }

    pub fn render_frame(&self, t: f64, width: usize, height: usize, cfg: &CameraConfig) -> Vec<u8> {
        let scene_idx = self.rec.scene_index_at(t);
        let scene = &self.rec.scenes[scene_idx];
        let scene_gfx = &self.scene_graphics[scene_idx];
        let terrain_by_plane = &self.terrain_by_scene[scene_idx];
        let static_scenery = &self.static_scenery_by_scene[scene_idx];
        let dynamic_scenery_tracks = &self.dynamic_scenery_by_scene[scene_idx];
        let roof_obj_tiles = &self.roof_obj_tiles_by_scene[scene_idx];

        let cam = self.camera_at(t, width, height, cfg);
        let sky_rgb = if scene_gfx.renderer == ActiveRenderer::Hd117 {
            scene_gfx.fog_rgb
        } else {
            self.sky_rgb_at(t, scene)
        };
        let mut fb = FrameBuffer::new_with_graphics(width, height, sky_rgb, &cam, scene_gfx);
        let mut transparent: Vec<(f32, WorldTri)> = Vec::with_capacity(1024);
        let mut vert_buf: Vec<[f32; 3]> = Vec::with_capacity(512);
        let mut view_buf: Vec<[f32; 3]> = Vec::with_capacity(512);

        let fog_start = scene_gfx.fog_start;
        let fog_end = scene_gfx.fog_end;
        let far_z = fog_end + 400.0;
        let cull_radius = fog_end + 600.0;
        let lighting = scene_gfx.lighting.as_ref();

        // 0. Optional captured 3D OSRS skybox mesh (`osrs.skybox`) when GPU/117 HD is active
        //    and no procedural daylight sky dome overrides it.
        if scene_gfx.renderer != ActiveRenderer::Vanilla
            && !scene_gfx.hide_vanilla_skybox
            && scene_gfx.sky_dome.is_none()
            && !scene.skyboxes.is_empty()
        {
            let sb_idx = scene.skyboxes.partition_point(|(st, _)| *st <= t);
            if let Some((_, Some(mesh))) = sb_idx.checked_sub(1).and_then(|i| scene.skyboxes.get(i)) {
                let far_clip = (fog_end * 4.0).max(40_000.0);
                for (fi, &[ia, ib, ic]) in mesh.indices.iter().enumerate() {
                    let alpha = mesh.face_alphas.get(fi).copied().unwrap_or(0);
                    if alpha == 255 {
                        continue;
                    }
                    let pa = mesh.positions[ia];
                    let pb = mesh.positions[ib];
                    let pc = mesh.positions[ic];
                    let [ha, hb, hc] = mesh.face_hsl[fi];
                    let tri = WorldTri {
                        v0: [cam.x + pa[0], cam.y + pa[1], cam.z + pa[2]],
                        v1: [cam.x + pb[0], cam.y + pb[1], cam.z + pb[2]],
                        v2: [cam.x + pc[0], cam.y + pc[1], cam.z + pc[2]],
                        c0: self.palette[(ha as usize) & 0xFFFF],
                        c1: self.palette[(hb as usize) & 0xFFFF],
                        c2: self.palette[(hc as usize) & 0xFFFF],
                        alpha: 0,
                        tex_id: -1,
                        uv0: [0.0, 0.0],
                        uv1: [0.0, 0.0],
                        uv2: [0.0, 0.0],
                    };
                    fb.draw_world_tri(&cam, &tri, true, far_clip, far_clip + 1.0);
                }
                // Clear depth so world geometry always renders cleanly in front of the skybox.
                fb.depth.fill(f32::INFINITY);
            }
        }

        let focus_x = cam.x;
        let focus_z = cam.z;
        let cull_radius_sq = (fog_end + 600.0) * (fog_end + 600.0);

        let player_sample = scene
            .actors
            .get("player")
            .and_then(|a| self.rec.sample_actor(a, t));
        let player_plane = player_sample.as_ref().map(|s| s.plane).unwrap_or(0).clamp(0, 3);
        let (px, py) = player_sample
            .as_ref()
            .map(|s| (s.x, s.y))
            .unwrap_or((scene.base_x as f64 + 52.5, scene.base_y as f64 + 52.5));
        let (ptx, pty) = (px.floor() as i32, py.floor() as i32);

        // Apply OSRS in-game roof visibility (`preferences.dat` `roofsHidden` + RuneLite `Roof Removal`):
        // - `hide_all`: hide all upper-plane roofs/floors above `player_plane` (preserving `TILE_FLAG_LINK_BELOW` tall landmarks).
        // - selective (`!hide_all`): hide upper-plane roofs when player is beneath a roof/ceiling or a roof sits between camera and player.
        let tile_has_roof = |tx: i32, ty: i32| -> bool {
            if !scene.instance {
                let phys = scene.terrain.tile_plane(tx, ty, player_plane);
                if (self.assets.map_tile_flags(tx, ty, phys) & 0x04) != 0 {
                    return true;
                }
            }
            if player_plane < 3 {
                if !(player_plane == 0 && scene.terrain.is_bridge(tx, ty))
                    && scene.terrain.tiles.contains_key(&(tx, ty, player_plane + 1))
                {
                    return true;
                }
                for up in (player_plane + 1)..=3 {
                    if roof_obj_tiles.contains(&(tx, ty, up)) {
                        return true;
                    }
                }
            }
            false
        };

        let mut hide_upper = self.roofs.hide_all;
        if !hide_upper && player_plane < 3 {
            if self.roofs.remove_above_player {
                'ceil: for dx in -1..=1 {
                    for dy in -1..=1 {
                        if tile_has_roof(ptx + dx, pty + dy) {
                            hide_upper = true;
                            break 'ceil;
                        }
                    }
                }
            }
            if !hide_upper && self.roofs.remove_between_camera {
                let cam_tx = cam.x as f64 / 128.0;
                let cam_ty = cam.z as f64 / 128.0;
                for step in 1..=15 {
                    let frac = step as f64 / 16.0;
                    let rx = (px + (cam_tx - px) * frac).floor() as i32;
                    let ry = (py + (cam_ty - py) * frac).floor() as i32;
                    if tile_has_roof(rx, ry) {
                        hide_upper = true;
                        break;
                    }
                }
            }
        }

        // Per-frame texture cache (pre-seeded with any pre-tinted seasonal foliage textures so
        // both terrain and scenery models use them with zero per-frame tinting cost).
        let mut frame_textures: FrameTextureMap = HashMap::new();
        for (&tid, tp) in &self.seasonal_textures[scene_idx] {
            let (du, dv) = tp.anim_uv_offset(t);
            frame_textures.insert(tid, Some((Arc::clone(tp), du, dv)));
        }
        let resolve_tex =
            |tex_id: i16, cache: &mut FrameTextureMap| -> Option<(Arc<TexturePixels>, f32, f32)> {
            if tex_id < 0 {
                return None;
            }
            if let Some(entry) = cache.get(&tex_id) {
                return entry.clone();
            }
            let loaded = self.assets.texture_pixels(tex_id as u32).map(|tp| {
                let (du, dv) = tp.anim_uv_offset(t);
                (tp, du, dv)
            });
            cache.insert(tex_id, loaded.clone());
            loaded
        };

        // Active Sailing boats near the camera on this plane (respecting multi-lifetime respawns & `scope: "gone"`)
        let mut active_boats: Vec<(&BoatData, BoatPlacement)> = Vec::new();
        for boat_list in scene.boats.values() {
            for boat in boat_list {
                if let Some(placement) = boat.placement_at(t, &scene.terrain) {
                    if placement.pose.plane != player_plane {
                        continue;
                    }
                    let bwx = (placement.pose.x * 128.0) as f32;
                    let bwz = (placement.pose.y * 128.0) as f32;
                    let dx = bwx - focus_x;
                    let dz = bwz - focus_z;
                    if dx * dx + dz * dz <= cull_radius_sq {
                        active_boats.push((boat, placement));
                    }
                }
            }
        }

        // Standing height: if standing on an active Sailing boat's deck, use the boat deck elevation.
        let standing_height = |wx_tile: f64, wy_tile: f64, plane: i32| -> f32 {
            for &(boat, ref placement) in &active_boats {
                if let Some(h) = placement.deck_height(boat, wx_tile, wy_tile) {
                    return h;
                }
            }
            scene.terrain.surface_height(wx_tile, wy_tile, plane)
        };

        // 1. Terrain triangles (8x8-tile frustum-culled chunks; planes <= player_plane when roofs/upper floors are hidden)
        let terrain_planes_end = if hide_upper {
            player_plane as usize + 1
        } else {
            terrain_by_plane.len()
        };
        for plane_chunks in terrain_by_plane.iter().take(terrain_planes_end) {
            for chunk in plane_chunks {
                if !cam.sphere_visible(chunk.cx, chunk.cy, chunk.cz, chunk.radius, far_z) {
                    continue;
                }
                let cdx = chunk.cx - focus_x;
                let cdz = chunk.cz - focus_z;
                let cdist_sq = cdx * cdx + cdz * cdz;
                let max_r = cull_radius + chunk.radius;
                if cdist_sq > max_r * max_r {
                    continue;
                }
                let min_r = (cull_radius - chunk.radius).max(0.0);
                let check_per_tri = cdist_sq > min_r * min_r;
                for tri in &chunk.tris {
                    if check_per_tri {
                        let dx = tri.v0[0] - focus_x;
                        let dz = tri.v0[2] - focus_z;
                        if dx * dx + dz * dz > cull_radius_sq {
                            continue;
                        }
                    }
                    let tex = resolve_tex(tri.tex_id, &mut frame_textures);
                    let tex_ref = tex.as_ref().map(|(tp, du, dv)| (tp.as_ref(), *du, *dv));
                    fb.draw_world_tri_tex(&cam, tri, tex_ref, true, fog_start, fog_end);
                }
            }
        }

        // 1b. Sailing boats (`osrs.boat` deck floor tiles, hull, sails, salvaging hooks, and facilities)
        for &(boat, ref placement) in &active_boats {
            if !boat.terrain.tiles.is_empty() {
                let deck_tris =
                    build_boat_floor_tris(boat, placement, &self.palette, self.assets, scene_gfx);
                for tri in &deck_tris {
                    let tex = resolve_tex(tri.tex_id, &mut frame_textures);
                    let tex_ref = tex.as_ref().map(|(tp, du, dv)| (tp.as_ref(), *du, *dv));
                    fb.draw_world_tri_tex(&cam, tri, tex_ref, true, fog_start, fog_end);
                }
            }
            if let Some(look) = boat.look_at(t) {
                for ev in &look.objects {
                    let Some(def) = self.assets.object(ev.id) else {
                        continue;
                    };
                    let (sx, sy) = if (ev.orientation & 1) == 1 {
                        (def.size_y, def.size_x)
                    } else {
                        (def.size_x, def.size_y)
                    };
                    let lx = ev.x as f64 + sx as f64 * 0.5;
                    let ly = ev.y as f64 + sy as f64 * 0.5;
                    let (wx_tile, wy_tile) = placement.local_to_world(lx, ly);
                    let wx = (wx_tile * 128.0) as f32;
                    let wz = (wy_tile * 128.0) as f32;
                    let wy = placement.elevation(boat, lx, ly, ev.plane) - (def.raise as f32);

                    let eff_anim = if ev.animation >= 0 {
                        ev.animation
                    } else {
                        def.animation_id
                    };
                    let lit = if eff_anim >= 0 {
                        self.get_scenery_model_animated(
                            scene_idx,
                            ev.id,
                            ev.obj_type,
                            ev.orientation,
                            &def,
                            eff_anim,
                            t,
                            0,
                        )
                    } else {
                        self.get_scenery_model(scene_idx, ev.id, ev.obj_type, ev.orientation, &def, 0)
                    };
                    if let Some(lit) = lit {
                        submit_lit_model(
                            &lit,
                            wx,
                            wy,
                            wz,
                            placement.yaw_2048,
                            &cam,
                            &mut fb,
                            &mut transparent,
                            &mut frame_textures,
                            self.assets,
                            t,
                            fog_start,
                            fog_end,
                            None,
                            &mut vert_buf,
                            &mut view_buf,
                        );
                    }
                }
            }
        }

        // 2a. Pre-baked lock-free static scenery chunks (8x8-tile frustum-culled, pre-contoured)
        for (plane_idx, plane_chunks) in static_scenery.by_plane.iter().enumerate() {
            let upper = (plane_idx as i32) > player_plane;
            let only_link_below = upper && hide_upper;
            for chunk in plane_chunks {
                if only_link_below && !chunk.has_link_below {
                    continue;
                }
                if !cam.sphere_visible(chunk.cx, chunk.cy, chunk.cz, chunk.radius, far_z) {
                    continue;
                }
                let cdx = chunk.cx - focus_x;
                let cdz = chunk.cz - focus_z;
                let max_r = cull_radius + chunk.radius;
                if cdx * cdx + cdz * cdz > max_r * max_r {
                    continue;
                }
                for inst in &chunk.instances {
                    if only_link_below && !inst.link_below {
                        continue;
                    }
                    let dx = inst.wx - focus_x;
                    let dz = inst.wz - focus_z;
                    if dx * dx + dz * dz > cull_radius_sq {
                        continue;
                    }
                    if !cam.sphere_visible(inst.cx, inst.cy, inst.cz, inst.radius, far_z) {
                        continue;
                    }
                    submit_lit_model_full(
                        &inst.lit,
                        inst.wx,
                        inst.wy,
                        inst.wz,
                        0,
                        0.0,
                        inst.base_z_bias,
                        None,
                        inst.prebaked_world_y.as_deref(),
                        false,
                        &cam,
                        &mut fb,
                        &mut transparent,
                        &mut frame_textures,
                        self.assets,
                        t,
                        fog_start,
                        fog_end,
                        None,
                        &mut vert_buf,
                        &mut view_buf,
                    );
                }
            }
        }
        if player_plane == 0 {
            for inst in &static_scenery.under_bridge {
                let dx = inst.wx - focus_x;
                let dz = inst.wz - focus_z;
                if dx * dx + dz * dz > cull_radius_sq {
                    continue;
                }
                if !cam.sphere_visible(inst.cx, inst.cy, inst.cz, inst.radius, far_z) {
                    continue;
                }
                submit_lit_model_full(
                    &inst.lit,
                    inst.wx,
                    inst.wy,
                    inst.wz,
                    0,
                    0.0,
                    inst.base_z_bias,
                    None,
                    inst.prebaked_world_y.as_deref(),
                    false,
                    &cam,
                    &mut fb,
                    &mut transparent,
                    &mut frame_textures,
                    self.assets,
                    t,
                    fog_start,
                    fog_end,
                    None,
                    &mut vert_buf,
                    &mut view_buf,
                );
            }
        }

        // 2b. Dynamic / animated / mid-scene-spawning scenery tracks
        for track in dynamic_scenery_tracks {
            let idx = track.partition_point(|e| e.t <= t);
            if idx == 0 {
                continue;
            }
            let ev = &track[idx - 1];
            if !ev.present {
                continue;
            }
            let under_bridge = ev.plane == 3 && scene.terrain.is_bridge(ev.x, ev.y);
            if under_bridge {
                if player_plane != 0 {
                    continue;
                }
            } else if hide_upper && ev.plane > player_plane {
                // Keep upper-plane landmarks flagged `TILE_FLAG_LINK_BELOW` (`0x08`) in OSRS Index 5 map terrain.
                let link_below = !scene.instance && {
                    let phys = scene.terrain.tile_plane(ev.x, ev.y, ev.plane);
                    (self.assets.map_tile_flags(ev.x, ev.y, phys) & 0x08) != 0
                };
                if !link_below {
                    continue;
                }
            }
            let Some(def) = self.assets.object(ev.id) else {
                continue;
            };
            let (sx, sy) = if (ev.orientation & 1) == 1 {
                (def.size_y, def.size_x)
            } else {
                (def.size_x, def.size_y)
            };
            let cx_tile = ev.x as f64 + sx as f64 * 0.5;
            let cy_tile = ev.y as f64 + sy as f64 * 0.5;
            let wx = cx_tile * 128.0;
            let wz = cy_tile * 128.0;
            let dx = wx as f32 - focus_x;
            let dz = wz as f32 - focus_z;
            if dx * dx + dz * dz > cull_radius_sq {
                continue;
            }
            let foliage_variant = if scene_gfx.allow_seasonal_foliage && is_foliage_object_name(&def.name) {
                (((ev.x.wrapping_mul(73_856_093)) ^ (ev.y.wrapping_mul(19_349_663))) & 3) as u8
            } else {
                0
            };
            let eff_anim = if ev.animation >= 0 {
                ev.animation
            } else {
                def.animation_id
            };
            let lit = if eff_anim >= 0 {
                self.get_scenery_model_animated(
                    scene_idx,
                    ev.id,
                    ev.obj_type,
                    ev.orientation,
                    &def,
                    eff_anim,
                    t,
                    foliage_variant,
                )
            } else {
                self.get_scenery_model(
                    scene_idx,
                    ev.id,
                    ev.obj_type,
                    ev.orientation,
                    &def,
                    foliage_variant,
                )
            };
            let Some(lit) = lit else {
                continue;
            };
            let center_ground = if under_bridge {
                scene.terrain.physical_surface_height(cx_tile, cy_tile, 0)
            } else {
                scene.terrain.surface_height(cx_tile, cy_tile, ev.plane)
            };
            let wy = center_ground - (def.raise as f32);

            let contour = if def.contoured_ground >= 0 {
                Some(ContourSpec {
                    terrain: &scene.terrain,
                    min_tx: ev.x,
                    min_ty: ev.y,
                    max_tx: ev.x + sx.max(1) - 1,
                    max_ty: ev.y + sy.max(1) - 1,
                    logical_plane: ev.plane,
                    under_bridge,
                    cx_tile,
                    cy_tile,
                    center_ground,
                    raise: def.raise as f32,
                    contoured_ground: def.contoured_ground,
                })
            } else {
                None
            };
            // Match OSRS / `3d-recorder` `ReplayRaster` (`floorLift = 2`): lift `type == 22` ground
            // decorations slightly in view depth so contoured planks/paths/carpets never z-fight terrain.
            let base_z_bias = if ev.obj_type == 22 { 2.5 } else { 0.0 };

            // World scenery models are already pre-shaded with `scene_gfx.lighting` inside `scenery_cache`.
            submit_lit_model_full(
                &lit,
                wx as f32,
                wy,
                wz as f32,
                0,
                0.0,
                base_z_bias,
                contour.as_ref(),
                None,
                true,
                &cam,
                &mut fb,
                &mut transparent,
                &mut frame_textures,
                self.assets,
                t,
                fog_start,
                fog_end,
                None,
                &mut vert_buf,
                &mut view_buf,
            );
        }

        // 2c. Ground items / loot drops (`osrs.ground_items`, up to 4 stacked items per tile)
        if !scene.ground_items.is_empty() {
            let mut piles: HashMap<(i32, i32, i32), Vec<u32>> = HashMap::new();
            for gi in &scene.ground_items {
                if t >= gi.start_t && t < gi.end_t && gi.plane <= player_plane {
                    let entry = piles.entry((gi.x, gi.y, gi.plane)).or_default();
                    entry.push(gi.item_id);
                }
            }
            for ((gx, gy, gplane), items) in piles {
                let cx_tile = gx as f64 + 0.5;
                let cy_tile = gy as f64 + 0.5;
                let wx = (cx_tile * 128.0) as f32;
                let wz = (cy_tile * 128.0) as f32;
                let dx = wx - focus_x;
                let dz = wz - focus_z;
                if dx * dx + dz * dz > cull_radius_sq {
                    continue;
                }
                let base_y = standing_height(cx_tile, cy_tile, gplane);
                if !cam.sphere_visible(wx, base_y - 32.0, wz, 140.0, far_z) {
                    continue;
                }
                let start = items.len().saturating_sub(4);
                for (stack_idx, &item_id) in items[start..].iter().enumerate() {
                    if let Some(lit) = self.get_ground_item_model(item_id) {
                        submit_lit_model(
                            &lit,
                            wx,
                            base_y - (stack_idx as f32) * 3.0,
                            wz,
                            0,
                            &cam,
                            &mut fb,
                            &mut transparent,
                            &mut frame_textures,
                            self.assets,
                            t,
                            fog_start,
                            fog_end,
                            lighting,
                            &mut vert_buf,
                            &mut view_buf,
                        );
                    }
                }
            }
        }

        // 3. Actors (Local Player + Other Players + NPCs with dynamic variant switches)
        // Match OSRS / `3d-recorder` `ReplayActors` same-tile stacking rules:
        // keep all moving actors, multi-tile NPCs, and `"player"`, while deduplicating
        // stationary 1x1 actors parked on the same tile (so crewmates/NPCs standing on the
        // player's exact tile don't z-fight/clip through the player model).
        let mut actor_positions: HashMap<&str, [f32; 3]> = HashMap::new();
        let mut candidates: Vec<ActorCandidate<'_>> = Vec::with_capacity(scene.actors.len());
        for (aid, track) in &scene.actors {
            let Some(sample) = self.rec.sample_actor(track, t) else {
                continue;
            };
            if sample.plane > player_plane {
                continue;
            }
            let wx = (sample.x * 128.0) as f32;
            let wz = (sample.y * 128.0) as f32;
            let wy = standing_height(sample.x, sample.y, sample.plane);
            actor_positions.insert(aid.as_str(), [wx, wy, wz]);

            let dx = wx - focus_x;
            let dz = wz - focus_z;
            let eye_dist_sq = dx * dx + dz * dz;
            if eye_dist_sq > cull_radius_sq {
                continue;
            }

            let is_player = aid == "player";
            let eff_npc_id = track.effective_npc_id(&sample, t);
            let is_human_player =
                is_player || (eff_npc_id < 0 && self.rec.appearance_at(aid, t).is_some());
            let npc_size = if !is_human_player && eff_npc_id >= 0 {
                self.assets
                    .npc(eff_npc_id as u32)
                    .map(|n| n.size)
                    .unwrap_or(1)
            } else {
                1
            };
            let settled = self
                .rec
                .sample_actor(track, t + 0.6)
                .map(|next| {
                    next.plane == sample.plane
                        && (next.x - sample.x).abs() < 0.01
                        && (next.y - sample.y).abs() < 0.01
                })
                .unwrap_or(true);

            candidates.push(ActorCandidate {
                aid: aid.as_str(),
                is_player,
                is_human_player,
                eff_npc_id,
                tile: (
                    sample.x.floor() as i32,
                    sample.y.floor() as i32,
                    sample.plane,
                ),
                settled,
                npc_size,
                has_action_anim: sample.animation >= 0,
                eye_dist_sq,
                wx,
                wy,
                wz,
                sample,
            });
        }

        let visible_indices = select_visible_actor_indices(&candidates);
        for idx in visible_indices {
            let c = &candidates[idx];
            // Frustum-cull actors before cloning, animating, and lighting their meshes.
            let actor_cull_r = (c.npc_size.max(1) as f32) * 160.0 + 260.0;
            if !cam.sphere_visible(c.wx, c.wy - 110.0, c.wz, actor_cull_r, far_z) {
                continue;
            }
            let lit = if c.is_human_player {
                self.build_player_lit(
                    c.aid,
                    t,
                    c.sample.anim_t,
                    c.sample.pose_t,
                    c.sample.animation,
                    c.sample.pose_animation,
                    c.sample.frame,
                )
            } else if c.eff_npc_id >= 0 {
                self.build_npc_lit(
                    c.eff_npc_id as u32,
                    t,
                    c.sample.anim_t,
                    c.sample.pose_t,
                    c.sample.animation,
                    c.sample.pose_animation,
                    c.sample.frame,
                )
            } else {
                None
            };

            if let Some(lit) = lit {
                submit_lit_model(
                    &lit,
                    c.wx,
                    c.wy,
                    c.wz,
                    c.sample.orientation,
                    &cam,
                    &mut fb,
                    &mut transparent,
                    &mut frame_textures,
                    self.assets,
                    t,
                    fog_start,
                    fog_end,
                    lighting,
                    &mut vert_buf,
                    &mut view_buf,
                );
            }

            // Actor-attached spotanim (level-up fireworks, Vengeance, freezes, teleports — self-lit so glows pop at night)
            if let Some(ag) = scene.actors.get(c.aid).and_then(|tr| tr.active_graphic(t)) {
                let dt = (t - ag.start_t).max(0.0);
                if let Some(glit) = self.get_spotanim_model_timed(ag.id, dt, 0, false) {
                    submit_lit_model(
                        &glit,
                        c.wx,
                        c.wy - ag.height as f32,
                        c.wz,
                        c.sample.orientation,
                        &cam,
                        &mut fb,
                        &mut transparent,
                        &mut frame_textures,
                        self.assets,
                        t,
                        fog_start,
                        fog_end,
                        None,
                        &mut vert_buf,
                        &mut view_buf,
                    );
                }
            }
        }

        // 4. Floor/ground spotanims (`osrs.graphics`: boulders, smoke, portals, AoE telegraphs)
        for g in &scene.graphics {
            if t < g.start_t || t >= g.end_t || g.plane > player_plane {
                continue;
            }
            let wx = (g.x * 128.0) as f32;
            let wz = (g.y * 128.0) as f32;
            let dx = wx - focus_x;
            let dz = wz - focus_z;
            if dx * dx + dz * dz > cull_radius_sq {
                continue;
            }
            // `OsrsCapture.java` records `-graphic.getZ()` (positive-up absolute world elevation).
            let wy = -(g.height as f32);
            let dt = g.elapsed + (t - g.start_t).max(0.0);
            if let Some(lit) =
                self.get_spotanim_model_timed(g.id, dt, g.frame.max(0) as usize, false)
            {
                submit_lit_model(
                    &lit,
                    wx,
                    wy,
                    wz,
                    0,
                    &cam,
                    &mut fb,
                    &mut transparent,
                    &mut frame_textures,
                    self.assets,
                    t,
                    fog_start,
                    fog_end,
                    None,
                    &mut vert_buf,
                    &mut view_buf,
                );
            }
        }

        // 4b. Projectiles (with source fallback, `start_pos` lead, parabolic arc & pitch tilt)
        for p in &scene.projectiles {
            let t0 = p.t + p.start_in;
            let t1 = p.t + p.end_in;
            if t < t0 || t > t1 || t1 <= t0 {
                continue;
            }
            let frac = ((t - t0) / (t1 - t0)).clamp(0.0, 1.0) as f32;
            let (raw_fx, raw_fz) = if p.from[0] == 0.0 && p.from[1] == 0.0 {
                p.source
                    .as_deref()
                    .and_then(|sid| actor_positions.get(sid))
                    .map(|pos| (pos[0], pos[2]))
                    .unwrap_or((0.0, 0.0))
            } else {
                ((p.from[0] * 128.0) as f32, (p.from[1] * 128.0) as f32)
            };
            let (tx, tz) = if let Some(ref tid) = p.target {
                actor_positions
                    .get(tid.as_str())
                    .map(|pos| (pos[0], pos[2]))
                    .unwrap_or(((p.to[0] * 128.0) as f32, (p.to[1] * 128.0) as f32))
            } else {
                ((p.to[0] * 128.0) as f32, (p.to[1] * 128.0) as f32)
            };
            let full_dx = tx - raw_fx;
            let full_dz = tz - raw_fz;
            let full_dist = full_dx.hypot(full_dz).max(1.0);
            let lead = (p.start_pos as f32).clamp(0.0, full_dist * 0.45);
            let fx = raw_fx + (full_dx / full_dist) * lead;
            let fz = raw_fz + (full_dz / full_dist) * lead;
            let span_dx = tx - fx;
            let span_dz = tz - fz;
            let span_dist = span_dx.hypot(span_dz).max(1.0);

            let px = fx + span_dx * frac;
            let pz = fz + span_dz * frac;
            let base_y = standing_height(px as f64 / 128.0, pz as f64 / 128.0, player_plane);
            let h_lin = p.start_height as f32 + (p.end_height as f32 - p.start_height as f32) * frac;
            let slope_rad = (p.slope as f32) * (std::f32::consts::TAU / 2048.0);
            let apex = 0.25 * span_dist * slope_rad.tan().clamp(0.0, 2.5);
            let arc = 4.0 * apex * frac * (1.0 - frac);
            let py = base_y - h_lin - arc;

            let yaw_rad = span_dx.atan2(span_dz);
            let ori = ((-yaw_rad / std::f32::consts::TAU) * 2048.0).rem_euclid(2048.0) as i32;
            let dh_df = (p.end_height - p.start_height) as f32 + 4.0 * apex * (1.0 - 2.0 * frac);
            let pitch_rad = dh_df.atan2(span_dist).clamp(-1.15, 1.15);

            if let Some(lit) = self.get_spotanim_model_timed(p.graphic, (t - t0).max(0.0), 0, true)
            {
                submit_lit_model_pitched(
                    &lit,
                    px,
                    py,
                    pz,
                    ori,
                    pitch_rad,
                    &cam,
                    &mut fb,
                    &mut transparent,
                    &mut frame_textures,
                    self.assets,
                    t,
                    fog_start,
                    fog_end,
                    None,
                    &mut vert_buf,
                    &mut view_buf,
                );
            }
        }

        // 4c. Fill any uncovered background sky pixels (`depth == INFINITY`) with full-resolution
        //     117 HD sky dome (sun disk, moon disk, starfield) right before transparent blending.
        if let Some(ref dome) = scene_gfx.sky_dome {
            fb.fill_sky_dome_background(&cam, dome);
        }

        // 5. Transparent pass (sorted far-to-near)
        transparent.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        for (_, tri) in &transparent {
            let tex = resolve_tex(tri.tex_id, &mut frame_textures);
            let tex_ref = tex.as_ref().map(|(tp, du, dv)| (tp.as_ref(), *du, *dv));
            fb.draw_world_tri_transparent_tex(&cam, tri, tex_ref, fog_start, fog_end);
        }

        // 5b. 3D-only FXAA + 117 HD / GPU color grading & dithering (applied to 3D world BEFORE crisp 2D overlays & HUD)
        fb.apply_fxaa();
        fb.apply_post_processing(scene_gfx.post);

        // 6. 2D Overlays: Authentic OSRS Overhead Prayer / PK Icons (Index 8 groups 440/439)
        //    followed by Hitsplats (Index 2/32 + Index 8/13) so hitsplats are never obscured by icons.
        let mut fallback_badges: Vec<OverlayBadge> = Vec::new();

        let prayer_sprites = if !scene.head_icons.is_empty() {
            self.assets.sprites(440)
        } else {
            None
        };
        let pk_sprites = if !scene.head_icons.is_empty() {
            self.assets.sprites(439)
        } else {
            None
        };

        for (aid, icons) in &scene.head_icons {
            let idx = icons.partition_point(|s| s.t <= t);
            if idx == 0 {
                continue;
            }
            let sample = &icons[idx - 1];
            if sample.prayer < 0 && sample.skull < 0 {
                continue;
            }
            let Some(&pos) = actor_positions.get(aid.as_str()) else {
                continue;
            };
            let Some((head_sx, head_sy)) = cam.project(pos[0], pos[1] - 245.0, pos[2]) else {
                continue;
            };
            // Guarantee vertical screen-space clearance above torso/hitsplats even at steep top-down pitch.
            let mut cur_y = head_sy as i32 - 12;
            if let Some((_, torso_sy)) = cam.project(pos[0], pos[1] - 105.0, pos[2]) {
                cur_y = cur_y.min(torso_sy as i32 - 34);
            }

            if sample.prayer >= 0 {
                if let Some(frame) = prayer_sprites
                    .as_deref()
                    .and_then(|frames| frames.get(sample.prayer as usize))
                {
                    fb.draw_sprite_centered(frame, head_sx as i32, cur_y, 255);
                    cur_y -= frame.max_height.max(frame.height) as i32 + 2;
                } else {
                    let label = match sample.prayer {
                        0 => Some(("MELEE", [185, 155, 65])),
                        1 => Some(("RANGE", [55, 145, 75])),
                        2 => Some(("MAGE", [65, 120, 210])),
                        3 => Some(("RETRIB", [190, 175, 110])),
                        4 => Some(("SMITE", [180, 110, 190])),
                        5 => Some(("REDEMP", [190, 175, 110])),
                        _ => None,
                    };
                    if let Some((txt, bg)) = label {
                        fallback_badges.push(OverlayBadge {
                            x: head_sx as i32,
                            y: cur_y,
                            text: txt.to_string(),
                            bg,
                            fg: [255, 255, 255],
                            scale: 1,
                        });
                        cur_y -= 16;
                    }
                }
            }

            if sample.skull >= 0 {
                if let Some(frame) = pk_sprites
                    .as_deref()
                    .and_then(|frames| frames.get(sample.skull as usize))
                {
                    fb.draw_sprite_centered(frame, head_sx as i32, cur_y, 255);
                }
            }
        }

        // Collect active hits per target actor (up to 4 most recent, matching the real OSRS client)
        let mut active_hits_by_target: HashMap<&str, Vec<&crate::e4d::HitEvent>> = HashMap::new();
        for hit in &scene.hits {
            let dur = hit.remaining.clamp(0.6, 1.4);
            if t >= hit.t && t <= hit.t + dur && actor_positions.contains_key(hit.target.as_str()) {
                active_hits_by_target
                    .entry(hit.target.as_str())
                    .or_default()
                    .push(hit);
            }
        }

        for (target, hits) in &mut active_hits_by_target {
            if hits.len() > 4 {
                let drop_n = hits.len() - 4;
                hits.drain(0..drop_n);
            }
            let pos = actor_positions[target];
            let Some((base_sx, base_sy)) = cam.project(pos[0], pos[1] - 105.0, pos[2]) else {
                continue;
            };
            let count = hits.len();
            for (slot, hit) in hits.iter().enumerate() {
                // Non-overlapping OSRS hitsplat slot offsets (24x24 classic splats)
                let (sx_off, sy_off) = match count {
                    1 => (0, 0),
                    2 => match slot {
                        0 => (0, -14),
                        _ => (0, 14),
                    },
                    _ => match slot % 4 {
                        0 => (-15, -14),
                        1 => (15, -14),
                        2 => (-15, 14),
                        _ => (15, 14),
                    },
                };
                let cx = base_sx as i32 + sx_off;
                let cy = base_sy as i32 + sy_off;

                let hs_def = if hit.hitsplat_type >= 0 {
                    self.assets.hitsplat(hit.hitsplat_type as u32)
                } else {
                    None
                };

                if let Some(def) = hs_def {
                    let left_icon_sp = (def.left_sprite >= 0)
                        .then(|| self.assets.sprites(def.left_sprite as u32))
                        .flatten();
                    let left_cap_sp = (def.left_sprite2 >= 0)
                        .then(|| self.assets.sprites(def.left_sprite2 as u32))
                        .flatten();
                    let bg_sp = (def.background_sprite >= 0)
                        .then(|| self.assets.sprites(def.background_sprite as u32))
                        .flatten();
                    let right_cap_sp = (def.right_sprite >= 0)
                        .then(|| self.assets.sprites(def.right_sprite as u32))
                        .flatten();

                    let has_any_sprite = left_icon_sp.is_some()
                        || left_cap_sp.is_some()
                        || bg_sp.is_some()
                        || right_cap_sp.is_some();

                    if has_any_sprite {
                        let fid = if def.font_id >= 0 {
                            def.font_id as u32
                        } else {
                            494 // p11_full default OSRS hitsplat font
                        };
                        let font = self.assets.font(fid);
                        let text = if def.string_format.contains("%1") {
                            def.string_format.replace("%1", &hit.amount.to_string())
                        } else if !def.string_format.is_empty() {
                            def.string_format.clone()
                        } else if def.use_damage == 0 {
                            String::new()
                        } else {
                            hit.amount.to_string()
                        };
                        fb.draw_osrs_hitsplat(
                            cx,
                            cy,
                            left_icon_sp.as_deref().and_then(|v| v.first()),
                            left_cap_sp.as_deref().and_then(|v| v.first()),
                            bg_sp.as_deref().and_then(|v| v.first()),
                            right_cap_sp.as_deref().and_then(|v| v.first()),
                            font.as_deref(),
                            &text,
                            def.text_color,
                            def.text_offset_y,
                            255,
                        );
                        continue;
                    }
                }

                // Fallback badge if the cache lacked this hitsplat sprite
                let bg = if hit.amount == 0 {
                    [32, 92, 192]
                } else if hit.hitsplat_type == 43 || hit.hitsplat_type == 44 {
                    [210, 80, 20]
                } else {
                    [172, 22, 22]
                };
                fallback_badges.push(OverlayBadge {
                    x: cx,
                    y: cy,
                    text: hit.amount.to_string(),
                    bg,
                    fg: [255, 255, 255],
                    scale: 1,
                });
            }
        }

        for b in &fallback_badges {
            fb.draw_badge(b);
        }

        if self.show_hud {
            let click_layout = if self.hud.has_widgets() {
                let cam_yaw_2048 = (cam.sin_yaw.atan2(cam.cos_yaw)
                    * (2048.0 / std::f32::consts::TAU))
                    .rem_euclid(2048.0);
                self.hud.render_at(
                    &mut fb,
                    self.rec,
                    self.assets,
                    &self.palette,
                    &actor_positions,
                    cam_yaw_2048,
                    t,
                )
            } else {
                let title = self.rec.clip_title.as_deref().unwrap_or("3D Replay");
                let hud = format!("{} | {} | {:.1}s", self.rec.player_name, title, t);
                fb.draw_hud_bar(&hud);
                crate::hud::HudClickLayout::default()
            };
            self.hud
                .render_extra_overlays(&mut fb, self.rec, self.assets, &click_layout, t);
        }

        fb.rgb
    }

    fn get_ground_item_model(&self, item_id: u32) -> Option<Arc<LitModel>> {
        if let Some(v) = self.ground_item_cache.lock().unwrap().get(&item_id) {
            return v.clone();
        }
        let built = self.assets.item(item_id).and_then(|item| {
            if item.inventory_model < 0 {
                return None;
            }
            let mut md = (*self.assets.model(item.inventory_model as u32)?).clone();
            md.paint(
                &item.recolor_from,
                &item.recolor_to,
                &item.retexture_from,
                &item.retexture_to,
                item.full_recolor,
            );
            md.scale(item.resize_x, item.resize_y, item.resize_z);
            Some(Arc::new(md.light(
                item.ambient + 64,
                item.contrast + 768,
                -50,
                -10,
                -50,
                &self.palette,
                |tid| self.texture_avg_hsl(tid),
            )))
        });
        self.ground_item_cache
            .lock()
            .unwrap()
            .insert(item_id, built.clone());
        built
    }

    fn get_scenery_model(
        &self,
        scene_idx: usize,
        id: u32,
        obj_type: i32,
        orientation: i32,
        def: &ObjectDef,
        foliage_variant: u8,
    ) -> Option<Arc<LitModel>> {
        let key = (scene_idx, id, obj_type, orientation, foliage_variant);
        if let Some(v) = self.scenery_cache.lock().unwrap().get(&key) {
            return v.clone();
        }
        let scene_gfx = self.scene_graphics.get(scene_idx);
        let built = self
            .build_scenery_model(def, obj_type, orientation, None, scene_gfx, foliage_variant as u32)
            .map(Arc::new);
        self.scenery_cache.lock().unwrap().insert(key, built.clone());
        built
    }

    #[allow(clippy::too_many_arguments)]
    fn get_scenery_model_animated(
        &self,
        scene_idx: usize,
        id: u32,
        obj_type: i32,
        orientation: i32,
        def: &ObjectDef,
        anim_id: i32,
        t: f64,
        foliage_variant: u8,
    ) -> Option<Arc<LitModel>> {
        let Some(seq) = (anim_id >= 0)
            .then(|| self.assets.sequence(anim_id as u32))
            .flatten()
        else {
            return self.get_scenery_model(scene_idx, id, obj_type, orientation, def, foliage_variant);
        };

        let (frame_key, anim) = if seq.anim_maya_id >= 0 {
            let span = seq
                .anim_maya_end
                .saturating_sub(seq.anim_maya_start)
                .max(1) as u64;
            let frame = seq.anim_maya_start as i32 + (((t.max(0.0) * 50.0) as u64) % span) as i32;
            (frame, SceneryAnim::Maya(seq.anim_maya_id as u32, frame))
        } else if !seq.frame_ids.is_empty() {
            let total_cycles: u64 = seq
                .frame_lengths
                .iter()
                .map(|&l| l.max(1) as u64)
                .sum::<u64>()
                .max(1);
            let cycle = ((t.max(0.0) * 50.0) as u64) % total_cycles;
            let mut acc = 0u64;
            let mut chosen = 0usize;
            for (i, &l) in seq.frame_lengths.iter().enumerate() {
                acc += l.max(1) as u64;
                if cycle < acc {
                    chosen = i;
                    break;
                }
            }
            let frame_idx = chosen % seq.frame_ids.len();
            (frame_idx as i32, SceneryAnim::Classic(seq.frame_ids[frame_idx]))
        } else {
            return self.get_scenery_model(scene_idx, id, obj_type, orientation, def, foliage_variant);
        };

        let key = (scene_idx, id, obj_type, orientation, anim_id, frame_key, foliage_variant);
        if let Some(v) = self.anim_scenery_cache.lock().unwrap().get(&key) {
            return v.clone();
        }
        let scene_gfx = self.scene_graphics.get(scene_idx);
        let built = self
            .build_scenery_model(
                def,
                obj_type,
                orientation,
                Some(anim),
                scene_gfx,
                foliage_variant as u32,
            )
            .map(Arc::new);
        self.anim_scenery_cache
            .lock()
            .unwrap()
            .insert(key, built.clone());
        built
    }

    fn build_scenery_model(
        &self,
        def: &ObjectDef,
        obj_type: i32,
        orientation: i32,
        anim: Option<SceneryAnim>,
        scene_gfx: Option<&ResolvedSceneGraphics>,
        foliage_variant: u32,
    ) -> Option<LitModel> {
        build_scenery_model_with_assets(
            self.assets,
            &self.palette,
            def,
            obj_type,
            orientation,
            anim,
            scene_gfx,
            foliage_variant,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn build_npc_lit(
        &self,
        npc_id: u32,
        t: f64,
        anim_t: f64,
        pose_t: f64,
        anim_id: i32,
        pose_anim_id: i32,
        recorded_frame: i32,
    ) -> Option<LitModel> {
        let base = {
            let guard = self.npc_base_cache.lock().unwrap();
            if let Some(cached) = guard.get(&npc_id) {
                cached.clone()
            } else {
                drop(guard);
                let built = self.assets.npc(npc_id).and_then(|npc| {
                    let mut parts = Vec::new();
                    for &mid in &npc.models {
                        if let Some(m) = self.assets.model(mid) {
                            parts.push(m);
                        }
                    }
                    if parts.is_empty() {
                        return None;
                    }
                    let refs: Vec<&ModelData> = parts.iter().map(|p| p.as_ref()).collect();
                    let mut md = if refs.len() == 1 {
                        (*refs[0]).clone()
                    } else {
                        ModelData::merge(&refs)
                    };
                    md.paint(
                        &npc.recolor_from,
                        &npc.recolor_to,
                        &npc.retexture_from,
                        &npc.retexture_to,
                        npc.full_recolor,
                    );
                    md.scale(npc.width_scale, npc.height_scale, npc.width_scale);
                    Some(Arc::new((md, npc.ambient + 64, npc.contrast * 5 + 850)))
                });
                self.npc_base_cache
                    .lock()
                    .unwrap()
                    .insert(npc_id, built.clone());
                built
            }
        }?;

        let (mut md, amb, con) = (base.0.clone(), base.1, base.2);
        let chosen_anim = if anim_id >= 0 {
            anim_id
        } else if pose_anim_id >= 0 {
            pose_anim_id
        } else {
            self.assets
                .npc(npc_id)
                .map(|n| n.standing_anim)
                .unwrap_or(-1)
        };
        self.apply_sequence_animation(
            &mut md,
            chosen_anim,
            t,
            if anim_id >= 0 { anim_t } else { pose_t },
            recorded_frame,
            anim_id >= 0,
        );

        Some(md.light(amb, con, -30, -50, -30, &self.palette, |tid| {
            self.texture_avg_hsl(tid)
        }))
    }

    #[allow(clippy::too_many_arguments)]
    fn build_player_lit(
        &self,
        actor_id: &str,
        t: f64,
        anim_t: f64,
        pose_t: f64,
        anim_id: i32,
        pose_anim_id: i32,
        recorded_frame: i32,
    ) -> Option<LitModel> {
        let app = self.rec.appearance_at(actor_id, t)?;
        if app.transformed_npc_id >= 0 {
            return self.build_npc_lit(
                app.transformed_npc_id as u32,
                t,
                anim_t,
                pose_t,
                anim_id,
                pose_anim_id,
                recorded_frame,
            );
        }

        let action_seq = (anim_id >= 0)
            .then(|| self.assets.sequence(anim_id as u32))
            .flatten();
        let left_override = action_seq
            .as_ref()
            .and_then(|s| seq_hand_override(s.left_hand_item));
        let right_override = action_seq
            .as_ref()
            .and_then(|s| seq_hand_override(s.right_hand_item));

        let key = format!(
            "{}:{:?}:{:?}:{:?}:{:?}",
            app.female, app.equipment, app.colors, left_override, right_override
        );
        let base = {
            let guard = self.player_base_cache.lock().unwrap();
            if let Some(cached) = guard.get(&key) {
                cached.clone()
            } else {
                drop(guard);
                let built = self
                    .assemble_player_model(app, left_override, right_override)
                    .map(Arc::new);
                self.player_base_cache
                    .lock()
                    .unwrap()
                    .insert(key, built.clone());
                built
            }
        }?;

        let mut md = (*base).clone();
        let chosen_anim = if anim_id >= 0 { anim_id } else { pose_anim_id };
        self.apply_sequence_animation(
            &mut md,
            chosen_anim,
            t,
            if anim_id >= 0 { anim_t } else { pose_t },
            recorded_frame,
            anim_id >= 0,
        );

        Some(md.light(64, 850, -30, -50, -30, &self.palette, |tid| {
            self.texture_avg_hsl(tid)
        }))
    }

    fn assemble_player_model(
        &self,
        app: &Appearance,
        left_override: Option<i32>,
        right_override: Option<i32>,
    ) -> Option<ModelData> {
        let mut equipment = app.equipment.clone();
        if let Some(v) = left_override {
            if equipment.len() > 5 {
                equipment[5] = v;
            }
        }
        if let Some(v) = right_override {
            if equipment.len() > 3 {
                equipment[3] = v;
            }
        }
        let mut owned_parts: Vec<ModelData> = Vec::new();
        for &eq in &equipment {
            if eq < 256 {
                continue;
            }
            if eq >= 2048 {
                let item_id = (eq - 2048) as u32;
                let Some(item) = self.assets.item(item_id) else {
                    continue;
                };
                let (m0, m1, m2, y_off) = if app.female {
                    (
                        item.female_model0,
                        item.female_model1,
                        item.female_model2,
                        item.female_offset,
                    )
                } else {
                    (
                        item.male_model0,
                        item.male_model1,
                        item.male_model2,
                        item.male_offset,
                    )
                };
                if m0 < 0 {
                    continue;
                }
                let mut sub = Vec::new();
                for mid in [m0, m1, m2] {
                    if mid >= 0 {
                        if let Some(m) = self.assets.model(mid as u32) {
                            sub.push(m);
                        }
                    }
                }
                if sub.is_empty() {
                    continue;
                }
                let refs: Vec<&ModelData> = sub.iter().map(|m| m.as_ref()).collect();
                let mut part = if refs.len() == 1 {
                    (*refs[0]).clone()
                } else {
                    ModelData::merge(&refs)
                };
                part.translate(0, y_off, 0);
                part.paint(
                    &item.recolor_from,
                    &item.recolor_to,
                    &item.retexture_from,
                    &item.retexture_to,
                    item.full_recolor,
                );
                owned_parts.push(part);
            } else {
                let kit_id = (eq - 256) as u32;
                let Some(kit) = self.assets.kit(kit_id) else {
                    continue;
                };
                let mut sub = Vec::new();
                for &mid in &kit.models {
                    if let Some(m) = self.assets.model(mid) {
                        sub.push(m);
                    }
                }
                if sub.is_empty() {
                    continue;
                }
                let refs: Vec<&ModelData> = sub.iter().map(|m| m.as_ref()).collect();
                let mut part = if refs.len() == 1 {
                    (*refs[0]).clone()
                } else {
                    ModelData::merge(&refs)
                };
                part.paint(
                    &kit.recolor_from,
                    &kit.recolor_to,
                    &kit.retexture_from,
                    &kit.retexture_to,
                    -1,
                );
                owned_parts.push(part);
            }
        }
        if owned_parts.is_empty() {
            return None;
        }
        let refs: Vec<&ModelData> = owned_parts.iter().collect();
        let mut merged = ModelData::merge(&refs);
        merged.apply_body_colors(&app.colors);
        Some(merged)
    }

    fn get_spotanim_model_timed(
        &self,
        graphic_id: u32,
        elapsed_s: f64,
        start_frame: usize,
        loop_oneshot: bool,
    ) -> Option<Arc<LitModel>> {
        let sa = self.assets.spotanim(graphic_id)?;
        if sa.model_id < 0 {
            return None;
        }
        let seq = if sa.animation_id >= 0 {
            self.assets.sequence(sa.animation_id as u32)
        } else {
            None
        };
        let (frame_key, anim) = if let Some(ref s) = seq {
            if s.anim_maya_id >= 0 {
                let span = s.anim_maya_end.saturating_sub(s.anim_maya_start).max(1) as u64;
                let step = (start_frame as u64).saturating_add((elapsed_s.max(0.0) * 50.0) as u64);
                let frame_off = if step < span {
                    step
                } else if s.frame_step > 0 {
                    let loop_span = (s.frame_step as u64).min(span).max(1);
                    let loop_start = span - loop_span;
                    loop_start + ((step - loop_start) % loop_span)
                } else if loop_oneshot {
                    step % span
                } else {
                    return None;
                };
                let frame = s.anim_maya_start as i32 + frame_off as i32;
                (frame, Some(SceneryAnim::Maya(s.anim_maya_id as u32, frame)))
            } else if !s.frame_ids.is_empty() {
                let n = s.frame_ids.len();
                let mut idx = start_frame.min(n - 1);
                let mut rem_cycles = (elapsed_s.max(0.0) * 50.0) as u64;
                let loop_back = if s.frame_step > 0 {
                    Some((s.frame_step as usize).min(n))
                } else if loop_oneshot {
                    Some(n)
                } else {
                    None
                };

                loop {
                    let len = s.frame_lengths.get(idx).copied().unwrap_or(2).max(1) as u64;
                    if rem_cycles < len {
                        break;
                    }
                    rem_cycles -= len;
                    if idx + 1 < n {
                        idx += 1;
                    } else {
                        let step = loop_back?;
                        let loop_start = n - step;
                        let loop_cycles: u64 = (loop_start..n)
                            .map(|k| s.frame_lengths.get(k).copied().unwrap_or(2).max(1) as u64)
                            .sum::<u64>()
                            .max(1);
                        rem_cycles %= loop_cycles;
                        idx = loop_start;
                    }
                }
                (idx as i32, Some(SceneryAnim::Classic(s.frame_ids[idx])))
            } else {
                (0, None)
            }
        } else {
            (0, None)
        };

        let key = (graphic_id, frame_key);
        if let Some(v) = self.spotanim_cache.lock().unwrap().get(&key) {
            return v.clone();
        }

        let mut md = (*self.assets.model(sa.model_id as u32)?).clone();
        md.paint(
            &sa.recolor_from,
            &sa.recolor_to,
            &sa.retexture_from,
            &sa.retexture_to,
            sa.full_recolor,
        );
        let classic_frame = match anim {
            Some(SceneryAnim::Classic(fid)) => self.assets.frame(fid),
            _ => None,
        };
        let maya_anim = match anim {
            Some(SceneryAnim::Maya(maya_id, frame)) => {
                self.assets.maya_anim(maya_id).map(|m| (m, frame))
            }
            _ => None,
        };
        let lit = Arc::new(md.light_animated(
            sa.ambient + 64,
            sa.contrast + 850,
            -30,
            -50,
            -30,
            &self.palette,
            |tid| self.texture_avg_hsl(tid),
            classic_frame.as_deref(),
            maya_anim.as_ref().map(|(m, f)| (m.as_ref(), *f)),
            (sa.resize_x, sa.resize_y, sa.resize_x),
            sa.rotation / 90,
        ));
        self.spotanim_cache
            .lock()
            .unwrap()
            .insert(key, Some(lit.clone()));
        Some(lit)
    }

    fn apply_sequence_animation(
        &self,
        md: &mut ModelData,
        seq_id: i32,
        t: f64,
        anim_t: f64,
        recorded_frame: i32,
        use_recorded_frame: bool,
    ) {
        if seq_id < 0 {
            return;
        }
        let Some(seq) = self.assets.sequence(seq_id as u32) else {
            return;
        };
        if seq.anim_maya_id >= 0 {
            let start = seq.anim_maya_start as i32;
            let end = seq.anim_maya_end.max(seq.anim_maya_start.saturating_add(1)) as i32;
            let span = (end - start).max(1) as u64;
            let frame = if use_recorded_frame && recorded_frame >= 0 {
                let base = if recorded_frame >= start && recorded_frame <= end {
                    recorded_frame
                } else {
                    start + (recorded_frame % (span as i32))
                };
                let advance = ((t - anim_t).max(0.0) * 50.0) as i32;
                let next = base.saturating_add(advance);
                if next <= end {
                    next
                } else if seq.frame_step > 0 {
                    let loop_span = (seq.frame_step as u64).min(span).max(1) as i32;
                    let loop_start = end - loop_span;
                    loop_start + ((next - loop_start) % loop_span)
                } else {
                    end
                }
            } else {
                start + ((((t - anim_t).max(0.0) * 50.0) as u64) % span) as i32
            };
            if let Some(maya) = self.assets.maya_anim(seq.anim_maya_id as u32) {
                md.apply_maya_frame(&maya, frame);
            }
            return;
        }
        if seq.frame_ids.is_empty() {
            return;
        }
        let frame_idx = if use_recorded_frame && recorded_frame >= 0 {
            // Start from the recorded keyframe at `anim_t` and advance forward through OSRS
            // 20 ms client cycles (`frame_lengths`) so stationary actors (e.g., Death's scythe
            // swing or the player's death collapse) animate smoothly between motion/pose samples.
            let mut idx = (recorded_frame as usize) % seq.frame_ids.len();
            let mut rem_cycles = ((t - anim_t).max(0.0) * 50.0) as u64;
            while rem_cycles > 0 {
                let len = seq.frame_lengths.get(idx).copied().unwrap_or(2).max(1) as u64;
                if rem_cycles < len {
                    break;
                }
                rem_cycles -= len;
                if idx + 1 < seq.frame_ids.len() {
                    idx += 1;
                } else if seq.frame_step > 0 && (seq.frame_step as usize) <= seq.frame_ids.len() {
                    idx = seq.frame_ids.len() - (seq.frame_step as usize);
                } else {
                    // Non-looping / one-shot sequence (e.g., death collapse): hold final frame.
                    break;
                }
            }
            idx
        } else {
            // Advance loop smoothly using frame_lengths (each unit = 20ms client cycle)
            let total_cycles: u64 = seq
                .frame_lengths
                .iter()
                .map(|&l| l.max(1) as u64)
                .sum::<u64>()
                .max(1);
            let cycle = (((t - anim_t).max(0.0) * 50.0) as u64) % total_cycles;
            let mut acc = 0u64;
            let mut chosen = 0usize;
            for (i, &l) in seq.frame_lengths.iter().enumerate() {
                acc += l.max(1) as u64;
                if cycle < acc {
                    chosen = i;
                    break;
                }
            }
            chosen % seq.frame_ids.len()
        };
        if let Some(frame) = self.assets.frame(seq.frame_ids[frame_idx]) {
            md.apply_frame(&frame);
        }
    }
}

fn rotate_model_45(md: &mut ModelData) {
    let (sine, cosine) = trig_tables();
    let s = sine[256];
    let c = cosine[256];
    for i in 0..md.vx.len() {
        let x = md.vx[i];
        let z = md.vz[i];
        md.vx[i] = (x * c + z * s) >> 16;
        md.vz[i] = (z * c - x * s) >> 16;
    }
}

/// Map an OSRS `SequenceDef` raw opcode 6/7 (`left_hand_item` / `right_hand_item`) value
/// to an `Appearance.equipment` slot override:
/// - `-1` or `0xFFFF`: keep player's equipped item
/// - `0`: hide the item in that hand slot (`0`)
/// - `>= 512`: replace with item ID `raw - 512` (`2048 + item_id`)
pub fn seq_hand_override(raw: i32) -> Option<i32> {
    if raw < 0 || raw == 0xFFFF {
        None
    } else if raw == 0 {
        Some(0)
    } else if raw >= 512 {
        Some(2048 + (raw - 512))
    } else {
        None
    }
}

fn resolve_sky_rgb(sky_color: u32, place_id: &str, is_instance: bool) -> [u8; 3] {
    if sky_color != 0 {
        [
            ((sky_color >> 16) & 0xFF) as u8,
            ((sky_color >> 8) & 0xFF) as u8,
            (sky_color & 0xFF) as u8,
        ]
    } else if is_instance || place_id.contains("instance") {
        [14, 10, 12]
    } else {
        [132, 166, 206]
    }
}

#[derive(Debug, Clone)]
struct ActorCandidate<'a> {
    aid: &'a str,
    is_player: bool,
    is_human_player: bool,
    eff_npc_id: i32,
    tile: (i32, i32, i32),
    settled: bool,
    npc_size: i32,
    has_action_anim: bool,
    eye_dist_sq: f32,
    wx: f32,
    wy: f32,
    wz: f32,
    sample: crate::e4d::ActorSample,
}

/// Choose which actors to draw this frame, deduplicating stationary 1x1 actors stacked
/// on the same tile (matching OSRS / `3d-recorder` `ReplayActors` semantics).
fn select_visible_actor_indices(candidates: &[ActorCandidate<'_>]) -> Vec<usize> {
    let mut visible: Vec<usize> = Vec::with_capacity(candidates.len());
    let mut resting: HashMap<(i32, i32, i32), usize> = HashMap::new();

    for (idx, c) in candidates.iter().enumerate() {
        if c.is_player || !c.settled || c.npc_size > 1 {
            visible.push(idx);
        }
        if c.settled && (c.is_player || c.npc_size <= 1) {
            resting
                .entry(c.tile)
                .and_modify(|best_idx| {
                    let best = &candidates[*best_idx];
                    if resting_actor_beats(c, best) {
                        *best_idx = idx;
                    }
                })
                .or_insert(idx);
        }
    }

    for &winner_idx in resting.values() {
        if !candidates[winner_idx].is_player {
            visible.push(winner_idx);
        }
    }

    visible.sort_unstable_by(|&a, &b| {
        let ca = &candidates[a];
        let cb = &candidates[b];
        cb.is_player
            .cmp(&ca.is_player)
            .then_with(|| cb.is_human_player.cmp(&ca.is_human_player))
            .then_with(|| ca.aid.cmp(cb.aid))
    });
    visible
}

fn resting_actor_beats(cand: &ActorCandidate<'_>, best: &ActorCandidate<'_>) -> bool {
    if cand.is_player != best.is_player {
        return cand.is_player;
    }
    if cand.is_human_player != best.is_human_player {
        return cand.is_human_player;
    }
    if cand.has_action_anim != best.has_action_anim {
        return cand.has_action_anim;
    }
    let dist_diff = cand.eye_dist_sq - best.eye_dist_sq;
    if dist_diff.abs() > 1.0 {
        return dist_diff < 0.0;
    }
    cand.aid < best.aid
}

struct ChunkAccum {
    min_x: f32,
    max_x: f32,
    min_y: f32,
    max_y: f32,
    min_z: f32,
    max_z: f32,
    has_link_below: bool,
    instances: Vec<StaticSceneryInstance>,
}

impl Default for ChunkAccum {
    fn default() -> Self {
        Self {
            min_x: f32::INFINITY,
            max_x: f32::NEG_INFINITY,
            min_y: f32::INFINITY,
            max_y: f32::NEG_INFINITY,
            min_z: f32::INFINITY,
            max_z: f32::NEG_INFINITY,
            has_link_below: false,
            instances: Vec::new(),
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn footprint_is_flat(
    terrain: &TerrainData,
    min_tx: i32,
    min_ty: i32,
    max_tx: i32,
    max_ty: i32,
    logical_plane: i32,
    under_bridge: bool,
    center_ground: f32,
) -> bool {
    for tx in min_tx..=max_tx {
        for ty in min_ty..=max_ty {
            let phys = if under_bridge {
                0
            } else {
                terrain.tile_plane(tx, ty, logical_plane)
            };
            for &(ox, oy) in &[(0, 0), (1, 0), (1, 1), (0, 1)] {
                let h = terrain.physical_corner_height(tx + ox, ty + oy, phys);
                if (h - center_ground).abs() > 1e-3 {
                    return false;
                }
            }
        }
    }
    true
}

fn texture_avg_hsl_from(assets: &AssetStore, tex_id: i16) -> u16 {
    if tex_id < 0 {
        return 0;
    }
    assets
        .texture(tex_id as u32)
        .map(|t| t.average_hsl)
        .unwrap_or(64)
}

#[allow(clippy::too_many_arguments)]
fn build_scenery_model_with_assets(
    assets: &AssetStore,
    palette: &[[u8; 3]],
    def: &ObjectDef,
    obj_type: i32,
    orientation: i32,
    anim: Option<SceneryAnim>,
    scene_gfx: Option<&ResolvedSceneGraphics>,
    foliage_variant: u32,
) -> Option<LitModel> {
    if def.object_models.is_empty() {
        return None;
    }
    let eff_type = if obj_type == 11 {
        10
    } else if (5..=8).contains(&obj_type) {
        4
    } else {
        obj_type
    };
    let selected_ids: Vec<u32> = if let Some(ref types) = def.object_types {
        let matched: Vec<u32> = types
            .iter()
            .zip(def.object_models.iter())
            .filter(|&(&ty, _)| ty as i32 == eff_type)
            .map(|(_, &m)| m)
            .collect();
        if matched.is_empty() {
            return None;
        }
        matched
    } else {
        def.object_models.clone()
    };

    let mut loaded: Vec<Arc<ModelData>> = Vec::with_capacity(selected_ids.len());
    for mid in selected_ids {
        if let Some(m) = assets.model(mid) {
            loaded.push(m);
        }
    }
    if loaded.is_empty() {
        return None;
    }
    let refs: Vec<&ModelData> = loaded.iter().map(|m| m.as_ref()).collect();
    let build_part = |part_ori: i32| -> ModelData {
        let mut m = if refs.len() == 1 {
            (*refs[0]).clone()
        } else {
            ModelData::merge(&refs)
        };
        // Apply animation in unrotated local model space BEFORE orientation/mirroring
        // so both classic transforms and Maya skeletal bind poses match the model's vertices.
        match anim {
            Some(SceneryAnim::Classic(fid)) => {
                if let Some(frame) = assets.frame(fid) {
                    m.apply_frame(&frame);
                }
            }
            Some(SceneryAnim::Maya(maya_id, frame)) => {
                if let Some(maya) = assets.maya_anim(maya_id) {
                    m.apply_maya_frame(&maya, frame);
                }
            }
            None => {}
        }
        let mirror = def.rotated ^ (part_ori > 3);
        if mirror {
            m.mirror_z();
        }
        if obj_type == 11 {
            // Diagonal object: rotate 45° + quarter turns
            m.rotate_y_90_ccw(part_ori & 3);
            rotate_model_45(&mut m);
        } else {
            m.rotate_y_90_ccw(part_ori & 3);
        }
        m
    };

    // OSRS L-corner walls (`type == 2`) combine two perpendicular wall arms (`ori+4` and `(ori+1)&3`).
    let mut md = if eff_type == 2 {
        let first = build_part(orientation + 4);
        let second = build_part((orientation + 1) & 3);
        ModelData::merge(&[&first, &second])
    } else {
        build_part(orientation)
    };
    md.paint(
        &def.recolor_from,
        &def.recolor_to,
        &def.retexture_from,
        &def.retexture_to,
        def.full_recolor,
    );
    if let Some(sgfx) = scene_gfx {
        apply_seasonal_foliage_to_model(
            &mut md.face_colors,
            md.face_textures.as_deref(),
            &def.name,
            foliage_variant,
            sgfx,
        );
    }
    md.scale(def.scale_x, def.scale_height, def.scale_y);
    md.translate(def.offset_x, def.offset_height, def.offset_y);

    let mut lit = md.light(
        def.ambient + 64,
        def.contrast + 768,
        -50,
        -10,
        -50,
        palette,
        |tid| texture_avg_hsl_from(assets, tid),
    );
    // Pre-apply 117 HD atmospheric/directional lighting once into static scenery cache.
    if let Some(light) = scene_gfx.and_then(|g| g.lighting.as_ref()) {
        shade_lit_model_in_place(&mut lit, light);
    }
    Some(lit)
}

#[allow(clippy::too_many_arguments)]
fn submit_lit_model(
    lit: &LitModel,
    wx: f32,
    wy: f32,
    wz: f32,
    orientation: i32,
    cam: &Camera,
    fb: &mut FrameBuffer,
    transparent: &mut Vec<(f32, WorldTri)>,
    frame_textures: &mut FrameTextureMap,
    assets: &AssetStore,
    t: f64,
    fog_start: f32,
    fog_end: f32,
    lighting: Option<&SceneLighting>,
    vert_buf: &mut Vec<[f32; 3]>,
    view_buf: &mut Vec<[f32; 3]>,
) {
    submit_lit_model_pitched(
        lit,
        wx,
        wy,
        wz,
        orientation,
        0.0,
        cam,
        fb,
        transparent,
        frame_textures,
        assets,
        t,
        fog_start,
        fog_end,
        lighting,
        vert_buf,
        view_buf,
    );
}

/// Parameters for conforming a world scenery model's vertices to sloped OSRS terrain
/// (`ObjectDef.contoured_ground >= 0`, opcodes 21 and 81).
struct ContourSpec<'a> {
    terrain: &'a TerrainData,
    min_tx: i32,
    min_ty: i32,
    max_tx: i32,
    max_ty: i32,
    logical_plane: i32,
    under_bridge: bool,
    cx_tile: f64,
    cy_tile: f64,
    center_ground: f32,
    raise: f32,
    contoured_ground: i32,
}

impl<'a> ContourSpec<'a> {
    #[inline]
    fn vertex_world_y(&self, vx: f32, vy: f32, vz: f32) -> f32 {
        let ux = self.cx_tile + (vx as f64) * (1.0 / 128.0);
        let uy = self.cy_tile + (vz as f64) * (1.0 / 128.0);
        let tx = (ux.floor() as i32).clamp(self.min_tx, self.max_tx);
        let ty = (uy.floor() as i32).clamp(self.min_ty, self.max_ty);
        let fx = ((ux - tx as f64) as f32).clamp(-0.5, 1.5);
        let fy = ((uy - ty as f64) as f32).clamp(-0.5, 1.5);
        let phys = if self.under_bridge {
            0
        } else {
            self.terrain.tile_plane(tx, ty, self.logical_plane)
        };
        let h00 = self.terrain.physical_corner_height(tx, ty, phys);
        let h10 = self.terrain.physical_corner_height(tx + 1, ty, phys);
        let h11 = self.terrain.physical_corner_height(tx + 1, ty + 1, phys);
        let h01 = self.terrain.physical_corner_height(tx, ty + 1, phys);
        let h0 = h00 + (h10 - h00) * fx;
        let h1 = h01 + (h11 - h01) * fx;
        let local_ground = h0 + (h1 - h0) * fy;

        if self.contoured_ground == 0 {
            local_ground - self.raise + vy
        } else {
            let limit = self.contoured_ground as f32;
            let height_above = -vy;
            if height_above < limit {
                let weight = ((limit - height_above) / limit).clamp(0.0, 1.0);
                let blended = self.center_ground + (local_ground - self.center_ground) * weight;
                blended - self.raise + vy
            } else {
                self.center_ground - self.raise + vy
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn submit_lit_model_pitched(
    lit: &LitModel,
    wx: f32,
    wy: f32,
    wz: f32,
    orientation: i32,
    pitch_rad: f32,
    cam: &Camera,
    fb: &mut FrameBuffer,
    transparent: &mut Vec<(f32, WorldTri)>,
    frame_textures: &mut FrameTextureMap,
    assets: &AssetStore,
    t: f64,
    fog_start: f32,
    fog_end: f32,
    lighting: Option<&SceneLighting>,
    vert_buf: &mut Vec<[f32; 3]>,
    view_buf: &mut Vec<[f32; 3]>,
) {
    submit_lit_model_full(
        lit,
        wx,
        wy,
        wz,
        orientation,
        pitch_rad,
        0.0,
        None,
        None,
        true,
        cam,
        fb,
        transparent,
        frame_textures,
        assets,
        t,
        fog_start,
        fog_end,
        lighting,
        vert_buf,
        view_buf,
    );
}

#[allow(clippy::too_many_arguments)]
fn submit_lit_model_full(
    lit: &LitModel,
    wx: f32,
    wy: f32,
    wz: f32,
    orientation: i32,
    pitch_rad: f32,
    base_z_bias: f32,
    contour: Option<&ContourSpec<'_>>,
    prebaked_world_y: Option<&[f32]>,
    check_sphere: bool,
    cam: &Camera,
    fb: &mut FrameBuffer,
    transparent: &mut Vec<(f32, WorldTri)>,
    frame_textures: &mut FrameTextureMap,
    assets: &AssetStore,
    t: f64,
    fog_start: f32,
    fog_end: f32,
    lighting: Option<&SceneLighting>,
    vert_buf: &mut Vec<[f32; 3]>,
    view_buf: &mut Vec<[f32; 3]>,
) {
    let vc = lit.vx.len();
    if vc == 0 || lit.faces.is_empty() {
        return;
    }
    let far_z = fog_end + 400.0;
    if check_sphere {
        let extra = if contour.is_some() { 256.0 } else { 0.0 };
        if !cam.sphere_visible(wx, wy, wz, lit.radius + extra, far_z) {
            return;
        }
    }

    let ori = (orientation & 2047) as usize;
    let has_pitch = pitch_rad.abs() > 1e-4;

    // Transform every vertex ONCE into world & view space instead of 3x per face.
    vert_buf.clear();
    view_buf.clear();
    vert_buf.reserve(vc);
    view_buf.reserve(vc);
    let mut vn_buf: Vec<[f32; 3]> = if lighting.is_some() {
        Vec::with_capacity(vc)
    } else {
        Vec::new()
    };

    if ori == 0 && !has_pitch {
        if let Some(wy_arr) = prebaked_world_y {
            for (vi, &wy_v) in wy_arr.iter().enumerate().take(vc) {
                let w = [lit.vx[vi] + wx, wy_v, lit.vz[vi] + wz];
                vert_buf.push(w);
                view_buf.push(cam.world_to_view(w));
            }
        } else if let Some(cs) = contour {
            for vi in 0..vc {
                let x = lit.vx[vi];
                let y = lit.vy[vi];
                let z = lit.vz[vi];
                let w = [x + wx, cs.vertex_world_y(x, y, z), z + wz];
                vert_buf.push(w);
                view_buf.push(cam.world_to_view(w));
            }
        } else {
            for vi in 0..vc {
                let w = [lit.vx[vi] + wx, lit.vy[vi] + wy, lit.vz[vi] + wz];
                vert_buf.push(w);
                view_buf.push(cam.world_to_view(w));
            }
        }
        if lighting.is_some() {
            vn_buf.extend_from_slice(&lit.vn[..vc]);
        }
    } else {
        let (sin_o, cos_o) = if ori == 0 {
            (0.0f32, 1.0f32)
        } else {
            let a = (ori as f32) * (std::f32::consts::TAU / 2048.0);
            (a.sin(), a.cos())
        };
        let (sin_p, cos_p) = if has_pitch {
            (pitch_rad.sin(), pitch_rad.cos())
        } else {
            (0.0f32, 1.0f32)
        };
        for vi in 0..vc {
            let x = lit.vx[vi];
            let mut y = lit.vy[vi];
            let mut z = lit.vz[vi];
            if has_pitch {
                let ny = y * cos_p - z * sin_p;
                let nz = y * sin_p + z * cos_p;
                y = ny;
                z = nz;
            }
            let (rx, rz) = if ori == 0 {
                (x, z)
            } else {
                (x * cos_o + z * sin_o, z * cos_o - x * sin_o)
            };
            let world_y = if let Some(cs) = contour {
                cs.vertex_world_y(rx, y, rz)
            } else {
                y + wy
            };
            let w = [rx + wx, world_y, rz + wz];
            vert_buf.push(w);
            view_buf.push(cam.world_to_view(w));

            if lighting.is_some() {
                let [nx0, mut ny0, mut nz0] = lit.vn[vi];
                if has_pitch {
                    let ny = ny0 * cos_p - nz0 * sin_p;
                    let nz = ny0 * sin_p + nz0 * cos_p;
                    ny0 = ny;
                    nz0 = nz;
                }
                let (rnx, rnz) = if ori == 0 {
                    (nx0, nz0)
                } else {
                    (nx0 * cos_o + nz0 * sin_o, nz0 * cos_o - nx0 * sin_o)
                };
                vn_buf.push([rnx, ny0, rnz]);
            }
        }
    }

    // Match OSRS / `3d-recorder` `ReplayFaceOrder`: when a model mixes face priorities
    // (e.g. skillcape emblem over cloth, armor trim over torso), draw lowest priority first
    // and apply a subtle per-priority depth bias so emblems never z-fight their backing mesh.
    let min_prio = lit.min_priority;
    let max_prio = lit.max_priority;
    let layered = max_prio > min_prio;
    let prio_start = if layered { min_prio } else { 0 };
    let prio_end = if layered { max_prio } else { 0 };

    for pass_prio in prio_start..=prio_end {
        let z_bias = base_z_bias
            + if layered {
                (pass_prio.saturating_sub(min_prio)) as f32 * 0.45
            } else {
                0.0
            };
        for &LitFace {
            i1,
            i2,
            i3,
            c1,
            c2,
            c3,
            alpha,
            priority,
            tex_id,
            uv1,
            uv2,
            uv3,
            flat,
        } in &lit.faces
        {
            if alpha == 255 || (layered && priority != pass_prio) {
                continue;
            }
            let p0 = view_buf[i1];
            let p1 = view_buf[i2];
            let p2 = view_buf[i3];
            if p0[2] < 48.0 && p1[2] < 48.0 && p2[2] < 48.0 {
                continue;
            }
            if p0[2] > far_z && p1[2] > far_z && p2[2] > far_z {
                continue;
            }
            let v0 = vert_buf[i1];
            let v1 = vert_buf[i2];
            let v2 = vert_buf[i3];
            let (sc0, sc1, sc2) = if let Some(light) = lighting {
                let (n0, n1, n2) = if flat {
                    let n = tri_world_normal(v0, v1, v2);
                    (n, n, n)
                } else {
                    (vn_buf[i1], vn_buf[i2], vn_buf[i3])
                };
                if tex_id >= 0 {
                    (
                        light.shade_texture_rgb(c1[0], n0),
                        light.shade_texture_rgb(c2[0], n1),
                        light.shade_texture_rgb(c3[0], n2),
                    )
                } else {
                    (
                        light.shade_srgb(c1, n0),
                        light.shade_srgb(c2, n1),
                        light.shade_srgb(c3, n2),
                    )
                }
            } else {
                (c1, c2, c3)
            };
            if alpha == 0 {
                let tex = if tex_id >= 0 {
                    if let Some(entry) = frame_textures.get(&tex_id) {
                        entry.clone()
                    } else {
                        let loaded = assets.texture_pixels(tex_id as u32).map(|tp| {
                            let (du, dv) = tp.anim_uv_offset(t);
                            (tp, du, dv)
                        });
                        frame_textures.insert(tex_id, loaded.clone());
                        loaded
                    }
                } else {
                    None
                };
                let tex_ref = tex.as_ref().map(|(tp, du, dv)| (tp.as_ref(), *du, *dv));
                fb.draw_view_tri_tex_biased(
                    cam,
                    p0,
                    p1,
                    p2,
                    [v0[1], v1[1], v2[1]],
                    sc0,
                    sc1,
                    sc2,
                    uv1,
                    uv2,
                    uv3,
                    tex_ref,
                    false,
                    z_bias,
                    fog_start,
                    fog_end,
                );
            } else {
                let tri = WorldTri {
                    v0,
                    v1,
                    v2,
                    c0: sc0,
                    c1: sc1,
                    c2: sc2,
                    alpha,
                    tex_id,
                    uv0: uv1,
                    uv1: uv2,
                    uv2: uv3,
                };
                let cx = (v0[0] + v1[0] + v2[0]) * (1.0 / 3.0) - cam.x;
                let cy = (v0[1] + v1[1] + v2[1]) * (1.0 / 3.0) - cam.y;
                let cz = (v0[2] + v1[2] + v2[2]) * (1.0 / 3.0) - cam.z;
                let dist_sq = cx * cx + cy * cy + cz * cz;
                transparent.push((dist_sq, tri));
            }
        }
    }
}

fn ground_tex_luminance(hsl: i32) -> [u8; 3] {
    // Textured terrain vertex HSL carries luminance in 0..127 (e.g. ocean water = 84).
    // Map gently into 0..255 brightness (with slight lift matching OSRS water/lava vibrancy).
    let lum = (hsl & 127).clamp(2, 126);
    let v = (((lum + 18) * 255) / 128).clamp(8, 255) as u8;
    [v, v, v]
}

#[inline]
fn tri_world_normal(v0: [f32; 3], v1: [f32; 3], v2: [f32; 3]) -> [f32; 3] {
    let e1x = v1[0] - v0[0];
    let e1y = v1[1] - v0[1];
    let e1z = v1[2] - v0[2];
    let e2x = v2[0] - v0[0];
    let e2y = v2[1] - v0[1];
    let e2z = v2[2] - v0[2];
    let nx = e1y * e2z - e1z * e2y;
    let ny = e1z * e2x - e1x * e2z;
    let nz = e1x * e2y - e1y * e2x;
    let len = (nx * nx + ny * ny + nz * nz).sqrt();
    if len > 1e-4 {
        [nx / len, ny / len, nz / len]
    } else {
        [0.0, -1.0, 0.0]
    }
}

fn shade_lit_model_in_place(lit: &mut LitModel, light: &SceneLighting) {
    for f in &mut lit.faces {
        if f.alpha == 255 {
            continue;
        }
        let (n0, n1, n2) = if f.flat {
            let v0 = [lit.vx[f.i1], lit.vy[f.i1], lit.vz[f.i1]];
            let v1 = [lit.vx[f.i2], lit.vy[f.i2], lit.vz[f.i2]];
            let v2 = [lit.vx[f.i3], lit.vy[f.i3], lit.vz[f.i3]];
            let n = tri_world_normal(v0, v1, v2);
            (n, n, n)
        } else {
            (lit.vn[f.i1], lit.vn[f.i2], lit.vn[f.i3])
        };
        if f.tex_id >= 0 {
            f.c1 = light.shade_texture_rgb(f.c1[0], n0);
            f.c2 = light.shade_texture_rgb(f.c2[0], n1);
            f.c3 = light.shade_texture_rgb(f.c3[0], n2);
        } else {
            f.c1 = light.shade_srgb(f.c1, n0);
            f.c2 = light.shade_srgb(f.c2, n1);
            f.c3 = light.shade_srgb(f.c3, n2);
        }
    }
}

/// Smooth upward (`-Y`) vertex normal at terrain grid corner `(gx, gy, phys_plane)` via central
/// finite differences, ignoring vertical story jumps (`> 192` units, e.g. bridge ramps bordering upper floors).
fn smooth_terrain_normal(terrain: &TerrainData, gx: i32, gy: i32, phys_plane: i32) -> [f32; 3] {
    let hc = terrain.physical_corner_height(gx, gy, phys_plane);
    let sample = |x: i32, y: i32| -> Option<f32> {
        let &h = terrain.heights.get(&(x, y, phys_plane))?;
        let hf = h as f32;
        ((hf - hc).abs() <= 192.0).then_some(hf)
    };
    let dh_dx = match (sample(gx - 1, gy), sample(gx + 1, gy)) {
        (Some(w), Some(e)) => (e - w) * (1.0 / 256.0),
        (None, Some(e)) => (e - hc) * (1.0 / 128.0),
        (Some(w), None) => (hc - w) * (1.0 / 128.0),
        (None, None) => 0.0,
    };
    let dh_dz = match (sample(gx, gy - 1), sample(gx, gy + 1)) {
        (Some(s), Some(n)) => (n - s) * (1.0 / 256.0),
        (None, Some(n)) => (n - hc) * (1.0 / 128.0),
        (Some(s), None) => (hc - s) * (1.0 / 128.0),
        (None, None) => 0.0,
    };
    let len = (dh_dx * dh_dx + 1.0 + dh_dz * dh_dz).sqrt();
    [dh_dx / len, -1.0 / len, dh_dz / len]
}

#[inline]
fn normalize_avg_normal(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    let nx = a[0] + b[0];
    let ny = a[1] + b[1];
    let nz = a[2] + b[2];
    let len = (nx * nx + ny * ny + nz * nz).sqrt();
    if len > 1e-4 {
        [nx / len, ny / len, nz / len]
    } else {
        [0.0, -1.0, 0.0]
    }
}

fn shade_terrain_tri_verts(
    tri: &mut WorldTri,
    n0: [f32; 3],
    n1: [f32; 3],
    n2: [f32; 3],
    lighting: Option<&SceneLighting>,
) {
    let Some(light) = lighting else {
        return;
    };
    if tri.tex_id >= 0 {
        tri.c0 = light.shade_texture_rgb(tri.c0[0], n0);
        tri.c1 = light.shade_texture_rgb(tri.c1[0], n1);
        tri.c2 = light.shade_texture_rgb(tri.c2[0], n2);
    } else {
        tri.c0 = light.shade_srgb(tri.c0, n0);
        tri.c1 = light.shade_srgb(tri.c1, n1);
        tri.c2 = light.shade_srgb(tri.c2, n2);
    }
}

fn resolve_ground_color(
    hsl: i32,
    texture: i32,
    palette: &[[u8; 3]],
    assets: &AssetStore,
    scene_gfx: Option<&ResolvedSceneGraphics>,
) -> Option<[u8; 3]> {
    if hsl == 12345678 {
        return None;
    }
    if texture >= 0 {
        let base_hsl = assets
            .texture(texture as u32)
            .map(|t| t.average_hsl)
            .unwrap_or(64);
        // TextureDef.average_hsl carries hue/sat/lum; modulate gently by tile lighting luminance (0..127)
        let tile_lum = (hsl & 127).clamp(2, 126);
        let base_lum = (base_hsl as i32) & 127;
        let shaded_lum = ((base_lum * (tile_lum + 32)) >> 7).clamp(2, 126);
        let final_hsl = ((base_hsl as usize) & 0xFF80) + shaded_lum as usize;
        return Some(palette[final_hsl & 0xFFFF]);
    }
    let eff_hsl = if let Some(sgfx) = scene_gfx {
        apply_seasonal_tile_hsl(hsl as u16, texture, sgfx) as usize
    } else {
        (hsl as usize) & 0xFFFF
    };
    Some(palette[eff_hsl])
}

fn build_terrain_mesh(
    terrain: &TerrainData,
    palette: &[[u8; 3]],
    assets: &AssetStore,
    scene_gfx: &ResolvedSceneGraphics,
) -> [Vec<TerrainChunk>; 4] {
    let mut by_plane: [BTreeMap<(i32, i32), Vec<WorldTri>>; 4] = [
        BTreeMap::new(),
        BTreeMap::new(),
        BTreeMap::new(),
        BTreeMap::new(),
    ];

    // Sort deterministically by `(phys_plane, wx, wy)` so physical plane 0 water underneath
    // a bridge is always emitted before the physical plane 1 bridge deck above it.
    let mut ordered_keys: Vec<(i32, i32, i32)> = terrain.tiles.keys().copied().collect();
    ordered_keys.sort_unstable_by_key(|&(wx, wy, p)| (p, wx, wy));

    for (wx, wy, phys_plane) in ordered_keys {
        let entry = &terrain.tiles[&(wx, wy, phys_plane)];
        // Match OSRS / `3d-recorder` `ReplayFloor` bridge rules:
        // - Physical corner heights are ALWAYS read on `phys_plane` (keeps bridge planks level).
        // - On bridge tiles, physical plane 0 (water/ground underneath) AND physical plane 1
        //   (the bridge deck) both render in logical plane 0 (`by_plane[0]`), while higher physical
        //   planes shift down by 1.
        let is_bridge = terrain.is_bridge(wx, wy);
        let logical_plane = if phys_plane > 0 && is_bridge {
            phys_plane - 1
        } else {
            phys_plane
        };
        let p_idx = logical_plane.clamp(0, 3) as usize;
        let chunk_key = (wx.div_euclid(8), wy.div_euclid(8));
        let tris = by_plane[p_idx].entry(chunk_key).or_default();
        let mut h_sw = terrain.physical_corner_height(wx, wy, phys_plane);
        let mut h_se = terrain.physical_corner_height(wx + 1, wy, phys_plane);
        let mut h_ne = terrain.physical_corner_height(wx + 1, wy + 1, phys_plane);
        let mut h_nw = terrain.physical_corner_height(wx, wy + 1, phys_plane);
        // If a flush bridge deck sits at the exact same elevation as plane-0 water underneath,
        // apply a sub-unit lift so the deck cleanly wins depth over water.
        if phys_plane == 1 && is_bridge {
            let w_sw = terrain.physical_corner_height(wx, wy, 0);
            let w_se = terrain.physical_corner_height(wx + 1, wy, 0);
            let w_ne = terrain.physical_corner_height(wx + 1, wy + 1, 0);
            let w_nw = terrain.physical_corner_height(wx, wy + 1, 0);
            if (h_sw - w_sw).abs() < 0.05
                && (h_se - w_se).abs() < 0.05
                && (h_ne - w_ne).abs() < 0.05
                && (h_nw - w_nw).abs() < 0.05
            {
                h_sw -= 0.5;
                h_se -= 0.5;
                h_ne -= 0.5;
                h_nw -= 0.5;
            }
        }
        let corners = [h_sw, h_se, h_ne, h_nw];
        let corner_normals = if scene_gfx.lighting.is_some() {
            [
                smooth_terrain_normal(terrain, wx, wy, phys_plane),
                smooth_terrain_normal(terrain, wx + 1, wy, phys_plane),
                smooth_terrain_normal(terrain, wx + 1, wy + 1, phys_plane),
                smooth_terrain_normal(terrain, wx, wy + 1, phys_plane),
            ]
        } else {
            [[0.0, -1.0, 0.0]; 4]
        };

        let bx = (wx as f32) * 128.0;
        let bz = (wy as f32) * 128.0;

        emit_tile_tris(
            entry,
            corners,
            corner_normals,
            |lx, lz, h| [bx + lx, h, bz + lz],
            palette,
            assets,
            Some(scene_gfx),
            tris,
        );
    }

    std::array::from_fn(|p_idx| {
        std::mem::take(&mut by_plane[p_idx])
            .into_values()
            .filter(|tris| !tris.is_empty())
            .map(|tris| {
                let mut min_x = f32::INFINITY;
                let mut max_x = f32::NEG_INFINITY;
                let mut min_y = f32::INFINITY;
                let mut max_y = f32::NEG_INFINITY;
                let mut min_z = f32::INFINITY;
                let mut max_z = f32::NEG_INFINITY;
                for t in &tris {
                    for v in [t.v0, t.v1, t.v2] {
                        min_x = min_x.min(v[0]);
                        max_x = max_x.max(v[0]);
                        min_y = min_y.min(v[1]);
                        max_y = max_y.max(v[1]);
                        min_z = min_z.min(v[2]);
                        max_z = max_z.max(v[2]);
                    }
                }
                let cx = 0.5 * (min_x + max_x);
                let cy = 0.5 * (min_y + max_y);
                let cz = 0.5 * (min_z + max_z);
                let dx = max_x - cx;
                let dy = max_y - cy;
                let dz = max_z - cz;
                TerrainChunk {
                    cx,
                    cy,
                    cz,
                    radius: (dx * dx + dy * dy + dz * dz).sqrt(),
                    tris,
                }
            })
            .collect()
    })
}

fn build_boat_floor_tris(
    boat: &BoatData,
    placement: &BoatPlacement,
    palette: &[[u8; 3]],
    assets: &AssetStore,
    scene_gfx: &ResolvedSceneGraphics,
) -> Vec<WorldTri> {
    let mut tris = Vec::with_capacity(boat.terrain.tiles.len() * 2);
    let max_plane = boat.deck_plane.max(0);
    // Boat decks should receive atmospheric lighting, never winter snow recoloring.
    let deck_gfx = ResolvedSceneGraphics {
        allow_seasonal_snow: false,
        ..scene_gfx.clone()
    };
    for (&(lx, ly, plane), entry) in &boat.terrain.tiles {
        if plane > max_plane {
            continue;
        }
        let h_sw = placement.elevation(boat, lx as f64, ly as f64, plane);
        let h_se = placement.elevation(boat, (lx + 1) as f64, ly as f64, plane);
        let h_ne = placement.elevation(boat, (lx + 1) as f64, (ly + 1) as f64, plane);
        let h_nw = placement.elevation(boat, lx as f64, (ly + 1) as f64, plane);
        let corners = [h_sw, h_se, h_ne, h_nw];

        emit_tile_tris(
            entry,
            corners,
            [[0.0, -1.0, 0.0]; 4],
            |ox, oz, h| {
                let (wx_tile, wy_tile) =
                    placement.local_to_world(lx as f64 + ox as f64 / 128.0, ly as f64 + oz as f64 / 128.0);
                [(wx_tile * 128.0) as f32, h, (wy_tile * 128.0) as f32]
            },
            palette,
            assets,
            Some(&deck_gfx),
            &mut tris,
        );
    }
    tris
}

#[allow(clippy::too_many_arguments)]
fn emit_tile_tris<F>(
    entry: &TileEntry,
    corners: [f32; 4],
    corner_normals: [[f32; 3]; 4],
    mut place_vert: F,
    palette: &[[u8; 3]],
    assets: &AssetStore,
    scene_gfx: Option<&ResolvedSceneGraphics>,
    tris: &mut Vec<WorldTri>,
) where
    F: FnMut(f32, f32, f32) -> [f32; 3],
{
    let lighting = scene_gfx.and_then(|g| g.lighting.as_ref());
    let [h_sw, h_se, h_ne, h_nw] = corners;
    let [n_sw, n_se, n_ne, n_nw] = corner_normals;
    match entry {
        TileEntry::Paint {
            sw,
            se,
            ne,
            nw,
            texture,
        } => {
            if *sw == 12345678 {
                return;
            }
            let use_tex = *texture >= 0 && assets.texture(*texture as u32).is_some();
            let (c_sw, c_se, c_ne, c_nw, tex_id) = if use_tex {
                (
                    ground_tex_luminance(*sw),
                    ground_tex_luminance(if *se == 12345678 { *sw } else { *se }),
                    ground_tex_luminance(if *ne == 12345678 { *sw } else { *ne }),
                    ground_tex_luminance(if *nw == 12345678 { *sw } else { *nw }),
                    *texture as i16,
                )
            } else {
                let Some(c_sw) = resolve_ground_color(*sw, *texture, palette, assets, scene_gfx)
                else {
                    return;
                };
                let c_se =
                    resolve_ground_color(*se, *texture, palette, assets, scene_gfx).unwrap_or(c_sw);
                let c_ne =
                    resolve_ground_color(*ne, *texture, palette, assets, scene_gfx).unwrap_or(c_sw);
                let c_nw =
                    resolve_ground_color(*nw, *texture, palette, assets, scene_gfx).unwrap_or(c_sw);
                (c_sw, c_se, c_ne, c_nw, -1i16)
            };

            let v_sw = place_vert(0.0, 0.0, h_sw);
            let v_se = place_vert(128.0, 0.0, h_se);
            let v_ne = place_vert(128.0, 128.0, h_ne);
            let v_nw = place_vert(0.0, 128.0, h_nw);

            let mut t1 = WorldTri {
                v0: v_sw,
                v1: v_se,
                v2: v_ne,
                c0: c_sw,
                c1: c_se,
                c2: c_ne,
                alpha: 0,
                tex_id,
                uv0: [0.0, 0.0],
                uv1: [1.0, 0.0],
                uv2: [1.0, 1.0],
            };
            shade_terrain_tri_verts(&mut t1, n_sw, n_se, n_ne, lighting);
            tris.push(t1);
            let mut t2 = WorldTri {
                v0: v_sw,
                v1: v_ne,
                v2: v_nw,
                c0: c_sw,
                c1: c_ne,
                c2: c_nw,
                alpha: 0,
                tex_id,
                uv0: [0.0, 0.0],
                uv1: [1.0, 1.0],
                uv2: [0.0, 1.0],
            };
            shade_terrain_tri_verts(&mut t2, n_sw, n_ne, n_nw, lighting);
            tris.push(t2);
        }
        TileEntry::Shaped {
            shape,
            rotation,
            faces,
        } => {
            if *shape >= TILE_VERTICES.len() {
                return;
            }
            let rot = *rotation & 3;
            let v_defs = TILE_VERTICES[*shape];
            let mut verts: Vec<[f32; 3]> = Vec::with_capacity(v_defs.len());
            let mut vnorms: Vec<[f32; 3]> = Vec::with_capacity(v_defs.len());
            let mut uvs: Vec<[f32; 2]> = Vec::with_capacity(v_defs.len());
            for &raw_p in v_defs {
                let mut p = raw_p;
                if p <= 8 && (p & 1) == 0 {
                    p = (((p as i32 - 2 * rot as i32 - 1) & 7) + 1) as usize;
                } else if p > 8 && p <= 12 {
                    p = (((p as i32 - 9 - rot as i32) & 3) + 9) as usize;
                } else if p > 12 {
                    p = (((p as i32 - 13 - rot as i32) & 3) + 13) as usize;
                }
                let corner_a = if p <= 8 {
                    (p - 1) / 2
                } else if p <= 12 {
                    p - 9
                } else {
                    p - 13
                };
                let interp = (p <= 8 && (p & 1) == 0) || (p > 8 && p <= 12);
                let corner_b = if interp { (corner_a + 1) & 3 } else { corner_a };
                let h = 0.5 * (corners[corner_a & 3] + corners[corner_b & 3]);
                let vn = if interp {
                    normalize_avg_normal(corner_normals[corner_a & 3], corner_normals[corner_b & 3])
                } else {
                    corner_normals[corner_a & 3]
                };
                let pt = TILE_POINTS[(p - 1) & 15];
                verts.push(place_vert(pt[0], pt[1], h));
                vnorms.push(vn);
                uvs.push([pt[0] / 128.0, pt[1] / 128.0]);
            }

            let f_defs = TILE_FACES[*shape];
            let face_count = f_defs.len() / 4;
            for fi in 0..face_count.min(faces.len()) {
                let (ca, cb, cc, tex) = faces[fi];
                if ca == 12345678 {
                    continue;
                }
                let use_tex = tex >= 0 && assets.texture(tex as u32).is_some();
                let (c0, c1, c2, tex_id) = if use_tex {
                    (
                        ground_tex_luminance(ca),
                        ground_tex_luminance(if cb == 12345678 { ca } else { cb }),
                        ground_tex_luminance(if cc == 12345678 { ca } else { cc }),
                        tex as i16,
                    )
                } else {
                    let Some(c0) = resolve_ground_color(ca, tex, palette, assets, scene_gfx) else {
                        continue;
                    };
                    let c1 =
                        resolve_ground_color(cb, tex, palette, assets, scene_gfx).unwrap_or(c0);
                    let c2 =
                        resolve_ground_color(cc, tex, palette, assets, scene_gfx).unwrap_or(c0);
                    (c0, c1, c2, -1i16)
                };
                let map_idx = |raw: usize| -> usize {
                    if raw < 4 {
                        ((raw as i32 - rot as i32) & 3) as usize
                    } else {
                        raw
                    }
                };
                let i0 = map_idx(f_defs[fi * 4 + 1]);
                let i1 = map_idx(f_defs[fi * 4 + 2]);
                let i2 = map_idx(f_defs[fi * 4 + 3]);
                if i0 < verts.len() && i1 < verts.len() && i2 < verts.len() {
                    let mut tri = WorldTri {
                        v0: verts[i0],
                        v1: verts[i1],
                        v2: verts[i2],
                        c0,
                        c1,
                        c2,
                        alpha: 0,
                        tex_id,
                        uv0: uvs[i0],
                        uv1: uvs[i1],
                        uv2: uvs[i2],
                    };
                    shade_terrain_tri_verts(&mut tri, vnorms[i0], vnorms[i1], vnorms[i2], lighting);
                    tris.push(tri);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::e4d::ActorSample;

    #[test]
    fn sequence_hand_override_maps_hide_and_item_ids() {
        assert_eq!(seq_hand_override(-1), None);
        assert_eq!(seq_hand_override(0xFFFF), None);
        assert_eq!(seq_hand_override(0), Some(0)); // hide held weapon/shield
        assert_eq!(seq_hand_override(512 + 1275), Some(2048 + 1275)); // temporary skilling tool
        assert_eq!(seq_hand_override(123), None);
    }

    #[test]
    fn same_tile_stationary_actor_culling_prefers_player_and_keeps_movers_and_bosses() {
        let mk = |aid: &'static str,
                  is_player: bool,
                  tile: (i32, i32, i32),
                  settled: bool,
                  npc_size: i32,
                  has_action_anim: bool,
                  eye_dist_sq: f32| {
            ActorCandidate {
                aid,
                is_player,
                is_human_player: is_player,
                eff_npc_id: if is_player { -1 } else { 15344 },
                tile,
                settled,
                npc_size,
                has_action_anim,
                eye_dist_sq,
                wx: tile.0 as f32 * 128.0,
                wy: 0.0,
                wz: tile.1 as f32 * 128.0,
                sample: ActorSample {
                    t: 0.0,
                    anim_t: 0.0,
                    pose_t: 0.0,
                    x: tile.0 as f64 + 0.5,
                    y: tile.1 as f64 + 0.5,
                    plane: tile.2,
                    orientation: 0,
                    animation: if has_action_anim { 13584 } else { -1 },
                    frame: 0,
                    pose_animation: 808,
                    npc_id: if is_player { -1 } else { 15344 },
                },
            }
        };

        let candidates = vec![
            mk("player", true, (1908, 3841, 0), true, 1, true, 500.0),
            // Stationary 1x1 crewmate stacked on player's tile -> should be culled
            mk("npc:jenkins", false, (1908, 3841, 0), true, 1, false, 490.0),
            // Moving 1x1 crewmate passing through player's tile -> kept
            mk("npc:virginia", false, (1908, 3841, 0), false, 1, false, 480.0),
            // Large multi-tile boss whose center shares player's tile -> kept
            mk("npc:boss", false, (1908, 3841, 0), true, 3, true, 520.0),
            // Two stationary 1x1 NPCs on another tile: active anim beats idle
            mk("npc:idle_crew", false, (1909, 3839, 0), true, 1, false, 400.0),
            mk("npc:jolly_jim", false, (1909, 3839, 0), true, 1, true, 600.0),
        ];

        let kept: Vec<&str> = select_visible_actor_indices(&candidates)
            .into_iter()
            .map(|i| candidates[i].aid)
            .collect();

        assert!(kept.contains(&"player"));
        assert!(!kept.contains(&"npc:jenkins"), "stationary NPC on player tile must be culled");
        assert!(kept.contains(&"npc:virginia"), "moving NPC should remain visible");
        assert!(kept.contains(&"npc:boss"), "multi-tile boss should never be culled");
        assert!(kept.contains(&"npc:jolly_jim"), "animating NPC should win shared NPC tile");
        assert!(!kept.contains(&"npc:idle_crew"), "idle NPC losing shared NPC tile should be culled");
    }

    #[test]
    fn contour_spec_conforms_sloped_bridge_ramp_without_leaking_adjacent_ceiling() {
        let mut terrain = TerrainData::default();
        // Port Piscarilius bridge ramp tile (1815, 3747) next to non-bridge land tile (1814, 3747)
        // whose physical plane 1 height is -304 (upper floor air height).
        terrain.bridges.insert((1815, 3747));
        terrain.heights.insert((1814, 3747, 1), -304);
        terrain.heights.insert((1814, 3748, 1), -304);
        terrain.heights.insert((1815, 3747, 1), -64);
        terrain.heights.insert((1815, 3748, 1), -64);
        terrain.heights.insert((1816, 3747, 1), -80);
        terrain.heights.insert((1816, 3748, 1), -80);

        let full = ContourSpec {
            terrain: &terrain,
            min_tx: 1815,
            min_ty: 3747,
            max_tx: 1815,
            max_ty: 3747,
            logical_plane: 0,
            under_bridge: false,
            cx_tile: 1815.5,
            cy_tile: 3747.5,
            center_ground: -72.0,
            raise: 2.0,
            contoured_ground: 0,
        };
        // West edge (-64), center (0), east edge (+64) smoothly slope from -66 to -74 to -82.
        assert!((full.vertex_world_y(-64.0, 0.0, 0.0) - (-66.0)).abs() < 0.01);
        assert!((full.vertex_world_y(0.0, 0.0, 0.0) - (-74.0)).abs() < 0.01);
        assert!((full.vertex_world_y(64.0, 0.0, 0.0) - (-82.0)).abs() < 0.01);
        // Tiny float overshoot past the west boundary must NOT sample adjacent tile's -304 height.
        assert!((full.vertex_world_y(-64.1, 0.0, 0.0) - (-66.0)).abs() < 0.2);

        // Opcode 81 height-faded contour (limit = 256): ground vertices follow slope, high vertices stay level.
        let faded = ContourSpec {
            contoured_ground: 256,
            raise: 0.0,
            ..full
        };
        assert!((faded.vertex_world_y(64.0, 0.0, 0.0) - (-80.0)).abs() < 0.01);
        assert!((faded.vertex_world_y(64.0, -128.0, 0.0) - (-76.0 - 128.0)).abs() < 0.01);
        assert!((faded.vertex_world_y(64.0, -256.0, 0.0) - (-72.0 - 256.0)).abs() < 0.01);
    }
}
