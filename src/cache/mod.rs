pub mod defs;
pub mod js5;
pub mod maya;
pub mod model;
pub mod openrs2;

use anyhow::Result;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use crate::cache::defs::{
    decode_frame, decode_framemap, decode_hitsplat, decode_item, decode_kit, decode_npc,
    decode_object, decode_sequence, decode_spotanim, decode_sprites, decode_texture, FrameDef,
    FramemapDef, HitSplatDef, ItemDef, KitDef, NpcDef, ObjectDef, OsrsFont, SequenceDef,
    SpotAnimDef, SpriteFrame, TextureDef,
};
use crate::cache::maya::{decode_maya_anim, MayaAnimDef};
use crate::cache::model::{decode_model, ModelData};
use crate::cache::openrs2::OpenRs2Cache;

/// Pre-baked 128x128 OSRS surface texture ready for fast tiled software rasterization.
#[derive(Debug, Clone)]
pub struct TexturePixels {
    /// 128x128 RGBA pixels (gamma-adjusted to match OSRS `brightness = 0.75`).
    /// `alpha == 0` marks cutout transparent texels.
    pub pixels: Vec<[u8; 4]>,
    /// 1=down (-v), 2=left (-u), 3=up (+v), 4=right (+u), 0=static.
    pub anim_direction: u8,
    /// Scroll speed in texels per 20ms OSRS client cycle.
    pub anim_speed: u8,
}

impl TexturePixels {
    /// Compute `(du, dv)` texture UV scroll offset at timestamp `t` seconds.
    #[inline]
    pub fn anim_uv_offset(&self, t: f64) -> (f32, f32) {
        if self.anim_direction == 0 || self.anim_speed == 0 {
            return (0.0, 0.0);
        }
        // OSRS client advances texture pixels by `anim_speed` per 20ms tick (50 Hz) on 128px tile.
        let d = ((t * 50.0 * self.anim_speed as f64) / 128.0).fract() as f32;
        match self.anim_direction {
            1 => (0.0, -d),
            2 => (-d, 0.0),
            3 => (0.0, d),
            4 => (d, 0.0),
            _ => (0.0, 0.0),
        }
    }
}

/// High-level decoded OSRS asset repository backed by `OpenRs2Cache`.
pub struct AssetStore {
    pub raw: OpenRs2Cache,
    objects: Mutex<HashMap<u32, Option<Arc<ObjectDef>>>>,
    npcs: Mutex<HashMap<u32, Option<Arc<NpcDef>>>>,
    items: Mutex<HashMap<u32, Option<Arc<ItemDef>>>>,
    kits: Mutex<HashMap<u32, Option<Arc<KitDef>>>>,
    sequences: Mutex<HashMap<u32, Option<Arc<SequenceDef>>>>,
    spotanims: Mutex<HashMap<u32, Option<Arc<SpotAnimDef>>>>,
    textures: Mutex<HashMap<u32, Option<Arc<TextureDef>>>>,
    texture_pixels: Mutex<HashMap<u32, Option<Arc<TexturePixels>>>>,
    hitsplats: Mutex<HashMap<u32, Option<Arc<HitSplatDef>>>>,
    sprites: Mutex<HashMap<u32, Option<Arc<Vec<SpriteFrame>>>>>,
    fonts: Mutex<HashMap<u32, Option<Arc<OsrsFont>>>>,
    sounds_pcm: Mutex<HashMap<u32, Option<Arc<Vec<f32>>>>>,
    models: Mutex<HashMap<u32, Option<Arc<ModelData>>>>,
    framemaps: Mutex<HashMap<u32, Option<Arc<FramemapDef>>>>,
    frames: Mutex<HashMap<u32, Option<Arc<FrameDef>>>>,
    maya_anims: Mutex<HashMap<u32, Option<Arc<MayaAnimDef>>>>,
    /// Index 5 per-region decoded `tileSettings` (`16384` bytes = `4 * 64 * 64`: `0x02` bridge, `0x04` roof, `0x08` link-below).
    map_flags: Mutex<HashMap<u32, Option<Arc<Vec<u8>>>>>,
}

impl AssetStore {
    pub fn new(raw: OpenRs2Cache) -> Self {
        Self {
            raw,
            objects: Mutex::new(HashMap::new()),
            npcs: Mutex::new(HashMap::new()),
            items: Mutex::new(HashMap::new()),
            kits: Mutex::new(HashMap::new()),
            sequences: Mutex::new(HashMap::new()),
            spotanims: Mutex::new(HashMap::new()),
            textures: Mutex::new(HashMap::new()),
            texture_pixels: Mutex::new(HashMap::new()),
            hitsplats: Mutex::new(HashMap::new()),
            sprites: Mutex::new(HashMap::new()),
            fonts: Mutex::new(HashMap::new()),
            sounds_pcm: Mutex::new(HashMap::new()),
            models: Mutex::new(HashMap::new()),
            framemaps: Mutex::new(HashMap::new()),
            frames: Mutex::new(HashMap::new()),
            maya_anims: Mutex::new(HashMap::new()),
            map_flags: Mutex::new(HashMap::new()),
        }
    }

    /// Prefetch all config groups + reference tables needed before scene assembly.
    pub fn warm_configs(&self) -> Result<()> {
        let to_fetch = [
            (255u8, 0u32),
            (255, 1),
            (255, 2),
            (255, 9),
            (2, 3),  // kits
            (2, 6),  // objects
            (2, 9),  // npcs
            (2, 10), // items
            (2, 12), // sequences
            (2, 13), // spotanims
            (2, 32), // hitsplats
            (9, 0),  // textures
        ];
        self.raw.prefetch_groups(&to_fetch);
        // Trigger parallel unpack of config groups into memory
        use rayon::prelude::*;
        let groups: [(u8, u32); 8] = [
            (2, 3),
            (2, 6),
            (2, 9),
            (2, 10),
            (2, 12),
            (2, 13),
            (2, 32),
            (9, 0),
        ];
        groups.par_iter().for_each(|&(idx, grp)| {
            let _ = self.raw.get_group_files(idx, grp);
        });
        Ok(())
    }

    pub fn object(&self, id: u32) -> Option<Arc<ObjectDef>> {
        if let Some(v) = self.objects.lock().unwrap().get(&id) {
            return v.clone();
        }
        let decoded = self
            .raw
            .get_file(2, 6, id)
            .ok()
            .flatten()
            .and_then(|b| decode_object(id, &b).ok())
            .map(Arc::new);
        self.objects.lock().unwrap().insert(id, decoded.clone());
        decoded
    }

    pub fn npc(&self, id: u32) -> Option<Arc<NpcDef>> {
        if let Some(v) = self.npcs.lock().unwrap().get(&id) {
            return v.clone();
        }
        let decoded = self
            .raw
            .get_file(2, 9, id)
            .ok()
            .flatten()
            .and_then(|b| decode_npc(id, &b).ok())
            .map(Arc::new);
        self.npcs.lock().unwrap().insert(id, decoded.clone());
        decoded
    }

    pub fn item(&self, id: u32) -> Option<Arc<ItemDef>> {
        if let Some(v) = self.items.lock().unwrap().get(&id) {
            return v.clone();
        }
        let decoded = self
            .raw
            .get_file(2, 10, id)
            .ok()
            .flatten()
            .and_then(|b| decode_item(id, &b).ok())
            .map(Arc::new);
        self.items.lock().unwrap().insert(id, decoded.clone());
        decoded
    }

    pub fn kit(&self, id: u32) -> Option<Arc<KitDef>> {
        if let Some(v) = self.kits.lock().unwrap().get(&id) {
            return v.clone();
        }
        let decoded = self
            .raw
            .get_file(2, 3, id)
            .ok()
            .flatten()
            .and_then(|b| decode_kit(id, &b).ok())
            .map(Arc::new);
        self.kits.lock().unwrap().insert(id, decoded.clone());
        decoded
    }

    pub fn sequence(&self, id: u32) -> Option<Arc<SequenceDef>> {
        if let Some(v) = self.sequences.lock().unwrap().get(&id) {
            return v.clone();
        }
        let decoded = self
            .raw
            .get_file(2, 12, id)
            .ok()
            .flatten()
            .and_then(|b| decode_sequence(id, &b).ok())
            .map(Arc::new);
        self.sequences.lock().unwrap().insert(id, decoded.clone());
        decoded
    }

    pub fn spotanim(&self, id: u32) -> Option<Arc<SpotAnimDef>> {
        if let Some(v) = self.spotanims.lock().unwrap().get(&id) {
            return v.clone();
        }
        let decoded = self
            .raw
            .get_file(2, 13, id)
            .ok()
            .flatten()
            .and_then(|b| decode_spotanim(id, &b).ok())
            .map(Arc::new);
        self.spotanims.lock().unwrap().insert(id, decoded.clone());
        decoded
    }

    pub fn texture(&self, id: u32) -> Option<Arc<TextureDef>> {
        if let Some(v) = self.textures.lock().unwrap().get(&id) {
            return v.clone();
        }
        let decoded = self
            .raw
            .get_file(9, 0, id)
            .ok()
            .flatten()
            .and_then(|b| decode_texture(id, &b).ok())
            .map(Arc::new);
        self.textures.lock().unwrap().insert(id, decoded.clone());
        decoded
    }

    /// Look up a `HitSplatDef` by ID, automatically resolving `multihitsplats` (opcodes 17/18)
    /// to their default visual definition (e.g., `DAMAGE_ME=16 -> 28`, `BLOCK_ME=12 -> 26`, `MAX_ME=43 -> 48`).
    pub fn hitsplat(&self, id: u32) -> Option<Arc<HitSplatDef>> {
        self.hitsplat_inner(id, 0)
    }

    fn hitsplat_inner(&self, id: u32, depth: u8) -> Option<Arc<HitSplatDef>> {
        if let Some(v) = self.hitsplats.lock().unwrap().get(&id) {
            return v.clone();
        }
        let raw_def = self
            .raw
            .get_file(2, 32, id)
            .ok()
            .flatten()
            .and_then(|b| decode_hitsplat(id, &b).ok());

        let resolved = match raw_def {
            Some(def) => {
                let has_sprites = def.background_sprite >= 0
                    || def.left_sprite >= 0
                    || def.left_sprite2 >= 0
                    || def.right_sprite >= 0;
                if !has_sprites && depth < 3 {
                    let next_id = def
                        .multihitsplats
                        .first()
                        .copied()
                        .filter(|&x| x >= 0)
                        .or_else(|| (def.default_transform >= 0).then_some(def.default_transform));
                    if let Some(target_id) = next_id {
                        if target_id as u32 != id {
                            self.hitsplat_inner(target_id as u32, depth + 1)
                                .or_else(|| Some(Arc::new(def)))
                        } else {
                            Some(Arc::new(def))
                        }
                    } else {
                        Some(Arc::new(def))
                    }
                } else {
                    Some(Arc::new(def))
                }
            }
            None => None,
        };

        self.hitsplats.lock().unwrap().insert(id, resolved.clone());
        resolved
    }

    /// Decode an OSRS Index 8 sprite archive (1 or more frames).
    pub fn sprites(&self, group_id: u32) -> Option<Arc<Vec<SpriteFrame>>> {
        if let Some(v) = self.sprites.lock().unwrap().get(&group_id) {
            return v.clone();
        }
        let decoded = self
            .raw
            .get_group_decompressed(8, group_id)
            .ok()
            .and_then(|b| decode_sprites(&b).ok())
            .map(Arc::new);
        self.sprites.lock().unwrap().insert(group_id, decoded.clone());
        decoded
    }

    /// Decode an OSRS bitmap font (Index 8 glyph sprites + optional Index 13 advance table).
    pub fn font(&self, font_id: u32) -> Option<Arc<OsrsFont>> {
        if let Some(v) = self.fonts.lock().unwrap().get(&font_id) {
            return v.clone();
        }
        let glyphs = self.sprites(font_id)?;
        let metrics = self.raw.get_group_decompressed(13, font_id).ok();
        let font = Arc::new(OsrsFont::from_parts((*glyphs).clone(), metrics.as_deref()));
        self.fonts
            .lock()
            .unwrap()
            .insert(font_id, Some(Arc::clone(&font)));
        Some(font)
    }

    /// Decode and synthesize an OSRS Index 4 sound effect into cached 22,050 Hz mono PCM.
    pub fn sound_pcm(&self, sound_id: u32) -> Option<Arc<Vec<f32>>> {
        if let Some(v) = self.sounds_pcm.lock().unwrap().get(&sound_id) {
            return v.clone();
        }
        let decoded = self
            .raw
            .get_group_decompressed(4, sound_id)
            .ok()
            .and_then(|b| crate::audio::SoundEffect::decode(&b).ok())
            .map(|se| Arc::new(se.synthesize_pcm()));
        self.sounds_pcm
            .lock()
            .unwrap()
            .insert(sound_id, decoded.clone());
        decoded
    }

    pub fn model(&self, id: u32) -> Option<Arc<ModelData>> {
        if let Some(v) = self.models.lock().unwrap().get(&id) {
            return v.clone();
        }
        let decoded = self
            .raw
            .get_group_decompressed(7, id)
            .ok()
            .and_then(|b| decode_model(id, &b).ok())
            .map(Arc::new);
        self.models.lock().unwrap().insert(id, decoded.clone());
        decoded
    }

    pub fn framemap(&self, id: u32) -> Option<Arc<FramemapDef>> {
        if let Some(v) = self.framemaps.lock().unwrap().get(&id) {
            return v.clone();
        }
        let decoded = self
            .raw
            .get_group_decompressed(1, id)
            .ok()
            .and_then(|b| decode_framemap(id, &b).ok())
            .map(Arc::new);
        self.framemaps.lock().unwrap().insert(id, decoded.clone());
        decoded
    }

    /// Fetch a classic animation frame by packed `frame_id = (group << 16) | file`.
    pub fn frame(&self, packed_frame_id: u32) -> Option<Arc<FrameDef>> {
        if let Some(v) = self.frames.lock().unwrap().get(&packed_frame_id) {
            return v.clone();
        }
        let group = packed_frame_id >> 16;
        let file = packed_frame_id & 0xFFFF;
        let decoded = self
            .raw
            .get_file(0, group, file)
            .ok()
            .flatten()
            .and_then(|bytes| {
                if bytes.len() < 2 {
                    return None;
                }
                let fm_id = u16::from_be_bytes([bytes[0], bytes[1]]) as u32;
                let fm = self.framemap(fm_id)?;
                decode_frame(packed_frame_id, fm, &bytes).ok()
            })
            .map(Arc::new);
        self.frames
            .lock()
            .unwrap()
            .insert(packed_frame_id, decoded.clone());
        decoded
    }

    /// Fetch and decode an OSRS Maya skeletal animation by `SequenceDef.anim_maya_id`.
    /// Tries Index 22 (`KEYFRAMES`, rev 229+) first, then falls back to Index 0 for older caches.
    pub fn maya_anim(&self, anim_maya_id: u32) -> Option<Arc<MayaAnimDef>> {
        if let Some(v) = self.maya_anims.lock().unwrap().get(&anim_maya_id) {
            return v.clone();
        }
        let group = anim_maya_id >> 16;
        let file = anim_maya_id & 0xFFFF;
        let bytes = self
            .raw
            .get_file(22, group, file)
            .ok()
            .flatten()
            .or_else(|| self.raw.get_file(22, group, 0).ok().flatten())
            .or_else(|| self.raw.get_group_decompressed(22, group).ok())
            .or_else(|| self.raw.get_file(0, group, file).ok().flatten())
            .or_else(|| self.raw.get_file(0, group, 0).ok().flatten());
        let decoded = bytes
            .and_then(|b| decode_maya_anim(anim_maya_id, &b, |fm_id| self.framemap(fm_id)).ok())
            .map(Arc::new);
        self.maya_anims
            .lock()
            .unwrap()
            .insert(anim_maya_id, decoded.clone());
        decoded
    }

    /// Decode an OSRS Index 9 texture into a gamma-adjusted 128x128 RGBA tile (backed by Index 8 sprite).
    pub fn texture_pixels(&self, tex_id: u32) -> Option<Arc<TexturePixels>> {
        if let Some(v) = self.texture_pixels.lock().unwrap().get(&tex_id) {
            return v.clone();
        }
        let decoded = self.texture(tex_id).and_then(|def| {
            let frames = self.sprites(def.sprite_id as u32)?;
            let sp = frames.first()?;
            if sp.width == 0 || sp.height == 0 {
                return None;
            }
            let mut pixels = vec![[0u8; 4]; 128 * 128];
            let gamma = |c: u8| -> u8 {
                if c == 0 {
                    0
                } else {
                    ((c as f64 / 255.0).powf(0.75) * 255.0).clamp(0.0, 255.0) as u8
                }
            };
            let cw = sp.max_width.max(sp.width);
            let ch = sp.max_height.max(sp.height);
            for y in 0..128usize {
                let cy = (y * ch) / 128;
                let sy = cy as i32 - sp.offset_y as i32;
                if sy < 0 || sy >= sp.height as i32 {
                    continue;
                }
                let src_row = (sy as usize) * sp.width;
                let dst_row = y * 128;
                for x in 0..128usize {
                    let cx = (x * cw) / 128;
                    let sx = cx as i32 - sp.offset_x as i32;
                    if sx < 0 || sx >= sp.width as i32 {
                        continue;
                    }
                    let [r, g, b, a] = sp.rgba[src_row + sx as usize];
                    if a == 0 {
                        continue;
                    }
                    pixels[dst_row + x] = [gamma(r), gamma(g), gamma(b), a];
                }
            }
            Some(Arc::new(TexturePixels {
                pixels,
                anim_direction: def.anim_direction,
                anim_speed: def.anim_speed,
            }))
        });
        self.texture_pixels
            .lock()
            .unwrap()
            .insert(tex_id, decoded.clone());
        decoded
    }

    /// Fetch and decode OSRS Index 5 map terrain `tileSettings` flags (`4 * 64 * 64` bytes) for
    /// `region_id = ((rx << 8) | ry)`. Bit `0x02` = bridge, `0x04` = roof, `0x08` = link-below (`KEEP`).
    pub fn map_region_flags(&self, region_id: u32) -> Option<Arc<Vec<u8>>> {
        if let Some(v) = self.map_flags.lock().unwrap().get(&region_id) {
            return v.clone();
        }
        let raw_bytes = self.raw.get_reference_table(5).ok().and_then(|table| {
            if table.groups.contains_key(&region_id) {
                self.raw.get_file(5, region_id, 0).ok().flatten()
            } else {
                // Fallback for pre-rev229 named Index 5 caches (`m{rx}_{ry}`).
                let rx = region_id >> 8;
                let ry = region_id & 0xFF;
                let hash = crate::cache::js5::js5_name_hash(&format!("m{}_{}", rx, ry));
                let gid = *table.names.get(&hash)?;
                self.raw.get_group_decompressed(5, gid).ok()
            }
        });
        let decoded = raw_bytes
            .as_deref()
            .and_then(decode_map_terrain_flags)
            .map(Arc::new);
        self.map_flags
            .lock()
            .unwrap()
            .insert(region_id, decoded.clone());
        decoded
    }

    /// Look up OSRS Index 5 `tileSettings` bitmask at world `(wx, wy)` on physical plane `phys_plane`.
    pub fn map_tile_flags(&self, wx: i32, wy: i32, phys_plane: i32) -> u8 {
        if wx < 0 || wy < 0 || !(0..=3).contains(&phys_plane) {
            return 0;
        }
        let region_id = (((wx >> 6) as u32) << 8) | ((wy >> 6) as u32);
        let Some(flags) = self.map_region_flags(region_id) else {
            return 0;
        };
        let idx = ((phys_plane as usize) << 12)
            | (((wx & 63) as usize) << 6)
            | ((wy & 63) as usize);
        flags.get(idx).copied().unwrap_or(0)
    }

    /// Evict heavy decoded geometry, animation, sprite, texture, and PCM audio caches from RAM after a
    /// render finishes so long-running desktop processes stay near ~80 MiB idle RAM even after
    /// visiting many different zones/raids. Small config definitions and Index 2/9 archives
    /// remain warm in RAM so the next render skips the ~1.1s OpenRS2 config unpack.
    pub fn trim_heavy_caches(&self) -> usize {
        let mut evicted = 0usize;
        {
            let mut m = self.models.lock().unwrap();
            evicted += m.len();
            m.clear();
            m.shrink_to_fit();
        }
        {
            let mut f = self.frames.lock().unwrap();
            evicted += f.len();
            f.clear();
            f.shrink_to_fit();
        }
        {
            let mut fm = self.framemaps.lock().unwrap();
            evicted += fm.len();
            fm.clear();
            fm.shrink_to_fit();
        }
        {
            let mut ma = self.maya_anims.lock().unwrap();
            evicted += ma.len();
            ma.clear();
            ma.shrink_to_fit();
        }
        {
            let mut s = self.sprites.lock().unwrap();
            evicted += s.len();
            s.clear();
            s.shrink_to_fit();
        }
        {
            let mut tp = self.texture_pixels.lock().unwrap();
            evicted += tp.len();
            tp.clear();
            tp.shrink_to_fit();
        }
        {
            let mut p = self.sounds_pcm.lock().unwrap();
            evicted += p.len();
            p.clear();
            p.shrink_to_fit();
        }
        {
            let mut mf = self.map_flags.lock().unwrap();
            evicted += mf.len();
            mf.clear();
            mf.shrink_to_fit();
        }
        evicted += self.raw.trim_heavy_ram_caches();
        evicted
    }
}

/// Decode per-tile OSRS `tileSettings` flags (`4 * 64 * 64` bytes) from an unencrypted Index 5 terrain file.
/// Supports both rev 229+ 16-bit opcodes (`data.len() >= 32768`) and legacy 8-bit opcodes.
pub fn decode_map_terrain_flags(data: &[u8]) -> Option<Vec<u8>> {
    const TOTAL_TILES: usize = 4 * 64 * 64;
    if data.len() < TOTAL_TILES || data.len() > 512 * 1024 {
        return None;
    }
    let use_u16 = data.len() >= TOTAL_TILES * 2;
    let mut flags = vec![0u8; TOTAL_TILES];
    let mut p = 0usize;
    for slot in &mut flags {
        loop {
            let code = if use_u16 {
                if p + 2 > data.len() {
                    return None;
                }
                let v = u16::from_be_bytes([data[p], data[p + 1]]);
                p += 2;
                v
            } else {
                if p >= data.len() {
                    return None;
                }
                let v = data[p] as u16;
                p += 1;
                v
            };
            if code == 0 {
                break;
            }
            if code == 1 {
                if p >= data.len() {
                    return None;
                }
                p += 1;
                break;
            }
            if code <= 49 {
                let skip = if use_u16 { 2 } else { 1 };
                if p + skip > data.len() {
                    return None;
                }
                p += skip;
            } else if code <= 81 {
                *slot = (code - 49) as u8;
            }
        }
    }
    Some(flags)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_map_terrain_flags_parses_u16_roof_bridge_and_link_below() {
        // Construct a minimal rev 229+ u16 terrain buffer for all 4*64*64 tiles.
        let mut buf = Vec::with_capacity(16384 * 2 + 16);
        let roof_tile = (1usize << 12) | (10 << 6) | 20;
        let keep_tile = (2usize << 12) | (5 << 6) | 6;
        for tile in 0..16384usize {
            if tile == roof_tile {
                // code 49 + (0x02 | 0x04) = 55 (bridge + roof)
                buf.extend_from_slice(&55u16.to_be_bytes());
                buf.extend_from_slice(&0u16.to_be_bytes());
            } else if tile == keep_tile {
                // overlay code 3 (u16 overlay id) + flag code 49 + 0x08 = 57 + height code 1
                buf.extend_from_slice(&3u16.to_be_bytes());
                buf.extend_from_slice(&123u16.to_be_bytes());
                buf.extend_from_slice(&57u16.to_be_bytes());
                buf.extend_from_slice(&1u16.to_be_bytes());
                buf.push(16u8);
            } else {
                buf.extend_from_slice(&0u16.to_be_bytes());
            }
        }
        let flags = decode_map_terrain_flags(&buf).expect("valid terrain buffer");
        assert_eq!(flags[roof_tile], 0x06);
        assert_eq!(flags[keep_tile], 0x08);
        assert_eq!(flags[0], 0);
        // Truncated buffer rejected safely
        assert!(decode_map_terrain_flags(&buf[..buf.len() - 1]).is_none());
    }
}
