use anyhow::Result;
use std::sync::Arc;

use crate::cache::js5::BinReader;
use crate::cache::maya::{decode_maya_skeleton, MayaSkeleton};

fn skip_entity_subop(r: &mut BinReader) -> Result<()> {
    let _index = r.read_u8()?;
    let _sub_id = r.read_u8()?;
    let _text = r.read_string()?;
    Ok(())
}

fn skip_entity_cond_op(r: &mut BinReader) -> Result<()> {
    let _index = r.read_u8()?;
    let _varp = r.read_u16()?;
    let _varb = r.read_u16()?;
    let _min = r.read_i32()?;
    let _max = r.read_i32()?;
    let _text = r.read_string()?;
    Ok(())
}

fn skip_entity_cond_subop(r: &mut BinReader) -> Result<()> {
    let _index = r.read_u8()?;
    let _sub_id = r.read_u16()?;
    let _varp = r.read_u16()?;
    let _varb = r.read_u16()?;
    let _min = r.read_i32()?;
    let _max = r.read_i32()?;
    let _text = r.read_string()?;
    Ok(())
}

#[derive(Debug, Clone)]
pub struct ObjectDef {
    pub id: u32,
    pub name: String,
    pub object_models: Vec<u32>,
    pub object_types: Option<Vec<u8>>,
    pub size_x: i32,
    pub size_y: i32,
    pub contoured_ground: i32,
    pub non_flat_shading: bool,
    pub animation_id: i32,
    pub ambient: i32,
    pub contrast: i32,
    pub recolor_from: Vec<i16>,
    pub recolor_to: Vec<i16>,
    pub retexture_from: Vec<i16>,
    pub retexture_to: Vec<i16>,
    pub full_recolor: i32,
    pub rotated: bool,
    pub scale_x: i32,
    pub scale_height: i32,
    pub scale_y: i32,
    pub offset_x: i32,
    pub offset_height: i32,
    pub offset_y: i32,
    pub raise: i32,
    /// Collision/blocking type (`0` = non-blocking, `1` = ground/decor, `2` = solid wall/object).
    pub interact_type: u8,
    /// OSRS `wallOrDoor` (`1` = interactive door/gate drawn red on minimap, `0` = plain wall drawn white).
    pub wall_or_door: i8,
    pub has_actions: bool,
    /// Index into Index 8 `mapscene` sprite archive (`-1` = none).
    pub map_scene_id: i32,
    /// Index into Index 2 archive 35 `WorldMapElement` / `AreaDef` (`-1` = none).
    pub map_area_id: i32,
}

impl Default for ObjectDef {
    fn default() -> Self {
        Self {
            id: 0,
            name: String::new(),
            object_models: Vec::new(),
            object_types: None,
            size_x: 1,
            size_y: 1,
            contoured_ground: -1,
            non_flat_shading: false,
            animation_id: -1,
            ambient: 0,
            contrast: 0,
            recolor_from: Vec::new(),
            recolor_to: Vec::new(),
            retexture_from: Vec::new(),
            retexture_to: Vec::new(),
            full_recolor: -1,
            rotated: false,
            scale_x: 128,
            scale_height: 128,
            scale_y: 128,
            offset_x: 0,
            offset_height: 0,
            offset_y: 0,
            raise: 0,
            interact_type: 2,
            wall_or_door: -1,
            has_actions: false,
            map_scene_id: -1,
            map_area_id: -1,
        }
    }
}

pub fn decode_object(id: u32, bytes: &[u8]) -> Result<ObjectDef> {
    let mut def = ObjectDef {
        id,
        ..Default::default()
    };
    let mut r = BinReader::new(bytes);
    loop {
        let op = r.read_u8()?;
        if op == 0 {
            break;
        }
        match op {
            1 => {
                let len = r.read_u8()? as usize;
                let mut models = Vec::with_capacity(len);
                let mut types = Vec::with_capacity(len);
                for _ in 0..len {
                    models.push(r.read_u16()? as u32);
                    types.push(r.read_u8()?);
                }
                def.object_models = models;
                def.object_types = Some(types);
            }
            2 => def.name = r.read_string()?,
            5 => {
                let len = r.read_u8()? as usize;
                let mut models = Vec::with_capacity(len);
                for _ in 0..len {
                    models.push(r.read_u16()? as u32);
                }
                def.object_models = models;
                def.object_types = None;
            }
            6 => {
                let len = r.read_u8()? as usize;
                let mut models = Vec::with_capacity(len);
                let mut types = Vec::with_capacity(len);
                for _ in 0..len {
                    models.push(r.read_u32()?);
                    types.push(r.read_u8()?);
                }
                def.object_models = models;
                def.object_types = Some(types);
            }
            7 => {
                let len = r.read_u8()? as usize;
                let mut models = Vec::with_capacity(len);
                for _ in 0..len {
                    models.push(r.read_u32()?);
                }
                def.object_models = models;
                def.object_types = None;
            }
            14 => def.size_x = r.read_u8()? as i32,
            15 => def.size_y = r.read_u8()? as i32,
            17 => def.interact_type = 0,
            18 => {}
            19 => def.wall_or_door = r.read_u8()? as i8,
            21 => def.contoured_ground = 0,
            22 => def.non_flat_shading = true,
            23 => {}
            24 => {
                let a = r.read_u16()? as i32;
                def.animation_id = if a == 0xFFFF { -1 } else { a };
            }
            27 => def.interact_type = 1,
            28 => {
                let _ = r.read_u8()?;
            }
            29 => def.ambient = r.read_i8()? as i32,
            30..=34 => {
                let act = r.read_string()?;
                if !act.is_empty() && !act.eq_ignore_ascii_case("hidden") {
                    def.has_actions = true;
                }
            }
            39 => def.contrast = (r.read_i8()? as i32) * 25,
            40 => {
                let len = r.read_u8()? as usize;
                def.recolor_from.reserve(len);
                def.recolor_to.reserve(len);
                for _ in 0..len {
                    def.recolor_from.push(r.read_i16()?);
                    def.recolor_to.push(r.read_i16()?);
                }
            }
            41 => {
                let len = r.read_u8()? as usize;
                def.retexture_from.reserve(len);
                def.retexture_to.reserve(len);
                for _ in 0..len {
                    def.retexture_from.push(r.read_i16()?);
                    def.retexture_to.push(r.read_i16()?);
                }
            }
            42 => def.full_recolor = r.read_u16()? as i32,
            61 => {
                let _ = r.read_u16()?;
            }
            62 => def.rotated = true,
            64 => {}
            65 => def.scale_x = r.read_u16()? as i32,
            66 => def.scale_height = r.read_u16()? as i32,
            67 => def.scale_y = r.read_u16()? as i32,
            68 => def.map_scene_id = r.read_u16()? as i32,
            69 => {
                let _ = r.read_i8()?;
            }
            70 => def.offset_x = r.read_i16()? as i32,
            71 => def.offset_height = r.read_i16()? as i32,
            72 => def.offset_y = r.read_i16()? as i32,
            73 | 74 => {}
            75 => {
                let _ = r.read_u8()?;
            }
            77 => {
                let _ = r.read_u16()?;
                let _ = r.read_u16()?;
                let len = r.read_u8()? as usize;
                for _ in 0..=len {
                    let _ = r.read_u16()?;
                }
            }
            78 => {
                let _ = r.read_u16()?;
                let _ = r.read_u8()?;
                let _ = r.read_u8()?; // rev220SoundData
            }
            79 => {
                let _ = r.read_u16()?;
                let _ = r.read_u16()?;
                let _ = r.read_u8()?;
                let _ = r.read_u8()?; // rev220SoundData
                let len = r.read_u8()? as usize;
                for _ in 0..len {
                    let _ = r.read_u16()?;
                }
            }
            81 => def.contoured_ground = (r.read_u8()? as i32) * 256,
            82 => def.map_area_id = r.read_u16()? as i32,
            89 | 90 | 94 => {}
            91 => {
                let _ = r.read_u8()?;
            }
            92 => {
                let _ = r.read_u16()?;
                let _ = r.read_u16()?;
                let _ = r.read_u16()?;
                let len = r.read_u8()? as usize;
                for _ in 0..=len {
                    let _ = r.read_u16()?;
                }
            }
            93 => {
                let _ = r.read_u8()?;
                let _ = r.read_u16()?;
                let _ = r.read_u8()?;
                let _ = r.read_u16()?;
            }
            95 => {
                let _ = r.read_u8()?;
            }
            96 => def.raise = r.read_u8()? as i32,
            97 | 98 => {
                let _ = r.read_u16()?;
                let _ = r.read_u16()?;
                if op == 98 {
                    let _ = r.read_u24()?;
                }
                let len = r.read_u8()? as usize;
                for _ in 0..=len {
                    let _ = r.read_u24()?;
                }
            }
            100 => skip_entity_subop(&mut r)?,
            101 => skip_entity_cond_op(&mut r)?,
            102 => skip_entity_cond_subop(&mut r)?,
            249 => r.skip_params()?,
            _ => break, // Stop gracefully on unknown newer opcodes
        }
    }
    if def.wall_or_door == -1 {
        def.wall_or_door = if def.has_actions { 1 } else { 0 };
    }
    Ok(def)
}

/// Decoded OSRS Index 2 archive 35 (`WorldMapElement` / `AreaDefinition`) for circular minimap icons.
#[derive(Debug, Clone)]
pub struct AreaDef {
    pub id: u32,
    pub sprite_id: i32,
    pub name: String,
    pub draw_on_minimap: bool,
}

impl Default for AreaDef {
    fn default() -> Self {
        Self {
            id: 0,
            sprite_id: -1,
            name: String::new(),
            draw_on_minimap: true,
        }
    }
}

pub fn decode_area(id: u32, bytes: &[u8]) -> Result<AreaDef> {
    let mut def = AreaDef {
        id,
        ..Default::default()
    };
    let mut r = BinReader::new(bytes);
    loop {
        let op = r.read_u8()?;
        if op == 0 {
            break;
        }
        match op {
            1 => def.sprite_id = r.read_big_smart2()?,
            2 | 18 | 25 => {
                let _ = r.read_big_smart2()?;
            }
            3 => def.name = r.read_string()?,
            4 | 5 => {
                let _ = r.read_u24()?;
            }
            6 | 8 | 28 | 29 | 30 => {
                let _ = r.read_u8()?;
            }
            7 => {
                let flags = r.read_u8()?;
                if (flags & 1) == 0 {
                    def.draw_on_minimap = false;
                }
            }
            10..=14 | 17 => {
                let _ = r.read_string()?;
            }
            15 => {
                let n = r.read_u8()? as usize;
                r.skip(n * 4)?;
                let _ = r.read_i32()?;
                let m = r.read_u8()? as usize;
                r.skip(m * 4)?;
                r.skip(n)?;
            }
            16 => {}
            19 => {
                let _ = r.read_u16()?;
            }
            21 | 22 => {
                let _ = r.read_i32()?;
            }
            23 => r.skip(3)?,
            24 => r.skip(4)?,
            _ => break,
        }
    }
    Ok(def)
}

#[derive(Debug, Clone)]
pub struct NpcDef {
    pub id: u32,
    pub name: String,
    pub models: Vec<u32>,
    pub size: i32,
    pub standing_anim: i32,
    pub walking_anim: i32,
    pub width_scale: i32,
    pub height_scale: i32,
    pub ambient: i32,
    pub contrast: i32,
    pub recolor_from: Vec<i16>,
    pub recolor_to: Vec<i16>,
    pub retexture_from: Vec<i16>,
    pub retexture_to: Vec<i16>,
    pub full_recolor: i32,
}

impl Default for NpcDef {
    fn default() -> Self {
        Self {
            id: 0,
            name: String::new(),
            models: Vec::new(),
            size: 1,
            standing_anim: -1,
            walking_anim: -1,
            width_scale: 128,
            height_scale: 128,
            ambient: 0,
            contrast: 0,
            recolor_from: Vec::new(),
            recolor_to: Vec::new(),
            retexture_from: Vec::new(),
            retexture_to: Vec::new(),
            full_recolor: -1,
        }
    }
}

pub fn decode_npc(id: u32, bytes: &[u8]) -> Result<NpcDef> {
    let mut def = NpcDef {
        id,
        ..Default::default()
    };
    let mut r = BinReader::new(bytes);
    loop {
        let op = r.read_u8()?;
        if op == 0 {
            break;
        }
        match op {
            1 => {
                let len = r.read_u8()? as usize;
                def.models.clear();
                for _ in 0..len {
                    def.models.push(r.read_u16()? as u32);
                }
            }
            2 => def.name = r.read_string()?,
            12 => def.size = r.read_u8()? as i32,
            13 => def.standing_anim = r.read_u16()? as i32,
            14 => def.walking_anim = r.read_u16()? as i32,
            15 | 16 => {
                let _ = r.read_u16()?;
            }
            17 => {
                def.walking_anim = r.read_u16()? as i32;
                let _ = r.read_u16()?;
                let _ = r.read_u16()?;
                let _ = r.read_u16()?;
            }
            18 => {
                let _ = r.read_u16()?;
            }
            30..=34 => {
                let _ = r.read_string()?;
            }
            40 => {
                let len = r.read_u8()? as usize;
                for _ in 0..len {
                    def.recolor_from.push(r.read_i16()?);
                    def.recolor_to.push(r.read_i16()?);
                }
            }
            41 => {
                let len = r.read_u8()? as usize;
                for _ in 0..len {
                    def.retexture_from.push(r.read_i16()?);
                    def.retexture_to.push(r.read_i16()?);
                }
            }
            42 => def.full_recolor = r.read_u16()? as i32,
            60 => {
                let len = r.read_u8()? as usize;
                r.skip(len * 2)?;
            }
            61 => {
                let len = r.read_u8()? as usize;
                def.models.clear();
                for _ in 0..len {
                    def.models.push(r.read_u32()?);
                }
            }
            62 => {
                let len = r.read_u8()? as usize;
                r.skip(len * 4)?;
            }
            74..=79 | 95 | 103 | 114 | 116 | 124 | 126 | 146 => {
                let _ = r.read_u16()?;
            }
            93 | 99 | 107 | 109 | 111 | 122 | 123 | 129 | 130 | 145 | 147 => {}
            97 => def.width_scale = r.read_u16()? as i32,
            98 => def.height_scale = r.read_u16()? as i32,
            100 => def.ambient = r.read_i8()? as i32,
            101 => def.contrast = r.read_i8()? as i32,
            102 => {
                let bitfield = r.read_u8()?;
                let mut bits = bitfield;
                while bits != 0 {
                    if (bits & 1) != 0 {
                        let _ = r.read_big_smart2()?;
                        let _ = r.read_u16_smart_minus_one()?;
                    }
                    bits >>= 1;
                }
            }
            106 => {
                let _ = r.read_u16()?;
                let _ = r.read_u16()?;
                let len = r.read_u8()? as usize;
                for _ in 0..=len {
                    let _ = r.read_u16()?;
                }
            }
            115 | 117 => {
                r.skip(8)?;
            }
            118 => {
                let _ = r.read_u16()?;
                let _ = r.read_u16()?;
                let _ = r.read_u16()?;
                let len = r.read_u8()? as usize;
                for _ in 0..=len {
                    let _ = r.read_u16()?;
                }
            }
            249 => r.skip_params()?,
            251 => skip_entity_subop(&mut r)?,
            252 => skip_entity_cond_op(&mut r)?,
            253 => skip_entity_cond_subop(&mut r)?,
            _ => break,
        }
    }
    Ok(def)
}

#[derive(Debug, Clone)]
pub struct ItemDef {
    pub id: u32,
    pub name: String,
    pub inventory_model: i32,
    pub zoom2d: i32,
    pub xan2d: i32,
    pub yan2d: i32,
    pub zan2d: i32,
    pub xof2d: i32,
    pub yof2d: i32,
    pub resize_x: i32,
    pub resize_y: i32,
    pub resize_z: i32,
    pub ambient: i32,
    pub contrast: i32,
    pub male_model0: i32,
    pub male_model1: i32,
    pub male_model2: i32,
    pub male_offset: i32,
    pub female_model0: i32,
    pub female_model1: i32,
    pub female_model2: i32,
    pub female_offset: i32,
    pub recolor_from: Vec<i16>,
    pub recolor_to: Vec<i16>,
    pub retexture_from: Vec<i16>,
    pub retexture_to: Vec<i16>,
    pub full_recolor: i32,
}

impl Default for ItemDef {
    fn default() -> Self {
        Self {
            id: 0,
            name: String::new(),
            inventory_model: -1,
            zoom2d: 2000,
            xan2d: 0,
            yan2d: 0,
            zan2d: 0,
            xof2d: 0,
            yof2d: 0,
            resize_x: 128,
            resize_y: 128,
            resize_z: 128,
            ambient: 0,
            contrast: 0,
            male_model0: -1,
            male_model1: -1,
            male_model2: -1,
            male_offset: 0,
            female_model0: -1,
            female_model1: -1,
            female_model2: -1,
            female_offset: 0,
            recolor_from: Vec::new(),
            recolor_to: Vec::new(),
            retexture_from: Vec::new(),
            retexture_to: Vec::new(),
            full_recolor: -1,
        }
    }
}

pub fn decode_item(id: u32, bytes: &[u8]) -> Result<ItemDef> {
    let mut def = ItemDef {
        id,
        ..Default::default()
    };
    let mut r = BinReader::new(bytes);
    loop {
        let op = r.read_u8()?;
        if op == 0 {
            break;
        }
        match op {
            1 => def.inventory_model = r.read_u16()? as i32,
            2 => def.name = r.read_string()?,
            4 => def.zoom2d = r.read_u16()? as i32,
            5 => def.xan2d = r.read_u16()? as i32,
            6 => def.yan2d = r.read_u16()? as i32,
            7 => def.xof2d = r.read_i16()? as i32,
            8 => def.yof2d = r.read_i16()? as i32,
            95 => def.zan2d = r.read_u16()? as i32,
            110 => def.resize_x = r.read_u16()? as i32,
            111 => def.resize_y = r.read_u16()? as i32,
            112 => def.resize_z = r.read_u16()? as i32,
            113 => def.ambient = r.read_i8()? as i32,
            114 => def.contrast = (r.read_i8()? as i32) * 5,
            44 => def.inventory_model = r.read_i32()?,
            75 | 90..=94 | 96..=98 | 139 | 140 | 148 | 149 => {
                let _ = r.read_u16()?;
            }
            3 | 9 | 30..=39 => {
                let _ = r.read_string()?;
            }
            11 | 15 | 16 | 65 | 160 | 251 => {}
            12 | 51..=54 => {
                let _ = r.read_i32()?;
            }
            13 | 14 | 27 | 42 | 115 => {
                let _ = r.read_u8()?;
            }
            23 => {
                def.male_model0 = r.read_u16()? as i32;
                def.male_offset = r.read_u8()? as i32;
            }
            24 => def.male_model1 = r.read_u16()? as i32,
            25 => {
                def.female_model0 = r.read_u16()? as i32;
                def.female_offset = r.read_u8()? as i32;
            }
            26 => def.female_model1 = r.read_u16()? as i32,
            40 => {
                let len = r.read_u8()? as usize;
                for _ in 0..len {
                    def.recolor_from.push(r.read_i16()?);
                    def.recolor_to.push(r.read_i16()?);
                }
            }
            41 => {
                let len = r.read_u8()? as usize;
                for _ in 0..len {
                    def.retexture_from.push(r.read_i16()?);
                    def.retexture_to.push(r.read_i16()?);
                }
            }
            43 => {
                let _op_id = r.read_u8()?;
                loop {
                    let sub = r.read_u8()?;
                    if sub == 0 {
                        break;
                    }
                    let _ = r.read_string()?;
                }
            }
            45 => {
                def.male_model0 = r.read_i32()?;
                def.male_offset = r.read_u8()? as i32;
            }
            46 => def.male_model1 = r.read_i32()?,
            47 => def.male_model2 = r.read_i32()?,
            48 => {
                def.female_model0 = r.read_i32()?;
                def.female_offset = r.read_u8()? as i32;
            }
            49 => def.female_model1 = r.read_i32()?,
            50 => def.female_model2 = r.read_i32()?,
            78 => def.male_model2 = r.read_u16()? as i32,
            79 => def.female_model2 = r.read_u16()? as i32,
            99 => def.full_recolor = r.read_u16()? as i32,
            100..=109 => {
                let _ = r.read_u16()?;
                let _ = r.read_u16()?;
            }
            161 => {
                let len = r.read_u16()? as usize;
                r.skip(len * 2)?;
            }
            200 => skip_entity_subop(&mut r)?,
            201 => skip_entity_cond_op(&mut r)?,
            202 => skip_entity_cond_subop(&mut r)?,
            249 => r.skip_params()?,
            _ => break,
        }
    }
    Ok(def)
}

#[derive(Debug, Clone, Default)]
pub struct KitDef {
    pub id: u32,
    pub body_part_id: i32,
    pub models: Vec<u32>,
    pub recolor_from: Vec<i16>,
    pub recolor_to: Vec<i16>,
    pub retexture_from: Vec<i16>,
    pub retexture_to: Vec<i16>,
}

pub fn decode_kit(id: u32, bytes: &[u8]) -> Result<KitDef> {
    let mut def = KitDef {
        id,
        body_part_id: -1,
        ..Default::default()
    };
    let mut r = BinReader::new(bytes);
    loop {
        let op = r.read_u8()?;
        if op == 0 {
            break;
        }
        match op {
            1 => def.body_part_id = r.read_u8()? as i32,
            2 => {
                let len = r.read_u8()? as usize;
                def.models.clear();
                for _ in 0..len {
                    def.models.push(r.read_u16()? as u32);
                }
            }
            3 => {}
            5 => {
                let len = r.read_u8()? as usize;
                def.models.clear();
                for _ in 0..len {
                    def.models.push(r.read_u32()?);
                }
            }
            40 => {
                let len = r.read_u8()? as usize;
                for _ in 0..len {
                    def.recolor_from.push(r.read_i16()?);
                    def.recolor_to.push(r.read_i16()?);
                }
            }
            41 => {
                let len = r.read_u8()? as usize;
                for _ in 0..len {
                    def.retexture_from.push(r.read_i16()?);
                    def.retexture_to.push(r.read_i16()?);
                }
            }
            60..=69 => {
                let _ = r.read_u16()?;
            }
            70..=79 => {
                let _ = r.read_u32()?;
            }
            _ => break,
        }
    }
    Ok(def)
}

#[derive(Debug, Clone, Default)]
pub struct SequenceDef {
    pub id: u32,
    pub frame_ids: Vec<u32>,
    pub frame_lengths: Vec<u16>,
    pub frame_step: i32,
    pub anim_maya_id: i32,
    pub anim_maya_start: u16,
    pub anim_maya_end: u16,
    pub left_hand_item: i32,
    pub right_hand_item: i32,
}

pub fn decode_sequence(id: u32, bytes: &[u8]) -> Result<SequenceDef> {
    let mut def = SequenceDef {
        id,
        frame_step: -1,
        anim_maya_id: -1,
        left_hand_item: -1,
        right_hand_item: -1,
        ..Default::default()
    };
    let mut r = BinReader::new(bytes);
    loop {
        let op = r.read_u8()?;
        if op == 0 {
            break;
        }
        match op {
            1 => {
                let len = r.read_u16()? as usize;
                def.frame_lengths.reserve(len);
                for _ in 0..len {
                    def.frame_lengths.push(r.read_u16()?);
                }
                let mut lows = Vec::with_capacity(len);
                for _ in 0..len {
                    lows.push(r.read_u16()? as u32);
                }
                def.frame_ids.reserve(len);
                for low in lows {
                    let hi = r.read_u16()? as u32;
                    def.frame_ids.push(low + (hi << 16));
                }
            }
            2 => {
                def.frame_step = r.read_u16()? as i32;
            }
            3 => {
                let len = r.read_u8()? as usize;
                r.skip(len)?;
            }
            4 | 19 => {}
            5 | 8 | 9 | 10 | 11 | 16 => {
                let _ = r.read_u8()?;
            }
            6 => def.left_hand_item = r.read_u16()? as i32,
            7 => def.right_hand_item = r.read_u16()? as i32,
            12 => {
                let len = r.read_u8()? as usize;
                r.skip(len * 4)?;
            }
            13 => def.anim_maya_id = r.read_i32()?,
            14 => {
                // rev226 frameSounds: count(u16), then per entry: frame(u16) + id(u16) + weight(u8) + loops(u8) + loc(u8) + retain(u8)
                let len = r.read_u16()? as usize;
                r.skip(len * 8)?;
            }
            15 => {
                def.anim_maya_start = r.read_u16()?;
                def.anim_maya_end = r.read_u16()?;
            }
            17 => {
                let len = r.read_u8()? as usize;
                r.skip(len)?;
            }
            18 => {
                let _ = r.read_string()?;
            }
            _ => break,
        }
    }
    Ok(def)
}

#[derive(Debug, Clone)]
pub struct SpotAnimDef {
    pub id: u32,
    pub model_id: i32,
    pub animation_id: i32,
    pub resize_x: i32,
    pub resize_y: i32,
    pub rotation: i32,
    pub ambient: i32,
    pub contrast: i32,
    pub recolor_from: Vec<i16>,
    pub recolor_to: Vec<i16>,
    pub retexture_from: Vec<i16>,
    pub retexture_to: Vec<i16>,
    pub full_recolor: i32,
}

impl Default for SpotAnimDef {
    fn default() -> Self {
        Self {
            id: 0,
            model_id: -1,
            animation_id: -1,
            resize_x: 128,
            resize_y: 128,
            rotation: 0,
            ambient: 0,
            contrast: 0,
            recolor_from: Vec::new(),
            recolor_to: Vec::new(),
            retexture_from: Vec::new(),
            retexture_to: Vec::new(),
            full_recolor: -1,
        }
    }
}

pub fn decode_spotanim(id: u32, bytes: &[u8]) -> Result<SpotAnimDef> {
    let mut def = SpotAnimDef {
        id,
        ..Default::default()
    };
    let mut r = BinReader::new(bytes);
    loop {
        let op = r.read_u8()?;
        if op == 0 {
            break;
        }
        match op {
            1 => def.model_id = r.read_u16()? as i32,
            2 => def.animation_id = r.read_u16()? as i32,
            3 => def.model_id = r.read_i32()?,
            4 => def.resize_x = r.read_u16()? as i32,
            5 => def.resize_y = r.read_u16()? as i32,
            6 => def.rotation = r.read_u16()? as i32,
            7 => def.ambient = r.read_u8()? as i32,
            8 => def.contrast = r.read_u8()? as i32,
            9 => {
                let _ = r.read_string()?;
            }
            10 => {}
            40 => {
                let len = r.read_u8()? as usize;
                for _ in 0..len {
                    def.recolor_from.push(r.read_i16()?);
                    def.recolor_to.push(r.read_i16()?);
                }
            }
            41 => {
                let len = r.read_u8()? as usize;
                for _ in 0..len {
                    def.retexture_from.push(r.read_i16()?);
                    def.retexture_to.push(r.read_i16()?);
                }
            }
            42 => def.full_recolor = r.read_u16()? as i32,
            _ => break,
        }
    }
    Ok(def)
}

#[derive(Debug, Clone)]
pub struct TextureDef {
    pub id: u32,
    pub average_hsl: u16,
    pub sprite_id: u16,
    pub low_detail: bool,
    /// 1=down (-v), 2=left (-u), 3=up (+v), 4=right (+u), 0=static
    pub anim_direction: u8,
    /// Texels per 20ms game cycle on a 128x128 texture.
    pub anim_speed: u8,
}

pub fn decode_texture(id: u32, bytes: &[u8]) -> Result<TextureDef> {
    let mut r = BinReader::new(bytes);
    // rev233+ format from TextureLoader.java
    let sprite_id = r.read_u16()?;
    let average_hsl = r.read_u16()?;
    let low_detail = r.read_u8().map(|b| b == 1).unwrap_or(false);
    let anim_direction = r.read_u8().unwrap_or(0);
    let anim_speed = r.read_u8().unwrap_or(0);
    Ok(TextureDef {
        id,
        average_hsl,
        sprite_id,
        low_detail,
        anim_direction,
        anim_speed,
    })
}

#[derive(Debug, Clone)]
pub struct FramemapDef {
    pub id: u32,
    pub types: Vec<u8>,
    pub frame_maps: Vec<Vec<u8>>,
    pub animaya_skeleton: Option<MayaSkeleton>,
}

pub fn decode_framemap(id: u32, bytes: &[u8]) -> Result<FramemapDef> {
    let mut r = BinReader::new(bytes);
    let len = r.read_u8()? as usize;
    let mut types = Vec::with_capacity(len);
    for _ in 0..len {
        types.push(r.read_u8()?);
    }
    let mut lens = Vec::with_capacity(len);
    for _ in 0..len {
        lens.push(r.read_u8()? as usize);
    }
    let mut frame_maps = Vec::with_capacity(len);
    for n in lens {
        let mut g = Vec::with_capacity(n);
        for _ in 0..n {
            g.push(r.read_u8()?);
        }
        frame_maps.push(g);
    }
    let animaya_skeleton = if r.remaining() >= 2 {
        let bones_count = r.read_u16()? as usize;
        if bones_count > 0 {
            decode_maya_skeleton(&mut r, bones_count).ok()
        } else {
            None
        }
    } else {
        None
    };
    Ok(FramemapDef {
        id,
        types,
        frame_maps,
        animaya_skeleton,
    })
}

#[derive(Debug, Clone)]
pub struct FrameDef {
    pub id: u32,
    pub framemap: Arc<FramemapDef>,
    pub index_frame_ids: Vec<usize>,
    pub tx: Vec<i32>,
    pub ty: Vec<i32>,
    pub tz: Vec<i32>,
}

pub fn decode_frame(id: u32, framemap: Arc<FramemapDef>, bytes: &[u8]) -> Result<FrameDef> {
    let mut head = BinReader::new(bytes);
    let mut data = BinReader::new(bytes);
    let _fm_archive = head.read_u16()?;
    let length = head.read_u8()? as usize;
    data.skip(3 + length)?;

    let mut index_frame_ids = Vec::with_capacity(length);
    let mut tx = Vec::with_capacity(length);
    let mut ty = Vec::with_capacity(length);
    let mut tz = Vec::with_capacity(length);

    let mut last_i: isize = -1;
    for i in 0..length {
        let flags = head.read_u8()?;
        if flags == 0 {
            continue;
        }
        if i < framemap.types.len() && framemap.types[i] != 0 {
            let mut back = i as isize - 1;
            while back > last_i {
                if framemap.types[back as usize] == 0 {
                    index_frame_ids.push(back as usize);
                    tx.push(0);
                    ty.push(0);
                    tz.push(0);
                    break;
                }
                back -= 1;
            }
        }
        let default_v = if i < framemap.types.len() && framemap.types[i] == 3 {
            128
        } else {
            0
        };
        let x = if (flags & 1) != 0 { data.read_short_smart()? } else { default_v };
        let y = if (flags & 2) != 0 { data.read_short_smart()? } else { default_v };
        let z = if (flags & 4) != 0 { data.read_short_smart()? } else { default_v };
        index_frame_ids.push(i);
        tx.push(x);
        ty.push(y);
        tz.push(z);
        last_i = i as isize;
    }

    Ok(FrameDef {
        id,
        framemap,
        index_frame_ids,
        tx,
        ty,
        tz,
    })
}

/// Exact Jagex 16-bit HSL -> 24-bit RGB palette matching `JagexColor.createPalette`.
pub fn build_hsl_palette(brightness: f64) -> Vec<[u8; 3]> {
    const HUE_OFFSET: f64 = 0.5 / 64.0;
    const SAT_OFFSET: f64 = 0.5 / 8.0;
    let mut pal = vec![[0u8; 3]; 65536];
    for (hsl, slot) in pal.iter_mut().enumerate() {
        let hue = ((hsl >> 10) & 63) as f64 / 64.0 + HUE_OFFSET;
        let sat = ((hsl >> 7) & 7) as f64 / 8.0 + SAT_OFFSET;
        let lum = (hsl & 127) as f64 / 128.0;

        let chroma = (1.0 - (2.0 * lum - 1.0).abs()) * sat;
        let x = chroma * (1.0 - ((hue * 6.0) % 2.0 - 1.0).abs());
        let m = lum - chroma * 0.5;
        let (mut r, mut g, mut b) = (m, m, m);
        match (hue * 6.0) as i32 {
            0 => {
                r += chroma;
                g += x;
            }
            1 => {
                g += chroma;
                r += x;
            }
            2 => {
                g += chroma;
                b += x;
            }
            3 => {
                b += chroma;
                g += x;
            }
            4 => {
                b += chroma;
                r += x;
            }
            _ => {
                r += chroma;
                b += x;
            }
        }
        let r = (r.clamp(0.0, 1.0).powf(brightness) * 255.0).round() as u8;
        let g = (g.clamp(0.0, 1.0).powf(brightness) * 255.0).round() as u8;
        let b = (b.clamp(0.0, 1.0).powf(brightness) * 255.0).round() as u8;
        *slot = [r, g, b];
    }
    pal
}

/// Exact player body color replacement tables from `gg.embertide.runelite.viewer.BodyColors`.
pub const BODY_COLOURS_1_SOURCE: [i16; 5] = [6798, 8741, 25238, 4626, 4550];
pub const BODY_COLOURS_1_DEST: [&[i16]; 5] = [
    &[
        6798, 107, 10283, 16, 4797, 7744, 5799, 4634, -31839, 22433, 2983, -11343, 8, 5281, 10438,
        3650, -27322, -21845, 200, 571, 908, 21830, 28946, -15701, -14010, -22122, 937, 8130,
        -13422, 30385,
    ],
    &[
        8741, 12, -1506, -22374, 7735, 8404, 1701, -27106, 24094, 10153, -8915, 4783, 1341, 16578,
        -30533, 25239, 8, 5281, 10438, 3650, -27322, -21845, 200, 571, 908, 21830, 28946, -15701,
        -14010,
    ],
    &[
        25238, 8742, 12, -1506, -22374, 7735, 8404, 1701, -27106, 24094, 10153, -8915, 4783, 1341,
        16578, -30533, 8, 5281, 10438, 3650, -27322, -21845, 200, 571, 908, 21830, 28946, -15701,
        -14010,
    ],
    &[4626, 11146, 6439, 12, 4758, 10270],
    &[
        4550, 4537, 5681, 5673, 5790, 6806, 8076, 4574, 17050, 0, 127, -31821, -17991, 916,
    ],
];
pub const BODY_COLOURS_2_SOURCE: [i16; 5] = [-10304, 9104, -1, -1, -1];
pub const BODY_COLOURS_2_DEST: [&[i16]; 5] = [
    &[
        6554, 115, 10304, 28, 5702, 7756, 5681, 4510, -31835, 22437, 2859, -11339, 16, 5157, 10446,
        3658, -27314, -21965, 472, 580, 784, 21966, 28950, -15697, -14002, -22116, 945, 8144,
        -13414, 30389,
    ],
    &[
        9104, 10275, 7595, 3610, 7975, 8526, 918, -26734, 24466, 10145, -6882, 5027, 1457, 16565,
        -30545, 25486, 24, 5392, 10429, 3673, -27335, -21957, 192, 687, 412, 21821, 28835, -15460,
        -14019,
    ],
    &[],
    &[],
    &[],
];

/// Decoded OSRS Index 8 sprite frame (`SpriteDefinition`).
#[derive(Debug, Clone)]
pub struct SpriteFrame {
    pub offset_x: usize,
    pub offset_y: usize,
    pub width: usize,
    pub height: usize,
    pub max_width: usize,
    pub max_height: usize,
    /// Row-major RGBA pixels (`width * height`).
    pub rgba: Vec<[u8; 4]>,
}

/// Decode an OSRS Index 8 sprite archive (1 or more frames, matching RuneLite `SpriteLoader`
/// with proper `FLAG_ALPHA` handling so semi-transparent alpha edges are preserved).
pub fn decode_sprites(bytes: &[u8]) -> Result<Vec<SpriteFrame>> {
    use anyhow::bail;
    if bytes.len() < 7 {
        bail!("sprite archive too short ({} bytes)", bytes.len());
    }
    let len = bytes.len();
    let sprite_count = u16::from_be_bytes([bytes[len - 2], bytes[len - 1]]) as usize;
    if sprite_count == 0 {
        return Ok(Vec::new());
    }
    let meta_size = 7 + sprite_count * 8;
    if meta_size > len {
        bail!("sprite metadata exceeds buffer ({} > {})", meta_size, len);
    }

    let mut r = BinReader::new(&bytes[len - meta_size..]);
    let max_width = r.read_u16()? as usize;
    let max_height = r.read_u16()? as usize;
    let palette_len = r.read_u8()? as usize + 1;

    let mut offsets_x = vec![0usize; sprite_count];
    let mut offsets_y = vec![0usize; sprite_count];
    let mut widths = vec![0usize; sprite_count];
    let mut heights = vec![0usize; sprite_count];

    for v in &mut offsets_x {
        *v = r.read_u16()? as usize;
    }
    for v in &mut offsets_y {
        *v = r.read_u16()? as usize;
    }
    for v in &mut widths {
        *v = r.read_u16()? as usize;
    }
    for v in &mut heights {
        *v = r.read_u16()? as usize;
    }

    let pal_bytes = (palette_len - 1) * 3;
    if meta_size + pal_bytes > len {
        bail!("sprite palette exceeds buffer");
    }
    let mut pr = BinReader::new(&bytes[len - meta_size - pal_bytes..len - meta_size]);
    let mut palette = vec![[0u8; 3]; palette_len];
    for slot in palette.iter_mut().skip(1) {
        let rgb = pr.read_u24()?;
        let rgb = if rgb == 0 { 1 } else { rgb };
        *slot = [
            ((rgb >> 16) & 0xFF) as u8,
            ((rgb >> 8) & 0xFF) as u8,
            (rgb & 0xFF) as u8,
        ];
    }

    let mut dr = BinReader::new(bytes);
    let mut frames = Vec::with_capacity(sprite_count);
    for i in 0..sprite_count {
        let w = widths[i];
        let h = heights[i];
        let Some(dim) = w.checked_mul(h) else {
            bail!("sprite dimensions {}x{} overflow", w, h);
        };
        if dim > 4096 * 4096 {
            bail!("sprite dimensions {}x{} exceed safety limit", w, h);
        }
        let flags = dr.read_u8()?;
        let vertical = (flags & 0b01) != 0;
        let has_alpha = (flags & 0b10) != 0;
        let needed_bytes = if has_alpha {
            dim.saturating_mul(2)
        } else {
            dim
        };
        if dr.remaining() < needed_bytes {
            bail!(
                "sprite frame {} ({}x{}) truncated: need {} bytes, have {}",
                i,
                w,
                h,
                needed_bytes,
                dr.remaining()
            );
        }

        let mut indices = vec![0u8; dim];
        if !vertical {
            for px in &mut indices {
                *px = dr.read_u8()?;
            }
        } else {
            for x in 0..w {
                for y in 0..h {
                    indices[y * w + x] = dr.read_u8()?;
                }
            }
        }

        let mut alphas = vec![0u8; dim];
        if has_alpha {
            if !vertical {
                for a in &mut alphas {
                    *a = dr.read_u8()?;
                }
            } else {
                for x in 0..w {
                    for y in 0..h {
                        alphas[y * w + x] = dr.read_u8()?;
                    }
                }
            }
        } else {
            for j in 0..dim {
                if indices[j] != 0 {
                    alphas[j] = 0xFF;
                }
            }
        }

        let mut rgba = Vec::with_capacity(dim);
        for j in 0..dim {
            let idx = indices[j] as usize;
            let [cr, cg, cb] = if idx < palette.len() {
                palette[idx]
            } else {
                [0, 0, 0]
            };
            let a = if idx == 0 && !has_alpha { 0 } else { alphas[j] };
            rgba.push([cr, cg, cb, a]);
        }

        frames.push(SpriteFrame {
            offset_x: offsets_x[i],
            offset_y: offsets_y[i],
            width: w,
            height: h,
            max_width,
            max_height,
            rgba,
        });
    }

    Ok(frames)
}

/// Decoded OSRS Index 2 Group 32 hitsplat definition (`HitSplatDefinition`).
#[derive(Debug, Clone)]
pub struct HitSplatDef {
    pub id: u32,
    pub font_id: i32,
    pub text_color: [u8; 3],
    pub left_sprite: i32,
    pub left_sprite2: i32,
    pub background_sprite: i32,
    pub right_sprite: i32,
    pub scroll_to_x: i32,
    pub scroll_to_y: i32,
    pub string_format: String,
    pub display_cycles: u16,
    pub use_damage: i32,
    pub text_offset_y: i32,
    pub fade_start_cycle: i32,
    /// Varbit/varp transform table (opcodes 17 & 18); index 0 is the default visual variant.
    pub multihitsplats: Vec<i32>,
    /// Fallback transform ID from opcode 18.
    pub default_transform: i32,
}

impl Default for HitSplatDef {
    fn default() -> Self {
        Self {
            id: 0,
            font_id: -1,
            text_color: [255, 255, 255],
            left_sprite: -1,
            left_sprite2: -1,
            background_sprite: -1,
            right_sprite: -1,
            scroll_to_x: 0,
            scroll_to_y: 0,
            string_format: String::new(),
            display_cycles: 70,
            use_damage: -1,
            text_offset_y: 0,
            fade_start_cycle: -1,
            multihitsplats: Vec::new(),
            default_transform: -1,
        }
    }
}

pub fn decode_hitsplat(id: u32, bytes: &[u8]) -> Result<HitSplatDef> {
    let mut def = HitSplatDef {
        id,
        ..Default::default()
    };
    let mut r = BinReader::new(bytes);
    loop {
        let op = r.read_u8()?;
        if op == 0 {
            break;
        }
        match op {
            1 => def.font_id = r.read_big_smart2()?,
            2 => {
                let rgb = r.read_u24()?;
                def.text_color = [
                    ((rgb >> 16) & 0xFF) as u8,
                    ((rgb >> 8) & 0xFF) as u8,
                    (rgb & 0xFF) as u8,
                ];
            }
            3 => def.left_sprite = r.read_big_smart2()?,
            4 => def.left_sprite2 = r.read_big_smart2()?,
            5 => def.background_sprite = r.read_big_smart2()?,
            6 => def.right_sprite = r.read_big_smart2()?,
            7 => def.scroll_to_x = r.read_i16()? as i32,
            8 => def.string_format = r.read_string2()?,
            9 => def.display_cycles = r.read_u16()?,
            10 => def.scroll_to_y = r.read_i16()? as i32,
            11 => def.fade_start_cycle = 0,
            12 => def.use_damage = r.read_u8()? as i32,
            13 => def.text_offset_y = r.read_i16()? as i32,
            14 => def.fade_start_cycle = r.read_u16()? as i32,
            17 | 18 => {
                let _varbit = r.read_u16()?;
                let _varp = r.read_u16()?;
                if op == 18 {
                    let raw = r.read_u16()?;
                    def.default_transform = if raw == 0xFFFF { -1 } else { raw as i32 };
                }
                let len = r.read_u8()? as usize;
                let mut transforms = Vec::with_capacity(len + 1);
                for _ in 0..=len {
                    let raw = r.read_u16()?;
                    transforms.push(if raw == 0xFFFF { -1 } else { raw as i32 });
                }
                def.multihitsplats = transforms;
            }
            _ => break,
        }
    }
    Ok(def)
}

/// Decoded OSRS bitmap font (Index 8 glyph sprites + optional Index 13 character advances).
#[derive(Debug, Clone)]
pub struct OsrsFont {
    pub glyphs: Vec<SpriteFrame>,
    pub advances: [u8; 256],
    pub ascent: u8,
}

impl OsrsFont {
    pub fn from_parts(glyphs: Vec<SpriteFrame>, metrics: Option<&[u8]>) -> Self {
        let mut advances = [0u8; 256];
        let mut ascent = 10u8;
        if let Some(m) = metrics {
            if m.len() >= 257 {
                advances.copy_from_slice(&m[..256]);
                ascent = m[256];
            } else if m.len() == 256 {
                advances.copy_from_slice(m);
            }
        }
        // Fill any zero advances from glyph widths so characters always remain spaced cleanly.
        for (i, g) in glyphs.iter().enumerate().take(256) {
            if advances[i] == 0 {
                if i == b' ' as usize {
                    advances[i] = 3;
                } else if g.width > 0 {
                    advances[i] = (g.offset_x + g.width + 1).min(255) as u8;
                }
            }
        }
        Self {
            glyphs,
            advances,
            ascent,
        }
    }

    pub fn string_width(&self, s: &str) -> i32 {
        let mut w = 0i32;
        for b in s.bytes() {
            w += self.advances[b as usize] as i32;
        }
        w
    }
}
