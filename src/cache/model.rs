use anyhow::{bail, Result};
use std::sync::OnceLock;

use crate::cache::defs::{
    FrameDef, BODY_COLOURS_1_DEST, BODY_COLOURS_1_SOURCE, BODY_COLOURS_2_DEST,
    BODY_COLOURS_2_SOURCE,
};
use crate::cache::js5::BinReader;
use crate::cache::maya::{Mat4, MayaAnimDef};

static SINE_COS: OnceLock<([i32; 2048], [i32; 2048])> = OnceLock::new();

pub fn trig_tables() -> &'static ([i32; 2048], [i32; 2048]) {
    SINE_COS.get_or_init(|| {
        let mut s = [0i32; 2048];
        let mut c = [0i32; 2048];
        let unit = std::f64::consts::PI / 1024.0;
        for i in 0..2048 {
            let a = (i as f64) * unit;
            s[i] = (65536.0 * a.sin()) as i32;
            c[i] = (65536.0 * a.cos()) as i32;
        }
        (s, c)
    })
}

/// Decoded OSRS unlit model geometry (equivalent to RuneLite `ModelDefinition` / `ModelData`).
#[derive(Debug, Clone, Default)]
pub struct ModelData {
    pub id: u32,
    pub vx: Vec<i32>,
    pub vy: Vec<i32>,
    pub vz: Vec<i32>,
    pub f1: Vec<usize>,
    pub f2: Vec<usize>,
    pub f3: Vec<usize>,
    pub face_colors: Vec<i16>,
    pub face_render_types: Option<Vec<i8>>,
    pub face_transparencies: Option<Vec<u8>>,
    pub priority: u8,
    pub face_priorities: Option<Vec<u8>>,
    pub face_textures: Option<Vec<i16>>,
    /// Per-face index into `tex_tri_*` (`-1` = default per-face UV).
    pub texture_coords: Option<Vec<i8>>,
    /// Planar texture-mapping anchor vertex indices `(P, M, N)` where P=(0,0), M=(1,0), N=(0,1).
    pub tex_tri_a: Vec<u16>,
    pub tex_tri_b: Vec<u16>,
    pub tex_tri_c: Vec<u16>,
    pub packed_vertex_groups: Option<Vec<u8>>,
    /// Per-face animation skin group (`tgroups` / `faceSkins`), used by `tt == 5` face alpha animation.
    pub packed_face_groups: Option<Vec<u8>>,
    /// Per-vertex Maya skeletal bone indices (`animayaGroups`).
    pub animaya_groups: Option<Vec<Vec<u8>>>,
    /// Per-vertex Maya skeletal bone weights (`0..=255`, `animayaScales`).
    pub animaya_scales: Option<Vec<Vec<u8>>>,
}

/// A pre-lit mesh ready for world placement and rasterization.
#[derive(Debug, Clone)]
pub struct LitModel {
    pub vx: Vec<f32>,
    pub vy: Vec<f32>,
    pub vz: Vec<f32>,
    /// Pre-normalized smooth per-vertex normals in model space (used for smooth 117 HD shading).
    pub vn: Vec<[f32; 3]>,
    pub faces: Vec<LitFace>,
    /// Origin-centered bounding sphere radius (invariant under arbitrary 3D rotation).
    pub radius: f32,
    /// Minimum face render priority across visible (`alpha < 255`) faces.
    pub min_priority: u8,
    /// Maximum face render priority across visible (`alpha < 255`) faces.
    pub max_priority: u8,
}

fn compute_lit_model_bounds(vx: &[f32], vy: &[f32], vz: &[f32], faces: &[LitFace]) -> (f32, u8, u8) {
    let mut max_r2 = 0.0f32;
    for ((&x, &y), &z) in vx.iter().zip(vy.iter()).zip(vz.iter()) {
        max_r2 = max_r2.max(x * x + y * y + z * z);
    }
    let mut min_prio = 11u8;
    let mut max_prio = 0u8;
    let mut any_vis = false;
    for f in faces {
        if f.alpha < 255 {
            min_prio = min_prio.min(f.priority);
            max_prio = max_prio.max(f.priority);
            any_vis = true;
        }
    }
    if !any_vis {
        min_prio = 0;
    }
    (max_r2.sqrt(), min_prio, max_prio)
}

#[derive(Debug, Clone, Copy)]
pub struct LitFace {
    pub i1: usize,
    pub i2: usize,
    pub i3: usize,
    pub c1: [u8; 3],
    pub c2: [u8; 3],
    pub c3: [u8; 3],
    /// 0 = opaque, 255 = fully transparent (OSRS convention).
    pub alpha: u8,
    /// OSRS face render priority (`0..=11`, used for layered model ordering like cape emblems).
    pub priority: u8,
    /// OSRS Index 9 texture ID (`-1` = untextured Gouraud face).
    pub tex_id: i16,
    /// Per-vertex UV coordinates when `tex_id >= 0`.
    pub uv1: [f32; 2],
    pub uv2: [f32; 2],
    pub uv3: [f32; 2],
    /// True when the OSRS face render type requests flat per-face shading (`rtype == 1` or shadow face).
    pub flat: bool,
}

impl ModelData {
    pub fn merge(parts: &[&ModelData]) -> Self {
        let total_v: usize = parts.iter().map(|p| p.vx.len()).sum();
        let total_f: usize = parts.iter().map(|p| p.f1.len()).sum();
        let total_tc: usize = parts.iter().map(|p| p.tex_tri_a.len()).sum();
        let has_types = parts.iter().any(|p| p.face_render_types.is_some());
        let has_alpha = parts.iter().any(|p| p.face_transparencies.is_some());
        let first_prio = parts.first().map(|p| p.priority).unwrap_or(0);
        let has_prio = parts
            .iter()
            .any(|p| p.face_priorities.is_some() || p.priority != first_prio);
        let has_tex = parts.iter().any(|p| p.face_textures.is_some());
        let has_tex_coords = parts.iter().any(|p| p.texture_coords.is_some());
        let has_vgroups = parts.iter().any(|p| p.packed_vertex_groups.is_some());
        let has_fgroups = parts.iter().any(|p| p.packed_face_groups.is_some());
        let has_maya = parts.iter().any(|p| p.animaya_groups.is_some());

        let mut out = ModelData {
            id: 0,
            vx: Vec::with_capacity(total_v),
            vy: Vec::with_capacity(total_v),
            vz: Vec::with_capacity(total_v),
            f1: Vec::with_capacity(total_f),
            f2: Vec::with_capacity(total_f),
            f3: Vec::with_capacity(total_f),
            face_colors: Vec::with_capacity(total_f),
            face_render_types: if has_types { Some(Vec::with_capacity(total_f)) } else { None },
            face_transparencies: if has_alpha { Some(Vec::with_capacity(total_f)) } else { None },
            priority: if has_prio { 255 } else { first_prio },
            face_priorities: if has_prio { Some(Vec::with_capacity(total_f)) } else { None },
            face_textures: if has_tex { Some(Vec::with_capacity(total_f)) } else { None },
            texture_coords: if has_tex_coords {
                Some(Vec::with_capacity(total_f))
            } else {
                None
            },
            tex_tri_a: Vec::with_capacity(total_tc),
            tex_tri_b: Vec::with_capacity(total_tc),
            tex_tri_c: Vec::with_capacity(total_tc),
            packed_vertex_groups: if has_vgroups { Some(Vec::with_capacity(total_v)) } else { None },
            packed_face_groups: if has_fgroups { Some(Vec::with_capacity(total_f)) } else { None },
            animaya_groups: if has_maya { Some(Vec::with_capacity(total_v)) } else { None },
            animaya_scales: if has_maya { Some(Vec::with_capacity(total_v)) } else { None },
        };

        for p in parts {
            let base = out.vx.len();
            let base_tc = out.tex_tri_a.len();
            out.vx.extend_from_slice(&p.vx);
            out.vy.extend_from_slice(&p.vy);
            out.vz.extend_from_slice(&p.vz);

            for i in 0..p.f1.len() {
                out.f1.push(p.f1[i] + base);
                out.f2.push(p.f2[i] + base);
                out.f3.push(p.f3[i] + base);
            }
            for i in 0..p.tex_tri_a.len() {
                out.tex_tri_a.push((p.tex_tri_a[i] as usize + base).min(u16::MAX as usize) as u16);
                out.tex_tri_b.push((p.tex_tri_b[i] as usize + base).min(u16::MAX as usize) as u16);
                out.tex_tri_c.push((p.tex_tri_c[i] as usize + base).min(u16::MAX as usize) as u16);
            }
            out.face_colors.extend_from_slice(&p.face_colors);

            if let Some(ref mut dst) = out.face_render_types {
                if let Some(ref src) = p.face_render_types {
                    dst.extend_from_slice(src);
                } else {
                    dst.resize(dst.len() + p.f1.len(), 0);
                }
            }
            if let Some(ref mut dst) = out.face_transparencies {
                if let Some(ref src) = p.face_transparencies {
                    dst.extend_from_slice(src);
                } else {
                    dst.resize(dst.len() + p.f1.len(), 0);
                }
            }
            if let Some(ref mut dst) = out.face_priorities {
                if let Some(ref src) = p.face_priorities {
                    dst.extend_from_slice(src);
                } else {
                    dst.resize(dst.len() + p.f1.len(), p.priority);
                }
            }
            if let Some(ref mut dst) = out.face_textures {
                if let Some(ref src) = p.face_textures {
                    dst.extend_from_slice(src);
                } else {
                    dst.resize(dst.len() + p.f1.len(), -1);
                }
            }
            if let Some(ref mut dst) = out.texture_coords {
                if let Some(ref src) = p.texture_coords {
                    for &tc in src {
                        if tc >= 0 {
                            let remapped = base_tc + tc as usize;
                            dst.push(if remapped <= i8::MAX as usize {
                                remapped as i8
                            } else {
                                -1
                            });
                        } else {
                            dst.push(-1);
                        }
                    }
                } else {
                    dst.resize(dst.len() + p.f1.len(), -1);
                }
            }
            if let Some(ref mut dst) = out.packed_vertex_groups {
                if let Some(ref src) = p.packed_vertex_groups {
                    dst.extend_from_slice(src);
                } else {
                    dst.resize(dst.len() + p.vx.len(), 0);
                }
            }
            if let Some(ref mut dst) = out.packed_face_groups {
                if let Some(ref src) = p.packed_face_groups {
                    dst.extend_from_slice(src);
                } else {
                    dst.resize(dst.len() + p.f1.len(), 0);
                }
            }
            if let Some(ref mut dst) = out.animaya_groups {
                if let Some(ref src) = p.animaya_groups {
                    dst.extend(src.iter().cloned());
                } else {
                    dst.resize_with(dst.len() + p.vx.len(), Vec::new);
                }
            }
            if let Some(ref mut dst) = out.animaya_scales {
                if let Some(ref src) = p.animaya_scales {
                    dst.extend(src.iter().cloned());
                } else {
                    dst.resize_with(dst.len() + p.vx.len(), Vec::new);
                }
            }
        }
        out
    }

    pub fn recolor(&mut self, from: i16, to: i16) {
        for c in &mut self.face_colors {
            if *c == from {
                *c = to;
            }
        }
    }

    pub fn retexture(&mut self, from: i16, to: i16) {
        if let Some(ref mut tex) = self.face_textures {
            for t in tex {
                if *t == from {
                    *t = to;
                }
            }
        }
    }

    pub fn paint(
        &mut self,
        recolor_from: &[i16],
        recolor_to: &[i16],
        retexture_from: &[i16],
        retexture_to: &[i16],
        full_recolor: i32,
    ) {
        if full_recolor >= 0 {
            let v = full_recolor as i16;
            self.face_colors.fill(v);
        }
        for (&f, &t) in recolor_from.iter().zip(recolor_to.iter()) {
            self.recolor(f, t);
        }
        for (&f, &t) in retexture_from.iter().zip(retexture_to.iter()) {
            self.retexture(f, t);
        }
    }

    pub fn apply_body_colors(&mut self, colors: &[i32]) {
        for (slot, &idx) in colors.iter().take(5).enumerate() {
            if idx < 0 {
                continue;
            }
            let u = idx as usize;
            if u < BODY_COLOURS_1_DEST[slot].len() {
                self.recolor(BODY_COLOURS_1_SOURCE[slot], BODY_COLOURS_1_DEST[slot][u]);
            }
            if u < BODY_COLOURS_2_DEST[slot].len() {
                self.recolor(BODY_COLOURS_2_SOURCE[slot], BODY_COLOURS_2_DEST[slot][u]);
            }
        }
    }

    pub fn scale(&mut self, sx: i32, sy: i32, sz: i32) {
        if sx == 128 && sy == 128 && sz == 128 {
            return;
        }
        for i in 0..self.vx.len() {
            self.vx[i] = self.vx[i] * sx / 128;
            self.vy[i] = self.vy[i] * sy / 128;
            self.vz[i] = self.vz[i] * sz / 128;
        }
    }

    pub fn translate(&mut self, dx: i32, dy: i32, dz: i32) {
        if dx == 0 && dy == 0 && dz == 0 {
            return;
        }
        for i in 0..self.vx.len() {
            self.vx[i] += dx;
            self.vy[i] += dy;
            self.vz[i] += dz;
        }
    }

    pub fn mirror_z(&mut self) {
        for z in &mut self.vz {
            *z = -*z;
        }
        for i in 0..self.f1.len() {
            std::mem::swap(&mut self.f1[i], &mut self.f3[i]);
        }
    }

    /// Rotate Y CCW by `steps * 90` degrees matching `ModelDefinition.rotate1/2/3`.
    pub fn rotate_y_90_ccw(&mut self, steps: i32) {
        match steps & 3 {
            1 => {
                for i in 0..self.vx.len() {
                    let x = self.vx[i];
                    self.vx[i] = self.vz[i];
                    self.vz[i] = -x;
                }
            }
            2 => {
                for i in 0..self.vx.len() {
                    self.vx[i] = -self.vx[i];
                    self.vz[i] = -self.vz[i];
                }
            }
            3 => {
                for i in 0..self.vx.len() {
                    let z = self.vz[i];
                    self.vz[i] = self.vx[i];
                    self.vx[i] = -z;
                }
            }
            _ => {}
        }
    }

    /// Apply a classic OSRS `FrameDef` animation transform directly to vertex coordinates and face alphas.
    pub fn apply_frame(&mut self, frame: &FrameDef) {
        if self.packed_vertex_groups.is_none() && self.packed_face_groups.is_none() {
            return;
        }
        let mut groups: Vec<Vec<usize>> = Vec::new();
        if let Some(ref packed) = self.packed_vertex_groups {
            for (vi, &g) in packed.iter().enumerate() {
                let gi = g as usize;
                if gi >= groups.len() {
                    groups.resize_with(gi + 1, Vec::new);
                }
                groups[gi].push(vi);
            }
        }

        let has_alpha_op = frame
            .index_frame_ids
            .iter()
            .any(|&idx| frame.framemap.types.get(idx).copied() == Some(5));
        let face_groups: Option<Vec<Vec<usize>>> = if has_alpha_op {
            self.packed_face_groups.as_ref().map(|packed| {
                let mut fg: Vec<Vec<usize>> = Vec::new();
                for (fi, &g) in packed.iter().enumerate() {
                    let gi = g as usize;
                    if gi >= fg.len() {
                        fg.resize_with(gi + 1, Vec::new);
                    }
                    fg[gi].push(fi);
                }
                fg
            })
        } else {
            None
        };

        let (sine, cosine) = trig_tables();
        let (mut ox, mut oy, mut oz) = (0i32, 0i32, 0i32);

        for idx in 0..frame.index_frame_ids.len() {
            let fm_idx = frame.index_frame_ids[idx];
            if fm_idx >= frame.framemap.types.len() {
                continue;
            }
            let ttype = frame.framemap.types[fm_idx];
            let fm = &frame.framemap.frame_maps[fm_idx];
            let dx = frame.tx[idx];
            let dy = frame.ty[idx];
            let dz = frame.tz[idx];

            match ttype {
                0 => {
                    let mut count = 0i32;
                    ox = 0;
                    oy = 0;
                    oz = 0;
                    for &g in fm {
                        if let Some(verts) = groups.get(g as usize) {
                            for &vi in verts {
                                ox += self.vx[vi];
                                oy += self.vy[vi];
                                oz += self.vz[vi];
                                count += 1;
                            }
                        }
                    }
                    if count > 0 {
                        ox = dx + ox / count;
                        oy = dy + oy / count;
                        oz = dz + oz / count;
                    } else {
                        ox = dx;
                        oy = dy;
                        oz = dz;
                    }
                }
                1 => {
                    for &g in fm {
                        if let Some(verts) = groups.get(g as usize) {
                            for &vi in verts {
                                self.vx[vi] += dx;
                                self.vy[vi] += dy;
                                self.vz[vi] += dz;
                            }
                        }
                    }
                }
                2 => {
                    let rx = ((dx & 255) * 8) as usize;
                    let ry = ((dy & 255) * 8) as usize;
                    let rz = ((dz & 255) * 8) as usize;
                    for &g in fm {
                        if let Some(verts) = groups.get(g as usize) {
                            for &vi in verts {
                                let mut x = self.vx[vi] - ox;
                                let mut y = self.vy[vi] - oy;
                                let mut z = self.vz[vi] - oz;
                                if rz != 0 {
                                    let s = sine[rz];
                                    let c = cosine[rz];
                                    let nx = (s * y + c * x) >> 16;
                                    y = (c * y - s * x) >> 16;
                                    x = nx;
                                }
                                if rx != 0 {
                                    let s = sine[rx];
                                    let c = cosine[rx];
                                    let ny = (c * y - s * z) >> 16;
                                    z = (s * y + c * z) >> 16;
                                    y = ny;
                                }
                                if ry != 0 {
                                    let s = sine[ry];
                                    let c = cosine[ry];
                                    let nx = (s * z + c * x) >> 16;
                                    z = (c * z - s * x) >> 16;
                                    x = nx;
                                }
                                self.vx[vi] = x + ox;
                                self.vy[vi] = y + oy;
                                self.vz[vi] = z + oz;
                            }
                        }
                    }
                }
                3 => {
                    for &g in fm {
                        if let Some(verts) = groups.get(g as usize) {
                            for &vi in verts {
                                self.vx[vi] = ox + dx * (self.vx[vi] - ox) / 128;
                                self.vy[vi] = oy + dy * (self.vy[vi] - oy) / 128;
                                self.vz[vi] = oz + dz * (self.vz[vi] - oz) / 128;
                            }
                        }
                    }
                }
                5 => {
                    if let Some(ref fgroups) = face_groups {
                        let alphas = self
                            .face_transparencies
                            .get_or_insert_with(|| vec![0u8; self.f1.len()]);
                        for &g in fm {
                            if let Some(faces) = fgroups.get(g as usize) {
                                for &fi in faces {
                                    if fi < alphas.len() {
                                        alphas[fi] = (alphas[fi] as i32 + dx * 8).clamp(0, 255) as u8;
                                    }
                                }
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }

    /// Light in static bind pose (matching OSRS `ModelData.toModel()`), then apply classic or Maya
    /// animation (`vx/vy/vz` + `tt == 5` face alpha), scaling, and 90-degree Y rotation.
    /// Lighting before animation preserves unscaled bind-pose normals/shading and prevents animated
    /// `alpha == 254` from aliasing the static `-2` black-shadow sentinel.
    #[allow(clippy::too_many_arguments)]
    pub fn light_animated<F>(
        &self,
        ambient: i32,
        contrast: i32,
        lx: i32,
        ly: i32,
        lz: i32,
        palette: &[[u8; 3]],
        texture_hsl: F,
        frame: Option<&FrameDef>,
        maya: Option<(&MayaAnimDef, i32)>,
        scale: (i32, i32, i32),
        rotate_y_steps: i32,
    ) -> LitModel
    where
        F: FnMut(i16) -> u16,
    {
        let (mut lit, orig_faces) =
            self.light_with_face_map(ambient, contrast, lx, ly, lz, palette, texture_hsl);
        let needs_anim = frame.is_some()
            || maya.is_some()
            || scale != (128, 128, 128)
            || (rotate_y_steps & 3) != 0;
        if !needs_anim {
            return lit;
        }

        let mut anim = self.clone();
        if let Some(f) = frame {
            anim.apply_frame(f);
        } else if let Some((m, mf)) = maya {
            anim.apply_maya_frame(m, mf);
        }
        anim.scale(scale.0, scale.1, scale.2);
        if (rotate_y_steps & 3) != 0 {
            anim.rotate_y_90_ccw(rotate_y_steps);
        }

        lit.vx = anim.vx.iter().map(|&v| v as f32).collect();
        lit.vy = anim.vy.iter().map(|&v| v as f32).collect();
        lit.vz = anim.vz.iter().map(|&v| v as f32).collect();

        if let Some(ref anim_alphas) = anim.face_transparencies {
            let static_alphas = self.face_transparencies.as_deref();
            let mut kept = Vec::with_capacity(lit.faces.len());
            for (mut face, orig_i) in lit.faces.into_iter().zip(orig_faces) {
                let was_static_shadow = static_alphas
                    .and_then(|s| s.get(orig_i).copied())
                    .unwrap_or(0)
                    == 254;
                if !was_static_shadow {
                    let a = anim_alphas.get(orig_i).copied().unwrap_or(0);
                    if a == 255 {
                        continue;
                    }
                    face.alpha = a;
                }
                kept.push(face);
            }
            lit.faces = kept;
        }

        let (radius, min_priority, max_priority) =
            compute_lit_model_bounds(&lit.vx, &lit.vy, &lit.vz, &lit.faces);
        lit.radius = radius;
        lit.min_priority = min_priority;
        lit.max_priority = max_priority;
        lit
    }

    /// Exact OSRS Gouraud & flat lighting matching RuneLite `ItemSpriteFactory.light`.
    #[allow(clippy::too_many_arguments)]
    pub fn light<F>(
        &self,
        ambient: i32,
        contrast: i32,
        lx: i32,
        ly: i32,
        lz: i32,
        palette: &[[u8; 3]],
        texture_hsl: F,
    ) -> LitModel
    where
        F: FnMut(i16) -> u16,
    {
        self.light_with_face_map(ambient, contrast, lx, ly, lz, palette, texture_hsl)
            .0
    }

    #[allow(clippy::too_many_arguments)]
    fn light_with_face_map<F>(
        &self,
        ambient: i32,
        contrast: i32,
        lx: i32,
        ly: i32,
        lz: i32,
        palette: &[[u8; 3]],
        mut texture_hsl: F,
    ) -> (LitModel, Vec<usize>)
    where
        F: FnMut(i16) -> u16,
    {
        let vc = self.vx.len();
        let fc = self.f1.len();

        let mut vnx = vec![0i32; vc];
        let mut vny = vec![0i32; vc];
        let mut vnz = vec![0i32; vc];
        let mut vmag = vec![0i32; vc];
        let mut fnx = vec![0i32; fc];
        let mut fny = vec![0i32; fc];
        let mut fnz = vec![0i32; fc];

        for i in 0..fc {
            let a = self.f1[i];
            let b = self.f2[i];
            let c = self.f3[i];
            if a >= vc || b >= vc || c >= vc {
                continue;
            }
            let xa = self.vx[b] - self.vx[a];
            let ya = self.vy[b] - self.vy[a];
            let za = self.vz[b] - self.vz[a];
            let xb = self.vx[c] - self.vx[a];
            let yb = self.vy[c] - self.vy[a];
            let zb = self.vz[c] - self.vz[a];

            let mut nx = ya * zb - yb * za;
            let mut ny = za * xb - zb * xa;
            let mut nz = xa * yb - xb * ya;

            while nx > 8192 || ny > 8192 || nz > 8192 || nx < -8192 || ny < -8192 || nz < -8192 {
                nx >>= 1;
                ny >>= 1;
                nz >>= 1;
            }
            let len = ((nx * nx + ny * ny + nz * nz) as f64).sqrt() as i32;
            let len = len.max(1);
            nx = nx * 256 / len;
            ny = ny * 256 / len;
            nz = nz * 256 / len;

            let rtype = self.face_render_types.as_ref().map(|v| v[i]).unwrap_or(0);
            if rtype == 0 {
                for idx in [a, b, c] {
                    vnx[idx] += nx;
                    vny[idx] += ny;
                    vnz[idx] += nz;
                    vmag[idx] += 1;
                }
            } else if rtype == 1 {
                fnx[i] = nx;
                fny[i] = ny;
                fnz[i] = nz;
            }
        }

        let light_mag = ((lx * lx + ly * ly + lz * lz) as f64).sqrt() as i32;
        let light_div = ((light_mag * contrast) >> 8).max(1);

        let shade_hsl = |base_hsl: u16, intensity: i32| -> [u8; 3] {
            let mut l = (((base_hsl as i32) & 127) * intensity) >> 7;
            l = l.clamp(2, 126);
            let final_hsl = ((base_hsl as usize) & 0xFF80) + (l as usize);
            palette[final_hsl & 0xFFFF]
        };

        let mut faces = Vec::with_capacity(fc);
        let mut orig_faces = Vec::with_capacity(fc);
        for i in 0..fc {
            let a = self.f1[i];
            let b = self.f2[i];
            let c = self.f3[i];
            if a >= vc || b >= vc || c >= vc {
                continue;
            }
            let mut rtype = self.face_render_types.as_ref().map(|v| v[i]).unwrap_or(0);
            let alpha = self.face_transparencies.as_ref().map(|v| v[i]).unwrap_or(0);
            if alpha == 254 {
                // -2 signed: black shadow face
                rtype = 3;
            } else if alpha == 255 {
                // -1 signed: invisible face
                rtype = 2;
            }
            if rtype == 2 {
                continue;
            }

            let tex_id = self.face_textures.as_ref().map(|v| v[i]).unwrap_or(-1);
            let base_hsl = if tex_id != -1 {
                texture_hsl(tex_id)
            } else {
                self.face_colors[i] as u16
            };

            let tex_shade = |intensity: i32| -> [u8; 3] {
                // For textured faces, store grayscale shading luminance (0..255 where 128 = 1.0x)
                // derived directly from OSRS vertex/face intensity (2..126 -> ~4..252).
                let l = intensity.clamp(2, 126);
                let lum = ((l * 255) / 127).clamp(4, 255) as u8;
                [lum, lum, lum]
            };

            let (c1, c2, c3) = if rtype == 0 {
                let int_at = |vi: usize| -> i32 {
                    let denom = (light_div * vmag[vi]).max(1);
                    (ly * vny[vi] + lz * vnz[vi] + lx * vnx[vi]) / denom + ambient
                };
                if tex_id >= 0 {
                    (tex_shade(int_at(a)), tex_shade(int_at(b)), tex_shade(int_at(c)))
                } else {
                    (
                        shade_hsl(base_hsl, int_at(a)),
                        shade_hsl(base_hsl, int_at(b)),
                        shade_hsl(base_hsl, int_at(c)),
                    )
                }
            } else if rtype == 1 {
                let denom = (light_div / 2 + light_div).max(1);
                let intensity = (ly * fny[i] + lz * fnz[i] + lx * fnx[i]) / denom + ambient;
                let col = if tex_id >= 0 {
                    tex_shade(intensity)
                } else {
                    shade_hsl(base_hsl, intensity)
                };
                (col, col, col)
            } else if rtype == 3 {
                let col = palette[128];
                (col, col, col)
            } else {
                continue;
            };

            let (uv1, uv2, uv3) = if tex_id >= 0 {
                compute_face_uvs(self, i, a, b, c)
            } else {
                ([0.0, 0.0], [1.0, 0.0], [0.0, 1.0])
            };

            let priority = self
                .face_priorities
                .as_ref()
                .and_then(|v| v.get(i).copied())
                .unwrap_or(self.priority)
                .min(11);

            faces.push(LitFace {
                i1: a,
                i2: b,
                i3: c,
                c1,
                c2,
                c3,
                alpha: if rtype == 3 { 128 } else { alpha },
                priority,
                tex_id: if rtype == 3 { -1 } else { tex_id },
                uv1,
                uv2,
                uv3,
                flat: rtype != 0,
            });
            orig_faces.push(i);
        }

        let vx: Vec<f32> = self.vx.iter().map(|&v| v as f32).collect();
        let vy: Vec<f32> = self.vy.iter().map(|&v| v as f32).collect();
        let vz: Vec<f32> = self.vz.iter().map(|&v| v as f32).collect();
        let vn: Vec<[f32; 3]> = (0..vc)
            .map(|vi| {
                let nx = vnx[vi] as f32;
                let ny = vny[vi] as f32;
                let nz = vnz[vi] as f32;
                let len = (nx * nx + ny * ny + nz * nz).sqrt();
                if len > 1e-4 {
                    [nx / len, ny / len, nz / len]
                } else {
                    [0.0, -1.0, 0.0]
                }
            })
            .collect();
        let (radius, min_priority, max_priority) =
            compute_lit_model_bounds(&vx, &vy, &vz, &faces);

        (
            LitModel {
                vx,
                vy,
                vz,
                vn,
                faces,
                radius,
                min_priority,
                max_priority,
            },
            orig_faces,
        )
    }
    /// Apply a Maya skeletal animation frame via linear-blend skinning over per-vertex bone weights.
    pub fn apply_maya_frame(&mut self, anim: &MayaAnimDef, frame: i32) {
        let (Some(ref groups), Some(ref scales)) = (&self.animaya_groups, &self.animaya_scales)
        else {
            return;
        };
        let skins = anim.compute_skin_matrices(frame);
        if skins.is_empty() {
            return;
        }
        let vc = self.vx.len().min(groups.len()).min(scales.len());
        for vi in 0..vc {
            let bones = &groups[vi];
            if bones.is_empty() {
                continue;
            }
            let weights = &scales[vi];
            let mut m = Mat4::zero();
            let mut any = false;
            for (&bidx, &w_u8) in bones.iter().zip(weights.iter()) {
                if let Some(skin) = skins.get(bidx as usize) {
                    m.add_scaled(skin, w_u8 as f32 / 255.0);
                    any = true;
                }
            }
            if !any {
                continue;
            }
            // OSRS stores Maya skeletons & animation curves in Maya's right-handed Y-up space,
            // which negates both Y and Z relative to OSRS model coordinates (matching OSRS
            // `Model.animateSkeletal` / `osrscachereader` `ModelLoader.loadMayaAnimation`).
            let x = self.vx[vi] as f32;
            let y = -(self.vy[vi] as f32);
            let z = -(self.vz[vi] as f32);
            let nx = m.0[0] * x + m.0[4] * y + m.0[8] * z + m.0[12];
            let ny = -(m.0[1] * x + m.0[5] * y + m.0[9] * z + m.0[13]);
            let nz = -(m.0[2] * x + m.0[6] * y + m.0[10] * z + m.0[14]);
            if nx.is_finite() && ny.is_finite() && nz.is_finite() {
                self.vx[vi] = nx.round() as i32;
                self.vy[vi] = ny.round() as i32;
                self.vz[vi] = nz.round() as i32;
            }
        }
    }
}

/// Compute OSRS planar UV coordinates for a textured face using its `tex_tri` `(P, M, N)` basis
/// where `P=(0,0)`, `M=(1,0)`, `N=(0,1)`. Falls back to default per-face UVs when unassigned.
fn compute_face_uvs(
    md: &ModelData,
    face_idx: usize,
    va: usize,
    vb: usize,
    vc: usize,
) -> ([f32; 2], [f32; 2], [f32; 2]) {
    let default_uv = ([0.0, 0.0], [1.0, 0.0], [0.0, 1.0]);
    let tc = md
        .texture_coords
        .as_ref()
        .and_then(|v| v.get(face_idx))
        .copied()
        .unwrap_or(-1);
    if tc < 0 {
        return default_uv;
    }
    let tci = tc as usize;
    if tci >= md.tex_tri_a.len() {
        return default_uv;
    }
    let p_idx = md.tex_tri_a[tci] as usize;
    let m_idx = md.tex_tri_b[tci] as usize;
    let n_idx = md.tex_tri_c[tci] as usize;
    let nverts = md.vx.len();
    if p_idx >= nverts || m_idx >= nverts || n_idx >= nverts {
        return default_uv;
    }
    let px = md.vx[p_idx] as f32;
    let py = md.vy[p_idx] as f32;
    let pz = md.vz[p_idx] as f32;

    let mx = md.vx[m_idx] as f32 - px;
    let my = md.vy[m_idx] as f32 - py;
    let mz = md.vz[m_idx] as f32 - pz;

    let nx = md.vx[n_idx] as f32 - px;
    let ny = md.vy[n_idx] as f32 - py;
    let nz = md.vz[n_idx] as f32 - pz;

    // Cross product C = M x N
    let cx = my * nz - mz * ny;
    let cy = mz * nx - mx * nz;
    let cz = mx * ny - my * nx;
    let denom = cx * cx + cy * cy + cz * cz;
    if denom < 1e-4 {
        return default_uv;
    }
    let inv_denom = 1.0 / denom;

    let project_v = |vi: usize| -> [f32; 2] {
        let qx = md.vx[vi] as f32 - px;
        let qy = md.vy[vi] as f32 - py;
        let qz = md.vz[vi] as f32 - pz;
        // u = dot(Q x N, C) / dot(C, C)
        let qn_x = qy * nz - qz * ny;
        let qn_y = qz * nx - qx * nz;
        let qn_z = qx * ny - qy * nx;
        let u = (qn_x * cx + qn_y * cy + qn_z * cz) * inv_denom;
        // v = dot(M x Q, C) / dot(C, C)
        let mq_x = my * qz - mz * qy;
        let mq_y = mz * qx - mx * qz;
        let mq_z = mx * qy - my * qx;
        let v = (mq_x * cx + mq_y * cy + mq_z * cz) * inv_denom;
        [u, v]
    };

    (project_v(va), project_v(vb), project_v(vc))
}

/// Decode any OSRS model binary format (Type 3, Type 2, Type 1, or Old format).
pub fn decode_model(id: u32, b: &[u8]) -> Result<ModelData> {
    if b.len() < 18 {
        bail!("model {} too short ({} bytes)", id, b.len());
    }
    let last1 = b[b.len() - 1] as i8;
    let last2 = b[b.len() - 2] as i8;
    if last1 == -3 && last2 == -1 {
        decode_type3(id, b)
    } else if last1 == -2 && last2 == -1 {
        decode_type2(id, b)
    } else if last1 == -1 && last2 == -1 {
        decode_type1(id, b)
    } else {
        decode_old(id, b)
    }
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn decode_vertices(
    vc: usize,
    b: &[u8],
    off_flags: usize,
    off_x: usize,
    off_y: usize,
    off_z: usize,
    has_vgroups: bool,
    has_animaya: bool,
    off_vgroups: usize,
) -> Result<(
    Vec<i32>,
    Vec<i32>,
    Vec<i32>,
    Option<Vec<u8>>,
    Option<Vec<Vec<u8>>>,
    Option<Vec<Vec<u8>>>,
)> {
    let mut r_flags = BinReader::new(b);
    let mut r_x = BinReader::new(b);
    let mut r_y = BinReader::new(b);
    let mut r_z = BinReader::new(b);
    let mut r_vg = BinReader::new(b);
    r_flags.set_pos(off_flags)?;
    r_x.set_pos(off_x)?;
    r_y.set_pos(off_y)?;
    r_z.set_pos(off_z)?;
    if has_vgroups || has_animaya {
        r_vg.set_pos(off_vgroups)?;
    }

    let mut vx = Vec::with_capacity(vc);
    let mut vy = Vec::with_capacity(vc);
    let mut vz = Vec::with_capacity(vc);
    let mut vgroups = if has_vgroups {
        Some(Vec::with_capacity(vc))
    } else {
        None
    };

    let (mut px, mut py, mut pz) = (0i32, 0i32, 0i32);
    for _ in 0..vc {
        let fl = r_flags.read_u8()?;
        let dx = if (fl & 1) != 0 { r_x.read_short_smart()? } else { 0 };
        let dy = if (fl & 2) != 0 { r_y.read_short_smart()? } else { 0 };
        let dz = if (fl & 4) != 0 { r_z.read_short_smart()? } else { 0 };
        px += dx;
        py += dy;
        pz += dz;
        vx.push(px);
        vy.push(py);
        vz.push(pz);
        if let Some(ref mut vg) = vgroups {
            vg.push(r_vg.read_u8()?);
        }
    }

    let (animaya_groups, animaya_scales) = if has_animaya {
        let mut ag = Vec::with_capacity(vc);
        let mut asc = Vec::with_capacity(vc);
        for _ in 0..vc {
            let n = r_vg.read_u8()? as usize;
            let mut g = Vec::with_capacity(n);
            let mut s = Vec::with_capacity(n);
            for _ in 0..n {
                g.push(r_vg.read_u8()?);
                s.push(r_vg.read_u8()?);
            }
            ag.push(g);
            asc.push(s);
        }
        (Some(ag), Some(asc))
    } else {
        (None, None)
    };

    Ok((vx, vy, vz, vgroups, animaya_groups, animaya_scales))
}

fn decode_face_indices(
    fc: usize,
    b: &[u8],
    off_data: usize,
    off_types: usize,
) -> Result<(Vec<usize>, Vec<usize>, Vec<usize>)> {
    let mut r_data = BinReader::new(b);
    let mut r_typ = BinReader::new(b);
    r_data.set_pos(off_data)?;
    r_typ.set_pos(off_types)?;

    let mut f1 = Vec::with_capacity(fc);
    let mut f2 = Vec::with_capacity(fc);
    let mut f3 = Vec::with_capacity(fc);
    let (mut a, mut b_idx, mut c, mut last) = (0i32, 0i32, 0i32, 0i32);

    for _ in 0..fc {
        match r_typ.read_u8()? {
            1 => {
                a = r_data.read_short_smart()? + last;
                b_idx = r_data.read_short_smart()? + a;
                c = r_data.read_short_smart()? + b_idx;
                last = c;
            }
            2 => {
                b_idx = c;
                c = r_data.read_short_smart()? + last;
                last = c;
            }
            3 => {
                a = c;
                c = r_data.read_short_smart()? + last;
                last = c;
            }
            4 => {
                std::mem::swap(&mut a, &mut b_idx);
                c = r_data.read_short_smart()? + last;
                last = c;
            }
            _ => {}
        }
        f1.push(a.max(0) as usize);
        f2.push(b_idx.max(0) as usize);
        f3.push(c.max(0) as usize);
    }
    Ok((f1, f2, f3))
}

fn decode_type3(id: u32, b: &[u8]) -> Result<ModelData> {
    let mut r = BinReader::new(b);
    r.set_pos(b.len() - 26)?;
    let vc = r.read_u16()? as usize;
    let fc = r.read_u16()? as usize;
    let tc = r.read_u8()? as usize;
    let has_types = r.read_u8()? == 1;
    let prio = r.read_u8()?;
    let has_alpha = r.read_u8()? == 1;
    let has_tgroups = r.read_u8()? == 1;
    let has_tex = r.read_u8()? == 1;
    let has_vgroups = r.read_u8()? == 1;
    let has_animaya = r.read_u8()? == 1;
    let len_x = r.read_u16()? as usize;
    let len_y = r.read_u16()? as usize;
    let len_z = r.read_u16()? as usize;
    let len_face_idx = r.read_u16()? as usize;
    let len_tex_coords = r.read_u16()? as usize;
    let len_vgroups = r.read_u16()? as usize;

    let mut off = tc + vc;
    let off_types = off;
    if has_types {
        off += fc;
    }
    let off_comp_types = off;
    off += fc;
    let off_prio = off;
    if prio == 255 {
        off += fc;
    }
    let off_tgroups = off;
    if has_tgroups {
        off += fc;
    }
    let off_vgroups = off;
    off += len_vgroups;
    let off_alpha = off;
    if has_alpha {
        off += fc;
    }
    let off_face_data = off;
    off += len_face_idx;
    let off_tex = off;
    if has_tex {
        off += fc * 2;
    }
    let off_tex_coords = off;
    off += len_tex_coords;
    let off_colors = off;
    off += fc * 2;
    let off_x = off;
    off += len_x;
    let off_y = off;
    off += len_y;
    let off_z = off;
    let off_tex_tris = off_z + len_z;

    let (vx, vy, vz, vgroups, animaya_groups, animaya_scales) = decode_vertices(
        vc,
        b,
        tc,
        off_x,
        off_y,
        off_z,
        has_vgroups,
        has_animaya,
        off_vgroups,
    )?;
    let (f1, f2, f3) = decode_face_indices(fc, b, off_face_data, off_comp_types)?;

    let mut r_col = BinReader::new(b);
    r_col.set_pos(off_colors)?;
    let mut r_typ = BinReader::new(b);
    r_typ.set_pos(off_types)?;
    let mut r_prio = BinReader::new(b);
    if prio == 255 {
        r_prio.set_pos(off_prio)?;
    }
    let mut r_alp = BinReader::new(b);
    r_alp.set_pos(off_alpha)?;
    let mut r_tg = BinReader::new(b);
    if has_tgroups {
        r_tg.set_pos(off_tgroups)?;
    }
    let mut r_tex = BinReader::new(b);
    r_tex.set_pos(off_tex)?;
    let mut r_tc = BinReader::new(b);
    r_tc.set_pos(off_tex_coords)?;

    let mut face_colors = Vec::with_capacity(fc);
    let mut face_render_types = if has_types { Some(Vec::with_capacity(fc)) } else { None };
    let mut face_priorities = if prio == 255 { Some(Vec::with_capacity(fc)) } else { None };
    let mut face_transparencies = if has_alpha { Some(Vec::with_capacity(fc)) } else { None };
    let mut packed_face_groups = if has_tgroups { Some(Vec::with_capacity(fc)) } else { None };
    let mut face_textures = if has_tex { Some(Vec::with_capacity(fc)) } else { None };
    let mut texture_coords = if has_tex && tc > 0 {
        Some(Vec::with_capacity(fc))
    } else {
        None
    };

    for _ in 0..fc {
        face_colors.push(r_col.read_i16()?);
        if let Some(ref mut v) = face_render_types {
            v.push(r_typ.read_i8()?);
        }
        if let Some(ref mut v) = face_priorities {
            v.push(r_prio.read_u8()?);
        }
        if let Some(ref mut v) = face_transparencies {
            v.push(r_alp.read_u8()?);
        }
        if let Some(ref mut v) = packed_face_groups {
            v.push(r_tg.read_u8()?);
        }
        let tid = if let Some(ref mut v) = face_textures {
            let t = r_tex.read_u16()? as i16 - 1;
            v.push(t);
            t
        } else {
            -1
        };
        if let Some(ref mut v) = texture_coords {
            if tid != -1 {
                v.push(r_tc.read_u8().map(|x| x.wrapping_sub(1) as i8).unwrap_or(-1));
            } else {
                v.push(-1);
            }
        }
    }

    let (tex_tri_a, tex_tri_b, tex_tri_c) = decode_tex_tris_typed(tc, b, 0, off_tex_tris);

    Ok(ModelData {
        id,
        vx,
        vy,
        vz,
        f1,
        f2,
        f3,
        face_colors,
        face_render_types,
        face_transparencies,
        priority: prio,
        face_priorities,
        face_textures,
        texture_coords,
        tex_tri_a,
        tex_tri_b,
        tex_tri_c,
        packed_vertex_groups: vgroups,
        packed_face_groups,
        animaya_groups,
        animaya_scales,
    })
}

fn decode_type2(id: u32, b: &[u8]) -> Result<ModelData> {
    let mut r = BinReader::new(b);
    r.set_pos(b.len() - 23)?;
    let vc = r.read_u16()? as usize;
    let fc = r.read_u16()? as usize;
    let tc = r.read_u8()? as usize;
    let is_tex = r.read_u8()? == 1;
    let prio = r.read_u8()?;
    let has_alpha = r.read_u8()? == 1;
    let has_tgroups = r.read_u8()? == 1;
    let has_vgroups = r.read_u8()? == 1;
    let has_animaya = r.read_u8()? == 1;
    let len_x = r.read_u16()? as usize;
    let len_y = r.read_u16()? as usize;
    let _len_z = r.read_u16()? as usize;
    let len_face_idx = r.read_u16()? as usize;
    let len_vgroups = r.read_u16()? as usize;

    let mut off = vc;
    let off_comp_types = off;
    off += fc;
    let off_prio = off;
    if prio == 255 {
        off += fc;
    }
    let off_tgroups = off;
    if has_tgroups {
        off += fc;
    }
    let off_tex_flags = off;
    if is_tex {
        off += fc;
    }
    let off_vgroups = off;
    off += len_vgroups;
    let off_alpha = off;
    if has_alpha {
        off += fc;
    }
    let off_face_data = off;
    off += len_face_idx;
    let off_colors = off;
    off += fc * 2;
    let off_tex_tris = off;
    off += tc * 6;
    let off_x = off;
    off += len_x;
    let off_y = off;
    off += len_y;
    let off_z = off;

    let (vx, vy, vz, vgroups, animaya_groups, animaya_scales) = decode_vertices(
        vc,
        b,
        0,
        off_x,
        off_y,
        off_z,
        has_vgroups,
        has_animaya,
        off_vgroups,
    )?;
    let (f1, f2, f3) = decode_face_indices(fc, b, off_face_data, off_comp_types)?;

    let mut r_col = BinReader::new(b);
    r_col.set_pos(off_colors)?;
    let mut r_tf = BinReader::new(b);
    r_tf.set_pos(off_tex_flags)?;
    let mut r_prio = BinReader::new(b);
    if prio == 255 {
        r_prio.set_pos(off_prio)?;
    }
    let mut r_alp = BinReader::new(b);
    r_alp.set_pos(off_alpha)?;
    let mut r_tg = BinReader::new(b);
    if has_tgroups {
        r_tg.set_pos(off_tgroups)?;
    }

    let mut face_colors = Vec::with_capacity(fc);
    let mut face_render_types = if is_tex { Some(Vec::with_capacity(fc)) } else { None };
    let mut face_priorities = if prio == 255 { Some(Vec::with_capacity(fc)) } else { None };
    let mut face_textures = if is_tex { Some(Vec::with_capacity(fc)) } else { None };
    let mut texture_coords = if is_tex && tc > 0 {
        Some(Vec::with_capacity(fc))
    } else {
        None
    };
    let mut face_transparencies = if has_alpha { Some(Vec::with_capacity(fc)) } else { None };
    let mut packed_face_groups = if has_tgroups { Some(Vec::with_capacity(fc)) } else { None };

    for _ in 0..fc {
        let mut col = r_col.read_i16()?;
        if is_tex {
            let fl = r_tf.read_u8()?;
            face_render_types.as_mut().unwrap().push(if (fl & 1) != 0 { 1 } else { 0 });
            if (fl & 2) != 0 {
                face_textures.as_mut().unwrap().push(col);
                if let Some(ref mut tc_vec) = texture_coords {
                    tc_vec.push((fl >> 2) as i8);
                }
                col = 127;
            } else {
                face_textures.as_mut().unwrap().push(-1);
                if let Some(ref mut tc_vec) = texture_coords {
                    tc_vec.push(-1);
                }
            }
        }
        face_colors.push(col);
        if let Some(ref mut v) = face_priorities {
            v.push(r_prio.read_u8()?);
        }
        if let Some(ref mut v) = face_transparencies {
            v.push(r_alp.read_u8()?);
        }
        if let Some(ref mut v) = packed_face_groups {
            v.push(r_tg.read_u8()?);
        }
    }

    let (tex_tri_a, tex_tri_b, tex_tri_c) = decode_tex_tris_plain(tc, b, off_tex_tris);

    Ok(ModelData {
        id,
        vx,
        vy,
        vz,
        f1,
        f2,
        f3,
        face_colors,
        face_render_types,
        face_transparencies,
        priority: prio,
        face_priorities,
        face_textures,
        texture_coords,
        tex_tri_a,
        tex_tri_b,
        tex_tri_c,
        packed_vertex_groups: vgroups,
        packed_face_groups,
        animaya_groups,
        animaya_scales,
    })
}

fn decode_type1(id: u32, b: &[u8]) -> Result<ModelData> {
    let mut r = BinReader::new(b);
    r.set_pos(b.len() - 23)?;
    let vc = r.read_u16()? as usize;
    let fc = r.read_u16()? as usize;
    let tc = r.read_u8()? as usize;
    let has_types = r.read_u8()? == 1;
    let prio = r.read_u8()?;
    let has_alpha = r.read_u8()? == 1;
    let has_tgroups = r.read_u8()? == 1;
    let has_tex = r.read_u8()? == 1;
    let has_vgroups = r.read_u8()? == 1;
    let len_x = r.read_u16()? as usize;
    let len_y = r.read_u16()? as usize;
    let len_z = r.read_u16()? as usize;
    let len_face_idx = r.read_u16()? as usize;
    let len_tex_coords = r.read_u16()? as usize;

    let mut off = tc + vc;
    let off_types = off;
    if has_types {
        off += fc;
    }
    let off_comp_types = off;
    off += fc;
    let off_prio = off;
    if prio == 255 {
        off += fc;
    }
    let off_tgroups = off;
    if has_tgroups {
        off += fc;
    }
    let off_vgroups = off;
    if has_vgroups {
        off += vc;
    }
    let off_alpha = off;
    if has_alpha {
        off += fc;
    }
    let off_face_data = off;
    off += len_face_idx;
    let off_tex = off;
    if has_tex {
        off += fc * 2;
    }
    let off_tex_coords = off;
    off += len_tex_coords;
    let off_colors = off;
    off += fc * 2;
    let off_x = off;
    off += len_x;
    let off_y = off;
    off += len_y;
    let off_z = off;
    let off_tex_tris = off_z + len_z;

    let (vx, vy, vz, vgroups, animaya_groups, animaya_scales) = decode_vertices(
        vc,
        b,
        tc,
        off_x,
        off_y,
        off_z,
        has_vgroups,
        false,
        off_vgroups,
    )?;
    let (f1, f2, f3) = decode_face_indices(fc, b, off_face_data, off_comp_types)?;

    let mut r_col = BinReader::new(b);
    r_col.set_pos(off_colors)?;
    let mut r_typ = BinReader::new(b);
    r_typ.set_pos(off_types)?;
    let mut r_prio = BinReader::new(b);
    if prio == 255 {
        r_prio.set_pos(off_prio)?;
    }
    let mut r_alp = BinReader::new(b);
    r_alp.set_pos(off_alpha)?;
    let mut r_tg = BinReader::new(b);
    if has_tgroups {
        r_tg.set_pos(off_tgroups)?;
    }
    let mut r_tex = BinReader::new(b);
    r_tex.set_pos(off_tex)?;
    let mut r_tc = BinReader::new(b);
    r_tc.set_pos(off_tex_coords)?;

    let mut face_colors = Vec::with_capacity(fc);
    let mut face_render_types = if has_types { Some(Vec::with_capacity(fc)) } else { None };
    let mut face_priorities = if prio == 255 { Some(Vec::with_capacity(fc)) } else { None };
    let mut face_transparencies = if has_alpha { Some(Vec::with_capacity(fc)) } else { None };
    let mut packed_face_groups = if has_tgroups { Some(Vec::with_capacity(fc)) } else { None };
    let mut face_textures = if has_tex { Some(Vec::with_capacity(fc)) } else { None };
    let mut texture_coords = if has_tex && tc > 0 {
        Some(Vec::with_capacity(fc))
    } else {
        None
    };

    for _ in 0..fc {
        face_colors.push(r_col.read_i16()?);
        if let Some(ref mut v) = face_render_types {
            v.push(r_typ.read_i8()?);
        }
        if let Some(ref mut v) = face_priorities {
            v.push(r_prio.read_u8()?);
        }
        if let Some(ref mut v) = face_transparencies {
            v.push(r_alp.read_u8()?);
        }
        if let Some(ref mut v) = packed_face_groups {
            v.push(r_tg.read_u8()?);
        }
        let tid = if let Some(ref mut v) = face_textures {
            let t = r_tex.read_u16()? as i16 - 1;
            v.push(t);
            t
        } else {
            -1
        };
        if let Some(ref mut v) = texture_coords {
            if tid != -1 {
                v.push(r_tc.read_u8().map(|x| x.wrapping_sub(1) as i8).unwrap_or(-1));
            } else {
                v.push(-1);
            }
        }
    }

    let (tex_tri_a, tex_tri_b, tex_tri_c) = decode_tex_tris_typed(tc, b, 0, off_tex_tris);

    Ok(ModelData {
        id,
        vx,
        vy,
        vz,
        f1,
        f2,
        f3,
        face_colors,
        face_render_types,
        face_transparencies,
        priority: prio,
        face_priorities,
        face_textures,
        texture_coords,
        tex_tri_a,
        tex_tri_b,
        tex_tri_c,
        packed_vertex_groups: vgroups,
        packed_face_groups,
        animaya_groups,
        animaya_scales,
    })
}

fn decode_old(id: u32, b: &[u8]) -> Result<ModelData> {
    let mut r = BinReader::new(b);
    r.set_pos(b.len() - 18)?;
    let vc = r.read_u16()? as usize;
    let fc = r.read_u16()? as usize;
    let tc = r.read_u8()? as usize;
    let is_tex = r.read_u8()? == 1;
    let prio = r.read_u8()?;
    let has_alpha = r.read_u8()? == 1;
    let has_tgroups = r.read_u8()? == 1;
    let has_vgroups = r.read_u8()? == 1;
    let len_x = r.read_u16()? as usize;
    let len_y = r.read_u16()? as usize;
    let _len_z = r.read_u16()? as usize;
    let len_face_idx = r.read_u16()? as usize;

    let mut off = vc;
    let off_comp_types = off;
    off += fc;
    let off_prio = off;
    if prio == 255 {
        off += fc;
    }
    let off_tgroups = off;
    if has_tgroups {
        off += fc;
    }
    let off_tex_flags = off;
    if is_tex {
        off += fc;
    }
    let off_vgroups = off;
    if has_vgroups {
        off += vc;
    }
    let off_alpha = off;
    if has_alpha {
        off += fc;
    }
    let off_face_data = off;
    off += len_face_idx;
    let off_colors = off;
    off += fc * 2;
    let off_tex_tris = off;
    off += tc * 6;
    let off_x = off;
    off += len_x;
    let off_y = off;
    off += len_y;
    let off_z = off;

    let (vx, vy, vz, vgroups, animaya_groups, animaya_scales) = decode_vertices(
        vc,
        b,
        0,
        off_x,
        off_y,
        off_z,
        has_vgroups,
        false,
        off_vgroups,
    )?;
    let (f1, f2, f3) = decode_face_indices(fc, b, off_face_data, off_comp_types)?;

    let mut r_col = BinReader::new(b);
    r_col.set_pos(off_colors)?;
    let mut r_tf = BinReader::new(b);
    r_tf.set_pos(off_tex_flags)?;
    let mut r_prio = BinReader::new(b);
    if prio == 255 {
        r_prio.set_pos(off_prio)?;
    }
    let mut r_alp = BinReader::new(b);
    r_alp.set_pos(off_alpha)?;
    let mut r_tg = BinReader::new(b);
    if has_tgroups {
        r_tg.set_pos(off_tgroups)?;
    }

    let mut face_colors = Vec::with_capacity(fc);
    let mut face_render_types = if is_tex { Some(Vec::with_capacity(fc)) } else { None };
    let mut face_priorities = if prio == 255 { Some(Vec::with_capacity(fc)) } else { None };
    let mut face_textures = if is_tex { Some(Vec::with_capacity(fc)) } else { None };
    let mut texture_coords = if is_tex && tc > 0 {
        Some(Vec::with_capacity(fc))
    } else {
        None
    };
    let mut face_transparencies = if has_alpha { Some(Vec::with_capacity(fc)) } else { None };
    let mut packed_face_groups = if has_tgroups { Some(Vec::with_capacity(fc)) } else { None };

    for _ in 0..fc {
        let mut col = r_col.read_i16()?;
        if is_tex {
            let fl = r_tf.read_u8()?;
            face_render_types.as_mut().unwrap().push(if (fl & 1) != 0 { 1 } else { 0 });
            if (fl & 2) != 0 {
                face_textures.as_mut().unwrap().push(col);
                if let Some(ref mut tc_vec) = texture_coords {
                    tc_vec.push((fl >> 2) as i8);
                }
                col = 127;
            } else {
                face_textures.as_mut().unwrap().push(-1);
                if let Some(ref mut tc_vec) = texture_coords {
                    tc_vec.push(-1);
                }
            }
        }
        face_colors.push(col);
        if let Some(ref mut v) = face_priorities {
            v.push(r_prio.read_u8()?);
        }
        if let Some(ref mut v) = face_transparencies {
            v.push(r_alp.read_u8()?);
        }
        if let Some(ref mut v) = packed_face_groups {
            v.push(r_tg.read_u8()?);
        }
    }

    let (tex_tri_a, tex_tri_b, tex_tri_c) = decode_tex_tris_plain(tc, b, off_tex_tris);

    Ok(ModelData {
        id,
        vx,
        vy,
        vz,
        f1,
        f2,
        f3,
        face_colors,
        face_render_types,
        face_transparencies,
        priority: prio,
        face_priorities,
        face_textures,
        texture_coords,
        tex_tri_a,
        tex_tri_b,
        tex_tri_c,
        packed_vertex_groups: vgroups,
        packed_face_groups,
        animaya_groups,
        animaya_scales,
    })
}

fn decode_tex_tris_typed(
    tc: usize,
    b: &[u8],
    off_render_types: usize,
    off_tris: usize,
) -> (Vec<u16>, Vec<u16>, Vec<u16>) {
    if tc == 0 || off_tris >= b.len() {
        return (Vec::new(), Vec::new(), Vec::new());
    }
    let mut r_types = BinReader::new(b);
    let mut r_tris = BinReader::new(b);
    if r_types.set_pos(off_render_types).is_err() || r_tris.set_pos(off_tris).is_err() {
        return (Vec::new(), Vec::new(), Vec::new());
    }
    let mut a = vec![0u16; tc];
    let mut b_out = vec![0u16; tc];
    let mut c = vec![0u16; tc];
    for i in 0..tc {
        let rt = r_types.read_u8().unwrap_or(255);
        if rt == 0 {
            if let (Ok(ta), Ok(tb), Ok(tc_v)) = (r_tris.read_u16(), r_tris.read_u16(), r_tris.read_u16()) {
                a[i] = ta;
                b_out[i] = tb;
                c[i] = tc_v;
            }
        }
    }
    (a, b_out, c)
}

fn decode_tex_tris_plain(tc: usize, b: &[u8], off_tris: usize) -> (Vec<u16>, Vec<u16>, Vec<u16>) {
    if tc == 0 || off_tris + tc * 6 > b.len() {
        return (Vec::new(), Vec::new(), Vec::new());
    }
    let mut r_tris = BinReader::new(b);
    if r_tris.set_pos(off_tris).is_err() {
        return (Vec::new(), Vec::new(), Vec::new());
    }
    let mut a = Vec::with_capacity(tc);
    let mut b_out = Vec::with_capacity(tc);
    let mut c = Vec::with_capacity(tc);
    for _ in 0..tc {
        if let (Ok(ta), Ok(tb), Ok(tc_v)) = (r_tris.read_u16(), r_tris.read_u16(), r_tris.read_u16()) {
            a.push(ta);
            b_out.push(tb);
            c.push(tc_v);
        }
    }
    (a, b_out, c)
}
