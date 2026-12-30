use anyhow::{bail, Result};
use std::sync::Arc;

use crate::cache::defs::FramemapDef;
use crate::cache::js5::BinReader;

/// Row-major 4x4 transformation matrix matching OSRS client / `osrscachereader` `Matrix` layout
/// (translation resides in indices `12, 13, 14`, and vertex transform is row-vector `v * M`,
/// i.e., `out_x = m[0]*x + m[4]*y + m[8]*z + m[12]`).
#[derive(Debug, Clone, Copy)]
pub struct Mat4(pub [f32; 16]);

impl Default for Mat4 {
    fn default() -> Self {
        Self::identity()
    }
}

impl Mat4 {
    pub const fn identity() -> Self {
        Self([
            1.0, 0.0, 0.0, 0.0, //
            0.0, 1.0, 0.0, 0.0, //
            0.0, 0.0, 1.0, 0.0, //
            0.0, 0.0, 0.0, 1.0,
        ])
    }

    pub const fn zero() -> Self {
        Self([0.0; 16])
    }

    pub fn from_scale_xyz(sx: f32, sy: f32, sz: f32) -> Self {
        let mut m = Self::identity();
        m.0[0] = sx;
        m.0[5] = sy;
        m.0[10] = sz;
        m
    }

    pub fn from_quat(q: Quat) -> Self {
        let mut m = Self::identity();
        let ww = q.w * q.w;
        let wx = q.w * q.x;
        let wy = q.y * q.w;
        let wz = q.z * q.w;
        let xx = q.x * q.x;
        let xy = q.y * q.x;
        let xz = q.x * q.z;
        let yy = q.y * q.y;
        let yz = q.z * q.y;
        let zz = q.z * q.z;
        m.0[0] = xx + ww - zz - yy;
        m.0[1] = xy + xy + wz + wz;
        m.0[2] = xz - wy - wy + xz;
        m.0[4] = xy + (xy - wz - wz);
        m.0[5] = yy + ww - xx - zz;
        m.0[6] = wx + wx + yz + yz;
        m.0[8] = xz + xz + wy + wy;
        m.0[9] = yz + (yz - wx - wx);
        m.0[10] = zz + ww - yy - xx;
        m
    }

    pub fn mul(&self, rhs: &Self) -> Self {
        let a = &self.0;
        let b = &rhs.0;
        let mut o = [0.0f32; 16];
        for r in 0..4 {
            let r4 = r * 4;
            for c in 0..4 {
                o[r4 + c] = a[r4] * b[c]
                    + a[r4 + 1] * b[4 + c]
                    + a[r4 + 2] * b[8 + c]
                    + a[r4 + 3] * b[12 + c];
            }
        }
        Self(o)
    }

    pub fn add_scaled(&mut self, rhs: &Self, weight: f32) {
        for i in 0..16 {
            self.0[i] += rhs.0[i] * weight;
        }
    }

    pub fn inverse(&self) -> Self {
        let m = &self.0;
        let mut inv = [0.0f32; 16];
        inv[0] = m[5] * m[10] * m[15] - m[5] * m[11] * m[14] - m[9] * m[6] * m[15]
            + m[9] * m[7] * m[14]
            + m[13] * m[6] * m[11]
            - m[13] * m[7] * m[10];
        inv[4] = -m[4] * m[10] * m[15] + m[4] * m[11] * m[14] + m[8] * m[6] * m[15]
            - m[8] * m[7] * m[14]
            - m[12] * m[6] * m[11]
            + m[12] * m[7] * m[10];
        inv[8] = m[4] * m[9] * m[15] - m[4] * m[11] * m[13] - m[8] * m[5] * m[15]
            + m[8] * m[7] * m[13]
            + m[12] * m[5] * m[11]
            - m[12] * m[7] * m[9];
        inv[12] = -m[4] * m[9] * m[14] + m[4] * m[10] * m[13] + m[8] * m[5] * m[14]
            - m[8] * m[6] * m[13]
            - m[12] * m[5] * m[10]
            + m[12] * m[6] * m[9];

        inv[1] = -m[1] * m[10] * m[15] + m[1] * m[11] * m[14] + m[9] * m[2] * m[15]
            - m[9] * m[3] * m[14]
            - m[13] * m[2] * m[11]
            + m[13] * m[3] * m[10];
        inv[5] = m[0] * m[10] * m[15] - m[0] * m[11] * m[14] - m[8] * m[2] * m[15]
            + m[8] * m[3] * m[14]
            + m[12] * m[2] * m[11]
            - m[12] * m[3] * m[10];
        inv[9] = -m[0] * m[9] * m[15] + m[0] * m[11] * m[13] + m[8] * m[1] * m[15]
            - m[8] * m[3] * m[13]
            - m[12] * m[1] * m[11]
            + m[12] * m[3] * m[9];
        inv[13] = m[0] * m[9] * m[14] - m[0] * m[10] * m[13] - m[8] * m[1] * m[14]
            + m[8] * m[2] * m[13]
            + m[12] * m[1] * m[10]
            - m[12] * m[2] * m[9];

        inv[2] = m[1] * m[6] * m[15] - m[1] * m[7] * m[14] - m[5] * m[2] * m[15]
            + m[5] * m[3] * m[14]
            + m[13] * m[2] * m[7]
            - m[13] * m[3] * m[6];
        inv[6] = -m[0] * m[6] * m[15] + m[0] * m[7] * m[14] + m[4] * m[2] * m[15]
            - m[4] * m[3] * m[14]
            - m[12] * m[2] * m[7]
            + m[12] * m[3] * m[6];
        inv[10] = m[0] * m[5] * m[15] - m[0] * m[7] * m[13] - m[4] * m[1] * m[15]
            + m[4] * m[3] * m[13]
            + m[12] * m[1] * m[7]
            - m[12] * m[3] * m[5];
        inv[14] = -m[0] * m[5] * m[14] + m[0] * m[6] * m[13] + m[4] * m[1] * m[14]
            - m[4] * m[2] * m[13]
            - m[12] * m[1] * m[6]
            + m[12] * m[2] * m[5];

        inv[3] = -m[1] * m[6] * m[11] + m[1] * m[7] * m[10] + m[5] * m[2] * m[11]
            - m[5] * m[3] * m[10]
            - m[9] * m[2] * m[7]
            + m[9] * m[3] * m[6];
        inv[7] = m[0] * m[6] * m[11] - m[0] * m[7] * m[10] - m[4] * m[2] * m[11]
            + m[4] * m[3] * m[10]
            + m[8] * m[2] * m[7]
            - m[8] * m[3] * m[6];
        inv[11] = -m[0] * m[5] * m[11] + m[0] * m[7] * m[9] + m[4] * m[1] * m[11]
            - m[4] * m[3] * m[9]
            - m[8] * m[1] * m[7]
            + m[8] * m[3] * m[5];
        inv[15] = m[0] * m[5] * m[10] - m[0] * m[6] * m[9] - m[4] * m[1] * m[10]
            + m[4] * m[2] * m[9]
            + m[8] * m[1] * m[6]
            - m[8] * m[2] * m[5];

        let det = m[0] * inv[0] + m[1] * inv[4] + m[2] * inv[8] + m[3] * inv[12];
        if !det.is_finite() || det.abs() < 1e-12 {
            return Self::identity();
        }
        let inv_det = 1.0 / det;
        for v in &mut inv {
            *v *= inv_det;
        }
        Self(inv)
    }

    pub fn euler_rotation(&self) -> [f32; 3] {
        let rx = -self.0[6].clamp(-1.0, 1.0).asin();
        let cos_x = rx.cos();
        let (ry, rz) = if cos_x.abs() > 0.005 {
            (self.0[2].atan2(self.0[10]), self.0[4].atan2(self.0[5]))
        } else {
            let y = if self.0[6] < 0.0 {
                self.0[1].atan2(self.0[0])
            } else {
                -self.0[1].atan2(self.0[0])
            };
            (y, 0.0)
        };
        [rx, ry, rz]
    }

    pub fn axis_magnitudes(&self) -> [f32; 3] {
        [
            (self.0[0] * self.0[0] + self.0[1] * self.0[1] + self.0[2] * self.0[2]).sqrt(),
            (self.0[4] * self.0[4] + self.0[5] * self.0[5] + self.0[6] * self.0[6]).sqrt(),
            (self.0[8] * self.0[8] + self.0[9] * self.0[9] + self.0[10] * self.0[10]).sqrt(),
        ]
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Quat {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub w: f32,
}

impl Quat {
    pub const fn identity() -> Self {
        Self {
            x: 0.0,
            y: 0.0,
            z: 0.0,
            w: 1.0,
        }
    }

    pub fn from_axis_angle(ax: f32, ay: f32, az: f32, angle: f32) -> Self {
        let half = angle * 0.5;
        let s = half.sin();
        Self {
            x: ax * s,
            y: ay * s,
            z: az * s,
            w: half.cos(),
        }
    }

    #[allow(clippy::should_implement_trait)]
    pub fn mul(self, rhs: Self) -> Self {
        Self {
            x: self.z * rhs.y + self.w * rhs.x + self.x * rhs.w - rhs.z * self.y,
            y: self.w * rhs.y + (rhs.w * self.y - self.z * rhs.x) + self.x * rhs.z,
            z: self.y * rhs.x + self.z * rhs.w - rhs.y * self.x + rhs.z * self.w,
            w: self.w * rhs.w - rhs.x * self.x - rhs.y * self.y - rhs.z * self.z,
        }
    }
}

#[derive(Debug, Clone)]
pub struct MayaBone {
    pub parent_id: i16,
    pub local_bind: Vec<Mat4>,
    pub global_bind: Vec<Mat4>,
    pub inv_global_bind: Vec<Mat4>,
    pub rest_rotations: Vec<[f32; 3]>,
    pub rest_translations: Vec<[f32; 3]>,
    pub rest_scales: Vec<[f32; 3]>,
}

#[derive(Debug, Clone)]
pub struct MayaSkeleton {
    pub num_matrices: usize,
    pub bones: Vec<MayaBone>,
}

pub fn decode_maya_skeleton(r: &mut BinReader<'_>, bones_count: usize) -> Result<MayaSkeleton> {
    let num_matrices = r.read_u8()? as usize;
    if num_matrices == 0 || bones_count > 1024 {
        bail!(
            "invalid Maya skeleton (bones={}, matrices={})",
            bones_count,
            num_matrices
        );
    }

    let mut bones = Vec::with_capacity(bones_count);
    for _ in 0..bones_count {
        let parent_id = r.read_i16()?;
        let mut local_bind = Vec::with_capacity(num_matrices);
        let mut rest_rotations = Vec::with_capacity(num_matrices);
        let mut rest_translations = Vec::with_capacity(num_matrices);
        let mut rest_scales = Vec::with_capacity(num_matrices);

        for _ in 0..num_matrices {
            let mut vals = [0.0f32; 16];
            for v in &mut vals {
                *v = r.read_f32()?;
            }
            // Trailing 3 floats per bind pose matrix (unused pivot metadata)
            let _ = r.read_f32()?;
            let _ = r.read_f32()?;
            let _ = r.read_f32()?;

            let mat = Mat4(vals);
            let inv = mat.inverse();
            rest_rotations.push(inv.euler_rotation());
            rest_translations.push([mat.0[12], mat.0[13], mat.0[14]]);
            rest_scales.push(mat.axis_magnitudes());
            local_bind.push(mat);
        }

        bones.push(MayaBone {
            parent_id,
            local_bind,
            global_bind: vec![Mat4::identity(); num_matrices],
            inv_global_bind: vec![Mat4::identity(); num_matrices],
            rest_rotations,
            rest_translations,
            rest_scales,
        });
    }

    // Precompute global bind & inverse global bind matrices in topological order (parents precede children,
    // with safe iterative resolution for any out-of-order parent IDs).
    for m_idx in 0..num_matrices {
        let mut resolved = vec![false; bones.len()];
        let mut globals = vec![Mat4::identity(); bones.len()];
        for _pass in 0..bones.len() {
            let mut progress = false;
            for i in 0..bones.len() {
                if resolved[i] {
                    continue;
                }
                let pid = bones[i].parent_id;
                if pid < 0 || (pid as usize) >= bones.len() {
                    globals[i] = bones[i].local_bind[m_idx];
                    resolved[i] = true;
                    progress = true;
                } else if resolved[pid as usize] {
                    globals[i] = bones[i].local_bind[m_idx].mul(&globals[pid as usize]);
                    resolved[i] = true;
                    progress = true;
                }
            }
            if !progress {
                break;
            }
        }
        for i in 0..bones.len() {
            bones[i].global_bind[m_idx] = globals[i];
            bones[i].inv_global_bind[m_idx] = globals[i].inverse();
        }
    }

    Ok(MayaSkeleton {
        num_matrices,
        bones,
    })
}

#[derive(Debug, Clone, Copy)]
struct Keyframe {
    time: f32,
    val: f32,
    in_dx: f32,
    in_dy: f32,
    out_dx: f32,
    out_dy: f32,
}

/// Pre-sampled Maya animation curve for fast `O(1)` integer-frame lookup.
#[derive(Debug, Clone)]
pub struct MayaCurve {
    pub min_t: i32,
    pub max_t: i32,
    pub before_val: f32,
    pub after_val: f32,
    pub samples: Vec<f32>,
}

impl MayaCurve {
    pub fn sample(&self, frame: i32) -> f32 {
        if frame < self.min_t {
            self.before_val
        } else if frame > self.max_t {
            self.after_val
        } else {
            self.samples[(frame - self.min_t) as usize]
        }
    }
}

fn eval_curve_raw(keys: &[Keyframe], t: f32) -> f32 {
    if keys.is_empty() {
        return 0.0;
    }
    if keys.len() == 1 || t <= keys[0].time {
        return keys[0].val;
    }
    let last = keys.last().unwrap();
    if t >= last.time {
        return last.val;
    }
    let idx = keys.partition_point(|k| k.time <= t).saturating_sub(1);
    let k0 = keys[idx];
    let k1 = keys[(idx + 1).min(keys.len() - 1)];
    if (k0.out_dx == 0.0 && k0.out_dy == 0.0) || k1.time <= k0.time {
        return k0.val;
    }
    if k0.out_dx >= 3.0e38 && k0.out_dy >= 3.0e38 {
        return if (t - k0.time).abs() < 1e-6 { k0.val } else { k1.val };
    }
    // Cubic Hermite / Bezier interpolation matching OSRS `AnimayaLoader` / `Static.js`.
    let dt = k1.time - k0.time;
    let u = ((t - k0.time) / dt).clamp(0.0, 1.0);
    let m0 = if k0.out_dx.abs() > 1e-6 {
        (k0.out_dy / k0.out_dx) * dt
    } else {
        0.0
    };
    let m1 = if k1.in_dx.abs() > 1e-6 {
        (k1.in_dy / k1.in_dx) * dt
    } else {
        0.0
    };
    let u2 = u * u;
    let u3 = u2 * u;
    let h00 = 2.0 * u3 - 3.0 * u2 + 1.0;
    let h10 = u3 - 2.0 * u2 + u;
    let h01 = -2.0 * u3 + 3.0 * u2;
    let h11 = u3 - u2;
    let v = h00 * k0.val + h10 * m0 + h01 * k1.val + h11 * m1;
    if v.is_finite() { v } else { k0.val + (k1.val - k0.val) * u }
}

fn decode_maya_curve(r: &mut BinReader<'_>) -> Result<MayaCurve> {
    let key_count = r.read_u16()? as usize;
    let _unused = r.read_u8()?;
    let _pre_extrap = r.read_u8()?;
    let _post_extrap = r.read_u8()?;
    let _use_bezier_x = r.read_u8()?;

    let mut keys = Vec::with_capacity(key_count);
    for _ in 0..key_count {
        let time = r.read_i16()? as f32;
        let val = r.read_f32()?;
        let in_dx = r.read_f32()?;
        let in_dy = r.read_f32()?;
        let out_dx = r.read_f32()?;
        let out_dy = r.read_f32()?;
        keys.push(Keyframe {
            time,
            val,
            in_dx,
            in_dy,
            out_dx,
            out_dy,
        });
    }
    if keys.is_empty() {
        return Ok(MayaCurve {
            min_t: 0,
            max_t: 0,
            before_val: 0.0,
            after_val: 0.0,
            samples: vec![0.0],
        });
    }
    let min_t = keys.first().unwrap().time.round() as i32;
    let max_t = keys.last().unwrap().time.round() as i32;
    let span = (max_t - min_t).clamp(0, 8192) as usize;
    let mut samples = Vec::with_capacity(span + 1);
    for off in 0..=span {
        samples.push(eval_curve_raw(&keys, (min_t + off as i32) as f32));
    }
    let before_val = keys.first().unwrap().val;
    let after_val = keys.last().unwrap().val;
    Ok(MayaCurve {
        min_t,
        max_t: min_t + span as i32,
        before_val,
        after_val,
        samples,
    })
}

/// Decoded OSRS Maya skeletal animation (`Index 22` in rev 229+, `Index 0` in earlier revisions).
#[derive(Debug, Clone)]
pub struct MayaAnimDef {
    pub id: u32,
    pub version: u8,
    pub skeleton_id: u16,
    pub transform_index: usize,
    pub framemap: Arc<FramemapDef>,
    /// Per-bone 9-channel curves: `[rot_x, rot_y, rot_z, trans_x, trans_y, trans_z, scale_x, scale_y, scale_z]`.
    pub bone_curves: Vec<[Option<MayaCurve>; 9]>,
}

pub fn decode_maya_anim<F>(id: u32, bytes: &[u8], load_framemap: F) -> Result<MayaAnimDef>
where
    F: FnOnce(u32) -> Option<Arc<FramemapDef>>,
{
    let mut r = BinReader::new(bytes);
    let version = r.read_u8()?;
    let skeleton_id = r.read_u16()?;
    let framemap = load_framemap(skeleton_id as u32)
        .ok_or_else(|| anyhow::anyhow!("missing framemap {} for Maya anim {}", skeleton_id, id))?;
    let skel = framemap
        .animaya_skeleton
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("framemap {} has no Maya skeleton", skeleton_id))?;

    let _start = r.read_u16()?;
    let _end = r.read_u16()?;
    let transform_index = (r.read_u8()? as usize).min(skel.num_matrices.saturating_sub(1));
    let curve_count = r.read_u16()? as usize;

    let mut bone_curves: Vec<[Option<MayaCurve>; 9]> = (0..skel.bones.len())
        .map(|_| std::array::from_fn(|_| None))
        .collect();

    for _ in 0..curve_count {
        let curve_kind = r.read_u8()?;
        let target_idx = r.read_short_smart()?;
        let channel_enum = r.read_u8()?;
        let curve = decode_maya_curve(&mut r)?;

        // `curve_kind == 1` targets bone transform channels (`channel_enum 1..=9` -> slot `0..=8`).
        if curve_kind == 1
            && target_idx >= 0
            && (target_idx as usize) < bone_curves.len()
            && (1..=9).contains(&channel_enum)
        {
            bone_curves[target_idx as usize][(channel_enum - 1) as usize] = Some(curve);
        }
    }

    Ok(MayaAnimDef {
        id,
        version,
        skeleton_id,
        transform_index,
        framemap,
        bone_curves,
    })
}

impl MayaAnimDef {
    /// Compute final linear-blend skinning matrices (`inv_global_bind * global_pose`) for every bone
    /// at integer Maya keyframe `frame`.
    pub fn compute_skin_matrices(&self, frame: i32) -> Vec<Mat4> {
        let Some(skel) = self.framemap.animaya_skeleton.as_ref() else {
            return Vec::new();
        };
        let n = skel.bones.len();
        let tidx = self.transform_index.min(skel.num_matrices.saturating_sub(1));

        // 1. Evaluate each bone's local animated matrix (R * S with translation in row 3)
        let mut locals = Vec::with_capacity(n);
        for (i, bone) in skel.bones.iter().enumerate() {
            let curves = &self.bone_curves[i];
            let rest_r = bone.rest_rotations[tidx];
            let rest_t = bone.rest_translations[tidx];
            let rest_s = bone.rest_scales[tidx];

            let rx = curves[0].as_ref().map(|c| c.sample(frame)).unwrap_or(rest_r[0]);
            let ry = curves[1].as_ref().map(|c| c.sample(frame)).unwrap_or(rest_r[1]);
            let rz = curves[2].as_ref().map(|c| c.sample(frame)).unwrap_or(rest_r[2]);
            let tx = curves[3].as_ref().map(|c| c.sample(frame)).unwrap_or(rest_t[0]);
            let ty = curves[4].as_ref().map(|c| c.sample(frame)).unwrap_or(rest_t[1]);
            let tz = curves[5].as_ref().map(|c| c.sample(frame)).unwrap_or(rest_t[2]);
            let sx = curves[6].as_ref().map(|c| c.sample(frame)).unwrap_or(rest_s[0]);
            let sy = curves[7].as_ref().map(|c| c.sample(frame)).unwrap_or(rest_s[1]);
            let sz = curves[8].as_ref().map(|c| c.sample(frame)).unwrap_or(rest_s[2]);

            // Quaternion order matching OSRS client (`FramesLoader.method728`): q = qz * qx * qy
            let qx = Quat::from_axis_angle(1.0, 0.0, 0.0, rx);
            let qy = Quat::from_axis_angle(0.0, 1.0, 0.0, ry);
            let qz = Quat::from_axis_angle(0.0, 0.0, 1.0, rz);
            let q = Quat::identity().mul(qz).mul(qx).mul(qy);

            let mut local = Mat4::from_quat(q).mul(&Mat4::from_scale_xyz(sx, sy, sz));
            local.0[12] = tx;
            local.0[13] = ty;
            local.0[14] = tz;
            locals.push(local);
        }

        // 2. Accumulate hierarchy global transforms
        let mut globals = vec![Mat4::identity(); n];
        let mut resolved = vec![false; n];
        for _pass in 0..n {
            let mut progress = false;
            for i in 0..n {
                if resolved[i] {
                    continue;
                }
                let pid = skel.bones[i].parent_id;
                if pid < 0 || (pid as usize) >= n {
                    globals[i] = locals[i];
                    resolved[i] = true;
                    progress = true;
                } else if resolved[pid as usize] {
                    globals[i] = locals[i].mul(&globals[pid as usize]);
                    resolved[i] = true;
                    progress = true;
                }
            }
            if !progress {
                break;
            }
        }

        // 3. Final skinning matrices: inv_global_bind * global_pose
        let mut skins = Vec::with_capacity(n);
        for (bone, global) in skel.bones.iter().zip(&globals) {
            skins.push(bone.inv_global_bind[tidx].mul(global));
        }
        skins
    }
}
