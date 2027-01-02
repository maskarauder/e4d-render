use crate::cache::defs::{OsrsFont, SpriteFrame};
use crate::cache::TexturePixels;
use crate::graphics::{apply_post_processing_rgb, PostProcessSettings, ResolvedSceneGraphics, SkyDome};

const NEAR_Z: f32 = 48.0;

#[derive(Debug, Clone, Copy)]
pub struct Camera {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub sin_yaw: f32,
    pub cos_yaw: f32,
    pub sin_pitch: f32,
    pub cos_pitch: f32,
    pub focal: f32,
    pub cx: f32,
    pub cy: f32,
    /// Horizontal frustum half-tangent (`cx / focal`) and secant (`sqrt(1 + half_tan_x^2)`).
    pub half_tan_x: f32,
    pub sec_x: f32,
    /// Vertical frustum half-tangent (`cy / focal`) and secant (`sqrt(1 + half_tan_y^2)`).
    pub half_tan_y: f32,
    pub sec_y: f32,
}

impl Camera {
    #[allow(clippy::too_many_arguments)]
    pub fn from_osrs(
        x: f32,
        y: f32,
        z: f32,
        yaw_2048: f32,
        pitch_2048: f32,
        focal: f32,
        width: usize,
        height: usize,
    ) -> Self {
        let yr = yaw_2048 * (std::f32::consts::TAU / 2048.0);
        let pr = pitch_2048 * (std::f32::consts::TAU / 2048.0);
        let cx = width as f32 * 0.5;
        let cy = height as f32 * 0.5;
        let inv_focal = 1.0 / focal.max(1e-4);
        let half_tan_x = cx * inv_focal;
        let half_tan_y = cy * inv_focal;
        Self {
            x,
            y,
            z,
            sin_yaw: yr.sin(),
            cos_yaw: yr.cos(),
            sin_pitch: pr.sin(),
            cos_pitch: pr.cos(),
            focal,
            cx,
            cy,
            half_tan_x,
            sec_x: (1.0 + half_tan_x * half_tan_x).sqrt(),
            half_tan_y,
            sec_y: (1.0 + half_tan_y * half_tan_y).sqrt(),
        }
    }

    /// Conservative view-frustum test for a world-space bounding sphere.
    /// Returns `false` only when the entire sphere lies outside `[NEAR_Z, far_z]` or the viewport.
    #[inline]
    pub fn sphere_visible(&self, wx: f32, wy: f32, wz: f32, radius: f32, far_z: f32) -> bool {
        let v = self.world_to_view([wx, wy, wz]);
        let r = radius + 4.0;
        if v[2] + r < NEAR_Z || v[2] - r > far_z {
            return false;
        }
        if v[0].abs() > v[2] * self.half_tan_x + r * self.sec_x {
            return false;
        }
        if v[1].abs() > v[2] * self.half_tan_y + r * self.sec_y {
            return false;
        }
        true
    }

    #[inline]
    pub fn world_to_view(&self, p: [f32; 3]) -> [f32; 3] {
        let dx = p[0] - self.x;
        let dy = p[1] - self.y;
        let dz = p[2] - self.z;

        let x1 = dx * self.cos_yaw + dz * self.sin_yaw;
        let z1 = dz * self.cos_yaw - dx * self.sin_yaw;

        let y2 = dy * self.cos_pitch - z1 * self.sin_pitch;
        let z2 = dy * self.sin_pitch + z1 * self.cos_pitch;
        [x1, y2, z2]
    }

    pub fn project(&self, wx: f32, wy: f32, wz: f32) -> Option<(f32, f32)> {
        let v = self.world_to_view([wx, wy, wz]);
        if v[2] < NEAR_Z {
            return None;
        }
        let inv = self.focal / v[2];
        Some((self.cx + v[0] * inv, self.cy + v[1] * inv))
    }

    /// Compute the normalized OSRS world-space ray passing through screen pixel `(px, py)`.
    #[inline]
    pub fn pixel_ray_world(&self, px: f32, py: f32) -> [f32; 3] {
        let vx = px - self.cx;
        let vy = py - self.cy;
        let vz = self.focal;
        let dy = vy * self.cos_pitch + vz * self.sin_pitch;
        let z1 = vz * self.cos_pitch - vy * self.sin_pitch;
        let dx = vx * self.cos_yaw - z1 * self.sin_yaw;
        let dz = z1 * self.cos_yaw + vx * self.sin_yaw;
        let inv = 1.0 / (dx * dx + dy * dy + dz * dz).sqrt().max(1e-6);
        [dx * inv, dy * inv, dz * inv]
    }
}

#[derive(Debug, Clone, Copy)]
pub struct WorldTri {
    pub v0: [f32; 3],
    pub v1: [f32; 3],
    pub v2: [f32; 3],
    pub c0: [u8; 3],
    pub c1: [u8; 3],
    pub c2: [u8; 3],
    pub alpha: u8,
    /// OSRS Index 9 texture ID (`-1` = untextured Gouraud triangle).
    pub tex_id: i16,
    pub uv0: [f32; 2],
    pub uv1: [f32; 2],
    pub uv2: [f32; 2],
}

#[derive(Debug, Clone, Copy)]
struct ClipVert {
    x: f32,
    y: f32,
    z: f32,
    wy: f32,
    r: f32,
    g: f32,
    b: f32,
    u: f32,
    v: f32,
}

#[derive(Debug, Clone)]
pub struct OverlayBadge {
    pub x: i32,
    pub y: i32,
    pub text: String,
    pub bg: [u8; 3],
    pub fg: [u8; 3],
    pub scale: i32,
}

pub struct FrameBuffer {
    pub width: usize,
    pub height: usize,
    pub rgb: Vec<u8>,
    pub depth: Vec<f32>,
    pub sky: [u8; 3],
    /// Dedicated ground-fog RGB (preserves dark moody swamp/cave fog like Morytania).
    pub ground_fog_rgb: [u8; 3],
    /// Compact 1/4-resolution sky-fog color grid (`fog_grid_w * fog_grid_h * 3`) for fast seamless horizon fog.
    pub sky_fog_grid: Option<(usize, usize, Vec<u8>)>,
    /// Precomputed 256-entry exponential fog lookup table (`None` = classic linear fog).
    pub exp_fog_lut: Option<[f32; 256]>,
    /// 117 HD world-Y ground fog (`0.0` = disabled).
    pub ground_fog_opacity: f32,
    pub ground_fog_start: f32,
    pub ground_fog_end: f32,
    /// RuneLite GPU `brightTextures` toggle.
    pub bright_textures: bool,
}

impl FrameBuffer {
    pub fn new(width: usize, height: usize, sky: [u8; 3]) -> Self {
        let n = width * height;
        let mut rgb = vec![0u8; n * 3];
        // Subtle vertical sky gradient for polish
        for y in 0..height {
            let t = y as f32 / height.max(1) as f32;
            let k = 0.85 + 0.15 * t;
            let r = (sky[0] as f32 * k).min(255.0) as u8;
            let g = (sky[1] as f32 * k).min(255.0) as u8;
            let b = (sky[2] as f32 * k).min(255.0) as u8;
            let row = &mut rgb[y * width * 3..(y + 1) * width * 3];
            for px in row.as_chunks_mut::<3>().0 {
                px[0] = r;
                px[1] = g;
                px[2] = b;
            }
        }
        Self {
            width,
            height,
            rgb,
            depth: vec![f32::INFINITY; n],
            sky,
            ground_fog_rgb: sky,
            sky_fog_grid: None,
            exp_fog_lut: None,
            ground_fog_opacity: 0.0,
            ground_fog_start: -200.0,
            ground_fog_end: -500.0,
            bright_textures: false,
        }
    }

    /// Construct a `FrameBuffer` initialized with RuneLite GPU / 117 HD fog & sky-fog LUTs.
    /// Full-resolution sky dome pixels (with stars/sun/moon) are filled lazily only on uncovered
    /// pixels (`depth == INFINITY`) via `fill_sky_dome_background`.
    pub fn new_with_graphics(
        width: usize,
        height: usize,
        sky_fallback: [u8; 3],
        cam: &Camera,
        gfx: &ResolvedSceneGraphics,
    ) -> Self {
        let exp_fog_lut = if gfx.fog_density > 0.0 {
            let mut lut = [0.0f32; 256];
            for (i, slot) in lut.iter_mut().enumerate() {
                let norm = (i as f32 / 255.0) * 3.0;
                *slot = 1.0 - (-norm * gfx.fog_density).exp();
            }
            Some(lut)
        } else {
            None
        };

        let sky_fog_grid = gfx.sky_dome.as_ref().map(|dome| {
            // 1/8-scale smooth sky-fog grid (~120x68 = 8,160 samples instead of 518,400!)
            let gw = (width / 8).max(8);
            let gh = (height / 8).max(8);
            let mut grid = vec![0u8; gw * gh * 3];
            let sx = width as f32 / gw as f32;
            let sy = height as f32 / gh as f32;
            for gy in 0..gh {
                let py = (gy as f32 + 0.5) * sy;
                let row = gy * gw * 3;
                for gx in 0..gw {
                    let ray = cam.pixel_ray_world((gx as f32 + 0.5) * sx, py);
                    let c = dome.sample_srgb(ray, false);
                    let off = row + gx * 3;
                    grid[off] = c[0];
                    grid[off + 1] = c[1];
                    grid[off + 2] = c[2];
                }
            }
            (gw, gh, grid)
        });

        let init_sky = if gfx.renderer == crate::graphics::ActiveRenderer::Hd117 {
            gfx.fog_rgb
        } else {
            sky_fallback
        };
        let mut fb = Self::new(width, height, init_sky);
        fb.ground_fog_rgb = gfx.ground_fog_rgb;
        fb.sky_fog_grid = sky_fog_grid;
        fb.exp_fog_lut = exp_fog_lut;
        fb.ground_fog_opacity = gfx.ground_fog_opacity;
        fb.ground_fog_start = gfx.ground_fog_start;
        fb.ground_fog_end = gfx.ground_fog_end;
        fb.bright_textures = gfx.bright_textures;
        fb
    }

    /// Evaluate the full-resolution 117 HD sky dome (sun glow, sun/moon disks, starfield) ONLY on
    /// pixels not covered by opaque world geometry (`depth == INFINITY`).
    pub fn fill_sky_dome_background(&mut self, cam: &Camera, dome: &SkyDome) {
        let w = self.width;
        for y in 0..self.height {
            let py = y as f32 + 0.5;
            let row = y * w;
            for x in 0..w {
                let idx = row + x;
                if self.depth[idx].is_infinite() {
                    let ray = cam.pixel_ray_world(x as f32 + 0.5, py);
                    let c = dome.sample_srgb(ray, true);
                    let p3 = idx * 3;
                    self.rgb[p3] = c[0];
                    self.rgb[p3 + 1] = c[1];
                    self.rgb[p3 + 2] = c[2];
                }
            }
        }
    }

    pub fn apply_post_processing(&mut self, post: PostProcessSettings) {
        apply_post_processing_rgb(&mut self.rgb, self.width, self.height, post);
    }

    /// Lightweight FXAA 3.11 pass applied exclusively to the 3D scene buffer BEFORE drawing 2D
    /// overlays and pixel-art HUD widgets—eliminates jagged polygon edges and sub-pixel shimmer on
    /// zoomed-out foliage/fences while keeping text and icons razor-sharp.
    pub fn apply_fxaa(&mut self) {
        let w = self.width;
        let h = self.height;
        if w < 4 || h < 4 {
            return;
        }
        let n = w * h;
        let mut luma = vec![0.0f32; n];
        for (i, lum) in luma.iter_mut().enumerate() {
            let p = i * 3;
            *lum = (0.299 * self.rgb[p] as f32
                + 0.587 * self.rgb[p + 1] as f32
                + 0.114 * self.rgb[p + 2] as f32)
                * (1.0 / 255.0);
        }

        let src = self.rgb.clone();
        const EDGE_THRESHOLD: f32 = 0.125;
        const EDGE_THRESHOLD_MIN: f32 = 0.045;
        const SUBPIX_QUALITY: f32 = 0.65;
        const SEARCH_STEPS: [i32; 5] = [1, 1, 2, 2, 4];

        let sample_rgb = |fx: f32, fy: f32| -> [u8; 3] {
            let x = fx.clamp(0.0, (w - 1) as f32);
            let y = fy.clamp(0.0, (h - 1) as f32);
            let x0 = x.floor() as usize;
            let y0 = y.floor() as usize;
            let x1 = (x0 + 1).min(w - 1);
            let y1 = (y0 + 1).min(h - 1);
            let tx = x - x0 as f32;
            let ty = y - y0 as f32;
            let w00 = (1.0 - tx) * (1.0 - ty);
            let w10 = tx * (1.0 - ty);
            let w01 = (1.0 - tx) * ty;
            let w11 = tx * ty;
            let p00 = (y0 * w + x0) * 3;
            let p10 = (y0 * w + x1) * 3;
            let p01 = (y1 * w + x0) * 3;
            let p11 = (y1 * w + x1) * 3;
            let mut out = [0u8; 3];
            for c in 0..3 {
                let v = src[p00 + c] as f32 * w00
                    + src[p10 + c] as f32 * w10
                    + src[p01 + c] as f32 * w01
                    + src[p11 + c] as f32 * w11;
                out[c] = v.round().clamp(0.0, 255.0) as u8;
            }
            out
        };

        let sample_luma = |fx: f32, fy: f32| -> f32 {
            let ix = fx.round().clamp(0.0, (w - 1) as f32) as usize;
            let iy = fy.round().clamp(0.0, (h - 1) as f32) as usize;
            luma[iy * w + ix]
        };

        for y in 1..(h - 1) {
            let row = y * w;
            for x in 1..(w - 1) {
                let idx = row + x;
                let lm = luma[idx];
                let ln = luma[idx - w];
                let ls = luma[idx + w];
                let lw = luma[idx - 1];
                let le = luma[idx + 1];

                let lmin = lm.min(ln.min(ls)).min(lw.min(le));
                let lmax = lm.max(ln.max(ls)).max(lw.max(le));
                let lrange = lmax - lmin;
                if lrange < EDGE_THRESHOLD_MIN.max(lmax * EDGE_THRESHOLD) {
                    continue;
                }

                let lnw = luma[idx - w - 1];
                let lne = luma[idx - w + 1];
                let lsw = luma[idx + w - 1];
                let lse = luma[idx + w + 1];

                let l_ns = ln + ls;
                let l_we = lw + le;
                let l_nw_ne = lnw + lne;
                let l_sw_se = lsw + lse;
                let l_nw_sw = lnw + lsw;
                let l_ne_se = lne + lse;

                // Subpixel aliasing factor
                let avg = (2.0 * (l_ns + l_we) + l_nw_ne + l_sw_se) * (1.0 / 12.0);
                let subpix_off1 = ((avg - lm).abs() / lrange).clamp(0.0, 1.0);
                let subpix_off2 = (-2.0 * subpix_off1 + 3.0) * subpix_off1 * subpix_off1;
                let subpix_final = subpix_off2 * subpix_off2 * SUBPIX_QUALITY;

                // Determine horizontal vs vertical edge orientation
                let edge_h = (l_nw_ne - 2.0 * ln).abs()
                    + 2.0 * (l_we - 2.0 * lm).abs()
                    + (l_sw_se - 2.0 * ls).abs();
                let edge_v = (l_nw_sw - 2.0 * lw).abs()
                    + 2.0 * (l_ns - 2.0 * lm).abs()
                    + (l_ne_se - 2.0 * le).abs();
                let is_horiz = edge_h >= edge_v;

                let (l1, l2) = if is_horiz { (ln, ls) } else { (lw, le) };
                let g1 = (l1 - lm).abs();
                let g2 = (l2 - lm).abs();
                let step_sign: f32 = if g1 >= g2 { -1.0 } else { 1.0 };
                let grad_scaled = 0.25 * g1.max(g2);
                let luma_local_avg = 0.5 * (if g1 >= g2 { l1 } else { l2 } + lm);

                let (mut cur_x, mut cur_y) = (x as f32, y as f32);
                if is_horiz {
                    cur_y += step_sign * 0.5;
                } else {
                    cur_x += step_sign * 0.5;
                }
                let (ox, oy) = if is_horiz { (1.0, 0.0) } else { (0.0, 1.0) };

                let (mut px1, mut py1) = (cur_x - ox, cur_y - oy);
                let (mut px2, mut py2) = (cur_x + ox, cur_y + oy);
                let mut end1 = sample_luma(px1, py1) - luma_local_avg;
                let mut end2 = sample_luma(px2, py2) - luma_local_avg;
                let mut reached1 = end1.abs() >= grad_scaled;
                let mut reached2 = end2.abs() >= grad_scaled;

                for &step in &SEARCH_STEPS {
                    if reached1 && reached2 {
                        break;
                    }
                    let sf = step as f32;
                    if !reached1 {
                        px1 -= ox * sf;
                        py1 -= oy * sf;
                        end1 = sample_luma(px1, py1) - luma_local_avg;
                        reached1 = end1.abs() >= grad_scaled;
                    }
                    if !reached2 {
                        px2 += ox * sf;
                        py2 += oy * sf;
                        end2 = sample_luma(px2, py2) - luma_local_avg;
                        reached2 = end2.abs() >= grad_scaled;
                    }
                }

                let (d1, d2) = if is_horiz {
                    (x as f32 - px1, px2 - x as f32)
                } else {
                    (y as f32 - py1, py2 - y as f32)
                };
                let is_d1 = d1 < d2;
                let d_min = d1.min(d2);
                let span = (d1 + d2).max(1.0);
                let pixel_off = -d_min / span + 0.5;
                let is_center_smaller = lm < luma_local_avg;
                let correct_var = ((if is_d1 { end1 } else { end2 }) < 0.0) != is_center_smaller;
                let final_off = if correct_var {
                    pixel_off.max(subpix_final)
                } else {
                    subpix_final
                };

                let (sx, sy) = if is_horiz {
                    (x as f32, y as f32 + step_sign * final_off)
                } else {
                    (x as f32 + step_sign * final_off, y as f32)
                };
                let col = sample_rgb(sx, sy);
                let p = idx * 3;
                self.rgb[p] = col[0];
                self.rgb[p + 1] = col[1];
                self.rgb[p + 2] = col[2];
            }
        }
    }

    pub fn draw_world_tri(
        &mut self,
        cam: &Camera,
        tri: &WorldTri,
        double_sided: bool,
        fog_start: f32,
        fog_end: f32,
    ) {
        self.draw_internal(cam, tri, None, double_sided, false, 0.0, fog_start, fog_end);
    }

    pub fn draw_world_tri_tex(
        &mut self,
        cam: &Camera,
        tri: &WorldTri,
        tex: Option<(&TexturePixels, f32, f32)>,
        double_sided: bool,
        fog_start: f32,
        fog_end: f32,
    ) {
        self.draw_internal(cam, tri, tex, double_sided, false, 0.0, fog_start, fog_end);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn draw_world_tri_tex_biased(
        &mut self,
        cam: &Camera,
        tri: &WorldTri,
        tex: Option<(&TexturePixels, f32, f32)>,
        double_sided: bool,
        z_bias: f32,
        fog_start: f32,
        fog_end: f32,
    ) {
        self.draw_internal(cam, tri, tex, double_sided, false, z_bias, fog_start, fog_end);
    }

    pub fn draw_world_tri_transparent(
        &mut self,
        cam: &Camera,
        tri: &WorldTri,
        fog_start: f32,
        fog_end: f32,
    ) {
        self.draw_internal(cam, tri, None, false, true, 0.0, fog_start, fog_end);
    }

    pub fn draw_world_tri_transparent_tex(
        &mut self,
        cam: &Camera,
        tri: &WorldTri,
        tex: Option<(&TexturePixels, f32, f32)>,
        fog_start: f32,
        fog_end: f32,
    ) {
        self.draw_internal(cam, tri, tex, false, true, 0.0, fog_start, fog_end);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn draw_view_tri_tex_biased(
        &mut self,
        cam: &Camera,
        p0: [f32; 3],
        p1: [f32; 3],
        p2: [f32; 3],
        wy: [f32; 3],
        c0: [u8; 3],
        c1: [u8; 3],
        c2: [u8; 3],
        uv0: [f32; 2],
        uv1: [f32; 2],
        uv2: [f32; 2],
        tex: Option<(&TexturePixels, f32, f32)>,
        double_sided: bool,
        z_bias: f32,
        fog_start: f32,
        fog_end: f32,
    ) {
        self.draw_view_internal(
            cam,
            p0,
            p1,
            p2,
            wy,
            c0,
            c1,
            c2,
            uv0,
            uv1,
            uv2,
            0,
            tex,
            double_sided,
            false,
            z_bias,
            fog_start,
            fog_end,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_internal(
        &mut self,
        cam: &Camera,
        tri: &WorldTri,
        tex: Option<(&TexturePixels, f32, f32)>,
        double_sided: bool,
        transparent: bool,
        z_bias: f32,
        fog_start: f32,
        fog_end: f32,
    ) {
        let p0 = cam.world_to_view(tri.v0);
        let p1 = cam.world_to_view(tri.v1);
        let p2 = cam.world_to_view(tri.v2);
        self.draw_view_internal(
            cam,
            p0,
            p1,
            p2,
            [tri.v0[1], tri.v1[1], tri.v2[1]],
            tri.c0,
            tri.c1,
            tri.c2,
            tri.uv0,
            tri.uv1,
            tri.uv2,
            tri.alpha,
            tex,
            double_sided,
            transparent,
            z_bias,
            fog_start,
            fog_end,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_view_internal(
        &mut self,
        cam: &Camera,
        p0: [f32; 3],
        p1: [f32; 3],
        p2: [f32; 3],
        wy: [f32; 3],
        c0: [u8; 3],
        c1: [u8; 3],
        c2: [u8; 3],
        uv0: [f32; 2],
        uv1: [f32; 2],
        uv2: [f32; 2],
        alpha: u8,
        tex: Option<(&TexturePixels, f32, f32)>,
        double_sided: bool,
        transparent: bool,
        z_bias: f32,
        fog_start: f32,
        fog_end: f32,
    ) {
        if p0[2] < NEAR_Z && p1[2] < NEAR_Z && p2[2] < NEAR_Z {
            return;
        }
        if p0[2] > fog_end + 400.0 && p1[2] > fog_end + 400.0 && p2[2] > fog_end + 400.0 {
            return;
        }

        let in_verts = [
            ClipVert {
                x: p0[0],
                y: p0[1],
                z: p0[2],
                wy: wy[0],
                r: c0[0] as f32,
                g: c0[1] as f32,
                b: c0[2] as f32,
                u: uv0[0],
                v: uv0[1],
            },
            ClipVert {
                x: p1[0],
                y: p1[1],
                z: p1[2],
                wy: wy[1],
                r: c1[0] as f32,
                g: c1[1] as f32,
                b: c1[2] as f32,
                u: uv1[0],
                v: uv1[1],
            },
            ClipVert {
                x: p2[0],
                y: p2[1],
                z: p2[2],
                wy: wy[2],
                r: c2[0] as f32,
                g: c2[1] as f32,
                b: c2[2] as f32,
                u: uv2[0],
                v: uv2[1],
            },
        ];

        // Clip against near plane z = NEAR_Z (up to 4 output vertices)
        let mut clipped = [in_verts[0]; 4];
        let mut count = 0usize;
        if p0[2] >= NEAR_Z && p1[2] >= NEAR_Z && p2[2] >= NEAR_Z {
            clipped[0] = in_verts[0];
            clipped[1] = in_verts[1];
            clipped[2] = in_verts[2];
            count = 3;
        } else {
            for i in 0..3 {
                let a = in_verts[i];
                let b = in_verts[(i + 1) % 3];
                let a_in = a.z >= NEAR_Z;
                let b_in = b.z >= NEAR_Z;
                if a_in {
                    clipped[count] = a;
                    count += 1;
                }
                if a_in != b_in {
                    let frac = (NEAR_Z - a.z) / (b.z - a.z);
                    clipped[count] = ClipVert {
                        x: a.x + (b.x - a.x) * frac,
                        y: a.y + (b.y - a.y) * frac,
                        z: NEAR_Z,
                        wy: a.wy + (b.wy - a.wy) * frac,
                        r: a.r + (b.r - a.r) * frac,
                        g: a.g + (b.g - a.g) * frac,
                        b: a.b + (b.b - a.b) * frac,
                        u: a.u + (b.u - a.u) * frac,
                        v: a.v + (b.v - a.v) * frac,
                    };
                    count += 1;
                }
            }
        }
        if count < 3 {
            return;
        }

        for k in 1..(count - 1) {
            self.raster_tri(
                cam,
                clipped[0],
                clipped[k],
                clipped[k + 1],
                tex,
                double_sided,
                transparent,
                alpha,
                z_bias,
                fog_start,
                fog_end,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn raster_tri(
        &mut self,
        cam: &Camera,
        a: ClipVert,
        b: ClipVert,
        c: ClipVert,
        tex: Option<(&TexturePixels, f32, f32)>,
        double_sided: bool,
        transparent: bool,
        alpha: u8,
        z_bias: f32,
        fog_start: f32,
        fog_end: f32,
    ) {
        let inv0 = 1.0 / a.z;
        let inv1 = 1.0 / b.z;
        let inv2 = 1.0 / c.z;

        let x0 = cam.cx + a.x * cam.focal * inv0;
        let y0 = cam.cy + a.y * cam.focal * inv0;
        let x1 = cam.cx + b.x * cam.focal * inv1;
        let y1 = cam.cy + b.y * cam.focal * inv1;
        let x2 = cam.cx + c.x * cam.focal * inv2;
        let y2 = cam.cy + c.y * cam.focal * inv2;

        // Signed 2x area in screen space
        let mut area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0);
        if area.abs() < 0.05 {
            return;
        }

        // OSRS front-facing check from Model.java: (x0 - x1)*(y2 - y1) - (x2 - x1)*(y0 - y1) > 0  <=>  area < 0
        let (
            x0, y0, z0, wy0, inv_z0, r0, g0, b0, uz0, vz0,
            x1, y1, z1, wy1, inv_z1, r1, g1, b1, uz1, vz1,
            x2, y2, z2, wy2, inv_z2, r2, g2, b2, uz2, vz2,
        ) = if area < 0.0 {
            area = -area;
            (
                x0, y0, a.z, a.wy, inv0, a.r, a.g, a.b, a.u * inv0, a.v * inv0,
                x2, y2, c.z, c.wy, inv2, c.r, c.g, c.b, c.u * inv2, c.v * inv2,
                x1, y1, b.z, b.wy, inv1, b.r, b.g, b.b, b.u * inv1, b.v * inv1,
            )
        } else if double_sided {
            (
                x0, y0, a.z, a.wy, inv0, a.r, a.g, a.b, a.u * inv0, a.v * inv0,
                x1, y1, b.z, b.wy, inv1, b.r, b.g, b.b, b.u * inv1, b.v * inv1,
                x2, y2, c.z, c.wy, inv2, c.r, c.g, c.b, c.u * inv2, c.v * inv2,
            )
        } else {
            return;
        };

        let w = self.width as i32;
        let h = self.height as i32;
        let min_x = (x0.min(x1).min(x2).floor() as i32).max(0);
        let max_x = (x0.max(x1).max(x2).ceil() as i32).min(w - 1);
        let min_y = (y0.min(y1).min(y2).floor() as i32).max(0);
        let max_y = (y0.max(y1).max(y2).ceil() as i32).min(h - 1);
        if min_x > max_x || min_y > max_y {
            return;
        }

        let inv_area = 1.0 / area;
        // Edge step coefficients
        let e0_dx = y1 - y2;
        let e0_dy = x2 - x1;
        let e1_dx = y2 - y0;
        let e1_dy = x0 - x2;
        let e2_dx = y0 - y1;
        let e2_dy = x1 - x0;

        let px_start = min_x as f32 + 0.5;
        let py_start = min_y as f32 + 0.5;
        let mut w0_row = (x2 - x1) * (py_start - y1) - (y2 - y1) * (px_start - x1);
        let mut w1_row = (x0 - x2) * (py_start - y2) - (y0 - y2) * (px_start - x2);
        let mut w2_row = (x1 - x0) * (py_start - y0) - (y1 - y0) * (px_start - x0);

        let inv_fog = 1.0 / (fog_end - fog_start).max(1.0);
        let edge_fog_start = fog_end * 0.85;
        let inv_edge_fog = 1.0 / (fog_end * 0.15).max(1.0);
        let gf_op = self.ground_fog_opacity;
        let gf_start = self.ground_fog_start;
        let inv_gf_span = 1.0 / (self.ground_fog_end - self.ground_fog_start);
        let bright_tex_scale = if self.bright_textures { 1.18 } else { 1.0 };
        let sky_r = self.sky[0] as f32;
        let sky_g = self.sky[1] as f32;
        let sky_b = self.sky[2] as f32;
        let gf_r = self.ground_fog_rgb[0] as f32;
        let gf_g = self.ground_fog_rgb[1] as f32;
        let gf_b = self.ground_fog_rgb[2] as f32;
        let opacity = if transparent {
            (255 - alpha) as f32 / 255.0
        } else {
            1.0
        };

        let compute_dist_fog = |z: f32| -> f32 {
            if let Some(ref lut) = self.exp_fog_lut {
                let d1 = if z > edge_fog_start {
                    ((z - edge_fog_start) * inv_edge_fog).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let d2 = if z > fog_start {
                    let norm = ((z - fog_start) * inv_fog).clamp(0.0, 3.0);
                    let li = ((norm * (255.0 / 3.0)) as usize).min(255);
                    lut[li]
                } else {
                    0.0
                };
                d1.max(d2)
            } else if z > fog_start {
                ((z - fog_start) * inv_fog).clamp(0.0, 1.0)
            } else {
                0.0
            }
        };

        let width_usize = self.width;
        let height_usize = self.height;
        if let Some((tp, anim_u, anim_v)) = tex {
            // Select isotropic mipmap level once per triangle from UV area vs screen pixel area.
            let uv_area_2x = ((b.u - a.u) * (c.v - a.v) - (b.v - a.v) * (c.u - a.u)).abs();
            let texels_per_px = ((uv_area_2x * (128.0 * 128.0)) / area.max(0.5)).sqrt();
            let mip_level: usize = if texels_per_px <= 1.4 {
                0
            } else if texels_per_px <= 2.8 {
                1
            } else if texels_per_px <= 5.6 {
                2
            } else if texels_per_px <= 11.2 {
                3
            } else {
                4
            };
            for py in min_y..=max_y {
                let mut w0 = w0_row;
                let mut w1 = w1_row;
                let mut w2 = w2_row;
                let row_off = (py as usize) * width_usize;
                let grid_y = self
                    .sky_fog_grid
                    .as_ref()
                    .map(|&(_, gh, _)| ((py as usize) * gh / height_usize).min(gh - 1))
                    .unwrap_or(0);

                for px in min_x..=max_x {
                    if w0 >= 0.0 && w1 >= 0.0 && w2 >= 0.0 {
                        let l0 = w0 * inv_area;
                        let l1 = w1 * inv_area;
                        let l2 = w2 * inv_area;
                        let inv_z = l0 * inv_z0 + l1 * inv_z1 + l2 * inv_z2;
                        let z = 1.0 / inv_z.max(1e-6);
                        let z_test = (z - z_bias).max(NEAR_Z);
                        let idx = row_off + (px as usize);
                        if z_test < self.depth[idx] {
                            let u = (l0 * uz0 + l1 * uz1 + l2 * uz2) * z + anim_u;
                            let v = (l0 * vz0 + l1 * vz1 + l2 * vz2) * z + anim_v;
                            let [tr, tg, tb, ta] = tp.sample_bilinear(mip_level, u, v);
                            if ta > 0 {
                                // `r/g/b` carry RGB vertex tint/luminance (grayscale in Vanilla, colored lighting in 117 HD)
                                let sr = ((l0 * r0 + l1 * r1 + l2 * r2) * (1.0 / 255.0) * bright_tex_scale).min(1.18);
                                let sg = ((l0 * g0 + l1 * g1 + l2 * g2) * (1.0 / 255.0) * bright_tex_scale).min(1.18);
                                let sb = ((l0 * b0 + l1 * b1 + l2 * b2) * (1.0 / 255.0) * bright_tex_scale).min(1.18);
                                let mut r = tr as f32 * sr;
                                let mut g = tg as f32 * sg;
                                let mut b = tb as f32 * sb;

                                if gf_op > 0.001 {
                                    let wy = l0 * wy0 + l1 * wy1 + l2 * wy2;
                                    let g_raw = (1.0 - ((wy - gf_start) * inv_gf_span).clamp(0.0, 1.0)) * gf_op;
                                    let close_fade = ((z - 350.0) * (1.0 / 2000.0)).clamp(0.0, 1.0);
                                    let gf = g_raw * close_fade;
                                    if gf > 0.001 {
                                        r += (gf_r - r) * gf;
                                        g += (gf_g - g) * gf;
                                        b += (gf_b - b) * gf;
                                    }
                                }

                                let df = compute_dist_fog(z);
                                let p3 = idx * 3;
                                if df > 0.0005 {
                                    let (fr, fg, fb_c) = if let Some((gw, _, ref grid)) = self.sky_fog_grid {
                                        let gx = ((px as usize) * gw / width_usize).min(gw - 1);
                                        let goff = (grid_y * gw + gx) * 3;
                                        (grid[goff] as f32, grid[goff + 1] as f32, grid[goff + 2] as f32)
                                    } else {
                                        (sky_r, sky_g, sky_b)
                                    };
                                    r += (fr - r) * df;
                                    g += (fg - g) * df;
                                    b += (fb_c - b) * df;
                                }

                                if transparent || ta < 255 {
                                    let eff_op = opacity * (ta as f32 / 255.0);
                                    let inv_op = 1.0 - eff_op;
                                    self.rgb[p3] = (r * eff_op + self.rgb[p3] as f32 * inv_op)
                                        .clamp(0.0, 255.0)
                                        as u8;
                                    self.rgb[p3 + 1] =
                                        (g * eff_op + self.rgb[p3 + 1] as f32 * inv_op)
                                            .clamp(0.0, 255.0)
                                            as u8;
                                    self.rgb[p3 + 2] =
                                        (b * eff_op + self.rgb[p3 + 2] as f32 * inv_op)
                                            .clamp(0.0, 255.0)
                                            as u8;
                                } else {
                                    self.depth[idx] = z_test;
                                    self.rgb[p3] = r.clamp(0.0, 255.0) as u8;
                                    self.rgb[p3 + 1] = g.clamp(0.0, 255.0) as u8;
                                    self.rgb[p3 + 2] = b.clamp(0.0, 255.0) as u8;
                                }
                            }
                        }
                    }
                    w0 += e0_dx;
                    w1 += e1_dx;
                    w2 += e2_dx;
                }
                w0_row += e0_dy;
                w1_row += e1_dy;
                w2_row += e2_dy;
            }
            return;
        }

        for py in min_y..=max_y {
            let mut w0 = w0_row;
            let mut w1 = w1_row;
            let mut w2 = w2_row;
            let row_off = (py as usize) * width_usize;
            let grid_y = self
                .sky_fog_grid
                .as_ref()
                .map(|&(_, gh, _)| ((py as usize) * gh / height_usize).min(gh - 1))
                .unwrap_or(0);

            for px in min_x..=max_x {
                if w0 >= 0.0 && w1 >= 0.0 && w2 >= 0.0 {
                    let l0 = w0 * inv_area;
                    let l1 = w1 * inv_area;
                    let l2 = w2 * inv_area;
                    let z = l0 * z0 + l1 * z1 + l2 * z2;
                    let z_test = (z - z_bias).max(NEAR_Z);
                    let idx = row_off + (px as usize);
                    if z_test < self.depth[idx] {
                        let mut r = l0 * r0 + l1 * r1 + l2 * r2;
                        let mut g = l0 * g0 + l1 * g1 + l2 * g2;
                        let mut b = l0 * b0 + l1 * b1 + l2 * b2;

                        if gf_op > 0.001 {
                            let wy = l0 * wy0 + l1 * wy1 + l2 * wy2;
                            let g_raw = (1.0 - ((wy - gf_start) * inv_gf_span).clamp(0.0, 1.0)) * gf_op;
                            let close_fade = ((z - 350.0) * (1.0 / 2000.0)).clamp(0.0, 1.0);
                            let gf = g_raw * close_fade;
                            if gf > 0.001 {
                                r += (gf_r - r) * gf;
                                g += (gf_g - g) * gf;
                                b += (gf_b - b) * gf;
                            }
                        }

                        let df = compute_dist_fog(z);
                        let p3 = idx * 3;
                        if df > 0.0005 {
                            let (fr, fg, fb_c) = if let Some((gw, _, ref grid)) = self.sky_fog_grid {
                                let gx = ((px as usize) * gw / width_usize).min(gw - 1);
                                let goff = (grid_y * gw + gx) * 3;
                                (grid[goff] as f32, grid[goff + 1] as f32, grid[goff + 2] as f32)
                            } else {
                                (sky_r, sky_g, sky_b)
                            };
                            r += (fr - r) * df;
                            g += (fg - g) * df;
                            b += (fb_c - b) * df;
                        }

                        if transparent {
                            let inv_op = 1.0 - opacity;
                            self.rgb[p3] = (r * opacity + self.rgb[p3] as f32 * inv_op) as u8;
                            self.rgb[p3 + 1] =
                                (g * opacity + self.rgb[p3 + 1] as f32 * inv_op) as u8;
                            self.rgb[p3 + 2] =
                                (b * opacity + self.rgb[p3 + 2] as f32 * inv_op) as u8;
                        } else {
                            self.depth[idx] = z_test;
                            self.rgb[p3] = r.clamp(0.0, 255.0) as u8;
                            self.rgb[p3 + 1] = g.clamp(0.0, 255.0) as u8;
                            self.rgb[p3 + 2] = b.clamp(0.0, 255.0) as u8;
                        }
                    }
                }
                w0 += e0_dx;
                w1 += e1_dx;
                w2 += e2_dx;
            }
            w0_row += e0_dy;
            w1_row += e1_dy;
            w2_row += e2_dy;
        }
    }

    pub fn draw_badge(&mut self, b: &OverlayBadge) {
        let scale = b.scale.max(1);
        let text_w = (b.text.len() as i32) * 6 * scale - scale;
        let text_h = 7 * scale;
        let pad_x = 3 + scale;
        let pad_y = 2 + scale;
        let bw = text_w + pad_x * 2;
        let bh = text_h + pad_y * 2;
        let x0 = b.x - bw / 2;
        let y0 = b.y - bh / 2;

        // Border + fill
        self.fill_rect(x0 - 1, y0 - 1, bw + 2, bh + 2, [15, 15, 18], 220);
        self.fill_rect(x0, y0, bw, bh, b.bg, 235);
        self.draw_text(x0 + pad_x + 1, y0 + pad_y + 1, &b.text, scale, [10, 10, 10]);
        self.draw_text(x0 + pad_x, y0 + pad_y, &b.text, scale, b.fg);
    }

    /// Blit an OSRS `SpriteFrame` with its top-left canvas origin at `(dst_x, dst_y)` and optional global opacity (`0..=255`).
    pub fn draw_sprite(&mut self, sprite: &SpriteFrame, dst_x: i32, dst_y: i32, opacity: u8) {
        if opacity == 0 || sprite.width == 0 || sprite.height == 0 {
            return;
        }
        let base_x = dst_x + sprite.offset_x as i32;
        let base_y = dst_y + sprite.offset_y as i32;
        let w = self.width as i32;
        let h = self.height as i32;
        let op = opacity as u32;

        for sy in 0..sprite.height {
            let py = base_y + sy as i32;
            if py < 0 || py >= h {
                continue;
            }
            let dst_row = (py as usize) * self.width;
            let src_row = sy * sprite.width;
            for sx in 0..sprite.width {
                let px = base_x + sx as i32;
                if px < 0 || px >= w {
                    continue;
                }
                let [sr, sg, sb, sa] = sprite.rgba[src_row + sx];
                if sa == 0 {
                    continue;
                }
                let a = ((sa as u32) * op) / 255;
                if a == 0 {
                    continue;
                }
                let p = (dst_row + px as usize) * 3;
                if a >= 255 {
                    self.rgb[p] = sr;
                    self.rgb[p + 1] = sg;
                    self.rgb[p + 2] = sb;
                } else {
                    let ia = 255 - a;
                    self.rgb[p] = ((sr as u32 * a + self.rgb[p] as u32 * ia) / 255) as u8;
                    self.rgb[p + 1] = ((sg as u32 * a + self.rgb[p + 1] as u32 * ia) / 255) as u8;
                    self.rgb[p + 2] = ((sb as u32 * a + self.rgb[p + 2] as u32 * ia) / 255) as u8;
                }
            }
        }
    }

    /// Blit an OSRS `SpriteFrame` centered on `(cx, cy)` using its `max_width x max_height` canvas.
    pub fn draw_sprite_centered(&mut self, sprite: &SpriteFrame, cx: i32, cy: i32, opacity: u8) {
        let cw = sprite.max_width.max(sprite.width) as i32;
        let ch = sprite.max_height.max(sprite.height) as i32;
        self.draw_sprite(sprite, cx - cw / 2, cy - ch / 2, opacity);
    }

    /// Blit an OSRS `SpriteFrame` horizontally clipped to `[clip_x0, clip_x1)` (used for tiling
    /// repeatable middle strips of dynamic-width OSRS hitsplats).
    fn draw_sprite_clipped_x(
        &mut self,
        sprite: &SpriteFrame,
        dst_x: i32,
        dst_y: i32,
        clip_x0: i32,
        clip_x1: i32,
        opacity: u8,
    ) {
        if opacity == 0 || sprite.width == 0 || sprite.height == 0 {
            return;
        }
        let base_x = dst_x + sprite.offset_x as i32;
        let base_y = dst_y + sprite.offset_y as i32;
        let min_x = clip_x0.max(0);
        let max_x = clip_x1.min(self.width as i32);
        let h = self.height as i32;
        let op = opacity as u32;

        for sy in 0..sprite.height {
            let py = base_y + sy as i32;
            if py < 0 || py >= h {
                continue;
            }
            let dst_row = (py as usize) * self.width;
            let src_row = sy * sprite.width;
            for sx in 0..sprite.width {
                let px = base_x + sx as i32;
                if px < min_x || px >= max_x {
                    continue;
                }
                let [sr, sg, sb, sa] = sprite.rgba[src_row + sx];
                if sa == 0 {
                    continue;
                }
                let a = ((sa as u32) * op) / 255;
                if a == 0 {
                    continue;
                }
                let p = (dst_row + px as usize) * 3;
                if a >= 255 {
                    self.rgb[p] = sr;
                    self.rgb[p + 1] = sg;
                    self.rgb[p + 2] = sb;
                } else {
                    let ia = 255 - a;
                    self.rgb[p] = ((sr as u32 * a + self.rgb[p] as u32 * ia) / 255) as u8;
                    self.rgb[p + 1] = ((sg as u32 * a + self.rgb[p + 1] as u32 * ia) / 255) as u8;
                    self.rgb[p + 2] = ((sb as u32 * a + self.rgb[p + 2] as u32 * ia) / 255) as u8;
                }
            }
        }
    }

    /// Render a centered string using an authentic OSRS bitmap font (`OsrsFont`) with 1px black drop shadow.
    pub fn draw_osrs_text_centered(
        &mut self,
        font: &OsrsFont,
        text: &str,
        cx: i32,
        cy: i32,
        col: [u8; 3],
        opacity: u8,
    ) {
        if opacity == 0 || text.is_empty() {
            return;
        }
        // Compute tight ink vertical bounds so numbers center accurately inside hitsplats.
        let mut min_y = i32::MAX;
        let mut max_y = i32::MIN;
        let mut total_w = 0i32;
        for b in text.bytes() {
            let idx = b as usize;
            total_w += font.advances[idx] as i32;
            if let Some(g) = font.glyphs.get(idx) {
                if g.height > 0 {
                    min_y = min_y.min(g.offset_y as i32);
                    max_y = max_y.max((g.offset_y + g.height) as i32);
                }
            }
        }
        let ink_mid_y = if min_y < max_y {
            (min_y + max_y) / 2
        } else {
            (font.ascent as i32) / 2
        };

        let start_x = cx - total_w / 2;
        let start_y = cy - ink_mid_y;

        // 1px black drop shadow, then foreground ink
        let mut x = start_x;
        for b in text.bytes() {
            let idx = b as usize;
            if let Some(g) = font.glyphs.get(idx) {
                self.draw_glyph_tinted(g, x + 1, start_y + 1, [0, 0, 0], opacity);
                self.draw_glyph_tinted(g, x, start_y, col, opacity);
            }
            x += font.advances[idx] as i32;
        }
    }

    fn draw_glyph_tinted(
        &mut self,
        glyph: &SpriteFrame,
        dst_x: i32,
        dst_y: i32,
        col: [u8; 3],
        opacity: u8,
    ) {
        if opacity == 0 || glyph.width == 0 || glyph.height == 0 {
            return;
        }
        let base_x = dst_x + glyph.offset_x as i32;
        let base_y = dst_y + glyph.offset_y as i32;
        let w = self.width as i32;
        let h = self.height as i32;
        let op = opacity as u32;

        for sy in 0..glyph.height {
            let py = base_y + sy as i32;
            if py < 0 || py >= h {
                continue;
            }
            let dst_row = (py as usize) * self.width;
            let src_row = sy * glyph.width;
            for sx in 0..glyph.width {
                let px = base_x + sx as i32;
                if px < 0 || px >= w {
                    continue;
                }
                let sa = glyph.rgba[src_row + sx][3];
                if sa == 0 {
                    continue;
                }
                let a = ((sa as u32) * op) / 255;
                if a == 0 {
                    continue;
                }
                let p = (dst_row + px as usize) * 3;
                if a >= 255 {
                    self.rgb[p] = col[0];
                    self.rgb[p + 1] = col[1];
                    self.rgb[p + 2] = col[2];
                } else {
                    let ia = 255 - a;
                    self.rgb[p] = ((col[0] as u32 * a + self.rgb[p] as u32 * ia) / 255) as u8;
                    self.rgb[p + 1] =
                        ((col[1] as u32 * a + self.rgb[p + 1] as u32 * ia) / 255) as u8;
                    self.rgb[p + 2] =
                        ((col[2] as u32 * a + self.rgb[p + 2] as u32 * ia) / 255) as u8;
                }
            }
        }
    }

    /// Composite an authentic OSRS hitsplat (single-piece classic splat or multi-piece left/mid/right
    /// dynamic splat such as max-hit, poison, venom, etc.) centered at `(cx, cy)`.
    #[allow(clippy::too_many_arguments)]
    pub fn draw_osrs_hitsplat(
        &mut self,
        cx: i32,
        cy: i32,
        left_icon: Option<&SpriteFrame>,
        left_cap: Option<&SpriteFrame>,
        bg: Option<&SpriteFrame>,
        right_cap: Option<&SpriteFrame>,
        font: Option<&OsrsFont>,
        text: &str,
        text_color: [u8; 3],
        text_offset_y: i32,
        opacity: u8,
    ) {
        let text_w = match font {
            Some(f) => f.string_width(text),
            None => (text.len() as i32) * 6 - 1,
        };

        let is_single_piece = left_icon.is_none() && left_cap.is_none() && right_cap.is_none();
        if is_single_piece {
            if let Some(sp) = bg {
                self.draw_sprite_centered(sp, cx, cy, opacity);
            }
            if !text.is_empty() {
                if let Some(f) = font {
                    self.draw_osrs_text_centered(
                        f,
                        text,
                        cx,
                        cy + text_offset_y,
                        text_color,
                        opacity,
                    );
                } else {
                    let tx = cx - text_w / 2;
                    let ty = cy - 3 + text_offset_y;
                    self.draw_text(tx + 1, ty + 1, text, 1, [0, 0, 0]);
                    self.draw_text(tx, ty, text, 1, text_color);
                }
            }
            return;
        }

        // Multi-piece OSRS hitsplat: [left_icon?][left_cap?][tiled bg][right_cap?]
        let sprite_w = |s: Option<&SpriteFrame>| -> i32 {
            s.map(|sp| sp.max_width.max(sp.width) as i32).unwrap_or(0)
        };
        let sprite_h = |s: Option<&SpriteFrame>| -> i32 {
            s.map(|sp| sp.max_height.max(sp.height) as i32).unwrap_or(0)
        };

        let w_icon = sprite_w(left_icon);
        let w_left = sprite_w(left_cap);
        let w_right = sprite_w(right_cap);
        let bg_tile_w = sprite_w(bg).max(1);
        let mid_w = if bg.is_some() {
            (text_w + 4).max(bg_tile_w)
        } else {
            0
        };
        let total_w = w_icon + w_left + mid_w + w_right;
        let start_x = cx - total_w / 2;

        let mut x = start_x;
        if let Some(sp) = left_icon {
            let h = sprite_h(Some(sp));
            self.draw_sprite(sp, x, cy - h / 2, opacity);
            x += w_icon;
        }
        if let Some(sp) = left_cap {
            let h = sprite_h(Some(sp));
            self.draw_sprite(sp, x, cy - h / 2, opacity);
            x += w_left;
        }
        let mid_x0 = x;
        if let Some(sp) = bg {
            let h = sprite_h(Some(sp));
            let mid_x1 = mid_x0 + mid_w;
            let mut tx = mid_x0;
            while tx < mid_x1 {
                self.draw_sprite_clipped_x(sp, tx, cy - h / 2, mid_x0, mid_x1, opacity);
                tx += bg_tile_w;
            }
            x = mid_x1;
        }
        if let Some(sp) = right_cap {
            let h = sprite_h(Some(sp));
            self.draw_sprite(sp, x, cy - h / 2, opacity);
        }

        let text_cx = if mid_w > 0 {
            mid_x0 + mid_w / 2
        } else {
            cx
        };
        if !text.is_empty() {
            if let Some(f) = font {
                self.draw_osrs_text_centered(
                    f,
                    text,
                    text_cx,
                    cy + text_offset_y,
                    text_color,
                    opacity,
                );
            } else {
                let tx = text_cx - text_w / 2;
                let ty = cy - 3 + text_offset_y;
                self.draw_text(tx + 1, ty + 1, text, 1, [0, 0, 0]);
                self.draw_text(tx, ty, text, 1, text_color);
            }
        }
    }

    pub fn draw_hud_bar(&mut self, text: &str) {
        let scale = 2i32;
        let text_w = (text.len() as i32) * 6 * scale;
        let h = 28;
        let x0 = 12;
        let y0 = self.height as i32 - h - 12;
        self.fill_rect(x0, y0, text_w + 18, h, [12, 14, 18], 190);
        self.draw_text(x0 + 9, y0 + 7, text, scale, [245, 224, 145]);
    }

    pub fn fill_rect_alpha(&mut self, x0: i32, y0: i32, w: i32, h: i32, col: [u8; 3], alpha: u8) {
        self.fill_rect(x0, y0, w, h, col, alpha);
    }

    pub fn draw_text_5x7(&mut self, x: i32, y: i32, text: &str, scale: i32, col: [u8; 3]) {
        self.draw_text(x, y, text, scale, col);
    }

    /// Draw an outlined circle + diagonal X click indicator (matching `3d-recorder` / OSRS click feedback).
    pub fn draw_click_indicator(&mut self, cx: i32, cy: i32, age: f32, is_action: bool) {
        let radius = 5.0 + age * 16.0;
        let fade = (1.0 - age / 0.42).clamp(0.0, 1.0);
        let alpha = (fade * 235.0) as u8;
        if alpha == 0 {
            return;
        }
        let col = if is_action {
            [235, 45, 40] // OSRS red action click
        } else {
            [255, 205, 65] // OSRS yellow walk click
        };
        let r_max = (radius + 3.0).ceil() as i32;
        let w = self.width as i32;
        let h = self.height as i32;
        let x0 = (cx - r_max).max(0);
        let x1 = (cx + r_max).min(w - 1);
        let y0 = (cy - r_max).max(0);
        let y1 = (cy + r_max).min(h - 1);
        let a = alpha as f32 / 255.0;
        let ia = 1.0 - a;
        for py in y0..=y1 {
            let dy = (py - cy) as f32;
            let row = (py as usize) * self.width;
            for px in x0..=x1 {
                let dx = (px - cx) as f32;
                let dist = dx.hypot(dy);
                let ring_d = (dist - radius).abs();
                let on_core = dist <= 2.2;
                let on_cross = dist <= (radius * 0.72) && ((dx.abs() - dy.abs()).abs() <= 1.15);
                let color_opt = if ring_d <= 1.05 || on_core || on_cross {
                    Some(col)
                } else if ring_d <= 2.15 {
                    Some([12, 12, 14])
                } else {
                    None
                };
                if let Some(c) = color_opt {
                    let p = (row + px as usize) * 3;
                    self.rgb[p] = (c[0] as f32 * a + self.rgb[p] as f32 * ia) as u8;
                    self.rgb[p + 1] = (c[1] as f32 * a + self.rgb[p + 1] as f32 * ia) as u8;
                    self.rgb[p + 2] = (c[2] as f32 * a + self.rgb[p + 2] as f32 * ia) as u8;
                }
            }
        }
    }

    fn fill_rect(&mut self, x0: i32, y0: i32, w: i32, h: i32, col: [u8; 3], alpha: u8) {
        let sx0 = x0.max(0);
        let sy0 = y0.max(0);
        let sx1 = (x0 + w).min(self.width as i32);
        let sy1 = (y0 + h).min(self.height as i32);
        let a = alpha as f32 / 255.0;
        let ia = 1.0 - a;
        for y in sy0..sy1 {
            let row = (y as usize) * self.width;
            for x in sx0..sx1 {
                let p = (row + x as usize) * 3;
                self.rgb[p] = (col[0] as f32 * a + self.rgb[p] as f32 * ia) as u8;
                self.rgb[p + 1] = (col[1] as f32 * a + self.rgb[p + 1] as f32 * ia) as u8;
                self.rgb[p + 2] = (col[2] as f32 * a + self.rgb[p + 2] as f32 * ia) as u8;
            }
        }
    }

    fn draw_text(&mut self, x: i32, y: i32, text: &str, scale: i32, col: [u8; 3]) {
        let mut cx = x;
        for ch in text.chars() {
            let glyph = glyph_5x7(ch.to_ascii_uppercase());
            for (row_idx, &bits) in glyph.iter().enumerate() {
                for col_idx in 0..5 {
                    if (bits & (1 << (4 - col_idx))) != 0 {
                        let px = cx + col_idx * scale;
                        let py = y + (row_idx as i32) * scale;
                        for dy in 0..scale {
                            for dx in 0..scale {
                                let gx = px + dx;
                                let gy = py + dy;
                                if gx >= 0
                                    && gy >= 0
                                    && (gx as usize) < self.width
                                    && (gy as usize) < self.height
                                {
                                    let p = ((gy as usize) * self.width + (gx as usize)) * 3;
                                    self.rgb[p] = col[0];
                                    self.rgb[p + 1] = col[1];
                                    self.rgb[p + 2] = col[2];
                                }
                            }
                        }
                    }
                }
            }
            cx += 6 * scale;
        }
    }
}

fn glyph_5x7(c: char) -> [u8; 7] {
    match c {
        '0' => [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E],
        '1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
        '2' => [0x0E, 0x11, 0x01, 0x06, 0x08, 0x10, 0x1F],
        '3' => [0x1F, 0x02, 0x04, 0x06, 0x01, 0x11, 0x0E],
        '4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
        '5' => [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E],
        '6' => [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E],
        '7' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        '8' => [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E],
        '9' => [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C],
        'A' => [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'B' => [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E],
        'C' => [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E],
        'D' => [0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C],
        'E' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F],
        'F' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10],
        'G' => [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F],
        'H' => [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'I' => [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        'J' => [0x07, 0x02, 0x02, 0x02, 0x02, 0x12, 0x0C],
        'K' => [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
        'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F],
        'M' => [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11],
        'N' => [0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11],
        'O' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'P' => [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10],
        'Q' => [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D],
        'R' => [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11],
        'S' => [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E],
        'T' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'V' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04],
        'W' => [0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11],
        'X' => [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11],
        'Y' => [0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04],
        'Z' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F],
        '.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C],
        ':' => [0x00, 0x0C, 0x0C, 0x00, 0x0C, 0x0C, 0x00],
        '|' => [0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        '-' => [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00],
        _ => [0; 7],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn camera_sphere_visible_culls_outside_and_keeps_intersecting_frustum() {
        // Looking along +Z (yaw = 0, pitch = 0), 960x540 viewport, focal = 480 (90° horiz FOV).
        let cam = Camera::from_osrs(0.0, 0.0, 0.0, 0.0, 0.0, 480.0, 960, 540);
        // Directly ahead
        assert!(cam.sphere_visible(0.0, 0.0, 500.0, 50.0, 4000.0));
        // Completely behind camera
        assert!(!cam.sphere_visible(0.0, 0.0, -200.0, 50.0, 4000.0));
        // Straddling near plane (z + r >= NEAR_Z)
        assert!(cam.sphere_visible(0.0, 0.0, -10.0, 80.0, 4000.0));
        // Completely past far plane
        assert!(!cam.sphere_visible(0.0, 0.0, 4200.0, 100.0, 4000.0));
        // Grazing far plane
        assert!(cam.sphere_visible(0.0, 0.0, 4050.0, 100.0, 4000.0));
        // Way off to the right (at z=500, right frustum edge is x=500)
        assert!(!cam.sphere_visible(800.0, 0.0, 500.0, 50.0, 4000.0));
        // Touching the right frustum edge (distance from plane = (550 - 500) / sqrt(2) = 35.4 < 50)
        assert!(cam.sphere_visible(550.0, 0.0, 500.0, 50.0, 4000.0));
        // Way above/below viewport (at z=500, half_tan_y = 270/480 = 0.5625 => edge at |y| = 281.25)
        assert!(!cam.sphere_visible(0.0, 500.0, 500.0, 50.0, 4000.0));
        assert!(cam.sphere_visible(0.0, 310.0, 500.0, 50.0, 4000.0));
    }

    #[test]
    fn fxaa_smooths_high_contrast_diagonal_edge_and_preserves_flat_regions() {
        let mut fb = FrameBuffer::new(32, 32, [20, 20, 20]);
        // Draw a sharp high-contrast white diagonal step on dark background
        for y in 0..32 {
            for x in 0..32 {
                let p = (y * 32 + x) * 3;
                let v = if x > y + 2 { 240u8 } else { 20u8 };
                fb.rgb[p] = v;
                fb.rgb[p + 1] = v;
                fb.rgb[p + 2] = v;
            }
        }
        fb.apply_fxaa();
        // Flat corner pixels must remain completely untouched
        assert_eq!(&fb.rgb[(2 * 32 + 28) * 3..(2 * 32 + 28) * 3 + 3], &[240, 240, 240]);
        assert_eq!(&fb.rgb[(28 * 32 + 2) * 3..(28 * 32 + 2) * 3 + 3], &[20, 20, 20]);
        // Diagonal edge pixels must have smooth intermediate anti-aliased values
        let mut smoothed = 0usize;
        for y in 4..26 {
            for x in 4..26 {
                let v = fb.rgb[(y * 32 + x) * 3];
                if v > 25 && v < 235 {
                    smoothed += 1;
                }
            }
        }
        assert!(smoothed >= 10, "expected FXAA to smooth diagonal edge, got {} pixels", smoothed);
    }
}
