use anyhow::{bail, Result};
use std::f64::consts::{PI, TAU};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::OnceLock;

use crate::cache::js5::BinReader;
use crate::cache::AssetStore;
use crate::e4d::{Recording, VoiceChunk, VOICE_SAMPLE_RATE};

pub const OSRS_SAMPLE_RATE: u32 = 22_050;
const MAX_SOUND_MS: usize = 15_000;
const MAX_AUDIO_SPAN_S: f64 = 600.0;

struct SynthTables {
    sine: Vec<i32>,
    noise: Vec<i32>,
}

fn synth_tables() -> &'static SynthTables {
    static TABLES: OnceLock<SynthTables> = OnceLock::new();
    TABLES.get_or_init(|| {
        let mut sine = vec![0i32; 32768];
        for (i, v) in sine.iter_mut().enumerate() {
            *v = ((i as f64 * TAU / 32768.0).sin() * 32767.0) as i32;
        }
        // Deterministic LCG noise table matching classic Jagex SoundEffect noise
        let mut noise = vec![0i32; 32768];
        let mut seed: u64 = 0x5DEECE66Du64;
        for v in &mut noise {
            seed = seed.wrapping_mul(0x5DEECE66D).wrapping_add(11) & ((1u64 << 48) - 1);
            let r = (seed >> 16) as u32;
            *v = ((r & 0xFFFF) as i32) - 32768;
        }
        SynthTables { sine, noise }
    })
}

#[derive(Debug, Clone)]
pub struct SoundEnvelope {
    pub form: u8,
    pub start: i32,
    pub end: i32,
    pub durations: Vec<u16>,
    pub peaks: Vec<u16>,
}

impl Default for SoundEnvelope {
    fn default() -> Self {
        Self {
            form: 0,
            start: 0,
            end: 0,
            durations: vec![0, 65535],
            peaks: vec![0, 65535],
        }
    }
}

impl SoundEnvelope {
    fn decode(r: &mut BinReader) -> Result<Self> {
        let form = r.read_u8()?;
        let start = r.read_i32()?;
        let end = r.read_i32()?;
        let mut env = Self {
            form,
            start,
            end,
            durations: Vec::new(),
            peaks: Vec::new(),
        };
        env.decode_segments(r)?;
        Ok(env)
    }

    fn decode_segments(&mut self, r: &mut BinReader) -> Result<()> {
        let segs = r.read_u8()? as usize;
        self.durations = Vec::with_capacity(segs);
        self.peaks = Vec::with_capacity(segs);
        for _ in 0..segs {
            self.durations.push(r.read_u16()?);
            self.peaks.push(r.read_u16()?);
        }
        if self.durations.is_empty() {
            self.durations = vec![0, 65535];
            self.peaks = vec![0, 65535];
        }
        Ok(())
    }

    fn stepper(&self) -> EnvelopeStepper<'_> {
        EnvelopeStepper {
            env: self,
            threshold: 0,
            phase_idx: 0,
            step: 0,
            amplitude: 0,
            ticks: 0,
        }
    }
}

struct EnvelopeStepper<'a> {
    env: &'a SoundEnvelope,
    threshold: i32,
    phase_idx: usize,
    step: i32,
    amplitude: i32,
    ticks: i32,
}

impl<'a> EnvelopeStepper<'a> {
    fn step(&mut self, period: i32) -> i32 {
        if self.ticks >= self.threshold {
            let p_idx = self.phase_idx.min(self.env.peaks.len() - 1);
            self.amplitude = (self.env.peaks[p_idx] as i32) << 15;
            self.phase_idx += 1;
            if self.phase_idx >= self.env.durations.len() {
                self.phase_idx = self.env.durations.len() - 1;
            }
            self.threshold =
                (((self.env.durations[self.phase_idx] as i64) * (period as i64)) >> 16) as i32;
            if self.threshold > self.ticks {
                self.step = (((self.env.peaks[self.phase_idx] as i32) << 15) - self.amplitude)
                    / (self.threshold - self.ticks);
            } else {
                self.step = 0;
            }
        }
        self.amplitude = self.amplitude.wrapping_add(self.step);
        self.ticks += 1;
        ((self.amplitude.wrapping_sub(self.step)) >> 15).clamp(0, 65535)
    }
}

#[derive(Debug, Clone, Default)]
pub struct AudioFilter {
    pub pairs: [u8; 2],
    pub phase: [[[u16; 4]; 2]; 2],
    pub magnitude: [[[u16; 4]; 2]; 2],
    pub unity: [u16; 2],
}

impl AudioFilter {
    fn decode(r: &mut BinReader, filter_env: &mut SoundEnvelope) -> Result<Self> {
        let mut f = Self::default();
        let count = r.read_u8()?;
        f.pairs[0] = (count >> 4).min(4);
        f.pairs[1] = (count & 15).min(4);
        if count != 0 {
            f.unity[0] = r.read_u16()?;
            f.unity[1] = r.read_u16()?;
            let migrated = r.read_u8()?;
            for dir in 0..2 {
                for i in 0..f.pairs[dir] as usize {
                    f.phase[dir][0][i] = r.read_u16()?;
                    f.magnitude[dir][0][i] = r.read_u16()?;
                }
            }
            for dir in 0..2 {
                for i in 0..f.pairs[dir] as usize {
                    if (migrated & (1 << (dir * 4) << i)) != 0 {
                        f.phase[dir][1][i] = r.read_u16()?;
                        f.magnitude[dir][1][i] = r.read_u16()?;
                    } else {
                        f.phase[dir][1][i] = f.phase[dir][0][i];
                        f.magnitude[dir][1][i] = f.magnitude[dir][0][i];
                    }
                }
            }
            if migrated != 0 || f.unity[1] != f.unity[0] {
                filter_env.decode_segments(r)?;
            }
        }
        Ok(f)
    }

    fn adapt_magnitude(&self, dir: usize, pair: usize, alpha: f64) -> f64 {
        let m0 = self.magnitude[dir][0][pair] as f64;
        let m1 = self.magnitude[dir][1][pair] as f64;
        let mag = (m0 + alpha * (m1 - m0)) * 0.00152587890625;
        1.0 - 10.0_f64.powf(-mag / 20.0)
    }

    fn adapt_phase(&self, dir: usize, pair: usize, alpha: f64) -> f64 {
        let p0 = self.phase[dir][0][pair] as f64;
        let p1 = self.phase[dir][1][pair] as f64;
        let f = (p0 + alpha * (p1 - p0)) * 0.0001220703125;
        // Jagex normalize(f): 32.703197 * 2^f Hz -> radians/sample at 22050 Hz
        let hz = 32.703197 * 2.0_f64.powf(f);
        (hz * PI / 11025.0).clamp(0.0, PI * 0.99)
    }

    fn compute_coeffs(&self, dir: usize, alpha: f64) -> (Vec<f64>, f64) {
        let n = self.pairs[dir] as usize;
        if n == 0 {
            return (Vec::new(), 1.0);
        }
        let mut gain = 1.0;
        if dir == 0 {
            let u0 = self.unity[0] as f64;
            let u1 = self.unity[1] as f64;
            let db = (u0 + alpha * (u1 - u0)) * 0.0030517578125;
            gain = 0.1_f64.powf(db / 20.0);
        }

        let mut c = vec![0.0f64; n * 2];
        for p in 0..n {
            let mag = self.adapt_magnitude(dir, p, alpha).clamp(0.0, 0.995);
            let ph = self.adapt_phase(dir, p, alpha);
            let a1 = -2.0 * mag * ph.cos();
            let a2 = mag * mag;

            if p == 0 {
                c[0] = a1;
                c[1] = a2;
            } else {
                let prev_len = p * 2;
                c[prev_len + 1] = c[prev_len - 1] * a2;
                c[prev_len] = c[prev_len - 1] * a1 + c[prev_len - 2] * a2;
                for j in (2..prev_len).rev() {
                    c[j] += c[j - 1] * a1 + c[j - 2] * a2;
                }
                c[1] += a2 + c[0] * a1;
                c[0] += a1;
            }
        }
        if dir == 0 {
            for v in &mut c {
                *v *= gain;
            }
        }
        (c, gain)
    }
}

#[derive(Debug, Clone)]
pub struct SoundInstrument {
    pub pitch: SoundEnvelope,
    pub volume: SoundEnvelope,
    pub pitch_mod: Option<(SoundEnvelope, SoundEnvelope)>,
    pub volume_mod: Option<(SoundEnvelope, SoundEnvelope)>,
    pub gate: Option<(SoundEnvelope, SoundEnvelope)>,
    pub osc_volume: [i32; 5],
    pub osc_pitch: [i32; 5],
    pub osc_delay: [i32; 5],
    pub delay_time: i32,
    pub delay_decay: i32,
    pub duration: u16,
    pub offset: u16,
    pub filter: AudioFilter,
    pub filter_env: SoundEnvelope,
}

impl SoundInstrument {
    fn decode(r: &mut BinReader) -> Result<Self> {
        let pitch = SoundEnvelope::decode(r)?;
        let volume = SoundEnvelope::decode(r)?;

        let pitch_mod = if r.peek_u8()? != 0 {
            let a = SoundEnvelope::decode(r)?;
            let b = SoundEnvelope::decode(r)?;
            Some((a, b))
        } else {
            let _ = r.read_u8()?;
            None
        };

        let volume_mod = if r.peek_u8()? != 0 {
            let a = SoundEnvelope::decode(r)?;
            let b = SoundEnvelope::decode(r)?;
            Some((a, b))
        } else {
            let _ = r.read_u8()?;
            None
        };

        let gate = if r.peek_u8()? != 0 {
            let a = SoundEnvelope::decode(r)?;
            let b = SoundEnvelope::decode(r)?;
            Some((a, b))
        } else {
            let _ = r.read_u8()?;
            None
        };

        let mut osc_volume = [0i32; 5];
        let mut osc_pitch = [0i32; 5];
        let mut osc_delay = [0i32; 5];
        for i in 0..10 {
            let vol = r.read_u16_smart()? as i32;
            if vol == 0 {
                break;
            }
            let p = r.read_short_smart()?;
            let d = r.read_u16_smart()? as i32;
            if i < 5 {
                osc_volume[i] = vol;
                osc_pitch[i] = p;
                osc_delay[i] = d;
            }
        }

        let delay_time = r.read_u16_smart()? as i32;
        let delay_decay = r.read_u16_smart()? as i32;
        let duration = r.read_u16()?;
        let offset = r.read_u16()?;
        let mut filter_env = SoundEnvelope::default();
        let filter = AudioFilter::decode(r, &mut filter_env)?;

        Ok(Self {
            pitch,
            volume,
            pitch_mod,
            volume_mod,
            gate,
            osc_volume,
            osc_pitch,
            osc_delay,
            delay_time,
            delay_decay,
            duration,
            offset,
            filter,
            filter_env,
        })
    }

    fn synthesize(&self, sample_count: usize, duration_ms: usize) -> Vec<i32> {
        let mut out = vec![0i32; sample_count];
        if duration_ms < 10 || sample_count == 0 {
            return out;
        }
        let tables = synth_tables();
        let steps_per_ms = sample_count as f64 / duration_ms as f64;
        let sc_i32 = sample_count as i32;

        let mut pitch_env = self.pitch.stepper();
        let mut vol_env = self.volume.stepper();

        let pitch_change = ((self.pitch.end - self.pitch.start) as f64 * 32.768 / steps_per_ms) as i32;
        let pitch_base = (self.pitch.start as f64 * 32.768 / steps_per_ms) as i32;

        let (mut pm_env, mut pm_amp_env, pm_change, pm_base, pm_form) = match &self.pitch_mod {
            Some((pm, pma)) => (
                Some(pm.stepper()),
                Some(pma.stepper()),
                ((pm.end - pm.start) as f64 * 32.768 / steps_per_ms) as i32,
                (pm.start as f64 * 32.768 / steps_per_ms) as i32,
                pm.form,
            ),
            None => (None, None, 0, 0, 0),
        };

        let (mut vm_env, mut vm_amp_env, vm_change, vm_base, vm_form) = match &self.volume_mod {
            Some((vm, vma)) => (
                Some(vm.stepper()),
                Some(vma.stepper()),
                ((vm.end - vm.start) as f64 * 32.768 / steps_per_ms) as i32,
                (vm.start as f64 * 32.768 / steps_per_ms) as i32,
                vm.form,
            ),
            None => (None, None, 0, 0, 0),
        };

        let mut osc_vol = [0i32; 5];
        let mut osc_pitch_step = [0i32; 5];
        let mut osc_delay_samples = [0usize; 5];
        let mut phases = [0i32; 5];
        for i in 0..5 {
            if self.osc_volume[i] != 0 {
                osc_vol[i] = (self.osc_volume[i] << 15) / 100;
                osc_pitch_step[i] =
                    ((self.osc_pitch[i] as f64) * 32.768 / steps_per_ms) as i32;
                osc_delay_samples[i] = ((self.osc_delay[i] as f64) * steps_per_ms).max(0.0) as usize;
            }
        }

        let mut pm_phase = 0i32;
        let mut vm_phase = 0i32;

        for i in 0..sample_count {
            let mut p_val = pitch_env.step(sc_i32);
            let mut v_val = vol_env.step(sc_i32);

            if let (Some(ref mut pme), Some(ref mut pmae)) = (&mut pm_env, &mut pm_amp_env) {
                let step = pme.step(sc_i32);
                let amp = pmae.step(sc_i32);
                p_val = p_val.wrapping_add(evaluate_wave(tables, pm_phase, amp, pm_form) >> 1);
                pm_phase = pm_phase.wrapping_add(
                    (((step as i64 * pm_change as i64) >> 16) as i32).wrapping_add(pm_base),
                );
            }

            if let (Some(ref mut vme), Some(ref mut vmae)) = (&mut vm_env, &mut vm_amp_env) {
                let step = vme.step(sc_i32);
                let amp = vmae.step(sc_i32);
                let mult = (evaluate_wave(tables, vm_phase, amp, vm_form) >> 1) + 32768;
                v_val = ((v_val as i64 * mult as i64) >> 15) as i32;
                vm_phase = vm_phase.wrapping_add(
                    (((step as i64 * vm_change as i64) >> 16) as i32).wrapping_add(vm_base),
                );
            }

            let base_delta = (((p_val as i64 * pitch_change as i64) >> 16) as i32).wrapping_add(pitch_base);
            for o in 0..5 {
                if osc_vol[o] != 0 {
                    let dst = i + osc_delay_samples[o];
                    if dst < sample_count {
                        let amp = ((v_val as i64 * osc_vol[o] as i64) >> 15) as i32;
                        out[dst] = out[dst]
                            .saturating_add(evaluate_wave(tables, phases[o], amp, self.pitch.form));
                    }
                    phases[o] = phases[o]
                        .wrapping_add(base_delta)
                        .wrapping_add(osc_pitch_step[o]);
                }
            }
        }

        // Gating envelope
        if let Some((ref closed, ref open)) = self.gate {
            let mut c_env = closed.stepper();
            let mut o_env = open.stepper();
            let mut muted = true;
            let mut counter = 0i32;
            for sample in &mut out {
                let c_val = c_env.step(sc_i32);
                let o_val = o_env.step(sc_i32);
                let limit = if muted {
                    closed.start + (((closed.end - closed.start) as i64 * c_val as i64) >> 8) as i32
                } else {
                    open.start + (((open.end - open.start) as i64 * o_val as i64) >> 8) as i32
                };
                counter += 256;
                if counter >= limit.max(256) {
                    counter = 0;
                    muted = !muted;
                }
                if muted {
                    *sample = 0;
                }
            }
        }

        // Echo / delay line
        if self.delay_time > 0 && self.delay_decay > 0 {
            let delay_s = ((self.delay_time as f64) * steps_per_ms) as usize;
            if delay_s > 0 && delay_s < sample_count {
                for i in delay_s..sample_count {
                    let echo = (out[i - delay_s] as i64 * self.delay_decay as i64) / 100;
                    out[i] = out[i].saturating_add(echo as i32);
                }
            }
        }

        // IIR pole/zero filter (updated every 64 samples)
        if self.filter.pairs[0] > 0 || self.filter.pairs[1] > 0 {
            let mut f_env = self.filter_env.stepper();
            let n_blocks = (sample_count / 64).max(1) as i32;
            let mut alpha = (f_env.step(n_blocks) as f64) / 65536.0;
            let (mut ff, mut gain) = self.filter.compute_coeffs(0, alpha);
            let (mut fb, _) = self.filter.compute_coeffs(1, alpha);

            let mut x_hist = [0.0f64; 8];
            let mut y_hist = [0.0f64; 8];

            for (i, sample) in out.iter_mut().enumerate() {
                if i > 0 && (i & 63) == 0 {
                    alpha = (f_env.step(n_blocks) as f64) / 65536.0;
                    let (nff, ng) = self.filter.compute_coeffs(0, alpha);
                    let (nfb, _) = self.filter.compute_coeffs(1, alpha);
                    ff = nff;
                    gain = ng;
                    fb = nfb;
                }
                let x0 = *sample as f64;
                let mut y = x0 * gain;
                for (k, &c) in ff.iter().enumerate() {
                    y += c * x_hist[k];
                }
                for (k, &c) in fb.iter().enumerate() {
                    y -= c * y_hist[k];
                }
                let y = if y.is_finite() {
                    y.clamp(-65536.0, 65535.0)
                } else {
                    0.0
                };
                for k in (1..8).rev() {
                    x_hist[k] = x_hist[k - 1];
                    y_hist[k] = y_hist[k - 1];
                }
                x_hist[0] = x0;
                y_hist[0] = y;
                *sample = y as i32;
            }
        }

        for s in &mut out {
            *s = (*s).clamp(-32768, 32767);
        }
        out
    }
}

fn evaluate_wave(tables: &SynthTables, phase: i32, amp: i32, form: u8) -> i32 {
    let idx = (phase as usize) & 32767;
    match form {
        1 => {
            if idx < 16384 {
                amp
            } else {
                -amp
            }
        }
        2 => ((tables.sine[idx] as i64 * amp as i64) >> 15) as i32,
        3 => ((((idx as i64) * (amp as i64)) >> 14) as i32).wrapping_sub(amp),
        4 => {
            let n_idx = ((phase.wrapping_div(2607)) as usize) & 32767;
            ((tables.noise[n_idx] as i64 * amp as i64) >> 15) as i32
        }
        _ => 0,
    }
}

#[derive(Debug, Clone)]
pub struct SoundEffect {
    pub instruments: [Option<SoundInstrument>; 10],
    pub loop_start: u16,
    pub loop_end: u16,
}

impl SoundEffect {
    pub fn decode(bytes: &[u8]) -> Result<Self> {
        let mut r = BinReader::new(bytes);
        let mut instruments: [Option<SoundInstrument>; 10] = Default::default();
        for slot in &mut instruments {
            if r.remaining() == 0 {
                break;
            }
            if r.peek_u8()? != 0 {
                *slot = Some(SoundInstrument::decode(&mut r)?);
            } else {
                let _ = r.read_u8()?;
            }
        }
        let loop_start = if r.remaining() >= 2 { r.read_u16()? } else { 0 };
        let loop_end = if r.remaining() >= 2 { r.read_u16()? } else { 0 };
        Ok(Self {
            instruments,
            loop_start,
            loop_end,
        })
    }

    /// Synthesize this OSRS sound effect to normalized mono `f32` PCM samples at 22,050 Hz.
    pub fn synthesize_pcm(&self) -> Vec<f32> {
        let mut max_ms = 0usize;
        for inst in self.instruments.iter().flatten() {
            let end_ms = (inst.offset as usize).saturating_add(inst.duration as usize);
            if end_ms > max_ms {
                max_ms = end_ms;
            }
        }
        max_ms = max_ms.min(MAX_SOUND_MS);
        if max_ms == 0 {
            return Vec::new();
        }
        let total_samples = (max_ms * OSRS_SAMPLE_RATE as usize) / 1000;
        let mut mix = vec![0i32; total_samples];

        for inst in self.instruments.iter().flatten() {
            let dur_ms = (inst.duration as usize).min(MAX_SOUND_MS);
            if dur_ms < 10 {
                continue;
            }
            let n_samples = (dur_ms * OSRS_SAMPLE_RATE as usize) / 1000;
            let off_samples = ((inst.offset as usize) * OSRS_SAMPLE_RATE as usize) / 1000;
            let pcm = inst.synthesize(n_samples, dur_ms);
            for (i, &s) in pcm.iter().enumerate() {
                let dst = off_samples + i;
                if dst < total_samples {
                    mix[dst] = mix[dst].saturating_add(s);
                }
            }
        }

        // Convert to normalized [-1.0, 1.0] (Jagex mixes instruments at ~1/32768 full-scale)
        mix.into_iter()
            .map(|s| (s as f32 / 32768.0).clamp(-1.0, 1.0))
            .collect()
    }
}

/// Mix recorded 16 kHz mono PCM16LE `osrs.microphone` chunks into an output float buffer at `out_rate` Hz
/// via linear resampling, aligned with `[start_s, ...)` and optional `lead_in_s` silence.
pub fn mix_voice_chunks(
    chunks: &[VoiceChunk],
    start_s: f64,
    end_s: f64,
    lead_in_s: f64,
    out_rate: u32,
    mix: &mut [f32],
) -> bool {
    if chunks.is_empty() || mix.is_empty() || out_rate == 0 {
        return false;
    }
    let out_rate_f = out_rate as f64;
    let in_rate_f = VOICE_SAMPLE_RATE as f64;
    let total_samples = mix.len();
    let mut mixed_any = false;

    for chunk in chunks {
        if chunk.pcm.is_empty() {
            continue;
        }
        let chunk_dur = chunk.pcm.len() as f64 / in_rate_f;
        let chunk_end = chunk.start_s + chunk_dur;
        if chunk_end <= start_s || chunk.start_s >= end_s {
            continue;
        }
        let dst_start = ((chunk.start_s - start_s + lead_in_s) * out_rate_f)
            .floor()
            .max(0.0) as usize;
        let dst_end = (((chunk_end.min(end_s) - start_s + lead_in_s) * out_rate_f)
            .ceil()
            .max(0.0) as usize)
            .min(total_samples);
        if dst_start >= dst_end {
            continue;
        }
        let last_idx = chunk.pcm.len() - 1;
        for (off, dst_sample) in mix[dst_start..dst_end].iter_mut().enumerate() {
            let dst = dst_start + off;
            let t_in_chunk = (dst as f64 / out_rate_f) - lead_in_s + start_s - chunk.start_s;
            let src_pos = t_in_chunk * in_rate_f;
            if src_pos < 0.0 {
                continue;
            }
            let i0 = src_pos.floor() as usize;
            if i0 > last_idx {
                break;
            }
            let frac = (src_pos - i0 as f64) as f32;
            let s0 = chunk.pcm[i0] as f32 / 32768.0;
            let s1 = chunk.pcm[(i0 + 1).min(last_idx)] as f32 / 32768.0;
            *dst_sample += (s0 + (s1 - s0) * frac) * 0.90;
            mixed_any = true;
        }
    }
    mixed_any
}

/// Mix all `osrs.sound` events and (when `include_voice` is true) `osrs.microphone` PCM chunks
/// in `[start_s, end_s]` into a 16-bit mono 22,050 Hz WAV file, with optional leading silence
/// (`lead_in_s`) when a poster thumbnail frame is prepended.
/// Returns `Ok(true)` if any game sound or voice audio was written, or `Ok(false)` if silent.
pub fn render_game_audio_wav(
    rec: &Recording,
    assets: &AssetStore,
    start_s: f64,
    end_s: f64,
    lead_in_s: f64,
    include_voice: bool,
    wav_path: &Path,
) -> Result<bool> {
    let lead = if lead_in_s.is_finite() {
        lead_in_s.clamp(0.0, 10.0)
    } else {
        0.0
    };
    if !start_s.is_finite() || !end_s.is_finite() {
        bail!("non-finite audio window ({}..{})", start_s, end_s);
    }
    let span = ((end_s - start_s).max(0.1) + lead).min(MAX_AUDIO_SPAN_S);
    let has_voice = include_voice && !rec.voice_chunks.is_empty();
    if rec.sounds.is_empty() && !has_voice {
        return Ok(false);
    }

    // Collect sound IDs active in this window and prefetch them from OpenRS2 Index 4 in parallel.
    let mut needed: Vec<u32> = Vec::new();
    for ev in &rec.sounds {
        let ev_t = ev.t + (ev.delay as f64) * 0.02;
        if ev_t.is_finite() && ev_t >= start_s - 0.5 && ev_t < end_s && !needed.contains(&ev.sound_id)
        {
            needed.push(ev.sound_id);
        }
    }
    if needed.is_empty() && !has_voice {
        return Ok(false);
    }
    if !needed.is_empty() {
        let batch: Vec<(u8, u32)> = needed.iter().map(|&id| (4, id)).collect();
        assets.raw.prefetch_groups(&batch);
    }

    let total_samples = ((span * OSRS_SAMPLE_RATE as f64).ceil() as usize).max(1);
    let mut mix = vec![0.0f32; total_samples];

    // Respect in-game audio slider proportions while ensuring audibility if sounds were recorded.
    let raw_gain = (rec.audio_settings.master as f32 / 100.0)
        * (rec.audio_settings.sounds as f32 / 100.0);
    let gain = if raw_gain > 0.01 {
        raw_gain.clamp(0.35, 0.85)
    } else {
        0.55
    };

    let mut mixed_any = false;
    for ev in &rec.sounds {
        let ev_t = ev.t + (ev.delay as f64) * 0.02;
        if !ev_t.is_finite() || ev_t >= end_s || ev_t < start_s - 1.0 {
            continue;
        }
        let Some(pcm) = assets.sound_pcm(ev.sound_id) else {
            continue;
        };
        if pcm.is_empty() {
            continue;
        }
        mixed_any = true;
        let offset_i = ((ev_t - start_s + lead) * OSRS_SAMPLE_RATE as f64).round() as isize;
        for (i, &sample) in pcm.iter().enumerate() {
            let dst = offset_i + i as isize;
            if dst >= 0 && (dst as usize) < total_samples {
                mix[dst as usize] += sample * gain * 0.45;
            }
        }
    }

    if has_voice
        && mix_voice_chunks(
            &rec.voice_chunks,
            start_s,
            end_s,
            lead,
            OSRS_SAMPLE_RATE,
            &mut mix,
        )
    {
        mixed_any = true;
    }

    if !mixed_any {
        return Ok(false);
    }

    // Soft-clip via tanh so dense Inferno combat sounds + mic voice never harshly clip.
    let samples_i16: Vec<i16> = mix
        .into_iter()
        .map(|s| (s.tanh() * 30_000.0).round().clamp(-32768.0, 32767.0) as i16)
        .collect();

    write_wav_mono_i16(wav_path, OSRS_SAMPLE_RATE, &samples_i16)?;
    Ok(true)
}

pub fn write_wav_mono_i16(path: &Path, sample_rate: u32, samples: &[i16]) -> Result<()> {
    if samples.is_empty() {
        bail!("cannot write empty WAV file");
    }
    let data_bytes = u32::try_from(samples.len().saturating_mul(2))
        .map_err(|_| anyhow::anyhow!("WAV audio stream exceeds 4 GiB RIFF limit"))?;
    let riff_size = data_bytes
        .checked_add(36)
        .ok_or_else(|| anyhow::anyhow!("WAV RIFF header size overflow"))?;
    let file = File::create(path)?;
    let mut w = BufWriter::new(file);

    w.write_all(b"RIFF")?;
    w.write_all(&riff_size.to_le_bytes())?;
    w.write_all(b"WAVE")?;
    w.write_all(b"fmt ")?;
    w.write_all(&16u32.to_le_bytes())?; // PCM fmt chunk size
    w.write_all(&1u16.to_le_bytes())?; // PCM format = 1
    w.write_all(&1u16.to_le_bytes())?; // mono
    w.write_all(&sample_rate.to_le_bytes())?;
    w.write_all(&(sample_rate * 2).to_le_bytes())?; // byte rate
    w.write_all(&2u16.to_le_bytes())?; // block align
    w.write_all(&16u16.to_le_bytes())?; // bits per sample
    w.write_all(b"data")?;
    w.write_all(&data_bytes.to_le_bytes())?;
    for &s in samples {
        w.write_all(&s.to_le_bytes())?;
    }
    w.flush()?;
    Ok(())
}
